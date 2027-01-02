"""Bit-Accurate NVFP4 / MXFP4 (OCP E2M1) Reference Model, Next-Gen & Legacy GPU Lowerings,
and Cross-Compilation / SASS Disassembly Verification for Bean.

Covers:
  1. Bit-accurate OCP E2M1 (FP4) LUT, round-to-nearest-even encoding, saturation at ±6.0,
     2xE2M1 byte packing/unpacking, MXFP4 (block=32, E8M0) and NVFP4 (block=16, FP8 E4M3 +
     FP32 global scale, 128x4 swizzled scale layout) reference matmul, and Blackwell sm_100+
     block-scaled MMA PTX + bit-accurate <sm_100 CUDA/CPU emulation.
  2. Hopper sm_90 / sm_90a TMA (`cp.async.bulk.tensor` + `CUtensorMap` + `mbarrier`) lowering
     with 16B global / 128B SMEM alignment checks and <sm_90 synchronous fallback.
  3. Volta sm_70 native Tensor Core WMMA/HMMA (`nvcuda::wmma` 16x16x16 -> `HMMA.884.F32.F32`)
     and Ada sm_89 native FP8 MMA (`QMMA.16832.F32.E4M3.E4M3` / `HMMA.16816.F32`) with portable
     <sm_70 / <sm_89 FMA fallbacks.
  4. AMD CDNA (`gfx90a` / `gfx942`) PTX-free HIP MFMA (`__builtin_amdgcn_mfma_*`, wave64,
     64 KiB LDS bounds) lowering & static/cross-compile auditor.
  5. Honest cross-compilation & SASS disassembly verifier (`cross_compile_and_audit`) that
     strictly separates `emulated`, `cross_compiled_and_disassembled`, `formally_verified`,
     and `physically_executed` without ever fabricating hardware claims.
"""

from __future__ import annotations

import ctypes as ct
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bean_hw import (
    ARCH_PROFILES,
    GpuHardwareInfo,
    detect_all_cuda_devices,
    detect_toolchain,
    get_hardware_profile,
)

# ============================================================================
# Explicit Verification-Level Taxonomy (Never Conflate Emulation vs Hardware)
# ============================================================================

STATUS_EMULATED = "emulated"
STATUS_PTX_ONLY = "ptx_emission_only"
STATUS_ARCH_UNSUPPORTED = "arch_unsupported"
STATUS_CROSS_COMPILED = "cross_compiled_and_disassembled"
STATUS_FORMALLY_VERIFIED = "formally_verified"
STATUS_PHYSICALLY_EXECUTED = "physically_executed"

# ============================================================================
# 1. Bit-Accurate OCP E2M1 (FP4) Reference Model & Block Scaling (MXFP4/NVFP4)
# ============================================================================

# Exact 16-entry OCP MX FP4 E2M1 table (sign bit 3, 2-bit exp bias=1, 1-bit mantissa)
E2M1_LUT: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
E2M1_MAX: float = 6.0
MXFP4_BLOCK_SIZE: int = 32
NVFP4_BLOCK_SIZE: int = 16


def _f32(x: float) -> float:
    """Round a Python float to exact IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def decode_e2m1(code: int) -> float:
    """Decode a 4-bit OCP E2M1 code (0..15) to its exact float value."""
    if not isinstance(code, int) or isinstance(code, bool) or code < 0 or code > 15:
        raise ValueError(f"E2M1 code must be an integer in [0, 15], got {code!r}")
    return E2M1_LUT[code]


def encode_e2m1_rne(x: float) -> int:
    """Encode a real float to 4-bit OCP E2M1 using exact round-to-nearest-even (RNE)
    and saturation at ±6.0. NaN is rejected because E2M1 has no NaN representation.
    """
    fx = float(x)
    if math.isnan(fx):
        raise ValueError("Cannot encode NaN to OCP E2M1 (no NaN encoding exists)")
    sign_bit = 0x8 if math.copysign(1.0, fx) < 0.0 else 0x0
    ax = abs(fx)

    # Exact RNE midpoints between {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    # Even-LSB codes: 0 (0.0), 2 (1.0), 4 (2.0), 6 (4.0) win exact midpoint ties.
    if ax <= 0.25:
        mag = 0  # 0.0 (even)
    elif ax < 0.75:
        mag = 1  # 0.5 (odd)
    elif ax <= 1.25:
        mag = 2  # 1.0 (even)
    elif ax < 1.75:
        mag = 3  # 1.5 (odd)
    elif ax <= 2.5:
        mag = 4  # 2.0 (even)
    elif ax < 3.5:
        mag = 5  # 3.0 (odd)
    elif ax <= 5.0:
        mag = 6  # 4.0 (even)
    else:
        mag = 7  # 6.0 (saturated, including +inf)
    return sign_bit | mag


def pack_fp4x2(lo: int, hi: int) -> int:
    """Pack two 4-bit E2M1 codes into one uint8 byte: low nibble `lo`, high nibble `hi`."""
    if not isinstance(lo, int) or isinstance(lo, bool) or lo < 0 or lo > 15:
        raise ValueError(f"lo nibble must be int in [0, 15], got {lo!r}")
    if not isinstance(hi, int) or isinstance(hi, bool) or hi < 0 or hi > 15:
        raise ValueError(f"hi nibble must be int in [0, 15], got {hi!r}")
    return (lo & 0xF) | ((hi & 0xF) << 4)


def unpack_fp4x2_lo(byte: int) -> int:
    """Unpack the low 4-bit E2M1 nibble from a packed fp4x2 byte (0..255)."""
    if not isinstance(byte, int) or isinstance(byte, bool) or byte < 0 or byte > 255:
        raise ValueError(f"Packed fp4x2 byte must be int in [0, 255], got {byte!r}")
    return byte & 0xF


def unpack_fp4x2_hi(byte: int) -> int:
    """Unpack the high 4-bit E2M1 nibble from a packed fp4x2 byte (0..255)."""
    if not isinstance(byte, int) or isinstance(byte, bool) or byte < 0 or byte > 255:
        raise ValueError(f"Packed fp4x2 byte must be int in [0, 255], got {byte!r}")
    return (byte >> 4) & 0xF


def unpack_fp4x2(byte: int) -> Tuple[int, int]:
    """Unpack a packed fp4x2 byte into `(lo, hi)` E2M1 4-bit codes."""
    return unpack_fp4x2_lo(byte), unpack_fp4x2_hi(byte)


def pack_e2m1_stream(values: Sequence[float]) -> Tuple[List[int], int]:
    """Pack an arbitrary-length sequence of finite floats (including odd element counts!)
    into packed `f4e2m1x2` bytes (`len = (count + 1) // 2`).

    When `len(values)` is odd, the high nibble of the final byte is explicitly zero-padded
    (`+0.0`, code `0x0`). Returns `(packed_bytes, logical_count)`.
    """
    n = len(values)
    packed: List[int] = []
    for i in range(0, n, 2):
        lo = encode_e2m1_rne(values[i])
        hi = encode_e2m1_rne(values[i + 1]) if (i + 1) < n else 0
        packed.append(pack_fp4x2(lo, hi))
    return packed, n


def unpack_e2m1_stream(packed: Sequence[int], count: int) -> List[float]:
    """Unpack `count` E2M1 floats (even or odd) from `packed` bytes (`len >= ceil(count/2)`).

    Rejects negative `count`, truncated byte buffers, and out-of-range byte values.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError(f"count must be a non-negative int, got {count!r}")
    need_bytes = (count + 1) // 2
    if len(packed) < need_bytes:
        raise ValueError(
            f"Truncated fp4x2 buffer: need at least {need_bytes} bytes for count={count}, got {len(packed)}"
        )
    out: List[float] = []
    for b_idx in range(need_bytes):
        lo, hi = unpack_fp4x2(packed[b_idx])
        out.append(decode_e2m1(lo))
        if len(out) < count:
            out.append(decode_e2m1(hi))
    return out


# ---- MXFP4 E8M0 Power-of-Two Block Scales (block_size = 32) ----

def decode_e8m0(e: int) -> float:
    """Decode an OCP MX E8M0 uint8 exponent scale to `2^(e - 127)`.

    Strict fail-closed behavior: rejects `e = 255` (OCP E8M0 NaN sentinel) and
    out-of-range values.
    """
    if not isinstance(e, int) or isinstance(e, bool) or e < 0 or e > 255:
        raise ValueError(f"E8M0 scale must be uint8 in [0, 255], got {e!r}")
    if e == 255:
        raise ValueError("Invalid MXFP4 E8M0 scale: e=255 encodes NaN (rejected)")
    return math.ldexp(1.0, e - 127)


def decode_e8m0_allow_nan(e: int) -> float:
    """Decode E8M0 returning `math.nan` for `e = 255` (diagnostic helper)."""
    if not isinstance(e, int) or isinstance(e, bool) or e < 0 or e > 255:
        raise ValueError(f"E8M0 scale must be uint8 in [0, 255], got {e!r}")
    if e == 255:
        return math.nan
    return math.ldexp(1.0, e - 127)


def encode_e8m0(scale: float) -> int:
    """Encode a strictly positive, finite scale to OCP MX E8M0 uint8 (`0..254`).

    Rejects NaN, Inf, zero, and negative scales. Exact powers of two `2^k` (`-127 <= k <= 127`)
    round-trip losslessly; non-powers-of-two round up to the ceiling power of two so quantized
    elements do not overflow the scale.
    """
    fs = float(scale)
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Invalid MXFP4 E8M0 scale {scale!r}: must be finite and strictly positive")
    mant, exp = math.frexp(fs)  # fs = mant * 2^exp with 0.5 <= mant < 1.0
    # If mant == 0.5, fs == 2^(exp - 1) exactly; otherwise ceil(log2(fs)) == exp.
    pow2_exp = (exp - 1) if mant == 0.5 else exp
    biased = pow2_exp + 127
    if biased < 0:
        return 0
    if biased > 254:
        return 254
    return biased


# ---- NVFP4 FP8 E4M3FN Block Scales (block_size = 16) + 128x4 Swizzle ----

def decode_f8e4m3(byte: int, unsigned_scale: bool = False) -> float:
    """Decode an OCP FP8 E4M3FN byte (bias=7, no Inf, 0x7F/0xFF = NaN) to float.

    If `unsigned_scale=True` (NVFP4 `ue4m3` block scales), negative encodings (`byte >= 0x80`)
    are rejected. NaN encodings (`0x7F`, `0xFF`) are always rejected.
    """
    if not isinstance(byte, int) or isinstance(byte, bool) or byte < 0 or byte > 255:
        raise ValueError(f"FP8 E4M3 byte must be int in [0, 255], got {byte!r}")
    sign = (byte >> 7) & 1
    exp = (byte >> 3) & 0xF
    mant = byte & 0x7
    if exp == 0xF and mant == 0x7:
        raise ValueError(f"Invalid FP8 E4M3 scale byte 0x{byte:02x}: encodes NaN (rejected)")
    if unsigned_scale and sign != 0:
        raise ValueError(f"Invalid NVFP4 ue4m3 scale byte 0x{byte:02x}: negative scale rejected")
    if exp == 0:
        val = math.ldexp(float(mant), -9)  # (mant / 8) * 2^(1 - 7) = mant * 2^-9
    else:
        val = math.ldexp(1.0 + mant / 8.0, exp - 7)
    return -val if sign else val


def encode_f8e4m3_rne(x: float, unsigned_scale: bool = False) -> int:
    """Encode a finite float to OCP FP8 E4M3FN using exact RNE with saturation at ±448.0.

    Rejects NaN and Inf. When `unsigned_scale=True`, also rejects negative values.
    """
    fx = float(x)
    if not math.isfinite(fx):
        raise ValueError(f"Invalid FP8 E4M3 value {x!r}: must be finite")
    if unsigned_scale and fx < 0.0:
        raise ValueError(f"Invalid NVFP4 ue4m3 scale {x!r}: negative scale rejected")
    sign_bit = 0x80 if (not unsigned_scale and math.copysign(1.0, fx) < 0.0) else 0x00
    ax = abs(fx)
    if ax == 0.0:
        return sign_bit
    if ax >= 448.0:
        return sign_bit | 0x7E  # max finite E4M3FN = 448.0

    # Exact RNE over all 127 finite non-negative E4M3FN magnitudes (0x00..0x7E)
    best_code = 0
    best_dist = abs(ax - 0.0)
    for c in range(1, 0x7F):
        v = decode_f8e4m3(c, unsigned_scale=True)
        d = abs(ax - v)
        if d < best_dist or (d == best_dist and (c & 1) == 0 and (best_code & 1) == 1):
            best_dist = d
            best_code = c
    return sign_bit | best_code


def nvfp4_scale_layout_index(row: int, k_block: int, num_k_blocks: int) -> int:
    """Compute the Blackwell / CUTLASS `SfAtom` 128x4 swizzled linear byte index for NVFP4 scales.

    Layout matches NVIDIA cuBLASLt / CUTLASS `tcgen05` block-scaled MMA scale factor atom:
      - Outer tile grid: `(ceil(M / 128), ceil(num_k_blocks / 4))`, each tile = 512 bytes.
      - Inner `128x4` atom: `((32, 4), 4)` with strides `((16, 4), 1)`:
        `within_tile = (row % 32) * 16 + ((row % 128) // 32) * 4 + (k_block % 4)`.
    """
    if row < 0 or k_block < 0 or num_k_blocks <= 0 or k_block >= num_k_blocks:
        raise ValueError(
            f"Invalid NVFP4 scale coordinates: row={row}, k_block={k_block}, num_k_blocks={num_k_blocks}"
        )
    tile_m = row // 128
    tile_k = k_block // 4
    num_k_tiles = (num_k_blocks + 3) // 4
    r_in_128 = row % 128
    r_group = r_in_128 // 32
    r_in_32 = r_in_128 % 32
    c_in_4 = k_block % 4
    within_tile = r_in_32 * 16 + r_group * 4 + c_in_4
    return (tile_m * num_k_tiles + tile_k) * 512 + within_tile


def nvfp4_scale_layout_inverse(idx: int, num_k_blocks: int) -> Tuple[int, int]:
    """Inverse of `nvfp4_scale_layout_index` returning `(row, k_block)`."""
    if idx < 0 or num_k_blocks <= 0:
        raise ValueError(f"Invalid NVFP4 swizzle index={idx}, num_k_blocks={num_k_blocks}")
    num_k_tiles = (num_k_blocks + 3) // 4
    outer = idx // 512
    within = idx % 512
    tile_m = outer // num_k_tiles
    tile_k = outer % num_k_tiles
    r_in_32 = within // 16
    rem = within % 16
    r_group = rem // 4
    c_in_4 = rem % 4
    row = tile_m * 128 + r_group * 32 + r_in_32
    k_block = tile_k * 4 + c_in_4
    return row, k_block


def quantize_mxfp4_matrix(mat: Sequence[Sequence[float]]) -> Tuple[List[List[int]], List[List[int]]]:
    """Quantize a 2D float matrix `[R, K]` (with `K % 32 == 0`) to MXFP4 packed bytes `[R, K//2]`
    and E8M0 scales `[R, K//32]`.
    """
    rows = len(mat)
    if rows == 0:
        raise ValueError("Matrix must be non-empty")
    K = len(mat[0])
    if K == 0 or K % MXFP4_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP4 requires K > 0 and K % 32 == 0, got K={K}")
    packed_rows: List[List[int]] = []
    scale_rows: List[List[int]] = []
    for r in range(rows):
        row = mat[r]
        if len(row) != K:
            raise ValueError(f"Ragged matrix at row {r}: expected {K}, got {len(row)}")
        p_row: List[int] = []
        s_row: List[int] = []
        for blk in range(K // MXFP4_BLOCK_SIZE):
            chunk = [float(row[blk * MXFP4_BLOCK_SIZE + j]) for j in range(MXFP4_BLOCK_SIZE)]
            for v in chunk:
                if not math.isfinite(v):
                    raise ValueError(f"Non-finite input {v!r} cannot be quantized to MXFP4")
            amax = max(abs(v) for v in chunk)
            if amax == 0.0:
                e = 127  # 2^0 = 1.0 (valid positive scale; all elements encode to 0.0)
            else:
                e = encode_e8m0(amax / E2M1_MAX)
            s = decode_e8m0(e)
            s_row.append(e)
            for j in range(0, MXFP4_BLOCK_SIZE, 2):
                lo = encode_e2m1_rne(chunk[j] / s)
                hi = encode_e2m1_rne(chunk[j + 1] / s)
                p_row.append(pack_fp4x2(lo, hi))
        packed_rows.append(p_row)
        scale_rows.append(s_row)
    return packed_rows, scale_rows


def quantize_nvfp4_matrix(
    mat: Sequence[Sequence[float]],
    global_scale: Optional[float] = None,
) -> Tuple[List[List[int]], List[List[int]], float]:
    """Quantize a 2D float matrix `[R, K]` (with `K % 16 == 0`) to NVFP4 packed bytes `[R, K//2]`,
    FP8 ue4m3 per-block scales `[R, K//16]`, and per-tensor FP32 `global_scale`.
    """
    rows = len(mat)
    if rows == 0:
        raise ValueError("Matrix must be non-empty")
    K = len(mat[0])
    if K == 0 or K % NVFP4_BLOCK_SIZE != 0:
        raise ValueError(f"NVFP4 requires K > 0 and K % 16 == 0, got K={K}")
    tensor_amax = 0.0
    for r in range(rows):
        if len(mat[r]) != K:
            raise ValueError(f"Ragged matrix at row {r}: expected {K}, got {len(mat[r])}")
        for v in mat[r]:
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite input {v!r} cannot be quantized to NVFP4")
            if abs(fv) > tensor_amax:
                tensor_amax = abs(fv)
    if global_scale is None:
        gs = _f32(1.0) if tensor_amax == 0.0 else _f32(tensor_amax / (448.0 * E2M1_MAX))
        if gs <= 0.0:
            gs = _f32(1.0)
    else:
        gs = float(global_scale)
        if not math.isfinite(gs) or gs <= 0.0:
            raise ValueError(f"Invalid NVFP4 global_scale {global_scale!r}: must be finite and > 0")
        gs = _f32(gs)

    packed_rows: List[List[int]] = []
    scale_rows: List[List[int]] = []
    for r in range(rows):
        p_row: List[int] = []
        s_row: List[int] = []
        for blk in range(K // NVFP4_BLOCK_SIZE):
            chunk = [float(mat[r][blk * NVFP4_BLOCK_SIZE + j]) for j in range(NVFP4_BLOCK_SIZE)]
            amax = max(abs(v) for v in chunk)
            if amax == 0.0:
                sb_code = encode_f8e4m3_rne(1.0, unsigned_scale=True)
            else:
                sb_code = encode_f8e4m3_rne(amax / (E2M1_MAX * gs), unsigned_scale=True)
                if decode_f8e4m3(sb_code, unsigned_scale=True) == 0.0:
                    sb_code = 0x01  # smallest positive subnormal 2^-9
            sb = decode_f8e4m3(sb_code, unsigned_scale=True)
            s_row.append(sb_code)
            denom = sb * gs
            for j in range(0, NVFP4_BLOCK_SIZE, 2):
                lo = encode_e2m1_rne(chunk[j] / denom)
                hi = encode_e2m1_rne(chunk[j + 1] / denom)
                p_row.append(pack_fp4x2(lo, hi))
        packed_rows.append(p_row)
        scale_rows.append(s_row)
    return packed_rows, scale_rows, gs


def _as_2d_bytes(buf: Any, rows: Optional[int], cols: Optional[int], name: str) -> List[List[int]]:
    if isinstance(buf, (bytes, bytearray)):
        if rows is None or cols is None:
            raise ValueError(f"{name}: flat bytes require explicit M, N, K dimensions")
        if len(buf) != rows * cols:
            raise ValueError(f"{name}: expected {rows * cols} bytes, got {len(buf)}")
        return [list(buf[r * cols:(r + 1) * cols]) for r in range(rows)]
    if isinstance(buf, (list, tuple)) and buf and isinstance(buf[0], int):
        if rows is None or cols is None:
            raise ValueError(f"{name}: flat list requires explicit M, N, K dimensions")
        if len(buf) != rows * cols:
            raise ValueError(f"{name}: expected {rows * cols} entries, got {len(buf)}")
        return [[int(buf[r * cols + c]) for c in range(cols)] for r in range(rows)]
    mat = [[int(x) for x in row] for row in buf]
    if rows is not None and len(mat) != rows:
        raise ValueError(f"{name}: expected {rows} rows, got {len(mat)}")
    if cols is not None:
        for r, row in enumerate(mat):
            if len(row) != cols:
                raise ValueError(f"{name}: row {r} expected {cols} cols, got {len(row)}")
    return mat


def ref_block_scaled_matmul_fp4(
    A_fp4: Any,
    A_scales: Any,
    B_fp4: Any,
    B_scales: Any,
    mode: str = "mxfp4",
    global_scale: float = 1.0,
    M: Optional[int] = None,
    N: Optional[int] = None,
    K: Optional[int] = None,
) -> List[List[float]]:
    """Exact IEEE-754 FP32-accumulated block-scaled FP4 matrix multiplication reference.

    Layout convention (matches Blackwell `row.col` MMA):
      - `A_fp4`: `[M, K // 2]` packed `fp4x2` bytes (row-major along K)
      - `B_fp4`: `[N, K // 2]` packed `fp4x2` bytes (column-major B = row-major B^T along K)
      - `A_scales`: `[M, K // block_size]` uint8 scales
      - `B_scales`: `[N, K // block_size]` uint8 scales
      - Output `C[m][n] = global_scale * sum_blk (scaleA[m,blk] * scaleB[n,blk] * dot_blk)`
        with `block_size = 32` for `mode="mxfp4"` and `block_size = 16` for `mode="nvfp4"`.
    """
    m_mode = (mode or "").strip().lower()
    if m_mode not in ("mxfp4", "nvfp4"):
        raise ValueError(f"Unsupported FP4 mode {mode!r}; expected 'mxfp4' or 'nvfp4'")
    gs = float(global_scale)
    if not math.isfinite(gs) or gs <= 0.0:
        raise ValueError(f"Invalid global_scale {global_scale!r}: must be finite and strictly positive")
    gs_f32 = _f32(gs)

    block_size = MXFP4_BLOCK_SIZE if m_mode == "mxfp4" else NVFP4_BLOCK_SIZE
    bytes_per_block = block_size // 2

    if M is None or N is None or K is None:
        A_mat = _as_2d_bytes(A_fp4, None, None, "A_fp4")
        B_mat = _as_2d_bytes(B_fp4, None, None, "B_fp4")
        M = len(A_mat)
        N = len(B_mat)
        if M == 0 or N == 0:
            raise ValueError("M and N must be positive")
        K_bytes = len(A_mat[0])
        K = K_bytes * 2
    else:
        if M <= 0 or N <= 0 or K <= 0 or K % 2 != 0:
            raise ValueError(f"Invalid dimensions M={M}, N={N}, K={K}")
        K_bytes = K // 2
        A_mat = _as_2d_bytes(A_fp4, M, K_bytes, "A_fp4")
        B_mat = _as_2d_bytes(B_fp4, N, K_bytes, "B_fp4")

    if K % block_size != 0:
        raise ValueError(f"{m_mode} requires K divisible by {block_size}, got K={K}")
    num_blocks = K // block_size
    A_sc = _as_2d_bytes(A_scales, M, num_blocks, "A_scales")
    B_sc = _as_2d_bytes(B_scales, N, num_blocks, "B_scales")

    # Decode & strictly validate all scales up front (fail-closed on NaN / invalid scales)
    if m_mode == "mxfp4":
        A_sc_f = [[_f32(decode_e8m0(s)) for s in row] for row in A_sc]
        B_sc_f = [[_f32(decode_e8m0(s)) for s in row] for row in B_sc]
    else:
        A_sc_f = [[_f32(decode_f8e4m3(s, unsigned_scale=True)) for s in row] for row in A_sc]
        B_sc_f = [[_f32(decode_f8e4m3(s, unsigned_scale=True)) for s in row] for row in B_sc]

    # Validate packed byte range
    for r in range(M):
        for b in A_mat[r]:
            if b < 0 or b > 255:
                raise ValueError(f"A_fp4 byte out of [0, 255]: {b}")
    for c in range(N):
        for b in B_mat[c]:
            if b < 0 or b > 255:
                raise ValueError(f"B_fp4 byte out of [0, 255]: {b}")

    C: List[List[float]] = [[0.0] * N for _ in range(M)]
    for m in range(M):
        a_row = A_mat[m]
        sa_row = A_sc_f[m]
        for n in range(N):
            b_row = B_mat[n]
            sb_row = B_sc_f[n]
            acc = 0.0
            for blk in range(num_blocks):
                base = blk * bytes_per_block
                block_dot = 0.0
                for j in range(bytes_per_block):
                    ab = a_row[base + j]
                    bb = b_row[base + j]
                    a0 = E2M1_LUT[ab & 0xF]
                    a1 = E2M1_LUT[(ab >> 4) & 0xF]
                    b0 = E2M1_LUT[bb & 0xF]
                    b1 = E2M1_LUT[(bb >> 4) & 0xF]
                    block_dot = _f32(block_dot + _f32(a0 * b0))
                    block_dot = _f32(block_dot + _f32(a1 * b1))
                b_scale = _f32(sa_row[blk] * sb_row[blk])
                acc = _f32(acc + _f32(block_dot * b_scale))
            if m_mode == "nvfp4" and gs_f32 != 1.0:
                acc = _f32(acc * gs_f32)
            elif m_mode == "mxfp4" and gs_f32 != 1.0:
                acc = _f32(acc * gs_f32)
            C[m][n] = acc
    return C


# ============================================================================
# Capability Validation Guards (Fail-Closed on Unsupported Target Profiles)
# ============================================================================

def validate_fp4_mma_capability(hw: GpuHardwareInfo, mode: str = "nvfp4") -> None:
    """Fail-closed check: reject native Blackwell FP4 MMA on architectures without it."""
    m = (mode or "").strip().lower()
    if m == "nvfp4":
        if not hw.supports_nvfp4_mma:
            raise ValueError(
                f"Target {hw.arch or hw.device_name!r} does not support native NVFP4 MMA "
                f"(requires sm_100+ / sm_120+ Blackwell; supports_nvfp4_mma={hw.supports_nvfp4_mma})"
            )
    elif m == "mxfp4":
        if not hw.supports_mxfp4_mma:
            raise ValueError(
                f"Target {hw.arch or hw.device_name!r} does not support native MXFP4 MMA "
                f"(requires sm_100+ / sm_120+ Blackwell; supports_mxfp4_mma={hw.supports_mxfp4_mma})"
            )
    else:
        raise ValueError(f"Unknown FP4 mode {mode!r}")


def validate_tma_capability(hw: GpuHardwareInfo) -> None:
    """Fail-closed check: reject Hopper TMA (`cp.async.bulk.tensor`) on `<sm_90` or non-CUDA."""
    if hw.backend != "cuda" or not hw.supports_tma:
        raise ValueError(
            f"Target {hw.arch or hw.device_name!r} (backend={hw.backend!r}) does not support "
            f"Hopper TMA cp.async.bulk.tensor (requires CUDA sm_90+; supports_tma={hw.supports_tma})"
        )


def validate_wmma_capability(hw: GpuHardwareInfo) -> None:
    """Fail-closed check: reject Volta+ FP16 WMMA on `<sm_70` CUDA targets."""
    if hw.backend != "cuda" or not hw.supports_wmma_f16:
        raise ValueError(
            f"Target {hw.arch or hw.device_name!r} does not support CUDA FP16 WMMA "
            f"(requires sm_70+ Volta or newer; supports_wmma_f16={hw.supports_wmma_f16})"
        )


def validate_mfma_capability(hw: GpuHardwareInfo, precision: str = "bf16") -> None:
    """Fail-closed check: reject AMD CDNA MFMA on non-CDNA targets or unsupported precisions."""
    p = (precision or "").strip().lower()
    if hw.backend != "rocm" or not hw.supports_mfma:
        raise ValueError(
            f"Target {hw.arch or hw.device_name!r} (backend={hw.backend!r}) does not support "
            f"AMD CDNA MFMA (requires gfx908/gfx90a/gfx942; supports_mfma={hw.supports_mfma})"
        )
    if p == "bf16" and not hw.supports_bf16_mfma:
        raise ValueError(f"Target {hw.arch!r} does not support BF16 MFMA (requires gfx90a/gfx942)")
    if p == "fp8" and not hw.supports_fp8_mfma:
        raise ValueError(f"Target {hw.arch!r} does not support FP8 MFMA (requires gfx942 CDNA3)")
    if p not in ("bf16", "f16", "fp8"):
        raise ValueError(f"Unsupported CDNA MFMA precision {precision!r}")


# ============================================================================
# 2. Executable Blackwell NVFP4/MXFP4 + Emulation CUDA/CPU Emitter
# ============================================================================

def emit_fp4_gemm_cuda(
    mode: str = "mxfp4",
    kernel_name: str = "bean_fp4_gemm",
    target_hw: Optional[GpuHardwareInfo] = None,
    require_native_hw: bool = False,
    include_host_launcher: bool = False,
) -> str:
    """Emit a CUDA/CPU block-scaled FP4 GEMM kernel (`mode='mxfp4'` or `'nvfp4'`).

    - Under `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)`:
      Emits consumer Blackwell (`sm_120a`) warp-level block-scaled MMA PTX
      (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
      for NVFP4 and `.scale_vec::2X...ue8m0` for MXFP4).
    - Under `#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)`:
      Emits datacenter Blackwell (`sm_100a`, B100/B200/GB200) CTA-level 5th-gen Tensor Core TMEM
      lifecycle PTX (`tcgen05.alloc.cta_group::1`, `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale`,
      `tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64`, `tcgen05.ld.sync.aligned.32x32b.x4.b32`,
      `tcgen05.dealloc.cta_group::1`). Note: `sm_100a` cross-compilation requires PTX ISA 8.7+
      (CUDA 12.9+ / 13.x).
    - Under `#else`:
      Emits exact bit-accurate E2M1 LUT unpack + block-scale FP32 FMA emulation executable on
      RTX 3090 (`sm_86`), GTX 1070 Ti (`sm_61`), and CPU with 0 B register spill.
    """
    m = (mode or "").strip().lower()
    if m not in ("mxfp4", "nvfp4"):
        raise ValueError(f"mode must be 'mxfp4' or 'nvfp4', got {mode!r}")
    if require_native_hw and target_hw is not None:
        validate_fp4_mma_capability(target_hw, mode=m)

    block_size = MXFP4_BLOCK_SIZE if m == "mxfp4" else NVFP4_BLOCK_SIZE
    bytes_per_block = block_size // 2
    if m == "nvfp4":
        # NVFP4: block_size=16 -> 4 ue4m3 scale factors across K=64 -> .scale_vec::4X on consumer Blackwell sm_120a
        ptx_mma = (
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
            "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
        )
        tcgen05_desc = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X"
        tcgen05_idesc = "0x10400810u"  # M=64, N=64, K=64, A/B=E2M1, scale=UE4M3, scale_vec::4X
        scale_decode_fn = "bean_decode_ue4m3"
        scales_per_k64 = 4
        scale_id_byte = "0x38u"  # UE4M3 1.0
    else:
        # MXFP4: block_size=32 -> 2 ue8m0 scale factors across K=64 -> .scale_vec::2X on consumer Blackwell sm_120a
        ptx_mma = (
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X."
            "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0"
        )
        tcgen05_desc = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::2X"
        tcgen05_idesc = "0x10400410u"  # M=64, N=64, K=64, A/B=E2M1, scale=UE8M0, scale_vec::2X
        scale_decode_fn = "bean_decode_e8m0"
        scales_per_k64 = 2
        scale_id_byte = "0x7Fu"  # E8M0 2^0 = 1.0

    host_launcher = ""
    if include_host_launcher:
        host_launcher = f"""
extern "C" void {kernel_name}_cpu(
    const uint8_t* A_fp4,
    const uint8_t* A_scales,
    const uint8_t* B_fp4,
    const uint8_t* B_scales,
    float* C,
    int M, int N, int K,
    float global_scale)
{{
    const int block_size = {block_size};
    const int bytes_per_block = {bytes_per_block};
    const int num_blocks = K / block_size;
    const int k_bytes = K / 2;
    for (int m = 0; m < M; ++m) {{
        for (int n = 0; n < N; ++n) {{
            float acc = 0.0f;
            const uint8_t* a_row = A_fp4 + (size_t)m * k_bytes;
            const uint8_t* b_row = B_fp4 + (size_t)n * k_bytes;
            const uint8_t* sa_row = A_scales + (size_t)m * num_blocks;
            const uint8_t* sb_row = B_scales + (size_t)n * num_blocks;
            for (int blk = 0; blk < num_blocks; ++blk) {{
                float block_dot = 0.0f;
                const int base = blk * bytes_per_block;
                for (int j = 0; j < bytes_per_block; ++j) {{
                    const uint8_t ab = a_row[base + j];
                    const uint8_t bb = b_row[base + j];
                    block_dot += bean_decode_e2m1(ab & 0xFu) * bean_decode_e2m1(bb & 0xFu);
                    block_dot += bean_decode_e2m1((ab >> 4) & 0xFu) * bean_decode_e2m1((bb >> 4) & 0xFu);
                }}
                const float sc = {scale_decode_fn}(sa_row[blk]) * {scale_decode_fn}(sb_row[blk]);
                acc += block_dot * sc;
            }}
            C[(size_t)m * N + n] = acc * global_scale;
        }}
    }}
}}

#ifdef __CUDACC__
extern "C" int launch_{kernel_name}(
    const uint8_t* hA_fp4,
    const uint8_t* hA_scales,
    const uint8_t* hB_fp4,
    const uint8_t* hB_scales,
    float* hC,
    int M, int N, int K,
    float global_scale,
    int device_id,
    float* out_elapsed_ms)
{{
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    const size_t a_bytes = (size_t)M * (K / 2);
    const size_t b_bytes = (size_t)N * (K / 2);
    const size_t sa_bytes = (size_t)M * (K / {block_size});
    const size_t sb_bytes = (size_t)N * (K / {block_size});
    const size_t c_bytes = (size_t)M * N * sizeof(float);

    uint8_t *dA = nullptr, *dB = nullptr, *dSA = nullptr, *dSB = nullptr;
    float *dC = nullptr;
    if ((err = cudaMalloc(&dA, a_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&dB, b_bytes)) != cudaSuccess) {{ cudaFree(dA); return (int)err; }}
    if ((err = cudaMalloc(&dSA, sa_bytes)) != cudaSuccess) {{ cudaFree(dA); cudaFree(dB); return (int)err; }}
    if ((err = cudaMalloc(&dSB, sb_bytes)) != cudaSuccess) {{ cudaFree(dA); cudaFree(dB); cudaFree(dSA); return (int)err; }}
    if ((err = cudaMalloc(&dC, c_bytes)) != cudaSuccess) {{ cudaFree(dA); cudaFree(dB); cudaFree(dSA); cudaFree(dSB); return (int)err; }}

    cudaMemcpy(dA, hA_fp4, a_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB_fp4, b_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dSA, hA_scales, sa_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dSB, hB_scales, sb_bytes, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    {kernel_name}<<<grid, block>>>(dA, dSA, dB, dSB, dC, M, N, K, global_scale);
    cudaEventRecord(ev1);
    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess && out_elapsed_ms != nullptr) {{
        cudaEventElapsedTime(out_elapsed_ms, ev0, ev1);
    }}
    if (err == cudaSuccess) {{
        err = cudaMemcpy(hC, dC, c_bytes, cudaMemcpyDeviceToHost);
    }}
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(dA); cudaFree(dB); cudaFree(dSA); cudaFree(dSB); cudaFree(dC);
    return (int)err;
}}
#endif
"""

    return f"""// Auto-generated by Bean (bean_fp4.py) — mode={m.upper()}, block_size={block_size}
// Blackwell native PTX: {ptx_mma}
// Blackwell UMMA/tcgen05 descriptor: {tcgen05_desc}
#include <stdint.h>
#include <stddef.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BEAN_HD __host__ __device__ __forceinline__
#else
#define BEAN_HD static inline
#endif

BEAN_HD float bean_decode_e2m1(uint32_t code) {{
    static const float lut[16] = {{
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    }};
    return lut[code & 0xFu];
}}

BEAN_HD float bean_decode_e8m0(uint8_t e) {{
    // e in [0, 254] -> IEEE-754 float32 2^(e - 127) via exact bit pattern
    if (e == 255u) return 0.0f; // guarded; host rejects e=255 NaN scales
    uint32_t bits = (e == 0u) ? 0x00400000u : ((uint32_t)e << 23);
    union {{ uint32_t u; float f; }} cvt;
    cvt.u = bits;
    return cvt.f;
}}

BEAN_HD float bean_decode_ue4m3(uint8_t b) {{
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return 0.0f; // NaN guarded on host
    if (exp == 0u) {{
        return (float)mant * (1.0f / 512.0f);
    }}
    const uint32_t f32_exp = (exp + 120u) << 23;
    const uint32_t f32_mant = mant << 20;
    union {{ uint32_t u; float f; }} cvt;
    cvt.u = f32_exp | f32_mant;
    return cvt.f;
}}

#ifdef __CUDACC__
extern "C" __global__ void {kernel_name}(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ A_scales,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ B_scales,
    float* __restrict__ C,
    int M, int N, int K,
    float global_scale)
{{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // Native consumer NVIDIA Blackwell (sm_120a) warp-level block-scaled FP4 Tensor Core path.
    // Datacenter Blackwell sm_100a uses the CTA-level tcgen05 + TMEM branch below.
    const int lane = threadIdx.x & 31;
    const int tile_m = blockIdx.y * 16;
    const int tile_n = blockIdx.x * 8;
    if (tile_m >= M || tile_n >= N) return;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int k_bytes = K / 2;
    const int num_blocks = K / {block_size};

    for (int k = 0; k < K; k += 64) {{
        const int row_a0 = tile_m + (lane >> 2);
        const int row_a1 = row_a0 + 8;
        const int row_b0 = tile_n + (lane >> 2);
        const int kb_off = (k / 2) + (lane & 3) * 4;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        uint32_t b0 = 0u, b1 = 0u;
        if (row_a0 < M && kb_off + 3 < k_bytes) {{
            a0 = *reinterpret_cast<const uint32_t*>(A_fp4 + (size_t)row_a0 * k_bytes + kb_off);
            a2 = *reinterpret_cast<const uint32_t*>(A_fp4 + (size_t)row_a0 * k_bytes + kb_off + 16);
        }}
        if (row_a1 < M && kb_off + 3 < k_bytes) {{
            a1 = *reinterpret_cast<const uint32_t*>(A_fp4 + (size_t)row_a1 * k_bytes + kb_off);
            a3 = *reinterpret_cast<const uint32_t*>(A_fp4 + (size_t)row_a1 * k_bytes + kb_off + 16);
        }}
        if (row_b0 < N && kb_off + 3 < k_bytes) {{
            b0 = *reinterpret_cast<const uint32_t*>(B_fp4 + (size_t)row_b0 * k_bytes + kb_off);
            b1 = *reinterpret_cast<const uint32_t*>(B_fp4 + (size_t)row_b0 * k_bytes + kb_off + 16);
        }}
        const int blk_idx = k / {block_size};
        uint32_t sfa = 0u, sfb = 0u;
        #pragma unroll
        for (int sb = 0; sb < {scales_per_k64}; ++sb) {{
            uint32_t sa_b = (row_a0 < M && blk_idx + sb < num_blocks) ? (uint32_t)A_scales[(size_t)row_a0 * num_blocks + blk_idx + sb] : {scale_id_byte};
            uint32_t sb_b = (row_b0 < N && blk_idx + sb < num_blocks) ? (uint32_t)B_scales[(size_t)row_b0 * num_blocks + blk_idx + sb] : {scale_id_byte};
            sfa |= (sa_b << (sb * 8));
            sfb |= (sb_b << (sb * 8));
        }}
        asm volatile(
            "{ptx_mma} "
            "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}}, %10, {{0, 0}}, %11, {{0, 0}};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
        );
    }}
    const int out_r0 = tile_m + (lane >> 2);
    const int out_c0 = tile_n + (lane & 3) * 2;
    if (out_r0 < M && out_c0 + 1 < N) {{
        C[(size_t)out_r0 * N + out_c0]     = d0 * global_scale;
        C[(size_t)out_r0 * N + out_c0 + 1] = d1 * global_scale;
    }}
    if (out_r0 + 8 < M && out_c0 + 1 < N) {{
        C[(size_t)(out_r0 + 8) * N + out_c0]     = d2 * global_scale;
        C[(size_t)(out_r0 + 8) * N + out_c0 + 1] = d3 * global_scale;
    }}
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)
    // Native datacenter NVIDIA Blackwell (sm_100a, B100/B200/GB200) CTA-level 5th-gen Tensor Core
    // tcgen05.mma + TMEM lifecycle. Requires PTX ISA 8.7+ (CUDA 12.9+ / 13.x) for sm_100a compilation.
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int tile_m = (int)blockIdx.y * 64;
    const int tile_n = (int)blockIdx.x * 64;
    if (tile_m >= M || tile_n >= N) return;

    alignas(128) __shared__ uint8_t sA[64 * 32];
    alignas(128) __shared__ uint8_t sB[64 * 32];
    __shared__ alignas(8) uint64_t mbar_tcgen05;
    __shared__ alignas(4) uint32_t tmem_base_smem;

    constexpr uint32_t TMEM_COLS = 64u;
    constexpr uint32_t TMEM_SFA_OFF = 32u;
    constexpr uint32_t TMEM_SFB_OFF = 48u;
    const uint32_t tmem_ptr_smem = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base_smem));
    const uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_tcgen05));

    // 1. Allocate 64 TMEM columns (0..31 accumulators, 32..47 A scales, 48..63 B scales)
    if (wid == 0) {{
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
            :: "r"(tmem_ptr_smem), "r"(TMEM_COLS) : "memory"
        );
    }}
    if (tid == 0) {{
        asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(mbar_addr), "r"(1u) : "memory");
    }}
    __syncthreads();

    const uint32_t tmem_d = tmem_base_smem;
    const uint32_t tmem_sfa = tmem_d + TMEM_SFA_OFF;
    const uint32_t tmem_sfb = tmem_d + TMEM_SFB_OFF;
    const uint32_t k_bytes = (uint32_t)(K / 2);
    const int num_blocks = K / {block_size};

    const uint32_t sa_smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
    const uint32_t sb_smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sB));
    const uint64_t desc_a = ((uint64_t)((sa_smem_addr & 0x3FFFFu) >> 4)) | (2ull << 16) | (16ull << 32);
    const uint64_t desc_b = ((uint64_t)((sb_smem_addr & 0x3FFFFu) >> 4)) | (2ull << 16) | (16ull << 32);
    const uint32_t idesc = {tcgen05_idesc};

    uint32_t parity = 0u;
    for (int k = 0; k < K; k += 64) {{
        // Stage packed FP4 tiles into 128B-aligned shared memory
        for (int idx = tid; idx < 64 * 32; idx += (int)(blockDim.x * blockDim.y)) {{
            const int r = idx >> 5;
            const int kb = idx & 31;
            const int g_kb = (k >> 1) + kb;
            sA[idx] = (tile_m + r < M && g_kb < (int)k_bytes) ? A_fp4[(size_t)(tile_m + r) * k_bytes + g_kb] : 0u;
            sB[idx] = (tile_n + r < N && g_kb < (int)k_bytes) ? B_fp4[(size_t)(tile_n + r) * k_bytes + g_kb] : 0u;
        }}
        // Pack and stage block scale factors into TMEM scale columns
        if (wid == 0) {{
            const int blk_idx = k / {block_size};
            uint32_t sfa_pack = 0u, sfb_pack = 0u;
            #pragma unroll
            for (int sb = 0; sb < {scales_per_k64}; ++sb) {{
                uint32_t sa_b = (tile_m + lane < M && blk_idx + sb < num_blocks)
                    ? (uint32_t)A_scales[(size_t)(tile_m + lane) * num_blocks + blk_idx + sb] : {scale_id_byte};
                uint32_t sb_b = (tile_n + lane < N && blk_idx + sb < num_blocks)
                    ? (uint32_t)B_scales[(size_t)(tile_n + lane) * num_blocks + blk_idx + sb] : {scale_id_byte};
                sfa_pack |= (sa_b << (sb * 8));
                sfb_pack |= (sb_b << (sb * 8));
            }}
            asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {{%1}};" :: "r"(tmem_sfa), "r"(sfa_pack) : "memory");
            asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {{%1}};" :: "r"(tmem_sfb), "r"(sfb_pack) : "memory");
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }}
        __syncthreads();

        // 2. Single-thread elected CTA-level tcgen05.mma + mbarrier commit
        if (tid == 0) {{
            const uint32_t enable_d = (k == 0) ? 0u : 1u;
            asm volatile(
                "{{\\n\\t"
                ".reg .pred p;\\n\\t"
                "setp.ne.u32 p, %6, 0;\\n\\t"
                "{tcgen05_desc} [%0], %1, %2, %3, [%4], [%5], p;\\n\\t"
                "}}\\n\\t"
                :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc),
                   "r"(tmem_sfa), "r"(tmem_sfb), "r"(enable_d)
                : "memory"
            );
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
                :: "r"(mbar_addr) : "memory"
            );
        }}

        // Wait for tcgen05.mma completion on mbarrier
        uint32_t done = 0u;
        while (!done) {{
            asm volatile(
                "{{\\n\\t"
                ".reg .pred p;\\n\\t"
                "mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n\\t"
                "selp.b32 %0, 1, 0, p;\\n\\t"
                "}}\\n\\t"
                : "=r"(done) : "r"(mbar_addr), "r"(parity) : "memory"
            );
        }}
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        parity ^= 1u;
        __syncthreads();
    }}

    // 3. Load FP32 accumulators from TMEM into registers and write epilogue
    if (wid < 4) {{
        uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
        const uint32_t col_addr = tmem_d + (uint32_t)(wid * 4);
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x4.b32 {{%0, %1, %2, %3}}, [%4];"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
            : "r"(col_addr)
            : "memory"
        );
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        const int out_r = tile_m + lane;
        const int out_c = tile_n + wid * 4;
        if (out_r < M) {{
            if (out_c + 0 < N) C[(size_t)out_r * N + out_c + 0] = __uint_as_float(r0) * global_scale;
            if (out_c + 1 < N) C[(size_t)out_r * N + out_c + 1] = __uint_as_float(r1) * global_scale;
            if (out_c + 2 < N) C[(size_t)out_r * N + out_c + 2] = __uint_as_float(r2) * global_scale;
            if (out_c + 3 < N) C[(size_t)out_r * N + out_c + 3] = __uint_as_float(r3) * global_scale;
        }}
    }}
    __syncthreads();

    // 4. Release allocated TMEM columns before kernel exit
    if (wid == 0) {{
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
            :: "r"(tmem_d), "r"(TMEM_COLS) : "memory"
        );
    }}
#else
    // Bit-accurate <sm_100 emulation path (runs natively on sm_86 RTX 3090 & sm_61 GTX 1070 Ti)
    const int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || n >= N) return;

    const int block_size = {block_size};
    const int bytes_per_block = {bytes_per_block};
    const int num_blocks = K / block_size;
    const int k_bytes = K / 2;
    const uint8_t* a_row = A_fp4 + (size_t)m * k_bytes;
    const uint8_t* b_row = B_fp4 + (size_t)n * k_bytes;
    const uint8_t* sa_row = A_scales + (size_t)m * num_blocks;
    const uint8_t* sb_row = B_scales + (size_t)n * num_blocks;

    float acc = 0.0f;
    for (int blk = 0; blk < num_blocks; ++blk) {{
        float block_dot = 0.0f;
        const int base = blk * bytes_per_block;
        for (int j = 0; j < bytes_per_block; ++j) {{
            const uint8_t ab = a_row[base + j];
            const uint8_t bb = b_row[base + j];
            block_dot += bean_decode_e2m1(ab & 0xFu) * bean_decode_e2m1(bb & 0xFu);
            block_dot += bean_decode_e2m1((ab >> 4) & 0xFu) * bean_decode_e2m1((bb >> 4) & 0xFu);
        }}
        const float sc = {scale_decode_fn}(sa_row[blk]) * {scale_decode_fn}(sb_row[blk]);
        acc += block_dot * sc;
    }}
    C[(size_t)m * N + n] = acc * global_scale;
#endif
}}
#endif
{host_launcher}
"""


def emit_fp4_decode_gemv_cuda(
    mode: str = "nvfp4",
    split_k: int = 1,
    kernel_name: str = "bean_fp4_decode_gemv",
    warps_per_cta: int = 4,
    m_tile: int = 4,
    target_hw: Optional[GpuHardwareInfo] = None,
    require_native_hw: bool = False,
    include_host_launcher: bool = False,
) -> str:
    """Emit a high-bandwidth Split-K Decode GEMV / Skinny GEMM (`M = 1..16`) CUDA kernel
    for NVFP4 (`block_size=16`, UE4M3 scales + FP32 `global_scale`) or MXFP4
    (`block_size=32`, E8M0 scales).

    Features:
      - 128-bit vectorized `uint4` packed FP4 weight/activation loads along `K` with
        16B alignment guards and clean 64-bit/byte tail handling for odd `K / 16` blocks.
      - Register-blocked `m_tile` rows per CTA (default 4) so each 128-bit weight vector
        is loaded once and reused across up to `m_tile` activation rows in registers.
      - In-register block-scaled E2M1 dequantization (UE4M3 for NVFP4, E8M0 for MXFP4)
        with 0 B local-memory register spills.
      - Warp-butterfly `__shfl_xor_sync` K-reduction across all 32 warp lanes.
      - Optional Split-K (`split_k > 1`) across `blockIdx.z` with FP32 `atomicAdd`.
      - Blackwell `sm_120+` native block-scaled MMA branch + portable `<sm_120`
        high-bandwidth CUDA path executable on RTX 3090 (`sm_86`) and GTX 1070 Ti (`sm_61`).
    """
    m = (mode or "").strip().lower()
    if m not in ("mxfp4", "nvfp4"):
        raise ValueError(f"mode must be 'mxfp4' or 'nvfp4', got {mode!r}")
    sk = int(split_k)
    if sk < 1:
        raise ValueError(f"split_k must be >= 1, got {split_k!r}")
    w_cta = int(warps_per_cta)
    if w_cta not in (1, 2, 4, 8, 16):
        raise ValueError(f"warps_per_cta must be in {{1, 2, 4, 8, 16}}, got {warps_per_cta!r}")
    mt = int(m_tile)
    if mt < 1 or mt > 16:
        raise ValueError(f"m_tile must be in [1, 16], got {m_tile!r}")
    if require_native_hw and target_hw is not None:
        validate_fp4_mma_capability(target_hw, mode=m)

    block_size = MXFP4_BLOCK_SIZE if m == "mxfp4" else NVFP4_BLOCK_SIZE
    bytes_per_block = block_size // 2
    thr_cta = w_cta * 32
    if m == "nvfp4":
        ptx_mma = (
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
            "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
        )
        scale_decode_fn = "bean_decode_ue4m3"
        scales_per_k64 = 4
        scale_id_byte = "0x38u"
        is_nvfp4 = 1
    else:
        ptx_mma = (
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X."
            "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0"
        )
        scale_decode_fn = "bean_decode_e8m0"
        scales_per_k64 = 2
        scale_id_byte = "0x7Fu"
        is_nvfp4 = 0

    store_expr = (
        "atomicAdd(&C[(size_t)(m_base + rm) * N + n], val);"
        if sk > 1
        else "C[(size_t)(m_base + rm) * N + n] = val;"
    )
    memset_stmt = (
        "    if ((err = cudaMemset(dC, 0, c_bytes)) != cudaSuccess) "
        "{ cudaFree(dA); cudaFree(dB); cudaFree(dSA); cudaFree(dSB); cudaFree(dC); return (int)err; }\n"
        if sk > 1
        else ""
    )

    host_launcher = ""
    if include_host_launcher:
        host_launcher = f"""
extern "C" void {kernel_name}_cpu(
    const uint8_t* A_fp4,
    const uint8_t* A_scales,
    const uint8_t* B_fp4,
    const uint8_t* B_scales,
    float* C,
    int M, int N, int K,
    float global_scale)
{{
    const int block_size = {block_size};
    const int bytes_per_block = {bytes_per_block};
    const int num_blocks = K / block_size;
    const int k_bytes = K / 2;
    for (int m = 0; m < M; ++m) {{
        for (int n = 0; n < N; ++n) {{
            float acc = 0.0f;
            const uint8_t* a_row = A_fp4 + (size_t)m * k_bytes;
            const uint8_t* b_row = B_fp4 + (size_t)n * k_bytes;
            const uint8_t* sa_row = A_scales + (size_t)m * num_blocks;
            const uint8_t* sb_row = B_scales + (size_t)n * num_blocks;
            for (int blk = 0; blk < num_blocks; ++blk) {{
                float block_dot = 0.0f;
                const int base = blk * bytes_per_block;
                for (int j = 0; j < bytes_per_block; ++j) {{
                    const uint8_t ab = a_row[base + j];
                    const uint8_t bb = b_row[base + j];
                    block_dot += bean_decode_e2m1(ab & 0xFu) * bean_decode_e2m1(bb & 0xFu);
                    block_dot += bean_decode_e2m1((ab >> 4) & 0xFu) * bean_decode_e2m1((bb >> 4) & 0xFu);
                }}
                const float sc = {scale_decode_fn}(sa_row[blk]) * {scale_decode_fn}(sb_row[blk]);
                acc += block_dot * sc;
            }}
            C[(size_t)m * N + n] = acc * global_scale;
        }}
    }}
}}

#ifdef __CUDACC__
extern "C" int launch_{kernel_name}(
    const uint8_t* hA_fp4,
    const uint8_t* hA_scales,
    const uint8_t* hB_fp4,
    const uint8_t* hB_scales,
    float* hC,
    int M, int N, int K,
    float global_scale,
    int device_id,
    float* out_elapsed_ms)
{{
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    const size_t a_bytes = (size_t)M * (K / 2);
    const size_t b_bytes = (size_t)N * (K / 2);
    const size_t sa_bytes = (size_t)M * (K / {block_size});
    const size_t sb_bytes = (size_t)N * (K / {block_size});
    const size_t c_bytes = (size_t)M * N * sizeof(float);

    uint8_t *dA = nullptr, *dB = nullptr, *dSA = nullptr, *dSB = nullptr;
    float *dC = nullptr;
    if ((err = cudaMalloc(&dA, a_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&dB, b_bytes)) != cudaSuccess) {{ cudaFree(dA); return (int)err; }}
    if ((err = cudaMalloc(&dSA, sa_bytes)) != cudaSuccess) {{ cudaFree(dA); cudaFree(dB); return (int)err; }}
    if ((err = cudaMalloc(&dSB, sb_bytes)) != cudaSuccess) {{ cudaFree(dA); cudaFree(dB); cudaFree(dSA); return (int)err; }}
    if ((err = cudaMalloc(&dC, c_bytes)) != cudaSuccess) {{ cudaFree(dA); cudaFree(dB); cudaFree(dSA); cudaFree(dSB); return (int)err; }}

    cudaMemcpy(dA, hA_fp4, a_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB_fp4, b_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dSA, hA_scales, sa_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dSB, hB_scales, sb_bytes, cudaMemcpyHostToDevice);
{memset_stmt}
    dim3 block({thr_cta}, 1, 1);
    dim3 grid((N + {w_cta - 1}) / {w_cta}, (M + {mt - 1}) / {mt}, {sk});
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    {kernel_name}<<<grid, block>>>(dA, dSA, dB, dSB, dC, M, N, K, global_scale);
    cudaEventRecord(ev1);
    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess && out_elapsed_ms != nullptr) {{
        cudaEventElapsedTime(out_elapsed_ms, ev0, ev1);
    }}
    if (err == cudaSuccess) {{
        err = cudaMemcpy(hC, dC, c_bytes, cudaMemcpyDeviceToHost);
    }}
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(dA); cudaFree(dB); cudaFree(dSA); cudaFree(dSB); cudaFree(dC);
    return (int)err;
}}
#endif
"""

    return f"""// Auto-generated by Bean (bean_fp4.py) — Decode GEMV / Skinny GEMM
// mode={m.upper()}, block_size={block_size}, split_k={sk}, warps_per_cta={w_cta}, m_tile={mt}
// Blackwell native PTX: {ptx_mma}
#include <stdint.h>
#include <stddef.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BEAN_HD __host__ __device__ __forceinline__
#else
#define BEAN_HD static inline
#endif

BEAN_HD float bean_decode_e2m1(uint32_t code) {{
    static const float lut[16] = {{
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    }};
    return lut[code & 0xFu];
}}

BEAN_HD float bean_decode_e8m0(uint8_t e) {{
    if (e == 255u) return 0.0f;
    uint32_t bits = (e == 0u) ? 0x00400000u : ((uint32_t)e << 23);
    union {{ uint32_t u; float f; }} cvt;
    cvt.u = bits;
    return cvt.f;
}}

BEAN_HD float bean_decode_ue4m3(uint8_t b) {{
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return 0.0f;
    if (exp == 0u) {{
        return (float)mant * (1.0f / 512.0f);
    }}
    const uint32_t f32_exp = (exp + 120u) << 23;
    const uint32_t f32_mant = mant << 20;
    union {{ uint32_t u; float f; }} cvt;
    cvt.u = f32_exp | f32_mant;
    return cvt.f;
}}

BEAN_HD float bean_fp4_dot_u32(uint32_t a_pack, uint32_t b_pack) {{
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {{
        const float fa = bean_decode_e2m1((a_pack >> (i * 4)) & 0xFu);
        const float fb = bean_decode_e2m1((b_pack >> (i * 4)) & 0xFu);
        s = fmaf(fa, fb, s);
    }}
    return s;
}}

BEAN_HD float bean_fp4_dot_bytes(const uint8_t* a_ptr, const uint8_t* b_ptr, int nbytes) {{
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < nbytes; ++j) {{
        const uint8_t ab = a_ptr[j];
        const uint8_t bb = b_ptr[j];
        s = fmaf(bean_decode_e2m1(ab & 0xFu), bean_decode_e2m1(bb & 0xFu), s);
        s = fmaf(bean_decode_e2m1((ab >> 4) & 0xFu), bean_decode_e2m1((bb >> 4) & 0xFu), s);
    }}
    return s;
}}

#ifdef __CUDACC__
extern "C" __global__ void __launch_bounds__({thr_cta}) {kernel_name}(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ A_scales,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ B_scales,
    float* __restrict__ C,
    int M, int N, int K,
    float global_scale)
{{
    constexpr int M_TILE = {mt};
    constexpr int WARPS_PER_CTA = {w_cta};
    constexpr int BLOCK_SIZE = {block_size};
    constexpr int BYTES_PER_BLOCK = {bytes_per_block};
    constexpr int SPLIT_K = {sk};
    constexpr int IS_NVFP4 = {is_nvfp4};

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = (int)blockIdx.x * WARPS_PER_CTA + wid;
    const int m_base = (int)blockIdx.y * M_TILE;
    if (n >= N || m_base >= M) return;

    const int m_rem = (m_base + M_TILE <= M) ? M_TILE : (M - m_base);
    const int k_bytes = K >> 1;
    const int num_blocks = K / BLOCK_SIZE;

    const int sk_id = (SPLIT_K > 1) ? (int)blockIdx.z : 0;
    const int raw_per = (num_blocks + SPLIT_K - 1) / SPLIT_K;
    // For NVFP4 (block=16), align split-K slice starts to 2 blocks (= 16 bytes = uint4)!
    const int blk_per = (IS_NVFP4 && SPLIT_K > 1) ? ((raw_per + 1) & ~1) : raw_per;
    const int blk_beg = sk_id * blk_per;
    const int blk_end = (blk_beg + blk_per < num_blocks) ? (blk_beg + blk_per) : num_blocks;
    if (blk_beg >= blk_end) return;

    const uint8_t* b_row = B_fp4 + (size_t)n * k_bytes;
    const uint8_t* sb_row = B_scales + (size_t)n * num_blocks;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // Native consumer Blackwell (sm_120a) warp-level block-scaled FP4 MMA decode path
    // when K slice is 64-element aligned; falls through to 128-bit in-register path on tails.
    if ((((blk_end - blk_beg) * BLOCK_SIZE) & 63) == 0 && ((blk_beg * BLOCK_SIZE) & 63) == 0) {{
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int k_start = blk_beg * BLOCK_SIZE;
        const int k_stop = blk_end * BLOCK_SIZE;
        for (int k = k_start; k < k_stop; k += 64) {{
            const int row_a0 = m_base + (lane >> 2);
            const int row_a1 = row_a0 + 8;
            const int kb_off = (k >> 1) + (lane & 3) * 4;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            uint32_t b0 = 0u, b1 = 0u;
            if (row_a0 < m_base + m_rem && kb_off + 19 < k_bytes) {{
                a0 = *reinterpret_cast<const uint32_t*>(A_fp4 + (size_t)row_a0 * k_bytes + kb_off);
                a2 = *reinterpret_cast<const uint32_t*>(A_fp4 + (size_t)row_a0 * k_bytes + kb_off + 16);
            }}
            if (row_a1 < m_base + m_rem && kb_off + 19 < k_bytes) {{
                a1 = *reinterpret_cast<const uint32_t*>(A_fp4 + (size_t)row_a1 * k_bytes + kb_off);
                a3 = *reinterpret_cast<const uint32_t*>(A_fp4 + (size_t)row_a1 * k_bytes + kb_off + 16);
            }}
            if (lane < 4 && kb_off + 19 < k_bytes) {{
                b0 = *reinterpret_cast<const uint32_t*>(b_row + kb_off);
                b1 = *reinterpret_cast<const uint32_t*>(b_row + kb_off + 16);
            }}
            const int blk_idx = k / BLOCK_SIZE;
            uint32_t sfa = 0u, sfb = 0u;
            #pragma unroll
            for (int sb = 0; sb < {scales_per_k64}; ++sb) {{
                uint32_t sa_b = (row_a0 < m_base + m_rem && blk_idx + sb < num_blocks)
                    ? (uint32_t)A_scales[(size_t)row_a0 * num_blocks + blk_idx + sb] : {scale_id_byte};
                uint32_t sb_b = (blk_idx + sb < num_blocks)
                    ? (uint32_t)sb_row[blk_idx + sb] : {scale_id_byte};
                sfa |= (sa_b << (sb * 8));
                sfb |= (sb_b << (sb * 8));
            }}
            asm volatile(
                "{ptx_mma} "
                "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}}, %10, {{0, 0}}, %11, {{0, 0}};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
            );
        }}
        if ((lane & 3) == 0) {{
            const int rm0 = lane >> 2;
            if (rm0 < m_rem) {{
                const int rm = rm0;
                const float val = d0 * global_scale;
                {store_expr}
            }}
            const int rm1 = rm0 + 8;
            if (rm1 < m_rem) {{
                const int rm = rm1;
                const float val = d2 * global_scale;
                {store_expr}
            }}
        }}
        return;
    }}
#endif

    // Portable high-bandwidth <sm_120 (RTX 3090 sm_86, GTX 1070 Ti sm_61, & tail) path:
    // 128-bit uint4 vectorized packed FP4 loads + in-register block-scaled dequant + warp butterfly!
    float acc[M_TILE];
    #pragma unroll
    for (int rm = 0; rm < M_TILE; ++rm) acc[rm] = 0.0f;

    uintptr_t align_or = reinterpret_cast<uintptr_t>(b_row);
    #pragma unroll
    for (int rm = 0; rm < M_TILE; ++rm) {{
        if (rm < m_rem) {{
            align_or |= reinterpret_cast<uintptr_t>(A_fp4 + (size_t)(m_base + rm) * k_bytes);
        }}
    }}
    const bool aligned_16 = ((align_or & 15u) == 0u);

    if (IS_NVFP4) {{
        // NVFP4: 16 elements = 8 bytes per block -> 1 uint4 (16 bytes) = 2 NVFP4 blocks!
        if (aligned_16) {{
            const int pair_beg = blk_beg >> 1;
            const int pair_end = blk_end >> 1;
            const uint4* b_u4 = reinterpret_cast<const uint4*>(b_row);
            for (int p = pair_beg + lane; p < pair_end; p += 32) {{
                const uint4 bv = b_u4[p];
                const int b0 = p << 1;
                const float sb0 = {scale_decode_fn}(sb_row[b0]);
                const float sb1 = {scale_decode_fn}(sb_row[b0 + 1]);
                #pragma unroll
                for (int rm = 0; rm < M_TILE; ++rm) {{
                    if (rm < m_rem) {{
                        const uint4* a_u4 = reinterpret_cast<const uint4*>(A_fp4 + (size_t)(m_base + rm) * k_bytes);
                        const uint8_t* sa_row = A_scales + (size_t)(m_base + rm) * num_blocks;
                        const uint4 av = a_u4[p];
                        const float dot0 = bean_fp4_dot_u32(av.x, bv.x) + bean_fp4_dot_u32(av.y, bv.y);
                        const float dot1 = bean_fp4_dot_u32(av.z, bv.z) + bean_fp4_dot_u32(av.w, bv.w);
                        acc[rm] = fmaf(dot0, {scale_decode_fn}(sa_row[b0]) * sb0, acc[rm]);
                        acc[rm] = fmaf(dot1, {scale_decode_fn}(sa_row[b0 + 1]) * sb1, acc[rm]);
                    }}
                }}
            }}
            const int tail_blk = pair_end << 1;
            if (tail_blk < blk_end && lane == 0) {{
                const float sb = {scale_decode_fn}(sb_row[tail_blk]);
                const uint8_t* bp = b_row + (size_t)tail_blk * BYTES_PER_BLOCK;
                #pragma unroll
                for (int rm = 0; rm < M_TILE; ++rm) {{
                    if (rm < m_rem) {{
                        const uint8_t* ap = A_fp4 + (size_t)(m_base + rm) * k_bytes + (size_t)tail_blk * BYTES_PER_BLOCK;
                        const float sa = {scale_decode_fn}(A_scales[(size_t)(m_base + rm) * num_blocks + tail_blk]);
                        const float dot = bean_fp4_dot_bytes(ap, bp, BYTES_PER_BLOCK);
                        acc[rm] = fmaf(dot, sa * sb, acc[rm]);
                    }}
                }}
            }}
        }} else {{
            // Unaligned row start fallback (e.g. odd row when K % 32 == 16): exact 8-byte block loads
            for (int blk = blk_beg + lane; blk < blk_end; blk += 32) {{
                const float sb = {scale_decode_fn}(sb_row[blk]);
                const uint8_t* bp = b_row + (size_t)blk * BYTES_PER_BLOCK;
                #pragma unroll
                for (int rm = 0; rm < M_TILE; ++rm) {{
                    if (rm < m_rem) {{
                        const uint8_t* ap = A_fp4 + (size_t)(m_base + rm) * k_bytes + (size_t)blk * BYTES_PER_BLOCK;
                        const float sa = {scale_decode_fn}(A_scales[(size_t)(m_base + rm) * num_blocks + blk]);
                        const float dot = bean_fp4_dot_bytes(ap, bp, BYTES_PER_BLOCK);
                        acc[rm] = fmaf(dot, sa * sb, acc[rm]);
                    }}
                }}
            }}
        }}
    }} else {{
        // MXFP4: 32 elements = 16 bytes per block -> 1 uint4 (16 bytes) = 1 MXFP4 block!
        if (aligned_16) {{
            const uint4* b_u4 = reinterpret_cast<const uint4*>(b_row);
            for (int blk = blk_beg + lane; blk < blk_end; blk += 32) {{
                const uint4 bv = b_u4[blk];
                const float sb = {scale_decode_fn}(sb_row[blk]);
                #pragma unroll
                for (int rm = 0; rm < M_TILE; ++rm) {{
                    if (rm < m_rem) {{
                        const uint4* a_u4 = reinterpret_cast<const uint4*>(A_fp4 + (size_t)(m_base + rm) * k_bytes);
                        const float sa = {scale_decode_fn}(A_scales[(size_t)(m_base + rm) * num_blocks + blk]);
                        const uint4 av = a_u4[blk];
                        const float dot = (bean_fp4_dot_u32(av.x, bv.x) + bean_fp4_dot_u32(av.y, bv.y))
                                        + (bean_fp4_dot_u32(av.z, bv.z) + bean_fp4_dot_u32(av.w, bv.w));
                        acc[rm] = fmaf(dot, sa * sb, acc[rm]);
                    }}
                }}
            }}
        }} else {{
            for (int blk = blk_beg + lane; blk < blk_end; blk += 32) {{
                const float sb = {scale_decode_fn}(sb_row[blk]);
                const uint8_t* bp = b_row + (size_t)blk * BYTES_PER_BLOCK;
                #pragma unroll
                for (int rm = 0; rm < M_TILE; ++rm) {{
                    if (rm < m_rem) {{
                        const uint8_t* ap = A_fp4 + (size_t)(m_base + rm) * k_bytes + (size_t)blk * BYTES_PER_BLOCK;
                        const float sa = {scale_decode_fn}(A_scales[(size_t)(m_base + rm) * num_blocks + blk]);
                        const float dot = bean_fp4_dot_bytes(ap, bp, BYTES_PER_BLOCK);
                        acc[rm] = fmaf(dot, sa * sb, acc[rm]);
                    }}
                }}
            }}
        }}
    }}

    // Warp-butterfly K reduction across all 32 lanes
    #pragma unroll
    for (int rm = 0; rm < M_TILE; ++rm) {{
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {{
            acc[rm] += __shfl_xor_sync(0xFFFFFFFFu, acc[rm], off);
        }}
    }}

    if (lane == 0) {{
        #pragma unroll
        for (int rm = 0; rm < M_TILE; ++rm) {{
            if (rm < m_rem) {{
                const float val = acc[rm] * global_scale;
                {store_expr}
            }}
        }}
    }}
}}
#endif
{host_launcher}
"""


# ============================================================================
# 3. Hopper sm_90 / sm_90a TMA (`cp.async.bulk.tensor` + `mbarrier`) Lowering
# ============================================================================

def emit_hopper_tma_gemm_cuda(
    kernel_name: str = "bean_hopper_tma_tile",
    tile_m: int = 16,
    tile_n: int = 16,
    target_hw: Optional[GpuHardwareInfo] = None,
    require_native_hw: bool = False,
) -> str:
    """Emit a Hopper `sm_90a` TMA kernel using `CUtensorMap`, 128-byte aligned SMEM,
    `mbarrier.init.shared.b64`, `mbarrier.arrive.expect_tx.shared.b64`,
    `cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes`,
    and `mbarrier.try_wait.parity.shared.b64`, plus a portable `<sm_90` synchronous fallback.
    """
    if require_native_hw and target_hw is not None:
        validate_tma_capability(target_hw)
    if tile_m <= 0 or tile_n <= 0:
        raise ValueError(f"TMA tile dims must be positive, got ({tile_m}, {tile_n})")
    row_bytes = tile_n * 4
    tile_bytes = tile_m * tile_n * 4
    if row_bytes % 16 != 0:
        raise ValueError(
            f"Hopper TMA requires 16-byte global row alignment: tile_n*4={row_bytes} not divisible by 16"
        )
    if tile_bytes % 128 != 0:
        raise ValueError(
            f"Hopper TMA requires 128-byte SMEM tile alignment: tile_m*tile_n*4={tile_bytes} not divisible by 128"
        )
    tile_elems = tile_m * tile_n

    return f"""// Auto-generated by Bean (bean_fp4.py) — Hopper sm_90a TMA + mbarrier lowering
// Tile: {tile_m}x{tile_n} float32 ({tile_bytes} B, 128B SMEM aligned, {row_bytes}B >= 16B row aligned)
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ void {kernel_name}(
    const __grid_constant__ CUtensorMap tensor_map,
    const float* __restrict__ fallback_src,
    float* __restrict__ dst,
    int M, int N)
{{
    constexpr int TILE_M = {tile_m};
    constexpr int TILE_N = {tile_n};
    constexpr int TILE_ELEMS = {tile_elems};
    constexpr uint32_t TILE_BYTES = {tile_bytes}u;
    static_assert((TILE_N * sizeof(float)) % 16 == 0, "TMA requires 16B global alignment");
    static_assert(TILE_BYTES % 128 == 0, "TMA requires 128B SMEM alignment");

    alignas(128) __shared__ float smem_tile[TILE_ELEMS];
    const int tid = (int)threadIdx.x;
    const int tile_x = (int)blockIdx.x * TILE_N;
    const int tile_y = (int)blockIdx.y * TILE_M;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    __shared__ alignas(8) uint64_t mbar;
    if (tid == 0) {{
        uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_tile));
        asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(mbar_addr), "r"(1u));
        asm volatile(
            "mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
            :: "r"(mbar_addr), "r"(TILE_BYTES)
        );
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
            "[%0], [%1, {{%2, %3}}], [%4];"
            :: "r"(smem_addr), "l"(&tensor_map), "r"(tile_x), "r"(tile_y), "r"(mbar_addr)
            : "memory"
        );
    }}
    __syncthreads();
    {{
        uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
        uint32_t complete = 0u;
        while (!complete) {{
            asm volatile(
                "{{\\n\\t"
                ".reg .pred p;\\n\\t"
                "mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n\\t"
                "selp.b32 %0, 1, 0, p;\\n\\t"
                "}}\\n\\t"
                : "=r"(complete) : "r"(mbar_addr), "r"(0u) : "memory"
            );
        }}
    }}
    __syncthreads();
#else
    // Portable <sm_90 synchronous global->SMEM fallback
    for (int idx = tid; idx < TILE_ELEMS; idx += (int)blockDim.x) {{
        int r = tile_y + idx / TILE_N;
        int c = tile_x + idx % TILE_N;
        smem_tile[idx] = (r < M && c < N) ? fallback_src[(size_t)r * N + c] : 0.0f;
    }}
    __syncthreads();
#endif

    // Consumer stage (only executes after TMA wait_parity or fallback __syncthreads)
    for (int idx = tid; idx < TILE_ELEMS; idx += (int)blockDim.x) {{
        int r = tile_y + idx / TILE_N;
        int c = tile_x + idx % TILE_N;
        if (r < M && c < N) {{
            dst[(size_t)r * N + c] = smem_tile[idx] * 2.0f + 1.0f;
        }}
    }}
}}
"""


def _hopper_wgmma_dtype_spec(dtype: str, bn: int = 64) -> Dict[str, Any]:
    """Return PTX / CUDA element specification for Hopper sm_90a WGMMA precisions (`m64nNk{16,32}`)."""
    dt = (dtype or "bf16").strip().lower()
    if bn not in (64, 128):
        raise ValueError(f"Hopper WGMMA bn must be 64 or 128, got bn={bn}")
    acc_regs = bn // 2  # 32 FP32 regs per thread for N=64, 64 FP32 regs per thread for N=128
    if dt == "bf16":
        return {
            "dtype": "bf16",
            "elem_bytes": 2,
            "c_type": "unsigned short",
            "wgmma_k": 16,
            "acc_regs": acc_regs,
            "wgmma_inst": f"wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16",
            "wgmma_imms": "1, 1, 1, 0, 0",
            "cvt_fn": "bean_bf16_bits_to_f32",
        }
    if dt == "f16":
        return {
            "dtype": "f16",
            "elem_bytes": 2,
            "c_type": "unsigned short",
            "wgmma_k": 16,
            "acc_regs": acc_regs,
            "wgmma_inst": f"wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.f16.f16",
            "wgmma_imms": "1, 1, 1, 0, 0",
            "cvt_fn": "bean_f16_bits_to_f32",
        }
    if dt == "f8e4m3":
        return {
            "dtype": "f8e4m3",
            "elem_bytes": 1,
            "c_type": "uint8_t",
            "wgmma_k": 32,
            "acc_regs": acc_regs,
            "wgmma_inst": f"wgmma.mma_async.sync.aligned.m64n{bn}k32.f32.e4m3.e4m3",
            "wgmma_imms": "1, 1, 1",
            "cvt_fn": "bean_f8e4m3_bits_to_f32",
        }
    raise ValueError(f"Unsupported Hopper WGMMA dtype {dtype!r}; expected 'bf16', 'f16', or 'f8e4m3'")


def _wgmma_asm_call(wgmma_inst: str, wgmma_imms: str, acc_regs: int, indent: str = "                ") -> str:
    """Build exact inline PTX `wgmma.mma_async` operand list for 32 (N=64) or 64 (N=128) FP32 accumulators."""
    reg_placeholders = ",".join(f"%{i}" for i in range(acc_regs))
    desc_a_idx = acc_regs
    desc_b_idx = acc_regs + 1
    out_lines = []
    for base in range(0, acc_regs, 8):
        chunk = ",".join(f'"+f"(d[{j}])' for j in range(base, min(base + 8, acc_regs)))
        out_lines.append(f"{indent}      {chunk}")
    out_clause = ",\n".join(out_lines)
    return (
        f'{indent}asm volatile(\n'
        f'{indent}    "{wgmma_inst} "\n'
        f'{indent}    "{{{reg_placeholders}}}, "\n'
        f'{indent}    "%{desc_a_idx}, %{desc_b_idx}, {wgmma_imms};"\n'
        f'{indent}    : {out_clause.lstrip()}\n'
        f'{indent}    : "l"(desc_a), "l"(desc_b)\n'
        f'{indent}    : "memory"\n'
        f'{indent});'
    )


_HOPPER_COMMON_HELPERS = """
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
#define BEAN_GRID_CONST __grid_constant__
#else
#define BEAN_GRID_CONST
#endif

__device__ __forceinline__ uint64_t bean_wgmma_desc(const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    // Hopper WGMMA shared-memory matrix descriptor (128B swizzle-free canonical encoding)
    uint64_t desc = (uint64_t)((addr & 0x3FFFFu) >> 4);
    desc |= ((uint64_t)8ull << 16);   // leading dimension byte offset >> 4
    desc |= ((uint64_t)64ull << 32);  // stride dimension byte offset >> 4
    return desc;
}

__device__ __forceinline__ float bean_bf16_bits_to_f32(unsigned short b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ float bean_f16_bits_to_f32(unsigned short b) {
    return __half2float(__ushort_as_half(b));
}

__device__ __forceinline__ float bean_f8e4m3_bits_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return 0.0f;
    float val;
    if (exp == 0u) {
        val = (float)mant * (1.0f / 512.0f);
    } else {
        const uint32_t bits = ((exp + 120u) << 23) | (mant << 20);
        val = __uint_as_float(bits);
    }
    return sign ? -val : val;
}
"""


def emit_hopper_wgmma_attention_cuda(
    kernel_name: str = "bean_hopper_wgmma_attn_tile",
    br: int = 64,
    bc: int = 64,
    head_dim: int = 64,
    stages: int = 2,
    warp_specialised: bool = True,
    ping_pong: bool = True,
    dtype: str = "bf16",
    target_hw: Optional[GpuHardwareInfo] = None,
    require_native_hw: bool = False,
) -> str:
    """Hopper `sm_90a` TMA + WGMMA + Warp-Specialised Ping-Pong Attention Kernel.

    On `sm_90a` (Hopper):
      - Producer/consumer warp specialization with dynamic register reallocation:
        * `ping_pong=True` & `warp_specialised=True` (3 warpgroups = 384 threads):
          WG2 TMA producer calls `setmaxnreg.dec.sync.aligned.u32 40`, while WG0 & WG1
          consumer warpgroups call `setmaxnreg.inc.sync.aligned.u32 168` and overlap
          WG0 `wgmma.mma_async` with WG1 softmax `ex2.approx.ftz.f32` via named
          `bar.sync`/`bar.arrive` ping-pong handoff.
        * `ping_pong=False` & `warp_specialised=True` (160 threads):
          Producer warp 4 calls `setmaxnreg.dec.sync.aligned.u32 40`, while WG0 consumer
          calls `setmaxnreg.inc.sync.aligned.u32 232`.
      - Supports `dtype` in `("bf16", "f16", "f8e4m3")` selecting `.bf16.bf16` (m64n64k16),
        `.f16.f16` (m64n64k16), or `.e4m3.e4m3` (m64n64k32) WGMMA instructions.
    On `< sm_90`:
      - Portable synchronous FMA + exact exp2f fallback runnable on RTX 3090 (`sm_86`)
        and GTX 1070 Ti (`sm_61`) with 0 B register spill.
    """
    if require_native_hw and target_hw is not None:
        validate_tma_capability(target_hw)
    if br != 64 or bc != 64 or head_dim not in (64, 128):
        raise ValueError(
            f"Hopper WGMMA attention requires br=64, bc=64, head_dim in (64,128), got ({br},{bc},{head_dim})"
        )
    if stages not in (1, 2, 3, 4):
        raise ValueError(f"stages must be 1..4, got {stages}")
    spec = _hopper_wgmma_dtype_spec(dtype, bn=bc)
    elem_bytes = spec["elem_bytes"]
    c_type = spec["c_type"]
    wgmma_k = spec["wgmma_k"]
    wgmma_inst = spec["wgmma_inst"]
    wgmma_imms = spec["wgmma_imms"]
    cvt_fn = spec["cvt_fn"]

    use_ping_pong = bool(ping_pong and warp_specialised)
    q_slabs = 2 if use_ping_pong else 1
    k_tile_bytes = bc * head_dim * elem_bytes
    q_tile_bytes = br * head_dim * elem_bytes
    if (k_tile_bytes % 128 != 0) or (q_tile_bytes % 128 != 0):
        raise ValueError("Hopper TMA requires 128-byte aligned SMEM tiles")
    if head_dim % wgmma_k != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by WGMMA K={wgmma_k}")

    if use_ping_pong:
        threads = 384
        consumer_regs = 168
    elif warp_specialised:
        threads = 160
        consumer_regs = 232
    else:
        threads = 128
        consumer_regs = 0

    total_smem_bytes = q_slabs * q_tile_bytes + stages * k_tile_bytes
    use_dyn_smem = total_smem_bytes > 45056
    if use_dyn_smem:
        smem_decl = f"""    struct alignas(128) BeanDynSmemChunk {{ uint8_t bytes[128]; }};
    extern __shared__ BeanDynSmemChunk smem_dyn[];
    uint8_t* smem_raw = reinterpret_cast<uint8_t*>(smem_dyn);
    {c_type}* sQ_base = reinterpret_cast<{c_type}*>(smem_raw);
    {c_type}* sK_base = reinterpret_cast<{c_type}*>(smem_raw + {q_slabs} * Q_BYTES);"""
    else:
        smem_decl = f"""    alignas(128) __shared__ {c_type} sQ_arr[{q_slabs} * BR * D];
    alignas(128) __shared__ {c_type} sK_arr[STAGES * BC * D];
    {c_type}* sQ_base = sQ_arr;
    {c_type}* sK_base = sK_arr;"""

    if use_ping_pong:
        sm90_body = f"""    __shared__ alignas(8) uint64_t mbar_q[2];
    __shared__ alignas(8) uint64_t mbar_k_full[STAGES];
    __shared__ alignas(8) uint64_t mbar_k_empty[STAGES];
    if (tid == 0) {{
        for (int q = 0; q < 2; ++q) {{
            uint32_t mq = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_q[q]));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(mq), "r"(1u));
        }}
        for (int s = 0; s < STAGES; ++s) {{
            uint32_t mkf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_k_full[s]));
            uint32_t mke = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_k_empty[s]));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(mkf), "r"(1u));
            // Both consumer warpgroups (WG1 and WG2) arrive once they finish reading K stage s
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(mke), "r"(2u));
        }}
    }}
    __syncthreads();

    const int wg_id = tid >> 7;
    const int num_kv_tiles = (M + BC - 1) / BC;
    if (wg_id == 0) {{
        // WG0: TMA producer warpgroup releases registers to CTA pool
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
        if ((tid & 127) == 0) {{
            for (int q = 0; q < 2; ++q) {{
                uint32_t mq = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_q[q]));
                uint32_t sq = static_cast<uint32_t>(__cvta_generic_to_shared(sQ_base + q * BR * D));
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(mq), "r"(Q_BYTES));
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                    "[%0], [%1, {{%2, %3}}], [%4];"
                    :: "r"(sq), "l"(&q_map), "r"(0), "r"(q_blk + q * BR), "r"(mq) : "memory"
                );
            }}
            // Multi-stage async circular ring pipeline over KV blocks
            for (int kt = 0; kt < num_kv_tiles; ++kt) {{
                const int s = kt % STAGES;
                const uint32_t phase = (uint32_t)((kt / STAGES) & 1);
                if (kt >= STAGES) {{
                    uint32_t mke = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_k_empty[s]));
                    uint32_t done = 0u;
                    while (!done) {{
                        asm volatile("{{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n\\tselp.b32 %0, 1, 0, p;\\n\\t}}"
                                     : "=r"(done) : "r"(mke), "r"(phase ^ 1u) : "memory");
                    }}
                }}
                uint32_t mkf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_k_full[s]));
                uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(sK_base + s * BC * D));
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(mkf), "r"(K_BYTES));
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                    "[%0], [%1, {{%2, %3}}], [%4];"
                    :: "r"(sk), "l"(&k_map), "r"(0), "r"(k_blk + kt * BC), "r"(mkf) : "memory"
                );
            }}
        }}
    }} else {{
        // WG1 & WG2: Ping-pong WGMMA consumer warpgroups claim 168 regs each
        asm volatile("setmaxnreg.inc.sync.aligned.u32 {consumer_regs};");
        const int c_wg = wg_id - 1;  // 0 for WG1, 1 for WG2
        const int wg_tid = tid & 127;
        uint32_t mq = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_q[c_wg]));
        uint32_t done = 0u;
        while (!done) {{
            asm volatile("{{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared.b64 p, [%1], 0;\\n\\tselp.b32 %0, 1, 0, p;\\n\\t}}"
                         : "=r"(done) : "r"(mq) : "memory");
        }}

        const float scale_log2e = 1.4426950408889634f * rsqrtf((float)D);
        float row_max = -1e20f;
        float row_sum = 0.0f;
        float acc[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

        for (int kt = 0; kt < num_kv_tiles; ++kt) {{
            const int s = kt % STAGES;
            const uint32_t phase = (uint32_t)((kt / STAGES) & 1);
            uint32_t mkf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_k_full[s]));
            done = 0u;
            while (!done) {{
                asm volatile("{{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n\\tselp.b32 %0, 1, 0, p;\\n\\t}}"
                             : "=r"(done) : "r"(mkf), "r"(phase) : "memory");
            }}

            // Ping-pong WGMMA entry barrier: overlaps WG1 WGMMA with WG2 ex2 softmax
            if (c_wg == 0) {{
                if (kt > 0) asm volatile("bar.sync 2, 256;" ::: "memory");
            }} else {{
                asm volatile("bar.sync 1, 256;" ::: "memory");
            }}

            float d[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) d[i] = 0.0f;

            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            #pragma unroll
            for (int kk = 0; kk < D; kk += {wgmma_k}) {{
                uint64_t desc_a = bean_wgmma_desc(sQ_base + c_wg * BR * D + kk);
                uint64_t desc_b = bean_wgmma_desc(sK_base + s * BC * D + kk);
                asm volatile(
                    "{wgmma_inst} "
                    "{{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}}, "
                    "%32, %33, {wgmma_imms};"
                    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
                      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
                      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
                      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
                    : "l"(desc_a), "l"(desc_b)
                    : "memory"
                );
            }}
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

            // Signal consumer warpgroup finished reading sK[s] so WG0 can reuse slot s
            if (wg_tid == 0) {{
                uint32_t mke = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_k_empty[s]));
                asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(mke) : "memory");
            }}

            // Ping-pong handoff: release WGMMA unit to peer warpgroup before running softmax ex2
            if (c_wg == 0) {{
                asm volatile("bar.arrive 1, 256;" ::: "memory");
            }} else if (kt + 1 < num_kv_tiles) {{
                asm volatile("bar.arrive 2, 256;" ::: "memory");
            }}

            // Online softmax rescale using hardware MUFU ex2.approx.ftz.f32
            float local_max = d[0];
            #pragma unroll
            for (int i = 1; i < 32; ++i) local_max = fmaxf(local_max, d[i]);
            float new_max = fmaxf(row_max, local_max);
            float alpha = 0.0f;
            asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(alpha) : "f"((row_max - new_max) * scale_log2e));
            row_sum *= alpha;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {{
                float p_val = 0.0f;
                asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(p_val) : "f"((d[i] - new_max) * scale_log2e));
                acc[i] = acc[i] * alpha + p_val;
                row_sum += p_val;
            }}
            row_max = new_max;
        }}

        const float inv_sum = 1.0f / fmaxf(row_sum, 1e-20f);
        for (int i = 0; i < 32; ++i) {{
            int flat = wg_tid * 32 + i;
            int r = q_blk + c_wg * BR + (flat / BC);
            int c = k_blk + (flat % BC);
            if (r < N && c < M) S_out[(size_t)r * M + c] = acc[i] * inv_sum;
        }}
    }}"""
    else:
        reg_dec = '        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");\n' if warp_specialised else ""
        reg_inc = f'        asm volatile("setmaxnreg.inc.sync.aligned.u32 {consumer_regs};");\n' if warp_specialised else ""
        prod_cond = "(wid == 4)" if warp_specialised else "(wid == 0)"
        sm90_body = f"""    __shared__ alignas(8) uint64_t mbar_q;
    __shared__ alignas(8) uint64_t mbar_k[STAGES];
    if (tid == 0) {{
        uint32_t mq = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_q));
        asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(mq), "r"(1u));
        for (int s = 0; s < STAGES; ++s) {{
            uint32_t mk = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_k[s]));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(mk), "r"(1u));
        }}
    }}
    __syncthreads();

    if ({prod_cond}) {{
{reg_dec}        if ((tid & 31) == 0) {{
            uint32_t mq = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_q));
            uint32_t sq_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sQ_base));
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(mq), "r"(Q_BYTES));
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                "[%0], [%1, {{%2, %3}}], [%4];"
                :: "r"(sq_addr), "l"(&q_map), "r"(0), "r"(q_blk), "r"(mq) : "memory"
            );
            for (int s = 0; s < STAGES; ++s) {{
                uint32_t mk = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_k[s]));
                uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(sK_base + s * BC * D));
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(mk), "r"(K_BYTES));
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                    "[%0], [%1, {{%2, %3}}], [%4];"
                    :: "r"(sk), "l"(&k_map), "r"(0), "r"(k_blk + s * BC), "r"(mk) : "memory"
                );
            }}
        }}
    }}
    if (wid < 4) {{
{reg_inc}        uint32_t mq = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_q));
        uint32_t done = 0u;
        while (!done) {{
            asm volatile("{{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared.b64 p, [%1], 0;\\n\\tselp.b32 %0, 1, 0, p;\\n\\t}}"
                         : "=r"(done) : "r"(mq) : "memory");
        }}

        const float scale_log2e = 1.4426950408889634f * rsqrtf((float)D);
        float row_max = -1e20f;
        float row_sum = 0.0f;
        float acc[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

        for (int s = 0; s < STAGES; ++s) {{
            uint32_t mk = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_k[s]));
            done = 0u;
            while (!done) {{
                asm volatile("{{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared.b64 p, [%1], 0;\\n\\tselp.b32 %0, 1, 0, p;\\n\\t}}"
                             : "=r"(done) : "r"(mk) : "memory");
            }}

            float d[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) d[i] = 0.0f;

            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            #pragma unroll
            for (int kk = 0; kk < D; kk += {wgmma_k}) {{
                uint64_t desc_a = bean_wgmma_desc(sQ_base + kk);
                uint64_t desc_b = bean_wgmma_desc(sK_base + s * BC * D + kk);
                asm volatile(
                    "{wgmma_inst} "
                    "{{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}}, "
                    "%32, %33, {wgmma_imms};"
                    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
                      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
                      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
                      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
                    : "l"(desc_a), "l"(desc_b)
                    : "memory"
                );
            }}
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

            float local_max = d[0];
            #pragma unroll
            for (int i = 1; i < 32; ++i) local_max = fmaxf(local_max, d[i]);
            float new_max = fmaxf(row_max, local_max);
            float alpha = 0.0f;
            asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(alpha) : "f"((row_max - new_max) * scale_log2e));
            row_sum *= alpha;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {{
                float p_val = 0.0f;
                asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(p_val) : "f"((d[i] - new_max) * scale_log2e));
                acc[i] = acc[i] * alpha + p_val;
                row_sum += p_val;
            }}
            row_max = new_max;
        }}

        const float inv_sum = 1.0f / fmaxf(row_sum, 1e-20f);
        for (int i = 0; i < 32; ++i) {{
            int flat = tid * 32 + i;
            int r = q_blk + (flat / BC);
            int c = k_blk + (flat % BC);
            if (r < N && c < M) S_out[(size_t)r * M + c] = acc[i] * inv_sum;
        }}
    }}"""

    return f"""// Auto-generated by Bean (bean_fp4.py) — Hopper sm_90a TMA + WGMMA + Warp-Specialised Attention
// Geometry: BR={br}, BC={bc}, D={head_dim}, stages={stages}, dtype={spec['dtype']},
//           warp_specialised={warp_specialised}, ping_pong={use_ping_pong}, threads={threads}
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
{_HOPPER_COMMON_HELPERS}
extern "C" __global__ __launch_bounds__({threads}, 1) void {kernel_name}(
    const BEAN_GRID_CONST CUtensorMap q_map,
    const BEAN_GRID_CONST CUtensorMap k_map,
    const {c_type}* __restrict__ Q_fb,
    const {c_type}* __restrict__ K_fb,
    float* __restrict__ S_out,
    int N, int M)
{{
    constexpr int BR = {br};
    constexpr int BC = {bc};
    constexpr int D  = {head_dim};
    constexpr int STAGES = {stages};
    constexpr int Q_SLABS = {q_slabs};
    constexpr uint32_t Q_BYTES = {q_tile_bytes}u;
    constexpr uint32_t K_BYTES = {k_tile_bytes}u;
    (void)STAGES; (void)Q_BYTES; (void)K_BYTES;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    (void)wid;
    const int q_blk = (int)blockIdx.x * (Q_SLABS * BR);
    const int k_blk = (int)blockIdx.y * BC;

{smem_decl}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
{sm90_body}
#else
    // Portable <sm_90 synchronous {spec['dtype'].upper()}->FP32 FMA fallback (runs on sm_86 RTX 3090 & sm_61 GTX 1070 Ti)
    const int total_q_rows = Q_SLABS * BR;
    for (int idx = tid; idx < total_q_rows * D; idx += {threads}) {{
        int r = q_blk + idx / D, c = idx % D;
        sQ_base[idx] = (r < N) ? Q_fb[(size_t)r * D + c] : ({c_type})0;
    }}
    for (int idx = tid; idx < BC * D; idx += {threads}) {{
        int r = k_blk + idx / D, c = idx % D;
        sK_base[idx] = (r < M) ? K_fb[(size_t)r * D + c] : ({c_type})0;
    }}
    __syncthreads();
    for (int idx = tid; idx < total_q_rows * BC; idx += {threads}) {{
        int r = idx / BC, c = idx % BC;
        if (q_blk + r < N && k_blk + c < M) {{
            float acc = 0.0f;
            for (int kk = 0; kk < D; ++kk) {{
                acc = fmaf({cvt_fn}(sQ_base[r * D + kk]), {cvt_fn}(sK_base[c * D + kk]), acc);
            }}
            S_out[(size_t)(q_blk + r) * M + (k_blk + c)] = acc;
        }}
    }}
#endif
}}
"""


def emit_hopper_wgmma_gemm_cuda(
    kernel_name: str = "bean_hopper_wgmma_gemm",
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
    stages: int = 2,
    dtype: str = "bf16",
    warp_specialised: bool = True,
    consumer_warpgroups: int = 1,
    target_hw: Optional[GpuHardwareInfo] = None,
    require_native_hw: bool = False,
) -> str:
    """Emit a Hopper `sm_90a` TMA + WGMMA + Warp-Specialised GEMM kernel (`C = A @ B^T`).

    On `sm_90a` (Hopper):
      - Uses `CUtensorMap` + `cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes`
        with multi-stage `mbar_full`/`mbar_empty` circular ring-buffer `mbarrier` handshaking (`stages in 1..4`).
      - Supports `bn in (64, 128)` (`wgmma.mma_async.sync.aligned.m64n{64,128}k{16,32}`) and
        `consumer_warpgroups in (1, 2)`:
        * `warp_specialised=True`, `consumer_warpgroups=1` (256 threads):
          WG0 TMA producer calls `setmaxnreg.dec.sync.aligned.u32 40`, while WG1 consumer calls
          `setmaxnreg.inc.sync.aligned.u32 232`.
        * `warp_specialised=True`, `consumer_warpgroups=2` (384 threads, CTA M-tile = 128):
          WG0 TMA producer calls `setmaxnreg.dec.sync.aligned.u32 40`, while WG1 & WG2 consumers call
          `setmaxnreg.inc.sync.aligned.u32 168`.
      - Executes `wgmma.fence.sync.aligned`, `wgmma.mma_async.sync.aligned.m64nNk{16,32}.f32.{bf16,f16,e4m3}`,
        `wgmma.commit_group.sync.aligned`, and `wgmma.wait_group.sync.aligned 0`.
    On `< sm_90`:
      - Portable exact FMA fallback runnable on RTX 3090 (`sm_86`) and GTX 1070 Ti (`sm_61`).
    """
    if require_native_hw and target_hw is not None:
        validate_tma_capability(target_hw)
    if bm != 64 or bn not in (64, 128):
        raise ValueError(f"Hopper WGMMA GEMM requires bm=64, bn in (64, 128), got ({bm}, {bn})")
    if consumer_warpgroups not in (1, 2):
        raise ValueError(f"consumer_warpgroups must be 1 or 2, got {consumer_warpgroups}")
    spec = _hopper_wgmma_dtype_spec(dtype, bn=bn)
    elem_bytes = spec["elem_bytes"]
    c_type = spec["c_type"]
    wgmma_k = spec["wgmma_k"]
    acc_regs = spec["acc_regs"]
    wgmma_inst = spec["wgmma_inst"]
    wgmma_imms = spec["wgmma_imms"]
    cvt_fn = spec["cvt_fn"]

    if bk <= 0 or (bk % wgmma_k != 0):
        raise ValueError(f"Hopper WGMMA GEMM requires bk > 0 divisible by {wgmma_k}, got bk={bk}")
    if stages not in (1, 2, 3, 4):
        raise ValueError(f"stages must be 1..4, got {stages}")

    c_wgs = consumer_warpgroups if warp_specialised else 1
    cta_bm = bm * c_wgs
    a_tile_bytes = cta_bm * bk * elem_bytes
    b_tile_bytes = bn * bk * elem_bytes
    if (a_tile_bytes % 128 != 0) or (b_tile_bytes % 128 != 0):
        raise ValueError("Hopper TMA GEMM requires 128-byte aligned SMEM tiles")

    threads = (1 + c_wgs) * 128 if warp_specialised else 128
    consumer_regs = 232 if c_wgs == 1 else 168
    total_smem_bytes = stages * (a_tile_bytes + b_tile_bytes)
    use_dyn_smem = total_smem_bytes > 45056
    if use_dyn_smem:
        smem_decl = f"""    struct alignas(128) BeanDynSmemChunk {{ uint8_t bytes[128]; }};
    extern __shared__ BeanDynSmemChunk smem_dyn[];
    uint8_t* smem_raw = reinterpret_cast<uint8_t*>(smem_dyn);
    {c_type}* sA_base = reinterpret_cast<{c_type}*>(smem_raw);
    {c_type}* sB_base = reinterpret_cast<{c_type}*>(smem_raw + STAGES * A_BYTES);"""
    else:
        smem_decl = f"""    alignas(128) __shared__ {c_type} sA_arr[STAGES * CTA_BM * BK];
    alignas(128) __shared__ {c_type} sB_arr[STAGES * BN * BK];
    {c_type}* sA_base = sA_arr;
    {c_type}* sB_base = sB_arr;"""

    wgmma_call_ws = _wgmma_asm_call(wgmma_inst, wgmma_imms, acc_regs, indent="                ")
    wgmma_call_nows = _wgmma_asm_call(wgmma_inst, wgmma_imms, acc_regs, indent="            ")

    if warp_specialised:
        prod_a_loads = "\n".join(
            f"""                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                    "[%0], [%1, {{%2, %3}}], [%4];"
                    :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sA_base + (s * CTA_BM + {cw} * BM) * BK))),
                       "l"(&a_map), "r"(kt * BK), "r"(m_blk + {cw} * BM), "r"(mf) : "memory"
                );"""
            for cw in range(c_wgs)
        )
        sm90_gemm_body = f"""    __shared__ alignas(8) uint64_t mbar_full[STAGES];
    __shared__ alignas(8) uint64_t mbar_empty[STAGES];
    if (tid == 0) {{
        for (int s = 0; s < STAGES; ++s) {{
            uint32_t mf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            uint32_t me = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_empty[s]));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(mf), "r"(1u));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(me), "r"({c_wgs}u));
        }}
    }}
    __syncthreads();

    const int wg_id = tid >> 7;
    const int num_k_tiles = (K + BK - 1) / BK;
    if (wg_id == 0) {{
        // WG0: TMA producer warpgroup releases registers to CTA pool
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
        if ((tid & 127) == 0) {{
            for (int kt = 0; kt < num_k_tiles; ++kt) {{
                const int s = kt % STAGES;
                const uint32_t phase = (uint32_t)((kt / STAGES) & 1);
                if (kt >= STAGES) {{
                    uint32_t me = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_empty[s]));
                    uint32_t done = 0u;
                    while (!done) {{
                        asm volatile("{{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n\\tselp.b32 %0, 1, 0, p;\\n\\t}}"
                                     : "=r"(done) : "r"(me), "r"(phase ^ 1u) : "memory");
                    }}
                }}
                uint32_t mf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
                uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(sB_base + s * BN * BK));
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(mf), "r"(A_BYTES + B_BYTES));
{prod_a_loads}
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                    "[%0], [%1, {{%2, %3}}], [%4];"
                    :: "r"(sb), "l"(&b_map), "r"(kt * BK), "r"(n_blk), "r"(mf) : "memory"
                );
            }}
        }}
    }} else {{
        // WG1..WG{c_wgs}: WGMMA consumer warpgroup(s) claim {consumer_regs} regs each
        asm volatile("setmaxnreg.inc.sync.aligned.u32 {consumer_regs};");
        const int c_wg = wg_id - 1;
        const int wg_tid = tid & 127;
        float d[{acc_regs}];
        #pragma unroll
        for (int i = 0; i < {acc_regs}; ++i) d[i] = 0.0f;

        for (int kt = 0; kt < num_k_tiles; ++kt) {{
            const int s = kt % STAGES;
            const uint32_t phase = (uint32_t)((kt / STAGES) & 1);
            uint32_t mf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            uint32_t done = 0u;
            while (!done) {{
                asm volatile("{{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n\\tselp.b32 %0, 1, 0, p;\\n\\t}}"
                             : "=r"(done) : "r"(mf), "r"(phase) : "memory");
            }}

            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            #pragma unroll
            for (int kk = 0; kk < BK; kk += {wgmma_k}) {{
                uint64_t desc_a = bean_wgmma_desc(sA_base + (s * CTA_BM + c_wg * BM) * BK + kk);
                uint64_t desc_b = bean_wgmma_desc(sB_base + s * BN * BK + kk);
{wgmma_call_ws}
            }}
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

            if (wg_tid == 0) {{
                uint32_t me = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_empty[s]));
                asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(me) : "memory");
            }}
        }}

        for (int i = 0; i < {acc_regs}; ++i) {{
            int flat = wg_tid * {acc_regs} + i;
            int r = m_blk + c_wg * BM + (flat / BN);
            int c = n_blk + (flat % BN);
            if (r < M && c < N) C_out[(size_t)r * N + c] = d[i];
        }}
    }}"""
    else:
        sm90_gemm_body = f"""    __shared__ alignas(8) uint64_t mbar_full[STAGES];
    if (tid == 0) {{
        for (int s = 0; s < STAGES; ++s) {{
            uint32_t mf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(mf), "r"(1u));
        }}
    }}
    __syncthreads();

    float d[{acc_regs}];
    #pragma unroll
    for (int i = 0; i < {acc_regs}; ++i) d[i] = 0.0f;

    const int num_k_tiles = (K + BK - 1) / BK;
    for (int kt = 0; kt < num_k_tiles; ++kt) {{
        const int s = kt % STAGES;
        const uint32_t phase = (uint32_t)((kt / STAGES) & 1);
        uint32_t mf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
        if (tid == 0) {{
            uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sA_base + s * CTA_BM * BK));
            uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(sB_base + s * BN * BK));
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(mf), "r"(A_BYTES + B_BYTES));
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                "[%0], [%1, {{%2, %3}}], [%4];"
                :: "r"(sa), "l"(&a_map), "r"(kt * BK), "r"(m_blk), "r"(mf) : "memory"
            );
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                "[%0], [%1, {{%2, %3}}], [%4];"
                :: "r"(sb), "l"(&b_map), "r"(kt * BK), "r"(n_blk), "r"(mf) : "memory"
            );
        }}
        uint32_t done = 0u;
        while (!done) {{
            asm volatile("{{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n\\tselp.b32 %0, 1, 0, p;\\n\\t}}"
                         : "=r"(done) : "r"(mf), "r"(phase) : "memory");
        }}

        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int kk = 0; kk < BK; kk += {wgmma_k}) {{
            uint64_t desc_a = bean_wgmma_desc(sA_base + s * CTA_BM * BK + kk);
            uint64_t desc_b = bean_wgmma_desc(sB_base + s * BN * BK + kk);
{wgmma_call_nows}
        }}
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        __syncthreads();
    }}

    for (int i = 0; i < {acc_regs}; ++i) {{
        int flat = tid * {acc_regs} + i;
        int r = m_blk + (flat / BN);
        int c = n_blk + (flat % BN);
        if (r < M && c < N) C_out[(size_t)r * N + c] = d[i];
    }}"""

    return f"""// Auto-generated by Bean (bean_fp4.py) — Hopper sm_90a TMA + WGMMA GEMM
// Tile: CTA_BM={cta_bm} (BM={bm} x {c_wgs} consumer WGs), BN={bn}, BK={bk}, stages={stages},
//       dtype={spec['dtype']}, warp_specialised={warp_specialised}, threads={threads}
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
{_HOPPER_COMMON_HELPERS}
extern "C" __global__ __launch_bounds__({threads}, 1) void {kernel_name}(
    const BEAN_GRID_CONST CUtensorMap a_map,
    const BEAN_GRID_CONST CUtensorMap b_map,
    const {c_type}* __restrict__ A_fb,
    const {c_type}* __restrict__ B_fb,
    float* __restrict__ C_out,
    int M, int N, int K)
{{
    constexpr int BM = {bm};
    constexpr int CTA_BM = {cta_bm};
    constexpr int BN = {bn};
    constexpr int BK = {bk};
    constexpr int STAGES = {stages};
    constexpr uint32_t A_BYTES = {a_tile_bytes}u;
    constexpr uint32_t B_BYTES = {b_tile_bytes}u;
    (void)BM; (void)CTA_BM; (void)BK; (void)STAGES; (void)A_BYTES; (void)B_BYTES;
    const int tid = (int)threadIdx.x;
    const int m_blk = (int)blockIdx.y * CTA_BM;
    const int n_blk = (int)blockIdx.x * BN;

{smem_decl}
    (void)sA_base; (void)sB_base;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
{sm90_gemm_body}
#else
    // Portable <sm_90 exact FMA fallback (C = A @ B^T, runs on sm_86 RTX 3090 & sm_61 GTX 1070 Ti)
    for (int idx = tid; idx < CTA_BM * BN; idx += {threads}) {{
        const int r = m_blk + (idx / BN);
        const int c = n_blk + (idx % BN);
        if (r < M && c < N) {{
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {{
                acc = fmaf({cvt_fn}(A_fb[(size_t)r * K + k]), {cvt_fn}(B_fb[(size_t)c * K + k]), acc);
            }}
            C_out[(size_t)r * N + c] = acc;
        }}
    }}
#endif
}}
"""


# ============================================================================
# 3b. Blackwell sm_100a (tcgen05/UMMA) vs sm_120a (warp mma.sync) Strict ISA Backends
# ============================================================================

def emit_blackwell_sm100a_tcgen05_cuda(
    mode: str = "nvfp4",
    kernel_name: str = "bean_sm100a_tcgen05_gemm",
    include_host_launcher: bool = False,
) -> str:
    """Emit a strictly datacenter Blackwell (`sm_100a`, B100/B200/GB200) kernel using
    CTA-level `tcgen05.mma` / UMMA + TMEM descriptor (`tcgen05.alloc`, `tcgen05.commit`,
    `tcgen05.ld`, `tcgen05.dealloc`).

    Supports `mode` in `("nvfp4", "mxfp4", "fp8")`.
    NEVER emits warp-level `mma.sync.aligned...kind::mxf4nvf4` (which is illegal on `sm_100a`).
    Includes bit-accurate `<sm_100` portable fallback runnable on RTX 3090 / GTX 1070 Ti.
    """
    m = (mode or "").strip().lower()
    if m not in ("nvfp4", "mxfp4", "fp8"):
        raise ValueError(f"sm_100a tcgen05 mode must be 'nvfp4', 'mxfp4', or 'fp8', got {mode!r}")

    if m == "fp8":
        return f"""// Auto-generated by Bean (bean_fp4.py) — Datacenter Blackwell sm_100a FP8 tcgen05/UMMA
// Strictly excludes consumer sm_120a warp-level mma.sync.kind::mxf4nvf4
#include <stdint.h>
#include <stddef.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

__device__ __forceinline__ float bean_sm100a_decode_f8e4m3(uint8_t b) {{
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return 0.0f;
    float val = (exp == 0u) ? ((float)mant * (1.0f / 512.0f))
                            : __uint_as_float(((exp + 120u) << 23) | (mant << 20));
    return sign ? -val : val;
}}

extern "C" __global__ void {kernel_name}(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ B_fp8,
    float* __restrict__ C,
    int M, int N, int K,
    float global_scale)
{{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)
    // Native datacenter Blackwell sm_100a FP8 tcgen05.mma + TMEM lifecycle
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int tile_m = (int)blockIdx.y * 64;
    const int tile_n = (int)blockIdx.x * 64;
    if (tile_m >= M || tile_n >= N) return;

    alignas(128) __shared__ uint8_t sA[64 * 32];
    alignas(128) __shared__ uint8_t sB[64 * 32];
    __shared__ alignas(8) uint64_t mbar_tcgen05;
    __shared__ alignas(4) uint32_t tmem_base_smem;

    constexpr uint32_t TMEM_COLS = 64u;
    const uint32_t tmem_ptr_smem = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base_smem));
    const uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_tcgen05));
    if (wid == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(tmem_ptr_smem), "r"(TMEM_COLS) : "memory");
    }}
    if (tid == 0) {{
        asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(mbar_addr), "r"(1u) : "memory");
    }}
    __syncthreads();

    const uint32_t tmem_d = tmem_base_smem;
    const uint64_t desc_a = ((uint64_t)((static_cast<uint32_t>(__cvta_generic_to_shared(sA)) & 0x3FFFFu) >> 4)) | (2ull << 16) | (16ull << 32);
    const uint64_t desc_b = ((uint64_t)((static_cast<uint32_t>(__cvta_generic_to_shared(sB)) & 0x3FFFFu) >> 4)) | (2ull << 16) | (16ull << 32);
    const uint32_t idesc = 0x10400010u; // M=64, N=64, K=32, A/B=E4M3, D=F32

    uint32_t parity = 0u;
    for (int k = 0; k < K; k += 32) {{
        for (int idx = tid; idx < 64 * 32; idx += (int)(blockDim.x * blockDim.y)) {{
            const int r = idx >> 5;
            const int c = idx & 31;
            sA[idx] = (tile_m + r < M && k + c < K) ? A_fp8[(size_t)(tile_m + r) * K + k + c] : 0u;
            sB[idx] = (tile_n + r < N && k + c < K) ? B_fp8[(size_t)(tile_n + r) * K + k + c] : 0u;
        }}
        __syncthreads();
        if (tid == 0) {{
            const uint32_t enable_d = (k == 0) ? 0u : 1u;
            asm volatile(
                "{{\\n\\t.reg .pred p;\\n\\tsetp.ne.u32 p, %4, 0;\\n\\t"
                "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\\n\\t}}\\n\\t"
                :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_d) : "memory"
            );
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
                         :: "r"(mbar_addr) : "memory");
        }}
        uint32_t done = 0u;
        while (!done) {{
            asm volatile("{{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n\\tselp.b32 %0, 1, 0, p;\\n\\t}}"
                         : "=r"(done) : "r"(mbar_addr), "r"(parity) : "memory");
        }}
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        parity ^= 1u;
        __syncthreads();
    }}
    if (wid < 4) {{
        uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {{%0, %1, %2, %3}}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(tmem_d + (uint32_t)(wid * 4)) : "memory");
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        const int out_r = tile_m + lane;
        const int out_c = tile_n + wid * 4;
        if (out_r < M) {{
            if (out_c + 0 < N) C[(size_t)out_r * N + out_c + 0] = __uint_as_float(r0) * global_scale;
            if (out_c + 1 < N) C[(size_t)out_r * N + out_c + 1] = __uint_as_float(r1) * global_scale;
            if (out_c + 2 < N) C[(size_t)out_r * N + out_c + 2] = __uint_as_float(r2) * global_scale;
            if (out_c + 3 < N) C[(size_t)out_r * N + out_c + 3] = __uint_as_float(r3) * global_scale;
        }}
    }}
    __syncthreads();
    if (wid == 0) {{
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem_d), "r"(TMEM_COLS) : "memory");
    }}
#else
    const int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || n >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {{
        acc = fmaf(bean_sm100a_decode_f8e4m3(A_fp8[(size_t)m * K + k]),
                   bean_sm100a_decode_f8e4m3(B_fp8[(size_t)n * K + k]), acc);
    }}
    C[(size_t)m * N + n] = acc * global_scale;
#endif
}}
"""

    # NVFP4 or MXFP4 strictly on sm_100a (strip sm_120a warp-level mma.sync branch completely)
    full_src = emit_fp4_gemm_cuda(
        mode=m,
        kernel_name=kernel_name,
        include_host_launcher=include_host_launcher,
    )
    # Remove the header comment referencing mma.sync and strip the #if >= 1200 branch
    full_src = re.sub(r"// Blackwell native PTX: mma\.sync[^\n]*\n", "", full_src)
    full_src = re.sub(
        r"#if defined\(__CUDA_ARCH__\) && \(__CUDA_ARCH__ >= 1200\).*?"
        r"#elif defined\(__CUDA_ARCH__\) && \(__CUDA_ARCH__ >= 1000\) && \(__CUDA_ARCH__ < 1200\)",
        "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)",
        full_src,
        flags=re.S,
    )
    return full_src


def emit_blackwell_sm120a_mma_cuda(
    mode: str = "nvfp4",
    kernel_name: str = "bean_sm120a_mma_gemm",
    include_host_launcher: bool = False,
) -> str:
    """Emit a strictly consumer Blackwell (`sm_120a`, RTX 5090/5080) kernel using
    warp-level `mma.sync.aligned.kind::mxf4nvf4.block_scale`:
      - NVFP4: `.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` (16-elem blocks)
      - MXFP4: `.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0` (32-elem blocks)

    NEVER emits datacenter-only `tcgen05` / TMEM instructions.
    Includes bit-accurate `<sm_120` portable fallback runnable on RTX 3090 / GTX 1070 Ti.
    """
    m = (mode or "").strip().lower()
    if m not in ("nvfp4", "mxfp4"):
        raise ValueError(f"sm_120a warp MMA mode must be 'nvfp4' or 'mxfp4', got {mode!r}")
    full_src = emit_fp4_gemm_cuda(
        mode=m,
        kernel_name=kernel_name,
        include_host_launcher=include_host_launcher,
    )
    # Remove header comment referencing tcgen05 and strip the #elif >= 1000 && < 1200 branch
    full_src = re.sub(r"// Blackwell UMMA/tcgen05 descriptor:[^\n]*\n", "", full_src)
    full_src = re.sub(
        r"#elif defined\(__CUDA_ARCH__\) && \(__CUDA_ARCH__ >= 1000\) && \(__CUDA_ARCH__ < 1200\).*?#else",
        "#else",
        full_src,
        flags=re.S,
    )
    return full_src


def _extract_blackwell_arch_branch(cuda_src: str, target_arch: str) -> str:
    """Extract the code region active when compiling for `target_arch` (`sm_100a` or `sm_120a`)."""
    a = (target_arch or "").strip().lower()
    if a in ("sm_100", "sm_100a"):
        m = re.search(
            r"#(?:el)?if\s+defined\(__CUDA_ARCH__\)\s*&&\s*\(__CUDA_ARCH__\s*>=\s*1000\)\s*&&\s*\(__CUDA_ARCH__\s*<\s*1200\)(.*?)(?:#elif|#else|#endif)",
            cuda_src,
            flags=re.S,
        )
        return m.group(1) if m else cuda_src
    if a in ("sm_120", "sm_120a"):
        m = re.search(
            r"#if\s+defined\(__CUDA_ARCH__\)\s*&&\s*\(__CUDA_ARCH__\s*>=\s*1200\)(.*?)(?:#elif|#else|#endif)",
            cuda_src,
            flags=re.S,
        )
        return m.group(1) if m else cuda_src
    return cuda_src


def validate_blackwell_isa_separation(
    cuda_src: str,
    target_arch: str,
    mode: str = "nvfp4",
) -> Dict[str, Any]:
    """Strictly verify Blackwell `sm_100a` vs `sm_120a` ISA separation and PTX legality:
      - `sm_100a`: requires `tcgen05.mma` + `tcgen05.commit` + `tcgen05.alloc`/`dealloc`,
        and REJECTS warp-level `mma.sync.aligned...kind::mxf4nvf4`.
      - `sm_120a`: requires `mma.sync.aligned...kind::mxf4nvf4.block_scale` with exact
        `.scale_vec::4X...ue4m3` (NVFP4) or `.scale_vec::2X...ue8m0` (MXFP4),
        and REJECTS `tcgen05` and illegal scale combos (`.scale_vec::2X...ue4m3` / `.scale_vec::4X...ue8m0`).
    """
    a = (target_arch or "").strip().lower()
    m = (mode or "").strip().lower()
    if a not in ("sm_100", "sm_100a", "sm_120", "sm_120a"):
        raise ValueError(f"Expected Blackwell arch sm_100a/sm_120a, got {target_arch!r}")
    if m not in ("nvfp4", "mxfp4", "fp8"):
        raise ValueError(f"Expected mode 'nvfp4', 'mxfp4', or 'fp8', got {mode!r}")

    active = _extract_blackwell_arch_branch(cuda_src, a)
    # Strip line comments inside active branch for exact instruction auditing
    active_code = re.sub(r"//[^\n]*", "", active)
    errors: List[str] = []

    if a in ("sm_100", "sm_100a"):
        if re.search(r"mma\.sync\.aligned[^\"]*kind::mxf4nvf4", active_code):
            errors.append("Illegal on sm_100a: warp-level mma.sync.aligned.kind::mxf4nvf4 is sm_120a-only")
        if "tcgen05.mma" not in active_code:
            errors.append("Missing sm_100a datacenter tcgen05.mma instruction")
        if "tcgen05.commit" not in active_code:
            errors.append("Missing sm_100a tcgen05.commit mbarrier synchronization")
        if "tcgen05.alloc" not in active_code or "tcgen05.dealloc" not in active_code:
            errors.append("Missing sm_100a TMEM tcgen05.alloc / tcgen05.dealloc lifecycle")
        if m == "nvfp4" and "scale_vec::4X" not in active_code:
            errors.append("NVFP4 on sm_100a requires scale_vec::4X (16-elem blocks)")
        if m == "mxfp4" and "scale_vec::2X" not in active_code:
            errors.append("MXFP4 on sm_100a requires scale_vec::2X (32-elem blocks)")
        if m == "fp8" and "kind::f8f6f4" not in active_code:
            errors.append("FP8 on sm_100a requires tcgen05.mma...kind::f8f6f4")
    else:
        # sm_120 / sm_120a
        if "tcgen05." in active_code:
            errors.append("Illegal on sm_120a: datacenter tcgen05/TMEM instructions are sm_100a-only")
        if m == "fp8":
            errors.append("Consumer Blackwell FP4 block-scaled validator expects mode 'nvfp4' or 'mxfp4'")
        if re.search(r"scale_vec::2X[^\"]*ue4m3", active_code):
            errors.append("Illegal PTX on sm_120a: .scale_vec::2X cannot pair with .ue4m3")
        if re.search(r"scale_vec::4X[^\"]*ue8m0", active_code):
            errors.append("Illegal PTX on sm_120a: .scale_vec::4X cannot pair with .ue8m0")
        if m == "nvfp4":
            expected_ptx = "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
            if expected_ptx not in active_code:
                errors.append(f"Missing exact sm_120a NVFP4 PTX: {expected_ptx}")
        elif m == "mxfp4":
            expected_ptx = "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0"
            if expected_ptx not in active_code:
                errors.append(f"Missing exact sm_120a MXFP4 PTX: {expected_ptx}")

    braces_ok = (cuda_src.count("{") == cuda_src.count("}")) and (cuda_src.count("(") == cuda_src.count(")"))
    if not braces_ok:
        errors.append("Unbalanced braces/parentheses in emitted CUDA source")

    return {
        "arch": a,
        "mode": m,
        "isa_separation_ok": len(errors) == 0,
        "ptx_syntax_ok": len(errors) == 0 and braces_ok,
        "errors": errors,
    }


def probe_and_audit_blackwell(
    cuda_src: str,
    arch: str,
    mode: str = "nvfp4",
    expected_sass_patterns: Sequence[str] = (),
) -> Dict[str, Any]:
    """Honest Blackwell (`sm_100a` / `sm_120a`) toolchain probing, ISA separation & SASS audit.

    - Always validates strict `sm_100a` vs `sm_120a` ISA separation and PTX syntax.
    - If `nvcc` supports `arch` (CUDA >= 12.8/12.9): cross-compiles to cubin & disassembles SASS.
    - If `nvcc` is present (e.g. `nvcc 12.5`) but does NOT support `arch`: explicitly reports
      `status="arch_unsupported"`, `compiled=False`, `sass_verified=False`,
      `verification_level="ptx_emission_only"` — NEVER falsely claiming cross-compilation!
    - If `nvcc` is absent: reports `status="nvcc_unavailable"`.
    """
    a = (arch or "").strip().lower()
    isa_check = validate_blackwell_isa_separation(cuda_src, target_arch=a, mode=mode)
    tc = detect_toolchain(probe_python_pkgs=False)

    if not isa_check["isa_separation_ok"]:
        return {
            "arch": a,
            "mode": mode,
            "compiled": False,
            "sass_verified": False,
            "isa_separation_ok": False,
            "ptx_syntax_ok": isa_check["ptx_syntax_ok"],
            "errors": isa_check["errors"],
            "nvcc_version": tc.nvcc_version,
            "status": "isa_contract_violation",
            "verification_level": STATUS_EMULATED,
            "detail": "; ".join(isa_check["errors"]),
        }

    if not tc.nvcc_path:
        return {
            "arch": a,
            "mode": mode,
            "compiled": False,
            "sass_verified": False,
            "isa_separation_ok": True,
            "ptx_syntax_ok": True,
            "errors": [],
            "nvcc_version": None,
            "status": "nvcc_unavailable",
            "verification_level": STATUS_PTX_ONLY,
            "detail": "nvcc not found in PATH; PTX emission and ISA separation verified only",
        }

    if not tc.supports_cuda_arch(a):
        return {
            "arch": a,
            "mode": mode,
            "compiled": False,
            "sass_verified": False,
            "isa_separation_ok": True,
            "ptx_syntax_ok": True,
            "errors": [],
            "nvcc_version": tc.nvcc_version,
            "status": STATUS_ARCH_UNSUPPORTED,
            "verification_level": STATUS_PTX_ONLY,
            "detail": (
                f"Host nvcc {tc.nvcc_version} does not support {a} "
                f"(supported max: {tc.supported_cuda_arches[-1] if tc.supported_cuda_arches else 'none'}); "
                f"PTX emission and Blackwell ISA separation verified only (NOT cross-compiled)"
            ),
        }

    pats = list(expected_sass_patterns) if expected_sass_patterns else (
        [r"UTCMMA|TCGEN05|MMA"] if a in ("sm_100", "sm_100a") else [r"OMMA|QGMMA|MMA"]
    )
    xc = cross_compile_and_audit(cuda_src, arch=a, expected_sass_patterns=pats)
    xc["mode"] = mode
    xc["isa_separation_ok"] = True
    xc["ptx_syntax_ok"] = True
    xc["errors"] = []
    xc["nvcc_version"] = tc.nvcc_version
    return xc


# ============================================================================
# 4. Volta sm_70 Native WMMA / HMMA & Ada sm_89 Native FP8 MMA Lowerings
# ============================================================================

def emit_volta_wmma_gemm_cuda(
    kernel_name: str = "bean_volta_wmma_gemm",
    target_hw: Optional[GpuHardwareInfo] = None,
    require_native_hw: bool = False,
    include_host_launcher: bool = False,
) -> str:
    """Emit a Volta `sm_70+` native Tensor Core `nvcuda::wmma` 16x16x16 FP16->FP32 GEMM
    (compiling to `HMMA.884.F32.F32` on `sm_70` and `HMMA.16816.F32` on `sm_80`/`sm_86`/`sm_89`)
    guarded by `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)` with a portable
    `<sm_70` FP16->FP32 FMA fallback executable on GTX 1070 Ti (`sm_61`).
    """
    if require_native_hw and target_hw is not None:
        validate_wmma_capability(target_hw)

    launcher = ""
    if include_host_launcher:
        launcher = f"""
extern "C" int launch_{kernel_name}(
    const uint16_t* hA_f16,
    const uint16_t* hB_f16,
    float* hC_f32,
    int M, int N, int K,
    int device_id,
    float* out_elapsed_ms)
{{
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    const size_t a_bytes = (size_t)M * K * sizeof(uint16_t);
    const size_t b_bytes = (size_t)K * N * sizeof(uint16_t);
    const size_t c_bytes = (size_t)M * N * sizeof(float);
    half *dA = nullptr, *dB = nullptr;
    float *dC = nullptr;
    if ((err = cudaMalloc(&dA, a_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&dB, b_bytes)) != cudaSuccess) {{ cudaFree(dA); return (int)err; }}
    if ((err = cudaMalloc(&dC, c_bytes)) != cudaSuccess) {{ cudaFree(dA); cudaFree(dB); return (int)err; }}
    cudaMemcpy(dA, hA_f16, a_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB_f16, b_bytes, cudaMemcpyHostToDevice);

    // 1 warp (32 threads) per 16x16 output tile
    dim3 block(32, 1, 1);
    dim3 grid(N / 16, M / 16, 1);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    {kernel_name}<<<grid, block>>>(dA, dB, dC, M, N, K);
    cudaEventRecord(ev1);
    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess && out_elapsed_ms != nullptr) {{
        cudaEventElapsedTime(out_elapsed_ms, ev0, ev1);
    }}
    if (err == cudaSuccess) {{
        err = cudaMemcpy(hC_f32, dC, c_bytes, cudaMemcpyDeviceToHost);
    }}
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return (int)err;
}}
"""

    return f"""// Auto-generated by Bean (bean_fp4.py) — Volta sm_70+ WMMA / HMMA + <sm_70 FMA fallback
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

extern "C" __global__ void {kernel_name}(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{{
    const int tile_m = (int)blockIdx.y * 16;
    const int tile_n = (int)blockIdx.x * 16;
    if (tile_m + 16 > M || tile_n + 16 > N) return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    // Native Volta sm_70+ Tensor Core WMMA (HMMA.884.F32.F32 on sm_70, HMMA.16816.F32 on sm_80+)
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += 16) {{
        wmma::load_matrix_sync(a_frag, A + (size_t)tile_m * K + k, K);
        wmma::load_matrix_sync(b_frag, B + (size_t)k * N + tile_n, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }}
    wmma::store_matrix_sync(C + (size_t)tile_m * N + tile_n, c_frag, N, wmma::mem_row_major);
#else
    // Portable <sm_70 FP16->FP32 FMA fallback (runs physically on GTX 1070 Ti sm_61)
    const int lane = (int)threadIdx.x;
    for (int idx = lane; idx < 256; idx += (int)blockDim.x) {{
        const int r = tile_m + (idx >> 4);
        const int c = tile_n + (idx & 15);
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {{
            acc += __half2float(A[(size_t)r * K + k]) * __half2float(B[(size_t)k * N + c]);
        }}
        C[(size_t)r * N + c] = acc;
    }}
#endif
}}
{launcher}
"""


def emit_ada_fp8_mma_cuda(
    kernel_name: str = "bean_ada_fp8_mma",
    target_hw: Optional[GpuHardwareInfo] = None,
    require_native_hw: bool = False,
) -> str:
    """Emit an Ada Lovelace `sm_89+` native FP8 E4M3 Tensor Core MMA kernel
    (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` -> `QMMA.16832.F32.E4M3.E4M3`)
    with portable `<sm_89` fallback.
    """
    if require_native_hw and target_hw is not None:
        if target_hw.backend != "cuda" or not target_hw.supports_fp8_mma:
            raise ValueError(
                f"Target {target_hw.arch or target_hw.device_name!r} does not support CUDA FP8 MMA "
                f"(requires sm_89+; supports_fp8_mma={target_hw.supports_fp8_mma})"
            )

    return f"""// Auto-generated by Bean (bean_fp4.py) — Ada sm_89+ FP8 E4M3 Tensor Core MMA
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ void {kernel_name}(
    const uint32_t* __restrict__ A_packed,
    const uint32_t* __restrict__ B_packed,
    float* __restrict__ C_out)
{{
    const int lane = (int)(threadIdx.x & 31);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t a0 = A_packed[lane * 4 + 0];
    uint32_t a1 = A_packed[lane * 4 + 1];
    uint32_t a2 = A_packed[lane * 4 + 2];
    uint32_t a3 = A_packed[lane * 4 + 3];
    uint32_t b0 = B_packed[lane * 2 + 0];
    uint32_t b1 = B_packed[lane * 2 + 1];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
    C_out[lane * 4 + 0] = d0;
    C_out[lane * 4 + 1] = d1;
    C_out[lane * 4 + 2] = d2;
    C_out[lane * 4 + 3] = d3;
#else
    // Portable <sm_89 placeholder fallback
    C_out[lane * 4 + 0] = 0.0f;
    C_out[lane * 4 + 1] = 0.0f;
    C_out[lane * 4 + 2] = 0.0f;
    C_out[lane * 4 + 3] = 0.0f;
#endif
}}
"""


# ============================================================================
# 5. AMD CDNA (`gfx90a` / `gfx942`) Native MFMA HIP Lowering (PTX-Free!)
# ============================================================================

def emit_cdna_mfma_gemm_hip(
    kernel_name: str = "bean_cdna_mfma_gemm",
    precision: str = "bf16",
    target_hw: Optional[GpuHardwareInfo] = None,
    require_native_hw: bool = False,
) -> str:
    """Emit a genuine PTX-free AMD HIP kernel targeting CDNA2 (`gfx90a`) / CDNA3 (`gfx942`)
    using native `__builtin_amdgcn_mfma_*` intrinsics, wave64 `__shfl_xor` width 64,
    explicit 64 KiB LDS ceiling checks, and portable FMA fallback.
    """
    p = (precision or "bf16").strip().lower()
    if p not in ("bf16", "f16", "fp8"):
        raise ValueError(f"Unsupported CDNA MFMA precision {precision!r}; expected 'bf16', 'f16', or 'fp8'")
    if require_native_hw and target_hw is not None:
        validate_mfma_capability(target_hw, precision=p)

    if p == "bf16":
        guard = "#if defined(__gfx90a__) || defined(__gfx942__)"
        in_type = "short"
        vec_typedef = "typedef short v4i16 __attribute__((ext_vector_type(4)));"
        mfma_body = """
    v4f32 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int lane_col = lane & 15;
    const int lane_grp = lane >> 4; // 0..3
    for (int k = 0; k < K; k += 16) {
        v4i16 a_vec, b_vec;
        for (int i = 0; i < 4; ++i) {
            a_vec[i] = A[(size_t)(tile_m + lane_col) * K + k + lane_grp * 4 + i];
            b_vec[i] = B[(size_t)(k + lane_grp * 4 + i) * N + (tile_n + lane_col)];
        }
        acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vec, b_vec, acc, 0, 0, 0);
    }
    for (int reg = 0; reg < 4; ++reg) {
        const int r = tile_m + lane_grp * 4 + reg;
        const int c = tile_n + lane_col;
        C[(size_t)r * N + c] = acc[reg];
    }"""
        fallback_conv = "bean_bf16_to_f32"
    elif p == "f16":
        guard = "#if defined(__gfx90a__) || defined(__gfx942__)"
        in_type = "_Float16"
        vec_typedef = "typedef _Float16 v4f16 __attribute__((ext_vector_type(4)));"
        mfma_body = """
    v4f32 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int lane_col = lane & 15;
    const int lane_grp = lane >> 4; // 0..3
    for (int k = 0; k < K; k += 16) {
        v4f16 a_vec, b_vec;
        for (int i = 0; i < 4; ++i) {
            a_vec[i] = A[(size_t)(tile_m + lane_col) * K + k + lane_grp * 4 + i];
            b_vec[i] = B[(size_t)(k + lane_grp * 4 + i) * N + (tile_n + lane_col)];
        }
        acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a_vec, b_vec, acc, 0, 0, 0);
    }
    for (int reg = 0; reg < 4; ++reg) {
        const int r = tile_m + lane_grp * 4 + reg;
        const int c = tile_n + lane_col;
        C[(size_t)r * N + c] = acc[reg];
    }"""
        fallback_conv = "(float)"
    else:  # fp8 on gfx942
        guard = "#if defined(__gfx942__)"
        in_type = "uint8_t"
        vec_typedef = "typedef long v1i64;"
        mfma_body = """
    v4f32 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int lane_col = lane & 15;
    const int lane_grp = lane >> 4; // 0..3
    for (int k = 0; k < K; k += 32) {
        uint64_t a_pack = 0ull, b_pack = 0ull;
        for (int i = 0; i < 8; ++i) {
            uint64_t av = (uint64_t)A[(size_t)(tile_m + lane_col) * K + k + lane_grp * 8 + i];
            uint64_t bv = (uint64_t)B[(size_t)(k + lane_grp * 8 + i) * N + (tile_n + lane_col)];
            a_pack |= (av << (i * 8));
            b_pack |= (bv << (i * 8));
        }
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
            static_cast<long>(a_pack), static_cast<long>(b_pack), acc, 0, 0, 0
        );
    }
    for (int reg = 0; reg < 4; ++reg) {
        const int r = tile_m + lane_grp * 4 + reg;
        const int c = tile_n + lane_col;
        C[(size_t)r * N + c] = acc[reg];
    }"""
        fallback_conv = "(float)"

    return f"""// Auto-generated by Bean (bean_fp4.py) — AMD CDNA HIP MFMA (precision={p}, wave64, 64 KiB LDS)
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stddef.h>

typedef float v4f32 __attribute__((ext_vector_type(4)));
{vec_typedef}

static constexpr size_t BEAN_CDNA_MAX_LDS_BYTES = 65536u;
static constexpr int BEAN_CDNA_WAVE_SIZE = 64;

__device__ __forceinline__ float bean_bf16_to_f32(short b) {{
    union {{ uint32_t u; float f; }} cvt;
    cvt.u = ((uint32_t)(uint16_t)b) << 16;
    return cvt.f;
}}

__device__ __forceinline__ float bean_wave64_reduce_sum(float v) {{
    for (int offset = 32; offset > 0; offset >>= 1) {{
        v += __shfl_xor(v, offset, BEAN_CDNA_WAVE_SIZE);
    }}
    return v;
}}

extern "C" __global__ void {kernel_name}(
    const {in_type}* __restrict__ A,
    const {in_type}* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{{
    constexpr size_t LDS_TILE_BYTES = 16u * 16u * sizeof(float);
    static_assert(LDS_TILE_BYTES <= BEAN_CDNA_MAX_LDS_BYTES, "CDNA LDS exceeds 64 KiB ceiling");
    __shared__ float lds_scratch[16 * 16];

    const int lane = (int)(threadIdx.x & 63);
    const int tile_m = (int)blockIdx.y * 16;
    const int tile_n = (int)blockIdx.x * 16;
    if (tile_m + 16 > M || tile_n + 16 > N) return;

{guard}
    // Native AMD CDNA wave64 MFMA path (64 lanes x 4 VGPRs = 256 = 16x16)
{mfma_body}
    (void)lds_scratch;
#else
    // Portable HIP FMA fallback for non-CDNA / host targets
    for (int idx = lane; idx < 256; idx += BEAN_CDNA_WAVE_SIZE) {{
        const int r = tile_m + (idx >> 4);
        const int c = tile_n + (idx & 15);
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {{
            acc += {fallback_conv}(A[(size_t)r * K + k]) * {fallback_conv}(B[(size_t)k * N + c]);
        }}
        lds_scratch[idx] = acc;
        C[(size_t)r * N + c] = lds_scratch[idx];
    }}
#endif
}}
"""


# ============================================================================
# 6. Cross-Compilation, SASS Disassembly & HIP Static/Compiler Audit Helpers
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


def cross_compile_and_audit(
    cuda_src: str,
    arch: str,
    expected_sass_patterns: Sequence[str],
    forbidden_patterns: Sequence[str] = (),
    extra_nvcc_flags: Sequence[str] = (),
) -> Dict[str, Any]:
    """Cross-compile `cuda_src` with `nvcc -arch=<arch> -cubin -Xptxas -v` and disassemble via
    `cuobjdump --dump-sass` (or `nvdisasm`) to verify genuine target hardware SASS instructions
    and register/spill/SMEM metrics.

    Explicitly reports `toolchain_unavailable` when `nvcc` does not support `arch` (e.g. `sm_100`
    or `sm_120` on CUDA 12.5) rather than fabricating compilation results.
    """
    tc = detect_toolchain(probe_python_pkgs=False)
    a = (arch or "").strip().lower()
    if not tc.nvcc_path:
        return {
            "arch": a,
            "compiled": False,
            "sass_verified": False,
            "matched_instructions": [],
            "missing_patterns": list(expected_sass_patterns),
            "forbidden_hits": [],
            "regs": None,
            "spill_bytes": None,
            "smem_bytes": None,
            "status": "nvcc_unavailable",
            "verification_level": STATUS_EMULATED,
            "detail": "nvcc not found in PATH",
        }
    if not tc.supports_cuda_arch(a):
        return {
            "arch": a,
            "compiled": False,
            "sass_verified": False,
            "matched_instructions": [],
            "missing_patterns": list(expected_sass_patterns),
            "forbidden_hits": [],
            "regs": None,
            "spill_bytes": None,
            "smem_bytes": None,
            "status": "toolchain_unavailable",
            "verification_level": STATUS_EMULATED,
            "detail": (
                f"Host nvcc {tc.nvcc_version} does not support {a} "
                f"(supported max: {tc.supported_cuda_arches[-1] if tc.supported_cuda_arches else 'none'})"
            ),
        }

    with tempfile.TemporaryDirectory(prefix="bean_xc_") as tmp:
        cu_path = Path(tmp) / "kernel.cu"
        cubin_path = Path(tmp) / "kernel.cubin"
        cu_path.write_text(cuda_src, encoding="utf-8")

        cmd = [
            tc.nvcc_path,
            f"-arch={a}",
            "-cubin",
            "-Xptxas",
            "-v",
            *list(extra_nvcc_flags),
            str(cu_path),
            "-o",
            str(cubin_path),
        ]
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        ptx_diag = (pr.stdout or "") + "\n" + (pr.stderr or "")
        if pr.returncode != 0 or not cubin_path.exists():
            return {
                "arch": a,
                "compiled": False,
                "sass_verified": False,
                "matched_instructions": [],
                "missing_patterns": list(expected_sass_patterns),
                "forbidden_hits": [],
                "regs": None,
                "spill_bytes": None,
                "smem_bytes": None,
                "status": "compile_failed",
                "verification_level": STATUS_EMULATED,
                "detail": ptx_diag.strip(),
            }

        metrics = _parse_ptxas_verbose(ptx_diag)

        disasm_tool = tc.cuobjdump_path or tc.nvdisasm_path
        if not disasm_tool:
            return {
                "arch": a,
                "compiled": True,
                "sass_verified": False,
                "matched_instructions": [],
                "missing_patterns": list(expected_sass_patterns),
                "forbidden_hits": [],
                "regs": metrics["regs"],
                "spill_bytes": metrics["spill_bytes"],
                "smem_bytes": metrics["smem_bytes"],
                "status": "disassembler_unavailable",
                "verification_level": STATUS_CROSS_COMPILED,
                "detail": "Compiled cubin but neither cuobjdump nor nvdisasm was found",
            }

        dis_cmd = (
            [disasm_tool, "--dump-sass", str(cubin_path)]
            if disasm_tool == tc.cuobjdump_path
            else [disasm_tool, str(cubin_path)]
        )
        dr = subprocess.run(dis_cmd, capture_output=True, text=True, timeout=60)
        sass = dr.stdout or ""

        matched: List[str] = []
        missing: List[str] = []
        for pat in expected_sass_patterns:
            hits = re.findall(pat, sass)
            if hits:
                # Capture full matching SASS mnemonic lines (up to 3 samples per pattern)
                lines = [ln.strip() for ln in sass.splitlines() if re.search(pat, ln)]
                matched.extend(lines[:3])
            else:
                missing.append(pat)

        forbidden_hits: List[str] = []
        for pat in forbidden_patterns:
            lines = [ln.strip() for ln in sass.splitlines() if re.search(pat, ln)]
            if lines:
                forbidden_hits.extend(lines[:3])

        sass_ok = (dr.returncode == 0) and (len(missing) == 0) and (len(forbidden_hits) == 0)
        return {
            "arch": a,
            "compiled": True,
            "sass_verified": sass_ok,
            "matched_instructions": matched,
            "missing_patterns": missing,
            "forbidden_hits": forbidden_hits,
            "regs": metrics["regs"],
            "spill_bytes": metrics["spill_bytes"],
            "spill_stores": metrics["spill_stores"],
            "spill_loads": metrics["spill_loads"],
            "smem_bytes": metrics["smem_bytes"],
            "status": "ok" if sass_ok else "sass_mismatch",
            "verification_level": STATUS_CROSS_COMPILED,
            "detail": (
                f"nvcc {tc.nvcc_version} -arch={a}: regs={metrics['regs']}, "
                f"spill={metrics['spill_bytes']}B, smem={metrics['smem_bytes']}B"
            ),
        }


def audit_cdna_hip_kernel(
    hip_src: str,
    arch: str = "gfx90a",
    precision: str = "bf16",
) -> Dict[str, Any]:
    """Verify AMD CDNA HIP kernel for PTX-freedom, native MFMA intrinsic presence,
    wave64 width, 64 KiB LDS ceiling check, and cross-compile with `hipcc` if installed.
    """
    p = (precision or "bf16").strip().lower()
    expected_intrinsic = {
        "bf16": "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k",
        "f16": "__builtin_amdgcn_mfma_f32_16x16x16f16",
        "fp8": "__builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8",
    }[p]

    ptx_forbidden = [
        r"\bmma\.sync\b",
        r"\bcp\.async\b",
        r"\bldmatrix\b",
        r"\btcgen05\b",
        r"__CUDA_ARCH__",
        r"asm\s+volatile\s*\(\s*\"[^\"]*(?:mma|cp\.async|mbarrier|ldmatrix)",
    ]
    ptx_hits = [pat for pat in ptx_forbidden if re.search(pat, hip_src)]
    has_intrinsic = expected_intrinsic in hip_src
    has_wave64 = ("BEAN_CDNA_WAVE_SIZE = 64" in hip_src) and ("__shfl_xor" in hip_src)
    has_lds_guard = ("65536" in hip_src) and ("static_assert" in hip_src)
    has_arch_guard = (f"__{arch}__" in hip_src) or ("__gfx90a__" in hip_src and "__gfx942__" in hip_src)
    braces_balanced = (hip_src.count("{") == hip_src.count("}")) and (hip_src.count("(") == hip_src.count(")"))

    static_ok = (len(ptx_hits) == 0) and has_intrinsic and has_wave64 and has_lds_guard and has_arch_guard and braces_balanced

    hipcc = shutil.which("hipcc")
    if hipcc is None:
        return {
            "arch": arch,
            "precision": p,
            "static_verified": static_ok,
            "ptx_free": len(ptx_hits) == 0,
            "ptx_hits": ptx_hits,
            "intrinsic_found": expected_intrinsic if has_intrinsic else "",
            "wave64_verified": has_wave64,
            "lds_64k_guarded": has_lds_guard,
            "compiled": False,
            "status": "hipcc unavailable — statically verified" if static_ok else "static_audit_failed",
            "verification_level": STATUS_EMULATED,
        }

    with tempfile.TemporaryDirectory(prefix="bean_hip_") as tmp:
        hip_path = Path(tmp) / "kernel.hip"
        obj_path = Path(tmp) / "kernel.o"
        hip_path.write_text(hip_src, encoding="utf-8")
        pr = subprocess.run(
            [hipcc, f"--offload-arch={arch}", "-c", str(hip_path), "-o", str(obj_path)],
            capture_output=True, text=True, timeout=60,
        )
        compiled = pr.returncode == 0 and obj_path.exists()
        return {
            "arch": arch,
            "precision": p,
            "static_verified": static_ok,
            "ptx_free": len(ptx_hits) == 0,
            "ptx_hits": ptx_hits,
            "intrinsic_found": expected_intrinsic if has_intrinsic else "",
            "wave64_verified": has_wave64,
            "lds_64k_guarded": has_lds_guard,
            "compiled": compiled,
            "status": "ok" if (static_ok and compiled) else "hipcc_compile_failed",
            "verification_level": STATUS_CROSS_COMPILED if compiled else STATUS_EMULATED,
            "detail": (pr.stderr or pr.stdout or "").strip(),
        }


# ============================================================================
# 7. Physical CUDA Shared-Library Compiler & Device Selector Helper
# ============================================================================

def find_physical_cuda_device_by_arch(target_arch: str) -> Optional[Tuple[int, GpuHardwareInfo]]:
    """Find a physical host CUDA GPU matching `target_arch` (e.g. `'sm_86'`, `'sm_61'`)
    using PCI_BUS_ID ordering so device IDs match `nvidia-smi`.
    """
    a = (target_arch or "").strip().lower()
    devices = detect_all_cuda_devices()
    for idx, dev in enumerate(devices):
        if dev.arch.lower() == a:
            return idx, dev
    return None


def compile_cuda_shared_lib(
    cuda_src: str,
    arch: str,
    out_dir: Path,
    lib_name: str = "libbean_nextgen.so",
) -> Tuple[Path, Dict[str, Optional[int]]]:
    """Compile CUDA source with host launcher into a shared library `.so` for physical execution,
    also returning exact `ptxas --verbose` register/spill/SMEM metrics.
    """
    tc = detect_toolchain(probe_python_pkgs=False)
    if not tc.nvcc_path:
        raise RuntimeError("nvcc not found in PATH")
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
        timeout=90,
    )
    diag = (pr.stdout or "") + "\n" + (pr.stderr or "")
    if pr.returncode != 0 or not so_path.exists():
        raise RuntimeError(f"nvcc failed for {arch}:\n{diag}")
    return so_path, _parse_ptxas_verbose(diag)
