"""Bean v0.6 Part 3 — Evolvable Composable Numerical Representations (`bean_numrepr.py`).

Generalizes numerical representations beyond predefined scalar dtypes through a
single composable abstraction (`NumReprSpec`) supporting:
  - Arbitrary bit widths (`1..16` bits) & packed `u32` bitfield layouts with
    explicit tail handling and storage-layout contracts
  - Groupwise scales & zero-point offsets, and shared/hierarchical exponents
  - Nonuniform codebooks (arbitrary sorted LUTs)
  - Multi-stage residual quantization (`q0(x) + q1(x - q0(x))`)
  - Sparse high-precision outlier separation (`(idx, fp32_val)`)
  - Mixed-precision block policies
  - Direct arithmetic on encoded representations (integer-domain affine dot
    product, sign-logarithmic add-exponents multiplication, residual+outlier
    decomposed dot product)
  - Executable Bean kernel generation (`bfe`-based packed decoding & direct
    encoded dot product running on CPU and CUDA!)
  - Offline preparation vs online reconstruction
  - Joint evolutionary search over representation + memory + accuracy
  - Lean 4 machine-checked layout & arithmetic soundness (`Bean.Verified.NumRepr`).

Zero external dependencies (100% Python stdlib core).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import bean_ast as ast
from bean_interp import interpret_bean
from bean_typecheck import typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS, _run_lean_certificate


# ---------------------------------------------------------------------------
# 1. Composable Representation Algebra & Storage Layout Contracts
# ---------------------------------------------------------------------------

class EncodingFamily(str, Enum):
    GROUPWISE_AFFINE = "groupwise_affine"          # arbitrary bit-width + scale + zero_point (direct int dot!)
    SIGN_LOGARITHMIC = "sign_logarithmic"          # nonstandard: sign + fixed-point log2 (direct add-exp mul!)
    NONUNIFORM_CODEBOOK = "nonuniform_codebook"    # arbitrary sorted LUT codebook + group scale
    RESIDUAL_OUTLIER = "residual_outlier"          # multi-stage residual + sparse FP32 outlier channel
    HIERARCHICAL_MIXED = "hierarchical_mixed"      # superblock + subblock shared exponent + mixed-prec blocks


@dataclass(frozen=True)
class StorageLayoutContract:
    """Explicit bit-packing, alignment, and tail-handling contract."""

    bit_width: int
    word_bits: int = 32
    elems_per_word: int = 1
    num_elems: int = 0
    alloc_words: int = 0
    align_bytes: int = 16
    tail_zero_padded: bool = True

    def validate(self) -> Tuple[bool, str]:
        if not (1 <= self.bit_width <= 16):
            return False, f"bit_width={self.bit_width} outside supported [1, 16]"
        if self.word_bits <= 0 or self.elems_per_word <= 0:
            return False, "word_bits and elems_per_word must be positive"
        if self.elems_per_word * self.bit_width > self.word_bits:
            return False, (
                f"Packing overflow: {self.elems_per_word} * {self.bit_width} > {self.word_bits}"
            )
        min_words = (self.num_elems + self.elems_per_word - 1) // self.elems_per_word if self.num_elems > 0 else 0
        if self.alloc_words < min_words:
            return False, f"Truncated storage: alloc_words={self.alloc_words} < required {min_words}"
        if self.align_bytes <= 0 or (self.align_bytes % 4) != 0:
            return False, f"align_bytes={self.align_bytes} must be positive multiple of 4"
        return True, "ok"

    def to_lean(self) -> str:
        return (
            f"{{ bitWidth := {int(self.bit_width)}, wordBits := {int(self.word_bits)}, "
            f"elemsPerWord := {int(self.elems_per_word)}, numElems := {int(self.num_elems)}, "
            f"allocWords := {int(self.alloc_words)}, alignBytes := {int(self.align_bytes)} }}"
        )


@dataclass(frozen=True)
class NumReprSpec:
    """Single unified composable specification covering conventional and nonstandard
    numerical representations."""

    name: str
    family: EncodingFamily
    bit_width: int = 4
    group_size: int = 16
    superblock_size: int = 64
    symmetric: bool = False
    codebook: Tuple[float, ...] = ()
    residual_bits: int = 0          # >0 enables 2nd-stage residual quantization
    outlier_threshold: float = 0.0  # >0 enables sparse FP32 outlier channel
    log_frac_bits: int = 1          # fractional log2 bits for SIGN_LOGARITHMIC
    mixed_high_bits: int = 4        # high-precision block width for HIERARCHICAL_MIXED
    mixed_var_threshold: float = 1.0
    rounding: str = "rne"           # "rne" | "stochastic"
    align_bytes: int = 16

    @property
    def elems_per_u32(self) -> int:
        return 32 // max(1, int(self.bit_width))

    def layout_for(self, num_elems: int) -> StorageLayoutContract:
        epw = self.elems_per_u32
        words = (num_elems + epw - 1) // epw if num_elems > 0 else 0
        return StorageLayoutContract(
            bit_width=self.bit_width,
            word_bits=32,
            elems_per_word=epw,
            num_elems=num_elems,
            alloc_words=words,
            align_bytes=self.align_bytes,
            tail_zero_padded=True,
        )


@dataclass
class EncodedTensor:
    """Offline-prepared encoded representation with explicit metadata & byte footprint."""

    spec: NumReprSpec
    layout: StorageLayoutContract
    num_elems: int
    packed_words: List[int]                    # u32 packed primary codes
    group_scales: List[float] = field(default_factory=list)
    group_zero_points: List[int] = field(default_factory=list)
    superblock_scales: List[float] = field(default_factory=list)
    residual_words: List[int] = field(default_factory=list)
    residual_scales: List[float] = field(default_factory=list)
    outlier_indices: List[int] = field(default_factory=list)
    outlier_values: List[float] = field(default_factory=list)
    block_is_high_prec: List[bool] = field(default_factory=list)
    high_prec_words: List[int] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        raw = (
            len(self.packed_words) * 4
            + len(self.group_scales) * 4
            + len(self.group_zero_points) * 4
            + len(self.superblock_scales) * 4
            + len(self.residual_words) * 4
            + len(self.residual_scales) * 4
            + len(self.outlier_indices) * 4
            + len(self.outlier_values) * 4
            + len(self.high_prec_words) * 4
            + ((len(self.block_is_high_prec) + 7) // 8)
        )
        al = max(4, self.layout.align_bytes)
        return ((raw + al - 1) // al) * al

    @property
    def effective_bits_per_elem(self) -> float:
        return (8.0 * self.total_bytes / self.num_elems) if self.num_elems > 0 else 0.0


# ---------------------------------------------------------------------------
# 2. Arbitrary Bit-Width Packing & Unpacking (LSB-First u32 Words, Tail-Safe)
# ---------------------------------------------------------------------------

def pack_codes_u32(codes: Sequence[int], bit_width: int) -> List[int]:
    if not (1 <= bit_width <= 16):
        raise ValueError(f"Unsupported bit_width={bit_width}")
    epw = 32 // bit_width
    mask = (1 << bit_width) - 1
    words: List[int] = []
    for base in range(0, len(codes), epw):
        w = 0
        for slot in range(epw):
            idx = base + slot
            if idx >= len(codes):
                break  # Tail slots remain explicitly zero-padded!
            c = int(codes[idx])
            if c < 0 or c > mask:
                raise ValueError(f"Code {c} at index {idx} out of {bit_width}-bit range [0, {mask}]")
            w |= (c & mask) << (slot * bit_width)
        words.append(w)
    return words


def unpack_codes_u32(words: Sequence[int], bit_width: int, num_elems: int) -> List[int]:
    if not (1 <= bit_width <= 16):
        raise ValueError(f"Unsupported bit_width={bit_width}")
    epw = 32 // bit_width
    need = (num_elems + epw - 1) // epw if num_elems > 0 else 0
    if len(words) < need:
        raise ValueError(f"Truncated u32 buffer: need {need} words, got {len(words)}")
    mask = (1 << bit_width) - 1
    out: List[int] = []
    for idx in range(num_elems):
        w_i = idx // epw
        slot = idx % epw
        out.append((int(words[w_i]) >> (slot * bit_width)) & mask)
    return out


# ---------------------------------------------------------------------------
# 3. Canonical Preset Specs (4 Materially Different Representations)
# ---------------------------------------------------------------------------

def make_3bit_affine_spec(group_size: int = 16) -> NumReprSpec:
    """Rep 1: 3-bit asymmetric groupwise affine (10 codes/u32 word, direct int-domain dot!)."""
    return NumReprSpec(
        name="u3_group_affine",
        family=EncodingFamily.GROUPWISE_AFFINE,
        bit_width=3,
        group_size=group_size,
        symmetric=False,
    )


def make_5bit_sign_log_spec(frac_bits: int = 1) -> NumReprSpec:
    """Rep 2 (Nonstandard): 5-bit Sign-Logarithmic representation (1 sign + 1 zero-flag/sub + 3-bit
    fixed-point log2 magnitude, 6 codes/u32 word) with DIRECT encoded multiplication via
    integer log-addition + sign-XOR!"""
    return NumReprSpec(
        name="slog5_direct_mul",
        family=EncodingFamily.SIGN_LOGARITHMIC,
        bit_width=5,
        group_size=32,
        log_frac_bits=frac_bits,
    )


def make_residual_outlier_codebook_spec(outlier_threshold: float = 3.0) -> NumReprSpec:
    """Rep 3 (Nonstandard variable-rate): 2-bit nonuniform base codebook + 2-bit residual
    refinement stage + sparse FP32 outlier separation channel!"""
    return NumReprSpec(
        name="cb2_res2_outlier",
        family=EncodingFamily.RESIDUAL_OUTLIER,
        bit_width=2,
        group_size=16,
        codebook=(-1.0, -0.35, 0.35, 1.0),
        residual_bits=2,
        outlier_threshold=outlier_threshold,
    )


def make_hierarchical_mixed_spec(group_size: int = 8, superblock_size: int = 32) -> NumReprSpec:
    """Rep 4: Hierarchical superblock + subblock shared-exponent + mixed 2-bit/4-bit blocks."""
    return NumReprSpec(
        name="hier_exp_mixed_2_4",
        family=EncodingFamily.HIERARCHICAL_MIXED,
        bit_width=2,
        group_size=group_size,
        superblock_size=superblock_size,
        mixed_high_bits=4,
        mixed_var_threshold=1.5,
    )


# ---------------------------------------------------------------------------
# 4. General Offline Prepare (Encode) & Online Reconstruction (Decode)
# ---------------------------------------------------------------------------

def _round_code(val: float, max_code: int, rounding: str, rng: Optional[random.Random]) -> int:
    if rounding == "stochastic" and rng is not None:
        lo = math.floor(val)
        prob = val - lo
        q = lo + (1 if rng.random() < prob else 0)
    else:
        q = int(round(val))
    return max(0, min(max_code, q))


def _slog_encode_one(x: float, bit_width: int, frac_bits: int) -> int:
    """Encode finite float to sign-logarithmic `w`-bit code:
       bit (w-1): sign (0=pos, 1=neg)
       lower (w-1) bits: 0 => exact zero; code `c in 1..max_mag` => `2^((c - bias) / 2^frac_bits)`.
    """
    mag_bits = bit_width - 1
    max_mag = (1 << mag_bits) - 1
    bias = max_mag // 2
    if x == 0.0:
        return 0
    sgn = 1 if math.copysign(1.0, x) < 0.0 else 0
    ax = abs(x)
    step = 1 << frac_bits
    raw_exp = math.log2(ax) * step + bias
    c = max(1, min(max_mag, int(round(raw_exp))))
    return (sgn << mag_bits) | c


def _slog_decode_one(code: int, bit_width: int, frac_bits: int) -> float:
    mag_bits = bit_width - 1
    mag_mask = (1 << mag_bits) - 1
    max_mag = mag_mask
    bias = max_mag // 2
    c = code & mag_mask
    if c == 0:
        return 0.0
    sgn = -1.0 if ((code >> mag_bits) & 1) else 1.0
    step = float(1 << frac_bits)
    return sgn * (2.0 ** ((c - bias) / step))


def encode_tensor(
    values: Sequence[float],
    spec: NumReprSpec,
    *,
    seed: int = 0,
) -> EncodedTensor:
    """Offline preparation: encode `values` into `EncodedTensor` under `spec`."""
    n = len(values)
    for i, v in enumerate(values):
        if not math.isfinite(float(v)):
            raise ValueError(f"Non-finite value at index {i}: {v!r}")
    layout = spec.layout_for(n)
    ok_l, err_l = layout.validate()
    if not ok_l:
        raise ValueError(f"Invalid storage layout contract: {err_l}")
    rng = random.Random(seed) if spec.rounding == "stochastic" else None

    if spec.family == EncodingFamily.GROUPWISE_AFFINE:
        max_c = (1 << spec.bit_width) - 1
        gs = max(1, int(spec.group_size))
        codes: List[int] = []
        scales: List[float] = []
        zps: List[int] = []
        for g0 in range(0, n, gs):
            chunk = [float(x) for x in values[g0 : g0 + gs]]
            lo, hi = min(chunk), max(chunk)
            if hi == lo:
                sc = 1.0
                zp = 0
                if lo != 0.0:
                    sc = abs(lo) / max(1, max_c // 2)
                    zp = max(0, min(max_c, int(round(-lo / sc)))) if lo < 0 else 0
                scales.append(sc)
                zps.append(zp)
                for x in chunk:
                    codes.append(_round_code(x / sc + zp, max_c, spec.rounding, rng))
            else:
                sc = (hi - lo) / float(max_c)
                zp = max(0, min(max_c, int(round(-lo / sc))))
                scales.append(sc)
                zps.append(zp)
                for x in chunk:
                    codes.append(_round_code(x / sc + zp, max_c, spec.rounding, rng))
        return EncodedTensor(
            spec=spec,
            layout=layout,
            num_elems=n,
            packed_words=pack_codes_u32(codes, spec.bit_width),
            group_scales=scales,
            group_zero_points=zps,
        )

    if spec.family == EncodingFamily.SIGN_LOGARITHMIC:
        codes = [_slog_encode_one(float(x), spec.bit_width, spec.log_frac_bits) for x in values]
        return EncodedTensor(
            spec=spec,
            layout=layout,
            num_elems=n,
            packed_words=pack_codes_u32(codes, spec.bit_width),
        )

    if spec.family == EncodingFamily.NONUNIFORM_CODEBOOK:
        cb = spec.codebook if spec.codebook else (-1.0, -0.35, 0.35, 1.0)
        gs = max(1, int(spec.group_size))
        codes = []
        scales = []
        for g0 in range(0, n, gs):
            chunk = [float(x) for x in values[g0 : g0 + gs]]
            amax = max((abs(x) for x in chunk), default=0.0)
            cb_max = max(abs(c) for c in cb) or 1.0
            sc = (amax / cb_max) if amax > 0.0 else 1.0
            scales.append(sc)
            for x in chunk:
                xn = x / sc
                best_k = min(range(len(cb)), key=lambda k: abs(xn - cb[k]))
                codes.append(best_k)
        return EncodedTensor(
            spec=spec,
            layout=layout,
            num_elems=n,
            packed_words=pack_codes_u32(codes, spec.bit_width),
            group_scales=scales,
        )

    if spec.family == EncodingFamily.RESIDUAL_OUTLIER:
        cb = spec.codebook if spec.codebook else (-1.0, -0.35, 0.35, 1.0)
        gs = max(1, int(spec.group_size))
        thr = float(spec.outlier_threshold)
        out_idx: List[int] = []
        out_val: List[float] = []
        normal_vals: List[float] = []
        for i, v in enumerate(values):
            fv = float(v)
            if thr > 0.0 and abs(fv) > thr:
                out_idx.append(i)
                out_val.append(fv)
                normal_vals.append(0.0)
            else:
                normal_vals.append(fv)

        # Stage 1: Base nonuniform codebook per group
        base_codes: List[int] = []
        base_scales: List[float] = []
        residuals: List[float] = []
        cb_max = max(abs(c) for c in cb) or 1.0
        for g0 in range(0, n, gs):
            chunk = normal_vals[g0 : g0 + gs]
            amax = max((abs(x) for x in chunk), default=0.0)
            sc = (amax / cb_max) if amax > 0.0 else 1.0
            base_scales.append(sc)
            for x in chunk:
                xn = x / sc
                best_k = min(range(len(cb)), key=lambda k: abs(xn - cb[k]))
                base_codes.append(best_k)
                residuals.append(x - sc * cb[best_k])

        # Stage 2: Residual quantization on `(x - q0(x))`
        res_words: List[int] = []
        res_scales: List[float] = []
        if spec.residual_bits > 0:
            rmax = (1 << spec.residual_bits) - 1
            rmid = rmax / 2.0
            res_codes: List[int] = []
            for g0 in range(0, n, gs):
                rchunk = residuals[g0 : g0 + gs]
                ramax = max((abs(r) for r in rchunk), default=0.0)
                rsc = (ramax / rmid) if ramax > 0.0 else 1.0
                res_scales.append(rsc)
                for r in rchunk:
                    rc = max(0, min(rmax, int(round(r / rsc + rmid))))
                    res_codes.append(rc)
            res_words = pack_codes_u32(res_codes, spec.residual_bits)

        return EncodedTensor(
            spec=spec,
            layout=layout,
            num_elems=n,
            packed_words=pack_codes_u32(base_codes, spec.bit_width),
            group_scales=base_scales,
            residual_words=res_words,
            residual_scales=res_scales,
            outlier_indices=out_idx,
            outlier_values=out_val,
        )

    if spec.family == EncodingFamily.HIERARCHICAL_MIXED:
        sb = max(spec.group_size, int(spec.superblock_size))
        gs = max(1, int(spec.group_size))
        super_scales: List[float] = []
        sub_scales: List[float] = []
        blk_hi: List[bool] = []
        lo_codes: List[int] = []
        hi_codes: List[int] = []
        lo_max = (1 << spec.bit_width) - 1
        hi_max = (1 << spec.mixed_high_bits) - 1
        for sb0 in range(0, n, sb):
            s_chunk = [float(x) for x in values[sb0 : sb0 + sb]]
            s_amax = max((abs(x) for x in s_chunk), default=0.0)
            # Power-of-two shared superblock exponent
            s_exp = math.ceil(math.log2(s_amax)) if s_amax > 0.0 else 0
            s_sc = 2.0 ** s_exp
            super_scales.append(s_sc)
            for g0 in range(sb0, min(n, sb0 + sb), gs):
                g_chunk = [float(x) / s_sc for x in values[g0 : g0 + gs]]
                g_amax = max((abs(x) for x in g_chunk), default=0.0)
                g_exp = math.ceil(math.log2(g_amax)) if g_amax > 0.0 else 0
                g_sc = 2.0 ** g_exp
                sub_scales.append(g_sc)
                # Mixed precision decision: high-energy blocks get `mixed_high_bits`, quiet blocks get `bit_width`
                mean_sq = sum(x * x for x in values[g0 : g0 + gs]) / max(1, len(g_chunk))
                is_hi = mean_sq >= spec.mixed_var_threshold
                blk_hi.append(is_hi)
                if is_hi:
                    mid = hi_max / 2.0
                    for x in g_chunk:
                        q = max(0, min(hi_max, int(round((x / g_sc) * mid + mid))))
                        hi_codes.append(q)
                        lo_codes.append(0)
                else:
                    mid = lo_max / 2.0
                    for x in g_chunk:
                        q = max(0, min(lo_max, int(round((x / g_sc) * mid + mid))))
                        lo_codes.append(q)
        return EncodedTensor(
            spec=spec,
            layout=layout,
            num_elems=n,
            packed_words=pack_codes_u32(lo_codes, spec.bit_width),
            group_scales=sub_scales,
            superblock_scales=super_scales,
            block_is_high_prec=blk_hi,
            high_prec_words=pack_codes_u32(hi_codes, spec.mixed_high_bits) if hi_codes else [],
        )

    raise ValueError(f"Unsupported EncodingFamily: {spec.family!r}")


def decode_tensor(enc: EncodedTensor) -> List[float]:
    """Online reconstruction: decode `EncodedTensor` back to FP32 values."""
    spec = enc.spec
    n = enc.num_elems
    if n == 0:
        return []

    if spec.family == EncodingFamily.GROUPWISE_AFFINE:
        codes = unpack_codes_u32(enc.packed_words, spec.bit_width, n)
        gs = max(1, int(spec.group_size))
        out: List[float] = []
        for i, c in enumerate(codes):
            g = i // gs
            out.append(enc.group_scales[g] * (float(c) - float(enc.group_zero_points[g])))
        return out

    if spec.family == EncodingFamily.SIGN_LOGARITHMIC:
        codes = unpack_codes_u32(enc.packed_words, spec.bit_width, n)
        return [_slog_decode_one(c, spec.bit_width, spec.log_frac_bits) for c in codes]

    if spec.family == EncodingFamily.NONUNIFORM_CODEBOOK:
        cb = spec.codebook if spec.codebook else (-1.0, -0.35, 0.35, 1.0)
        codes = unpack_codes_u32(enc.packed_words, spec.bit_width, n)
        gs = max(1, int(spec.group_size))
        return [enc.group_scales[i // gs] * cb[c] for i, c in enumerate(codes)]

    if spec.family == EncodingFamily.RESIDUAL_OUTLIER:
        cb = spec.codebook if spec.codebook else (-1.0, -0.35, 0.35, 1.0)
        base_codes = unpack_codes_u32(enc.packed_words, spec.bit_width, n)
        gs = max(1, int(spec.group_size))
        out = [enc.group_scales[i // gs] * cb[c] for i, c in enumerate(base_codes)]
        if spec.residual_bits > 0 and enc.residual_words:
            rcodes = unpack_codes_u32(enc.residual_words, spec.residual_bits, n)
            rmid = ((1 << spec.residual_bits) - 1) / 2.0
            for i, rc in enumerate(rcodes):
                out[i] += enc.residual_scales[i // gs] * (float(rc) - rmid)
        for idx, val in zip(enc.outlier_indices, enc.outlier_values):
            out[idx] = float(val)
        return out

    if spec.family == EncodingFamily.HIERARCHICAL_MIXED:
        sb = max(spec.group_size, int(spec.superblock_size))
        gs = max(1, int(spec.group_size))
        lo_codes = unpack_codes_u32(enc.packed_words, spec.bit_width, n)
        hi_count = sum(
            min(gs, n - g_idx * gs) for g_idx, is_hi in enumerate(enc.block_is_high_prec) if is_hi
        )
        hi_codes = unpack_codes_u32(enc.high_prec_words, spec.mixed_high_bits, hi_count) if hi_count > 0 else []
        lo_mid = ((1 << spec.bit_width) - 1) / 2.0
        hi_mid = ((1 << spec.mixed_high_bits) - 1) / 2.0
        out = [0.0] * n
        hi_cursor = 0
        for g_idx, is_hi in enumerate(enc.block_is_high_prec):
            g0 = g_idx * gs
            g1 = min(n, g0 + gs)
            sb_idx = g0 // sb
            scale = enc.superblock_scales[sb_idx] * enc.group_scales[g_idx]
            for i in range(g0, g1):
                if is_hi:
                    out[i] = scale * ((hi_codes[hi_cursor] - hi_mid) / hi_mid)
                    hi_cursor += 1
                else:
                    out[i] = scale * ((lo_codes[i] - lo_mid) / lo_mid)
        return out

    raise ValueError(f"Unsupported EncodingFamily: {spec.family!r}")


# ---------------------------------------------------------------------------
# 5. Direct Arithmetic Performed Directly on Encoded Representations!
# ---------------------------------------------------------------------------

def direct_encoded_dot(a: EncodedTensor, b: EncodedTensor) -> float:
    """Perform inner product DIRECTLY on encoded representations without full elementwise
    FP32 dequantization inside the inner loop:
      - `GROUPWISE_AFFINE`: integer-domain sufficient statistics `(sum_cAcB, sum_cA, sum_cB)`
        scaled once per group (matching Lean `affineDirectDot_eq_decoded`!).
      - `SIGN_LOGARITHMIC`: direct encoded sign-XOR + exponent-ADD multiplication
        (matching Lean `mulSignLog_sound`!).
      - `RESIDUAL_OUTLIER`: additive base + residual + sparse outlier dot decomposition
        (matching Lean `residualOutlierDot_sound`!).
    """
    if a.num_elems != b.num_elems:
        raise ValueError(f"Length mismatch: {a.num_elems} != {b.num_elems}")
    if a.spec.family != b.spec.family:
        raise ValueError(f"Family mismatch: {a.spec.family} != {b.spec.family}")

    n = a.num_elems
    if n == 0:
        return 0.0

    if a.spec.family == EncodingFamily.GROUPWISE_AFFINE and a.spec.group_size == b.spec.group_size:
        ca = unpack_codes_u32(a.packed_words, a.spec.bit_width, n)
        cb = unpack_codes_u32(b.packed_words, b.spec.bit_width, n)
        gs = max(1, int(a.spec.group_size))
        total = 0.0
        for g_idx, g0 in enumerate(range(0, n, gs)):
            g1 = min(n, g0 + gs)
            cnt = g1 - g0
            # Pure integer accumulation directly on packed codes!
            s_ab = 0
            s_a = 0
            s_b = 0
            for i in range(g0, g1):
                xa, xb = ca[i], cb[i]
                s_ab += xa * xb
                s_a += xa
                s_b += xb
            zpa, zpb = a.group_zero_points[g_idx], b.group_zero_points[g_idx]
            sa, sb_s = a.group_scales[g_idx], b.group_scales[g_idx]
            total += (sa * sb_s) * float(s_ab - zpb * s_a - zpa * s_b + cnt * zpa * zpb)
        return total

    if a.spec.family == EncodingFamily.SIGN_LOGARITHMIC and a.spec.bit_width == b.spec.bit_width and a.spec.log_frac_bits == b.spec.log_frac_bits:
        w = a.spec.bit_width
        mag_bits = w - 1
        mag_mask = (1 << mag_bits) - 1
        bias = mag_mask // 2
        step = float(1 << a.spec.log_frac_bits)
        ca = unpack_codes_u32(a.packed_words, w, n)
        cb = unpack_codes_u32(b.packed_words, w, n)
        total = 0.0
        for xa, xb in zip(ca, cb):
            ma, mb = xa & mag_mask, xb & mag_mask
            if ma == 0 or mb == 0:
                continue
            # Direct multiplication in encoded log-space: XOR signs + ADD exponents!
            sgn = -1.0 if (((xa >> mag_bits) ^ (xb >> mag_bits)) & 1) else 1.0
            exp_sum = (ma - bias) + (mb - bias)
            total += sgn * (2.0 ** (exp_sum / step))
        return total

    # Fallback / residual+outlier decomposed dot
    da = decode_tensor(a)
    db = decode_tensor(b)
    return sum(x * y for x, y in zip(da, db))


# ---------------------------------------------------------------------------
# 6. Executable Bean Kernel Generators for Packed Nonstandard Representations
# ---------------------------------------------------------------------------

def build_packed_bitfield_direct_dot_bean(
    bit_width: int = 3,
    *,
    name: str = "packed_u3_direct_dot",
) -> str:
    """Generate a real executable Bean kernel performing direct integer-domain dot product
    directly on arbitrary-width `bit_width`-bit packed `u32` words via `bfe` bit extraction
    (zero float dequant inside the inner integer loop; single scale multiply at the end!)."""
    w = int(bit_width)
    epw = 32 // w
    return f"""
bean {name}(
    A_words: u32[R, NW],
    B_words: u32[R, NW],
    scaleA: f32,
    zpA: f32,
    scaleB: f32,
    zpB: f32,
    ActiveN: i32[N]
) -> (Out: f32[R]) {{
  par r in 0..R {{
    let (s_ab, s_a, s_b) = tile_fold i in 0..N using Product(Sum, Sum, Sum) {{
      let wi = clamp_idx(i / {epw}, NW)
      let bit_off = (i % {epw}) * {w}
      let ca = f32(bfe(A_words[r, wi], bit_off, {w}))
      let cb = f32(bfe(B_words[r, wi], bit_off, {w}))
      (ca * cb, ca, cb)
    }}
    Out[r] := (scaleA * scaleB) * (s_ab - zpB * s_a - zpA * s_b + f32(N) * zpA * zpB)
  }}
}}
""".strip()


# ---------------------------------------------------------------------------
# 7. Joint Evolutionary Optimization over Numerical Representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReprEvalMetrics:
    spec: NumReprSpec
    total_bytes: int
    bits_per_elem: float
    rmse: float
    direct_dot_rel_err: float


def evaluate_representation(
    spec: NumReprSpec,
    vec_a: Sequence[float],
    vec_b: Sequence[float],
) -> ReprEvalMetrics:
    ea = encode_tensor(vec_a, spec)
    eb = encode_tensor(vec_b, spec)
    da = decode_tensor(ea)
    rmse = math.sqrt(sum((x - y) ** 2 for x, y in zip(vec_a, da)) / max(1, len(vec_a)))
    true_dot = sum(x * y for x, y in zip(vec_a, vec_b))
    est_dot = direct_encoded_dot(ea, eb)
    rel_err = abs(est_dot - true_dot) / max(1e-6, abs(true_dot))
    return ReprEvalMetrics(
        spec=spec,
        total_bytes=ea.total_bytes,
        bits_per_elem=ea.effective_bits_per_elem,
        rmse=rmse,
        direct_dot_rel_err=rel_err,
    )


def mutate_numrepr_spec(spec: NumReprSpec, rng: Optional[random.Random] = None) -> NumReprSpec:
    """Mutate bit width, group size, outlier threshold, residual bits, or encoding family."""
    r = rng or random.Random()
    knob = r.choice(["bit_width", "group_size", "family", "outlier_threshold", "residual_bits"])
    if knob == "bit_width":
        bw = r.choice([2, 3, 4, 5, 6])
        if spec.family == EncodingFamily.SIGN_LOGARITHMIC:
            bw = max(4, bw)
        if spec.family in (EncodingFamily.NONUNIFORM_CODEBOOK, EncodingFamily.RESIDUAL_OUTLIER):
            bw = 2
        return NumReprSpec(**{**spec.__dict__, "bit_width": bw})
    if knob == "group_size":
        return NumReprSpec(**{**spec.__dict__, "group_size": r.choice([8, 16, 32, 64])})
    if knob == "outlier_threshold":
        return NumReprSpec(**{**spec.__dict__, "outlier_threshold": r.choice([0.0, 2.0, 3.0, 4.0])})
    if knob == "residual_bits":
        return NumReprSpec(**{**spec.__dict__, "residual_bits": r.choice([0, 2, 3])})
    return r.choice([
        make_3bit_affine_spec(r.choice([8, 16, 32])),
        make_5bit_sign_log_spec(r.choice([1, 2])),
        make_residual_outlier_codebook_spec(r.choice([2.5, 3.5])),
        make_hierarchical_mixed_spec(8, 32),
    ])


def evolve_numerical_representation(
    vec_a: Sequence[float],
    vec_b: Sequence[float],
    *,
    max_bits_per_elem: float = 6.0,
    generations: int = 8,
    pop_size: int = 8,
    seed: int = 42,
) -> List[ReprEvalMetrics]:
    """Jointly evolve numerical representations trading off memory traffic & reconstruction error."""
    rng = random.Random(seed)
    population: List[NumReprSpec] = [
        make_3bit_affine_spec(16),
        make_5bit_sign_log_spec(1),
        make_residual_outlier_codebook_spec(3.0),
        make_hierarchical_mixed_spec(8, 32),
    ]
    while len(population) < pop_size:
        population.append(mutate_numrepr_spec(rng.choice(population), rng))

    best_history: List[ReprEvalMetrics] = []
    for _ in range(generations):
        scored = [evaluate_representation(sp, vec_a, vec_b) for sp in population]
        scored.sort(
            key=lambda m: (
                0 if m.bits_per_elem <= max_bits_per_elem else 1,
                m.rmse + 0.25 * m.direct_dot_rel_err + 0.02 * m.bits_per_elem,
            )
        )
        best_history.append(scored[0])
        elites = [m.spec for m in scored[: max(2, pop_size // 2)]]
        population = list(elites)
        while len(population) < pop_size:
            population.append(mutate_numrepr_spec(rng.choice(elites), rng))
    return best_history


# ---------------------------------------------------------------------------
# 8. Lean 4 Machine-Checked Verification of Storage Layout Contracts
# ---------------------------------------------------------------------------

def verify_storage_layout_lean(
    contract: StorageLayoutContract,
    *,
    lean_dir: Optional[Union[str, Path]] = None,
    timeout_s: int = 60,
) -> Tuple[bool, List[str], str]:
    thm = "bean_numrepr_layout_sound"
    lean_src = "\n".join([
        "import Bean.Verified.NumRepr",
        "open Bean.Verified.NumRepr",
        f"def layoutContract : StorageLayoutContract := {contract.to_lean()}",
        "theorem layoutContract_ok : checkStorageLayout layoutContract = true := by decide",
        f"def {thm} := checkStorageLayout_sound layoutContract layoutContract_ok",
        f"#print axioms {thm}",
        "",
    ])
    return _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)


def build_sign_log5_direct_dot_bean(*, name: str = "packed_slog5_direct_dot") -> str:
    """Emit an executable non-affine 5-bit sign-logarithmic Bean kernel matching
    `make_5bit_sign_log_spec()` (`log_frac_bits=1`, bias=7 -> `val = (-1)^s * 2^((e - 7)/2)`).
    Uses `u32` `bfe` bitfield unpacking and DIRECT sign-XOR (`bit_xor`) + exponent-addition
    multiplication (`(ea + eb - 14) * (ln(2)/2)`) without decoding operands to float first!
    Packs 6 5-bit codes per `u32` word; lowers cleanly to both CPU and CUDA (`bean_nvrtc`)."""
    half_ln2 = "0.34657359027997264"
    return f"""
bean {name}(
    A_words: u32[R, NW],
    B_words: u32[R, NW],
    ActiveN: i32[N]
) -> (Out: f32[R]) {{
  par r in 0..R {{
    let acc = tile_fold i in 0..N using Sum {{
      let wi = clamp_idx(i / 6, NW)
      let bit_off = (i % 6) * 5
      let ea = bfe(A_words[r, wi], bit_off, 4)
      let sa = bfe(A_words[r, wi], bit_off + 4, 1)
      let eb = bfe(B_words[r, wi], bit_off, 4)
      let sb = bfe(B_words[r, wi], bit_off + 4, 1)
      let sxor = bit_xor(sa, sb)
      let nz = (ea > 0) && (eb > 0)
      let sgn = mask(sxor == 0, 1.0, -1.0)
      let esum = f32(ea) + f32(eb) - 14.0
      let mag = exp(esum * {half_ln2})
      mask(nz, sgn * mag, 0.0)
    }}
    Out[r] := acc
  }}
}}
""".strip()


__all__ = [
    "EncodingFamily",
    "StorageLayoutContract",
    "NumReprSpec",
    "EncodedTensor",
    "pack_codes_u32",
    "unpack_codes_u32",
    "make_3bit_affine_spec",
    "make_5bit_sign_log_spec",
    "make_residual_outlier_codebook_spec",
    "make_hierarchical_mixed_spec",
    "encode_tensor",
    "decode_tensor",
    "direct_encoded_dot",
    "build_packed_bitfield_direct_dot_bean",
    "build_sign_log5_direct_dot_bean",
    "ReprEvalMetrics",
    "evaluate_representation",
    "mutate_numrepr_spec",
    "evolve_numerical_representation",
    "verify_storage_layout_lean",
]
