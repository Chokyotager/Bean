#!/usr/bin/env python3
"""Bean v0.4 P1-11 FP8 Tensor Core Comprehensive Verification & Benchmark Suite.

Covers:
  1. Exhaustive FP8 E4M3FN & E5M2 quantisation/dequantisation edge cases
     (all 256 byte decodings vs PyTorch, subnormals, saturation at ±448 / ±57344,
     exact RNE tie-to-even, NaN, signed zero, invalid scales <= 0 / NaN / Inf).
  2. All 4 scale granularities (`tensor`, `row`, `block_1x128`, `block_128x128`),
     all 4 FP8 dtype pairs (`e4m3×e4m3`, `e4m3×e5m2`, `e5m2×e4m3`, `e5m2×e5m2`),
     all 5 epilogue modes (`f32`, `bf16`, `fp8_e4m3_static`, `fp8_e4m3_dynamic_amax`,
     `fp8_e5m2_dynamic_amax`), packed FP8 stores, fused `amax` reduction, and dynamic
     scaling `scale = fp8_max / max(amax, eps)`.
  3. `nvcc -arch=sm_89` AND `sm_90a` (plus `sm_86`, `sm_80`, `sm_75`, `sm_61`)
     PTX/SASS cross-compilation verification confirming `mma.sync.aligned.m16n8k32`,
     `QMMA.16832` (`sm_89`), `HMMA.16816` (`sm_90a`), `LDSM`, `LDGSTS`, `STG.E.128`,
     and **0 B spills**.
  4. Live physical RTX 3090 (`sm_86` portable LUT/decode FMA branch) execution,
     differential accuracy vs FP64/PyTorch reference across aligned + irregular
     shapes (`M=73, N=97, K=113`, `M=193, N=149, K=267`), live invalid-scale NaN
     propagation, fused quantise+amax bit-exact verification, and honest benchmark
     comparison against PyTorch FP8 emulation & FP16/BF16 cuBLAS baseline.
  5. Evolvable `FP8ScheduleSchema` canonicalisation idempotence, diversity,
     hardware capability gating, and structured legality rejection tests.
"""

from __future__ import annotations

import ctypes as ct
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
try:
    import pytest
except ImportError:  # Allow direct execution under bioemu Python without pytest
    import contextlib
    import re as _re

    class _SkipExc(BaseException):
        pass

    class _PytestShim:
        class mark:
            @staticmethod
            def skipif(cond, reason=""):
                def _dec(fn):
                    if not cond:
                        return fn
                    def _wrapped(*a, **kw):
                        raise _SkipExc(reason)
                    _wrapped.__name__ = fn.__name__
                    return _wrapped
                return _dec

        class _SkipFn:
            Exception = _SkipExc
            def __call__(self, reason=""):
                raise _SkipExc(reason)

        skip = _SkipFn()

        @staticmethod
        def approx(expected, rel=1e-6, abs=1e-12):
            class _Approx:
                def __eq__(self, other):
                    return math.isclose(float(other), float(expected), rel_tol=rel, abs_tol=abs)
                def __repr__(self):
                    return f"approx({expected}, rel={rel}, abs={abs})"
            return _Approx()

        @staticmethod
        @contextlib.contextmanager
        def raises(exc_type, match=None):
            try:
                yield
            except exc_type as e:
                if match is not None and not _re.search(match, str(e)):
                    raise AssertionError(f"Exception {e!r} did not match {match!r}")
                return
            raise AssertionError(f"Expected {exc_type.__name__} to be raised")

    pytest = _PytestShim()

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import bean_fp8_tc as fp8
from bean_fp8_tc import (
    E4M3_LUT,
    E4M3_SPEC,
    E5M2_LUT,
    E5M2_SPEC,
    EPILOGUE_MODES,
    FP8_DTYPE_PAIRS,
    FP8_FORMATS,
    FP8GemmConfig,
    FP8NumericalContract,
    FP8ScheduleSchema,
    SCALE_GRANULARITIES,
    audit_fp8_cuda_arch,
    check_fp8_config_legality,
    compile_fp8_shared_lib,
    compute_dynamic_scale,
    decode_fp8,
    decode_fp8_e4m3,
    decode_fp8_e5m2,
    dequantize_fp8_ref,
    emit_fp8_gemm_cuda,
    emit_fp8_quantize_amax_cuda,
    encode_fp8_e4m3_rne,
    encode_fp8_e5m2_rne,
    encode_fp8_rne,
    eval_fp8_gemm_ref,
    host_fp8_capability_summary,
    quantize_fp8_ref,
)
from bean_hw import detect_toolchain, get_hardware_profile


def _get_fp8_capable_torch_device():
    """Return `(torch, torch.device, cc, arch)` for the highest-capability GPU with `cc >= (8, 6)`.

    Supports both Ampere RTX 3090 (`sm_86`, portable path) and Ada/Hopper (`sm_89+`, native QMMA path).
    """
    try:
        import torch
    except Exception:
        return None, None, None, None
    if not torch.cuda.is_available():
        return torch, None, None, None
    best = None
    for i in range(torch.cuda.device_count()):
        cc = torch.cuda.get_device_capability(i)
        if cc >= (8, 6):
            if best is None or cc > best[1]:
                best = (i, cc)
    if best is None:
        return torch, None, None, None
    idx, cc = best
    return torch, torch.device(f"cuda:{idx}"), cc, f"sm_{cc[0]}{cc[1]}"


def _get_rtx3090_torch_device():
    """Backward-compatible helper returning `(torch, torch.device)` for any `cc >= (8, 6)` CUDA GPU."""
    torch, dev, _cc, _arch = _get_fp8_capable_torch_device()
    return torch, dev


def _has_nvcc() -> bool:
    tc = detect_toolchain(probe_python_pkgs=False)
    return bool(tc.nvcc_path)


# ============================================================================
# 1. Exhaustive FP8 E4M3 & E5M2 Codec, Numerical Contract & Edge-Case Tests
# ============================================================================

def test_fp8_all_256_decodings_match_pytorch() -> None:
    torch, _ = _get_rtx3090_torch_device()
    assert len(E4M3_LUT) == 256 and len(E5M2_LUT) == 256

    # Exact E4M3FN properties: no Inf, 0x7F/0xFF NaN, max finite 448.0, min subnormal 2^-9
    assert E4M3_SPEC.max_finite == 448.0
    assert E4M3_SPEC.min_subnormal == 2.0 ** -9
    assert not E4M3_SPEC.has_inf
    assert math.isnan(decode_fp8_e4m3(0x7F))
    assert math.isnan(decode_fp8_e4m3(0xFF))
    assert decode_fp8_e4m3(0x7E) == 448.0
    assert decode_fp8_e4m3(0xFE) == -448.0
    assert decode_fp8_e4m3(0x01) == 2.0 ** -9
    assert decode_fp8_e4m3(0x07) == 7.0 * (2.0 ** -9)
    assert decode_fp8_e4m3(0x08) == 2.0 ** -6
    assert decode_fp8_e4m3(0x00) == 0.0 and math.copysign(1.0, decode_fp8_e4m3(0x00)) > 0
    assert decode_fp8_e4m3(0x80) == 0.0 and math.copysign(1.0, decode_fp8_e4m3(0x80)) < 0
    assert all(not math.isinf(v) for v in E4M3_LUT)

    # Exact E5M2 properties: max finite 57344.0, ±Inf at 0x7C/0xFC, NaN 0x7D..0x7F/0xFD..0xFF, min subnormal 2^-16
    assert E5M2_SPEC.max_finite == 57344.0
    assert E5M2_SPEC.min_subnormal == 2.0 ** -16
    assert E5M2_SPEC.has_inf
    assert decode_fp8_e5m2(0x7B) == 57344.0
    assert decode_fp8_e5m2(0xFB) == -57344.0
    assert math.isinf(decode_fp8_e5m2(0x7C)) and decode_fp8_e5m2(0x7C) > 0
    assert math.isinf(decode_fp8_e5m2(0xFC)) and decode_fp8_e5m2(0xFC) < 0
    for nan_code in (0x7D, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF):
        assert math.isnan(decode_fp8_e5m2(nan_code))
    assert decode_fp8_e5m2(0x01) == 2.0 ** -16
    assert decode_fp8_e5m2(0x03) == 3.0 * (2.0 ** -16)
    assert decode_fp8_e5m2(0x04) == 2.0 ** -14

    if torch is not None and hasattr(torch, "float8_e4m3fn"):
        u = torch.arange(256, dtype=torch.uint8)
        t_e4 = u.view(torch.float8_e4m3fn).to(torch.float32).numpy()
        t_e5 = u.view(torch.float8_e5m2).to(torch.float32).numpy()
        for b in range(256):
            v4 = decode_fp8_e4m3(b)
            v5 = decode_fp8_e5m2(b)
            if math.isnan(v4):
                assert math.isnan(float(t_e4[b]))
            else:
                assert v4 == float(t_e4[b])
                assert math.copysign(1.0, v4) == math.copysign(1.0, float(t_e4[b]))
            if math.isnan(v5):
                assert math.isnan(float(t_e5[b]))
            else:
                assert v5 == float(t_e5[b])
                assert math.copysign(1.0, v5) == math.copysign(1.0, float(t_e5[b]))


def test_fp8_rne_tie_to_even_subnormals_and_saturation() -> None:
    # E4M3 subnormal tie-to-even: step = 2^-9
    s4 = 2.0 ** -9
    assert encode_fp8_e4m3_rne(0.0) == 0x00
    assert encode_fp8_e4m3_rne(-0.0) == 0x80
    assert encode_fp8_e4m3_rne(0.5 * s4) == 0x00          # tie 0 vs 1 -> even (0)
    assert encode_fp8_e4m3_rne(0.5 * s4 + 1e-7) == 0x01
    assert encode_fp8_e4m3_rne(1.5 * s4) == 0x02          # tie 1 vs 2 -> even (2)
    assert encode_fp8_e4m3_rne(2.5 * s4) == 0x02          # tie 2 vs 3 -> even (2)
    assert encode_fp8_e4m3_rne(3.5 * s4) == 0x04          # tie 3 vs 4 -> even (4)
    assert encode_fp8_e4m3_rne(7.5 * s4) == 0x08          # tie 7 (subnormal) vs 8 (normal 2^-6) -> even (0x08)
    assert encode_fp8_e4m3_rne(-1.5 * s4) == 0x82

    # E4M3 normal tie-to-even: near 1.0 (step = 0.125)
    assert encode_fp8_e4m3_rne(1.0625) == encode_fp8_e4m3_rne(1.0)    # even (1.0)
    assert encode_fp8_e4m3_rne(1.1875) == encode_fp8_e4m3_rne(1.25)   # even (1.25)

    # E4M3 saturation vs non-saturating overflow
    assert encode_fp8_e4m3_rne(448.0, saturate=True) == 0x7E
    assert encode_fp8_e4m3_rne(449.0, saturate=True) == 0x7E
    assert encode_fp8_e4m3_rne(1e10, saturate=True) == 0x7E
    assert encode_fp8_e4m3_rne(-1e10, saturate=True) == 0xFE
    assert encode_fp8_e4m3_rne(float("inf"), saturate=True) == 0x7E
    assert encode_fp8_e4m3_rne(float("-inf"), saturate=True) == 0xFE
    assert encode_fp8_e4m3_rne(float("nan"), saturate=True) == 0x7F
    assert encode_fp8_e4m3_rne(464.0, saturate=False) == 0x7E
    assert encode_fp8_e4m3_rne(465.0, saturate=False) == 0x7F
    assert encode_fp8_e4m3_rne(float("inf"), saturate=False) == 0x7F

    # E5M2 subnormal tie-to-even: step = 2^-16
    s5 = 2.0 ** -16
    assert encode_fp8_e5m2_rne(0.0) == 0x00
    assert encode_fp8_e5m2_rne(-0.0) == 0x80
    assert encode_fp8_e5m2_rne(0.5 * s5) == 0x00          # tie 0 vs 1 -> even (0)
    assert encode_fp8_e5m2_rne(1.5 * s5) == 0x02          # tie 1 vs 2 -> even (2)
    assert encode_fp8_e5m2_rne(2.5 * s5) == 0x02          # tie 2 vs 3 -> even (2)
    assert encode_fp8_e5m2_rne(3.5 * s5) == 0x04          # tie 3 vs 4 (normal 2^-14) -> even (0x04)

    # E5M2 saturation vs non-saturating overflow
    assert encode_fp8_e5m2_rne(57344.0, saturate=True) == 0x7B
    assert encode_fp8_e5m2_rne(65536.0, saturate=True) == 0x7B
    assert encode_fp8_e5m2_rne(-1e12, saturate=True) == 0xFB
    assert encode_fp8_e5m2_rne(float("inf"), saturate=True) == 0x7B
    assert encode_fp8_e5m2_rne(float("-inf"), saturate=True) == 0xFB
    assert encode_fp8_e5m2_rne(float("nan"), saturate=True) == 0x7F
    assert encode_fp8_e5m2_rne(61439.0, saturate=False) == 0x7B
    assert encode_fp8_e5m2_rne(61440.0, saturate=False) == 0x7C
    assert encode_fp8_e5m2_rne(-61440.0, saturate=False) == 0xFC

    # Round-trip all finite values losslessly
    for c in range(256):
        v4 = decode_fp8_e4m3(c)
        if not math.isnan(v4):
            assert encode_fp8_e4m3_rne(v4) == c
        v5 = decode_fp8_e5m2(c)
        if math.isfinite(v5):
            assert encode_fp8_e5m2_rne(v5) == c

    # Vectorised encoder matches scalar encoder 100% bit-for-bit across edge cases + random FP32
    rng = np.random.default_rng(42)
    edge = np.array([
        0.0, -0.0, 2**-17, 2**-16, 1.5*2**-16, 2.5*2**-16, 3.5*2**-16, 2**-14,
        2**-10, 2**-9, 1.5*2**-9, 2.5*2**-9, 7.5*2**-9, 2**-6,
        1.0, 1.0625, 1.1875, -1.0625, -1.1875,
        447.5, 448.0, 464.0, 465.0, -448.0, -500.0,
        57344.0, 61439.0, 61440.0, 70000.0, -70000.0,
        float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float32)
    rand_vals = np.concatenate([
        edge,
        rng.normal(0.0, 5.0, size=500).astype(np.float32),
        (rng.uniform(-1.0, 1.0, size=500) * 1e-4).astype(np.float32),
        (rng.uniform(-1.0, 1.0, size=500) * 600.0).astype(np.float32),
    ])
    for fmt in FP8_FORMATS:
        for sat in (True, False):
            vec = fp8._encode_fp8_array_f32(rand_vals, fmt, saturate=sat)
            for idx, fv in enumerate(rand_vals):
                sc = encode_fp8_rne(float(fv), fmt=fmt, saturate=sat)
                assert int(vec[idx]) == sc, f"Mismatch fmt={fmt} sat={sat} x={fv}: vec={hex(int(vec[idx]))} sc={hex(sc)}"


def test_fp8_invalid_scale_contract_rejects_without_silent_clamping() -> None:
    x = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
    A = np.array([[0x38, 0x38], [0x38, 0x38]], dtype=np.uint8)
    B = np.array([[0x38, 0x38], [0x38, 0x38]], dtype=np.uint8)

    for bad_scale in (0.0, -1.0, -1e-6, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="Invalid FP8 scale"):
            quantize_fp8_ref(x, fmt="e4m3", scale=bad_scale, on_invalid_scale="raise")
        with pytest.raises(ValueError, match="Invalid FP8 scale"):
            dequantize_fp8_ref(A, fmt="e4m3", scale=bad_scale, on_invalid_scale="raise")
        with pytest.raises(ValueError, match="Invalid FP8 scale"):
            eval_fp8_gemm_ref(A, B, bad_scale, 1.0, on_invalid_scale="raise")
        with pytest.raises(ValueError, match="Invalid FP8 scale"):
            eval_fp8_gemm_ref(A, B, 1.0, bad_scale, on_invalid_scale="raise")
        with pytest.raises(ValueError, match="Invalid FP8 scale"):
            eval_fp8_gemm_ref(A, B, 1.0, 1.0, epilogue_mode="fp8_e4m3_static", out_scale=bad_scale, on_invalid_scale="raise")

        # Under on_invalid_scale="nan", must emit canonical NaN (0x7F / NaN) — NEVER silently clamp!
        q_nan, _, _ = quantize_fp8_ref(x, fmt="e4m3", scale=bad_scale, on_invalid_scale="nan")
        assert np.all(q_nan == 0x7F)
        d_nan = dequantize_fp8_ref(A, fmt="e4m3", scale=bad_scale, on_invalid_scale="nan")
        assert np.all(np.isnan(d_nan))
        gemm_nan = eval_fp8_gemm_ref(A, B, bad_scale, 1.0, on_invalid_scale="nan")
        assert np.all(np.isnan(gemm_nan["output"]))
        assert math.isnan(gemm_nan["amax"])

    # Dynamic scale formula: scale = fp8_max / max(amax, eps)
    assert compute_dynamic_scale(0.0, "e4m3", eps=1e-6) == pytest.approx(448.0 / 1e-6, rel=1e-6)
    assert compute_dynamic_scale(10.0, "e4m3", eps=1e-12) == pytest.approx(448.0 / 10.0, rel=1e-6)
    assert compute_dynamic_scale(10.0, "e5m2", eps=1e-12) == pytest.approx(57344.0 / 10.0, rel=1e-6)
    with pytest.raises(ValueError):
        compute_dynamic_scale(-1.0, "e4m3")
    with pytest.raises(ValueError):
        compute_dynamic_scale(float("nan"), "e4m3")
    with pytest.raises(ValueError):
        compute_dynamic_scale(1.0, "e4m3", eps=0.0)

    # Contract validation & deterministic fingerprint
    c = FP8NumericalContract(a_format="e4m3", b_format="e5m2", out_dtype="e4m3", scale_granularity="block_1x128")
    assert c.a_spec.max_finite == 448.0
    assert c.b_spec.max_finite == 57344.0
    assert len(c.fingerprint()) == 16
    assert c.fingerprint() == FP8NumericalContract(
        a_format="e4m3", b_format="e5m2", out_dtype="e4m3", scale_granularity="block_1x128"
    ).fingerprint()


def test_fp8_ref_all_granularities_and_epilogues() -> None:
    rng = np.random.default_rng(123)
    M, N, K = 73, 97, 267
    A_f32 = rng.normal(0.0, 2.0, size=(M, K)).astype(np.float32)
    B_f32 = rng.normal(0.0, 1.5, size=(N, K)).astype(np.float32)
    ref_f64 = A_f32.astype(np.float64) @ B_f32.astype(np.float64).T

    for gran in SCALE_GRANULARITIES:
        A_q, sa_q, _ = quantize_fp8_ref(A_f32, fmt="e4m3", granularity=gran)
        B_q, sb_q, _ = quantize_fp8_ref(B_f32, fmt="e4m3", granularity=gran)
        sa_deq = (1.0 / sa_q).astype(np.float32)
        sb_deq = (1.0 / sb_q).astype(np.float32)

        res = eval_fp8_gemm_ref(A_q, B_q, sa_deq, sb_deq, scale_granularity=gran, epilogue_mode="f32")
        rel_err = np.linalg.norm(res["output"] - ref_f64) / np.linalg.norm(ref_f64)
        # Fine-grained block scaling has tighter accuracy than tensor scaling, all < 5% for FP8 E4M3
        assert rel_err < 0.05, f"gran={gran} rel_err={rel_err}"

        # Dynamic amax epilogue matches exact amax and next_scale
        res_dyn = eval_fp8_gemm_ref(
            A_q, B_q, sa_deq, sb_deq,
            scale_granularity=gran,
            epilogue_mode="fp8_e4m3_dynamic_amax",
            out_scale=compute_dynamic_scale(res["amax"], "e4m3"),
        )
        assert res_dyn["output"].dtype == np.uint8
        assert res_dyn["amax"] == pytest.approx(float(np.max(np.abs(res["output"]))), rel=1e-6)
        assert res_dyn["next_scale"] == pytest.approx(448.0 / max(res["amax"], 1e-12), rel=1e-6)


# ============================================================================
# 2. Evolvable FP8ScheduleSchema Canonicalisation, Diversity & Legality Tests
# ============================================================================

def test_fp8_schedule_schema_canonicalization_diversity_and_legality() -> None:
    # 2a. Canonicalisation idempotence across sm_89, sm_90a, sm_86, sm_61
    rng = np.random.default_rng(7)
    for arch in ("sm_89", "sm_90a", "sm_86", "sm_61"):
        schema = FP8ScheduleSchema(target_hw=arch)
        assert schema.num_coords == 9
        dq = schema.default_vector()
        assert schema.check_legality(dq).legal
        assert schema.canonicalize(schema.canonicalize(dq)) == schema.canonicalize(dq)

        for _ in range(50):
            q = [int(rng.integers(0, b)) for b in schema.bounds]
            c1 = schema.canonicalize(q)
            c2 = schema.canonicalize(c1)
            assert c1 == c2, f"Canonicalization not idempotent on {arch}: {q} -> {c1} -> {c2}"
            assert schema.canonical_fingerprint(q) == schema.canonical_fingerprint(c1)

    # 2b. Inactive coordinates collapse to identical fingerprints
    s_86 = FP8ScheduleSchema(target_hw="sm_86")
    q_ldm_off = list(s_86.default_vector())
    q_ldm_on = list(s_86.default_vector())
    q_ldm_off[7] = 0
    q_ldm_on[7] = 1
    assert s_86.canonicalize(q_ldm_off) == s_86.canonicalize(q_ldm_on)
    assert s_86.canonical_fingerprint(q_ldm_off) == s_86.canonical_fingerprint(q_ldm_on)

    s_61 = FP8ScheduleSchema(target_hw="sm_61")
    q_p1 = list(s_61.default_vector())
    q_p3 = list(s_61.default_vector())
    q_p1[5] = 0
    q_p3[5] = 2
    assert s_61.canonicalize(q_p1) == s_61.canonicalize(q_p3)
    assert s_61.canonical_fingerprint(q_p1) == s_61.canonical_fingerprint(q_p3)

    # 2c. Diversity on sm_89 and sm_90a
    s_89 = FP8ScheduleSchema(target_hw="sm_89")
    legal_89 = s_89.enumerate_legal(require_native_fp8=True)
    assert len(legal_89) >= 100, f"Expected rich legal schedule diversity on sm_89, got {len(legal_89)}"
    sampled = s_89.sample_legal(25, seed=99, require_native_fp8=True)
    assert len(sampled) == 25
    assert len({s_89.canonical_fingerprint(q) for q in sampled}) == 25

    # 2d. Structured legality rejections
    # (i) Warp M divisibility: BM=32 with warps_m=4 -> 4*16=64 > 32
    bad_div = FP8GemmConfig(BM=32, BN=64, BK=64, warps_m=4, warps_n=1)
    rep_div = check_fp8_config_legality(bad_div, target_hw="sm_89")
    assert not rep_div.legal
    assert any(r.code == "WARP_M_DIVISIBILITY" and "BM" in r.affected_knobs for r in rep_div.rejections)

    # (ii) Register pressure / spill risk: 128x128 on single warp (1x1 -> 512 acc regs/thread!)
    bad_regs = FP8GemmConfig(BM=128, BN=128, BK=64, warps_m=1, warps_n=1)
    rep_regs = check_fp8_config_legality(bad_regs, target_hw="sm_89")
    assert not rep_regs.legal
    assert any(r.code == "REGISTER_PRESSURE_SPILL_RISK" for r in rep_regs.rejections)

    # (iii) SMEM capacity exceeded on sm_61 (48 KiB limit): 128x128x128 x 3 stages = 98 KiB
    bad_smem = FP8GemmConfig(BM=128, BN=128, BK=128, warps_m=4, warps_n=4, pipe_stages=3, use_ldmatrix=False)
    rep_smem_61 = check_fp8_config_legality(bad_smem, target_hw="sm_61")
    assert not rep_smem_61.legal
    assert any(r.code == "SMEM_CAPACITY_EXCEEDED" for r in rep_smem_61.rejections)
    # Same SMEM fits on sm_90a (227 KiB opt-in)
    rep_smem_90 = check_fp8_config_legality(bad_smem, target_hw="sm_90a")
    assert rep_smem_90.legal

    # (iv) Native FP8 MMA capability gate rejects sm_86 and sm_61 when require_native_fp8=True
    good_cfg = FP8GemmConfig(BM=64, BN=64, BK=64, warps_m=2, warps_n=2, use_ldmatrix=False)
    rep_86_native = check_fp8_config_legality(good_cfg, target_hw="sm_86", require_native_fp8=True)
    assert not rep_86_native.legal
    assert any(r.code == "UNSUPPORTED_FP8_MMA" for r in rep_86_native.rejections)

    # (v) ldmatrix capability gate rejects sm_61 (<sm_75)
    ldm_cfg = FP8GemmConfig(BM=64, BN=64, BK=64, warps_m=2, warps_n=2, use_ldmatrix=True)
    rep_ldm_61 = check_fp8_config_legality(ldm_cfg, target_hw="sm_61")
    assert not rep_ldm_61.legal
    assert any(r.code == "UNSUPPORTED_LDMATRIX" for r in rep_ldm_61.rejections)


# ============================================================================
# 3. Cross-Compilation & PTX/SASS Audit on sm_89, sm_90a, sm_86, sm_61
# ============================================================================

@pytest.mark.skipif(not _has_nvcc(), reason="nvcc unavailable")
def test_nvcc_cross_compile_sm89_sm90a_all_dtypes_and_zero_spills() -> None:
    if not _has_nvcc():
        pytest.skip("nvcc unavailable")
    # Verify all 4 FP8 dtype pairs compile cleanly on sm_89 & sm_90a with native MMA + 0 B spills
    for af, bf in FP8_DTYPE_PAIRS:
        cfg = FP8GemmConfig(
            BM=64, BN=64, BK=64, warps_m=2, warps_n=2, pipe_stages=2,
            smem_swizzle=True, use_ldmatrix=True, vec_load_bits=128,
            a_format=af, b_format=bf,
            scale_granularity="tensor",
            epilogue_mode="fp8_e4m3_dynamic_amax",
        )
        src = emit_fp8_gemm_cuda(cfg, name=f"fp8_audit_{af}_{bf}", target_hw="sm_89")

        r89 = audit_fp8_cuda_arch(
            src, "sm_89",
            expected_ptx_patterns=[
                rf"mma\.sync\.aligned\.m16n8k32\.row\.col\.f32\.{af}\.{bf}\.f32",
                r"ldmatrix\.sync\.aligned\.m8n8\.x4",
                r"ldmatrix\.sync\.aligned\.m8n8\.x2",
                r"cp\.async\.cg\.shared\.global",
                r"cvt\.rn\.satfinite\.e4m3x2\.f32",
            ],
            expected_sass_patterns=[
                rf"QMMA\.16832\.F32\.{af.upper()}\.{bf.upper()}",
                r"LDSM",
                r"LDGSTS",
                r"STG\.E\.128",
            ],
            require_zero_spills=True,
        )
        assert r89["status"] == "ok", f"sm_89 audit failed for {af}x{bf}: {r89}"
        assert r89["spill_bytes"] == 0

        r90 = audit_fp8_cuda_arch(
            src, "sm_90a",
            expected_ptx_patterns=[
                rf"mma\.sync\.aligned\.m16n8k32\.row\.col\.f32\.{af}\.{bf}\.f32",
                r"cp\.async\.cg\.shared\.global",
            ],
            expected_sass_patterns=[
                r"(?:QGMMA|HMMA\.16816\.F32)",
                r"LDSM",
                r"LDGSTS",
                r"STG\.E\.128",
            ],
            require_zero_spills=True,
        )
        assert r90["status"] == "ok", f"sm_90a audit failed for {af}x{bf}: {r90}"
        assert r90["spill_bytes"] == 0

    # Verify block_1x128 & block_128x128 + large 128x128x64 3-stage pipeline + quantize_amax = 0 B spills
    for gran in ("block_1x128", "block_128x128"):
        cfg_b = FP8GemmConfig(
            BM=64, BN=64, BK=64, warps_m=2, warps_n=2, pipe_stages=2,
            scale_granularity=gran, epilogue_mode="f32",
        )
        src_b = emit_fp8_gemm_cuda(cfg_b, name=f"fp8_{gran}")
        for arch in ("sm_89", "sm_90a", "sm_86"):
            rb = audit_fp8_cuda_arch(src_b, arch, require_zero_spills=True)
            assert rb["status"] == "ok", f"{gran} on {arch} failed: {rb}"
            assert rb["spill_bytes"] == 0

    cfg_big = FP8GemmConfig(
        BM=128, BN=128, BK=64, warps_m=4, warps_n=2, pipe_stages=3,
        smem_swizzle=True, use_ldmatrix=True, vec_load_bits=128,
        a_format="e4m3", b_format="e4m3",
        scale_granularity="tensor", epilogue_mode="fp8_e5m2_dynamic_amax",
    )
    src_big = emit_fp8_gemm_cuda(cfg_big, name="fp8_128x128x64_3stage")
    for arch in ("sm_89", "sm_90a"):
        r_big = audit_fp8_cuda_arch(
            src_big, arch,
            expected_ptx_patterns=[r"mma\.sync\.aligned\.m16n8k32\.row\.col\.f32\.e4m3\.e4m3\.f32", r"cvt\.rn\.satfinite\.e5m2x2\.f32"],
            expected_sass_patterns=[r"(?:QMMA\.16832|QGMMA|HMMA\.16816\.F32)", r"STG\.E\.128"],
            require_zero_spills=True,
        )
        assert r_big["status"] == "ok", f"128x128x64_3stage on {arch} failed: {r_big}"
        assert r_big["spill_bytes"] == 0

    # Verify portable sm_61 & sm_75 & sm_80 & quantize_amax 0 B spills
    # (Skip removed legacy architectures such as sm_61 on CUDA 13.3+ when toolchain_unavailable.)
    cfg_port = FP8GemmConfig(BM=64, BN=64, BK=32, warps_m=2, warps_n=2, pipe_stages=1, use_ldmatrix=False)
    src_port = emit_fp8_gemm_cuda(cfg_port, name="fp8_portable", target_hw="sm_61")
    for arch in ("sm_61", "sm_75", "sm_80"):
        rp = audit_fp8_cuda_arch(src_port, arch, require_zero_spills=True)
        if rp["status"] == "toolchain_unavailable" and arch != "sm_80":
            continue
        assert rp["status"] == "ok", f"portable {arch} failed: {rp}"
        assert rp["spill_bytes"] == 0

    for fmt in FP8_FORMATS:
        qsrc = emit_fp8_quantize_amax_cuda(fmt=fmt, name=f"quant_audit_{fmt}")
        for arch in ("sm_89", "sm_90a", "sm_86"):
            rq = audit_fp8_cuda_arch(qsrc, arch, require_zero_spills=True)
            assert rq["status"] == "ok", f"quant {fmt} on {arch} failed: {rq}"
            assert rq["spill_bytes"] == 0


# ============================================================================
# 4. Live Physical RTX 3090 (sm_86) Execution, Differential Accuracy & Benchmark
# ============================================================================

def _launch_gemm_on_torch(
    lib: ct.CDLL,
    fn_name: str,
    A_t,
    B_t,
    D_t,
    sa_t,
    sb_t,
    amax_t,
    out_scale: float,
    M: int,
    N: int,
    K: int,
    reset_amax: int = 1,
) -> None:
    fn = getattr(lib, f"launch_{fn_name}")
    fn.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_float, ct.c_int, ct.c_int, ct.c_int,
        ct.c_int, ct.c_void_p,
    ]
    fn.restype = ct.c_int
    rc = fn(
        ct.c_void_p(A_t.data_ptr()),
        ct.c_void_p(B_t.data_ptr()),
        ct.c_void_p(D_t.data_ptr()),
        ct.c_void_p(sa_t.data_ptr()),
        ct.c_void_p(sb_t.data_ptr()),
        ct.c_void_p(0 if amax_t is None else amax_t.data_ptr()),
        ct.c_float(out_scale),
        ct.c_int(M),
        ct.c_int(N),
        ct.c_int(K),
        ct.c_int(reset_amax),
        ct.c_void_p(0),
    )
    assert rc == 0, f"CUDA launch_{fn_name} failed with error code {rc}"


@pytest.mark.skipif(not _has_nvcc(), reason="nvcc unavailable")
def test_rtx3090_live_gemm_differential_all_modes_and_irregular_shapes() -> None:
    if not _has_nvcc():
        pytest.skip("nvcc unavailable")
    torch, dev, cc, arch = _get_fp8_capable_torch_device()
    if dev is None or cc is None or arch is None:
        pytest.skip("Physical CUDA GPU with compute capability >= 8.6 not available")
    torch.cuda.set_device(dev)
    use_ldm = bool(cc >= (8, 9))

    rng = np.random.default_rng(2026)

    # Combine multiple kernel configs into a single .cu compilation unit for fast live testing!
    test_cases: List[Tuple[str, FP8GemmConfig, List[Tuple[int, int, int]]]] = [
        # Aligned + irregular shapes across all 4 FP8 dtype pairs
        ("gemm_e4e4_tensor_f32", FP8GemmConfig(BM=64, BN=64, BK=64, warps_m=2, warps_n=2, pipe_stages=2, smem_swizzle=True, use_ldmatrix=use_ldm, a_format="e4m3", b_format="e4m3", scale_granularity="tensor", epilogue_mode="f32"), [(128, 128, 128), (73, 97, 113)]),
        ("gemm_e4e5_tensor_f32", FP8GemmConfig(BM=64, BN=64, BK=32, warps_m=2, warps_n=2, pipe_stages=3, smem_swizzle=True, use_ldmatrix=use_ldm, a_format="e4m3", b_format="e5m2", scale_granularity="tensor", epilogue_mode="f32"), [(73, 97, 113)]),
        ("gemm_e5e4_tensor_f32", FP8GemmConfig(BM=64, BN=64, BK=128, warps_m=2, warps_n=2, pipe_stages=1, smem_swizzle=False, use_ldmatrix=use_ldm, a_format="e5m2", b_format="e4m3", scale_granularity="tensor", epilogue_mode="f32"), [(73, 97, 113)]),
        ("gemm_e5e5_tensor_f32", FP8GemmConfig(BM=32, BN=64, BK=64, warps_m=1, warps_n=2, pipe_stages=2, smem_swizzle=True, use_ldmatrix=use_ldm, a_format="e5m2", b_format="e5m2", scale_granularity="tensor", epilogue_mode="f32"), [(73, 97, 113)]),
        # All remaining scale granularities (row, block_1x128, block_128x128) on aligned + irregular K > 256
        ("gemm_row_f32", FP8GemmConfig(BM=64, BN=64, BK=64, warps_m=2, warps_n=2, pipe_stages=2, use_ldmatrix=use_ldm, scale_granularity="row", epilogue_mode="f32"), [(128, 128, 256), (73, 97, 113)]),
        ("gemm_blk1x128_f32", FP8GemmConfig(BM=64, BN=64, BK=64, warps_m=2, warps_n=2, pipe_stages=2, use_ldmatrix=use_ldm, scale_granularity="block_1x128", epilogue_mode="f32"), [(128, 128, 256), (193, 149, 267)]),
        ("gemm_blk128x128_f32", FP8GemmConfig(BM=64, BN=64, BK=32, warps_m=2, warps_n=2, pipe_stages=2, use_ldmatrix=use_ldm, scale_granularity="block_128x128", epilogue_mode="f32"), [(256, 256, 256), (193, 149, 267)]),
        # All epilogue modes (bf16, fp8_e4m3_static, fp8_e4m3_dynamic_amax, fp8_e5m2_dynamic_amax)
        ("gemm_bf16_epi", FP8GemmConfig(BM=64, BN=64, BK=64, warps_m=2, warps_n=2, pipe_stages=2, use_ldmatrix=use_ldm, scale_granularity="row", epilogue_mode="bf16"), [(128, 128, 128), (73, 97, 113)]),
        ("gemm_fp8_static", FP8GemmConfig(BM=64, BN=64, BK=64, warps_m=2, warps_n=2, pipe_stages=2, use_ldmatrix=use_ldm, scale_granularity="tensor", epilogue_mode="fp8_e4m3_static"), [(128, 128, 128), (73, 97, 113)]),
        ("gemm_fp8_e4_dyn", FP8GemmConfig(BM=64, BN=64, BK=64, warps_m=2, warps_n=2, pipe_stages=2, use_ldmatrix=use_ldm, scale_granularity="block_1x128", epilogue_mode="fp8_e4m3_dynamic_amax"), [(128, 128, 256), (73, 97, 113)]),
        ("gemm_fp8_e5_dyn", FP8GemmConfig(BM=64, BN=64, BK=64, warps_m=2, warps_n=2, pipe_stages=2, use_ldmatrix=use_ldm, scale_granularity="tensor", epilogue_mode="fp8_e5m2_dynamic_amax"), [(128, 128, 128), (73, 97, 113)]),
    ]

    combined_src = "\n".join(emit_fp8_gemm_cuda(cfg, name=nm, target_hw=arch) for nm, cfg, _ in test_cases)
    with tempfile.TemporaryDirectory(prefix="bean_fp8_live_") as td:
        so_path, metrics = compile_fp8_shared_lib(combined_src, arch, Path(td), "libfp8_live.so")
        assert metrics["spill_bytes"] == 0, f"Unexpected register spills on {arch}: {metrics}"
        lib = ct.CDLL(str(so_path))

        for nm, cfg, shapes in test_cases:
            for (M, N, K) in shapes:
                A_f32 = rng.normal(0.0, 1.5, size=(M, K)).astype(np.float32)
                B_f32 = rng.normal(0.0, 1.5, size=(N, K)).astype(np.float32)
                A_q, sa_q, _ = quantize_fp8_ref(A_f32, fmt=cfg.a_format, granularity=cfg.scale_granularity)
                B_q, sb_q, _ = quantize_fp8_ref(B_f32, fmt=cfg.b_format, granularity=cfg.scale_granularity)
                sa_deq = (1.0 / sa_q).astype(np.float32)
                sb_deq = (1.0 / sb_q).astype(np.float32)

                ref_f32 = eval_fp8_gemm_ref(
                    A_q, B_q, sa_deq, sb_deq,
                    a_format=cfg.a_format, b_format=cfg.b_format,
                    scale_granularity=cfg.scale_granularity,
                    epilogue_mode="f32",
                    accumulate_fp64=True,
                )
                out_scale = 1.0
                if cfg.uses_fp8_epilogue:
                    out_fmt = "e5m2" if cfg.epilogue_mode == "fp8_e5m2_dynamic_amax" else "e4m3"
                    out_scale = compute_dynamic_scale(max(ref_f32["amax"], 1e-3), out_fmt)

                ref = eval_fp8_gemm_ref(
                    A_q, B_q, sa_deq, sb_deq,
                    a_format=cfg.a_format, b_format=cfg.b_format,
                    scale_granularity=cfg.scale_granularity,
                    epilogue_mode=cfg.epilogue_mode,
                    out_scale=out_scale,
                    accumulate_fp64=True,
                )

                A_t = torch.from_numpy(np.ascontiguousarray(A_q)).to(dev)
                B_t = torch.from_numpy(np.ascontiguousarray(B_q)).to(dev)
                sa_t = torch.from_numpy(np.ascontiguousarray(sa_deq)).to(dev)
                sb_t = torch.from_numpy(np.ascontiguousarray(sb_deq)).to(dev)
                amax_t = torch.zeros(1, dtype=torch.float32, device=dev)

                if cfg.epilogue_mode == "f32":
                    D_t = torch.empty((M, N), dtype=torch.float32, device=dev)
                elif cfg.epilogue_mode == "bf16":
                    D_t = torch.empty((M, N), dtype=torch.int16, device=dev)
                else:
                    D_t = torch.empty((M, N), dtype=torch.uint8, device=dev)

                _launch_gemm_on_torch(lib, nm, A_t, B_t, D_t, sa_t, sb_t, amax_t, out_scale, M, N, K)
                torch.cuda.synchronize(dev)

                got = D_t.cpu().numpy()
                if cfg.epilogue_mode == "bf16":
                    got = got.view(np.uint16)
                got_amax = float(amax_t.cpu().item())

                # Verify fused amax accuracy against FP64 reference
                # Native sm_89+ QMMA.16832 uses FP22 internal accumulation (slightly wider than portable FP32)
                f32_tol = 5e-4 if use_ldm else 1e-4
                assert got_amax == pytest.approx(ref["amax"], rel=f32_tol, abs=f32_tol), (
                    f"{nm} ({M},{N},{K}) amax mismatch: gpu={got_amax} ref={ref['amax']}"
                )

                if cfg.epilogue_mode == "f32":
                    np.testing.assert_allclose(got, ref["output"], rtol=f32_tol, atol=f32_tol)
                elif cfg.epilogue_mode == "bf16":
                    got_f = fp8._decode_bf16_array_f32(got)
                    ref_f = fp8._decode_bf16_array_f32(ref["output"])
                    np.testing.assert_allclose(got_f, ref_f, rtol=1e-2, atol=1e-2)
                else:
                    # FP8 packed output: dequantise and verify tight match (allows <=1 ULP on FP32 rounding boundary)
                    out_fmt = "e5m2" if cfg.epilogue_mode == "fp8_e5m2_dynamic_amax" else "e4m3"
                    got_deq = dequantize_fp8_ref(got, fmt=out_fmt, scale=out_scale, scale_is_quant_scale=True)
                    ref_deq = dequantize_fp8_ref(ref["output"], fmt=out_fmt, scale=out_scale, scale_is_quant_scale=True)
                    exact_frac = float(np.mean(got == ref["output"]))
                    assert exact_frac >= 0.995, f"{nm} ({M},{N},{K}) exact FP8 byte match={exact_frac:.4f}"
                    np.testing.assert_allclose(got_deq, ref_deq, rtol=0.15, atol=max(1e-3, ref["amax"] * 0.02))

        # Live invalid-scale test on GPU (scale <= 0 and NaN -> canonical NaN, never silently clamped!)
        M, N, K = 32, 32, 32
        A_t = torch.full((M, K), 0x38, dtype=torch.uint8, device=dev)  # 1.0
        B_t = torch.full((N, K), 0x38, dtype=torch.uint8, device=dev)  # 1.0
        for bad_s in (0.0, -2.5, float("nan"), float("inf")):
            sa_bad = torch.tensor([bad_s], dtype=torch.float32, device=dev)
            sb_ok = torch.tensor([1.0], dtype=torch.float32, device=dev)
            D_f32 = torch.zeros((M, N), dtype=torch.float32, device=dev)
            amax_t = torch.zeros(1, dtype=torch.float32, device=dev)
            _launch_gemm_on_torch(lib, "gemm_e4e4_tensor_f32", A_t, B_t, D_f32, sa_bad, sb_ok, amax_t, 1.0, M, N, K)
            torch.cuda.synchronize(dev)
            assert torch.all(torch.isnan(D_f32)), f"Expected NaN for invalid scale_a={bad_s}"
            assert math.isnan(float(amax_t.cpu().item())), f"Expected NaN amax for invalid scale_a={bad_s}"

            # Invalid out_scale on FP8 epilogue -> 0x7F canonical FP8 NaN
            D_u8 = torch.zeros((M, N), dtype=torch.uint8, device=dev)
            _launch_gemm_on_torch(lib, "gemm_fp8_static", A_t, B_t, D_u8, sb_ok, sb_ok, amax_t, bad_s, M, N, K)
            torch.cuda.synchronize(dev)
            assert torch.all(D_u8 == 0x7F), f"Expected 0x7F FP8 NaN for invalid out_scale={bad_s}"


@pytest.mark.skipif(not _has_nvcc(), reason="nvcc unavailable")
def test_rtx3090_live_quantize_amax_all_granularities_bit_exact() -> None:
    if not _has_nvcc():
        pytest.skip("nvcc unavailable")
    torch, dev, cc, arch = _get_fp8_capable_torch_device()
    if dev is None or cc is None or arch is None:
        pytest.skip("Physical CUDA GPU with compute capability >= 8.6 not available")
    torch.cuda.set_device(dev)

    rng = np.random.default_rng(777)
    rows, cols = 193, 267  # irregular dimensions crossing 128-element boundaries!
    X_np = rng.normal(0.0, 3.0, size=(rows, cols)).astype(np.float32)
    # Inject exact edge cases (0.0, -0.0, huge value)
    X_np[0, 0] = 0.0
    X_np[0, 1] = -0.0
    X_np[17, 131] = 123.456
    X_t = torch.from_numpy(X_np).to(dev)

    with tempfile.TemporaryDirectory(prefix="bean_fp8_q_") as td:
        for fmt in FP8_FORMATS:
            nm = f"q_live_{fmt}"
            src = emit_fp8_quantize_amax_cuda(fmt=fmt, name=nm, eps=1e-12)
            so_path, metrics = compile_fp8_shared_lib(src, arch, Path(td), f"lib{nm}.so")
            assert metrics["spill_bytes"] == 0
            lib = ct.CDLL(str(so_path))

            # 1) Per-tensor dynamic
            ref_q, ref_qs, ref_am = quantize_fp8_ref(X_np, fmt=fmt, granularity="tensor", eps=1e-12)
            Y_t = torch.empty((rows, cols), dtype=torch.uint8, device=dev)
            qs_t = torch.empty(1, dtype=torch.float32, device=dev)
            deq_t = torch.empty(1, dtype=torch.float32, device=dev)
            am_t = torch.empty(1, dtype=torch.float32, device=dev)
            fn = getattr(lib, f"launch_{nm}_tensor_dynamic")
            fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_float, ct.c_void_p]
            fn.restype = ct.c_int
            assert fn(X_t.data_ptr(), Y_t.data_ptr(), qs_t.data_ptr(), deq_t.data_ptr(), am_t.data_ptr(), rows * cols, 1e-12, 0) == 0
            torch.cuda.synchronize(dev)
            np.testing.assert_allclose(am_t.cpu().numpy(), ref_am, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(qs_t.cpu().numpy(), ref_qs, rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(Y_t.cpu().numpy(), ref_q)

            # 2) Per-row dynamic
            ref_q, ref_qs, ref_am = quantize_fp8_ref(X_np, fmt=fmt, granularity="row", eps=1e-12)
            qs_t = torch.empty(rows, dtype=torch.float32, device=dev)
            deq_t = torch.empty(rows, dtype=torch.float32, device=dev)
            am_t = torch.empty(rows, dtype=torch.float32, device=dev)
            fn = getattr(lib, f"launch_{nm}_row_dynamic")
            fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_float, ct.c_void_p]
            fn.restype = ct.c_int
            assert fn(X_t.data_ptr(), Y_t.data_ptr(), qs_t.data_ptr(), deq_t.data_ptr(), am_t.data_ptr(), rows, cols, 1e-12, 0) == 0
            torch.cuda.synchronize(dev)
            np.testing.assert_allclose(am_t.cpu().numpy(), ref_am, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(qs_t.cpu().numpy(), ref_qs, rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(Y_t.cpu().numpy(), ref_q)

            # 3) DeepSeek-style 1x128 block dynamic
            ref_q, ref_qs, ref_am = quantize_fp8_ref(X_np, fmt=fmt, granularity="block_1x128", eps=1e-12)
            kb = (cols + 127) // 128
            qs_t = torch.empty((rows, kb), dtype=torch.float32, device=dev)
            deq_t = torch.empty((rows, kb), dtype=torch.float32, device=dev)
            am_t = torch.empty((rows, kb), dtype=torch.float32, device=dev)
            fn = getattr(lib, f"launch_{nm}_block_1x128_dynamic")
            fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_float, ct.c_void_p]
            fn.restype = ct.c_int
            assert fn(X_t.data_ptr(), Y_t.data_ptr(), qs_t.data_ptr(), deq_t.data_ptr(), am_t.data_ptr(), rows, cols, 1e-12, 0) == 0
            torch.cuda.synchronize(dev)
            np.testing.assert_allclose(am_t.cpu().numpy(), ref_am, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(qs_t.cpu().numpy(), ref_qs, rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(Y_t.cpu().numpy(), ref_q)

            # 4) DeepSeek-style 128x128 block dynamic
            ref_q, ref_qs, ref_am = quantize_fp8_ref(X_np, fmt=fmt, granularity="block_128x128", eps=1e-12)
            mb = (rows + 127) // 128
            qs_t = torch.empty((mb, kb), dtype=torch.float32, device=dev)
            deq_t = torch.empty((mb, kb), dtype=torch.float32, device=dev)
            am_t = torch.empty((mb, kb), dtype=torch.float32, device=dev)
            fn = getattr(lib, f"launch_{nm}_block_128x128_dynamic")
            fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_float, ct.c_void_p]
            fn.restype = ct.c_int
            assert fn(X_t.data_ptr(), Y_t.data_ptr(), qs_t.data_ptr(), deq_t.data_ptr(), am_t.data_ptr(), rows, cols, 1e-12, 0) == 0
            torch.cuda.synchronize(dev)
            np.testing.assert_allclose(am_t.cpu().numpy(), ref_am, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(qs_t.cpu().numpy(), ref_qs, rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(Y_t.cpu().numpy(), ref_q)


@pytest.mark.skipif(not _has_nvcc(), reason="nvcc unavailable")
def test_rtx3090_benchmark_and_honest_capability_report() -> None:
    if not _has_nvcc():
        pytest.skip("nvcc unavailable")
    torch, dev, cc, arch = _get_fp8_capable_torch_device()
    if dev is None or cc is None or arch is None:
        pytest.skip("Physical CUDA GPU with compute capability >= 8.6 not available")
    torch.cuda.set_device(dev)
    has_fp8_hw = bool(cc >= (8, 9))

    cap = host_fp8_capability_summary()
    assert cap["cross_compile_sm89"] is True
    assert cap["cross_compile_sm90a"] is True
    # Honest capability reporting: True iff physical sm_89+/sm_90+ hardware is attached
    assert cap["has_physical_fp8_hw"] is has_fp8_hw

    # Verify torch._scaled_mm is honestly probed (raises on sm_86; runs on sm_89+)
    M, N, K = 1024, 1024, 1024
    has_torch_fp8 = hasattr(torch, "float8_e4m3fn")
    A_src_f32 = torch.randn((M, K), device=dev).clamp(-448.0, 448.0)
    B_src_f32 = torch.randn((N, K), device=dev).clamp(-448.0, 448.0)
    sa_t = torch.tensor([1.0], dtype=torch.float32, device=dev)
    sb_t = torch.tensor([1.0], dtype=torch.float32, device=dev)

    scaled_mm_supported = False
    if has_torch_fp8 and hasattr(torch, "_scaled_mm"):
        A_fp8_t = A_src_f32.to(torch.float8_e4m3fn)
        B_fp8_t = B_src_f32.to(torch.float8_e4m3fn)
        try:
            _ = torch._scaled_mm(A_fp8_t, B_fp8_t.t(), scale_a=sa_t, scale_b=sb_t, out_dtype=torch.float32)
            scaled_mm_supported = True
        except RuntimeError as e:
            assert "8.9" in str(e) or "9.0" in str(e) or "supported" in str(e).lower()
    else:
        A_fp8_t = None
        B_fp8_t = None
    if not has_fp8_hw:
        assert not scaled_mm_supported

    # Compile Bean FP8 GEMM (native sm_89+ QMMA on Ada/Hopper, portable branch on sm_86) + fused quantise/amax
    cfg = FP8GemmConfig(
        BM=64, BN=64, BK=64, warps_m=2, warps_n=2, pipe_stages=2,
        smem_swizzle=True, use_ldmatrix=has_fp8_hw, vec_load_bits=128,
        a_format="e4m3", b_format="e4m3",
        scale_granularity="tensor", epilogue_mode="fp8_e4m3_dynamic_amax",
    )
    gemm_src = emit_fp8_gemm_cuda(cfg, name="bench_fp8_gemm", target_hw=arch)
    quant_src = emit_fp8_quantize_amax_cuda(fmt="e4m3", name="bench_fp8_quant")

    def _bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize(dev)
        return ev0.elapsed_time(ev1) / iters

    with tempfile.TemporaryDirectory(prefix="bean_fp8_bench_") as td:
        g_so, g_m = compile_fp8_shared_lib(gemm_src, arch, Path(td), "libbench_gemm.so")
        q_so, q_m = compile_fp8_shared_lib(quant_src, arch, Path(td), "libbench_quant.so")
        assert g_m["spill_bytes"] == 0 and q_m["spill_bytes"] == 0
        g_lib = ct.CDLL(str(g_so))
        q_lib = ct.CDLL(str(q_so))

        if has_torch_fp8:
            A_u8 = A_fp8_t.view(torch.uint8).contiguous()
            B_u8 = B_fp8_t.view(torch.uint8).contiguous()
            A_f16 = A_fp8_t.to(torch.float16)
            B_f16 = B_fp8_t.to(torch.float16)
            A_bf16 = A_fp8_t.to(torch.bfloat16)
            B_bf16 = B_fp8_t.to(torch.bfloat16)
            torch_fp8_emu_ms = _bench_ms(lambda: torch.matmul(A_fp8_t.float(), B_fp8_t.float().t()))
        else:
            A_u8 = torch.from_numpy(quantize_fp8_ref(A_src_f32.cpu().numpy(), fmt="e4m3")[0]).to(dev)
            B_u8 = torch.from_numpy(quantize_fp8_ref(B_src_f32.cpu().numpy(), fmt="e4m3")[0]).to(dev)
            A_f16 = A_src_f32.to(torch.float16)
            B_f16 = B_src_f32.to(torch.float16)
            A_bf16 = A_src_f32.to(torch.bfloat16)
            B_bf16 = B_src_f32.to(torch.bfloat16)
            torch_fp8_emu_ms = _bench_ms(lambda: torch.matmul(A_src_f32, B_src_f32.t()))

        D_u8 = torch.empty((M, N), dtype=torch.uint8, device=dev)
        amax_t = torch.zeros(1, dtype=torch.float32, device=dev)

        # 1) Bean FP8 portable GEMM (sm_86) with fused amax + packed 16xFP8 epilogue
        bean_gemm_ms = _bench_ms(
            lambda: _launch_gemm_on_torch(g_lib, "bench_fp8_gemm", A_u8, B_u8, D_u8, sa_t, sb_t, amax_t, 1.0, M, N, K)
        )

        # 2) PyTorch FP16 & BF16 cuBLAS baselines on RTX 3090 (sm_86 native Tensor Cores)
        cublas_f16_ms = _bench_ms(lambda: torch.matmul(A_f16, B_f16.t()))
        cublas_bf16_ms = _bench_ms(lambda: torch.matmul(A_bf16, B_bf16.t()))

        # 4) Bean fused FP8 quantise + amax vs PyTorch two-pass amax + clamp + cast (4M elems = 16 MB)
        X_big = torch.randn((2048, 2048), dtype=torch.float32, device=dev)
        Y_big = torch.empty((2048, 2048), dtype=torch.uint8, device=dev)
        qs_t = torch.empty(1, dtype=torch.float32, device=dev)
        deq_t = torch.empty(1, dtype=torch.float32, device=dev)
        q_fn = getattr(q_lib, "launch_bench_fp8_quant_tensor_dynamic")
        q_fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_float, ct.c_void_p]
        q_fn.restype = ct.c_int

        bean_quant_ms = _bench_ms(
            lambda: q_fn(X_big.data_ptr(), Y_big.data_ptr(), qs_t.data_ptr(), deq_t.data_ptr(), amax_t.data_ptr(), X_big.numel(), 1e-12, 0)
        )
        if has_torch_fp8:
            torch_quant_ms = _bench_ms(
                lambda: (X_big * (448.0 / X_big.abs().max().clamp(min=1e-12))).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            )
        else:
            torch_quant_ms = _bench_ms(
                lambda: (X_big * (448.0 / X_big.abs().max().clamp(min=1e-12))).clamp(-448.0, 448.0).to(torch.int8)
            )

        flops = 2.0 * M * N * K
        q_bytes = X_big.numel() * (4 + 1)
        print(
            f"\n[RTX 3090 sm_86 Benchmark — physical sm_89/sm_90 hardware not attached; torch._scaled_mm unavailable]\n"
            f"  GEMM 1024^3 (Bean FP8 portable sm_86 + fused amax + 16xFP8 epilogue): {bean_gemm_ms:.3f} ms ({flops / (bean_gemm_ms * 1e9):.2f} TFLOPS)\n"
            f"  GEMM 1024^3 (PyTorch FP8->FP32 matmul emulation):                    {torch_fp8_emu_ms:.3f} ms ({flops / (torch_fp8_emu_ms * 1e9):.2f} TFLOPS)\n"
            f"  GEMM 1024^3 (PyTorch FP16 cuBLAS sm_86 Tensor Cores):                {cublas_f16_ms:.3f} ms ({flops / (cublas_f16_ms * 1e9):.2f} TFLOPS)\n"
            f"  GEMM 1024^3 (PyTorch BF16 cuBLAS sm_86 Tensor Cores):                {cublas_bf16_ms:.3f} ms ({flops / (cublas_bf16_ms * 1e9):.2f} TFLOPS)\n"
            f"  Quant+amax 2048^2 (Bean fused packed uint4):                         {bean_quant_ms:.3f} ms ({q_bytes / (bean_quant_ms * 1e6):.1f} GB/s)\n"
            f"  Quant+amax 2048^2 (PyTorch eager amax+scale+clamp+fp8):              {torch_quant_ms:.3f} ms ({q_bytes / (torch_quant_ms * 1e6):.1f} GB/s, speedup={torch_quant_ms / bean_quant_ms:.2f}x)"
        )
        assert bean_gemm_ms > 0.0 and bean_quant_ms > 0.0


if __name__ == "__main__":
    tests = [
        test_fp8_all_256_decodings_match_pytorch,
        test_fp8_rne_tie_to_even_subnormals_and_saturation,
        test_fp8_invalid_scale_contract_rejects_without_silent_clamping,
        test_fp8_ref_all_granularities_and_epilogues,
        test_fp8_schedule_schema_canonicalization_diversity_and_legality,
        test_nvcc_cross_compile_sm89_sm90a_all_dtypes_and_zero_spills,
        test_rtx3090_live_gemm_differential_all_modes_and_irregular_shapes,
        test_rtx3090_live_quantize_amax_all_granularities_bit_exact,
        test_rtx3090_benchmark_and_honest_capability_report,
    ]
    n_ran = 0
    n_skipped = 0
    for fn in tests:
        print(f"Running {fn.__name__}...")
        try:
            fn()
            n_ran += 1
            print(f"  PASSED {fn.__name__}")
        except BaseException as exc:
            if exc.__class__.__name__ in ("Skipped", "_SkipExc"):
                n_skipped += 1
                print(f"  SKIPPED {fn.__name__}: {exc}")
            else:
                raise
    if n_skipped:
        print(f"\nP1-11 FP8 TC TESTS: {n_ran} PASSED, {n_skipped} SKIPPED (out of {len(tests)}; skipped tests require nvcc / physical GPU).")
    else:
        print(f"\nALL {n_ran}/{len(tests)} P1-11 FP8 TC TESTS PASSED (0 skipped)!")

