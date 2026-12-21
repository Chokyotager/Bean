#!/usr/bin/env python3
"""Comprehensive verification test suite for next-gen & legacy GPU hardware in Bean:
  1. Exhaustive 16-value E2M1 LUT, RNE tie-to-even, ±6.0 saturation & 256-value fp4x2 pack/unpack
  2. MXFP4 (block=32, E8M0) & NVFP4 (block=16, FP8 ue4m3 + global scale + 128x4 swizzle)
     differential matmul tests on CPU, physical RTX 3090 (sm_86), and physical GTX 1070 Ti (sm_61)
     with verified 0 B register spill
  3. Negative capability & invalid-scale rejection tests
  4. Real nvcc cross-compilation + cuobjdump --dump-sass disassembly audits for
     sm_70 (HMMA.884), sm_89 (HMMA.16816 + QMMA.16832 FP8), and sm_90a (UTMALDG + MBARRIER/SYNCS)
  5. Physical RTX 3090 execution of Volta WMMA kernel and GTX 1070 Ti execution of <sm_70 fallback
     differentially against FP64 reference (err < 1e-2)
  6. AMD CDNA MFMA (gfx90a / gfx942) static & PTX-freedom verification
  7. Lean 4 NextGenHW.lean zero-sorry, zero-native_decide, standard-axioms-only verification
"""

from __future__ import annotations

import ctypes as ct
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_fp4 import (
    E2M1_LUT,
    STATUS_CROSS_COMPILED,
    STATUS_EMULATED,
    STATUS_PHYSICALLY_EXECUTED,
    audit_cdna_hip_kernel,
    compile_cuda_shared_lib,
    cross_compile_and_audit,
    decode_e2m1,
    decode_e8m0,
    decode_f8e4m3,
    emit_ada_fp8_mma_cuda,
    emit_cdna_mfma_gemm_hip,
    emit_fp4_gemm_cuda,
    emit_hopper_tma_gemm_cuda,
    emit_hopper_wgmma_attention_cuda,
    emit_hopper_wgmma_gemm_cuda,
    emit_volta_wmma_gemm_cuda,
    encode_e2m1_rne,
    encode_e8m0,
    encode_f8e4m3_rne,
    find_physical_cuda_device_by_arch,
    nvfp4_scale_layout_index,
    nvfp4_scale_layout_inverse,
    pack_fp4x2,
    quantize_mxfp4_matrix,
    quantize_nvfp4_matrix,
    ref_block_scaled_matmul_fp4,
    unpack_fp4x2,
    unpack_fp4x2_hi,
    unpack_fp4x2_lo,
    validate_fp4_mma_capability,
    validate_mfma_capability,
    validate_tma_capability,
    validate_wmma_capability,
)
from bean_hw import detect_toolchain, get_hardware_profile


def _flatten_u8(mat):
    out = bytearray()
    for row in mat:
        out.extend(row)
    return bytes(out)


def _float_to_f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def _f16_bits_to_float(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits))[0])


class TestE2M1AndFP4Packing(unittest.TestCase):
    def test_exhaustive_16_entry_e2m1_lut_and_roundtrip(self):
        expected = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ]
        self.assertEqual(len(E2M1_LUT), 16)
        for code in range(16):
            val = decode_e2m1(code)
            self.assertEqual(val, expected[code])
            # Exact sign preservation including -0.0
            self.assertEqual(math.copysign(1.0, val), math.copysign(1.0, expected[code]))
            # Round-trip encode -> decode is exact for all 16 codes
            self.assertEqual(encode_e2m1_rne(val), code)
            # Sign symmetry: flipping bit 3 negates value
            self.assertEqual(decode_e2m1(code ^ 0x8), -val)
            # Bounded by ±6.0
            self.assertLessEqual(abs(val), 6.0)

    def test_e2m1_rne_midpoints_and_saturation(self):
        # Exact ties-to-even midpoints (positive and negative)
        tie_cases = [
            (0.25, 0.0),   # tie between 0.0 (even, 0) and 0.5 (odd, 1) -> 0.0
            (0.75, 1.0),   # tie between 0.5 (odd, 1) and 1.0 (even, 2) -> 1.0
            (1.25, 1.0),   # tie between 1.0 (even, 2) and 1.5 (odd, 3) -> 1.0
            (1.75, 2.0),   # tie between 1.5 (odd, 3) and 2.0 (even, 4) -> 2.0
            (2.50, 2.0),   # tie between 2.0 (even, 4) and 3.0 (odd, 5) -> 2.0
            (3.50, 4.0),   # tie between 3.0 (odd, 5) and 4.0 (even, 6) -> 4.0
            (5.00, 4.0),   # tie between 4.0 (even, 6) and 6.0 (odd, 7) -> 4.0
            (5.01, 6.0),
            (6.0, 6.0),
            (100.0, 6.0),  # saturation
            (float("inf"), 6.0),
        ]
        for x, exp in tie_cases:
            self.assertEqual(decode_e2m1(encode_e2m1_rne(x)), exp, f"pos x={x}")
            self.assertEqual(decode_e2m1(encode_e2m1_rne(-x)), -exp, f"neg x={-x}")

        with self.assertRaises(ValueError):
            encode_e2m1_rne(float("nan"))

    def test_exhaustive_256_fp4x2_pack_unpack_bijection(self):
        seen = set()
        for lo in range(16):
            for hi in range(16):
                b = pack_fp4x2(lo, hi)
                self.assertGreaterEqual(b, 0)
                self.assertLessEqual(b, 255)
                self.assertEqual(unpack_fp4x2_lo(b), lo)
                self.assertEqual(unpack_fp4x2_hi(b), hi)
                self.assertEqual(unpack_fp4x2(b), (lo, hi))
                seen.add(b)
        self.assertEqual(len(seen), 256)
        for b in range(256):
            self.assertEqual(pack_fp4x2(unpack_fp4x2_lo(b), unpack_fp4x2_hi(b)), b)

    def test_nvfp4_128x4_swizzle_layout_bijection(self):
        num_k_blocks = 8
        M = 256
        seen = set()
        for r in range(M):
            for kb in range(num_k_blocks):
                idx = nvfp4_scale_layout_index(r, kb, num_k_blocks)
                self.assertNotIn(idx, seen)
                seen.add(idx)
                self.assertEqual(nvfp4_scale_layout_inverse(idx, num_k_blocks), (r, kb))
        self.assertEqual(len(seen), M * num_k_blocks)
        self.assertEqual(min(seen), 0)
        self.assertEqual(max(seen), M * num_k_blocks - 1)


class TestNegativeCapabilityAndInvalidScales(unittest.TestCase):
    def test_reject_invalid_mxfp4_e8m0_scales(self):
        # e = 255 is OCP E8M0 NaN sentinel -> MUST be rejected!
        with self.assertRaises(ValueError):
            decode_e8m0(255)
        with self.assertRaises(ValueError):
            decode_e8m0(-1)
        with self.assertRaises(ValueError):
            decode_e8m0(256)
        # Non-positive / non-finite scale rejection
        for bad in (0.0, -0.0, -1.0, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                encode_e8m0(bad)

        # Matmul MUST reject e=255 scale in either A_scales or B_scales
        A_fp4 = [[0] * 16]
        B_fp4 = [[0] * 16]
        with self.assertRaises(ValueError):
            ref_block_scaled_matmul_fp4(A_fp4, [[255]], B_fp4, [[127]], mode="mxfp4")
        with self.assertRaises(ValueError):
            ref_block_scaled_matmul_fp4(A_fp4, [[127]], B_fp4, [[255]], mode="mxfp4")
        # Non-positive / non-finite global_scale rejected
        for bad_gs in (0.0, -2.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ref_block_scaled_matmul_fp4(A_fp4, [[127]], B_fp4, [[127]], mode="mxfp4", global_scale=bad_gs)

    def test_reject_invalid_nvfp4_f8e4m3_scales(self):
        # NaN encodings 0x7F and 0xFF rejected
        with self.assertRaises(ValueError):
            decode_f8e4m3(0x7F, unsigned_scale=True)
        with self.assertRaises(ValueError):
            decode_f8e4m3(0xFF, unsigned_scale=True)
        # Negative ue4m3 scale rejected
        with self.assertRaises(ValueError):
            decode_f8e4m3(0xBC, unsigned_scale=True)
        with self.assertRaises(ValueError):
            encode_f8e4m3_rne(-1.0, unsigned_scale=True)
        with self.assertRaises(ValueError):
            encode_f8e4m3_rne(float("nan"), unsigned_scale=True)
        with self.assertRaises(ValueError):
            encode_f8e4m3_rne(float("inf"), unsigned_scale=True)

        A_fp4 = [[0] * 8]
        B_fp4 = [[0] * 8]
        with self.assertRaises(ValueError):
            ref_block_scaled_matmul_fp4(A_fp4, [[0x7F]], B_fp4, [[0x38]], mode="nvfp4")
        with self.assertRaises(ValueError):
            ref_block_scaled_matmul_fp4(A_fp4, [[0x38]], B_fp4, [[0xB8]], mode="nvfp4")

    def test_reject_unsupported_hardware_capabilities(self):
        sm61 = get_hardware_profile("sm_61")
        sm86 = get_hardware_profile("sm_86")
        sm90 = get_hardware_profile("sm_90")
        sm100 = get_hardware_profile("sm_100")
        gfx90a = get_hardware_profile("gfx90a")
        gfx942 = get_hardware_profile("gfx942")
        gfx1100 = get_hardware_profile("gfx1100")

        # Reject sm_90 TMA on sm_61 and sm_86
        with self.assertRaises(ValueError):
            validate_tma_capability(sm61)
        with self.assertRaises(ValueError):
            emit_hopper_tma_gemm_cuda(target_hw=sm61, require_native_hw=True)
        with self.assertRaises(ValueError):
            validate_tma_capability(sm86)
        validate_tma_capability(sm90)  # allowed

        # Reject sm_100 NVFP4 / MXFP4 MMA on sm_86 and sm_90
        with self.assertRaises(ValueError):
            validate_fp4_mma_capability(sm86, mode="nvfp4")
        with self.assertRaises(ValueError):
            emit_fp4_gemm_cuda(mode="nvfp4", target_hw=sm86, require_native_hw=True)
        with self.assertRaises(ValueError):
            validate_fp4_mma_capability(sm90, mode="mxfp4")
        validate_fp4_mma_capability(sm100, mode="nvfp4")  # allowed

        # Reject Volta WMMA on sm_61
        with self.assertRaises(ValueError):
            validate_wmma_capability(sm61)
        with self.assertRaises(ValueError):
            emit_volta_wmma_gemm_cuda(target_hw=sm61, require_native_hw=True)

        # Reject AMD CDNA MFMA on CUDA / RDNA, and FP8 MFMA on gfx90a
        with self.assertRaises(ValueError):
            validate_mfma_capability(sm86, precision="bf16")
        with self.assertRaises(ValueError):
            validate_mfma_capability(gfx1100, precision="bf16")
        with self.assertRaises(ValueError):
            validate_mfma_capability(gfx90a, precision="fp8")
        validate_mfma_capability(gfx90a, precision="bf16")
        validate_mfma_capability(gfx942, precision="fp8")

        # Reject unaligned TMA tile dimensions
        with self.assertRaises(ValueError):
            emit_hopper_tma_gemm_cuda(tile_m=16, tile_n=3)  # 12B not 16B aligned

    def test_blackwell_toolchain_honesty(self):
        from unittest import mock
        from bean_hw import ToolchainInfo

        tc = detect_toolchain(probe_python_pkgs=False)
        res = cross_compile_and_audit(emit_fp4_gemm_cuda(mode="nvfp4"), "sm_100", [r"MMA"])
        if not tc.nvcc_path:
            self.assertFalse(res["compiled"])
            self.assertFalse(res["sass_verified"])
            self.assertEqual(res["status"], "nvcc_unavailable")
            self.assertEqual(res["verification_level"], STATUS_EMULATED)
        elif not tc.supports_cuda_arch("sm_100"):
            self.assertFalse(res["compiled"])
            self.assertFalse(res["sass_verified"])
            self.assertEqual(res["status"], "toolchain_unavailable")
            self.assertEqual(res["verification_level"], STATUS_EMULATED)

        # Explicitly verify BOTH failure modes deterministically via mocked ToolchainInfo:
        # 1) Missing nvcc -> "nvcc_unavailable"
        no_nvcc = ToolchainInfo(nvcc_path=None, nvcc_version=None, supported_cuda_arches=())
        with mock.patch("bean_fp4.detect_toolchain", return_value=no_nvcc):
            r_no_nvcc = cross_compile_and_audit(emit_fp4_gemm_cuda(mode="nvfp4"), "sm_100", [r"MMA"])
            self.assertFalse(r_no_nvcc["compiled"])
            self.assertFalse(r_no_nvcc["sass_verified"])
            self.assertEqual(r_no_nvcc["status"], "nvcc_unavailable")
            self.assertEqual(r_no_nvcc["verification_level"], STATUS_EMULATED)

        # 2) Present nvcc lacking sm_100 -> "toolchain_unavailable"
        old_nvcc = ToolchainInfo(nvcc_path="/usr/local/cuda/bin/nvcc", nvcc_version="12.5", supported_cuda_arches=("sm_86", "sm_89", "sm_90a"))
        with mock.patch("bean_fp4.detect_toolchain", return_value=old_nvcc):
            r_old = cross_compile_and_audit(emit_fp4_gemm_cuda(mode="nvfp4"), "sm_100", [r"MMA"])
            self.assertFalse(r_old["compiled"])
            self.assertFalse(r_old["sass_verified"])
            self.assertEqual(r_old["status"], "toolchain_unavailable")
            self.assertEqual(r_old["verification_level"], STATUS_EMULATED)


class TestFP4DifferentialCPUAndPhysicalGPUs(unittest.TestCase):
    def _make_problem(self, mode: str, M: int, N: int, K: int, seed: int):
        rng = random.Random(seed)
        A_f = [[rng.uniform(-4.0, 4.0) for _ in range(K)] for _ in range(M)]
        B_f = [[rng.uniform(-4.0, 4.0) for _ in range(K)] for _ in range(N)]
        if mode == "mxfp4":
            A_p, A_s = quantize_mxfp4_matrix(A_f)
            B_p, B_s = quantize_mxfp4_matrix(B_f)
            gs = 1.0
        else:
            A_p, A_s, gs_a = quantize_nvfp4_matrix(A_f)
            B_p, B_s, gs_b = quantize_nvfp4_matrix(B_f)
            gs = float(struct.unpack("<f", struct.pack("<f", gs_a * gs_b))[0])
        ref_C = ref_block_scaled_matmul_fp4(A_p, A_s, B_p, B_s, mode=mode, global_scale=gs)
        return A_p, A_s, B_p, B_s, gs, ref_C

    def test_fp4_cpu_emulation_matches_python_reference(self):
        for mode, K in [("mxfp4", 64), ("nvfp4", 64)]:
            M, N = 24, 20
            A_p, A_s, B_p, B_s, gs, ref_C = self._make_problem(mode, M, N, K, seed=7)
            src = emit_fp4_gemm_cuda(mode=mode, kernel_name=f"test_{mode}", include_host_launcher=True)
            # Confirm consumer Blackwell sm_120a PTX is emitted with exact scale_vec modifiers
            if mode == "nvfp4":
                self.assertIn("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3", src)
            else:
                self.assertIn("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0", src)
            self.assertIn("__CUDA_ARCH__ >= 1200", src)

            with tempfile.TemporaryDirectory(prefix=f"bean_cpu_{mode}_") as tmp:
                so = Path(tmp) / f"lib{mode}_cpu.so"
                subprocess.run(
                    ["g++", "-std=c++17", "-O2", "-fPIC", "-shared", "-x", "c++", "-", "-o", str(so)],
                    input=src, text=True, check=True,
                )
                lib = ct.CDLL(str(so))
                fn = getattr(lib, f"test_{mode}_cpu")
                fn.argtypes = [
                    ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_char_p,
                    ct.POINTER(ct.c_float), ct.c_int, ct.c_int, ct.c_int, ct.c_float,
                ]
                out = (ct.c_float * (M * N))()
                fn(_flatten_u8(A_p), _flatten_u8(A_s), _flatten_u8(B_p), _flatten_u8(B_s), out, M, N, K, ct.c_float(gs))
                max_err = max(
                    abs(float(out[m * N + n]) - ref_C[m][n])
                    for m in range(M) for n in range(N)
                )
                self.assertLess(max_err, 1e-5, f"CPU {mode} mismatch: max_err={max_err}")

    def test_fp4_physical_rtx3090_and_gtx1070ti_zero_spill(self):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        from bean_hw import detect_all_cuda_devices
        tc = detect_toolchain(probe_python_pkgs=False)
        phys_devs = detect_all_cuda_devices()
        runnable = []
        seen_arches = set()
        for dev in phys_devs:
            if dev.available and dev.arch and tc.supports_cuda_arch(dev.arch) and dev.arch not in seen_arches:
                found = find_physical_cuda_device_by_arch(dev.arch)
                if found is not None:
                    seen_arches.add(dev.arch)
                    runnable.append((dev.arch, found[0], found[1]))
        if not runnable:
            self.skipTest("No nvcc-supported physical CUDA GPU detected on host")
        for target_arch, dev_id, dev_info in runnable:
            for mode in ("mxfp4", "nvfp4"):
                M, N, K = 48, 48, 64
                A_p, A_s, B_p, B_s, gs, ref_C = self._make_problem(mode, M, N, K, seed=99)
                src = emit_fp4_gemm_cuda(mode=mode, kernel_name=f"gpu_{mode}", include_host_launcher=True)
                with tempfile.TemporaryDirectory(prefix=f"bean_{target_arch}_{mode}_") as tmp:
                    so_path, metrics = compile_cuda_shared_lib(src, arch=target_arch, out_dir=Path(tmp))
                    self.assertEqual(metrics["spill_bytes"], 0, f"{target_arch}/{mode} had spill: {metrics}")
                    lib = ct.CDLL(str(so_path))
                    fn = getattr(lib, f"launch_gpu_{mode}")
                    fn.argtypes = [
                        ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_char_p,
                        ct.POINTER(ct.c_float), ct.c_int, ct.c_int, ct.c_int, ct.c_float,
                        ct.c_int, ct.POINTER(ct.c_float),
                    ]
                    fn.restype = ct.c_int
                    out = (ct.c_float * (M * N))()
                    ms = ct.c_float(0.0)
                    rc = fn(
                        _flatten_u8(A_p), _flatten_u8(A_s), _flatten_u8(B_p), _flatten_u8(B_s),
                        out, M, N, K, ct.c_float(gs), dev_id, ct.byref(ms),
                    )
                    self.assertEqual(rc, 0, f"CUDA launch failed on {dev_info.device_name} ({target_arch}): rc={rc}")
                    max_err = max(
                        abs(float(out[m * N + n]) - ref_C[m][n])
                        for m in range(M) for n in range(N)
                    )
                    self.assertLess(max_err, 1e-4, f"{target_arch}/{mode} max_err={max_err}")


class TestCrossCompilationAndSASSDisassembly(unittest.TestCase):
    def test_sm70_volta_wmma_sass_hmma_884(self):
        tc = detect_toolchain(probe_python_pkgs=False)
        if not tc.supports_cuda_arch("sm_70"):
            self.skipTest("nvcc toolchain does not support sm_70 (e.g. CUDA 13+)")
        src = emit_volta_wmma_gemm_cuda()
        res = cross_compile_and_audit(
            src,
            arch="sm_70",
            expected_sass_patterns=[r"HMMA\.884\.F32\.F32"],
            forbidden_patterns=[r"HMMA\.16816"],
        )
        self.assertTrue(res["compiled"], res)
        self.assertTrue(res["sass_verified"], res)
        self.assertEqual(res["spill_bytes"], 0, res)
        self.assertEqual(res["verification_level"], STATUS_CROSS_COMPILED)

    def test_sm89_ada_hmma_16816_and_fp8_qmma(self):
        res_f16 = cross_compile_and_audit(
            emit_volta_wmma_gemm_cuda(),
            arch="sm_89",
            expected_sass_patterns=[r"HMMA\.16816\.F32"],
        )
        self.assertTrue(res_f16["compiled"], res_f16)
        self.assertTrue(res_f16["sass_verified"], res_f16)
        self.assertEqual(res_f16["spill_bytes"], 0, res_f16)

        res_fp8 = cross_compile_and_audit(
            emit_ada_fp8_mma_cuda(),
            arch="sm_89",
            expected_sass_patterns=[r"QMMA\.16832\.F32\.E4M3\.E4M3"],
        )
        self.assertTrue(res_fp8["compiled"], res_fp8)
        self.assertTrue(res_fp8["sass_verified"], res_fp8)
        self.assertEqual(res_fp8["spill_bytes"], 0, res_fp8)

    def test_sm90a_hopper_tma_sass_utmaldg_and_mbarrier(self):
        src = emit_hopper_tma_gemm_cuda(tile_m=16, tile_n=16)
        res = cross_compile_and_audit(
            src,
            arch="sm_90a",
            expected_sass_patterns=[
                r"UTMALDG\.2D",
                r"SYNCS\.ARRIVE\.TRANS64",
                r"SYNCS\.PHASECHK\.TRANS64\.TRYWAIT",
            ],
        )
        self.assertTrue(res["compiled"], res)
        self.assertTrue(res["sass_verified"], res)
        self.assertEqual(res["spill_bytes"], 0, res)
        self.assertEqual(res["verification_level"], STATUS_CROSS_COMPILED)

    def test_sm90a_hopper_wgmma_ping_pong_attention_sass_and_dtypes(self):
        # 2-warpgroup ping-pong (384 threads: WG0 & WG1 consumers + WG2 TMA producer) across all 3 dtypes
        for dtype, mma_pat in [
            ("bf16", r"HGMMA\.64x64x16\.F32\.BF16"),
            ("f16", r"HGMMA\.64x64x16\.F32\b"),
            ("f8e4m3", r"QGMMA\.64x64x32\.F32\.E4M3\.E4M3"),
        ]:
            src = emit_hopper_wgmma_attention_cuda(dtype=dtype, ping_pong=True, warp_specialised=True)
            self.assertIn("setmaxnreg.dec.sync.aligned.u32 40", src)
            self.assertIn("setmaxnreg.inc.sync.aligned.u32 168", src)
            self.assertIn("ex2.approx.ftz.f32", src)
            self.assertIn("bar.sync 1, 256", src)
            self.assertIn("bar.arrive 1, 256", src)
            res = cross_compile_and_audit(
                src,
                arch="sm_90a",
                expected_sass_patterns=[
                    mma_pat,
                    r"UTMALDG\.2D",
                    r"USETMAXREG\.TRY_ALLOC\.CTAPOOL",
                    r"USETMAXREG\.DEALLOC\.CTAPOOL",
                    r"MUFU\.EX2",
                    r"WARPGROUP\.DEPBAR\.LE",
                    r"BAR\.SYNC",
                    r"BAR\.ARV",
                ],
                extra_nvcc_flags=["-O3"],
            )
            self.assertTrue(res["compiled"], f"dtype={dtype}: {res}")
            self.assertTrue(res["sass_verified"], f"dtype={dtype}: {res}")
            self.assertEqual(res["spill_bytes"], 0, f"dtype={dtype}: {res}")
            self.assertEqual(res["verification_level"], STATUS_CROSS_COMPILED)

        # Single-consumer warp-specialised mode (ping_pong=False, 160 threads, 232 consumer regs)
        src_nopp = emit_hopper_wgmma_attention_cuda(dtype="bf16", ping_pong=False, warp_specialised=True)
        self.assertIn("__launch_bounds__(160, 1)", src_nopp)
        self.assertIn("setmaxnreg.inc.sync.aligned.u32 232", src_nopp)
        res_nopp = cross_compile_and_audit(
            src_nopp,
            arch="sm_90a",
            expected_sass_patterns=[
                r"HGMMA\.64x64x16\.F32\.BF16",
                r"UTMALDG\.2D",
                r"USETMAXREG\.TRY_ALLOC\.CTAPOOL",
                r"USETMAXREG\.DEALLOC\.CTAPOOL",
                r"MUFU\.EX2",
            ],
            extra_nvcc_flags=["-O3"],
        )
        self.assertTrue(res_nopp["compiled"], res_nopp)
        self.assertTrue(res_nopp["sass_verified"], res_nopp)
        self.assertEqual(res_nopp["spill_bytes"], 0, res_nopp)

        # Dynamic SMEM path (head_dim=128, ping_pong=True) and portable <sm_90 fallbacks (sm_86, sm_61)
        src_d128 = emit_hopper_wgmma_attention_cuda(head_dim=128, dtype="bf16", ping_pong=True)
        res_d128 = cross_compile_and_audit(
            src_d128,
            arch="sm_90a",
            expected_sass_patterns=[r"HGMMA\.64x64x16\.F32\.BF16", r"UTMALDG\.2D", r"USETMAXREG"],
            extra_nvcc_flags=["-O3"],
        )
        self.assertTrue(res_d128["compiled"], res_d128)
        self.assertTrue(res_d128["sass_verified"], res_d128)
        self.assertEqual(res_d128["spill_bytes"], 0, res_d128)

        tc = detect_toolchain(probe_python_pkgs=False)
        fb_arches = [a for a in ("sm_86", "sm_61") if tc.supports_cuda_arch(a)]
        for fb_arch in fb_arches:
            res_fb = cross_compile_and_audit(
                emit_hopper_wgmma_attention_cuda(dtype="bf16", ping_pong=True),
                arch=fb_arch,
                expected_sass_patterns=[r"FFMA"],
                extra_nvcc_flags=["-O3"],
            )
            self.assertTrue(res_fb["compiled"], f"{fb_arch}: {res_fb}")
            self.assertEqual(res_fb["spill_bytes"], 0, f"{fb_arch}: {res_fb}")

    def test_sm90a_hopper_wgmma_gemm_sass_and_dtypes(self):
        sm86 = get_hardware_profile("sm_86")
        with self.assertRaises(ValueError):
            emit_hopper_wgmma_gemm_cuda(target_hw=sm86, require_native_hw=True)

        for dtype, mma_pat in [
            ("bf16", r"HGMMA\.64x64x16\.F32\.BF16"),
            ("f16", r"HGMMA\.64x64x16\.F32\b"),
            ("f8e4m3", r"QGMMA\.64x64x32\.F32\.E4M3\.E4M3"),
        ]:
            src = emit_hopper_wgmma_gemm_cuda(bm=64, bn=64, bk=64, stages=2, dtype=dtype, warp_specialised=True)
            self.assertIn("setmaxnreg.dec.sync.aligned.u32 40", src)
            self.assertIn("setmaxnreg.inc.sync.aligned.u32 232", src)
            res = cross_compile_and_audit(
                src,
                arch="sm_90a",
                expected_sass_patterns=[
                    mma_pat,
                    r"UTMALDG\.2D",
                    r"USETMAXREG\.TRY_ALLOC\.CTAPOOL",
                    r"USETMAXREG\.DEALLOC\.CTAPOOL",
                    r"WARPGROUP\.DEPBAR\.LE",
                ],
                extra_nvcc_flags=["-O3"],
            )
            self.assertTrue(res["compiled"], f"gemm dtype={dtype}: {res}")
            self.assertTrue(res["sass_verified"], f"gemm dtype={dtype}: {res}")
            self.assertEqual(res["spill_bytes"], 0, f"gemm dtype={dtype}: {res}")
            self.assertEqual(res["verification_level"], STATUS_CROSS_COMPILED)

        # Portable <sm_90 fallback compiles cleanly on supported pre-Hopper arches (e.g. sm_86, and sm_61 on CUDA <=12)
        tc = detect_toolchain(probe_python_pkgs=False)
        fb_arches = [a for a in ("sm_86", "sm_61") if tc.supports_cuda_arch(a)]
        for fb_arch in fb_arches:
            res_fb = cross_compile_and_audit(
                emit_hopper_wgmma_gemm_cuda(dtype="bf16"),
                arch=fb_arch,
                expected_sass_patterns=[r"FFMA"],
                extra_nvcc_flags=["-O3"],
            )
            self.assertTrue(res_fb["compiled"], f"gemm {fb_arch}: {res_fb}")
            self.assertEqual(res_fb["spill_bytes"], 0, f"gemm {fb_arch}: {res_fb}")

    def test_blackwell_sm100a_tcgen05_and_sm120a_mma_guards(self):
        for mode, scale_vec, sm120_scale_dt in [
            ("nvfp4", "scale_vec::4X", "ue4m3"),
            ("mxfp4", "scale_vec::2X", "ue8m0"),
        ]:
            src = emit_fp4_gemm_cuda(mode=mode)
            # Consumer Blackwell sm_120a guard
            self.assertIn("#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)", src)
            self.assertIn(
                f"mma.sync.aligned.kind::mxf4nvf4.block_scale.{scale_vec}.m16n8k64.row.col.f32.e2m1.e2m1.f32.{sm120_scale_dt}",
                src,
            )
            # Datacenter Blackwell sm_100a guard & full tcgen05 TMEM lifecycle
            self.assertIn("#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)", src)
            self.assertIn("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32", src)
            self.assertIn(f"tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.{scale_vec}", src)
            self.assertIn("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64", src)
            self.assertIn("tcgen05.ld.sync.aligned.32x32b.x4.b32", src)
            self.assertIn("tcgen05.dealloc.cta_group::1.sync.aligned.b32", src)
            # Ensure guard ordering: >= 1200 precedes >= 1000 && < 1200 precedes #else
            idx_120 = src.index("__CUDA_ARCH__ >= 1200")
            idx_100 = src.index("(__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)")
            idx_else = src.index("#else\n    // Bit-accurate <sm_100")
            self.assertLess(idx_120, idx_100)
            self.assertLess(idx_100, idx_else)

        # Honest toolchain check for sm_100a (distinguishing missing nvcc vs unsupported arch)
        tc = detect_toolchain(probe_python_pkgs=False)
        res_100a = cross_compile_and_audit(emit_fp4_gemm_cuda(mode="nvfp4"), "sm_100a", [r"MMA"])
        if not tc.nvcc_path:
            self.assertFalse(res_100a["compiled"])
            self.assertEqual(res_100a["status"], "nvcc_unavailable")
            self.assertEqual(res_100a["verification_level"], STATUS_EMULATED)
        elif not tc.supports_cuda_arch("sm_100a"):
            self.assertFalse(res_100a["compiled"])
            self.assertEqual(res_100a["status"], "toolchain_unavailable")
            self.assertEqual(res_100a["verification_level"], STATUS_EMULATED)
        else:
            self.assertTrue(res_100a["compiled"], res_100a)
            self.assertEqual(res_100a["verification_level"], STATUS_CROSS_COMPILED)


class TestVoltaWMMAPhysicalDualGPUExecution(unittest.TestCase):
    def test_physical_rtx3090_wmma_and_gtx1070ti_fallback_vs_fp64(self):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        M, N, K = 64, 64, 64
        rng = random.Random(2026)
        A_bits = [_float_to_f16_bits(rng.uniform(-1.0, 1.0)) for _ in range(M * K)]
        B_bits = [_float_to_f16_bits(rng.uniform(-1.0, 1.0)) for _ in range(K * N)]
        A_f64 = [_f16_bits_to_float(b) for b in A_bits]
        B_f64 = [_f16_bits_to_float(b) for b in B_bits]
        ref_C = [
            sum(A_f64[m * K + k] * B_f64[k * N + n] for k in range(K))
            for m in range(M) for n in range(N)
        ]

        src = emit_volta_wmma_gemm_cuda(kernel_name="phys_wmma", include_host_launcher=True)
        from bean_hw import detect_all_cuda_devices
        tc = detect_toolchain(probe_python_pkgs=False)
        phys_devs = detect_all_cuda_devices()
        runnable = []
        seen_arches = set()
        for dev in phys_devs:
            if dev.available and dev.arch and tc.supports_cuda_arch(dev.arch) and dev.arch not in seen_arches:
                found = find_physical_cuda_device_by_arch(dev.arch)
                if found is not None:
                    seen_arches.add(dev.arch)
                    runnable.append((dev.arch, found[0], found[1]))
        if not runnable:
            self.skipTest("No nvcc-supported physical CUDA GPU detected on host")
        for arch, dev_id, dev_info in runnable:
            with tempfile.TemporaryDirectory(prefix=f"bean_wmma_{arch}_") as tmp:
                so_path, metrics = compile_cuda_shared_lib(src, arch=arch, out_dir=Path(tmp))
                self.assertEqual(metrics["spill_bytes"], 0, f"{arch} WMMA spill: {metrics}")
                lib = ct.CDLL(str(so_path))
                fn = lib.launch_phys_wmma
                fn.argtypes = [
                    ct.POINTER(ct.c_uint16), ct.POINTER(ct.c_uint16), ct.POINTER(ct.c_float),
                    ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_float),
                ]
                fn.restype = ct.c_int
                hA = (ct.c_uint16 * (M * K))(*A_bits)
                hB = (ct.c_uint16 * (K * N))(*B_bits)
                hC = (ct.c_float * (M * N))()
                ms = ct.c_float(0.0)
                rc = fn(hA, hB, hC, M, N, K, dev_id, ct.byref(ms))
                self.assertEqual(rc, 0, f"WMMA launch failed on {dev_info.device_name} ({arch}): rc={rc}")
                max_err = max(abs(float(hC[i]) - ref_C[i]) for i in range(M * N))
                self.assertLess(max_err, 1e-2, f"{arch} WMMA vs FP64 max_err={max_err}")


class TestAMDCDNAMFMAAudit(unittest.TestCase):
    def test_cdna_mfma_ptx_free_and_intrinsics(self):
        cases = [
            ("gfx90a", "bf16", "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"),
            ("gfx90a", "f16", "__builtin_amdgcn_mfma_f32_16x16x16f16"),
            ("gfx942", "bf16", "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"),
            ("gfx942", "fp8", "__builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8"),
        ]
        for arch, prec, intr in cases:
            src = emit_cdna_mfma_gemm_hip(precision=prec)
            res = audit_cdna_hip_kernel(src, arch=arch, precision=prec)
            self.assertTrue(res["static_verified"], res)
            self.assertTrue(res["ptx_free"], res)
            self.assertEqual(res["intrinsic_found"], intr)
            self.assertTrue(res["wave64_verified"])
            self.assertTrue(res["lds_64k_guarded"])
            if not res["compiled"]:
                self.assertEqual(res["status"], "hipcc unavailable — statically verified")


class TestLean4NextGenHWProofsAndAxioms(unittest.TestCase):
    def test_lean_nextgen_hw_zero_sorry_standard_axioms_only(self):
        lean_file = ROOT / "lean" / "Bean" / "Verified" / "NextGenHW.lean"
        txt = lean_file.read_text(encoding="utf-8")
        # Strip block comments (/- ... -/) and line comments (-- ...) before checking code tokens
        code_only = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
        code_only = re.sub(r"--[^\n]*", "", code_only)
        self.assertNotRegex(code_only, r"\bsorry\b")
        self.assertNotRegex(code_only, r"\bnative_decide\b")

        lean_dir = ROOT / "lean"
        pr = subprocess.run(
            ["lake", "env", "lean", "Bean/Verified/NextGenHW.lean"],
            cwd=str(lean_dir),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(pr.returncode, 0, f"Lean compile failed:\n{pr.stdout}\n{pr.stderr}")

        # Verify #print axioms on every key theorem
        axiom_script = """
import Bean.Verified.NextGenHW
#print axioms Bean.Verified.NextGenHW.unpack_pack_fp4x2
#print axioms Bean.Verified.NextGenHW.pack_unpack_fp4x2
#print axioms Bean.Verified.NextGenHW.e2m1_sign_symmetry
#print axioms Bean.Verified.NextGenHW.e2m1_bounded
#print axioms Bean.Verified.NextGenHW.nvfp4_swizzle_bijective
#print axioms Bean.Verified.NextGenHW.tma_pipeline_race_free
#print axioms Bean.Verified.NextGenHW.volta_wmma_coverage
#print axioms Bean.Verified.NextGenHW.cdna_mfma_16x16_coverage
"""
        pr_ax = subprocess.run(
            ["lake", "env", "lean", "--stdin"],
            cwd=str(lean_dir),
            input=axiom_script,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(pr_ax.returncode, 0, f"Lean axiom check failed:\n{pr_ax.stdout}\n{pr_ax.stderr}")
        out = pr_ax.stdout
        self.assertNotIn("sorryAx", out)
        self.assertNotIn("Lean.ofReduceBool", out)
        self.assertNotIn("Lean.trustCompiler", out)
        allowed_axioms = {"propext", "Classical.choice", "Quot.sound"}
        for ln in out.splitlines():
            if "depends on axioms:" in ln:
                ax_part = ln.split("[", 1)[1].split("]", 1)[0]
                used = {a.strip() for a in ax_part.split(",") if a.strip()}
                self.assertTrue(used.issubset(allowed_axioms), f"Unexpected axioms in: {ln}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
