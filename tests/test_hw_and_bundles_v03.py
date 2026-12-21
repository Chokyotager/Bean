#!/usr/bin/env python3
"""Comprehensive v0.3.1 test suite for:
  - Deliverable A: Unified Hardware Capability & Resource Model (`src/bean_hw.py`)
      * Authoritative NVIDIA (Pascal sm_61 .. Blackwell sm_100/sm_120) & AMD (CDNA1-3 / RDNA2-4) profiles
      * Dynamic toolchain detection (`detect_toolchain`) & available vs unavailable cross-compilation targets
      * Conservative `select_hw_contract` & fail-closed `validate_hw_contract_for_target`
      * Occupancy (`estimate_occupancy_blocks_per_sm`) & hardware-aware grid-stride CTAs (`hardware_grid_stride_ctas`)
  - Deliverable B: Parameter-Level Mixed-Precision Bundle Dispatch & Canary Buffer Safety (`src/bean_bundle.py`)
      * Complete ordered per-parameter ABI signatures (`param_dtypes`, `abi_signature_key`, manifest JSON)
      * Fail-closed `verify_dispatch_totality()` (equal-specificity overlap, un-disambiguated legacy ambiguity, param mismatch)
      * Legacy `-3` ambiguity code & full `bean_select_abi_<name>` / `bean_dispatch_abi_<name>` across CPU `.so`, CUDA `.cuh`, ROCm `.cuh`, Python
      * Canary-protected output buffers (0 out-of-bounds corruption) & undersized-buffer rejection (`rc == -4`)
      * Real `nvcc` compilation & physical GPU execution on BOTH GTX 1070 Ti (`sm_61`) AND RTX 3090 (`sm_86`)!
      * Exhaustive stale-certificate rejection across code, KIR, schedule, rule, dtype_map, and contract mutations
"""
from __future__ import annotations

import copy
import ctypes as ct
import importlib.util
import json
import math
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import BeanCompileError, parse_bean_source
from bean_bundle import (
    DTYPE_CODE,
    DTYPE_ITEMSIZE,
    ParetoArchive,
    WorkloadRule,
    build_bundle_manifest,
    build_pareto_variant,
    canonical_abi_signature_key,
    export_cuh_bundle,
    export_so_bundle,
)
from bean_hw import (
    ARCH_PROFILES,
    GpuHardwareInfo,
    ToolchainInfo,
    detect_all_cuda_devices,
    detect_cuda_hardware,
    detect_toolchain,
    estimate_occupancy_blocks_per_sm,
    get_hardware_profile,
    gpu_info_for_arch,
    hardware_grid_stride_ctas,
    select_hw_contract,
    validate_hw_contract_for_target,
)
from bean_interp import interpret_bean
from bean_typecheck import typecheck_program


def _f32_to_bf16_u16(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _bf16_u16_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (int(u) & 0xFFFF) << 16))[0]


# ============================================================================
# Suite 1: Authoritative Hardware Profiles (Pascal..Blackwell & CDNA/RDNA)
# ============================================================================

def test_1_hardware_profiles_and_capabilities() -> None:
    print("[V03-1] Testing authoritative NVIDIA & AMD hardware profiles & capability fields...", flush=True)

    required_cuda = ("sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_120")
    required_rocm = ("gfx908", "gfx90a", "gfx942", "gfx1030", "gfx1100", "gfx1200")
    for k in required_cuda + required_rocm:
        assert k in ARCH_PROFILES, f"Missing authoritative ARCH_PROFILES entry {k!r}"
        p = get_hardware_profile(k)
        assert p.arch == k, f"Expected arch={k}, got {p.arch}"
        assert p.sm_count > 0 and p.l2_cache_bytes > 0 and p.max_blocks_per_sm in (16, 24, 32)

    # NVIDIA capability progression: Pascal -> Volta -> Turing -> Ampere -> Ada -> Hopper -> Blackwell
    p61 = get_hardware_profile("sm_61")
    p70 = get_hardware_profile("sm_70")
    p75 = get_hardware_profile("sm_75")
    p80 = get_hardware_profile("sm_80")
    p86 = get_hardware_profile("sm_86")
    p89 = get_hardware_profile("sm_89")
    p90 = get_hardware_profile("sm_90")
    p90a = get_hardware_profile("sm_90a")
    p100 = get_hardware_profile("sm_100")
    p120 = get_hardware_profile("sm_120")

    assert p61.max_smem_per_block_optin == 49152 and not p61.supports_wmma_f16 and not p61.supports_tc_mma and not p61.supports_bf16
    assert p70.supports_wmma_f16 and not p70.supports_ldmatrix and not p70.supports_tc_mma and p70.max_blocks_per_sm == 32
    assert p75.supports_wmma_f16 and p75.supports_ldmatrix and not p75.supports_cp_async and p75.max_blocks_per_sm == 16
    assert p80.supports_tc_mma and p80.supports_cp_async and p80.supports_bf16 and p80.max_smem_per_block_optin == 166912 and p80.max_blocks_per_sm == 32
    assert p86.supports_tc_mma and p86.supports_int8_mma and not p86.supports_fp8_mma and p86.max_smem_per_block_optin == 101376 and p86.max_blocks_per_sm == 16
    assert p89.supports_fp8_mma and not p89.supports_tma and p89.max_blocks_per_sm == 24
    assert p90.supports_tma and p90.supports_fp8_mma and not p90.supports_nvfp4_mma and p90.max_smem_per_block_optin == 232448
    assert p90a.supports_tma and p90a.compute_cap == 90
    assert p100.supports_tma and p100.supports_nvfp4_mma and p100.supports_mxfp4_mma and p100.max_smem_per_block_optin == 232448 and p100.max_blocks_per_sm == 32
    assert p120.supports_tma and p120.supports_nvfp4_mma and p120.supports_mxfp4_mma and p120.max_smem_per_block_optin == 101376 and p120.max_blocks_per_sm == 24
    for p in (p61, p70, p75, p80, p86, p89, p90, p90a, p100, p120):
        assert p.backend == "cuda" and p.wave_size == 32 and p.supported_wave_sizes == (32,)
        assert not p.supports_mfma and not p.supports_bf16_mfma and not p.supports_fp8_mfma

    # AMD ROCm capability progression: CDNA1 -> CDNA2 -> CDNA3 & RDNA2 -> RDNA3 -> RDNA4
    g908 = get_hardware_profile("gfx908")
    g90a = get_hardware_profile("gfx90a")
    g942 = get_hardware_profile("gfx942")
    g1030 = get_hardware_profile("gfx1030")
    g1100 = get_hardware_profile("gfx1100")
    g1200 = get_hardware_profile("gfx1200")

    assert g908.wave_size == 64 and g908.supported_wave_sizes == (64,) and g908.supports_mfma and not g908.supports_bf16_mfma and not g908.supports_fp8_mfma
    assert g90a.wave_size == 64 and g90a.supported_wave_sizes == (64,) and g90a.supports_mfma and g90a.supports_bf16_mfma and not g90a.supports_fp8_mfma
    assert g942.wave_size == 64 and g942.supported_wave_sizes == (64,) and g942.supports_mfma and g942.supports_bf16_mfma and g942.supports_fp8_mfma
    assert g1030.wave_size == 32 and g1030.supported_wave_sizes == (32, 64) and not g1030.supports_mfma and not g1030.supports_bf16
    assert g1100.wave_size == 32 and g1100.supported_wave_sizes == (32, 64) and not g1100.supports_mfma and g1100.supports_bf16
    assert g1200.wave_size == 32 and g1200.supported_wave_sizes == (32, 64) and not g1200.supports_mfma and g1200.supports_bf16 and g1200.supports_fp8_mma

    # Name/alias lookups & backend validation (fail-closed!)
    assert get_hardware_profile("GTX 1070 Ti", backend="cuda").arch == "sm_61"
    assert get_hardware_profile("RTX 3090", backend="cuda").arch == "sm_86"
    assert get_hardware_profile("L40S").sm_count == 142 and get_hardware_profile("L40S").arch == "sm_89"
    assert get_hardware_profile("RTX 2080").sm_count == 46 and get_hardware_profile("RTX 2080").arch == "sm_75"
    assert get_hardware_profile("H100").arch == "sm_90"
    assert get_hardware_profile("B200").arch == "sm_100"
    assert get_hardware_profile("RTX 5090").arch == "sm_120"
    assert get_hardware_profile("MI300X", backend="rocm").arch == "gfx942"
    assert get_hardware_profile("compute_86").arch == "sm_86"
    assert gpu_info_for_arch("sm_100").supports_nvfp4_mma

    for bad_arch, bad_backend in (("sm_86", "rocm"), ("gfx90a", "cuda"), ("sm_80", "unknown")):
        try:
            get_hardware_profile(bad_arch, backend=bad_backend)
            raise AssertionError(f"Expected ValueError for ({bad_arch}, {bad_backend})")
        except ValueError:
            pass

    # Live host detection populates all new capability fields
    devs = detect_all_cuda_devices(ROOT)
    if devs:
        arches = {d.arch for d in devs}
        for d in devs:
            assert d.max_blocks_per_sm in (16, 24, 32) and d.l2_cache_bytes > 0
            if d.arch == "sm_61":
                assert not d.supports_wmma_f16 and not d.supports_bf16 and d.sm_count == 19
            elif d.arch == "sm_86":
                assert d.supports_wmma_f16 and d.supports_tc_mma and not d.supports_tma and d.sm_count == 82
        cu_best = detect_cuda_hardware(ROOT)
        assert cu_best.available and cu_best.l2_cache_bytes > 0 and cu_best.max_blocks_per_sm in (16, 24, 32)
        print(f"  [INFO] Live CUDA devices probed: {sorted(arches)}", flush=True)

    print("  [PASS] Suite V03-1 (hardware profiles & capabilities) OK", flush=True)


# ============================================================================
# Suite 2: Dynamic Toolchain Detection (`detect_toolchain`)
# ============================================================================

def test_2_toolchain_detection() -> None:
    print("[V03-2] Testing dynamic toolchain detection & cross-compilation target classification...", flush=True)

    tc = detect_toolchain()
    assert tc.gxx_path is not None and tc.gxx_version != "", f"Expected g++ on host: {tc}"
    if shutil.which("nvcc"):
        assert tc.nvcc_path is not None and tc.nvcc_major >= 11
        assert tc.ptxas_path is not None
        assert len(tc.supported_cuda_arches) > 0
        assert tc.supports_cuda_arch("sm_61") and tc.supports_cuda_arch("sm_86")
        parts = tc.classify_cuda_targets()
        assert "sm_86" in parts["available"]
        # CUDA < 12.8 cannot compile Blackwell sm_100/sm_120 -> MUST classify them as unavailable!
        if (tc.nvcc_major, tc.nvcc_minor) < (12, 8):
            assert not tc.supports_cuda_arch("sm_100") and not tc.supports_cuda_arch("sm_120")
            assert "sm_100" in tc.unavailable_cuda_arches and "sm_120" in tc.unavailable_cuda_arches
            assert "sm_100" in parts["unavailable"] and "sm_120" in parts["unavailable"]
        if tc.supports_cuda_arch("sm_90"):
            assert tc.supports_cuda_arch("sm_90a")
        print(
            f"  [INFO] Host nvcc={tc.nvcc_version} | avail={len(parts['available'])} "
            f"| unavail={parts['unavailable']} | torch={tc.torch_version} | triton={tc.triton_version}",
            flush=True,
        )

    # Synthetic CUDA 12.9+ toolchain supports Blackwell sm_100/sm_120
    tc_129 = ToolchainInfo(
        nvcc_path="/usr/local/cuda/bin/nvcc",
        nvcc_version="12.9.0",
        nvcc_major=12,
        nvcc_minor=9,
        supported_cuda_arches=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"),
        unavailable_cuda_arches=("sm_61", "sm_70"),
    )
    assert tc_129.supports_cuda_arch("sm_100") and tc_129.supports_cuda_arch("sm_120")
    assert tc_129.supports_cuda_arch("sm_100a") and not tc_129.supports_cuda_arch("sm_61")
    cls129 = tc_129.classify_cuda_targets()
    assert "sm_100" in cls129["available"] and "sm_120" in cls129["available"] and "sm_61" in cls129["unavailable"]

    print("  [PASS] Suite V03-2 (dynamic toolchain detection) OK", flush=True)


# ============================================================================
# Suite 3: Conservative `select_hw_contract` & `validate_hw_contract_for_target`
# ============================================================================

def test_3_conservative_hw_contracts() -> None:
    print("[V03-3] Testing conservative hw_contract selection & fail-closed over-claim rejection...", flush=True)

    p61 = get_hardware_profile("sm_61")
    p70 = get_hardware_profile("sm_70")
    p80 = get_hardware_profile("sm_80")
    p86 = get_hardware_profile("sm_86")
    p90 = get_hardware_profile("sm_90")
    p120 = get_hardware_profile("sm_120")
    g90a = get_hardware_profile("gfx90a")
    g942 = get_hardware_profile("gfx942")
    g1100 = get_hardware_profile("gfx1100")

    # Positive conservative selections
    assert select_hw_contract("cpu", dynamic_smem_bytes=0) == "cpu"
    assert select_hw_contract("cuda", hw=None, dynamic_smem_bytes=0) == "cuda"
    assert select_hw_contract("cuda", hw=None, dynamic_smem_bytes=49152) == "cuda"
    assert select_hw_contract("cuda", hw=p86, dynamic_smem_bytes=32768) == "cuda"   # Weakest contract covering 32 KiB!
    assert select_hw_contract("cuda", hw=p86, dynamic_smem_bytes=65536) == "cuda_ampere"
    assert select_hw_contract("cuda", hw=p120, dynamic_smem_bytes=98304) == "cuda_ampere"
    assert select_hw_contract("cuda", hw=p80, dynamic_smem_bytes=131072) == "cuda_a100"
    assert select_hw_contract("cuda", hw=p90, dynamic_smem_bytes=166912) == "cuda_a100"
    assert select_hw_contract("rocm", hw=None, dynamic_smem_bytes=65536) == "rocm_cdna"  # Conservative wave64!
    assert select_hw_contract("rocm", hw=g90a, dynamic_smem_bytes=65536) == "rocm_cdna"
    assert select_hw_contract("rocm", hw=g1100, dynamic_smem_bytes=65536) == "rocm_rdna"

    # Negative over-claiming rejections in select_hw_contract
    for tgt, hw_prof, smem in (
        ("cpu", None, 1024),
        ("cuda", p61, 65536),       # 64 KiB > sm_61 48 KiB
        ("cuda", None, 65536),      # Never silently claim >48 KiB without hw
        ("cuda", p86, 131072),      # 128 KiB > sm_86 99 KiB
        ("cuda", p120, 131072),     # 128 KiB > sm_120 99 KiB
        ("cuda", p90, 200000),      # Exceeds strongest Lean CUDA contract (cuda_a100 = 166912B)
        ("rocm", g90a, 65537),      # Exceeds 64 KiB LDS
        ("cuda", g90a, 0),          # Backend mismatch
        ("rocm", p86, 0),           # Backend mismatch
    ):
        try:
            got = select_hw_contract(tgt, hw=hw_prof, dynamic_smem_bytes=smem)
            raise AssertionError(f"select_hw_contract({tgt}, {hw_prof}, {smem}) should fail, returned {got!r}")
        except ValueError:
            pass

    # Positive & negative validate_hw_contract_for_target
    assert validate_hw_contract_for_target("cuda", "cuda", p61)[0]
    assert validate_hw_contract_for_target("cuda_ampere", "cuda", p86)[0]
    assert validate_hw_contract_for_target("cuda_ampere", "cuda", p80)[0]
    assert validate_hw_contract_for_target("cuda_a100", "cuda", p80)[0]
    assert validate_hw_contract_for_target("cuda_a100", "cuda", p90)[0]
    assert validate_hw_contract_for_target("rocm_cdna", "rocm", g90a)[0]
    assert validate_hw_contract_for_target("rocm_cdna", "rocm", g1100)[0]  # wave64 runs on RDNA (conservative!)
    assert validate_hw_contract_for_target("rocm_rdna", "rocm", g1100)[0]

    for bad_hc, bad_tgt, bad_hw in (
        ("cuda_ampere", "cuda", p61),   # 101 KiB over-claims sm_61 48 KiB!
        ("cuda_ampere", "cuda", p70),   # 101 KiB over-claims sm_70 96 KiB!
        ("cuda_a100", "cuda", p86),     # 163 KiB over-claims sm_86 99 KiB!
        ("cuda_a100", "cuda", p120),    # 163 KiB over-claims sm_120 99 KiB!
        ("rocm_rdna", "rocm", g90a),    # wave32 over-claims CDNA2 wave64-only!
        ("rocm_rdna", "rocm", g942),    # wave32 over-claims CDNA3 wave64-only!
        ("cuda_ampere", "rocm", g90a),  # target mismatch
        ("rocm_cdna", "cuda", p86),     # target mismatch
        ("nonexistent_contract", "cuda", p86),
    ):
        ok, msg = validate_hw_contract_for_target(bad_hc, bad_tgt, bad_hw)
        assert not ok, f"validate_hw_contract_for_target({bad_hc}, {bad_tgt}, {bad_hw.arch}) MUST fail!"

    print("  [PASS] Suite V03-3 (conservative hw_contract selection & validation) OK", flush=True)


# ============================================================================
# Suite 4: Occupancy & Hardware-Aware Grid-Stride CTA Calculation
# ============================================================================

def test_4_occupancy_and_grid_stride_ctas() -> None:
    print("[V03-4] Testing occupancy & hardware-aware grid-stride CTA helpers...", flush=True)

    p61 = get_hardware_profile("sm_61")
    p86 = get_hardware_profile("sm_86")
    p89 = get_hardware_profile("sm_89")
    p90 = get_hardware_profile("sm_90")
    p100 = get_hardware_profile("sm_100")
    p120 = get_hardware_profile("sm_120")
    g942 = get_hardware_profile("gfx942")

    # Register-limited: 256 thr * 64 regs = 16384 regs/CTA -> 65536 // 16384 = 4 blocks/SM
    assert estimate_occupancy_blocks_per_sm(p86, 256, regs_per_thread=64, smem_bytes=0) == 4
    # Thread-limited on sm_86 (1536 // 256 = 6) vs sm_90 (2048 // 256 = 8)
    assert estimate_occupancy_blocks_per_sm(p86, 256, regs_per_thread=32, smem_bytes=0) == 6
    assert estimate_occupancy_blocks_per_sm(p90, 256, regs_per_thread=32, smem_bytes=0) == 8
    # Max-blocks-per-SM-limited: 64 thr * 16 regs -> 1536/64=24, sm_86 caps at 16, sm_89 caps at 24, sm_90 caps at 32
    assert estimate_occupancy_blocks_per_sm(p86, 64, regs_per_thread=16, smem_bytes=0) == 16
    assert estimate_occupancy_blocks_per_sm(p89, 64, regs_per_thread=16, smem_bytes=0) == 24
    assert estimate_occupancy_blocks_per_sm(p90, 64, regs_per_thread=16, smem_bytes=0) == 32
    # SMEM-limited: 65536B SMEM on sm_86 (102400B/SM) -> 1 block/SM; on sm_61 (49152B opt-in) -> 0 (unlaunchable!)
    assert estimate_occupancy_blocks_per_sm(p86, 256, regs_per_thread=32, smem_bytes=65536) == 1
    assert estimate_occupancy_blocks_per_sm(p61, 256, regs_per_thread=32, smem_bytes=65536) == 0
    assert estimate_occupancy_blocks_per_sm(p86, 2048, regs_per_thread=32, smem_bytes=0) == 0
    assert estimate_occupancy_blocks_per_sm(p86, 256, regs_per_thread=300, smem_bytes=0) == 0

    # Hardware-aware grid-stride CTA counts scale cleanly with explicit cross-compilation target profiles
    c61 = hardware_grid_stride_ctas(p61, 256, regs_per_thread=64, wave_mult=4)
    c86 = hardware_grid_stride_ctas(p86, 256, regs_per_thread=64, wave_mult=4)
    c90 = hardware_grid_stride_ctas(p90, 256, regs_per_thread=64, wave_mult=4)
    c100 = hardware_grid_stride_ctas(p100, 256, regs_per_thread=64, wave_mult=4)
    c120 = hardware_grid_stride_ctas(p120, 256, regs_per_thread=64, wave_mult=4)
    c942 = hardware_grid_stride_ctas(g942, 256, regs_per_thread=64, wave_mult=4)
    assert c61 == 19 * 4 * 4 and c86 == 82 * 4 * 4 and c90 == 132 * 4 * 4
    assert c100 == 148 * 4 * 4 and c120 == 170 * 4 * 4 and c942 == 304 * 4 * 4
    assert 0 < c61 < c86 < c90 < c100 < c120 < c942
    assert hardware_grid_stride_ctas(p61, 256, regs_per_thread=64, smem_bytes=65536) == 0

    print("  [PASS] Suite V03-4 (occupancy & hardware grid-stride CTAs) OK", flush=True)


# ============================================================================
# Suite 5: Mixed-Precision ABI Dispatch, Canary Buffers & Undersize Rejection
#          (CPU `.so` + CUDA `.cuh` on RTX 3090 & GTX 1070 Ti + ROCm `.cuh`)
# ============================================================================

RMSNORM_BWD_SRC = """
bean rmsnorm_bwd_mixed(X: f32[R, D], dY: f32[R, D], W: f32[D], Rstd: f32[R]) -> (dX: f32[R, D], dW: f32[D]) {
  par r in 0..R {
    let rs = Rstd[r]
    let dot = tile_fold d in 0..D using Sum { dY[r, d] * W[d] * X[r, d] }
    let c = dot * rs * rs / D
    par d in 0..D {
      let x = X[r, d]
      let dy = dY[r, d]
      dX[r, d] := (dy * W[d] - x * c) * rs
      scatter_add dW[d] += dy * x * rs
    }
  }
}
"""


def _build_mixed_multi_abi_archive(prog, target: str) -> ParetoArchive:
    """Build a multi-ABI archive with TWO distinct mixed-precision `bf16` ABIs + an `f32` ABI."""
    dm_bf16_out_bf16 = {"X": "bf16", "dY": "bf16", "W": "bf16", "Rstd": "f32", "dX": "bf16", "dW": "f32"}
    dm_bf16_out_f32 = {"X": "bf16", "dY": "bf16", "W": "bf16", "Rstd": "f32", "dX": "f32", "dW": "f32"}
    dm_f32_all = {"X": "f32", "dY": "f32", "W": "f32", "Rstd": "f32", "dX": "f32", "dW": "f32"}

    v_a = build_pareto_variant(
        prog, variant_id="bf16_dx_bf16", target=target, dtype="bf16",
        dtype_map=dm_bf16_out_bf16,
        rule=WorkloadRule(dtype="bf16", is_default=True, param_dtypes=dm_bf16_out_bf16),
    )
    v_b = build_pareto_variant(
        prog, variant_id="bf16_dx_f32", target=target, dtype="bf16",
        dtype_map=dm_bf16_out_f32,
        rule=WorkloadRule(dtype="bf16", is_default=True, param_dtypes=dm_bf16_out_f32),
    )
    v_c = build_pareto_variant(
        prog, variant_id="f32_default", target=target, dtype="f32",
        rule=WorkloadRule(dtype="f32", is_default=True, param_dtypes=dm_f32_all),
    )
    return ParetoArchive(prog, target, [v_a, v_b, v_c])


def test_5_mixed_precision_dispatch_and_canary_buffers() -> None:
    print("[V03-5] Testing mixed-precision ABI dispatch, canary buffers & undersized rejection...", flush=True)

    prog = parse_bean_source(RMSNORM_BWD_SRC)
    tp = typecheck_program(prog)
    R, D = 11, 29  # Non-power-of-two odd dimensions to catch any tail / OOB indexing!
    rng = random.Random(2026)
    X_f32 = [rng.uniform(-1.5, 1.5) for _ in range(R * D)]
    dY_f32 = [rng.uniform(-1.0, 1.0) for _ in range(R * D)]
    W_f32 = [rng.uniform(0.5, 1.5) for _ in range(D)]
    Rstd_f32 = [rng.uniform(0.5, 1.2) for _ in range(R)]

    X_bf16_u16 = [_f32_to_bf16_u16(v) for v in X_f32]
    dY_bf16_u16 = [_f32_to_bf16_u16(v) for v in dY_f32]
    W_bf16_u16 = [_f32_to_bf16_u16(v) for v in W_f32]

    ref_f32 = interpret_bean(tp, {"X": X_f32, "dY": dY_f32, "W": W_f32, "Rstd": Rstd_f32}, {"R": R, "D": D})
    ref_bf16 = interpret_bean(
        tp,
        {
            "X": [_bf16_u16_to_f32(u) for u in X_bf16_u16],
            "dY": [_bf16_u16_to_f32(u) for u in dY_bf16_u16],
            "W": [_bf16_u16_to_f32(u) for u in W_bf16_u16],
            "Rstd": Rstd_f32,
        },
        {"R": R, "D": D},
    )

    # ------------------------------------------------------------------
    # 5A. Ambiguous / invalid dispatch rule rejections in Python archive
    # ------------------------------------------------------------------
    # (1) Duplicate/overlapping equal-specificity dim ranges -> MUST FAIL!
    v_lo = build_pareto_variant(prog, variant_id="lo", target="cpu", dtype="f32",
                                rule=WorkloadRule(dtype="f32", dim_bounds={"R": (None, 16)}))
    v_hi = build_pareto_variant(prog, variant_id="hi", target="cpu", dtype="f32",
                                rule=WorkloadRule(dtype="f32", dim_bounds={"R": (8, None)}))
    v_df = build_pareto_variant(prog, variant_id="def", target="cpu", dtype="f32",
                                rule=WorkloadRule(dtype="f32", is_default=True))
    ok_ov, msg_ov = ParetoArchive(prog, "cpu", [v_lo, v_hi, v_df]).verify_dispatch_totality()
    assert not ok_ov and "equal specificity" in msg_ov.lower(), f"Expected overlap rejection, got ({ok_ov}, {msg_ov})"

    # (2) Two variants sharing legacy dtype='bf16' with incompatible param_dtypes & NO explicit param_dtypes -> MUST FAIL!
    v_amb1 = build_pareto_variant(
        prog, variant_id="amb1", target="cpu", dtype="bf16",
        dtype_map={"Rstd": "f32", "dX": "bf16", "dW": "f32"},
        rule=WorkloadRule(dtype="bf16", is_default=True),
    )
    v_amb2 = build_pareto_variant(
        prog, variant_id="amb2", target="cpu", dtype="bf16",
        dtype_map={"Rstd": "f32", "dX": "f32", "dW": "f32"},
        rule=WorkloadRule(dtype="bf16", is_default=True),
    )
    ok_amb, msg_amb = ParetoArchive(prog, "cpu", [v_amb1, v_amb2]).verify_dispatch_totality()
    assert not ok_amb and "ambiguous" in msg_amb.lower(), f"Expected legacy ambiguity rejection, got ({ok_amb}, {msg_amb})"

    # (3) Mutated rule.param_dtypes mismatching specialized.dtype_map -> MUST FAIL!
    v_bad_pdt = copy.deepcopy(v_df)
    v_bad_pdt.rule = WorkloadRule(
        dtype="f32", is_default=True,
        param_dtypes={"X": "bf16", "dY": "f32", "W": "f32", "Rstd": "f32", "dX": "f32", "dW": "f32"},
    )
    ok_mp, msg_mp = ParetoArchive(prog, "cpu", [v_bad_pdt]).verify_dispatch_totality()
    assert not ok_mp and "param_dtypes" in msg_mp, f"Expected param_dtypes mismatch rejection, got ({ok_mp}, {msg_mp})"

    # ------------------------------------------------------------------
    # 5B. CPU `.so` multi-ABI bundle + canary buffers + -3/-4/-2/-1 checks
    # ------------------------------------------------------------------
    cpu_arch = _build_mixed_multi_abi_archive(prog, "cpu")
    assert cpu_arch.verify_dispatch_totality()[0]
    # Python legacy select_variant fails closed on ambiguous 'bf16', succeeds on 'f32', and select_variant_abi succeeds on all!
    assert cpu_arch.select_variant({"R": R, "D": D}, dtype="f32").variant_id == "f32_default"
    try:
        cpu_arch.select_variant({"R": R, "D": D}, dtype="bf16")
        raise AssertionError("Legacy Python select_variant must fail closed on ambiguous bf16 ABIs!")
    except BeanCompileError as exc:
        assert "ambiguous" in str(exc).lower()
    assert cpu_arch.select_variant_abi(
        {"R": R, "D": D},
        param_dtypes=["bf16", "bf16", "bf16", "f32", "bf16", "f32"],
    ).variant_id == "bf16_dx_bf16"
    assert cpu_arch.select_variant_abi(
        {"R": R, "D": D},
        param_dtypes=["bf16", "bf16", "bf16", "f32", "f32", "f32"],
    ).variant_id == "bf16_dx_f32"

    with tempfile.TemporaryDirectory(prefix="bean_v03_cpu_") as td:
        art = export_so_bundle(cpu_arch, Path(td) / "cpu_b", emit_pytorch_wrapper=True)
        manifest = json.loads(art.manifest_path.read_text())
        assert manifest["expected_n_params"] == 6
        assert manifest["param_order"] == ["X", "dY", "W", "Rstd", "dX", "dW"]
        assert manifest["select_abi_symbol"] == "bean_select_abi_rmsnorm_bwd_mixed"
        assert manifest["dispatch_abi_symbol"] == "bean_dispatch_abi_rmsnorm_bwd_mixed"
        idx_to_vid = {v["index"]: v["variant_id"] for v in manifest["variants"]}
        for vm in manifest["variants"]:
            assert list(vm["param_dtypes"].keys()) == ["X", "dY", "W", "Rstd", "dX", "dW"]
            assert vm["param_itemsize_bytes"] == {k: DTYPE_ITEMSIZE[dt] for k, dt in vm["param_dtypes"].items()}
            assert vm["abi_signature_key"] == canonical_abi_signature_key(vm["param_dtypes"])

        lib = ct.CDLL(str(art.binary_path))
        sel_legacy = lib.bean_select_rmsnorm_bwd_mixed
        sel_legacy.argtypes = [ct.c_int, ct.c_int, ct.c_int]
        sel_legacy.restype = ct.c_int
        sel_abi = lib.bean_select_abi_rmsnorm_bwd_mixed
        sel_abi.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.c_int, ct.c_int]
        sel_abi.restype = ct.c_int
        disp_legacy = lib.bean_dispatch_rmsnorm_bwd_mixed
        disp_legacy.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
        disp_legacy.restype = ct.c_int
        disp_abi = lib.bean_dispatch_abi_rmsnorm_bwd_mixed
        disp_abi.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_void_p)]
        disp_abi.restype = ct.c_int

        # Legacy selector: bf16 (2) is ambiguous -> MUST return -3; f32 (0) -> valid; invalid (99) -> -1
        assert sel_legacy(2, R, D) == -3, f"Expected -3 on ambiguous legacy bf16, got {sel_legacy(2, R, D)}"
        assert idx_to_vid[sel_legacy(0, R, D)] == "f32_default"
        assert sel_legacy(99, R, D) == -1

        # ABI selector checks
        pdt_a = (ct.c_int * 6)(2, 2, 2, 0, 2, 0)  # bf16, bf16, bf16, f32, bf16, f32
        pdt_b = (ct.c_int * 6)(2, 2, 2, 0, 0, 0)  # bf16, bf16, bf16, f32, f32, f32
        pdt_c = (ct.c_int * 6)(0, 0, 0, 0, 0, 0)  # all f32
        pdt_bad = (ct.c_int * 6)(2, 2, 2, 2, 2, 0)  # Rstd=bf16 (no variant!)
        assert idx_to_vid[sel_abi(pdt_a, 6, R, D)] == "bf16_dx_bf16"
        assert idx_to_vid[sel_abi(pdt_b, 6, R, D)] == "bf16_dx_f32"
        assert idx_to_vid[sel_abi(pdt_c, 6, R, D)] == "f32_default"
        assert sel_abi(pdt_bad, 6, R, D) == -1
        assert sel_abi(pdt_a, 5, R, D) == -2  # wrong n_params

        # Canary-protected CPU execution helper
        CANARY_N = 64
        PRE_BYTE = 0xA5
        POST_BYTE = 0x5A

        def _make_canary_buf(payload_bytes: int, zero_payload: bool = False):
            raw = bytearray([PRE_BYTE] * CANARY_N + ([0] * payload_bytes if zero_payload else [0xCC] * payload_bytes) + [POST_BYTE] * CANARY_N)
            arr = (ct.c_ubyte * len(raw)).from_buffer(raw)
            return raw, arr, ct.addressof(arr) + CANARY_N

        def _check_canaries(raw: bytearray, payload_bytes: int, label: str) -> None:
            assert all(b == PRE_BYTE for b in raw[:CANARY_N]), f"PRE-CANARY CORRUPTED on {label}!"
            assert all(b == POST_BYTE for b in raw[CANARY_N + payload_bytes:]), f"POST-CANARY CORRUPTED on {label}!"

        in_x_bf16 = (ct.c_uint16 * (R * D))(*X_bf16_u16)
        in_dy_bf16 = (ct.c_uint16 * (R * D))(*dY_bf16_u16)
        in_w_bf16 = (ct.c_uint16 * D)(*W_bf16_u16)
        in_x_f32 = (ct.c_float * (R * D))(*X_f32)
        in_dy_f32 = (ct.c_float * (R * D))(*dY_f32)
        in_w_f32 = (ct.c_float * D)(*W_f32)
        in_rs = (ct.c_float * R)(*Rstd_f32)
        c_R, c_D = ct.c_int(R), ct.c_int(D)

        # Run Variant A (dX: bf16 = 2B, dW: f32 = 4B) with canary guards!
        raw_dx_a, arr_dx_a, ptr_dx_a = _make_canary_buf(R * D * 2, zero_payload=False)
        raw_dw_a, arr_dw_a, ptr_dw_a = _make_canary_buf(D * 4, zero_payload=True)
        nbytes_a = (ct.c_size_t * 6)(R * D * 2, R * D * 2, D * 2, R * 4, R * D * 2, D * 4)
        args_a = (ct.c_void_p * 8)(
            ct.addressof(in_x_bf16), ct.addressof(in_dy_bf16), ct.addressof(in_w_bf16),
            ct.addressof(in_rs), ptr_dx_a, ptr_dw_a, ct.addressof(c_R), ct.addressof(c_D),
        )
        # Legacy dispatch on ambiguous bf16 MUST return -3 BEFORE touching buffers!
        assert disp_legacy(2, args_a) == -3
        assert all(b == 0xCC for b in raw_dx_a[CANARY_N:CANARY_N + R * D * 2])

        # Undersized buffer tests (dX short by 1B, dW short by 1B, X short by 1B) -> MUST return -4 & leave output untouched!
        for bad_idx in (0, 4, 5):
            nb_bad = (ct.c_size_t * 6)(*[nbytes_a[k] - (1 if k == bad_idx else 0) for k in range(6)])
            rc_u = disp_abi(pdt_a, 6, nb_bad, args_a)
            assert rc_u == -4, f"Expected rc=-4 on undersized param[{bad_idx}], got {rc_u}"
            assert all(b == 0xCC for b in raw_dx_a[CANARY_N:CANARY_N + R * D * 2]), "Output modified on rc=-4!"
            _check_canaries(raw_dx_a, R * D * 2, f"cpu_undersize_dx_{bad_idx}")
            _check_canaries(raw_dw_a, D * 4, f"cpu_undersize_dw_{bad_idx}")

        # Exact ABI dispatch for Variant A
        assert disp_abi(pdt_a, 6, nbytes_a, args_a) == 0
        _check_canaries(raw_dx_a, R * D * 2, "cpu_varA_dX")
        _check_canaries(raw_dw_a, D * 4, "cpu_varA_dW")
        got_dx_a = [_bf16_u16_to_f32(u) for u in struct.unpack(f"<{R * D}H", bytes(raw_dx_a[CANARY_N:CANARY_N + R * D * 2]))]
        got_dw_a = list(struct.unpack(f"<{D}f", bytes(raw_dw_a[CANARY_N:CANARY_N + D * 4])))
        assert max(abs(a - b) for a, b in zip(got_dx_a, ref_bf16["dX"])) < 2e-2
        assert max(abs(a - b) for a, b in zip(got_dw_a, ref_bf16["dW"])) < 1e-4

        # Run Variant B (dX: f32 = 4B, dW: f32 = 4B) with canary guards!
        raw_dx_b, arr_dx_b, ptr_dx_b = _make_canary_buf(R * D * 4, zero_payload=False)
        raw_dw_b, arr_dw_b, ptr_dw_b = _make_canary_buf(D * 4, zero_payload=True)
        nbytes_b = (ct.c_size_t * 6)(R * D * 2, R * D * 2, D * 2, R * 4, R * D * 4, D * 4)
        args_b = (ct.c_void_p * 8)(
            ct.addressof(in_x_bf16), ct.addressof(in_dy_bf16), ct.addressof(in_w_bf16),
            ct.addressof(in_rs), ptr_dx_b, ptr_dw_b, ct.addressof(c_R), ct.addressof(c_D),
        )
        assert disp_abi(pdt_b, 6, nbytes_b, args_b) == 0
        _check_canaries(raw_dx_b, R * D * 4, "cpu_varB_dX")
        _check_canaries(raw_dw_b, D * 4, "cpu_varB_dW")
        got_dx_b = list(struct.unpack(f"<{R * D}f", bytes(raw_dx_b[CANARY_N:CANARY_N + R * D * 4])))
        got_dw_b = list(struct.unpack(f"<{D}f", bytes(raw_dw_b[CANARY_N:CANARY_N + D * 4])))
        assert max(abs(a - b) for a, b in zip(got_dx_b, ref_bf16["dX"])) < 1e-5
        assert max(abs(a - b) for a, b in zip(got_dw_b, ref_bf16["dW"])) < 1e-4

        # Run Variant C (all f32) with canary guards!
        raw_dx_c, arr_dx_c, ptr_dx_c = _make_canary_buf(R * D * 4, zero_payload=False)
        raw_dw_c, arr_dw_c, ptr_dw_c = _make_canary_buf(D * 4, zero_payload=True)
        nbytes_c = (ct.c_size_t * 6)(R * D * 4, R * D * 4, D * 4, R * 4, R * D * 4, D * 4)
        args_c = (ct.c_void_p * 8)(
            ct.addressof(in_x_f32), ct.addressof(in_dy_f32), ct.addressof(in_w_f32),
            ct.addressof(in_rs), ptr_dx_c, ptr_dw_c, ct.addressof(c_R), ct.addressof(c_D),
        )
        assert disp_abi(pdt_c, 6, nbytes_c, args_c) == 0
        _check_canaries(raw_dx_c, R * D * 4, "cpu_varC_dX")
        _check_canaries(raw_dw_c, D * 4, "cpu_varC_dW")
        got_dx_c = list(struct.unpack(f"<{R * D}f", bytes(raw_dx_c[CANARY_N:CANARY_N + R * D * 4])))
        got_dw_c = list(struct.unpack(f"<{D}f", bytes(raw_dw_c[CANARY_N:CANARY_N + D * 4])))
        assert max(abs(a - b) for a, b in zip(got_dx_c, ref_f32["dX"])) < 1e-5
        assert max(abs(a - b) for a, b in zip(got_dw_c, ref_f32["dW"])) < 1e-4

        # Verify generated PyTorch wrapper uses ABI dispatch & rejects ambiguous bf16 unless output_dtypes given!
        if importlib.util.find_spec("torch") is not None:
            import torch
            sp = importlib.util.spec_from_file_location("rmsnorm_bwd_tb", str(art.pytorch_path))
            mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(mod)
            tX = torch.tensor(X_f32, dtype=torch.bfloat16).reshape(R, D)
            tdY = torch.tensor(dY_f32, dtype=torch.bfloat16).reshape(R, D)
            tW = torch.tensor(W_f32, dtype=torch.bfloat16).reshape(D)
            tRs = torch.tensor(Rstd_f32, dtype=torch.float32).reshape(R)
            try:
                mod.select_variant(tX, tdY, tW, tRs)
                raise AssertionError("PyTorch bundle must reject ambiguous bf16 without output_dtypes!")
            except RuntimeError as exc:
                assert "ambiguous" in str(exc).lower()
            o_dx1, o_dw1 = mod.run_rmsnorm_bwd_mixed(tX, tdY, tW, tRs, output_dtypes={"dX": "bf16", "dW": "f32"})
            o_dx2, o_dw2 = mod.run_rmsnorm_bwd_mixed(tX, tdY, tW, tRs, output_dtypes={"dX": "f32", "dW": "f32"})
            assert o_dx1.dtype == torch.bfloat16 and o_dw1.dtype == torch.float32
            assert o_dx2.dtype == torch.float32 and o_dw2.dtype == torch.float32
            assert (o_dx2.float() - o_dx1.float()).abs().max().item() < 2e-2

    print("  [PASS] CPU `.so` + PyTorch mixed-precision ABI dispatch, canaries & rc=-3/-4 OK", flush=True)

    # ------------------------------------------------------------------
    # 5C. ROCm `.cuh` emission verification
    # ------------------------------------------------------------------
    rocm_arch = _build_mixed_multi_abi_archive(prog, "rocm")
    assert rocm_arch.verify_dispatch_totality()[0]
    with tempfile.TemporaryDirectory(prefix="bean_v03_rocm_") as td:
        rcuh = export_cuh_bundle(
            rocm_arch, Path(td) / "rmsnorm_rocm.cuh",
            manifest_path=Path(td) / "rmsnorm_rocm_manifest.json",
        )
        rtxt = rcuh.read_text()
        for tok in (
            "bean_dtype_itemsize",
            "bean_select_rmsnorm_bwd_mixed",
            "bean_select_abi_rmsnorm_bwd_mixed",
            "bean_dispatch_abi_rmsnorm_bwd_mixed",
            "hipLaunchKernelGGL",
            "return -3;",
            "return -4;",
        ):
            assert tok in rtxt, f"ROCm .cuh missing {tok!r}"
        assert "asm(" not in rtxt
        rm = json.loads((Path(td) / "rmsnorm_rocm_manifest.json").read_text())
        assert rm["expected_n_params"] == 6 and len(rm["variants"]) == 3

    # ------------------------------------------------------------------
    # 5D. CUDA `.cuh` compiled with `nvcc` & physically executed on BOTH
    #     GTX 1070 Ti (`sm_61`) AND RTX 3090 (`sm_86`) with GPU canary guards!
    # ------------------------------------------------------------------
    cuda_arch = _build_mixed_multi_abi_archive(prog, "cuda")
    assert cuda_arch.verify_dispatch_totality()[0]
    devs = detect_all_cuda_devices(ROOT)
    tc = detect_toolchain(probe_python_pkgs=False)
    if devs and tc.nvcc_path is not None:
        with tempfile.TemporaryDirectory(prefix="bean_v03_cuda_") as td:
            tdp = Path(td)
            cuh_path = export_cuh_bundle(
                cuda_arch, tdp / "rmsnorm_cuda.cuh",
                manifest_path=tdp / "rmsnorm_cuda_manifest.json",
            )
            cm = json.loads((tdp / "rmsnorm_cuda_manifest.json").read_text())
            assert cm["expected_n_params"] == 6
            for vm in cm["variants"]:
                assert list(vm["param_dtypes"].keys()) == ["X", "dY", "W", "Rstd", "dX", "dW"]
                assert vm["param_itemsize_bytes"] == {k: DTYPE_ITEMSIZE[dt] for k, dt in vm["param_dtypes"].items()}

            # Write binary input & reference files for exact numerical verification inside CUDA harness
            (tdp / "x_bf16.bin").write_bytes(struct.pack(f"<{R * D}H", *X_bf16_u16))
            (tdp / "dy_bf16.bin").write_bytes(struct.pack(f"<{R * D}H", *dY_bf16_u16))
            (tdp / "w_bf16.bin").write_bytes(struct.pack(f"<{D}H", *W_bf16_u16))
            (tdp / "x_f32.bin").write_bytes(struct.pack(f"<{R * D}f", *X_f32))
            (tdp / "dy_f32.bin").write_bytes(struct.pack(f"<{R * D}f", *dY_f32))
            (tdp / "w_f32.bin").write_bytes(struct.pack(f"<{D}f", *W_f32))
            (tdp / "rstd_f32.bin").write_bytes(struct.pack(f"<{R}f", *Rstd_f32))
            (tdp / "ref_bf16_dx.bin").write_bytes(struct.pack(f"<{R * D}f", *ref_bf16["dX"]))
            (tdp / "ref_bf16_dw.bin").write_bytes(struct.pack(f"<{D}f", *ref_bf16["dW"]))
            (tdp / "ref_f32_dx.bin").write_bytes(struct.pack(f"<{R * D}f", *ref_f32["dX"]))
            (tdp / "ref_f32_dw.bin").write_bytes(struct.pack(f"<{D}f", *ref_f32["dW"]))

            harness_cu = tdp / "canary_harness.cu"
            harness_bin = tdp / "canary_harness"
            harness_cu.write_text(f'''
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include "{cuh_path.name}"

static constexpr size_t CANARY_N = 64;
static constexpr uint8_t PRE_BYTE = 0xA5;
static constexpr uint8_t POST_BYTE = 0x5A;
static constexpr uint8_t FILL_BYTE = 0xCC;

template <typename T>
static std::vector<T> load_bin(const char* path, size_t n) {{
  std::vector<T> v(n);
  std::ifstream f(path, std::ios::binary);
  f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
  return v;
}}

static float bf16_to_f32_host(uint16_t u) {{
  uint32_t bits = static_cast<uint32_t>(u) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}}

struct CanaryDevBuf {{
  uint8_t* raw = nullptr;
  size_t payload = 0;
  void alloc(size_t nbytes, bool zero_payload) {{
    payload = nbytes;
    size_t total = CANARY_N + payload + CANARY_N;
    cudaMalloc(&raw, total);
    std::vector<uint8_t> init(total, FILL_BYTE);
    for (size_t i = 0; i < CANARY_N; ++i) init[i] = PRE_BYTE;
    if (zero_payload) std::memset(init.data() + CANARY_N, 0, payload);
    for (size_t i = 0; i < CANARY_N; ++i) init[CANARY_N + payload + i] = POST_BYTE;
    cudaMemcpy(raw, init.data(), total, cudaMemcpyHostToDevice);
  }}
  void* ptr() const {{ return raw + CANARY_N; }}
  bool verify_canaries_and_copy(std::vector<uint8_t>& out_payload) const {{
    size_t total = CANARY_N + payload + CANARY_N;
    std::vector<uint8_t> host(total);
    if (cudaMemcpy(host.data(), raw, total, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (size_t i = 0; i < CANARY_N; ++i) {{
      if (host[i] != PRE_BYTE) return false;
      if (host[CANARY_N + payload + i] != POST_BYTE) return false;
    }}
    out_payload.assign(host.begin() + CANARY_N, host.begin() + CANARY_N + payload);
    return true;
  }}
  void free_buf() {{ if (raw) cudaFree(raw); raw = nullptr; }}
}};

int main() {{
  const int R = {R};
  const int D = {D};
  const size_t RD = (size_t)R * (size_t)D;

  auto hx_bf16 = load_bin<uint16_t>("{tdp}/x_bf16.bin", RD);
  auto hdy_bf16 = load_bin<uint16_t>("{tdp}/dy_bf16.bin", RD);
  auto hw_bf16 = load_bin<uint16_t>("{tdp}/w_bf16.bin", D);
  auto hx_f32 = load_bin<float>("{tdp}/x_f32.bin", RD);
  auto hdy_f32 = load_bin<float>("{tdp}/dy_f32.bin", RD);
  auto hw_f32 = load_bin<float>("{tdp}/w_f32.bin", D);
  auto hrs = load_bin<float>("{tdp}/rstd_f32.bin", R);
  auto ref_bf16_dx = load_bin<float>("{tdp}/ref_bf16_dx.bin", RD);
  auto ref_bf16_dw = load_bin<float>("{tdp}/ref_bf16_dw.bin", D);
  auto ref_f32_dx = load_bin<float>("{tdp}/ref_f32_dx.bin", RD);
  auto ref_f32_dw = load_bin<float>("{tdp}/ref_f32_dw.bin", D);

  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return 10;

  for (int dev = 0; dev < ndev; ++dev) {{
    if (cudaSetDevice(dev) != cudaSuccess) return 11;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);

    // 1. Legacy selector ambiguity (-3) and ABI selector checks
    if (bean_select_rmsnorm_bwd_mixed(2, R, D) != -3) return 20;
    if (bean_select_rmsnorm_bwd_mixed(0, R, D) < 0) return 21;
    if (bean_select_rmsnorm_bwd_mixed(99, R, D) != -1) return 22;

    const int pdt_a[6] = {{2, 2, 2, 0, 2, 0}};
    const int pdt_b[6] = {{2, 2, 2, 0, 0, 0}};
    const int pdt_c[6] = {{0, 0, 0, 0, 0, 0}};
    const int pdt_bad[6] = {{2, 2, 2, 2, 2, 0}};
    int va = bean_select_abi_rmsnorm_bwd_mixed(pdt_a, 6, R, D);
    int vb = bean_select_abi_rmsnorm_bwd_mixed(pdt_b, 6, R, D);
    int vc = bean_select_abi_rmsnorm_bwd_mixed(pdt_c, 6, R, D);
    if (va < 0 || vb < 0 || vc < 0 || va == vb || va == vc || vb == vc) return 23;
    if (bean_select_abi_rmsnorm_bwd_mixed(pdt_bad, 6, R, D) != -1) return 24;
    if (bean_select_abi_rmsnorm_bwd_mixed(pdt_a, 5, R, D) != -2) return 25;

    uint16_t *dx_bf16 = nullptr, *ddy_bf16 = nullptr, *dw_bf16 = nullptr;
    float *dx_f32 = nullptr, *ddy_f32 = nullptr, *dw_f32 = nullptr, *drs = nullptr;
    cudaMalloc(&dx_bf16, RD * 2); cudaMemcpy(dx_bf16, hx_bf16.data(), RD * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&ddy_bf16, RD * 2); cudaMemcpy(ddy_bf16, hdy_bf16.data(), RD * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&dw_bf16, D * 2); cudaMemcpy(dw_bf16, hw_bf16.data(), D * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&dx_f32, RD * 4); cudaMemcpy(dx_f32, hx_f32.data(), RD * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&ddy_f32, RD * 4); cudaMemcpy(ddy_f32, hdy_f32.data(), RD * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dw_f32, D * 4); cudaMemcpy(dw_f32, hw_f32.data(), D * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&drs, R * 4); cudaMemcpy(drs, hrs.data(), R * 4, cudaMemcpyHostToDevice);

    // 2. Variant A (dX: bf16, dW: f32) with canary guards + legacy -3 + undersized -4!
    CanaryDevBuf out_dx_a, out_dw_a;
    out_dx_a.alloc(RD * 2, false);
    out_dw_a.alloc(D * 4, true);

    if (bean_dispatch_rmsnorm_bwd_mixed(2, dx_bf16, ddy_bf16, dw_bf16, drs, out_dx_a.ptr(), out_dw_a.ptr(), R, D) != -3) return 26;

    void* args_a[6] = {{dx_bf16, ddy_bf16, dw_bf16, drs, out_dx_a.ptr(), out_dw_a.ptr()}};
    size_t nbytes_a[6] = {{RD * 2, RD * 2, (size_t)D * 2, (size_t)R * 4, RD * 2, (size_t)D * 4}};

    // Undersized output buffer -> MUST return -4 BEFORE kernel launch & keep 0xCC payload!
    size_t nbytes_bad[6] = {{RD * 2, RD * 2, (size_t)D * 2, (size_t)R * 4, RD * 2 - 1, (size_t)D * 4}};
    if (bean_dispatch_abi_rmsnorm_bwd_mixed(pdt_a, 6, nbytes_bad, args_a, R, D) != -4) return 27;
    size_t nbytes_bad_in[6] = {{RD * 2 - 1, RD * 2, (size_t)D * 2, (size_t)R * 4, RD * 2, (size_t)D * 4}};
    if (bean_dispatch_abi_rmsnorm_bwd_mixed(pdt_a, 6, nbytes_bad_in, args_a, R, D) != -4) return 28;
    if (cudaDeviceSynchronize() != cudaSuccess) return 29;
    std::vector<uint8_t> untouched;
    if (!out_dx_a.verify_canaries_and_copy(untouched)) return 30;
    for (uint8_t b : untouched) if (b != FILL_BYTE) return 31;

    // Exact ABI launch for Variant A
    if (bean_dispatch_abi_rmsnorm_bwd_mixed(pdt_a, 6, nbytes_a, args_a, R, D) != 0) return 32;
    if (cudaDeviceSynchronize() != cudaSuccess) return 33;
    std::vector<uint8_t> pay_dx_a, pay_dw_a;
    if (!out_dx_a.verify_canaries_and_copy(pay_dx_a)) return 34;
    if (!out_dw_a.verify_canaries_and_copy(pay_dw_a)) return 35;
    for (size_t i = 0; i < RD; ++i) {{
      uint16_t u = 0; std::memcpy(&u, pay_dx_a.data() + 2 * i, 2);
      if (std::fabs(bf16_to_f32_host(u) - ref_bf16_dx[i]) > 2e-2f) return 36;
    }}
    for (size_t i = 0; i < (size_t)D; ++i) {{
      float v = 0.0f; std::memcpy(&v, pay_dw_a.data() + 4 * i, 4);
      if (std::fabs(v - ref_bf16_dw[i]) > 2e-4f) return 37;
    }}

    // 3. Variant B (dX: f32, dW: f32) with canary guards
    CanaryDevBuf out_dx_b, out_dw_b;
    out_dx_b.alloc(RD * 4, false);
    out_dw_b.alloc(D * 4, true);
    void* args_b[6] = {{dx_bf16, ddy_bf16, dw_bf16, drs, out_dx_b.ptr(), out_dw_b.ptr()}};
    size_t nbytes_b[6] = {{RD * 2, RD * 2, (size_t)D * 2, (size_t)R * 4, RD * 4, (size_t)D * 4}};
    if (bean_dispatch_abi_rmsnorm_bwd_mixed(pdt_b, 6, nbytes_b, args_b, R, D) != 0) return 40;
    if (cudaDeviceSynchronize() != cudaSuccess) return 41;
    std::vector<uint8_t> pay_dx_b, pay_dw_b;
    if (!out_dx_b.verify_canaries_and_copy(pay_dx_b)) return 42;
    if (!out_dw_b.verify_canaries_and_copy(pay_dw_b)) return 43;
    for (size_t i = 0; i < RD; ++i) {{
      float v = 0.0f; std::memcpy(&v, pay_dx_b.data() + 4 * i, 4);
      if (std::fabs(v - ref_bf16_dx[i]) > 1e-4f) return 44;
    }}
    for (size_t i = 0; i < (size_t)D; ++i) {{
      float v = 0.0f; std::memcpy(&v, pay_dw_b.data() + 4 * i, 4);
      if (std::fabs(v - ref_bf16_dw[i]) > 2e-4f) return 45;
    }}

    // 4. Variant C (all f32) with canary guards
    CanaryDevBuf out_dx_c, out_dw_c;
    out_dx_c.alloc(RD * 4, false);
    out_dw_c.alloc(D * 4, true);
    void* args_c[6] = {{dx_f32, ddy_f32, dw_f32, drs, out_dx_c.ptr(), out_dw_c.ptr()}};
    size_t nbytes_c[6] = {{RD * 4, RD * 4, (size_t)D * 4, (size_t)R * 4, RD * 4, (size_t)D * 4}};
    if (bean_dispatch_abi_rmsnorm_bwd_mixed(pdt_c, 6, nbytes_c, args_c, R, D) != 0) return 50;
    if (cudaDeviceSynchronize() != cudaSuccess) return 51;
    std::vector<uint8_t> pay_dx_c, pay_dw_c;
    if (!out_dx_c.verify_canaries_and_copy(pay_dx_c)) return 52;
    if (!out_dw_c.verify_canaries_and_copy(pay_dw_c)) return 53;
    for (size_t i = 0; i < RD; ++i) {{
      float v = 0.0f; std::memcpy(&v, pay_dx_c.data() + 4 * i, 4);
      if (std::fabs(v - ref_f32_dx[i]) > 1e-4f) return 54;
    }}
    for (size_t i = 0; i < (size_t)D; ++i) {{
      float v = 0.0f; std::memcpy(&v, pay_dw_c.data() + 4 * i, 4);
      if (std::fabs(v - ref_f32_dw[i]) > 2e-4f) return 55;
    }}

    out_dx_a.free_buf(); out_dw_a.free_buf();
    out_dx_b.free_buf(); out_dw_b.free_buf();
    out_dx_c.free_buf(); out_dw_c.free_buf();
    cudaFree(dx_bf16); cudaFree(ddy_bf16); cudaFree(dw_bf16);
    cudaFree(dx_f32); cudaFree(ddy_f32); cudaFree(dw_f32); cudaFree(drs);

    std::printf("GPU_CANARY_OK dev=%d name=%s cc=%d.%d\\n", dev, prop.name, prop.major, prop.minor);
  }}
  return 0;
}}
''')
            # Compile fatbin targeting EVERY detected GPU architecture on host (sm_61 + sm_86)!
            gencodes: List[str] = []
            for d in devs:
                if tc.supports_cuda_arch(d.arch):
                    cc = d.compute_cap
                    gencodes.extend(["-gencode", f"arch=compute_{cc},code=sm_{cc}"])
            cmd = ["nvcc", "-O2", "-std=c++17"] + gencodes + [f"-I{tdp}", str(harness_cu), "-o", str(harness_bin)]
            comp = subprocess.run(cmd, capture_output=True, text=True)
            assert comp.returncode == 0, f"nvcc compile failed:\n{comp.stderr}"
            runp = subprocess.run([str(harness_bin)], capture_output=True, text=True)
            assert runp.returncode == 0, f"CUDA canary harness failed rc={runp.returncode}\nstdout={runp.stdout}\nstderr={runp.stderr}"
            ok_lines = [ln for ln in runp.stdout.splitlines() if ln.startswith("GPU_CANARY_OK")]
            assert len(ok_lines) == len(devs), f"Expected {len(devs)} GPU_CANARY_OK lines, got {ok_lines}"
            for ln in ok_lines:
                print(f"  [GPU] {ln}", flush=True)

    # ------------------------------------------------------------------
    # 5E. Mode-dispatched mixed-precision ABI with `i32` scalar & 2-byte `f16` / 4-byte `f32`
    # ------------------------------------------------------------------
    mode_prog = parse_bean_source("""
bean mode_scale(X: f32[N], mode: i32) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := mask(mode == 1, X[i] * 2.0, X[i] + 1.0)
  }
}
""")
    dm_f16_f32 = {"X": "f16", "mode": "i32", "Y": "f32"}
    v_m1 = build_pareto_variant(
        mode_prog, variant_id="f16_m1", target="cpu", dtype="f16",
        dtype_map=dm_f16_f32, mode_consts={"mode": 1},
        rule=WorkloadRule(dtype="f16", mode_eq={"mode": 1}, param_dtypes=dm_f16_f32),
    )
    v_mdef = build_pareto_variant(
        mode_prog, variant_id="f16_def", target="cpu", dtype="f16",
        dtype_map=dm_f16_f32,
        rule=WorkloadRule(dtype="f16", is_default=True, param_dtypes=dm_f16_f32),
    )
    mode_arch = ParetoArchive(mode_prog, "cpu", [v_m1, v_mdef])
    assert mode_arch.verify_dispatch_totality()[0]
    with tempfile.TemporaryDirectory(prefix="bean_v03_f16_mode_") as td:
        art_m = export_so_bundle(mode_arch, Path(td) / "m_b", emit_pytorch_wrapper=False)
        mlib = ct.CDLL(str(art_m.binary_path))
        msel = mlib.bean_select_abi_mode_scale
        msel.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.c_int, ct.c_int]
        msel.restype = ct.c_int
        mdisp = mlib.bean_dispatch_abi_mode_scale
        mdisp.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_void_p)]
        mdisp.restype = ct.c_int

        pdt_f16 = (ct.c_int * 3)(DTYPE_CODE["f16"], DTYPE_CODE["i32"], DTYPE_CODE["f32"])
        N_m = 5
        # IEEE 754 binary16: 0x3C00 == 1.0f, 0x4000 == 2.0f
        in_x = (ct.c_uint16 * N_m)(0x3C00, 0x4000, 0x3C00, 0x4000, 0x3C00)
        out_y = (ct.c_float * N_m)(*([0.0] * N_m))
        c_mode1, c_mode0, c_Nm = ct.c_int(1), ct.c_int(0), ct.c_int(N_m)
        nb_ok = (ct.c_size_t * 3)(N_m * 2, 4, N_m * 4)
        nb_short = (ct.c_size_t * 3)(N_m * 2, 4, N_m * 4 - 1)
        args_m1 = (ct.c_void_p * 4)(ct.addressof(in_x), ct.addressof(c_mode1), ct.addressof(out_y), ct.addressof(c_Nm))
        args_m0 = (ct.c_void_p * 4)(ct.addressof(in_x), ct.addressof(c_mode0), ct.addressof(out_y), ct.addressof(c_Nm))

        assert msel(pdt_f16, 3, 1, N_m) != msel(pdt_f16, 3, 0, N_m)
        assert mdisp(pdt_f16, 3, nb_short, args_m1) == -4
        assert mdisp(pdt_f16, 3, nb_ok, args_m1) == 0
        assert [round(out_y[i], 4) for i in range(N_m)] == [2.0, 4.0, 2.0, 4.0, 2.0]
        assert mdisp(pdt_f16, 3, nb_ok, args_m0) == 0
        assert [round(out_y[i], 4) for i in range(N_m)] == [2.0, 3.0, 2.0, 3.0, 2.0]

    print("  [PASS] Suite V03-5 (mixed-precision ABI dispatch & canary buffers on CPU + GPU) OK", flush=True)


# ============================================================================
# Suite 6: Exhaustive Stale-Certificate Rejection (Code, KIR, Schedule, Rule,
#          dtype_map, Contracts) for Both `.so` and `.cuh`
# ============================================================================

def test_6_stale_certificate_rejection() -> None:
    print("[V03-6] Testing exhaustive stale-certificate rejection across all mutation vectors...", flush=True)

    prog = parse_bean_source(
        "bean scale_mix(X: f32[N], scale: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * scale[i] } }"
    )
    configs = [
        ("cpu", "f32", {"X": "f32", "scale": "f32", "Y": "f32"}),
        ("cuda", "bf16", {"X": "bf16", "scale": "f32", "Y": "f32"}),
    ]
    for target, dt, dm in configs:
        v = build_pareto_variant(
            prog, variant_id="mix_def", target=target, dtype=dt, dtype_map=dm,
            rule=WorkloadRule(dtype=dt, is_default=True, param_dtypes=dm),
        )
        arch = ParetoArchive(prog, target, [v])
        rep = arch.verify_all_strict()
        assert rep["all_strict_verified"], f"Baseline strict_v1 failed on {target}: {rep}"
        assert arch.check_strict_certificates_fresh()[0]

        with tempfile.TemporaryDirectory(prefix=f"bean_stale_{target}_") as td:
            tdp = Path(td)
            # Clean strict export MUST succeed
            if target == "cpu":
                export_so_bundle(arch, tdp / "clean", require_strict=True)
            else:
                export_cuh_bundle(arch, tdp / "clean.cuh", require_strict=True)

            # Every single mutation vector MUST invalidate check_strict_certificates_fresh() AND fail require_strict=True!
            def _assert_rejected(mutated_arch: ParetoArchive, label: str) -> None:
                ok_f, err_f = mutated_arch.check_strict_certificates_fresh()
                assert not ok_f, f"[{target}] Mutation {label!r} MUST fail check_strict_certificates_fresh()!"
                try:
                    if target == "cpu":
                        export_so_bundle(mutated_arch, tdp / f"bad_{label}", require_strict=True)
                    else:
                        export_cuh_bundle(mutated_arch, tdp / f"bad_{label}.cuh", require_strict=True)
                    raise AssertionError(f"[{target}] Mutation {label!r} MUST fail export(..., require_strict=True)!")
                except BeanCompileError:
                    pass

            # 1. Emitted code mutation
            a1 = copy.deepcopy(arch)
            a1.variants[0].emitted_code += "\n// tampered\n"
            _assert_rejected(a1, "code")

            # 2. KIR / launch geometry mutation
            a2 = copy.deepcopy(arch)
            a2.variants[0].kernel_module.launch.dynamic_smem_bytes += 16
            _assert_rejected(a2, "kir")

            # 3. Schedule mutation
            a3 = copy.deepcopy(arch)
            a3.variants[0].schedule_q = list(a3.variants[0].schedule_q) + [99]
            _assert_rejected(a3, "schedule")

            # 4. Rule mutation
            a4 = copy.deepcopy(arch)
            a4.variants[0].rule = WorkloadRule(dtype=dt, dim_bounds={"N": (1, None)}, param_dtypes=dict(dm))
            _assert_rejected(a4, "rule")

            # 5. dtype_map / param_dtypes mutation
            a5 = copy.deepcopy(arch)
            a5.variants[0].dtype_map["Y"] = "bf16" if dm["Y"] != "bf16" else "f16"
            _assert_rejected(a5, "dtype_map")

            # 6. FP / HW contract mutation
            a6 = copy.deepcopy(arch)
            a6.variants[0].strict_hw_contract = "HWContract.cudaA100"
            _assert_rejected(a6, "hw_contract")

            a7 = copy.deepcopy(arch)
            a7.variants[0].strict_fp_contract = "FPContract.tampered"
            _assert_rejected(a7, "fp_contract")

    print("  [PASS] Suite V03-6 (stale-certificate rejection across all 7 mutation vectors) OK", flush=True)


def main() -> int:
    test_1_hardware_profiles_and_capabilities()
    test_2_toolchain_detection()
    test_3_conservative_hw_contracts()
    test_4_occupancy_and_grid_stride_ctas()
    test_5_mixed_precision_dispatch_and_canary_buffers()
    test_6_stale_certificate_rejection()
    print("\nALL 6 v0.3.1 HARDWARE & BUNDLE TEST SUITES PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
