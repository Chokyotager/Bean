"""Certified Near-Optimality Solver & Lean 4 Proof Certificate Generator (Bean v0.3 §4).

Exact pure-integer Python mirror of `Bean.Verified.CertifiedOpt` (`lean/Bean/Verified/CertifiedOpt.lean`)
coupled with a proof-producing best-first branch-and-bound + dominance pruning solver.

Key properties:
  1. Pure-integer (`int >= 0`) analytical cost model and legality checker bit-exact with Lean 4.
  2. Supports three concrete GPU workload families:
       - `reduction` (1D/2D reductions: vecWidth, blockSize, unroll, itemsPerThread)
       - `gemm`      (GEMM: BM, BN, BK, stages, warps, splitK)
       - `attention` (restricted Pattern-4 FlashAttention: BR, BC, BK, warps, qResident, kvBufMode)
  3. Default approximation factor 1.01x (`100 * U <= 101 * L` with `L > 0`).
  4. Emits explicit `CertTree` certificates independently verified by Lean 4's kernel via `by decide`
     and `Bean.Verified.CertifiedOpt.verifyCert_sound` (zero `sorry`, zero `native_decide`).
  5. Honest termination on timeout / node-budget exhaustion (`status="timeout_gap_reported"`)
     reporting exact achieved `U`, `L`, and gap `U / L` without claiming certification.
  6. Strictly separates `model_relative_bound`, `heuristic_estimate`, and `physical_measurement`
     in result metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import heapq
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# =============================================================================
# 1. Exact Integer Arithmetic Helpers (Mirroring Lean 4 Nat)
# =============================================================================

def ceil_div(a: int, b: int) -> int:
    """Exact integer ceiling division `ceil(a / b)` (returns 0 if `b == 0`)."""
    if b == 0:
        return 0
    return (a + b - 1) // b


def nat_sub(a: int, b: int) -> int:
    """Lean 4 `Nat` truncated subtraction `max(0, a - b)`."""
    return a - b if a >= b else 0


def cap_div(limit: int, usage: int, max_cap: int) -> int:
    """Capped occupancy division mirroring Lean `capDiv`."""
    if usage == 0:
        return max_cap
    return min(max_cap, limit // usage)


ALLOWED_POW2: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
LEGAL_ATTN_BR: Tuple[int, ...] = (16, 32, 64, 128)
LEGAL_ATTN_BC: Tuple[int, ...] = (16, 32, 64)
VALID_MMA_BACKENDS: Tuple[str, ...] = ("fma", "mmaSync", "wgmmaTma", "tcgen05", "mfma")
MAX_CERT_NODES: int = 2048


def is_allowed_pow2(x: int) -> bool:
    return x in ALLOWED_POW2


def is_legal_attn_br(x: int) -> bool:
    return x in LEGAL_ATTN_BR


def is_legal_attn_bc(x: int) -> bool:
    return x in LEGAL_ATTN_BC


# =============================================================================
# 2. Data Structures (Mirroring Lean 4 CertifiedOpt)
# =============================================================================

WORKLOAD_REDUCTION = "reduction"
WORKLOAD_GEMM = "gemm"
WORKLOAD_ATTENTION = "attention"
VALID_WORKLOAD_KINDS = (WORKLOAD_REDUCTION, WORKLOAD_GEMM, WORKLOAD_ATTENTION)


@dataclass(frozen=True)
class HWContract:
    sm_count: int
    max_smem_per_block: int
    max_smem_per_sm: int
    max_threads_per_cta: int
    max_warps_per_cta: int
    max_warps_per_sm: int
    warp_size: int
    max_regs_per_block: int
    max_regs_per_thread: int
    mem_bw_bytes_per_us: int
    peak_ops_per_us: int
    scalar_ops_per_us: int
    launch_overhead_ns: int
    sync_cost_ns: int
    supports_tc_mma: bool
    supports_cp_async: bool
    max_blocks_per_sm: int = 16
    mma_backend: str = "mmaSync"
    mma_backend_boost_pct: int = 100
    pipe_latency_ns: int = 380

    def __post_init__(self) -> None:
        if self.mma_backend not in VALID_MMA_BACKENDS:
            raise ValueError(
                f"Unsupported mma_backend: {self.mma_backend!r}; expected one of {VALID_MMA_BACKENDS}"
            )

    def to_lean(self) -> str:
        tc = "true" if self.supports_tc_mma else "false"
        ca = "true" if self.supports_cp_async else "false"
        return (
            "{ "
            f"smCount := {self.sm_count}, "
            f"maxSmemPerBlock := {self.max_smem_per_block}, "
            f"maxSmemPerSm := {self.max_smem_per_sm}, "
            f"maxThreadsPerCta := {self.max_threads_per_cta}, "
            f"maxWarpsPerCta := {self.max_warps_per_cta}, "
            f"maxWarpsPerSm := {self.max_warps_per_sm}, "
            f"warpSize := {self.warp_size}, "
            f"maxRegsPerBlock := {self.max_regs_per_block}, "
            f"maxRegsPerThread := {self.max_regs_per_thread}, "
            f"memBwBytesPerUs := {self.mem_bw_bytes_per_us}, "
            f"peakOpsPerUs := {self.peak_ops_per_us}, "
            f"scalarOpsPerUs := {self.scalar_ops_per_us}, "
            f"launchOverheadNs := {self.launch_overhead_ns}, "
            f"syncCostNs := {self.sync_cost_ns}, "
            f"supportsTcMma := {tc}, "
            f"supportsCpAsync := {ca}, "
            f"maxBlocksPerSm := {self.max_blocks_per_sm}, "
            f"mmaBackend := .{self.mma_backend}, "
            f"mmaBackendBoostPct := {self.mma_backend_boost_pct}, "
            f"pipeLatencyNs := {self.pipe_latency_ns}"
            " }"
        )


@dataclass(frozen=True)
class Workload:
    kind: str
    dim0: int
    dim1: int
    dim2: int
    dim3: int
    elem_bytes: int
    require_tc: bool = False
    require_async: bool = False
    swizzle_log2: int = 0
    cta_group_m: int = 1
    subwarp_threads: int = 0
    dual_contract_fuse: int = 0
    fp8_elems_per_16b: int = 8
    interval_skip_num: int = 1
    interval_skip_den: int = 1

    def __post_init__(self) -> None:
        if self.kind not in VALID_WORKLOAD_KINDS:
            raise ValueError(f"Unsupported workload kind: {self.kind!r}")

    def to_lean(self) -> str:
        tc = "true" if self.require_tc else "false"
        ra = "true" if self.require_async else "false"
        return (
            "{ "
            f"kind := .{self.kind}, "
            f"dim0 := {self.dim0}, "
            f"dim1 := {self.dim1}, "
            f"dim2 := {self.dim2}, "
            f"dim3 := {self.dim3}, "
            f"elemBytes := {self.elem_bytes}, "
            f"requireTc := {tc}, "
            f"requireAsync := {ra}, "
            f"swizzleLog2 := {self.swizzle_log2}, "
            f"ctaGroupM := {self.cta_group_m}, "
            f"subwarpThreads := {self.subwarp_threads}, "
            f"dualContractFuse := {self.dual_contract_fuse}, "
            f"fp8ElemsPer16B := {self.fp8_elems_per_16b}, "
            f"intervalSkipNum := {self.interval_skip_num}, "
            f"intervalSkipDen := {self.interval_skip_den}"
            " }"
        )


CostParams = Workload
SchedulePoint = None  # Bound to SchedPoint below


@dataclass(frozen=True)
class SchedPoint:
    p0: int
    p1: int
    p2: int
    p3: int
    p4: int
    p5: int

    def coords(self) -> Tuple[int, int, int, int, int, int]:
        return (self.p0, self.p1, self.p2, self.p3, self.p4, self.p5)

    def to_named_dict(self, kind: str) -> Dict[str, int]:
        if kind == WORKLOAD_REDUCTION:
            return {
                "vec_width": self.p0,
                "block_size": self.p1,
                "unroll": self.p2,
                "items_per_thread": self.p3,
            }
        if kind == WORKLOAD_GEMM:
            return {
                "BM": self.p0,
                "BN": self.p1,
                "BK": self.p2,
                "stages": self.p3,
                "warps": self.p4,
                "split_k": self.p5,
            }
        if kind == WORKLOAD_ATTENTION:
            return {
                "BR": self.p0,
                "BC": self.p1,
                "BK": self.p2,
                "warps": self.p3,
                "q_resident": self.p4,
                "kv_buf_mode": self.p5,
            }
        raise ValueError(f"Unknown workload kind: {kind!r}")

    def to_lean(self) -> str:
        return f"⟨{self.p0}, {self.p1}, {self.p2}, {self.p3}, {self.p4}, {self.p5}⟩"


@dataclass(frozen=True)
class AxisRange:
    lo: int
    hi: int

    def to_lean(self) -> str:
        return f"⟨{self.lo}, {self.hi}⟩"


@dataclass(frozen=True)
class SchedBox:
    r0: AxisRange
    r1: AxisRange
    r2: AxisRange
    r3: AxisRange
    r4: AxisRange
    r5: AxisRange

    def axes(self) -> Tuple[AxisRange, AxisRange, AxisRange, AxisRange, AxisRange, AxisRange]:
        return (self.r0, self.r1, self.r2, self.r3, self.r4, self.r5)

    def get_axis(self, axis: int) -> AxisRange:
        return self.axes()[axis]

    def set_axis(self, axis: int, r: AxisRange) -> SchedBox:
        if axis == 0:
            return replace(self, r0=r)
        if axis == 1:
            return replace(self, r1=r)
        if axis == 2:
            return replace(self, r2=r)
        if axis == 3:
            return replace(self, r3=r)
        if axis == 4:
            return replace(self, r4=r)
        if axis == 5:
            return replace(self, r5=r)
        raise ValueError(f"Invalid axis {axis}")

    def lo_point(self) -> SchedPoint:
        return SchedPoint(self.r0.lo, self.r1.lo, self.r2.lo, self.r3.lo, self.r4.lo, self.r5.lo)

    def is_singleton(self) -> bool:
        return all(r.lo == r.hi for r in self.axes())

    def is_empty(self) -> bool:
        return any(r.hi < r.lo for r in self.axes())

    def volume(self) -> int:
        if self.is_empty():
            return 0
        v = 1
        for r in self.axes():
            v *= (r.hi - r.lo + 1)
        return v

    def to_lean(self) -> str:
        return (
            f"⟨{self.r0.to_lean()}, {self.r1.to_lean()}, {self.r2.to_lean()}, "
            f"{self.r3.to_lean()}, {self.r4.to_lean()}, {self.r5.to_lean()}⟩"
        )


# Preset Hardware Contracts & Workload / Domain Builders

SchedulePoint = SchedPoint
SearchSpace = SchedBox


def hw_a100() -> HWContract:
    """NVIDIA A100 SXM4 (Ampere sm_80, 108 SMs, mma.sync) exact integer hardware contract."""
    return HWContract(
        sm_count=108,
        max_smem_per_block=163840,
        max_smem_per_sm=167936,
        max_threads_per_cta=1024,
        max_warps_per_cta=32,
        max_warps_per_sm=64,
        warp_size=32,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        mem_bw_bytes_per_us=2039000,
        peak_ops_per_us=312000000,
        scalar_ops_per_us=19500000,
        launch_overhead_ns=2000,
        sync_cost_ns=120,
        supports_tc_mma=True,
        supports_cp_async=True,
        max_blocks_per_sm=32,
        mma_backend="mmaSync",
        mma_backend_boost_pct=100,
        pipe_latency_ns=380,
    )


def resolve_hw_contract(hw_name: str) -> HWContract:
    """Resolve an architecture or GPU profile name to an exact integer `HWContract`."""
    hw_map = {
        "a100": hw_a100,
        "sm_80": hw_a100,
        "rtx3090": hw_rtx3090,
        "sm_86": hw_rtx3090,
        "rtx4080super": hw_rtx4080_super,
        "sm_89": hw_rtx4080_super,
        "rtx5070": hw_rtx5070,
        "sm_120": hw_rtx5070,
        "h100": hw_h100,
        "sm_90": hw_h100,
        "sm_90a": hw_h100,
        "b200": hw_b200,
        "sm_100": hw_b200,
        "sm_100a": hw_b200,
        "mi300x": hw_mi300x,
        "gfx942": hw_mi300x,
        "gtx1070ti": hw_gtx1070ti,
        "sm_61": hw_gtx1070ti,
    }
    hw_key = (hw_name or "").strip().lower()
    if hw_key not in hw_map:
        raise ValueError(
            f"Unknown hw_name {hw_name!r}; expected one of {sorted(hw_map)}"
        )
    return hw_map[hw_key]()

def hw_rtx3090() -> HWContract:
    """NVIDIA RTX 3090 (Ampere sm_86, 82 SMs, mma.sync) exact integer hardware contract."""
    return HWContract(
        sm_count=82,
        max_smem_per_block=101376,
        max_smem_per_sm=102400,
        max_threads_per_cta=1024,
        max_warps_per_cta=32,
        max_warps_per_sm=48,
        warp_size=32,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        mem_bw_bytes_per_us=936000,
        peak_ops_per_us=142000000,
        scalar_ops_per_us=35580000,
        launch_overhead_ns=2000,
        sync_cost_ns=120,
        supports_tc_mma=True,
        supports_cp_async=True,
        max_blocks_per_sm=16,
        mma_backend="mmaSync",
        mma_backend_boost_pct=100,
        pipe_latency_ns=380,
    )


def hw_rtx4080_super() -> HWContract:
    """NVIDIA RTX 4080 SUPER (Ada sm_89, 80 SMs, mma.sync) exact integer hardware contract."""
    return HWContract(
        sm_count=80,
        max_smem_per_block=101376,
        max_smem_per_sm=102400,
        max_threads_per_cta=1024,
        max_warps_per_cta=32,
        max_warps_per_sm=48,
        warp_size=32,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        mem_bw_bytes_per_us=736000,
        peak_ops_per_us=209000000,
        scalar_ops_per_us=52200000,
        launch_overhead_ns=1800,
        sync_cost_ns=110,
        supports_tc_mma=True,
        supports_cp_async=True,
        max_blocks_per_sm=24,
        mma_backend="mmaSync",
        mma_backend_boost_pct=100,
        pipe_latency_ns=380,
    )


def hw_rtx5070() -> HWContract:
    """NVIDIA RTX 5070 (Consumer Blackwell sm_120, 48 SMs, mma.sync) exact integer hardware contract."""
    return HWContract(
        sm_count=48,
        max_smem_per_block=101376,
        max_smem_per_sm=102400,
        max_threads_per_cta=1024,
        max_warps_per_cta=32,
        max_warps_per_sm=48,
        warp_size=32,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        mem_bw_bytes_per_us=672000,
        peak_ops_per_us=123000000,
        scalar_ops_per_us=30800000,
        launch_overhead_ns=1800,
        sync_cost_ns=110,
        supports_tc_mma=True,
        supports_cp_async=True,
        max_blocks_per_sm=24,
        mma_backend="mmaSync",
        mma_backend_boost_pct=100,
        pipe_latency_ns=380,
    )


def hw_h100() -> HWContract:
    """NVIDIA H100 SXM5 (Hopper sm_90a, 132 SMs, wgmma+TMA) exact integer hardware contract."""
    return HWContract(
        sm_count=132,
        max_smem_per_block=232448,
        max_smem_per_sm=233472,
        max_threads_per_cta=1024,
        max_warps_per_cta=32,
        max_warps_per_sm=64,
        warp_size=32,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        mem_bw_bytes_per_us=3350000,
        peak_ops_per_us=989000000,
        scalar_ops_per_us=67000000,
        launch_overhead_ns=1800,
        sync_cost_ns=100,
        supports_tc_mma=True,
        supports_cp_async=True,
        max_blocks_per_sm=32,
        mma_backend="wgmmaTma",
        mma_backend_boost_pct=165,
        pipe_latency_ns=350,
    )


def hw_b200() -> HWContract:
    """NVIDIA B200 (Datacenter Blackwell sm_100a, 148 SMs, tcgen05) exact integer hardware contract."""
    return HWContract(
        sm_count=148,
        max_smem_per_block=232448,
        max_smem_per_sm=233472,
        max_threads_per_cta=1024,
        max_warps_per_cta=32,
        max_warps_per_sm=64,
        warp_size=32,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        mem_bw_bytes_per_us=8000000,
        peak_ops_per_us=2250000000,
        scalar_ops_per_us=90000000,
        launch_overhead_ns=1600,
        sync_cost_ns=90,
        supports_tc_mma=True,
        supports_cp_async=True,
        max_blocks_per_sm=32,
        mma_backend="tcgen05",
        mma_backend_boost_pct=200,
        pipe_latency_ns=320,
    )


def hw_mi300x() -> HWContract:
    """AMD Instinct MI300X (CDNA3 gfx942, 304 CUs, wave64, MFMA) exact integer hardware contract."""
    return HWContract(
        sm_count=304,
        max_smem_per_block=65536,
        max_smem_per_sm=65536,
        max_threads_per_cta=1024,
        max_warps_per_cta=16,
        max_warps_per_sm=32,
        warp_size=64,
        max_regs_per_block=65536,
        max_regs_per_thread=256,
        mem_bw_bytes_per_us=5300000,
        peak_ops_per_us=1307000000,
        scalar_ops_per_us=163000000,
        launch_overhead_ns=2200,
        sync_cost_ns=130,
        supports_tc_mma=True,
        supports_cp_async=False,
        max_blocks_per_sm=32,
        mma_backend="mfma",
        mma_backend_boost_pct=115,
        pipe_latency_ns=400,
    )


def hw_gtx1070ti() -> HWContract:
    """NVIDIA GTX 1070 Ti (Pascal sm_61, no TC MMA, no cp.async)."""
    return HWContract(
        sm_count=19,
        max_smem_per_block=49152,
        max_smem_per_sm=98304,
        max_threads_per_cta=1024,
        max_warps_per_cta=32,
        max_warps_per_sm=64,
        warp_size=32,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        mem_bw_bytes_per_us=256000,
        peak_ops_per_us=8186000,
        scalar_ops_per_us=8186000,
        launch_overhead_ns=2500,
        sync_cost_ns=150,
        supports_tc_mma=False,
        supports_cp_async=False,
        max_blocks_per_sm=32,
        mma_backend="fma",
        mma_backend_boost_pct=100,
        pipe_latency_ns=420,
    )


def _select_mma_backend(
    backend: str,
    arch: str,
    compute_cap: int,
    supports_tc_mma: bool,
    supports_mfma: bool,
    supports_tma: bool = False,
) -> Tuple[str, int, int]:
    """Return `(mma_backend, mma_backend_boost_pct, pipe_latency_ns)` for a hardware target."""
    b = (backend or "").strip().lower()
    a = (arch or "").strip().lower()
    if b in ("rocm", "hip") and (supports_mfma or a.startswith("gfx9")):
        return ("mfma", 115, 400)
    if b == "cuda":
        if compute_cap >= 120:
            # Consumer Blackwell (sm_120, e.g. RTX 5070/5090): uses mma.sync, not datacenter tcgen05
            return ("mmaSync", 100, 380)
        if compute_cap >= 100:
            # Datacenter Blackwell (sm_100 / sm_100a, e.g. B200): tcgen05.mma
            return ("tcgen05", 200, 320)
        if compute_cap >= 90 or supports_tma:
            # Hopper (sm_90 / sm_90a, e.g. H100): wgmma + TMA
            return ("wgmmaTma", 165, 350)
        if supports_tc_mma or compute_cap >= 80:
            return ("mmaSync", 100, 380)
        return ("fma", 100, 420)
    return ("fma", 100, 420)


def hw_from_spec(spec: Any) -> HWContract:
    """Build an exact integer `HWContract` from a `bean_sched_ir.HardwareSpec`."""
    ws = max(1, int(getattr(spec, "wave_size", 32)))
    max_thr_cta = max(ws, int(getattr(spec, "max_threads_per_cta", 1024)))
    max_thr_sm = max(max_thr_cta, int(getattr(spec, "max_threads_per_sm", 1536)))
    cc = int(getattr(spec, "compute_cap", 0))
    backend = str(getattr(spec, "backend", "cuda"))
    arch = str(getattr(spec, "arch", ""))
    supports_tc = bool(getattr(spec, "supports_tc_mma", False))
    supports_async = bool(getattr(spec, "supports_cp_async", False))
    supports_mfma = bool(getattr(spec, "supports_mfma", False))
    supports_tma = bool(getattr(spec, "supports_tma", False))
    mma_backend, boost_pct, pipe_lat = _select_mma_backend(
        backend, arch, cc, supports_tc, supports_mfma, supports_tma
    )

    hbm_gbps = float(getattr(spec, "hbm_bandwidth_gbps", 256.0))
    fp32_tflops = float(getattr(spec, "fp32_tflops", 8.0))
    fp16_tflops = float(getattr(spec, "fp16_tflops", fp32_tflops))
    bf16_tflops = float(getattr(spec, "bf16_tflops", 0.0))
    peak_tflops = max(fp16_tflops, bf16_tflops, fp32_tflops, 0.1)
    launch_us = float(getattr(spec, "launch_overhead_us", 2.0))
    sync_ns = 90 if cc >= 100 and cc < 120 else (100 if cc >= 90 and cc < 100 else (110 if cc >= 89 else (120 if cc >= 80 else 150)))
    if backend in ("rocm", "hip"):
        sync_ns = 130

    return HWContract(
        sm_count=max(1, int(getattr(spec, "sm_count", 1))),
        max_smem_per_block=max(1024, int(getattr(spec, "max_smem_per_block_optin", 49152))),
        max_smem_per_sm=max(1024, int(getattr(spec, "max_smem_per_sm", 65536))),
        max_threads_per_cta=max_thr_cta,
        max_warps_per_cta=max(1, max_thr_cta // ws),
        max_warps_per_sm=max(1, max_thr_sm // ws),
        warp_size=ws,
        max_regs_per_block=max(1024, int(getattr(spec, "max_regs_per_block", 65536))),
        max_regs_per_thread=max(32, int(getattr(spec, "max_regs_per_thread", 255))),
        mem_bw_bytes_per_us=max(1000, int(round(hbm_gbps * 1000.0))),
        peak_ops_per_us=max(1000, int(round(peak_tflops * 1_000_000.0))),
        scalar_ops_per_us=max(1000, int(round(max(fp32_tflops, 0.1) * 1_000_000.0))),
        launch_overhead_ns=max(500, int(round(launch_us * 1000.0))),
        sync_cost_ns=sync_ns,
        supports_tc_mma=supports_tc,
        supports_cp_async=supports_async,
        max_blocks_per_sm=max(1, int(getattr(spec, "max_blocks_per_sm", 16))),
        mma_backend=mma_backend,
        mma_backend_boost_pct=boost_pct,
        pipe_latency_ns=pipe_lat,
    )


def hw_from_gpu_info(info: Any) -> HWContract:
    """Build an exact integer `HWContract` from a `bean_hw.GpuHardwareInfo` via `HardwareSpec`."""
    from bean_sched_ir import _spec_from_gpu_info

    spec = _spec_from_gpu_info(info, synthetic=not bool(getattr(info, "available", False)))
    return hw_from_spec(spec)


def reduction_workload(
    rows: int,
    cols: int,
    elem_bytes: int = 4,
    *,
    subwarp_threads: int = 0,
    fp8_elems_per_16b: int = 8,
) -> Workload:
    return Workload(
        kind=WORKLOAD_REDUCTION,
        dim0=rows,
        dim1=cols,
        dim2=1,
        dim3=1,
        elem_bytes=elem_bytes,
        require_tc=False,
        require_async=False,
        subwarp_threads=subwarp_threads,
        fp8_elems_per_16b=fp8_elems_per_16b,
    )


def gemm_workload(
    m: int,
    n: int,
    k: int,
    elem_bytes: int = 2,
    require_tc: bool = True,
    *,
    swizzle_log2: int = 0,
    cta_group_m: int = 1,
    dual_contract_fuse: int = 0,
    fp8_elems_per_16b: int = 8,
) -> Workload:
    return Workload(
        kind=WORKLOAD_GEMM,
        dim0=m,
        dim1=n,
        dim2=k,
        dim3=1,
        elem_bytes=elem_bytes,
        require_tc=require_tc,
        require_async=False,
        swizzle_log2=swizzle_log2,
        cta_group_m=cta_group_m,
        dual_contract_fuse=dual_contract_fuse,
        fp8_elems_per_16b=fp8_elems_per_16b,
    )


def attention_workload(
    batch_heads: int,
    seq_q: int,
    seq_kv: int,
    head_dim: int,
    elem_bytes: int = 2,
    require_tc: bool = True,
    *,
    swizzle_log2: int = 0,
    fp8_elems_per_16b: int = 8,
    interval_skip_num: int = 1,
    interval_skip_den: int = 1,
) -> Workload:
    return Workload(
        kind=WORKLOAD_ATTENTION,
        dim0=batch_heads,
        dim1=seq_q,
        dim2=seq_kv,
        dim3=head_dim,
        elem_bytes=elem_bytes,
        require_tc=require_tc,
        require_async=False,
        swizzle_log2=swizzle_log2,
        fp8_elems_per_16b=fp8_elems_per_16b,
        interval_skip_num=interval_skip_num,
        interval_skip_den=interval_skip_den,
    )


def default_reduction_domain() -> SchedBox:
    """Default reduction domain: vec in [1,4], bs in [64,1024], unroll in [1,8], ipt in [1,16]."""
    return SchedBox(
        r0=AxisRange(1, 4),
        r1=AxisRange(64, 1024),
        r2=AxisRange(1, 8),
        r3=AxisRange(1, 16),
        r4=AxisRange(1, 1),
        r5=AxisRange(0, 0),
    )


def default_gemm_domain() -> SchedBox:
    """Default GEMM domain: BM,BN in [32,256], BK in [16,64], stages in [1,5], warps in [2,16], splitK in [1,4]."""
    return SchedBox(
        r0=AxisRange(32, 256),
        r1=AxisRange(32, 256),
        r2=AxisRange(16, 64),
        r3=AxisRange(1, 5),
        r4=AxisRange(2, 16),
        r5=AxisRange(1, 4),
    )


def default_attention_domain(head_dim: int = 64) -> SchedBox:
    """Default Pattern-4 attention domain: BR,BC in [16,128], BK in [16,D], warps in [2,8], qRes in [0,1], kvBuf in [0,2]."""
    return SchedBox(
        r0=AxisRange(16, 128),
        r1=AxisRange(16, 128),
        r2=AxisRange(16, head_dim),
        r3=AxisRange(2, 8),
        r4=AxisRange(0, 1),
        r5=AxisRange(0, 2),
    )


# =============================================================================
# 3. Exact Mirror of Lean Feasibility, Cost, Lower Bound & Dominance Functions
# =============================================================================

def hw_valid(hw: HWContract) -> bool:
    return (
        hw.sm_count > 0
        and hw.warp_size > 0
        and hw.max_smem_per_sm > 0
        and hw.max_regs_per_thread > 0
        and hw.mem_bw_bytes_per_us > 0
        and hw.peak_ops_per_us > 0
        and hw.scalar_ops_per_us > 0
        and hw.launch_overhead_ns > 0
        and hw.max_blocks_per_sm > 0
        and hw.max_warps_per_sm > 0
        and hw.max_regs_per_block > 0
        and hw.mma_backend_boost_pct > 0
    )


def in_range(x: int, r: AxisRange) -> bool:
    return r.lo <= x <= r.hi


def in_box(s: SchedPoint, b: SchedBox) -> bool:
    return (
        in_range(s.p0, b.r0)
        and in_range(s.p1, b.r1)
        and in_range(s.p2, b.r2)
        and in_range(s.p3, b.r3)
        and in_range(s.p4, b.r4)
        and in_range(s.p5, b.r5)
    )


def is_singleton_box(b: SchedBox, s: SchedPoint) -> bool:
    return (
        b.r0.lo == s.p0 and b.r0.hi == s.p0
        and b.r1.lo == s.p1 and b.r1.hi == s.p1
        and b.r2.lo == s.p2 and b.r2.hi == s.p2
        and b.r3.lo == s.p3 and b.r3.hi == s.p3
        and b.r4.lo == s.p4 and b.r4.hi == s.p4
        and b.r5.lo == s.p5 and b.r5.hi == s.p5
    )


def range_has_pow2(r: AxisRange) -> bool:
    return any(r.lo <= v <= r.hi for v in ALLOWED_POW2)


def range_has_attn_br(r: AxisRange) -> bool:
    return any(r.lo <= v <= r.hi for v in LEGAL_ATTN_BR)


def range_has_attn_bc(r: AxisRange) -> bool:
    return any(r.lo <= v <= r.hi for v in LEGAL_ATTN_BC)


def range_has_multiple(r: AxisRange, step: int) -> bool:
    if step == 0:
        return False
    next_mult = ceil_div(r.lo, step) * step
    return r.lo <= r.hi and next_mult <= r.hi


def dc_ways(w: Workload) -> int:
    return 1 if w.dual_contract_fuse == 0 else max(2, w.dual_contract_fuse)


def l2_group_div(w: Workload) -> int:
    return max(1, min(8, w.cta_group_m))


def smem_bank_factor(w: Workload) -> int:
    return 4000 if w.swizzle_log2 == 0 else 3200


def subwarp_pack(hw: HWContract, w: Workload) -> int:
    if w.subwarp_threads == 0:
        return 1
    return max(1, hw.warp_size // max(1, min(hw.warp_size, w.subwarp_threads)))


def eff_red_rows(hw: HWContract, w: Workload) -> int:
    if w.subwarp_threads == 0:
        return w.dim0
    return ceil_div(w.dim0, subwarp_pack(hw, w))


def max_red_vec(w: Workload) -> int:
    return 4 if w.fp8_elems_per_16b <= 8 else 16


def eff_skip(val: int, w: Workload) -> int:
    if w.interval_skip_den == 0 or w.interval_skip_den <= w.interval_skip_num:
        return val
    return ceil_div(val * w.interval_skip_num, w.interval_skip_den)


def tight_range_mult(r: AxisRange, step: int) -> AxisRange:
    return AxisRange(ceil_div(r.lo, step) * step, (r.hi // step) * step)


def tight_range_list(r: AxisRange, vals: Sequence[int]) -> AxisRange:
    ins = [v for v in vals if r.lo <= v <= r.hi]
    if not ins:
        return AxisRange(1, 0)
    return AxisRange(min(ins), max(ins))


def tight_box(w: Workload, b: SchedBox) -> SchedBox:
    if w.kind == WORKLOAD_REDUCTION:
        return SchedBox(
            tight_range_list(b.r0, ALLOWED_POW2),
            tight_range_list(b.r1, ALLOWED_POW2),
            b.r2,
            b.r3,
            b.r4,
            b.r5,
        )
    if w.kind == WORKLOAD_GEMM:
        return SchedBox(
            tight_range_mult(b.r0, 16),
            tight_range_mult(b.r1, 16),
            tight_range_mult(b.r2, 16),
            b.r3,
            b.r4,
            b.r5,
        )
    if w.kind == WORKLOAD_ATTENTION:
        return SchedBox(
            tight_range_list(b.r0, LEGAL_ATTN_BR),
            tight_range_list(b.r1, LEGAL_ATTN_BC),
            tight_range_mult(b.r2, 16),
            b.r3,
            b.r4,
            b.r5,
        )
    return b


def smem_bytes(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return (s.p1 // hw.warp_size) * 8
    if w.kind == WORKLOAD_GEMM:
        return s.p3 * (s.p0 * s.p2 + dc_ways(w) * s.p2 * s.p1) * w.elem_bytes
    return (
        (s.p5 + 2) * s.p1 * s.p2 * w.elem_bytes
        + nat_sub(1, s.p4) * s.p0 * s.p2 * w.elem_bytes
        + s.p0 * 8
    )


def smem_bytes_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return (b.r1.lo // hw.warp_size) * 8
    if w.kind == WORKLOAD_GEMM:
        return b.r3.lo * (b.r0.lo * b.r2.lo + dc_ways(w) * b.r2.lo * b.r1.lo) * w.elem_bytes
    return (
        (b.r5.lo + 2) * b.r1.lo * b.r2.lo * w.elem_bytes
        + nat_sub(1, b.r4.hi) * b.r0.lo * b.r2.lo * w.elem_bytes
        + b.r0.lo * 8
    )


def regs_per_thread(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return 16 + 4 * s.p3 + 2 * s.p2
    if w.kind == WORKLOAD_GEMM:
        return 24 + ceil_div(s.p0 * s.p1, s.p4 * hw.warp_size) + 2 * s.p3
    return (
        24
        + ceil_div(s.p0 * (s.p2 + s.p1) + (s.p4 * s.p0 * s.p2 * w.elem_bytes) // 4, s.p3 * hw.warp_size)
        + 4 * s.p5
    )


def regs_per_thread_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return 16 + 4 * b.r3.lo + 2 * b.r2.lo
    if w.kind == WORKLOAD_GEMM:
        return 24 + ceil_div(b.r0.lo * b.r1.lo, b.r4.hi * hw.warp_size) + 2 * b.r3.lo
    return (
        24
        + ceil_div(
            b.r0.lo * (b.r2.lo + b.r1.lo) + (b.r4.lo * b.r0.lo * b.r2.lo * w.elem_bytes) // 4,
            b.r3.hi * hw.warp_size,
        )
        + 4 * b.r5.lo
    )


def threads_per_cta(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return s.p1
    if w.kind == WORKLOAD_GEMM:
        return s.p4 * hw.warp_size
    return s.p3 * hw.warp_size


def threads_per_cta_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return b.r1.lo
    if w.kind == WORKLOAD_GEMM:
        return b.r4.lo * hw.warp_size
    return b.r3.lo * hw.warp_size


def warps_per_cta(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return s.p1 // hw.warp_size
    if w.kind == WORKLOAD_GEMM:
        return s.p4
    return s.p3


def warps_per_cta_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return b.r1.lo // hw.warp_size
    if w.kind == WORKLOAD_GEMM:
        return b.r4.lo
    return b.r3.lo


def ctas_per_sm(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    smem_cap = cap_div(hw.max_smem_per_sm, smem_bytes(hw, w, s), hw.max_blocks_per_sm)
    reg_cap = cap_div(hw.max_regs_per_block, threads_per_cta(hw, w, s) * regs_per_thread(hw, w, s), hw.max_blocks_per_sm)
    warp_cap = cap_div(hw.max_warps_per_sm, warps_per_cta(hw, w, s), hw.max_blocks_per_sm)
    return max(1, min(hw.max_blocks_per_sm, min(smem_cap, min(reg_cap, warp_cap))))


def ctas_per_sm_ub(hw: HWContract, w: Workload, b: SchedBox) -> int:
    smem_cap = cap_div(hw.max_smem_per_sm, smem_bytes_lb(hw, w, b), hw.max_blocks_per_sm)
    reg_cap = cap_div(
        hw.max_regs_per_block, threads_per_cta_lb(hw, w, b) * regs_per_thread_lb(hw, w, b), hw.max_blocks_per_sm
    )
    warp_cap = cap_div(hw.max_warps_per_sm, warps_per_cta_lb(hw, w, b), hw.max_blocks_per_sm)
    return max(1, min(hw.max_blocks_per_sm, min(smem_cap, min(reg_cap, warp_cap))))


def eff_num_ctas(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return eff_red_rows(hw, w) * ceil_div(w.dim1, s.p1 * s.p3)
    if w.kind == WORKLOAD_GEMM:
        return ceil_div(w.dim0, s.p0) * ceil_div(w.dim1, s.p1) * s.p5
    return w.dim0 * ceil_div(w.dim1, s.p0)


def num_ctas(w: Workload, s: SchedPoint) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return w.dim0 * ceil_div(w.dim1, s.p1 * s.p3)
    if w.kind == WORKLOAD_GEMM:
        return ceil_div(w.dim0, s.p0) * ceil_div(w.dim1, s.p1) * s.p5
    return w.dim0 * ceil_div(w.dim1, s.p0)


def eff_min_ctas_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return eff_red_rows(hw, w) * ceil_div(w.dim1, b.r1.hi * b.r3.hi)
    if w.kind == WORKLOAD_GEMM:
        return ceil_div(w.dim0, b.r0.hi) * ceil_div(w.dim1, b.r1.hi) * b.r5.lo
    return w.dim0 * ceil_div(w.dim1, b.r0.hi)


def min_ctas_lb(w: Workload, b: SchedBox) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return w.dim0 * ceil_div(w.dim1, b.r1.hi * b.r3.hi)
    if w.kind == WORKLOAD_GEMM:
        return ceil_div(w.dim0, b.r0.hi) * ceil_div(w.dim1, b.r1.hi) * b.r5.lo
    return w.dim0 * ceil_div(w.dim1, b.r0.hi)


def exec_waves(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    return ceil_div(eff_num_ctas(hw, w, s), hw.sm_count * ctas_per_sm(hw, w, s))


def exec_waves_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    return ceil_div(eff_min_ctas_lb(hw, w, b), hw.sm_count * ctas_per_sm_ub(hw, w, b))


def is_feasible(hw: HWContract, w: Workload, s: SchedPoint) -> bool:
    if not hw_valid(hw):
        return False
    if w.require_tc and not hw.supports_tc_mma:
        return False
    if w.require_async and not hw.supports_cp_async:
        return False
    if smem_bytes(hw, w, s) > hw.max_smem_per_block:
        return False
    rpt = regs_per_thread(hw, w, s)
    if rpt > hw.max_regs_per_thread:
        return False
    if threads_per_cta(hw, w, s) * rpt > hw.max_regs_per_block:
        return False

    if w.kind == WORKLOAD_REDUCTION:
        return (
            is_allowed_pow2(s.p0) and 1 <= s.p0 <= max_red_vec(w)
            and s.p0 * w.elem_bytes <= 16
            and (w.dim1 % s.p0 == 0)
            and is_allowed_pow2(s.p1) and hw.warp_size <= s.p1 <= hw.max_threads_per_cta
            and (s.p1 // hw.warp_size) <= hw.max_warps_per_cta
            and 1 <= s.p2 <= 8
            and 1 <= s.p3 <= 16 and (s.p3 % s.p0 == 0)
            and s.p4 == 1 and s.p5 == 0
        )
    if w.kind == WORKLOAD_GEMM:
        return (
            s.p0 >= 16 and s.p0 % 16 == 0
            and s.p1 >= 16 and s.p1 % 16 == 0
            and s.p2 >= 16 and s.p2 % 16 == 0
            and 1 <= s.p3 <= 6
            and (s.p3 < 3 or hw.supports_cp_async)
            and 1 <= s.p4 <= hw.max_warps_per_cta
            and s.p4 * hw.warp_size <= hw.max_threads_per_cta
            and 1 <= s.p5 <= 8
        )
    # attention
    return (
        is_legal_attn_br(s.p0)
        and is_legal_attn_bc(s.p1)
        and s.p2 >= 16 and s.p2 % 16 == 0
        and s.p2 <= w.dim3 and (w.dim3 % s.p2 == 0)
        and 1 <= s.p3 <= hw.max_warps_per_cta
        and s.p3 * hw.warp_size <= hw.max_threads_per_cta
        and s.p0 == s.p3 * 16
        and s.p4 <= 1
        and s.p5 <= 2
        and (s.p5 == 0 or hw.supports_cp_async)
    )


def box_all_infeasible_raw(hw: HWContract, w: Workload, b: SchedBox) -> bool:
    if b.is_empty():
        return True
    if not hw_valid(hw):
        return True
    if w.require_tc and not hw.supports_tc_mma:
        return True
    if w.require_async and not hw.supports_cp_async:
        return True
    if smem_bytes_lb(hw, w, b) > hw.max_smem_per_block:
        return True
    rpt_lb = regs_per_thread_lb(hw, w, b)
    if rpt_lb > hw.max_regs_per_thread:
        return True
    if threads_per_cta_lb(hw, w, b) * rpt_lb > hw.max_regs_per_block:
        return True
    if b.is_singleton() and not is_feasible(hw, w, b.lo_point()):
        return True

    if w.kind == WORKLOAD_REDUCTION:
        return (
            not range_has_pow2(b.r0) or b.r0.hi < 1 or b.r0.lo > max_red_vec(w)
            or b.r0.lo * w.elem_bytes > 16
            or not range_has_pow2(b.r1) or b.r1.hi < hw.warp_size
            or b.r1.lo > hw.max_threads_per_cta
            or (b.r1.lo // hw.warp_size) > hw.max_warps_per_cta
            or b.r2.hi < 1 or b.r2.lo > 8
            or b.r3.hi < 1 or b.r3.lo > 16 or b.r3.hi < b.r0.lo
            or b.r4.hi < 1 or b.r4.lo > 1 or b.r5.lo > 0
        )
    if w.kind == WORKLOAD_GEMM:
        return (
            not range_has_multiple(b.r0, 16) or b.r0.hi < 16
            or not range_has_multiple(b.r1, 16) or b.r1.hi < 16
            or not range_has_multiple(b.r2, 16) or b.r2.hi < 16
            or b.r3.hi < 1 or b.r3.lo > 6
            or (b.r3.lo >= 3 and not hw.supports_cp_async)
            or b.r4.hi < 1 or b.r4.lo > hw.max_warps_per_cta
            or b.r4.lo * hw.warp_size > hw.max_threads_per_cta
            or b.r5.hi < 1 or b.r5.lo > 8
        )
    # attention
    return (
        not range_has_attn_br(b.r0) or b.r0.hi < 16 or b.r0.lo > 128
        or not range_has_attn_bc(b.r1) or b.r1.hi < 16 or b.r1.lo > 64
        or not range_has_multiple(b.r2, 16) or b.r2.hi < 16
        or b.r2.lo > w.dim3
        or b.r3.hi < 1 or b.r3.lo > hw.max_warps_per_cta
        or b.r3.lo * hw.warp_size > hw.max_threads_per_cta
        or b.r0.hi < b.r3.lo * 16 or b.r3.hi * 16 < b.r0.lo
        or b.r4.lo > 1
        or b.r5.lo > 2
        or (b.r5.lo >= 1 and not hw.supports_cp_async)
    )


def box_all_infeasible(hw: HWContract, w: Workload, b: SchedBox) -> bool:
    return box_all_infeasible_raw(hw, w, tight_box(w, b))


def eff_peak_ops(hw: HWContract, w: Workload) -> int:
    if w.require_tc:
        if w.fp8_elems_per_16b <= 8:
            return max(1, (hw.peak_ops_per_us * hw.mma_backend_boost_pct) // 100)
        return max(1, (hw.peak_ops_per_us * hw.mma_backend_boost_pct * w.fp8_elems_per_16b) // 800)
    return hw.scalar_ops_per_us


def attn_pipe_factor(kv_buf_mode: int) -> int:
    if kv_buf_mode == 0:
        return 20
    if kv_buf_mode == 1:
        return 5
    return 2


def attn_pipe_stall_ns(hw: HWContract, kv_buf_mode: int) -> int:
    return (hw.pipe_latency_ns * attn_pipe_factor(kv_buf_mode)) // 20


def gemm_pipe_factor(stages: int) -> int:
    if stages <= 1:
        return 20
    if stages == 2:
        return 10
    if stages == 3:
        return 4
    return 2


def comm_cost(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        total_elems = w.dim0 * w.dim1
        n_ctas = eff_red_rows(hw, w) * ceil_div(w.dim1, s.p1 * s.p3)
        total_bytes = total_elems * w.elem_bytes + n_ctas * w.elem_bytes * 2
        vec_pen = (total_bytes * nat_sub(4, s.p0)) // 16
        return ceil_div((total_bytes + vec_pen) * 1000, hw.mem_bw_bytes_per_us)
    if w.kind == WORKLOAD_GEMM:
        m, n, k = w.dim0, w.dim1, w.dim2
        tiles_m = ceil_div(m, s.p0)
        tiles_n = ceil_div(n, s.p1)
        kw = dc_ways(w)
        io_floor = (m * k + kw * k * n + m * n) * w.elem_bytes
        tile_traffic = (
            (nat_sub(tiles_n, 1) * m * k + nat_sub(tiles_m, 1) * kw * k * n + nat_sub(s.p5, 1) * m * n)
            * w.elem_bytes
        ) // (2 * l2_group_div(w))
        return ceil_div((io_floor + tile_traffic) * 1000, hw.mem_bw_bytes_per_us)
    bh, nq, nkv, d = w.dim0, w.dim1, eff_skip(w.dim2, w), w.dim3
    q_tiles = ceil_div(nq, s.p0)
    kv_tiles = eff_skip(ceil_div(w.dim2, s.p1), w)
    d_tiles = ceil_div(d, s.p2)
    qo_bytes = 2 * bh * nq * d * w.elem_bytes
    kv_floor = 2 * bh * nkv * d * w.elem_bytes
    kv_tile_traffic = (2 * bh * nat_sub(q_tiles, 1) * nkv * d * w.elem_bytes) // 4
    q_reload = (nat_sub(1, s.p4) * bh * nq * d * kv_tiles * w.elem_bytes) // 16
    d_reload = (nat_sub(d_tiles, 1) * bh * nq * d * w.elem_bytes) // 2
    return ceil_div((qo_bytes + kv_floor + kv_tile_traffic + q_reload + d_reload) * 1000, hw.mem_bw_bytes_per_us)


def comm_cost_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        total_elems = w.dim0 * w.dim1
        min_ctas = eff_red_rows(hw, w) * ceil_div(w.dim1, b.r1.hi * b.r3.hi)
        min_bytes = total_elems * w.elem_bytes + min_ctas * w.elem_bytes * 2
        min_vec_pen = (min_bytes * nat_sub(4, b.r0.hi)) // 16
        return ceil_div((min_bytes + min_vec_pen) * 1000, hw.mem_bw_bytes_per_us)
    if w.kind == WORKLOAD_GEMM:
        m, n, k = w.dim0, w.dim1, w.dim2
        min_tiles_m = ceil_div(m, b.r0.hi)
        min_tiles_n = ceil_div(n, b.r1.hi)
        kw = dc_ways(w)
        io_floor = (m * k + kw * k * n + m * n) * w.elem_bytes
        min_traffic = (
            (nat_sub(min_tiles_n, 1) * m * k + nat_sub(min_tiles_m, 1) * kw * k * n + nat_sub(b.r5.lo, 1) * m * n)
            * w.elem_bytes
        ) // (2 * l2_group_div(w))
        return ceil_div((io_floor + min_traffic) * 1000, hw.mem_bw_bytes_per_us)
    bh, nq, nkv, d = w.dim0, w.dim1, eff_skip(w.dim2, w), w.dim3
    min_q_tiles = ceil_div(nq, b.r0.hi)
    min_kv_tiles = eff_skip(ceil_div(w.dim2, b.r1.hi), w)
    min_d_tiles = ceil_div(d, b.r2.hi)
    qo_bytes = 2 * bh * nq * d * w.elem_bytes
    kv_floor = 2 * bh * nkv * d * w.elem_bytes
    min_kv_tile_traffic = (2 * bh * nat_sub(min_q_tiles, 1) * nkv * d * w.elem_bytes) // 4
    min_q_reload = (nat_sub(1, b.r4.hi) * bh * nq * d * min_kv_tiles * w.elem_bytes) // 16
    min_d_reload = (nat_sub(min_d_tiles, 1) * bh * nq * d * w.elem_bytes) // 2
    return ceil_div(
        (qo_bytes + kv_floor + min_kv_tile_traffic + min_q_reload + min_d_reload) * 1000,
        hw.mem_bw_bytes_per_us,
    )


def compute_cost(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        total_elems = w.dim0 * w.dim1
        loop_ops = (total_elems // s.p2 if s.p2 > 0 else 0) + (total_elems // s.p0 if s.p0 > 0 else 0)
        return ceil_div((2 * total_elems + loop_ops) * 1000, hw.scalar_ops_per_us)
    if w.kind == WORKLOAD_GEMM:
        m, n, k = w.dim0, w.dim1, w.dim2
        kw = dc_ways(w)
        base_ops = 2 * kw * m * n * k
        k_loop_ops = 2 * kw * m * n * ceil_div(k, s.p2)
        tile_eff_ops = ((base_ops // 20) * (nat_sub(128, s.p0) + nat_sub(128, s.p1))) // 256
        pipe_ops = ((base_ops // 16) * nat_sub(4, s.p3)) // 4
        return ceil_div((base_ops + k_loop_ops + tile_eff_ops + pipe_ops) * 1000, eff_peak_ops(hw, w))
    bh, nq, nkv, d = w.dim0, w.dim1, eff_skip(w.dim2, w), w.dim3
    base_ops = 4 * bh * nq * nkv * d
    kv_tiles = eff_skip(ceil_div(w.dim2, s.p1), w)
    d_tiles = ceil_div(d, s.p2)
    kv_pipe_ops = ((base_ops // 12) * attn_pipe_factor(s.p5)) // 20
    tile_eff_ops = ((base_ops // 16) * (nat_sub(64, s.p0) + nat_sub(64, s.p1))) // 128
    d_split_ops = (base_ops // 8) * nat_sub(d_tiles, 1)
    softmax_ops = 6 * bh * nq * nkv + 4 * bh * nq * d * kv_tiles
    return (
        ceil_div((base_ops + kv_pipe_ops + tile_eff_ops + d_split_ops) * 1000, eff_peak_ops(hw, w))
        + ceil_div(softmax_ops * 1000, hw.scalar_ops_per_us)
    )


def compute_cost_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        total_elems = w.dim0 * w.dim1
        min_loop_ops = (total_elems // b.r2.hi if b.r2.hi > 0 else 0) + (
            total_elems // b.r0.hi if b.r0.hi > 0 else 0
        )
        return ceil_div((2 * total_elems + min_loop_ops) * 1000, hw.scalar_ops_per_us)
    if w.kind == WORKLOAD_GEMM:
        m, n, k = w.dim0, w.dim1, w.dim2
        kw = dc_ways(w)
        base_ops = 2 * kw * m * n * k
        min_k_loop_ops = 2 * kw * m * n * ceil_div(k, b.r2.hi)
        min_tile_eff_ops = ((base_ops // 20) * (nat_sub(128, b.r0.hi) + nat_sub(128, b.r1.hi))) // 256
        min_pipe_ops = ((base_ops // 16) * nat_sub(4, b.r3.hi)) // 4
        return ceil_div(
            (base_ops + min_k_loop_ops + min_tile_eff_ops + min_pipe_ops) * 1000,
            eff_peak_ops(hw, w),
        )
    bh, nq, nkv, d = w.dim0, w.dim1, eff_skip(w.dim2, w), w.dim3
    base_ops = 4 * bh * nq * nkv * d
    min_kv_tiles = eff_skip(ceil_div(w.dim2, b.r1.hi), w)
    min_d_tiles = ceil_div(d, b.r2.hi)
    min_kv_pipe_ops = ((base_ops // 12) * attn_pipe_factor(b.r5.hi)) // 20
    min_tile_eff_ops = ((base_ops // 16) * (nat_sub(64, b.r0.hi) + nat_sub(64, b.r1.hi))) // 128
    min_d_split_ops = (base_ops // 8) * nat_sub(min_d_tiles, 1)
    min_softmax_ops = 6 * bh * nq * nkv + 4 * bh * nq * d * min_kv_tiles
    return (
        ceil_div((base_ops + min_kv_pipe_ops + min_tile_eff_ops + min_d_split_ops) * 1000, eff_peak_ops(hw, w))
        + ceil_div(min_softmax_ops * 1000, hw.scalar_ops_per_us)
    )


def crit_path_cost(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return (
            hw.sync_cost_ns * (1 + s.p1 // (hw.warp_size * 4))
            + s.p3 * 4
            + ceil_div(s.p3 * 12, s.p2)
        )
    if w.kind == WORKLOAD_GEMM:
        k_iters = ceil_div(w.dim2, s.p2 * s.p5)
        return k_iters * hw.sync_cost_ns + nat_sub(s.p5, 1) * hw.sync_cost_ns * 4
    kv_tiles = eff_skip(ceil_div(w.dim2, s.p1), w)
    d_tiles = ceil_div(w.dim3, s.p2)
    return kv_tiles * d_tiles * (hw.sync_cost_ns * 2 + attn_pipe_stall_ns(hw, s.p5))


def crit_path_cost_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        return (
            hw.sync_cost_ns * (1 + b.r1.lo // (hw.warp_size * 4))
            + b.r3.lo * 4
            + ceil_div(b.r3.lo * 12, b.r2.hi)
        )
    if w.kind == WORKLOAD_GEMM:
        min_k_iters = ceil_div(w.dim2, b.r2.hi * b.r5.hi)
        return min_k_iters * hw.sync_cost_ns + nat_sub(b.r5.lo, 1) * hw.sync_cost_ns * 4
    min_kv_tiles = eff_skip(ceil_div(w.dim2, b.r1.hi), w)
    min_d_tiles = ceil_div(w.dim3, b.r2.hi)
    return min_kv_tiles * min_d_tiles * (hw.sync_cost_ns * 2 + attn_pipe_stall_ns(hw, b.r5.hi))


def occ_penalty(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        n_ctas = eff_num_ctas(hw, w, s)
        waves = exec_waves(hw, w, s)
        reg_pen = ceil_div(regs_per_thread(hw, w, s) * 2000, hw.max_regs_per_thread)
        idle_pen = nat_sub(hw.sm_count, n_ctas) * 40
        sched_pen = n_ctas * 2
        wave_pen = waves * hw.sync_cost_ns
        warp_pen = nat_sub(8, s.p1 // hw.warp_size) * 150
        return reg_pen + idle_pen + sched_pen + wave_pen + warp_pen
    if w.kind == WORKLOAD_GEMM:
        n_ctas = eff_num_ctas(hw, w, s)
        waves = exec_waves(hw, w, s)
        k_iters = ceil_div(w.dim2, s.p2 * s.p5)
        idle_pen = nat_sub(hw.sm_count, n_ctas) * 120
        wave_pen = waves * hw.sync_cost_ns * 4
        pipe_pen = (waves * k_iters * ((hw.pipe_latency_ns * gemm_pipe_factor(s.p3)) // 20)) // 4
        smem_pen = ceil_div(smem_bytes(hw, w, s) * smem_bank_factor(w), hw.max_smem_per_sm)
        reg_pen = ceil_div(regs_per_thread(hw, w, s) * 3000, hw.max_regs_per_thread)
        warp_pen = nat_sub(8, s.p4) * 250 + s.p4 * 80
        return idle_pen + wave_pen + pipe_pen + smem_pen + reg_pen + warp_pen
    n_ctas = eff_num_ctas(hw, w, s)
    waves = exec_waves(hw, w, s)
    kv_tiles = eff_skip(ceil_div(w.dim2, s.p1), w)
    d_tiles = ceil_div(w.dim3, s.p2)
    idle_pen = nat_sub(hw.sm_count, n_ctas) * 120
    wave_pen = waves * hw.sync_cost_ns * 30
    pipe_pen = waves * kv_tiles * d_tiles * attn_pipe_stall_ns(hw, s.p5)
    smem_pen = ceil_div(smem_bytes(hw, w, s) * smem_bank_factor(w), hw.max_smem_per_sm)
    reg_pen = ceil_div(regs_per_thread(hw, w, s) * 3000, hw.max_regs_per_thread)
    warp_pen = nat_sub(8, s.p3) * 200 + s.p3 * 70
    return idle_pen + wave_pen + pipe_pen + smem_pen + reg_pen + warp_pen


def occ_penalty_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    if w.kind == WORKLOAD_REDUCTION:
        min_ctas = eff_min_ctas_lb(hw, w, b)
        max_ctas = eff_red_rows(hw, w) * ceil_div(w.dim1, max(1, b.r1.lo) * max(1, b.r3.lo))
        waves_lb = exec_waves_lb(hw, w, b)
        reg_pen = ceil_div(regs_per_thread_lb(hw, w, b) * 2000, hw.max_regs_per_thread)
        idle_pen = nat_sub(hw.sm_count, max_ctas) * 40
        sched_pen = min_ctas * 2
        wave_pen = waves_lb * hw.sync_cost_ns
        warp_pen = nat_sub(8, b.r1.hi // hw.warp_size) * 150
        return reg_pen + idle_pen + sched_pen + wave_pen + warp_pen
    if w.kind == WORKLOAD_GEMM:
        max_ctas = ceil_div(w.dim0, max(1, b.r0.lo)) * ceil_div(w.dim1, max(1, b.r1.lo)) * b.r5.hi
        waves_lb = exec_waves_lb(hw, w, b)
        min_k_iters = ceil_div(w.dim2, b.r2.hi * b.r5.hi)
        idle_pen = nat_sub(hw.sm_count, max_ctas) * 120
        wave_pen = waves_lb * hw.sync_cost_ns * 4
        pipe_pen = (waves_lb * min_k_iters * ((hw.pipe_latency_ns * gemm_pipe_factor(b.r3.hi)) // 20)) // 4
        smem_pen = ceil_div(smem_bytes_lb(hw, w, b) * smem_bank_factor(w), hw.max_smem_per_sm)
        reg_pen = ceil_div(regs_per_thread_lb(hw, w, b) * 3000, hw.max_regs_per_thread)
        warp_pen = nat_sub(8, b.r4.hi) * 250 + b.r4.lo * 80
        return idle_pen + wave_pen + pipe_pen + smem_pen + reg_pen + warp_pen
    max_ctas = w.dim0 * ceil_div(w.dim1, max(1, b.r0.lo))
    waves_lb = exec_waves_lb(hw, w, b)
    min_kv_tiles = eff_skip(ceil_div(w.dim2, b.r1.hi), w)
    min_d_tiles = ceil_div(w.dim3, b.r2.hi)
    idle_pen = nat_sub(hw.sm_count, max_ctas) * 120
    wave_pen = waves_lb * hw.sync_cost_ns * 30
    pipe_pen = waves_lb * min_kv_tiles * min_d_tiles * attn_pipe_stall_ns(hw, b.r5.hi)
    smem_pen = ceil_div(smem_bytes_lb(hw, w, b) * smem_bank_factor(w), hw.max_smem_per_sm)
    reg_pen = ceil_div(regs_per_thread_lb(hw, w, b) * 3000, hw.max_regs_per_thread)
    warp_pen = nat_sub(8, b.r3.hi) * 200 + b.r3.lo * 70
    return idle_pen + wave_pen + pipe_pen + smem_pen + reg_pen + warp_pen


def eval_cost(hw: HWContract, w: Workload, s: SchedPoint) -> int:
    return (
        hw.launch_overhead_ns
        + max(comm_cost(hw, w, s), compute_cost(hw, w, s), crit_path_cost(hw, w, s))
        + occ_penalty(hw, w, s)
    )


def region_lb_raw(hw: HWContract, w: Workload, b: SchedBox) -> int:
    return (
        hw.launch_overhead_ns
        + max(comm_cost_lb(hw, w, b), compute_cost_lb(hw, w, b), crit_path_cost_lb(hw, w, b))
        + occ_penalty_lb(hw, w, b)
    )


def region_lb(hw: HWContract, w: Workload, b: SchedBox) -> int:
    return region_lb_raw(hw, w, tight_box(w, b))


def dominates(hw: HWContract, w: Workload, s1: SchedPoint, s2: SchedPoint) -> bool:
    return (
        is_feasible(hw, w, s1)
        and comm_cost(hw, w, s1) <= comm_cost(hw, w, s2)
        and compute_cost(hw, w, s1) <= compute_cost(hw, w, s2)
        and crit_path_cost(hw, w, s1) <= crit_path_cost(hw, w, s2)
        and occ_penalty(hw, w, s1) <= occ_penalty(hw, w, s2)
    )


def box_dominated_by(hw: HWContract, w: Workload, witness: SchedPoint, b: SchedBox) -> bool:
    if not is_feasible(hw, w, witness):
        return False
    tb = tight_box(w, b)
    if eval_cost(hw, w, witness) <= region_lb_raw(hw, w, tb):
        return True
    return (
        comm_cost(hw, w, witness) <= comm_cost_lb(hw, w, tb)
        and compute_cost(hw, w, witness) <= compute_cost_lb(hw, w, tb)
        and crit_path_cost(hw, w, witness) <= crit_path_cost_lb(hw, w, tb)
        and occ_penalty(hw, w, witness) <= occ_penalty_lb(hw, w, tb)
    )


# =============================================================================
# 4. Certificate Tree & Independent Python Mirror Verifier
# =============================================================================

@dataclass(frozen=True)
class LeafFeasible:
    s: SchedPoint

    def to_lean(self) -> str:
        return f"CertTree.leafFeasible {self.s.to_lean()}"


@dataclass(frozen=True)
class LeafInfeasible:
    box: SchedBox

    def to_lean(self) -> str:
        return f"CertTree.leafInfeasible {self.box.to_lean()}"


@dataclass(frozen=True)
class PruneByLB:
    box: SchedBox

    def to_lean(self) -> str:
        return f"CertTree.pruneByLB {self.box.to_lean()}"


@dataclass(frozen=True)
class PruneByDom:
    box: SchedBox
    witness: SchedPoint

    def to_lean(self) -> str:
        return f"CertTree.pruneByDom {self.box.to_lean()} {self.witness.to_lean()}"


@dataclass(frozen=True)
class Split:
    axis: int
    pivot: int
    left_box: SchedBox
    right_box: SchedBox
    left: CertTree
    right: CertTree

    def to_lean(self) -> str:
        return (
            f"CertTree.split {self.axis} {self.pivot} "
            f"{self.left_box.to_lean()} {self.right_box.to_lean()} "
            f"({self.left.to_lean()}) ({self.right.to_lean()})"
        )


CertTree = Union[LeafFeasible, LeafInfeasible, PruneByLB, PruneByDom, Split]


def box_partition_complete(
    cur: SchedBox, axis: int, pivot: int, left_box: SchedBox, right_box: SchedBox
) -> bool:
    if not (0 <= axis < 6):
        return False
    r = cur.get_axis(axis)
    if not (r.lo <= pivot < r.hi):
        return False
    return (
        left_box == cur.set_axis(axis, AxisRange(r.lo, pivot))
        and right_box == cur.set_axis(axis, AxisRange(pivot + 1, r.hi))
    )


def verify_tree(
    hw: HWContract,
    w: Workload,
    cur_box: SchedBox,
    U: int,
    L: int,
    eps_num: int,
    eps_den: int,
    tree: CertTree,
) -> bool:
    if isinstance(tree, LeafFeasible):
        return (
            is_singleton_box(tight_box(w, cur_box), tree.s)
            and is_feasible(hw, w, tree.s)
            and eps_den * U <= eps_num * eval_cost(hw, w, tree.s)
        )
    if isinstance(tree, LeafInfeasible):
        return tree.box == cur_box and box_all_infeasible(hw, w, cur_box)
    if isinstance(tree, PruneByLB):
        return tree.box == cur_box and L <= region_lb(hw, w, cur_box)
    if isinstance(tree, PruneByDom):
        return (
            tree.box == cur_box
            and eps_den * U <= eps_num * eval_cost(hw, w, tree.witness)
            and box_dominated_by(hw, w, tree.witness, cur_box)
        )
    if isinstance(tree, Split):
        return (
            box_partition_complete(cur_box, tree.axis, tree.pivot, tree.left_box, tree.right_box)
            and verify_tree(hw, w, tree.left_box, U, L, eps_num, eps_den, tree.left)
            and verify_tree(hw, w, tree.right_box, U, L, eps_num, eps_den, tree.right)
        )
    return False


def verify_topk_tree(
    hw: HWContract,
    w: Workload,
    cur_box: SchedBox,
    top_k: List[SchedPoint],
    kth_cost: int,
    tree: CertTree,
) -> bool:
    if isinstance(tree, LeafFeasible):
        return is_singleton_box(tight_box(w, cur_box), tree.s) and (
            (tree.s in top_k) or (is_feasible(hw, w, tree.s) and kth_cost <= eval_cost(hw, w, tree.s))
        )
    if isinstance(tree, LeafInfeasible):
        return tree.box == cur_box and box_all_infeasible(hw, w, cur_box)
    if isinstance(tree, PruneByLB):
        return tree.box == cur_box and kth_cost <= region_lb(hw, w, cur_box)
    if isinstance(tree, PruneByDom):
        return (
            tree.box == cur_box
            and kth_cost <= eval_cost(hw, w, tree.witness)
            and box_dominated_by(hw, w, tree.witness, cur_box)
        )
    if isinstance(tree, Split):
        return (
            box_partition_complete(cur_box, tree.axis, tree.pivot, tree.left_box, tree.right_box)
            and verify_topk_tree(hw, w, tree.left_box, top_k, kth_cost, tree.left)
            and verify_topk_tree(hw, w, tree.right_box, top_k, kth_cost, tree.right)
        )
    return False


def verify_topk_cert(
    hw: HWContract,
    w: Workload,
    domain: SchedBox,
    top_k: List[SchedPoint],
    kth_cost: int,
    tree: CertTree,
) -> bool:
    return (
        kth_cost > 0
        and all(in_box(c, domain) and is_feasible(hw, w, c) and eval_cost(hw, w, c) <= kth_cost for c in top_k)
        and verify_topk_tree(hw, w, domain, top_k, kth_cost, tree)
    )


def verify_cert(
    hw: HWContract,
    w: Workload,
    domain: SchedBox,
    best: SchedPoint,
    L: int,
    eps_num: int,
    eps_den: int,
    tree: CertTree,
) -> bool:
    U = eval_cost(hw, w, best)
    return (
        L > 0
        and eps_den > 0
        and eps_den <= eps_num
        and in_box(best, domain)
        and is_feasible(hw, w, best)
        and eps_den * U <= eps_num * L
        and verify_tree(hw, w, domain, U, L, eps_num, eps_den, tree)
    )


def count_tree_nodes(tree: CertTree) -> Dict[str, int]:
    counts = {"leaf_feasible": 0, "leaf_infeasible": 0, "prune_lb": 0, "prune_dom": 0, "split": 0, "total": 0}
    stack: List[CertTree] = [tree]
    while stack:
        n = stack.pop()
        counts["total"] += 1
        if isinstance(n, LeafFeasible):
            counts["leaf_feasible"] += 1
        elif isinstance(n, LeafInfeasible):
            counts["leaf_infeasible"] += 1
        elif isinstance(n, PruneByLB):
            counts["prune_lb"] += 1
        elif isinstance(n, PruneByDom):
            counts["prune_dom"] += 1
        elif isinstance(n, Split):
            counts["split"] += 1
            stack.append(n.left)
            stack.append(n.right)
    return counts


# =============================================================================
# 5. Proof-Producing Branch-and-Bound + Dominance Pruning Solver
# =============================================================================

@dataclass
class CertOptResult:
    status: str                           # "certified" | "timeout_gap_reported" | "infeasible"
    certified: bool
    workload_kind: str
    best_schedule: Optional[SchedPoint]
    upper_bound_U: Optional[int]
    lower_bound_L: int
    eps_num: int
    eps_den: int
    achieved_ratio: Optional[float]
    cert_tree: Optional[CertTree]
    nodes_explored: int
    leaf_counts: Dict[str, int]
    elapsed_s: float
    hw: HWContract
    workload: Workload
    domain: SchedBox
    # Strictly separated epistemic metadata:
    model_relative_bound: Dict[str, Any]
    heuristic_estimate: Dict[str, Any]
    physical_measurement: Dict[str, Any]


class _BBNode:
    __slots__ = ("box", "lb", "kind", "witness", "axis", "pivot", "left", "right", "node_id")

    def __init__(self, box: SchedBox, lb: int, node_id: int) -> None:
        self.box = box
        self.lb = lb
        self.kind: str = "open"  # open | feasible | infeasible | prune_lb | prune_dom | split
        self.witness: Optional[SchedPoint] = None
        self.axis: int = -1
        self.pivot: int = -1
        self.left: Optional[_BBNode] = None
        self.right: Optional[_BBNode] = None
        self.node_id: int = node_id

    def to_cert_tree(self) -> CertTree:
        if self.kind == "feasible":
            assert self.witness is not None
            return LeafFeasible(self.witness)
        if self.kind == "infeasible":
            return LeafInfeasible(self.box)
        if self.kind == "prune_lb":
            return PruneByLB(self.box)
        if self.kind == "prune_dom":
            assert self.witness is not None
            return PruneByDom(self.box, self.witness)
        if self.kind == "split":
            assert self.left is not None and self.right is not None
            return Split(
                axis=self.axis,
                pivot=self.pivot,
                left_box=self.left.box,
                right_box=self.right.box,
                left=self.left.to_cert_tree(),
                right=self.right.to_cert_tree(),
            )
        raise RuntimeError(f"Cannot export unclosed B&B node in state {self.kind!r}")


def _valid_axis_values(w: Workload, axis: int, r: AxisRange) -> List[int]:
    """Enumerate valid discrete coordinate candidates inside `r` for smart splitting."""
    if r.hi < r.lo:
        return []
    if w.kind == WORKLOAD_REDUCTION:
        if axis in (0, 1):
            return [v for v in ALLOWED_POW2 if r.lo <= v <= r.hi]
        return list(range(r.lo, r.hi + 1))
    if w.kind == WORKLOAD_GEMM:
        if axis in (0, 1, 2):
            start = max(16, ceil_div(r.lo, 16) * 16)
            return list(range(start, r.hi + 1, 16))
        return list(range(r.lo, r.hi + 1))
    # attention
    if axis == 0:
        return [v for v in LEGAL_ATTN_BR if r.lo <= v <= r.hi]
    if axis == 1:
        return [v for v in LEGAL_ATTN_BC if r.lo <= v <= r.hi]
    if axis == 2:
        start = max(16, ceil_div(r.lo, 16) * 16)
        return [v for v in range(start, min(r.hi, w.dim3) + 1, 16) if w.dim3 % v == 0]
    return list(range(r.lo, r.hi + 1))


def _suggest_pivots(w: Workload, axis: int, raw_r: AxisRange, tight_r: AxisRange) -> List[int]:
    """Candidate pivots in `[raw_r.lo, raw_r.hi - 1]` aligned to valid discrete values."""
    vals = _valid_axis_values(w, axis, tight_r)
    if len(vals) < 2:
        if raw_r.lo < raw_r.hi:
            return [(raw_r.lo + raw_r.hi) // 2]
        return []
    cand_set: List[int] = []
    if len(vals) <= 8:
        raw_pivs = vals[:-1]
    else:
        idxs = [
            (len(vals) - 1) // 2,
            len(vals) // 4,
            (3 * len(vals)) // 4,
            0,
            len(vals) - 2,
        ]
        raw_pivs = [vals[i] for i in idxs]
    for p in raw_pivs:
        if raw_r.lo <= p < raw_r.hi and p not in cand_set:
            cand_set.append(p)
    if not cand_set and raw_r.lo < raw_r.hi:
        cand_set.append((raw_r.lo + raw_r.hi) // 2)
    return cand_set


def _choose_split(
    hw: HWContract,
    w: Workload,
    b: SchedBox,
    best: Optional[SchedPoint],
    best_U: Optional[int],
    eps_num: int,
    eps_den: int,
) -> Tuple[int, int]:
    """Prunable-child-aware strong-branching axis & pivot selection over `tight_box(w, b)`.
    Prioritizes splits that immediately close one or both children (via infeasibility,
    LB pruning, or dominance), then maximizes the tighter child lower bound."""
    tb = tight_box(w, b)
    candidates: List[Tuple[Tuple[int, int, int, int], int, int]] = []
    for axis in range(6):
        raw_r = b.get_axis(axis)
        t_r = tb.get_axis(axis)
        if raw_r.lo >= raw_r.hi or t_r.lo >= t_r.hi:
            continue
        for pivot in _suggest_pivots(w, axis, raw_r, t_r):
            left_b = b.set_axis(axis, AxisRange(raw_r.lo, pivot))
            right_b = b.set_axis(axis, AxisRange(pivot + 1, raw_r.hi))

            closed_l = box_all_infeasible(hw, w, left_b)
            lb_l = 10**18 if closed_l else region_lb(hw, w, left_b)
            if not closed_l and best is not None and best_U is not None:
                if (eps_den * best_U <= eps_num * lb_l) or box_dominated_by(hw, w, best, left_b):
                    closed_l = True

            closed_r = box_all_infeasible(hw, w, right_b)
            lb_r = 10**18 if closed_r else region_lb(hw, w, right_b)
            if not closed_r and best is not None and best_U is not None:
                if (eps_den * best_U <= eps_num * lb_r) or box_dominated_by(hw, w, best, right_b):
                    closed_r = True

            closed_cnt = (1 if closed_l else 0) + (1 if closed_r else 0)
            span = t_r.hi - t_r.lo
            if closed_cnt == 2:
                score = (2, 10**18, 10**18, span)
            elif closed_cnt == 1:
                lb_open = lb_r if closed_l else lb_l
                score = (1, lb_open, lb_open, span)
            else:
                score = (0, min(lb_l, lb_r), max(lb_l, lb_r), span)
            candidates.append((score, axis, pivot))
    if not candidates:
        for axis in range(6):
            raw_r = b.get_axis(axis)
            if raw_r.lo < raw_r.hi:
                return axis, (raw_r.lo + raw_r.hi) // 2
        raise RuntimeError(f"Cannot split singleton box {b}")
    candidates.sort(key=lambda t: t[0], reverse=True)
    _, best_axis, best_pivot = candidates[0]
    return best_axis, best_pivot


def _warm_start_incumbent(
    hw: HWContract, w: Workload, domain: SchedBox, max_probes: int = 729
) -> Tuple[Optional[SchedPoint], Optional[int], int]:
    """Fast deterministic heuristic warm-start sampling feasible schedules across the full domain
    followed by deterministic coordinate-descent local polish (strictly uncertified; used only
    to seed a tight initial incumbent upper bound `U`)."""
    axis_vals = [_valid_axis_values(w, i, domain.get_axis(i)) for i in range(6)]
    if any(len(v) == 0 for v in axis_vals):
        return None, None, 0

    sampled_axes: List[List[int]] = []
    for vals in axis_vals:
        if len(vals) <= 3:
            sampled_axes.append(list(reversed(vals)))
        else:
            idxs = [len(vals) - 1, (2 * len(vals)) // 3, len(vals) // 2, 0]
            seen: List[int] = []
            for idx in idxs:
                v = vals[idx]
                if v not in seen:
                    seen.append(v)
                if len(seen) == 3:
                    break
            sampled_axes.append(seen)

    best: Optional[SchedPoint] = None
    best_cost: Optional[int] = None
    probes = 0

    for a0 in sampled_axes[0]:
        for a1 in sampled_axes[1]:
            for a2 in sampled_axes[2]:
                for a3 in sampled_axes[3]:
                    for a4 in sampled_axes[4]:
                        for a5 in sampled_axes[5]:
                            if probes >= max_probes:
                                break
                            probes += 1
                            pt = SchedPoint(a0, a1, a2, a3, a4, a5)
                            if is_feasible(hw, w, pt):
                                c = eval_cost(hw, w, pt)
                                if best_cost is None or c < best_cost:
                                    best = pt
                                    best_cost = c

    # Fast deterministic coordinate-descent polish around best warm-start seed
    improved = True
    while improved and best is not None and best_cost is not None:
        improved = False
        coords = list(best.coords())
        for ax in range(6):
            for v in axis_vals[ax]:
                if v == coords[ax]:
                    continue
                c2 = list(coords)
                c2[ax] = v
                pt = SchedPoint(*c2)
                probes += 1
                if is_feasible(hw, w, pt):
                    c = eval_cost(hw, w, pt)
                    if c < best_cost:
                        best = pt
                        best_cost = c
                        coords = c2
                        improved = True
    return best, best_cost, probes


def _compress_cert_tree(
    hw: HWContract,
    w: Workload,
    cur_box: SchedBox,
    L: int,
    best: SchedPoint,
    best_U: int,
    eps_num: int,
    eps_den: int,
    tree: CertTree,
) -> CertTree:
    """Collapse any `Split` whose box can now be closed directly by `PruneByLB` or `PruneByDom`."""
    if not isinstance(tree, Split):
        return tree
    if L <= region_lb(hw, w, cur_box):
        return PruneByLB(cur_box)
    if box_dominated_by(hw, w, best, cur_box):
        return PruneByDom(cur_box, best)
    new_l = _compress_cert_tree(hw, w, tree.left_box, L, best, best_U, eps_num, eps_den, tree.left)
    new_r = _compress_cert_tree(hw, w, tree.right_box, L, best, best_U, eps_num, eps_den, tree.right)
    return Split(tree.axis, tree.pivot, tree.left_box, tree.right_box, new_l, new_r)


def _probe_box_incumbent(
    hw: HWContract, w: Workload, b: SchedBox, best: Optional[SchedPoint], best_U: Optional[int]
) -> Tuple[Optional[SchedPoint], Optional[int]]:
    """Try corners/midpoint of `b` to tighten incumbent `best` during B&B."""
    vals = [_valid_axis_values(w, i, b.get_axis(i)) for i in range(6)]
    if any(not v for v in vals):
        return best, best_U
    # Probe lo, mid, hi valid tuples
    picks = [
        tuple(v[0] for v in vals),
        tuple(v[-1] for v in vals),
        tuple(v[len(v) // 2] for v in vals),
    ]
    for coords in picks:
        pt = SchedPoint(*coords)
        if is_feasible(hw, w, pt):
            c = eval_cost(hw, w, pt)
            if best_U is None or c < best_U:
                best = pt
                best_U = c
    return best, best_U


def certify_near_optimal(
    hw: HWContract,
    workload: Workload,
    domain: SchedBox,
    eps_num: int = 101,
    eps_den: int = 100,
    timeout_s: float = 10.0,
    max_nodes: int = 20000,
    warm_start: bool = True,
    max_cert_nodes: int = MAX_CERT_NODES,
) -> CertOptResult:
    """Run proof-producing branch-and-bound + dominance pruning to certify
    `eps_den * U <= eps_num * L` with `L > 0` under hard `CertTree` cap `max_cert_nodes` (default 2048).

    On timeout or node/certificate-budget exhaustion, terminates honestly with
    `status="timeout_gap_reported"` and exact achieved `(U, L, U / L)` without claiming certification.
    """
    if eps_den <= 0 or eps_num < eps_den:
        raise ValueError(f"Invalid approximation ratio {eps_num}/{eps_den}; require 0 < eps_den <= eps_num")

    t0 = time.perf_counter()

    # Heuristic warm-start (explicitly tracked separately from certified bounds)
    if warm_start:
        best, best_U, ws_probes = _warm_start_incumbent(hw, workload, domain)
    else:
        best, best_U, ws_probes = None, None, 0
    initial_heuristic_U = best_U

    next_id = 0
    root_lb = region_lb(hw, workload, domain)
    root = _BBNode(domain, root_lb, next_id)
    next_id += 1

    # Min-heap of open nodes ordered by (lb, -volume, node_id)
    heap: List[Tuple[int, int, int, _BBNode]] = []
    heapq.heappush(heap, (root.lb, -domain.volume(), root.node_id, root))

    nodes_explored = 0
    splits_created = 0
    max_splits = max(0, (int(max_cert_nodes) - 1) // 2)
    pruned_lb_min: Optional[int] = None
    timed_out = False
    budget_reason = ""

    while heap:
        # Check whether global min open LB already certifies optimality!
        min_open_lb = heap[0][0]
        if (
            best is not None
            and best_U is not None
            and min_open_lb > 0
            and eps_den * best_U <= eps_num * min_open_lb
        ):
            # Close every remaining open node in the heap (prefer fast prune_lb over prune_dom!)
            while heap:
                _, _, _, node = heapq.heappop(heap)
                if box_all_infeasible(hw, workload, node.box):
                    node.kind = "infeasible"
                elif eps_den * best_U <= eps_num * node.lb:
                    node.kind = "prune_lb"
                    pruned_lb_min = node.lb if pruned_lb_min is None else min(pruned_lb_min, node.lb)
                else:
                    node.kind = "prune_dom"
                    node.witness = best
            break

        # Check timeout or node budget before expanding next node
        if (time.perf_counter() - t0) >= timeout_s:
            timed_out = True
            budget_reason = f"timeout_s={timeout_s} reached"
            break
        if nodes_explored >= max_nodes:
            timed_out = True
            budget_reason = f"max_nodes={max_nodes} reached"
            break

        _, _, _, node = heapq.heappop(heap)
        nodes_explored += 1

        # 1. Sound box infeasibility pruning
        if box_all_infeasible(hw, workload, node.box):
            node.kind = "infeasible"
            continue

        # 2. Tighten incumbent by probing representative points in this box
        best, best_U = _probe_box_incumbent(hw, workload, node.box, best, best_U)

        # 3. Singleton leaf handling (using tightened discrete bounds)
        tb = tight_box(workload, node.box)
        if tb.is_singleton():
            pt = tb.lo_point()
            if is_feasible(hw, workload, pt):
                c = eval_cost(hw, workload, pt)
                if best_U is None or c < best_U:
                    best = pt
                    best_U = c
                node.kind = "feasible"
                node.witness = pt
            else:
                node.kind = "infeasible"
            continue

        # 4. Sound region lower bound pruning within epsilon slack (fastest for Lean kernel!)
        if best is not None and best_U is not None and eps_den * best_U <= eps_num * node.lb:
            node.kind = "prune_lb"
            pruned_lb_min = node.lb if pruned_lb_min is None else min(pruned_lb_min, node.lb)
            continue

        # 5. Sound dominance pruning fallback
        if best is not None and best_U is not None and box_dominated_by(hw, workload, best, node.box):
            node.kind = "prune_dom"
            node.witness = best
            continue

        # Enforce hard MAX_CERT_NODES cap before adding a split (each split adds 2 tree nodes)
        if splits_created >= max_splits:
            heapq.heappush(heap, (node.lb, -node.box.volume(), node.node_id, node))
            timed_out = True
            budget_reason = f"max_cert_nodes={max_cert_nodes} reached"
            break

        # 6. Branch via prunable-child-aware strong-branching complete partition
        axis, pivot = _choose_split(hw, workload, node.box, best, best_U, eps_num, eps_den)
        r = node.box.get_axis(axis)
        left_box = node.box.set_axis(axis, AxisRange(r.lo, pivot))
        right_box = node.box.set_axis(axis, AxisRange(pivot + 1, r.hi))

        left_node = _BBNode(left_box, region_lb(hw, workload, left_box), next_id)
        next_id += 1
        right_node = _BBNode(right_box, region_lb(hw, workload, right_box), next_id)
        next_id += 1

        node.kind = "split"
        node.axis = axis
        node.pivot = pivot
        node.left = left_node
        node.right = right_node
        splits_created += 1

        # Immediately classify trivially infeasible children to avoid extra heap pops
        for child in (left_node, right_node):
            if box_all_infeasible(hw, workload, child.box):
                child.kind = "infeasible"
            else:
                heapq.heappush(heap, (child.lb, -child.box.volume(), child.node_id, child))

    elapsed_s = time.perf_counter() - t0

    # Compute exact global sound lower bound L
    open_lbs = [entry[0] for entry in heap]
    lb_candidates: List[int] = []
    if open_lbs:
        lb_candidates.append(min(open_lbs))
    if pruned_lb_min is not None:
        lb_candidates.append(pruned_lb_min)
    if best_U is not None:
        lb_candidates.append(best_U)
    global_L = min(lb_candidates) if lb_candidates else root_lb

    # Case A: Timed out / node budget exhausted with uncertified gap
    if timed_out:
        ratio = (best_U / global_L) if (best_U is not None and global_L > 0) else None
        return CertOptResult(
            status="timeout_gap_reported",
            certified=False,
            workload_kind=workload.kind,
            best_schedule=best,
            upper_bound_U=best_U,
            lower_bound_L=global_L,
            eps_num=eps_num,
            eps_den=eps_den,
            achieved_ratio=ratio,
            cert_tree=None,
            nodes_explored=nodes_explored,
            leaf_counts={},
            elapsed_s=elapsed_s,
            hw=hw,
            workload=workload,
            domain=domain,
            model_relative_bound={
                "certified_within_model": False,
                "status": "timeout_gap_reported",
                "reason": budget_reason,
                "upper_bound_U_ns": best_U,
                "lower_bound_L_ns": global_L,
                "target_ratio": eps_num / eps_den,
                "achieved_ratio": ratio,
                "open_frontier_nodes": len(heap),
                "claim_scope": "analytical_cost_model_only_NOT_certified",
            },
            heuristic_estimate={
                "warm_start_enabled": warm_start,
                "warm_start_probes": ws_probes,
                "initial_incumbent_U_ns": initial_heuristic_U,
                "is_certified": False,
            },
            physical_measurement={
                "measured": False,
                "hardware_time_ns": None,
                "note": "Analytical branch-and-bound bound only; no physical GPU execution performed.",
            },
        )

    # Case B: Entire domain is provably infeasible (no feasible schedule exists)
    if best is None or best_U is None:
        cert_tree = root.to_cert_tree()
        return CertOptResult(
            status="infeasible",
            certified=False,
            workload_kind=workload.kind,
            best_schedule=None,
            upper_bound_U=None,
            lower_bound_L=global_L,
            eps_num=eps_num,
            eps_den=eps_den,
            achieved_ratio=None,
            cert_tree=cert_tree,
            nodes_explored=nodes_explored,
            leaf_counts=count_tree_nodes(cert_tree),
            elapsed_s=elapsed_s,
            hw=hw,
            workload=workload,
            domain=domain,
            model_relative_bound={
                "certified_within_model": False,
                "status": "infeasible",
                "upper_bound_U_ns": None,
                "lower_bound_L_ns": global_L,
                "claim_scope": "domain_has_no_feasible_schedule",
            },
            heuristic_estimate={
                "warm_start_enabled": warm_start,
                "warm_start_probes": ws_probes,
                "initial_incumbent_U_ns": None,
                "is_certified": False,
            },
            physical_measurement={
                "measured": False,
                "hardware_time_ns": None,
                "note": "Analytical infeasibility check only; no physical GPU execution performed.",
            },
        )

    # Case C: Certified optimal / near-optimal! Export, compress, and verify locally against Python mirror
    raw_tree = root.to_cert_tree()
    cert_tree = _compress_cert_tree(hw, workload, domain, global_L, best, best_U, eps_num, eps_den, raw_tree)
    assert global_L > 0, f"Expected L > 0, got {global_L}"
    assert eps_den * best_U <= eps_num * global_L, (
        f"Gap invariant violated: {eps_den} * {best_U} > {eps_num} * {global_L}"
    )
    assert verify_cert(hw, workload, domain, best, global_L, eps_num, eps_den, cert_tree), (
        "Internal error: emitted certificate failed Python mirror verifier!"
    )

    leaf_counts = count_tree_nodes(cert_tree)
    ratio = best_U / global_L

    return CertOptResult(
        status="certified",
        certified=True,
        workload_kind=workload.kind,
        best_schedule=best,
        upper_bound_U=best_U,
        lower_bound_L=global_L,
        eps_num=eps_num,
        eps_den=eps_den,
        achieved_ratio=ratio,
        cert_tree=cert_tree,
        nodes_explored=nodes_explored,
        leaf_counts=leaf_counts,
        elapsed_s=elapsed_s,
        hw=hw,
        workload=workload,
        domain=domain,
        model_relative_bound={
            "certified_within_model": True,
            "upper_bound_U_ns": best_U,
            "lower_bound_L_ns": global_L,
            "eps_num": eps_num,
            "eps_den": eps_den,
            "target_ratio": eps_num / eps_den,
            "achieved_ratio": ratio,
            "inequality_checked": f"{eps_den} * {best_U} <= {eps_num} * {global_L}",
            "claim_scope": "exact_analytical_cost_model_over_declared_domain",
        },
        heuristic_estimate={
            "warm_start_enabled": warm_start,
            "warm_start_probes": ws_probes,
            "initial_incumbent_U_ns": initial_heuristic_U,
            "is_certified": False,
        },
        physical_measurement={
            "measured": False,
            "hardware_time_ns": None,
            "note": "Analytical model-relative certificate only; physical wall-clock timing must be measured separately.",
        },
    )


# =============================================================================
# 6. Lean 4 Certificate Exporter & Independent Kernel Verifier
# =============================================================================

@dataclass
class LeanVerifyResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float
    lean_source: str


def export_lean_certificate_from_parts(
    hw: HWContract,
    workload: Workload,
    domain: SchedBox,
    best: SchedPoint,
    L: int,
    eps_num: int,
    eps_den: int,
    tree: CertTree,
    theorem_name: str,
) -> str:
    """Generate a standalone Lean 4 certificate file verifiable by `lake env lean`
    via kernel reduction (`by decide`) and `verifyCert_sound`."""
    safe_ns = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in theorem_name)
    return (
        "import Bean.Verified.CertifiedOpt\n\n"
        "open Bean.Verified.CertifiedOpt\n\n"
        f"namespace Bean.Cert.{safe_ns}\n\n"
        f"def hw : HWContract := {hw.to_lean()}\n"
        f"def wl : Workload := {workload.to_lean()}\n"
        f"def dom : SchedBox := {domain.to_lean()}\n"
        f"def best : SchedPoint := {best.to_lean()}\n"
        f"def L : Nat := {L}\n"
        f"def epsNum : Nat := {eps_num}\n"
        f"def epsDen : Nat := {eps_den}\n\n"
        f"def tree : CertTree :=\n  {tree.to_lean()}\n\n"
        f"theorem {safe_ns}_cert :\n"
        "    verifyCert hw wl dom best L epsNum epsDen tree = true := by\n"
        "  decide\n\n"
        f"theorem {safe_ns}_near_optimal :\n"
        "    L > 0 ∧\n"
        "    isFeasible hw wl best = true ∧\n"
        "    epsDen * evalCost hw wl best ≤ epsNum * L ∧\n"
        "    ∀ s, inBox s dom = true → isFeasible hw wl s = true →\n"
        "      epsDen * evalCost hw wl best ≤ epsNum * evalCost hw wl s :=\n"
        f"  verifyCert_sound hw wl dom best L epsNum epsDen tree {safe_ns}_cert\n\n"
        f"end Bean.Cert.{safe_ns}\n"
    )


def export_lean_certificate(result: CertOptResult, theorem_name: str) -> str:
    """Export a certified `CertOptResult` to a standalone Lean 4 proof certificate."""
    if not result.certified or result.best_schedule is None or result.cert_tree is None:
        raise ValueError(
            f"Cannot export certified Lean proof for uncertified result (status={result.status!r})"
        )
    return export_lean_certificate_from_parts(
        hw=result.hw,
        workload=result.workload,
        domain=result.domain,
        best=result.best_schedule,
        L=result.lower_bound_L,
        eps_num=result.eps_num,
        eps_den=result.eps_den,
        tree=result.cert_tree,
        theorem_name=theorem_name,
    )


def _default_lean_dir() -> Path:
    from bean_lean_runner import find_lean_dir
    return find_lean_dir(__file__)


def verify_lean_source(
    lean_source: str,
    lean_dir: Optional[Union[str, Path]] = None,
    timeout_s: float = 120.0,
) -> LeanVerifyResult:
    """Independently verify a Lean 4 certificate source string inside `tempfile.TemporaryDirectory()`."""
    from bean_lean_runner import run_lean

    ldir = Path(lean_dir) if lean_dir is not None else _default_lean_dir()

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="bean_cert_opt_") as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "cert.lean")
        with open(tmp_path, "w", encoding="utf-8") as tf:
            tf.write(lean_source)
        pr = run_lean([tmp_path], ldir, timeout_s=timeout_s)
        elapsed_s = time.perf_counter() - t0
        return LeanVerifyResult(
            ok=(pr.returncode == 0),
            returncode=pr.returncode,
            stdout=pr.stdout,
            stderr=pr.stderr,
            elapsed_s=elapsed_s,
            lean_source=lean_source,
        )


def verify_lean_certificate(
    result: CertOptResult,
    theorem_name: str,
    lean_dir: Optional[Union[str, Path]] = None,
    timeout_s: float = 120.0,
) -> LeanVerifyResult:
    """Export `result` to a temporary `.lean` file and independently verify it with `lake env lean`."""
    lean_src = export_lean_certificate(result, theorem_name)
    return verify_lean_source(lean_src, lean_dir=lean_dir, timeout_s=timeout_s)


def _build_workload_and_domain(
    workload_or_kind: Union[str, Workload],
    hw: HWContract,
    dims: Optional[Dict[str, int]] = None,
    domain: Optional[SchedBox] = None,
    mega_envelope: Optional[Any] = None,
) -> Tuple[HWContract, Workload, SchedBox]:
    """Resolve `(hw, workload, domain)` from a workload kind string or `Workload` instance."""
    if mega_envelope is not None:
        env_thr = max(hw.warp_size, int(mega_envelope.block_threads))
        env_warps = max(1, env_thr // max(1, hw.warp_size))
        hw = replace(
            hw,
            max_threads_per_cta=min(hw.max_threads_per_cta, env_thr),
            max_warps_per_cta=min(hw.max_warps_per_cta, env_warps),
            max_smem_per_block=min(hw.max_smem_per_block, int(mega_envelope.max_smem_bytes)),
            max_regs_per_thread=min(hw.max_regs_per_thread, int(mega_envelope.max_regs)),
        )
    d = dims or {}
    if isinstance(workload_or_kind, Workload):
        wl = workload_or_kind
        if domain is not None:
            dom = domain
        elif wl.kind == WORKLOAD_REDUCTION:
            dom = default_reduction_domain()
            if wl.fp8_elems_per_16b > 8:
                dom = replace(dom, r0=AxisRange(1, 16))
        elif wl.kind == WORKLOAD_GEMM:
            dom = default_gemm_domain()
        else:
            dom = default_attention_domain(head_dim=max(16, wl.dim3))
    elif workload_or_kind == "reduction":
        wl = reduction_workload(rows=int(d.get("rows", 1)), cols=int(d.get("cols", 1024 * 1024)))
        dom = domain if domain is not None else default_reduction_domain()
    elif workload_or_kind == "gemm":
        wl = gemm_workload(m=int(d.get("M", 2048)), n=int(d.get("N", 2048)), k=int(d.get("K", 2048)))
        dom = domain if domain is not None else default_gemm_domain()
    elif workload_or_kind == "attention":
        hd = int(d.get("D", 64))
        wl = attention_workload(
            batch_heads=int(d.get("BH", 32)),
            seq_q=int(d.get("N", 1024)),
            seq_kv=int(d.get("M", 1024)),
            head_dim=hd,
        )
        dom = domain if domain is not None else default_attention_domain(head_dim=hd)
    else:
        raise ValueError(
            f"Unsupported workload_kind {workload_or_kind!r}; expected reduction|gemm|attention or Workload"
        )

    if mega_envelope is not None:
        if wl.kind == WORKLOAD_REDUCTION:
            thr = int(mega_envelope.block_threads)
            dom = replace(dom, r1=AxisRange(thr, thr))
        elif wl.kind == WORKLOAD_GEMM:
            env_warps = max(1, int(mega_envelope.block_threads) // max(1, hw.warp_size))
            dom = replace(dom, r4=AxisRange(env_warps, env_warps))
        elif wl.kind == WORKLOAD_ATTENTION:
            env_warps = max(1, int(mega_envelope.block_threads) // max(1, hw.warp_size))
            dom = replace(dom, r3=AxisRange(env_warps, env_warps))
    return hw, wl, dom


def certify_workload_near_optimal(
    workload_kind: Union[str, Workload],
    hw_name: str = "rtx3090",
    dims: Optional[Dict[str, int]] = None,
    eps_num: int = 1,
    eps_den: int = 1,
    verify_lean: bool = False,
    timeout_s: float = 10.0,
    mega_envelope: Optional[Any] = None,
    domain: Optional[SchedBox] = None,
    max_cert_nodes: int = MAX_CERT_NODES,
) -> Dict[str, Any]:
    """Run proof-producing `CertifiedOpt v2` search (exact `1.00x` by default; `eps_num=101, eps_den=100`
    supported for backward compatibility) and optional Lean 4 kernel verification.

    When `mega_envelope` (`MegaEnvelope`) is supplied, constrains the hardware contract
    and schedule search domain to match the uniform megakernel CTA geometry, SMEM ceiling,
    and register budget (`block_threads`, `max_smem_bytes`, `max_regs`).
    """
    hw0 = resolve_hw_contract(hw_name)
    hw, wl, dom = _build_workload_and_domain(
        workload_kind, hw0, dims=dims, domain=domain, mega_envelope=mega_envelope
    )
    res = certify_near_optimal(
        hw,
        wl,
        dom,
        eps_num=eps_num,
        eps_den=eps_den,
        timeout_s=timeout_s,
        max_cert_nodes=max_cert_nodes,
    )
    lean_ok: Optional[bool] = None
    lean_elapsed_s: Optional[float] = None
    if verify_lean and res.certified:
        lv = verify_lean_certificate(res, f"cert_{wl.kind}")
        lean_ok = lv.ok
        lean_elapsed_s = lv.elapsed_s
    return {
        "status": res.status,
        "certified": res.certified,
        "lean_verified": lean_ok,
        "lean_elapsed_s": lean_elapsed_s,
        "upper_bound_U": res.upper_bound_U,
        "lower_bound_L": res.lower_bound_L,
        "eps_num": eps_num,
        "eps_den": eps_den,
        "achieved_ratio": res.achieved_ratio,
        "nodes_explored": res.nodes_explored,
        "tree_nodes": res.leaf_counts.get("total", 0),
        "best_schedule": res.best_schedule,
        "evidence_kind": "certified_model_bound" if res.certified else "analytical_estimate",
        "result": res,
    }


def certify_schedule_ir_exact_1x(
    workload_kind: Union[str, Workload],
    hw_name: str = "rtx3090",
    dims: Optional[Dict[str, int]] = None,
    *,
    domain: Optional[SchedBox] = None,
    verify_lean: bool = True,
    timeout_s: float = 10.0,
    max_cert_nodes: int = MAX_CERT_NODES,
    mega_envelope: Optional[Any] = None,
) -> Dict[str, Any]:
    """Certify exact `1.00x` (`eps_num=1, eps_den=1`) ScheduleIR optimality in Lean 4."""
    return certify_workload_near_optimal(
        workload_kind=workload_kind,
        hw_name=hw_name,
        dims=dims,
        eps_num=1,
        eps_den=1,
        verify_lean=verify_lean,
        timeout_s=timeout_s,
        mega_envelope=mega_envelope,
        domain=domain,
        max_cert_nodes=max_cert_nodes,
    )


# =============================================================================
# 7. Certified Top-k Prune-and-Measure (`verifyTopKCert_sound`, Bean v0.5)
# =============================================================================

def export_lean_topk_certificate(
    hw: HWContract,
    workload: Workload,
    domain: SchedBox,
    top_k: List[SchedPoint],
    kth_cost: int,
    tree: CertTree,
    theorem_name: str,
) -> str:
    """Generate a standalone Lean 4 Top-k Prune-and-Measure proof certificate checked via
    `by decide` and `Bean.Verified.CertifiedOpt.verifyTopKCert_sound`."""
    safe_ns = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in theorem_name)
    topk_lean = "[" + ", ".join(c.to_lean() for c in top_k) + "]"
    return (
        "import Bean.Verified.CertifiedOpt\n\n"
        "open Bean.Verified.CertifiedOpt\n\n"
        f"namespace Bean.CertTopK.{safe_ns}\n\n"
        f"def hw : HWContract := {hw.to_lean()}\n"
        f"def wl : Workload := {workload.to_lean()}\n"
        f"def dom : SchedBox := {domain.to_lean()}\n"
        f"def topK : List SchedPoint := {topk_lean}\n"
        f"def kthCost : Nat := {kth_cost}\n\n"
        f"def tree : CertTree :=\n  {tree.to_lean()}\n\n"
        f"theorem {safe_ns}_topk_cert :\n"
        "    verifyTopKCert hw wl dom topK kthCost tree = true := by\n"
        "  decide\n\n"
        f"theorem {safe_ns}_topk_sound :\n"
        "    (∀ c ∈ topK, inBox c dom = true ∧ isFeasible hw wl c = true ∧ evalCost hw wl c ≤ kthCost) ∧\n"
        "    (∀ s, inBox s dom = true → isFeasible hw wl s = true → s ∉ topK →\n"
        "      kthCost ≤ evalCost hw wl s) :=\n"
        f"  verifyTopKCert_sound hw wl dom topK kthCost tree {safe_ns}_topk_cert\n\n"
        f"end Bean.CertTopK.{safe_ns}\n"
    )


def _compress_topk_tree(
    hw: HWContract,
    w: Workload,
    cur_box: SchedBox,
    kth_cost: int,
    tree: CertTree,
) -> CertTree:
    if not isinstance(tree, Split):
        return tree
    if kth_cost <= region_lb(hw, w, cur_box):
        return PruneByLB(cur_box)
    new_l = _compress_topk_tree(hw, w, tree.left_box, kth_cost, tree.left)
    new_r = _compress_topk_tree(hw, w, tree.right_box, kth_cost, tree.right)
    return Split(tree.axis, tree.pivot, tree.left_box, tree.right_box, new_l, new_r)


def certify_topk_schedules(
    workload: Union[str, Workload],
    hw_name: str = "rtx3090",
    *,
    k: int = 8,
    dims: Optional[Dict[str, int]] = None,
    domain: Optional[SchedBox] = None,
    verify_lean: bool = True,
    timeout_s: float = 10.0,
    max_cert_nodes: int = MAX_CERT_NODES,
    mega_envelope: Optional[Any] = None,
) -> Dict[str, Any]:
    """Prune the discrete schedule lattice down to a mathematically certified top-`k` set
    under hard `CertTree` cap `max_cert_nodes` (default `MAX_CERT_NODES = 2048`), optionally
    checked by Lean 4's kernel via `Bean.Verified.CertifiedOpt.verifyTopKCert_sound`."""
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    t0 = time.perf_counter()
    hw0 = resolve_hw_contract(hw_name)
    hw, wl, dom = _build_workload_and_domain(
        workload, hw0, dims=dims, domain=domain, mega_envelope=mega_envelope
    )

    # Maintain top-k distinct feasible points as sorted list of (cost, coords, SchedPoint)
    topk_map: Dict[Tuple[int, int, int, int, int, int], Tuple[int, SchedPoint]] = {}

    def _consider(pt: SchedPoint) -> None:
        if not in_box(pt, dom) or not is_feasible(hw, wl, pt):
            return
        key = pt.coords()
        if key in topk_map:
            return
        c = eval_cost(hw, wl, pt)
        if len(topk_map) < k:
            topk_map[key] = (c, pt)
            return
        worst_key = max(topk_map.keys(), key=lambda kk: (topk_map[kk][0], kk))
        if (c, key) < (topk_map[worst_key][0], worst_key):
            del topk_map[worst_key]
            topk_map[key] = (c, pt)

    def _kth_cost() -> Optional[int]:
        if len(topk_map) < k:
            return None
        return max(v[0] for v in topk_map.values())

    def _best_cost() -> Optional[int]:
        if not topk_map:
            return None
        return min(v[0] for v in topk_map.values())

    # Warm-start top-k via sampling + coordinate neighborhood around best seed
    ws_best, _, _ = _warm_start_incumbent(hw, wl, dom)
    axis_vals = [_valid_axis_values(wl, i, dom.get_axis(i)) for i in range(6)]
    if ws_best is not None:
        _consider(ws_best)
        base_coords = list(ws_best.coords())
        for ax in range(6):
            for v in axis_vals[ax]:
                c2 = list(base_coords)
                c2[ax] = v
                _consider(SchedPoint(*c2))

    next_id = 0
    root_lb = region_lb(hw, wl, dom)
    root = _BBNode(dom, root_lb, next_id)
    next_id += 1

    heap: List[Tuple[int, int, int, _BBNode]] = []
    heapq.heappush(heap, (root.lb, -dom.volume(), root.node_id, root))

    nodes_explored = 0
    splits_created = 0
    max_splits = max(0, (int(max_cert_nodes) - 1) // 2)
    timed_out = False
    budget_reason = ""

    while heap:
        kc = _kth_cost()
        if kc is not None and heap[0][0] >= kc:
            while heap:
                _, _, _, node = heapq.heappop(heap)
                if box_all_infeasible(hw, wl, node.box):
                    node.kind = "infeasible"
                else:
                    node.kind = "prune_lb"
            break

        if (time.perf_counter() - t0) >= timeout_s:
            timed_out = True
            budget_reason = f"timeout_s={timeout_s} reached"
            break

        _, _, _, node = heapq.heappop(heap)
        nodes_explored += 1

        if box_all_infeasible(hw, wl, node.box):
            node.kind = "infeasible"
            continue

        # Probe representative points inside box to populate top-k
        bvals = [_valid_axis_values(wl, i, tight_box(wl, node.box).get_axis(i)) for i in range(6)]
        if all(bvals):
            for coords in (
                tuple(v[0] for v in bvals),
                tuple(v[-1] for v in bvals),
                tuple(v[len(v) // 2] for v in bvals),
            ):
                _consider(SchedPoint(*coords))

        tb = tight_box(wl, node.box)
        if tb.is_singleton():
            pt = tb.lo_point()
            if is_feasible(hw, wl, pt):
                _consider(pt)
                node.kind = "feasible"
                node.witness = pt
            else:
                node.kind = "infeasible"
            continue

        kc = _kth_cost()
        if kc is not None and node.lb >= kc:
            node.kind = "prune_lb"
            continue

        if splits_created >= max_splits:
            heapq.heappush(heap, (node.lb, -node.box.volume(), node.node_id, node))
            timed_out = True
            budget_reason = f"max_cert_nodes={max_cert_nodes} reached"
            break

        # Choose split minimizing remaining open frontier relative to kth_cost (or best_cost)
        ref_pt = min(topk_map.values(), key=lambda x: x[0])[1] if topk_map else None
        ref_cost = kc if kc is not None else _best_cost()
        axis, pivot = _choose_split(hw, wl, node.box, ref_pt, ref_cost, 1, 1)
        r = node.box.get_axis(axis)
        left_box = node.box.set_axis(axis, AxisRange(r.lo, pivot))
        right_box = node.box.set_axis(axis, AxisRange(pivot + 1, r.hi))

        left_node = _BBNode(left_box, region_lb(hw, wl, left_box), next_id)
        next_id += 1
        right_node = _BBNode(right_box, region_lb(hw, wl, right_box), next_id)
        next_id += 1

        node.kind = "split"
        node.axis = axis
        node.pivot = pivot
        node.left = left_node
        node.right = right_node
        splits_created += 1

        for child in (left_node, right_node):
            if box_all_infeasible(hw, wl, child.box):
                child.kind = "infeasible"
            else:
                heapq.heappush(heap, (child.lb, -child.box.volume(), child.node_id, child))

    elapsed_s = time.perf_counter() - t0
    sorted_items = sorted(topk_map.values(), key=lambda x: (x[0], x[1].coords()))
    top_k_pts = [pt for _, pt in sorted_items]
    top_k_costs = [c for c, _ in sorted_items]
    best_ub = top_k_costs[0] if top_k_costs else None
    kth_cost = top_k_costs[-1] if top_k_costs else 0
    open_min_lb = min((e[0] for e in heap), default=(kth_cost if kth_cost > 0 else root_lb))
    best_lb = min(open_min_lb, best_ub) if best_ub is not None else open_min_lb

    if timed_out:
        ratio = (best_ub / best_lb) if (best_ub is not None and best_lb > 0) else None
        return {
            "status": "timeout_gap_reported",
            "certified": False,
            "lean_verified": False,
            "lean_elapsed_s": None,
            "reason": budget_reason,
            "k": k,
            "top_k": top_k_pts,
            "top_k_costs": top_k_costs,
            "best_schedule": top_k_pts[0] if top_k_pts else None,
            "best_cost": best_ub,
            "kth_cost": kth_cost,
            "lower_bound_L": best_lb,
            "upper_bound_U": best_ub,
            "achieved_ratio": ratio,
            "nodes_explored": nodes_explored,
            "tree_nodes": 2 * splits_created + 1,
            "elapsed_s": elapsed_s,
            "hw": hw,
            "workload": wl,
            "domain": dom,
            "cert_tree": None,
        }

    if not top_k_pts:
        return {
            "status": "infeasible",
            "certified": False,
            "lean_verified": False,
            "lean_elapsed_s": None,
            "k": k,
            "top_k": [],
            "top_k_costs": [],
            "best_schedule": None,
            "best_cost": None,
            "kth_cost": 0,
            "lower_bound_L": root_lb,
            "upper_bound_U": None,
            "achieved_ratio": None,
            "nodes_explored": nodes_explored,
            "tree_nodes": 0,
            "elapsed_s": elapsed_s,
            "hw": hw,
            "workload": wl,
            "domain": dom,
            "cert_tree": None,
        }

    raw_tree = root.to_cert_tree()
    cert_tree = _compress_topk_tree(hw, wl, dom, kth_cost, raw_tree)
    assert verify_topk_cert(hw, wl, dom, top_k_pts, kth_cost, cert_tree), (
        "Internal error: emitted Top-k certificate failed Python mirror verifier!"
    )
    leaf_counts = count_tree_nodes(cert_tree)

    lean_ok: Optional[bool] = None
    lean_elapsed_s: Optional[float] = None
    if verify_lean:
        lean_src = export_lean_topk_certificate(
            hw, wl, dom, top_k_pts, kth_cost, cert_tree, f"topk_{wl.kind}_k{k}"
        )
        lv = verify_lean_source(lean_src)
        lean_ok = lv.ok
        lean_elapsed_s = lv.elapsed_s

    return {
        "status": "certified",
        "certified": True,
        "lean_verified": bool(lean_ok) if verify_lean else None,
        "lean_elapsed_s": lean_elapsed_s,
        "k": k,
        "top_k": top_k_pts,
        "top_k_costs": top_k_costs,
        "best_schedule": top_k_pts[0],
        "best_cost": best_ub,
        "kth_cost": kth_cost,
        "lower_bound_L": best_ub,
        "upper_bound_U": best_ub,
        "achieved_ratio": 1.0,
        "nodes_explored": nodes_explored,
        "tree_nodes": leaf_counts["total"],
        "leaf_counts": leaf_counts,
        "elapsed_s": elapsed_s,
        "hw": hw,
        "workload": wl,
        "domain": dom,
        "cert_tree": cert_tree,
    }


# =============================================================================
# 8. Exact 1.00x MegaGraph Fusion-Cut Optimality (`Bean.Verified.MegaOpt`)
# =============================================================================

@dataclass(frozen=True)
class MegaOptGraph:
    num_nodes: int
    edges: Tuple[Tuple[int, int], ...]
    is_extern: Tuple[bool, ...]
    smem_bytes: Tuple[int, ...]
    reg_est: Tuple[int, ...]
    output_bytes: Tuple[int, ...]

    def to_lean(self) -> str:
        edges_s = "[" + ", ".join(f"({u}, {v})" for u, v in self.edges) + "]"
        ext_s = "[" + ", ".join("true" if b else "false" for b in self.is_extern) + "]"
        sm_s = "[" + ", ".join(str(int(x)) for x in self.smem_bytes) + "]"
        rg_s = "[" + ", ".join(str(int(x)) for x in self.reg_est) + "]"
        ob_s = "[" + ", ".join(str(int(x)) for x in self.output_bytes) + "]"
        return (
            "{ "
            f"numNodes := {self.num_nodes}, "
            f"edges := {edges_s}, "
            f"isExtern := {ext_s}, "
            f"smemBytes := {sm_s}, "
            f"regEst := {rg_s}, "
            f"outputBytes := {ob_s}"
            " }"
        )


@dataclass(frozen=True)
class MegaCostParams:
    hbm_byte_weight: int
    kernel_launch_penalty: int
    persistent_barrier_penalty: int
    smem_cap_bytes: int
    reg_cap: int

    def to_lean(self) -> str:
        return (
            "{ "
            f"hbmByteWeight := {self.hbm_byte_weight}, "
            f"kernelLaunchPenalty := {self.kernel_launch_penalty}, "
            f"persistentBarrierPenalty := {self.persistent_barrier_penalty}, "
            f"smemCapBytes := {self.smem_cap_bytes}, "
            f"regCap := {self.reg_cap}"
            " }"
        )


@dataclass(frozen=True)
class MegaPartition:
    seg_of: Tuple[int, ...]
    num_segs: int

    def to_lean(self) -> str:
        seg_s = "[" + ", ".join(str(int(s)) for s in self.seg_of) + "]"
        return f"{{ segOf := {seg_s}, numSegs := {self.num_segs} }}"


@dataclass(frozen=True)
class MegaLeafPrune:
    def to_lean(self) -> str:
        return "MegaCertTree.leafPrune"


@dataclass(frozen=True)
class MegaLeafInfeasible:
    def to_lean(self) -> str:
        return "MegaCertTree.leafInfeasible"


@dataclass(frozen=True)
class MegaLeafComplete:
    def to_lean(self) -> str:
        return "MegaCertTree.leafComplete"


@dataclass(frozen=True)
class MegaBranch:
    cutoff: int
    children: Tuple["MegaCertTree", ...]

    def to_lean(self) -> str:
        ch_s = "[" + ", ".join(c.to_lean() for c in self.children) + "]"
        return f"MegaCertTree.branch {self.cutoff} {ch_s}"


MegaCertTree = Union[MegaLeafPrune, MegaLeafInfeasible, MegaLeafComplete, MegaBranch]


def _mega_get_nat(xs: Sequence[int], i: int) -> int:
    return xs[i] if 0 <= i < len(xs) else 0


def _mega_get_bool(xs: Sequence[bool], i: int) -> bool:
    return bool(xs[i]) if 0 <= i < len(xs) else False


def mega_seg_smem(g: MegaOptGraph, seg_of: Sequence[int], s: int) -> int:
    return sum(_mega_get_nat(g.smem_bytes, i) for i in range(len(seg_of)) if _mega_get_nat(seg_of, i) == s)


def mega_seg_max_reg(g: MegaOptGraph, seg_of: Sequence[int], s: int) -> int:
    acc = 0
    for i in range(len(seg_of)):
        if _mega_get_nat(seg_of, i) == s:
            r = _mega_get_nat(g.reg_est, i)
            if r > acc:
                acc = r
    return acc


def mega_extern_isolated(g: MegaOptGraph, seg_of: Sequence[int]) -> bool:
    for u in range(g.num_nodes):
        if _mega_get_bool(g.is_extern, u):
            su = _mega_get_nat(seg_of, u)
            for v in range(g.num_nodes):
                if u != v and su == _mega_get_nat(seg_of, v):
                    return False
    return True


def valid_mega_partition(g: MegaOptGraph, params: MegaCostParams, p: MegaPartition) -> bool:
    if g.num_nodes > 64 or len(p.seg_of) != g.num_nodes:
        return False
    if g.num_nodes == 0:
        if p.num_segs != 0:
            return False
    else:
        if not (0 < p.num_segs <= g.num_nodes):
            return False
    if any(s >= p.num_segs or s < 0 for s in p.seg_of):
        return False
    for u, v in g.edges:
        if _mega_get_nat(p.seg_of, u) > _mega_get_nat(p.seg_of, v):
            return False
    if not mega_extern_isolated(g, p.seg_of):
        return False
    for s in range(p.num_segs):
        if mega_seg_smem(g, p.seg_of, s) > params.smem_cap_bytes:
            return False
        if mega_seg_max_reg(g, p.seg_of, s) > params.reg_cap:
            return False
    return True


def mega_seg_launch_cost(params: MegaCostParams, num_segs: int) -> int:
    if num_segs <= 0:
        return 0
    return num_segs * params.kernel_launch_penalty + (num_segs - 1) * params.persistent_barrier_penalty


def eval_mega_cost(g: MegaOptGraph, params: MegaCostParams, p: MegaPartition) -> int:
    cut_cost = 0
    for u, v in g.edges:
        if _mega_get_nat(p.seg_of, u) < _mega_get_nat(p.seg_of, v):
            cut_cost += params.hbm_byte_weight * 2 * _mega_get_nat(g.output_bytes, u)
    return cut_cost + mega_seg_launch_cost(params, p.num_segs)


def mega_max_seg_plus1(pi: Sequence[int]) -> int:
    return max((s + 1 for s in pi), default=0)


def mega_min_complete_segs(g: MegaOptGraph, pi: Sequence[int]) -> int:
    if g.num_nodes == 0:
        return 0
    return max(1, mega_max_seg_plus1(pi))


def mega_min_segs_lb(g: MegaOptGraph, pi: Sequence[int]) -> int:
    base = 0 if g.num_nodes == 0 else 1
    uniq = len(set(pi))
    rem_ext = sum(1 for i in range(len(pi), g.num_nodes) if _mega_get_bool(g.is_extern, i))
    return max(base, mega_max_seg_plus1(pi), uniq + rem_ext)


def mega_total_cut_lb(g: MegaOptGraph, params: MegaCostParams, pi: Sequence[int]) -> int:
    n_pi = len(pi)
    total = 0
    for u, v in g.edges:
        committed = (u < n_pi and v < n_pi and _mega_get_nat(pi, u) < _mega_get_nat(pi, v))
        unavoidable = (
            u < g.num_nodes
            and v < g.num_nodes
            and u != v
            and (_mega_get_bool(g.is_extern, u) or _mega_get_bool(g.is_extern, v))
        )
        if committed or unavoidable:
            total += params.hbm_byte_weight * 2 * _mega_get_nat(g.output_bytes, u)
    return total


def mega_lower_bound(g: MegaOptGraph, params: MegaCostParams, pi: Sequence[int]) -> int:
    return mega_total_cut_lb(g, params, pi) + mega_seg_launch_cost(params, mega_min_segs_lb(g, pi))


def mega_lower_bound_with_min_segs(
    g: MegaOptGraph, params: MegaCostParams, pi: Sequence[int], min_segs_floor: int
) -> int:
    return mega_total_cut_lb(g, params, pi) + mega_seg_launch_cost(
        params, max(mega_min_segs_lb(g, pi), min_segs_floor)
    )


def mega_partial_infeasible(g: MegaOptGraph, params: MegaCostParams, pi: Sequence[int]) -> bool:
    if g.num_nodes > 64 or len(pi) > g.num_nodes:
        return True
    if any(s >= g.num_nodes or s < 0 for s in pi):
        return True
    n_pi = len(pi)
    for u, v in g.edges:
        if u < n_pi and v < n_pi and pi[v] < pi[u]:
            return True
    for u in range(n_pi):
        if _mega_get_bool(g.is_extern, u):
            for v in range(n_pi):
                if u != v and pi[u] == pi[v]:
                    return True
    for s in set(pi):
        if mega_seg_smem(g, pi, s) > params.smem_cap_bytes:
            return True
        if mega_seg_max_reg(g, pi, s) > params.reg_cap:
            return True
    return False


def verify_mega_tree(
    g: MegaOptGraph,
    params: MegaCostParams,
    best: MegaPartition,
    eps_num: int,
    eps_den: int,
    pi: Tuple[int, ...],
    tree: MegaCertTree,
) -> bool:
    best_cost = eval_mega_cost(g, params, best)
    if isinstance(tree, MegaLeafPrune):
        return eps_den * best_cost <= eps_num * mega_lower_bound(g, params, pi)
    if isinstance(tree, MegaLeafInfeasible):
        return mega_partial_infeasible(g, params, pi)
    if isinstance(tree, MegaLeafComplete):
        if len(pi) != g.num_nodes:
            return False
        p_min = MegaPartition(pi, mega_min_complete_segs(g, pi))
        return (not valid_mega_partition(g, params, p_min)) or (
            eps_den * best_cost <= eps_num * eval_mega_cost(g, params, p_min)
        )
    if isinstance(tree, MegaBranch):
        if not (len(pi) < g.num_nodes and len(tree.children) == tree.cutoff):
            return False
        tail_ok = (tree.cutoff >= g.num_nodes) or (
            eps_den * best_cost <= eps_num * mega_lower_bound_with_min_segs(g, params, pi, tree.cutoff + 1)
        )
        if not tail_ok:
            return False
        return all(
            verify_mega_tree(g, params, best, eps_num, eps_den, pi + (idx,), ch)
            for idx, ch in enumerate(tree.children)
        )
    return False


def verify_mega_cert(
    g: MegaOptGraph,
    params: MegaCostParams,
    best: MegaPartition,
    eps_num: int,
    eps_den: int,
    tree: MegaCertTree,
) -> bool:
    return (
        eps_den > 0
        and eps_den <= eps_num
        and valid_mega_partition(g, params, best)
        and verify_mega_tree(g, params, best, eps_num, eps_den, (), tree)
    )


def count_mega_tree_nodes(tree: MegaCertTree) -> int:
    if isinstance(tree, MegaBranch):
        return 1 + sum(count_mega_tree_nodes(c) for c in tree.children)
    return 1


def export_lean_mega_certificate(
    g: MegaOptGraph,
    params: MegaCostParams,
    best: MegaPartition,
    eps_num: int,
    eps_den: int,
    tree: MegaCertTree,
    theorem_name: str,
) -> str:
    """Generate a standalone Lean 4 MegaGraph fusion-cut optimality certificate checked via
    `by decide` and `Bean.Verified.MegaOpt.verifyMegaCert_sound`."""
    safe_ns = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in theorem_name)
    return (
        "import Bean.Verified.MegaOpt\n\n"
        "open Bean.Verified.MegaOpt\n\n"
        f"namespace Bean.CertMega.{safe_ns}\n\n"
        f"def g : MegaOptGraph := {g.to_lean()}\n"
        f"def params : MegaCostParams := {params.to_lean()}\n"
        f"def best : MegaPartition := {best.to_lean()}\n"
        f"def epsNum : Nat := {eps_num}\n"
        f"def epsDen : Nat := {eps_den}\n\n"
        f"def tree : MegaCertTree :=\n  {tree.to_lean()}\n\n"
        f"theorem {safe_ns}_mega_cert :\n"
        "    verifyMegaCert g params best epsNum epsDen tree = true := by\n"
        "  decide\n\n"
        f"theorem {safe_ns}_mega_optimal :\n"
        "    ValidPartition g params best = true ∧\n"
        "    ∀ p, ValidPartition g params p = true →\n"
        "      epsDen * evalMegaCost g params best ≤ epsNum * evalMegaCost g params p :=\n"
        f"  verifyMegaCert_sound g params best epsNum epsDen tree {safe_ns}_mega_cert\n\n"
        f"end Bean.CertMega.{safe_ns}\n"
    )


def _greedy_mega_candidates(g: MegaOptGraph, params: MegaCostParams) -> List[MegaPartition]:
    """Generate fast valid candidate partitions (1-seg fused, SMEM-greedy, extern-slot, all-singleton)."""
    n = g.num_nodes
    if n == 0:
        return [MegaPartition((), 0)]
    cands: List[MegaPartition] = []

    # 1. All fused into 1 segment
    p1 = MegaPartition(tuple(0 for _ in range(n)), 1)
    if valid_mega_partition(g, params, p1):
        cands.append(p1)

    # 2. All singletons [0, 1, ..., n-1]
    p_all = MegaPartition(tuple(range(n)), n)
    if valid_mega_partition(g, params, p_all):
        cands.append(p_all)

    # 3. Greedy topological packing respecting externs, edges, SMEM & reg caps
    preds: List[List[int]] = [[] for _ in range(n)]
    for u, v in g.edges:
        if 0 <= u < n and 0 <= v < n and u != v:
            preds[v].append(u)

    seg_of: List[int] = []
    seg_smem_acc: List[int] = []
    seg_reg_acc: List[int] = []
    seg_is_ext: List[bool] = []
    for i in range(n):
        min_s = max((seg_of[u] for u in preds[i] if u < i), default=0)
        is_ext = _mega_get_bool(g.is_extern, i)
        sm = _mega_get_nat(g.smem_bytes, i)
        rg = _mega_get_nat(g.reg_est, i)
        placed = -1
        if not is_ext:
            # Prefer latest existing compatible segment >= min_s (or earliest >= min_s)
            for s in range(len(seg_smem_acc) - 1, min_s - 1, -1):
                if (
                    not seg_is_ext[s]
                    and seg_smem_acc[s] + sm <= params.smem_cap_bytes
                    and max(seg_reg_acc[s], rg) <= params.reg_cap
                ):
                    placed = s
                    break
        if placed == -1:
            placed = max(len(seg_smem_acc), min_s)
            while len(seg_smem_acc) <= placed:
                seg_smem_acc.append(0)
                seg_reg_acc.append(0)
                seg_is_ext.append(False)
        seg_of.append(placed)
        seg_smem_acc[placed] += sm
        seg_reg_acc[placed] = max(seg_reg_acc[placed], rg)
        if is_ext:
            seg_is_ext[placed] = True
    p_greedy = MegaPartition(tuple(seg_of), max(1, max(seg_of) + 1))
    if valid_mega_partition(g, params, p_greedy):
        cands.append(p_greedy)

    return cands


def certify_mega_opt(
    g: MegaOptGraph,
    params: MegaCostParams,
    *,
    eps_num: int = 1,
    eps_den: int = 1,
    verify_in_lean: bool = True,
    max_cert_nodes: int = MAX_CERT_NODES,
    timeout_s: float = 10.0,
    theorem_name: str = "mega_fusion_cut",
) -> Dict[str, Any]:
    """Certify exact `1.00x` (or `eps_num/eps_den`) MegaGraph fusion-cut optimality under
    hard `MegaCertTree` cap `max_cert_nodes` (default `MAX_CERT_NODES = 2048`)."""
    if eps_den <= 0 or eps_num < eps_den:
        raise ValueError(f"Invalid ratio {eps_num}/{eps_den}")
    t0 = time.perf_counter()

    # Phase 1: Seed best valid partition via greedy + best-first search
    cands = _greedy_mega_candidates(g, params)
    best: Optional[MegaPartition] = min(cands, key=lambda p: eval_mega_cost(g, params, p)) if cands else None
    best_cost: Optional[int] = eval_mega_cost(g, params, best) if best is not None else None

    # Quick best-first search to find exact optimal partition before building final proof tree
    root_lb = mega_lower_bound(g, params, ())
    pq: List[Tuple[int, int, Tuple[int, ...]]] = [(root_lb, 0, ())]
    search_steps = 0
    max_search_steps = max(256, max_cert_nodes * 4)
    while pq and search_steps < max_search_steps and (time.perf_counter() - t0) < timeout_s:
        lb, neg_len, pi = heapq.heappop(pq)
        if best_cost is not None and eps_den * best_cost <= eps_num * lb:
            break
        search_steps += 1
        if mega_partial_infeasible(g, params, pi):
            continue
        if len(pi) == g.num_nodes:
            p_cand = MegaPartition(pi, mega_min_complete_segs(g, pi))
            if valid_mega_partition(g, params, p_cand):
                c = eval_mega_cost(g, params, p_cand)
                if best_cost is None or c < best_cost:
                    best = p_cand
                    best_cost = c
            continue
        # Branch up to tight cutoff
        limit = g.num_nodes
        if best_cost is not None:
            for cut in range(g.num_nodes + 1):
                if cut == g.num_nodes or eps_den * best_cost <= eps_num * mega_lower_bound_with_min_segs(
                    g, params, pi, cut + 1
                ):
                    limit = cut
                    break
        for s in range(limit):
            nxt = pi + (s,)
            if mega_partial_infeasible(g, params, nxt):
                continue
            nlb = mega_lower_bound(g, params, nxt)
            if best_cost is not None and eps_den * best_cost <= eps_num * nlb:
                continue
            heapq.heappush(pq, (nlb, -(len(nxt)), nxt))

    if best is None or best_cost is None:
        return {
            "status": "infeasible",
            "certified": False,
            "lean_verified": False,
            "lean_elapsed_s": None,
            "best_partition": None,
            "best_cost": None,
            "lower_bound": root_lb,
            "achieved_ratio": None,
            "tree_nodes": 0,
            "elapsed_s": time.perf_counter() - t0,
        }

    # Phase 2: Build compact certified `MegaCertTree` respecting hard `max_cert_nodes` cap
    class _BudgetExceeded(Exception):
        pass

    node_counter = [0]
    min_open_lb = [best_cost]

    def _build_tree(pi: Tuple[int, ...]) -> MegaCertTree:
        nonlocal best, best_cost
        node_counter[0] += 1
        if node_counter[0] > max_cert_nodes or (time.perf_counter() - t0) >= timeout_s:
            cur_lb = mega_lower_bound(g, params, pi)
            if cur_lb < min_open_lb[0]:
                min_open_lb[0] = cur_lb
            raise _BudgetExceeded()

        if mega_partial_infeasible(g, params, pi):
            return MegaLeafInfeasible()

        lb_here = mega_lower_bound(g, params, pi)
        if eps_den * best_cost <= eps_num * lb_here:
            return MegaLeafPrune()

        if len(pi) == g.num_nodes:
            p_min = MegaPartition(pi, mega_min_complete_segs(g, pi))
            if valid_mega_partition(g, params, p_min):
                c_min = eval_mega_cost(g, params, p_min)
                if eps_den * best_cost > eps_num * c_min:
                    # Strictly better partition discovered during proof construction!
                    best = p_min
                    best_cost = c_min
                    raise RuntimeError("__RESTART_BETTER_BEST__")
            return MegaLeafComplete()

        # Find minimal cutoff such that all s >= cutoff are pruned in O(1)
        cutoff = g.num_nodes
        for cut in range(g.num_nodes + 1):
            if cut == g.num_nodes or eps_den * best_cost <= eps_num * mega_lower_bound_with_min_segs(
                g, params, pi, cut + 1
            ):
                cutoff = cut
                break

        children: List[MegaCertTree] = []
        for s in range(cutoff):
            children.append(_build_tree(pi + (s,)))
        return MegaBranch(cutoff=cutoff, children=tuple(children))

    cert_tree: Optional[MegaCertTree] = None
    budget_hit = False
    for _ in range(4):
        node_counter[0] = 0
        min_open_lb[0] = best_cost
        try:
            cert_tree = _build_tree(())
            break
        except _BudgetExceeded:
            budget_hit = True
            break
        except RuntimeError as exc:
            if str(exc) == "__RESTART_BETTER_BEST__":
                continue
            raise

    elapsed_s = time.perf_counter() - t0
    if budget_hit or cert_tree is None:
        lb_rep = max(root_lb, min(min_open_lb[0], best_cost))
        ratio = (best_cost / lb_rep) if lb_rep > 0 else None
        return {
            "status": "timeout_gap_reported",
            "certified": False,
            "lean_verified": False,
            "lean_elapsed_s": None,
            "reason": f"max_cert_nodes={max_cert_nodes} reached",
            "best_partition": best,
            "best_cost": best_cost,
            "lower_bound": lb_rep,
            "upper_bound": best_cost,
            "achieved_ratio": ratio,
            "tree_nodes": node_counter[0],
            "elapsed_s": elapsed_s,
            "cert_tree": None,
            "model_optimality": {
                "status": "timeout_gap_reported",
                "cert_tier": "mega_opt_v2_1.00x",
                "eps_num": eps_num,
                "eps_den": eps_den,
                "best_lb": lb_rep,
                "best_ub": best_cost,
                "achieved_ratio": ratio,
                "lean_verified": False,
            },
        }

    assert verify_mega_cert(g, params, best, eps_num, eps_den, cert_tree), (
        "Internal error: emitted MegaCertTree failed Python mirror verifier!"
    )
    tree_nodes = count_mega_tree_nodes(cert_tree)

    lean_ok: Optional[bool] = None
    lean_elapsed_s: Optional[float] = None
    if verify_in_lean:
        lean_src = export_lean_mega_certificate(
            g, params, best, eps_num, eps_den, cert_tree, theorem_name
        )
        lv = verify_lean_source(lean_src)
        lean_ok = lv.ok
        lean_elapsed_s = lv.elapsed_s

    return {
        "status": "certified",
        "certified": True,
        "lean_verified": bool(lean_ok) if verify_in_lean else None,
        "lean_elapsed_s": lean_elapsed_s,
        "best_partition": best,
        "best_cost": best_cost,
        "lower_bound": best_cost if eps_num == eps_den else (best_cost * eps_den) // eps_num,
        "upper_bound": best_cost,
        "eps_num": eps_num,
        "eps_den": eps_den,
        "achieved_ratio": 1.0 if eps_num == eps_den else eps_num / eps_den,
        "tree_nodes": tree_nodes,
        "elapsed_s": elapsed_s,
        "cert_tree": cert_tree,
        "model_optimality": {
            "status": "certified_exact_1.00x" if eps_num == eps_den else "certified",
            "cert_tier": "mega_opt_v2_1.00x",
            "eps_num": eps_num,
            "eps_den": eps_den,
            "best_lb": best_cost if eps_num == eps_den else (best_cost * eps_den) // eps_num,
            "best_ub": best_cost,
            "achieved_ratio": 1.0 if eps_num == eps_den else eps_num / eps_den,
            "lean_verified": bool(lean_ok) if verify_in_lean else False,
            "tree_nodes": tree_nodes,
        },
    }


def mega_graph_to_opt_problem(
    mega_graph: Any,
    dims: Optional[Dict[str, int]] = None,
    arch: str = "sm_90",
    envelope: Optional[Any] = None,
) -> Tuple[MegaOptGraph, MegaCostParams, List[str]]:
    """Translate a `bean_mega_ir.MegaGraph` into `(MegaOptGraph, MegaCostParams, topo_node_ids)`."""
    from bean_mega_ir import MegaExternNode
    from bean_mega_plan import build_hybrid_dependency_dag

    topo, adj, _, _ = build_hybrid_dependency_dag(mega_graph)
    idx_of = {nid: i for i, nid in enumerate(topo)}
    nmap = mega_graph.node_map()
    bmap = mega_graph.buffer_map()
    d = dict(dims or {})

    edges: List[Tuple[int, int]] = []
    for u_id in topo:
        u = idx_of[u_id]
        for v_id in sorted(adj[u_id], key=lambda x: idx_of[x]):
            v = idx_of[v_id]
            if u != v:
                edges.append((u, v))

    is_extern: List[bool] = []
    smem_list: List[int] = []
    reg_list: List[int] = []
    out_bytes_list: List[int] = []

    for nid in topo:
        node = nmap[nid]
        ext = isinstance(node, MegaExternNode)
        is_extern.append(ext)

        # Estimate node SMEM & registers (explicit override/metadata > conservative family default)
        if ext:
            sm_est = int(getattr(node, "smem_bytes", 0) or 0)
            rg_est = int(getattr(node, "reg_est", 64) or 64)
            out_bufs = list(node.all_write_buffers())
        else:
            ov = getattr(node, "sched_overrides", {}) or {}
            sm_est = int(ov.get("smem_bytes", 8192))
            rg_est = int(ov.get("reg_est", 64))
            out_bufs = [b.buffer for b in node.output_bindings.values()]
        smem_list.append(max(0, sm_est))
        reg_list.append(max(0, rg_est))

        ob = 0
        for bname in dict.fromkeys(out_bufs):
            buf = bmap.get(bname)
            if buf is None:
                continue
            try:
                ob += max(1, buf.num_bytes_concrete(d))
            except Exception:
                # Symbolic fallback when dims omitted: 1024 elements per symbolic axis
                sz = buf.elem_bytes
                for sdim in buf.shape:
                    sz *= int(sdim) if isinstance(sdim, int) else 256
                ob += max(1, sz)
        out_bytes_list.append(ob)

    hw = resolve_hw_contract(arch)
    smem_cap = int(envelope.max_smem_bytes) if envelope is not None else hw.max_smem_per_block
    reg_cap = int(envelope.max_regs) if envelope is not None else hw.max_regs_per_thread
    # Scale HBM byte weight & launch/barrier penalties to integer nanoseconds / units
    # HBM weight = 1 unit per KiB-equivalent or 1 per byte (use exact integer weights preserving ratios)
    params = MegaCostParams(
        hbm_byte_weight=1,
        kernel_launch_penalty=max(1000, hw.launch_overhead_ns * 100),
        persistent_barrier_penalty=max(500, hw.sync_cost_ns * 200),
        smem_cap_bytes=max(1, smem_cap),
        reg_cap=max(1, reg_cap),
    )
    opt_g = MegaOptGraph(
        num_nodes=len(topo),
        edges=tuple(edges),
        is_extern=tuple(is_extern),
        smem_bytes=tuple(smem_list),
        reg_est=tuple(reg_list),
        output_bytes=tuple(out_bytes_list),
    )
    return opt_g, params, topo


def certify_mega_plan_optimality(
    mega_graph: Any,
    dims: Optional[Dict[str, int]] = None,
    arch: str = "sm_90",
    verify_in_lean: bool = True,
    max_cert_nodes: int = MAX_CERT_NODES,
    *,
    envelope: Optional[Any] = None,
    params: Optional[MegaCostParams] = None,
    eps_num: int = 1,
    eps_den: int = 1,
    timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Certify exact `1.00x` fusion-cut optimality for a `MegaGraph` (or `MegaOptGraph`)
    using `Bean.Verified.MegaOpt.verifyMegaCert_sound`."""
    if isinstance(mega_graph, MegaOptGraph):
        opt_g = mega_graph
        topo = [f"n{i}" for i in range(opt_g.num_nodes)]
        if params is None:
            hw = resolve_hw_contract(arch)
            params = MegaCostParams(
                hbm_byte_weight=1,
                kernel_launch_penalty=max(1000, hw.launch_overhead_ns * 100),
                persistent_barrier_penalty=max(500, hw.sync_cost_ns * 200),
                smem_cap_bytes=hw.max_smem_per_block,
                reg_cap=hw.max_regs_per_thread,
            )
        tname = "mega_opt_graph"
    else:
        opt_g, auto_params, topo = mega_graph_to_opt_problem(
            mega_graph, dims=dims, arch=arch, envelope=envelope
        )
        if params is None:
            params = auto_params
        tname = f"mega_{getattr(mega_graph, 'name', 'graph')}"

    res = certify_mega_opt(
        opt_g,
        params,
        eps_num=eps_num,
        eps_den=eps_den,
        verify_in_lean=verify_in_lean,
        max_cert_nodes=max_cert_nodes,
        timeout_s=timeout_s,
        theorem_name=tname,
    )
    res["topo_node_ids"] = topo
    res["opt_graph"] = opt_g
    res["cost_params"] = params
    return res
