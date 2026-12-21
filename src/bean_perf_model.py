"""Analytical Performance Model, Schedule Selection, Persistent Disk-Cached Autotuner,
and Compact Cross-Hardware Transfer Portfolios for Bean v0.3 (Section 2).

Provides:
  - `WorkloadDesc` & `AnalyticalPerfModel` predicting latency (us), bottleneck regime
    (`memory_bound` | `compute_bound` | `latency_bound` | `occupancy_bound`), SMEM bytes,
    register pressure, theoretical occupancy, arithmetic intensity, and communication volume
    from `(WorkloadDesc, ScheduleIR, HardwareSpec)`
  - Automatic schedule selection (`select_best_schedule`)
  - Lightweight autotuner (`autotune_schedule`) with persistent JSON disk cache
    (`ScheduleCache`, keyed by `(kernel_hash, dims, hw_fingerprint, sched_version)`),
    deterministic replay (`replay_cached_schedule`), and optional live GPU timing callback
  - Compact 8–16 complementary schedule portfolios (`build_schedule_portfolio`) spanning
    GEMM, reductions/elementwise, and attention for zero-shot cross-hardware transfer
  - Portfolio transfer evaluation (`evaluate_portfolio_transfer`) computing regret vs a
    dense oracle pool across physical GPUs (RTX 3090 <-> GTX 1070 Ti) and synthetic
    targets (`sm_89`, `sm_90a`, `sm_120`), clearly labelling measured vs modelled hardware.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from bean_sched_ir import (
    FusionAndOrderStrategy,
    HardwareSpec,
    InstructionStrategy,
    LegalityReport,
    PipelineStrategy,
    ResidencyStrategy,
    ScheduleIR,
    TilingStrategy,
    VectorisationStrategy,
    WarpStrategy,
    check_schedule_ir_legality,
    estimate_schedule_smem_bytes,
)


# ============================================================================
# 1. Workload Description & Performance Prediction Dataclasses
# ============================================================================

def _dtype_bytes(dtype: str) -> int:
    d = (dtype or "bf16").strip().lower()
    if d in ("f32", "fp32", "i32", "u32"):
        return 4
    if d in ("f16", "fp16", "bf16"):
        return 2
    if d in ("fp8", "f8e4m3", "f8e5m2", "i8", "u8", "int8"):
        return 1
    if d in ("fp4", "nvfp4", "mxfp4", "i4x2"):
        return 1
    return 2


@dataclass(frozen=True)
class WorkloadDesc:
    """Mathematical workload specification decoupled from execution schedule."""
    name: str
    family: str                              # "gemm" | "attention" | "reduction" | "elementwise" | "scan"
    dims: Dict[str, int]
    dtype: str = "bf16"                      # "f32" | "f16" | "bf16" | "fp8" | "i8"
    accum_dtype: str = "f32"
    causal: bool = False
    epilogue_ops: int = 0
    bytes_per_elem_override: Optional[int] = None

    @property
    def elem_bytes(self) -> int:
        if self.bytes_per_elem_override is not None:
            return int(self.bytes_per_elem_override)
        return _dtype_bytes(self.dtype)

    def kernel_hash(self) -> str:
        """Canonical SHA-256 hash of the workload's mathematical semantics (independent of dims)."""
        payload = {
            "name": self.name,
            "family": self.family.lower(),
            "dtype": self.dtype.lower(),
            "accum_dtype": self.accum_dtype.lower(),
            "causal": bool(self.causal),
            "epilogue_ops": int(self.epilogue_ops),
            "dim_keys": sorted(self.dims.keys()),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]

    def total_flops(self) -> float:
        fam = self.family.lower()
        d = self.dims
        if fam == "gemm":
            b = max(1, int(d.get("B", 1)))
            m = max(1, int(d.get("M", 1)))
            n = max(1, int(d.get("N", 1)))
            k = max(1, int(d.get("K", 1)))
            return float(b) * (2.0 * m * n * k + float(self.epilogue_ops) * m * n)
        if fam == "attention":
            b = max(1, int(d.get("B", 1)))
            h = max(1, int(d.get("H", 1)))
            sq = max(1, int(d.get("S", d.get("Sq", 1))))
            skv = max(1, int(d.get("Skv", sq)))
            hd = max(1, int(d.get("D", 64)))
            causal_factor = 0.5 if self.causal else 1.0
            # QK^T (2*Sq*Skv*D) + PV (2*Sq*Skv*D) + softmax (~6*Sq*Skv)
            return float(b * h) * causal_factor * (4.0 * sq * skv * hd + 6.0 * sq * skv)
        if fam in ("reduction", "scan"):
            m = max(1, int(d.get("M", d.get("rows", 1))))
            n = max(1, int(d.get("N", d.get("cols", 1))))
            ops_per_elem = max(4, 5 + int(self.epilogue_ops))
            return float(m * n * ops_per_elem)
        # elementwise
        n_total = int(d.get("N", 0))
        if n_total <= 0:
            n_total = 1
            for v in d.values():
                n_total *= max(1, int(v))
        ops_per_elem = max(2, 3 + int(self.epilogue_ops))
        return float(n_total * ops_per_elem)

    def min_hbm_bytes(self) -> int:
        fam = self.family.lower()
        d = self.dims
        eb = self.elem_bytes
        if fam == "gemm":
            b = max(1, int(d.get("B", 1)))
            m = max(1, int(d.get("M", 1)))
            n = max(1, int(d.get("N", 1)))
            k = max(1, int(d.get("K", 1)))
            return b * (m * k + k * n + m * n) * eb
        if fam == "attention":
            b = max(1, int(d.get("B", 1)))
            h = max(1, int(d.get("H", 1)))
            h_kv = max(1, int(d.get("H_kv", h)))
            sq = max(1, int(d.get("S", d.get("Sq", 1))))
            skv = max(1, int(d.get("Skv", sq)))
            hd = max(1, int(d.get("D", 64)))
            return b * (2 * h * sq * hd + 2 * h_kv * skv * hd) * eb
        if fam in ("reduction", "scan"):
            m = max(1, int(d.get("M", d.get("rows", 1))))
            n = max(1, int(d.get("N", d.get("cols", 1))))
            # Read X (M*N) + write Y (M*N for norm/softmax or M for pure reduce)
            return int(m * n * 2 * eb)
        # elementwise: typically 2 reads + 1 write
        n_total = int(d.get("N", 0))
        if n_total <= 0:
            n_total = 1
            for v in d.values():
                n_total *= max(1, int(v))
        return int(n_total * 3 * eb)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkloadDesc":
        return cls(
            name=str(data["name"]),
            family=str(data["family"]),
            dims={str(k): int(v) for k, v in data["dims"].items()},
            dtype=str(data.get("dtype", "bf16")),
            accum_dtype=str(data.get("accum_dtype", "f32")),
            causal=bool(data.get("causal", False)),
            epilogue_ops=int(data.get("epilogue_ops", 0)),
            bytes_per_elem_override=(
                int(data["bytes_per_elem_override"])
                if data.get("bytes_per_elem_override") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class PerfPrediction:
    """Structured analytical performance prediction for `(WorkloadDesc, ScheduleIR, HardwareSpec)`."""
    latency_us: float
    compute_time_us: float
    memory_time_us: float
    launch_overhead_us: float
    bottleneck: str                          # "memory_bound" | "compute_bound" | "latency_bound" | "occupancy_bound" | "illegal"
    estimated_smem_bytes: int
    estimated_regs_per_thread: int
    theoretical_occupancy: float
    active_ctas_per_sm: int
    total_ctas: int
    wave_efficiency: float
    arithmetic_intensity: float
    communication_volume_bytes: int
    achieved_tflops: float
    achieved_bandwidth_gbps: float
    legal: bool = True
    legality_report: Optional[LegalityReport] = None

    def to_dict(self) -> Dict[str, Any]:
        def _safe_num(x: float) -> Any:
            return None if (math.isinf(x) or math.isnan(x)) else round(float(x), 6)

        return {
            "latency_us": _safe_num(self.latency_us),
            "compute_time_us": _safe_num(self.compute_time_us),
            "memory_time_us": _safe_num(self.memory_time_us),
            "launch_overhead_us": _safe_num(self.launch_overhead_us),
            "bottleneck": self.bottleneck,
            "estimated_smem_bytes": self.estimated_smem_bytes,
            "estimated_regs_per_thread": self.estimated_regs_per_thread,
            "theoretical_occupancy": round(self.theoretical_occupancy, 4),
            "active_ctas_per_sm": self.active_ctas_per_sm,
            "total_ctas": self.total_ctas,
            "wave_efficiency": round(self.wave_efficiency, 4),
            "arithmetic_intensity": _safe_num(self.arithmetic_intensity),
            "communication_volume_bytes": self.communication_volume_bytes,
            "achieved_tflops": _safe_num(self.achieved_tflops),
            "achieved_bandwidth_gbps": _safe_num(self.achieved_bandwidth_gbps),
            "legal": self.legal,
            "legality_report": self.legality_report.to_dict() if self.legality_report else None,
        }


# ============================================================================
# 2. Analytical Performance Model
# ============================================================================

class AnalyticalPerfModel:
    """Hardware-aware analytical roofline + occupancy + L2 + pipeline performance model."""

    def _estimate_registers_per_thread(
        self,
        workload: WorkloadDesc,
        sched_ir: ScheduleIR,
        hw: HardwareSpec,
    ) -> int:
        fam = workload.family.lower()
        t = sched_ir.tiling
        w = sched_ir.warp
        r = sched_ir.residency
        v = sched_ir.vectorisation
        p = sched_ir.pipeline
        ins = sched_ir.instruction
        thr = max(1, int(w.threads_per_cta))

        if fam == "gemm":
            acc_per_thr = max(1.0, (float(t.BM) * float(t.BN)) / float(thr))
            wm = max(1, int(w.warp_m))
            wn = max(1, int(w.warp_n))
            # Registers hold ONE MMA k-step slice (not the full BK SMEM tile)
            if ins.mma_mode == "wgmma":
                # Hopper/Blackwell WGMMA reads B (and A in SS mode) directly from SMEM descriptors
                frag_a = 8.0
                frag_b = 4.0
                prefetch_extra = 4.0 if p.prefetch_regs else 0.0
            elif ins.mma_mode in ("tc_mma", "wmma", "mfma"):
                wm_tiles = max(1.0, (float(t.BM) / wm) / 16.0)
                wn_tiles = max(1.0, (float(t.BN) / wn) / 8.0)
                frag_a = wm_tiles * 4.0
                frag_b = wn_tiles * 2.0
                prefetch_extra = (frag_a + frag_b) * (0.5 if p.prefetch_regs else 0.0)
            else:
                # FMA outer-product micro-tile per thread
                frag_a = max(2.0, math.sqrt(acc_per_thr))
                frag_b = max(2.0, math.sqrt(acc_per_thr))
                prefetch_extra = (frag_a + frag_b) * (0.5 if p.prefetch_regs else 0.0)
            base = 30.0 + (6.0 if p.tma_enabled else 0.0) + (6.0 if p.warp_specialised else 0.0)
            return int(min(512, max(24, round(acc_per_thr + frag_a + frag_b + prefetch_extra + base))))

        if fam == "attention":
            bd = int(workload.dims.get("D", t.BD))
            bd_eff = min(bd, max(16, int(t.BD)))
            o_regs = (float(t.BR) * float(bd_eff)) / float(thr) if r.o_resident == "reg" else 8.0
            q_regs = (float(t.BR) * float(bd_eff)) / (float(thr) * 2.0) if r.q_resident == "reg" else 6.0
            p_regs = (float(t.BR) * float(t.BC)) / (float(thr) * 2.0) if r.buffer_reuse == "reg_frag" else 6.0
            base = 36.0 + (8.0 if p.tma_enabled else 0.0)
            return int(min(512, max(28, round(o_regs + q_regs + p_regs + base))))

        if fam in ("reduction", "scan"):
            return int(min(255, max(20, 24 + 4 * v.vec_width * v.elem_per_thread + 3 * v.unroll_factor)))

        # elementwise
        return int(min(255, max(16, 18 + 3 * v.vec_width * v.elem_per_thread + 2 * v.unroll_factor)))

    def _effective_peak_tflops(
        self,
        workload: WorkloadDesc,
        sched_ir: ScheduleIR,
        hw: HardwareSpec,
    ) -> float:
        ins = sched_ir.instruction
        p = sched_ir.pipeline
        r = sched_ir.residency
        dt = workload.dtype.lower()

        if ins.mma_mode == "fma":
            if dt in ("f16", "fp16") and not hw.supports_wmma_f16 and hw.fp16_tflops > 0 and r.smem_prec == "f16":
                peak = max(hw.fp32_tflops * 0.85, hw.fp16_tflops)
            else:
                peak = hw.fp32_tflops
            isa_eff = 0.72
        elif ins.mma_mode == "wmma":
            peak = hw.fp16_tflops if hw.fp16_tflops > 0 else hw.fp32_tflops
            isa_eff = 0.62
        elif ins.mma_mode == "tc_mma":
            if dt in ("fp8", "f8e4m3", "f8e5m2") and hw.fp8_tflops > 0:
                peak = hw.fp8_tflops
            elif dt == "bf16" and hw.bf16_tflops > 0:
                peak = hw.bf16_tflops
            elif hw.fp16_tflops > 0:
                peak = hw.fp16_tflops
            else:
                peak = hw.fp32_tflops
            isa_eff = 0.76
            if p.ldmatrix_mode != "none":
                isa_eff += 0.06
            if hw.supports_wgmma:
                # On Hopper/Blackwell (sm_90+), legacy mma.sync saturates below native WGMMA peak
                isa_eff *= 0.72
            if r.smem_prec == "f32":
                isa_eff *= 0.74  # extra f32->bf16/f16 conversion + wider SMEM pressure
        elif ins.mma_mode == "wgmma":
            if dt in ("fp8", "f8e4m3", "f8e5m2") and hw.fp8_tflops > 0:
                peak = hw.fp8_tflops
            elif dt == "bf16" and hw.bf16_tflops > 0:
                peak = hw.bf16_tflops
            else:
                peak = max(hw.fp16_tflops, hw.fp32_tflops)
            isa_eff = 0.86
            if p.warp_specialised:
                isa_eff += 0.05
            if p.tma_enabled:
                isa_eff += 0.04
        elif ins.mma_mode == "mfma":
            peak = hw.bf16_tflops if (dt == "bf16" and hw.bf16_tflops > 0) else max(hw.fp16_tflops, hw.fp32_tflops)
            isa_eff = 0.78
        else:
            peak = hw.fp32_tflops
            isa_eff = 0.65

        # Pipeline latency-hiding factor
        stages = max(1, int(p.stages))
        pipe_factor = {1: 0.70, 2: 0.85, 3: 0.94, 4: 0.98}.get(stages, 0.99)
        if p.cp_async:
            pipe_factor = min(1.0, pipe_factor + 0.05)
        if p.tma_enabled:
            pipe_factor = min(1.0, pipe_factor + 0.05)
        if p.prefetch_regs:
            pipe_factor = min(1.0, pipe_factor + 0.03)

        # SMEM bank conflict penalty under MMA when unswizzled
        swz_factor = 0.88 if (ins.mma_mode != "fma" and r.smem_swizzle == 0) else 1.0

        # Attention softmax & masking overhead
        attn_factor = 1.0
        if workload.family.lower() == "attention":
            attn_factor = 0.78
            if ins.fast_exp2:
                attn_factor += 0.08
            if ins.lazy_rescale:
                attn_factor += 0.05
            if ins.hoisted_mask and workload.causal:
                attn_factor += 0.05
            if r.q_resident == "reg":
                attn_factor += 0.06
            elif r.q_resident == "per_kv":
                attn_factor *= 0.62
            if r.buffer_reuse == "reg_frag":
                attn_factor += 0.04
            attn_factor = min(1.0, attn_factor)

        return max(0.05, peak * min(0.97, isa_eff) * pipe_factor * swz_factor * attn_factor)

    def predict(
        self,
        workload: WorkloadDesc,
        sched_ir: ScheduleIR,
        hw: HardwareSpec,
    ) -> PerfPrediction:
        """Predict latency, bottleneck, SMEM, registers, occupancy, AI, and HBM volume."""
        leg = check_schedule_ir_legality(sched_ir, hw, problem_dims=workload.dims)
        if not leg.legal:
            return PerfPrediction(
                latency_us=math.inf,
                compute_time_us=math.inf,
                memory_time_us=math.inf,
                launch_overhead_us=hw.launch_overhead_us,
                bottleneck="illegal",
                estimated_smem_bytes=leg.estimated_smem_bytes,
                estimated_regs_per_thread=0,
                theoretical_occupancy=0.0,
                active_ctas_per_sm=0,
                total_ctas=0,
                wave_efficiency=0.0,
                arithmetic_intensity=0.0,
                communication_volume_bytes=0,
                achieved_tflops=0.0,
                achieved_bandwidth_gbps=0.0,
                legal=False,
                legality_report=leg,
            )

        fam = workload.family.lower()
        t = sched_ir.tiling
        w = sched_ir.warp
        r = sched_ir.residency
        v = sched_ir.vectorisation
        p = sched_ir.pipeline
        fo = sched_ir.fusion_order

        est_smem = leg.estimated_smem_bytes
        est_regs = self._estimate_registers_per_thread(workload, sched_ir, hw)
        thr = max(1, int(w.threads_per_cta))

        # Theoretical occupancy (CTAs per SM bounded by threads, SMEM, registers, max blocks/SM)
        eff_regs_for_occ = min(est_regs, hw.max_regs_per_thread)
        by_thr = max(1, hw.max_threads_per_sm // thr)
        by_smem = (hw.max_smem_per_sm // est_smem) if est_smem > 0 else hw.max_blocks_per_sm
        by_regs = hw.max_regs_per_block // max(1, thr * eff_regs_for_occ)
        ctas_per_sm = max(1, min(hw.max_blocks_per_sm, by_thr, by_smem, by_regs))
        theo_occ = min(1.0, float(ctas_per_sm * thr) / float(max(1, hw.max_threads_per_sm)))

        # Register spill penalty if est_regs exceeds hardware per-thread register file
        spill_penalty = 1.0
        if est_regs > hw.max_regs_per_thread:
            spill_regs = est_regs - hw.max_regs_per_thread
            spill_penalty = 1.0 + 0.015 * spill_regs

        # Compute total CTAs & communication volume (HBM bytes)
        d = workload.dims
        eb = workload.elem_bytes
        flops = workload.total_flops()
        min_bytes = workload.min_hbm_bytes()

        if fam == "gemm":
            b = max(1, int(d.get("B", 1)))
            m = max(1, int(d.get("M", 1)))
            n = max(1, int(d.get("N", 1)))
            k = max(1, int(d.get("K", 1)))
            tiles_m = math.ceil(m / max(1, t.BM))
            tiles_n = math.ceil(n / max(1, t.BN))
            sk = max(1, int(t.split_k))
            total_ctas = b * tiles_m * tiles_n * sk

            # Raw HBM reads without L2 reuse
            raw_a = b * tiles_n * m * k * eb
            raw_b = b * tiles_m * k * n * eb
            raw_c = b * m * n * eb
            splitk_comm = (b * m * n * 4 * (sk - 1) * 2) if sk > 1 else 0

            # L2 cache reuse model modulated by cta_order swizzle and hardware L2 size
            swz_group = {"row": 1, "swizzle2": 2, "swizzle4": 4, "swizzle8": 8, "persistent": 4}.get(fo.cta_order, 1)
            concurrent_ctas = max(1, min(total_ctas, hw.sm_count * ctas_per_sm))
            # Working set of a swizzled CTA group per K-slice
            ws_bytes = concurrent_ctas * (t.BM + t.BN) * t.BK * eb
            l2_fit = min(1.0, float(hw.l2_cache_bytes) / float(max(1, ws_bytes)))
            swz_bonus = min(0.85, 0.25 + 0.14 * math.log2(max(1, swz_group)) + 0.35 * l2_fit)
            # Reuse reduces excess traffic above cold compulsory reads (m*k + k*n)*eb
            cold_ab = b * (m * k + k * n) * eb
            excess_ab = max(0.0, float(raw_a + raw_b - cold_ab))
            eff_ab = cold_ab + excess_ab * (1.0 - swz_bonus * l2_fit)
            comm_bytes = int(max(min_bytes, round(eff_ab + raw_c + splitk_comm)))

            # Account for tile boundary padding wasted FLOPs
            pad_ratio = (tiles_m * t.BM * tiles_n * t.BN) / float(max(1, m * n))
            eff_flops = flops * min(2.5, pad_ratio)

        elif fam == "attention":
            b = max(1, int(d.get("B", 1)))
            h = max(1, int(d.get("H", 1)))
            h_kv = max(1, int(d.get("H_kv", h)))
            sq = max(1, int(d.get("S", d.get("Sq", 1))))
            skv = max(1, int(d.get("Skv", sq)))
            hd = max(1, int(d.get("D", 64)))
            q_tiles = math.ceil(sq / max(1, t.BR))
            kv_tiles = math.ceil(skv / max(1, t.BC))
            total_ctas = b * h * q_tiles

            q_vol = b * h * sq * hd * eb * (kv_tiles if r.q_resident == "per_kv" else 1)
            o_vol = b * h * sq * hd * eb * (2 if r.o_resident == "gmem" else 1)
            # K & V read once per Q-tile, shared across GQA group in L2 when gqa_swizzle enabled
            gqa_ratio = max(1.0, float(h) / float(h_kv))
            gqa_l2_save = (1.0 / min(gqa_ratio, 4.0)) if (fo.gqa_swizzle and gqa_ratio > 1.0) else 1.0
            causal_f = 0.55 if workload.causal else 1.0
            kv_raw = b * h * q_tiles * causal_f * (2.0 * skv * hd * eb) * gqa_l2_save
            l2_kv_fit = min(0.70, float(hw.l2_cache_bytes) / float(max(1, 2 * h_kv * skv * hd * eb)))
            kv_eff = max(2.0 * b * h_kv * skv * hd * eb, kv_raw * (1.0 - 0.55 * l2_kv_fit))
            comm_bytes = int(max(min_bytes, round(q_vol + o_vol + kv_eff)))
            eff_flops = flops * (1.0 + 0.08 * (1.0 / max(1.0, float(t.BR) / 32.0)))

        elif fam in ("reduction", "scan"):
            m = max(1, int(d.get("M", d.get("rows", 1))))
            n = max(1, int(d.get("N", d.get("cols", 1))))
            rows_per_cta = max(1, int(sched_ir.node_bindings.get("rows_per_cta", 1)))
            total_ctas = math.ceil(m / rows_per_cta)
            # Extra pass overhead if smem_tree vs warp_shfl
            comm_bytes = int(min_bytes * (1.05 if fo.sync_mode == "smem_tree" else 1.0))
            eff_flops = flops

        else:  # elementwise
            n_total = int(d.get("N", 0))
            if n_total <= 0:
                n_total = 1
                for val in d.values():
                    n_total *= max(1, int(val))
            elems_per_cta = max(1, thr * v.vec_width * v.elem_per_thread)
            exact_ctas = math.ceil(n_total / elems_per_cta)
            if v.grid_stride == "grid_stride_sm":
                total_ctas = min(exact_ctas, hw.sm_count * ctas_per_sm)
            elif v.grid_stride == "grid_stride_2x":
                total_ctas = min(exact_ctas, hw.sm_count * ctas_per_sm * 2)
            elif v.grid_stride == "grid_stride_4x":
                total_ctas = min(exact_ctas, hw.sm_count * ctas_per_sm * 4)
            else:
                total_ctas = exact_ctas
            comm_bytes = int(min_bytes)
            eff_flops = flops

        # Wave quantization & causal load-balance efficiency
        wave_cap = max(1, hw.sm_count * ctas_per_sm)
        n_waves = math.ceil(total_ctas / float(wave_cap))
        wave_eff = float(total_ctas) / float(max(1, n_waves * wave_cap))
        if fo.persistent and total_ctas > wave_cap:
            wave_eff = min(1.0, wave_eff + 0.5 * (1.0 - wave_eff))
        if fam == "attention" and workload.causal:
            # Reverse-causal CTA scheduling eliminates severe tail imbalance across SMs
            causal_bal = 0.94 if fo.rev_causal else 0.76
            wave_eff *= causal_bal

        # Effective HBM bandwidth (modulated by vector width, occupancy, ILP, and epilogue packing)
        vw_bytes = v.vec_width * eb
        if fam in ("elementwise", "reduction", "scan"):
            vec_eff = min(1.0, 0.48 + 0.52 * min(1.0, float(vw_bytes) / 16.0))
            ilp_eff = min(1.0, 0.84 + 0.06 * math.log2(max(1, v.elem_per_thread)) + 0.04 * math.log2(max(1, v.unroll_factor)))
            if fam == "reduction" and fo.sync_mode == "smem_tree":
                ilp_eff *= 0.90
        else:
            vec_eff = min(1.0, 0.78 + 0.22 * min(1.0, float(vw_bytes) / 16.0))
            ilp_eff = 1.0 if not v.packed_epilogue else 1.04

        # Low occupancy hurts memory latency hiding on bandwidth-bound kernels
        occ_bw_factor = min(1.0, 0.55 + 0.90 * min(0.5, theo_occ))
        eff_bw_gbps = max(1.0, hw.hbm_bandwidth_gbps * 0.88 * vec_eff * ilp_eff * occ_bw_factor)

        # Effective compute throughput
        eff_tflops = self._effective_peak_tflops(workload, sched_ir, hw) / spill_penalty
        # Very low occupancy slightly degrades compute latency hiding too
        occ_comp_factor = min(1.0, 0.72 + 0.56 * min(0.5, theo_occ))
        eff_tflops = max(0.05, eff_tflops * occ_comp_factor)

        # Roofline execution times (us)
        compute_time_us = (eff_flops / (eff_tflops * 1e12)) * 1e6 / max(0.15, wave_eff)
        memory_time_us = (float(comm_bytes) / (eff_bw_gbps * 1e9)) * 1e6 / max(0.25, 0.45 + 0.55 * wave_eff)
        # Split-K epilogue reduction launch overhead
        extra_launch_us = (hw.launch_overhead_us * 0.9) if (fam == "gemm" and t.split_k > 1) else 0.0
        launch_us = hw.launch_overhead_us + extra_launch_us

        # Smooth roofline blend (accounts for imperfect compute/memory overlap)
        overlap_alpha = 0.08 if (p.cp_async or p.tma_enabled) else 0.18
        kernel_us = max(compute_time_us, memory_time_us) + overlap_alpha * min(compute_time_us, memory_time_us)
        latency_us = launch_us + kernel_us

        # Bottleneck classification
        if launch_us >= 0.35 * latency_us:
            bottleneck = "latency_bound"
        elif theo_occ < 0.25 and (ctas_per_sm <= 1 or total_ctas < hw.sm_count * 2):
            bottleneck = "occupancy_bound"
        elif memory_time_us >= compute_time_us:
            bottleneck = "memory_bound"
        else:
            bottleneck = "compute_bound"

        ai = float(flops) / float(max(1, comm_bytes))
        ach_tflops = (flops / (latency_us * 1e-6)) / 1e12 if latency_us > 0 else 0.0
        ach_bw = (float(comm_bytes) / (latency_us * 1e-6)) / 1e9 if latency_us > 0 else 0.0

        return PerfPrediction(
            latency_us=latency_us,
            compute_time_us=compute_time_us,
            memory_time_us=memory_time_us,
            launch_overhead_us=launch_us,
            bottleneck=bottleneck,
            estimated_smem_bytes=est_smem,
            estimated_regs_per_thread=est_regs,
            theoretical_occupancy=theo_occ,
            active_ctas_per_sm=ctas_per_sm,
            total_ctas=total_ctas,
            wave_efficiency=wave_eff,
            arithmetic_intensity=ai,
            communication_volume_bytes=comm_bytes,
            achieved_tflops=ach_tflops,
            achieved_bandwidth_gbps=ach_bw,
            legal=True,
            legality_report=leg,
        )


# ============================================================================
# 3. Compact 8–16 Complementary Schedule Portfolios
# ============================================================================

def _gemm_portfolio_catalog(target: str = "cuda") -> List[ScheduleIR]:
    """16 complementary GEMM schedules spanning Pascal FMA, Volta/Turing WMMA,
    Ampere/Ada TC MMA (small/medium/large/tall/wide/split-K/persistent), and
    Hopper/Blackwell WGMMA+TMA+warp-specialised regimes."""
    ws = 64 if target == "rocm" else 32
    return [
        # 1. Pascal-safe compact FMA 32x32 (fits < 48 KiB SMEM, great for small GEMM on sm_61)
        ScheduleIR(
            name="gemm_fma_32x32_s2", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=32, BN=32, BK=16, tile_m=32, tile_n=32, tile_k=16, split_k=1),
            warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="f32", smem_swizzle=2),
            vectorisation=VectorisationStrategy(vec_width=4, elem_per_thread=1, unroll_factor=4),
            pipeline=PipelineStrategy(stages=2, cp_async=False, prefetch_regs=True),
            instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle4"),
        ),
        # 2. Pascal-safe larger FMA 64x64 (high AI on sm_61 medium/large GEMM; 16 KiB SMEM)
        ScheduleIR(
            name="gemm_fma_64x64_s2", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=64, BN=64, BK=16, tile_m=64, tile_n=64, tile_k=16, split_k=1),
            warp=WarpStrategy(warps_per_cta=8, warp_m=2, warp_n=4, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="f32", smem_swizzle=3),
            vectorisation=VectorisationStrategy(vec_width=4, elem_per_thread=1, unroll_factor=4),
            pipeline=PipelineStrategy(stages=2, cp_async=False, prefetch_regs=True),
            instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle4"),
        ),
        # 3. Pascal-safe FMA Split-K=4 (small-M/N, large-K decode regime on sm_61)
        ScheduleIR(
            name="gemm_fma_32x32_splitk4", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=32, BN=32, BK=32, tile_m=32, tile_n=32, tile_k=32, split_k=4),
            warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="f32", smem_swizzle=2),
            vectorisation=VectorisationStrategy(vec_width=4, elem_per_thread=1, unroll_factor=4),
            pipeline=PipelineStrategy(stages=2, cp_async=False, prefetch_regs=False),
            instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="row"),
        ),
        # 4. Volta/Turing WMMA bridge (64x64x16, 4 warps)
        ScheduleIR(
            name="gemm_wmma_64x64_s2", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=64, BN=64, BK=16, tile_m=64, tile_n=64, tile_k=16, split_k=1),
            warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=2),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=2, cp_async=False, prefetch_regs=True, ldmatrix_mode="none"),
            instruction=InstructionStrategy(mma_mode="wmma", mma_shape="m16n16k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle4"),
        ),
        # 5. Ampere/Ada small TC MMA 64x64x32 s3 (high occupancy for small/medium GEMMs)
        ScheduleIR(
            name="gemm_tc_64x64_s3", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=64, BN=64, BK=32, tile_m=64, tile_n=64, tile_k=32, split_k=1),
            warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=3),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle4"),
        ),
        # 6. Ampere/Ada/Blackwell workhorse TC MMA 128x128x32 s3 (48 KiB SMEM!)
        ScheduleIR(
            name="gemm_tc_128x128_s3", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=128, BN=128, BK=32, tile_m=128, tile_n=128, tile_k=32, split_k=1),
            warp=WarpStrategy(warps_per_cta=8, warp_m=2, warp_n=4, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=3),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle8"),
        ),
        # 7. Tall-skinny TC MMA 128x64x32 s4 (M >> N, 48 KiB SMEM)
        ScheduleIR(
            name="gemm_tc_128x64_s4_tall", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=128, BN=64, BK=32, tile_m=128, tile_n=64, tile_k=32, split_k=1),
            warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=3),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=4, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle8"),
        ),
        # 8. Wide-short TC MMA 64x128x32 s4 (N >> M, 48 KiB SMEM)
        ScheduleIR(
            name="gemm_tc_64x128_s4_wide", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=64, BN=128, BK=32, tile_m=64, tile_n=128, tile_k=32, split_k=1),
            warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=3),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=4, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle8"),
        ),
        # 9. Decode / Skinny-M TC MMA Split-K=4 (64x64x32 s3, split_k=4)
        ScheduleIR(
            name="gemm_tc_64x64_splitk4", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=64, BN=64, BK=32, tile_m=64, tile_n=64, tile_k=32, split_k=4),
            warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=3),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle4"),
        ),
        # 10. Persistent high-throughput TC MMA 128x128x64 s3 (96 KiB opt-in SMEM: RTX 3090/4090/5090/A100/H100)
        ScheduleIR(
            name="gemm_tc_128x128x64_s3_persist", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=128, BN=128, BK=64, tile_m=128, tile_n=128, tile_k=64, split_k=1),
            warp=WarpStrategy(warps_per_cta=8, warp_m=2, warp_n=4, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=4, buffer_reuse="epilogue_alias"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2, packed_epilogue=True),
            pipeline=PipelineStrategy(stages=3, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="smem_vec", cta_order="swizzle8", persistent=True),
        ),
        # 11. Hopper / Consumer Blackwell WGMMA + TMA 128x128x64 s3 (96 KiB opt-in SMEM: sm_90a & sm_120!)
        ScheduleIR(
            name="gemm_wgmma_tma_128x128_s3", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=128, BN=128, BK=64, tile_m=128, tile_n=128, tile_k=64, split_k=1),
            warp=WarpStrategy(warps_per_cta=8, warp_m=2, warp_n=4, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=4, buffer_reuse="epilogue_alias"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2, packed_epilogue=True),
            pipeline=PipelineStrategy(stages=3, cp_async=False, prefetch_regs=True, ldmatrix_mode="x4", warp_specialised=True, tma_enabled=True),
            instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n128k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="smem_vec", cta_order="swizzle8", persistent=True, sync_mode="mbarrier"),
        ),
        # 12. Hopper / Datacenter Blackwell giant WGMMA + TMA 128x256x64 s4 (192 KiB SMEM: sm_90a / sm_100)
        ScheduleIR(
            name="gemm_wgmma_tma_128x256_s4", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=128, BN=256, BK=64, tile_m=128, tile_n=256, tile_k=64, split_k=1),
            warp=WarpStrategy(warps_per_cta=8, warp_m=2, warp_n=4, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=4, buffer_reuse="epilogue_alias"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2, packed_epilogue=True),
            pipeline=PipelineStrategy(stages=4, cp_async=False, prefetch_regs=True, ldmatrix_mode="x4", warp_specialised=True, tma_enabled=True),
            instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n128k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="smem_vec", cta_order="swizzle8", persistent=True, sync_mode="mbarrier"),
        ),
        # 13. Hopper / Blackwell compact WGMMA + TMA 64x128x64 s3 (72 KiB SMEM, great for small-M on sm_90a/sm_120)
        ScheduleIR(
            name="gemm_wgmma_tma_64x128_s3", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=64, BN=128, BK=64, tile_m=64, tile_n=128, tile_k=64, split_k=1),
            warp=WarpStrategy(warps_per_cta=4, warp_m=1, warp_n=4, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=4),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=False, prefetch_regs=True, ldmatrix_mode="x4", warp_specialised=True, tma_enabled=True),
            instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n128k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle4", persistent=True, sync_mode="mbarrier"),
        ),
        # 14. Hopper / Blackwell WGMMA + TMA Split-K=4 (64x64x64 s3, skinny-M large-K on sm_90a/sm_120)
        ScheduleIR(
            name="gemm_wgmma_tma_64x64_splitk4", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=64, BN=64, BK=64, tile_m=64, tile_n=64, tile_k=64, split_k=4),
            warp=WarpStrategy(warps_per_cta=4, warp_m=1, warp_n=4, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=4),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=False, prefetch_regs=True, ldmatrix_mode="x4", warp_specialised=True, tma_enabled=True),
            instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n64k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle4", sync_mode="mbarrier"),
        ),
        # 15. Ada/Ampere wide-high-occupancy TC MMA 128x128x32 s4 (64 KiB opt-in SMEM)
        ScheduleIR(
            name="gemm_tc_128x128_s4_persist", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=128, BN=128, BK=32, tile_m=128, tile_n=128, tile_k=32, split_k=1),
            warp=WarpStrategy(warps_per_cta=8, warp_m=2, warp_n=4, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=3, buffer_reuse="epilogue_alias"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2, packed_epilogue=True),
            pipeline=PipelineStrategy(stages=4, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="smem_vec", cta_order="swizzle8", persistent=True),
        ),
        # 16. Pascal-safe FMA 64x32 (tall-skinny on sm_61)
        ScheduleIR(
            name="gemm_fma_64x32_s2", workload_family="gemm", target=target,
            tiling=TilingStrategy(BM=64, BN=32, BK=16, tile_m=64, tile_n=32, tile_k=16, split_k=1),
            warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(smem_prec="f32", smem_swizzle=2),
            vectorisation=VectorisationStrategy(vec_width=4, elem_per_thread=1, unroll_factor=4),
            pipeline=PipelineStrategy(stages=2, cp_async=False, prefetch_regs=True),
            instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast"),
            fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle4"),
        ),
    ]


def _attention_portfolio_catalog(target: str = "cuda") -> List[ScheduleIR]:
    """16 complementary FlashAttention schedules spanning Pascal FMA, Ampere/Ada TC MMA
    (Q-in-reg vs Q-in-SMEM, D=64/128, rev_causal, GQA swizzle, persistent), and Hopper/Blackwell
    WGMMA + TMA + warp specialisation."""
    ws = 64 if target == "rocm" else 32
    return [
        # 1. Pascal-safe FMA BR=32 BC=32 BD=64 Q-smem (< 32 KiB SMEM)
        ScheduleIR(
            name="attn_fma_br32_bc32_d64", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=32, BC=32, BD=64, BM=32, BN=32, BK=32, tile_m=32, tile_n=32, tile_k=32),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="smem", o_resident="reg", smem_prec="f32", smem_swizzle=2, kv_buf_mode="separate", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=4, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=1, cp_async=False, prefetch_regs=False),
            instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True),
        ),
        # 2. Pascal-safe FMA BR=64 BC=32 BD=64 Q-reg (< 24 KiB SMEM, high reuse on sm_61)
        ScheduleIR(
            name="attn_fma_br64_bc32_qreg", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=64, BC=32, BD=64, BM=64, BN=32, BK=32, tile_m=64, tile_n=32, tile_k=32),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="reg", o_resident="reg", smem_prec="f32", smem_swizzle=2, kv_buf_mode="separate", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=4, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=1, cp_async=False, prefetch_regs=True),
            instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True),
        ),
        # 3. Pascal-safe FMA BR=32 BC=16 BD=128 (fits < 48 KiB SMEM even for D=128 on sm_61)
        ScheduleIR(
            name="attn_fma_br32_bc16_d128", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=32, BC=16, BD=128, BM=32, BN=16, BK=32, tile_m=32, tile_n=16, tile_k=32),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="smem", o_resident="reg", smem_prec="f32", smem_swizzle=2, kv_buf_mode="separate", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=4, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=1, cp_async=False),
            instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="gqa_swizzle", rev_causal=True, gqa_swizzle=True),
        ),
        # 4. Ampere/Ada TC MMA BR=64 BC=64 BD=64 Q-reg ring s2 (Bean P4 high-perf preset!)
        ScheduleIR(
            name="attn_tc_br64_bc64_d64_qreg", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=64, BC=64, BD=64, BM=64, BN=64, BK=64, tile_m=64, tile_n=64, tile_k=64),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="reg", o_resident="reg", smem_prec="native", smem_swizzle=3, kv_buf_mode="ring", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=2, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="gqa_swizzle", rev_causal=True, gqa_swizzle=True),
        ),
        # 5. Ampere/Ada TC MMA BR=128 BC=64 BD=64 Q-reg ring s2 (8 warps, long-seq prefill)
        ScheduleIR(
            name="attn_tc_br128_bc64_d64_qreg", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=128, BC=64, BD=64, BM=128, BN=64, BK=64, tile_m=128, tile_n=64, tile_k=64),
            warp=WarpStrategy(warps_per_cta=8, warp_m=8, warp_n=1, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="reg", o_resident="reg", smem_prec="native", smem_swizzle=3, kv_buf_mode="ring", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=2, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True, persistent=True),
        ),
        # 6. Ampere/Ada TC MMA BR=64 BC=64 BD=128 Q-reg ring s2 (48 KiB SMEM, ideal for D=128 on RTX 3090/4090)
        ScheduleIR(
            name="attn_tc_br64_bc64_d128_qreg", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=64, BC=64, BD=128, BM=64, BN=64, BK=64, tile_m=64, tile_n=64, tile_k=64),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="reg", o_resident="reg", smem_prec="native", smem_swizzle=3, kv_buf_mode="ring", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=2, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True),
        ),
        # 7. Ampere/Ada TC MMA BR=128 BC=32 BD=64 Q-smem s3 (8 warps, 3-stage cp.async, optimal on 66..128-SM Ada/Ampere)
        ScheduleIR(
            name="attn_tc_br128_bc32_d64_s3", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=128, BC=32, BD=64, BM=128, BN=32, BK=64, tile_m=128, tile_n=32, tile_k=64),
            warp=WarpStrategy(warps_per_cta=8, warp_m=8, warp_n=1, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="smem", o_resident="reg", smem_prec="native", smem_swizzle=3, kv_buf_mode="shared", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True),
        ),
        # 8. Ampere/Ada TC MMA BR=64 BC=32 BD=128 Q-reg s3 (deep pipeline, 32 KiB SMEM, high occupancy)
        ScheduleIR(
            name="attn_tc_br64_bc32_d128_s3", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=64, BC=32, BD=128, BM=64, BN=32, BK=32, tile_m=64, tile_n=32, tile_k=32),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="reg", o_resident="reg", smem_prec="native", smem_swizzle=3, kv_buf_mode="ring", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="gqa_swizzle", rev_causal=True, gqa_swizzle=True),
        ),
        # 9. Ampere/Ada TC MMA short-seq / decode BR=32 BC=64 BD=128 Q-reg s3 (many CTAs for small S)
        ScheduleIR(
            name="attn_tc_br32_bc64_d128_gqa", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=32, BC=64, BD=128, BM=32, BN=64, BK=64, tile_m=32, tile_n=64, tile_k=64),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="reg", o_resident="reg", smem_prec="native", smem_swizzle=3, kv_buf_mode="ring", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="gqa_swizzle", rev_causal=True, gqa_swizzle=True, persistent=True),
        ),
        # 10. Hopper / Consumer Blackwell WGMMA + TMA BR=128 BC=64 BD=128 Q-reg ring s3 (64 KiB SMEM: sm_90a & sm_120!)
        ScheduleIR(
            name="attn_wgmma_tma_br128_bc64_d128", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=128, BC=64, BD=128, BM=128, BN=64, BK=64, tile_m=128, tile_n=64, tile_k=64),
            warp=WarpStrategy(warps_per_cta=8, warp_m=8, warp_n=1, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="reg", o_resident="reg", smem_prec="native", smem_swizzle=4, kv_buf_mode="ring", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=False, prefetch_regs=True, ldmatrix_mode="x4", warp_specialised=True, tma_enabled=True),
            instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n64k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True, persistent=True, sync_mode="mbarrier"),
        ),
        # 11. Hopper WGMMA + TMA giant BR=128 BC=128 BD=128 Q-smem ring s3 (160 KiB SMEM: sm_90a / sm_100)
        ScheduleIR(
            name="attn_wgmma_tma_br128_bc128_d128", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=128, BC=128, BD=128, BM=128, BN=128, BK=64, tile_m=128, tile_n=128, tile_k=64),
            warp=WarpStrategy(warps_per_cta=8, warp_m=8, warp_n=1, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="smem", o_resident="reg", smem_prec="native", smem_swizzle=4, kv_buf_mode="ring", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=False, prefetch_regs=True, ldmatrix_mode="x4", warp_specialised=True, tma_enabled=True),
            instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n128k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True, persistent=True, sync_mode="mbarrier"),
        ),
        # 12. Hopper / Consumer Blackwell WGMMA + TMA compact BR=64 BC=64 BD=64 Q-reg s3 (32 KiB SMEM, short-seq & D=64)
        ScheduleIR(
            name="attn_wgmma_tma_br64_bc64_d64", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=64, BC=64, BD=64, BM=64, BN=64, BK=64, tile_m=64, tile_n=64, tile_k=64),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="reg", o_resident="reg", smem_prec="native", smem_swizzle=4, kv_buf_mode="ring", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=False, prefetch_regs=True, ldmatrix_mode="x4", warp_specialised=True, tma_enabled=True),
            instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n64k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="gqa_swizzle", rev_causal=True, gqa_swizzle=True, persistent=True, sync_mode="mbarrier"),
        ),
        # 13. Volta/Turing WMMA attention bridge
        ScheduleIR(
            name="attn_wmma_br64_bc32_d64", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=64, BC=32, BD=64, BM=64, BN=32, BK=32, tile_m=64, tile_n=32, tile_k=32),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="smem", o_resident="reg", smem_prec="native", smem_swizzle=2, kv_buf_mode="shared", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=2, cp_async=False, prefetch_regs=True),
            instruction=InstructionStrategy(mma_mode="wmma", mma_shape="m16n16k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True),
        ),
        # 14. Ampere/Ada TC MMA BR=128 BC=64 BD=128 Q-smem shared s2 (64 KiB opt-in SMEM, low reg pressure for D=128)
        ScheduleIR(
            name="attn_tc_br128_bc64_d128_qsmem", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=128, BC=64, BD=128, BM=128, BN=64, BK=64, tile_m=128, tile_n=64, tile_k=64),
            warp=WarpStrategy(warps_per_cta=8, warp_m=8, warp_n=1, threads_per_cta=8 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="smem", o_resident="reg", smem_prec="native", smem_swizzle=3, kv_buf_mode="shared", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=2, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True, persistent=True),
        ),
        # 15. Hopper/Blackwell WGMMA D=128 BR=64 BC=64 s3 (high CTA parallelism for medium S)
        ScheduleIR(
            name="attn_wgmma_tma_br64_bc64_d128", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=64, BC=64, BD=128, BM=64, BN=64, BK=64, tile_m=64, tile_n=64, tile_k=64),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="reg", o_resident="reg", smem_prec="native", smem_swizzle=4, kv_buf_mode="ring", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=3, cp_async=False, prefetch_regs=True, ldmatrix_mode="x4", warp_specialised=True, tma_enabled=True),
            instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n64k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="gqa_swizzle", rev_causal=True, gqa_swizzle=True, persistent=True, sync_mode="mbarrier"),
        ),
        # 16. Pascal-safe FMA BR=64 BC=16 BD=128 Q-reg (low SMEM for D=128 on sm_61)
        ScheduleIR(
            name="attn_fma_br64_bc16_d128_qreg", workload_family="attention", target=target,
            tiling=TilingStrategy(BR=64, BC=16, BD=128, BM=64, BN=16, BK=32, tile_m=64, tile_n=16, tile_k=32),
            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
            residency=ResidencyStrategy(q_resident="reg", o_resident="reg", smem_prec="f32", smem_swizzle=2, kv_buf_mode="separate", buffer_reuse="reg_frag"),
            vectorisation=VectorisationStrategy(vec_width=4, elem_per_thread=1, unroll_factor=2),
            pipeline=PipelineStrategy(stages=1, cp_async=False),
            instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True),
        ),
    ]


def _reduction_elementwise_portfolio_catalog(
    family: str = "reduction",
    target: str = "cuda",
) -> List[ScheduleIR]:
    """16 complementary schedules spanning vectorisation, ILP, warp count, grid-stride,
    and warp_shfl vs smem_tree reduction / scan strategies (portable sm_61..sm_120)."""
    ws = 64 if target == "rocm" else 32
    fam = "elementwise" if family == "elementwise" else "reduction"
    configs = [
        # (name, warps, vec_width, ept, unroll, grid_stride, sync_mode, fast_exp2, smem_prec, rows_per_cta)
        (f"{fam}_w4_v4_e1_u2_shfl",     4,  4, 1, 2, "exact",          "warp_shfl", True,  "f32",    1),
        (f"{fam}_w8_v4_e1_u4_shfl",     8,  4, 1, 4, "exact",          "warp_shfl", True,  "f32",    1),
        (f"{fam}_w8_v8_e2_u4_shfl",     8,  8, 2, 4, "exact",          "warp_shfl", True,  "native", 1),
        (f"{fam}_w4_v8_e2_u4_gs2x",     4,  8, 2, 4, "grid_stride_2x", "warp_shfl", True,  "native", 1),
        (f"{fam}_w8_v8_e4_u4_gs4x",     8,  8, 4, 4, "grid_stride_4x", "warp_shfl", True,  "native", 1),
        (f"{fam}_w16_v4_e2_u4_shfl",   16,  4, 2, 4, "exact",          "warp_shfl", True,  "f32",    1),
        (f"{fam}_w16_v8_e2_u4_shfl",   16,  8, 2, 4, "exact",          "warp_shfl", True,  "native", 1),
        (f"{fam}_w2_v4_e2_u2_shfl",     2,  4, 2, 2, "exact",          "warp_shfl", True,  "f32",    4),
        (f"{fam}_w4_v4_e4_u4_gssm",     4,  4, 4, 4, "grid_stride_sm", "warp_shfl", True,  "f32",    1),
        (f"{fam}_w8_v4_e2_u2_smem",     8,  4, 2, 2, "exact",          "smem_tree", True,  "f32",    1),
        (f"{fam}_w4_v2_e2_u2_ieee",     4,  2, 2, 2, "exact",          "warp_shfl", False, "f32",    1),
        (f"{fam}_w4_v1_e1_u2_scalar",   4,  1, 1, 2, "exact",          "warp_shfl", False, "f32",    1),
        (f"{fam}_w8_v4_e4_u4_gs4x",     8,  4, 4, 4, "grid_stride_4x", "warp_shfl", True,  "f32",    1),
        (f"{fam}_w16_v8_e4_u4_gs2x",   16,  8, 4, 4, "grid_stride_2x", "warp_shfl", True,  "native", 1),
        (f"{fam}_w4_v8_e1_u2_row8",     4,  8, 1, 2, "exact",          "warp_shfl", True,  "native", 8),
        (f"{fam}_w8_v8_e2_u2_scan",     8,  8, 2, 2, "exact",          "warp_shfl", True,  "native", 1),
    ]
    out: List[ScheduleIR] = []
    for nm, warps, vw, ept, unroll, gs, sync_m, fexp, sprec, rpc in configs:
        out.append(
            ScheduleIR(
                name=nm, workload_family=fam, target=target,
                tiling=TilingStrategy(BM=1, BN=warps * ws * vw, BK=1, tile_m=1, tile_n=warps * ws * vw, tile_k=1),
                warp=WarpStrategy(warps_per_cta=warps, warp_m=1, warp_n=warps, threads_per_cta=warps * ws, wave_size=ws),
                residency=ResidencyStrategy(smem_prec=sprec, smem_swizzle=0),
                vectorisation=VectorisationStrategy(vec_width=vw, elem_per_thread=ept, unroll_factor=unroll, grid_stride=gs),
                pipeline=PipelineStrategy(stages=1, cp_async=False),
                instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast" if fexp else "ieee", fast_exp2=fexp),
                fusion_order=FusionAndOrderStrategy(
                    cta_order="persistent" if gs != "exact" else "row",
                    persistent=(gs != "exact"),
                    sync_mode=sync_m,
                    scan_strategy="warp_scan" if "scan" in nm else "none",
                ),
                node_bindings={"rows_per_cta": rpc} if rpc > 1 else {},
            )
        )
    return out


def build_schedule_portfolio(
    workload_family: str,
    size: int = 12,
    target: str = "cuda",
) -> List[ScheduleIR]:
    """Build a compact 8–16 complementary schedule portfolio for `workload_family`
    (`'gemm'`, `'attention'`, `'reduction'`, `'elementwise'`, or `'reduction_elementwise'`).

    Designed to cover diverse tiling, pipeline, residency, and ISA regimes for zero-shot
    transfer across both legacy (sm_61) and next-generation (sm_89, sm_90a, sm_120) GPUs.
    """
    if size < 8 or size > 16:
        raise ValueError(f"Portfolio size must be in [8, 16], got {size}")
    fam = (workload_family or "gemm").strip().lower()
    if fam == "gemm":
        cat = _gemm_portfolio_catalog(target=target)
    elif fam == "attention":
        cat = _attention_portfolio_catalog(target=target)
    elif fam in ("reduction", "scan"):
        cat = _reduction_elementwise_portfolio_catalog("reduction", target=target)
    elif fam in ("elementwise", "ew"):
        cat = _reduction_elementwise_portfolio_catalog("elementwise", target=target)
    elif fam in ("reduction_elementwise", "memory"):
        red = _reduction_elementwise_portfolio_catalog("reduction", target=target)
        ew = _reduction_elementwise_portfolio_catalog("elementwise", target=target)
        cat = []
        for a, b in zip(red, ew):
            cat.append(a)
            cat.append(b)
    else:
        raise ValueError(f"Unsupported workload_family {workload_family!r}")
    return cat[:size]


# ============================================================================
# 4. Automatic Schedule Selection
# ============================================================================

def select_best_schedule(
    workload: WorkloadDesc,
    hw: HardwareSpec,
    candidates: Optional[Sequence[ScheduleIR]] = None,
    model: Optional[AnalyticalPerfModel] = None,
) -> Tuple[ScheduleIR, PerfPrediction, List[Tuple[ScheduleIR, PerfPrediction]]]:
    """Select the lowest-latency legal schedule for `(workload, hw)` using `AnalyticalPerfModel`."""
    perf_model = model or AnalyticalPerfModel()
    cands = list(candidates) if candidates is not None else build_schedule_portfolio(
        workload.family, size=12, target=hw.backend
    )
    scored: List[Tuple[ScheduleIR, PerfPrediction]] = []
    for c in cands:
        pred = perf_model.predict(workload, c, hw)
        scored.append((c, pred))

    legal_scored = [(c, pr) for c, pr in scored if pr.legal]
    if not legal_scored:
        raise ValueError(
            f"No legal schedule found among {len(cands)} candidate(s) for "
            f"workload={workload.name!r} on hardware={hw.arch!r}"
        )

    legal_scored.sort(key=lambda item: item[1].latency_us)
    scored.sort(key=lambda item: (0 if item[1].legal else 1, item[1].latency_us))
    best_sched, best_pred = legal_scored[0]
    return best_sched, best_pred, scored


# ============================================================================
# 5. Persistent Disk Cache, Lightweight Autotuner, and Deterministic Replay
# ============================================================================

@dataclass
class CacheEntry:
    cache_key: str
    kernel_hash: str
    dims: Dict[str, int]
    hw_fingerprint: str
    sched_version: str
    schedule: ScheduleIR
    metrics: Dict[str, Any]
    measured: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "kernel_hash": self.kernel_hash,
            "dims": dict(self.dims),
            "hw_fingerprint": self.hw_fingerprint,
            "sched_version": self.sched_version,
            "schedule": self.schedule.to_dict(),
            "metrics": dict(self.metrics),
            "measured": bool(self.measured),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CacheEntry":
        return cls(
            cache_key=str(data["cache_key"]),
            kernel_hash=str(data["kernel_hash"]),
            dims={str(k): int(v) for k, v in data["dims"].items()},
            hw_fingerprint=str(data["hw_fingerprint"]),
            sched_version=str(data.get("sched_version", "0.3")),
            schedule=ScheduleIR.from_dict(data["schedule"]),
            metrics=dict(data.get("metrics", {})),
            measured=bool(data.get("measured", False)),
        )


class ScheduleCache:
    """Persistent JSON disk cache keyed by `(kernel_hash, dims, hw_fingerprint, sched_version)`."""

    def __init__(self, cache_path: Path | str):
        self.cache_path = Path(cache_path)
        self._entries: Dict[str, CacheEntry] = {}
        if self.cache_path.exists():
            self.load()

    @staticmethod
    def make_key(
        kernel_hash: str,
        dims: Dict[str, int],
        hw_fingerprint: str,
        sched_version: str = "0.3",
    ) -> str:
        dims_norm = {str(k): int(v) for k, v in sorted(dims.items())}
        payload = {
            "kernel_hash": str(kernel_hash),
            "dims": dims_norm,
            "hw_fingerprint": str(hw_fingerprint),
            "sched_version": str(sched_version),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def load(self) -> None:
        if not self.cache_path.exists():
            self._entries = {}
            return
        raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        entries_raw = raw.get("entries", {}) if isinstance(raw, dict) else {}
        self._entries = {k: CacheEntry.from_dict(v) for k, v in entries_raw.items()}

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": "bean_schedule_cache_v0.3",
            "entries": {k: v.to_dict() for k, v in sorted(self._entries.items())},
        }
        tmp = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")
        os.replace(tmp, self.cache_path)

    def get(
        self,
        kernel_hash: str,
        dims: Dict[str, int],
        hw_fingerprint: str,
        sched_version: str = "0.3",
    ) -> Optional[CacheEntry]:
        key = self.make_key(kernel_hash, dims, hw_fingerprint, sched_version)
        return self._entries.get(key)

    def put(
        self,
        kernel_hash: str,
        dims: Dict[str, int],
        hw_fingerprint: str,
        sched_ir: ScheduleIR,
        metrics: Dict[str, Any],
        sched_version: str = "0.3",
        measured: bool = False,
    ) -> CacheEntry:
        key = self.make_key(kernel_hash, dims, hw_fingerprint, sched_version)
        entry = CacheEntry(
            cache_key=key,
            kernel_hash=kernel_hash,
            dims={str(k): int(v) for k, v in sorted(dims.items())},
            hw_fingerprint=hw_fingerprint,
            sched_version=sched_version,
            schedule=sched_ir,
            metrics=dict(metrics),
            measured=bool(measured),
        )
        self._entries[key] = entry
        self.save()
        return entry

    def clear(self) -> None:
        self._entries.clear()
        if self.cache_path.exists():
            self.cache_path.unlink()

    def __len__(self) -> int:
        return len(self._entries)

    def keys(self) -> List[str]:
        return sorted(self._entries.keys())


@dataclass(frozen=True)
class AutotuneResult:
    schedule: ScheduleIR
    prediction: PerfPrediction
    latency_us: float
    measured: bool
    cache_hit: bool
    cache_key: str
    candidates_evaluated: int
    candidates_benchmarked: int


def autotune_schedule(
    workload: WorkloadDesc,
    hw: HardwareSpec,
    candidates: Optional[Sequence[ScheduleIR]] = None,
    cache: Optional[ScheduleCache] = None,
    bench_fn: Optional[Callable[[ScheduleIR, WorkloadDesc, HardwareSpec], float]] = None,
    top_k_bench: int = 4,
    force_retune: bool = False,
    sched_version: str = "0.3",
    model: Optional[AnalyticalPerfModel] = None,
) -> AutotuneResult:
    """Lightweight hardware-adaptive autotuner with persistent JSON disk caching and
    optional live GPU timing callback (`bench_fn(sched_ir, workload, hw) -> latency_us`)."""
    perf_model = model or AnalyticalPerfModel()
    k_hash = workload.kernel_hash()
    hw_fp = hw.fingerprint()
    c_key = ScheduleCache.make_key(k_hash, workload.dims, hw_fp, sched_version)

    if cache is not None and not force_retune:
        entry = cache.get(k_hash, workload.dims, hw_fp, sched_version)
        if entry is not None:
            pred = perf_model.predict(workload, entry.schedule, hw)
            if pred.legal:
                lat = float(entry.metrics.get("latency_us", pred.latency_us))
                return AutotuneResult(
                    schedule=entry.schedule,
                    prediction=pred,
                    latency_us=lat,
                    measured=entry.measured,
                    cache_hit=True,
                    cache_key=c_key,
                    candidates_evaluated=0,
                    candidates_benchmarked=0,
                )

    best_sched, best_pred, ranked = select_best_schedule(
        workload, hw, candidates=candidates, model=perf_model
    )
    legal_ranked = [(c, pr) for c, pr in ranked if pr.legal]

    chosen_sched = best_sched
    chosen_pred = best_pred
    chosen_lat = best_pred.latency_us
    is_measured = False
    n_benched = 0

    if bench_fn is not None:
        bench_pool = legal_ranked[: max(1, int(top_k_bench))]
        best_meas_lat = math.inf
        for cand, pr in bench_pool:
            t_us = float(bench_fn(cand, workload, hw))
            n_benched += 1
            if math.isfinite(t_us) and t_us > 0.0 and t_us < best_meas_lat:
                best_meas_lat = t_us
                chosen_sched = cand
                chosen_pred = pr
                chosen_lat = t_us
                is_measured = True

    if cache is not None:
        cache.put(
            kernel_hash=k_hash,
            dims=workload.dims,
            hw_fingerprint=hw_fp,
            sched_ir=chosen_sched,
            metrics={
                "latency_us": chosen_lat,
                "predicted_latency_us": chosen_pred.latency_us,
                "bottleneck": chosen_pred.bottleneck,
                "schedule_hash": chosen_sched.schedule_hash(),
                "hw_arch": hw.arch,
                "hw_measured": hw.measured,
            },
            sched_version=sched_version,
            measured=is_measured,
        )

    return AutotuneResult(
        schedule=chosen_sched,
        prediction=chosen_pred,
        latency_us=chosen_lat,
        measured=is_measured,
        cache_hit=False,
        cache_key=c_key,
        candidates_evaluated=len(ranked),
        candidates_benchmarked=n_benched,
    )


def replay_cached_schedule(
    workload: WorkloadDesc,
    hw: HardwareSpec,
    cache: ScheduleCache,
    sched_version: str = "0.3",
) -> Optional[Tuple[ScheduleIR, Dict[str, Any]]]:
    """Deterministically replay a cached schedule from disk and verify legality on `hw`."""
    entry = cache.get(workload.kernel_hash(), workload.dims, hw.fingerprint(), sched_version)
    if entry is None:
        return None
    leg = check_schedule_ir_legality(entry.schedule, hw, problem_dims=workload.dims)
    if not leg.legal:
        return None
    return entry.schedule, dict(entry.metrics)


# ============================================================================
# 6. Dense Oracle Pool & Zero-Shot Portfolio Transfer Evaluation
# ============================================================================

def _build_dense_oracle_pool(workload_family: str, target: str = "cuda") -> List[ScheduleIR]:
    """Construct a dense reference oracle pool (60-120 schedules) to measure portfolio regret."""
    fam = workload_family.lower()
    ws = 64 if target == "rocm" else 32
    pool: List[ScheduleIR] = list(build_schedule_portfolio(fam, size=16, target=target))
    seen = {s.schedule_hash() for s in pool}

    def add(s: ScheduleIR) -> None:
        h = s.schedule_hash()
        if h not in seen:
            seen.add(h)
            pool.append(s)

    if fam == "gemm":
        # Dense grid over FMA, WMMA, TC_MMA, and WGMMA regimes
        for bm, bn in ((32, 32), (64, 32), (32, 64), (64, 64)):
            for bk in (16, 32):
                for sk in (1, 2, 4):
                    warps = 8 if (bm * bn >= 4096) else 4
                    add(ScheduleIR(
                        name=f"oracle_fma_{bm}x{bn}x{bk}_sk{sk}", workload_family="gemm", target=target,
                        tiling=TilingStrategy(BM=bm, BN=bn, BK=bk, tile_m=bm, tile_n=bn, tile_k=bk, split_k=sk),
                        warp=WarpStrategy(warps_per_cta=warps, warp_m=2, warp_n=warps // 2, threads_per_cta=warps * ws, wave_size=ws),
                        residency=ResidencyStrategy(smem_prec="f32", smem_swizzle=2),
                        vectorisation=VectorisationStrategy(vec_width=4, elem_per_thread=1, unroll_factor=4),
                        pipeline=PipelineStrategy(stages=2, cp_async=False, prefetch_regs=True),
                        instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast"),
                        fusion_order=FusionAndOrderStrategy(epilogue_fusion="direct", cta_order="swizzle4"),
                    ))
        for bm, bn in ((64, 64), (128, 64), (64, 128), (128, 128)):
            for bk in (32, 64):
                for st in (2, 3, 4):
                    for sk in (1, 4):
                        if sk > 1 and (bm > 64 or bn > 64 or bk > 32):
                            continue
                        warps = 8 if (bm * bn >= 16384) else 4
                        add(ScheduleIR(
                            name=f"oracle_tc_{bm}x{bn}x{bk}_s{st}_sk{sk}", workload_family="gemm", target=target,
                            tiling=TilingStrategy(BM=bm, BN=bn, BK=bk, tile_m=bm, tile_n=bn, tile_k=bk, split_k=sk),
                            warp=WarpStrategy(warps_per_cta=warps, warp_m=2, warp_n=warps // 2, threads_per_cta=warps * ws, wave_size=ws),
                            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=3, buffer_reuse="epilogue_alias"),
                            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2, packed_epilogue=(bm == 128 and bn == 128)),
                            pipeline=PipelineStrategy(stages=st, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
                            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast"),
                            fusion_order=FusionAndOrderStrategy(epilogue_fusion="smem_vec" if (bm == 128 and bn == 128) else "direct", cta_order="swizzle8", persistent=(bm == 128 and bn == 128)),
                        ))
        for bm, bn in ((64, 64), (64, 128), (128, 128), (128, 256)):
            for st in (3, 4):
                warps = 8 if bm >= 128 else 4
                add(ScheduleIR(
                    name=f"oracle_wgmma_{bm}x{bn}_s{st}", workload_family="gemm", target=target,
                    tiling=TilingStrategy(BM=bm, BN=bn, BK=64, tile_m=bm, tile_n=bn, tile_k=64, split_k=1),
                    warp=WarpStrategy(warps_per_cta=warps, warp_m=2 if warps == 8 else 1, warp_n=4, threads_per_cta=warps * ws, wave_size=ws),
                    residency=ResidencyStrategy(smem_prec="native", smem_swizzle=4, buffer_reuse="epilogue_alias"),
                    vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2, packed_epilogue=(bm >= 128)),
                    pipeline=PipelineStrategy(stages=st, cp_async=False, prefetch_regs=True, ldmatrix_mode="x4", warp_specialised=True, tma_enabled=True),
                    instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n128k16" if bn >= 128 else "m64n64k16", fp_contract="fast"),
                    fusion_order=FusionAndOrderStrategy(epilogue_fusion="smem_vec" if bm >= 128 else "direct", cta_order="swizzle8", persistent=True, sync_mode="mbarrier"),
                ))

    elif fam == "attention":
        for br in (32, 64):
            for bc in (16, 32, 64):
                for bd in (64, 128):
                    for qres in ("smem", "reg"):
                        add(ScheduleIR(
                            name=f"oracle_attn_fma_{br}x{bc}x{bd}_{qres}", workload_family="attention", target=target,
                            tiling=TilingStrategy(BR=br, BC=bc, BD=bd, BM=br, BN=bc, BK=32, tile_m=br, tile_n=bc, tile_k=32),
                            warp=WarpStrategy(warps_per_cta=4, warp_m=4, warp_n=1, threads_per_cta=4 * ws, wave_size=ws),
                            residency=ResidencyStrategy(q_resident=qres, o_resident="reg", smem_prec="f32", smem_swizzle=2, kv_buf_mode="separate", buffer_reuse="reg_frag"),
                            vectorisation=VectorisationStrategy(vec_width=4, elem_per_thread=1, unroll_factor=2),
                            pipeline=PipelineStrategy(stages=1, cp_async=False, prefetch_regs=True),
                            instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
                            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True),
                        ))
        for br in (32, 64, 128):
            for bc in (32, 64):
                for bd in (64, 128):
                    for st in (2, 3):
                        for qres in ("reg", "smem"):
                            warps = 8 if br == 128 else 4
                            add(ScheduleIR(
                                name=f"oracle_attn_tc_{br}x{bc}x{bd}_s{st}_{qres}", workload_family="attention", target=target,
                                tiling=TilingStrategy(BR=br, BC=bc, BD=bd, BM=br, BN=bc, BK=64, tile_m=br, tile_n=bc, tile_k=64),
                                warp=WarpStrategy(warps_per_cta=warps, warp_m=warps, warp_n=1, threads_per_cta=warps * ws, wave_size=ws),
                                residency=ResidencyStrategy(q_resident=qres, o_resident="reg", smem_prec="native", smem_swizzle=3, kv_buf_mode="ring", buffer_reuse="reg_frag"),
                                vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
                                pipeline=PipelineStrategy(stages=st, cp_async=True, prefetch_regs=True, ldmatrix_mode="x4"),
                                instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
                                fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True, persistent=(br >= 64)),
                            ))
        for br in (64, 128):
            for bc in (64, 128):
                for bd in (64, 128):
                    for qres in ("reg", "smem"):
                        warps = 8 if br == 128 else 4
                        add(ScheduleIR(
                            name=f"oracle_attn_wgmma_{br}x{bc}x{bd}_{qres}", workload_family="attention", target=target,
                            tiling=TilingStrategy(BR=br, BC=bc, BD=bd, BM=br, BN=bc, BK=64, tile_m=br, tile_n=bc, tile_k=64),
                            warp=WarpStrategy(warps_per_cta=warps, warp_m=warps, warp_n=1, threads_per_cta=warps * ws, wave_size=ws),
                            residency=ResidencyStrategy(q_resident=qres, o_resident="reg", smem_prec="native", smem_swizzle=4, kv_buf_mode="ring", buffer_reuse="reg_frag"),
                            vectorisation=VectorisationStrategy(vec_width=8, elem_per_thread=1, unroll_factor=2),
                            pipeline=PipelineStrategy(stages=3, cp_async=False, prefetch_regs=True, ldmatrix_mode="x4", warp_specialised=True, tma_enabled=True),
                            instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n128k16" if bc >= 128 else "m64n64k16", fp_contract="fast", fast_exp2=True, lazy_rescale=True, hoisted_mask=True),
                            fusion_order=FusionAndOrderStrategy(cta_order="rev_causal", rev_causal=True, gqa_swizzle=True, persistent=True, sync_mode="mbarrier"),
                        ))

    else:  # reduction / elementwise
        for warps in (2, 4, 8, 16):
            for vw in (1, 2, 4, 8):
                for ept in (1, 2, 4):
                    for gs in ("exact", "grid_stride_2x", "grid_stride_4x"):
                        sprec = "native" if vw == 8 else "f32"
                        add(ScheduleIR(
                            name=f"oracle_{fam}_w{warps}_v{vw}_e{ept}_{gs}", workload_family=fam, target=target,
                            tiling=TilingStrategy(BM=1, BN=warps * ws * vw, BK=1, tile_m=1, tile_n=warps * ws * vw, tile_k=1),
                            warp=WarpStrategy(warps_per_cta=warps, warp_m=1, warp_n=warps, threads_per_cta=warps * ws, wave_size=ws),
                            residency=ResidencyStrategy(smem_prec=sprec, smem_swizzle=0),
                            vectorisation=VectorisationStrategy(vec_width=vw, elem_per_thread=ept, unroll_factor=4, grid_stride=gs),
                            pipeline=PipelineStrategy(stages=1, cp_async=False),
                            instruction=InstructionStrategy(mma_mode="fma", mma_shape="none", fp_contract="fast", fast_exp2=True),
                            fusion_order=FusionAndOrderStrategy(cta_order="persistent" if gs != "exact" else "row", persistent=(gs != "exact"), sync_mode="warp_shfl"),
                        ))
    return pool


@dataclass(frozen=True)
class WorkloadTransferItem:
    workload_name: str
    oracle_schedule: str
    oracle_latency_us: float
    portfolio_schedule: str
    portfolio_latency_us: float
    regret_pct: float
    retention_ratio: float
    naive_train_schedule: str
    naive_legal_on_target: bool
    naive_regret_pct: Optional[float]


@dataclass(frozen=True)
class PortfolioTransferReport:
    train_arch: str
    target_arch: str
    train_hw_measured: bool
    target_hw_measured: bool
    target_hw_synthetic: bool
    portfolio_size: int
    oracle_pool_size: int
    num_workloads: int
    legal_coverage: float
    mean_regret_pct: float
    median_regret_pct: float
    max_regret_pct: float
    geomean_retention: float
    naive_transfer_legal_rate: float
    naive_transfer_mean_regret_pct: Optional[float]
    per_workload: Tuple[WorkloadTransferItem, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "train_arch": self.train_arch,
            "target_arch": self.target_arch,
            "train_hw_measured": self.train_hw_measured,
            "target_hw_measured": self.target_hw_measured,
            "target_hw_synthetic": self.target_hw_synthetic,
            "portfolio_size": self.portfolio_size,
            "oracle_pool_size": self.oracle_pool_size,
            "num_workloads": self.num_workloads,
            "legal_coverage": round(self.legal_coverage, 4),
            "mean_regret_pct": round(self.mean_regret_pct, 3),
            "median_regret_pct": round(self.median_regret_pct, 3),
            "max_regret_pct": round(self.max_regret_pct, 3),
            "geomean_retention": round(self.geomean_retention, 4),
            "naive_transfer_legal_rate": round(self.naive_transfer_legal_rate, 4),
            "naive_transfer_mean_regret_pct": (
                round(self.naive_transfer_mean_regret_pct, 3)
                if self.naive_transfer_mean_regret_pct is not None
                else None
            ),
            "per_workload": [asdict(item) for item in self.per_workload],
        }


def evaluate_portfolio_transfer(
    portfolio: Sequence[ScheduleIR],
    train_hw: HardwareSpec,
    target_hw: HardwareSpec,
    workloads: Sequence[WorkloadDesc],
    oracle_pool: Optional[Sequence[ScheduleIR]] = None,
    model: Optional[AnalyticalPerfModel] = None,
) -> PortfolioTransferReport:
    """Evaluate zero-shot transfer of a compact `portfolio` to `target_hw` vs a dense oracle pool,
    contrasting portfolio adaptation against naive single-schedule transfer from `train_hw`.

    Explicitly records whether `train_hw` and `target_hw` are physically measured vs synthetic contracts.
    """
    perf_model = model or AnalyticalPerfModel()
    if not workloads:
        raise ValueError("workloads must be non-empty")

    # Build combined oracle pool covering all workload families present
    if oracle_pool is not None:
        oracle_cands = list(oracle_pool)
    else:
        oracle_cands = []
        seen_h: set[str] = set()
        for fam in sorted({w.family.lower() for w in workloads}):
            for s in _build_dense_oracle_pool(fam, target=target_hw.backend):
                h = s.schedule_hash()
                if h not in seen_h:
                    seen_h.add(h)
                    oracle_cands.append(s)
        # Ensure oracle always dominates or equals portfolio
        for s in portfolio:
            h = s.schedule_hash()
            if h not in seen_h:
                seen_h.add(h)
                oracle_cands.append(s)

    items: List[WorkloadTransferItem] = []
    regrets: List[float] = []
    retentions: List[float] = []
    legal_count = 0
    naive_legal_count = 0
    naive_regrets: List[float] = []

    for wl in workloads:
        fam_oracle = [s for s in oracle_cands if s.workload_family.lower() == wl.family.lower()] or oracle_cands
        oracle_sched, oracle_pred, _ = select_best_schedule(wl, target_hw, candidates=fam_oracle, model=perf_model)

        # Best legal schedule in the compact portfolio on target_hw (zero-shot transfer)
        fam_port = [s for s in portfolio if s.workload_family.lower() == wl.family.lower()] or list(portfolio)
        try:
            port_sched, port_pred, _ = select_best_schedule(wl, target_hw, candidates=fam_port, model=perf_model)
            legal_count += 1
            regret = max(0.0, (port_pred.latency_us - oracle_pred.latency_us) / max(1e-9, oracle_pred.latency_us) * 100.0)
            retention = min(1.0, oracle_pred.latency_us / max(1e-9, port_pred.latency_us))
            p_name = port_sched.name or port_sched.schedule_hash()[:10]
            p_lat = port_pred.latency_us
        except ValueError:
            regret = 100.0
            retention = 0.0
            p_name = "<none_legal>"
            p_lat = math.inf

        regrets.append(regret)
        retentions.append(max(1e-6, retention))

        # Naive baseline: pick single train_hw winner from oracle/portfolio and run directly on target_hw
        try:
            train_sched, _, _ = select_best_schedule(wl, train_hw, candidates=fam_port, model=perf_model)
        except ValueError:
            train_sched = fam_port[0]
        naive_pred = perf_model.predict(wl, train_sched, target_hw)
        if naive_pred.legal:
            naive_legal_count += 1
            n_reg = max(0.0, (naive_pred.latency_us - oracle_pred.latency_us) / max(1e-9, oracle_pred.latency_us) * 100.0)
            naive_regrets.append(n_reg)
        else:
            n_reg = None

        items.append(
            WorkloadTransferItem(
                workload_name=wl.name,
                oracle_schedule=oracle_sched.name or oracle_sched.schedule_hash()[:10],
                oracle_latency_us=oracle_pred.latency_us,
                portfolio_schedule=p_name,
                portfolio_latency_us=p_lat,
                regret_pct=regret,
                retention_ratio=retention,
                naive_train_schedule=train_sched.name or train_sched.schedule_hash()[:10],
                naive_legal_on_target=naive_pred.legal,
                naive_regret_pct=n_reg,
            )
        )

    sorted_reg = sorted(regrets)
    mid = len(sorted_reg) // 2
    median_reg = (
        sorted_reg[mid]
        if len(sorted_reg) % 2 == 1
        else 0.5 * (sorted_reg[mid - 1] + sorted_reg[mid])
    )
    geomean_ret = math.exp(sum(math.log(r) for r in retentions) / len(retentions))

    return PortfolioTransferReport(
        train_arch=train_hw.arch,
        target_arch=target_hw.arch,
        train_hw_measured=train_hw.measured,
        target_hw_measured=target_hw.measured,
        target_hw_synthetic=target_hw.synthetic,
        portfolio_size=len(portfolio),
        oracle_pool_size=len(oracle_cands),
        num_workloads=len(workloads),
        legal_coverage=float(legal_count) / float(len(workloads)),
        mean_regret_pct=sum(regrets) / len(regrets),
        median_regret_pct=median_reg,
        max_regret_pct=max(regrets),
        geomean_retention=geomean_ret,
        naive_transfer_legal_rate=float(naive_legal_count) / float(len(workloads)),
        naive_transfer_mean_regret_pct=(
            sum(naive_regrets) / len(naive_regrets) if naive_regrets else None
        ),
        per_workload=tuple(items),
    )


# ============================================================================
# 6. Megakernel Compositional Cost Model & GPU Telemetry Summary (Bean v0.4)
# ============================================================================

@dataclass(frozen=True)
class MegaNodeCost:
    """Analytical per-node cost estimate inside a composed megakernel."""
    node_id: str
    op_name: str
    num_tiles: int
    compute_us: float
    memory_us: float
    sync_us: float
    total_us: float
    bytes_transferred: int
    est_regs: int
    smem_bytes: int
    occupancy_blocks_per_sm: int


@dataclass(frozen=True)
class MegaCostPrediction:
    """Compositional analytical cost prediction for a `MegaGraph` + schedule.

    Strictly separates `evidence_kind="analytical_estimate"` from Lean-certified
    model bounds (`certified_model_bound`) and physical GPU measurements
    (`physical_measurement`).
    """
    graph_name: str
    arch: str
    scheduling_mode: str
    num_ctas: int
    num_layers: int
    evidence_kind: str                          # Always "analytical_estimate" here
    critical_path_us: float
    total_work_us: float
    sync_overhead_us: float
    inter_task_comm_bytes: int
    standalone_baseline_us: float               # Estimated standalone multi-kernel + launch overhead
    predicted_speedup_vs_standalone: float
    bottleneck_regime: str                      # "memory_bound" | "compute_bound" | "sync_bound" | "occupancy_bound"
    max_tile_regs: int
    max_tile_smem_bytes: int
    estimated_blocks_per_sm: int
    per_node: Tuple[MegaNodeCost, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_name": self.graph_name,
            "arch": self.arch,
            "scheduling_mode": self.scheduling_mode,
            "num_ctas": self.num_ctas,
            "num_layers": self.num_layers,
            "evidence_kind": self.evidence_kind,
            "critical_path_us": round(self.critical_path_us, 3),
            "total_work_us": round(self.total_work_us, 3),
            "sync_overhead_us": round(self.sync_overhead_us, 3),
            "inter_task_comm_bytes": self.inter_task_comm_bytes,
            "standalone_baseline_us": round(self.standalone_baseline_us, 3),
            "predicted_speedup_vs_standalone": round(self.predicted_speedup_vs_standalone, 4),
            "bottleneck_regime": self.bottleneck_regime,
            "max_tile_regs": self.max_tile_regs,
            "max_tile_smem_bytes": self.max_tile_smem_bytes,
            "estimated_blocks_per_sm": self.estimated_blocks_per_sm,
            "per_node": [asdict(n) for n in self.per_node],
        }


def predict_megakernel_cost(
    graph: Any,
    dims: Dict[str, int],
    hw: HardwareSpec,
    *,
    tile_contracts: Optional[Dict[str, Dict[str, Any]]] = None,
    scheduling_mode: str = "static",
    num_ctas: Optional[int] = None,
    launch_overhead_us: float = 4.5,
) -> MegaCostPrediction:
    """Analytical compositional cost model over `MegaGraph` + `HardwareSpec`.

    Models per-node compute/memory/register/SMEM occupancy, cross-CTA
    release/acquire sync latency, DAG critical path, L2/GMEM inter-task
    communication traffic, and multi-layer launch-overhead amortisation.
    """
    topo = graph.validate()
    nmap = graph.node_map()
    bmap = graph.buffer_map()
    contracts = tile_contracts or {}

    def _eval_d(v: Any) -> int:
        if isinstance(v, int):
            return max(1, v)
        s = str(v).strip()
        if s.lstrip("-").isdigit():
            return max(1, int(s))
        if s in dims:
            return max(1, int(dims[s]))
        ns = {"__builtins__": {}, "cdiv": lambda a, b: (int(a) + int(b) - 1) // max(1, int(b))}
        ns.update({k: int(val) for k, val in dims.items()})
        return max(1, int(eval(s, ns, {})))

    max_regs = 32
    max_smem = 0
    block_threads = 128
    for c in contracts.values():
        max_regs = max(max_regs, int(c.get("est_regs_per_thread", 32)))
        max_smem = max(max_smem, int(c.get("smem_bytes", 0)))
        block_threads = int(c.get("block_threads", block_threads))

    # Linked-kernel occupancy is constrained by the worst-case tile register & SMEM footprint
    regs_per_cta = max(1, block_threads * max_regs)
    blks_by_regs = max(1, int(getattr(hw, "max_regs_per_block", 65536)) // regs_per_cta)
    blks_by_thr = max(1, int(hw.max_threads_per_sm) // max(1, block_threads))
    blks_by_smem = max(1, int(hw.max_smem_per_sm) // max(1, max_smem)) if max_smem > 0 else int(hw.max_blocks_per_sm)
    est_blks_per_sm = max(1, min(int(hw.max_blocks_per_sm), blks_by_regs, blks_by_thr, blks_by_smem))
    eff_ctas = int(num_ctas) if (num_ctas is not None and num_ctas > 0) else (est_blks_per_sm * max(1, int(hw.sm_count)))

    bw_bytes_per_us = max(1.0, float(hw.hbm_bandwidth_gbps) * 1e3)  # GB/s == bytes/ns -> *1e3 = bytes/us
    peak_flops_per_us = max(1.0, float(hw.bf16_tflops or hw.fp32_tflops or 10.0) * 1e6)

    # Cross-CTA sync cost model (GPU-scope fence + atomicAdd + spin latency)
    per_edge_sync_us = 1.2 if scheduling_mode == "static" else 1.8
    in_dep_count: Dict[str, int] = {nid: 0 for nid in topo}
    inter_task_bytes = 0
    for e in graph.edges:
        if e.kind == "tile_dep":
            in_dep_count[e.dst_node] += 1
            buf = bmap[e.buffer]
            inter_task_bytes += buf.num_bytes_concrete(dims)

    num_layers = 1
    loop_nodes: set[str] = set()
    for lp in graph.layer_loops:
        num_layers = max(num_layers, _eval_d(lp.num_layers_dim))
        loop_nodes.update(lp.body_node_ids)

    node_costs: List[MegaNodeCost] = []
    node_cost_map: Dict[str, MegaNodeCost] = {}
    for nid in topo:
        n = nmap[nid]
        gx, gy, gz = _eval_d(n.grid_dims[0]), _eval_d(n.grid_dims[1]), _eval_d(n.grid_dims[2])
        ntiles = gx * gy * gz
        n_bytes = 0
        for b_bind in list(n.input_bindings.values()) + list(n.output_bindings.values()):
            n_bytes += bmap[b_bind.buffer].num_bytes_concrete(dims)
        # Wave quantization across persistent CTAs
        waves = math.ceil(ntiles / max(1, eff_ctas))
        util = min(1.0, float(ntiles) / max(1.0, float(waves * eff_ctas)))
        # Approximate compute intensity from bytes (conservative 4 ops/byte baseline unless GEMM-like)
        c_dict = contracts.get(n.op_name, {})
        est_r = int(c_dict.get("est_regs_per_thread", max_regs))
        est_sm = int(c_dict.get("smem_bytes", 0))
        mem_us = (n_bytes / bw_bytes_per_us) / max(0.25, util)
        # Estimate FLOPs conservatively from input/output volume
        flops = float(n_bytes) * 8.0
        comp_us = (flops / peak_flops_per_us) / max(0.25, util)
        sync_us = per_edge_sync_us * in_dep_count[nid]
        tot_us = max(mem_us, comp_us) + sync_us
        nc = MegaNodeCost(
            node_id=nid,
            op_name=n.op_name,
            num_tiles=ntiles,
            compute_us=comp_us,
            memory_us=mem_us,
            sync_us=sync_us,
            total_us=tot_us,
            bytes_transferred=n_bytes,
            est_regs=est_r,
            smem_bytes=est_sm,
            occupancy_blocks_per_sm=est_blks_per_sm,
        )
        node_costs.append(nc)
        node_cost_map[nid] = nc

    # Critical path across single layer / DAG via longest-path DP
    dp: Dict[str, float] = {}
    preds: Dict[str, List[str]] = {nid: [] for nid in topo}
    for e in graph.edges:
        preds[e.dst_node].append(e.src_node)
    for nid in topo:
        pmax = max((dp[p] for p in preds[nid]), default=0.0)
        dp[nid] = pmax + node_cost_map[nid].total_us

    single_pass_cp = max(dp.values(), default=0.0)
    layer_mult = float(num_layers) if loop_nodes else 1.0
    total_cp_us = launch_overhead_us + single_pass_cp * layer_mult
    total_work_us = sum(nc.total_us for nc in node_costs) * layer_mult
    total_sync_us = sum(nc.sync_us for nc in node_costs) * layer_mult

    # Standalone multi-kernel baseline: every node pays kernel launch overhead + GMEM round-trip
    standalone_launches = len(topo) * (num_layers if loop_nodes else 1)
    standalone_us = standalone_launches * launch_overhead_us + sum(
        max(nc.memory_us, nc.compute_us) for nc in node_costs
    ) * layer_mult
    speedup = standalone_us / max(1e-6, total_cp_us)

    sum_mem = sum(nc.memory_us for nc in node_costs)
    sum_comp = sum(nc.compute_us for nc in node_costs)
    sum_sync = sum(nc.sync_us for nc in node_costs)
    if est_blks_per_sm <= 1 and max_regs >= 128:
        regime = "occupancy_bound"
    elif sum_sync > 0.35 * max(1e-6, sum_mem + sum_comp):
        regime = "sync_bound"
    elif sum_mem >= sum_comp:
        regime = "memory_bound"
    else:
        regime = "compute_bound"

    return MegaCostPrediction(
        graph_name=graph.name,
        arch=hw.arch,
        scheduling_mode=scheduling_mode,
        num_ctas=eff_ctas,
        num_layers=num_layers,
        evidence_kind="analytical_estimate",
        critical_path_us=total_cp_us,
        total_work_us=total_work_us,
        sync_overhead_us=total_sync_us,
        inter_task_comm_bytes=inter_task_bytes * (num_layers if loop_nodes else 1),
        standalone_baseline_us=standalone_us,
        predicted_speedup_vs_standalone=speedup,
        bottleneck_regime=regime,
        max_tile_regs=max_regs,
        max_tile_smem_bytes=max_smem,
        estimated_blocks_per_sm=est_blks_per_sm,
        per_node=tuple(node_costs),
    )


@dataclass(frozen=True)
class MegaTelemetrySummary:
    """Aggregated physical GPU telemetry summary from `BeanMegaTelemetryRecord` arrays."""
    evidence_kind: str                          # Always "physical_measurement"
    num_records: int
    total_wall_cycles: int
    total_active_cycles: int
    total_wait_cycles: int
    wait_fraction: float
    cta_load_balance_ratio: float               # min_cta_cycles / max_cta_cycles
    per_node_avg_cycles: Dict[int, float]
    per_cta_task_counts: Dict[int, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_kind": self.evidence_kind,
            "num_records": self.num_records,
            "total_wall_cycles": self.total_wall_cycles,
            "total_active_cycles": self.total_active_cycles,
            "total_wait_cycles": self.total_wait_cycles,
            "wait_fraction": round(self.wait_fraction, 6),
            "cta_load_balance_ratio": round(self.cta_load_balance_ratio, 6),
            "per_node_avg_cycles": {str(k): round(v, 2) for k, v in sorted(self.per_node_avg_cycles.items())},
            "per_cta_task_counts": {str(k): v for k, v in sorted(self.per_cta_task_counts.items())},
        }


def summarize_mega_telemetry(records: Sequence[Dict[str, int]]) -> MegaTelemetrySummary:
    """Aggregate raw per-task GPU `clock64()` telemetry records."""
    if not records:
        return MegaTelemetrySummary(
            evidence_kind="physical_measurement",
            num_records=0,
            total_wall_cycles=0,
            total_active_cycles=0,
            total_wait_cycles=0,
            wait_fraction=0.0,
            cta_load_balance_ratio=1.0,
            per_node_avg_cycles={},
            per_cta_task_counts={},
        )
    min_s = min(int(r["start_cycle"]) for r in records)
    max_e = max(int(r["end_cycle"]) for r in records)
    wall = max(0, max_e - min_s)
    tot_act = 0
    tot_wait = 0
    by_node: Dict[int, List[int]] = {}
    by_cta_cyc: Dict[int, int] = {}
    by_cta_cnt: Dict[int, int] = {}
    for r in records:
        dur = max(0, int(r["end_cycle"]) - int(r["start_cycle"]))
        w = max(0, int(r.get("wait_cycles", 0)))
        nid = int(r["node_idx"])
        cid = int(r["cta_id"])
        tot_act += dur
        tot_wait += w
        by_node.setdefault(nid, []).append(dur)
        by_cta_cyc[cid] = by_cta_cyc.get(cid, 0) + dur
        by_cta_cnt[cid] = by_cta_cnt.get(cid, 0) + 1

    per_node_avg = {nid: sum(vs) / float(len(vs)) for nid, vs in by_node.items()}
    cta_vals = list(by_cta_cyc.values())
    balance = (min(cta_vals) / float(max(cta_vals))) if (cta_vals and max(cta_vals) > 0) else 1.0
    wait_frac = tot_wait / float(max(1, tot_act + tot_wait))
    return MegaTelemetrySummary(
        evidence_kind="physical_measurement",
        num_records=len(records),
        total_wall_cycles=wall,
        total_active_cycles=tot_act,
        total_wait_cycles=tot_wait,
        wait_fraction=wait_frac,
        cta_load_balance_ratio=balance,
        per_node_avg_cycles=per_node_avg,
        per_cta_task_counts=by_cta_cnt,
    )

