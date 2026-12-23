"""Typed Schedule IR, Legacy ScheduleSchema Adapters, Hardware Discovery/Calibration,
and Capability-Gated Legality Checker for Bean v0.3 (Section 2: Hardware-Adaptive Compilation).

Separates mathematical semantics from execution strategy across seven orthogonal axes:
  1. TilingStrategy
  2. WarpStrategy
  3. ResidencyStrategy
  4. VectorisationStrategy
  5. PipelineStrategy
  6. InstructionStrategy
  7. FusionAndOrderStrategy

Provides:
  - Lossless bidirectional conversion to/from Bean's node-addressed `ScheduleSchema`
  - Automatic `HardwareSpec` discovery wrapping `bean_hw.py`
  - Live physical CUDA microbenchmark calibration (HBM bandwidth, FP32/FP16/BF16 TFLOPS,
    launch overhead) via compiled CUDA + cuBLAS microbenchmarks on physical GPUs, while
    explicitly labelling synthetic/modelled hardware contracts as `measured=False`
  - Independent legality verification (`check_schedule_ir_legality`) and capability-based
    schedule dispatch (`dispatch_schedule_for_hardware`)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from bean_hw import (
    ARCH_PROFILES,
    GpuHardwareInfo,
    detect_all_cuda_devices,
    detect_cuda_hardware,
    detect_gpu_hardware,
    detect_rocm_hardware,
    get_hardware_profile,
    gpu_info_for_arch,
    validate_wave_size_compat,
)


# ============================================================================
# 1. Seven-Axis Typed Schedule IR
# ============================================================================

def _is_power_of_two(n: int) -> bool:
    return isinstance(n, int) and n > 0 and (n & (n - 1)) == 0


def _elem_bytes_for_prec(prec: str, default_bytes: int = 2) -> int:
    p = (prec or "").strip().lower()
    if p in ("f32", "fp32", "i32", "u32"):
        return 4
    if p in ("f16", "fp16", "bf16", "native"):
        return 2
    if p in ("fp8", "f8e4m3", "f8e5m2", "i8", "u8", "int8"):
        return 1
    if p in ("fp4", "nvfp4", "mxfp4", "i4x2"):
        return 1
    return default_bytes


@dataclass
class TilingStrategy:
    """Macro/micro tile dimensions and K-splitting."""
    BM: int = 64
    BN: int = 64
    BK: int = 32
    BD: int = 64
    BR: int = 64
    BC: int = 32
    tile_m: int = 64
    tile_n: int = 64
    tile_k: int = 32
    split_k: int = 1
    split_k_mode: str = "atomic"     # "atomic" | "workspace" | "deterministic"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TilingStrategy":
        return cls(
            BM=int(data.get("BM", data.get("tile_m", 64))),
            BN=int(data.get("BN", data.get("tile_n", 64))),
            BK=int(data.get("BK", data.get("tile_k", 32))),
            BD=int(data.get("BD", 64)),
            BR=int(data.get("BR", 64)),
            BC=int(data.get("BC", 32)),
            tile_m=int(data.get("tile_m", data.get("BM", 64))),
            tile_n=int(data.get("tile_n", data.get("BN", 64))),
            tile_k=int(data.get("tile_k", data.get("BK", 32))),
            split_k=int(data.get("split_k", 1)),
            split_k_mode=str(data.get("split_k_mode", "atomic")),
        )


@dataclass
class WarpStrategy:
    """CTA thread/warp decomposition, wavefront width, and launch bounds."""
    warps_per_cta: int = 4
    warp_m: int = 2
    warp_n: int = 2
    threads_per_cta: int = 128
    wave_size: int = 32
    launch_min_ctas: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WarpStrategy":
        wave = int(data.get("wave_size", 32))
        warps = int(data.get("warps_per_cta", 4))
        threads = int(data.get("threads_per_cta", warps * wave))
        return cls(
            warps_per_cta=warps,
            warp_m=int(data.get("warp_m", 2)),
            warp_n=int(data.get("warp_n", 2)),
            threads_per_cta=threads,
            wave_size=wave,
            launch_min_ctas=int(data.get("launch_min_ctas", 1)),
        )


@dataclass
class ResidencyStrategy:
    """Data placement across registers and shared memory, swizzle, and buffer reuse."""
    q_resident: str = "smem"         # "per_kv" | "smem" | "reg"
    o_resident: str = "reg"          # "reg" | "smem" | "gmem"
    smem_prec: str = "native"        # "f32" | "native" | "f16" | "bf16" | "fp8"
    smem_swizzle: int = 2            # XOR swizzle bit-width B (0..5)
    kv_buf_mode: str = "separate"    # "separate" | "shared" | "ring" | "double"
    buffer_reuse: str = "none"       # "none" | "smem" | "reg_frag" | "epilogue_alias"
    # Bean v0.4 extensions (backward-compatible defaults)
    contract_layout_mode: str = "auto"   # "auto" | "nn" | "nt" | "tn" | "tt"
    smem_transpose_loads: bool = False
    pair_bias_smem: bool = False
    pair_bias_stages: int = 1
    smem_handoff_policy: str = "auto"    # "auto" | "compact_2d" | "flat" | "disabled"
    fp8_xor_swizzle: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResidencyStrategy":
        return cls(
            q_resident=str(data.get("q_resident", "smem")),
            o_resident=str(data.get("o_resident", "reg")),
            smem_prec=str(data.get("smem_prec", "native")),
            smem_swizzle=int(data.get("smem_swizzle", 2)),
            kv_buf_mode=str(data.get("kv_buf_mode", "separate")),
            buffer_reuse=str(data.get("buffer_reuse", "none")),
            contract_layout_mode=str(data.get("contract_layout_mode", "auto")),
            smem_transpose_loads=bool(data.get("smem_transpose_loads", False)),
            pair_bias_smem=bool(data.get("pair_bias_smem", False)),
            pair_bias_stages=int(data.get("pair_bias_stages", 1)),
            smem_handoff_policy=str(data.get("smem_handoff_policy", "auto")),
            fp8_xor_swizzle=bool(data.get("fp8_xor_swizzle", False)),
        )


@dataclass
class VectorisationStrategy:
    """SIMD/SIMT vector width, ILP unrolling, grid-stride mode, and epilogue packing."""
    vec_width: int = 4
    elem_per_thread: int = 1
    unroll_factor: int = 2
    grid_stride: str = "exact"       # "exact" | "grid_stride_sm" | "grid_stride_2x" | "grid_stride_4x"
    packed_epilogue: bool = False
    # Bean v0.4 extensions
    fp8_vec_load_bits: int = 32      # 32 | 128

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VectorisationStrategy":
        return cls(
            vec_width=int(data.get("vec_width", 4)),
            elem_per_thread=int(data.get("elem_per_thread", 1)),
            unroll_factor=int(data.get("unroll_factor", 2)),
            grid_stride=str(data.get("grid_stride", "exact")),
            packed_epilogue=bool(data.get("packed_epilogue", False)),
            fp8_vec_load_bits=int(data.get("fp8_vec_load_bits", 32)),
        )


@dataclass
class PipelineStrategy:
    """Software pipelining depth, async copy, ldmatrix, warp specialisation, and TMA."""
    stages: int = 2
    cp_async: bool = False
    prefetch_regs: bool = False
    ldmatrix_mode: str = "none"      # "none" | "x1" | "x2" | "x4" | "x4_trans"
    warp_specialised: bool = False
    tma_enabled: bool = False
    # Bean v0.4 extensions
    fp8_pipe_stages: int = 1         # 1..4
    hopper_consumer_wgs: int = 0     # 0 (off) | 1..3 consumer warpgroups (sm_90a)
    hopper_pingpong: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineStrategy":
        return cls(
            stages=int(data.get("stages", 2)),
            cp_async=bool(data.get("cp_async", False)),
            prefetch_regs=bool(data.get("prefetch_regs", False)),
            ldmatrix_mode=str(data.get("ldmatrix_mode", "none")),
            warp_specialised=bool(data.get("warp_specialised", False)),
            tma_enabled=bool(data.get("tma_enabled", False)),
            fp8_pipe_stages=int(data.get("fp8_pipe_stages", 1)),
            hopper_consumer_wgs=int(data.get("hopper_consumer_wgs", 0)),
            hopper_pingpong=bool(data.get("hopper_pingpong", False)),
        )


@dataclass
class InstructionStrategy:
    """Matrix/scalar ISA selection, FP contraction, and numerical fast-path flags."""
    mma_mode: str = "fma"            # "fma" | "wmma" | "tc_mma" | "wgmma" | "mfma"
    mma_shape: str = "m16n8k16"      # "none" | "m16n8k8" | "m16n8k16" | "m16n8k32" | "m16n8k64" | "m64n64k16" | "m64n128k16" | "m16n16k16" | "m32n32k8"
    fp_contract: str = "ieee"        # "ieee" | "fast" | "fma_contract"
    fast_exp2: bool = False
    lazy_rescale: bool = False
    hoisted_mask: bool = False
    # Bean v0.4 extensions
    fp8_scale_granularity: str = "tensor"  # "tensor" | "row" | "block_1x128" | "block_128x128"
    fp8_epilogue_mode: str = "f32"         # "f32" | "bf16" | "fp8_e4m3_static" | "fp8_e4m3_dynamic_amax" | "fp8_e5m2_dynamic_amax"
    blackwell_fp4_isa: str = "auto"        # "auto" | "tcgen05" | "mma_m16n8k64" | "portable"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InstructionStrategy":
        return cls(
            mma_mode=str(data.get("mma_mode", "fma")),
            mma_shape=str(data.get("mma_shape", "m16n8k16")),
            fp_contract=str(data.get("fp_contract", "ieee")),
            fast_exp2=bool(data.get("fast_exp2", False)),
            lazy_rescale=bool(data.get("lazy_rescale", False)),
            hoisted_mask=bool(data.get("hoisted_mask", False)),
            fp8_scale_granularity=str(data.get("fp8_scale_granularity", "tensor")),
            fp8_epilogue_mode=str(data.get("fp8_epilogue_mode", "f32")),
            blackwell_fp4_isa=str(data.get("blackwell_fp4_isa", "auto")),
        )


@dataclass
class FusionAndOrderStrategy:
    """Epilogue fusion, CTA traversal order, synchronization, and scan algorithm."""
    epilogue_fusion: str = "none"    # "none" | "direct" | "smem_vec" | "bias_act" | "norm_quant"
    cta_order: str = "row"           # "row" | "swizzle2" | "swizzle4" | "swizzle8" | "persistent" | "rev_causal" | "gqa_swizzle"
    rev_causal: bool = False
    gqa_swizzle: bool = False
    persistent: bool = False
    sync_mode: str = "bar_sync"      # "bar_sync" | "warp_shfl" | "smem_tree" | "mbarrier"
    scan_strategy: str = "none"      # "none" | "blelloch" | "kogge_stone" | "decoupled_lookback" | "warp_scan"
    # Bean v0.4 extensions
    two_phase_causal: bool = False
    multigpu_collective_algo: str = "auto"  # "auto" | "ring" | "tree" | "direct_p2p" | "host_staged"
    multigpu_overlap_chunks: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FusionAndOrderStrategy":
        return cls(
            epilogue_fusion=str(data.get("epilogue_fusion", "none")),
            cta_order=str(data.get("cta_order", "row")),
            rev_causal=bool(data.get("rev_causal", False)),
            gqa_swizzle=bool(data.get("gqa_swizzle", False)),
            persistent=bool(data.get("persistent", False)),
            sync_mode=str(data.get("sync_mode", "bar_sync")),
            scan_strategy=str(data.get("scan_strategy", "none")),
            two_phase_causal=bool(data.get("two_phase_causal", False)),
            multigpu_collective_algo=str(data.get("multigpu_collective_algo", "auto")),
            multigpu_overlap_chunks=int(data.get("multigpu_overlap_chunks", 1)),
        )


@dataclass
class ScheduleIR:
    """Common, typed, JSON-serialisable Schedule IR separating execution strategy from math."""
    tiling: TilingStrategy = field(default_factory=TilingStrategy)
    warp: WarpStrategy = field(default_factory=WarpStrategy)
    residency: ResidencyStrategy = field(default_factory=ResidencyStrategy)
    vectorisation: VectorisationStrategy = field(default_factory=VectorisationStrategy)
    pipeline: PipelineStrategy = field(default_factory=PipelineStrategy)
    instruction: InstructionStrategy = field(default_factory=InstructionStrategy)
    fusion_order: FusionAndOrderStrategy = field(default_factory=FusionAndOrderStrategy)
    workload_family: str = "generic"     # "gemm" | "attention" | "reduction" | "elementwise" | "scan" | "generic"
    target: str = "cuda"                 # "cuda" | "rocm" | "cpu"
    name: str = ""
    schema_version: str = "0.3"
    dual_contract_fuse: int = 0          # P0-FixB: 0 (off) | 1 (fuse shared-A contracts into single loop)
    subwarp_threads: int = 0             # P0-FixB: 0 (off) | 2 | 4 | 8 | 16 | 32
    node_bindings: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "workload_family": self.workload_family,
            "target": self.target,
            "dual_contract_fuse": int(self.dual_contract_fuse),
            "subwarp_threads": int(self.subwarp_threads),
            "tiling": self.tiling.to_dict(),
            "warp": self.warp.to_dict(),
            "residency": self.residency.to_dict(),
            "vectorisation": self.vectorisation.to_dict(),
            "pipeline": self.pipeline.to_dict(),
            "instruction": self.instruction.to_dict(),
            "fusion_order": self.fusion_order.to_dict(),
            "node_bindings": dict(self.node_bindings),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScheduleIR":
        return cls(
            tiling=TilingStrategy.from_dict(data.get("tiling", {})),
            warp=WarpStrategy.from_dict(data.get("warp", {})),
            residency=ResidencyStrategy.from_dict(data.get("residency", {})),
            vectorisation=VectorisationStrategy.from_dict(data.get("vectorisation", {})),
            pipeline=PipelineStrategy.from_dict(data.get("pipeline", {})),
            instruction=InstructionStrategy.from_dict(data.get("instruction", {})),
            fusion_order=FusionAndOrderStrategy.from_dict(data.get("fusion_order", {})),
            workload_family=str(data.get("workload_family", "generic")),
            target=str(data.get("target", "cuda")),
            name=str(data.get("name", "")),
            schema_version=str(data.get("schema_version", "0.3")),
            dual_contract_fuse=int(data.get("dual_contract_fuse", 0)),
            subwarp_threads=int(data.get("subwarp_threads", 0)),
            node_bindings=dict(data.get("node_bindings", {})),
        )

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "ScheduleIR":
        return cls.from_dict(json.loads(text))

    def schedule_hash(self) -> str:
        """Canonical SHA-256 digest of the execution strategy (invariant to cosmetic name)."""
        payload = self.to_dict()
        payload.pop("name", None)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_legacy_schedule(cls, typed: Any, target: str, q_dict: Any) -> "ScheduleIR":
        return from_legacy_schedule(typed, target, q_dict)

    def to_legacy_schedule_dict(self, typed: Any, target: str) -> Dict[str, Any]:
        return to_legacy_schedule_dict(self, typed, target)

    def to_legacy_schedule(self, typed: Any, target: str) -> Dict[str, Any]:
        return to_legacy_schedule_dict(self, typed, target)


# ============================================================================
# 2. Bidirectional Lossless Adapter to/from Legacy Bean ScheduleSchema
# ============================================================================

def _infer_workload_family_from_keys(q_dict: Dict[str, Any]) -> str:
    fields = {k.split(".", 1)[1] if "." in k else k for k in q_dict}
    if "tile_q" in fields or "q_resident" in fields or "head_dim_tile" in fields:
        return "attention"
    if ("tile_m" in fields and "tile_n" in fields) or "mma_shape" in fields or "split_k" in fields:
        return "gemm"
    if "reduce_mode" in fields or "rows_per_cta" in fields or "cache_max_n" in fields:
        return "reduction"
    if "grid_mode" in fields or "elems_per_thread" in fields:
        return "elementwise"
    if "tile_m" in fields and "tile_k" in fields:
        return "gemm"
    return "generic"


def _extract_primary_field_values(q_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Return first deterministic value per legacy field name (sorted by key)."""
    out: Dict[str, Any] = {}
    for key in sorted(q_dict.keys()):
        fld = key.split(".", 1)[1] if "." in key else key
        if fld not in out:
            out[fld] = q_dict[key]
    return out


def _strategy_field_value(sched_ir: ScheduleIR, fld: str) -> Any:
    """Read the canonical legacy-knob equivalent value from ScheduleIR's 7 strategy axes."""
    t = sched_ir.tiling
    w = sched_ir.warp
    r = sched_ir.residency
    v = sched_ir.vectorisation
    p = sched_ir.pipeline
    ins = sched_ir.instruction
    fo = sched_ir.fusion_order

    if fld == "tile_m":
        return t.tile_m
    if fld == "tile_n":
        return t.tile_n
    if fld == "tile_k":
        return t.tile_k
    if fld == "tile_q":
        return t.BR
    if fld == "tile_chunk":
        return t.BC
    if fld == "head_dim_tile":
        return t.BD
    if fld == "split_k":
        return t.split_k
    if fld == "split_k_mode":
        return t.split_k_mode
    if fld == "wave_size":
        return w.wave_size
    if fld == "warps":
        return w.warps_per_cta
    if fld == "warps_m":
        return w.warp_m
    if fld == "warps_n":
        return w.warp_n
    if fld == "block_size":
        return w.threads_per_cta
    if fld == "q_resident":
        return r.q_resident
    if fld == "smem_prec":
        return r.smem_prec
    if fld == "swz_B":
        return r.smem_swizzle
    if fld == "p_reuse":
        return "reg_frag" if r.buffer_reuse == "reg_frag" else "smem"
    if fld == "contract_layout_mode":
        return r.contract_layout_mode
    if fld == "smem_transpose_loads":
        return 1 if r.smem_transpose_loads else 0
    if fld == "pair_bias_smem":
        return 1 if r.pair_bias_smem else 0
    if fld == "pair_bias_stages":
        return r.pair_bias_stages
    if fld == "smem_handoff_policy":
        return r.smem_handoff_policy
    if fld == "fp8_xor_swizzle":
        return 1 if r.fp8_xor_swizzle else 0
    if fld == "vec_width":
        return v.vec_width
    if fld == "elems_per_thread":
        return v.elem_per_thread
    if fld == "unroll":
        return v.unroll_factor
    if fld == "grid_mode":
        return v.grid_stride
    if fld == "epilogue_mode":
        if v.packed_epilogue or fo.epilogue_fusion == "smem_vec":
            return "smem_vec"
        return "direct"
    if fld == "fp8_vec_load_bits":
        return v.fp8_vec_load_bits
    if fld == "pipe_stages":
        return p.stages
    if fld == "fp8_pipe_stages":
        return p.fp8_pipe_stages
    if fld == "hopper_consumer_wgs":
        return p.hopper_consumer_wgs
    if fld == "hopper_pingpong":
        return 1 if p.hopper_pingpong else 0
    if fld == "mma_mode":
        return "tc_mma" if ins.mma_mode in ("tc_mma", "wgmma", "wmma", "mfma") else "fma"
    if fld == "mma_shape":
        return ins.mma_shape
    if fld == "math_mode":
        return "fast" if (ins.fp_contract == "fast" or ins.fast_exp2) else "ieee"
    if fld == "fp8_scale_granularity":
        return ins.fp8_scale_granularity
    if fld == "fp8_epilogue_mode":
        return ins.fp8_epilogue_mode
    if fld == "blackwell_fp4_isa":
        return ins.blackwell_fp4_isa
    if fld == "cta_order":
        if fo.cta_order in ("row", "swizzle2", "swizzle4", "swizzle8", "persistent", "rev_causal", "gqa_swizzle"):
            return fo.cta_order
        if fo.gqa_swizzle:
            return "gqa_swizzle"
        if fo.rev_causal:
            return "rev_causal"
        if fo.persistent:
            return "persistent"
        return "row"
    if fld == "two_phase_causal":
        return 1 if fo.two_phase_causal else 0
    if fld == "multigpu_collective_algo":
        return fo.multigpu_collective_algo
    if fld == "multigpu_overlap_chunks":
        return fo.multigpu_overlap_chunks
    if fld == "reduce_mode":
        return "smem_tree" if fo.sync_mode == "smem_tree" else "warp_shfl"
    if fld == "prefetch":
        return 1 if p.prefetch_regs else 0
    if fld == "dual_contract_fuse":
        return "auto" if int(sched_ir.dual_contract_fuse) != 0 else "off"
    if fld == "subwarp_threads":
        return int(sched_ir.subwarp_threads)
    return None


def from_legacy_schedule(typed: Any, target: str, q_dict: Any) -> ScheduleIR:
    """Losslessly convert a legacy Bean schedule (`q_dict` or packed vector `q`) into `ScheduleIR`."""
    from bean_sched import derive_schedule_schema

    if isinstance(q_dict, (list, tuple)):
        schema = derive_schedule_schema(typed, target=target)
        legacy_dict = schema.unpack(list(q_dict))
    elif isinstance(q_dict, dict):
        legacy_dict = dict(q_dict)
    else:
        raise TypeError(f"q_dict must be a dict or sequence of ints, got {type(q_dict).__name__}")

    prim = _extract_primary_field_values(legacy_dict)
    family = _infer_workload_family_from_keys(legacy_dict)
    wave_sz = int(prim.get("wave_size", 64 if target == "rocm" else 32))

    # Tiling
    tm = int(prim.get("tile_m", 64 if family == "gemm" else 16))
    tn = int(prim.get("tile_n", 64 if family == "gemm" else 16))
    tk = int(prim.get("tile_k", 32))
    br = int(prim.get("tile_q", 1 if family == "attention" else tm))
    bc = int(prim.get("tile_chunk", 32))
    bd = int(prim.get("head_dim_tile", 64))
    sk = int(prim.get("split_k", 1))
    sk_mode = str(prim.get("split_k_mode", "atomic"))
    tiling = TilingStrategy(
        BM=tm, BN=tn, BK=tk, BD=bd, BR=br, BC=bc,
        tile_m=tm, tile_n=tn, tile_k=tk, split_k=sk, split_k_mode=sk_mode,
    )

    # Warp
    wm = int(prim.get("warps_m", 1))
    wn = int(prim.get("warps_n", 2 if family == "gemm" else 1))
    if "block_size" in prim:
        threads = int(prim["block_size"])
        warps = max(1, threads // max(1, wave_sz))
    elif "warps" in prim:
        warps = int(prim["warps"])
        threads = warps * wave_sz
    elif "warps_m" in prim or "warps_n" in prim:
        warps = max(1, wm * wn)
        threads = warps * wave_sz
    elif target == "cpu":
        threads = int(prim.get("threads", 16))
        warps = 1
        wave_sz = 1
    else:
        warps = 4
        threads = warps * wave_sz
    warp = WarpStrategy(
        warps_per_cta=warps,
        warp_m=wm,
        warp_n=wn,
        threads_per_cta=threads,
        wave_size=wave_sz,
        launch_min_ctas=1,
    )

    # Residency
    q_res = str(prim.get("q_resident", "per_kv" if family == "attention" else "smem"))
    smem_p = str(prim.get("smem_prec", "f32"))
    swz = int(prim.get("swz_B", 0))
    p_reuse = str(prim.get("p_reuse", "none"))
    ep_mode = str(prim.get("epilogue_mode", "direct"))
    buf_reuse = (
        "reg_frag" if p_reuse == "reg_frag" else (
            "smem" if p_reuse == "smem" else (
                "epilogue_alias" if ep_mode == "smem_vec" else "none"
            )
        )
    )
    residency = ResidencyStrategy(
        q_resident=q_res,
        o_resident="reg",
        smem_prec=smem_p,
        smem_swizzle=swz,
        kv_buf_mode="ring" if (family == "attention" and q_res == "reg") else "separate",
        buffer_reuse=buf_reuse,
        contract_layout_mode=str(prim.get("contract_layout_mode", "auto")),
        smem_transpose_loads=bool(int(prim.get("smem_transpose_loads", 0))) if "smem_transpose_loads" in prim else False,
        pair_bias_smem=bool(int(prim.get("pair_bias_smem", 0))) if "pair_bias_smem" in prim else False,
        pair_bias_stages=int(prim.get("pair_bias_stages", 1)),
        smem_handoff_policy=str(prim.get("smem_handoff_policy", "auto")),
        fp8_xor_swizzle=bool(int(prim.get("fp8_xor_swizzle", 0))) if "fp8_xor_swizzle" in prim else False,
    )

    # Vectorisation
    vw = int(prim.get("vec_width", 1))
    ept = int(prim.get("elems_per_thread", 1))
    unroll = int(prim.get("unroll", 1))
    gmode = str(prim.get("grid_mode", "exact"))
    ep_mode = str(prim.get("epilogue_mode", "direct"))
    vectorisation = VectorisationStrategy(
        vec_width=vw,
        elem_per_thread=ept,
        unroll_factor=unroll,
        grid_stride=gmode,
        packed_epilogue=(ep_mode == "smem_vec"),
        fp8_vec_load_bits=int(prim.get("fp8_vec_load_bits", 32)),
    )

    # Pipeline
    stages = int(prim.get("pipe_stages", 1))
    mma_m = str(prim.get("mma_mode", "fma"))
    use_cp_async = (target == "cuda" and stages >= 2 and mma_m == "tc_mma")
    ldmat = "x4" if (target == "cuda" and mma_m == "tc_mma" and smem_p == "native") else "none"
    prefetch = bool(int(prim.get("prefetch", 0))) if "prefetch" in prim else (stages >= 3)
    pipeline = PipelineStrategy(
        stages=stages,
        cp_async=use_cp_async,
        prefetch_regs=prefetch,
        ldmatrix_mode=ldmat,
        warp_specialised=False,
        tma_enabled=False,
        fp8_pipe_stages=int(prim.get("fp8_pipe_stages", 1)),
        hopper_consumer_wgs=int(prim.get("hopper_consumer_wgs", 0)),
        hopper_pingpong=bool(int(prim.get("hopper_pingpong", 0))) if "hopper_pingpong" in prim else False,
    )

    # Instruction
    mma_sh = str(prim.get("mma_shape", "m16n8k16" if mma_m == "tc_mma" else "none"))
    math_m = str(prim.get("math_mode", "ieee"))
    instruction = InstructionStrategy(
        mma_mode=mma_m,
        mma_shape=mma_sh,
        fp_contract=math_m,
        fast_exp2=(math_m == "fast"),
        lazy_rescale=(family == "attention" and math_m == "fast"),
        hoisted_mask=(family == "attention" and br > 1),
        fp8_scale_granularity=str(prim.get("fp8_scale_granularity", "tensor")),
        fp8_epilogue_mode=str(prim.get("fp8_epilogue_mode", "f32")),
        blackwell_fp4_isa=str(prim.get("blackwell_fp4_isa", "auto")),
    )

    # Fusion & Order
    cta_ord = str(prim.get("cta_order", "row"))
    red_mode = str(prim.get("reduce_mode", "bar_sync"))
    sync_m = red_mode if red_mode in ("warp_shfl", "smem_tree") else "bar_sync"
    ep_fus = ep_mode if "epilogue_mode" in prim else "none"
    fusion_order = FusionAndOrderStrategy(
        epilogue_fusion=ep_fus,
        cta_order=cta_ord,
        rev_causal=(cta_ord == "rev_causal"),
        gqa_swizzle=(cta_ord == "gqa_swizzle"),
        persistent=(cta_ord == "persistent"),
        sync_mode=sync_m,
        scan_strategy="none",
        two_phase_causal=bool(int(prim.get("two_phase_causal", 0))) if "two_phase_causal" in prim else False,
        multigpu_collective_algo=str(prim.get("multigpu_collective_algo", "auto")),
        multigpu_overlap_chunks=int(prim.get("multigpu_overlap_chunks", 1)),
    )

    # P0-FixB: Extract `dual_contract_fuse` (0|1) and `subwarp_threads` (0|2|4|8|16|32)
    dcf_raw = prim.get("dual_contract_fuse", 0)
    if isinstance(dcf_raw, str):
        dcf_val = 1 if dcf_raw.lower() in ("auto", "on", "1", "true") else 0
    else:
        dcf_val = 1 if int(dcf_raw) != 0 else 0
    sw_val = int(prim.get("subwarp_threads", 0))

    # Inspect shared-A contract group count when `typed` is provided so `estimate_schedule_smem_bytes`
    # matches `km.launch.dynamic_smem_bytes` byte-for-byte on dual-contract and sequential specs.
    shared_a_k = 1
    num_contracts_total = 0
    try:
        from bean_tile_ir import classify_tile_program
        if typed is not None and hasattr(typed, "program"):
            _tir_tmp = classify_tile_program(typed)
            num_contracts_total = len(_tir_tmp.contracts)
            if _tir_tmp.shared_lhs_groups:
                shared_a_k = max(len(g) for g in _tir_tmp.shared_lhs_groups)
    except Exception:
        pass

    prog_name = getattr(getattr(typed, "program", None), "name", "")
    sched = ScheduleIR(
        tiling=tiling,
        warp=warp,
        residency=residency,
        vectorisation=vectorisation,
        pipeline=pipeline,
        instruction=instruction,
        fusion_order=fusion_order,
        workload_family=family,
        target=target,
        name=f"{prog_name}_legacy" if prog_name else "legacy_schedule",
        schema_version="0.3",
        dual_contract_fuse=dcf_val,
        subwarp_threads=sw_val,
        node_bindings={},
    )

    # Record snapshot for exact lossless round-trip while allowing strategy mutations to propagate
    strat_snap: Dict[str, Any] = {}
    for k in legacy_dict:
        fld = k.split(".", 1)[1] if "." in k else k
        if fld not in strat_snap:
            strat_snap[fld] = _strategy_field_value(sched, fld)

    sched.node_bindings = {
        "program_name": prog_name,
        "legacy_keys": list(legacy_dict.keys()),
        "legacy_snapshot": dict(legacy_dict),
        "strategy_snapshot": strat_snap,
        "num_contracts": num_contracts_total,
        "shared_a_contract_count": shared_a_k,
    }
    return sched


def _coerce_to_domain(val: Any, domain: Sequence[Any], default_val: Any) -> Any:
    if val in domain:
        return val
    if isinstance(val, (int, float)) and domain and all(isinstance(d, (int, float)) for d in domain):
        return min(domain, key=lambda d: abs(d - val))
    return default_val


def to_legacy_schedule_dict(sched_ir: ScheduleIR, typed: Any, target: str) -> Dict[str, Any]:
    """Convert a `ScheduleIR` back to Bean's legacy `ScheduleSchema` unpacked dict.

    - If `sched_ir` originated from `from_legacy_schedule` and a strategy axis was NOT modified,
      its exact legacy per-node value is preserved losslessly (100% key/value round-trip).
    - If a strategy axis WAS modified (or `sched_ir` was constructed natively), the updated
      strategy value is emitted cleanly into the matching schema knobs.
    """
    from bean_sched import derive_schedule_schema

    schema = derive_schedule_schema(typed, target=target)
    bindings = sched_ir.node_bindings or {}
    legacy_snap: Dict[str, Any] = dict(bindings.get("legacy_snapshot", {}))
    strat_snap: Dict[str, Any] = dict(bindings.get("strategy_snapshot", {}))
    legacy_keys: List[str] = list(bindings.get("legacy_keys", []))

    knob_by_key = {k.key: k for k in schema.knobs}
    # Start from all schema keys in schema order, then include any extra legacy_snapshot keys
    ordered_keys: List[str] = [k.key for k in schema.knobs]
    for lk in legacy_keys:
        if lk not in knob_by_key and lk not in ordered_keys:
            ordered_keys.append(lk)

    out: Dict[str, Any] = {}
    for key in ordered_keys:
        fld = key.split(".", 1)[1] if "." in key else key
        cur_strat_val = _strategy_field_value(sched_ir, fld)
        knob = knob_by_key.get(key)

        if key in legacy_snap:
            # Check whether this strategy axis was mutated since `from_legacy_schedule`
            mutated = (fld in strat_snap and cur_strat_val is not None and cur_strat_val != strat_snap[fld])
            if not mutated:
                out[key] = legacy_snap[key]
                continue
            # Mutated: propagate updated value, coercing to schema domain if known
            if knob is not None:
                out[key] = _coerce_to_domain(cur_strat_val, knob.values, knob.values[knob.default_idx])
            else:
                out[key] = cur_strat_val
        elif knob is not None:
            if cur_strat_val is not None:
                out[key] = _coerce_to_domain(cur_strat_val, knob.values, knob.values[knob.default_idx])
            else:
                out[key] = knob.values[knob.default_idx]
    return out


# ============================================================================
# 3. HardwareSpec Discovery & Live Physical CUDA Microbenchmark Calibration
# ============================================================================

# Published architectural roofline contracts (CLEARLY labelled measured=False / modelled_contract)
_MODELLED_ROOFLINES: Dict[str, Dict[str, float]] = {
    "sm_61": {
        "hbm_bandwidth_gbps": 256.3, "l2_bandwidth_gbps": 850.0, "smem_bandwidth_gbps": 3000.0,
        "fp32_tflops": 8.19, "fp16_tflops": 0.13, "bf16_tflops": 0.0, "fp8_tflops": 0.0, "int8_tops": 32.7,
        "launch_overhead_us": 6.0, "clock_ghz": 1.68,
    },
    "sm_70": {
        "hbm_bandwidth_gbps": 900.0, "l2_bandwidth_gbps": 2800.0, "smem_bandwidth_gbps": 13800.0,
        "fp32_tflops": 15.7, "fp16_tflops": 125.0, "bf16_tflops": 0.0, "fp8_tflops": 0.0, "int8_tops": 0.0,
        "launch_overhead_us": 5.0, "clock_ghz": 1.53,
    },
    "sm_75": {
        "hbm_bandwidth_gbps": 320.0, "l2_bandwidth_gbps": 1400.0, "smem_bandwidth_gbps": 6800.0,
        "fp32_tflops": 8.1, "fp16_tflops": 65.0, "bf16_tflops": 0.0, "fp8_tflops": 0.0, "int8_tops": 130.0,
        "launch_overhead_us": 5.5, "clock_ghz": 1.59,
    },
    "sm_80": {
        "hbm_bandwidth_gbps": 2039.0, "l2_bandwidth_gbps": 4800.0, "smem_bandwidth_gbps": 19500.0,
        "fp32_tflops": 19.5, "fp16_tflops": 312.0, "bf16_tflops": 312.0, "fp8_tflops": 0.0, "int8_tops": 624.0,
        "launch_overhead_us": 4.2, "clock_ghz": 1.41,
    },
    "sm_86": {
        "hbm_bandwidth_gbps": 936.2, "l2_bandwidth_gbps": 3200.0, "smem_bandwidth_gbps": 17800.0,
        "fp32_tflops": 35.6, "fp16_tflops": 142.0, "bf16_tflops": 142.0, "fp8_tflops": 0.0, "int8_tops": 284.0,
        "launch_overhead_us": 4.5, "clock_ghz": 1.70,
    },
    "sm_89": {
        "hbm_bandwidth_gbps": 1008.0, "l2_bandwidth_gbps": 6400.0, "smem_bandwidth_gbps": 34000.0,
        "fp32_tflops": 82.6, "fp16_tflops": 330.3, "bf16_tflops": 330.3, "fp8_tflops": 660.6, "int8_tops": 660.6,
        "launch_overhead_us": 3.8, "clock_ghz": 2.52,
    },
    "sm_90": {
        "hbm_bandwidth_gbps": 3350.0, "l2_bandwidth_gbps": 9000.0, "smem_bandwidth_gbps": 33000.0,
        "fp32_tflops": 67.0, "fp16_tflops": 989.0, "bf16_tflops": 989.0, "fp8_tflops": 1979.0, "int8_tops": 1979.0,
        "launch_overhead_us": 3.2, "clock_ghz": 1.98,
    },
    "sm_90a": {
        "hbm_bandwidth_gbps": 3350.0, "l2_bandwidth_gbps": 9000.0, "smem_bandwidth_gbps": 33000.0,
        "fp32_tflops": 67.0, "fp16_tflops": 989.0, "bf16_tflops": 989.0, "fp8_tflops": 1979.0, "int8_tops": 1979.0,
        "launch_overhead_us": 3.2, "clock_ghz": 1.98,
    },
    "sm_100": {
        "hbm_bandwidth_gbps": 8000.0, "l2_bandwidth_gbps": 16000.0, "smem_bandwidth_gbps": 48000.0,
        "fp32_tflops": 80.0, "fp16_tflops": 2250.0, "bf16_tflops": 2250.0, "fp8_tflops": 4500.0, "int8_tops": 4500.0,
        "launch_overhead_us": 2.8, "clock_ghz": 2.10,
    },
    "sm_120": {
        "hbm_bandwidth_gbps": 1792.0, "l2_bandwidth_gbps": 9600.0, "smem_bandwidth_gbps": 44000.0,
        "fp32_tflops": 104.8, "fp16_tflops": 419.0, "bf16_tflops": 419.0, "fp8_tflops": 838.0, "int8_tops": 838.0,
        "launch_overhead_us": 3.0, "clock_ghz": 2.41,
    },
    "gfx908": {
        "hbm_bandwidth_gbps": 1228.0, "l2_bandwidth_gbps": 3500.0, "smem_bandwidth_gbps": 16000.0,
        "fp32_tflops": 23.1, "fp16_tflops": 184.6, "bf16_tflops": 92.3, "fp8_tflops": 0.0, "int8_tops": 184.6,
        "launch_overhead_us": 6.0, "clock_ghz": 1.50,
    },
    "gfx90a": {
        "hbm_bandwidth_gbps": 1638.0, "l2_bandwidth_gbps": 4200.0, "smem_bandwidth_gbps": 19000.0,
        "fp32_tflops": 47.9, "fp16_tflops": 191.5, "bf16_tflops": 191.5, "fp8_tflops": 0.0, "int8_tops": 191.5,
        "launch_overhead_us": 5.5, "clock_ghz": 1.70,
    },
    "gfx942": {
        "hbm_bandwidth_gbps": 5300.0, "l2_bandwidth_gbps": 12000.0, "smem_bandwidth_gbps": 42000.0,
        "fp32_tflops": 163.4, "fp16_tflops": 1307.0, "bf16_tflops": 1307.0, "fp8_tflops": 2614.0, "int8_tops": 2614.0,
        "launch_overhead_us": 4.5, "clock_ghz": 2.10,
    },
    "gfx1030": {
        "hbm_bandwidth_gbps": 512.0, "l2_bandwidth_gbps": 2000.0, "smem_bandwidth_gbps": 12000.0,
        "fp32_tflops": 23.0, "fp16_tflops": 46.0, "bf16_tflops": 0.0, "fp8_tflops": 0.0, "int8_tops": 92.0,
        "launch_overhead_us": 6.0, "clock_ghz": 2.25,
    },
    "gfx1100": {
        "hbm_bandwidth_gbps": 960.0, "l2_bandwidth_gbps": 3500.0, "smem_bandwidth_gbps": 18000.0,
        "fp32_tflops": 61.4, "fp16_tflops": 122.8, "bf16_tflops": 122.8, "fp8_tflops": 0.0, "int8_tops": 245.6,
        "launch_overhead_us": 5.0, "clock_ghz": 2.50,
    },
    "gfx1200": {
        "hbm_bandwidth_gbps": 640.0, "l2_bandwidth_gbps": 3200.0, "smem_bandwidth_gbps": 16000.0,
        "fp32_tflops": 48.7, "fp16_tflops": 97.4, "bf16_tflops": 97.4, "fp8_tflops": 194.8, "int8_tops": 194.8,
        "launch_overhead_us": 4.5, "clock_ghz": 2.97,
    },
    "cpu": {
        "hbm_bandwidth_gbps": 80.0, "l2_bandwidth_gbps": 400.0, "smem_bandwidth_gbps": 800.0,
        "fp32_tflops": 1.2, "fp16_tflops": 1.2, "bf16_tflops": 1.2, "fp8_tflops": 0.0, "int8_tops": 4.8,
        "launch_overhead_us": 1.0, "clock_ghz": 3.50,
    },
}


@dataclass(frozen=True)
class HardwareSpec:
    """Unified architectural capabilities, resource limits, and calibrated rooflines."""
    backend: str                             # "cuda" | "rocm" | "cpu"
    arch: str                                # e.g. "sm_86", "sm_61", "sm_90a", "gfx942", "cpu"
    device_name: str
    device_index: Optional[int] = None
    compute_cap: int = 0
    sm_count: int = 1
    wave_size: int = 32
    supported_wave_sizes: Tuple[int, ...] = (32,)
    static_smem_limit_bytes: int = 49152
    max_smem_per_block_optin: int = 49152
    max_smem_per_sm: int = 65536
    max_threads_per_cta: int = 1024
    max_threads_per_sm: int = 1536
    max_blocks_per_sm: int = 16
    max_regs_per_block: int = 65536
    max_regs_per_thread: int = 255
    l2_cache_bytes: int = 2 * 1024 * 1024
    # Capability gates
    supports_tc_mma: bool = False
    supports_cp_async: bool = False
    supports_ldmatrix: bool = False
    supports_bf16: bool = False
    supports_f16: bool = True
    supports_int8_mma: bool = False
    supports_fp8_mma: bool = False
    supports_wmma_f16: bool = False
    supports_tma: bool = False
    supports_wgmma: bool = False
    supports_nvfp4_mma: bool = False
    supports_mxfp4_mma: bool = False
    supports_mfma: bool = False
    supports_bf16_mfma: bool = False
    supports_fp8_mfma: bool = False
    # Performance rooflines (measured if `measured=True`, else modelled contract)
    hbm_bandwidth_gbps: float = 256.0
    l2_bandwidth_gbps: float = 850.0
    smem_bandwidth_gbps: float = 3000.0
    fp32_tflops: float = 8.0
    fp16_tflops: float = 8.0
    bf16_tflops: float = 0.0
    fp8_tflops: float = 0.0
    int8_tops: float = 0.0
    launch_overhead_us: float = 5.0
    clock_ghz: float = 1.5
    # Calibration provenance (never conflate synthetic/modelled with measured!)
    measured: bool = False
    synthetic: bool = True
    calibration_source: str = "modelled_contract"
    calibration_hash: str = ""
    calibration_details: Dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        """Stable hardware fingerprint for schedule caching & transfer tracking."""
        payload = {
            "backend": self.backend,
            "arch": self.arch,
            "device_name": self.device_name,
            "compute_cap": self.compute_cap,
            "sm_count": self.sm_count,
            "wave_size": self.wave_size,
            "max_smem_per_block_optin": self.max_smem_per_block_optin,
            "max_smem_per_sm": self.max_smem_per_sm,
            "max_threads_per_sm": self.max_threads_per_sm,
            "max_blocks_per_sm": self.max_blocks_per_sm,
            "l2_cache_bytes": self.l2_cache_bytes,
            "measured": self.measured,
            "synthetic": self.synthetic,
            "calibration_hash": self.calibration_hash,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["supported_wave_sizes"] = list(self.supported_wave_sizes)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareSpec":
        d = dict(data)
        d["supported_wave_sizes"] = tuple(int(x) for x in d.get("supported_wave_sizes", (32,)))
        return cls(**d)

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "HardwareSpec":
        return cls.from_dict(json.loads(text))


def _compute_calibration_hash(
    backend: str,
    arch: str,
    device_name: str,
    measured: bool,
    hbm_bw: float,
    fp32: float,
    fp16: float,
    bf16: float,
    launch_us: float,
) -> str:
    payload = {
        "backend": backend,
        "arch": arch,
        "device_name": device_name,
        "measured": bool(measured),
        "hbm_bandwidth_gbps": round(float(hbm_bw), 3),
        "fp32_tflops": round(float(fp32), 4),
        "fp16_tflops": round(float(fp16), 4),
        "bf16_tflops": round(float(bf16), 4),
        "launch_overhead_us": round(float(launch_us), 3),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]


def _spec_from_gpu_info(
    info: GpuHardwareInfo,
    device_index: Optional[int] = None,
    synthetic: bool = True,
) -> HardwareSpec:
    arch_key = (info.arch or "").lower()
    if arch_key not in _MODELLED_ROOFLINES:
        if arch_key.endswith("a") and arch_key[:-1] in _MODELLED_ROOFLINES:
            arch_key = arch_key[:-1]
        elif info.backend == "cuda":
            arch_key = "sm_80"
        elif info.backend == "rocm":
            arch_key = "gfx90a"
        else:
            arch_key = "cpu"
    rl = _MODELLED_ROOFLINES[arch_key]
    static_lim = 49152 if info.backend == "cuda" else (65536 if info.backend == "rocm" else 0)
    sup_ws = info.supported_wave_sizes or (info.wave_size,)
    supports_wgmma = (info.backend == "cuda" and int(info.compute_cap) >= 90)
    cal_hash = _compute_calibration_hash(
        info.backend, info.arch, info.device_name, False,
        rl["hbm_bandwidth_gbps"], rl["fp32_tflops"], rl["fp16_tflops"],
        rl["bf16_tflops"], rl["launch_overhead_us"],
    )
    return HardwareSpec(
        backend=info.backend,
        arch=info.arch,
        device_name=info.device_name or info.arch,
        device_index=device_index,
        compute_cap=int(info.compute_cap),
        sm_count=max(1, int(info.sm_count)),
        wave_size=int(info.wave_size),
        supported_wave_sizes=tuple(int(w) for w in sup_ws),
        static_smem_limit_bytes=static_lim,
        max_smem_per_block_optin=int(info.max_smem_per_block_optin),
        max_smem_per_sm=int(info.max_smem_per_sm),
        max_threads_per_cta=int(info.max_threads_per_cta),
        max_threads_per_sm=int(info.max_threads_per_sm),
        max_blocks_per_sm=int(info.max_blocks_per_sm),
        max_regs_per_block=int(info.max_regs_per_block),
        max_regs_per_thread=int(info.max_regs_per_thread),
        l2_cache_bytes=int(info.l2_cache_bytes) or 2 * 1024 * 1024,
        supports_tc_mma=bool(info.supports_tc_mma),
        supports_cp_async=bool(info.supports_cp_async),
        supports_ldmatrix=bool(info.supports_ldmatrix),
        supports_bf16=bool(info.supports_bf16),
        supports_f16=bool(info.supports_f16),
        supports_int8_mma=bool(info.supports_int8_mma),
        supports_fp8_mma=bool(info.supports_fp8_mma),
        supports_wmma_f16=bool(info.supports_wmma_f16),
        supports_tma=bool(info.supports_tma),
        supports_wgmma=supports_wgmma,
        supports_nvfp4_mma=bool(info.supports_nvfp4_mma),
        supports_mxfp4_mma=bool(info.supports_mxfp4_mma),
        supports_mfma=bool(info.supports_mfma),
        supports_bf16_mfma=bool(info.supports_bf16_mfma),
        supports_fp8_mfma=bool(info.supports_fp8_mfma),
        hbm_bandwidth_gbps=rl["hbm_bandwidth_gbps"],
        l2_bandwidth_gbps=rl["l2_bandwidth_gbps"],
        smem_bandwidth_gbps=rl["smem_bandwidth_gbps"],
        fp32_tflops=rl["fp32_tflops"],
        fp16_tflops=rl["fp16_tflops"],
        bf16_tflops=rl["bf16_tflops"],
        fp8_tflops=rl["fp8_tflops"],
        int8_tops=rl["int8_tops"],
        launch_overhead_us=rl["launch_overhead_us"],
        clock_ghz=rl["clock_ghz"],
        measured=False,
        synthetic=synthetic,
        calibration_source="modelled_contract",
        calibration_hash=cal_hash,
        calibration_details={"note": "Modelled architectural contract (not live-measured)"},
    )


def discover_hardware_spec(
    target: str = "auto",
    device_index: Optional[int] = None,
) -> HardwareSpec:
    """Discover a physical or synthetic `HardwareSpec` wrapping `bean_hw.py`.

    - `target="cuda"` with `device_index` selects that physical PCI-ordered CUDA GPU
      (e.g., 0 = GTX 1070 Ti sm_61, 1 = RTX 3090 sm_86).
    - `target="sm_89"`, `"sm_90a"`, `"sm_120"`, `"gfx942"`, `"H100"`, `"RTX 5090"`, etc.
      returns an explicit synthetic hardware contract (`synthetic=True, measured=False`)
      when that GPU is not physically present on the host, or binds the physical device
      index when a matching physical GPU exists on the host.
    - `target="cpu"` returns a CPU spec (`synthetic=False, measured=False`).
    """
    t = (target or "auto").strip()
    t_low = t.lower()

    if t_low == "cpu":
        rl = _MODELLED_ROOFLINES["cpu"]
        cal_hash = _compute_calibration_hash(
            "cpu", "cpu", "Host CPU", False,
            rl["hbm_bandwidth_gbps"], rl["fp32_tflops"], rl["fp16_tflops"],
            rl["bf16_tflops"], rl["launch_overhead_us"],
        )
        return HardwareSpec(
            backend="cpu", arch="cpu", device_name="Host CPU", device_index=0,
            compute_cap=0, sm_count=max(1, os.cpu_count() or 1), wave_size=1,
            supported_wave_sizes=(1, 4, 8, 16, 32), static_smem_limit_bytes=0,
            max_smem_per_block_optin=0, max_smem_per_sm=0, max_threads_per_cta=1024,
            max_threads_per_sm=1024, max_blocks_per_sm=16, max_regs_per_block=65536,
            max_regs_per_thread=255, l2_cache_bytes=8 * 1024 * 1024,
            hbm_bandwidth_gbps=rl["hbm_bandwidth_gbps"], l2_bandwidth_gbps=rl["l2_bandwidth_gbps"],
            smem_bandwidth_gbps=rl["smem_bandwidth_gbps"], fp32_tflops=rl["fp32_tflops"],
            fp16_tflops=rl["fp16_tflops"], bf16_tflops=rl["bf16_tflops"],
            fp8_tflops=0.0, int8_tops=rl["int8_tops"],
            launch_overhead_us=rl["launch_overhead_us"], clock_ghz=rl["clock_ghz"],
            measured=False, synthetic=False, calibration_source="modelled_contract",
            calibration_hash=cal_hash,
        )

    cuda_devs = detect_all_cuda_devices()

    if t_low in ("cuda", "auto"):
        if cuda_devs:
            if device_index is not None:
                if device_index < 0 or device_index >= len(cuda_devs):
                    raise IndexError(
                        f"CUDA device_index={device_index} out of range (detected {len(cuda_devs)} GPU(s))"
                    )
                return _spec_from_gpu_info(cuda_devs[device_index], device_index=device_index, synthetic=False)
            # Pick highest compute capability physical device
            best_idx = max(range(len(cuda_devs)), key=lambda i: cuda_devs[i].compute_cap)
            return _spec_from_gpu_info(cuda_devs[best_idx], device_index=best_idx, synthetic=False)
        if t_low == "auto":
            rocm_info = detect_rocm_hardware()
            if rocm_info.available:
                return _spec_from_gpu_info(rocm_info, device_index=0, synthetic=False)
            return discover_hardware_spec("cpu")
        # Fallback synthetic CUDA baseline if no CUDA GPU on host
        return _spec_from_gpu_info(ARCH_PROFILES["sm_80"], device_index=None, synthetic=True)

    if t_low in ("rocm", "hip"):
        rocm_info = detect_rocm_hardware()
        if rocm_info.available:
            return _spec_from_gpu_info(rocm_info, device_index=device_index or 0, synthetic=False)
        return _spec_from_gpu_info(ARCH_PROFILES["gfx90a"], device_index=None, synthetic=True)

    # Named architecture or GPU model (e.g. "sm_86", "sm_61", "sm_89", "sm_90a", "sm_120", "RTX 3090", "H100")
    prof = get_hardware_profile(t)
    if prof.backend == "cuda" and cuda_devs:
        if device_index is not None:
            if 0 <= device_index < len(cuda_devs) and cuda_devs[device_index].arch == prof.arch:
                return _spec_from_gpu_info(cuda_devs[device_index], device_index=device_index, synthetic=False)
        else:
            for idx, dev in enumerate(cuda_devs):
                if dev.arch == prof.arch:
                    return _spec_from_gpu_info(dev, device_index=idx, synthetic=False)
    return _spec_from_gpu_info(prof, device_index=None, synthetic=True)


# Compiled CUDA + cuBLAS microbenchmark source for genuine hardware calibration on sm_61..sm_90+
_CUDA_CALIBRATION_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA_ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return 2; \
    } \
} while (0)

__global__ void empty_kernel() {}

__global__ void copy_float4_kernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void fp32_fma_kernel(float* __restrict__ out, int iters) {
    float a0 = 1.0001f + (threadIdx.x & 7) * 1e-4f;
    float a1 = 1.0002f, a2 = 1.0003f, a3 = 1.0004f;
    float a4 = 1.0005f, a5 = 1.0006f, a6 = 1.0007f, a7 = 1.0008f;
    float c = 0.99999f;
    float b = 1e-6f;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            a0 = fmaf(a0, c, b); a1 = fmaf(a1, c, b);
            a2 = fmaf(a2, c, b); a3 = fmaf(a3, c, b);
            a4 = fmaf(a4, c, b); a5 = fmaf(a5, c, b);
            a6 = fmaf(a6, c, b); a7 = fmaf(a7, c, b);
        }
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) out[0] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

__global__ void fp16_fma_kernel(float* __restrict__ out, int iters) {
#if __CUDA_ARCH__ >= 530
    __half2 h0 = __floats2half2_rn(1.0f, 1.0f);
    __half2 h1 = __floats2half2_rn(1.0f, 1.0f);
    __half2 h2 = __floats2half2_rn(1.0f, 1.0f);
    __half2 h3 = __floats2half2_rn(1.0f, 1.0f);
    __half2 c  = __floats2half2_rn(0.9995f, 0.9995f);
    __half2 b  = __floats2half2_rn(0.0005f, 0.0005f);
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            h0 = __hfma2(h0, c, b);
            h1 = __hfma2(h1, c, b);
            h2 = __hfma2(h2, c, b);
            h3 = __hfma2(h3, c, b);
        }
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) out[0] = __half2float(__low2half(h0)) + __half2float(__low2half(h1))
                         + __half2float(__low2half(h2)) + __half2float(__low2half(h3));
#else
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = 0.0f;
#endif
}

int main(int argc, char** argv) {
    int dev = (argc > 1) ? atoi(argv[1]) : 0;
    CHECK_CUDA(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    int cc = prop.major * 10 + prop.minor;

    cudaEvent_t ev_s, ev_e;
    CHECK_CUDA(cudaEventCreate(&ev_s));
    CHECK_CUDA(cudaEventCreate(&ev_e));

    // 1. Kernel launch overhead (us)
    for (int i = 0; i < 32; ++i) empty_kernel<<<1, 1>>>();
    CHECK_CUDA(cudaDeviceSynchronize());
    const int n_launches = 500;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_launches; ++i) empty_kernel<<<1, 1>>>();
    CHECK_CUDA(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    double launch_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)n_launches;

    // 2. Effective HBM bandwidth (GB/s) using 64 MiB float4 streaming copy (128 MiB R+W)
    size_t copy_bytes = 64ULL * 1024ULL * 1024ULL;
    size_t n_vec = copy_bytes / sizeof(float4);
    float4 *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, copy_bytes));
    CHECK_CUDA(cudaMalloc(&d_dst, copy_bytes));
    CHECK_CUDA(cudaMemset(d_src, 1, copy_bytes));
    int bw_blocks = prop.multiProcessorCount * 8;
    for (int i = 0; i < 5; ++i) copy_float4_kernel<<<bw_blocks, 256>>>(d_src, d_dst, n_vec);
    CHECK_CUDA(cudaDeviceSynchronize());
    const int bw_reps = 20;
    CHECK_CUDA(cudaEventRecord(ev_s));
    for (int i = 0; i < bw_reps; ++i) copy_float4_kernel<<<bw_blocks, 256>>>(d_src, d_dst, n_vec);
    CHECK_CUDA(cudaEventRecord(ev_e));
    CHECK_CUDA(cudaEventSynchronize(ev_e));
    float bw_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&bw_ms, ev_s, ev_e));
    double hbm_gbps = (2.0 * (double)copy_bytes * bw_reps) / ((double)bw_ms * 1e6);
    cudaFree(d_src);
    cudaFree(d_dst);

    // 3. FP32 ALU peak (TFLOPS)
    float* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(float) * 4));
    int alu_blocks = prop.multiProcessorCount * 16;
    int alu_threads = 256;
    int fma_iters = (cc >= 80) ? 2048 : 1024;
    fp32_fma_kernel<<<alu_blocks, alu_threads>>>(d_out, 64);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev_s));
    fp32_fma_kernel<<<alu_blocks, alu_threads>>>(d_out, fma_iters);
    CHECK_CUDA(cudaEventRecord(ev_e));
    CHECK_CUDA(cudaEventSynchronize(ev_e));
    float fp32_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&fp32_ms, ev_s, ev_e));
    // 8 accum * 16 unroll * 2 flops/FMA = 256 flops per iter per thread
    double fp32_alu_tflops = ((double)alu_blocks * alu_threads * (double)fma_iters * 256.0) / ((double)fp32_ms * 1e9);

    // 4. GEMM TFLOPS via cuBLAS (FP32, FP16 Tensor Core / native, BF16 Tensor Core on sm_80+)
    double fp32_gemm_tflops = fp32_alu_tflops;
    double fp16_tflops = 0.0;
    double bf16_tflops = 0.0;

    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS) {
        int N = (cc >= 80) ? 4096 : 2048;
        size_t sz4 = (size_t)N * N * 4;
        void *dA = nullptr, *dB = nullptr, *dC = nullptr;
        if (cudaMalloc(&dA, sz4) == cudaSuccess &&
            cudaMalloc(&dB, sz4) == cudaSuccess &&
            cudaMalloc(&dC, sz4) == cudaSuccess) {
            cudaMemset(dA, 0, sz4);
            cudaMemset(dB, 0, sz4);
            cudaMemset(dC, 0, sz4);
            float alpha = 1.0f, beta = 0.0f;
            double flops = 2.0 * (double)N * (double)N * (double)N;

            // FP32 SGEMM (pedantic FP32)
            cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                         dA, CUDA_R_32F, N, dB, CUDA_R_32F, N, &beta,
                         dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
            cudaDeviceSynchronize();
            int reps = (cc >= 80) ? 6 : 4;
            cudaEventRecord(ev_s);
            for (int r = 0; r < reps; ++r) {
                cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                             dA, CUDA_R_32F, N, dB, CUDA_R_32F, N, &beta,
                             dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
            }
            cudaEventRecord(ev_e);
            cudaEventSynchronize(ev_e);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_s, ev_e);
            if (ms > 0.0f) fp32_gemm_tflops = (flops * reps) / ((double)ms * 1e9);

            // FP16 Tensor Core GEMM on sm_70+
            if (cc >= 70) {
                cublasStatus_t st = cublasGemmEx(
                    handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                    dA, CUDA_R_16F, N, dB, CUDA_R_16F, N, &beta,
                    dC, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st == CUBLAS_STATUS_SUCCESS) {
                    cudaDeviceSynchronize();
                    int reps16 = 10;
                    cudaEventRecord(ev_s);
                    for (int r = 0; r < reps16; ++r) {
                        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                                     dA, CUDA_R_16F, N, dB, CUDA_R_16F, N, &beta,
                                     dC, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                    cudaEventRecord(ev_e);
                    cudaEventSynchronize(ev_e);
                    float ms16 = 0.0f;
                    cudaEventElapsedTime(&ms16, ev_s, ev_e);
                    if (ms16 > 0.0f) fp16_tflops = (flops * reps16) / ((double)ms16 * 1e9);
                }
            }

            // BF16 Tensor Core GEMM on sm_80+
            if (cc >= 80) {
                cublasStatus_t st = cublasGemmEx(
                    handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                    dA, CUDA_R_16BF, N, dB, CUDA_R_16BF, N, &beta,
                    dC, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st == CUBLAS_STATUS_SUCCESS) {
                    cudaDeviceSynchronize();
                    int repsbf = 10;
                    cudaEventRecord(ev_s);
                    for (int r = 0; r < repsbf; ++r) {
                        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                                     dA, CUDA_R_16BF, N, dB, CUDA_R_16BF, N, &beta,
                                     dC, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                    cudaEventRecord(ev_e);
                    cudaEventSynchronize(ev_e);
                    float msbf = 0.0f;
                    cudaEventElapsedTime(&msbf, ev_s, ev_e);
                    if (msbf > 0.0f) bf16_tflops = (flops * repsbf) / ((double)msbf * 1e9);
                }
            }
        }
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dC) cudaFree(dC);
        cublasDestroy(handle);
    }

    // Native FP16 ALU measurement for pre-Volta GPUs (e.g. Pascal sm_61)
    if (cc < 70 || fp16_tflops <= 0.0) {
        int h_iters = 512;
        fp16_fma_kernel<<<alu_blocks, alu_threads>>>(d_out, 32);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev_s));
        fp16_fma_kernel<<<alu_blocks, alu_threads>>>(d_out, h_iters);
        CHECK_CUDA(cudaEventRecord(ev_e));
        CHECK_CUDA(cudaEventSynchronize(ev_e));
        float fp16_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&fp16_ms, ev_s, ev_e));
        // 4 half2 * 2 lanes * 16 unroll * 2 flops/FMA = 256 flops/iter/thread
        if (fp16_ms > 0.0f) {
            fp16_tflops = ((double)alu_blocks * alu_threads * (double)h_iters * 256.0) / ((double)fp16_ms * 1e9);
        }
    }

    cudaFree(d_out);
    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);

    double fp32_eff = (fp32_gemm_tflops > 0.0) ? fmax(fp32_gemm_tflops, fp32_alu_tflops * 0.5) : fp32_alu_tflops;
    int optin = (int)prop.sharedMemPerBlockOptin;
    if (optin <= 0) optin = (int)prop.sharedMemPerBlock;
    int clock_khz = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);

    printf("{\"device_index\":%d,\"device_name\":\"%s\",\"compute_cap\":%d,\"sm_count\":%d,"
           "\"static_smem\":%zu,\"optin_smem\":%d,\"sm_smem\":%zu,\"l2_cache_bytes\":%d,"
           "\"clock_ghz\":%.4f,\"hbm_bandwidth_gbps\":%.3f,\"fp32_tflops\":%.4f,"
           "\"fp32_alu_tflops\":%.4f,\"fp32_gemm_tflops\":%.4f,\"fp16_tflops\":%.4f,"
           "\"bf16_tflops\":%.4f,\"launch_overhead_us\":%.3f}\n",
           dev, prop.name, cc, prop.multiProcessorCount,
           prop.sharedMemPerBlock, optin, prop.sharedMemPerMultiprocessor, prop.l2CacheSize,
           (double)clock_khz / 1e6, hbm_gbps, fp32_eff,
           fp32_alu_tflops, fp32_gemm_tflops, fp16_tflops, bf16_tflops, launch_us);
    return 0;
}
"""


def _compile_and_run_cuda_calibration(arch: str, device_index: int) -> Optional[Dict[str, Any]]:
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        return None
    arch_norm = arch.lower()
    if arch_norm.endswith("a"):
        arch_norm = arch_norm[:-1]
    src_hash = hashlib.sha256(_CUDA_CALIBRATION_SRC.encode("utf-8")).hexdigest()[:12]
    cache_dir = Path(tempfile.gettempdir()) / "bean_hw_cal_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / f"cal_{arch_norm}_{src_hash}"

    if not bin_path.exists():
        cu_path = cache_dir / f"cal_{arch_norm}_{src_hash}.cu"
        tmp_bin = cache_dir / f"cal_{arch_norm}_{src_hash}.{os.getpid()}.tmp"
        cu_path.write_text(_CUDA_CALIBRATION_SRC, encoding="utf-8")
        cmd = [nvcc, "-O3", f"-arch={arch_norm}", str(cu_path), "-o", str(tmp_bin), "-lcublas"]
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if pr.returncode != 0:
            if tmp_bin.exists():
                tmp_bin.unlink(missing_ok=True)
            return None
        os.replace(tmp_bin, bin_path)

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    pr = subprocess.run(
        [str(bin_path), str(int(device_index))],
        capture_output=True, text=True, timeout=60, env=env,
    )
    if pr.returncode != 0:
        return None
    for line in reversed(pr.stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                pass
    return None


def calibrate_hardware_spec(
    hw: HardwareSpec,
    run_live_bench: bool = True,
) -> HardwareSpec:
    """Calibrate `hw` with real physical GPU microbenchmarks when available.

    - Measures effective HBM bandwidth (GB/s), FP32/FP16/BF16 throughput (TFLOPS),
      and kernel launch overhead (us) on the physical CUDA device.
    - NEVER fabricates measurements for synthetic/unavailable GPUs (`sm_89`, `sm_90a`,
      `sm_120`, ROCm without hardware) or when `run_live_bench=False`; preserves
      `measured=False` and `calibration_source="modelled_contract"`.
    """
    if not run_live_bench or hw.synthetic or hw.backend != "cuda" or hw.device_index is None:
        cal_hash = _compute_calibration_hash(
            hw.backend, hw.arch, hw.device_name, False,
            hw.hbm_bandwidth_gbps, hw.fp32_tflops, hw.fp16_tflops,
            hw.bf16_tflops, hw.launch_overhead_us,
        )
        return replace(
            hw,
            measured=False,
            calibration_source="modelled_contract",
            calibration_hash=cal_hash,
        )

    res = _compile_and_run_cuda_calibration(hw.arch, hw.device_index)
    if res is None:
        # Honest fallback: do NOT claim measured=True if benchmark could not execute
        cal_hash = _compute_calibration_hash(
            hw.backend, hw.arch, hw.device_name, False,
            hw.hbm_bandwidth_gbps, hw.fp32_tflops, hw.fp16_tflops,
            hw.bf16_tflops, hw.launch_overhead_us,
        )
        return replace(
            hw,
            measured=False,
            calibration_source="modelled_contract_fallback",
            calibration_hash=cal_hash,
            calibration_details={"note": "Live CUDA calibration unavailable; retained modelled contract"},
        )

    hbm_bw = float(res["hbm_bandwidth_gbps"])
    fp32_tf = float(res["fp32_tflops"])
    fp16_tf = float(res["fp16_tflops"])
    bf16_tf = float(res["bf16_tflops"]) if hw.supports_bf16 else 0.0
    launch_us = float(res["launch_overhead_us"])
    dev_name = str(res.get("device_name") or hw.device_name)
    clock_ghz = float(res.get("clock_ghz") or hw.clock_ghz)
    sm_count = int(res.get("sm_count") or hw.sm_count)
    l2_bytes = int(res.get("l2_cache_bytes") or hw.l2_cache_bytes)
    optin_smem = int(res.get("optin_smem") or hw.max_smem_per_block_optin)
    sm_smem = int(res.get("sm_smem") or hw.max_smem_per_sm)

    cal_hash = _compute_calibration_hash(
        hw.backend, hw.arch, dev_name, True,
        hbm_bw, fp32_tf, fp16_tf, bf16_tf, launch_us,
    )
    return replace(
        hw,
        device_name=dev_name,
        sm_count=sm_count,
        max_smem_per_block_optin=optin_smem,
        max_smem_per_sm=sm_smem,
        l2_cache_bytes=l2_bytes,
        clock_ghz=clock_ghz if clock_ghz > 0 else hw.clock_ghz,
        hbm_bandwidth_gbps=hbm_bw,
        fp32_tflops=fp32_tf,
        fp16_tflops=fp16_tf,
        bf16_tflops=bf16_tf,
        launch_overhead_us=launch_us,
        measured=True,
        synthetic=False,
        calibration_source="live_cuda_microbench",
        calibration_hash=cal_hash,
        calibration_details={
            "fp32_alu_tflops": float(res.get("fp32_alu_tflops", fp32_tf)),
            "fp32_gemm_tflops": float(res.get("fp32_gemm_tflops", fp32_tf)),
            "device_index": int(res.get("device_index", hw.device_index)),
            "static_smem": int(res.get("static_smem", hw.static_smem_limit_bytes)),
        },
    )


# ============================================================================
# 4. Independent Legality Checker & Capability-Based Dispatch
# ============================================================================

@dataclass(frozen=True)
class LegalityViolation:
    code: str
    message: str
    severity: str = "error"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LegalityReport:
    legal: bool
    violations: Tuple[LegalityViolation, ...]
    estimated_smem_bytes: int
    requires_optin_smem: bool
    smem_limit_bytes: int
    threads_per_cta: int
    warps_per_cta: int
    hw_arch: str

    @property
    def codes(self) -> Tuple[str, ...]:
        return tuple(v.code for v in self.violations)

    @property
    def reasons(self) -> Tuple[str, ...]:
        return tuple(v.message for v in self.violations)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "legal": self.legal,
            "violations": [v.to_dict() for v in self.violations],
            "estimated_smem_bytes": self.estimated_smem_bytes,
            "requires_optin_smem": self.requires_optin_smem,
            "smem_limit_bytes": self.smem_limit_bytes,
            "threads_per_cta": self.threads_per_cta,
            "warps_per_cta": self.warps_per_cta,
            "hw_arch": self.hw_arch,
        }


def estimate_schedule_smem_bytes(
    sched_ir: ScheduleIR,
    problem_dims: Optional[Dict[str, int]] = None,
    *,
    num_fused_contracts: Optional[int] = None,
    contract_shapes: Optional[Sequence[Tuple[int, int, int, int, int]]] = None,
) -> int:
    """Estimate total shared memory / LDS footprint (bytes) required by a `ScheduleIR`.

    P0-FixB multi-contract parity:
      - When `sched_ir.dual_contract_fuse == 1` on `k >= 2` shared-A contracts, computes
        `stages * (bm * bk * elem_a + k * bk * bn * elem_b)` (e.g. 2-contract 128x64x32 BF16
        at `stages=2` yields `2 * (8192 + 2*4096) = 32768 B`).
      - When `sched_ir.dual_contract_fuse == 0` on sequential non-overlapping contracts
        (`contract_shapes` of `(bm, bn, bk, elem_a, elem_b)`), takes `max_i` over sequential
        live ranges rather than summing disjoint regions.
    """
    t = sched_ir.tiling
    w = sched_ir.warp
    r = sched_ir.residency
    v = sched_ir.vectorisation
    p = sched_ir.pipeline
    fo = sched_ir.fusion_order
    nb = sched_ir.node_bindings or {}
    fam = (sched_ir.workload_family or "generic").lower()

    if sched_ir.target == "cpu":
        return 0

    elem_b = _elem_bytes_for_prec(r.smem_prec, default_bytes=2)
    stages = max(1, int(p.stages))

    if fam == "gemm":
        bm = max(1, int(t.BM))
        bn = max(1, int(t.BN))
        bk = max(1, int(t.BK))
        ins = sched_ir.instruction
        is_fp8_tile = (
            (r.smem_prec or "").lower() in ("fp8", "f8e4m3", "f8e5m2")
            or ins.mma_shape == "m16n8k32"
            or ins.fp8_epilogue_mode.startswith("fp8_")
            or int(p.fp8_pipe_stages) > 1
        )
        # Resolve effective fused shared-A contract multiplicity `k_fused`
        if int(sched_ir.dual_contract_fuse) != 0:
            if num_fused_contracts is not None:
                k_fused = max(1, int(num_fused_contracts))
            else:
                k_nb = int(nb.get("shared_a_contract_count", 0) or 0)
                k_fused = max(2, k_nb) if k_nb != 1 else 2
        else:
            k_fused = 1

        if is_fp8_tile:
            fp8_stages = max(stages, int(p.fp8_pipe_stages))
            if k_fused >= 2:
                ab_bytes = fp8_stages * (bm * bk + k_fused * bk * bn) * 1
            elif contract_shapes:
                ab_bytes = max(fp8_stages * (cbm * cbk * cea + cbk * cbn * ceb) for cbm, cbn, cbk, cea, ceb in contract_shapes)
            else:
                ab_bytes = fp8_stages * (bm * bk + bk * bn) * 1
            fp8_ep = (bm * bn) if ins.fp8_epilogue_mode.startswith("fp8_") else 0
            amax_slot = 128 if ins.fp8_epilogue_mode.endswith("dynamic_amax") else 0
            total_gemm = max(ab_bytes, fp8_ep) + amax_slot
        else:
            if k_fused >= 2:
                ab_bytes = stages * (bm * bk * elem_b + k_fused * bk * bn * elem_b)
            elif contract_shapes:
                ab_bytes = max(stages * (cbm * cbk * cea + cbk * cbn * ceb) for cbm, cbn, cbk, cea, ceb in contract_shapes)
            else:
                ab_bytes = stages * (bm * bk + bk * bn) * elem_b
            ep_bytes = (bm * bn * elem_b) if (v.packed_epilogue or fo.epilogue_fusion == "smem_vec") else 0
            if r.buffer_reuse == "epilogue_alias":
                total_gemm = max(ab_bytes, ep_bytes)
            else:
                total_gemm = ab_bytes + ep_bytes
        # Hopper consumer WG TMA/mbarrier metadata
        if int(p.hopper_consumer_wgs) > 0:
            total_gemm += max(1, stages) * 64
        # Explicit cross-GEMM SMEM handoff staging overhead
        if r.smem_handoff_policy == "compact_2d":
            total_gemm += ((bm * bn * elem_b + 15) & ~15)
        elif r.smem_handoff_policy == "flat":
            wide_n = int(problem_dims["N"]) if (problem_dims and "N" in problem_dims) else bn
            flat_elems = max(bm * bn, (bm - 1) * wide_n + bn)
            total_gemm += ((flat_elems * elem_b + 15) & ~15)
        return total_gemm

    if fam == "attention":
        br = max(1, int(t.BR))
        bc = max(1, int(t.BC))
        bd = max(1, int(t.BD))
        if problem_dims and "D" in problem_dims:
            bd = min(bd, int(problem_dims["D"])) if bd > int(problem_dims["D"]) else bd
        q_bytes = (br * bd * elem_b) if r.q_resident == "smem" else 0
        if r.kv_buf_mode == "separate":
            kv_slabs = stages * 2
        elif r.kv_buf_mode == "ring":
            kv_slabs = stages + 1
        elif r.kv_buf_mode == "shared":
            kv_slabs = max(1, stages)
        else:  # "double"
            kv_slabs = max(2, stages)
        kv_bytes = kv_slabs * bc * bd * elem_b
        p_bytes = (br * bc * 4) if r.buffer_reuse == "smem" else 0
        o_bytes = (br * bd * 4) if r.o_resident == "smem" else 0
        softmax_scratch = br * 8
        pb_bytes = 0
        if r.pair_bias_smem:
            pb_stages = max(1, int(r.pair_bias_stages))
            pb_bytes = pb_stages * br * (bc + 4) * 4
        return q_bytes + kv_bytes + p_bytes + o_bytes + softmax_scratch + pb_bytes

    if fam in ("reduction", "scan"):
        if fo.sync_mode == "smem_tree" or fo.scan_strategy != "none":
            return int(w.threads_per_cta) * 4 * min(stages, 2)
        return max(1, int(w.warps_per_cta)) * 4

    if fam == "elementwise":
        return (int(w.threads_per_cta) * int(v.vec_width) * elem_b) if v.packed_epilogue else 0

    # Generic fallback
    if sched_ir.instruction.mma_mode != "fma":
        return stages * (max(1, int(t.BM)) * max(1, int(t.BK)) + max(1, int(t.BK)) * max(1, int(t.BN))) * elem_b
    return 0


def check_schedule_ir_legality(
    sched_ir: ScheduleIR,
    hw: HardwareSpec,
    problem_dims: Optional[Dict[str, int]] = None,
    allow_optin_smem: bool = True,
) -> LegalityReport:
    """Independent legality checker verifying SMEM budgets (static vs opt-in dynamic),
    thread/warp limits, wave size, SM capability gates (MMA/WMMA/WGMMA/cp.async/ldmatrix/TMA/MFMA),
    vector alignment, and Split-K/pipeline buffer bounds."""
    viols: List[LegalityViolation] = []
    t = sched_ir.tiling
    w = sched_ir.warp
    r = sched_ir.residency
    v = sched_ir.vectorisation
    p = sched_ir.pipeline
    ins = sched_ir.instruction
    fo = sched_ir.fusion_order

    def add(code: str, msg: str) -> None:
        viols.append(LegalityViolation(code=code, message=msg))

    # 1. Target vs hardware backend compatibility
    if sched_ir.target != hw.backend:
        add("BACKEND_MISMATCH", f"Schedule target {sched_ir.target!r} != hardware backend {hw.backend!r}")

    # 2. Positive tiling dimensions
    for nm, val in (
        ("BM", t.BM), ("BN", t.BN), ("BK", t.BK), ("BD", t.BD),
        ("BR", t.BR), ("BC", t.BC), ("tile_m", t.tile_m),
        ("tile_n", t.tile_n), ("tile_k", t.tile_k),
    ):
        if int(val) <= 0:
            add("INVALID_TILE_DIM", f"Tiling dimension {nm}={val} must be positive")

    # 3. Wave size compatibility
    ws = int(w.wave_size)
    if hw.backend in ("cuda", "rocm"):
        ws_err = validate_wave_size_compat(hw.backend, ws, hw.supported_wave_sizes)
        if ws_err:
            add("INVALID_WAVE_SIZE", ws_err)
    elif ws <= 0:
        add("INVALID_WAVE_SIZE", f"wave_size={ws} must be positive")

    # 4. Thread & warp limits
    thr = int(w.threads_per_cta)
    warps = int(w.warps_per_cta)
    if thr <= 0 or thr > hw.max_threads_per_cta:
        add("THREADS_OUT_OF_RANGE", f"threads_per_cta={thr} outside [1, {hw.max_threads_per_cta}]")
    if hw.backend in ("cuda", "rocm"):
        if ws > 0 and thr % ws != 0:
            add("THREADS_NOT_WAVE_MULTIPLE", f"threads_per_cta={thr} is not divisible by wave_size={ws}")
        if not _is_power_of_two(warps):
            add("NON_POW2_WARPS", f"warps_per_cta={warps} must be a positive power of two")
        if ws > 0 and warps * ws != thr:
            add("WARP_THREAD_MISMATCH", f"warps_per_cta ({warps}) * wave_size ({ws}) != threads_per_cta ({thr})")
        if not _is_power_of_two(int(w.warp_m)) or not _is_power_of_two(int(w.warp_n)):
            add("NON_POW2_WARP_GRID", f"warp_m={w.warp_m}, warp_n={w.warp_n} must be positive powers of two")
        if sched_ir.workload_family == "gemm" and int(w.warp_m) * int(w.warp_n) > warps:
            add("WARP_GRID_EXCEEDS_CTA", f"warp_m*warp_n ({w.warp_m*w.warp_n}) exceeds warps_per_cta ({warps})")
    if int(w.launch_min_ctas) <= 0:
        add("INVALID_LAUNCH_BOUNDS", f"launch_min_ctas={w.launch_min_ctas} must be >= 1")
    elif hw.backend in ("cuda", "rocm"):
        if int(w.launch_min_ctas) > hw.max_blocks_per_sm:
            add("LAUNCH_MIN_CTAS_EXCEEDS_SM", f"launch_min_ctas={w.launch_min_ctas} > max_blocks_per_sm={hw.max_blocks_per_sm}")
        if int(w.launch_min_ctas) * thr > hw.max_threads_per_sm:
            add(
                "LAUNCH_BOUNDS_THREADS_EXCEEDED",
                f"launch_min_ctas ({w.launch_min_ctas}) * threads_per_cta ({thr}) > max_threads_per_sm ({hw.max_threads_per_sm})",
            )

    # 5. SMEM budget (respecting static vs opt-in dynamic SMEM)
    est_smem = estimate_schedule_smem_bytes(sched_ir, problem_dims=problem_dims)
    smem_limit = hw.max_smem_per_block_optin if allow_optin_smem else hw.static_smem_limit_bytes
    requires_optin = (hw.backend == "cuda" and est_smem > hw.static_smem_limit_bytes)
    if hw.backend in ("cuda", "rocm"):
        if not allow_optin_smem and est_smem > hw.static_smem_limit_bytes:
            add(
                "SMEM_STATIC_EXCEEDED",
                f"Estimated SMEM {est_smem}B exceeds static SMEM limit {hw.static_smem_limit_bytes}B on {hw.arch}",
            )
        if est_smem > hw.max_smem_per_block_optin:
            add(
                "SMEM_OPTIN_EXCEEDED",
                f"Estimated SMEM {est_smem}B exceeds opt-in SMEM limit {hw.max_smem_per_block_optin}B on {hw.arch}",
            )
        if int(w.launch_min_ctas) > 1 and est_smem * int(w.launch_min_ctas) > hw.max_smem_per_sm:
            add(
                "SMEM_PER_SM_EXCEEDED",
                f"launch_min_ctas ({w.launch_min_ctas}) * SMEM ({est_smem}B) exceeds max_smem_per_sm ({hw.max_smem_per_sm}B)",
            )

    # 6. Pipeline & SM capability gates
    stages = int(p.stages)
    if stages < 1 or stages > 8:
        add("PIPELINE_STAGES_OUT_OF_RANGE", f"pipeline.stages={stages} outside [1, 8]")
    if p.cp_async and not hw.supports_cp_async:
        add("UNSUPPORTED_CP_ASYNC", f"cp.async requires sm_80+; unsupported on {hw.arch}")
    if p.ldmatrix_mode != "none" and not hw.supports_ldmatrix:
        add("UNSUPPORTED_LDMATRIX", f"ldmatrix ({p.ldmatrix_mode}) requires sm_75+; unsupported on {hw.arch}")
    if p.tma_enabled and not hw.supports_tma:
        add("UNSUPPORTED_TMA", f"TMA requires sm_90+; unsupported on {hw.arch}")
    if p.warp_specialised:
        if hw.backend != "cuda" or hw.compute_cap < 90:
            add("UNSUPPORTED_WARP_SPEC", f"warp_specialised requires CUDA sm_90+; unsupported on {hw.arch}")
        if warps < 4:
            add("WARP_SPEC_MIN_WARPS", f"warp_specialised requires warps_per_cta >= 4, got {warps}")

    # 7. Instruction & MMA capability gates
    mma = ins.mma_mode
    if mma == "tc_mma":
        if not hw.supports_tc_mma:
            add("UNSUPPORTED_TC_MMA", f"tc_mma requires sm_80+ or CDNA MFMA; unsupported on {hw.arch}")
    elif mma == "wmma":
        if not hw.supports_wmma_f16:
            add("UNSUPPORTED_WMMA", f"wmma requires sm_70+ or RDNA3+; unsupported on {hw.arch}")
    elif mma == "wgmma":
        if not hw.supports_wgmma:
            add("UNSUPPORTED_WGMMA", f"wgmma requires sm_90+; unsupported on {hw.arch}")
        if warps < 4:
            add("WGMMA_MIN_WARPS", f"wgmma warpgroup requires warps_per_cta >= 4, got {warps}")
    elif mma == "mfma":
        if not hw.supports_mfma:
            add("UNSUPPORTED_MFMA", f"mfma requires AMD CDNA; unsupported on {hw.arch}")
    elif mma != "fma":
        add("UNKNOWN_MMA_MODE", f"Unknown mma_mode {mma!r}")

    # MMA tile shape alignment checks
    if mma in ("tc_mma", "wgmma") and sched_ir.workload_family == "gemm":
        m_req = 64 if mma == "wgmma" else 16
        n_req = 16 if mma == "wgmma" else 8
        k_req = 16
        if t.BM < m_req or t.BM % m_req != 0:
            add("MMA_TILE_M_MISALIGNED", f"{mma} requires BM multiple of {m_req}, got BM={t.BM}")
        if t.BN < n_req or t.BN % n_req != 0:
            add("MMA_TILE_N_MISALIGNED", f"{mma} requires BN multiple of {n_req}, got BN={t.BN}")
        if t.BK < k_req or t.BK % k_req != 0:
            add("MMA_TILE_K_MISALIGNED", f"{mma} requires BK multiple of {k_req}, got BK={t.BK}")

    # Precision capability gates
    sprec = (r.smem_prec or "").lower()
    if sprec == "bf16" and not hw.supports_bf16:
        add("UNSUPPORTED_BF16", f"smem_prec='bf16' unsupported on {hw.arch}")
    if sprec in ("fp8", "f8e4m3", "f8e5m2") and not hw.supports_fp8_mma:
        add("UNSUPPORTED_FP8", f"smem_prec={sprec!r} unsupported on {hw.arch}")
    if fo.sync_mode == "mbarrier" and (hw.backend != "cuda" or hw.compute_cap < 80):
        add("UNSUPPORTED_MBARRIER", f"sync_mode='mbarrier' requires CUDA sm_80+; unsupported on {hw.arch}")

    # 8. Vector alignment & unroll bounds
    vw = int(v.vec_width)
    elem_b = _elem_bytes_for_prec(r.smem_prec, default_bytes=2)
    if not _is_power_of_two(vw) or vw > 16:
        add("INVALID_VEC_WIDTH", f"vec_width={vw} must be a power of two in [1, 16]")
    elif hw.backend in ("cuda", "rocm") and vw * elem_b > 16:
        add(
            "VECTOR_ALIGNMENT_EXCEEDS_128B",
            f"vec_width ({vw}) * elem_bytes ({elem_b}) = {vw * elem_b}B exceeds 16B (128-bit) GPU vector load limit",
        )
    if int(v.elem_per_thread) <= 0 or int(v.elem_per_thread) > 16:
        add("INVALID_ELEM_PER_THREAD", f"elem_per_thread={v.elem_per_thread} outside [1, 16]")
    if int(v.unroll_factor) <= 0 or int(v.unroll_factor) > 16:
        add("INVALID_UNROLL_FACTOR", f"unroll_factor={v.unroll_factor} outside [1, 16]")

    # 9. Split-K bounds & deterministic mode
    sk = int(t.split_k)
    if t.split_k_mode not in ("atomic", "workspace", "deterministic"):
        add("INVALID_SPLIT_K_MODE", f"split_k_mode={t.split_k_mode!r} not in ('atomic', 'workspace', 'deterministic')")
    if not _is_power_of_two(sk) or sk > 16:
        add("INVALID_SPLIT_K", f"split_k={sk} must be a power of two in [1, 16]")
    elif problem_dims and "K" in problem_dims and sk > 1:
        k_dim = int(problem_dims["K"])
        if k_dim < sk * max(1, int(t.BK)):
            add(
                "SPLIT_K_EXCEEDS_K_TILES",
                f"split_k={sk} with BK={t.BK} requires K >= {sk * t.BK}, got K={k_dim}",
            )

    # 10. Bean v0.4 Optimisation Capability & Resource Legality Gates
    # 10a. Generalised contract layout & SMEM handoff validation
    if r.contract_layout_mode not in ("auto", "nn", "nt", "tn", "tt"):
        add("INVALID_CONTRACT_LAYOUT_MODE", f"contract_layout_mode={r.contract_layout_mode!r} invalid")
    if r.smem_handoff_policy not in ("auto", "compact_2d", "flat", "disabled"):
        add("INVALID_SMEM_HANDOFF_POLICY", f"smem_handoff_policy={r.smem_handoff_policy!r} invalid")

    # 10b. Pattern-4 PairBias SMEM staging validation
    if r.pair_bias_smem:
        if int(r.pair_bias_stages) < 1 or int(r.pair_bias_stages) > 4:
            add("INVALID_PAIR_BIAS_STAGES", f"pair_bias_stages={r.pair_bias_stages} outside [1, 4]")
    elif int(r.pair_bias_stages) < 0 or int(r.pair_bias_stages) > 4:
        add("INVALID_PAIR_BIAS_STAGES", f"pair_bias_stages={r.pair_bias_stages} outside [0, 4]")

    # 10c. FP8 Tensor Core (`m16n8k32` requires sm_89+ / supports_fp8_mma)
    if ins.fp8_scale_granularity not in ("tensor", "row", "block_1x128", "block_128x128"):
        add("INVALID_FP8_SCALE_GRANULARITY", f"fp8_scale_granularity={ins.fp8_scale_granularity!r} invalid")
    if ins.fp8_epilogue_mode not in ("f32", "bf16", "fp8_e4m3_static", "fp8_e4m3_dynamic_amax", "fp8_e5m2_dynamic_amax"):
        add("INVALID_FP8_EPILOGUE_MODE", f"fp8_epilogue_mode={ins.fp8_epilogue_mode!r} invalid")
    if int(v.fp8_vec_load_bits) not in (32, 128):
        add("INVALID_FP8_VEC_LOAD_BITS", f"fp8_vec_load_bits={v.fp8_vec_load_bits} must be 32 or 128")
    if int(p.fp8_pipe_stages) < 1 or int(p.fp8_pipe_stages) > 4:
        add("INVALID_FP8_PIPE_STAGES", f"fp8_pipe_stages={p.fp8_pipe_stages} outside [1, 4]")

    uses_native_fp8_mma = (
        ins.mma_shape == "m16n8k32"
        or (sprec in ("fp8", "f8e4m3", "f8e5m2") and mma in ("tc_mma", "wgmma"))
    )
    if uses_native_fp8_mma:
        if not hw.supports_fp8_mma or (hw.backend == "cuda" and hw.compute_cap < 89):
            add(
                "UNSUPPORTED_FP8_MMA_M16N8K32",
                f"Native FP8 m16n8k32 Tensor Core MMA requires sm_89+ (or CDNA3/RDNA4); unsupported on {hw.arch}",
            )
        if sched_ir.workload_family == "gemm":
            if int(t.BK) < 32 or (int(t.BK) % 32) != 0:
                add("FP8_MMA_TILE_K_MISALIGNED", f"FP8 m16n8k32 requires BK multiple of 32, got BK={t.BK}")
            if int(w.warp_m) > 0 and (int(t.BM) < int(w.warp_m) * 16 or int(t.BM) % (int(w.warp_m) * 16) != 0):
                add("FP8_WARP_M_MISALIGNED", f"FP8 BM={t.BM} must be a multiple of warp_m*16={w.warp_m * 16}")
            if int(w.warp_n) > 0 and (int(t.BN) < int(w.warp_n) * 8 or int(t.BN) % (int(w.warp_n) * 8) != 0):
                add("FP8_WARP_N_MISALIGNED", f"FP8 BN={t.BN} must be a multiple of warp_n*8={w.warp_n * 8}")
            # Conservative register budget check for FP8 accumulators (especially 2-level block scaling)
            wm_iters = max(1, int(t.BM) // max(1, int(w.warp_m) * 16))
            wn_iters = max(1, int(t.BN) // max(1, int(w.warp_n) * 8))
            acc_regs = wm_iters * wn_iters * 4 * (2 if ins.fp8_scale_granularity in ("block_1x128", "block_128x128") else 1)
            est_fp8_regs = acc_regs + 4 * min(wm_iters, 2) + 2 * min(wn_iters, 2) + 40
            if est_fp8_regs > hw.max_regs_per_thread or est_fp8_regs * thr > hw.max_regs_per_block:
                add(
                    "FP8_REG_BUDGET_EXCEEDED",
                    f"FP8 tile requires ~{est_fp8_regs} regs/thr ({est_fp8_regs * thr} regs/CTA) exceeding {hw.arch} register file",
                )

    # 10d. Hopper sm_90a warp-group consumer WGs & ping-pong scheduling
    arch_low = (hw.arch or "").lower()
    if int(p.hopper_consumer_wgs) < 0 or int(p.hopper_consumer_wgs) > 3:
        add("INVALID_HOPPER_CONSUMER_WGS", f"hopper_consumer_wgs={p.hopper_consumer_wgs} outside [0, 3]")
    if int(p.hopper_consumer_wgs) > 0 or p.hopper_pingpong:
        is_hopper_sm90a = (hw.backend == "cuda" and hw.compute_cap == 90 and arch_low.endswith("a") and hw.supports_wgmma)
        if not is_hopper_sm90a:
            add(
                "UNSUPPORTED_HOPPER_SM90A_FEATURE",
                f"Hopper consumer WGs ({p.hopper_consumer_wgs}) / pingpong ({p.hopper_pingpong}) require CUDA sm_90a; unsupported on {hw.arch}",
            )
        if int(p.hopper_consumer_wgs) > 0 and warps < int(p.hopper_consumer_wgs) * 4:
            add(
                "HOPPER_CONSUMER_WG_WARPS_TOO_FEW",
                f"hopper_consumer_wgs={p.hopper_consumer_wgs} requires warps_per_cta >= {int(p.hopper_consumer_wgs) * 4}, got {warps}",
            )
        if p.hopper_pingpong and int(p.hopper_consumer_wgs) < 2:
            add(
                "HOPPER_PINGPONG_REQUIRES_2_CONSUMER_WGS",
                f"hopper_pingpong requires hopper_consumer_wgs >= 2, got {p.hopper_consumer_wgs}",
            )

    # 10e. Blackwell FP4 ISA discrimination (`tcgen05` on sm_100a ONLY; `mma_m16n8k64` on sm_120a ONLY)
    fp4_isa = (ins.blackwell_fp4_isa or "auto").lower()
    if fp4_isa not in ("auto", "tcgen05", "mma_m16n8k64", "portable"):
        add("INVALID_BLACKWELL_FP4_ISA", f"blackwell_fp4_isa={ins.blackwell_fp4_isa!r} invalid")
    elif fp4_isa == "tcgen05":
        # Datacenter Blackwell (sm_100 / sm_100a) ONLY; rejected on sm_120/sm_120a and <sm_100!
        if hw.backend != "cuda" or hw.compute_cap >= 120 or hw.compute_cap < 100 or not hw.supports_nvfp4_mma:
            code = "UNSUPPORTED_TCGEN05_ON_SM120" if (hw.backend == "cuda" and hw.compute_cap >= 120) else "UNSUPPORTED_TCGEN05"
            add(
                code,
                f"Blackwell tcgen05 UMMA/TMEM FP4 requires datacenter Blackwell sm_100a (not sm_120a or <sm_100a); unsupported on {hw.arch}",
            )
        if sched_ir.workload_family == "gemm":
            if int(t.BM) < 64 or int(t.BM) % 64 != 0 or int(t.BN) < 64 or int(t.BN) % 64 != 0:
                add("TCGEN05_TILE_MN_MISALIGNED", f"tcgen05 requires BM,BN multiples of 64, got BM={t.BM}, BN={t.BN}")
            if int(t.BK) < 64 or int(t.BK) % 64 != 0:
                add("TCGEN05_TILE_K_MISALIGNED", f"tcgen05 FP4 requires BK multiple of 64, got BK={t.BK}")
    elif fp4_isa == "mma_m16n8k64":
        # Consumer Blackwell (sm_120 / sm_120a) ONLY; rejected on sm_100/sm_100a and <sm_120!
        if hw.backend != "cuda" or hw.compute_cap < 120 or not hw.supports_nvfp4_mma:
            code = "UNSUPPORTED_MMA_M16N8K64_ON_SM100" if (hw.backend == "cuda" and 100 <= hw.compute_cap < 120) else "UNSUPPORTED_MMA_M16N8K64"
            add(
                code,
                f"Warp-level native FP4 mma_m16n8k64 requires consumer Blackwell sm_120a (not sm_100a or <sm_120a); unsupported on {hw.arch}",
            )
        if sched_ir.workload_family == "gemm" and (int(t.BK) < 64 or int(t.BK) % 64 != 0):
            add("FP4_MMA_TILE_K_MISALIGNED", f"FP4 mma_m16n8k64 requires BK multiple of 64, got BK={t.BK}")

    # 10f. Multi-GPU collective schedule validation
    if fo.multigpu_collective_algo not in ("auto", "ring", "tree", "direct_p2p", "host_staged"):
        add("INVALID_MULTIGPU_ALGO", f"multigpu_collective_algo={fo.multigpu_collective_algo!r} invalid")
    if int(fo.multigpu_overlap_chunks) < 1 or int(fo.multigpu_overlap_chunks) > 32:
        add("INVALID_MULTIGPU_OVERLAP_CHUNKS", f"multigpu_overlap_chunks={fo.multigpu_overlap_chunks} outside [1, 32]")

    return LegalityReport(
        legal=(len(viols) == 0),
        violations=tuple(viols),
        estimated_smem_bytes=est_smem,
        requires_optin_smem=requires_optin,
        smem_limit_bytes=smem_limit,
        threads_per_cta=thr,
        warps_per_cta=warps,
        hw_arch=hw.arch,
    )


def _default_capability_priority(sched_ir: ScheduleIR, hw: HardwareSpec) -> float:
    """Lower is better: prefers richest legal ISA features supported by `hw`."""
    score = 100.0
    if sched_ir.instruction.mma_mode == "wgmma" and hw.supports_wgmma:
        score -= 40.0
    elif sched_ir.instruction.mma_mode == "tc_mma" and hw.supports_tc_mma:
        score -= 30.0
    elif sched_ir.instruction.mma_mode == "wmma" and hw.supports_wmma_f16:
        score -= 20.0
    elif sched_ir.instruction.mma_mode == "mfma" and hw.supports_mfma:
        score -= 30.0
    if sched_ir.pipeline.tma_enabled and hw.supports_tma:
        score -= 15.0
    if sched_ir.pipeline.cp_async and hw.supports_cp_async:
        score -= 10.0
    if sched_ir.pipeline.warp_specialised and hw.compute_cap >= 90:
        score -= 8.0
    if sched_ir.pipeline.ldmatrix_mode != "none" and hw.supports_ldmatrix:
        score -= 5.0
    score -= min(4, sched_ir.pipeline.stages) * 2.0
    score -= min(8, sched_ir.vectorisation.vec_width) * 0.5
    return score


def dispatch_schedule_for_hardware(
    candidates: Sequence[ScheduleIR],
    hw: HardwareSpec,
    problem_dims: Optional[Dict[str, int]] = None,
    scorer: Optional[Callable[[ScheduleIR, HardwareSpec], float]] = None,
    allow_optin_smem: bool = True,
) -> Tuple[Optional[ScheduleIR], List[Tuple[ScheduleIR, LegalityReport]]]:
    """Filter `candidates` through `check_schedule_ir_legality` and dispatch the best legal schedule."""
    evaluated: List[Tuple[ScheduleIR, LegalityReport]] = []
    legal_cands: List[ScheduleIR] = []
    for cand in candidates:
        rep = check_schedule_ir_legality(
            cand, hw, problem_dims=problem_dims, allow_optin_smem=allow_optin_smem
        )
        evaluated.append((cand, rep))
        if rep.legal:
            legal_cands.append(cand)

    if not legal_cands:
        return None, evaluated

    score_fn = scorer or _default_capability_priority
    best = min(legal_cands, key=lambda c: float(score_fn(c, hw)))
    return best, evaluated


def select_adaptive_schedule(
    tp: TypedProgram,
    target: str = "cuda",
    dims: Optional[Dict[str, int]] = None,
    calibrate: bool = False,
    device_index: Optional[int] = None,
    require_zero_spill: bool = False,
) -> Dict[str, Any]:
    """Select a hardware-adaptive `ScheduleIR` and canonical schedule vector for `tp`."""
    from bean_ast import BeanCompileError
    from bean_emit import emit_cuda
    from bean_lower import lower_typed_program
    from bean_perf_model import WorkloadDesc, select_best_schedule
    from bean_sched import derive_schedule_schema

    hw = discover_hardware_spec(target, device_index=device_index)
    if calibrate and not hw.synthetic:
        hw = calibrate_hardware_spec(hw, run_live_bench=True)
    schema = derive_schedule_schema(tp, target="cuda" if target.startswith("sm_") else target)
    has_attn = any(m.components == ("OnlineSoftmax",) for m in tp.monoids.values())
    has_contract = bool(tp.contracts)
    fam = "attention" if has_attn else ("gemm" if has_contract else ("reduction" if tp.monoids else "elementwise"))
    eff_dims = dict(dims or {})
    if not eff_dims:
        eff_dims = (
            {"B": 2, "H": 16, "H_kv": 8, "S": 1024, "D": 64} if fam == "attention"
            else {"M": 1024, "N": 1024, "K": 1024} if fam == "gemm"
            else {"M": 1024, "N": 1024} if fam == "reduction"
            else {"N": 1048576}
        )
    dt = next((p.dtype for p in tp.program.inputs if p.dtype in ("bf16", "f16", "f32")), "f32")
    wl = WorkloadDesc(tp.program.name, fam, eff_dims, dtype=dt)
    best_ir, pred, _ = select_best_schedule(wl, hw)
    legacy_dict = to_legacy_schedule_dict(best_ir, tp, schema.target)
    q_vec = schema.canonicalize(schema.pack(legacy_dict)) if schema.dim > 0 else []
    out: Dict[str, Any] = {
        "hardware": hw.to_dict(),
        "family": fam,
        "schedule_ir": best_ir.to_dict(),
        "legacy_sched": schema.unpack(q_vec) if schema.dim > 0 else {},
        "q_vec": q_vec,
        "predicted_latency_us": pred.latency_us,
        "bottleneck": pred.bottleneck,
    }
    if require_zero_spill and schema.target == "cuda":
        from bean_hw import check_cuda_spill_gate
        km_chk = lower_typed_program(tp, "cuda", out["legacy_sched"], q_vec)
        cu_chk = emit_cuda(km_chk, tp.program.name)
        sg = check_cuda_spill_gate(cu_chk, arch=(hw.arch if hw.arch and hw.arch.startswith("sm_") else None), max_spill_bytes=0)
        out["spill_gate"] = {
            "ok": sg.ok, "arch": sg.arch, "registers": sg.registers,
            "spill_store_bytes": sg.spill_store_bytes, "spill_load_bytes": sg.spill_load_bytes,
            "error": sg.error,
        }
        if not sg.ok:
            raise BeanCompileError(f"Zero-spill compile gate failed: {sg.error}")
    return out


# ============================================================================
# 6. Full Physically Legal ScheduleIR Space (Bitter-Lesson — Zero Heuristic Clamps)
# ============================================================================

def enumerate_physically_legal_schedules(
    hw: HardwareSpec,
    workload_family: str = "gemm",
    *,
    problem_dims: Optional[Dict[str, int]] = None,
    allow_optin_smem: bool = True,
    smem_precs: Optional[Sequence[str]] = None,
    max_results: Optional[int] = None,
) -> List[ScheduleIR]:
    """Enumerate the FULL physically legal `ScheduleIR` space for `(hw, workload_family)`
    bounded ONLY by hardware physics (`check_schedule_ir_legality`) — zero heuristic clamps
    on tile sizes, warp decompositions, pipeline depths, swizzles, or sub-warp widths.

    Used by `.gbean v3` Operator Capsules and unrestricted evolutionary search.
    """
    ws = max(1, int(hw.wave_size))
    max_warps_cta = max(1, int(hw.max_threads_per_cta) // ws)
    warp_counts: List[int] = []
    w_cur = 1
    while w_cur <= max_warps_cta:
        warp_counts.append(w_cur)
        w_cur *= 2

    if smem_precs is not None:
        precs = list(smem_precs)
    else:
        precs = ["f32"]
        if hw.supports_bf16:
            precs.append("bf16")
        if hw.supports_wmma_f16 or hw.supports_tc_mma:
            precs.append("f16")
        if hw.supports_fp8_mma:
            precs.append("fp8")

    mma_modes: List[str] = ["fma"]
    if hw.supports_wmma_f16:
        mma_modes.append("wmma")
    if hw.supports_tc_mma:
        mma_modes.append("tc_mma")
    if hw.supports_wgmma:
        mma_modes.append("wgmma")
    if hw.supports_mfma:
        mma_modes.append("mfma")

    stage_grid = [1, 2, 3, 4, 5, 6] if hw.supports_cp_async else [1, 2]
    swizzle_grid = [0, 1, 2, 3, 4]

    results: List[ScheduleIR] = []

    def _try_add(cand: ScheduleIR) -> bool:
        rep = check_schedule_ir_legality(
            cand, hw, problem_dims=problem_dims, allow_optin_smem=allow_optin_smem
        )
        if rep.legal:
            results.append(cand)
            if max_results is not None and len(results) >= max_results:
                return True
        return False

    if workload_family == "gemm":
        bm_grid = [16, 32, 64, 128, 256]
        bn_grid = [16, 32, 64, 128, 256]
        bk_grid = [16, 32, 64, 128]
        split_k_grid = [1, 2, 4]
        for mma in mma_modes:
            for prec in precs:
                mma_shape = (
                    "m64n64k16" if mma == "wgmma"
                    else ("m16n8k32" if (prec == "fp8" and mma == "tc_mma") else "m16n8k16")
                )
                for bm in bm_grid:
                    for bn in bn_grid:
                        for bk in bk_grid:
                            for warps in warp_counts:
                                wm = 1
                                while wm * wm < warps:
                                    wm *= 2
                                wn = max(1, warps // wm)
                                for st in stage_grid:
                                    for sk in split_k_grid:
                                        for swz in swizzle_grid:
                                            cand = ScheduleIR(
                                                target=hw.backend,
                                                workload_family="gemm",
                                                tiling=TilingStrategy(
                                                    BM=bm, BN=bn, BK=bk,
                                                    tile_m=bm, tile_n=bn, tile_k=bk,
                                                    split_k=sk,
                                                ),
                                                warp=WarpStrategy(
                                                    warps_per_cta=warps,
                                                    warp_m=wm,
                                                    warp_n=wn,
                                                    threads_per_cta=warps * ws,
                                                    wave_size=ws,
                                                ),
                                                residency=ResidencyStrategy(
                                                    smem_prec=prec,
                                                    smem_swizzle=swz,
                                                ),
                                                pipeline=PipelineStrategy(
                                                    stages=st,
                                                    cp_async=(st >= 2 and hw.supports_cp_async),
                                                    ldmatrix_mode=("x4" if (mma == "tc_mma" and hw.supports_ldmatrix) else "none"),
                                                    tma_enabled=(mma == "wgmma" and hw.supports_tma),
                                                ),
                                                instruction=InstructionStrategy(
                                                    mma_mode=mma,
                                                    mma_shape=mma_shape,
                                                ),
                                            )
                                            if _try_add(cand):
                                                return results
    elif workload_family == "attention":
        br_grid = [16, 32, 64, 128]
        bc_grid = [16, 32, 64, 128]
        bk_grid = [16, 32, 64, 128]
        q_res_grid = ["smem", "reg"]
        kv_buf_grid = ["separate", "ring", "double"] if hw.supports_cp_async else ["separate"]
        for mma in mma_modes:
            for prec in precs:
                for br in br_grid:
                    for bc in bc_grid:
                        for bk in bk_grid:
                            for warps in warp_counts:
                                for q_res in q_res_grid:
                                    for kv_buf in kv_buf_grid:
                                        st = 3 if kv_buf == "ring" else (2 if kv_buf == "double" else 1)
                                        cand = ScheduleIR(
                                            target=hw.backend,
                                            workload_family="attention",
                                            tiling=TilingStrategy(
                                                BM=br, BN=bc, BK=bk, BD=bk, BR=br, BC=bc,
                                                tile_m=br, tile_n=bc, tile_k=bk,
                                            ),
                                            warp=WarpStrategy(
                                                warps_per_cta=warps,
                                                warp_m=warps,
                                                warp_n=1,
                                                threads_per_cta=warps * ws,
                                                wave_size=ws,
                                            ),
                                            residency=ResidencyStrategy(
                                                q_resident=q_res,
                                                smem_prec=prec,
                                                kv_buf_mode=kv_buf,
                                            ),
                                            pipeline=PipelineStrategy(
                                                stages=st,
                                                cp_async=(st >= 2 and hw.supports_cp_async),
                                            ),
                                            instruction=InstructionStrategy(mma_mode=mma),
                                        )
                                        if _try_add(cand):
                                            return results
    else:
        # Elementwise / reduction / row_block: full physical warp, vector, unroll & sub-warp grid
        vec_grid = [1, 2, 4, 8, 16]
        ept_grid = [1, 2, 4, 8, 16]
        unroll_grid = [1, 2, 4, 8]
        subwarp_grid = [0, 4, 8, 16, ws]
        for prec in precs:
            for warps in warp_counts:
                for vw in vec_grid:
                    for ept in ept_grid:
                        for ur in unroll_grid:
                            for sw_t in subwarp_grid:
                                cand = ScheduleIR(
                                    target=hw.backend,
                                    workload_family=workload_family,
                                    warp=WarpStrategy(
                                        warps_per_cta=warps,
                                        warp_m=1,
                                        warp_n=1,
                                        threads_per_cta=warps * ws,
                                        wave_size=ws,
                                    ),
                                    residency=ResidencyStrategy(smem_prec=prec),
                                    vectorisation=VectorisationStrategy(
                                        vec_width=vw,
                                        elem_per_thread=ept,
                                        unroll_factor=ur,
                                    ),
                                    pipeline=PipelineStrategy(stages=1),
                                    instruction=InstructionStrategy(mma_mode="fma"),
                                    subwarp_threads=sw_t,
                                )
                                if _try_add(cand):
                                    return results
    return results
