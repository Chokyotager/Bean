"""Hardware Detection, Unified Capability & Resource Model, and Backend Helpers for Bean.

Supports CUDA (NVIDIA Pascal through Blackwell), ROCm/HIP (AMD CDNA1-3 wave64 / RDNA2-4 wave32),
and CPU without requiring any third-party Python packages. Explicitly distinguishes unavailable
hardware/cross-compilation targets from compilation/numerical failures, conservatively selects
verified Lean `HWContract`s without over-claiming, and never silently falls back across targets.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Dict, Optional, Sequence, Tuple


@dataclass(frozen=True)
class GpuHardwareInfo:
    backend: str                             # 'cuda' | 'rocm'
    available: bool
    device_count: int = 0
    device_name: str = ""
    arch: str = ""                           # e.g. 'sm_86' | 'gfx90a' | 'gfx1100'
    wave_size: int = 32                      # 32 for CUDA/RDNA, 64 for AMD CDNA
    supported_wave_sizes: Tuple[int, ...] = ()
    max_smem_bytes: int = 49152
    max_threads_per_cta: int = 1024
    runner_path: Optional[str] = None
    vm_lib_path: Optional[str] = None
    detail: str = ""
    # v0.3 architecture capability discovery fields (backward-compatible defaults)
    compute_cap: int = 0                     # e.g. 86 for sm_86, 61 for sm_61, 80 for A100
    sm_count: int = 0
    max_smem_per_block_optin: int = 49152    # opt-in dynamic SMEM ceiling via cuFuncSetAttribute
    max_smem_per_sm: int = 65536
    max_regs_per_block: int = 65536
    max_regs_per_thread: int = 255
    max_threads_per_sm: int = 1536
    supports_tc_mma: bool = False            # sm_80+ mma.sync.m16n8k16 or CDNA MFMA
    supports_cp_async: bool = False          # sm_80+ cp.async.cg
    supports_ldmatrix: bool = False          # sm_75+ ldmatrix.sync
    supports_bf16: bool = False              # sm_80+ or gfx90a/gfx942/gfx1100+
    supports_f16: bool = True
    supports_int8_mma: bool = False          # sm_80+ mma.sync.m16n8k32.s32.s8.s8.s32 or CDNA
    supports_fp8_mma: bool = False           # sm_89+ mma.sync.m16n8k32.f32.e4m3/e5m2 or gfx942/gfx1200
    # v0.3.1 unified capability & resource model fields (backward-compatible defaults)
    supports_wmma_f16: bool = False          # sm_70+ FP16 WMMA / Tensor Cores
    supports_tma: bool = False               # sm_90+ Tensor Memory Accelerator (cp.async.bulk.tensor)
    supports_nvfp4_mma: bool = False         # sm_100+ / sm_120+ NVFP4 MMA
    supports_mxfp4_mma: bool = False         # sm_100+ / sm_120+ MXFP4 MMA
    supports_mfma: bool = False              # AMD CDNA MFMA (gfx908 / gfx90a / gfx942)
    supports_bf16_mfma: bool = False         # AMD CDNA2/3 BF16 MFMA (gfx90a / gfx942)
    supports_fp8_mfma: bool = False          # AMD CDNA3 FP8 MFMA (gfx942)
    max_blocks_per_sm: int = 16              # Max resident CTAs/workgroups per SM/CU (16 / 24 / 32)
    l2_cache_bytes: int = 0                  # L2 cache capacity in bytes


def _cuda_arch_caps(cc: int, name: str = "") -> dict:
    """Derive exact NVIDIA hardware resource limits & ISA capabilities from compute capability."""
    # Opt-in per-block SMEM, per-SM SMEM, max threads/SM, max blocks/SM, default L2
    if cc >= 120:
        # Consumer Blackwell (sm_120, e.g. RTX 5090): 99 KiB opt-in / 100 KiB per SM, 1536 thr/SM, 24 blk/SM
        optin, sm_smem, thr_sm, blk_sm, l2_default = 101376, 102400, 1536, 24, 96 * 1024 * 1024
    elif cc >= 100:
        # Datacenter Blackwell (sm_100, e.g. B200): 227 KiB opt-in / 228 KiB per SM, 2048 thr/SM, 32 blk/SM
        optin, sm_smem, thr_sm, blk_sm, l2_default = 232448, 233472, 2048, 32, 126 * 1024 * 1024
    elif cc >= 90:
        # Hopper (sm_90 / sm_90a, e.g. H100): 227 KiB opt-in / 228 KiB per SM, 2048 thr/SM, 32 blk/SM
        optin, sm_smem, thr_sm, blk_sm, l2_default = 232448, 233472, 2048, 32, 50 * 1024 * 1024
    elif cc == 89:
        # Ada Lovelace (sm_89, e.g. RTX 4090 / L40S): 99 KiB opt-in / 100 KiB per SM, 1536 thr/SM, 24 blk/SM
        optin, sm_smem, thr_sm, blk_sm, l2_default = 101376, 102400, 1536, 24, 72 * 1024 * 1024
    elif cc == 86 or cc == 87:
        # Ampere GA10x (sm_86, e.g. RTX 3090): 99 KiB opt-in / 100 KiB per SM, 1536 thr/SM, 16 blk/SM
        optin, sm_smem, thr_sm, blk_sm, l2_default = 101376, 102400, 1536, 16, 6 * 1024 * 1024
    elif cc >= 80:
        # Ampere GA100 (sm_80, e.g. A100): 163 KiB opt-in / 164 KiB per SM, 2048 thr/SM, 32 blk/SM
        optin, sm_smem, thr_sm, blk_sm, l2_default = 166912, 167936, 2048, 32, 40 * 1024 * 1024
    elif cc >= 75:
        # Turing (sm_75, e.g. T4 / RTX 2080): 64 KiB SMEM, 1024 thr/SM, 16 blk/SM
        optin, sm_smem, thr_sm, blk_sm, l2_default = 65536, 65536, 1024, 16, 4 * 1024 * 1024
    elif cc >= 70:
        # Volta (sm_70, e.g. V100): 96 KiB SMEM, 2048 thr/SM, 32 blk/SM
        optin, sm_smem, thr_sm, blk_sm, l2_default = 98304, 98304, 2048, 32, 6 * 1024 * 1024
    else:
        # Pascal (sm_61, e.g. GTX 1070 Ti): 48 KiB/block, 96 KiB/SM on GP104 (64 KiB on sm_60), 2048 thr/SM, 32 blk/SM
        optin = 49152
        sm_smem = 98304 if cc == 61 else 65536
        thr_sm, blk_sm, l2_default = 2048, 32, 2 * 1024 * 1024

    # Authoritative SM count & L2 cache overrides by GPU model name
    nm = (name or "").upper()
    sm_cnt = 0
    l2_bytes = l2_default
    if "5090" in nm:
        sm_cnt, l2_bytes = 170, 96 * 1024 * 1024
    elif "B200" in nm:
        sm_cnt, l2_bytes = 148, 126 * 1024 * 1024
    elif "H100" in nm:
        sm_cnt, l2_bytes = 132, 50 * 1024 * 1024
    elif "L40S" in nm:
        sm_cnt, l2_bytes = 142, 96 * 1024 * 1024
    elif "4090" in nm:
        sm_cnt, l2_bytes = 128, 72 * 1024 * 1024
    elif "A100" in nm:
        sm_cnt, l2_bytes = 108, 40 * 1024 * 1024
    elif "3090" in nm:
        sm_cnt, l2_bytes = 82, 6 * 1024 * 1024
    elif "2080" in nm:
        sm_cnt, l2_bytes = 46, 4 * 1024 * 1024
    elif "T4" in nm:
        sm_cnt, l2_bytes = 40, 4 * 1024 * 1024
    elif "V100" in nm:
        sm_cnt, l2_bytes = 80, 6 * 1024 * 1024
    elif "1070 TI" in nm or "1070TI" in nm:
        sm_cnt, l2_bytes = 19, 2 * 1024 * 1024
    elif "1070" in nm:
        sm_cnt, l2_bytes = 15, 2 * 1024 * 1024
    elif cc >= 120:
        sm_cnt = 170
    elif cc >= 100:
        sm_cnt = 148
    elif cc >= 90:
        sm_cnt = 132
    elif cc == 89:
        sm_cnt = 128
    elif cc == 86:
        sm_cnt = 82
    elif cc >= 80:
        sm_cnt = 108 if cc == 80 else 64
    elif cc >= 75:
        sm_cnt = 40
    elif cc >= 70:
        sm_cnt = 80
    elif cc == 61:
        sm_cnt = 19
    elif cc > 0:
        sm_cnt = 16

    return {
        "compute_cap": cc,
        "sm_count": sm_cnt,
        "max_smem_bytes": optin,
        "max_smem_per_block_optin": optin,
        "max_smem_per_sm": sm_smem,
        "max_regs_per_block": 65536,
        "max_regs_per_thread": 255,
        "max_threads_per_sm": thr_sm,
        "supports_tc_mma": cc >= 80,
        "supports_cp_async": cc >= 80,
        "supports_ldmatrix": cc >= 75,
        "supports_bf16": cc >= 80,
        "supports_f16": cc >= 60,
        "supports_int8_mma": cc >= 80,
        "supports_fp8_mma": cc >= 89,
        "supports_wmma_f16": cc >= 70,
        "supports_tma": cc >= 90,
        "supports_nvfp4_mma": cc >= 100,
        "supports_mxfp4_mma": cc >= 100,
        "supports_mfma": False,
        "supports_bf16_mfma": False,
        "supports_fp8_mfma": False,
        "max_blocks_per_sm": blk_sm,
        "l2_cache_bytes": l2_bytes,
    }


def _rocm_arch_caps(arch: str, name: str = "") -> dict:
    """Derive exact AMD ROCm hardware resource limits & ISA capabilities from gfx arch."""
    a = (arch or "").strip().lower()
    native_ws, sup_ws = rocm_arch_wave_sizes(a)
    is_cdna1 = a.startswith("gfx908")
    is_cdna2 = a.startswith("gfx90a")
    is_cdna3 = a.startswith("gfx94")
    is_cdna = is_cdna1 or is_cdna2 or is_cdna3
    is_rdna2 = a.startswith("gfx103")
    is_rdna3 = a.startswith("gfx11")
    is_rdna4 = a.startswith("gfx12")

    if is_cdna3:
        sm_cnt, thr_sm, blk_sm, l2_bytes = 304, 2048, 32, 32 * 1024 * 1024
    elif is_cdna2:
        sm_cnt, thr_sm, blk_sm, l2_bytes = 110, 2048, 32, 8 * 1024 * 1024
    elif is_cdna1:
        sm_cnt, thr_sm, blk_sm, l2_bytes = 120, 2560, 32, 8 * 1024 * 1024
    elif is_rdna4:
        sm_cnt, thr_sm, blk_sm, l2_bytes = 64, 1024, 16, 8 * 1024 * 1024
    elif is_rdna3:
        sm_cnt, thr_sm, blk_sm, l2_bytes = 96, 1024, 16, 6 * 1024 * 1024
    elif is_rdna2:
        sm_cnt, thr_sm, blk_sm, l2_bytes = 80, 1024, 16, 4 * 1024 * 1024
    else:
        sm_cnt, thr_sm, blk_sm, l2_bytes = (64 if is_cdna else 32), (2048 if is_cdna else 1024), (32 if is_cdna else 16), 4 * 1024 * 1024

    return {
        "wave_size": native_ws,
        "supported_wave_sizes": sup_ws,
        "compute_cap": 0,
        "sm_count": sm_cnt,
        "max_smem_bytes": 65536,
        "max_smem_per_block_optin": 65536,
        "max_smem_per_sm": 65536,
        "max_regs_per_block": 65536,
        "max_regs_per_thread": 256,
        "max_threads_per_sm": thr_sm,
        "supports_tc_mma": is_cdna,
        "supports_cp_async": False,
        "supports_ldmatrix": False,
        "supports_bf16": (is_cdna2 or is_cdna3 or is_rdna3 or is_rdna4),
        "supports_f16": True,
        "supports_int8_mma": is_cdna,
        "supports_fp8_mma": (is_cdna3 or is_rdna4),
        "supports_wmma_f16": (is_rdna3 or is_rdna4),
        "supports_tma": False,
        "supports_nvfp4_mma": False,
        "supports_mxfp4_mma": False,
        "supports_mfma": is_cdna,
        "supports_bf16_mfma": (is_cdna2 or is_cdna3),
        "supports_fp8_mfma": is_cdna3,
        "max_blocks_per_sm": blk_sm,
        "l2_cache_bytes": l2_bytes,
    }


def rocm_arch_wave_sizes(arch: str) -> Tuple[int, Tuple[int, ...]]:
    """Return `(native_wave_size, supported_wave_sizes)` for an AMD GCN/CDNA/RDNA arch string."""
    a = (arch or "").strip().lower()
    if a.startswith("gfx9"):
        # Vega / CDNA1 (gfx908) / CDNA2 (gfx90a) / CDNA3 (gfx942): native wave64 only
        return (64, (64,))
    if a.startswith(("gfx10", "gfx11", "gfx12")):
        # RDNA 1/2/3/4: native wave32, supports wave32 and wave64
        return (32, (32, 64))
    if a.startswith("gfx"):
        return (64, (64,))
    return (64, (64, 32))


def _make_cuda_profile(arch: str, cc: int, device_name: str, detail: str, **overrides) -> GpuHardwareInfo:
    caps = _cuda_arch_caps(cc, device_name)
    caps.update(overrides)
    return GpuHardwareInfo(
        backend="cuda",
        available=False,
        device_count=0,
        device_name=device_name,
        arch=arch,
        wave_size=32,
        supported_wave_sizes=(32,),
        max_smem_bytes=caps["max_smem_bytes"],
        max_threads_per_cta=1024,
        detail=detail,
        **{k: v for k, v in caps.items() if k != "max_smem_bytes"},
    )


def _make_rocm_profile(arch: str, device_name: str, detail: str, **overrides) -> GpuHardwareInfo:
    caps = _rocm_arch_caps(arch, device_name)
    caps.update(overrides)
    return GpuHardwareInfo(
        backend="rocm",
        available=False,
        device_count=0,
        device_name=device_name,
        arch=arch,
        max_threads_per_cta=1024,
        detail=detail,
        **caps,
    )


# Authoritative architecture profiles covering NVIDIA Pascal..Blackwell & AMD CDNA1..3 / RDNA2..4
ARCH_PROFILES: Dict[str, GpuHardwareInfo] = {
    # NVIDIA CUDA
    "sm_61": _make_cuda_profile("sm_61", 61, "NVIDIA GeForce GTX 1070 Ti", "Authoritative CUDA Pascal profile (sm_61, GTX 1070 Ti)"),
    "sm_70": _make_cuda_profile("sm_70", 70, "NVIDIA Tesla V100", "Authoritative CUDA Volta profile (sm_70, V100)"),
    "sm_75": _make_cuda_profile("sm_75", 75, "NVIDIA Tesla T4", "Authoritative CUDA Turing profile (sm_75, T4)"),
    "sm_80": _make_cuda_profile("sm_80", 80, "NVIDIA A100", "Authoritative CUDA Ampere profile (sm_80, A100)"),
    "sm_86": _make_cuda_profile("sm_86", 86, "NVIDIA GeForce RTX 3090", "Authoritative CUDA Ampere profile (sm_86, RTX 3090)"),
    "sm_89": _make_cuda_profile("sm_89", 89, "NVIDIA GeForce RTX 4090", "Authoritative CUDA Ada profile (sm_89, RTX 4090)"),
    "sm_90": _make_cuda_profile("sm_90", 90, "NVIDIA H100", "Authoritative CUDA Hopper profile (sm_90, H100)"),
    "sm_90a": _make_cuda_profile("sm_90a", 90, "NVIDIA H100", "Authoritative CUDA Hopper profile (sm_90a, H100)"),
    "sm_100": _make_cuda_profile("sm_100", 100, "NVIDIA B200", "Authoritative CUDA Datacenter Blackwell profile (sm_100, B200)"),
    "sm_120": _make_cuda_profile("sm_120", 120, "NVIDIA GeForce RTX 5090", "Authoritative CUDA Consumer Blackwell profile (sm_120, RTX 5090)"),
    # AMD ROCm
    "gfx908": _make_rocm_profile("gfx908", "AMD Instinct MI100", "Authoritative ROCm CDNA1 profile (gfx908, MI100)"),
    "gfx90a": _make_rocm_profile("gfx90a", "AMD Instinct MI250X", "Authoritative ROCm CDNA2 profile (gfx90a, MI250X)"),
    "gfx942": _make_rocm_profile("gfx942", "AMD Instinct MI300X", "Authoritative ROCm CDNA3 profile (gfx942, MI300X)"),
    "gfx1030": _make_rocm_profile("gfx1030", "AMD Radeon RX 6900 XT", "Authoritative ROCm RDNA2 profile (gfx1030)"),
    "gfx1100": _make_rocm_profile("gfx1100", "AMD Radeon RX 7900 XTX", "Authoritative ROCm RDNA3 profile (gfx1100)"),
    "gfx1200": _make_rocm_profile("gfx1200", "AMD Radeon RX 9070 XT", "Authoritative ROCm RDNA4 profile (gfx1200)"),
}

_NAME_TO_PROFILE_KEY: Dict[str, Tuple[str, Optional[dict]]] = {
    "pascal": ("sm_61", None),
    "gtx1070ti": ("sm_61", None),
    "1070ti": ("sm_61", None),
    "volta": ("sm_70", None),
    "v100": ("sm_70", None),
    "teslav100": ("sm_70", None),
    "turing": ("sm_75", None),
    "t4": ("sm_75", None),
    "teslat4": ("sm_75", None),
    "rtx2080": ("sm_75", {"device_name": "NVIDIA GeForce RTX 2080", "sm_count": 46, "detail": "Authoritative CUDA Turing profile (sm_75, RTX 2080)"}),
    "2080": ("sm_75", {"device_name": "NVIDIA GeForce RTX 2080", "sm_count": 46, "detail": "Authoritative CUDA Turing profile (sm_75, RTX 2080)"}),
    "ampere": ("sm_80", None),
    "a100": ("sm_80", None),
    "rtx3090": ("sm_86", None),
    "3090": ("sm_86", None),
    "ada": ("sm_89", None),
    "rtx4090": ("sm_89", None),
    "4090": ("sm_89", None),
    "l40s": ("sm_89", {"device_name": "NVIDIA L40S", "sm_count": 142, "l2_cache_bytes": 96 * 1024 * 1024, "detail": "Authoritative CUDA Ada profile (sm_89, L40S)"}),
    "hopper": ("sm_90", None),
    "h100": ("sm_90", None),
    "blackwell": ("sm_100", None),
    "b200": ("sm_100", None),
    "sm100a": ("sm_100", {"arch": "sm_100a"}),
    "rtx5090": ("sm_120", None),
    "5090": ("sm_120", None),
    "sm120a": ("sm_120", {"arch": "sm_120a"}),
    "cdna1": ("gfx908", None),
    "mi100": ("gfx908", None),
    "cdna2": ("gfx90a", None),
    "mi250x": ("gfx90a", None),
    "cdna3": ("gfx942", None),
    "mi300x": ("gfx942", None),
    "rdna2": ("gfx1030", None),
    "rx6900xt": ("gfx1030", None),
    "rdna3": ("gfx1100", None),
    "rx7900xtx": ("gfx1100", None),
    "rdna4": ("gfx1200", None),
    "rx9070xt": ("gfx1200", None),
}


def get_hardware_profile(arch_or_name: str, backend: Optional[str] = None) -> GpuHardwareInfo:
    """Resolve an authoritative `GpuHardwareInfo` profile by arch code (e.g. `'sm_86'`, `'sm_90a'`,
    `'sm_120'`, `'gfx90a'`, `'gfx942'`) or GPU name (e.g. `'RTX 3090'`, `'GTX 1070 Ti'`, `'H100'`,
    `'B200'`, `'RTX 5090'`, `'MI300X'`, `'L40S'`).

    Fail-closed if `backend` contradicts the resolved profile's backend.
    """
    raw = (arch_or_name or "").strip()
    if not raw:
        raise ValueError("arch_or_name must be a non-empty architecture or GPU name")
    low = raw.lower()
    norm = re.sub(r"[\s_\-]+", "", low)

    prof: Optional[GpuHardwareInfo] = None
    if low in ARCH_PROFILES:
        prof = ARCH_PROFILES[low]
    elif low.startswith("compute_") and f"sm_{low[8:]}" in ARCH_PROFILES:
        prof = ARCH_PROFILES[f"sm_{low[8:]}"]
    elif norm in _NAME_TO_PROFILE_KEY:
        key, ov = _NAME_TO_PROFILE_KEY[norm]
        base = ARCH_PROFILES[key]
        prof = replace(base, **ov) if ov else base
    else:
        # Substring fallback for full marketing names (e.g. "NVIDIA GeForce RTX 4090")
        for alias, (key, ov) in _NAME_TO_PROFILE_KEY.items():
            if len(alias) >= 3 and alias in norm:
                base = ARCH_PROFILES[key]
                prof = replace(base, **ov) if ov else base
                break

    if prof is None:
        eff_backend = (backend or ("rocm" if low.startswith("gfx") else "cuda")).lower()
        if eff_backend not in ("cuda", "rocm"):
            raise ValueError(f"Unsupported backend {backend!r} for hardware profile {arch_or_name!r}")
        prof = gpu_info_for_arch(raw, target=eff_backend)

    if backend is not None:
        b = backend.strip().lower()
        if b == "hip":
            b = "rocm"
        if b not in ("cuda", "rocm"):
            raise ValueError(f"Unsupported backend {backend!r}")
        if prof.backend != b:
            raise ValueError(
                f"Hardware profile {arch_or_name!r} has backend {prof.backend!r}, which conflicts with requested backend {b!r}"
            )
    return prof


def validate_wave_size_compat(
    target: str,
    wave_size: int,
    supported_wave_sizes: Optional[Tuple[int, ...]] = None,
) -> Optional[str]:
    """Return an error message if `wave_size` is incompatible with `target` / hardware, else None."""
    if target == "cuda":
        if wave_size != 32:
            return f"CUDA requires warp_size=32, got {wave_size}"
        return None
    if target == "rocm":
        if wave_size not in (32, 64):
            return f"ROCm requires wave_size in (32, 64), got {wave_size}"
        if supported_wave_sizes is not None and wave_size not in supported_wave_sizes:
            return f"ROCm wave_size={wave_size} unsupported by target hardware (supported={supported_wave_sizes})"
        return None
    return None


def _default_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _query_live_cuda_attrs_by_pci(pci_bus_id: str) -> Dict[str, int]:
    """Query live CUDA device attributes directly via libcuda.so using PCI bus ID.

    Immune to CUDA_DEVICE_ORDER vs nvidia-smi ordering differences, avoids static
    ARCH_PROFILES sm_count fallbacks (e.g. RTX 4070 Ti SUPER 66 SMs / 4080 SUPER 80 SMs
    vs RTX 4090 128 SMs), and requires no PyTorch dependency.
    """
    if not pci_bus_id:
        return {}
    try:
        import ctypes as ct
        lib = None
        for soname in ("libcuda.so.1", "libcuda.so"):
            try:
                lib = ct.CDLL(soname)
                break
            except OSError:
                continue
        if lib is None:
            return {}
        if lib.cuInit(ct.c_uint(0)) != 0:
            return {}
        dev = ct.c_int(0)
        # nvidia-smi emits e.g. "00000000:01:00.0"; cuDeviceGetByPCIBusId accepts it directly
        rc = lib.cuDeviceGetByPCIBusId(ct.byref(dev), pci_bus_id.encode("ascii"))
        if rc != 0 and len(pci_bus_id) > 12 and pci_bus_id.startswith("0000"):
            rc = lib.cuDeviceGetByPCIBusId(ct.byref(dev), pci_bus_id[4:].encode("ascii"))
        if rc != 0:
            return {}

        def _attr(attr_id: int) -> Optional[int]:
            v = ct.c_int(0)
            return int(v.value) if lib.cuDeviceGetAttribute(ct.byref(v), ct.c_int(attr_id), dev) == 0 else None

        attr_map = {
            "sm_count": 16,                 # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
            "max_threads_per_cta": 1,       # CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK
            "max_smem_bytes": 8,            # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK
            "max_regs_per_block": 12,       # CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK
            "l2_cache_bytes": 38,           # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
            "max_threads_per_sm": 39,       # CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR
            "max_smem_per_sm": 81,          # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
            "max_smem_per_block_optin": 97, # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
            "max_blocks_per_sm": 106,       # CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR
        }
        out_attrs: Dict[str, int] = {}
        for k, aid in attr_map.items():
            val = _attr(aid)
            if val is not None and val > 0:
                out_attrs[k] = val
        return out_attrs
    except Exception:
        return {}


def detect_cuda_hardware(root: Optional[Path] = None) -> GpuHardwareInfo:
    """Detect NVIDIA CUDA hardware and built Bean CUDA runtime binaries."""
    r = root or _default_root()
    runner = r / "build" / "bean_run_cuda"
    vmlib = r / "build" / "libbean_alg_vm.so"
    runner_s = str(runner) if runner.exists() else None
    vmlib_s = str(vmlib) if vmlib.exists() else None

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip().lower() in ("", "-1", "nodevfiles"):
        return GpuHardwareInfo(
            backend="cuda", available=False, wave_size=32, supported_wave_sizes=(32,),
            runner_path=runner_s, vm_lib_path=vmlib_s,
            detail="CUDA disabled via CUDA_VISIBLE_DEVICES",
        )

    if shutil.which("nvidia-smi") is None:
        return GpuHardwareInfo(
            backend="cuda", available=False, wave_size=32, supported_wave_sizes=(32,),
            runner_path=runner_s, vm_lib_path=vmlib_s,
            detail="nvidia-smi not found on host",
        )
    try:
        pr = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,pci.bus_id", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception as exc:
        return GpuHardwareInfo(
            backend="cuda", available=False, wave_size=32, supported_wave_sizes=(32,),
            runner_path=runner_s, vm_lib_path=vmlib_s,
            detail=f"nvidia-smi probe failed: {exc}",
        )
    if pr.returncode != 0:
        return GpuHardwareInfo(
            backend="cuda", available=False, wave_size=32, supported_wave_sizes=(32,),
            runner_path=runner_s, vm_lib_path=vmlib_s,
            detail=pr.stderr.strip() or "nvidia-smi returned non-zero status",
        )
    rows = [ln.strip() for ln in pr.stdout.splitlines() if ln.strip()]
    if not rows:
        return GpuHardwareInfo(
            backend="cuda", available=False, wave_size=32, supported_wave_sizes=(32,),
            runner_path=runner_s, vm_lib_path=vmlib_s,
            detail="No NVIDIA GPUs detected",
        )
    best_name, best_cc, best_pci = "", -1, ""
    for row in rows:
        parts = [x.strip() for x in row.split(",")]
        if len(parts) >= 2:
            try:
                maj, mn = parts[1].split(".")
                cc = int(maj) * 10 + int(mn)
                if cc > best_cc:
                    best_cc = cc
                    best_name = parts[0]
                    best_pci = parts[2] if len(parts) >= 3 else ""
            except ValueError:
                pass
    arch = f"sm_{best_cc}" if best_cc > 0 else ""
    caps = _cuda_arch_caps(best_cc, best_name)
    live = _query_live_cuda_attrs_by_pci(best_pci)
    max_thr = live.pop("max_threads_per_cta", 1024)
    caps.update(live)
    return GpuHardwareInfo(
        backend="cuda",
        available=True,
        device_count=len(rows),
        device_name=best_name,
        arch=arch,
        wave_size=32,
        supported_wave_sizes=(32,),
        max_smem_bytes=caps["max_smem_bytes"],
        max_threads_per_cta=max_thr,
        runner_path=runner_s,
        vm_lib_path=vmlib_s,
        detail=f"{len(rows)} NVIDIA GPU(s), best={best_name} ({arch}, {caps['sm_count']} SMs)",
        **{k: v for k, v in caps.items() if k != "max_smem_bytes"},
    )


def detect_all_cuda_devices(root: Optional[Path] = None) -> list[GpuHardwareInfo]:
    """Return a list of `GpuHardwareInfo` descriptors for every NVIDIA GPU on the host."""
    r = root or _default_root()
    runner = r / "build" / "bean_run_cuda"
    vmlib = r / "build" / "libbean_alg_vm.so"
    runner_s = str(runner) if runner.exists() else None
    vmlib_s = str(vmlib) if vmlib.exists() else None
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip().lower() in ("", "-1", "nodevfiles"):
        return []
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        pr = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,compute_cap,pci.bus_id", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return []
    if pr.returncode != 0:
        return []
    out: list[GpuHardwareInfo] = []
    for row in pr.stdout.splitlines():
        parts = [x.strip() for x in row.split(",")]
        if len(parts) < 3:
            continue
        try:
            maj, mn = parts[2].split(".")
            cc = int(maj) * 10 + int(mn)
        except ValueError:
            continue
        pci = parts[3] if len(parts) >= 4 else ""
        caps = _cuda_arch_caps(cc, parts[1])
        live = _query_live_cuda_attrs_by_pci(pci)
        max_thr = live.pop("max_threads_per_cta", 1024)
        caps.update(live)
        out.append(GpuHardwareInfo(
            backend="cuda",
            available=True,
            device_count=1,
            device_name=parts[1],
            arch=f"sm_{cc}",
            wave_size=32,
            supported_wave_sizes=(32,),
            max_smem_bytes=caps["max_smem_bytes"],
            max_threads_per_cta=max_thr,
            runner_path=runner_s,
            vm_lib_path=vmlib_s,
            detail=f"GPU {parts[0]}: {parts[1]} (sm_{cc}, {caps['sm_count']} SMs)",
            **{k: v for k, v in caps.items() if k != "max_smem_bytes"},
        ))
    return out


def gpu_info_for_arch(arch: str, target: str = "cuda") -> GpuHardwareInfo:
    """Construct a synthetic `GpuHardwareInfo` profile for any target architecture (e.g. 'sm_86', 'sm_80', 'sm_70', 'sm_61', 'gfx90a')."""
    a = (arch or "").strip().lower()
    if a in ARCH_PROFILES:
        prof = ARCH_PROFILES[a]
        if target in ("cuda", "rocm") and prof.backend == target:
            return prof
        if target == "cuda" and a.startswith("gfx"):
            return prof
    if target == "rocm" or a.startswith("gfx"):
        caps = _rocm_arch_caps(a, arch)
        return GpuHardwareInfo(
            backend="rocm",
            available=False,
            device_name=arch,
            arch=a,
            max_threads_per_cta=1024,
            detail=f"Synthetic ROCm profile {a}",
            **caps,
        )
    m = re.search(r"(\d+)", a)
    cc = int(m.group(1)) if m else 80
    arch_norm = a if a.startswith("sm_") else f"sm_{cc}"
    caps = _cuda_arch_caps(cc, arch)
    return GpuHardwareInfo(
        backend="cuda",
        available=False,
        device_name=arch,
        arch=arch_norm,
        wave_size=32,
        supported_wave_sizes=(32,),
        max_smem_bytes=caps["max_smem_bytes"],
        max_threads_per_cta=1024,
        detail=f"Synthetic CUDA profile {arch_norm}",
        **{k: v for k, v in caps.items() if k != "max_smem_bytes"},
    )


# ============================================================================
# Dynamic Toolchain Detection
# ============================================================================

@dataclass(frozen=True)
class ToolchainInfo:
    """Dynamic host compiler, disassembler, sanitizer & Python ML runtime capabilities."""

    nvcc_path: Optional[str] = None
    nvcc_version: str = ""
    nvcc_major: int = 0
    nvcc_minor: int = 0
    supported_cuda_arches: Tuple[str, ...] = ()
    unavailable_cuda_arches: Tuple[str, ...] = ()
    ptxas_path: Optional[str] = None
    cuobjdump_path: Optional[str] = None
    nvdisasm_path: Optional[str] = None
    compute_sanitizer_path: Optional[str] = None
    hipcc_path: Optional[str] = None
    hipcc_version: str = ""
    gxx_path: Optional[str] = None
    gxx_version: str = ""
    torch_available: bool = False
    torch_version: str = ""
    triton_available: bool = False
    triton_version: str = ""

    def supports_cuda_arch(self, arch: str) -> bool:
        """Return True iff the detected `nvcc` toolchain can compile for `arch` (e.g. 'sm_86', 'sm_90a', 'sm_100')."""
        if not self.nvcc_path:
            return False
        a = (arch or "").strip().lower()
        if a.startswith("compute_"):
            a = "sm_" + a[8:]
        if a in self.supported_cuda_arches:
            return True
        # Architecture-accelerated suffixes (e.g. sm_90a / sm_100a / sm_120a) are valid when the base arch is supported
        if a.endswith("a") and a[:-1] in self.supported_cuda_arches:
            return True
        return False

    def classify_cuda_targets(
        self,
        arches: Optional[Sequence[str]] = None,
    ) -> Dict[str, Tuple[str, ...]]:
        """Partition CUDA target architectures into `available` vs `unavailable` for the host toolchain."""
        targets = list(arches) if arches is not None else [
            k for k, v in ARCH_PROFILES.items() if v.backend == "cuda"
        ]
        avail: list[str] = []
        unavail: list[str] = []
        for a in targets:
            if self.supports_cuda_arch(a):
                avail.append(a)
            else:
                unavail.append(a)
        return {"available": tuple(avail), "unavailable": tuple(unavail)}


def _probe_cmd_stdout(cmd: Sequence[str], timeout: int = 5) -> Tuple[int, str]:
    try:
        pr = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)
        return pr.returncode, (pr.stdout or "") + ("\n" + pr.stderr if pr.stderr else "")
    except Exception:
        return -1, ""


def _probe_python_pkg(name: str) -> Tuple[bool, str]:
    try:
        ver = importlib.metadata.version(name)
        return True, str(ver)
    except importlib.metadata.PackageNotFoundError:
        pass
    except Exception:
        pass
    try:
        if importlib.util.find_spec(name) is not None:
            return True, "unknown"
    except Exception:
        pass
    return False, ""


def detect_toolchain(probe_python_pkgs: bool = True) -> ToolchainInfo:
    """Dynamically probe `nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`, `compute-sanitizer`, `hipcc`,
    `g++`, `triton`, and `torch`, distinguishing available vs unavailable CUDA cross-compilation targets."""
    nvcc_p = shutil.which("nvcc")
    ptxas_p = shutil.which("ptxas")
    cuobjdump_p = shutil.which("cuobjdump")
    nvdisasm_p = shutil.which("nvdisasm")
    sanitizer_p = shutil.which("compute-sanitizer")
    hipcc_p = shutil.which("hipcc")
    gxx_p = shutil.which("g++")

    nvcc_ver, nvcc_maj, nvcc_min = "", 0, 0
    sup_arches: list[str] = []
    if nvcc_p is not None:
        rc, out = _probe_cmd_stdout([nvcc_p, "--version"])
        if rc == 0:
            m_full = re.search(r"V(\d+\.\d+\.\d+)", out)
            m_rel = re.search(r"release\s+(\d+)\.(\d+)", out)
            if m_full:
                nvcc_ver = m_full.group(1)
            elif m_rel:
                nvcc_ver = f"{m_rel.group(1)}.{m_rel.group(2)}"
            if m_rel:
                nvcc_maj, nvcc_min = int(m_rel.group(1)), int(m_rel.group(2))
            elif m_full:
                parts = m_full.group(1).split(".")
                nvcc_maj, nvcc_min = int(parts[0]), int(parts[1])
        rc_a, out_a = _probe_cmd_stdout([nvcc_p, "--list-gpu-arch"])
        if rc_a == 0:
            seen_a: set[str] = set()
            for ln in out_a.splitlines():
                tok = ln.strip().lower()
                m_arch = re.match(r"^(?:compute|sm)_(\d+[a-z]?)$", tok)
                if m_arch:
                    sm_tok = f"sm_{m_arch.group(1)}"
                    if sm_tok not in seen_a:
                        seen_a.add(sm_tok)
                        sup_arches.append(sm_tok)

    sup_set = set(sup_arches)
    known_cuda_arches = [k for k, v in ARCH_PROFILES.items() if v.backend == "cuda"]
    unavail_arches = tuple(
        a for a in known_cuda_arches
        if a not in sup_set and not (a.endswith("a") and a[:-1] in sup_set)
    )

    hipcc_ver = ""
    if hipcc_p is not None:
        rc_h, out_h = _probe_cmd_stdout([hipcc_p, "--version"])
        if rc_h == 0:
            m_h = re.search(r"HIP version:\s*([^\s]+)", out_h, re.IGNORECASE)
            hipcc_ver = m_h.group(1) if m_h else (out_h.splitlines()[0].strip() if out_h.strip() else "")

    gxx_ver = ""
    if gxx_p is not None:
        rc_g, out_g = _probe_cmd_stdout([gxx_p, "--version"])
        if rc_g == 0 and out_g.strip():
            m_g = re.search(r"(\d+\.\d+\.\d+)", out_g.splitlines()[0])
            gxx_ver = m_g.group(1) if m_g else out_g.splitlines()[0].strip()

    torch_ok, torch_ver = _probe_python_pkg("torch") if probe_python_pkgs else (False, "")
    triton_ok, triton_ver = _probe_python_pkg("triton") if probe_python_pkgs else (False, "")

    return ToolchainInfo(
        nvcc_path=nvcc_p,
        nvcc_version=nvcc_ver,
        nvcc_major=nvcc_maj,
        nvcc_minor=nvcc_min,
        supported_cuda_arches=tuple(sup_arches),
        unavailable_cuda_arches=unavail_arches,
        ptxas_path=ptxas_p,
        cuobjdump_path=cuobjdump_p,
        nvdisasm_path=nvdisasm_p,
        compute_sanitizer_path=sanitizer_p,
        hipcc_path=hipcc_p,
        hipcc_version=hipcc_ver,
        gxx_path=gxx_p,
        gxx_version=gxx_ver,
        torch_available=torch_ok,
        torch_version=torch_ver,
        triton_available=triton_ok,
        triton_version=triton_ver,
    )


# ============================================================================
# Conservative Hardware Contract Selection & Validation
# ============================================================================

@dataclass(frozen=True)
class _HWContractSpec:
    name: str
    target: str                              # 'cpu' | 'cuda' | 'rocm'
    max_smem_bytes: int
    supported_wave_sizes: Tuple[int, ...]
    max_threads_per_cta: int = 1024


_HW_CONTRACT_SPECS: Dict[str, _HWContractSpec] = {
    "cpu": _HWContractSpec("cpu", "cpu", 0, (1, 4, 8, 16, 32), 1024),
    "cuda": _HWContractSpec("cuda", "cuda", 49152, (32,), 1024),
    "cuda_ampere": _HWContractSpec("cuda_ampere", "cuda", 101376, (32,), 1024),
    "cuda_a100": _HWContractSpec("cuda_a100", "cuda", 166912, (32,), 1024),
    "rocm_cdna": _HWContractSpec("rocm_cdna", "rocm", 65536, (64,), 1024),
    "rocm_rdna": _HWContractSpec("rocm_rdna", "rocm", 65536, (32, 64), 1024),
}

_HW_CONTRACT_ALIASES: Dict[str, str] = {
    "cpu": "cpu",
    "cpudefault": "cpu",
    "hwcontract.cpudefault": "cpu",
    "cuda": "cuda",
    "cudadefault": "cuda",
    "hwcontract.cudadefault": "cuda",
    "cuda_ampere": "cuda_ampere",
    "cudaampere": "cuda_ampere",
    "hwcontract.cudaampere": "cuda_ampere",
    "cuda_a100": "cuda_a100",
    "cudaa100": "cuda_a100",
    "hwcontract.cudaa100": "cuda_a100",
    "rocm": "rocm_cdna",
    "rocm_cdna": "rocm_cdna",
    "rocmcdna": "rocm_cdna",
    "hwcontract.rocmcdna": "rocm_cdna",
    "rocm_rdna": "rocm_rdna",
    "rocmrdna": "rocm_rdna",
    "hwcontract.rocmrdna": "rocm_rdna",
}


def _normalize_target(target: str) -> str:
    t = (target or "").strip().lower()
    if t in ("hip", "rocm", "rocm_cdna", "rocm_rdna"):
        return "rocm"
    if t in ("cpu", "cuda"):
        return t
    raise ValueError(f"Unsupported hardware target {target!r}")


def select_hw_contract(
    target: str,
    hw: Optional[GpuHardwareInfo] = None,
    dynamic_smem_bytes: int = 0,
) -> str:
    """Conservatively select the weakest verified Lean `HWContract` that satisfies `dynamic_smem_bytes`
    without EVER claiming stronger hardware capabilities than `hw` (or baseline `target`) supports.

    Raises `ValueError` (fail-closed) if `dynamic_smem_bytes` exceeds the deployment target's limit
    or if `hw` has a conflicting backend.
    """
    if dynamic_smem_bytes < 0:
        raise ValueError(f"dynamic_smem_bytes must be non-negative, got {dynamic_smem_bytes}")
    t = _normalize_target(target)
    if t == "cpu":
        if dynamic_smem_bytes > 0:
            raise ValueError(f"CPU contract supports 0B dynamic SMEM, requested {dynamic_smem_bytes}B")
        return "cpu"

    if hw is not None and hw.backend != t:
        raise ValueError(
            f"Hardware profile backend {hw.backend!r} conflicts with target {t!r}"
        )

    if t == "cuda":
        # Conservative baseline when hw is unspecified: 48 KiB (valid on every CUDA GPU from sm_61+)
        hw_smem_limit = (
            min(int(hw.max_smem_per_block_optin), int(hw.max_smem_bytes))
            if hw is not None
            else 49152
        )
        if dynamic_smem_bytes > hw_smem_limit:
            arch_label = hw.arch if hw is not None and hw.arch else "unknown/baseline CUDA (48 KiB)"
            raise ValueError(
                f"Cannot select CUDA hw_contract for dynamic_smem_bytes={dynamic_smem_bytes}B: "
                f"exceeds target {arch_label} opt-in SMEM limit ({hw_smem_limit}B)"
            )
        # Always choose the weakest (most portable) contract that covers dynamic_smem_bytes
        for cname in ("cuda", "cuda_ampere", "cuda_a100"):
            spec = _HW_CONTRACT_SPECS[cname]
            if dynamic_smem_bytes <= spec.max_smem_bytes and spec.max_smem_bytes <= hw_smem_limit:
                return cname
        arch_label = hw.arch if hw is not None and hw.arch else "CUDA"
        raise ValueError(
            f"No verified CUDA hw_contract covers dynamic_smem_bytes={dynamic_smem_bytes}B "
            f"within {arch_label} limit ({hw_smem_limit}B); maximum Lean CUDA contract is cuda_a100 (166912B)"
        )

    # ROCm
    hw_lds_limit = (
        min(int(hw.max_smem_per_block_optin), int(hw.max_smem_bytes))
        if hw is not None
        else 65536
    )
    if dynamic_smem_bytes > hw_lds_limit or dynamic_smem_bytes > 65536:
        raise ValueError(
            f"Cannot select ROCm hw_contract for dynamic_smem_bytes={dynamic_smem_bytes}B: "
            f"exceeds LDS limit ({min(hw_lds_limit, 65536)}B)"
        )
    if hw is None:
        # Conservative: wave64 (`rocm_cdna`) runs on BOTH CDNA and RDNA; wave32 (`rocm_rdna`) fails on CDNA!
        return "rocm_cdna"
    sup_ws = hw.supported_wave_sizes or (hw.wave_size,)
    if 32 in sup_ws and hw.wave_size == 32:
        return "rocm_rdna"
    if 64 in sup_ws:
        return "rocm_cdna"
    raise ValueError(f"ROCm hardware profile {hw.arch!r} has unsupported wave sizes {sup_ws}")


def validate_hw_contract_for_target(
    hw_contract: str,
    target: str,
    hw: Optional[GpuHardwareInfo] = None,
) -> Tuple[bool, str]:
    """Validate that `hw_contract` does NOT over-claim capabilities beyond `(target, hw)`.

    Returns `(True, 'ok')` iff safe, otherwise `(False, reason)` (fail-closed).
    """
    try:
        t = _normalize_target(target)
    except ValueError as exc:
        return False, str(exc)

    hc_raw = (hw_contract or "").strip().lower()
    if hc_raw == "auto":
        if hw is not None and t != "cpu" and hw.backend != t:
            return False, f"Hardware profile backend {hw.backend!r} conflicts with target {t!r}"
        return True, "ok"

    canon = _HW_CONTRACT_ALIASES.get(hc_raw)
    if canon is None:
        return False, f"Unknown hw_contract {hw_contract!r}"
    spec = _HW_CONTRACT_SPECS[canon]

    if spec.target != t:
        return False, (
            f"hw_contract {hw_contract!r} targets {spec.target!r}, incompatible with deployment target {t!r}"
        )

    if hw is None:
        return True, "ok"

    if t != "cpu" and hw.backend != t:
        return False, f"Hardware profile backend {hw.backend!r} conflicts with target {t!r}"

    if t == "cuda":
        hw_smem = min(int(hw.max_smem_per_block_optin), int(hw.max_smem_bytes))
        if spec.max_smem_bytes > hw_smem:
            return False, (
                f"hw_contract {canon!r} over-claims max_smem_bytes={spec.max_smem_bytes}B "
                f"> target {hw.arch or hw.device_name!r} opt-in SMEM limit ({hw_smem}B)"
            )
        if spec.max_threads_per_cta > int(hw.max_threads_per_cta):
            return False, (
                f"hw_contract {canon!r} over-claims max_threads_per_cta={spec.max_threads_per_cta} "
                f"> target limit ({hw.max_threads_per_cta})"
            )
        sup_ws = hw.supported_wave_sizes or (hw.wave_size,)
        for ws in spec.supported_wave_sizes:
            if ws not in sup_ws:
                return False, (
                    f"hw_contract {canon!r} permits wave_size={ws} unsupported by {hw.arch!r} (supported={sup_ws})"
                )
        return True, "ok"

    if t == "rocm":
        hw_lds = min(int(hw.max_smem_per_block_optin), int(hw.max_smem_bytes))
        if spec.max_smem_bytes > hw_lds:
            return False, (
                f"hw_contract {canon!r} over-claims max_smem_bytes={spec.max_smem_bytes}B "
                f"> target {hw.arch or hw.device_name!r} LDS limit ({hw_lds}B)"
            )
        sup_ws = hw.supported_wave_sizes or (hw.wave_size,)
        for ws in spec.supported_wave_sizes:
            if ws not in sup_ws:
                return False, (
                    f"hw_contract {canon!r} permits wave_size={ws} unsupported on {hw.arch or hw.device_name!r} "
                    f"(supported={sup_ws})"
                )
        return True, "ok"

    return True, "ok"


# ============================================================================
# Occupancy & Hardware-Aware Grid-Stride CTA Helpers
# ============================================================================

def estimate_occupancy_blocks_per_sm(
    hw: GpuHardwareInfo,
    threads_per_cta: int,
    regs_per_thread: int = 64,
    smem_bytes: int = 0,
) -> int:
    """Estimate maximum resident CTAs/workgroups per SM/CU on `hw` given CTA threads,
    register usage per thread, and shared memory / LDS footprint. Returns 0 if unlaunchable."""
    thr = int(threads_per_cta)
    regs = int(regs_per_thread)
    smem = int(smem_bytes)

    if thr <= 0 or thr > int(hw.max_threads_per_cta):
        return 0
    if smem < 0 or smem > int(hw.max_smem_per_block_optin):
        return 0
    if regs < 0 or regs > int(hw.max_regs_per_thread):
        return 0

    max_blk = max(1, int(hw.max_blocks_per_sm))
    by_threads = int(hw.max_threads_per_sm) // thr
    by_smem = (int(hw.max_smem_per_sm) // smem) if smem > 0 else max_blk
    if regs > 0:
        regs_per_cta = thr * regs
        by_regs = int(hw.max_regs_per_block) // max(regs_per_cta, 1)
    else:
        by_regs = max_blk

    return max(0, min(max_blk, by_threads, by_smem, by_regs))


def hardware_grid_stride_ctas(
    hw: GpuHardwareInfo,
    threads_per_cta: int,
    regs_per_thread: int = 64,
    smem_bytes: int = 0,
    wave_mult: int = 4,
) -> int:
    """Compute a hardware-aware grid-stride CTA count `sm_count * blocks_per_sm * wave_mult`
    for `hw` (preserving explicit cross-compilation target profiles without host probing).

    Returns 0 if the CTA configuration cannot launch on `hw`.
    """
    blocks_per_sm = estimate_occupancy_blocks_per_sm(
        hw, threads_per_cta, regs_per_thread=regs_per_thread, smem_bytes=smem_bytes
    )
    if blocks_per_sm <= 0:
        return 0
    sm_cnt = int(hw.sm_count) if int(hw.sm_count) > 0 else 1
    mult = max(1, int(wave_mult))
    return sm_cnt * blocks_per_sm * mult


@dataclass(frozen=True)
class ResourceEstimate:
    dynamic_smem_bytes: int
    static_smem_bytes: int
    total_smem_bytes: int
    threads_per_cta: int
    warps_per_cta: int
    est_regs_per_thread: int
    est_spill_bytes: int
    ctas_per_sm: int
    est_occupancy: float
    fits_hardware: bool
    violations: Tuple[str, ...] = ()
    est_alu_ops_per_tile: int = 0


def estimate_kernel_resources(km: object, hw: Optional[GpuHardwareInfo] = None) -> ResourceEstimate:
    """Fast static resource & occupancy estimator on executable `KernelModule` (pre-NVRTC filter)."""
    from bean_kir import KBinOp, KDeclArray, KDeclSmem, KFma, KIf, KLetExpr, KLoadGmem, KLoop, KSelect, KStoreSmem, KTcMmaGrid, KTcMmaTile, KUnOp

    target = getattr(km, "target", "cuda")
    launch = getattr(km, "launch")
    info = hw or detect_gpu_hardware(target if target in ("cuda", "rocm") else "cuda")

    dyn_smem = int(launch.dynamic_smem_bytes)
    static_smem = 0
    acc_regs = 0
    frag_regs = 0
    max_tile_regs = 0
    view_regs = 0
    est_alu_ops = 0

    def _elem_bytes(dt: str) -> int:
        if dt in ("i8", "u8", "f8e4m3", "f8e5m2", "i4x2", "f4e2m1x2"):
            return 1
        return 2 if dt in ("bf16", "f16") else 4

    def _count_expr_ops(e: object) -> Tuple[int, int]:
        if isinstance(e, KUnOp):
            c_ops, c_regs = _count_expr_ops(e.arg)
            is_cast = e.op in ("f8e4m3", "f8e5m2", "i8", "bf16", "f16", "f32")
            return c_ops + (2 if is_cast else 1), c_regs + (1 if is_cast else 0)
        if isinstance(e, KBinOp):
            lo, lr = _count_expr_ops(e.lhs)
            ro, rr = _count_expr_ops(e.rhs)
            return lo + ro + 1, max(lr, rr) + 1
        if isinstance(e, KFma):
            ao, ar = _count_expr_ops(e.a)
            bo, br = _count_expr_ops(e.b)
            co, cr = _count_expr_ops(e.c)
            return ao + bo + co + 2, max(ar, br, cr) + 1
        if isinstance(e, KSelect):
            to, tr = _count_expr_ops(e.true_val)
            fo, fr = _count_expr_ops(e.false_val)
            return to + fo, max(tr, fr)
        if isinstance(e, KLetExpr):
            ro, rr = _count_expr_ops(e.result)
            return ro + len(e.stmts), rr + 1
        return 0, 0

    def _walk(stmts: list) -> None:
        nonlocal static_smem, acc_regs, frag_regs, max_tile_regs, view_regs, est_alu_ops
        for st in stmts:
            if isinstance(st, KDeclSmem):
                if not st.dynamic:
                    static_smem += st.elems_per_stage * st.stages * _elem_bytes(st.dtype)
            elif isinstance(st, KDeclArray):
                n = 1
                for d in st.dims:
                    n *= d
                acc_regs += n
            elif isinstance(st, KStoreSmem):
                ops_e, regs_e = _count_expr_ops(st.val)
                # Count implicit narrowing/quantisation conversion in KStoreSmem (e.g. f32 -> i8 / f8e4m3 / f8e5m2 / bf16)
                def _has_wider_load(ex: object, dst_dt: str) -> bool:
                    if isinstance(ex, KLoadGmem):
                        return ex.dtype != dst_dt
                    if isinstance(ex, KSelect):
                        return _has_wider_load(ex.true_val, dst_dt) or _has_wider_load(ex.false_val, dst_dt)
                    if isinstance(ex, KUnOp):
                        return _has_wider_load(ex.arg, dst_dt)
                    if isinstance(ex, KBinOp):
                        return _has_wider_load(ex.lhs, dst_dt) or _has_wider_load(ex.rhs, dst_dt)
                    return False
                if st.dtype in ("i8", "u8", "f8e4m3", "f8e5m2", "bf16", "f16") and _has_wider_load(st.val, st.dtype):
                    ops_e += 2
                    regs_e = max(regs_e, 1)
                if ops_e > 0:
                    elems = max(1, int(st.coop_elems))
                    est_alu_ops += ops_e * elems
                    view_regs = max(view_regs, min(24, regs_e + 2))
            elif isinstance(st, KTcMmaGrid):
                f_r = st.wm_tiles * (4 if st.mma_k >= 16 else 2) + st.wn_tiles * (2 if st.mma_k >= 16 else 1)
                frag_regs = max(frag_regs, f_r)
                max_tile_regs = max(max_tile_regs, st.wm_tiles * st.wn_tiles * 4)
                if getattr(st, "is_sp24", False):
                    frag_regs = max(frag_regs, f_r + st.wm_tiles)
                    est_alu_ops += st.wm_tiles * st.wn_tiles * 8
            elif isinstance(st, KTcMmaTile):
                frag_regs = max(frag_regs, 6)
            elif isinstance(st, KLoop):
                _walk(st.body)
            elif isinstance(st, KIf):
                _walk(st.then_body)
                _walk(st.else_body)

    _walk(getattr(km, "body", []))
    total_smem = dyn_smem + static_smem
    thr = int(launch.threads_per_cta)
    ws = max(1, int(launch.warp_size))
    warps = (thr + ws - 1) // ws
    est_regs = min(512, acc_regs + frag_regs + view_regs + 36)
    cta_reg_cap = (info.max_regs_per_block // thr) if thr > 0 else info.max_regs_per_thread
    eff_reg_lim = min(info.max_regs_per_thread, cta_reg_cap)
    est_spill = max(0, (est_regs - eff_reg_lim) * 4)

    violations: list[str] = []
    if thr <= 0 or thr > info.max_threads_per_cta:
        violations.append(f"threads_per_cta={thr} exceeds max_threads_per_cta={info.max_threads_per_cta}")
    if total_smem > info.max_smem_per_block_optin:
        violations.append(
            f"total_smem_bytes={total_smem} exceeds max_smem_per_block_optin={info.max_smem_per_block_optin}"
        )
    if est_regs > info.max_regs_per_thread:
        violations.append(
            f"est_regs_per_thread={est_regs} exceeds max_regs_per_thread={info.max_regs_per_thread} (likely spill)"
        )
    if target == "rocm":
        ws_err = validate_wave_size_compat("rocm", ws, info.supported_wave_sizes or None)
        if ws_err:
            violations.append(ws_err)
        if thr % ws != 0:
            violations.append(f"threads_per_cta={thr} not divisible by wave_size={ws}")

    max_blk = max(1, int(info.max_blocks_per_sm))
    ctas_smem = (info.max_smem_per_sm // max(total_smem, 1)) if total_smem > 0 else max_blk
    ctas_thr = info.max_threads_per_sm // max(thr, 1)
    ctas_reg = info.max_regs_per_block // max(thr * min(est_regs, info.max_regs_per_thread), 1)
    ctas_per_sm = max(0, min(ctas_smem, ctas_thr, ctas_reg, max_blk)) if not violations else 0
    occ = float(ctas_per_sm * thr) / float(max(info.max_threads_per_sm, 1))
    return ResourceEstimate(
        dynamic_smem_bytes=dyn_smem,
        static_smem_bytes=static_smem,
        total_smem_bytes=total_smem,
        threads_per_cta=thr,
        warps_per_cta=warps,
        est_regs_per_thread=est_regs,
        est_spill_bytes=est_spill,
        ctas_per_sm=ctas_per_sm,
        est_occupancy=min(1.0, occ),
        fits_hardware=(len(violations) == 0),
        violations=tuple(violations),
        est_alu_ops_per_tile=est_alu_ops,
    )


def detect_rocm_hardware(root: Optional[Path] = None) -> GpuHardwareInfo:
    """Detect AMD ROCm/HIP hardware, GCN/CDNA/RDNA architecture, wavefront size, and Bean ROCm binaries."""
    r = root or _default_root()
    runner = r / "build" / "bean_run_rocm"
    vmlib = r / "build" / "libbean_alg_vm_rocm.so"
    runner_s = str(runner) if runner.exists() else None
    vmlib_s = str(vmlib) if vmlib.exists() else None

    kfd_present = Path("/dev/kfd").exists()
    rocminfo = shutil.which("rocminfo")
    rocm_smi = shutil.which("rocm-smi")
    hipcc = shutil.which("hipcc")

    if not kfd_present and rocminfo is None and rocm_smi is None:
        return GpuHardwareInfo(
            backend="rocm", available=False, wave_size=64, supported_wave_sizes=(64, 32),
            max_smem_bytes=65536, max_threads_per_cta=1024,
            runner_path=runner_s, vm_lib_path=vmlib_s,
            detail="No AMD ROCm device or toolchain detected (/dev/kfd, rocminfo, hipcc unavailable)",
        )

    arches: list[str] = []
    dev_names: list[str] = []
    if rocminfo is not None:
        try:
            pr = subprocess.run([rocminfo], capture_output=True, text=True, timeout=5)
            if pr.returncode == 0:
                cur_is_gpu = False
                for ln in pr.stdout.splitlines():
                    s = ln.strip()
                    if s.startswith("Device Type:"):
                        cur_is_gpu = "GPU" in s
                    elif cur_is_gpu and s.startswith("Name:"):
                        nm = s.split(":", 1)[1].strip()
                        if nm.startswith("gfx"):
                            arches.append(nm)
                    elif cur_is_gpu and s.startswith("Marketing Name:"):
                        dev_names.append(s.split(":", 1)[1].strip())
        except Exception:
            pass

    if not arches and hipcc is not None and kfd_present:
        amdgpu_arch = shutil.which("amdgpu-arch")
        if amdgpu_arch is not None:
            try:
                pr = subprocess.run([amdgpu_arch], capture_output=True, text=True, timeout=5)
                if pr.returncode == 0:
                    arches = [ln.strip() for ln in pr.stdout.splitlines() if ln.strip().startswith("gfx")]
            except Exception:
                pass

    if not arches:
        return GpuHardwareInfo(
            backend="rocm", available=False, wave_size=64, supported_wave_sizes=(64, 32),
            max_smem_bytes=65536, max_threads_per_cta=1024,
            runner_path=runner_s, vm_lib_path=vmlib_s,
            detail="No active AMD ROCm GPU agents detected",
        )

    arch = arches[0]
    dev_name = dev_names[0] if dev_names else arch
    caps = _rocm_arch_caps(arch, dev_name)
    return GpuHardwareInfo(
        backend="rocm",
        available=True,
        device_count=len(arches),
        device_name=dev_name,
        arch=arch,
        max_threads_per_cta=1024,
        runner_path=runner_s,
        vm_lib_path=vmlib_s,
        detail=f"{len(arches)} AMD ROCm GPU(s), {dev_name} ({arch}, wave={caps['wave_size']})",
        **caps,
    )


def detect_gpu_hardware(target: str = "auto", root: Optional[Path] = None) -> GpuHardwareInfo:
    if target == "cuda":
        return detect_cuda_hardware(root)
    if target == "rocm":
        return detect_rocm_hardware(root)
    if target == "auto":
        cu = detect_cuda_hardware(root)
        if cu.available:
            return cu
        ro = detect_rocm_hardware(root)
        if ro.available:
            return ro
        return GpuHardwareInfo(
            backend="auto", available=False,
            detail=f"No CUDA or ROCm GPU detected (cuda: {cu.detail}; rocm: {ro.detail})",
        )
    raise ValueError(f"Unsupported GPU hardware target {target!r}")


@dataclass(frozen=True)
class SpillGateResult:
    ok: bool
    arch: str
    registers: int = 0
    stack_frame_bytes: int = 0
    spill_store_bytes: int = 0
    spill_load_bytes: int = 0
    max_spill_bytes: int = 0
    error: str = ""


def check_cuda_spill_gate(
    cuda_source: str,
    arch: Optional[str] = None,
    max_spill_bytes: int = 0,
    timeout_s: float = 60.0,
) -> SpillGateResult:
    """Compile `cuda_source` with `nvcc --ptxas-options=-v` and enforce a hard register-spill gate.

    Default `max_spill_bytes=0` enforces `spill_store_bytes == 0 and spill_load_bytes == 0`.
    Fails closed if `nvcc` is unavailable or compilation fails.
    """
    import tempfile as _tf
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        return SpillGateResult(ok=False, arch=arch or "", max_spill_bytes=max_spill_bytes, error="nvcc not found on PATH")
    eff_arch = arch
    if not eff_arch:
        cu = detect_cuda_hardware()
        eff_arch = cu.arch if (cu.available and cu.arch) else "sm_80"
    with _tf.TemporaryDirectory(prefix="bean_spill_gate_") as td:
        cu_path = Path(td) / "kernel.cu"
        cubin_path = Path(td) / "kernel.cubin"
        cu_path.write_text(cuda_source)
        pr = subprocess.run(
            [nvcc, "-O3", f"-arch={eff_arch}", "--ptxas-options=-v", "-cubin", str(cu_path), "-o", str(cubin_path)],
            capture_output=True, text=True, timeout=timeout_s,
        )
        if pr.returncode != 0:
            return SpillGateResult(
                ok=False, arch=eff_arch, max_spill_bytes=max_spill_bytes,
                error=f"nvcc compile failed for {eff_arch}: {(pr.stderr or pr.stdout).strip()[:400]}",
            )
        regs = 0
        stack_b = 0
        spill_st = 0
        spill_ld = 0
        for ln in (pr.stderr + "\n" + pr.stdout).splitlines():
            m_reg = re.search(r"Used\s+(\d+)\s+registers", ln)
            if m_reg:
                regs = max(regs, int(m_reg.group(1)))
            m_sp = re.search(
                r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads",
                ln,
            )
            if m_sp:
                stack_b = max(stack_b, int(m_sp.group(1)))
                spill_st = max(spill_st, int(m_sp.group(2)))
                spill_ld = max(spill_ld, int(m_sp.group(3)))
        ok = (spill_st <= max_spill_bytes) and (spill_ld <= max_spill_bytes) and (stack_b <= max_spill_bytes)
        err = "" if ok else (
            f"Register spill gate violated on {eff_arch}: "
            f"spill_stores={spill_st}B, spill_loads={spill_ld}B, stack={stack_b}B, regs={regs} "
            f"(limit={max_spill_bytes}B)"
        )
        return SpillGateResult(
            ok=ok, arch=eff_arch, registers=regs,
            stack_frame_bytes=stack_b, spill_store_bytes=spill_st,
            spill_load_bytes=spill_ld, max_spill_bytes=max_spill_bytes, error=err,
        )
