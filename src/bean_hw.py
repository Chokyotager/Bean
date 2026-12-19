"""Hardware Detection, Wavefront Compatibility & Backend Capability Helpers for Bean.

Supports CUDA (NVIDIA), ROCm/HIP (AMD CDNA wave64 / RDNA wave32), and CPU without
requiring any third-party Python packages. Explicitly distinguishes unavailable hardware
from compilation/numerical failures and never silently falls back across targets.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
from typing import Optional, Tuple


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


def detect_cuda_hardware(root: Optional[Path] = None) -> GpuHardwareInfo:
    """Detect NVIDIA CUDA hardware and built Bean CUDA runtime binaries."""
    r = root or _default_root()
    runner = r / "build" / "bean_run_cuda"
    vmlib = r / "build" / "libbean_alg_vm.so"
    runner_s = str(runner) if runner.exists() else None
    vmlib_s = str(vmlib) if vmlib.exists() else None

    if shutil.which("nvidia-smi") is None:
        return GpuHardwareInfo(
            backend="cuda", available=False, wave_size=32, supported_wave_sizes=(32,),
            runner_path=runner_s, vm_lib_path=vmlib_s,
            detail="nvidia-smi not found on host",
        )
    try:
        pr = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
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
    best_name, best_cc = "", -1
    for row in rows:
        parts = [x.strip() for x in row.split(",")]
        if len(parts) >= 2:
            try:
                maj, mn = parts[1].split(".")
                cc = int(maj) * 10 + int(mn)
                if cc > best_cc:
                    best_cc = cc
                    best_name = parts[0]
            except ValueError:
                pass
    arch = f"sm_{best_cc}" if best_cc > 0 else ""
    max_smem = 98304 if best_cc >= 80 else 49152
    return GpuHardwareInfo(
        backend="cuda",
        available=True,
        device_count=len(rows),
        device_name=best_name,
        arch=arch,
        wave_size=32,
        supported_wave_sizes=(32,),
        max_smem_bytes=max_smem,
        max_threads_per_cta=1024,
        runner_path=runner_s,
        vm_lib_path=vmlib_s,
        detail=f"{len(rows)} NVIDIA GPU(s), best={best_name} ({arch})",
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
        # Fallback probe via amdgpu-arch if available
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
    native_ws, sup_ws = rocm_arch_wave_sizes(arch)
    return GpuHardwareInfo(
        backend="rocm",
        available=True,
        device_count=len(arches),
        device_name=dev_name,
        arch=arch,
        wave_size=native_ws,
        supported_wave_sizes=sup_ws,
        max_smem_bytes=65536,
        max_threads_per_cta=1024,
        runner_path=runner_s,
        vm_lib_path=vmlib_s,
        detail=f"{len(arches)} AMD ROCm GPU(s), {dev_name} ({arch}, wave={native_ws})",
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
