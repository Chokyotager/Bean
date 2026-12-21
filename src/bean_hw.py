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
    supports_bf16: bool = False              # sm_80+ or gfx90a/gfx942
    supports_f16: bool = True
    supports_int8_mma: bool = False          # sm_80+ mma.sync.m16n8k32.s32.s8.s8.s32
    supports_fp8_mma: bool = False           # sm_89+ mma.sync.m16n8k32.f32.e4m3/e5m2


def _cuda_arch_caps(cc: int, name: str = "") -> dict:
    """Derive exact NVIDIA hardware resource limits & ISA capabilities from compute capability."""
    # Opt-in per-block SMEM, per-SM SMEM, max threads/SM, default SM estimate
    if cc >= 90:
        optin, sm_smem, thr_sm = 232448, 233472, 2048
    elif cc == 89:
        optin, sm_smem, thr_sm = 101376, 102400, 1536
    elif cc == 86 or cc == 87:
        optin, sm_smem, thr_sm = 101376, 102400, 1536
    elif cc >= 80:
        optin, sm_smem, thr_sm = 166912, 167936, 2048
    elif cc >= 75:
        optin, sm_smem, thr_sm = 65536, 65536, 1024
    elif cc >= 70:
        optin, sm_smem, thr_sm = 98304, 98304, 2048
    else:
        optin, sm_smem, thr_sm = 49152, 65536, 2048
    # Heuristic SM count if not probed via driver
    nm = (name or "").upper()
    sm_cnt = 0
    if "3090" in nm:
        sm_cnt = 82
    elif "4090" in nm:
        sm_cnt = 128
    elif "A100" in nm:
        sm_cnt = 108
    elif "H100" in nm:
        sm_cnt = 132
    elif "V100" in nm:
        sm_cnt = 80
    elif "1070 TI" in nm:
        sm_cnt = 19
    elif "1070" in nm:
        sm_cnt = 15
    elif cc >= 80:
        sm_cnt = 64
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
    caps = _cuda_arch_caps(best_cc, best_name)
    return GpuHardwareInfo(
        backend="cuda",
        available=True,
        device_count=len(rows),
        device_name=best_name,
        arch=arch,
        wave_size=32,
        supported_wave_sizes=(32,),
        max_smem_bytes=caps["max_smem_bytes"],
        max_threads_per_cta=1024,
        runner_path=runner_s,
        vm_lib_path=vmlib_s,
        detail=f"{len(rows)} NVIDIA GPU(s), best={best_name} ({arch})",
        compute_cap=caps["compute_cap"],
        sm_count=caps["sm_count"],
        max_smem_per_block_optin=caps["max_smem_per_block_optin"],
        max_smem_per_sm=caps["max_smem_per_sm"],
        max_regs_per_block=caps["max_regs_per_block"],
        max_regs_per_thread=caps["max_regs_per_thread"],
        max_threads_per_sm=caps["max_threads_per_sm"],
        supports_tc_mma=caps["supports_tc_mma"],
        supports_cp_async=caps["supports_cp_async"],
        supports_ldmatrix=caps["supports_ldmatrix"],
        supports_bf16=caps["supports_bf16"],
        supports_f16=caps["supports_f16"],
        supports_int8_mma=caps["supports_int8_mma"],
        supports_fp8_mma=caps["supports_fp8_mma"],
    )


def detect_all_cuda_devices(root: Optional[Path] = None) -> list[GpuHardwareInfo]:
    """Return a list of `GpuHardwareInfo` descriptors for every NVIDIA GPU on the host."""
    r = root or _default_root()
    runner = r / "build" / "bean_run_cuda"
    vmlib = r / "build" / "libbean_alg_vm.so"
    runner_s = str(runner) if runner.exists() else None
    vmlib_s = str(vmlib) if vmlib.exists() else None
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        pr = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,compute_cap", "--format=csv,noheader"],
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
        caps = _cuda_arch_caps(cc, parts[1])
        out.append(GpuHardwareInfo(
            backend="cuda",
            available=True,
            device_count=1,
            device_name=parts[1],
            arch=f"sm_{cc}",
            wave_size=32,
            supported_wave_sizes=(32,),
            max_smem_bytes=caps["max_smem_bytes"],
            max_threads_per_cta=1024,
            runner_path=runner_s,
            vm_lib_path=vmlib_s,
            detail=f"GPU {parts[0]}: {parts[1]} (sm_{cc})",
            compute_cap=caps["compute_cap"],
            sm_count=caps["sm_count"],
            max_smem_per_block_optin=caps["max_smem_per_block_optin"],
            max_smem_per_sm=caps["max_smem_per_sm"],
            max_regs_per_block=caps["max_regs_per_block"],
            max_regs_per_thread=caps["max_regs_per_thread"],
            max_threads_per_sm=caps["max_threads_per_sm"],
            supports_tc_mma=caps["supports_tc_mma"],
            supports_cp_async=caps["supports_cp_async"],
            supports_ldmatrix=caps["supports_ldmatrix"],
            supports_bf16=caps["supports_bf16"],
            supports_f16=caps["supports_f16"],
            supports_int8_mma=caps["supports_int8_mma"],
            supports_fp8_mma=caps["supports_fp8_mma"],
        ))
    return out


def gpu_info_for_arch(arch: str, target: str = "cuda") -> GpuHardwareInfo:
    """Construct a synthetic `GpuHardwareInfo` profile for any target architecture (e.g. 'sm_86', 'sm_80', 'sm_70', 'sm_61', 'gfx90a')."""
    a = (arch or "").strip().lower()
    if target == "rocm" or a.startswith("gfx"):
        native_ws, sup_ws = rocm_arch_wave_sizes(a)
        is_cdna = a.startswith(("gfx908", "gfx90a", "gfx94"))
        return GpuHardwareInfo(
            backend="rocm",
            available=False,
            device_name=arch,
            arch=a,
            wave_size=native_ws,
            supported_wave_sizes=sup_ws,
            max_smem_bytes=65536,
            max_threads_per_cta=1024,
            max_smem_per_block_optin=65536,
            max_smem_per_sm=65536,
            max_regs_per_block=65536,
            max_regs_per_thread=256,
            max_threads_per_sm=2048 if is_cdna else 1024,
            supports_tc_mma=is_cdna,
            supports_cp_async=False,
            supports_ldmatrix=False,
            supports_bf16=a.startswith(("gfx90a", "gfx94", "gfx11", "gfx12")),
            supports_f16=True,
            detail=f"Synthetic ROCm profile {a}",
        )
    m = re.search(r"(\d+)", a)
    cc = int(m.group(1)) if m else 80
    caps = _cuda_arch_caps(cc, arch)
    return GpuHardwareInfo(
        backend="cuda",
        available=False,
        device_name=arch,
        arch=f"sm_{cc}",
        wave_size=32,
        supported_wave_sizes=(32,),
        max_smem_bytes=caps["max_smem_bytes"],
        max_threads_per_cta=1024,
        detail=f"Synthetic CUDA profile sm_{cc}",
        **{k: v for k, v in caps.items() if k != "max_smem_bytes"},
    )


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


def estimate_kernel_resources(km: object, hw: Optional[GpuHardwareInfo] = None) -> ResourceEstimate:
    """Fast static resource & occupancy estimator on executable `KernelModule` (pre-NVRTC filter)."""
    from bean_kir import KDeclArray, KDeclSmem, KIf, KLoop, KTcMmaGrid, KTcMmaTile

    target = getattr(km, "target", "cuda")
    launch = getattr(km, "launch")
    info = hw or detect_gpu_hardware(target if target in ("cuda", "rocm") else "cuda")

    dyn_smem = int(launch.dynamic_smem_bytes)
    static_smem = 0
    acc_regs = 0
    frag_regs = 0
    max_tile_regs = 0

    def _elem_bytes(dt: str) -> int:
        return 2 if dt in ("bf16", "f16") else 4

    def _walk(stmts: list) -> None:
        nonlocal static_smem, acc_regs, frag_regs, max_tile_regs
        for st in stmts:
            if isinstance(st, KDeclSmem):
                if not st.dynamic:
                    static_smem += st.elems_per_stage * st.stages * _elem_bytes(st.dtype)
            elif isinstance(st, KDeclArray):
                n = 1
                for d in st.dims:
                    n *= d
                acc_regs += n
            elif isinstance(st, KTcMmaGrid):
                f_r = st.wm_tiles * (4 if st.mma_k == 16 else 2) + st.wn_tiles * (2 if st.mma_k == 16 else 1)
                frag_regs = max(frag_regs, f_r)
                max_tile_regs = max(max_tile_regs, st.wm_tiles * st.wn_tiles * 4)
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
    est_regs = min(512, acc_regs + frag_regs + 36)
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

    ctas_smem = (info.max_smem_per_sm // max(total_smem, 1)) if total_smem > 0 else 16
    ctas_thr = info.max_threads_per_sm // max(thr, 1)
    ctas_reg = info.max_regs_per_block // max(thr * min(est_regs, info.max_regs_per_thread), 1)
    ctas_per_sm = max(0, min(ctas_smem, ctas_thr, ctas_reg, 16)) if not violations else 0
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
