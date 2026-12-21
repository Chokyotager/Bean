#!/usr/bin/env python3
"""Reproducible Physical Validation & Cross-Compilation Audit Harness for Future & Legacy GPUs.

Run on any NVIDIA GPU (Pascal sm_61, Volta sm_70, Turing sm_75, Ampere sm_80/sm_86,
Ada sm_89, Hopper sm_90/sm_90a, Blackwell sm_100/sm_120) or AMD ROCm GPU (CDNA2 gfx90a,
CDNA3 gfx942) to perform honest differential accuracy, register/spill, SASS disassembly,
and physical timing validation.

Strictly distinguishes verification levels in all output and JSON reports:
  - `physically_executed`: ran on real detected GPU silicon and compared against reference
  - `cross_compiled_and_disassembled`: compiled to cubin + verified SASS via cuobjdump/nvdisasm
  - `emulated`: validated via bit-accurate software/GPU emulation
  - `formally_verified`: machine-checked in Lean 4 (`Bean/Verified/NextGenHW.lean`)

NEVER fabricates hardware performance or claims physical execution on unavailable architectures.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_fp4 import (
    STATUS_CROSS_COMPILED,
    STATUS_EMULATED,
    STATUS_FORMALLY_VERIFIED,
    STATUS_PHYSICALLY_EXECUTED,
    audit_cdna_hip_kernel,
    compile_cuda_shared_lib,
    cross_compile_and_audit,
    emit_ada_fp8_mma_cuda,
    emit_cdna_mfma_gemm_hip,
    emit_fp4_gemm_cuda,
    emit_hopper_tma_gemm_cuda,
    emit_volta_wmma_gemm_cuda,
    quantize_mxfp4_matrix,
    quantize_nvfp4_matrix,
    ref_block_scaled_matmul_fp4,
)
from bean_hw import (
    detect_all_cuda_devices,
    detect_rocm_hardware,
    detect_toolchain,
)


def _float_to_f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def _f16_bits_to_float(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits))[0])


def _flatten_u8(mat: List[List[int]]) -> bytes:
    out = bytearray()
    for row in mat:
        out.extend(row)
    return bytes(out)


def _run_fp4_on_cuda_device(
    device_id: int,
    arch: str,
    mode: str,
    M: int,
    N: int,
    K: int,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    A_f = [[rng.uniform(-3.0, 3.0) for _ in range(K)] for _ in range(M)]
    B_f = [[rng.uniform(-3.0, 3.0) for _ in range(K)] for _ in range(N)]

    if mode == "mxfp4":
        A_p, A_s = quantize_mxfp4_matrix(A_f)
        B_p, B_s = quantize_mxfp4_matrix(B_f)
        gs = 1.0
    else:
        A_p, A_s, gs_a = quantize_nvfp4_matrix(A_f)
        B_p, B_s, gs_b = quantize_nvfp4_matrix(B_f)
        gs = gs_a * gs_b

    ref_C = ref_block_scaled_matmul_fp4(A_p, A_s, B_p, B_s, mode=mode, global_scale=gs)

    src = emit_fp4_gemm_cuda(mode=mode, kernel_name=f"bean_{mode}_val", include_host_launcher=True)
    with tempfile.TemporaryDirectory(prefix=f"bean_val_{mode}_") as tmp:
        so_path, ptx_metrics = compile_cuda_shared_lib(src, arch=arch, out_dir=Path(tmp), lib_name=f"lib{mode}.so")
        lib = ct.CDLL(str(so_path))
        fn = getattr(lib, f"launch_bean_{mode}_val")
        fn.argtypes = [
            ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_char_p,
            ct.POINTER(ct.c_float),
            ct.c_int, ct.c_int, ct.c_int, ct.c_float,
            ct.c_int, ct.POINTER(ct.c_float),
        ]
        fn.restype = ct.c_int

        hA = _flatten_u8(A_p)
        hSA = _flatten_u8(A_s)
        hB = _flatten_u8(B_p)
        hSB = _flatten_u8(B_s)
        out_buf = (ct.c_float * (M * N))()
        elapsed_ms = ct.c_float(0.0)

        rc = fn(hA, hSA, hB, hSB, out_buf, M, N, K, ct.c_float(gs), device_id, ct.byref(elapsed_ms))
        if rc != 0:
            return {
                "mode": mode,
                "arch": arch,
                "device_id": device_id,
                "passed": False,
                "verification_level": STATUS_PHYSICALLY_EXECUTED,
                "error": f"CUDA error code {rc}",
            }

        max_abs_err = 0.0
        for m in range(M):
            for n in range(N):
                err = abs(float(out_buf[m * N + n]) - float(ref_C[m][n]))
                if err > max_abs_err:
                    max_abs_err = err

        cc = int(arch.replace("sm_", "").rstrip("a"))
        path_kind = "native_blackwell_fp4_mma" if cc >= 100 else "bit_accurate_gpu_emulation"
        tflops = (2.0 * M * N * K) / (max(elapsed_ms.value, 1e-6) * 1e9)
        return {
            "mode": mode,
            "arch": arch,
            "device_id": device_id,
            "shape": [M, N, K],
            "path": path_kind,
            "max_abs_err": max_abs_err,
            "elapsed_ms": float(elapsed_ms.value),
            "achieved_tflops": tflops,
            "regs": ptx_metrics["regs"],
            "spill_bytes": ptx_metrics["spill_bytes"],
            "smem_bytes": ptx_metrics["smem_bytes"],
            "passed": max_abs_err < 1e-4 and ptx_metrics["spill_bytes"] == 0,
            "verification_level": STATUS_PHYSICALLY_EXECUTED,
        }


def _run_wmma_on_cuda_device(
    device_id: int,
    arch: str,
    M: int = 64,
    N: int = 64,
    K: int = 64,
    seed: int = 123,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    A_bits = [_float_to_f16_bits(rng.uniform(-1.0, 1.0)) for _ in range(M * K)]
    B_bits = [_float_to_f16_bits(rng.uniform(-1.0, 1.0)) for _ in range(K * N)]
    A_f64 = [_f16_bits_to_float(b) for b in A_bits]
    B_f64 = [_f16_bits_to_float(b) for b in B_bits]

    # Exact FP64 reference of the quantized FP16 inputs
    ref_C = [0.0] * (M * N)
    for m in range(M):
        for n in range(N):
            acc = 0.0
            for k in range(K):
                acc += A_f64[m * K + k] * B_f64[k * N + n]
            ref_C[m * N + n] = acc

    src = emit_volta_wmma_gemm_cuda(kernel_name="bean_volta_wmma_val", include_host_launcher=True)
    with tempfile.TemporaryDirectory(prefix="bean_val_wmma_") as tmp:
        so_path, ptx_metrics = compile_cuda_shared_lib(src, arch=arch, out_dir=Path(tmp), lib_name="libwmma.so")
        lib = ct.CDLL(str(so_path))
        fn = lib.launch_bean_volta_wmma_val
        fn.argtypes = [
            ct.POINTER(ct.c_uint16), ct.POINTER(ct.c_uint16), ct.POINTER(ct.c_float),
            ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_float),
        ]
        fn.restype = ct.c_int

        hA = (ct.c_uint16 * (M * K))(*A_bits)
        hB = (ct.c_uint16 * (K * N))(*B_bits)
        hC = (ct.c_float * (M * N))()
        elapsed_ms = ct.c_float(0.0)
        rc = fn(hA, hB, hC, M, N, K, device_id, ct.byref(elapsed_ms))
        if rc != 0:
            return {
                "arch": arch,
                "device_id": device_id,
                "passed": False,
                "verification_level": STATUS_PHYSICALLY_EXECUTED,
                "error": f"CUDA error code {rc}",
            }

        max_abs_err = max(abs(float(hC[i]) - ref_C[i]) for i in range(M * N))
        cc = int(arch.replace("sm_", "").rstrip("a"))
        path_kind = "native_wmma_tensor_core" if cc >= 70 else "portable_lt_sm70_fma_fallback"
        return {
            "arch": arch,
            "device_id": device_id,
            "shape": [M, N, K],
            "path": path_kind,
            "max_abs_err": max_abs_err,
            "elapsed_ms": float(elapsed_ms.value),
            "regs": ptx_metrics["regs"],
            "spill_bytes": ptx_metrics["spill_bytes"],
            "passed": max_abs_err < 1e-2 and ptx_metrics["spill_bytes"] == 0,
            "verification_level": STATUS_PHYSICALLY_EXECUTED,
        }


def run_validation_suite(
    M: int = 64,
    N: int = 64,
    K: int = 64,
    run_lean: bool = True,
) -> Dict[str, Any]:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    tc = detect_toolchain(probe_python_pkgs=False)
    cuda_devs = detect_all_cuda_devices()
    rocm_hw = detect_rocm_hardware()

    report: Dict[str, Any] = {
        "host_toolchain": {
            "nvcc_version": tc.nvcc_version,
            "supported_cuda_arches": list(tc.supported_cuda_arches),
            "unavailable_cuda_arches": list(tc.unavailable_cuda_arches),
            "hipcc_available": tc.hipcc_path is not None,
        },
        "physical_cuda_devices": [
            {"pci_index": i, "name": d.device_name, "arch": d.arch, "compute_cap": d.compute_cap}
            for i, d in enumerate(cuda_devs)
        ],
        "physical_rocm": {
            "available": rocm_hw.available,
            "arch": rocm_hw.arch,
            "detail": rocm_hw.detail,
        },
        "physical_executions": [],
        "cross_compile_audits": [],
        "rocm_audits": [],
        "lean_verification": None,
    }

    # 1. Physical execution on every detected CUDA GPU
    for dev_idx, dev in enumerate(cuda_devs):
        if tc.supports_cuda_arch(dev.arch):
            report["physical_executions"].append(_run_fp4_on_cuda_device(dev_idx, dev.arch, "mxfp4", M, N, K))
            report["physical_executions"].append(_run_fp4_on_cuda_device(dev_idx, dev.arch, "nvfp4", M, N, K))
            report["physical_executions"].append(_run_wmma_on_cuda_device(dev_idx, dev.arch, M, N, K))

    # 2. Cross-compilation & SASS disassembly audits across legacy + next-gen CUDA targets
    xc_jobs = [
        ("sm_70_volta_wmma", emit_volta_wmma_gemm_cuda(), "sm_70", [r"HMMA\.884\.F32\.F32"]),
        ("sm_89_ada_hmma", emit_volta_wmma_gemm_cuda(), "sm_89", [r"HMMA\.16816\.F32"]),
        ("sm_89_ada_fp8", emit_ada_fp8_mma_cuda(), "sm_89", [r"QMMA\.16832\.F32\.E4M3\.E4M3"]),
        (
            "sm_90a_hopper_tma",
            emit_hopper_tma_gemm_cuda(),
            "sm_90a",
            [r"UTMALDG\.2D", r"SYNCS\.ARRIVE\.TRANS64", r"SYNCS\.PHASECHK\.TRANS64\.TRYWAIT"],
        ),
        (
            "sm_100_blackwell_nvfp4",
            emit_fp4_gemm_cuda(mode="nvfp4"),
            "sm_100",
            [r"OMMA|UTCOMMA|MMA"],
        ),
        (
            "sm_120_blackwell_mxfp4",
            emit_fp4_gemm_cuda(mode="mxfp4"),
            "sm_120",
            [r"OMMA|UTCOMMA|MMA"],
        ),
    ]
    for label, src, arch, patterns in xc_jobs:
        res = cross_compile_and_audit(src, arch, expected_sass_patterns=patterns)
        res["label"] = label
        report["cross_compile_audits"].append(res)

    # 3. AMD CDNA MFMA audits (static + hipcc if available)
    for arch, prec in [("gfx90a", "bf16"), ("gfx90a", "f16"), ("gfx942", "bf16"), ("gfx942", "fp8")]:
        hip_src = emit_cdna_mfma_gemm_hip(precision=prec)
        report["rocm_audits"].append(audit_cdna_hip_kernel(hip_src, arch=arch, precision=prec))

    # 4. Lean 4 NextGenHW verification
    if run_lean:
        lean_dir = ROOT / "lean"
        pr = subprocess.run(
            ["lake", "env", "lean", "Bean/Verified/NextGenHW.lean"],
            cwd=str(lean_dir),
            capture_output=True,
            text=True,
            timeout=120,
        )
        report["lean_verification"] = {
            "file": "lean/Bean/Verified/NextGenHW.lean",
            "passed": pr.returncode == 0,
            "verification_level": STATUS_FORMALLY_VERIFIED if pr.returncode == 0 else "failed",
            "detail": (pr.stdout + pr.stderr).strip() or "ok",
        }

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Bean future & legacy GPU validation harness")
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--skip-lean", action="store_true")
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    rep = run_validation_suite(M=args.m, N=args.n, K=args.k, run_lean=not args.skip_lean)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print("=== Bean Future & Legacy Hardware Validation Summary ===")
    print(f"Host nvcc: {rep['host_toolchain']['nvcc_version'] or 'unavailable'}")
    print(f"Physical CUDA devices: {rep['physical_cuda_devices']}")
    print(f"Physical ROCm: {rep['physical_rocm']}")
    print("\n--- Physical Executions [physically_executed] ---")
    for r in rep["physical_executions"]:
        print(
            f"  [{r['verification_level']}] dev={r['device_id']} ({r['arch']}) "
            f"{r.get('mode', 'wmma')} path={r.get('path')} err={r.get('max_abs_err', -1):.2e} "
            f"spill={r.get('spill_bytes')}B regs={r.get('regs')} time={r.get('elapsed_ms', 0):.3f}ms "
            f"PASS={r['passed']}"
        )
    print("\n--- Cross-Compilation & SASS Audits ---")
    for r in rep["cross_compile_audits"]:
        print(
            f"  [{r['verification_level']}] {r['label']} ({r['arch']}): status={r['status']} "
            f"compiled={r['compiled']} sass_ok={r['sass_verified']} regs={r['regs']} "
            f"spill={r['spill_bytes']}B"
        )
    print("\n--- AMD CDNA MFMA Audits ---")
    for r in rep["rocm_audits"]:
        print(
            f"  [{r['verification_level']}] {r['arch']}/{r['precision']}: status={r['status']} "
            f"ptx_free={r['ptx_free']} intrinsic={r['intrinsic_found']}"
        )
    if rep["lean_verification"] is not None:
        lv = rep["lean_verification"]
        print(f"\n--- Lean 4 Formal Proofs [{lv['verification_level']}] ---")
        print(f"  {lv['file']}: PASS={lv['passed']}")

    all_phys_ok = all(r["passed"] for r in rep["physical_executions"])
    all_supported_xc_ok = all(
        r["sass_verified"]
        for r in rep["cross_compile_audits"]
        if r["status"] != "toolchain_unavailable"
    )
    all_rocm_ok = all(r["static_verified"] and r["ptx_free"] for r in rep["rocm_audits"])
    lean_ok = True if rep["lean_verification"] is None else rep["lean_verification"]["passed"]
    ok = all_phys_ok and all_supported_xc_ok and all_rocm_ok and lean_ok
    print(f"\nOVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
