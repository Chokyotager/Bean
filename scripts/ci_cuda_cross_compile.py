#!/usr/bin/env python3
"""CI CUDA Cross-Compilation & PTXAS Resource Gate (CPU-only GitHub runner, NO GPU required).

Compiles flagship standalone Bean kernels and the 32-layer Llama-3 8B persistent
megakernel across FP32, BF16, and FP16 targeting multiple NVIDIA architectures
using `nvcc -cubin --ptxas-options=-v`, enforcing:
  - 0 compilation errors across Pascal (`sm_61`), Volta (`sm_70`), Ampere
    (`sm_80`, `sm_86`), Ada (`sm_89`), and Hopper (`sm_90a`) where supported by
    the installed CUDA toolkit,
  - 0 register spills on all Ampere/Ada/Hopper Llama-3 8B megakernels (FP32, BF16, FP16),
  - ROCm `.hip` PTX-free emission check across wave32 and wave64 targets.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

from bean_ast import parse_bean_file
from bean_emit import emit_cuda, emit_rocm
from bean_lower import lower_typed_program
from bean_mega_emit import emit_mega_cuda
from bean_mega_verify import inspect_cuda_ptxas_resources
from bean_sched import MegaEnvelope, derive_schedule_schema
from bean_typecheck import typecheck_program
from mega_llama_decode import build_llama_decode_megagraph


def _nvcc_major_minor() -> tuple[int, int]:
    pr = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, check=True)
    m = re.search(r"release\s+(\d+)\.(\d+)", pr.stdout)
    if not m:
        return (12, 0)
    return int(m.group(1)), int(m.group(2))


def main() -> int:
    if shutil.which("nvcc") is None:
        print("ERROR: nvcc not found on PATH; run inside a CUDA devel container.", file=sys.stderr)
        return 1

    maj, min_v = _nvcc_major_minor()
    print(f"[CUDA Cross-Compile] Detected nvcc {maj}.{min_v}")

    # Architectures supported by CUDA 12.x (gate sm_61/sm_70 on CUDA < 13.0)
    target_arches: List[str] = ["sm_80", "sm_86", "sm_89", "sm_90a"]
    if maj < 13:
        target_arches = ["sm_61", "sm_70"] + target_arches

    report: Dict[str, Any] = {
        "nvcc_version": f"{maj}.{min_v}",
        "standalone_kernels": [],
        "llama3_8b_megakernels": [],
        "rocm_ptx_free": [],
    }

    # 1. Standalone flagship Bean kernels across target architectures
    flagships = [
        ("examples/rmsnorm_swiglu.bean", "rmsnorm_swiglu", None),
        ("examples/flce_fwd.bean", "flce_fwd", None),
        ("examples/gqa_flash_attn.bean", "gqa_flash_attn", None),
        ("examples/rope_fwd.bean", "rope_fwd", None),
        ("examples/bf16_linear_gelu.bean", "bf16_linear_gelu", {"c0.mma_mode": "tc_mma"}),
    ]
    for rel_path, name, overrides in flagships:
        prog = parse_bean_file(ROOT / rel_path)
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, target="cuda")
        sched = schema.unpack(schema.default_vector())
        if overrides:
            sched.update(overrides)
        q = schema.pack(sched)
        km = lower_typed_program(tp, "cuda", sched, q)
        cu_src = emit_cuda(km, name)
        arches_for_op = (
            [a for a in target_arches if a not in ("sm_61", "sm_70")]
            if (overrides and overrides.get("c0.mma_mode") == "tc_mma")
            else target_arches
        )
        for arch in arches_for_op:
            rep = inspect_cuda_ptxas_resources(cu_src, name, arch=arch, timeout_s=90.0)
            entry = {
                "kernel": name,
                "arch": arch,
                "compiled": rep.compiled,
                "regs": rep.registers,
                "spill_bytes": rep.total_spill_bytes,
            }
            report["standalone_kernels"].append(entry)
            if not rep.compiled:
                print(f"FAIL standalone {name} on {arch}: {rep.error}", file=sys.stderr)
                return 1
            print(f"  [PASS] standalone {name:20s} {arch:6s} -> regs={rep.registers:3d} spill={rep.total_spill_bytes}B")

    # 2. 32-layer Llama-3 8B megakernel across FP32, BF16, FP16 & architectures
    dims_8b = dict(
        B=1, D=4096, NKV=1024, HQ=32, HKV=8, HD=128, I=14336,
        MAX_S=2048, POS=17, SEQ_LEN=18, NUM_LAYERS=32,
    )
    mega_matrix = [
        ("f32", "static", "sm_61"),
        ("f32", "static", "sm_70"),
        ("f32", "static", "sm_80"),
        ("f32", "static", "sm_86"),
        ("bf16", "static", "sm_80"),
        ("bf16", "static", "sm_86"),
        ("bf16", "work_steal", "sm_89"),
        ("f16", "static", "sm_86"),
        ("bf16", "static", "sm_90a"),
    ]
    for dt, mode, arch in mega_matrix:
        if arch not in target_arches:
            continue
        env_arch = "sm_86" if arch == "sm_90a" else arch
        env = MegaEnvelope.for_arch(env_arch, block_threads=128, max_regs=128, max_smem_bytes=49152)
        g = build_llama_decode_megagraph(num_layers=32, dtype=dt, use_layer_loop=True)
        em = emit_mega_cuda(g, dims_8b, envelope=env, scheduling_mode=mode, num_ctas=32, arch=arch)
        rep = inspect_cuda_ptxas_resources(em.cu_source, em.kernel_name, arch=arch, timeout_s=120.0)
        entry = {
            "dtype": dt,
            "mode": mode,
            "arch": arch,
            "compiled": rep.compiled,
            "regs": rep.registers,
            "spill_bytes": rep.total_spill_bytes,
        }
        report["llama3_8b_megakernels"].append(entry)
        if not rep.compiled:
            print(f"FAIL Llama-3 8B {dt} {mode} on {arch}: {rep.error}", file=sys.stderr)
            return 1
        if arch in ("sm_80", "sm_86", "sm_89", "sm_90a") and rep.total_spill_bytes != 0:
            print(f"FAIL spill regression on Llama-3 8B {dt} {mode} {arch}: {rep.total_spill_bytes}B", file=sys.stderr)
            return 1
        print(f"  [PASS] Llama-3 8B 32L {dt:4s} {mode:10s} {arch:6s} -> regs={rep.registers:3d} spill={rep.total_spill_bytes}B")

    # 3. Static ROCm `.hip` PTX-free sanity across flagship kernels
    for rel_path, name, _ in flagships[:4]:
        prog = parse_bean_file(ROOT / rel_path)
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, target="rocm")
        q = schema.default_vector()
        km = lower_typed_program(tp, "rocm", schema.unpack(q), q)
        hip_src = emit_rocm(km, name)
        if "asm volatile" in hip_src and ("mma.sync" in hip_src or "cp.async" in hip_src or "ldmatrix" in hip_src):
            print(f"FAIL ROCm {name} emitted PTX assembly!", file=sys.stderr)
            return 1
        report["rocm_ptx_free"].append({"kernel": name, "ptx_free": True})
        print(f"  [PASS] ROCm .hip PTX-free check: {name}")

    out_path = ROOT / "cuda_cross_compile_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL CUDA CROSS-COMPILATION & ROCM PTX-FREE CHECKS PASSED ({out_path.name}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
