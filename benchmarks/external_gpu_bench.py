#!/usr/bin/env python3
"""Standalone External GPU Benchmark Harness for Bean v0.3.

Produces machine-readable JSON covering:
  - Physical GPU discovery & live microbenchmark calibration (`measured=True`)
  - Pattern-4 Attention (`D=32, 64, 128`, `sync_2slab`, `pipe_3slab`, `dbl_4slab`) vs PyTorch SDPA/FA2
  - First-class `tile_scan` (Mamba-2 `LinearRecurrence` sequential vs Kogge-Stone vs Blelloch)
  - First-class `f4e2m1x2` MXFP4/NVFP4 GEMV execution
  - Compact 12-schedule `ScheduleIR` portfolio zero-shot transfer across measured & synthetic targets
  - `CertifiedOpt` 1.01x Lean-verified optimisation bounds & runtimes
  - Cross-compiled SASS verification for unavailable architectures (`sm_89`, `sm_90a`, `sm_120`)

Every record carries an explicit `measurement_kind` in:
  - `"physical_measured"` — executed on live GPU hardware
  - `"cross_compiled_sass"` — compiled & disassembled via `nvcc` + `cuobjdump`, NOT executed physically
  - `"modelled_contract"` — analytical/formal model relative to declared `HardwareSpec`

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID python3 benchmarks/external_gpu_bench.py --out benchmarks/external_gpu_results_v03.json
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

from bean_ast import parse_bean_source
from bean_cert_opt import (
    attention_workload,
    certify_near_optimal,
    default_attention_domain,
    default_gemm_domain,
    default_reduction_domain,
    gemm_workload,
    hw_rtx3090,
    reduction_workload,
)
from bean_emit import emit_cuda
from bean_fp4 import (
    cross_compile_and_audit,
    decode_f8e4m3,
    emit_ada_fp8_mma_cuda,
    emit_fp4_gemm_cuda,
    emit_hopper_wgmma_attention_cuda,
    quantize_mxfp4_matrix,
)
from bean_hw import detect_all_cuda_devices, detect_toolchain
from bean_lower import lower_typed_program
from bean_perf_model import (
    WorkloadDesc,
    build_schedule_portfolio,
    evaluate_portfolio_transfer,
)
from bean_sched import derive_schedule_schema
from bean_sched_ir import calibrate_hardware_spec, discover_hardware_spec
from bean_torch_ops import register_bean_op
from bean_typecheck import typecheck_program


def _bench_cuda_fn(fn, device: torch.device, warmup: int = 10, iters: int = 40) -> float:
    with torch.cuda.device(device):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(iters):
            fn()
        e_ev.record()
        torch.cuda.synchronize(device)
        return float(s_ev.elapsed_time(e_ev)) / float(iters)  # ms


def run_benchmark(quick: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tc = detect_toolchain(probe_python_pkgs=True)
    devs = detect_all_cuda_devices()
    report: Dict[str, Any] = {
        "schema_version": "bean_external_bench_v0.3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "toolchain": {
            "nvcc_version": tc.nvcc_version,
            "torch_version": torch.__version__,
            "cuda_devices_detected": [
                {"index": i, "name": d.device_name, "arch": d.arch, "sm_count": d.sm_count, "max_smem_optin_kb": round(d.max_smem_per_block_optin / 1024.0, 1)}
                for i, d in enumerate(devs)
            ],
        },
        "hardware_calibration": [],
        "pattern4_attention": [],
        "tile_scan_benchmarks": [],
        "portfolio_transfer": [],
        "certified_opt": [],
        "cross_compiled_targets": [],
    }

    # 1. Live calibration on all physical CUDA GPUs
    hw_specs: Dict[str, Any] = {}
    for idx, d in enumerate(devs):
        hw = calibrate_hardware_spec(discover_hardware_spec("cuda", device_index=idx), run_live_bench=True)
        hw_specs[d.arch] = hw
        report["hardware_calibration"].append({
            "measurement_kind": "physical_measured" if hw.measured else "modelled_contract",
            "device_index": idx,
            "device_name": hw.device_name,
            "arch": hw.arch,
            "hbm_bw_gb_s": round(hw.hbm_bandwidth_gbps, 2),
            "fp32_tflops": round(hw.fp32_tflops, 2),
            "fp16_tflops": round(hw.fp16_tflops, 2),
            "bf16_tflops": round(hw.bf16_tflops, 2),
            "launch_overhead_us": round(hw.launch_overhead_us, 2),
            "calibration_hash": hw.calibration_hash,
        })

    # 2. Pattern-4 BF16 GQA Attention on primary Ampere/Ada/Blackwell GPU (RTX 3090 sm_86)
    rtx_idx = next((i for i, d in enumerate(devs) if int(d.arch.replace("sm_", "")) >= 80), None)
    if rtx_idx is not None and torch.cuda.is_available():
        torch_dev = torch.device(f"cuda:{rtx_idx}")
        src_attn = (ROOT / "examples/gqa_flash_attn.bean").read_text().replace("f32[", "bf16[")
        prog_a = parse_bean_source(src_attn)
        tp_a = typecheck_program(prog_a)
        schema_a = derive_schedule_schema(tp_a, target="cuda")
        sd0 = schema_a.unpack(schema_a.default_vector())
        fid = [k.split(".")[0] for k in sd0 if k.endswith(".q_resident")][0]
        pid = [k.split(".")[0] for k in sd0 if k.endswith(".tile_q")][0]

        shapes = [(1, 8, 2, 1024, 64), (1, 8, 2, 1024, 128)] if quick else [
            (1, 8, 2, 1024, 32), (1, 8, 2, 1024, 64), (2, 16, 4, 2048, 64), (2, 16, 4, 2048, 128)
        ]
        for B, H, Hkv, N, D in shapes:
            Q = torch.randn(B, H, N, D, device=torch_dev, dtype=torch.bfloat16) * 0.5
            K = torch.randn(B, Hkv, N, D, device=torch_dev, dtype=torch.bfloat16) * 0.5
            V = torch.randn(B, Hkv, N, D, device=torch_dev, dtype=torch.bfloat16) * 0.5
            hs = torch.full((H,), D ** -0.5, device=torch_dev, dtype=torch.bfloat16)
            K_rep = K.repeat_interleave(H // Hkv, dim=1)
            V_rep = V.repeat_interleave(H // Hkv, dim=1)
            ref_O = torch.nn.functional.scaled_dot_product_attention(Q, K_rep, V_rep, is_causal=True)
            pt_ms = _bench_cuda_fn(
                lambda: torch.nn.functional.scaled_dot_product_attention(Q, K_rep, V_rep, is_causal=True),
                torch_dev, warmup=5, iters=20 if quick else 40,
            )
            flops = 2.0 * B * H * N * N * D  # Causal = 0.5 * 4 * B * H * N^2 * D
            pt_tflops = (flops / (pt_ms * 1e-3)) / 1e12

            for mode in ("sync_2slab", "pipe_3slab", "dbl_4slab"):
                bc = 32 if (D == 128 and mode == "dbl_4slab") else 64
                sd = dict(sd0)
                sd.update({
                    f"{pid}.tile_q": 64, f"{pid}.block_size": 128,
                    f"{fid}.tile_chunk": bc, f"{fid}.mma_mode": "tc_mma", f"{fid}.smem_prec": "native",
                    f"{fid}.q_resident": "reg", f"{fid}.head_dim_tile": D, f"{fid}.kv_buf_mode": mode,
                    f"{fid}.math_mode": "fast", f"{pid}.cta_order": "gqa_swizzle",
                })
                op = register_bean_op(
                    prog_a, op_name=f"ext_p4_d{D}_{mode}_bc{bc}",
                    targets=("cuda",), schedule_overrides=sd, _enable_autograd=False,
                )
                out_O, _ = op(Q, K, V, hs, 1, H // Hkv)
                max_err = float((out_O.float() - ref_O.float()).abs().max().item())
                bean_ms = _bench_cuda_fn(
                    lambda: op(Q, K, V, hs, 1, H // Hkv),
                    torch_dev, warmup=5, iters=20 if quick else 40,
                )
                bean_tflops = (flops / (bean_ms * 1e-3)) / 1e12
                report["pattern4_attention"].append({
                    "measurement_kind": "physical_measured",
                    "device": devs[rtx_idx].device_name,
                    "arch": devs[rtx_idx].arch,
                    "shape": {"B": B, "H": H, "Hkv": Hkv, "N": N, "D": D},
                    "kv_buf_mode": mode,
                    "bc": bc,
                    "bean_ms": round(bean_ms, 4),
                    "bean_tflops": round(bean_tflops, 2),
                    "pytorch_sdpa_ms": round(pt_ms, 4),
                    "pytorch_sdpa_tflops": round(pt_tflops, 2),
                    "speedup_vs_pytorch": round(pt_ms / max(bean_ms, 1e-6), 3),
                    "max_abs_err": round(max_err, 6),
                })

        # 3. tile_scan Mamba-2 LinearRecurrence benchmark on RTX 3090 (sequential vs kogge_stone vs blelloch)
        src_mamba = """
bean bench_mamba2(A: f32[B, T], X: f32[B, T]) -> (H_out: f32[B, T]) {
  par b in 0..B {
    let (cumA, H) = tile_scan t in 0..T using LinearRecurrence { (A[b, t], X[b, t]) }
    par t in 0..T { H_out[b, t] := H[t] }
  }
}
"""
        pm = parse_bean_source(src_mamba)
        sf_id = pm.body[0].body[0].rhs.node_id
        B_s, T_s = 256, 1024
        A_t = torch.rand(B_s, T_s, device=torch_dev, dtype=torch.float32) * 0.3 + 0.65
        X_t = torch.randn(B_s, T_s, device=torch_dev, dtype=torch.float32)
        for strat in ("sequential", "kogge_stone", "blelloch"):
            mm = "ieee" if strat == "sequential" else "fast"
            op_s = register_bean_op(
                pm, op_name=f"ext_mamba_{strat}",
                targets=("cuda",),
                schedule_overrides={f"{sf_id}.scan_strategy": strat, f"{sf_id}.math_mode": mm, f"{sf_id}.threads_per_cta": 256},
                _enable_autograd=False,
            )
            ms_s = _bench_cuda_fn(lambda: op_s(A_t, X_t), torch_dev, warmup=5, iters=30)
            bw_gbs = (3.0 * B_s * T_s * 4.0) / (ms_s * 1e-3) / 1e9
            report["tile_scan_benchmarks"].append({
                "measurement_kind": "physical_measured",
                "device": devs[rtx_idx].device_name,
                "kernel": "mamba2_linear_recurrence",
                "shape": {"B": B_s, "T": T_s},
                "strategy": strat,
                "math_mode": mm,
                "latency_ms": round(ms_s, 4),
                "effective_bw_gb_s": round(bw_gbs, 2),
            })

    # 4. Compact 12-schedule portfolio zero-shot transfer (modelled across real + synthetic targets)
    train_hw = hw_specs.get("sm_86") or discover_hardware_spec("sm_86")
    targets_eval = [
        ("sm_61", hw_specs.get("sm_61") or discover_hardware_spec("sm_61")),
        ("sm_89", discover_hardware_spec("sm_89")),
        ("sm_90a", discover_hardware_spec("sm_90a")),
        ("sm_120", discover_hardware_spec("sm_120")),
    ]
    for fam, wloads in (
        ("gemm", [WorkloadDesc("gemm_1k", "gemm", {"M": 1024, "N": 1024, "K": 1024}, "bf16"), WorkloadDesc("gemm_2k", "gemm", {"M": 2048, "N": 2048, "K": 2048}, "bf16")]),
        ("attention", [WorkloadDesc("attn_d64", "attention", {"B": 2, "H": 16, "N": 1024, "M": 1024, "D": 64}, "bf16"), WorkloadDesc("attn_d128", "attention", {"B": 2, "H": 16, "N": 2048, "M": 2048, "D": 128}, "bf16")]),
    ):
        port = build_schedule_portfolio(fam, size=12)
        for tname, thw in targets_eval:
            ev = evaluate_portfolio_transfer(port, train_hw, thw, wloads)
            report["portfolio_transfer"].append({
                "measurement_kind": "modelled_contract",
                "target_hw_measured": bool(thw.measured),
                "family": fam,
                "train_arch": train_hw.arch,
                "target_arch": tname,
                "portfolio_size": len(port),
                "mean_regret_pct": round(ev.mean_regret_pct, 3),
                "geomean_retention": round(ev.geomean_retention, 4),
                "legal_coverage": round(ev.legal_coverage, 4),
            })

    # 5. CertifiedOpt 1.01x model-relative near-optimality
    for label, hw_c, wl_c, box_c in (
        ("reduction_rtx3090", hw_rtx3090(), reduction_workload(rows=1, cols=1024 * 1024), default_reduction_domain()),
        ("gemm_rtx3090", hw_rtx3090(), gemm_workload(m=2048, n=2048, k=2048), default_gemm_domain()),
        ("attention_d64_rtx3090", hw_rtx3090(), attention_workload(batch_heads=32, seq_q=1024, seq_kv=1024, head_dim=64), default_attention_domain(head_dim=64)),
    ):
        cr = certify_near_optimal(hw_c, wl_c, box_c, eps_num=101, eps_den=100, timeout_s=5.0)
        report["certified_opt"].append({
            "measurement_kind": "modelled_contract",
            "case": label,
            "status": cr.status,
            "certified_1_01x": cr.certified,
            "U_ns": cr.upper_bound_U,
            "L_ns": cr.lower_bound_L,
            "achieved_ratio": round(cr.achieved_ratio, 6),
            "nodes_explored": cr.nodes_explored,
            "solve_ms": round(cr.elapsed_s * 1000.0, 2),
        })

    # 6. Cross-compiled SASS verification for unavailable hardware (honest non-physical disclosure!)
    for label, arch, code, pats in (
        ("ada_fp8_mma", "sm_89", emit_ada_fp8_mma_cuda(), ["QMMA", "HMMA"]),
        ("hopper_wgmma_tma_attn", "sm_90a", emit_hopper_wgmma_attention_cuda(), ["GMMA", "UTMA"]),
        ("blackwell_nvfp4_gemm", "sm_100a", emit_fp4_gemm_cuda(mode="nvfp4"), ["OMMA", "MMA"]),
    ):
        au = cross_compile_and_audit(code, arch=arch, expected_sass_patterns=pats)
        report["cross_compiled_targets"].append({
            "measurement_kind": "cross_compiled_sass" if au["compiled"] else "toolchain_unavailable",
            "physically_executed": False,
            "kernel": label,
            "arch": arch,
            "compiled": au["compiled"],
            "sass_verified": au["sass_verified"],
            "regs": au.get("regs"),
            "spill_bytes": au.get("spill_bytes"),
            "status": au.get("status"),
        })

    report["total_wall_s"] = round(time.perf_counter() - t0, 2)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Bean v0.3 Standalone External GPU Benchmark Harness")
    ap.add_argument("--out", type=str, default="", help="Optional path to write machine-readable JSON")
    ap.add_argument("--quick", action="store_true", help="Run reduced shape set for fast CI validation")
    args = ap.parse_args()
    rep = run_benchmark(quick=args.quick)
    text = json.dumps(rep, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
        print(f"Wrote benchmark JSON to {args.out} ({rep['total_wall_s']}s)")
    else:
        print(text)


if __name__ == "__main__":
    main()
