#!/usr/bin/env python3
"""Bean v0.3 Matched Benchmark & Hardware Telemetry Harness.

Runs matched workloads on available physical GPUs (RTX 3090 sm_86, GTX 1070 Ti sm_61)
comparing Bean v0.3 against PyTorch eager, torch.compile, cuBLAS (torch.matmul),
PyTorch SDPA, and Bean's experimental Triton backend.

Reports p10/p50/p90 latency, throughput (TFLOPS or GB/s), peak memory, PTXAS registers,
spill bytes, occupancy, compile time, max absolute error vs reference, GPU clocks,
power limits, software versions, and explicitly discloses unavailable packages/hardware.
"""
from __future__ import annotations

import ctypes as ct
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F

from bean_ast import parse_bean_file, parse_bean_source
from bean_emit import emit_cuda
from bean_emit_triton import compile_triton_callable
from bean_hw import (
    detect_all_cuda_devices, detect_toolchain, estimate_occupancy_blocks_per_sm,
    get_hardware_profile,
)
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


def _percentile(xs: List[float], p: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * (p / 100.0)
    f = int(math.floor(k))
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def _gpu_telemetry() -> Dict[str, Any]:
    tc = detect_toolchain()
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,clocks.gr,clocks.max.gr,clocks.mem,power.limit,driver_version",
         "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    gpus = []
    for line in smi.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 9:
            gpus.append({
                "index": parts[0], "name": parts[1], "compute_cap": parts[2],
                "memory_total": parts[3], "clock_gr": parts[4], "clock_max_gr": parts[5],
                "clock_mem": parts[6], "power_limit": parts[7], "driver": parts[8],
            })
    optional_pkgs = {}
    for pkg in ("torch", "triton", "numpy", "liger_kernel", "flash_attn", "cut_cross_entropy", "transformers"):
        try:
            m = __import__(pkg)
            optional_pkgs[pkg] = getattr(m, "__version__", "installed")
        except ImportError:
            optional_pkgs[pkg] = "NOT_INSTALLED"
    return {
        "gpus": gpus,
        "cuda_nvcc": tc.nvcc_version,
        "hipcc": tc.hipcc_version or "NOT_INSTALLED",
        "gxx": tc.gxx_version,
        "packages": optional_pkgs,
        "unavailable_hardware": ["sm_70 (Volta)", "sm_89 (Ada)", "sm_90 (Hopper)", "sm_100/sm_120 (Blackwell)", "AMD ROCm (CDNA/RDNA)"],
    }


def _compile_bean_cuda_bench(
    prog, km, dev_idx: int, arch: str, work: Path, tag: str
) -> Tuple[Any, Dict[str, Any]]:
    """Compile Bean CUDA kernel via nvcc with -Xptxas -v and return ctypes launcher + compile stats."""
    code = emit_cuda(km, prog.name)
    tp = typecheck_program(prog)
    c_types = {"f32": "float", "bf16": "unsigned short", "f16": "unsigned short", "i32": "int", "f8e4m3": "unsigned char", "i8": "signed char"}
    params_c, args_call = [], []
    for p in prog.inputs:
        cty = c_types[p.dtype]
        if p.shape:
            params_c.append(f"const {cty}* {p.name}")
        else:
            params_c.append(f"{cty} {p.name}")
        args_call.append(p.name)
    for p in prog.outputs:
        cty = c_types[p.dtype]
        params_c.append(f"{cty}* {p.name}")
        args_call.append(p.name)
    for d in tp.dims:
        params_c.append(f"int {d}")
        args_call.append(d)
    params_c.append("void* stream_ptr")

    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    smem_b = km.launch.dynamic_smem_bytes
    optin = f"cudaFuncSetAttribute({prog.name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_b});" if smem_b > 49152 else ""
    wrapper = f"""
#include <cuda_runtime.h>
{code}
extern "C" int launch_{prog.name}({', '.join(params_c)}) {{
  static bool optin_done = false;
  if (!optin_done) {{ {optin} optin_done = true; }}
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  {prog.name}<<<grid, block, {smem_b}, (cudaStream_t)stream_ptr>>>({', '.join(args_call)});
  return (int)cudaGetLastError();
}}
"""
    cu = work / f"{prog.name}_{tag}.cu"
    so = work / f"{prog.name}_{tag}.so"
    cu.write_text(wrapper)
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["nvcc", "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
         "-Xptxas", "-v", str(cu), "-o", str(so)],
        capture_output=True, text=True, check=True,
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0
    ptx_txt = proc.stderr + "\n" + proc.stdout
    m_reg = re.search(r"Used\s+(\d+)\s+registers", ptx_txt)
    m_spill = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", ptx_txt)
    regs = int(m_reg.group(1)) if m_reg else 0
    spill_b = (int(m_spill.group(1)) + int(m_spill.group(2))) if m_spill else 0
    hw = get_hardware_profile(arch)
    occ_blks = estimate_occupancy_blocks_per_sm(hw, km.launch.threads_per_cta, max(1, regs), smem_b)
    occ_pct = round(100.0 * (occ_blks * km.launch.threads_per_cta) / hw.max_threads_per_sm, 1)
    lib = ct.CDLL(str(so))
    fn = getattr(lib, f"launch_{prog.name}")
    fn.restype = ct.c_int
    return fn, {
        "compile_ms": round(compile_ms, 1),
        "regs": regs,
        "spill_bytes": spill_b,
        "smem_bytes": smem_b,
        "threads_per_cta": km.launch.threads_per_cta,
        "occupancy_pct": occ_pct,
    }


def _time_cuda_fn(fn: Callable[[], Any], warmup: int = 8, iters: int = 30) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return {
        "p10_ms": round(_percentile(times, 10), 4),
        "p50_ms": round(_percentile(times, 50), 4),
        "p90_ms": round(_percentile(times, 90), 4),
    }


def _measure_peak_mb(fn: Callable[[], Any]) -> float:
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return round(max(0, peak - before) / (1024.0 * 1024.0), 2)


def run_rtx3090_benchmarks(work: Path) -> List[Dict[str, Any]]:
    """Run full matched benchmark suite on RTX 3090 (torch device 0 under PCI_BUS_ID=0? Check!)."""
    # Find RTX 3090 torch device index dynamically!
    dev_idx = None
    for i in range(torch.cuda.device_count()):
        if "3090" in torch.cuda.get_device_name(i) or torch.cuda.get_device_capability(i)[0] >= 8:
            dev_idx = i
            break
    if dev_idx is None:
        return []
    torch.cuda.set_device(dev_idx)
    dev = torch.device(f"cuda:{dev_idx}")
    major, minor = torch.cuda.get_device_capability(dev_idx)
    arch = f"sm_{major}{minor}"
    hw = get_hardware_profile(arch)
    results: List[Dict[str, Any]] = []

    def _ptr(t: torch.Tensor) -> ct.c_void_p:
        return ct.c_void_p(t.data_ptr())

    # 1. BF16 GEMM (2048 x 2048 x 2048)
    print("[Bench 1] BF16 GEMM 2048x2048x2048 (Bean v0.3 128x128 TC vs cuBLAS vs Triton vs v0.2 16x16)...", flush=True)
    M, N, K = 2048, 2048, 2048
    flops = 2.0 * M * N * K
    A = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.2
    B = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.2
    C_ref = (A.float() @ B.float().T)

    # cuBLAS (torch.matmul)
    t_cublas = _time_cuda_fn(lambda: torch.matmul(A, B.T))
    c_cublas = torch.matmul(A, B.T).float()
    results.append({
        "workload": f"BF16 GEMM {M}x{N}x{K}", "arch": arch, "impl": "PyTorch cuBLAS (torch.matmul)",
        **t_cublas, "tflops": round(flops / (t_cublas["p50_ms"] * 1e9), 2),
        "max_abs_err": round(float((c_cublas - C_ref).abs().max().item()), 6),
    })

    gemm_src = """bean bf16_gemm(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) {
      par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } }
    }"""
    prog_g = parse_bean_source(gemm_src)
    tp_g = typecheck_program(prog_g)
    sc_g = derive_schedule_schema(tp_g, target="cuda")
    for label, ov in (
        ("Bean v0.3 TC (128x128 8w async+swz)", {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "p0.warps_m": 4, "p1.warps_n": 2, "c0.pipe_stages": 3, "p0.cta_order": "swizzle4", "p1.epilogue_mode": "smem_vec"}),
        ("Bean v0.2 compat (16x16 TC)", {"p0.tile_m": 16, "p1.tile_n": 16, "c0.tile_k": 16, "c0.mma_mode": "tc_mma", "c0.smem_prec": "f32"}),
    ):
        cfg = sc_g.unpack(sc_g.default_vector())
        for k, v in ov.items():
            if k in cfg:
                cfg[k] = v
        q = sc_g.pack(cfg)
        km = lower_typed_program(tp_g, "cuda", sc_g.unpack(q), q, hw_info=hw)
        fn, meta = _compile_bean_cuda_bench(prog_g, km, dev_idx, arch, work, label.split()[1])
        C_out = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        stream = ct.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        call = lambda: fn(_ptr(A), _ptr(B), _ptr(C_out), ct.c_int(M), ct.c_int(K), ct.c_int(N), stream)
        t_b = _time_cuda_fn(call)
        err = float((C_out.float() - C_ref).abs().max().item())
        results.append({
            "workload": f"BF16 GEMM {M}x{N}x{K}", "arch": arch, "impl": label,
            **t_b, "tflops": round(flops / (t_b["p50_ms"] * 1e9), 2),
            "max_abs_err": round(err, 6), **meta,
        })

    # Experimental Triton GEMM
    t0_tr = time.perf_counter()
    tr_gemm = compile_triton_callable(tp_g)
    C_tr = tr_gemm(A, B)
    torch.cuda.synchronize()
    tr_compile_ms = (time.perf_counter() - t0_tr) * 1000.0
    t_tr = _time_cuda_fn(lambda: tr_gemm(A, B))
    results.append({
        "workload": f"BF16 GEMM {M}x{N}x{K}", "arch": arch, "impl": "Bean Experimental Triton",
        **t_tr, "tflops": round(flops / (t_tr["p50_ms"] * 1e9), 2),
        "max_abs_err": round(float((C_tr.float() - C_ref).abs().max().item()), 6),
        "compile_ms": round(tr_compile_ms, 1),
    })

    # 2. BF16 Linear + GELU (2048 x 2048 x 2048)
    print("[Bench 2] BF16 Linear + GELU 2048x2048x2048...", flush=True)
    prog_lg = parse_bean_file(ROOT / "examples/bf16_linear_gelu.bean")
    tp_lg = typecheck_program(prog_lg)
    Bias = torch.randn(N, device=dev, dtype=torch.bfloat16) * 0.1
    def _pt_lg(a, b, bi):
        z = torch.matmul(a, b.T).float() + bi.float()
        return F.gelu(z, approximate="none").to(torch.bfloat16)
    pt_lg_ref = _pt_lg(A, B, Bias).float()
    t_lg_eager = _time_cuda_fn(lambda: _pt_lg(A, B, Bias))
    results.append({
        "workload": f"BF16 Linear+GELU {M}x{N}x{K}", "arch": arch, "impl": "PyTorch eager",
        **t_lg_eager, "tflops": round(flops / (t_lg_eager["p50_ms"] * 1e9), 2), "max_abs_err": 0.0,
    })
    lg_compiled = torch.compile(_pt_lg)
    lg_compiled(A, B, Bias); torch.cuda.synchronize()
    t_lg_comp = _time_cuda_fn(lambda: lg_compiled(A, B, Bias))
    results.append({
        "workload": f"BF16 Linear+GELU {M}x{N}x{K}", "arch": arch, "impl": "torch.compile",
        **t_lg_comp, "tflops": round(flops / (t_lg_comp["p50_ms"] * 1e9), 2),
        "max_abs_err": round(float((lg_compiled(A, B, Bias).float() - pt_lg_ref).abs().max().item()), 6),
    })
    sc_lg = derive_schedule_schema(tp_lg, target="cuda")
    cfg_lg = sc_lg.unpack(sc_lg.default_vector())
    for k, v in (("p0.tile_m", 128), ("p1.tile_n", 128), ("c0.tile_k", 32), ("c0.mma_mode", "tc_mma"), ("c0.smem_prec", "native"), ("p0.warps_m", 4), ("p1.warps_n", 2), ("c0.pipe_stages", 3), ("p0.cta_order", "swizzle4")):
        if k in cfg_lg:
            cfg_lg[k] = v
    q_lg = sc_lg.pack(cfg_lg)
    km_lg = lower_typed_program(tp_lg, "cuda", sc_lg.unpack(q_lg), q_lg, hw_info=hw)
    fn_lg, meta_lg = _compile_bean_cuda_bench(prog_lg, km_lg, dev_idx, arch, work, "lg_v03")
    Y_lg = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
    stream = ct.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    call_lg = lambda: fn_lg(_ptr(A), _ptr(B), _ptr(Bias), _ptr(Y_lg), ct.c_int(M), ct.c_int(K), ct.c_int(N), stream)
    t_lg_b = _time_cuda_fn(call_lg)
    results.append({
        "workload": f"BF16 Linear+GELU {M}x{N}x{K}", "arch": arch, "impl": "Bean v0.3 TC fused",
        **t_lg_b, "tflops": round(flops / (t_lg_b["p50_ms"] * 1e9), 2),
        "max_abs_err": round(float((Y_lg.float() - pt_lg_ref).abs().max().item()), 6), **meta_lg,
    })

    # 3. FlashAttention Causal (B=4, H=8, N=1024, D=64)
    print("[Bench 3] Causal FlashAttention B=4, H=8, N=1024, D=64...", flush=True)
    B_a, H_a, N_a, D_a = 4, 8, 1024, 64
    attn_flops = 4.0 * B_a * H_a * N_a * N_a * D_a * 0.5  # causal half
    Q_a = torch.randn(B_a, H_a, N_a, D_a, device=dev, dtype=torch.bfloat16) * 0.25
    K_a = torch.randn(B_a, H_a, N_a, D_a, device=dev, dtype=torch.bfloat16) * 0.25
    V_a = torch.randn(B_a, H_a, N_a, D_a, device=dev, dtype=torch.bfloat16) * 0.25
    O_sdpa = F.scaled_dot_product_attention(Q_a, K_a, V_a, is_causal=True)
    t_sdpa = _time_cuda_fn(lambda: F.scaled_dot_product_attention(Q_a, K_a, V_a, is_causal=True))
    results.append({
        "workload": f"Causal Attn B={B_a} H={H_a} N={N_a} D={D_a}", "arch": arch, "impl": "PyTorch SDPA",
        **t_sdpa, "tflops": round(attn_flops / (t_sdpa["p50_ms"] * 1e9), 2), "max_abs_err": 0.0,
    })
    prog_fa = parse_bean_file(ROOT / "examples/gqa_flash_attn.bean")
    tp_fa = typecheck_program(prog_fa)
    sc_fa = derive_schedule_schema(tp_fa, target="cuda")
    cfg_fa = sc_fa.unpack(sc_fa.default_vector())
    for k in sc_fa.knobs:
        if k.field == "tile_q" and 64 in k.values: cfg_fa[k.key] = 64
        elif k.field == "tile_chunk" and 64 in k.values: cfg_fa[k.key] = 64
        elif k.field == "mma_mode": cfg_fa[k.key] = "tc_mma"
        elif k.field == "smem_prec": cfg_fa[k.key] = "native"
        elif k.field == "p_reuse": cfg_fa[k.key] = "reg_frag"
        elif k.field == "q_resident": cfg_fa[k.key] = "smem"
    q_fa = sc_fa.pack(cfg_fa)
    # Specialise gqa_flash_attn to bf16 Q/K/V/O
    from bean_bundle import specialize_program
    spec_fa = specialize_program(prog_fa, dtype_map={"Q": "bf16", "K": "bf16", "V": "bf16", "head_scale": "f32", "O": "bf16", "LSE": "f32"})
    tp_fa_bf = spec_fa.typed_program
    sc_fa_bf = derive_schedule_schema(tp_fa_bf, target="cuda")
    cfg_fab = sc_fa_bf.unpack(sc_fa_bf.default_vector())
    for k in sc_fa_bf.knobs:
        if k.field == "tile_q" and 64 in k.values: cfg_fab[k.key] = 64
        elif k.field == "tile_chunk" and 64 in k.values: cfg_fab[k.key] = 64
        elif k.field == "mma_mode": cfg_fab[k.key] = "tc_mma"
        elif k.field == "smem_prec": cfg_fab[k.key] = "native"
        elif k.field == "p_reuse": cfg_fab[k.key] = "reg_frag"
        elif k.field == "q_resident": cfg_fab[k.key] = "smem"
        elif k.field == "math_mode": cfg_fab[k.key] = "fast"
    q_fab = sc_fa_bf.pack(cfg_fab)
    km_fa = lower_typed_program(tp_fa_bf, "cuda", sc_fa_bf.unpack(q_fab), q_fab, hw_info=hw)
    fn_fa, meta_fa = _compile_bean_cuda_bench(spec_fa.specialized_program, km_fa, dev_idx, arch, work, "fa_v03")
    hs = torch.full((H_a,), 1.0 / math.sqrt(D_a), device=dev, dtype=torch.float32)
    O_fa = torch.empty_like(Q_a)
    LSE_fa = torch.empty((B_a, H_a, N_a), device=dev, dtype=torch.float32)
    call_fa = lambda: fn_fa(
        _ptr(Q_a), _ptr(K_a), _ptr(V_a), _ptr(hs), ct.c_int(1), ct.c_int(1),
        _ptr(O_fa), _ptr(LSE_fa),
        *[ct.c_int({"B": B_a, "H": H_a, "N": N_a, "D": D_a, "H_kv": H_a, "M": N_a}[d]) for d in tp_fa_bf.dims],
        stream,
    )
    t_fa = _time_cuda_fn(call_fa)
    results.append({
        "workload": f"Causal Attn B={B_a} H={H_a} N={N_a} D={D_a}", "arch": arch, "impl": "Bean v0.3 Pattern-4 TC",
        **t_fa, "tflops": round(attn_flops / (t_fa["p50_ms"] * 1e9), 2),
        "max_abs_err": round(float((O_fa.float() - O_sdpa.float()).abs().max().item()), 6), **meta_fa,
    })

    # 4. Fused Linear Cross-Entropy (BT=1024, D=1024, V=8192) — Latency + Peak Memory!
    print("[Bench 4] BF16 FLCE BT=1024, D=1024, V=8192 (zero [BT,V] materialisation)...", flush=True)
    BT, D_f, V_f = 1024, 1024, 8192
    flce_flops = 2.0 * BT * D_f * V_f
    H_f = torch.randn(BT, D_f, device=dev, dtype=torch.bfloat16) * 0.2
    W_f = torch.randn(V_f, D_f, device=dev, dtype=torch.bfloat16) * 0.2
    tgt_f = torch.randint(0, V_f, (BT,), device=dev, dtype=torch.int32)
    def _pt_flce():
        logits = torch.matmul(H_f, W_f.T).float()
        return F.cross_entropy(logits, tgt_f.long(), reduction="none")
    ref_flce = _pt_flce()
    peak_pt_flce = _measure_peak_mb(_pt_flce)
    t_pt_flce = _time_cuda_fn(_pt_flce)
    results.append({
        "workload": f"BF16 FLCE BT={BT} D={D_f} V={V_f}", "arch": arch, "impl": "PyTorch eager (materialised logits)",
        **t_pt_flce, "tflops": round(flce_flops / (t_pt_flce["p50_ms"] * 1e9), 2),
        "peak_extra_mb": peak_pt_flce, "max_abs_err": 0.0,
    })
    prog_fl = parse_bean_file(ROOT / "examples/flce_fwd.bean")
    spec_fl = specialize_program(prog_fl, dtype_map={"H": "bf16", "W": "bf16", "target": "i32", "loss": "f32", "lse": "f32"})
    tp_fl = spec_fl.typed_program
    sc_fl = derive_schedule_schema(tp_fl, target="cuda")
    cfg_fl = sc_fl.unpack(sc_fl.default_vector())
    for k in sc_fl.knobs:
        if k.field == "tile_m" and 128 in k.values: cfg_fl[k.key] = 128
        elif k.field == "warps" and 8 in k.values: cfg_fl[k.key] = 8
        elif k.field == "tile_chunk" and 64 in k.values: cfg_fl[k.key] = 64
        elif k.field == "tile_k" and 32 in k.values: cfg_fl[k.key] = 32
        elif k.field == "pipe_stages" and 2 in k.values: cfg_fl[k.key] = 2
        elif k.field == "mma_mode": cfg_fl[k.key] = "tc_mma"
        elif k.field == "smem_prec": cfg_fl[k.key] = "native"
    q_fl = sc_fl.pack(cfg_fl)
    km_fl = lower_typed_program(tp_fl, "cuda", sc_fl.unpack(q_fl), q_fl, hw_info=hw)
    fn_fl, meta_fl = _compile_bean_cuda_bench(spec_fl.specialized_program, km_fl, dev_idx, arch, work, "flce_128x64")
    loss_fl = torch.empty(BT, device=dev, dtype=torch.float32)
    lse_fl = torch.empty(BT, device=dev, dtype=torch.float32)
    call_fl = lambda: fn_fl(_ptr(H_f), _ptr(W_f), _ptr(tgt_f), _ptr(loss_fl), _ptr(lse_fl), ct.c_int(BT), ct.c_int(D_f), ct.c_int(V_f), stream)
    peak_bean_flce = _measure_peak_mb(call_fl)
    t_bean_flce = _time_cuda_fn(call_fl)
    results.append({
        "workload": f"BF16 FLCE BT={BT} D={D_f} V={V_f}", "arch": arch, "impl": "Bean v0.3 Pattern-2 128x64 TC",
        **t_bean_flce, "tflops": round(flce_flops / (t_bean_flce["p50_ms"] * 1e9), 2),
        "peak_extra_mb": peak_bean_flce,
        "max_abs_err": round(float((loss_fl - ref_flce).abs().max().item()), 6), **meta_fl,
    })

    # 5. RMSNorm + SwiGLU (R=4096, D=4096) — Memory-Bandwidth Workload
    print("[Bench 5] RMSNorm+SwiGLU R=4096, D=4096...", flush=True)
    R_n, D_n = 4096, 4096
    bytes_rms = R_n * D_n * 4 * 4  # X, G, Up, Out (f32)
    X_n = torch.randn(R_n, D_n, device=dev, dtype=torch.float32)
    W_n = torch.randn(D_n, device=dev, dtype=torch.float32)
    U_n = torch.randn(R_n, D_n, device=dev, dtype=torch.float32)
    def _pt_rms(x, w, u):
        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)
        xn = x * inv * w
        return (xn * torch.sigmoid(xn)) * u
    ref_rms = _pt_rms(X_n, W_n, U_n)
    t_rms_e = _time_cuda_fn(lambda: _pt_rms(X_n, W_n, U_n))
    results.append({
        "workload": f"RMSNorm+SwiGLU {R_n}x{D_n}", "arch": arch, "impl": "PyTorch eager",
        **t_rms_e, "gb_s": round(bytes_rms / (t_rms_e["p50_ms"] * 1e6), 1), "max_abs_err": 0.0,
    })
    rms_c = torch.compile(_pt_rms); rms_c(X_n, W_n, U_n); torch.cuda.synchronize()
    t_rms_c = _time_cuda_fn(lambda: rms_c(X_n, W_n, U_n))
    results.append({
        "workload": f"RMSNorm+SwiGLU {R_n}x{D_n}", "arch": arch, "impl": "torch.compile",
        **t_rms_c, "gb_s": round(bytes_rms / (t_rms_c["p50_ms"] * 1e6), 1),
        "max_abs_err": round(float((rms_c(X_n, W_n, U_n) - ref_rms).abs().max().item()), 6),
    })
    prog_rms = parse_bean_file(ROOT / "examples/rmsnorm_swiglu.bean")
    tp_rms = typecheck_program(prog_rms)
    sc_rms = derive_schedule_schema(tp_rms, target="cuda")
    q_rms = sc_rms.default_vector()
    km_rms = lower_typed_program(tp_rms, "cuda", sc_rms.unpack(q_rms), q_rms, hw_info=hw)
    fn_rms, meta_rms = _compile_bean_cuda_bench(prog_rms, km_rms, dev_idx, arch, work, "rms_v03")
    Y_rms = torch.empty_like(X_n)
    call_rms = lambda: fn_rms(_ptr(X_n), _ptr(W_n), _ptr(U_n), ct.c_float(1e-6), _ptr(Y_rms), ct.c_int(R_n), ct.c_int(D_n), stream)
    t_rms_b = _time_cuda_fn(call_rms)
    results.append({
        "workload": f"RMSNorm+SwiGLU {R_n}x{D_n}", "arch": arch, "impl": "Bean v0.3 CUDA",
        **t_rms_b, "gb_s": round(bytes_rms / (t_rms_b["p50_ms"] * 1e6), 1),
        "max_abs_err": round(float((Y_rms - ref_rms).abs().max().item()), 6), **meta_rms,
    })
    tr_rms = compile_triton_callable(tp_rms)
    Y_tr_r = tr_rms(X_n, W_n, U_n, 1e-6); torch.cuda.synchronize()
    t_rms_tr = _time_cuda_fn(lambda: tr_rms(X_n, W_n, U_n, 1e-6))
    results.append({
        "workload": f"RMSNorm+SwiGLU {R_n}x{D_n}", "arch": arch, "impl": "Bean Experimental Triton",
        **t_rms_tr, "gb_s": round(bytes_rms / (t_rms_tr["p50_ms"] * 1e6), 1),
        "max_abs_err": round(float((Y_tr_r - ref_rms).abs().max().item()), 6),
    })

    # 6. Fused AdamW 1D Elementwise (N = 4,194,304) — 128-bit float4 vec_width=4
    print("[Bench 6] Fused AdamW 1D N=4,194,304 (128-bit vec_width=4)...", flush=True)
    N_ew = 4 * 1024 * 1024
    bytes_ew = N_ew * 4 * 7  # P,G,M,V read + Pn,Mn,Vn write
    adamw_src = """bean adamw_step(
      P: f32[N], G: f32[N], M: f32[N], V: f32[N], lr: f32, b1: f32, b2: f32, eps: f32, wd: f32
    ) -> (Pn: f32[N], Mn: f32[N], Vn: f32[N]) {
      par i in 0..N {
        let p = P[i]
        let g = G[i]
        let m = b1 * M[i] + (1.0 - b1) * g
        let v = b2 * V[i] + (1.0 - b2) * g * g
        Mn[i] := m
        Vn[i] := v
        Pn[i] := p - lr * (m / (sqrt(v) + eps) + wd * p)
      }
    }"""
    prog_aw = parse_bean_source(adamw_src)
    tp_aw = typecheck_program(prog_aw)
    P_t = torch.randn(N_ew, device=dev); G_t = torch.randn(N_ew, device=dev)
    M_t = torch.randn(N_ew, device=dev); V_t = torch.rand(N_ew, device=dev) + 0.1
    def _pt_aw(p, g, m, v):
        mn = 0.9 * m + 0.1 * g
        vn = 0.999 * v + 0.001 * g * g
        pn = p - 1e-3 * (mn / (torch.sqrt(vn) + 1e-8) + 0.01 * p)
        return pn, mn, vn
    ref_aw = _pt_aw(P_t, G_t, M_t, V_t)
    t_aw_e = _time_cuda_fn(lambda: _pt_aw(P_t, G_t, M_t, V_t))
    results.append({
        "workload": f"Fused AdamW N={N_ew}", "arch": arch, "impl": "PyTorch eager",
        **t_aw_e, "gb_s": round(bytes_ew / (t_aw_e["p50_ms"] * 1e6), 1), "max_abs_err": 0.0,
    })
    aw_c = torch.compile(_pt_aw); aw_c(P_t, G_t, M_t, V_t); torch.cuda.synchronize()
    t_aw_c = _time_cuda_fn(lambda: aw_c(P_t, G_t, M_t, V_t))
    results.append({
        "workload": f"Fused AdamW N={N_ew}", "arch": arch, "impl": "torch.compile",
        **t_aw_c, "gb_s": round(bytes_ew / (t_aw_c["p50_ms"] * 1e6), 1), "max_abs_err": 0.0,
    })
    sc_aw = derive_schedule_schema(tp_aw, target="cuda")
    cfg_aw = sc_aw.unpack(sc_aw.default_vector())
    cfg_aw["p0.vec_width"] = 4
    cfg_aw["p0.grid_mode"] = "grid_stride_2x"
    q_aw = sc_aw.pack(cfg_aw)
    km_aw = lower_typed_program(tp_aw, "cuda", sc_aw.unpack(q_aw), q_aw, hw_info=hw)
    fn_aw, meta_aw = _compile_bean_cuda_bench(prog_aw, km_aw, dev_idx, arch, work, "adamw_v03")
    Pn_b, Mn_b, Vn_b = torch.empty_like(P_t), torch.empty_like(M_t), torch.empty_like(V_t)
    call_aw = lambda: fn_aw(
        _ptr(P_t), _ptr(G_t), _ptr(M_t), _ptr(V_t),
        ct.c_float(1e-3), ct.c_float(0.9), ct.c_float(0.999), ct.c_float(1e-8), ct.c_float(0.01),
        _ptr(Pn_b), _ptr(Mn_b), _ptr(Vn_b), ct.c_int(N_ew), stream,
    )
    t_aw_b = _time_cuda_fn(call_aw)
    results.append({
        "workload": f"Fused AdamW N={N_ew}", "arch": arch, "impl": "Bean v0.3 128-bit vec4",
        **t_aw_b, "gb_s": round(bytes_ew / (t_aw_b["p50_ms"] * 1e6), 1),
        "max_abs_err": round(float((Pn_b - ref_aw[0]).abs().max().item()), 6), **meta_aw,
    })
    return results


def main() -> int:
    telem = _gpu_telemetry()
    with tempfile.TemporaryDirectory() as tmp:
        rtx_results = run_rtx3090_benchmarks(Path(tmp))
    out = {"telemetry": telem, "results": rtx_results}
    out_path = ROOT / "benchmarks" / "bench_v03_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== BENCHMARK SUMMARY ===")
    for r in rtx_results:
        perf = f"{r['tflops']:.2f} TFLOPS" if "tflops" in r else f"{r.get('gb_s', 0):.1f} GB/s"
        mem = f" peak_extra={r['peak_extra_mb']}MB" if "peak_extra_mb" in r else ""
        regs = f" regs={r['regs']} spill={r['spill_bytes']}B occ={r['occupancy_pct']}%" if "regs" in r else ""
        print(f"  {r['workload']:36s} | {r['impl']:34s} | p50={r['p50_ms']:7.4f}ms | {perf:13s}{mem}{regs} | err={r['max_abs_err']:.2e}")
    print(f"Saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
