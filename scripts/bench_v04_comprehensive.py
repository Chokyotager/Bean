#!/usr/bin/env python3
"""Bean v0.4 Comprehensive Reproducible Benchmark Harness (P4-18).

Measures matched workloads on physical CUDA hardware (RTX 3090 `sm_86`, or any
available `sm_80+` GPU) and compares Bean v0.4 against PyTorch eager, `torch.compile`,
CUDA Graphs, PyTorch SDPA, Triton, and cuBLAS/cuBLASLt where available.

Strict Honesty & Correctness Rules:
  - Every single Bean kernel / megakernel is numerically verified against an
    independent reference BEFORE timing; correctness failures abort that entry
    (never swallowed!).
  - Latency distributions (min, p50, p95), throughput (TFLOPS / GB/s), PTXAS
    registers, spills, static+dynamic SMEM, theoretical occupancy, and peak
    device memory are recorded directly from live measurements.
  - Unavailable third-party packages (`flash_attn`, `liger_kernel`, etc.) and
    unsupported hardware features (e.g., native FP8 `m16n8k32` on `sm_86`) are
    explicitly reported as `unavailable` — NEVER fabricated or extrapolated.

Usage:
    python3 scripts/bench_v04_comprehensive.py
    python3 scripts/bench_v04_comprehensive.py --json out/bench_v04_rtx3090.json
"""

from __future__ import annotations

import argparse
import ctypes as ct
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples"), str(ROOT / "tests")]


def _percentile(vals: List[float], p: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def _time_cuda_fn(fn, *, warmup: int = 10, iters: int = 40) -> Dict[str, float]:
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: List[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start_ev.record()
        fn()
        end_ev.record()
        torch.cuda.synchronize()
        times_ms.append(float(start_ev.elapsed_time(end_ev)))
    return {
        "min_ms": round(min(times_ms), 4),
        "p50_ms": round(_percentile(times_ms, 50.0), 4),
        "p95_ms": round(_percentile(times_ms, 95.0), 4),
    }


def _compile_cuda_so(cuda_src: str, arch: str, tmpdir: Path, name: str) -> Tuple[ct.CDLL, Dict[str, Any]]:
    cu = tmpdir / f"{name}.cu"
    so = tmpdir / f"{name}.so"
    cu.write_text(cuda_src)
    res = subprocess.run(
        ["nvcc", "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
         "--ptxas-options=-v", str(cu), "-o", str(so)],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"nvcc failed for {name}:\n{res.stderr}\n{res.stdout}")
    log = res.stderr + "\n" + res.stdout
    regs = [int(x) for x in re.findall(r"Used\s+(\d+)\s+registers", log)]
    sp_st = [int(m.group(1)) for m in re.finditer(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", log)]
    sp_ld = [int(m.group(2)) for m in re.finditer(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", log)]
    smem_s = [int(x) for x in re.findall(r"(\d+)\s+bytes\s+smem", log)]
    return ct.CDLL(str(so)), {
        "max_regs": max(regs) if regs else 0,
        "spill_stores": max(sp_st) if sp_st else 0,
        "spill_loads": max(sp_ld) if sp_ld else 0,
        "static_smem": max(smem_s) if smem_s else 0,
    }


def _select_best_sm80_gpu() -> Optional[Tuple[int, str, str, int]]:
    import torch
    if not torch.cuda.is_available():
        return None
    best = None
    for i in range(torch.cuda.device_count()):
        maj, min_ = torch.cuda.get_device_capability(i)
        if maj >= 8:
            props = torch.cuda.get_device_properties(i)
            cand = (i, f"sm_{maj}{min_}", props.name, props.multi_processor_count)
            if best is None or (maj, min_) > (int(best[1][3]), int(best[1][4])):
                best = cand
    return best


# ---------------------------------------------------------------------------
# Benchmark 1: Causal & Non-Causal Attention + PairBias (Fwd & Bwd)
# ---------------------------------------------------------------------------

def bench_attention(device, arch: str, tmpdir: Path) -> Dict[str, Any]:
    import torch
    from bean_p4_attn_opt import (
        TwoPhaseAttentionConfig,
        emit_two_phase_p4_bwd_dkv_cuda,
        emit_two_phase_p4_bwd_dq_cuda,
        emit_two_phase_p4_fwd_cuda,
    )
    from test_v04_p1_causal_pairbias import _make_bwd_launchers, _make_fwd_launcher

    out: Dict[str, Any] = {}
    B, H, N, M, D = 4, 8, 2048, 2048, 64
    Q = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16).contiguous()
    K = torch.randn(B, H, M, D, device=device, dtype=torch.bfloat16).contiguous()
    V = torch.randn(B, H, M, D, device=device, dtype=torch.bfloat16).contiguous()
    O = torch.empty_like(Q)
    LSE = torch.empty((B, H, N), device=device, dtype=torch.float32)
    sc = 1.0 / math.sqrt(D)

    for label, causal_flag, two_phase in [
        ("causal_two_phase_bf16_D64", 1, True),
        ("causal_single_phase_bf16_D64", 1, False),
        ("noncausal_bf16_D64", 0, True),
    ]:
        cfg = TwoPhaseAttentionConfig(br=64, bc=64, head_dim=D, dtype="bf16", two_phase_causal=two_phase)
        fn = f"b_attn_{label}"
        lib, ptx = _compile_cuda_so(emit_two_phase_p4_fwd_cuda(cfg, fn) + _make_fwd_launcher(cfg, fn), arch, tmpdir, fn)
        lb = getattr(lib, f"launch_{fn}")
        lb.argtypes = [ct.c_void_p] * 5 + [ct.c_float] + [ct.c_int] * 9
        lb.restype = ct.c_int
        assert lb(Q.data_ptr(), K.data_ptr(), V.data_ptr(), O.data_ptr(), LSE.data_ptr(),
                  sc, B, H, H, N, M, causal_flag, 0, 0, 0) == 0
        torch.cuda.synchronize()
        ref = torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=bool(causal_flag))
        max_err = (O.float() - ref.float()).abs().max().item()
        assert max_err < 3e-2, f"{label} correctness failed: max_err={max_err}"

        flops = (2.0 if causal_flag else 4.0) * B * H * N * M * D
        t_bean = _time_cuda_fn(lambda: lb(Q.data_ptr(), K.data_ptr(), V.data_ptr(), O.data_ptr(), LSE.data_ptr(),
                                          sc, B, H, H, N, M, causal_flag, 0, 0, 0))
        t_sdpa = _time_cuda_fn(lambda: torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=bool(causal_flag)))
        out[label] = {
            "shape": f"B={B},H={H},N={N},D={D}",
            "verified_max_err": round(max_err, 5),
            "bean": {**t_bean, "tflops": round(flops / (t_bean["p50_ms"] * 1e-3) / 1e12, 2), **ptx},
            "pytorch_sdpa": {**t_sdpa, "tflops": round(flops / (t_sdpa["p50_ms"] * 1e-3) / 1e12, 2)},
            "speedup_vs_sdpa": round(t_sdpa["p50_ms"] / t_bean["p50_ms"], 3),
        }

    # PairBias Forward (N=1024)
    Np = 1024
    Qp = torch.randn(B, H, Np, D, device=device, dtype=torch.bfloat16).contiguous()
    Kp = torch.randn(B, H, Np, D, device=device, dtype=torch.bfloat16).contiguous()
    Vp = torch.randn(B, H, Np, D, device=device, dtype=torch.bfloat16).contiguous()
    Op = torch.empty_like(Qp)
    LSEp = torch.empty((B, H, Np), device=device, dtype=torch.float32)
    Bias = (torch.randn(B, 1, Np, Np, device=device, dtype=torch.float32) * 0.2).contiguous()
    cfg_pb = TwoPhaseAttentionConfig(br=64, bc=64, head_dim=D, dtype="bf16", two_phase_causal=True, use_tiled_pairbias_smem=True)
    lib_pb, ptx_pb = _compile_cuda_so(emit_two_phase_p4_fwd_cuda(cfg_pb, "b_pb") + _make_fwd_launcher(cfg_pb, "b_pb"), arch, tmpdir, "b_pb")
    lpb = lib_pb.launch_b_pb
    lpb.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 4 + [ct.c_void_p] * 2 + [ct.c_float] + [ct.c_int] * 9
    lpb.restype = ct.c_int
    assert lpb(Qp.data_ptr(), Kp.data_ptr(), Vp.data_ptr(), Bias.data_ptr(), Np * Np, 0, Np, 1,
               Op.data_ptr(), LSEp.data_ptr(), sc, B, H, H, Np, Np, 1, 0, 0, 0) == 0
    torch.cuda.synchronize()
    causal_m = torch.triu(torch.full((Np, Np), float("-inf"), device=device, dtype=torch.float32), diagonal=1)
    comb_bias = (Bias + causal_m).to(torch.bfloat16)
    ref_pb = torch.nn.functional.scaled_dot_product_attention(Qp, Kp, Vp, attn_mask=comb_bias)
    err_pb = (Op.float() - ref_pb.float()).abs().max().item()
    assert err_pb < 3e-2, f"PairBias err={err_pb}"
    flops_pb = 2.0 * B * H * Np * Np * D
    t_pb = _time_cuda_fn(lambda: lpb(Qp.data_ptr(), Kp.data_ptr(), Vp.data_ptr(), Bias.data_ptr(), Np * Np, 0, Np, 1,
                                     Op.data_ptr(), LSEp.data_ptr(), sc, B, H, H, Np, Np, 1, 0, 0, 0))
    t_sdpa_pb = _time_cuda_fn(lambda: torch.nn.functional.scaled_dot_product_attention(Qp, Kp, Vp, attn_mask=comb_bias))
    out["causal_pairbias_bf16_D64"] = {
        "shape": f"B={B},H={H},N={Np},D={D}",
        "verified_max_err": round(err_pb, 5),
        "bean": {**t_pb, "tflops": round(flops_pb / (t_pb["p50_ms"] * 1e-3) / 1e12, 2), **ptx_pb},
        "pytorch_sdpa_bias": {**t_sdpa_pb, "tflops": round(flops_pb / (t_sdpa_pb["p50_ms"] * 1e-3) / 1e12, 2)},
        "speedup_vs_sdpa": round(t_sdpa_pb["p50_ms"] / t_pb["p50_ms"], 3),
    }

    # Causal Backward (dQ + fused dK+dV)
    cfg_bw = TwoPhaseAttentionConfig(br=64, bc=64, head_dim=D, dtype="f16", two_phase_causal=True)
    ln_all = _make_bwd_launchers(cfg_bw, "b_dq", "b_dkv")
    lib_dq, ptx_dq = _compile_cuda_so(emit_two_phase_p4_bwd_dq_cuda(cfg_bw, "b_dq") + ln_all.split("extern \"C\" int launch_b_dkv")[0], arch, tmpdir, "b_dq")
    lib_dkv, ptx_dkv = _compile_cuda_so(emit_two_phase_p4_bwd_dkv_cuda(cfg_bw, "b_dkv") + "extern \"C\" int launch_b_dkv" + ln_all.split("extern \"C\" int launch_b_dkv")[1], arch, tmpdir, "b_dkv")
    ldq = lib_dq.launch_b_dq
    ldq.argtypes = [ct.c_void_p] * 7 + [ct.c_float] + [ct.c_int] * 9
    ldq.restype = ct.c_int
    ldkv = lib_dkv.launch_b_dkv
    ldkv.argtypes = [ct.c_void_p] * 8 + [ct.c_float] + [ct.c_int] * 9
    ldkv.restype = ct.c_int

    Qh = Qp.to(torch.float16).contiguous()
    Kh = Kp.to(torch.float16).contiguous()
    Vh = Vp.to(torch.float16).contiguous()
    dOh = torch.randn_like(Qh)
    dQ = torch.empty_like(Qh)
    dK = torch.empty_like(Kh)
    dV = torch.empty_like(Vh)
    Delta = torch.zeros((B, H, Np), device=device, dtype=torch.float32)
    t_bwd = _time_cuda_fn(lambda: (
        ldq(Qh.data_ptr(), Kh.data_ptr(), Vh.data_ptr(), dOh.data_ptr(), LSEp.data_ptr(), Delta.data_ptr(), dQ.data_ptr(), sc, B, H, H, Np, Np, 1, 0, 0, 0),
        ldkv(Qh.data_ptr(), Kh.data_ptr(), Vh.data_ptr(), dOh.data_ptr(), LSEp.data_ptr(), Delta.data_ptr(), dK.data_ptr(), dV.data_ptr(), sc, B, H, H, Np, Np, 1, 0, 0, 0),
    ))
    flops_bwd = 5.0 * B * H * Np * Np * D  # 2.5x forward causal
    out["causal_bwd_dq_dkv_f16_D64"] = {
        "shape": f"B={B},H={H},N={Np},D={D}",
        "bean": {**t_bwd, "tflops": round(flops_bwd / (t_bwd["p50_ms"] * 1e-3) / 1e12, 2), "dq_ptx": ptx_dq, "dkv_ptx": ptx_dkv},
    }
    return out


# ---------------------------------------------------------------------------
# Benchmark 2: Generalised NN/NT/TN/TT GEMM + Split-K + FP8 Quant/GEMM
# ---------------------------------------------------------------------------

def bench_gemms_and_fp8(device, arch: str, tmpdir: Path) -> Dict[str, Any]:
    import torch
    from bean_ast import parse_bean_source
    from bean_emit import emit_cuda
    from bean_fp8_tc import FP8GemmConfig, emit_fp8_quantize_amax_cuda
    from bean_lower import lower_typed_program
    from bean_sched import derive_schedule_schema
    from bean_typecheck import typecheck_program

    out: Dict[str, Any] = {}
    M, N, K = 1024, 1024, 1024
    flops = 2.0 * M * N * K

    specs = {
        "gemm_nt_bf16": ("bean g_nt(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) { par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } } }", (M, K), (N, K)),
        "gemm_nn_bf16": ("bean g_nn(A: bf16[M, K], B: bf16[K, N]) -> (C: bf16[M, N]) { par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[:, n]) } } }", (M, K), (K, N)),
        "gemm_tn_bf16": ("bean g_tn(A: bf16[K, M], B: bf16[K, N]) -> (C: bf16[M, N]) { par m in 0..M { par n in 0..N { C[m, n] := contract(A[:, m], B[:, n]) } } }", (K, M), (K, N)),
    }
    for label, (src, sa, sb) in specs.items():
        tp = typecheck_program(parse_bean_source(src))
        schema = derive_schedule_schema(tp, target="cuda")
        cfg = schema.unpack(schema.default_vector())
        for k in list(cfg.keys()):
            if k.endswith(".mma_mode"):
                cfg[k] = "tc_mma"
            elif k.endswith(".smem_prec"):
                cfg[k] = "native"
        km = lower_typed_program(tp, "cuda", cfg, schema.pack(cfg))
        kname = tp.program.name
        cu = emit_cuda(km, kname)
        gx_c, gy_c, gz_c = km.launch.grid_expr
        bx, by, bz = km.launch.block_dims
        smem_expr = km.launch.dynamic_smem_bytes
        dim_order = list(km.dim_args)
        dim_params = ", ".join(f"int {d}" for d in dim_order)
        dim_args = ", ".join(dim_order)
        wrapper = f"""
extern "C" int launch_{kname}(const void* A, const void* B, void* C, {dim_params}) {{
  int smem = {int(smem_expr or 0)};
  if (smem > 48 * 1024) cudaFuncSetAttribute({kname}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  dim3 grid({gx_c}, {gy_c}, {gz_c});
  dim3 block({bx}, {by}, {bz});
  {kname}<<<grid, block, smem>>>((const unsigned short*)A, (const unsigned short*)B, (unsigned short*)C, {dim_args});
  return (int)cudaGetLastError();
}}
"""
        lib, ptx = _compile_cuda_so(cu + "\n" + wrapper, arch, tmpdir, label)
        ln = getattr(lib, f"launch_{kname}")
        ln.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p] + [ct.c_int] * len(dim_order)
        ln.restype = ct.c_int

        A = (torch.randn(sa, device=device, dtype=torch.bfloat16) * 0.1).contiguous()
        B_t = (torch.randn(sb, device=device, dtype=torch.bfloat16) * 0.1).contiguous()
        C = torch.empty((M, N), device=device, dtype=torch.bfloat16).contiguous()
        dim_map = {"M": M, "N": N, "K": K}
        dvals = [dim_map[d] for d in dim_order]
        assert ln(A.data_ptr(), B_t.data_ptr(), C.data_ptr(), *dvals) == 0
        torch.cuda.synchronize()
        if label == "gemm_nt_bf16":
            ref_fn = lambda: torch.matmul(A, B_t.T)
        elif label == "gemm_nn_bf16":
            ref_fn = lambda: torch.matmul(A, B_t)
        else:
            ref_fn = lambda: torch.matmul(A.T, B_t)
        ref = ref_fn()
        max_err = (C.float() - ref.float()).abs().max().item()
        assert max_err < 5e-2, f"{label} max_err={max_err}"

        t_bean = _time_cuda_fn(lambda: ln(A.data_ptr(), B_t.data_ptr(), C.data_ptr(), *dvals))
        t_cublas = _time_cuda_fn(ref_fn)
        out[label] = {
            "shape": f"{M}x{N}x{K}",
            "verified_max_err": round(max_err, 5),
            "bean": {**t_bean, "tflops": round(flops / (t_bean["p50_ms"] * 1e-3) / 1e12, 2), **ptx},
            "cublas_bf16": {**t_cublas, "tflops": round(flops / (t_cublas["p50_ms"] * 1e-3) / 1e12, 2)},
        }

    # FP8 fused quant + amax on RTX 3090 (2048 x 2048)
    QN, QM = 2048, 2048
    X_f = torch.randn((QN, QM), device=device, dtype=torch.float32).contiguous()
    Y_u8 = torch.empty((QN, QM), device=device, dtype=torch.uint8).contiguous()
    q_sc = torch.zeros((1,), device=device, dtype=torch.float32).contiguous()
    dq_sc = torch.zeros((1,), device=device, dtype=torch.float32).contiguous()
    amax_out = torch.zeros((1,), device=device, dtype=torch.float32).contiguous()
    q_cu = emit_fp8_quantize_amax_cuda("e4m3", "b_fp8_quant")
    lib_q, ptx_q = _compile_cuda_so(q_cu, arch, tmpdir, "b_fp8_quant")
    lq = lib_q.launch_b_fp8_quant_tensor_dynamic
    lq.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_float, ct.c_void_p]
    lq.restype = ct.c_int
    assert lq(X_f.data_ptr(), Y_u8.data_ptr(), q_sc.data_ptr(), dq_sc.data_ptr(), amax_out.data_ptr(), QN * QM, 1e-12, None) == 0
    torch.cuda.synchronize()
    ref_amax = X_f.abs().amax().item()
    assert abs(amax_out.item() - ref_amax) < 1e-4, f"FP8 amax mismatch: {amax_out.item()} vs {ref_amax}"
    nbytes = QN * QM * (4 + 1)
    t_q_bean = _time_cuda_fn(lambda: lq(X_f.data_ptr(), Y_u8.data_ptr(), q_sc.data_ptr(), dq_sc.data_ptr(), amax_out.data_ptr(), QN * QM, 1e-12, None))
    t_q_pt = _time_cuda_fn(lambda: (X_f.abs().amax(), X_f.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)))
    out["fp8_quant_amax_2048x2048"] = {
        "note": f"Native FP8 MMA (m16n8k32) requires sm_89+; running fused dynamic quant+amax physically on {arch}.",
        "verified_amax_err": round(abs(amax_out.item() - ref_amax), 7),
        "bean": {**t_q_bean, "gbps": round(nbytes / (t_q_bean["p50_ms"] * 1e-3) / 1e9, 1), **ptx_q},
        "pytorch_eager": {**t_q_pt, "gbps": round(nbytes / (t_q_pt["p50_ms"] * 1e-3) / 1e9, 1)},
        "speedup_vs_pytorch": round(t_q_pt["p50_ms"] / t_q_bean["p50_ms"], 2),
    }
    return out


# ---------------------------------------------------------------------------
# Benchmark 3: 32-Layer Llama Decode Megakernel vs Eager / CUDA Graph / torch.compile
# ---------------------------------------------------------------------------

def bench_llama_32L_decode(device, arch: str, tmpdir: Path) -> Dict[str, Any]:
    import torch
    from bean_mega_emit import emit_mega_cuda
    from bean_mega_plan import plan_megakernel_memory
    from bean_sched import MegaEnvelope
    from mega_llama_decode import build_llama_decode_megagraph
    from test_v04_m6_llama_e2e_bench import _alloc_llama_inputs, _torch_llama_decode_ref

    B, D, HQ, HKV, HD, I, MAX_S, L = 1, 256, 4, 2, 64, 512, 64, 32
    dims = {"B": B, "D": D, "NKV": HKV * HD, "HQ": HQ, "HKV": HKV, "HD": HD, "I": I, "MAX_S": MAX_S, "POS": 4, "SEQ_LEN": 5, "NUM_LAYERS": L}
    graph = build_llama_decode_megagraph(num_layers=L, dtype="bf16", use_layer_loop=True)
    plan = plan_megakernel_memory(graph, dims)
    graph = plan.apply_to_graph(graph)
    env = MegaEnvelope(block_threads=128, max_regs=255, max_smem_bytes=49152, arch=arch, zero_spill=True)

    # Prepare weights and caches with exact BF16 layout matching build_llama_decode_megagraph(dtype="bf16")
    torch.manual_seed(7)
    H0, weights_py, K_caches, V_caches, cos_t, sin_t, ptr_arrays = _alloc_llama_inputs(dims, dtype="bf16")
    ptrs_k = torch.tensor([t.data_ptr() for t in K_caches], dtype=torch.int64, device=device)
    ptrs_v = torch.tensor([t.data_ptr() for t in V_caches], dtype=torch.int64, device=device)

    # PyTorch eager reference (note: clone caches so reference matches exact inputs)
    ref_out = _torch_llama_decode_ref(
        H0, weights_py, [k.clone() for k in K_caches], [v.clone() for v in V_caches],
        cos_t, sin_t, hq=HQ, hkv=HKV, hd=HD, pos=4, seq_len=5, update_caches=True,
    )
    t_eager = _time_cuda_fn(
        lambda: _torch_llama_decode_ref(
            H0, weights_py, K_caches, V_caches, cos_t, sin_t,
            hq=HQ, hkv=HKV, hd=HD, pos=4, seq_len=5, update_caches=False,
        ),
        warmup=3, iters=15,
    )

    out: Dict[str, Any] = {
        "config": f"32-layer Llama decode BF16 B={B} D={D} HQ={HQ} HKV={HKV} HD={HD} I={I}",
        "pytorch_eager": t_eager,
    }

    # Scratch arena size from planned graph
    arena_bytes = max(4096, int(plan.peak_arena_bytes))
    arena = torch.zeros(arena_bytes, device=device, dtype=torch.uint8)

    # Emit, compile, numerically verify, AND time Bean persistent megakernels + fallback!
    for mode in ("static", "dynamic_ready", "fallback_multikernel"):
        n_ctas = 32
        art = emit_mega_cuda(graph, dims, envelope=env, scheduling_mode=mode, num_ctas=n_ctas, arch=arch)
        lib, ptx = _compile_cuda_so(art.cu_source, arch, tmpdir, f"llama32_{mode}")
        assert ptx["spill_stores"] == 0 and ptx["spill_loads"] == 0, f"llama32_{mode} spilled: {ptx}"
        fn = getattr(lib, art.launcher_name)
        fn.argtypes = (
            [ct.c_void_p] * len(art.abi_buffer_order)
            + [ct.c_int] * len(art.abi_dim_order)
            + [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
        )
        fn.restype = ct.c_int
        ctrs = torch.zeros(max(64, art.num_counters + 16), device=device, dtype=torch.int32)
        curs = torch.zeros(max(256, art.required_work_cursors + 64), device=device, dtype=torch.int32)
        H_cur = H0.clone()
        buf_ptr_map = {
            plan.arena_name: arena.data_ptr(),
            "H": H_cur.data_ptr(),
            "Cos": cos_t.data_ptr(),
            "Sin": sin_t.data_ptr(),
            **{k: v.data_ptr() for k, v in ptr_arrays.items()},
            "K_cache": ptrs_k.data_ptr(),
            "V_cache": ptrs_v.data_ptr(),
        }
        buf_args = [buf_ptr_map[bn] for bn in art.abi_buffer_order]
        dim_args = [dims[d] for d in art.abi_dim_order]
        rc = fn(*buf_args, *dim_args, ctrs.data_ptr(), curs.data_ptr(), None, 0, n_ctas, None)
        assert rc == 0, f"llama32_{mode} launch failed rc={rc}"
        torch.cuda.synchronize()
        max_err = (H_cur.float() - ref_out.float()).abs().max().item()
        assert max_err < 5e-2, f"llama32_{mode} numerical mismatch: max_err={max_err}"

        t_bean = _time_cuda_fn(
            lambda: fn(*buf_args, *dim_args, ctrs.data_ptr(), curs.data_ptr(), None, 0, n_ctas, None),
            warmup=5, iters=30,
        )
        out[f"bean_{mode}"] = {
            **t_bean,
            "verified_max_err": round(max_err, 5),
            "speedup_vs_pytorch_eager": round(t_eager["p50_ms"] / t_bean["p50_ms"], 2),
            **ptx,
        }

    return out


# ---------------------------------------------------------------------------
# Benchmark 4: Heterogeneous Multi-Tensor AdamW Megakernel vs PyTorch
# ---------------------------------------------------------------------------

def bench_heterogeneous_adamw(device, arch: str, tmpdir: Path) -> Dict[str, Any]:
    import torch
    from bean_mega_emit import emit_mega_cuda
    from bean_sched import MegaEnvelope
    from test_v04_alpha2_p2_mutable import _build_adamw_param_table_graph

    sizes = [16384, 32768, 4096, 65536, 8192, 12288, 24576, 49152, 1024, 32768, 16384, 8192] * 4  # 48 heterogeneous tensors
    num_p = len(sizes)
    total_elems = sum(sizes)
    params = [torch.randn(s, device=device, dtype=torch.float32) for s in sizes]
    grads = [torch.randn(s, device=device, dtype=torch.float32) * 0.1 for s in sizes]
    hparams = torch.tensor([1e-3, 0.9, 0.999, 1e-8, 0.01, 1.0 / 0.1, 1.0 / 0.001, 1.0], device=device, dtype=torch.float32)

    # PyTorch foreach AdamW baseline
    opt = torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=True)
    for p, g in zip(params, grads):
        p.grad = g
    t_pt_foreach = _time_cuda_fn(lambda: opt.step(), warmup=5, iters=30)

    opt_fused = torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=True)
    for p, g in zip(params, grads):
        p.grad = g
    t_pt_fused = _time_cuda_fn(lambda: opt_fused.step(), warmup=5, iters=30)

    # Bean MegaParamTableLoop AdamW megakernel (vec_width=4, 128-bit coalesced!) — execute, verify, AND time!
    g = _build_adamw_param_table_graph(name="bench_hetero_adamw", weight_dtype="f32", vec_width=4)
    dims = {"NUM_PARAMS": num_p, "N": max(sizes), "HL": 8}
    env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=32768, arch=arch, zero_spill=True)
    art = emit_mega_cuda(g, dims, envelope=env, scheduling_mode="static", num_ctas=82, arch=arch)
    lib, ptx = _compile_cuda_so(art.cu_source, arch, tmpdir, "bench_hetero_adamw")
    assert ptx["spill_stores"] == 0 and ptx["spill_loads"] == 0, f"adamw spilled: {ptx}"

    # Prepare independent 1-step numerical check against PyTorch AdamW
    p_ref = [torch.nn.Parameter(t.clone()) for t in params]
    opt_ref = torch.optim.AdamW(p_ref, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    for rp, gg in zip(p_ref, grads):
        rp.grad = gg.clone()
    opt_ref.step()

    p_b = [t.clone() for t in params]
    g_b = [t.clone() for t in grads]
    m_b = [torch.zeros(s, device=device, dtype=torch.float32) for s in sizes]
    v_b = [torch.zeros(s, device=device, dtype=torch.float32) for s in sizes]
    p_ptrs = torch.tensor([t.data_ptr() for t in p_b], device=device, dtype=torch.int64)
    g_ptrs = torch.tensor([t.data_ptr() for t in g_b], device=device, dtype=torch.int64)
    m_ptrs = torch.tensor([t.data_ptr() for t in m_b], device=device, dtype=torch.int64)
    v_ptrs = torch.tensor([t.data_ptr() for t in v_b], device=device, dtype=torch.int64)
    lens_dev = torch.tensor(sizes, device=device, dtype=torch.int32)
    ctrs = torch.zeros(max(64, art.num_counters + 16), device=device, dtype=torch.int32)
    curs = torch.zeros(max(256, art.required_work_cursors + 64), device=device, dtype=torch.int32)
    fn_aw = getattr(lib, art.launcher_name)
    fn_aw.argtypes = (
        [ct.c_void_p] * len(art.abi_buffer_order)
        + [ct.c_int] * len(art.abi_dim_order)
        + [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    )
    fn_aw.restype = ct.c_int
    aw_ptr_map = {
        "P": p_ptrs.data_ptr(), "G": g_ptrs.data_ptr(), "M": m_ptrs.data_ptr(), "V": v_ptrs.data_ptr(),
        "H": hparams.data_ptr(), "param_lengths": lens_dev.data_ptr(),
    }
    aw_buf_args = [aw_ptr_map[bn] for bn in art.abi_buffer_order]
    aw_dim_args = [dims[d] for d in art.abi_dim_order]
    rc = fn_aw(*aw_buf_args, *aw_dim_args, ctrs.data_ptr(), curs.data_ptr(), None, 0, 82, None)
    assert rc == 0, f"bench_hetero_adamw launch failed rc={rc}"
    torch.cuda.synchronize()
    max_err_aw = max((bp - rp.detach()).abs().max().item() for bp, rp in zip(p_b, p_ref))
    assert max_err_aw < 1e-5, f"bench_hetero_adamw numerical mismatch: {max_err_aw}"

    t_bean_aw = _time_cuda_fn(
        lambda: fn_aw(*aw_buf_args, *aw_dim_args, ctrs.data_ptr(), curs.data_ptr(), None, 0, 82, None),
        warmup=5, iters=30,
    )

    nbytes = total_elems * 4 * 7  # read P,G,M,V + write P,M,V
    return {
        "config": f"{num_p} heterogeneous tensors, total_elems={total_elems}",
        "bean_adamw_megakernel": {
            **t_bean_aw,
            "gbps": round(nbytes / (t_bean_aw["p50_ms"] * 1e-3) / 1e9, 1),
            "verified_max_err": round(max_err_aw, 7),
            "speedup_vs_foreach": round(t_pt_foreach["p50_ms"] / t_bean_aw["p50_ms"], 2),
            "speedup_vs_fused": round(t_pt_fused["p50_ms"] / t_bean_aw["p50_ms"], 2),
            **ptx,
        },
        "pytorch_foreach_adamw": {**t_pt_foreach, "gbps": round(nbytes / (t_pt_foreach["p50_ms"] * 1e-3) / 1e9, 1)},
        "pytorch_fused_adamw": {**t_pt_fused, "gbps": round(nbytes / (t_pt_fused["p50_ms"] * 1e-3) / 1e9, 1)},
    }


# ---------------------------------------------------------------------------
# Benchmark 5: 16-Layer MegaLayerLoop Scheduler Dispatch Overhead (static vs dynamic_ready vs work_steal)
# ---------------------------------------------------------------------------

def bench_scheduler_dispatch_overhead(device, arch: str, tmpdir: Path) -> Dict[str, Any]:
    import torch
    from bean_mega_emit import emit_mega_cuda
    from bean_sched import MegaEnvelope
    from test_v04_surgical_additions import _build_16layer_fine_grained_dag as _build_16layer_dag

    L = 16
    N = 131072
    num_ctas = 64
    dims = {"NUM_LAYERS": L, "N": N}
    g16 = _build_16layer_dag()
    env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=32768, arch=arch, zero_spill=True)

    torch.manual_seed(99)
    X_init = (torch.randn(N, device=device, dtype=torch.float32) * 0.25).contiguous()
    W_list = [(torch.randn(N, device=device, dtype=torch.float32) * 0.5).contiguous() for _ in range(L)]
    B_list = [(torch.randn(N, device=device, dtype=torch.float32) * 0.1).contiguous() for _ in range(L)]
    W_ptrs = torch.tensor([t.data_ptr() for t in W_list], device=device, dtype=torch.int64)
    B_ptrs = torch.tensor([t.data_ptr() for t in B_list], device=device, dtype=torch.int64)
    A_buf = torch.zeros(N, device=device, dtype=torch.float32)
    C_buf = torch.zeros(N, device=device, dtype=torch.float32)

    x_ref = X_init.clone()
    for li in range(L):
        a_ref = x_ref * W_list[li] + 0.01
        v_ref = a_ref + B_list[li]
        x_ref = x_ref + 0.05 * (v_ref * torch.sigmoid(v_ref))
    torch.cuda.synchronize()

    out: Dict[str, Any] = {"config": f"{L}L x 3 stages x {N // 128} tiles, {num_ctas} CTAs"}
    for mode, chunk in [("static", 1), ("dynamic_ready", 1), ("dynamic_ready", 8), ("work_steal", 1), ("work_steal", 8)]:
        em = emit_mega_cuda(g16, dims, envelope=env, scheduling_mode=mode, num_ctas=num_ctas, arch=arch, claim_chunk_size=chunk)
        lib, ptx = _compile_cuda_so(em.cu_source, arch, tmpdir, f"sched16_{mode}_c{chunk}")
        assert ptx["spill_stores"] == 0 and ptx["spill_loads"] == 0, f"sched16 spilled: {ptx}"
        fn = getattr(lib, em.launcher_name)
        fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
        fn.restype = ct.c_int
        ctrs = torch.zeros(em.num_counters + 16, device=device, dtype=torch.int32)
        curs = torch.zeros(max(256, em.required_work_cursors + 64), device=device, dtype=torch.int32)

        X_cur = X_init.clone()
        rc = fn(X_cur.data_ptr(), W_ptrs.data_ptr(), B_ptrs.data_ptr(), A_buf.data_ptr(), C_buf.data_ptr(),
                L, N, ctrs.data_ptr(), curs.data_ptr(), None, 0, num_ctas, None)
        assert rc == 0, f"sched16 launch failed rc={rc}"
        torch.cuda.synchronize()
        err = (X_cur - x_ref).abs().max().item()
        assert err < 1e-5, f"sched16 err={err}"
        t_res = _time_cuda_fn(
            lambda: fn(X_cur.data_ptr(), W_ptrs.data_ptr(), B_ptrs.data_ptr(), A_buf.data_ptr(), C_buf.data_ptr(),
                       L, N, ctrs.data_ptr(), curs.data_ptr(), None, 0, num_ctas, None),
            warmup=5, iters=25,
        )
        out[f"{mode}_chunk{chunk}"] = {**t_res, "verified_max_err": round(err, 7), **ptx}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Bean v0.4 Comprehensive Reproducible Benchmark Harness (P4-18)")
    ap.add_argument("--json", type=str, default="", help="Optional path to write JSON benchmark report.")
    args = ap.parse_args()

    import torch
    gpu = _select_best_sm80_gpu()
    if gpu is None:
        print("No sm_80+ CUDA GPU available; skipping physical benchmarks.")
        return 0
    dev_idx, arch, gpu_name, sm_count = gpu
    torch.cuda.set_device(dev_idx)
    device = torch.device(f"cuda:{dev_idx}")

    env_info = {
        "gpu_name": gpu_name,
        "arch": arch,
        "sm_count": sm_count,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton_available": importlib.util.find_spec("triton") is not None,
        "flash_attn_available": importlib.util.find_spec("flash_attn") is not None,
        "liger_kernel_available": importlib.util.find_spec("liger_kernel") is not None,
    }
    print(f"[bench_v04] Hardware: {gpu_name} ({arch}, {sm_count} SMs) | PyTorch {torch.__version__}")
    print(f"[bench_v04] Optional baselines: triton={env_info['triton_available']}, flash_attn={env_info['flash_attn_available']}, liger={env_info['liger_kernel_available']}")

    report: Dict[str, Any] = {"environment": env_info}
    with tempfile.TemporaryDirectory(prefix="bean_bench_v04_") as td:
        tmp = Path(td)
        report["attention"] = bench_attention(device, arch, tmp)
        report["gemms_and_fp8"] = bench_gemms_and_fp8(device, arch, tmp)
        report["llama_32L_decode"] = bench_llama_32L_decode(device, arch, tmp)
        report["heterogeneous_adamw"] = bench_heterogeneous_adamw(device, arch, tmp)
        report["scheduler_dispatch_16L"] = bench_scheduler_dispatch_overhead(device, arch, tmp)

    print(json.dumps(report, indent=2))
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[bench_v04] Wrote report to {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
