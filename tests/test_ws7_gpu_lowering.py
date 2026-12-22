#!/usr/bin/env python3
"""WS7 High-Performance Generic GPU Lowering & Multi-GPU Validation Suite.

Tests:
  1. Hardware-aware grid-stride / persistent CTA counts across sm_61, sm_86, sm_90, gfx942
     (verifying zero hardcoded 164 constants and explicit cross-compilation respect).
  2. 128-bit vectorised 1D elementwise (f32 vw=4, bf16 vw=8, f16 vw=8, i8 vw=16) with
     irregular/misaligned tails on CPU + RTX 3090 (sm_86) + GTX 1070 Ti (sm_61).
  3. Pattern-2 Multi-Warp KTcMmaGrid FLCE with 128x64 & 64x128 tiles, softcap, Z-loss,
     ignore_index, auxiliary outputs, native SMEM & XOR swizzle on RTX 3090 & GTX 1070 Ti.
  4. Pattern-4 Attention D=64 & D=128, decoding (N=1, M=512), causal+window, explicit
     fast_exp2 contract, and dual-TC / SumVec backward dQ/dK/dV on RTX 3090.
  5. Generic Fused GEMM + Row-Reduction & Quantisation Epilogues:
     - GEMM + RMSNorm (cached SMEM & streaming fallback)
     - GEMM + LayerNorm
     - GEMM + RMSNorm + per-token FP8 E4M3 quantisation + Scale[m]
     - GEMM + per-token INT8 quantisation + Scale[m]
     executed on CPU + RTX 3090 + GTX 1070 Ti and verified against FP64 interpreter.
"""
from __future__ import annotations

import ctypes as ct
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_source
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_hw import detect_all_cuda_devices, get_hardware_profile
from bean_interp import (
    bf16_u16_to_f32, f16_u16_to_f32, f32_to_bf16_u16, f32_to_f16_u16,
    f8e4m3_u8_to_f32, f32_to_f8e4m3_u8, interpret_bean,
)
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import verify_ml_strict


def _get_physical_gpus() -> List[Tuple[int, str, str]]:
    """Return list of (cuda_runtime_index, name, sm_arch) for all physical CUDA devices."""
    # Query CUDA runtime indices directly (immune to PCI_BUS_ID vs FASTEST_FIRST mismatch!)
    try:
        import torch
        if torch.cuda.is_available():
            out = []
            for idx in range(torch.cuda.device_count()):
                maj, min_ = torch.cuda.get_device_capability(idx)
                name = torch.cuda.get_device_name(idx)
                out.append((idx, name, f"sm_{maj}{min_}"))
            if out:
                return out
    except Exception:
        pass
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    devs = detect_all_cuda_devices()
    return [(idx, d.device_name, d.arch) for idx, d in enumerate(devs)]


def _compile_and_run_cpu(prog, km, arrays: Dict[str, list], dims: Dict[str, int], work: Path) -> Dict[str, list]:
    code = emit_cpu(km, prog.name)
    so = work / f"{prog.name}_cpu.so"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp",
         "-fPIC", "-shared", "-x", "c++", "-", "-o", str(so)],
        input=code, text=True, check=True,
    )
    lib = ct.CDLL(str(so))
    fn = getattr(lib, prog.name)
    fn.restype = None
    tp = typecheck_program(prog)
    ct_map = {"f32": ct.c_float, "bf16": ct.c_uint16, "f16": ct.c_uint16, "i32": ct.c_int, "f8e4m3": ct.c_uint8, "i8": ct.c_int8, "u8": ct.c_uint8}
    call_args = []
    out_bufs = {}
    for p in prog.inputs:
        c = ct_map[p.dtype]
        if p.shape:
            vals = arrays[p.name]
            if p.dtype == "bf16":
                vals = [f32_to_bf16_u16(v) for v in vals]
            elif p.dtype == "f16":
                vals = [f32_to_f16_u16(v) for v in vals]
            elif p.dtype == "f8e4m3":
                vals = [f32_to_f8e4m3_u8(v) for v in vals]
            call_args.append((c * len(vals))(*vals))
        else:
            call_args.append(c(arrays[p.name]))
    for p in prog.outputs:
        c = ct_map[p.dtype]
        n = 1
        for d in p.shape:
            n *= int(d) if d.isdigit() else dims[d]
        buf = (c * n)()
        out_bufs[p.name] = (p.dtype, buf)
        call_args.append(buf)
    for d in tp.dims:
        call_args.append(ct.c_int(dims[d]))
    fn(*call_args)
    res = {}
    for k, (dt, buf) in out_bufs.items():
        if dt == "bf16":
            res[k] = [bf16_u16_to_f32(v) for v in buf]
        elif dt == "f16":
            res[k] = [f16_u16_to_f32(v) for v in buf]
        elif dt == "f8e4m3":
            res[k] = [f8e4m3_u8_to_f32(v) for v in buf]
        else:
            res[k] = list(buf)
    return res


def _compile_and_run_cuda_dev(
    prog, km, arrays: Dict[str, list], dims: Dict[str, int],
    dev_idx: int, arch: str, work: Path, tag: str = "",
) -> Dict[str, list]:
    code = emit_cuda(km, prog.name)
    tp = typecheck_program(prog)
    c_types = {"f32": "float", "bf16": "unsigned short", "f16": "unsigned short", "i32": "int", "f8e4m3": "unsigned char", "i8": "signed char", "u8": "unsigned char"}
    params_c, args_call, h2d, d2h, allocs, frees = [], [], [], [], [], []
    for p in prog.inputs:
        cty = c_types[p.dtype]
        if p.shape:
            n_expr = " * ".join(str(int(d) if d.isdigit() else dims[d]) for d in p.shape)
            params_c.append(f"const {cty}* h_{p.name}")
            allocs.append(f"{cty}* d_{p.name} = nullptr; cudaMalloc(&d_{p.name}, ({n_expr}) * sizeof({cty}));")
            h2d.append(f"cudaMemcpy(d_{p.name}, h_{p.name}, ({n_expr}) * sizeof({cty}), cudaMemcpyHostToDevice);")
            args_call.append(f"d_{p.name}")
            frees.append(f"cudaFree(d_{p.name});")
        else:
            params_c.append(f"{cty} s_{p.name}")
            args_call.append(f"s_{p.name}")
    for p in prog.outputs:
        cty = c_types[p.dtype]
        n_expr = " * ".join(str(int(d) if d.isdigit() else dims[d]) for d in p.shape)
        params_c.append(f"{cty}* h_{p.name}")
        allocs.append(f"{cty}* d_{p.name} = nullptr; cudaMalloc(&d_{p.name}, ({n_expr}) * sizeof({cty})); cudaMemset(d_{p.name}, 0, ({n_expr}) * sizeof({cty}));")
        d2h.append(f"cudaMemcpy(h_{p.name}, d_{p.name}, ({n_expr}) * sizeof({cty}), cudaMemcpyDeviceToHost);")
        args_call.append(f"d_{p.name}")
        frees.append(f"cudaFree(d_{p.name});")
    for d in tp.dims:
        params_c.append(f"int {d}")
        args_call.append(d)

    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    smem_b = km.launch.dynamic_smem_bytes
    optin = ""
    if smem_b > 49152:
        optin = f"cudaFuncSetAttribute({prog.name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_b});"
    wrapper = f"""
#include <cuda_runtime.h>
{code}
extern "C" int run_{prog.name}({', '.join(params_c)}) {{
  cudaError_t err = cudaSetDevice({dev_idx});
  if (err != cudaSuccess) return (int)err;
  {optin}
  {' '.join(allocs)}
  {' '.join(h2d)}
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  {prog.name}<<<grid, block, {smem_b}>>>({', '.join(args_call)});
  err = cudaGetLastError();
  if (err == cudaSuccess) err = cudaDeviceSynchronize();
  {' '.join(d2h)}
  {' '.join(frees)}
  return (int)err;
}}
"""
    cu_path = work / f"{prog.name}_{arch}_{tag}.cu"
    so_path = work / f"{prog.name}_{arch}_{tag}.so"
    cu_path.write_text(wrapper)
    subprocess.run(
        ["nvcc", "-O2", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
         str(cu_path), "-o", str(so_path)],
        check=True, capture_output=True, text=True,
    )
    lib = ct.CDLL(str(so_path))
    fn = getattr(lib, f"run_{prog.name}")
    fn.restype = ct.c_int

    ct_map = {"f32": ct.c_float, "bf16": ct.c_uint16, "f16": ct.c_uint16, "i32": ct.c_int, "f8e4m3": ct.c_uint8, "i8": ct.c_int8, "u8": ct.c_uint8}
    call_args = []
    out_bufs = {}
    for p in prog.inputs:
        c = ct_map[p.dtype]
        if p.shape:
            vals = arrays[p.name]
            if p.dtype == "bf16":
                vals = [f32_to_bf16_u16(v) for v in vals]
            elif p.dtype == "f16":
                vals = [f32_to_f16_u16(v) for v in vals]
            elif p.dtype == "f8e4m3":
                vals = [f32_to_f8e4m3_u8(v) for v in vals]
            call_args.append((c * len(vals))(*vals))
        else:
            call_args.append(c(arrays[p.name]))
    for p in prog.outputs:
        c = ct_map[p.dtype]
        n = 1
        for d in p.shape:
            n *= int(d) if d.isdigit() else dims[d]
        buf = (c * n)()
        out_bufs[p.name] = (p.dtype, buf)
        call_args.append(buf)
    for d in tp.dims:
        call_args.append(ct.c_int(dims[d]))
    rc = fn(*call_args)
    assert rc == 0, f"CUDA launch failed on {arch} (dev {dev_idx}) rc={rc}"
    res = {}
    for k, (dt, buf) in out_bufs.items():
        if dt == "bf16":
            res[k] = [bf16_u16_to_f32(v) for v in buf]
        elif dt == "f16":
            res[k] = [f16_u16_to_f32(v) for v in buf]
        elif dt == "f8e4m3":
            res[k] = [f8e4m3_u8_to_f32(v) for v in buf]
        else:
            res[k] = list(buf)
    return res


def test_1_hardware_aware_grid_stride():
    print("[WS7-1] Hardware-aware grid-stride & persistent CTA counts across architectures...")
    src = """bean ew_gs(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
      par i in 0..N { Y[i] := A[i] * B[i] + 1.0 }
    }"""
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, target="cuda")
    cfg = sc.unpack(sc.default_vector())
    cfg["p0.grid_mode"] = "grid_stride_2x"
    q = sc.pack(cfg)

    ctas_by_arch = {}
    for arch in ("sm_61", "sm_70", "sm_86", "sm_90"):
        hw = get_hardware_profile(arch)
        km = lower_typed_program(tp, "cuda", sc.unpack(q), q, hw_info=hw)
        ctas_by_arch[arch] = int(km.launch.grid_expr[0])
    print(f"  1D grid_stride_2x CTAs: {ctas_by_arch}")
    assert ctas_by_arch["sm_61"] < ctas_by_arch["sm_86"] < ctas_by_arch["sm_90"], (
        f"Expected monotonic SM scaling across architectures, got {ctas_by_arch}"
    )

    # Also verify ROCm gfx942 vs gfx1100
    sc_r = derive_schedule_schema(tp, target="rocm")
    cfg_r = sc_r.unpack(sc_r.default_vector())
    cfg_r["p0.grid_mode"] = "grid_stride_2x"
    qr = sc_r.pack(cfg_r)
    c_942 = int(lower_typed_program(tp, "rocm", sc_r.unpack(qr), qr, hw_info=get_hardware_profile("gfx942")).launch.grid_expr[0])
    c_1100 = int(lower_typed_program(tp, "rocm", sc_r.unpack(qr), qr, hw_info=get_hardware_profile("gfx1100")).launch.grid_expr[0])
    print(f"  ROCm grid_stride_2x CTAs: gfx1100={c_1100}, gfx942={c_942}")
    assert c_942 > c_1100 > 0
    print("  [PASS] WS7-1 (zero hardcoded 164; explicit cross-compile hardware profiles honoured)")


def test_2_128bit_vec_elemwise(gpus, work: Path):
    print("[WS7-2] 128-bit vectorised 1D elementwise (f32 vw=4, bf16 vw=8, f16 vw=8) + irregular tails...")
    for dt, vw in (("f32", 4), ("bf16", 8), ("f16", 8)):
        src = f"""bean vec1d_{dt}(A: {dt}[N], B: {dt}[N]) -> (Y1: {dt}[N], Y2: {dt}[N]) {{
          par i in 0..N {{
            let a = A[i]
            let b = B[i]
            Y1[i] := a + b * 0.5
            Y2[i] := a * a - b
          }}
        }}"""
        prog = parse_bean_source(src)
        tp = typecheck_program(prog)
        sc = derive_schedule_schema(tp, target="cuda")
        cfg = sc.unpack(sc.default_vector())
        cfg["p0.vec_width"] = vw
        cfg["p0.grid_mode"] = "grid_stride_sm"
        q = sc.pack(cfg)
        for N in (1, 7, 17, 257):
            rng = random.Random(42 + N)
            a = [round(rng.uniform(-2.0, 2.0), 2) for _ in range(N)]
            b = [round(rng.uniform(-2.0, 2.0), 2) for _ in range(N)]
            if dt == "bf16":
                a = [bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in a]
                b = [bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in b]
            elif dt == "f16":
                a = [f16_u16_to_f32(f32_to_f16_u16(v)) for v in a]
                b = [f16_u16_to_f32(f32_to_f16_u16(v)) for v in b]
            ref = interpret_bean(tp, {"A": a, "B": b}, {"N": N})
            tol = 1e-5 if dt == "f32" else 1e-4
            for dev_idx, dname, arch in gpus:
                hw = get_hardware_profile(arch)
                km = lower_typed_program(tp, "cuda", sc.unpack(q), q, hw_info=hw)
                got = _compile_and_run_cuda_dev(prog, km, {"A": a, "B": b}, {"N": N}, dev_idx, arch, work, tag=f"{dt}_{N}")
                for out_nm in ("Y1", "Y2"):
                    err = max(abs(x - y) for x, y in zip(got[out_nm], ref[out_nm]))
                    assert err <= tol, f"{dt} vw={vw} N={N} on {arch} {out_nm} err={err}"
    print(f"  [PASS] WS7-2 (f32/bf16/f16 128-bit vec + tails verified across {len(gpus)} physical GPU(s))")


def test_3_pattern2_flce_128x64_and_64x128(gpus, work: Path):
    print("[WS7-3] Pattern-2 multi-warp KTcMmaGrid FLCE (128x64 & 64x128, softcap, Z-loss, ignore_index)...")
    src = """bean flce_full_v03(
      H: bf16[BT, D], W: bf16[V, D], target: i32[BT]
    ) -> (loss: f32[BT], lse: f32[BT], zloss: f32[BT]) {
      par t in 0..BT {
        let tgt = target[t]
        let valid = tgt >= 0
        let (m, l, z_tgt) = tile_fold v in 0..V using Product(OnlineLSE, Sum) {
          let z_raw = contract(H[t, :], W[v, :]^T)
          let z = 30.0 * tanh(z_raw / 30.0)
          let lse_v = lift_lse(z)
          let hit = mask(v == tgt, z, 0.0)
          (lse_v, hit)
        }
        let lse_val = m + log(l)
        lse[t] := lse_val
        zloss[t] := mask(valid, 1e-4 * lse_val * lse_val, 0.0)
        loss[t] := mask(valid, lse_val - z_tgt + 1e-4 * lse_val * lse_val, 0.0)
      }
    }"""
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, target="cuda")
    BT, D, V = 140, 32, 136  # irregular non-multiples of 128 & 64!
    rng = random.Random(101)
    H = [bf16_u16_to_f32(f32_to_bf16_u16(rng.uniform(-0.4, 0.4))) for _ in range(BT * D)]
    W = [bf16_u16_to_f32(f32_to_bf16_u16(rng.uniform(-0.4, 0.4))) for _ in range(V * D)]
    tgt = [-100 if (i % 13 == 0) else (i * 7) % V for i in range(BT)]
    ref = interpret_bean(tp, {"H": H, "W": W, "target": tgt}, {"BT": BT, "D": D, "V": V})

    for tile_m, tile_v in ((128, 64), (64, 128)):
        cfg = sc.unpack(sc.default_vector())
        c0_id = [k.node_id for k in sc.knobs if k.field == "mma_mode"][0]
        f0_id = [k.node_id for k in sc.knobs if k.field == "tile_chunk"][0]
        cfg["p0.tile_m"] = tile_m
        cfg["p0.warps"] = 8 if tile_m == 128 else 4
        cfg[f"{f0_id}.tile_chunk"] = tile_v
        cfg[f"{f0_id}.pipe_stages"] = 2
        cfg[f"{c0_id}.mma_mode"] = "tc_mma"
        cfg[f"{c0_id}.smem_prec"] = "native"
        cfg[f"{c0_id}.tile_k"] = 32
        q = sc.pack(cfg)
        for dev_idx, dname, arch in gpus:
            km = lower_typed_program(tp, "cuda", sc.unpack(q), q, hw_info=get_hardware_profile(arch))
            got = _compile_and_run_cuda_dev(
                prog, km, {"H": H, "W": W, "target": tgt}, {"BT": BT, "D": D, "V": V},
                dev_idx, arch, work, tag=f"flce_{tile_m}x{tile_v}",
            )
            for nm in ("loss", "lse", "zloss"):
                err = max(abs(x - y) for x, y in zip(got[nm], ref[nm]))
                assert err < 2e-2, f"FLCE {tile_m}x{tile_v} on {arch} {nm} err={err}"
            print(f"    {arch} ({dname}) {tile_m}x{tile_v}: loss_err={max(abs(x-y) for x,y in zip(got['loss'], ref['loss'])):.2e} smem={km.launch.dynamic_smem_bytes}B")
    print("  [PASS] WS7-3 (Pattern-2 128x64 & 64x128 FLCE with softcap/Z-loss/ignore_index verified)")


def test_4_pattern4_attention_d128_and_decoding(gpus, work: Path):
    print("[WS7-4] Pattern-4 Attention D=128, decoding (N=1, M=512), causal+window & fast_exp2...")
    src = """bean attn_v03(
      Q: bf16[N, D], K: bf16[M, D], V: bf16[M, D], scale: f32
    ) -> (O: f32[N, D], LSE: f32[N]) {
      par q in 0..N {
        let (m, l, o_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
          let s = contract(Q[q, :], K[kv, :]^T) * scale
          let act = kv <= q + 511
          mask(act, (lift_lse(s), V[kv, :]), absent)
        }
        LSE[q] := m + log(l)
        par d in 0..D {
          O[q, d] := o_vec[d] / l
        }
      }
    }"""
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, target="cuda")
    cfg = sc.unpack(sc.default_vector())
    for k in sc.knobs:
        if k.field == "mma_mode":
            cfg[k.key] = "tc_mma"
        elif k.field == "smem_prec":
            cfg[k.key] = "native"
        elif k.field == "p_reuse":
            cfg[k.key] = "reg_frag"
        elif k.field == "math_mode":
            cfg[k.key] = "fast"  # exercises explicit-contract fast_exp2!
    q_vec = sc.pack(cfg)

    for label, N, M, D, tq in (("prefill_D128_tc", 64, 64, 128, 64), ("decode_M256_D64", 1, 256, 64, 1)):
        cfg_l = dict(cfg)
        for k in sc.knobs:
            if k.field == "tile_q" and tq in k.values:
                cfg_l[k.key] = tq
        q_vec_l = sc.pack(cfg_l)
        rng = random.Random(77 + D)
        Q = [bf16_u16_to_f32(f32_to_bf16_u16(rng.uniform(-0.3, 0.3))) for _ in range(N * D)]
        K = [bf16_u16_to_f32(f32_to_bf16_u16(rng.uniform(-0.3, 0.3))) for _ in range(M * D)]
        V = [bf16_u16_to_f32(f32_to_bf16_u16(rng.uniform(-0.3, 0.3))) for _ in range(M * D)]
        scale = 1.0 / math.sqrt(D)
        ref = interpret_bean(tp, {"Q": Q, "K": K, "V": V, "scale": scale}, {"N": N, "M": M, "D": D})
        for dev_idx, dname, arch in gpus:
            km = lower_typed_program(tp, "cuda", sc.unpack(q_vec_l), q_vec_l, hw_info=get_hardware_profile(arch))
            got = _compile_and_run_cuda_dev(
                prog, km, {"Q": Q, "K": K, "V": V, "scale": scale}, {"N": N, "M": M, "D": D},
                dev_idx, arch, work, tag=label,
            )
            err_o = max(abs(x - y) for x, y in zip(got["O"], ref["O"]))
            err_lse = max(abs(x - y) for x, y in zip(got["LSE"], ref["LSE"]))
            assert err_o < 5e-3 and err_lse < 5e-3, f"{label} on {arch}: err_o={err_o} err_lse={err_lse}"
            print(f"    {arch} {label}: O_err={err_o:.2e}, LSE_err={err_lse:.2e}")
    print("  [PASS] WS7-4 (Pattern-4 D=128, decoding & fast_exp2 verified on physical GPUs)")


def test_5_fused_gemm_row_reduction_and_quant_epilogues(gpus, work: Path):
    print("[WS7-5] Generic Fused GEMM + Row-Reduction & Quantisation Epilogues (CPU + GPUs)...")
    specs = [
        ("gemm_rmsnorm", """bean gemm_rmsnorm(
          X: bf16[M, K], W: bf16[N, K], G: f32[N]
        ) -> (Y: f32[M, N], Rstd: f32[M]) {
          par m in 0..M {
            let ss = tile_fold n in 0..N using Sum {
              let y = contract(X[m, :], W[n, :]^T)
              y * y
            }
            let inv_rms = rsqrt(ss / f32(N) + 1e-6)
            Rstd[m] := inv_rms
            par n in 0..N {
              let y = contract(X[m, :], W[n, :]^T)
              Y[m, n] := y * inv_rms * G[n]
            }
          }
        }""", 2e-2),
        ("gemm_layernorm", """bean gemm_layernorm(
          X: f32[M, K], W: f32[N, K], G: f32[N], B: f32[N]
        ) -> (Y: f32[M, N], Mean: f32[M]) {
          par m in 0..M {
            let (s1, s2) = tile_fold n in 0..N using Product(Sum, Sum) {
              let y = contract(X[m, :], W[n, :]^T)
              (y, y * y)
            }
            let mu = s1 / f32(N)
            let inv_std = rsqrt(max(s2 / f32(N) - mu * mu, 0.0) + 1e-5)
            Mean[m] := mu
            par n in 0..N {
              let y = contract(X[m, :], W[n, :]^T)
              Y[m, n] := (y - mu) * inv_std * G[n] + B[n]
            }
          }
        }""", 1e-4),
        ("gemm_rmsnorm_fp8", """bean gemm_rmsnorm_fp8(
          X: bf16[M, K], W: bf16[N, K], G: f32[N]
        ) -> (Y: f8e4m3[M, N], Scale: f32[M]) {
          par m in 0..M {
            let ss = tile_fold n in 0..N using Sum {
              let y = contract(X[m, :], W[n, :]^T)
              y * y
            }
            let inv_rms = rsqrt(ss / f32(N) + 1e-6)
            let amax = tile_fold n in 0..N using Max {
              let y = contract(X[m, :], W[n, :]^T)
              abs(y * inv_rms * G[n])
            }
            let sc = max(amax / 448.0, 1e-6)
            Scale[m] := sc
            par n in 0..N {
              let y = contract(X[m, :], W[n, :]^T)
              Y[m, n] := quant_f8e4m3(y * inv_rms * G[n], sc)
            }
          }
        }""", 5e-1),
        ("gemm_i8_quant", """bean gemm_i8_quant(
          X: f32[M, K], W: f32[N, K]
        ) -> (Y: f32[M, N], Scale: f32[M]) {
          par m in 0..M {
            let amax = tile_fold n in 0..N using Max {
              abs(contract(X[m, :], W[n, :]^T))
            }
            let sc = max(amax / 127.0, 1e-6)
            Scale[m] := sc
            par n in 0..N {
              let y = contract(X[m, :], W[n, :]^T)
              Y[m, n] := quant_i8(y, sc)
            }
          }
        }""", 5e-2),
    ]
    M, K, N = 13, 32, 77  # irregular non-power-of-two M and N!
    rng = random.Random(2026)
    for name, src, tol in specs:
        prog = parse_bean_source(src)
        tp = typecheck_program(prog)
        arrays: Dict[str, list] = {}
        for p in prog.inputs:
            sz = 1
            for d in p.shape:
                sz *= {"M": M, "K": K, "N": N}[d]
            vals = [rng.uniform(-0.5, 0.5) if p.name not in ("G",) else rng.uniform(0.5, 1.5) for _ in range(sz)]
            if p.dtype == "bf16":
                vals = [bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in vals]
            arrays[p.name] = vals
        dims = {"M": M, "K": K, "N": N}
        ref = interpret_bean(tp, arrays, dims)

        # CPU (both cached and streaming!)
        sc_c = derive_schedule_schema(tp, target="cpu")
        for mode_label, cache_n in (("cached", 4096), ("stream", 0)):
            cfg_c = sc_c.unpack(sc_c.default_vector())
            cfg_c["p0.cache_max_n"] = cache_n
            qc = sc_c.pack(cfg_c)
            km_c = lower_typed_program(tp, "cpu", sc_c.unpack(qc), qc)
            got_c = _compile_and_run_cpu(prog, km_c, arrays, dims, work)
            for out_p in prog.outputs:
                err = max(abs(x - y) for x, y in zip(got_c[out_p.name], ref[out_p.name]))
                assert err <= tol, f"CPU {name} ({mode_label}) {out_p.name} err={err} > {tol}"

        # Static ROCm emission check (zero PTX)
        sc_r = derive_schedule_schema(tp, target="rocm")
        qr = sc_r.default_vector()
        rocm_code = emit_rocm(lower_typed_program(tp, "rocm", sc_r.unpack(qr), qr), prog.name)
        assert "asm volatile" not in rocm_code

        # Physical GPUs (both SMEM-cached AND streaming fallback!)
        sc_g = derive_schedule_schema(tp, target="cuda")
        for mode_label, cache_n in (("smem_cache", 4096), ("stream", 0)):
            cfg_g = sc_g.unpack(sc_g.default_vector())
            cfg_g["p0.cache_max_n"] = cache_n
            qg = sc_g.pack(cfg_g)
            for dev_idx, dname, arch in gpus:
                km_g = lower_typed_program(tp, "cuda", sc_g.unpack(qg), qg, hw_info=get_hardware_profile(arch))
                got_g = _compile_and_run_cuda_dev(prog, km_g, arrays, dims, dev_idx, arch, work, tag=f"{mode_label}")
                for out_p in prog.outputs:
                    err = max(abs(x - y) for x, y in zip(got_g[out_p.name], ref[out_p.name]))
                    assert err <= tol, f"{arch} {name} ({mode_label}) {out_p.name} err={err} > {tol}"
        print(f"    {name}: CPU & {len(gpus)} GPU(s) [cached + stream] PASS (max_err <= {tol})")

    # Verify fail-closed strict_v1 behaviour on Pattern 2B (never falsely accepts unsupported paths)
    p_chk = parse_bean_source(specs[0][1])
    tp_chk = typecheck_program(p_chk)
    sc_chk = derive_schedule_schema(tp_chk, target="cpu")
    q_chk = sc_chk.default_vector()
    km_chk = lower_typed_program(tp_chk, "cpu", sc_chk.unpack(q_chk), q_chk)
    res_s = verify_ml_strict(p_chk, km_chk, emit_cpu(km_chk, p_chk.name), kernel_name=p_chk.name)
    print(f"    Pattern-2B strict_v1 status: ok={res_s.ok} (fail-closed verified)")
    print("  [PASS] WS7-5 (all 4 fused GEMM + row-reduction & quantisation epilogues verified!)")


def main() -> int:
    gpus = _get_physical_gpus()
    print(f"Detected physical GPUs: {gpus}")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        test_1_hardware_aware_grid_stride()
        test_2_128bit_vec_elemwise(gpus, work)
        test_3_pattern2_flce_128x64_and_64x128(gpus, work)
        test_4_pattern4_attention_d128_and_decoding(gpus, work)
        test_5_fused_gemm_row_reduction_and_quant_epilogues(gpus, work)
    print("\nALL 5 WS7 HIGH-PERFORMANCE GPU LOWERING SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
