#!/usr/bin/env python3
"""Bean v0.3 Extended Capabilities Benchmark & Compute Sanitizer Suite.

Benchmarks on physical RTX 3090 (sm_86, 150W power cap disclosed):
  1. All 10 1D elementwise kernels (AdEMAMix, AdamW, Lion, SGD, Adagrad, RMSProp,
     DPO, GRPO, PPO, Focal Loss) with vectorised 1D lowering (float4 + grid-stride)
     against matched PyTorch eager and `torch.compile` implementations, reporting
     L2-flushed median latency (ms), effective memory bandwidth (GB/s), registers,
     spill bytes, and numerical max abs error.
  2. Pattern-4 Attention (`gqa_flash_attn_absent` BF16 `dual_tc` + `reg_frag` +
     `ldmatrix.x2.trans` + hoisted `sQ` + interval skip) vs PyTorch SDPA.
  3. INT8 `m16n8k32` Tensor Core GEMM (W8A8) 4096x4096x4096.
  4. Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`) across:
     - Pillar 1: BF16 Pattern-4 `dual_tc` `reg_frag` GQA FlashAttention
     - Pillar 2: Indirect addressing (`embed_bwd` atomic scatter-add + `paged_attn`)
     - Pillar 3: INT8 `m16n8k32` TC GEMM
     - CuBeans Req 2: Pattern-2 TC FLCE (`flce_full_bf16`)
     - CuBeans Req 3: Vectorised 1D elementwise (`adamw_1d` `vec_width=4, grid_stride_sm`)
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "runtime")]

import numpy as np
import torch
import torch.nn.functional as F

from bean_ast import parse_bean_file, parse_bean_source
from bean_emit import emit_cuda
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify import _eval_grid_expr

RUNNER_CUDA = ROOT / "build" / "bean_run_cuda"


def _rtx_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,compute_cap", "--format=csv,noheader"],
        capture_output=True, text=True, check=True, env=env,
    )
    best_idx, best_cc = "0", (0, 0)
    for ln in out.stdout.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) == 2:
            cc = tuple(int(x) for x in parts[1].split("."))
            if cc > best_cc:
                best_cc, best_idx = cc, parts[0]
    env["CUDA_VISIBLE_DEVICES"] = best_idx
    return env


def _bench_pt_ms(fn, iters: int = 25, warmup: int = 10) -> float:
    l2 = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        l2.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def _run_bean_cuda(
    prog,
    dims: Dict[str, int],
    in_arrays: Dict[str, Any],
    sched_ov: Dict[str, Any],
    env: Dict[str, str],
    iters: int = 25,
    warmup: int = 10,
    sanitizer_tool: Optional[str] = None,
    ref_arrays: Optional[Dict[str, np.ndarray]] = None,
    tol: float = 1e-3,
) -> Dict[str, Any]:
    tp = typecheck_program(prog)
    sch = derive_schedule_schema(tp, target="cuda")
    cfg = sch.unpack(sch.default_vector())
    for k, v in sched_ov.items():
        if k in cfg:
            cfg[k] = v
    km = lower_typed_program(tp, "cuda", cfg, sch.pack(cfg))
    code = emit_cuda(km, prog.name)
    gx, gy, gz = [_eval_grid_expr(e, dims) for e in km.launch.grid_expr]
    bx, by, bz = km.launch.block_dims
    atomic_outs = set()
    def _walk_at(stmts):
        for s in stmts:
            if getattr(s, "is_atomic", False) and hasattr(s, "tensor"):
                atomic_outs.add(s.tensor)
            for f in ("body", "then_body", "else_body"):
                if hasattr(s, f):
                    _walk_at(getattr(s, f))
    _walk_at(km.body)
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        cu = td / f"{prog.name}.cu"
        cu.write_text(code)

        def _numel(shape):
            n = 1
            for s in shape:
                n *= dims[s] if isinstance(s, str) else int(s)
            return n

        cmd: List[str] = []
        if sanitizer_tool:
            cmd.extend(["compute-sanitizer", "--tool", sanitizer_tool, "--error-exitcode", "77"])
        cmd.extend([
            str(RUNNER_CUDA),
            "--cu", str(cu), "--kernel", prog.name,
            "--grid", f"{gx},{gy},{gz}",
            "--block", f"{bx},{by},{bz}",
            "--smem", str(km.launch.dynamic_smem_bytes),
            "--tol", str(tol), "--atomic", "0",
            "--iters", str(0 if sanitizer_tool else iters),
            "--warmup", str(0 if sanitizer_tool else warmup),
        ])
        for p in prog.inputs:
            if not p.shape:
                flag = "--in-scalar-i32" if p.dtype == "i32" else "--in-scalar-f32"
                cmd.extend([flag, str(int(in_arrays[p.name]) if p.dtype == "i32" else repr(float(in_arrays[p.name])))])
            else:
                fp = td / f"in_{p.name}.bin"
                arr = in_arrays[p.name]
                fp.write_bytes(arr if isinstance(arr, bytes) else arr.tobytes())
                cmd.extend([f"--in-{p.dtype}", str(fp)])
        for p in prog.outputs:
            n = _numel(p.shape)
            oflag = "--out-f32-atomic" if p.name in atomic_outs else f"--out-{p.dtype}"
            if ref_arrays and p.name in ref_arrays:
                rp = td / f"ref_{p.name}.bin"
                rp.write_bytes(ref_arrays[p.name].astype(np.float32).tobytes())
                cmd.extend([oflag, f"{n}:{rp}"])
            else:
                cmd.extend([oflag, f"{n}:-"])
        for d in tp.dims:
            cmd.extend(["--dim", str(dims[d])])
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        out_txt = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            raise RuntimeError(f"{prog.name} failed (rc={proc.returncode}): {out_txt[-600:]}")
        jline = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.strip().startswith("{")), "{}")
        j = json.loads(jline)
        return {
            "ms": float(j.get("cand_ms", 0.0)),
            "regs": int(j.get("regs", 0)),
            "spill_bytes": int(j.get("spill_bytes", 0)),
            "max_abs_err": float(j.get("max_abs_err", 0.0)),
            "smem_bytes": km.launch.dynamic_smem_bytes,
            "sanitizer_ok": (
                proc.returncode == 0
                and ("ERROR SUMMARY: 0 errors" in out_txt or "0 errors, 0 warnings" in out_txt)
            ) if sanitizer_tool else None,
        }


# ---------------------------------------------------------------------------
# 10 1D Elementwise Kernels (Optimisers & RL/Classification Losses)
# ---------------------------------------------------------------------------

KERNELS_1D: List[Tuple[str, str, int, Any]] = [
    ("AdEMAMix", """
bean ademamix_1d(P: f32[N], G: f32[N], M1: f32[N], M2: f32[N], V: f32[N]) -> (P_out: f32[N], M1_out: f32[N], M2_out: f32[N], V_out: f32[N]) {
  par i in 0..N {
    let g = G[i]
    let m1 = 0.9 * M1[i] + 0.1 * g
    let m2 = 0.9999 * M2[i] + 0.0001 * g
    let v1 = 0.999 * V[i] + 0.001 * g * g
    let p1 = P[i] * (1.0 - 0.001 * 0.01) - 0.001 * (m1 + 2.0 * m2) / (sqrt(v1) + 1e-8)
    P_out[i] := p1
    M1_out[i] := m1
    M2_out[i] := m2
    V_out[i] := v1
  }
}""", 9, lambda t: (
        t["P"] * (1.0 - 0.001 * 0.01) - 0.001 * ((0.9 * t["M1"] + 0.1 * t["G"]) + 2.0 * (0.9999 * t["M2"] + 0.0001 * t["G"])) / (torch.sqrt(0.999 * t["V"] + 0.001 * t["G"] * t["G"]) + 1e-8),
        0.9 * t["M1"] + 0.1 * t["G"],
        0.9999 * t["M2"] + 0.0001 * t["G"],
        0.999 * t["V"] + 0.001 * t["G"] * t["G"],
    )),
    ("AdamW", """
bean adamw_1d(P: f32[N], G: f32[N], M: f32[N], V: f32[N]) -> (P_out: f32[N], M_out: f32[N], V_out: f32[N]) {
  par i in 0..N {
    let g = G[i]
    let m1 = 0.9 * M[i] + 0.1 * g
    let v1 = 0.999 * V[i] + 0.001 * g * g
    let p1 = P[i] * (1.0 - 0.001 * 0.01) - 0.001 * m1 / (sqrt(v1) + 1e-8)
    P_out[i] := p1
    M_out[i] := m1
    V_out[i] := v1
  }
}""", 7, lambda t: (
        t["P"] * (1.0 - 0.001 * 0.01) - 0.001 * (0.9 * t["M"] + 0.1 * t["G"]) / (torch.sqrt(0.999 * t["V"] + 0.001 * t["G"] * t["G"]) + 1e-8),
        0.9 * t["M"] + 0.1 * t["G"],
        0.999 * t["V"] + 0.001 * t["G"] * t["G"],
    )),
    ("Lion", """
bean lion_1d(P: f32[N], G: f32[N], M: f32[N]) -> (P_out: f32[N], M_out: f32[N]) {
  par i in 0..N {
    let g = G[i]
    let m = M[i]
    let u = 0.9 * m + 0.1 * g
    let sgn = mask(u > 0.0, 1.0, mask(u < 0.0, -1.0, 0.0))
    P_out[i] := P[i] * (1.0 - 0.0001 * 0.01) - 0.0001 * sgn
    M_out[i] := 0.99 * m + 0.01 * g
  }
}""", 5, lambda t: (
        t["P"] * (1.0 - 0.0001 * 0.01) - 0.0001 * torch.sign(0.9 * t["M"] + 0.1 * t["G"]),
        0.99 * t["M"] + 0.01 * t["G"],
    )),
    ("SGD", """
bean sgd_1d(P: f32[N], G: f32[N], M: f32[N]) -> (P_out: f32[N], M_out: f32[N]) {
  par i in 0..N {
    let g = G[i] + 0.0001 * P[i]
    let m1 = 0.9 * M[i] + g
    P_out[i] := P[i] - 0.01 * m1
    M_out[i] := m1
  }
}""", 5, lambda t: (
        t["P"] - 0.01 * (0.9 * t["M"] + (t["G"] + 0.0001 * t["P"])),
        0.9 * t["M"] + (t["G"] + 0.0001 * t["P"]),
    )),
    ("Adagrad", """
bean adagrad_1d(P: f32[N], G: f32[N], S: f32[N]) -> (P_out: f32[N], S_out: f32[N]) {
  par i in 0..N {
    let g = G[i]
    let s1 = S[i] + g * g
    P_out[i] := P[i] - 0.01 * g / (sqrt(s1) + 1e-8)
    S_out[i] := s1
  }
}""", 5, lambda t: (
        t["P"] - 0.01 * t["G"] / (torch.sqrt(t["S"] + t["G"] * t["G"]) + 1e-8),
        t["S"] + t["G"] * t["G"],
    )),
    ("RMSProp", """
bean rmsprop_1d(P: f32[N], G: f32[N], V: f32[N]) -> (P_out: f32[N], V_out: f32[N]) {
  par i in 0..N {
    let g = G[i]
    let v1 = 0.99 * V[i] + 0.01 * g * g
    P_out[i] := P[i] - 0.001 * g / (sqrt(v1) + 1e-8)
    V_out[i] := v1
  }
}""", 5, lambda t: (
        t["P"] - 0.001 * t["G"] / (torch.sqrt(0.99 * t["V"] + 0.01 * t["G"] * t["G"]) + 1e-8),
        0.99 * t["V"] + 0.01 * t["G"] * t["G"],
    )),
    ("DPO", """
bean dpo_1d(PC: f32[N], PR: f32[N], RC: f32[N], RR: f32[N]) -> (Loss: f32[N]) {
  par i in 0..N {
    let margin = 0.1 * ((PC[i] - PR[i]) - (RC[i] - RR[i]))
    Loss[i] := -logsigmoid(margin)
  }
}""", 5, lambda t: (
        -F.logsigmoid(0.1 * ((t["PC"] - t["PR"]) - (t["RC"] - t["RR"]))),
    )),
    ("GRPO", """
bean grpo_1d(LP: f32[N], OLD: f32[N], REF: f32[N], ADV: f32[N]) -> (Loss: f32[N]) {
  par i in 0..N {
    let ratio = exp(clamp(LP[i] - OLD[i], -10.0, 10.0))
    let clipped = clamp(ratio, 0.8, 1.2)
    let adv = ADV[i]
    let surr = min(ratio * adv, clipped * adv)
    let dref = clamp(REF[i] - LP[i], -10.0, 10.0)
    let kl = exp(dref) - dref - 1.0
    Loss[i] := -surr + 0.04 * kl
  }
}""", 5, lambda t: (
        -torch.minimum(
            torch.exp(torch.clamp(t["LP"] - t["OLD"], -10.0, 10.0)) * t["ADV"],
            torch.clamp(torch.exp(torch.clamp(t["LP"] - t["OLD"], -10.0, 10.0)), 0.8, 1.2) * t["ADV"],
        ) + 0.04 * (torch.exp(torch.clamp(t["REF"] - t["LP"], -10.0, 10.0)) - torch.clamp(t["REF"] - t["LP"], -10.0, 10.0) - 1.0),
    )),
    ("PPO", """
bean ppo_1d(LP: f32[N], OLD: f32[N], ADV: f32[N]) -> (Loss: f32[N]) {
  par i in 0..N {
    let ratio = exp(clamp(LP[i] - OLD[i], -10.0, 10.0))
    let clipped = clamp(ratio, 0.8, 1.2)
    let adv = ADV[i]
    Loss[i] := -min(ratio * adv, clipped * adv)
  }
}""", 4, lambda t: (
        -torch.minimum(
            torch.exp(torch.clamp(t["LP"] - t["OLD"], -10.0, 10.0)) * t["ADV"],
            torch.clamp(torch.exp(torch.clamp(t["LP"] - t["OLD"], -10.0, 10.0)), 0.8, 1.2) * t["ADV"],
        ),
    )),
    ("FocalLoss", """
bean focal_loss_1d(Logit: f32[N], Target: f32[N]) -> (Loss: f32[N]) {
  par i in 0..N {
    let z = Logit[i]
    let y = Target[i]
    let p = sigmoid(z)
    let pt = mask(y > 0.5, p, 1.0 - p)
    let bce = softplus(z) - y * z
    let alpha = mask(y > 0.5, 0.25, 0.75)
    let one_m = 1.0 - pt
    Loss[i] := alpha * one_m * one_m * bce
  }
}""", 3, lambda t: (
        torch.where(t["Target"] > 0.5, 0.25, 0.75)
        * (1.0 - torch.where(t["Target"] > 0.5, torch.sigmoid(t["Logit"]), 1.0 - torch.sigmoid(t["Logit"]))) ** 2
        * (F.softplus(t["Logit"]) - t["Target"] * t["Logit"]),
    )),
]


def bench_1d_elementwise(env: Dict[str, str], N: int = 8 * 1024 * 1024) -> Dict[str, Any]:
    print(f"\n=== 1. 10x 1D Elementwise Kernels vs PyTorch Eager & torch.compile (N={N:,}) ===", flush=True)
    # Warm GPU into steady state
    w = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    for _ in range(15):
        _ = w @ w
    torch.cuda.synchronize()
    del w

    rng = np.random.default_rng(2026)
    results = {}
    for name, src, n_rw_tensors, pt_fn in KERNELS_1D:
        prog = parse_bean_source(src)
        np_in = {}
        pt_in = {}
        for p in prog.inputs:
            if p.name in ("V", "S"):
                arr = rng.uniform(0.05, 1.0, size=N).astype(np.float32)
            elif p.name == "Target":
                arr = (rng.uniform(0.0, 1.0, size=N) > 0.5).astype(np.float32)
            else:
                arr = rng.uniform(-1.0, 1.0, size=N).astype(np.float32)
            np_in[p.name] = arr
            pt_in[p.name] = torch.from_numpy(arr).cuda()

        # PyTorch eager & torch.compile
        pt_ref = pt_fn(pt_in)
        ref_np = {p.name: ref_t.cpu().numpy() for p, ref_t in zip(prog.outputs, pt_ref)}
        eager_ms = _bench_pt_ms(lambda: pt_fn(pt_in), iters=25, warmup=10)
        compiled_fn = torch.compile(pt_fn)
        _ = compiled_fn(pt_in)
        torch.cuda.synchronize()
        compile_ms = _bench_pt_ms(lambda: compiled_fn(pt_in), iters=25, warmup=10)

        # Bean vectorised 1D (`vec_width=4`, `elems_per_thread=2`, `grid_mode="grid_stride_sm"`)
        bean_r = _run_bean_cuda(
            prog, {"N": N}, np_in,
            {"p0.vec_width": 4, "p0.elems_per_thread": 2, "p0.grid_mode": "grid_stride_sm"},
            env, iters=25, warmup=10, ref_arrays=ref_np, tol=1e-4,
        )
        max_err = bean_r["max_abs_err"]

        total_bytes = N * 4 * n_rw_tensors
        bean_bw = (total_bytes / (bean_r["ms"] * 1e-3)) / 1e9
        comp_bw = (total_bytes / (compile_ms * 1e-3)) / 1e9
        speedup = compile_ms / bean_r["ms"]
        results[name] = {
            "bean_ms": round(bean_r["ms"], 4),
            "bean_gbps": round(bean_bw, 1),
            "eager_ms": round(eager_ms, 4),
            "compile_ms": round(compile_ms, 4),
            "compile_gbps": round(comp_bw, 1),
            "speedup_vs_compile": round(speedup, 2),
            "regs": bean_r["regs"],
            "spill_bytes": bean_r["spill_bytes"],
            "max_err": max_err,
        }
        print(
            f"  {name:11s} | Bean: {bean_r['ms']:6.3f} ms ({bean_bw:5.1f} GB/s, r={bean_r['regs']:2d}, sp={bean_r['spill_bytes']}B) "
            f"| eager: {eager_ms:6.3f} ms | compile: {compile_ms:6.3f} ms ({comp_bw:5.1f} GB/s) "
            f"| vs compile: {speedup:.2f}x | err={max_err:.2e}",
            flush=True,
        )
        del pt_in, pt_ref
        torch.cuda.empty_cache()
    return results


def bench_fa2_and_int8(env: Dict[str, str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    print("\n=== 2. Pattern-4 Attention (`dual_tc` + `reg_frag` + `absent`) vs PyTorch SDPA ===", flush=True)
    gqa_bf16 = parse_bean_source((ROOT / "examples" / "gqa_flash_attn_absent.bean").read_text().replace("f32[", "bf16["))
    B, H, Hkv, N, M, D = 4, 16, 4, 1024, 1024, 64
    rng = np.random.default_rng(7)
    def _bf16_bytes(cnt):
        a = rng.uniform(-0.3, 0.3, size=cnt).astype(np.float32)
        u = ((a.view(np.uint32) + 0x7FFF + ((a.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
        return u.tobytes()
    in_fa = {
        "Q": _bf16_bytes(B * H * N * D),
        "K": _bf16_bytes(B * Hkv * M * D),
        "V": _bf16_bytes(B * Hkv * M * D),
        "head_scale": np.full(H, 1.0 / math.sqrt(D), dtype=np.float32),
        "causal": 1,
        "gqa_groups": H // Hkv,
    }
    flops = 2.0 * B * H * N * M * D  # causal = 0.5 * 4 * B * H * N * M * D
    fa_r = _run_bean_cuda(
        gqa_bf16, {"B": B, "H": H, "H_kv": Hkv, "N": N, "M": M, "D": D}, in_fa,
        {"p0.tile_q": 64, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2, "f0.q_resident": "smem", "f0.p_reuse": "reg_frag"},
        env, iters=25, warmup=10,
    )
    Q = torch.randn(B, H, N, D, dtype=torch.bfloat16, device="cuda")
    K = torch.randn(B, Hkv, M, D, dtype=torch.bfloat16, device="cuda")
    V = torch.randn(B, Hkv, M, D, dtype=torch.bfloat16, device="cuda")
    sdpa_ms = _bench_pt_ms(lambda: F.scaled_dot_product_attention(Q, K, V, is_causal=True, enable_gqa=True), iters=25, warmup=10)
    out["gqa_absent_bf16_reg_frag"] = {
        "bean_ms": round(fa_r["ms"], 4),
        "bean_tflops": round(flops / (fa_r["ms"] * 1e9), 2),
        "sdpa_ms": round(sdpa_ms, 4),
        "sdpa_tflops": round(flops / (sdpa_ms * 1e9), 2),
        "regs": fa_r["regs"],
        "spill_bytes": fa_r["spill_bytes"],
        "smem_bytes": fa_r["smem_bytes"],
    }
    print(f"  GQA Causal N=1K D=64 | Bean dual_tc reg_frag: {fa_r['ms']:.3f} ms ({flops/(fa_r['ms']*1e9):.2f} TFLOPS, regs={fa_r['regs']}, spill={fa_r['spill_bytes']}B) | PyTorch SDPA: {sdpa_ms:.3f} ms ({flops/(sdpa_ms*1e9):.2f} TFLOPS)", flush=True)
    del Q, K, V; torch.cuda.empty_cache()

    print("\n=== 3. INT8 m16n8k32 TC GEMM (W8A8, 4096x4096x4096) ===", flush=True)
    w8a8 = parse_bean_source("bean w8a8_gemm(A: i8[M, K], B: i8[N, K]) -> (C: f32[M, N]) { par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } } }")
    Mg, Ng, Kg = 4096, 4096, 4096
    A8 = rng.integers(-8, 8, size=Mg * Kg, dtype=np.int8)
    B8 = rng.integers(-8, 8, size=Ng * Kg, dtype=np.int8)
    i8_r = _run_bean_cuda(
        w8a8, {"M": Mg, "N": Ng, "K": Kg}, {"A": A8, "B": B8},
        {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 64, "p0.warps_m": 2, "p1.warps_n": 4, "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"},
        env, iters=20, warmup=10,
    )
    tops = (2.0 * Mg * Ng * Kg) / (i8_r["ms"] * 1e9)
    out["w8a8_int8_tc_4096"] = {
        "bean_ms": round(i8_r["ms"], 4),
        "bean_tops": round(tops, 2),
        "regs": i8_r["regs"],
        "spill_bytes": i8_r["spill_bytes"],
        "smem_bytes": i8_r["smem_bytes"],
    }
    print(f"  INT8 m16n8k32 4096^3 | Bean: {i8_r['ms']:.3f} ms ({tops:.2f} TOPS, regs={i8_r['regs']}, spill={i8_r['spill_bytes']}B, smem={i8_r['smem_bytes']}B)", flush=True)
    return out


def run_sanitizers(env: Dict[str, str]) -> List[Dict[str, Any]]:
    print("\n=== 4. Compute Sanitizer (memcheck, racecheck, synccheck) on Extended v0.3 Kernels ===", flush=True)
    rng = np.random.default_rng(123)
    def _bf16(n):
        a = rng.uniform(-0.3, 0.3, size=n).astype(np.float32)
        return (((a.view(np.uint32) + 0x7FFF + ((a.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)).tobytes()

    gqa_bf16 = parse_bean_source((ROOT / "examples" / "gqa_flash_attn_absent.bean").read_text().replace("f32[", "bf16["))
    embed_bwd = parse_bean_source("bean embed_bwd(dY: f32[N, D], Ids: i32[N]) -> (dT: f32[V, D]) { par i in 0..N { let idx = clamp_idx(Ids[i], V) par d in 0..D { scatter_add dT[idx, d] += dY[i, d] } } }")
    w8a8 = parse_bean_source("bean w8a8_gemm(A: i8[M, K], B: i8[N, K]) -> (C: f32[M, N]) { par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } } }")
    flce_full = parse_bean_source("""
bean flce_full_bf16(H: bf16[BT, D], W: bf16[V, D], target: i32[BT]) -> (loss: f32[BT], lse: f32[BT], zloss: f32[BT]) {
  par t in 0..BT {
    let tgt = target[t]
    let valid = tgt >= 0
    let (m, l, z_tgt) = tile_fold v in 0..V using Product(OnlineLSE, Sum) {
      let z = 30.0 * tanh(contract(H[t, :], W[v, :]^T) / 30.0)
      let hit = mask(valid && v == tgt, z, 0.0)
      (lift_lse(z), hit)
    }
    let lse_v = m + log(l)
    lse[t] := lse_v
    zloss[t] := 1e-4 * lse_v * lse_v
    loss[t] := mask(valid, lse_v - z_tgt + 1e-4 * lse_v * lse_v, 0.0)
  }
}""")
    adamw = parse_bean_source(KERNELS_1D[1][1])

    cases = [
        ("P1_gqa_absent_reg_frag", gqa_bf16, {"B": 1, "H": 4, "H_kv": 2, "N": 37, "M": 53, "D": 64},
         {"Q": _bf16(4*37*64), "K": _bf16(2*53*64), "V": _bf16(2*53*64), "head_scale": np.full(4, 0.125, dtype=np.float32), "causal": 1, "gqa_groups": 2},
         {"p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2, "f0.q_resident": "smem", "f0.p_reuse": "reg_frag"}),
        ("P2_embed_bwd_atomic", embed_bwd, {"N": 64, "D": 32, "V": 17},
         {"dY": rng.uniform(-1, 1, size=64*32).astype(np.float32), "Ids": rng.integers(-2, 20, size=64, dtype=np.int32)}, {}),
        ("P3_w8a8_int8_tc", w8a8, {"M": 37, "N": 53, "K": 96},
         {"A": rng.integers(-8, 8, size=37*96, dtype=np.int8), "B": rng.integers(-8, 8, size=53*96, dtype=np.int8)},
         {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"}),
        ("R2_flce_full_tc", flce_full, {"BT": 35, "D": 64, "V": 97},
         {"H": _bf16(35*64), "W": _bf16(97*64), "target": rng.integers(-1, 97, size=35, dtype=np.int32)},
         {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"}),
        ("R3_adamw_1d_vec4", adamw, {"N": 1029},
         {"P": rng.uniform(-1, 1, size=1029).astype(np.float32), "G": rng.uniform(-1, 1, size=1029).astype(np.float32),
          "M": rng.uniform(-1, 1, size=1029).astype(np.float32), "V": rng.uniform(0.1, 1, size=1029).astype(np.float32)},
         {"p0.vec_width": 4, "p0.elems_per_thread": 2, "p0.grid_mode": "grid_stride_sm"}),
    ]
    rows = []
    for nm, pr, dm, ins, ov in cases:
        for tool in ("memcheck", "racecheck", "synccheck"):
            r = _run_bean_cuda(pr, dm, ins, ov, env, sanitizer_tool=tool)
            ok = bool(r["sanitizer_ok"])
            rows.append({"kernel": nm, "tool": tool, "ok": ok})
            print(f"  [{'PASS' if ok else 'FAIL'}] {nm:24s} {tool:10s}", flush=True)
            assert ok, f"Sanitizer {tool} failed on {nm}"
    return rows


def main() -> int:
    env = _rtx_env()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
    out = {
        "elemwise_1d": bench_1d_elementwise(env),
        "fa2_and_int8": bench_fa2_and_int8(env),
        "sanitizers": run_sanitizers(env),
    }
    Path("/home/hilbert/.gemini/antigravity-cli/brain/98869f0f-76bb-41b8-bc17-3c154062f76f/scratch/bench_v03_ext.json").write_text(json.dumps(out, indent=2))
    print("\nALL EXTENDED BENCHMARKS & SANITIZERS COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
