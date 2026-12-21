#!/usr/bin/env python3
"""Bean v0.3 Comprehensive GPU Validation, Compute Sanitizer & Benchmark Suite.

Runs:
  1. Multi-architecture physical GPU differential testing (RTX 3090 sm_86 + GTX 1070 Ti sm_61)
     against the independent FP64 AST interpreter across FP32/FP16/BF16, aligned & irregular
     dimensions, extreme inputs, v0.2 schedule replay, and random .gbean v2 genomes.
  2. Compute Sanitizer (memcheck, racecheck, synccheck) across multi-warp TC GEMM, smem_vec,
     Split-K, BF16 TC FLCE, and 4D BF16 GQA TC FlashAttention.
  3. Matched-workload performance benchmarks on RTX 3090 (L2-flushed median ms, TFLOPS,
     effective bandwidth, hardware regs, spill bytes, occupancy) vs Bean v0.2, PyTorch/cuBLAS/SDPA,
     and (when available on host) CuBeans Sm80AmpereBackend.
  4. Schedule-space diversity audit across Patterns 2, 3, and 4.

Usage:
  python3 benchmarks/bench_v03_perf.py [--skip-sanitizer] [--skip-bench] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "runtime")]

from bean_ast import parse_bean_file, parse_bean_source
from bean_bundle import ParetoArchive, WorkloadRule, build_pareto_variant, export_cuh_bundle
from bean_emit import emit_cuda
from bean_evo_api import HardwareLimits, audit_schedule_diversity, check_schedule_validity
from bean_gbean import GBeanFile
from bean_gbean_v2 import ISADictionary, decode_gbean_v2, mutate_v2_genome
from bean_hw import detect_all_cuda_devices, gpu_info_for_arch
from bean_interp import generate_inputs, interpret_bean, interpret_bean_safe, tensor_size
from bean_kir import KStoreGmem
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify import _eval_grid_expr

RUNNER_CUDA = ROOT / "build" / "bean_run_cuda"


# ---------------------------------------------------------------------------
# Helpers: binary tensor packing + CUDA runner invocation
# ---------------------------------------------------------------------------

def _f32_to_bf16_u16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) >> 16) & 0xFFFF


def _f32_to_f16_u16(val: float) -> int:
    try:
        return struct.unpack("<H", struct.pack("<e", float(val)))[0]
    except OverflowError:
        return 0x7BFF if val >= 0 else 0xFBFF


def _write_tensor_bin(path: Path, dtype: str, values: List[Any]) -> None:
    if dtype == "f32":
        path.write_bytes(struct.pack(f"<{len(values)}f", *[float(v) for v in values]))
    elif dtype == "i32":
        path.write_bytes(struct.pack(f"<{len(values)}i", *[int(v) for v in values]))
    elif dtype == "bf16":
        path.write_bytes(struct.pack(f"<{len(values)}H", *[_f32_to_bf16_u16(v) for v in values]))
    elif dtype == "f16":
        path.write_bytes(struct.pack(f"<{len(values)}H", *[_f32_to_f16_u16(v) for v in values]))
    else:
        raise ValueError(f"Unsupported dtype {dtype}")


def _write_fast_random_bin(path: Path, dtype: str, count: int, seed: int = 42, int_max: int = 16) -> None:
    """Fast host buffer writer for large benchmark shapes (uses torch/numpy when available)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    if dtype == "i32":
        arr = rng.integers(0, max(1, int_max), size=count, dtype=np.int32)
        path.write_bytes(arr.tobytes())
    elif dtype == "f32":
        arr = rng.uniform(-0.5, 0.5, size=count).astype(np.float32)
        path.write_bytes(arr.tobytes())
    elif dtype == "f16":
        arr = rng.uniform(-0.5, 0.5, size=count).astype(np.float16)
        path.write_bytes(arr.tobytes())
    elif dtype == "bf16":
        arr = rng.uniform(-0.5, 0.5, size=count).astype(np.float32)
        u32 = arr.view(np.uint32)
        u16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
        path.write_bytes(u16.tobytes())
    else:
        raise ValueError(dtype)


def compile_schedule(prog, target: str, opts: Optional[Dict[str, Any]] = None, v02_q: Optional[List[int]] = None):
    tp = typecheck_program(prog)
    schema = derive_schedule_schema(tp, target=target)
    if v02_q is not None:
        q = schema.migrate_vector(v02_q)
    else:
        cfg = schema.unpack(schema.default_vector())
        if opts:
            for k in opts:
                if k not in cfg:
                    raise KeyError(f"Unknown knob {k!r} for {prog.name}; valid={list(cfg.keys())}")
            cfg.update(opts)
        q = schema.pack(cfg)
    km = lower_typed_program(tp, target, schema.unpack(q), q)
    code = emit_cuda(km, f"bean_{prog.name}_cuda")
    return tp, schema, q, km, code


def _atomic_output_tensors(km) -> set[str]:
    outs: set[str] = set()
    def _walk(stmts):
        for s in stmts:
            if isinstance(s, KStoreGmem) and s.is_atomic:
                outs.add(s.tensor)
            for fld in ("body", "then_body", "else_body"):
                _walk(getattr(s, fld, ()))
    _walk(km.body)
    return outs


def run_cuda_kernel(
    tp,
    km,
    code: str,
    dims: Dict[str, int],
    *,
    cuda_visible_devices: str = "0",
    tol: float = 1e-3,
    iters: int = 0,
    warmup: int = 10,
    verify_ref: bool = True,
    spike: bool = False,
    seed: int = 101,
    sanitizer_tool: Optional[str] = None,
    int_max: Optional[int] = None,
    tensor_overrides: Optional[Dict[str, bytes]] = None,
    ref_overrides: Optional[Dict[str, bytes]] = None,
) -> Dict[str, Any]:
    prog = tp.program
    with tempfile.TemporaryDirectory(prefix="bean_v03_gpu_") as td:
        work = Path(td)
        cu_path = work / f"{prog.name}.cu"
        cu_path.write_text(code)

        gx, gy, gz = [_eval_grid_expr(e, dims) for e in km.launch.grid_expr]
        bx, by, bz = km.launch.block_dims
        atomic_outs = _atomic_output_tensors(km)

        cmd: List[str] = []
        if sanitizer_tool:
            cmd.extend(["compute-sanitizer", "--tool", sanitizer_tool, "--error-exitcode", "77"])
        cmd.extend([
            str(RUNNER_CUDA),
            "--cu", str(cu_path),
            "--kernel", f"bean_{prog.name}_cuda",
            "--grid", f"{gx},{gy},{gz}",
            "--block", f"{bx},{by},{bz}",
            "--smem", str(km.launch.dynamic_smem_bytes),
            "--tol", str(tol),
            "--atomic", "0",
            "--iters", str(iters),
            "--warmup", str(warmup),
        ])

        if verify_ref:
            inputs = generate_inputs(tp, dims, seed=seed, spike=spike)
            # Keep causal/gqa scalars well-defined if present
            if "causal" in inputs and isinstance(inputs["causal"], int):
                inputs["causal"] = 1
            if "gqa_groups" in inputs and "H" in dims and "H_kv" in dims:
                inputs["gqa_groups"] = max(1, dims["H"] // dims["H_kv"])
            if "sink_len" in inputs:
                inputs["sink_len"] = 2
            if "win_len" in inputs:
                inputs["win_len"] = 4
            # Quantise input tensors to their declared precision so FP64 reference matches GPU input bits!
            ref_inputs = dict(inputs)
            for p in prog.inputs:
                if p.shape and p.dtype in ("bf16", "f16"):
                    if p.dtype == "bf16":
                        ref_inputs[p.name] = [
                            struct.unpack("<f", struct.pack("<I", _f32_to_bf16_u16(v) << 16))[0]
                            for v in inputs[p.name]
                        ]
                    else:
                        ref_inputs[p.name] = [
                            struct.unpack("<e", struct.pack("<H", _f32_to_f16_u16(v)))[0]
                            for v in inputs[p.name]
                        ]
            ref_outs = interpret_bean(tp, ref_inputs, dims)
            for p in prog.inputs:
                if not p.shape:
                    if p.dtype == "i32":
                        cmd.extend(["--in-scalar-i32", str(int(inputs[p.name]))])
                    else:
                        cmd.extend(["--in-scalar-f32", repr(float(inputs[p.name]))])
                else:
                    ip = work / f"in_{p.name}.bin"
                    _write_tensor_bin(ip, p.dtype, inputs[p.name])
                    cmd.extend([f"--in-{p.dtype}", str(ip)])
            for p in prog.outputs:
                cnt = tensor_size(p.shape, dims)
                rp = work / f"ref_{p.name}.bin"
                _write_tensor_bin(rp, "f32", ref_outs[p.name])
                if p.name in atomic_outs:
                    cmd.extend(["--out-f32-atomic", f"{cnt}:{rp}"])
                else:
                    cmd.extend([f"--out-{p.dtype}", f"{cnt}:{rp}"])
        else:
            for idx, p in enumerate(prog.inputs):
                if not p.shape:
                    if p.dtype == "i32":
                        val = 1
                        if p.name == "gqa_groups" and "H" in dims and "H_kv" in dims:
                            val = max(1, dims["H"] // dims["H_kv"])
                        elif p.name == "sink_len":
                            val = 2
                        elif p.name == "win_len":
                            val = 8
                        cmd.extend(["--in-scalar-i32", str(val)])
                    else:
                        cmd.extend(["--in-scalar-f32", "1.0"])
                else:
                    cnt = tensor_size(p.shape, dims)
                    ip = work / f"in_{p.name}.bin"
                    if tensor_overrides and p.name in tensor_overrides:
                        ip.write_bytes(tensor_overrides[p.name])
                    else:
                        imax = int_max if int_max is not None else dims.get("V", 16)
                        _write_fast_random_bin(ip, p.dtype, cnt, seed=seed + idx, int_max=imax)
                    cmd.extend([f"--in-{p.dtype}", str(ip)])
            for p in prog.outputs:
                cnt = tensor_size(p.shape, dims)
                if ref_overrides and p.name in ref_overrides:
                    rp = work / f"ref_{p.name}.bin"
                    rp.write_bytes(ref_overrides[p.name])
                    ref_spec = f"{cnt}:{rp}"
                else:
                    ref_spec = f"{cnt}:-"
                if p.name in atomic_outs:
                    cmd.extend(["--out-f32-atomic", ref_spec])
                else:
                    cmd.extend([f"--out-{p.dtype}", ref_spec])

        for d in tp.dims:
            cmd.extend(["--dim", str(dims[d])])

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")]
        rep = json.loads(lines[-1]) if lines else {"passed": False, "reason": f"RC={proc.returncode}", "stdout": proc.stdout[-400:], "stderr": proc.stderr[-400:]}
        rep["smem_bytes"] = km.launch.dynamic_smem_bytes
        rep["threads_per_cta"] = km.launch.threads_per_cta
        rep["grid"] = [gx, gy, gz]
        if sanitizer_tool:
            combined = proc.stdout + "\n" + proc.stderr
            rep["sanitizer_rc"] = proc.returncode
            rep["sanitizer_clean"] = (proc.returncode == 0) and (
                "ERROR SUMMARY: 0 errors" in combined
                or "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" in combined
            )
            if not rep["sanitizer_clean"]:
                rep["sanitizer_tail"] = combined[-800:]
        return rep


# ---------------------------------------------------------------------------
# Benchmark & Validation Programs (generic .bean sources, zero hardcoding)
# ---------------------------------------------------------------------------

PROGS_SRC = {
    "bf16_gemm_f32": """bean bf16_gemm_f32(A: bf16[M, K], B: bf16[N, K]) -> (C: f32[M, N]) {
  par r in 0..M { par c in 0..N { C[r, c] := contract(A[r, :], B[c, :]^T) } }
}""",
    "bf16_gemm_bf16": """bean bf16_gemm_bf16(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) {
  par r in 0..M { par c in 0..N { C[r, c] := contract(A[r, :], B[c, :]^T) } }
}""",
    "f16_gemm_f16": """bean f16_gemm_f16(A: f16[M, K], B: f16[N, K]) -> (C: f16[M, N]) {
  par r in 0..M { par c in 0..N { C[r, c] := contract(A[r, :], B[c, :]^T) } }
}""",
    "bf16_lora": """bean bf16_lora(X: bf16[M, K], A: bf16[R, K], scale: f32[R]) -> (Y: bf16[M, R]) {
  par r in 0..M { par c in 0..R { Y[r, c] := contract(X[r, :], A[c, :]^T) * scale[c] } }
}""",
    "bf16_swiglu_mlp": """bean bf16_swiglu_mlp(
    X: bf16[M, K], Wg: bf16[N, K], Wu: bf16[N, K], bg: bf16[N], bu: bf16[N]
) -> (Y: bf16[M, N]) {
  par r in 0..M {
    par c in 0..N {
      let g = contract(X[r, :], Wg[c, :]^T) + bg[c]
      let u = contract(X[r, :], Wu[c, :]^T) + bu[c]
      Y[r, c] := (g * sigmoid(g)) * u
    }
  }
}""",
    "bf16_flce": """bean bf16_flce(
    H: bf16[BT, D], W: bf16[V, D], target: i32[BT]
) -> (loss: f32[BT], lse: f32[BT]) {
  par t in 0..BT {
    let (m, l, z_tgt) = tile_fold v in 0..V using Product(OnlineLSE, Sum) {
      let z = contract(H[t, :], W[v, :]^T)
      let lse_v = lift_lse(z)
      let hit = mask(v == target[t], z, 0.0)
      (lse_v, hit)
    }
    let lse_val = m + log(l)
    lse[t] := lse_val
    loss[t] := lse_val - z_tgt
  }
}""",
    "bf16_sink_window_attn": """bean bf16_sink_window_attn(
    Q: bf16[N, D], K: bf16[M, D], V: bf16[M, D], sink_len: i32, win_len: i32
) -> (O: bf16[N, D], lse: f32[N]) {
  par q in 0..N {
    let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {
      let s = contract(Q[q, :], K[kv, :]^T) * 0.125
      let active = (kv < sink_len) || ((kv <= q) && (kv >= q - win_len))
      mask(active, (lift_lse(s), V[kv, :]), absent)
    }
    lse[q] := m + log(l)
    par d in 0..D {
      O[q, d] := o[d] / l
    }
  }
}""",
    "bf16_attn_bwd_dq": """bean bf16_attn_bwd_dq(
    Q: bf16[N, D], K: bf16[M, D], V: bf16[M, D], dO: bf16[N, D], lse: f32[N], delta: f32[N]
) -> (dQ: f32[N, D]) {
  par q in 0..N {
    let acc = tile_fold kv in 0..M using SumVec(D) {
      let s = contract(Q[q, :], K[kv, :]^T) * 0.125
      let p = exp(s - lse[q])
      let dp = contract(dO[q, :], V[kv, :]^T)
      let ds = p * (dp - delta[q]) * 0.125
      K[kv, :] * ds
    }
    par d in 0..D {
      dQ[q, d] := acc[d]
    }
  }
}""",
}


def load_programs():
    progs = {k: parse_bean_source(v) for k, v in PROGS_SRC.items()}
    progs["bf16_linear_gelu"] = parse_bean_file(ROOT / "examples/bf16_linear_gelu.bean")
    progs["flce_fwd"] = parse_bean_file(ROOT / "examples/flce_fwd.bean")
    progs["flash_attn_fwd"] = parse_bean_file(ROOT / "examples/flash_attn_fwd.bean")
    gqa_txt = (ROOT / "examples/gqa_flash_attn.bean").read_text()
    progs["gqa_flash_attn_f32"] = parse_bean_source(gqa_txt)
    progs["gqa_flash_attn_bf16"] = parse_bean_source(
        gqa_txt.replace("f32[", "bf16[").replace("lse: bf16[", "lse: f32[").replace("head_scale: bf16[", "head_scale: f32[")
    )
    return progs


# ---------------------------------------------------------------------------
# Phase 1: Multi-Architecture Differential + Irregular + Extreme + Random Genome Validation
# ---------------------------------------------------------------------------

def run_differential_suite(progs, devices, rtx_dev: str) -> Dict[str, Any]:
    print("\n=== PHASE 1: Multi-Architecture Physical GPU Differential Validation ===", flush=True)
    results: List[Dict[str, Any]] = []
    # PCI_BUS_ID matches nvidia-smi & detect_all_cuda_devices() ordering
    gpu_targets = []
    for idx, d in enumerate(devices):
        gpu_targets.append((str(idx), d.device_name, d.compute_cap, d.max_smem_per_block_optin))
        print(f"  Detected PCI[{idx}]: {d.device_name} (sm_{d.compute_cap}, optin_smem={d.max_smem_per_block_optin} B)")

    cases = [
        # (label, prog_key, opts_or_None, v02_q, dims, tol, spike, min_smem)
        ("v02_replay_gelu", "bf16_linear_gelu", None, [1, 1, 1, 1, 4, 2], {"M": 64, "N": 64, "K": 64}, 2e-2, False, 0),
        ("gemm_bf16_64x64_s3_swz4", "bf16_gemm_f32", {"p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"}, None, {"M": 64, "N": 64, "K": 64}, 5e-3, False, 0),
        ("gemm_bf16_128x128_s3_irreg", "bf16_gemm_f32", {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"}, None, {"M": 37, "N": 53, "K": 19}, 5e-3, False, 0),
        ("gemm_bf16_128x128_s4_ampere", "bf16_gemm_bf16", {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 4, "p0.cta_order": "persistent"}, None, {"M": 73, "N": 41, "K": 67}, 5e-2, False, 65536),
        ("gemm_f16_64x128_s3_smemvec", "f16_gemm_f16", {"p0.tile_m": 64, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p1.epilogue_mode": "smem_vec"}, None, {"M": 67, "N": 95, "K": 43}, 2e-2, False, 0),
        ("gelu_64x64_m16n8k8_nm_spike", "bf16_linear_gelu", {"p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 2, "c0.mma_shape": "m16n8k8", "c0.frag_reuse": "nm"}, None, {"M": 37, "N": 53, "K": 41}, 5e-2, True, 0),
        ("gemm_splitk4_irreg", "bf16_gemm_f32", {"p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 2, "c0.split_k": 4}, None, {"M": 37, "N": 53, "K": 71}, 5e-3, False, 0),
        ("lora_bf16_rank16", "bf16_lora", {"p0.tile_m": 64, "p1.tile_n": 16, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 2}, None, {"M": 64, "K": 64, "R": 16}, 3e-2, False, 0),
        ("swiglu_mlp_bf16", "bf16_swiglu_mlp", {"p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 2}, None, {"M": 37, "N": 53, "K": 41}, 5e-2, False, 0),
        ("flce_f32_s3", "flce_fwd", {"f0.pipe_stages": 3}, None, {"BT": 37, "D": 41, "V": 53}, 1e-4, False, 0),
        ("flce_bf16_tc_s3_irreg", "bf16_flce", {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "f0.pipe_stages": 3}, None, {"BT": 37, "D": 41, "V": 53}, 5e-3, False, 0),
        ("flash_f32_tq32_irreg", "flash_attn_fwd", {"p0.tile_q": 32}, None, {"N": 37, "M": 53, "D": 71}, 1e-4, False, 0),
        ("gqa_bf16_tc_tq32_irreg", "gqa_flash_attn_bf16", {"p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2}, None, {"B": 2, "H": 4, "H_kv": 2, "N": 37, "M": 53, "D": 71}, 2e-2, False, 0),
        ("gqa_bf16_tc_tq64_pers", "gqa_flash_attn_bf16", {"p0.tile_q": 64, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2, "p0.cta_order": "persistent"}, None, {"B": 1, "H": 4, "H_kv": 2, "N": 64, "M": 64, "D": 64}, 2e-2, False, 0),
        ("sink_win_bf16_tc", "bf16_sink_window_attn", {"p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2}, None, {"N": 37, "M": 53, "D": 64}, 2e-2, False, 0),
        ("attn_bwd_dq_bf16_tc", "bf16_attn_bwd_dq", {"p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2}, None, {"N": 37, "M": 53, "D": 64}, 2e-2, False, 0),
    ]

    for dev_idx, dev_name, cap, optin_smem in gpu_targets:
        sm_str = f"sm_{cap}"
        for label, pkey, opts, v02_q, dims, tol, spike, min_smem in cases:
            if optin_smem < min_smem:
                print(f"  [{sm_str}] {label:28s}: SKIP (needs {min_smem}B SMEM > {optin_smem}B)", flush=True)
                continue
            tp, _, _, km, code = compile_schedule(progs[pkey], "cuda", opts=opts, v02_q=v02_q)
            if km.launch.dynamic_smem_bytes > optin_smem:
                print(f"  [{sm_str}] {label:28s}: SKIP (SMEM {km.launch.dynamic_smem_bytes}B > {optin_smem}B)", flush=True)
                continue
            rep = run_cuda_kernel(tp, km, code, dims, cuda_visible_devices=dev_idx, tol=tol, spike=spike)
            ok = bool(rep.get("passed"))
            err = rep.get("max_abs_err", -1)
            print(f"  [{sm_str}] {label:28s}: {'PASS' if ok else 'FAIL'} err={err:.3e} regs={rep.get('regs')} spill={rep.get('spill_bytes')}B smem={rep['smem_bytes']}B", flush=True)
            results.append({"device": dev_name, "sm": sm_str, "case": label, **rep})
            assert ok, f"GPU differential failure on {dev_name} ({sm_str}) case {label}: {rep}"

    # Random mutated .gbean v2 genomes on RTX 3090 (device 0)
    print("  [sm_86] Random mutated .gbean v2 genomes vs FP64 AST interpreter...", flush=True)
    seed_prog = parse_bean_source(
        "bean evo_seed(X: f32[N, D]) -> (Y: f32[N, D]) { par r in 0..N { par c in 0..D { Y[r, c] := X[r, c] * 0.5 + 0.25 } } }"
    )
    g0 = GBeanFile.from_program_v2(seed_prog)
    for op in ("add_f", "sub_f", "mul_f", "neg_f", "sigmoid_f", "exp_f", "const_f"):
        if op not in g0.isa_dict.active_op_names():
            g0.isa_dict.add_entry(op)
    rng = random.Random(2026)
    tested_genomes = 0
    for trial in range(40):
        genes, di, cp = mutate_v2_genome(g0.genes, g0.isa_dict, g0.const_pool, rng)
        cand = decode_gbean_v2(seed_prog.name, seed_prog.inputs, seed_prog.outputs, genes,
                               isa_dict=di, const_pool=cp, int_const_pool=g0.int_const_pool)
        tp_c = typecheck_program(cand)
        dims_c = {"N": 17, "D": 23}
        ins_c = generate_inputs(tp_c, dims_c, seed=700 + trial)
        safe = interpret_bean_safe(tp_c, ins_c, dims_c)
        if not safe.ok:
            continue
        sc_c = derive_schedule_schema(tp_c, target="cuda")
        q_c = sc_c.default_vector()
        km_c = lower_typed_program(tp_c, "cuda", sc_c.unpack(q_c), q_c)
        code_c = emit_cuda(km_c, f"bean_{cand.name}_cuda")
        rep = run_cuda_kernel(tp_c, km_c, code_c, dims_c, cuda_visible_devices=rtx_dev, tol=1e-4, seed=700 + trial)
        assert rep.get("passed"), f"Random .gbean v2 genome #{trial} failed on GPU: {rep}"
        tested_genomes += 1
        if tested_genomes >= 12:
            break
    print(f"  [sm_86] Random .gbean v2 genomes: {tested_genomes}/{tested_genomes} PASS on RTX 3090!", flush=True)
    return {"cases": results, "random_gbean_v2_passed": tested_genomes}


# ---------------------------------------------------------------------------
# Phase 1B: Large-Shape Numerical Validation vs PyTorch & Physical >48 KiB Bundle Test
# ---------------------------------------------------------------------------

def _torch_to_bytes(t, dtype: str) -> bytes:
    import numpy as np
    t_cpu = t.detach().contiguous().cpu()
    if dtype == "f32":
        return t_cpu.float().numpy().tobytes()
    if dtype == "i32":
        return t_cpu.to(t_cpu.dtype if str(t_cpu.dtype) == "torch.int32" else __import__("torch").int32).numpy().tobytes()
    if dtype == "f16":
        return t_cpu.half().numpy().tobytes()
    if dtype == "bf16":
        return t_cpu.view(__import__("torch").uint16).numpy().tobytes()
    raise ValueError(dtype)


def run_large_shape_validation(progs, devices, rtx_dev: str) -> Dict[str, Any]:
    print("\n=== PHASE 1B: Large-Shape Numerical Validation vs PyTorch & >48 KiB Bundle Launchers ===", flush=True)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = rtx_dev
    import torch
    import torch.nn.functional as F

    torch.manual_seed(2026)
    out: Dict[str, Any] = {"large_shapes": [], "high_smem_bundles": []}

    def _check_large(label, pkey, opts, dims, tensors, refs, tol, iters=0, warmup=3):
        tp, _, _, km, code = compile_schedule(progs[pkey], "cuda", opts=opts)
        rep = run_cuda_kernel(
            tp, km, code, dims, cuda_visible_devices=rtx_dev, tol=tol,
            iters=iters, warmup=warmup, verify_ref=False,
            tensor_overrides=tensors, ref_overrides=refs,
        )
        ok = bool(rep.get("passed"))
        print(
            f"  [large] {label:32s}: {'PASS' if ok else 'FAIL'} "
            f"max_err={rep.get('max_abs_err', -1):.3e} (tol={tol:.1e}) regs={rep.get('regs')} spill={rep.get('spill_bytes')}B",
            flush=True,
        )
        assert ok, f"Large-shape numerical failure on {label}: {rep}"
        out["large_shapes"].append({"case": label, "dims": dims, "tol": tol, **rep})

    # 1) BF16 GEMM 1024^3 (128x128 s3 swz4)
    A = (torch.randn(1024, 1024, device="cuda") * 0.1).to(torch.bfloat16)
    B = (torch.randn(1024, 1024, device="cuda") * 0.1).to(torch.bfloat16)
    C_ref = F.linear(A.float(), B.float())
    _check_large(
        "bf16_gemm_1024x1024x1024", "bf16_gemm_bf16",
        {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"},
        {"M": 1024, "N": 1024, "K": 1024},
        {"A": _torch_to_bytes(A, "bf16"), "B": _torch_to_bytes(B, "bf16")},
        {"C": _torch_to_bytes(C_ref, "f32")},
        tol=3e-2,
    )
    del A, B, C_ref

    # 2) FP16 GEMM 1024^3 (128x128 s3 smem_vec)
    A16 = (torch.randn(1024, 1024, device="cuda") * 0.1).to(torch.float16)
    B16 = (torch.randn(1024, 1024, device="cuda") * 0.1).to(torch.float16)
    C16_ref = F.linear(A16.float(), B16.float())
    _check_large(
        "f16_gemm_1024_smemvec", "f16_gemm_f16",
        {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4", "p1.epilogue_mode": "smem_vec"},
        {"M": 1024, "N": 1024, "K": 1024},
        {"A": _torch_to_bytes(A16, "f16"), "B": _torch_to_bytes(B16, "f16")},
        {"C": _torch_to_bytes(C16_ref, "f32")},
        tol=5e-3,
    )
    del A16, B16, C16_ref

    # 3) BF16 Linear + Exact ERF-GELU 1024^3 (approximate='none')
    Xg = (torch.randn(1024, 1024, device="cuda") * 0.1).to(torch.bfloat16)
    Wg = (torch.randn(1024, 1024, device="cuda") * 0.1).to(torch.bfloat16)
    bg = (torch.randn(1024, device="cuda") * 0.1).to(torch.bfloat16)
    Yg_ref = F.gelu(F.linear(Xg.float(), Wg.float(), bg.float()), approximate="none")
    _check_large(
        "bf16_linear_gelu_1024_exact", "bf16_linear_gelu",
        {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"},
        {"M": 1024, "N": 1024, "K": 1024},
        {"X": _torch_to_bytes(Xg, "bf16"), "W": _torch_to_bytes(Wg, "bf16"), "Bias": _torch_to_bytes(bg, "bf16")},
        {"Y": _torch_to_bytes(Yg_ref, "f32")},
        tol=3e-2,
    )
    del Xg, Wg, bg, Yg_ref

    # 4) Split-K=4 256x256x16384 WITH repeated timed launches (proves per-launch atomic output reset!)
    As = (torch.randn(256, 16384, device="cuda") * 0.05).to(torch.bfloat16)
    Bs = (torch.randn(256, 16384, device="cuda") * 0.05).to(torch.bfloat16)
    Cs_ref = F.linear(As.float(), Bs.float())
    _check_large(
        "bf16_splitk4_256x256x16K_reset", "bf16_gemm_f32",
        {"p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 3, "c0.split_k": 4},
        {"M": 256, "N": 256, "K": 16384},
        {"A": _torch_to_bytes(As, "bf16"), "B": _torch_to_bytes(Bs, "bf16")},
        {"C": _torch_to_bytes(Cs_ref, "f32")},
        tol=5e-3, iters=5, warmup=3,
    )
    del As, Bs, Cs_ref

    # 5) BF16 SwiGLU MLP 1024x2048x2048
    Xm = (torch.randn(1024, 2048, device="cuda") * 0.05).to(torch.bfloat16)
    Wmg = (torch.randn(2048, 2048, device="cuda") * 0.05).to(torch.bfloat16)
    Wmu = (torch.randn(2048, 2048, device="cuda") * 0.05).to(torch.bfloat16)
    bmg = (torch.randn(2048, device="cuda") * 0.05).to(torch.bfloat16)
    bmu = (torch.randn(2048, device="cuda") * 0.05).to(torch.bfloat16)
    Ym_ref = F.silu(F.linear(Xm.float(), Wmg.float(), bmg.float())) * F.linear(Xm.float(), Wmu.float(), bmu.float())
    _check_large(
        "bf16_swiglu_1024x2048x2048", "bf16_swiglu_mlp",
        {"p0.tile_m": 64, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"},
        {"M": 1024, "N": 2048, "K": 2048},
        {"X": _torch_to_bytes(Xm, "bf16"), "Wg": _torch_to_bytes(Wmg, "bf16"), "Wu": _torch_to_bytes(Wmu, "bf16"), "bg": _torch_to_bytes(bmg, "bf16"), "bu": _torch_to_bytes(bmu, "bf16")},
        {"Y": _torch_to_bytes(Ym_ref, "f32")},
        tol=5e-2,
    )
    del Xm, Wmg, Wmu, bmg, bmu, Ym_ref

    # 6) BF16 FLCE 256x512x4096
    Hf = (torch.randn(256, 512, device="cuda") * 0.1).to(torch.bfloat16)
    Wf = (torch.randn(4096, 512, device="cuda") * 0.1).to(torch.bfloat16)
    tgt = torch.randint(0, 4096, (256,), dtype=torch.int32, device="cuda")
    logits = F.linear(Hf.float(), Wf.float())
    loss_ref = F.cross_entropy(logits, tgt.long(), reduction="none")
    lse_ref = torch.logsumexp(logits, dim=-1)
    _check_large(
        "bf16_flce_256x512x4096", "bf16_flce",
        {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "f0.pipe_stages": 3},
        {"BT": 256, "D": 512, "V": 4096},
        {"H": _torch_to_bytes(Hf, "bf16"), "W": _torch_to_bytes(Wf, "bf16"), "target": _torch_to_bytes(tgt, "i32")},
        {"loss": _torch_to_bytes(loss_ref, "f32"), "lse": _torch_to_bytes(lse_ref, "f32")},
        tol=5e-3,
    )
    del Hf, Wf, tgt, logits, loss_ref, lse_ref

    # 7) 4D BF16 GQA Causal FlashAttention (B=2, H=16, H_kv=4, N=512, M=512, D=64, scale=1/sqrt(64))
    Bq, Hq, Hkv, Nq, Mq, Dq = 2, 16, 4, 512, 512, 64
    Q = (torch.randn(Bq, Hq, Nq, Dq, device="cuda") * 0.5).to(torch.bfloat16)
    K = (torch.randn(Bq, Hkv, Mq, Dq, device="cuda") * 0.5).to(torch.bfloat16)
    V = (torch.randn(Bq, Hkv, Mq, Dq, device="cuda") * 0.5).to(torch.bfloat16)
    hs = torch.full((Hq,), 1.0 / math.sqrt(Dq), dtype=torch.float32, device="cuda")
    O_ref = F.scaled_dot_product_attention(Q.float(), K.float(), V.float(), is_causal=True, enable_gqa=True)
    # Exact causal LSE reference
    K_rep = K.float().repeat_interleave(Hq // Hkv, dim=1)
    scores = torch.matmul(Q.float(), K_rep.transpose(-2, -1)) * (1.0 / math.sqrt(Dq))
    cmask = torch.triu(torch.ones(Nq, Mq, dtype=torch.bool, device="cuda"), diagonal=1)
    scores = scores.masked_fill(cmask, -1e30)
    lse_a_ref = torch.logsumexp(scores, dim=-1)
    _check_large(
        "bf16_gqa_causal_2x16x512x64", "gqa_flash_attn_bf16",
        {"p0.tile_q": 64, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2},
        {"B": Bq, "H": Hq, "H_kv": Hkv, "N": Nq, "M": Mq, "D": Dq},
        {"Q": _torch_to_bytes(Q, "bf16"), "K": _torch_to_bytes(K, "bf16"), "V": _torch_to_bytes(V, "bf16"), "head_scale": _torch_to_bytes(hs, "f32")},
        {"O": _torch_to_bytes(O_ref, "f32"), "LSE": _torch_to_bytes(lse_a_ref, "f32")},
        tol=3e-2,
    )
    del Q, K, V, hs, O_ref, K_rep, scores, cmask, lse_a_ref
    torch.cuda.empty_cache()

    # 8) Physical >48 KiB dynamic SMEM exported .cuh bundle launchers (64 KiB & 96 KiB)
    p_gemm = progs["bf16_gemm_bf16"]
    v64 = build_pareto_variant(
        p_gemm, variant_id="tc_64k", target="cuda", dtype="bf16",
        schedule_overrides={"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 4},
        rule=WorkloadRule(dtype="bf16", dim_bounds={"M": (128, None)}),
    )
    v96 = build_pareto_variant(
        p_gemm, variant_id="tc_96k", target="cuda", dtype="bf16",
        schedule_overrides={"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 64, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3},
        rule=WorkloadRule(dtype="bf16", is_default=True),
    )
    assert v64.kernel_module.launch.dynamic_smem_bytes == 65536, v64.kernel_module.launch.dynamic_smem_bytes
    assert v96.kernel_module.launch.dynamic_smem_bytes == 98304, v96.kernel_module.launch.dynamic_smem_bytes
    arc = ParetoArchive(p_gemm, "cuda", [v64, v96])
    with tempfile.TemporaryDirectory(prefix="bean_high_smem_") as td:
        cuh_path = export_cuh_bundle(arc, Path(td) / "bundle.cuh", require_strict=False)
        driver = Path(td) / "test_high_smem.cu"
        driver.write_text(f"""
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "{cuh_path}"

static uint16_t f32_to_bf16(float x) {{
    uint32_t u; std::memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}}
static float bf16_to_f32(uint16_t h) {{
    uint32_t u = ((uint32_t)h) << 16; float f; std::memcpy(&f, &u, 4); return f;
}}

int main(int argc, char** argv) {{
    int vid = (argc > 1) ? std::atoi(argv[1]) : 0;
    int M = (vid == 0) ? 128 : 64; // M>=128 -> 64 KiB variant; M<128 -> 96 KiB variant
    int N = 128, K = 64;
    std::vector<uint16_t> hA(M * K, f32_to_bf16(1.0f));
    std::vector<uint16_t> hB(N * K, f32_to_bf16(1.0f));
    std::vector<uint16_t> hC(M * N, f32_to_bf16(-1.0f));
    uint16_t *dA = nullptr, *dB = nullptr, *dC = nullptr;
    cudaMalloc(&dA, hA.size() * 2); cudaMalloc(&dB, hB.size() * 2); cudaMalloc(&dC, hC.size() * 2);
    cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice);
    int rc = bean_dispatch_bf16_gemm_bf16(2, dA, dB, dC, M, K, N, 0);
    cudaError_t se = cudaDeviceSynchronize();
    if (rc != 0 || se != cudaSuccess) {{
        std::printf("{{\\"rc\\":%d,\\"sync\\":%d}}\\n", rc, (int)se);
        return 0;
    }}
    cudaMemcpy(hC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost);
    double max_err = 0.0;
    for (uint16_t v : hC) max_err = std::max(max_err, std::fabs((double)bf16_to_f32(v) - (double)K));
    std::printf("{{\\"rc\\":0,\\"max_err\\":%.6e}}\\n", max_err);
    return 0;
}}
""")
        bin_p = Path(td) / "test_high_smem"
        gencode = ["-gencode=arch=compute_86,code=sm_86"]
        if any(d.compute_cap == 61 for d in devices):
            gencode.append("-gencode=arch=compute_61,code=sm_61")
        subprocess.run(["nvcc", "-O3", "-std=c++17", *gencode, str(driver), "-o", str(bin_p)], check=True)
        for idx, d in enumerate(devices):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(idx), CUDA_DEVICE_ORDER="PCI_BUS_ID")
            for vid, smem_b in [(0, 65536), (1, 98304)]:
                r = subprocess.run([str(bin_p), str(vid)], env=env, capture_output=True, text=True, check=True)
                res = json.loads(r.stdout.strip().splitlines()[-1])
                expect_ok = (d.max_smem_per_block_optin >= smem_b)
                if expect_ok:
                    assert res["rc"] == 0 and res["max_err"] == 0.0, f"High-SMEM launch failed on {d.device_name}: {res}"
                    print(f"  [smem-bundle] {d.device_name} ({smem_b//1024} KiB): PASS (rc=0, max_err=0.0)", flush=True)
                else:
                    assert res["rc"] != 0, f"Expected SMEM limit rejection on {d.device_name} for {smem_b}B: {res}"
                    print(f"  [smem-bundle] {d.device_name} ({smem_b//1024} KiB): PASS (cleanly rejected rc={res['rc']})", flush=True)
                out["high_smem_bundles"].append({"device": d.device_name, "smem_bytes": smem_b, "expected_ok": expect_ok, **res})
    return out


# ---------------------------------------------------------------------------
# Phase 2: Compute Sanitizer (memcheck, racecheck, synccheck)
# ---------------------------------------------------------------------------

def run_sanitizer_suite(progs, rtx_dev: str) -> List[Dict[str, Any]]:
    print("\n=== PHASE 2: Compute Sanitizer (memcheck, racecheck, synccheck) on RTX 3090 ===", flush=True)
    san_cases = [
        ("gelu_128x128_s3_irreg", "bf16_linear_gelu", {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"}, {"M": 37, "N": 53, "K": 19}, 5e-2),
        ("gelu_64x128_smemvec_irreg", "bf16_linear_gelu", {"p0.tile_m": 64, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 2, "p1.epilogue_mode": "smem_vec"}, {"M": 37, "N": 53, "K": 41}, 5e-2),
        ("gemm_splitk4_irreg", "bf16_gemm_f32", {"p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 2, "c0.split_k": 4}, {"M": 37, "N": 53, "K": 67}, 5e-3),
        ("flce_bf16_tc_s3_irreg", "bf16_flce", {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "f0.pipe_stages": 3}, {"BT": 37, "D": 41, "V": 53}, 5e-3),
        ("gqa_bf16_tc_tq32_irreg", "gqa_flash_attn_bf16", {"p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2}, {"B": 1, "H": 4, "H_kv": 2, "N": 37, "M": 53, "D": 71}, 2e-2),
    ]
    out = []
    for label, pkey, opts, dims, tol in san_cases:
        tp, _, _, km, code = compile_schedule(progs[pkey], "cuda", opts=opts)
        for tool in ("memcheck", "racecheck", "synccheck"):
            rep = run_cuda_kernel(tp, km, code, dims, cuda_visible_devices=rtx_dev, tol=tol, sanitizer_tool=tool)
            ok = bool(rep.get("passed")) and bool(rep.get("sanitizer_clean"))
            print(f"  [{tool:9s}] {label:28s}: {'CLEAN (0 errors)' if ok else 'ERROR!'}", flush=True)
            out.append({"case": label, "tool": tool, "clean": ok, "rc": rep.get("sanitizer_rc")})
            assert ok, f"compute-sanitizer --tool {tool} failed on {label}: {rep}"
    return out


# ---------------------------------------------------------------------------
# Phase 3: Matched Performance Benchmarks on RTX 3090 (sm_86)
# ---------------------------------------------------------------------------

def _bench_pytorch_ms(fn, iters: int = 25, warmup: int = 10) -> float:
    import torch
    l2_buf = torch.empty((18 * 1024 * 1024 // 4,), dtype=torch.int32, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    for i in range(iters):
        l2_buf.fill_(i)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    times.sort()
    return times[len(times) // 2]


def _bench_cubeans_fp16_4096(rtx_dev: str) -> Optional[Dict[str, Any]]:
    """Build and time CuBeans Sm80AmpereBackend dense FP16 4096^3 GEMM in a temp dir (read-only on CuBeans)."""
    cubeans_dir = Path("/data/b/CuBeans")
    if not (cubeans_dir / "backends/sm80_ampere.h").is_file():
        return None
    harness = r"""
#include "cubean/arch_profile.h"
#include "cubean/dsl_ir.h"
#include "cubean/static_verify.h"
#include "cubean/anti_hack.h"
#include "backends/registry.h"
#include "tier1/eval_harness.h"
#include <cstdio>

using namespace cubean;

int main() {
    ArchProfile prof{};
    if (!probe_arch_profile(0, prof)) return 1;
    auto be = create_best_backend(prof);
    Tier1Evaluator ev;
    ev.init(prof);

    CuBeanGenome g = make_default_genome(0);
    g.tile.rep_m_idx = 2; // WM=64
    g.tile.rep_n_idx = 2; // WN=32 (4 * 8)
    g.tile.rep_k_idx = 1; // BK=32
    g.tile.wg_m_idx  = 1; // 2 warps -> BM=128
    g.tile.wg_n_idx  = 2; // 4 warps -> BN=128
    g.tile.stages_idx = 2; // 3 stages
    g.tile.cta_swizzle = 2; // swz4
    g.tile.swz_B = 3; g.tile.swz_M = 3; g.tile.swz_S = 3;
    g.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::NONE);

    TaskSpec task{};
    task.req_pack = PackMode::NONE;
    task.contract.mode = VerifyMode::EXACT;
    task.contract.max_abs_err = 0.0f;
    task.contract.max_spill_bytes = 0;
    task.primary = {4096, 4096, 4096};

    auto rep = ev.evaluate_genome(g, *be, task, "cubean_sm80_fp16", true, /*exact_int=*/true);
    if (!rep.passed_all) {
        std::fprintf(stderr, "CuBeans fail: %s %s\n", rep.fail_stage.c_str(), rep.fail_reason.c_str());
        return 1;
    }
    std::printf("{\"ms\":%.4f,\"cublas_ms\":%.4f,\"regs\":%d,\"spill_bytes\":%d,\"smem_bytes\":%d,\"backend\":\"%s\"}\n",
                rep.timing.cand_median_ms, rep.timing.ref_median_ms, rep.num_regs, rep.spill_bytes, rep.smem_bytes, be->backend_name());
    return 0;
}
"""
    try:
        with tempfile.TemporaryDirectory(prefix="cubeans_bench_") as td:
            src_p = Path(td) / "bench_cubeans.cu"
            bin_p = Path(td) / "bench_cubeans"
            src_p.write_text(harness)
            c = subprocess.run(
                ["nvcc", "-O3", "-std=c++17", "-arch=sm_86", "-I", str(cubeans_dir), "-I", str(cubeans_dir / "include"), str(src_p), "-o", str(bin_p), "-lcublas", "-lnvrtc", "-lcuda"],
                capture_output=True, text=True, timeout=60,
            )
            if c.returncode != 0:
                return {"error": c.stderr[-400:]}
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=rtx_dev, CUDA_DEVICE_ORDER="PCI_BUS_ID")
            r = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=60)
            if r.returncode != 0:
                return {"error": r.stderr[-400:]}
            return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {"error": str(exc)}


def _query_gpu_telemetry(rtx_dev: str) -> Dict[str, str]:
    try:
        r = subprocess.run(
            ["nvidia-smi", f"--id={rtx_dev}",
             "--query-gpu=name,power.limit,clocks.gr,clocks.mem,temperature.gpu",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        parts = [x.strip() for x in r.stdout.strip().split(",")]
        if len(parts) >= 5:
            return {"name": parts[0], "power_limit": parts[1], "clock_gr": parts[2], "clock_mem": parts[3], "temp": parts[4]}
    except Exception:
        pass
    return {}


def run_benchmarks(progs, rtx_dev: str) -> Dict[str, Any]:
    print("\n=== PHASE 3: Matched Steady-State Benchmarks on RTX 3090 (sm_86, L2-flushed median) ===", flush=True)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = rtx_dev
    import torch
    import torch.nn.functional as F

    dev_name = torch.cuda.get_device_name(0)
    # Thermal/power steady-state pre-warm so every kernel (Bean v0.2, v0.3, PyTorch, CuBeans)
    # runs at identical steady-state clocks under any host power limit!
    _wa = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    _wb = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    for _ in range(25):
        F.linear(_wa, _wb)
    torch.cuda.synchronize()
    del _wa, _wb
    torch.cuda.empty_cache()

    telem = _query_gpu_telemetry(rtx_dev)
    print(f"  Benchmark GPU (PCI[{rtx_dev}]): {dev_name} | telemetry={telem}", flush=True)
    bench: Dict[str, Any] = {"gpu": dev_name, "telemetry": telem, "workloads": {}}

    def _run_bean(label, pkey, dims, opts=None, v02_q=None, iters=25, warmup=10, tensor_overrides=None):
        tp, _, _, km, code = compile_schedule(progs[pkey], "cuda", opts=opts, v02_q=v02_q)
        rep = run_cuda_kernel(
            tp, km, code, dims, cuda_visible_devices=rtx_dev,
            iters=iters, warmup=warmup, verify_ref=False, tensor_overrides=tensor_overrides,
        )
        assert rep.get("passed"), f"Benchmark {label} failed: {rep}"
        return rep

    # 1) BF16 GEMM 4096x4096x4096 (FP32-accum TC; RTX 3090 theoretical roof = 71 TFLOPS)
    M = N = K = 4096
    flops = 2.0 * M * N * K
    w1 = {}
    for label, opts, v02_q in [
        ("bean_v02_16x16", None, [1, 1, 1, 1, 4, 2]),
        ("bean_v03_64x64_s3", {"p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"}, None),
        ("bean_v03_64x128_s3", {"p0.tile_m": 64, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"}, None),
        ("bean_v03_128x64_s3", {"p0.tile_m": 128, "p1.tile_n": 64, "c0.tile_k": 32, "p0.warps_m": 4, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"}, None),
        ("bean_v03_128x128_s3", {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"}, None),
        ("bean_v03_128x128_s4", {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 4, "p0.cta_order": "swizzle4"}, None),
        ("bean_v03_128x128_s3_pers", {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "persistent"}, None),
    ]:
        iters = 5 if "v02" in label else 25
        wu = 3 if "v02" in label else 10
        r = _run_bean(label, "bf16_gemm_bf16", {"M": M, "N": N, "K": K}, opts=opts, v02_q=v02_q, iters=iters, warmup=wu)
        tflops = flops / (r["cand_ms"] * 1e9)
        w1[label] = {"ms": r["cand_ms"], "tflops": round(tflops, 2), "regs": r["regs"], "spill_bytes": r["spill_bytes"], "smem_bytes": r["smem_bytes"]}
        print(f"  [BF16 GEMM 4096^3] {label:26s}: {r['cand_ms']:7.3f} ms | {tflops:6.2f} TFLOPS | regs={r['regs']} spill={r['spill_bytes']}B smem={r['smem_bytes']}B", flush=True)
    A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    B = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
    pt_ms = _bench_pytorch_ms(lambda: F.linear(A, B), iters=25, warmup=10)
    pt_tf = flops / (pt_ms * 1e9)
    w1["pytorch_cublas_bf16"] = {"ms": round(pt_ms, 4), "tflops": round(pt_tf, 2)}
    print(f"  [BF16 GEMM 4096^3] {'pytorch_cublas_bf16':26s}: {pt_ms:7.3f} ms | {pt_tf:6.2f} TFLOPS", flush=True)
    bench["workloads"]["bf16_gemm_4096"] = w1
    del A, B; torch.cuda.empty_cache()

    # 2) FP16 GEMM 4096^3 (Bean v0.2 vs v0.3 vs PyTorch/cuBLAS vs CuBeans Sm80AmpereBackend)
    w2 = {}
    for label, opts, v02_q in [
        ("bean_v02_16x16", None, [1, 1, 1, 1, 4, 2]),
        ("bean_v03_128x128_s3", {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"}, None),
        ("bean_v03_128x128_s3_smemvec", {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4", "p1.epilogue_mode": "smem_vec"}, None),
    ]:
        iters = 5 if "v02" in label else 25
        wu = 3 if "v02" in label else 10
        r = _run_bean(label, "f16_gemm_f16", {"M": M, "N": N, "K": K}, opts=opts, v02_q=v02_q, iters=iters, warmup=wu)
        tflops = flops / (r["cand_ms"] * 1e9)
        w2[label] = {"ms": r["cand_ms"], "tflops": round(tflops, 2), "regs": r["regs"], "spill_bytes": r["spill_bytes"], "smem_bytes": r["smem_bytes"]}
        print(f"  [FP16 GEMM 4096^3] {label:26s}: {r['cand_ms']:7.3f} ms | {tflops:6.2f} TFLOPS | regs={r['regs']} spill={r['spill_bytes']}B smem={r['smem_bytes']}B", flush=True)
    A16 = torch.randn(M, K, dtype=torch.float16, device="cuda")
    B16 = torch.randn(N, K, dtype=torch.float16, device="cuda")
    pt16_ms = _bench_pytorch_ms(lambda: F.linear(A16, B16), iters=25, warmup=10)
    w2["pytorch_cublas_f16"] = {"ms": round(pt16_ms, 4), "tflops": round(flops / (pt16_ms * 1e9), 2)}
    print(f"  [FP16 GEMM 4096^3] {'pytorch_cublas_f16':26s}: {pt16_ms:7.3f} ms | {flops/(pt16_ms*1e9):6.2f} TFLOPS", flush=True)
    cb = _bench_cubeans_fp16_4096(rtx_dev)
    if cb and "ms" in cb:
        cb["tflops"] = round(flops / (cb["ms"] * 1e9), 2)
        w2["cubeans_sm80_bespoke"] = cb
        print(f"  [FP16 GEMM 4096^3] {'cubeans_sm80_bespoke':26s}: {cb['ms']:7.3f} ms | {cb['tflops']:6.2f} TFLOPS | regs={cb['regs']} spill={cb['spill_bytes']}B smem={cb['smem_bytes']}B", flush=True)
    else:
        w2["cubeans_sm80_bespoke"] = cb
        print(f"  [FP16 GEMM 4096^3] cubeans_sm80_bespoke skipped/note: {cb}", flush=True)
    bench["workloads"]["fp16_gemm_4096"] = w2
    del A16, B16; torch.cuda.empty_cache()

    # 3) Fused BF16 Linear+Bias+Exact ERF-GELU 4096^3 (matches examples/bf16_linear_gelu.bean!)
    w3 = {}
    for label, opts, v02_q in [
        ("bean_v02_16x16", None, [1, 1, 1, 1, 4, 2]),
        ("bean_v03_128x128_s3", {"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"}, None),
    ]:
        iters = 5 if "v02" in label else 25
        wu = 3 if "v02" in label else 10
        r = _run_bean(label, "bf16_linear_gelu", {"M": M, "N": N, "K": K}, opts=opts, v02_q=v02_q, iters=iters, warmup=wu)
        tflops = flops / (r["cand_ms"] * 1e9)
        w3[label] = {"ms": r["cand_ms"], "tflops": round(tflops, 2), "regs": r["regs"], "spill_bytes": r["spill_bytes"], "smem_bytes": r["smem_bytes"]}
        print(f"  [BF16 Linear+GELU] {label:26s}: {r['cand_ms']:7.3f} ms | {tflops:6.2f} TFLOPS | regs={r['regs']} spill={r['spill_bytes']}B", flush=True)
    X = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    W = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(N, dtype=torch.bfloat16, device="cuda")
    pt_g_ms = _bench_pytorch_ms(lambda: F.gelu(F.linear(X, W, b), approximate="none"), iters=25, warmup=10)
    w3["pytorch_linear_gelu_exact"] = {"ms": round(pt_g_ms, 4), "tflops": round(flops / (pt_g_ms * 1e9), 2)}
    print(f"  [BF16 Linear+GELU] {'pytorch_linear_gelu_exact':26s}: {pt_g_ms:7.3f} ms | {flops/(pt_g_ms*1e9):6.2f} TFLOPS", flush=True)
    bench["workloads"]["bf16_linear_gelu_4096"] = w3
    del X, W, b; torch.cuda.empty_cache()

    # 4) Split-K Tall/Skinny BF16 GEMM (M=256, N=256, K=16384 — outputs reset via cudaMemsetAsync before every timed launch!)
    Ms, Ns, Ks = 256, 256, 16384
    flops_sk = 2.0 * Ms * Ns * Ks
    w4 = {}
    for sk in (1, 2, 4):
        lbl = f"bean_v03_64x64_splitk{sk}"
        r = _run_bean(lbl, "bf16_gemm_f32", {"M": Ms, "N": Ns, "K": Ks},
                      opts={"p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 3, "c0.split_k": sk}, iters=25, warmup=10)
        tflops = flops_sk / (r["cand_ms"] * 1e9)
        w4[lbl] = {"ms": r["cand_ms"], "tflops": round(tflops, 2), "regs": r["regs"], "spill_bytes": r["spill_bytes"]}
        print(f"  [Split-K 256x256x16K] {lbl:23s}: {r['cand_ms']:7.3f} ms | {tflops:6.2f} TFLOPS | regs={r['regs']}", flush=True)
    As = torch.randn(Ms, Ks, dtype=torch.bfloat16, device="cuda")
    Bs = torch.randn(Ns, Ks, dtype=torch.bfloat16, device="cuda")
    pt_sk_ms = _bench_pytorch_ms(lambda: F.linear(As, Bs), iters=25, warmup=10)
    w4["pytorch_cublas_bf16"] = {"ms": round(pt_sk_ms, 4), "tflops": round(flops_sk / (pt_sk_ms * 1e9), 2)}
    print(f"  [Split-K 256x256x16K] {'pytorch_cublas_bf16':23s}: {pt_sk_ms:7.3f} ms | {flops_sk/(pt_sk_ms*1e9):6.2f} TFLOPS", flush=True)
    bench["workloads"]["splitk_256x256x16384"] = w4
    del As, Bs; torch.cuda.empty_cache()

    # 5) Fused BF16 Dual-Projection SwiGLU MLP (M=2048, N=4096, K=4096)
    Mm, Nm, Km = 2048, 4096, 4096
    flops_mlp = 4.0 * Mm * Nm * Km
    w5 = {}
    r_mlp = _run_bean("bean_v03_64x128_s3", "bf16_swiglu_mlp", {"M": Mm, "N": Nm, "K": Km},
                      opts={"p0.tile_m": 64, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3, "p0.cta_order": "swizzle4"}, iters=20, warmup=10)
    w5["bean_v03_64x128_s3"] = {"ms": r_mlp["cand_ms"], "tflops": round(flops_mlp / (r_mlp["cand_ms"] * 1e9), 2), "regs": r_mlp["regs"], "spill_bytes": r_mlp["spill_bytes"]}
    Xm = torch.randn(Mm, Km, dtype=torch.bfloat16, device="cuda")
    Wg = torch.randn(Nm, Km, dtype=torch.bfloat16, device="cuda")
    Wu = torch.randn(Nm, Km, dtype=torch.bfloat16, device="cuda")
    bg = torch.randn(Nm, dtype=torch.bfloat16, device="cuda")
    bu = torch.randn(Nm, dtype=torch.bfloat16, device="cuda")
    pt_mlp_ms = _bench_pytorch_ms(lambda: F.silu(F.linear(Xm, Wg, bg)) * F.linear(Xm, Wu, bu), iters=20, warmup=10)
    w5["pytorch_swiglu_eager"] = {"ms": round(pt_mlp_ms, 4), "tflops": round(flops_mlp / (pt_mlp_ms * 1e9), 2)}
    print(f"  [BF16 SwiGLU 2Kx4Kx4K] bean_v03_64x128_s3     : {r_mlp['cand_ms']:7.3f} ms | {w5['bean_v03_64x128_s3']['tflops']:6.2f} TFLOPS | regs={r_mlp['regs']} spill={r_mlp['spill_bytes']}B", flush=True)
    print(f"  [BF16 SwiGLU 2Kx4Kx4K] pytorch_swiglu_eager   : {pt_mlp_ms:7.3f} ms | {w5['pytorch_swiglu_eager']['tflops']:6.2f} TFLOPS", flush=True)
    bench["workloads"]["bf16_swiglu_mlp"] = w5
    del Xm, Wg, Wu, bg, bu; torch.cuda.empty_cache()

    # 6) BF16 FLCE (BT=1024, D=1024, V=16384 — zero [BT,V] logits materialisation!)
    BT, Df, Vf = 1024, 1024, 16384
    flops_flce = 2.0 * BT * Df * Vf
    w6 = {}
    for label, opts in [
        ("bean_v02_fma_s2", {"c0.mma_mode": "fma", "f0.pipe_stages": 2}),
        ("bean_v03_tc_s3", {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "f0.pipe_stages": 3}),
    ]:
        iters = 5 if "v02" in label else 20
        wu = 3 if "v02" in label else 10
        r = _run_bean(label, "bf16_flce", {"BT": BT, "D": Df, "V": Vf}, opts=opts, iters=iters, warmup=wu)
        tf = flops_flce / (r["cand_ms"] * 1e9)
        w6[label] = {"ms": r["cand_ms"], "tflops": round(tf, 2), "regs": r["regs"], "spill_bytes": r["spill_bytes"], "smem_bytes": r["smem_bytes"]}
        print(f"  [BF16 FLCE 1Kx1Kx16K] {label:23s}: {r['cand_ms']:7.3f} ms | {tf:6.2f} TFLOPS | regs={r['regs']} spill={r['spill_bytes']}B", flush=True)
    H = torch.randn(BT, Df, dtype=torch.bfloat16, device="cuda")
    Wf = torch.randn(Vf, Df, dtype=torch.bfloat16, device="cuda")
    tgt = torch.randint(0, Vf, (BT,), dtype=torch.int64, device="cuda")
    pt_flce_ms = _bench_pytorch_ms(lambda: F.cross_entropy(F.linear(H, Wf).float(), tgt, reduction="none"), iters=20, warmup=10)
    w6["pytorch_linear_ce_eager"] = {"ms": round(pt_flce_ms, 4), "tflops": round(flops_flce / (pt_flce_ms * 1e9), 2)}
    print(f"  [BF16 FLCE 1Kx1Kx16K] {'pytorch_linear_ce_eager':23s}: {pt_flce_ms:7.3f} ms | {flops_flce/(pt_flce_ms*1e9):6.2f} TFLOPS", flush=True)
    bench["workloads"]["bf16_flce_1024x1024x16384"] = w6
    del H, Wf, tgt; torch.cuda.empty_cache()

    # 7) 4D BF16 GQA Causal FlashAttention (B=4, H=16, H_kv=4, N=1024, M=1024, D=64, exact head_scale=1/sqrt(64))
    B, Hh, Hkv, Nq, Mkv, Da = 4, 16, 4, 1024, 1024, 64
    flops_attn = 2.0 * B * Hh * Nq * Mkv * Da
    head_scale_bytes = struct.pack(f"<{Hh}f", *([1.0 / math.sqrt(Da)] * Hh))
    w7 = {}
    for label, opts in [
        ("bean_v02_tq1_fma", {"p0.tile_q": 1, "f0.mma_mode": "fma"}),
        ("bean_v03_tq32_tc_s2", {"p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2}),
        ("bean_v03_tq64_tc_s2", {"p0.tile_q": 64, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2}),
    ]:
        iters = 5 if "v02" in label else 25
        wu = 3 if "v02" in label else 10
        r = _run_bean(
            label, "gqa_flash_attn_bf16", {"B": B, "H": Hh, "H_kv": Hkv, "N": Nq, "M": Mkv, "D": Da},
            opts=opts, iters=iters, warmup=wu, tensor_overrides={"head_scale": head_scale_bytes},
        )
        tf = flops_attn / (r["cand_ms"] * 1e9)
        w7[label] = {"ms": r["cand_ms"], "tflops": round(tf, 2), "regs": r["regs"], "spill_bytes": r["spill_bytes"], "smem_bytes": r["smem_bytes"]}
        print(f"  [BF16 GQA Causal N=1K] {label:22s}: {r['cand_ms']:7.3f} ms | {tf:6.2f} TFLOPS | regs={r['regs']} spill={r['spill_bytes']}B", flush=True)
    Q = torch.randn(B, Hh, Nq, Da, dtype=torch.bfloat16, device="cuda")
    K = torch.randn(B, Hkv, Mkv, Da, dtype=torch.bfloat16, device="cuda")
    V = torch.randn(B, Hkv, Mkv, Da, dtype=torch.bfloat16, device="cuda")
    pt_sdpa_ms = _bench_pytorch_ms(lambda: F.scaled_dot_product_attention(Q, K, V, is_causal=True, enable_gqa=True), iters=25, warmup=10)
    w7["pytorch_sdpa_gqa"] = {"ms": round(pt_sdpa_ms, 4), "tflops": round(flops_attn / (pt_sdpa_ms * 1e9), 2)}
    print(f"  [BF16 GQA Causal N=1K] {'pytorch_sdpa_gqa':22s}: {pt_sdpa_ms:7.3f} ms | {flops_attn/(pt_sdpa_ms*1e9):6.2f} TFLOPS", flush=True)
    bench["workloads"]["bf16_gqa_causal_1024_d64"] = w7
    del Q, K, V; torch.cuda.empty_cache()

    return bench


# ---------------------------------------------------------------------------
# Phase 4: Schedule-Space Diversity Audit across Patterns 2, 3, 4
# ---------------------------------------------------------------------------

def run_diversity_audit(progs) -> Dict[str, Any]:
    print("\n=== PHASE 4: Schedule-Space Diversity Audit (Patterns 2, 3, 4 on sm_86) ===", flush=True)
    hw = gpu_info_for_arch("sm_86")
    lim = HardwareLimits.for_target("cuda", hw)
    audits = {}
    for key in ("bf16_linear_gelu", "bf16_gemm_f32", "bf16_flce", "gqa_flash_attn_bf16"):
        tp = typecheck_program(progs[key])
        sc = derive_schedule_schema(tp, target="cuda")
        a = audit_schedule_diversity(tp, sc, n_samples=150, seed=42, limits=lim, hw=hw)
        audits[key] = a
        print(
            f"  {key:22s}: dim={a['schema_dim']:2d} pruned={a['pruned_knobs']} | "
            f"valid={a['valid_samples']}/150 -> canon={a['distinct_canonical_q']} -> "
            f"kir={a['distinct_kir_fingerprints']} -> emitted={a['distinct_emitted_kernels']}",
            flush=True,
        )
        assert a["distinct_emitted_kernels"] == a["distinct_kir_fingerprints"]
    return audits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-sanitizer", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    progs = load_programs()
    devices = detect_all_cuda_devices()
    assert devices, "No CUDA devices detected!"

    rtx_idx = max(range(len(devices)), key=lambda i: devices[i].compute_cap)
    rtx_dev = str(rtx_idx)

    report: Dict[str, Any] = {
        "devices": [
            {"pci_idx": i, "name": d.device_name, "sm": f"sm_{d.compute_cap}", "optin_smem": d.max_smem_per_block_optin}
            for i, d in enumerate(devices)
        ]
    }
    report["differential"] = run_differential_suite(progs, devices, rtx_dev)
    report["large_shape_validation"] = run_large_shape_validation(progs, devices, rtx_dev)
    if not args.skip_sanitizer:
        report["sanitizer"] = run_sanitizer_suite(progs, rtx_dev)
    if not args.skip_bench:
        report["benchmarks"] = run_benchmarks(progs, rtx_dev)
    report["diversity"] = run_diversity_audit(progs)

    if args.json:
        args.json.write_text(json.dumps(report, indent=2))
        print(f"\nSaved full JSON report to {args.json}")
    print("\nALL BEAN v0.3 GPU VALIDATION, SANITIZER & BENCHMARK CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
