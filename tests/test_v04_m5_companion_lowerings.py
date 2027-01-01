#!/usr/bin/env python3
"""Bean v0.4 Milestone 5 (Item 10) — Companion Performance Lowerings Test Suite.

Covers:
  1. High-bandwidth Decode GEMV / Skinny GEMM (`M in {1, 2, 4, 8, 16}`, regular & irregular
     `K in {192, 257, 1024}`, `split_k in {1, 4}`) for:
       - FP32, BF16, FP16, FP8 (`f8e4m3`) via Pattern-3 `skinny_gemv=1` KernelIR lowering
         (128-bit `KVecLoadPack`, warp-butterfly `KWarpReduce(Sum)`, Split-K `atomicAdd`,
         scalar tail for irregular `K`, residual add, multi-contract Gate+Up+SwiGLU & QKV).
       - NVFP4 (`block_size=16`, UE4M3 scales + FP32 global scale, including odd `K/16` tail
         `K=272`) and MXFP4 (`block_size=32`, E8M0 scales) via `emit_fp4_decode_gemv_cuda`.
     Physically executed on RTX 3090 (`sm_86`, device 0) AND portable `<sm_70` / `<sm_120`
     fallback physically executed on GTX 1070 Ti (`sm_61`, device 1 via raw CUDA C++).
  2. Generalized Fused Multi-GEMM / Prologue / Epilogue & Pattern-4 Backward `dQ` (`D=64, 128`):
       - Fused Gate+Up GEMM + SwiGLU (`examples/fused_swiglu_linear.bean`, FP32 & BF16),
       - FLCE backward `dH` (`examples/flce_bwd_dh.bean`, FP32 & BF16, `D=64` & `D=128`),
       - Fused QKV + RoPE, RMSNorm, per-token dynamic FP8 (`quant_f8e4m3`) & INT8 (`quant_i8`),
         and fused GEMM + per-token FP8 quantization,
       - Pattern-4 TC-MMA FlashAttention backward `dQ` (two contractions + `SumVec(D)`, `D=64`
         and `D=128`, verifying `recommended_high_perf_vector()` preserves `p_reuse='reg_frag'`),
       - Explicit non-contiguous tensor stride views (`X[clamp_idx(b * stride_b + r * stride_r + c, Total)]`).
  3. `compute-sanitizer --tool memcheck` (0 errors) across `skinny_gemv` (Split-K + irregular K),
     NVFP4/MXFP4 decode GEMV, fused Gate+Up+SwiGLU, per-token quant, and Pattern-4 `dQ` (`D=128`).
  4. `MegaEnvelope` compatibility (pre-compile + `emit_cuda_device_tile` + real `nvcc`
     post-compile validation with 0 register spills), `strict_v1` Lean 4 verification,
     CPU & ROCm backend emission checks, and v0.2 schedule-vector backward compatibility.
"""

from __future__ import annotations

import ctypes as ct
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / "src")]

from bean_ast import parse_bean_file, parse_bean_source
from bean_emit import (
    emit_cpu,
    emit_cuda,
    emit_cuda_device_tile,
    emit_rocm,
)
from bean_fp4 import (
    decode_f8e4m3,
    emit_fp4_decode_gemv_cuda,
    encode_f8e4m3_rne,
    quantize_mxfp4_matrix,
    quantize_nvfp4_matrix,
    ref_block_scaled_matmul_fp4,
)
from bean_kir import KAssign, KBinOp, KDeclScalar, KLit, KVar
from bean_lower import lower_typed_program
from bean_mega_verify import inspect_cuda_ptxas_resources
from bean_sched import (
    MegaEnvelope,
    derive_schedule_schema,
    validate_compiled_mega_envelope,
)
from bean_typecheck import typecheck_program
from bean_verify_strict import verify_ml_strict


# ---------------------------------------------------------------------------
# Hardware Detection Helpers (RTX 3090 sm_86 + GTX 1070 Ti sm_61)
# ---------------------------------------------------------------------------

def _detect_cuda_devices_cc() -> Dict[int, Tuple[int, int]]:
    """Query CUDA runtime device IDs and compute capabilities without requiring PyTorch."""
    if shutil.which("nvcc") is None:
        return {}
    try:
        import torch
        if torch.cuda.is_available():
            return {i: torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}
    except Exception:
        pass
    return {}


_CUDA_DEVICES = _detect_cuda_devices_cc()
_SM86_DEV = next((i for i, cc in _CUDA_DEVICES.items() if cc[0] >= 8), None)
_SM61_DEV = next((i for i, cc in _CUDA_DEVICES.items() if cc == (6, 1)), None)


def _eval_grid_expr(expr: str, dims: Dict[str, int]) -> int:
    val = eval(expr, {"__builtins__": {}}, dict(dims))
    return max(1, int(val))


def _c_param_type(dtype: str) -> str:
    return {
        "f32": "float",
        "i32": "int",
        "bf16": "unsigned short",
        "f16": "unsigned short",
        "f8e4m3": "unsigned char",
        "f8e5m2": "unsigned char",
        "i8": "signed char",
        "u8": "unsigned char",
    }[dtype]


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    rounding = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    return ((u32 + rounding) >> 16).astype(np.uint16)


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return (np.asarray(arr, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def _f32_to_f16_u16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float16).view(np.uint16)


def _f16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.uint16).view(np.float16).astype(np.float32)


def _encode_f8e4m3_arr(arr: np.ndarray) -> np.ndarray:
    flat = np.asarray(arr, dtype=np.float32).ravel()
    out = np.empty(flat.shape, dtype=np.uint8)
    for i, v in enumerate(flat):
        out[i] = encode_f8e4m3_rne(float(v), unsigned_scale=False)
    return out.reshape(arr.shape)


def _decode_f8e4m3_arr(arr: np.ndarray) -> np.ndarray:
    flat = np.asarray(arr, dtype=np.uint8).ravel()
    out = np.empty(flat.shape, dtype=np.float32)
    for i, b in enumerate(flat):
        out[i] = decode_f8e4m3(int(b), unsigned_scale=False)
    return out.reshape(arr.shape)


def _compile_and_run_cuda_host(
    km,
    kernel_name: str,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
    *,
    arch: str = "sm_86",
    device_id: int = 0,
    run_sanitizer: bool = False,
) -> Dict[str, np.ndarray]:
    """Compile a Bean KernelModule to a standalone CUDA shared library (and optional
    Compute Sanitizer binary) and execute physically on `device_id` via raw CUDA runtime API.

    Works on BOTH RTX 3090 (`sm_86`, device 0) AND GTX 1070 Ti (`sm_61`, device 1) with zero
    PyTorch dependency on the target device!
    """
    cu_src = emit_cuda(km, kernel_name)
    smem = int(km.launch.dynamic_smem_bytes)
    thr = int(km.launch.threads_per_cta)
    gx = _eval_grid_expr(km.launch.grid_expr[0], dims)
    gy = _eval_grid_expr(km.launch.grid_expr[1], dims)
    gz = _eval_grid_expr(km.launch.grid_expr[2], dims)
    atomic_outs = set(km.launch.atomic_outputs)

    # Build raw CUDA C++ launcher taking host pointers + runtime dims + device_id
    sig_parts: List[str] = []
    call_args: List[str] = []
    alloc_lines: List[str] = []
    free_lines: List[str] = []
    d2h_lines: List[str] = []

    def _numel(shape: List[str]) -> int:
        n = 1
        for s in shape:
            n *= dims[s] if isinstance(s, str) and s in dims else int(s)
        return n

    host_argtypes = []
    host_cargs = []
    out_arrays: Dict[str, np.ndarray] = {}

    for p in km.params:
        ctype = _c_param_type(p.dtype)
        if not p.shape:
            sig_parts.append(f"{ctype} {p.name}")
            call_args.append(p.name)
            if p.dtype == "i32":
                host_argtypes.append(ct.c_int)
                host_cargs.append(ct.c_int(int(inputs[p.name])))
            else:
                host_argtypes.append(ct.c_float)
                host_cargs.append(ct.c_float(float(inputs[p.name])))
            continue

        ne = _numel(p.shape)
        if p.is_output:
            np_dt = {
                "f32": np.float32,
                "i32": np.int32,
                "bf16": np.uint16,
                "f16": np.uint16,
                "f8e4m3": np.uint8,
                "f8e5m2": np.uint8,
                "i8": np.int8,
                "u8": np.uint8,
            }[p.dtype]
            out_shape = tuple(dims[s] if isinstance(s, str) and s in dims else int(s) for s in p.shape)
            arr = np.zeros(out_shape, dtype=np_dt)
            out_arrays[p.name] = arr
            sig_parts.append(f"{ctype}* h_{p.name}")
            host_argtypes.append(ct.c_void_p)
            host_cargs.append(ct.c_void_p(arr.ctypes.data))
            alloc_lines.append(f"  {ctype}* d_{p.name} = nullptr;")
            alloc_lines.append(f"  if ((err = cudaMalloc(&d_{p.name}, (size_t){ne} * sizeof({ctype}))) != cudaSuccess) return (int)err;")
            if p.name in atomic_outs or km.launch.uses_atomic:
                alloc_lines.append(f"  if ((err = cudaMemset(d_{p.name}, 0, (size_t){ne} * sizeof({ctype}))) != cudaSuccess) return (int)err;")
            d2h_lines.append(f"  if (err == cudaSuccess) err = cudaMemcpy(h_{p.name}, d_{p.name}, (size_t){ne} * sizeof({ctype}), cudaMemcpyDeviceToHost);")
            free_lines.append(f"  cudaFree(d_{p.name});")
            call_args.append(f"d_{p.name}")
        else:
            arr = np.ascontiguousarray(inputs[p.name])
            sig_parts.append(f"const {ctype}* h_{p.name}")
            host_argtypes.append(ct.c_void_p)
            host_cargs.append(ct.c_void_p(arr.ctypes.data))
            alloc_lines.append(f"  {ctype}* d_{p.name} = nullptr;")
            alloc_lines.append(f"  if ((err = cudaMalloc(&d_{p.name}, (size_t){ne} * sizeof({ctype}))) != cudaSuccess) return (int)err;")
            alloc_lines.append(f"  if ((err = cudaMemcpy(d_{p.name}, h_{p.name}, (size_t){ne} * sizeof({ctype}), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;")
            free_lines.append(f"  cudaFree(d_{p.name});")
            call_args.append(f"d_{p.name}")

    for d in km.dim_args:
        sig_parts.append(f"int {d}")
        call_args.append(d)
        host_argtypes.append(ct.c_int)
        host_cargs.append(ct.c_int(int(dims[d])))

    sig_parts.append("int device_id")
    host_argtypes.append(ct.c_int)
    host_cargs.append(ct.c_int(int(device_id)))

    optin_stmt = (
        f"  if ({smem} > 48 * 1024) {{\n"
        f"    cudaFuncSetAttribute({kernel_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});\n"
        f"  }}\n"
        if smem > 48 * 1024
        else ""
    )

    launcher_src = (
        "#include <cuda_runtime.h>\n"
        + cu_src
        + f"""
extern "C" int launch_{kernel_name}({", ".join(sig_parts)}) {{
  cudaError_t err = cudaSetDevice(device_id);
  if (err != cudaSuccess) return (int)err;
{chr(10).join(alloc_lines)}
{optin_stmt}  dim3 grid({gx}, {gy}, {gz});
  dim3 block({thr}, 1, 1);
  {kernel_name}<<<grid, block, {smem}>>>({", ".join(call_args)});
  err = cudaGetLastError();
  if (err == cudaSuccess) err = cudaDeviceSynchronize();
{chr(10).join(d2h_lines)}
{chr(10).join(free_lines)}
  return (int)err;
}}
"""
    )

    with tempfile.TemporaryDirectory(prefix=f"bean_m5_{kernel_name}_") as td:
        cu_p = Path(td) / f"{kernel_name}.cu"
        so_p = Path(td) / f"{kernel_name}.so"
        cu_p.write_text(launcher_src, encoding="utf-8")
        subprocess.run(
            ["nvcc", "-std=c++17", "-O3", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
            check=True,
            capture_output=True,
            text=True,
        )
        lib = ct.CDLL(str(so_p))
        fn = getattr(lib, f"launch_{kernel_name}")
        fn.argtypes = host_argtypes
        fn.restype = ct.c_int
        rc = fn(*host_cargs)
        if rc != 0:
            raise RuntimeError(f"CUDA kernel {kernel_name} ({arch}, dev={device_id}) failed with cudaError={rc}")

        if run_sanitizer and shutil.which("compute-sanitizer") is not None:
            # Build standalone sanitizer binary calling the exact same kernel & dimensions
            main_inits = []
            main_args = []
            main_frees = []
            for p in km.params:
                ctype = _c_param_type(p.dtype)
                if not p.shape:
                    val_s = str(int(inputs[p.name])) if p.dtype == "i32" else f"{float(inputs[p.name]):.9g}f"
                    main_args.append(val_s)
                else:
                    ne = _numel(p.shape)
                    main_inits.append(f"  {ctype}* h_{p.name} = ({ctype}*)calloc({ne}, sizeof({ctype}));")
                    main_args.append(f"h_{p.name}")
                    main_frees.append(f"  free(h_{p.name});")
            for d in km.dim_args:
                main_args.append(str(int(dims[d])))
            main_args.append(str(int(device_id)))
            san_cu = Path(td) / f"{kernel_name}_san.cu"
            san_bin = Path(td) / f"{kernel_name}_san"
            san_cu.write_text(
                "#include <stdlib.h>\n"
                + launcher_src
                + f"""
int main() {{
{chr(10).join(main_inits)}
  int rc = launch_{kernel_name}({", ".join(main_args)});
{chr(10).join(main_frees)}
  return rc;
}}
""",
                encoding="utf-8",
            )
            subprocess.run(
                ["nvcc", "-std=c++17", "-O3", f"-arch={arch}", str(san_cu), "-o", str(san_bin)],
                check=True,
                capture_output=True,
                text=True,
            )
            san = subprocess.run(
                ["compute-sanitizer", "--tool", "memcheck", str(san_bin)],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if san.returncode != 0 or "0 errors" not in san.stdout:
                raise AssertionError(
                    f"Compute Sanitizer failed on {kernel_name} ({arch}):\n{san.stdout}\n{san.stderr}"
                )

    return out_arrays


# ---------------------------------------------------------------------------
# Pure-Bean Kernel Specifications (Zero Operator-Name Hardcoding!)
# ---------------------------------------------------------------------------

GEMM_F32_SRC = """
bean gemm_f32(X: f32[M, K], W: f32[N, K]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Y[m, n] := contract(X[m, :], W[n, :]^T)
    }
  }
}
"""

GEMM_RESIDUAL_F32_SRC = """
bean gemm_res_f32(X: f32[M, K], W: f32[N, K], R: f32[M, N], B: f32[N]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Y[m, n] := contract(X[m, :], W[n, :]^T) + B[n] + R[m, n]
    }
  }
}
"""

GEMM_BF16_SRC = """
bean gemm_bf16(X: bf16[M, K], W: bf16[N, K]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Y[m, n] := contract(X[m, :], W[n, :]^T)
    }
  }
}
"""

GEMM_F16_SRC = """
bean gemm_f16(X: f16[M, K], W: f16[N, K]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Y[m, n] := contract(X[m, :], W[n, :]^T)
    }
  }
}
"""

GEMM_FP8_SRC = """
bean gemm_fp8(X: f8e4m3[M, K], W: f8e4m3[N, K]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Y[m, n] := contract(X[m, :], W[n, :]^T)
    }
  }
}
"""

QKV_ROPE_FUSED_SRC = """
bean qkv_rope_fused(
    X: f32[T, K],
    Wq0: f32[Dh, K], Wq1: f32[Dh, K],
    Wk0: f32[Dh, K], Wk1: f32[Dh, K],
    Wv0: f32[Dh, K], Wv1: f32[Dh, K],
    Cos: f32[T, Dh], Sin: f32[T, Dh]
) -> (Q0: f32[T, Dh], Q1: f32[T, Dh], K0: f32[T, Dh], K1: f32[T, Dh], V0: f32[T, Dh], V1: f32[T, Dh]) {
  par t in 0..T {
    par d in 0..Dh {
      let q0 = contract(X[t, :], Wq0[d, :]^T)
      let q1 = contract(X[t, :], Wq1[d, :]^T)
      let k0 = contract(X[t, :], Wk0[d, :]^T)
      let k1 = contract(X[t, :], Wk1[d, :]^T)
      let v0 = contract(X[t, :], Wv0[d, :]^T)
      let v1 = contract(X[t, :], Wv1[d, :]^T)
      let c = Cos[t, d]
      let s = Sin[t, d]
      Q0[t, d] := q0 * c - q1 * s
      Q1[t, d] := q1 * c + q0 * s
      K0[t, d] := k0 * c - k1 * s
      K1[t, d] := k1 * c + k0 * s
      V0[t, d] := v0
      V1[t, d] := v1
    }
  }
}
"""

PER_TOKEN_QUANT_FP8_SRC = """
bean per_token_quant_fp8(X: f32[M, D]) -> (Q: f8e4m3[M, D], Yfq: f32[M, D], S: f32[M]) {
  par r in 0..M {
    let amax = tile_fold c in 0..D using Max { abs(X[r, c]) }
    let sc = max(amax / 448.0, 1e-12)
    S[r] := sc
    par c in 0..D {
      Q[r, c] := f8e4m3(X[r, c] / sc)
      Yfq[r, c] := quant_f8e4m3(X[r, c], sc)
    }
  }
}
"""

PER_TOKEN_QUANT_I8_SRC = """
bean per_token_quant_i8(X: f32[M, D]) -> (Q: i8[M, D], Yfq: f32[M, D], S: f32[M]) {
  par r in 0..M {
    let amax = tile_fold c in 0..D using Max { abs(X[r, c]) }
    let sc = max(amax / 127.0, 1e-12)
    S[r] := sc
    par c in 0..D {
      Q[r, c] := i8(X[r, c] / sc)
      Yfq[r, c] := quant_i8(X[r, c], sc)
    }
  }
}
"""

GEMM_PER_TOKEN_QUANT_FP8_SRC = """
bean gemm_per_token_quant_fp8(X: f32[M, K], W: f32[N, K]) -> (Q: f8e4m3[M, N], Yfq: f32[M, N], S: f32[M]) {
  par m in 0..M {
    let amax = tile_fold n in 0..N using Max {
      abs(contract(X[m, :], W[n, :]^T))
    }
    let sc = max(amax / 448.0, 1e-12)
    S[m] := sc
    par n in 0..N {
      let y = contract(X[m, :], W[n, :]^T)
      Q[m, n] := f8e4m3(y / sc)
      Yfq[m, n] := quant_f8e4m3(y, sc)
    }
  }
}
"""

ATTN_BWD_DQ_2C_BF16_SRC = """
bean attn_bwd_dq_2c(
    Q: bf16[B, H, Sq, D],
    K: bf16[B, H, Sk, D],
    V: bf16[B, H, Sk, D],
    dO: bf16[B, H, Sq, D],
    LSE: f32[B, H, Sq],
    Delta: f32[B, H, Sq],
    scale: f32
) -> (dQ: bf16[B, H, Sq, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..Sq {
        let dq_vec = tile_fold j in 0..Sk using SumVec(D) {
          let s = contract(Q[b, h, q, :], K[b, h, j, :]^T) * scale
          let dp = contract(dO[b, h, q, :], V[b, h, j, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * scale
          ds * K[b, h, j, :]
        }
        par d in 0..D {
          dQ[b, h, q, d] := dq_vec[d]
        }
      }
    }
  }
}
"""

STRIDED_VIEW_SRC = """
bean strided_view_scale(
    X: f32[Total],
    stride_b: i32,
    stride_r: i32,
    alpha: f32
) -> (Y: f32[B, R, C]) {
  par b in 0..B {
    par r in 0..R {
      par c in 0..C {
        let idx = clamp_idx(b * stride_b + r * stride_r + c, Total)
        Y[b, r, c] := X[idx] * alpha
      }
    }
  }
}
"""


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------

class TestV04M5CompanionLowerings(unittest.TestCase):
    # =========================================================================
    # 1. Schedule Backward Compatibility, Canonicalization, MegaEnvelope & Lean
    # =========================================================================

    def test_v02_schedule_compat_and_skinny_knob_canonicalization(self) -> None:
        # Verify v0.2 schedule vectors stay 100% prefix-compatible on Pattern 3 kernels
        p_f32 = parse_bean_source(GEMM_F32_SRC)
        tp_f32 = typecheck_program(p_f32)
        sch_f32 = derive_schedule_schema(tp_f32, target="cuda")
        self.assertEqual([k.key for k in sch_f32.knobs[:5]], ["p0.tile_m", "p1.tile_n", "c0.tile_k", "c0.swz_B", "c0.unroll"])
        self.assertEqual(sch_f32.legacy_v02_dim, 5)
        self.assertIn("c0.skinny_gemv", [k.key for k in sch_f32.knobs])
        self.assertIn("c0.split_k", [k.key for k in sch_f32.knobs])
        # Unpacking a 5-element v0.2 vector fills skinny_gemv=0, split_k=1
        u_v02 = sch_f32.unpack([1, 1, 1, 4, 2])
        self.assertEqual(u_v02["c0.skinny_gemv"], 0)
        self.assertEqual(u_v02["c0.split_k"], 1)

        # Canonicalization collapses inactive SMEM knobs under skinny_gemv=1 and is idempotent
        s_sk = dict(u_v02)
        s_sk["c0.skinny_gemv"] = 1
        s_sk["c0.swz_B"] = 4
        s_sk["c0.tile_k"] = 64
        s_sk["c0.split_k"] = 4
        q_c1 = sch_f32.canonicalize(sch_f32.pack(s_sk))
        q_c2 = sch_f32.canonicalize(q_c1)
        self.assertEqual(q_c1, q_c2)
        u_c = sch_f32.unpack(q_c1)
        self.assertEqual(u_c["c0.skinny_gemv"], 1)
        self.assertEqual(u_c["c0.split_k"], 4)
        self.assertEqual(u_c["c0.swz_B"], 0)

        # Verify BF16 Pattern-3 v0.2 compatibility preserved
        p_blg = parse_bean_file(str(_ROOT / "examples/bf16_linear_gelu.bean"))
        tp_blg = typecheck_program(p_blg)
        sch_blg = derive_schedule_schema(tp_blg, target="cuda")
        self.assertIsNotNone(sch_blg.legacy_v02_dim)
        self.assertIn("c0.skinny_gemv", [k.key for k in sch_blg.knobs])
        q_v02_blg = [0] * sch_blg.legacy_v02_dim
        self.assertEqual(sch_blg.unpack(q_v02_blg)["c0.skinny_gemv"], 0)

        # Verify fused_swiglu_linear has skinny_gemv active and v0.2 prefix preserved
        p_sw = parse_bean_file(str(_ROOT / "examples/fused_swiglu_linear.bean"))
        tp_sw = typecheck_program(p_sw)
        sch_sw = derive_schedule_schema(tp_sw, target="cuda")
        self.assertIn("c0.skinny_gemv", [k.key for k in sch_sw.knobs])
        self.assertIsNotNone(sch_sw.legacy_v02_dim)

    def test_skinny_gemv_mega_envelope_and_device_tile_and_strict_v1(self) -> None:
        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=96, max_smem_bytes=49152)
        for nm, src in (
            ("gemm_f32", GEMM_F32_SRC),
            ("gemm_bf16", GEMM_BF16_SRC),
            ("gemm_fp8", GEMM_FP8_SRC),
            ("fused_swiglu_linear", (_ROOT / "examples/fused_swiglu_linear.bean").read_text()),
        ):
            with self.subTest(kernel=nm):
                prog = parse_bean_source(src)
                tp = typecheck_program(prog)
                sch = derive_schedule_schema(tp, target="cuda", mega_envelope=env)
                s = sch.unpack(sch.default_vector())
                s["c0.skinny_gemv"] = 1
                q = sch.pack(s)
                km = lower_typed_program(tp, "cuda", s, q, mega_envelope=env)
                self.assertEqual(km.launch.threads_per_cta, 128)
                self.assertEqual(km.launch.dynamic_smem_bytes, 0)
                pre = env.check_pre_compile(km)
                self.assertTrue(pre.feasible, f"{nm}: {pre.reasons}")

                cu_tile, contract = emit_cuda_device_tile(km, nm, return_contract=True)
                self.assertEqual(contract.block_threads, 128)
                self.assertEqual(contract.smem_bytes, 0)
                self.assertTrue(contract.early_returns_eliminated)
                self.assertTrue(contract.uniform_collectives)
                self.assertIn(f"void {nm}_tile(", cu_tile)

                # Standalone CUDA emission: verify 128-bit vector loads + warp butterfly + strict_v1 Lean 4!
                cu = emit_cuda(km, nm)
                self.assertIn("__shfl_xor_sync", cu)
                self.assertTrue("float4" in cu or "uint4" in cu)

                if shutil.which("nvcc") is not None:
                    post = validate_compiled_mega_envelope(cu, nm, env, dynamic_smem_bytes=0)
                    self.assertTrue(post.compiled, post.error)
                    self.assertTrue(post.compliant, f"{nm} envelope violation: {post.reasons}")
                    self.assertEqual(post.actual_spill_bytes, 0)

                # Full Lean 4 strict_v1 verification (end-to-end semantic + safety proof!)
                res_lean = verify_ml_strict(prog, km, cu, kernel_name=nm)
                self.assertTrue(res_lean.ok, f"strict_v1 failed on {nm}: {res_lean.error}")
                self.assertNotIn("sorryAx", res_lean.axioms)

                # ROCm HIP emission check
                sch_r = derive_schedule_schema(tp, target="rocm")
                sr = sch_r.unpack(sch_r.default_vector())
                sr["c0.skinny_gemv"] = 1
                km_r = lower_typed_program(tp, "rocm", sr, sch_r.pack(sr))
                hip = emit_rocm(km_r, nm)
                self.assertIn("__shfl_xor(", hip)
                self.assertNotIn("asm volatile", hip)

    # =========================================================================
    # 2. Physical Decode GEMV / Skinny GEMM Execution (FP32, BF16, FP16, FP8)
    # =========================================================================

    def test_batched_skinny_gemv_split_k(self) -> None:
        # A Gram matrix exercises both operand loads and the atomic output index.
        for batch in (("B",), ("B", "H")):
            axes = [d.lower() for d in batch]
            dims = {d: n for d, n in zip(batch, (2, 3))}
            shape = ", ".join(batch)
            indices = ", ".join(axes)
            loops = " ".join(f"par {v} in 0..{d} {{" for v, d in zip(axes, batch))
            prog = parse_bean_source(f"""
bean gram(X: f32[{shape}, M, K]) -> (A: f32[{shape}, M, M]) {{
  {loops}
    par i in 0..M {{ par j in 0..M {{
      A[{indices}, i, j] := contract(X[{indices}, i, :], X[{indices}, j, :]^T)
    }} }}
  {"}" * len(batch)}
}}
""")
            tp = typecheck_program(prog)
            for target in ("cuda", "rocm"):
                sch = derive_schedule_schema(tp, target=target)
                for splits in (2, 4):
                    with self.subTest(batch=batch, target=target, splits=splits):
                        s = sch.unpack(sch.default_vector())
                        s.update({"c0.skinny_gemv": 1, "c0.split_k": splits})
                        km = lower_typed_program(tp, target, s, sch.pack(s))
                        self.assertEqual(_eval_grid_expr(km.launch.grid_expr[2], dims), math.prod(dims.values()) * splits)
                        self.assertEqual(km.launch.atomic_outputs, ["A"])
                        decls = {st.name: st.init for st in km.body if isinstance(st, KDeclScalar)}
                        z, count = KVar("blockIdx.z"), KLit(splits, "i32")
                        self.assertEqual(decls["_sk_id"], KBinOp("%", z, count))
                        self.assertEqual(decls["_b_lin"], KBinOp("/", z, count))
                        if len(batch) == 1:
                            self.assertEqual(decls["b"], KVar("_b_lin"))
                        else:
                            self.assertEqual(decls["_rem_bz"], KVar("_b_lin"))
                            self.assertEqual(decls["h"], KBinOp("%", KVar("_rem_bz"), KVar("H")))
                            advance = KAssign(KVar("_rem_bz"), KBinOp("/", KVar("_rem_bz"), KVar("H")))
                            self.assertIn(advance, km.body)
                            self.assertEqual(decls["b"], KVar("_rem_bz"))
                        if target == "cuda" and shutil.which("nvcc"):
                            report = inspect_cuda_ptxas_resources(emit_cuda(km, prog.name), prog.name)
                            self.assertTrue(report.compiled, report.error)
                        if target == "cuda" and _SM86_DEV is not None:
                            sizes = dict(dims, M=5, K=17)
                            x = np.random.default_rng(330).normal(size=(*dims.values(), 5, 17)).astype(np.float32)
                            major, minor = _CUDA_DEVICES[_SM86_DEV]
                            out = _compile_and_run_cuda_host(
                                km, prog.name, {"X": x}, sizes, arch=f"sm_{major}{minor}", device_id=_SM86_DEV
                            )
                            np.testing.assert_allclose(out["A"].reshape(*dims.values(), 5, 5),
                                                       x @ x.swapaxes(-1, -2), atol=1e-5, rtol=1e-5)

    def test_skinny_gemv_fp32_bf16_fp16_fp8_rtx3090_and_sm61(self) -> None:
        if _SM86_DEV is None:
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        rng = np.random.default_rng(101)

        # (A) FP32: M in {1, 2, 4, 8, 16}, K in {192, 257, 1024}, split_k in {1, 4}
        p_f32 = parse_bean_source(GEMM_F32_SRC)
        tp_f32 = typecheck_program(p_f32)
        sch_f32 = derive_schedule_schema(tp_f32, target="cuda")
        N_val = 67  # irregular N too!
        for sk in (1, 4):
            s = sch_f32.unpack(sch_f32.default_vector())
            s["c0.skinny_gemv"] = 1
            s["c0.split_k"] = sk
            km = lower_typed_program(tp_f32, "cuda", s, sch_f32.pack(s))
            for M, K in ((1, 192), (2, 257), (4, 1024), (8, 257), (16, 192)):
                X = rng.standard_normal((M, K)).astype(np.float32) * 0.5
                W = rng.standard_normal((N_val, K)).astype(np.float32) * 0.5
                ref = (X.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)
                do_san = (M == 2 and K == 257 and sk == 4) or (M == 16 and K == 192 and sk == 1)
                outs = _compile_and_run_cuda_host(
                    km, f"gemm_f32_sk{sk}", {"X": X, "W": W}, {"M": M, "N": N_val, "K": K},
                    arch="sm_86", device_id=_SM86_DEV, run_sanitizer=do_san,
                )
                max_err = float(np.max(np.abs(outs["Y"] - ref)))
                self.assertLess(max_err, 5e-4, f"FP32 M={M} K={K} sk={sk} max_err={max_err}")

            # Also physically execute on GTX 1070 Ti (sm_61) if present!
            if _SM61_DEV is not None:
                X = rng.standard_normal((5, 257)).astype(np.float32) * 0.5
                W = rng.standard_normal((N_val, 257)).astype(np.float32) * 0.5
                ref = (X.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)
                outs61 = _compile_and_run_cuda_host(
                    km, f"gemm_f32_sm61_sk{sk}", {"X": X, "W": W}, {"M": 5, "N": N_val, "K": 257},
                    arch="sm_61", device_id=_SM61_DEV,
                )
                self.assertLess(float(np.max(np.abs(outs61["Y"] - ref))), 5e-4)

        # (B) FP32 GEMV + Residual + Bias (`split_k=1`)
        p_res = parse_bean_source(GEMM_RESIDUAL_F32_SRC)
        tp_res = typecheck_program(p_res)
        sch_res = derive_schedule_schema(tp_res, target="cuda")
        s_res = sch_res.unpack(sch_res.default_vector())
        s_res["c0.skinny_gemv"] = 1
        km_res = lower_typed_program(tp_res, "cuda", s_res, sch_res.pack(s_res))
        for M, K in ((1, 257), (8, 192)):
            X = rng.standard_normal((M, K)).astype(np.float32) * 0.4
            W = rng.standard_normal((64, K)).astype(np.float32) * 0.4
            R = rng.standard_normal((M, 64)).astype(np.float32)
            B = rng.standard_normal((64,)).astype(np.float32)
            ref = (X.astype(np.float64) @ W.astype(np.float64).T + B.astype(np.float64) + R.astype(np.float64)).astype(np.float32)
            outs = _compile_and_run_cuda_host(
                km_res, "gemm_res_f32", {"X": X, "W": W, "R": R, "B": B}, {"M": M, "N": 64, "K": K},
                arch="sm_86", device_id=_SM86_DEV,
            )
            self.assertLess(float(np.max(np.abs(outs["Y"] - ref))), 5e-4)

        # (C) BF16 & FP16: M in {1, 4, 16}, K in {192, 257, 1024}, split_k in {1, 4}
        for dt_nm, src, to_u16, from_u16 in (
            ("bf16", GEMM_BF16_SRC, _f32_to_bf16_u16, _bf16_u16_to_f32),
            ("f16", GEMM_F16_SRC, _f32_to_f16_u16, _f16_u16_to_f32),
        ):
            prog = parse_bean_source(src)
            tp = typecheck_program(prog)
            sch = derive_schedule_schema(tp, target="cuda")
            for sk in (1, 4):
                s = sch.unpack(sch.default_vector())
                s["c0.skinny_gemv"] = 1
                s["c0.split_k"] = sk
                km = lower_typed_program(tp, "cuda", s, sch.pack(s))
                for M, K in ((1, 192), (4, 257), (16, 1024)):
                    X_raw = to_u16(rng.standard_normal((M, K)).astype(np.float32) * 0.4)
                    W_raw = to_u16(rng.standard_normal((64, K)).astype(np.float32) * 0.4)
                    ref = (from_u16(X_raw).astype(np.float64) @ from_u16(W_raw).astype(np.float64).T).astype(np.float32)
                    outs = _compile_and_run_cuda_host(
                        km, f"gemm_{dt_nm}_sk{sk}", {"X": X_raw, "W": W_raw}, {"M": M, "N": 64, "K": K},
                        arch="sm_86", device_id=_SM86_DEV,
                    )
                    max_err = float(np.max(np.abs(outs["Y"] - ref)))
                    self.assertLess(max_err, 5e-4, f"{dt_nm} M={M} K={K} sk={sk} max_err={max_err}")

        # (D) FP8 (`f8e4m3`): M in {1, 4, 16}, K in {192, 257, 1024}, split_k in {1, 4}
        p_fp8 = parse_bean_source(GEMM_FP8_SRC)
        tp_fp8 = typecheck_program(p_fp8)
        sch_fp8 = derive_schedule_schema(tp_fp8, target="cuda")
        for sk in (1, 4):
            s = sch_fp8.unpack(sch_fp8.default_vector())
            s["c0.skinny_gemv"] = 1
            s["c0.split_k"] = sk
            km = lower_typed_program(tp_fp8, "cuda", s, sch_fp8.pack(s))
            for M, K in ((1, 192), (4, 257), (16, 1024)):
                X_u8 = _encode_f8e4m3_arr(rng.standard_normal((M, K)).astype(np.float32) * 0.5)
                W_u8 = _encode_f8e4m3_arr(rng.standard_normal((64, K)).astype(np.float32) * 0.5)
                ref = (_decode_f8e4m3_arr(X_u8).astype(np.float64) @ _decode_f8e4m3_arr(W_u8).astype(np.float64).T).astype(np.float32)
                outs = _compile_and_run_cuda_host(
                    km, f"gemm_fp8_sk{sk}", {"X": X_u8, "W": W_u8}, {"M": M, "N": 64, "K": K},
                    arch="sm_86", device_id=_SM86_DEV,
                    run_sanitizer=(M == 4 and K == 257 and sk == 4),
                )
                max_err = float(np.max(np.abs(outs["Y"] - ref)))
                self.assertLess(max_err, 5e-4, f"FP8 M={M} K={K} sk={sk} max_err={max_err}")
            if _SM61_DEV is not None:
                X_u8 = _encode_f8e4m3_arr(rng.standard_normal((2, 192)).astype(np.float32) * 0.5)
                W_u8 = _encode_f8e4m3_arr(rng.standard_normal((64, 192)).astype(np.float32) * 0.5)
                ref = (_decode_f8e4m3_arr(X_u8).astype(np.float64) @ _decode_f8e4m3_arr(W_u8).astype(np.float64).T).astype(np.float32)
                outs61 = _compile_and_run_cuda_host(
                    km, f"gemm_fp8_sm61_sk{sk}", {"X": X_u8, "W": W_u8}, {"M": 2, "N": 64, "K": 192},
                    arch="sm_61", device_id=_SM61_DEV,
                )
                self.assertLess(float(np.max(np.abs(outs61["Y"] - ref))), 5e-4)

    # =========================================================================
    # 3. NVFP4 & MXFP4 Split-K Decode GEMV (`emit_fp4_decode_gemv_cuda`)
    # =========================================================================

    def test_fp4_decode_gemv_nvfp4_and_mxfp4_rtx3090_and_sm61(self) -> None:
        if _SM86_DEV is None:
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        rng = np.random.default_rng(202)
        N_val = 67

        cases = [
            ("nvfp4", 1, [(1, 192), (2, 272), (8, 1024), (16, 272)]),
            ("nvfp4", 4, [(1, 192), (4, 272), (16, 1024)]),
            ("mxfp4", 1, [(1, 192), (4, 1024), (16, 192)]),
            ("mxfp4", 4, [(1, 192), (8, 1024)]),
        ]

        with tempfile.TemporaryDirectory(prefix="bean_m5_fp4_") as td:
            for mode, sk, shape_list in cases:
                kname = f"bean_{mode}_dec_sk{sk}"
                cu_src = emit_fp4_decode_gemv_cuda(
                    mode=mode, split_k=sk, kernel_name=kname, include_host_launcher=True,
                )
                self.assertIn("uint4", cu_src)
                self.assertIn("__shfl_xor_sync", cu_src)
                if sk > 1:
                    self.assertIn("atomicAdd", cu_src)

                cu_p = Path(td) / f"{kname}.cu"
                so86 = Path(td) / f"{kname}_sm86.so"
                cu_p.write_text(cu_src, encoding="utf-8")
                subprocess.run(
                    ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so86)],
                    check=True, capture_output=True, text=True,
                )
                lib86 = ct.CDLL(str(so86))
                fn86 = getattr(lib86, f"launch_{kname}")
                fn86.argtypes = [ct.c_void_p]*5 + [ct.c_int]*3 + [ct.c_float, ct.c_int, ct.c_void_p]
                fn86.restype = ct.c_int

                # Also compile & run on GTX 1070 Ti (`sm_61`)!
                fn61 = None
                if _SM61_DEV is not None:
                    so61 = Path(td) / f"{kname}_sm61.so"
                    subprocess.run(
                        ["nvcc", "-std=c++17", "-O3", "-arch=sm_61", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so61)],
                        check=True, capture_output=True, text=True,
                    )
                    lib61 = ct.CDLL(str(so61))
                    fn61 = getattr(lib61, f"launch_{kname}")
                    fn61.argtypes = fn86.argtypes
                    fn61.restype = ct.c_int

                for M, K in shape_list:
                    A_f = (rng.standard_normal((M, K)) * 1.2).tolist()
                    B_f = (rng.standard_normal((N_val, K)) * 1.2).tolist()
                    if mode == "nvfp4":
                        A_p, A_s, gs_a = quantize_nvfp4_matrix(A_f)
                        B_p, B_s, gs_b = quantize_nvfp4_matrix(B_f)
                        g_scale = float(gs_a * gs_b)
                    else:
                        A_p, A_s = quantize_mxfp4_matrix(A_f)
                        B_p, B_s = quantize_mxfp4_matrix(B_f)
                        g_scale = 1.0

                    ref = np.asarray(
                        ref_block_scaled_matmul_fp4(A_p, A_s, B_p, B_s, mode=mode, global_scale=g_scale),
                        dtype=np.float32,
                    )
                    a_u8 = np.asarray(A_p, dtype=np.uint8)
                    as_u8 = np.asarray(A_s, dtype=np.uint8)
                    b_u8 = np.asarray(B_p, dtype=np.uint8)
                    bs_u8 = np.asarray(B_s, dtype=np.uint8)
                    out86 = np.zeros((M, N_val), dtype=np.float32)
                    ms = ct.c_float(0.0)
                    rc = fn86(
                        a_u8.ctypes.data, as_u8.ctypes.data, b_u8.ctypes.data, bs_u8.ctypes.data,
                        out86.ctypes.data, M, N_val, K, ct.c_float(g_scale), _SM86_DEV, ct.byref(ms),
                    )
                    self.assertEqual(rc, 0, f"{kname} sm_86 rc={rc}")
                    max_err = float(np.max(np.abs(out86 - ref)))
                    rel_tol = 1e-3 * max(1.0, float(np.max(np.abs(ref))))
                    self.assertLess(max_err, rel_tol, f"{kname} M={M} K={K} max_err={max_err}")

                    if fn61 is not None and M <= 4:
                        out61 = np.zeros((M, N_val), dtype=np.float32)
                        rc61 = fn61(
                            a_u8.ctypes.data, as_u8.ctypes.data, b_u8.ctypes.data, bs_u8.ctypes.data,
                            out61.ctypes.data, M, N_val, K, ct.c_float(g_scale), _SM61_DEV, ct.byref(ms),
                        )
                        self.assertEqual(rc61, 0, f"{kname} sm_61 rc={rc61}")
                        self.assertLess(float(np.max(np.abs(out61 - ref))), rel_tol)

            # Compute Sanitizer memcheck on NVFP4 Split-K=4 with irregular odd-block K=272 & MXFP4 Split-K=4
            if shutil.which("compute-sanitizer") is not None:
                for mode_s, K_s in (("nvfp4", 272), ("mxfp4", 192)):
                    kn = f"san_{mode_s}_sk4"
                    src_s = emit_fp4_decode_gemv_cuda(mode=mode_s, split_k=4, kernel_name=kn, include_host_launcher=True)
                    bs = 16 if mode_s == "nvfp4" else 32
                    san_cu = Path(td) / f"{kn}.cu"
                    san_bin = Path(td) / kn
                    san_cu.write_text(
                        "#include <stdlib.h>\n"
                        + src_s
                        + f"""
int main() {{
  int M = 5, N = 67, K = {K_s};
  uint8_t* A = (uint8_t*)calloc((size_t)M * (K / 2), 1);
  uint8_t* B = (uint8_t*)calloc((size_t)N * (K / 2), 1);
  uint8_t* SA = (uint8_t*)calloc((size_t)M * (K / {bs}), 1);
  uint8_t* SB = (uint8_t*)calloc((size_t)N * (K / {bs}), 1);
  float* C = (float*)calloc((size_t)M * N, sizeof(float));
  float ms = 0.0f;
  int rc = launch_{kn}(A, SA, B, SB, C, M, N, K, 1.0f, {_SM86_DEV}, &ms);
  free(A); free(B); free(SA); free(SB); free(C);
  return rc;
}}
""",
                        encoding="utf-8",
                    )
                    subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(san_cu), "-o", str(san_bin)], check=True, capture_output=True, text=True)
                    san = subprocess.run(["compute-sanitizer", "--tool", "memcheck", str(san_bin)], capture_output=True, text=True, timeout=90)
                    self.assertEqual(san.returncode, 0, f"{san.stdout}\n{san.stderr}")
                    self.assertIn("0 errors", san.stdout)

    # =========================================================================
    # 4. Generalized Fused Multi-GEMM, QKV+RoPE, Quantization, Strided Views
    # =========================================================================

    def test_fused_swiglu_qkv_rope_quant_and_strided_views(self) -> None:
        if _SM86_DEV is None:
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        rng = np.random.default_rng(303)

        # (A) Fused Gate+Up+SwiGLU (FP32 default, FP32 skinny_gemv=1, BF16 TC-MMA & BF16 skinny_gemv=1)
        sw_f32_src = (_ROOT / "examples/fused_swiglu_linear.bean").read_text()
        sw_bf16_src = sw_f32_src.replace("f32[", "bf16[")
        M, N, K = 5, 64, 192
        X = rng.standard_normal((M, K)).astype(np.float32) * 0.3
        Wg = rng.standard_normal((N, K)).astype(np.float32) * 0.3
        Wu = rng.standard_normal((N, K)).astype(np.float32) * 0.3
        Bg = rng.standard_normal((N,)).astype(np.float32) * 0.1
        Bu = rng.standard_normal((N,)).astype(np.float32) * 0.1
        g64 = X.astype(np.float64) @ Wg.astype(np.float64).T + Bg.astype(np.float64)
        u64 = X.astype(np.float64) @ Wu.astype(np.float64).T + Bu.astype(np.float64)
        ref_sw = ((g64 / (1.0 + np.exp(-g64))) * u64).astype(np.float32)

        p_sw = parse_bean_source(sw_f32_src)
        tp_sw = typecheck_program(p_sw)
        sch_sw = derive_schedule_schema(tp_sw, target="cuda")
        for sk_mode in (0, 1):
            s = sch_sw.unpack(sch_sw.default_vector())
            s["c0.skinny_gemv"] = sk_mode
            km = lower_typed_program(tp_sw, "cuda", s, sch_sw.pack(s))
            outs = _compile_and_run_cuda_host(
                km, f"fused_swiglu_m{sk_mode}", {"X": X, "Wgate": Wg, "Wup": Wu, "Bgate": Bg, "Bup": Bu},
                {"M": M, "N": N, "K": K}, arch="sm_86", device_id=_SM86_DEV,
                run_sanitizer=(sk_mode == 1),
            )
            self.assertLess(float(np.max(np.abs(outs["Y"] - ref_sw))), 5e-4)

        p_swb = parse_bean_source(sw_bf16_src)
        tp_swb = typecheck_program(p_swb)
        sch_swb = derive_schedule_schema(tp_swb, target="cuda")
        Xb, Wgb, Wub, Bgb, Bub = map(_f32_to_bf16_u16, (X, Wg, Wu, Bg, Bu))
        gb64 = _bf16_u16_to_f32(Xb).astype(np.float64) @ _bf16_u16_to_f32(Wgb).astype(np.float64).T + _bf16_u16_to_f32(Bgb).astype(np.float64)
        ub64 = _bf16_u16_to_f32(Xb).astype(np.float64) @ _bf16_u16_to_f32(Wub).astype(np.float64).T + _bf16_u16_to_f32(Bub).astype(np.float64)
        ref_swb = _bf16_u16_to_f32(_f32_to_bf16_u16(((gb64 / (1.0 + np.exp(-gb64))) * ub64).astype(np.float32)))
        for s_cfg, tag in (
            (sch_swb.unpack(sch_swb.recommended_high_perf_vector()), "tc"),
            ({**sch_swb.unpack(sch_swb.default_vector()), "c0.skinny_gemv": 1}, "skinny"),
        ):
            km = lower_typed_program(tp_swb, "cuda", s_cfg, sch_swb.pack(s_cfg))
            outs = _compile_and_run_cuda_host(
                km, f"fused_swiglu_bf16_{tag}",
                {"X": Xb, "Wgate": Wgb, "Wup": Wub, "Bgate": Bgb, "Bup": Bub},
                {"M": M, "N": N, "K": K}, arch="sm_86", device_id=_SM86_DEV,
            )
            self.assertLess(float(np.max(np.abs(_bf16_u16_to_f32(outs["Y"]) - ref_swb))), 3e-2)

        # (B) Fused 6-contract QKV + Half-Split RoPE (both standard and skinny_gemv=1!)
        p_qr = parse_bean_source(QKV_ROPE_FUSED_SRC)
        tp_qr = typecheck_program(p_qr)
        sch_qr = derive_schedule_schema(tp_qr, target="cuda")
        T, Dh, Kq = 6, 32, 128
        Xq = rng.standard_normal((T, Kq)).astype(np.float32) * 0.3
        W_list = [rng.standard_normal((Dh, Kq)).astype(np.float32) * 0.3 for _ in range(6)]
        ang = rng.uniform(-3.14, 3.14, size=(T, Dh)).astype(np.float32)
        Cos, Sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        projs = [(Xq.astype(np.float64) @ w.astype(np.float64).T) for w in W_list]
        q0_r = (projs[0] * Cos - projs[1] * Sin).astype(np.float32)
        q1_r = (projs[1] * Cos + projs[0] * Sin).astype(np.float32)
        k0_r = (projs[2] * Cos - projs[3] * Sin).astype(np.float32)
        k1_r = (projs[3] * Cos + projs[2] * Sin).astype(np.float32)
        v0_r, v1_r = projs[4].astype(np.float32), projs[5].astype(np.float32)
        s_qr = sch_qr.unpack(sch_qr.default_vector())
        s_qr["c0.skinny_gemv"] = 1
        km_qr = lower_typed_program(tp_qr, "cuda", s_qr, sch_qr.pack(s_qr))
        outs_qr = _compile_and_run_cuda_host(
            km_qr, "qkv_rope_fused",
            {"X": Xq, "Wq0": W_list[0], "Wq1": W_list[1], "Wk0": W_list[2], "Wk1": W_list[3],
             "Wv0": W_list[4], "Wv1": W_list[5], "Cos": Cos, "Sin": Sin},
            {"T": T, "Dh": Dh, "K": Kq}, arch="sm_86", device_id=_SM86_DEV,
        )
        for k_nm, ref_arr in (("Q0", q0_r), ("Q1", q1_r), ("K0", k0_r), ("K1", k1_r), ("V0", v0_r), ("V1", v1_r)):
            self.assertLess(float(np.max(np.abs(outs_qr[k_nm] - ref_arr))), 5e-4, f"qkv_rope {k_nm}")

        # (C) Per-token dynamic FP8 (`quant_f8e4m3`) & INT8 (`quant_i8`) + Fused GEMM + per-token FP8 quant
        Mq, Dq = 9, 193
        Xq2 = rng.standard_normal((Mq, Dq)).astype(np.float32) * 3.0
        for nm, src, qmax in (
            ("per_token_quant_fp8", PER_TOKEN_QUANT_FP8_SRC, 448.0),
            ("per_token_quant_i8", PER_TOKEN_QUANT_I8_SRC, 127.0),
        ):
            p_q = parse_bean_source(src)
            tp_q = typecheck_program(p_q)
            sch_q = derive_schedule_schema(tp_q, target="cuda")
            km_q = lower_typed_program(tp_q, "cuda", sch_q.unpack(sch_q.default_vector()), sch_q.default_vector())
            outs_q = _compile_and_run_cuda_host(
                km_q, nm, {"X": Xq2}, {"M": Mq, "D": Dq},
                arch="sm_86", device_id=_SM86_DEV, run_sanitizer=(nm == "per_token_quant_fp8"),
            )
            amax_ref = np.max(np.abs(Xq2), axis=1)
            sc_ref = np.maximum(amax_ref / qmax, 1e-12).astype(np.float32)
            self.assertLess(float(np.max(np.abs(outs_q["S"] - sc_ref))), 1e-5)
            if nm.endswith("fp8"):
                q_dec = _decode_f8e4m3_arr(outs_q["Q"])
                # quant_f8e4m3(x, sc) returns f8e4m3(x / sc) as f32 (exact match to decoded Q!)
                self.assertLess(float(np.max(np.abs(q_dec - outs_q["Yfq"]))), 1e-5)
                deq = q_dec * outs_q["S"][:, None]
                self.assertLess(float(np.max(np.abs(deq - Xq2))), 0.12 * float(np.max(np.abs(Xq2))))
            else:
                q_ref = np.clip(np.rint(Xq2 / sc_ref[:, None]), -127, 127).astype(np.int8)
                self.assertLessEqual(int(np.max(np.abs(outs_q["Q"].astype(np.int32) - q_ref.astype(np.int32)))), 1)
                fq_ref = q_ref.astype(np.float32) * sc_ref[:, None]
                self.assertLess(float(np.max(np.abs(outs_q["Yfq"] - fq_ref))), 1.5 * float(np.max(sc_ref)))

        p_gq = parse_bean_source(GEMM_PER_TOKEN_QUANT_FP8_SRC)
        tp_gq = typecheck_program(p_gq)
        sch_gq = derive_schedule_schema(tp_gq, target="cuda")
        km_gq = lower_typed_program(tp_gq, "cuda", sch_gq.unpack(sch_gq.default_vector()), sch_gq.default_vector())
        Xg = rng.standard_normal((4, 64)).astype(np.float32) * 0.5
        Wg2 = rng.standard_normal((96, 64)).astype(np.float32) * 0.5
        Yg_ref = (Xg.astype(np.float64) @ Wg2.astype(np.float64).T).astype(np.float32)
        outs_gq = _compile_and_run_cuda_host(
            km_gq, "gemm_per_token_quant_fp8", {"X": Xg, "W": Wg2}, {"M": 4, "K": 64, "N": 96},
            arch="sm_86", device_id=_SM86_DEV,
        )
        sc_g_ref = np.maximum(np.max(np.abs(Yg_ref), axis=1) / 448.0, 1e-12)
        self.assertLess(float(np.max(np.abs(outs_gq["S"] - sc_g_ref))), 1e-4)

        # (D) Non-contiguous explicit tensor stride view (`clamp_idx(b * stride_b + r * stride_r + c, Total)`)
        p_sv = parse_bean_source(STRIDED_VIEW_SRC)
        tp_sv = typecheck_program(p_sv)
        sch_sv = derive_schedule_schema(tp_sv, target="cuda")
        km_sv = lower_typed_program(tp_sv, "cuda", sch_sv.unpack(sch_sv.default_vector()), sch_sv.default_vector())
        B_s, R_s, C_s = 3, 5, 11
        stride_r = 17  # padded non-contiguous row stride (> C_s)
        stride_b = 101  # padded non-contiguous batch stride (> R_s * stride_r)
        Total = B_s * stride_b + R_s * stride_r + C_s
        X_flat = rng.standard_normal((Total,)).astype(np.float32)
        alpha = 1.75
        outs_sv = _compile_and_run_cuda_host(
            km_sv, "strided_view_scale",
            {"X": X_flat, "stride_b": stride_b, "stride_r": stride_r, "alpha": alpha},
            {"Total": Total, "B": B_s, "R": R_s, "C": C_s},
            arch="sm_86", device_id=_SM86_DEV,
        )
        ref_sv = np.zeros((B_s, R_s, C_s), dtype=np.float32)
        for bi in range(B_s):
            for ri in range(R_s):
                for ci in range(C_s):
                    ref_sv[bi, ri, ci] = X_flat[bi * stride_b + ri * stride_r + ci] * alpha
        self.assertLess(float(np.max(np.abs(outs_sv["Y"] - ref_sv))), 1e-6)

        # Verify CPU & ROCm emission across all companion specs
        for nm_e, src_e in (
            ("fused_swiglu_linear", sw_f32_src),
            ("qkv_rope_fused", QKV_ROPE_FUSED_SRC),
            ("per_token_quant_fp8", PER_TOKEN_QUANT_FP8_SRC),
            ("per_token_quant_i8", PER_TOKEN_QUANT_I8_SRC),
            ("gemm_per_token_quant_fp8", GEMM_PER_TOKEN_QUANT_FP8_SRC),
            ("strided_view_scale", STRIDED_VIEW_SRC),
        ):
            pe = parse_bean_source(src_e)
            tpe = typecheck_program(pe)
            for tgt in ("cpu", "rocm"):
                sche = derive_schedule_schema(tpe, target=tgt)
                kme = lower_typed_program(tpe, tgt, sche.unpack(sche.default_vector()), sche.default_vector())
                code = emit_cpu(kme, nm_e) if tgt == "cpu" else emit_rocm(kme, nm_e)
                self.assertIn(nm_e, code)

    # =========================================================================
    # 5. FLCE Backward dH & Pattern-4 TC-MMA FlashAttention Backward dQ (D=64, 128)
    # =========================================================================

    def test_flce_bwd_dh_and_pattern4_attn_bwd_dq_d64_d128(self) -> None:
        if _SM86_DEV is None:
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        rng = np.random.default_rng(404)

        # (A) FLCE Backward dH (FP32 and BF16 high-perf TC-MMA, D=64 and D=128)
        flce_f32_src = (_ROOT / "examples/flce_bwd_dh.bean").read_text()
        flce_bf16_src = (
            flce_f32_src
            .replace("H: f32[", "H: bf16[")
            .replace("W: f32[", "W: bf16[")
            .replace("dH: f32[", "dH: bf16[")
        )
        BT, V = 36, 80
        for D in (64, 128):
            H_f = (rng.standard_normal((BT, D)).astype(np.float32) * 0.35)
            W_f = (rng.standard_normal((V, D)).astype(np.float32) * 0.35)
            dloss = (rng.uniform(0.1, 0.6, size=(BT,)).astype(np.float32))
            target = rng.integers(0, V, size=(BT,), dtype=np.int32)

            # FP32 check on D=64
            if D == 64:
                logits64 = H_f.astype(np.float64) @ W_f.astype(np.float64).T
                lse_f = (np.log(np.sum(np.exp(logits64 - np.max(logits64, axis=1, keepdims=True)), axis=1)) + np.max(logits64, axis=1)).astype(np.float32)
                probs = np.exp(logits64 - lse_f.astype(np.float64)[:, None])
                oh = np.zeros_like(probs)
                oh[np.arange(BT), target] = 1.0
                dH_ref = (((probs - oh) * dloss.astype(np.float64)[:, None]) @ W_f.astype(np.float64)).astype(np.float32)
                p_fl = parse_bean_source(flce_f32_src)
                tp_fl = typecheck_program(p_fl)
                sch_fl = derive_schedule_schema(tp_fl, target="cuda")
                km_fl = lower_typed_program(tp_fl, "cuda", sch_fl.unpack(sch_fl.default_vector()), sch_fl.default_vector())
                outs_fl = _compile_and_run_cuda_host(
                    km_fl, "flce_bwd_dh_f32",
                    {"H": H_f, "W": W_f, "lse": lse_f, "dloss": dloss, "target": target},
                    {"BT": BT, "D": D, "V": V}, arch="sm_86", device_id=_SM86_DEV,
                )
                self.assertLess(float(np.max(np.abs(outs_fl["dH"] - dH_ref))), 5e-4)

            # BF16 TC-MMA (`q_resident="reg"`, `head_dim_tile=D`) on BOTH D=64 and D=128
            Hb = _f32_to_bf16_u16(H_f)
            Wb = _f32_to_bf16_u16(W_f)
            H64 = _bf16_u16_to_f32(Hb).astype(np.float64)
            W64 = _bf16_u16_to_f32(Wb).astype(np.float64)
            logits64 = H64 @ W64.T
            m64 = np.max(logits64, axis=1, keepdims=True)
            lse_b = (np.log(np.sum(np.exp(logits64 - m64), axis=1)) + m64[:, 0]).astype(np.float32)
            probs = np.exp(logits64 - lse_b.astype(np.float64)[:, None])
            oh = np.zeros_like(probs)
            oh[np.arange(BT), target] = 1.0
            dH_ref_b = _bf16_u16_to_f32(_f32_to_bf16_u16((((probs - oh) * dloss.astype(np.float64)[:, None]) @ W64).astype(np.float32)))

            p_flb = parse_bean_source(flce_bf16_src)
            tp_flb = typecheck_program(p_flb)
            sch_flb = derive_schedule_schema(tp_flb, target="cuda")
            s_flb = sch_flb.unpack(sch_flb.recommended_high_perf_vector())
            s_flb["f0.head_dim_tile"] = D
            s_flb["f0.tile_chunk"] = 32
            km_flb = lower_typed_program(tp_flb, "cuda", s_flb, sch_flb.pack(s_flb))
            outs_flb = _compile_and_run_cuda_host(
                km_flb, f"flce_bwd_dh_bf16_d{D}",
                {"H": Hb, "W": Wb, "lse": lse_b, "dloss": dloss, "target": target},
                {"BT": BT, "D": D, "V": V}, arch="sm_86", device_id=_SM86_DEV,
            )
            self.assertLess(float(np.max(np.abs(_bf16_u16_to_f32(outs_flb["dH"]) - dH_ref_b))), 2e-2)

        # (B) Pattern-4 TC-MMA FlashAttention Backward dQ (TWO contractions + SumVec(D), D=64 & D=128)
        p_dq = parse_bean_source(ATTN_BWD_DQ_2C_BF16_SRC)
        tp_dq = typecheck_program(p_dq)
        sch_dq = derive_schedule_schema(tp_dq, target="cuda")
        q_hp_dq = sch_dq.recommended_high_perf_vector()
        s_hp_dq = sch_dq.unpack(q_hp_dq)
        # P1-8: 2-contract Pattern 4 backward dQ now qualifies for the high-perf q_resident='reg' path
        # (which performs in-place register-fragment P reuse with zero sQ/sP SMEM)!
        self.assertEqual(s_hp_dq["f0.mma_mode"], "tc_mma")
        self.assertEqual(s_hp_dq["f0.smem_prec"], "native")
        self.assertEqual(s_hp_dq["f0.q_resident"], "reg")

        km_dq = lower_typed_program(tp_dq, "cuda", s_hp_dq, q_hp_dq)
        B_a, H_a, Sq, Sk = 2, 2, 36, 48
        for D in (64, 128):
            Q_b = _f32_to_bf16_u16(rng.standard_normal((B_a, H_a, Sq, D)).astype(np.float32) * 0.45)
            K_b = _f32_to_bf16_u16(rng.standard_normal((B_a, H_a, Sk, D)).astype(np.float32) * 0.45)
            V_b = _f32_to_bf16_u16(rng.standard_normal((B_a, H_a, Sk, D)).astype(np.float32) * 0.45)
            dO_b = _f32_to_bf16_u16(rng.standard_normal((B_a, H_a, Sq, D)).astype(np.float32) * 0.45)
            scale = float(1.0 / math.sqrt(D))

            # Independent FP64 NumPy reference
            Q64 = _bf16_u16_to_f32(Q_b).astype(np.float64)
            K64 = _bf16_u16_to_f32(K_b).astype(np.float64)
            V64 = _bf16_u16_to_f32(V_b).astype(np.float64)
            dO64 = _bf16_u16_to_f32(dO_b).astype(np.float64)
            S64 = np.einsum("bhqd,bhkd->bhqk", Q64, K64) * scale
            mx = np.max(S64, axis=-1, keepdims=True)
            LSE = (np.log(np.sum(np.exp(S64 - mx), axis=-1)) + mx[..., 0]).astype(np.float32)
            P64 = np.exp(S64 - LSE.astype(np.float64)[..., None])
            O64 = np.einsum("bhqk,bhkd->bhqd", P64, V64)
            Delta = np.sum(O64 * dO64, axis=-1).astype(np.float32)
            dP64 = np.einsum("bhqd,bhkd->bhqk", dO64, V64)
            dS64 = P64 * (dP64 - Delta.astype(np.float64)[..., None]) * scale
            dQ_ref = _bf16_u16_to_f32(_f32_to_bf16_u16(np.einsum("bhqk,bhkd->bhqd", dS64, K64).astype(np.float32)))

            outs_dq = _compile_and_run_cuda_host(
                km_dq, f"attn_bwd_dq_d{D}",
                {"Q": Q_b, "K": K_b, "V": V_b, "dO": dO_b, "LSE": LSE, "Delta": Delta, "scale": scale},
                {"B": B_a, "H": H_a, "Sq": Sq, "D": D, "Sk": Sk},
                arch="sm_86", device_id=_SM86_DEV, run_sanitizer=(D == 128),
            )
            max_err = float(np.max(np.abs(_bf16_u16_to_f32(outs_dq["dQ"]) - dQ_ref)))
            self.assertLess(max_err, 5e-3, f"Pattern-4 attn_bwd_dq D={D} max_err={max_err}")

            # Portable <sm_80 fallback physically executed on GTX 1070 Ti (`sm_61`) for D=128!
            if _SM61_DEV is not None and D == 128:
                outs_dq61 = _compile_and_run_cuda_host(
                    km_dq, "attn_bwd_dq_sm61_d128",
                    {"Q": Q_b, "K": K_b, "V": V_b, "dO": dO_b, "LSE": LSE, "Delta": Delta, "scale": scale},
                    {"B": B_a, "H": H_a, "Sq": Sq, "D": D, "Sk": Sk},
                    arch="sm_61", device_id=_SM61_DEV,
                )
                self.assertLess(float(np.max(np.abs(_bf16_u16_to_f32(outs_dq61["dQ"]) - dQ_ref))), 5e-3)

        # CPU & ROCm emission checks for FLCE bwd dH and Pattern-4 attn_bwd_dq
        for nm_p4, src_p4 in (("flce_bwd_dh", flce_f32_src), ("attn_bwd_dq_2c", ATTN_BWD_DQ_2C_BF16_SRC)):
            pp4 = parse_bean_source(src_p4)
            tpp4 = typecheck_program(pp4)
            for tgt in ("cpu", "rocm"):
                schp = derive_schedule_schema(tpp4, target=tgt)
                kmp = lower_typed_program(tpp4, tgt, schp.unpack(schp.default_vector()), schp.default_vector())
                code = emit_cpu(kmp, nm_p4) if tgt == "cpu" else emit_rocm(kmp, nm_p4)
                self.assertIn(nm_p4, code)


if __name__ == "__main__":
    unittest.main()
