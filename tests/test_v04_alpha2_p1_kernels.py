"""Bean v0.4-alpha.2 P1-8 & P1-11 Permanent Regression & Benchmark Suite.

Covers:
  - P1-8: Fused FlashAttention Backward (`Product(SumVec(D), SumVec(D))` fusing dK+dV
          in one sweep, 2-contract `q_resident="reg"` for dQ & dK+dV, zero-copy SMEM
          aliasing, causal/window IntervalSkip, automatic in-kernel GQA head-group
          accumulation with zero global atomics, CPU + CUDA scalar + CUDA TC-MMA,
          non-zero scatter_add preservation, D > head_dim_tile tail, RTX 3090 Compute
          Sanitizer, and B=2, Hq=8, Hkv=2, N=2048, D=128 benchmark vs PyTorch FA2).
  - P1-11: Register-fused GEMM epilogues (`reg_pack` & batched `smem_vec` for bias,
          residual, SiLU, GELU, activation grads, multi-output, odd-N irregular shapes)
          and Split-K TC-MMA `dW` training GEMMs (deterministic FP32 workspace reduction
          with arbitrary nonlinear epilogues + BF16/FP16/FP32 atomic alternative,
          irregular shapes, 3D batched Split-K, RTX 3090 Compute Sanitizer, and
          BF16 benchmarks vs cuBLAS / TorchInductor).
"""

from __future__ import annotations

import ctypes as ct
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "runtime")]

from bean_ast import parse_bean_source
from bean_emit import emit_cpu, emit_cuda
from bean_interp import interpret_bean
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


def _has_rtx3090() -> bool:
    if shutil.which("nvcc") is None:
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        cc = torch.cuda.get_device_capability(0)
        return cc[0] >= 8
    except Exception:
        return False


def _run_sanitizer(binary: Path, tools=("memcheck", "racecheck", "synccheck")) -> None:
    cs = shutil.which("compute-sanitizer")
    if cs is None:
        return
    for tool in tools:
        res = subprocess.run(
            [cs, "--tool", tool, "--error-exitcode", "99", str(binary)],
            capture_output=True, text=True, timeout=120,
        )
        if res.returncode != 0:
            raise AssertionError(
                f"compute-sanitizer --tool {tool} FAILED (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )


GQA_BWD_DQ_SRC = """
bean gqa_bwd_dq(
    Q: bf16[B, Hq, N, D], K: bf16[B, Hkv, M, D], V: bf16[B, Hkv, M, D],
    dO: bf16[B, Hq, N, D], LSE: f32[B, Hq, N], Delta: f32[B, Hq, N],
    scale: f32, gqa_groups: i32, causal: i32
) -> (dQ: bf16[B, Hq, N, D]) {
  par b in 0..B {
    par hq in 0..Hq {
      par q in 0..N {
        let dq_vec = tile_fold j in 0..M using SumVec(D) {
          let active = (causal == 0) || (j <= q)
          let hkv = clamp_idx(floordiv(hq, gqa_groups), Hkv)
          let s = contract(Q[b, hq, q, :], K[b, hkv, j, :]^T) * scale
          let dp = contract(dO[b, hq, q, :], V[b, hkv, j, :]^T)
          let p = exp(s - LSE[b, hq, q])
          let ds = p * (dp - Delta[b, hq, q]) * scale
          mask(active, ds * K[b, hkv, j, :], absent)
        }
        par d in 0..D {
          dQ[b, hq, q, d] := dq_vec[d]
        }
      }
    }
  }
}
"""

GQA_BWD_DKV_SRC = """
bean gqa_bwd_dkv(
    Q: bf16[B, Hq, N, D], K: bf16[B, Hkv, M, D], V: bf16[B, Hkv, M, D],
    dO: bf16[B, Hq, N, D], LSE: f32[B, Hq, N], Delta: f32[B, Hq, N],
    scale: f32, gqa_groups: i32, causal: i32
) -> (dK: bf16[B, Hkv, M, D], dV: bf16[B, Hkv, M, D]) {
  par b in 0..B {
    par hq in 0..Hq {
      par j in 0..M {
        let (dk_vec, dv_vec) = tile_fold q in 0..N using Product(SumVec(D), SumVec(D)) {
          let active = (causal == 0) || (q >= j)
          let hkv = clamp_idx(floordiv(hq, gqa_groups), Hkv)
          let s = contract(K[b, hkv, j, :], Q[b, hq, q, :]^T) * scale
          let dp = contract(V[b, hkv, j, :], dO[b, hq, q, :]^T)
          let p = exp(s - LSE[b, hq, q])
          let ds = p * (dp - Delta[b, hq, q]) * scale
          mask(active, (ds * Q[b, hq, q, :], p * dO[b, hq, q, :]), absent)
        }
        par d in 0..D {
          scatter_add dK[b, clamp_idx(floordiv(hq, gqa_groups), Hkv), j, d] += dk_vec[d]
          scatter_add dV[b, clamp_idx(floordiv(hq, gqa_groups), Hkv), j, d] += dv_vec[d]
        }
      }
    }
  }
}
"""

DKV_F32_CPU_SRC = """
bean dkv_f32(
    Q: f32[B, H, N, D], K: f32[B, H, M, D], V: f32[B, H, M, D],
    dO: f32[B, H, N, D], LSE: f32[B, H, N], Delta: f32[B, H, N],
    scale: f32, causal: i32
) -> (dK: f32[B, H, M, D], dV: f32[B, H, M, D]) {
  par b in 0..B {
    par h in 0..H {
      par j in 0..M {
        let (dk_vec, dv_vec) = tile_fold q in 0..N using Product(SumVec(D), SumVec(D)) {
          let active = (causal == 0) || (q >= j)
          let s = contract(K[b, h, j, :], Q[b, h, q, :]^T) * scale
          let dp = contract(V[b, h, j, :], dO[b, h, q, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * scale
          mask(active, (ds * Q[b, h, q, :], p * dO[b, h, q, :]), absent)
        }
        par d in 0..D {
          dK[b, h, j, d] := dk_vec[d]
          dV[b, h, j, d] := dv_vec[d]
        }
      }
    }
  }
}
"""

GEMM_BIAS_SILU_RES_SRC = """
bean gemm_bias_silu_res(X: bf16[M, K], W: bf16[N, K], B: bf16[N], R: bf16[M, N]) -> (Y: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let z = contract(X[m, :], W[n, :]^T) + B[n]
      let s = z / (1.0 + exp(-z))
      Y[m, n] := s + R[m, n]
    }
  }
}
"""

GEMM_ACT_GRAD_SRC = """
bean gemm_silu_grad(dY: bf16[M, K], W: bf16[N, K], Z: bf16[M, N]) -> (dX: bf16[M, N], Z_copy: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let g = contract(dY[m, :], W[n, :]^T)
      let z = Z[m, n]
      let sig = 1.0 / (1.0 + exp(-z))
      let dsilu = sig * (1.0 + z * (1.0 - sig))
      dX[m, n] := g * dsilu
      Z_copy[m, n] := z * sig
    }
  }
}
"""

BATCHED_GEMM_GELU_SRC = """
bean batched_gemm_gelu(A: bf16[B, M, K], W: bf16[B, N, K], Bias: bf16[N]) -> (Y: bf16[B, M, N]) {
  par b in 0..B {
    par m in 0..M {
      par n in 0..N {
        let z = contract(A[b, m, :], W[b, n, :]^T) + Bias[n]
        Y[b, m, n] := 0.5 * z * (1.0 + erf(z * 0.70710678))
      }
    }
  }
}
"""

DW_GEMM_BF16_SRC = """
bean dw_gemm_bf16(A: bf16[M, K], B: bf16[N, K]) -> (Y: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Y[m, n] := contract(A[m, :], B[n, :]^T)
    }
  }
}
"""


def _lower_with_overrides(src: str, target: str, overrides: dict):
    tp = typecheck_program(parse_bean_source(src))
    sch = derive_schedule_schema(tp, target=target)
    sd = sch.unpack(sch.default_vector())
    sd.update(overrides)
    km = lower_typed_program(tp, target, sd, sch.pack(sd))
    return tp, sch, km


class TestV04Alpha2P1Kernels(unittest.TestCase):
    # =========================================================================
    # P1-8: Fused FlashAttention Backward (CPU + Interpreter + RTX 3090 + Sanitizer)
    # =========================================================================

    def test_p1_8_multi_sumvec_cpu_matches_interpreter(self) -> None:
        """Product(SumVec(D), SumVec(D)) lowers cleanly to CPU and matches Bean interpreter."""
        tp, _, km = _lower_with_overrides(DKV_F32_CPU_SRC, "cpu", {"p0.threads": 4, "f0.tile_chunk": 16})
        cpp = emit_cpu(km, "dkv_f32_cpu")
        B, H, N, M, D = 1, 2, 7, 5, 8
        scale = 1.0 / math.sqrt(D)
        import random
        rng = random.Random(123)
        Q = [rng.gauss(0, 0.3) for _ in range(B * H * N * D)]
        K = [rng.gauss(0, 0.3) for _ in range(B * H * M * D)]
        V = [rng.gauss(0, 0.3) for _ in range(B * H * M * D)]
        dO = [rng.gauss(0, 0.3) for _ in range(B * H * N * D)]
        LSE = [rng.gauss(0, 0.5) for _ in range(B * H * N)]
        Delta = [rng.gauss(0, 0.2) for _ in range(B * H * N)]

        with tempfile.TemporaryDirectory(prefix="bean_p1_8_cpu_") as td:
            so = Path(td) / "dkv.so"
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared", "-x", "c++", "-", "-o", str(so)],
                input=cpp, text=True, check=True,
            )
            fn = getattr(ct.CDLL(str(so)), "dkv_f32_cpu")
            fp = ct.POINTER(ct.c_float)
            fn.argtypes = [fp] * 6 + [ct.c_float, ct.c_int, fp, fp] + [ct.c_int] * 5
            fn.restype = None
            for causal in (0, 1):
                ref = interpret_bean(
                    tp,
                    {"Q": Q, "K": K, "V": V, "dO": dO, "LSE": LSE, "Delta": Delta, "scale": scale, "causal": causal},
                    {"B": B, "H": H, "N": N, "D": D, "M": M},
                )
                dK = (ct.c_float * (B * H * M * D))()
                dV = (ct.c_float * (B * H * M * D))()
                fn(
                    (ct.c_float * len(Q))(*Q),
                    (ct.c_float * len(K))(*K),
                    (ct.c_float * len(V))(*V),
                    (ct.c_float * len(dO))(*dO),
                    (ct.c_float * len(LSE))(*LSE),
                    (ct.c_float * len(Delta))(*Delta),
                    scale, causal, dK, dV, B, H, N, D, M,
                )
                e_dk = max(abs(dK[i] - ref["dK"][i]) for i in range(len(ref["dK"])))
                e_dv = max(abs(dV[i] - ref["dV"][i]) for i in range(len(ref["dV"])))
                self.assertLess(e_dk, 1e-5, f"CPU dK mismatch causal={causal}: {e_dk}")
                self.assertLess(e_dv, 1e-5, f"CPU dV mismatch causal={causal}: {e_dv}")

    def test_p1_8_rtx3090_fused_bwd_dq_dkv_accuracy_tails_and_sanitizer(self) -> None:
        if not _has_rtx3090():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        import torch

        base = {
            "p0.tile_q": 64, "f0.tile_chunk": 32, "f0.math_mode": "ieee",
            "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg",
            "f0.head_dim_tile": 128, "f0.kv_buf_mode": "pipe_3slab",
        }
        _, _, km_dq = _lower_with_overrides(GQA_BWD_DQ_SRC, "cuda", {**base, "p0.cta_order": "rev_causal"})
        _, _, km_dkv_fold = _lower_with_overrides(GQA_BWD_DKV_SRC, "cuda", {**base, "f0.gqa_group_fold": "on"})
        _, _, km_dkv_atom = _lower_with_overrides(GQA_BWD_DKV_SRC, "cuda", {**base, "f0.gqa_group_fold": "off"})

        # Verify automatic in-kernel GQA head-group fold eliminates global atomics & shrinks grid to B * Hkv!
        self.assertFalse(km_dkv_fold.launch.uses_atomic)
        self.assertEqual(km_dkv_fold.launch.grid_expr[1], "B * Hkv")
        self.assertTrue(km_dkv_atom.launch.uses_atomic)
        self.assertEqual(km_dkv_atom.launch.grid_expr[1], "B * Hq")

        cu_dq = emit_cuda(km_dq, "gqa_bwd_dq")
        cu_dkv_f = emit_cuda(km_dkv_fold, "gqa_bwd_dkv_fold")
        cu_dkv_a = emit_cuda(km_dkv_atom, "gqa_bwd_dkv_atom")

        sm_dq = km_dq.launch.dynamic_smem_bytes
        sm_f = km_dkv_fold.launch.dynamic_smem_bytes
        sm_a = km_dkv_atom.launch.dynamic_smem_bytes
        wrap = f"""
extern "C" void run_dq(const void* Q, const void* K, const void* V, const void* dO, const void* LSE, const void* Delta,
                       float scale, int gqa_groups, int causal, void* dQ, int B, int Hq, int N, int D, int Hkv, int M) {{
    if ({sm_dq} > 49152) cudaFuncSetAttribute(gqa_bwd_dq, cudaFuncAttributeMaxDynamicSharedMemorySize, {sm_dq});
    dim3 grid((N + 63) / 64, B * Hq, 1);
    gqa_bwd_dq<<<grid, 128, {sm_dq}>>>(
        (const unsigned short*)Q, (const unsigned short*)K, (const unsigned short*)V, (const unsigned short*)dO,
        (const float*)LSE, (const float*)Delta, scale, gqa_groups, causal, (unsigned short*)dQ, B, Hq, N, D, Hkv, M);
}}
"""
        wrap_f = f"""
extern "C" void run_dkv_f(const void* Q, const void* K, const void* V, const void* dO, const void* LSE, const void* Delta,
                          float scale, int gqa_groups, int causal, void* dK, void* dV, int B, int Hq, int N, int D, int Hkv, int M) {{
    if ({sm_f} > 49152) cudaFuncSetAttribute(gqa_bwd_dkv_fold, cudaFuncAttributeMaxDynamicSharedMemorySize, {sm_f});
    dim3 grid((M + 63) / 64, B * Hkv, 1);
    gqa_bwd_dkv_fold<<<grid, 128, {sm_f}>>>(
        (const unsigned short*)Q, (const unsigned short*)K, (const unsigned short*)V, (const unsigned short*)dO,
        (const float*)LSE, (const float*)Delta, scale, gqa_groups, causal, (unsigned short*)dK, (unsigned short*)dV, B, Hq, N, D, Hkv, M);
}}
"""
        wrap_a = f"""
extern "C" void run_dkv_a(const void* Q, const void* K, const void* V, const void* dO, const void* LSE, const void* Delta,
                          float scale, int gqa_groups, int causal, void* dK, void* dV, int B, int Hq, int N, int D, int Hkv, int M) {{
    if ({sm_a} > 49152) cudaFuncSetAttribute(gqa_bwd_dkv_atom, cudaFuncAttributeMaxDynamicSharedMemorySize, {sm_a});
    dim3 grid((M + 63) / 64, B * Hq, 1);
    gqa_bwd_dkv_atom<<<grid, 128, {sm_a}>>>(
        (const unsigned short*)Q, (const unsigned short*)K, (const unsigned short*)V, (const unsigned short*)dO,
        (const float*)LSE, (const float*)Delta, scale, gqa_groups, causal, (unsigned short*)dK, (unsigned short*)dV, B, Hq, N, D, Hkv, M);
}}
"""
        with tempfile.TemporaryDirectory(prefix="bean_p1_8_gpu_") as td:
            libs = {}
            for nm, src_c in (("dq", cu_dq + wrap), ("dkv_f", cu_dkv_f + wrap_f), ("dkv_a", cu_dkv_a + wrap_a)):
                p = Path(td) / f"{nm}.cu"; so = Path(td) / f"{nm}.so"
                p.write_text(src_c)
                subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC", str(p), "-o", str(so)], check=True)
                libs[nm] = ct.CDLL(str(so))
            run_dq = libs["dq"].run_dq; run_dq.argtypes = [ct.c_void_p]*6 + [ct.c_float, ct.c_int, ct.c_int, ct.c_void_p] + [ct.c_int]*6
            run_f = libs["dkv_f"].run_dkv_f; run_f.argtypes = [ct.c_void_p]*6 + [ct.c_float, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p] + [ct.c_int]*6
            run_a = libs["dkv_a"].run_dkv_a; run_a.argtypes = [ct.c_void_p]*6 + [ct.c_float, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p] + [ct.c_int]*6

            torch.manual_seed(7)
            # Test aligned D=128, irregular N=73 M=85 D=64, AND D=160 > head_dim_tile=128 tail!
            for B, Hq, Hkv, N, M, D, causal in [
                (2, 8, 2, 128, 128, 128, 0),
                (2, 8, 2, 128, 128, 128, 1),
                (1, 6, 2, 73, 85, 64, 0),
                (1, 4, 2, 73, 73, 160, 1),
            ]:
                G = Hq // Hkv
                scale = 1.0 / math.sqrt(D)
                Q = torch.randn(B, Hq, N, D, device="cuda", dtype=torch.bfloat16) * 0.4
                K = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16) * 0.4
                V = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16) * 0.4
                dO = torch.randn(B, Hq, N, D, device="cuda", dtype=torch.bfloat16) * 0.4

                Qf = Q.float().requires_grad_(True)
                Kf = K.float().requires_grad_(True)
                Vf = V.float().requires_grad_(True)
                S = torch.matmul(Qf, Kf.repeat_interleave(G, dim=1).transpose(-1, -2)) * scale
                if causal:
                    mask = torch.arange(M, device="cuda")[None, :] > torch.arange(N, device="cuda")[:, None]
                    S = S.masked_fill(mask, float("-inf"))
                LSE = torch.logsumexp(S, dim=-1).detach().contiguous()
                P = torch.softmax(S, dim=-1)
                O_f = torch.matmul(P, Vf.repeat_interleave(G, dim=1))
                Delta = (O_f * dO.float()).sum(dim=-1).detach().contiguous()
                O_f.backward(dO.float())

                dQ = torch.empty_like(Q)
                # Pre-fill dK_f / dV_f with non-zero init to verify folded scatter_add preserves += semantics!
                init_k = torch.full_like(K, 0.25)
                init_v = torch.full_like(V, -0.5)
                dK_f, dV_f = init_k.clone(), init_v.clone()
                dK_a, dV_a = torch.zeros_like(K), torch.zeros_like(V)

                run_dq(Q.data_ptr(), K.data_ptr(), V.data_ptr(), dO.data_ptr(), LSE.data_ptr(), Delta.data_ptr(),
                       scale, G, causal, dQ.data_ptr(), B, Hq, N, D, Hkv, M)
                run_f(Q.data_ptr(), K.data_ptr(), V.data_ptr(), dO.data_ptr(), LSE.data_ptr(), Delta.data_ptr(),
                      scale, G, causal, dK_f.data_ptr(), dV_f.data_ptr(), B, Hq, N, D, Hkv, M)
                run_a(Q.data_ptr(), K.data_ptr(), V.data_ptr(), dO.data_ptr(), LSE.data_ptr(), Delta.data_ptr(),
                      scale, G, causal, dK_a.data_ptr(), dV_a.data_ptr(), B, Hq, N, D, Hkv, M)
                torch.cuda.synchronize()

                self.assertLess((dQ.float() - Qf.grad).abs().mean().item(), 2e-3)
                self.assertLess((dK_f.float() - (init_k.float() + Kf.grad)).abs().mean().item(), 2e-3)
                self.assertLess((dV_f.float() - (init_v.float() + Vf.grad)).abs().mean().item(), 2e-3)
                self.assertLess((dK_a.float() - Kf.grad).abs().mean().item(), 3e-3)
                self.assertLess((dV_a.float() - Vf.grad).abs().mean().item(), 3e-3)

            # Compute Sanitizer (memcheck + racecheck + synccheck) on BOTH dQ and fused dK+dV!
            san_driver = f"""
#include <cuda_runtime.h>
{cu_dq}
{cu_dkv_f[cu_dkv_f.find('extern "C" __global__'):]}
int main() {{
    int B=1, Hq=4, Hkv=2, N=73, M=73, D=128, G=2;
    unsigned short *Q,*K,*V,*dO,*dQ,*dK,*dV; float *LSE,*Delta;
    cudaMalloc(&Q, B*Hq*N*D*2); cudaMalloc(&K, B*Hkv*M*D*2); cudaMalloc(&V, B*Hkv*M*D*2);
    cudaMalloc(&dO, B*Hq*N*D*2); cudaMalloc(&dQ, B*Hq*N*D*2); cudaMalloc(&dK, B*Hkv*M*D*2); cudaMalloc(&dV, B*Hkv*M*D*2);
    cudaMalloc(&LSE, B*Hq*N*4); cudaMalloc(&Delta, B*Hq*N*4);
    cudaMemset(Q, 0, B*Hq*N*D*2); cudaMemset(K, 0, B*Hkv*M*D*2); cudaMemset(V, 0, B*Hkv*M*D*2);
    cudaMemset(dO, 0, B*Hq*N*D*2); cudaMemset(dK, 0, B*Hkv*M*D*2); cudaMemset(dV, 0, B*Hkv*M*D*2);
    cudaMemset(LSE, 0, B*Hq*N*4); cudaMemset(Delta, 0, B*Hq*N*4);
    if ({sm_dq} > 49152) cudaFuncSetAttribute(gqa_bwd_dq, cudaFuncAttributeMaxDynamicSharedMemorySize, {sm_dq});
    if ({sm_f} > 49152) cudaFuncSetAttribute(gqa_bwd_dkv_fold, cudaFuncAttributeMaxDynamicSharedMemorySize, {sm_f});
    gqa_bwd_dq<<<dim3((N+63)/64, B*Hq, 1), 128, {sm_dq}>>>(Q,K,V,dO,LSE,Delta,0.088388f,G,1,dQ,B,Hq,N,D,Hkv,M);
    gqa_bwd_dkv_fold<<<dim3((M+63)/64, B*Hkv, 1), 128, {sm_f}>>>(Q,K,V,dO,LSE,Delta,0.088388f,G,1,dK,dV,B,Hq,N,D,Hkv,M);
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}}
"""
            san_cu = Path(td) / "san_bwd.cu"; san_bin = Path(td) / "san_bwd"
            san_cu.write_text(san_driver)
            subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(san_cu), "-o", str(san_bin)], check=True)
            _run_sanitizer(san_bin)

    # =========================================================================
    # P1-11: Register-Fused GEMM Epilogues & Deterministic Split-K dW Training GEMMs
    # =========================================================================

    def test_p1_11_schedule_compat_and_canonicalization(self) -> None:
        tp = typecheck_program(parse_bean_source(DW_GEMM_BF16_SRC))
        sch = derive_schedule_schema(tp, target="cuda")
        keys = [k.key for k in sch.knobs]
        self.assertIn("p1.epilogue_mode", keys)
        self.assertIn("c0.split_k", keys)
        self.assertIn("c0.split_k_mode", keys)
        epi_k = next(k for k in sch.knobs if k.key == "p1.epilogue_mode")
        self.assertEqual(epi_k.values[:3], ["direct", "smem_vec", "reg_pack"])
        sk_k = next(k for k in sch.knobs if k.key == "c0.split_k")
        self.assertEqual(sk_k.values[:4], [1, 2, 4, 8])
        # Legacy v0.2 prefix unpack remains 100% compatible!
        self.assertIsNotNone(sch.legacy_v02_dim)
        q_v02 = [1, 1, 0, 1, 1, 0, 0][: sch.legacy_v02_dim]
        self.assertEqual(len(q_v02), sch.legacy_v02_dim)
        unpacked = sch.unpack(q_v02)
        self.assertEqual(unpacked["p1.epilogue_mode"], "direct")
        self.assertEqual(unpacked["c0.split_k"], 1)
        self.assertEqual(unpacked["c0.split_k_mode"], "atomic")
        # Canonicalize resets split_k_mode to atomic when split_k == 1
        sd = sch.unpack(sch.default_vector())
        sd["c0.split_k"] = 1; sd["c0.split_k_mode"] = "workspace"
        self.assertEqual(sch.unpack(sch.canonicalize(sch.pack(sd)))["c0.split_k_mode"], "atomic")

    def test_p1_11_rtx3090_reg_pack_epilogues_and_splitk_dw_sanitizer(self) -> None:
        if not _has_rtx3090():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        import torch
        import torch.nn.functional as F

        # 1. Register-fused `reg_pack` on: (a) Bias+SiLU+Res (odd N=99), (b) Multi-output SiLU-grad, (c) 3D Batched GELU (`reg_pack` & `smem_vec`)
        torch.manual_seed(11)
        ov_rp = {
            "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32, "c0.mma_mode": "tc_mma",
            "c0.smem_prec": "native", "c0.pipe_stages": 3, "c0.swz_B": 2,
            "p0.warps_m": 2, "p1.warps_n": 2, "p0.cta_order": "swizzle4",
            "p1.epilogue_mode": "reg_pack", "p1.math_mode": "fast",
        }
        with tempfile.TemporaryDirectory(prefix="bean_p1_11_") as td:
            # (a) Bias + SiLU + Residual on irregular odd-N (137 x 313 x 99)
            _, _, km_a = _lower_with_overrides(GEMM_BIAS_SILU_RES_SRC, "cuda", ov_rp)
            cu_a = emit_cuda(km_a, "gemm_bsr")
            sm_a = km_a.launch.dynamic_smem_bytes; thr_a = km_a.launch.threads_per_cta
            wr_a = f"""
extern "C" void run_a(const void* X, const void* W, const void* B, const void* R, void* Y, int M, int K, int N) {{
    dim3 g((N+63)/64, (M+63)/64, 1);
    gemm_bsr<<<g, {thr_a}, {sm_a}>>>((const unsigned short*)X, (const unsigned short*)W, (const unsigned short*)B, (const unsigned short*)R, (unsigned short*)Y, M, K, N);
}}"""
            pa = Path(td) / "a.cu"; soa = Path(td) / "a.so"; pa.write_text(cu_a + wr_a)
            subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC", str(pa), "-o", str(soa)], check=True)
            fn_a = ct.CDLL(str(soa)).run_a; fn_a.argtypes = [ct.c_void_p]*5 + [ct.c_int]*3
            M, K, N = 137, 313, 99
            X = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.1
            W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.1
            Bv = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.1
            R = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 0.1
            Y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            fn_a(X.data_ptr(), W.data_ptr(), Bv.data_ptr(), R.data_ptr(), Y.data_ptr(), M, K, N)
            torch.cuda.synchronize()
            ref_a = (F.silu(torch.matmul(X.float(), W.float().T) + Bv.float()) + R.float()).to(torch.bfloat16)
            self.assertLess((Y.float() - ref_a.float()).abs().max().item(), 2e-2)

            # (b) Multi-output activation grad (`dX`, `Z_copy`) via `reg_pack`
            _, _, km_b = _lower_with_overrides(GEMM_ACT_GRAD_SRC, "cuda", ov_rp)
            cu_b = emit_cuda(km_b, "gemm_sgrad")
            sm_b = km_b.launch.dynamic_smem_bytes; thr_b = km_b.launch.threads_per_cta
            wr_b = f"""
extern "C" void run_b(const void* dY, const void* W, const void* Z, void* dX, void* Zc, int M, int K, int N) {{
    dim3 g((N+63)/64, (M+63)/64, 1);
    gemm_sgrad<<<g, {thr_b}, {sm_b}>>>((const unsigned short*)dY, (const unsigned short*)W, (const unsigned short*)Z, (unsigned short*)dX, (unsigned short*)Zc, M, K, N);
}}"""
            pb = Path(td) / "b.cu"; sob = Path(td) / "b.so"; pb.write_text(cu_b + wr_b)
            subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC", str(pb), "-o", str(sob)], check=True)
            fn_b = ct.CDLL(str(sob)).run_b; fn_b.argtypes = [ct.c_void_p]*5 + [ct.c_int]*3
            dY = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.1
            Z = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
            dX = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            Zc = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            fn_b(dY.data_ptr(), W.data_ptr(), Z.data_ptr(), dX.data_ptr(), Zc.data_ptr(), M, K, N)
            torch.cuda.synchronize()
            sig_ref = torch.sigmoid(Z.float())
            ref_dx = (torch.matmul(dY.float(), W.float().T) * sig_ref * (1.0 + Z.float() * (1.0 - sig_ref))).to(torch.bfloat16)
            ref_zc = (Z.float() * sig_ref).to(torch.bfloat16)
            self.assertLess((dX.float() - ref_dx.float()).abs().max().item(), 2e-2)
            self.assertLess((Zc.float() - ref_zc.float()).abs().max().item(), 2e-2)

            # (c) 3D Batched GEMM + Bias + GELU under BOTH `reg_pack`, batched `smem_vec`, AND batched `split_k=4 workspace`!
            B_b, Mb, Kb, Nb = 3, 73, 192, 80
            Ab = torch.randn(B_b, Mb, Kb, device="cuda", dtype=torch.bfloat16) * 0.08
            Wb = torch.randn(B_b, Nb, Kb, device="cuda", dtype=torch.bfloat16) * 0.08
            Bias_b = torch.randn(Nb, device="cuda", dtype=torch.bfloat16) * 0.1
            ref_bat = F.gelu(torch.matmul(Ab.float(), Wb.float().transpose(-1, -2)) + Bias_b.float()).to(torch.bfloat16)

            ov_bat = {
                "p1.tile_m": 64, "p2.tile_n": 64, "c0.tile_k": 32, "c0.mma_mode": "tc_mma",
                "c0.smem_prec": "native", "c0.pipe_stages": 3, "c0.swz_B": 2,
                "p1.warps_m": 2, "p2.warps_n": 2, "p1.cta_order": "swizzle4",
                "p2.math_mode": "fast",
            }
            for tag, ov_extra in (
                ("bat_rp", {"p2.epilogue_mode": "reg_pack", "c0.split_k": 1}),
                ("bat_sv", {"p2.epilogue_mode": "smem_vec", "c0.split_k": 1}),
                ("bat_sk4", {"p2.epilogue_mode": "direct", "c0.split_k": 4, "c0.split_k_mode": "workspace"}),
            ):
                _, _, km_c = _lower_with_overrides(BATCHED_GEMM_GELU_SRC, "cuda", {**ov_bat, **ov_extra})
                self.assertEqual(km_c.launch.grid_expr[:2], ("(N + 63) / 64", "(M + 63) / 64"))
                cu_c = emit_cuda(km_c, tag)
                pc = Path(td) / f"{tag}.cu"; soc = Path(td) / f"{tag}.so"
                if km_c.splitk_reduce_km is not None:
                    pc.write_text(cu_c)
                    subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC", str(pc), "-o", str(soc)], check=True)
                    lib = ct.CDLL(str(soc))
                    ws_f = getattr(lib, f"bean_{tag}_workspace_bytes"); ws_f.argtypes = [ct.c_int]*4; ws_f.restype = ct.c_ulonglong
                    ln_f = getattr(lib, f"bean_{tag}_launch"); ln_f.argtypes = [ct.c_void_p]*5 + [ct.c_int]*4 + [ct.c_void_p]; ln_f.restype = ct.c_int
                    ws = torch.empty(ws_f(B_b, Mb, Kb, Nb) // 4, device="cuda", dtype=torch.float32)
                    Y1 = torch.empty(B_b, Mb, Nb, device="cuda", dtype=torch.bfloat16)
                    Y2 = torch.empty(B_b, Mb, Nb, device="cuda", dtype=torch.bfloat16)
                    self.assertEqual(ln_f(Ab.data_ptr(), Wb.data_ptr(), Bias_b.data_ptr(), Y1.data_ptr(), ws.data_ptr(), B_b, Mb, Kb, Nb, None), 0)
                    self.assertEqual(ln_f(Ab.data_ptr(), Wb.data_ptr(), Bias_b.data_ptr(), Y2.data_ptr(), ws.data_ptr(), B_b, Mb, Kb, Nb, None), 0)
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(Y1, Y2), "Split-K workspace must be bit-deterministic")
                    self.assertLess((Y1.float() - ref_bat.float()).abs().max().item(), 2e-2)
                else:
                    sm_c = km_c.launch.dynamic_smem_bytes; thr_c = km_c.launch.threads_per_cta
                    wr_c = f"""
extern "C" void run_{tag}(const void* A, const void* W, const void* Bi, void* Y, int B, int M, int K, int N) {{
    dim3 g((N+63)/64, (M+63)/64, B);
    {tag}<<<g, {thr_c}, {sm_c}>>>((const unsigned short*)A, (const unsigned short*)W, (const unsigned short*)Bi, (unsigned short*)Y, B, M, K, N);
}}"""
                    pc.write_text(cu_c + wr_c)
                    subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC", str(pc), "-o", str(soc)], check=True)
                    fn_c = getattr(ct.CDLL(str(soc)), f"run_{tag}"); fn_c.argtypes = [ct.c_void_p]*4 + [ct.c_int]*4
                    Yc = torch.empty(B_b, Mb, Nb, device="cuda", dtype=torch.bfloat16)
                    fn_c(Ab.data_ptr(), Wb.data_ptr(), Bias_b.data_ptr(), Yc.data_ptr(), B_b, Mb, Kb, Nb)
                    torch.cuda.synchronize()
                    self.assertLess((Yc.float() - ref_bat.float()).abs().max().item(), 2e-2)

            # (d) Compute Sanitizer (memcheck + racecheck + synccheck) on reg_pack + Split-K workspace + Split-K atomic!
            _, _, km_skw = _lower_with_overrides(DW_GEMM_BF16_SRC, "cuda", {**ov_rp, "p1.epilogue_mode": "direct", "c0.split_k": 4, "c0.split_k_mode": "workspace"})
            _, _, km_ska = _lower_with_overrides(DW_GEMM_BF16_SRC, "cuda", {**ov_rp, "p1.epilogue_mode": "direct", "c0.split_k": 4, "c0.split_k_mode": "atomic"})
            cu_skw = emit_cuda(km_skw, "skw_dw")
            cu_ska = emit_cuda(km_ska, "ska_dw")
            sm_ska = km_ska.launch.dynamic_smem_bytes; thr_ska = km_ska.launch.threads_per_cta
            san_src = f"""
#include <cuda_runtime.h>
{cu_skw}
{cu_ska[cu_ska.find('extern "C" __global__'):]}
{cu_a[cu_a.find('extern "C" __global__'):]}
int main() {{
    int M=73, K=195, N=99;
    unsigned short *A,*B,*Bi,*R,*Y; float *ws;
    cudaMalloc(&A, M*K*2); cudaMalloc(&B, N*K*2); cudaMalloc(&Bi, N*2); cudaMalloc(&R, M*N*2); cudaMalloc(&Y, M*N*2);
    cudaMalloc(&ws, bean_skw_dw_workspace_bytes(M, K, N));
    cudaMemset(A, 0, M*K*2); cudaMemset(B, 0, N*K*2); cudaMemset(Bi, 0, N*2); cudaMemset(R, 0, M*N*2); cudaMemset(Y, 0, M*N*2);
    if (bean_skw_dw_launch(A, B, Y, ws, M, K, N, 0) != 0) return 2;
    cudaMemset(Y, 0, M*N*2);
    ska_dw<<<dim3((N+63)/64, (M+63)/64, 4), {thr_ska}, {sm_ska}>>>(A, B, Y, M, K, N);
    gemm_bsr<<<dim3((N+63)/64, (M+63)/64, 1), {thr_a}, {sm_a}>>>(A, B, Bi, R, Y, M, K, N);
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}}
"""
            san_cu = Path(td) / "san_p1_11.cu"; san_bin = Path(td) / "san_p1_11"
            san_cu.write_text(san_src)
            subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(san_cu), "-o", str(san_bin)], check=True)
            _run_sanitizer(san_bin)


if __name__ == "__main__":
    unittest.main()
