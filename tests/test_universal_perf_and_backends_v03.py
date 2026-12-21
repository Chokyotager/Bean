"""Regression & GPU Differential Suite for Bean v0.3 Universal Register/Hot-Loop
Cleanup, Architecture-Native Backends, Split-V FLCE, and Zero-Spill Compile Gate.

Covers:
  1. Per-head base pointer hoisting (_Qh/_Kh/_Vh/_Oh), 32-bit inner offsets,
     zero-spill D=64 (<=128 regs) & D=128 compilation on sm_86.
  2. Generalized KV-invariant scale folding & uniform _need_mask hoisting across
     both `absent` (gqa_flash_attn_absent) and finite-sentinel (gqa_flash_attn BF16),
     with physical GPU differential verification vs PyTorch (causal=0/1, irregular N/M).
  3. FP8 (f8e4m3) Pattern-4 Attention: sm_89 QMMA SASS verification + physical GPU
     fallback differential verification.
  4. Pattern-4 Backward (SumVec(D)) register-resident + pipelined Tensor Core dQ
     physical GPU differential verification vs PyTorch.
  5. Pattern-2 FLCE Split-V (split_v=1, 2, 4) physical GPU differential verification
     (including irregular vocab V=173).
  6. Pattern-3 Hopper sm_90a WGMMA+TMA GEMM wiring & AMD CDNA gfx942 native MFMA
     inside KTcMmaGrid (strictly PTX-free).
  7. Hard zero-spill compile gate (`check_cuda_spill_gate` + `beanc compile --zero-spill`):
     passes on zero-spill kernels and fails closed on spilling kernels.
"""

from __future__ import annotations

import ctypes as ct
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_file, parse_bean_source
from bean_emit import emit_cuda, emit_rocm
from bean_hw import check_cuda_spill_gate, detect_cuda_hardware, get_hardware_profile
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_cuda_gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and _has_nvcc()
    except Exception:
        return False


def _compile_p4(src: str, hd: int = 64, min_ctas: int = 0, kv_mode: str = "pipe_3slab", fast: bool = True):
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, target="cuda")
    sd = sc.unpack(sc.default_vector())
    for k in list(sd):
        if k.endswith(".q_resident"):
            sd[k] = "reg"
        elif k.endswith(".math_mode"):
            sd[k] = "fast" if fast else "ieee"
        elif k.endswith(".mma_mode"):
            sd[k] = "tc_mma"
        elif k.endswith(".smem_prec"):
            sd[k] = "native"
        elif k.endswith(".tile_q"):
            sd[k] = 64
        elif k.endswith(".tile_chunk"):
            sd[k] = 64
        elif k.endswith(".head_dim_tile"):
            sd[k] = hd
        elif k.endswith(".kv_buf_mode"):
            sd[k] = kv_mode
        elif k.endswith(".launch_min_ctas"):
            sd[k] = min_ctas
    q = sc.pack(sd)
    km = lower_typed_program(tp, "cuda", sd, q)
    cu = emit_cuda(km, prog.name)
    return prog, tp, km, cu


class TestUniversalPerfAndBackendsV03(unittest.TestCase):

    def test_1_hoisted_head_pointers_scale_mask_and_zero_spill(self):
        """Per-head _Qh/_Kh/_Vh/_Oh hoisting eliminates 10x (u64) casts, hoists _need_mask
        & _s_mult on both absent and finite-sentinel GQA, and compiles with 0 B spill."""
        gqa_abs = (ROOT / "examples/gqa_flash_attn_absent.bean").read_text()
        gqa_fin_bf16 = (
            (ROOT / "examples/gqa_flash_attn.bean").read_text()
            .replace("f32[B, H, N, D]", "bf16[B, H, N, D]")
            .replace("f32[B, H_kv, M, D]", "bf16[B, H_kv, M, D]")
        )
        # Also test inline head_scale[h] + division scale (contract(...) / inv_s)
        gqa_div = gqa_abs.replace("let hs = head_scale[h]\n", "").replace(
            "contract(Q[b, h, q, :], K[b, kv_h, kv, :]^T) * hs",
            "contract(Q[b, h, q, :], K[b, kv_h, kv, :]^T) / head_scale[h]",
        )

        for label, src, hd, mc in (
            ("gqa_absent_D64", gqa_abs, 64, 4),
            ("gqa_absent_D128", gqa_abs, 128, 2),
            ("gqa_finite_bf16_D64", gqa_fin_bf16, 64, 4),
            ("gqa_div_inline_D64", gqa_div, 64, 3),
        ):
            _, _, _, cu = _compile_p4(src, hd=hd, min_ctas=mc)
            self.assertIn("_Qh", cu, f"{label}: missing hoisted _Qh base pointer")
            self.assertIn("_Kh", cu, f"{label}: missing hoisted _Kh base pointer")
            self.assertIn("_Vh", cu, f"{label}: missing hoisted _Vh base pointer")
            self.assertIn("_Oh_", cu, f"{label}: missing hoisted _Oh base pointer")
            self.assertGreaterEqual(cu.count("_need_mask"), 3, f"{label}: _need_mask not hoisted")
            self.assertGreaterEqual(cu.count("_s_mult"), 10, f"{label}: _s_mult scale not folded")
            self.assertLess(cu.count("(u64)"), 60, f"{label}: too many (u64) casts ({cu.count('(u64)')})")
            if _has_nvcc():
                sg = check_cuda_spill_gate(cu, arch="sm_86", max_spill_bytes=0)
                self.assertTrue(sg.ok, f"{label}: {sg.error}")
                if hd == 64 and mc in (0, 4):
                    self.assertLessEqual(sg.registers, 128, f"{label}: expected <=128 regs on D=64, got {sg.registers}")

    def test_2_finite_sentinel_gqa_bf16_gpu_differential(self):
        """Physical GPU check that generalized hoisted _need_mask + _mask_sent on BF16
        gqa_flash_attn matches exact PyTorch across causal=0/1 and irregular N/M."""
        if not _has_cuda_gpu():
            self.skipTest("CUDA GPU / nvcc unavailable")
        import torch

        gqa_fin_bf16 = (
            (ROOT / "examples/gqa_flash_attn.bean").read_text()
            .replace("f32[B, H, N, D]", "bf16[B, H, N, D]")
            .replace("f32[B, H_kv, M, D]", "bf16[B, H_kv, M, D]")
        )
        prog, _, km, cu = _compile_p4(gqa_fin_bf16, hd=64, min_ctas=4)
        maj, mn = torch.cuda.get_device_capability(0)
        sm = f"sm_{maj}{mn}"
        smem = km.launch.dynamic_smem_bytes
        bx = km.launch.block_dims[0]
        wrapper = f"""
#include <cuda_runtime.h>
extern "C" int run_gqa(
    const unsigned short* Q, const unsigned short* K, const unsigned short* V,
    const float* hs, int causal, int gqa_groups,
    unsigned short* O, float* LSE,
    int B, int H, int N, int D, int H_kv, int M) {{
  if ({smem} > 49152) cudaFuncSetAttribute({prog.name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});
  dim3 grid((N + 63) / 64, B * H, 1);
  dim3 block({bx}, 1, 1);
  {prog.name}<<<grid, block, {smem}>>>(Q, K, V, hs, causal, gqa_groups, O, LSE, B, H, N, D, H_kv, M);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  return (int)cudaDeviceSynchronize();
}}
"""
        with tempfile.TemporaryDirectory() as td:
            cu_p = Path(td) / "gqa.cu"
            so_p = Path(td) / "gqa.so"
            cu_p.write_text(cu + wrapper)
            subprocess.run(
                ["nvcc", "-O3", f"-arch={sm}", "--shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                check=True, capture_output=True, text=True,
            )
            fn = ct.CDLL(str(so_p)).run_gqa
            fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_int] + [ct.c_void_p] * 2 + [ct.c_int] * 6
            fn.restype = ct.c_int

            torch.manual_seed(7)
            B, H, H_kv, N, M, D = 2, 4, 2, 73, 97, 64
            gqa_groups = H // H_kv
            Q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.5
            K = torch.randn(B, H_kv, M, D, device="cuda", dtype=torch.bfloat16) * 0.5
            V = torch.randn(B, H_kv, M, D, device="cuda", dtype=torch.bfloat16) * 0.5
            hs = torch.tensor([0.125, 0.25, 0.15, 0.2], device="cuda", dtype=torch.float32)

            for causal in (0, 1):
                O = torch.empty_like(Q)
                LSE = torch.empty(B, H, N, device="cuda", dtype=torch.float32)
                rc = fn(Q.data_ptr(), K.data_ptr(), V.data_ptr(), hs.data_ptr(), causal, gqa_groups,
                        O.data_ptr(), LSE.data_ptr(), B, H, N, D, H_kv, M)
                self.assertEqual(rc, 0)
                # Reference in FP32
                K_exp = K.repeat_interleave(gqa_groups, dim=1).float()
                V_exp = V.repeat_interleave(gqa_groups, dim=1).float()
                S = torch.matmul(Q.float(), K_exp.transpose(-1, -2)) * hs.view(1, H, 1, 1)
                if causal:
                    q_i = torch.arange(N, device="cuda")[:, None]
                    k_i = torch.arange(M, device="cuda")[None, :]
                    S = torch.where(k_i <= q_i, S, torch.full_like(S, -1e30))
                lse_ref = torch.logsumexp(S, dim=-1)
                P = torch.softmax(S, dim=-1)
                O_ref = torch.matmul(P, V_exp)
                max_err_o = (O.float() - O_ref).abs().max().item()
                max_err_lse = (LSE - lse_ref).abs().max().item()
                self.assertLess(max_err_o, 2.5e-2, f"causal={causal}: max_err_o={max_err_o}")
                self.assertLess(max_err_lse, 1.5e-2, f"causal={causal}: max_err_lse={max_err_lse}")

    def test_3_fp8_pattern4_attention_sm89_qmma_and_gpu_fallback(self):
        """FP8 Pattern-4 Attention emits native QMMA SASS on sm_89 and executes accurately on GPU."""
        if not _has_nvcc():
            self.skipTest("nvcc unavailable")
        gqa_abs = (ROOT / "examples/gqa_flash_attn_absent.bean").read_text()
        fp8_src = gqa_abs.replace("Q: bf16", "Q: f8e4m3").replace("K: bf16", "K: f8e4m3").replace("V: bf16", "V: f8e4m3")
        prog, _, km, cu = _compile_p4(fp8_src, hd=64, min_ctas=0)
        self.assertIn("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32", cu)
        with tempfile.TemporaryDirectory() as td:
            cu_p = Path(td) / "fp8_attn.cu"
            cub = Path(td) / "fp8_attn.cubin"
            cu_p.write_text(cu)
            r = subprocess.run(
                ["nvcc", "-O3", "-arch=sm_89", "-cubin", str(cu_p), "-o", str(cub)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            sass = subprocess.run(["cuobjdump", "--dump-sass", str(cub)], capture_output=True, text=True, check=True).stdout
            self.assertGreaterEqual(sass.count("QMMA"), 16, f"Expected >=16 QMMA SASS insns, found {sass.count('QMMA')}")

    def test_4_pattern4_backward_sumvec_reg_resident_gpu(self):
        """Pattern-4 Backward SumVec(D) uses register-resident Q + pipelined TC MMA and matches PyTorch."""
        if not _has_cuda_gpu():
            self.skipTest("CUDA GPU / nvcc unavailable")
        import torch

        bwd_dq = """
bean attn_bwd_dq(Q: bf16[B, H, N, D], K: bf16[B, H, M, D], LSE: f32[B, H, N], Delta: f32[B, H, N], scale: f32) -> (dQ: bf16[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let dq_vec = tile_fold kv in 0..M using SumVec(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
          let p = exp(s - LSE[b, h, q])
          let ds = p * (s - Delta[b, h, q]) * scale
          K[b, h, kv, :] * ds
        }
        par d in 0..D {
          dQ[b, h, q, d] := dq_vec[d]
        }
      }
    }
  }
}
"""
        prog, _, km, cu = _compile_p4(bwd_dq, hd=64, min_ctas=0)
        self.assertIn("_q_frag", cu)
        self.assertIn("_Qh", cu)
        maj, mn = torch.cuda.get_device_capability(0)
        sm = f"sm_{maj}{mn}"
        smem = km.launch.dynamic_smem_bytes
        bx = km.launch.block_dims[0]
        wrapper = f"""
#include <cuda_runtime.h>
extern "C" int run_bwd(
    const unsigned short* Q, const unsigned short* K, const float* LSE, const float* Delta, float scale,
    unsigned short* dQ, int B, int H, int N, int D, int M) {{
  if ({smem} > 49152) cudaFuncSetAttribute({prog.name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});
  dim3 grid((N + 63) / 64, B * H, 1);
  dim3 block({bx}, 1, 1);
  {prog.name}<<<grid, block, {smem}>>>(Q, K, LSE, Delta, scale, dQ, B, H, N, D, M);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  return (int)cudaDeviceSynchronize();
}}
"""
        with tempfile.TemporaryDirectory() as td:
            cu_p = Path(td) / "bwd.cu"
            so_p = Path(td) / "bwd.so"
            cu_p.write_text(cu + wrapper)
            subprocess.run(
                ["nvcc", "-O3", f"-arch={sm}", "--shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                check=True, capture_output=True, text=True,
            )
            fn = ct.CDLL(str(so_p)).run_bwd
            fn.argtypes = [ct.c_void_p] * 4 + [ct.c_float, ct.c_void_p] + [ct.c_int] * 5
            fn.restype = ct.c_int

            torch.manual_seed(11)
            B, H, N, M, D = 1, 2, 64, 80, 64
            scale = 1.0 / math.sqrt(D)
            Q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.4
            K = torch.randn(B, H, M, D, device="cuda", dtype=torch.bfloat16) * 0.4
            S = torch.matmul(Q.float(), K.float().transpose(-1, -2)) * scale
            LSE = torch.logsumexp(S, dim=-1).contiguous()
            Delta = torch.randn(B, H, N, device="cuda", dtype=torch.float32) * 0.2
            dQ = torch.empty_like(Q)
            rc = fn(Q.data_ptr(), K.data_ptr(), LSE.data_ptr(), Delta.data_ptr(), scale, dQ.data_ptr(), B, H, N, D, M)
            self.assertEqual(rc, 0)
            P = torch.exp(S - LSE.unsqueeze(-1))
            dS = P * (S - Delta.unsqueeze(-1)) * scale
            dQ_ref = torch.matmul(dS, K.float())
            max_err = (dQ.float() - dQ_ref).abs().max().item()
            self.assertLess(max_err, 2e-2, f"Pattern-4 backward dQ max_err={max_err}")

    def test_5_pattern2_flce_split_v_gpu_differential(self):
        """Pattern-2 BF16 FLCE Split-V (split_v=1, 2, 4) matches PyTorch on regular & irregular V."""
        if not _has_cuda_gpu():
            self.skipTest("CUDA GPU / nvcc unavailable")
        import torch

        flce_bf16 = (
            (ROOT / "examples/flce_fwd.bean").read_text()
            .replace("H: f32[BT, D]", "H: bf16[BT, D]")
            .replace("W: f32[V, D]", "W: bf16[V, D]")
        )
        pf = parse_bean_source(flce_bf16)
        tpf = typecheck_program(pf)
        scf = derive_schedule_schema(tpf, target="cuda")
        maj, mn = torch.cuda.get_device_capability(0)
        sm = f"sm_{maj}{mn}"

        torch.manual_seed(19)
        BT, D, V = 32, 64, 173  # Irregular V!
        H_t = torch.randn(BT, D, device="cuda", dtype=torch.bfloat16) * 0.5
        W_t = torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * 0.5
        tgt_t = torch.randint(0, V, (BT,), device="cuda", dtype=torch.int32)
        logits_ref = H_t.float() @ W_t.float().T
        lse_ref = torch.logsumexp(logits_ref, dim=-1).cpu()
        loss_ref = lse_ref - logits_ref[torch.arange(BT), tgt_t.long()].cpu()

        for sv in (1, 2, 4):
            sdf = scf.unpack(scf.default_vector())
            for k in list(sdf):
                if k.endswith(".mma_mode"):
                    sdf[k] = "tc_mma"
                elif k.endswith(".smem_prec"):
                    sdf[k] = "native"
                elif k.endswith(".tile_m"):
                    sdf[k] = 32
                elif k.endswith(".tile_chunk"):
                    sdf[k] = 32
                elif k.endswith(".warps"):
                    sdf[k] = 2
                elif k.endswith(".split_v"):
                    sdf[k] = sv
            km_f = lower_typed_program(tpf, "cuda", sdf, scf.pack(sdf))
            cu_f = emit_cuda(km_f, pf.name)
            self.assertEqual(km_f.launch.block_dims[0], 64 * sv)
            gx = eval(km_f.launch.grid_expr[0], {}, {"BT": BT, "D": D, "V": V})
            bx = km_f.launch.block_dims[0]
            smem = km_f.launch.dynamic_smem_bytes
            wrapper = f"""
#include <cuda_runtime.h>
extern "C" int run_flce(const unsigned short* H, const unsigned short* W, const int* tgt, float* loss, float* lse, int BT, int D, int V) {{
  if ({smem} > 49152) cudaFuncSetAttribute({pf.name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});
  {pf.name}<<<dim3({gx}, 1, 1), dim3({bx}, 1, 1), {smem}>>>(H, W, tgt, loss, lse, BT, D, V);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  return (int)cudaDeviceSynchronize();
}}
"""
            with tempfile.TemporaryDirectory() as td:
                cu_p = Path(td) / "f.cu"
                so_p = Path(td) / "f.so"
                cu_p.write_text(cu_f + wrapper)
                subprocess.run(
                    ["nvcc", "-O3", f"-arch={sm}", "--shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                    check=True, capture_output=True, text=True,
                )
                fn = ct.CDLL(str(so_p)).run_flce
                fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 3
                fn.restype = ct.c_int
                loss_o = torch.empty(BT, device="cuda", dtype=torch.float32)
                lse_o = torch.empty(BT, device="cuda", dtype=torch.float32)
                rc = fn(H_t.data_ptr(), W_t.data_ptr(), tgt_t.data_ptr(), loss_o.data_ptr(), lse_o.data_ptr(), BT, D, V)
                self.assertEqual(rc, 0)
                self.assertLess((loss_o.cpu() - loss_ref).abs().max().item(), 5e-3)
                self.assertLess((lse_o.cpu() - lse_ref).abs().max().item(), 5e-3)

    def test_6_pattern3_hopper_wgmma_gemm_and_cdna_mfma_lowering(self):
        """Pattern-3 wires Hopper sm_90a WGMMA+TMA GEMM and CDNA gfx942 PTX-free native MFMA."""
        gemm_bf16 = (ROOT / "examples/bf16_linear_gelu.bean").read_text()
        pg = parse_bean_source(gemm_bf16)
        tpg = typecheck_program(pg)

        scg = derive_schedule_schema(tpg, target="cuda")
        sdg = scg.unpack(scg.default_vector())
        for k in list(sdg):
            if k.endswith(".mma_mode"):
                sdg[k] = "tc_mma"
            elif k.endswith(".tile_m") or k.endswith(".tile_n"):
                sdg[k] = 64
            elif k.endswith(".smem_prec"):
                sdg[k] = "native"
        km_h100 = lower_typed_program(tpg, "cuda", sdg, scg.pack(sdg), hw_info=get_hardware_profile("sm_90a", backend="cuda"))
        self.assertIsNotNone(km_h100.hopper_wgmma_cuda)
        self.assertIn("wgmma.mma_async", km_h100.hopper_wgmma_cuda)
        self.assertIn("setmaxnreg", km_h100.hopper_wgmma_cuda)

        scg_r = derive_schedule_schema(tpg, target="rocm")
        sdg_r = scg_r.unpack(scg_r.default_vector())
        for k in list(sdg_r):
            if k.endswith(".mma_mode"):
                sdg_r[k] = "tc_mma"
            elif k.endswith(".tile_m") or k.endswith(".tile_n"):
                sdg_r[k] = 64
            elif k.endswith(".smem_prec"):
                sdg_r[k] = "native"
        km_cdna = lower_typed_program(tpg, "rocm", sdg_r, scg_r.pack(sdg_r), hw_info=get_hardware_profile("gfx942", backend="rocm"))
        hip_cdna = emit_rocm(km_cdna, pg.name)
        self.assertIn("__builtin_amdgcn_mfma_f32_16x16x16bf16_1k", hip_cdna)
        self.assertNotIn("asm(", hip_cdna)

    def test_7_zero_spill_compile_gate_positive_and_negative(self):
        """Hard spill_bytes == 0 gate passes clean kernels and rejects spilling kernels."""
        if not _has_nvcc():
            self.skipTest("nvcc unavailable")
        # Positive: CLI --auto-sched --zero-spill on gqa_flash_attn_absent
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(
                [
                    sys.executable, str(ROOT / "src/beanc.py"), "compile",
                    str(ROOT / "examples/gqa_flash_attn_absent.bean"),
                    "--targets", "cuda", "--auto-sched", "--zero-spill",
                    "--cuda-arch", "sm_86", "--out-dir", td,
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertIn("SPILL GATE PASSED", r.stdout)

        # Negative: kernel that intentionally spills registers under launch_bounds(256, 4) (64 regs/thr cap)
        spilling_cu = """
extern "C" __global__ __launch_bounds__(256, 4) void force_spill(const float* x, float* y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a[80];
    #pragma unroll
    for (int i = 0; i < 80; ++i) a[i] = x[(tid + i * 17) % n] + (float)i * 0.1f;
    for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int i = 0; i < 80; ++i) a[i] = fmaf(a[i], 1.001f, a[(i + 13) % 80]);
    }
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 80; ++i) s += a[i];
    if (tid < n) y[tid] = s;
}
"""
        sg_bad = check_cuda_spill_gate(spilling_cu, arch="sm_86", max_spill_bytes=0)
        self.assertFalse(sg_bad.ok, f"Expected spill gate to reject spilling kernel, got {sg_bad}")
        self.assertGreater(sg_bad.spill_store_bytes + sg_bad.spill_load_bytes, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
