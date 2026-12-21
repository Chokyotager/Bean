#!/usr/bin/env python3
"""Comprehensive test suite for `bean_torch_ops.py`, `bean_emit_triton.py`, and
`examples/integrations/hf_axolotl_vllm_demo.py`.

Covers:
  1. `torch.library.opcheck` (test_schema, test_autograd_registration, test_faketensor,
     test_aot_dispatch_dynamic) on BOTH CPU and CUDA (RTX 3090), for single-output,
     multi-output, compiled-backward, and BF16 mixed-precision ops.
  2. `torch.autograd.gradcheck` (FP32 finite-diff + FP64 analytical parity) and 5-step
     training-loop equivalence against pure PyTorch on CPU & RTX 3090.
  3. `torch.compile(fullgraph=True, dynamic=True)` across changing dynamic shapes on CPU
     and CUDA (RTX 3090), plus custom non-default `torch.cuda.Stream()` ordering test.
  4. Strict mixed-precision per-parameter ABI validation (wrong dtype, wrong rank,
     non-contiguous layout, device mismatch, symbolic dim mismatch, fallback control,
     and on-disk `.so` caching).
  5. Experimental Triton backend physically executed on RTX 3090 across ALL 6 required
     operator classes (elementwise/AdamW/Lion/AdEMAMix/GRPO/DPO/FocalLoss, row reductions/
     OnlineSoftmax, RMSNorm+SwiGLU & LayerNorm+GELU, BF16 GEMM & dual-contract SwiGLU Linear,
     FlashAttention & GQA FlashAttention, and multi-output fused kernels) differentially
     verified against PyTorch, plus conditional Triton schedule schema & fail-closed
     `strict_v1` check!
  6. End-to-end execution of `examples/integrations/hf_axolotl_vllm_demo.py`.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch
from torch.library import opcheck

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bean_ast import parse_bean_file, parse_bean_source
from bean_emit_pytorch import emit_pytorch
from bean_emit_triton import (
    TritonSchedule,
    compile_triton_callable,
    derive_triton_schedule_schema,
    emit_triton,
    verify_triton_strict,
)
from bean_torch_ops import register_bean_op
from bean_typecheck import typecheck_program
from bean_verify_strict import StrictVerifyResult


def _get_rtx_device() -> torch.device:
    assert torch.cuda.is_available(), "CUDA GPU is required for RTX 3090 tests"
    for idx in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(idx) >= (7, 0):
            return torch.device("cuda", idx)
    raise AssertionError("No sm_70+ CUDA GPU found")


def _run_pytorch_ref(tp, *args):
    ns = {}
    exec(emit_pytorch(tp, "ref_fn"), ns)
    return ns["ref_fn"](*args)


_RMSNORM_FWD_SRC = """
bean test_rmsnorm_fwd(
    X: f32[R, D],
    W: f32[D],
    eps: f32
) -> (Y: f32[R, D]) {
  par r in 0..R {
    let ss = tile_fold d in 0..D using Sum { X[r, d] * X[r, d] }
    let inv_rms = rsqrt(ss / f32(D) + eps)
    par d in 0..D {
      Y[r, d] := X[r, d] * inv_rms * W[d]
    }
  }
}
"""

_ADAMW_SRC = """
bean test_adamw_step(
    W: f32[N], G: f32[N], M: f32[N], V: f32[N],
    lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32
) -> (W_out: f32[N], M_out: f32[N], V_out: f32[N]) {
  par i in 0..N {
    let g = G[i]
    let m = beta1 * M[i] + (1.0 - beta1) * g
    let v = beta2 * V[i] + (1.0 - beta2) * g * g
    W_out[i] := W[i] * (1.0 - lr * wd) - lr * m / (sqrt(v) + eps)
    M_out[i] := m
    V_out[i] := v
  }
}
"""

_LION_SRC = """
bean test_lion_step(
    W: f32[N], G: f32[N], M: f32[N],
    lr: f32, beta1: f32, beta2: f32, wd: f32
) -> (W_out: f32[N], M_out: f32[N]) {
  par i in 0..N {
    let u = beta1 * M[i] + (1.0 - beta1) * G[i]
    let s = mask(u > 0.0, 1.0, mask(u < 0.0, -1.0, 0.0))
    W_out[i] := W[i] * (1.0 - lr * wd) - lr * s
    M_out[i] := beta2 * M[i] + (1.0 - beta2) * G[i]
  }
}
"""

_ADEMAMIX_SRC = """
bean test_ademamix_step(
    W: f32[N], G: f32[N], M1: f32[N], M2: f32[N], V: f32[N],
    lr: f32, beta1: f32, beta2: f32, beta3: f32, alpha: f32, eps: f32, wd: f32
) -> (W_out: f32[N], M1_out: f32[N], M2_out: f32[N], V_out: f32[N]) {
  par i in 0..N {
    let g = G[i]
    let m1 = beta1 * M1[i] + (1.0 - beta1) * g
    let m2 = beta3 * M2[i] + (1.0 - beta3) * g
    let v = beta2 * V[i] + (1.0 - beta2) * g * g
    W_out[i] := W[i] * (1.0 - lr * wd) - lr * (m1 + alpha * m2) / (sqrt(v) + eps)
    M1_out[i] := m1
    M2_out[i] := m2
    V_out[i] := v
  }
}
"""

_GRPO_SRC = """
bean test_grpo_loss(
    logp: f32[B, T], old_logp: f32[B, T], ref_logp: f32[B, T], adv: f32[B],
    clip_eps: f32, kl_beta: f32
) -> (loss: f32[B, T]) {
  par b in 0..B {
    par t in 0..T {
      let ratio = exp(logp[b, t] - old_logp[b, t])
      let clipped = clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
      let a = adv[b]
      let surr = min(ratio * a, clipped * a)
      let log_r = ref_logp[b, t] - logp[b, t]
      let kl = exp(log_r) - log_r - 1.0
      loss[b, t] := -surr + kl_beta * kl
    }
  }
}
"""

_DPO_SRC = """
bean test_dpo_loss(
    pi_w: f32[N], pi_l: f32[N], ref_w: f32[N], ref_l: f32[N], beta: f32
) -> (loss: f32[N], margin: f32[N]) {
  par i in 0..N {
    let m = beta * ((pi_w[i] - ref_w[i]) - (pi_l[i] - ref_l[i]))
    margin[i] := m
    loss[i] := -logsigmoid(m)
  }
}
"""

_FOCAL_SRC = """
bean test_focal_loss(
    logits: f32[N], targets: f32[N], alpha: f32, gamma: f32
) -> (loss: f32[N]) {
  par i in 0..N {
    let z = logits[i]
    let y = targets[i]
    let p = sigmoid(z)
    let pt = y * p + (1.0 - y) * (1.0 - p)
    let bce = softplus(z) - y * z
    let wt = y * alpha + (1.0 - y) * (1.0 - alpha)
    loss[i] := wt * pow(1.0 - pt, gamma) * bce
  }
}
"""

_ROW_SUM_MAX_SRC = """
bean test_row_sum_max(
    X: f32[R, C]
) -> (row_sum: f32[R], row_max: f32[R]) {
  par r in 0..R {
    let s = tile_fold c in 0..C using Sum { X[r, c] }
    let m = tile_fold c in 0..C using Max { X[r, c] }
    row_sum[r] := s
    row_max[r] := m
  }
}
"""

_OPCHECK_UTILS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
    "test_aot_dispatch_dynamic",
)


class TestTorchOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cuda_dev = _get_rtx_device()
        cls.rmsnorm_fwd_prog = parse_bean_source(_RMSNORM_FWD_SRC)
        cls.rmsnorm_bwd_prog = parse_bean_file(str(_REPO_ROOT / "examples" / "rmsnorm_bwd.bean"))
        cls.rmsnorm_swiglu_prog = parse_bean_file(str(_REPO_ROOT / "examples" / "rmsnorm_swiglu.bean"))
        cls.bf16_linear_prog = parse_bean_file(str(_REPO_ROOT / "examples" / "bf16_linear_gelu.bean"))
        cls.dpo_prog = parse_bean_source(_DPO_SRC)

        cls.op_rmsnorm = register_bean_op(
            cls.rmsnorm_fwd_prog,
            op_name="ut_rmsnorm_compiled_bwd",
            bwd_prog=cls.rmsnorm_bwd_prog,
        )
        cls.op_swiglu = register_bean_op(
            cls.rmsnorm_swiglu_prog,
            op_name="ut_rmsnorm_swiglu",
        )
        cls.op_bf16_linear = register_bean_op(
            cls.bf16_linear_prog,
            op_name="ut_bf16_linear_gelu",
        )
        cls.op_dpo = register_bean_op(
            cls.dpo_prog,
            op_name="ut_dpo_multi_out",
        )

    def test_01_opcheck_cpu_and_cuda(self) -> None:
        torch.manual_seed(10)
        for dev in (torch.device("cpu"), self.cuda_dev):
            # 1a. Compiled-backward RMSNorm
            X = torch.randn(6, 32, device=dev, requires_grad=True)
            W = torch.randn(32, device=dev, requires_grad=True)
            res = opcheck(self.op_rmsnorm.op, (X, W, 1e-5), test_utils=_OPCHECK_UTILS)
            for k in _OPCHECK_UTILS:
                self.assertEqual(res[k], "SUCCESS", f"rmsnorm {dev} {k} failed: {res}")

            # 1b. Reference-autograd RMSNorm+SwiGLU
            U = torch.randn(6, 32, device=dev, requires_grad=True)
            res2 = opcheck(self.op_swiglu.op, (X, W, U, 1e-5), test_utils=_OPCHECK_UTILS)
            for k in _OPCHECK_UTILS:
                self.assertEqual(res2[k], "SUCCESS", f"swiglu {dev} {k} failed: {res2}")

            # 1c. BF16 mixed-precision Linear+GELU
            Xb = torch.randn(16, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
            Wb = torch.randn(24, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
            Bb = torch.randn(24, device=dev, dtype=torch.bfloat16, requires_grad=True)
            res3 = opcheck(self.op_bf16_linear.op, (Xb, Wb, Bb), test_utils=_OPCHECK_UTILS)
            for k in _OPCHECK_UTILS:
                self.assertEqual(res3[k], "SUCCESS", f"bf16_linear {dev} {k} failed: {res3}")

            # 1d. Multi-output DPO loss
            pw, pl, rw, rl = [torch.randn(16, device=dev, requires_grad=(i < 2)) for i in range(4)]
            res4 = opcheck(self.op_dpo.op, (pw, pl, rw, rl, 0.1), test_utils=_OPCHECK_UTILS)
            for k in _OPCHECK_UTILS:
                self.assertEqual(res4[k], "SUCCESS", f"dpo {dev} {k} failed: {res4}")

    def test_02_gradcheck_and_fp64_analytical_parity(self) -> None:
        torch.manual_seed(20)
        for dev in (torch.device("cpu"), self.cuda_dev):
            X = (torch.randn(4, 8, device=dev, dtype=torch.float32) * 0.5).detach().requires_grad_(True)
            W = (torch.randn(8, device=dev, dtype=torch.float32) * 0.5).detach().requires_grad_(True)
            U = (torch.randn(4, 8, device=dev, dtype=torch.float32) * 0.5).detach().requires_grad_(True)

            # Finite-difference gradcheck for compiled-backward RMSNorm
            ok_rms = torch.autograd.gradcheck(
                lambda x, w: self.op_rmsnorm(x, w, 1e-4),
                (X, W),
                eps=1e-3,
                atol=2e-2,
                rtol=2e-2,
                fast_mode=False,
            )
            self.assertTrue(ok_rms)

            # Finite-difference gradcheck for PyTorch-ref-backward RMSNorm+SwiGLU
            ok_swi = torch.autograd.gradcheck(
                lambda x, w, u: self.op_swiglu(x, w, u, 1e-4),
                (X, W, U),
                eps=1e-3,
                atol=2e-2,
                rtol=2e-2,
                fast_mode=False,
            )
            self.assertTrue(ok_swi)

            # Exact analytical FP64 PyTorch gradient comparison for compiled-backward RMSNorm
            g_out = torch.randn(4, 8, device=dev, dtype=torch.float32)
            X_b = X.detach().clone().requires_grad_(True)
            W_b = W.detach().clone().requires_grad_(True)
            self.op_rmsnorm(X_b, W_b, 1e-5).backward(g_out)

            X_64 = X.detach().double().requires_grad_(True)
            W_64 = W.detach().double().requires_grad_(True)
            y_64 = X_64 * torch.rsqrt(X_64.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * W_64
            y_64.backward(g_out.double())

            self.assertLess((X_b.grad - X_64.grad.float()).abs().max().item(), 1e-5)
            self.assertLess((W_b.grad - W_64.grad.float()).abs().max().item(), 1e-5)

    def test_03_five_step_training_equivalence(self) -> None:
        for dev in (torch.device("cpu"), self.cuda_dev):
            torch.manual_seed(30)
            R, D = 16, 64
            X_fixed = torch.randn(R, D, device=dev)
            U_fixed = torch.randn(R, D, device=dev)
            target = torch.randn(R, D, device=dev)

            # Model A: Bean compiled RMSNorm (compiled bwd) + Bean RMSNorm+SwiGLU
            w1_b = torch.nn.Parameter(torch.randn(D, device=dev) * 0.5)
            w2_b = torch.nn.Parameter(torch.randn(D, device=dev) * 0.5)
            proj_b = torch.nn.Parameter(torch.randn(D, D, device=dev) * 0.1)

            # Model B: Pure PyTorch
            w1_p = torch.nn.Parameter(w1_b.detach().clone())
            w2_p = torch.nn.Parameter(w2_b.detach().clone())
            proj_p = torch.nn.Parameter(proj_b.detach().clone())

            opt_b = torch.optim.AdamW([w1_b, w2_b, proj_b], lr=1e-2, weight_decay=0.01)
            opt_p = torch.optim.AdamW([w1_p, w2_p, proj_p], lr=1e-2, weight_decay=0.01)

            for step in range(5):
                opt_b.zero_grad()
                h_b = self.op_rmsnorm(X_fixed, w1_b, 1e-5)
                y_b = self.op_swiglu((h_b @ proj_b).contiguous(), w2_b, U_fixed, 1e-5)
                loss_b = (y_b - target).pow(2).mean()
                loss_b.backward()
                opt_b.step()

                opt_p.zero_grad()
                h_p = X_fixed * torch.rsqrt(X_fixed.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w1_p
                hp2 = h_p @ proj_p
                z_p = hp2 * torch.rsqrt(hp2.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w2_p
                y_p = torch.nn.functional.silu(z_p) * U_fixed
                loss_p = (y_p - target).pow(2).mean()
                loss_p.backward()
                opt_p.step()

                self.assertAlmostEqual(loss_b.item(), loss_p.item(), places=4, msg=f"step {step} dev={dev}")

            self.assertLess((w1_b - w1_p).abs().max().item(), 2e-4)
            self.assertLess((w2_b - w2_p).abs().max().item(), 2e-4)
            self.assertLess((proj_b - proj_p).abs().max().item(), 2e-4)

    def test_04_torch_compile_fullgraph_dynamic_and_custom_stream(self) -> None:
        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_fn(x: torch.Tensor, w: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
            h = self.op_rmsnorm(x, w, 1e-5)
            return self.op_swiglu(h, w, u, 1e-5)

        for dev in (torch.device("cpu"), self.cuda_dev):
            for (r, d) in ((4, 32), (9, 48), (13, 64)):
                torch.manual_seed(r * 100 + d)
                X = torch.randn(r, d, device=dev, requires_grad=True)
                W = torch.randn(d, device=dev, requires_grad=True)
                U = torch.randn(r, d, device=dev, requires_grad=True)
                out = compiled_fn(X, W, U)
                out.sum().backward()

                X_r = X.detach().clone().requires_grad_(True)
                W_r = W.detach().clone().requires_grad_(True)
                U_r = U.detach().clone().requires_grad_(True)
                h_r = X_r * torch.rsqrt(X_r.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * W_r
                z_r = h_r * torch.rsqrt(h_r.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * W_r
                out_r = torch.nn.functional.silu(z_r) * U_r
                out_r.sum().backward()

                self.assertLess((out - out_r).abs().max().item(), 1e-5)
                self.assertLess((X.grad - X_r.grad).abs().max().item(), 2e-5)

        # Custom non-default torch.cuda.Stream() ordering correctness test on RTX 3090
        custom_stream = torch.cuda.Stream(device=self.cuda_dev)
        done_event = torch.cuda.Event()
        torch.manual_seed(99)
        for it in range(5):
            # Allocate & populate strictly on custom_stream, run Bean op on custom_stream,
            # and consume on custom_stream without touching default stream!
            with torch.cuda.stream(custom_stream):
                A = torch.randn(64, 128, device=self.cuda_dev)
                B = torch.randn(128, 128, device=self.cuda_dev)
                # Producer work on custom_stream before Bean op
                X_s = (A @ B).contiguous()
                W_s = torch.randn(128, device=self.cuda_dev)
                U_s = (A @ B.T).contiguous()
                Y_s = self.op_swiglu(X_s, W_s, U_s, 1e-5)
                # Consumer work on custom_stream after Bean op
                checksum = Y_s.sum()
                done_event.record(custom_stream)
            done_event.synchronize()
            ref_y = self.op_swiglu.pytorch_ref(X_s, W_s, U_s, 1e-5)
            torch.testing.assert_close(Y_s, ref_y, rtol=1e-5, atol=1e-4)
            torch.testing.assert_close(checksum, ref_y.sum(), rtol=1e-4, atol=1e-2)

    def test_05_mixed_precision_abi_rejection_and_cache(self) -> None:
        # Register mixed-precision op: X: bf16, W: f32, Y: bf16
        mixed_op = register_bean_op(
            self.rmsnorm_fwd_prog,
            op_name="ut_mixed_prec_abi",
            dtype_map={"X": "bf16", "W": "f32", "Y": "bf16"},
        )
        # Verify on-disk cache hit: re-registering yields the exact same cached .so path
        cached_cpu_so = mixed_op.compiled_libs.get("cpu")
        self.assertIsNotNone(cached_cpu_so)
        self.assertTrue(cached_cpu_so.is_file())
        mixed_op_2 = register_bean_op(
            self.rmsnorm_fwd_prog,
            op_name="ut_mixed_prec_abi",
            dtype_map={"X": "bf16", "W": "f32", "Y": "bf16"},
        )
        self.assertEqual(mixed_op_2.compiled_libs.get("cpu"), cached_cpu_so)

        # Valid mixed-precision call works cleanly on both CPU and RTX 3090
        for dev in (torch.device("cpu"), self.cuda_dev):
            X_ok = torch.randn(8, 32, device=dev, dtype=torch.bfloat16)
            W_ok = torch.randn(32, device=dev, dtype=torch.float32)
            Y_ok = mixed_op_2(X_ok, W_ok, 1e-5)
            self.assertEqual(Y_ok.dtype, torch.bfloat16)
            self.assertEqual(Y_ok.shape, (8, 32))

        # 1. Wrong dtype (float32 passed to bf16 param X) -> rejected cleanly
        with self.assertRaisesRegex(ValueError, "ABI dtype mismatch"):
            mixed_op_2(torch.randn(8, 32, dtype=torch.float32), torch.randn(32, dtype=torch.float32), 1e-5)

        # 2. Wrong dtype (float16 passed to f32 param W) -> rejected cleanly
        with self.assertRaisesRegex(ValueError, "ABI dtype mismatch"):
            mixed_op_2(torch.randn(8, 32, dtype=torch.bfloat16), torch.randn(32, dtype=torch.float16), 1e-5)

        # 3. Wrong dtype (float64 passed to f32 param) -> rejected cleanly
        with self.assertRaisesRegex(ValueError, "ABI dtype mismatch"):
            self.op_rmsnorm(torch.randn(8, 32, dtype=torch.float64), torch.randn(32, dtype=torch.float64), 1e-5)

        # 4. Wrong rank (3D passed to 2D param X) -> rejected cleanly
        with self.assertRaisesRegex(ValueError, "ABI rank mismatch"):
            mixed_op_2(torch.randn(2, 4, 32, dtype=torch.bfloat16), torch.randn(32, dtype=torch.float32), 1e-5)

        # 5. Non-contiguous tensor -> rejected cleanly
        X_noncontig = torch.randn(32, 8, dtype=torch.bfloat16).transpose(0, 1)
        self.assertFalse(X_noncontig.is_contiguous())
        with self.assertRaisesRegex(ValueError, "contiguous"):
            mixed_op_2(X_noncontig, torch.randn(32, dtype=torch.float32), 1e-5)

        # 6. Wrong device (mixed CPU + CUDA) -> rejected cleanly
        with self.assertRaisesRegex(ValueError, "ABI device mismatch"):
            mixed_op_2(
                torch.randn(8, 32, device=self.cuda_dev, dtype=torch.bfloat16),
                torch.randn(32, device="cpu", dtype=torch.float32),
                1e-5,
            )

        # 7. Symbolic dim mismatch (D=32 vs D=16) -> rejected cleanly
        with self.assertRaisesRegex(ValueError, "ABI dim"):
            mixed_op_2(torch.randn(8, 32, dtype=torch.bfloat16), torch.randn(16, dtype=torch.float32), 1e-5)

        # 8. Target disabled with allow_fallback=False fails closed; allow_fallback=True falls back
        cpu_only_strict = register_bean_op(
            self.rmsnorm_fwd_prog, op_name="ut_cpu_only_strict", targets=("cpu",), allow_fallback=False
        )
        with self.assertRaises(RuntimeError):
            cpu_only_strict(
                torch.randn(4, 16, device=self.cuda_dev),
                torch.randn(16, device=self.cuda_dev),
                1e-5,
            )
        cpu_only_fb = register_bean_op(
            self.rmsnorm_fwd_prog, op_name="ut_cpu_only_fb", targets=("cpu",), allow_fallback=True
        )
        y_fb = cpu_only_fb(
            torch.randn(4, 16, device=self.cuda_dev),
            torch.randn(16, device=self.cuda_dev),
            1e-5,
        )
        self.assertEqual(y_fb.device, self.cuda_dev)


class TestTritonBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dev = _get_rtx_device()

    def test_01_fail_closed_strict_v1_and_conditional_schema(self) -> None:
        # Strict verification MUST explicitly fail closed!
        sr = verify_triton_strict()
        self.assertIsInstance(sr, StrictVerifyResult)
        self.assertFalse(sr.ok)
        self.assertIn("strict_v1", sr.error)
        self.assertIn("experimental", sr.error.lower())
        self.assertIn("fails closed", sr.error.lower())

        # Conditional Triton schedule schema per AST class
        sch_elem = derive_triton_schedule_schema(typecheck_program(parse_bean_source(_ADAMW_SRC)))
        self.assertEqual({k.field for k in sch_elem.knobs}, {"block_size", "num_warps"})

        sch_row = derive_triton_schedule_schema(
            typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "rmsnorm_swiglu.bean")))
        )
        self.assertEqual({k.field for k in sch_row.knobs}, {"block_size", "num_warps"})

        sch_gemm = derive_triton_schedule_schema(
            typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "bf16_linear_gelu.bean")))
        )
        self.assertEqual({k.field for k in sch_gemm.knobs}, {"block_m", "block_n", "block_k", "num_warps", "num_stages"})

        sch_attn = derive_triton_schedule_schema(
            typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "flash_attn_fwd.bean")))
        )
        self.assertEqual({k.field for k in sch_attn.knobs}, {"block_m", "block_n", "num_warps", "num_stages"})

    def test_02_class1_elementwise_and_fused_optimisers_losses(self) -> None:
        torch.manual_seed(101)
        dev = self.dev

        # AdamW (3 outputs)
        tp = typecheck_program(parse_bean_source(_ADAMW_SRC))
        fn = compile_triton_callable(tp, TritonSchedule(block_size=256, num_warps=4))
        W, G, M = [torch.randn(2051, device=dev) for _ in range(3)]
        V = torch.rand(2051, device=dev) + 0.05
        out = fn(W, G, M, V, 1e-3, 0.9, 0.999, 1e-8, 0.01)
        ref = _run_pytorch_ref(tp, W, G, M, V, 1e-3, 0.9, 0.999, 1e-8, 0.01)
        for a, b in zip(out, ref):
            self.assertLess((a - b).abs().max().item(), 1e-5)

        # Lion (2 outputs)
        tp = typecheck_program(parse_bean_source(_LION_SRC))
        fn = compile_triton_callable(tp)
        out = fn(W, G, M, 1e-4, 0.9, 0.99, 0.01)
        ref = _run_pytorch_ref(tp, W, G, M, 1e-4, 0.9, 0.99, 0.01)
        for a, b in zip(out, ref):
            self.assertLess((a - b).abs().max().item(), 1e-5)

        # AdEMAMix (4 outputs)
        tp = typecheck_program(parse_bean_source(_ADEMAMIX_SRC))
        fn = compile_triton_callable(tp)
        M2 = torch.randn(2051, device=dev)
        out = fn(W, G, M, M2, V, 1e-3, 0.9, 0.999, 0.9999, 5.0, 1e-8, 0.01)
        ref = _run_pytorch_ref(tp, W, G, M, M2, V, 1e-3, 0.9, 0.999, 0.9999, 5.0, 1e-8, 0.01)
        for a, b in zip(out, ref):
            self.assertLess((a - b).abs().max().item(), 1e-5)

        # GRPO (2D elementwise + broadcast)
        tp = typecheck_program(parse_bean_source(_GRPO_SRC))
        fn = compile_triton_callable(tp)
        lp = torch.randn(8, 37, device=dev) * 0.5
        olp = lp + torch.randn(8, 37, device=dev) * 0.1
        rlp = lp + torch.randn(8, 37, device=dev) * 0.1
        adv = torch.randn(8, device=dev)
        out = fn(lp, olp, rlp, adv, 0.2, 0.04)
        ref = _run_pytorch_ref(tp, lp, olp, rlp, adv, 0.2, 0.04)
        self.assertLess((out - ref).abs().max().item(), 1e-5)

        # DPO (multi-output)
        tp = typecheck_program(parse_bean_source(_DPO_SRC))
        fn = compile_triton_callable(tp)
        pw, pl, rw, rl = [torch.randn(515, device=dev) for _ in range(4)]
        out = fn(pw, pl, rw, rl, 0.1)
        ref = _run_pytorch_ref(tp, pw, pl, rw, rl, 0.1)
        for a, b in zip(out, ref):
            self.assertLess((a - b).abs().max().item(), 1e-5)

        # FocalLoss
        tp = typecheck_program(parse_bean_source(_FOCAL_SRC))
        fn = compile_triton_callable(tp)
        logits = torch.randn(515, device=dev)
        targets = torch.randint(0, 2, (515,), device=dev).float()
        out = fn(logits, targets, 0.25, 2.0)
        ref = _run_pytorch_ref(tp, logits, targets, 0.25, 2.0)
        self.assertLess((out - ref).abs().max().item(), 1e-5)

    def test_03_class2_row_reductions_and_online_softmax(self) -> None:
        torch.manual_seed(102)
        dev = self.dev

        # Row Sum + Max (multi-output)
        tp_sm = typecheck_program(parse_bean_source(_ROW_SUM_MAX_SRC))
        fn_sm = compile_triton_callable(tp_sm, TritonSchedule(block_size=256))
        X = torch.randn(23, 611, device=dev)
        s_out, m_out = fn_sm(X)
        s_ref, m_ref = _run_pytorch_ref(tp_sm, X)
        self.assertLess((s_out - s_ref).abs().max().item(), 1e-4)
        self.assertLess((m_out - m_ref).abs().max().item(), 1e-6)

        # OnlineSoftmax (OnlineLSE)
        tp_os = typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "online_softmax.bean")))
        fn_os = compile_triton_callable(tp_os, TritonSchedule(block_size=256))
        P_out = fn_os(X, 1.25)
        P_ref = _run_pytorch_ref(tp_os, X, 1.25)
        self.assertLess((P_out - P_ref).abs().max().item(), 1e-6)

    def test_04_class3_normalisations(self) -> None:
        torch.manual_seed(103)
        dev = self.dev
        X = torch.randn(19, 769, device=dev)
        W = torch.randn(769, device=dev)
        U = torch.randn(19, 769, device=dev)
        B = torch.randn(769, device=dev)

        # RMSNorm + SwiGLU
        tp_rms = typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "rmsnorm_swiglu.bean")))
        fn_rms = compile_triton_callable(tp_rms)
        Y_rms = fn_rms(X, W, U, 1e-5)
        Y_rms_ref = _run_pytorch_ref(tp_rms, X, W, U, 1e-5)
        self.assertLess((Y_rms - Y_rms_ref).abs().max().item(), 1e-5)

        # LayerNorm + GELU
        tp_ln = typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "layernorm_gelu.bean")))
        fn_ln = compile_triton_callable(tp_ln)
        Y_ln = fn_ln(X, W, B, 1e-5)
        Y_ln_ref = _run_pytorch_ref(tp_ln, X, W, B, 1e-5)
        self.assertLess((Y_ln - Y_ln_ref).abs().max().item(), 1e-5)

    def test_05_class4_gemm_and_linear_epilogue(self) -> None:
        torch.manual_seed(104)
        dev = self.dev

        # BF16 Linear + Exact ERF-GELU (via tl.dot)
        tp_bf16 = typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "bf16_linear_gelu.bean")))
        src_bf16 = emit_triton(tp_bf16)
        self.assertIn("tl.dot", src_bf16)
        fn_bf16 = compile_triton_callable(tp_bf16, TritonSchedule(block_m=64, block_n=64, block_k=32))
        X = torch.randn(73, 131, device=dev, dtype=torch.bfloat16)
        W = torch.randn(99, 131, device=dev, dtype=torch.bfloat16)
        Bias = torch.randn(99, device=dev, dtype=torch.bfloat16)
        Y = fn_bf16(X, W, Bias)
        Y_ref = _run_pytorch_ref(tp_bf16, X, W, Bias)
        self.assertEqual(Y.dtype, torch.bfloat16)
        self.assertLess((Y.float() - Y_ref.float()).abs().max().item(), 2e-2)

        # Dual-contract Fused SwiGLU Linear (FP32 IEEE tl.dot)
        tp_swi = typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "fused_swiglu_linear.bean")))
        fn_swi = compile_triton_callable(tp_swi, TritonSchedule(block_m=32, block_n=32, block_k=32))
        Xf = torch.randn(41, 67, device=dev)
        Wg = torch.randn(53, 67, device=dev)
        Wu = torch.randn(53, 67, device=dev)
        Bg = torch.randn(53, device=dev)
        Bu = torch.randn(53, device=dev)
        Ys = fn_swi(Xf, Wg, Wu, Bg, Bu)
        Ys_ref = _run_pytorch_ref(tp_swi, Xf, Wg, Wu, Bg, Bu)
        self.assertLess((Ys - Ys_ref).abs().max().item(), 5e-4)

    def test_06_class5_flash_attention(self) -> None:
        torch.manual_seed(105)
        dev = self.dev

        # 2D FlashAttention Forward (OnlineSoftmax(D) via tl.dot)
        tp_fa = typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "flash_attn_fwd.bean")))
        src_fa = emit_triton(tp_fa)
        self.assertIn("tl.dot", src_fa)
        fn_fa = compile_triton_callable(tp_fa, TritonSchedule(block_m=32, block_n=32))
        Q = torch.randn(75, 64, device=dev)
        K = torch.randn(91, 64, device=dev)
        V = torch.randn(91, 64, device=dev)
        O = fn_fa(Q, K, V, 64 ** -0.5)
        O_ref = _run_pytorch_ref(tp_fa, Q, K, V, 64 ** -0.5)
        self.assertLess((O - O_ref).abs().max().item(), 1e-5)

        # 4D Batched GQA Causal FlashAttention (multi-output O + LSE)
        tp_gqa = typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "gqa_flash_attn.bean")))
        fn_gqa = compile_triton_callable(tp_gqa, TritonSchedule(block_m=32, block_n=32))
        Qb = torch.randn(2, 4, 41, 32, device=dev)
        Kb = torch.randn(2, 2, 41, 32, device=dev)
        Vb = torch.randn(2, 2, 41, 32, device=dev)
        hs = torch.full((4,), 32 ** -0.5, device=dev)
        O_gqa, LSE_gqa = fn_gqa(Qb, Kb, Vb, hs, 1, 2)
        O_gqa_ref, LSE_gqa_ref = _run_pytorch_ref(tp_gqa, Qb, Kb, Vb, hs, 1, 2)
        self.assertLess((O_gqa - O_gqa_ref).abs().max().item(), 1e-5)
        self.assertLess((LSE_gqa - LSE_gqa_ref).abs().max().item(), 1e-5)

    def test_07_class6_multi_output_fused_kernels(self) -> None:
        torch.manual_seed(106)
        dev = self.dev

        # RMSNorm backward: mixed-shape multi-output (dX[R, D], atomic dW[D])
        tp_rb = typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "rmsnorm_bwd.bean")))
        fn_rb = compile_triton_callable(tp_rb)
        X = torch.randn(21, 513, device=dev)
        W = torch.randn(513, device=dev)
        dY = torch.randn(21, 513, device=dev)
        dX, dW = fn_rb(X, W, dY, 1e-5)
        dX_ref, dW_ref = _run_pytorch_ref(tp_rb, X, W, dY, 1e-5)
        self.assertLess((dX - dX_ref).abs().max().item(), 1e-5)
        self.assertLess((dW - dW_ref).abs().max().item(), 2e-5)

        # FLCE Forward: streaming contract-fold multi-output (loss[BT], lse[BT])
        tp_flce = typecheck_program(parse_bean_file(str(_REPO_ROOT / "examples" / "flce_fwd.bean")))
        fn_flce = compile_triton_callable(tp_flce, TritonSchedule(block_m=32, block_n=32, block_k=32))
        H = torch.randn(29, 64, device=dev)
        Wv = torch.randn(135, 64, device=dev)
        tgt = torch.randint(0, 135, (29,), device=dev, dtype=torch.int32)
        loss, lse = fn_flce(H, Wv, tgt)
        loss_ref, lse_ref = _run_pytorch_ref(tp_flce, H, Wv, tgt)
        self.assertLess((loss - loss_ref).abs().max().item(), 5e-5)
        self.assertLess((lse - lse_ref).abs().max().item(), 5e-5)


class TestIntegrationDemo(unittest.TestCase):
    def test_hf_axolotl_vllm_demo_runs_cleanly(self) -> None:
        demo_path = _REPO_ROOT / "examples" / "integrations" / "hf_axolotl_vllm_demo.py"
        self.assertTrue(demo_path.is_file())
        proc = subprocess.run(
            [sys.executable, str(demo_path)],
            cwd=str(_REPO_ROOT),
            env=dict(os.environ),
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Demo failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("ALL INTEGRATION DEMOS PASSED!", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
