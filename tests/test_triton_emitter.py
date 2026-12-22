#!/usr/bin/env python3
"""Comprehensive test suite for Bean's Triton GPU emission backend (`bean_emit_triton.py`).

Covers all 6 kernel classes physically executed on GPU and differentially verified
against PyTorch reference outputs, plus conditional Triton schedule schemas and
fail-closed `strict_v1` rejection.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch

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
from bean_typecheck import typecheck_program
from bean_verify_strict import StrictVerifyResult


def _get_rtx_device() -> torch.device:
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA GPU is not available on this host; skipping live Triton GPU execution")
    for idx in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(idx) >= (7, 0):
            return torch.device("cuda", idx)
    raise unittest.SkipTest("No sm_70+ CUDA GPU found; skipping live Triton GPU execution")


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



if __name__ == "__main__":
    unittest.main(verbosity=2)
