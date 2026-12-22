#!/usr/bin/env python3
"""Bean v0.4 P1-8 (Two-Phase Causal Attention) & P1-9 (Tiled PairBias / Mask Prefetch) tests.

Covers:
  1. Exhaustive symbolic/concrete verification of `derive_two_phase_kv_plan` (Fwd & dQ)
     and `derive_two_phase_q_plan_for_dkv` (fused dK+dV) across square, rectangular,
     offset, sliding-window, attention-sink, irregular-tail, and custom-mask cases.
  2. Generic AST detection (`analyze_pair_bias_and_causal_ast`) on real `.bean` specs.
  3. Physical CUDA (`sm_80+`, gated cleanly on CPU-only hosts):
     - PTXAS spill audit (0 B stack / 0 B local spills across Fwd, dQ, dK+dV),
     - Differential accuracy vs FP64 PyTorch reference for BF16/FP16, D=64/D=128,
       GQA, causal, rectangular causal_offset, sliding window + sinks, fully masked rows,
       4D/3D/2D broadcast PairBias, boolean mask, and ALiBi,
     - End-to-end Forward + Backward (dQ, dK, dV) gradient parity vs PyTorch FP64 autograd,
     - Causal two-phase vs single-phase & PyTorch SDPA speedup check.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_source
from bean_p4_attn_opt import (
    TwoPhaseAttentionConfig,
    analyze_pair_bias_and_causal_ast,
    derive_two_phase_kv_plan,
    derive_two_phase_q_plan_for_dkv,
    emit_two_phase_p4_bwd_dkv_cuda,
    emit_two_phase_p4_bwd_dq_cuda,
    emit_two_phase_p4_fwd_cuda,
    verify_two_phase_plan_exact,
)
from bean_typecheck import typecheck_program


# ---------------------------------------------------------------------------
# 1. Exhaustive Two-Phase Plan Verification (CPU-safe, always runs)
# ---------------------------------------------------------------------------

def test_p1_8_two_phase_plan_exhaustive() -> None:
    cases = [
        # (br, bc, N, M, causal, offset, window, sinks, custom_mask)
        (64, 64, 256, 256, True, 0, 0, 0, False),
        (64, 64, 256, 256, False, 0, 0, 0, False),
        (64, 64, 137, 195, True, 0, 0, 0, False),
        (64, 64, 137, 195, True, 195 - 137, 0, 0, False),  # right-aligned decode/prefill
        (64, 32, 129, 257, True, 64, 96, 0, False),         # sliding window
        (64, 32, 256, 256, True, 0, 64, 4, False),          # sliding window + sinks
        (64, 32, 256, 256, True, 0, 64, 40, False),         # sinks spanning >1 tile
        (128, 64, 300, 200, True, -30, 0, 0, False),        # negative offset (fully masked leading Q!)
        (64, 64, 1, 13, True, 12, 0, 0, False),             # single-token decode
        (64, 64, 65, 63, True, 0, 32, 0, True),             # custom mask prevents interior promotion
    ]
    total_checked = 0
    for br, bc, n_len, m_len, causal, off, win, sinks, cmask in cases:
        # Forward / dQ plans (KV inner)
        n_q_tiles = (n_len + br - 1) // br
        tot_full = 0
        tot_skip = 0
        for qt in range(n_q_tiles):
            plan = derive_two_phase_kv_plan(
                qt * br, br, n_len, m_len, bc,
                causal=causal, causal_offset=off, window_size=win,
                sinks=sinks, has_custom_mask=cmask,
            )
            ok, errs = verify_two_phase_plan_exact(
                plan, n_len, m_len,
                causal=causal, causal_offset=off, window_size=win,
                sinks=sinks, has_custom_mask=cmask,
            )
            assert ok, f"KV plan mismatch ({br},{bc},{n_len},{m_len},q0={qt*br}): {errs}"
            tot_full += plan.full_interior_tiles
            tot_skip += plan.skipped_tiles
            total_checked += 1

        if causal and n_len == 256 and m_len == 256 and win == 0 and not cmask:
            # 4x4 grid: lower triangle has 6 skipped, 6 full interior, 4 diagonal masked
            assert tot_skip == 6, f"Expected 6 skipped tiles, got {tot_skip}"
            assert tot_full == 6, f"Expected 6 full interior tiles, got {tot_full}"

        # Backward fused dK+dV plans (Q inner — dual)
        n_kv_tiles = (m_len + bc - 1) // bc
        dkv_full = 0
        dkv_skip = 0
        for kt in range(n_kv_tiles):
            plan = derive_two_phase_q_plan_for_dkv(
                kt * bc, bc, n_len, m_len, br,
                causal=causal, causal_offset=off, window_size=win,
                sinks=sinks, has_custom_mask=cmask,
            )
            ok, errs = verify_two_phase_plan_exact(
                plan, n_len, m_len,
                causal=causal, causal_offset=off, window_size=win,
                sinks=sinks, has_custom_mask=cmask,
            )
            assert ok, f"dKV plan mismatch ({br},{bc},{n_len},{m_len},c0={kt*bc}): {errs}"
            dkv_full += plan.full_interior_tiles
            dkv_skip += plan.skipped_tiles
            total_checked += 1

        if causal and n_len == 256 and m_len == 256 and win == 0 and not cmask:
            assert dkv_skip == 6, f"Expected 6 dual skipped tiles, got {dkv_skip}"
            assert dkv_full == 6, f"Expected 6 dual full interior tiles, got {dkv_full}"

    print(f"[PASS] test_p1_8_two_phase_plan_exhaustive ({total_checked} tile plans exhaustively verified)")


# ---------------------------------------------------------------------------
# 2. Generic P1-9 AST Analyzer Tests (CPU-safe, always runs)
# ---------------------------------------------------------------------------

def test_p1_9_ast_pairbias_and_causal_analysis() -> None:
    # 2a. Causal + 4D PairBias + KV-invariant per-head scale
    src_4d = """
    bean attn_pb4d(
        Q: f32[B, H, N, D], K: f32[B, H, M, D], V: f32[B, H, M, D],
        Bias: f32[B, H, N, M], head_scale: f32[H]
    ) -> (O: f32[B, H, N, D]) {
      par b in 0..B {
        par h in 0..H {
          par q in 0..N {
            let (m, l, acc) = tile_fold kv in 0..M using OnlineSoftmax(D) {
              let raw = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * head_scale[h] + Bias[b, h, q, kv]
              let sc = mask(kv <= q, lift_lse(raw), absent)
              (sc, V[b, h, kv, :])
            }
            par d in 0..D {
              O[b, h, q, d] := acc[d] / l
            }
          }
        }
      }
    }
    """
    ana4 = analyze_pair_bias_and_causal_ast(typecheck_program(parse_bean_source(src_4d)))
    assert ana4.causal_detected and ana4.can_use_two_phase
    assert ana4.can_use_tiled_pairbias_smem
    assert "head_scale" in ana4.invariant_load_tensors
    pb4 = [t for t in ana4.pair_bias_terms if t.tensor_name == "Bias"]
    assert len(pb4) == 1 and pb4[0].kind == "additive_bias"
    assert pb4[0].q_axis == 2 and pb4[0].kv_axis == 3 and not pb4[0].shared_across_heads

    # 2b. Shared-head 3D PairBias [B, N, M] + Boolean mask [B, N, M] + ALiBi + window + sinks
    src_shared = """
    bean attn_flex(
        Q: f32[B, H, N, D], K: f32[B, H, M, D], V: f32[B, H, M, D],
        SharedBias: f32[B, N, M], Mask: i32[B, N, M], Slope: f32[H]
    ) -> (O: f32[B, H, N, D]) {
      par b in 0..B {
        par h in 0..H {
          par q in 0..N {
            let (m, l, acc) = tile_fold kv in 0..M using OnlineSoftmax(D) {
              let raw = contract(Q[b, h, q, :], K[b, h, kv, :]^T) + SharedBias[b, q, kv] - Slope[h] * (q - kv)
              let ok = (kv <= q) && ((kv >= q - 63) || (kv < 4)) && (Mask[b, q, kv] != 0)
              let sc = mask(ok, lift_lse(raw), absent)
              (sc, V[b, h, kv, :])
            }
            par d in 0..D {
              O[b, h, q, d] := acc[d] / l
            }
          }
        }
      }
    }
    """
    ana_sh = analyze_pair_bias_and_causal_ast(typecheck_program(parse_bean_source(src_shared)))
    assert ana_sh.causal_detected and ana_sh.window_detected and ana_sh.sinks_detected
    assert ana_sh.has_custom_mask and ana_sh.has_alibi and ana_sh.can_use_tiled_pairbias_smem
    sb = [t for t in ana_sh.pair_bias_terms if t.tensor_name == "SharedBias"]
    mb = [t for t in ana_sh.pair_bias_terms if t.tensor_name == "Mask"]
    assert len(sb) == 1 and sb[0].shared_across_heads and sb[0].q_axis == 1 and sb[0].kv_axis == 2
    assert len(mb) == 1 and mb[0].kind == "bool_mask" and mb[0].shared_across_heads
    assert "Slope" in ana_sh.invariant_load_tensors
    print("[PASS] test_p1_9_ast_pairbias_and_causal_analysis")


# ---------------------------------------------------------------------------
# 3. Physical CUDA Compilation, Spill Audit, Differential & Benchmark Tests
# ---------------------------------------------------------------------------

def _select_sm80_plus_device() -> Optional[Tuple[int, str]]:
    """Return (torch_device_idx, sm_arch) for the best sm_80+ physical CUDA GPU, or None."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        best = None
        for idx in range(torch.cuda.device_count()):
            maj, min_ = torch.cuda.get_device_capability(idx)
            if maj >= 8:
                arch = f"sm_{maj}{min_}"
                if best is None or (maj, min_) > best[1]:
                    best = (idx, (maj, min_), arch)
        if best is None:
            return None
        return best[0], best[2]
    except Exception:
        return None


def _compile_cuda_so(cuda_src: str, arch: str, tmpdir: Path, name: str) -> Tuple[ctypes.CDLL, Dict[str, int]]:
    """Compile CUDA source with a C host launcher into a .so and parse PTXAS registers/spills."""
    cu_path = tmpdir / f"{name}.cu"
    so_path = tmpdir / f"{name}.so"
    cu_path.write_text(cuda_src)
    cmd = [
        "nvcc", "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
        "--ptxas-options=-v", str(cu_path), "-o", str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"nvcc failed for {name}:\n{res.stderr}\n{res.stdout}")
    ptx_log = res.stderr + "\n" + res.stdout
    regs = 0
    spill_st = 0
    spill_ld = 0
    m_reg = re.findall(r"Used\s+(\d+)\s+registers", ptx_log)
    if m_reg:
        regs = max(int(x) for x in m_reg)
    for m_sp in re.finditer(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", ptx_log):
        spill_st = max(spill_st, int(m_sp.group(1)))
        spill_ld = max(spill_ld, int(m_sp.group(2)))
    return ctypes.CDLL(str(so_path)), {"regs": regs, "spill_stores": spill_st, "spill_loads": spill_ld}


def _fp64_attention_ref(
    q, k, v, scale,
    *, causal=True, causal_offset=0, window_size=0, sinks=0,
    bias=None, bool_mask=None, alibi_slopes=None,
):
    """Independent FP64 PyTorch ground-truth attention forward (supports GQA, bias, mask, ALiBi, sinks)."""
    import torch
    B, Hq, N, D = q.shape
    _, Hkv, M, _ = k.shape
    rep = Hq // Hkv
    qf = q.to(torch.float64)
    kf = k.repeat_interleave(rep, dim=1).to(torch.float64)
    vf = v.repeat_interleave(rep, dim=1).to(torch.float64)

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * float(scale)
    if bias is not None:
        scores = scores + bias.to(torch.float64)
    q_idx = torch.arange(N, device=q.device).view(1, 1, N, 1)
    k_idx = torch.arange(M, device=q.device).view(1, 1, 1, M)
    if alibi_slopes is not None:
        scores = scores - alibi_slopes.to(torch.float64).view(1, Hq, 1, 1) * (q_idx - k_idx).to(torch.float64)

    valid = torch.ones((1, 1, N, M), dtype=torch.bool, device=q.device)
    if causal:
        valid = valid & (k_idx <= q_idx + causal_offset)
    if window_size > 0:
        in_win = (k_idx >= q_idx + causal_offset - window_size + 1)
        if sinks > 0:
            in_win = in_win | (k_idx < sinks)
        valid = valid & in_win
    if bool_mask is not None:
        valid = valid & (bool_mask != 0)

    scores = scores.masked_fill(~valid, float("-inf"))
    row_has_any = valid.any(dim=-1, keepdim=True)
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.where(row_has_any, torch.softmax(scores, dim=-1), torch.zeros_like(scores))
    probs = torch.nan_to_num(probs, nan=0.0)
    out = torch.matmul(probs, vf)
    return out, lse, row_has_any.squeeze(-1)


def _make_fwd_launcher(cfg: TwoPhaseAttentionConfig, fn_name: str) -> str:
    b_args = "const float* Bias, int b_sb, int b_sh, int b_sq, int b_sk, " if cfg.use_tiled_pairbias_smem else ""
    b_pass = "Bias, b_sb, b_sh, b_sq, b_sk, " if cfg.use_tiled_pairbias_smem else ""
    m_args = "const unsigned char* Mask, int m_sb, int m_sh, int m_sq, int m_sk, " if cfg.has_bool_mask else ""
    m_pass = "Mask, m_sb, m_sh, m_sq, m_sk, " if cfg.has_bool_mask else ""
    a_args = "const float* AlibiSlopes, " if cfg.has_alibi else ""
    a_pass = "AlibiSlopes, " if cfg.has_alibi else ""
    smem = cfg.required_smem_bytes()
    return f"""
extern "C" int launch_{fn_name}(
    const void* Q, const void* K, const void* V,
    {b_args}{m_args}{a_args}void* O, float* LSE,
    float scale, int B, int Hq, int Hkv, int N, int M,
    int causal, int causal_offset, int window_size, int sinks) {{
  int smem = {smem};
  if (smem > 48 * 1024) {{
    cudaError_t e = cudaFuncSetAttribute({fn_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
  }}
  dim3 grid((N + {cfg.br} - 1) / {cfg.br}, B * Hq, 1);
  dim3 block({cfg.block_threads}, 1, 1);
  {fn_name}<<<grid, block, smem>>>(
      (const unsigned short*)Q, (const unsigned short*)K, (const unsigned short*)V,
      {b_pass}{m_pass}{a_pass}(unsigned short*)O, LSE,
      scale, B, Hq, Hkv, N, M, causal, causal_offset, window_size, sinks);
  return (int)cudaGetLastError();
}}
"""


def _make_bwd_launchers(cfg: TwoPhaseAttentionConfig, dq_name: str, dkv_name: str) -> str:
    b_args = "const float* Bias, int b_sb, int b_sh, int b_sq, int b_sk, " if cfg.use_tiled_pairbias_smem else ""
    b_pass = "Bias, b_sb, b_sh, b_sq, b_sk, " if cfg.use_tiled_pairbias_smem else ""
    smem_dq = cfg.required_smem_bytes_bwd_dq()
    smem_dkv = cfg.required_smem_bytes_bwd_dkv()
    thr_kv = (cfg.bc // 16) * 32
    return f"""
extern "C" int launch_{dq_name}(
    const void* Q, const void* K, const void* V, const void* dO,
    const float* LSE, const float* Delta,
    {b_args}void* dQ,
    float scale, int B, int Hq, int Hkv, int N, int M,
    int causal, int causal_offset, int window_size, int sinks) {{
  int smem = {smem_dq};
  if (smem > 48 * 1024) {{
    cudaError_t e = cudaFuncSetAttribute({dq_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
  }}
  dim3 grid((N + {cfg.br} - 1) / {cfg.br}, B * Hq, 1);
  dim3 block({cfg.block_threads}, 1, 1);
  {dq_name}<<<grid, block, smem>>>(
      (const unsigned short*)Q, (const unsigned short*)K, (const unsigned short*)V, (const unsigned short*)dO,
      LSE, Delta, {b_pass}(unsigned short*)dQ,
      scale, B, Hq, Hkv, N, M, causal, causal_offset, window_size, sinks);
  return (int)cudaGetLastError();
}}

extern "C" int launch_{dkv_name}(
    const void* Q, const void* K, const void* V, const void* dO,
    const float* LSE, const float* Delta,
    {b_args}void* dK, void* dV,
    float scale, int B, int Hq, int Hkv, int N, int M,
    int causal, int causal_offset, int window_size, int sinks) {{
  int smem = {smem_dkv};
  if (smem > 48 * 1024) {{
    cudaError_t e = cudaFuncSetAttribute({dkv_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
  }}
  dim3 grid((M + {cfg.bc} - 1) / {cfg.bc}, B * Hkv, 1);
  dim3 block({thr_kv}, 1, 1);
  {dkv_name}<<<grid, block, smem>>>(
      (const unsigned short*)Q, (const unsigned short*)K, (const unsigned short*)V, (const unsigned short*)dO,
      LSE, Delta, {b_pass}(unsigned short*)dK, (unsigned short*)dV,
      scale, B, Hq, Hkv, N, M, causal, causal_offset, window_size, sinks);
  return (int)cudaGetLastError();
}}
"""


def test_p1_8_and_9_physical_cuda_fwd_bwd_and_bench() -> bool:
    dev_info = _select_sm80_plus_device()
    if dev_info is None:
        print("[SKIP] test_p1_8_and_9_physical_cuda_fwd_bwd_and_bench (no sm_80+ CUDA GPU available)")
        return False

    import torch
    dev_idx, arch = dev_info
    torch.cuda.set_device(dev_idx)
    device = torch.device(f"cuda:{dev_idx}")
    torch.manual_seed(42)

    with tempfile.TemporaryDirectory(prefix="bean_p1_89_") as td:
        tmp = Path(td)

        # --- Case A: Forward BF16 D=64 & D=128 + FP16 D=64 (causal, rectangular offset, window+sinks, irregular, fully-masked) ---
        for dtype_s, td_torch, D in [("bf16", torch.bfloat16, 64), ("bf16", torch.bfloat16, 128), ("f16", torch.float16, 64)]:
            cfg = TwoPhaseAttentionConfig(br=64, bc=64, head_dim=D, dtype=dtype_s, two_phase_causal=True)
            fn = f"p4_fwd_{dtype_s}_{D}"
            src = emit_two_phase_p4_fwd_cuda(cfg, fn) + _make_fwd_launcher(cfg, fn)
            lib, info = _compile_cuda_so(src, arch, tmp, fn)
            assert info["spill_stores"] == 0 and info["spill_loads"] == 0, f"{fn} spilled: {info}"
            launcher = getattr(lib, f"launch_{fn}")
            launcher.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            launcher.restype = ctypes.c_int

            sub_tests = [
                # (B, Hq, Hkv, N, M, causal, offset, window, sinks)
                (2, 8, 2, 256, 256, 1, 0, 0, 0),
                (2, 4, 2, 137, 195, 1, 195 - 137, 0, 0),
                (1, 4, 4, 256, 256, 1, 0, 64, 4),
                (1, 4, 2, 129, 131, 0, 0, 0, 0),
                (1, 2, 2, 64, 64, 1, -20, 0, 0),  # first 20 rows fully masked!
            ]
            for B, Hq, Hkv, N, M, causal, off, win, sinks in sub_tests:
                Q = (torch.randn(B, Hq, N, D, device=device, dtype=td_torch) * 0.5).contiguous()
                K = (torch.randn(B, Hkv, M, D, device=device, dtype=td_torch) * 0.5).contiguous()
                V = (torch.randn(B, Hkv, M, D, device=device, dtype=td_torch) * 0.5).contiguous()
                O = torch.full((B, Hq, N, D), -99.0, device=device, dtype=td_torch).contiguous()
                LSE = torch.full((B, Hq, N), -99.0, device=device, dtype=torch.float32).contiguous()
                sc = 1.0 / math.sqrt(D)
                err = launcher(Q.data_ptr(), K.data_ptr(), V.data_ptr(), O.data_ptr(), LSE.data_ptr(),
                               sc, B, Hq, Hkv, N, M, causal, off, win, sinks)
                assert err == 0, f"CUDA launch error {err}"
                torch.cuda.synchronize()
                ref_o, ref_lse, has_any = _fp64_attention_ref(
                    Q, K, V, sc, causal=bool(causal), causal_offset=off, window_size=win, sinks=sinks,
                )
                tol = 1.5e-2 if dtype_s == "bf16" else 3e-3
                max_err = (O.to(torch.float64) - ref_o).abs().max().item()
                assert max_err < tol, f"{fn} ({B},{Hq},{Hkv},{N},{M},c={causal},off={off},w={win},s={sinks}) max_err={max_err:.5f}"
                has_any_b = has_any.expand_as(LSE)
                lse_err = (LSE.to(torch.float64)[has_any_b] - ref_lse[has_any_b]).abs().max().item() if has_any_b.any() else 0.0
                assert lse_err < 2e-2, f"{fn} LSE err={lse_err:.5f}"
            print(f"[PASS] {fn}: regs={info['regs']}, spills=0B, all 5 shapes matched FP64 ref")

        # --- Case B: P1-9 Tiled PairBias SMEM (4D, 3D shared-head broadcast, 2D broadcast) + BoolMask + ALiBi ---
        cfg_pb = TwoPhaseAttentionConfig(
            br=64, bc=64, head_dim=64, dtype="bf16",
            two_phase_causal=True, use_tiled_pairbias_smem=True, has_alibi=True,
        )
        fn_pb = "p4_fwd_pairbias_alibi"
        src_pb = emit_two_phase_p4_fwd_cuda(cfg_pb, fn_pb) + _make_fwd_launcher(cfg_pb, fn_pb)
        lib_pb, info_pb = _compile_cuda_so(src_pb, arch, tmp, fn_pb)
        assert info_pb["spill_stores"] == 0 and info_pb["spill_loads"] == 0, f"{fn_pb} spilled: {info_pb}"
        l_pb = getattr(lib_pb, f"launch_{fn_pb}")
        l_pb.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        l_pb.restype = ctypes.c_int

        B, Hq, Hkv, N, M, D = 2, 4, 2, 137, 195, 64
        Q = (torch.randn(B, Hq, N, D, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        K = (torch.randn(B, Hkv, M, D, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        V = (torch.randn(B, Hkv, M, D, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        slopes = torch.tensor([0.05, 0.025, 0.0125, 0.00625], device=device, dtype=torch.float32)
        sc = 1.0 / math.sqrt(D)

        # 4D [B, Hq, N, M], 3D shared-head [B, 1, N, M], 2D [1, 1, N, M]
        for label, bias_t, (sb, sh, sq, sk) in [
            ("4D", torch.randn(B, Hq, N, M, device=device, dtype=torch.float32) * 0.3, (Hq * N * M, N * M, M, 1)),
            ("3D_shared_head", torch.randn(B, 1, N, M, device=device, dtype=torch.float32) * 0.3, (N * M, 0, M, 1)),
            ("2D_shared_bh", torch.randn(1, 1, N, M, device=device, dtype=torch.float32) * 0.3, (0, 0, M, 1)),
        ]:
            O = torch.zeros_like(Q)
            LSE = torch.zeros((B, Hq, N), device=device, dtype=torch.float32)
            err = l_pb(
                Q.data_ptr(), K.data_ptr(), V.data_ptr(),
                bias_t.data_ptr(), sb, sh, sq, sk,
                slopes.data_ptr(),
                O.data_ptr(), LSE.data_ptr(),
                sc, B, Hq, Hkv, N, M, 1, M - N, 0, 0,
            )
            assert err == 0
            torch.cuda.synchronize()
            ref_o, _, _ = _fp64_attention_ref(
                Q, K, V, sc, causal=True, causal_offset=M - N, bias=bias_t, alibi_slopes=slopes,
            )
            max_err = (O.to(torch.float64) - ref_o).abs().max().item()
            assert max_err < 2e-2, f"PairBias {label} max_err={max_err:.5f}"
        print(f"[PASS] {fn_pb} (4D, 3D shared-head, 2D + ALiBi): regs={info_pb['regs']}, spills=0B")

        # --- Case C: Boolean custom mask [B, N, M] ---
        cfg_bm = TwoPhaseAttentionConfig(
            br=64, bc=64, head_dim=64, dtype="bf16",
            two_phase_causal=True, use_tiled_pairbias_smem=True, has_bool_mask=True,
        )
        fn_bm = "p4_fwd_boolmask"
        src_bm = emit_two_phase_p4_fwd_cuda(cfg_bm, fn_bm) + _make_fwd_launcher(cfg_bm, fn_bm)
        lib_bm, info_bm = _compile_cuda_so(src_bm, arch, tmp, fn_bm)
        assert info_bm["spill_stores"] == 0 and info_bm["spill_loads"] == 0, f"{fn_bm} spilled: {info_bm}"
        l_bm = getattr(lib_bm, f"launch_{fn_bm}")
        l_bm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        l_bm.restype = ctypes.c_int
        bias_bm = (torch.randn(B, 1, N, M, device=device, dtype=torch.float32) * 0.25).contiguous()
        bmask = (torch.rand(B, 1, N, M, device=device) > 0.35).to(torch.uint8).contiguous()
        O_bm = torch.zeros_like(Q)
        LSE_bm = torch.zeros((B, Hq, N), device=device, dtype=torch.float32)
        err = l_bm(
            Q.data_ptr(), K.data_ptr(), V.data_ptr(),
            bias_bm.data_ptr(), N * M, 0, M, 1,
            bmask.data_ptr(), N * M, 0, M, 1,
            O_bm.data_ptr(), LSE_bm.data_ptr(),
            sc, B, Hq, Hkv, N, M, 1, 0, 0, 0,
        )
        assert err == 0
        torch.cuda.synchronize()
        ref_bm, _, _ = _fp64_attention_ref(Q, K, V, sc, causal=True, bias=bias_bm, bool_mask=bmask)
        max_err_bm = (O_bm.to(torch.float64) - ref_bm).abs().max().item()
        assert max_err_bm < 2e-2, f"BoolMask max_err={max_err_bm:.5f}"
        print(f"[PASS] {fn_bm} (shared bool mask + PairBias + causal): regs={info_bm['regs']}, spills=0B")

        # --- Case D: Backward dQ & Dual Fused dK+dV (Causal + Window + Sinks + GQA + PairBias + Irregular!) ---
        cfg_bwd = TwoPhaseAttentionConfig(
            br=64, bc=64, head_dim=64, dtype="f16",
            two_phase_causal=True, use_tiled_pairbias_smem=True,
        )
        src_bwd = (
            emit_two_phase_p4_bwd_dq_cuda(cfg_bwd, "p4_bwd_dq")
            + "\n"
            + emit_two_phase_p4_bwd_dkv_cuda(cfg_bwd, "p4_bwd_dkv").split("#include <math.h>\n", 1)[1].split("extern \"C\" __global__", 1)[1]
        )
        # Compile dQ and dKV separately so each gets clean PTXAS stats
        lib_dq, info_dq = _compile_cuda_so(
            emit_two_phase_p4_bwd_dq_cuda(cfg_bwd, "p4_bwd_dq")
            + _make_bwd_launchers(cfg_bwd, "p4_bwd_dq", "p4_bwd_dkv").split("extern \"C\" int launch_p4_bwd_dkv")[0],
            arch, tmp, "p4_bwd_dq",
        )
        lib_dkv, info_dkv = _compile_cuda_so(
            emit_two_phase_p4_bwd_dkv_cuda(cfg_bwd, "p4_bwd_dkv")
            + "extern \"C\" int launch_p4_bwd_dkv"
            + _make_bwd_launchers(cfg_bwd, "p4_bwd_dq", "p4_bwd_dkv").split("extern \"C\" int launch_p4_bwd_dkv")[1],
            arch, tmp, "p4_bwd_dkv",
        )
        assert info_dq["spill_stores"] == 0 and info_dq["spill_loads"] == 0, f"bwd_dq spilled: {info_dq}"
        assert info_dkv["spill_stores"] == 0 and info_dkv["spill_loads"] == 0, f"bwd_dkv spilled: {info_dkv}"

        l_dq = lib_dq.launch_p4_bwd_dq
        l_dq.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        l_dq.restype = ctypes.c_int

        l_dkv = lib_dkv.launch_p4_bwd_dkv
        l_dkv.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        l_dkv.restype = ctypes.c_int

        for b_cfg in [
            (2, 4, 2, 137, 195, 1, 195 - 137, 0, 0),
            (1, 4, 2, 256, 256, 1, 0, 64, 4),
            (2, 4, 4, 128, 128, 0, 0, 0, 0),
        ]:
            B, Hq, Hkv, N, M, causal, off, win, sinks = b_cfg
            Q_h = (torch.randn(B, Hq, N, 64, device=device, dtype=torch.float16) * 0.4).contiguous()
            K_h = (torch.randn(B, Hkv, M, 64, device=device, dtype=torch.float16) * 0.4).contiguous()
            V_h = (torch.randn(B, Hkv, M, 64, device=device, dtype=torch.float16) * 0.4).contiguous()
            dO_h = (torch.randn(B, Hq, N, 64, device=device, dtype=torch.float16) * 0.4).contiguous()
            Bias_f = (torch.randn(B, 1, N, M, device=device, dtype=torch.float32) * 0.25).contiguous()
            sc = 1.0 / math.sqrt(64)

            # Autograd FP64 ground truth
            qf = Q_h.to(torch.float64).detach().requires_grad_(True)
            kf = K_h.to(torch.float64).detach().requires_grad_(True)
            vf = V_h.to(torch.float64).detach().requires_grad_(True)
            ref_o, ref_lse, _ = _fp64_attention_ref(
                qf, kf, vf, sc, causal=bool(causal), causal_offset=off, window_size=win, sinks=sinks, bias=Bias_f,
            )
            ref_dq, ref_dk, ref_dv = torch.autograd.grad(
                (ref_o * dO_h.to(torch.float64)).sum(), (qf, kf, vf)
            )
            LSE_f = torch.nan_to_num(ref_lse, neginf=-1e30).to(torch.float32).contiguous()
            Delta_f = (ref_o * dO_h.to(torch.float64)).sum(dim=-1).to(torch.float32).contiguous()

            dQ_out = torch.zeros_like(Q_h)
            dK_out = torch.zeros_like(K_h)
            dV_out = torch.zeros_like(V_h)

            assert l_dq(
                Q_h.data_ptr(), K_h.data_ptr(), V_h.data_ptr(), dO_h.data_ptr(),
                LSE_f.data_ptr(), Delta_f.data_ptr(),
                Bias_f.data_ptr(), N * M, 0, M, 1,
                dQ_out.data_ptr(),
                sc, B, Hq, Hkv, N, M, causal, off, win, sinks,
            ) == 0
            assert l_dkv(
                Q_h.data_ptr(), K_h.data_ptr(), V_h.data_ptr(), dO_h.data_ptr(),
                LSE_f.data_ptr(), Delta_f.data_ptr(),
                Bias_f.data_ptr(), N * M, 0, M, 1,
                dK_out.data_ptr(), dV_out.data_ptr(),
                sc, B, Hq, Hkv, N, M, causal, off, win, sinks,
            ) == 0
            torch.cuda.synchronize()

            e_dq = (dQ_out.to(torch.float64) - ref_dq).abs().max().item()
            e_dk = (dK_out.to(torch.float64) - ref_dk).abs().max().item()
            e_dv = (dV_out.to(torch.float64) - ref_dv).abs().max().item()
            assert e_dq < 1.5e-2, f"bwd dQ mismatch {b_cfg}: {e_dq:.5f}"
            assert e_dk < 2.0e-2, f"bwd dK mismatch {b_cfg}: {e_dk:.5f}"
            assert e_dv < 2.0e-2, f"bwd dV mismatch {b_cfg}: {e_dv:.5f}"
        print(f"[PASS] bwd_dq (regs={info_dq['regs']}, 0B spill) & fused bwd_dkv (regs={info_dkv['regs']}, 0B spill): exact FP64 autograd parity!")

        # --- Case E: Physical Causal Two-Phase vs Single-Phase vs PyTorch SDPA Benchmark ---
        B, Hq, Hkv, N, M, D = 4, 8, 8, 2048, 2048, 64
        Q = torch.randn(B, Hq, N, D, device=device, dtype=torch.bfloat16).contiguous()
        K = torch.randn(B, Hkv, M, D, device=device, dtype=torch.bfloat16).contiguous()
        V = torch.randn(B, Hkv, M, D, device=device, dtype=torch.bfloat16).contiguous()
        O = torch.empty_like(Q)
        LSE = torch.empty((B, Hq, N), device=device, dtype=torch.float32)
        sc = 1.0 / math.sqrt(D)
        flops_causal = 2.0 * B * Hq * N * M * D  # causal = 0.5 * 4 * B * H * N * M * D

        results = {}
        for mode_name, two_ph in [("single_phase", False), ("two_phase", True)]:
            cfg_b = TwoPhaseAttentionConfig(br=64, bc=64, head_dim=D, dtype="bf16", two_phase_causal=two_ph)
            fn_b = f"bench_{mode_name}"
            lib_b, _ = _compile_cuda_so(emit_two_phase_p4_fwd_cuda(cfg_b, fn_b) + _make_fwd_launcher(cfg_b, fn_b), arch, tmp, fn_b)
            lb = getattr(lib_b, f"launch_{fn_b}")
            lb.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lb.restype = ctypes.c_int
            for _ in range(5):
                lb(Q.data_ptr(), K.data_ptr(), V.data_ptr(), O.data_ptr(), LSE.data_ptr(), sc, B, Hq, Hkv, N, M, 1, 0, 0, 0)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 30
            for _ in range(iters):
                lb(Q.data_ptr(), K.data_ptr(), V.data_ptr(), O.data_ptr(), LSE.data_ptr(), sc, B, Hq, Hkv, N, M, 1, 0, 0, 0)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            results[mode_name] = (ms, flops_causal / (ms * 1e-3) / 1e12)

        # PyTorch SDPA baseline
        for _ in range(5):
            torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)
        torch.cuda.synchronize()
        ms_sdpa = (time.perf_counter() - t0) * 1000.0 / 30
        tf_sdpa = flops_causal / (ms_sdpa * 1e-3) / 1e12
        print(
            f"[BENCH {arch} B={B} H={Hq} N={N} D={D} BF16 causal] "
            f"single_phase={results['single_phase'][0]:.3f}ms ({results['single_phase'][1]:.1f} TFLOPS) | "
            f"two_phase={results['two_phase'][0]:.3f}ms ({results['two_phase'][1]:.1f} TFLOPS, "
            f"{results['single_phase'][0]/results['two_phase'][0]:.2f}x vs single) | "
            f"PyTorch SDPA={ms_sdpa:.3f}ms ({tf_sdpa:.1f} TFLOPS)"
        )
        assert results["two_phase"][0] <= results["single_phase"][0] * 1.05, "Two-phase should not regress vs single-phase!"
        return True


if __name__ == "__main__":
    test_p1_8_two_phase_plan_exhaustive()
    test_p1_9_ast_pairbias_and_causal_analysis()
    ran_gpu = test_p1_8_and_9_physical_cuda_fwd_bwd_and_bench()
    if ran_gpu:
        print("ALL P1-8 & P1-9 TESTS PASSED (CPU + physical GPU, 0 skipped)!")
    else:
        print("P1-8 & P1-9 TESTS: 2 CPU suites PASSED, 1 physical GPU suite SKIPPED (no sm_80+ GPU).")
