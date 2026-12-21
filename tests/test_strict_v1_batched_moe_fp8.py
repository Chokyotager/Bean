#!/usr/bin/env python3
"""
Strict v1 Lean 4 Formal Verification & Adversarial Regression Suite for:
  1. 3D & 4D Batched GEMM (F32, BF16 `tc_mma` legacy & multi-warp, CPU/CUDA)
  2. MoE Grouped GEMM (F32 & BF16, inner `let e` inside `par n` AND outer `let e` before `par n`, CPU/CUDA)
  3. FP8 GQA FlashAttention (`f8e4m3` / `f8e5m2`, `O: f16/bf16/f32`, `f0.q_resident="reg"` & `"smem"`,
     `f0.mma_mode="tc_mma"`, score-level `absent`, tuple-level `absent`, `-1e30`, `hw_contract="cuda_sm89"` & `"auto"`).

Every positive certificate is checked by the real Lean 4 kernel (`Bean.Verified.end_to_end_ml_sound`)
with ZERO `sorryAx` and ONLY `{propext, Classical.choice, Quot.sound}`.
Every adversarial mutation independently corrupts KIR or emitted target code and MUST be rejected.
"""

from __future__ import annotations

import copy
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
RUNTIME = ROOT / "runtime"
LEAN_DIR = ROOT / "lean"

for p in (str(SRC), str(RUNTIME)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bean_ast import parse_bean_source
from bean_emit import emit_cpu, emit_cuda
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify import verify_compiler_lowering
from bean_verify_strict import ALLOWED_LEAN_AXIOMS, verify_ml_strict


# ---------------------------------------------------------------------------
# Kernel Sources
# ---------------------------------------------------------------------------

BATCHED_GEMM_F32 = """
bean batched_gemm_fwd(A: f32[B, M, K], Bm: f32[B, N, K]) -> (C: f32[B, M, N]) {
  par b in 0..B {
    par m in 0..M {
      par n in 0..N {
        C[b, m, n] := contract(A[b, m, :], Bm[b, n, :]^T)
      }
    }
  }
}
"""

BATCHED_GEMM_BF16 = """
bean batched_gemm_bf16(A: bf16[B, M, K], Bm: bf16[B, N, K]) -> (C: bf16[B, M, N]) {
  par b in 0..B {
    par m in 0..M {
      par n in 0..N {
        C[b, m, n] := contract(A[b, m, :], Bm[b, n, :]^T)
      }
    }
  }
}
"""

BATCHED_GEMM_4D_BF16 = """
bean batched_gemm_4d(A: bf16[B, H, M, K], Bm: bf16[B, H, N, K]) -> (C: bf16[B, H, M, N]) {
  par b in 0..B {
    par h in 0..H {
      par m in 0..M {
        par n in 0..N {
          C[b, h, m, n] := contract(A[b, h, m, :], Bm[b, h, n, :]^T)
        }
      }
    }
  }
}
"""

MOE_GROUPED_F32_INNER = """
bean moe_grouped_gemm_fwd(X: f32[T, K], W: f32[E, N, K], expert_ids: i32[T]) -> (Y: f32[T, N]) {
  par t in 0..T {
    par n in 0..N {
      let e = clamp_idx(expert_ids[t], E)
      Y[t, n] := contract(X[t, :], W[e, n, :]^T)
    }
  }
}
"""

MOE_GROUPED_F32_OUTER = """
bean moe_grouped_gemm_outer(X: f32[T, K], W: f32[E, N, K], expert_ids: i32[T]) -> (Y: f32[T, N]) {
  par t in 0..T {
    let e = clamp_idx(expert_ids[t], E)
    par n in 0..N {
      Y[t, n] := contract(X[t, :], W[e, n, :]^T)
    }
  }
}
"""

MOE_GROUPED_BF16_INNER = """
bean moe_grouped_gemm_bf16(X: bf16[T, K], W: bf16[E, N, K], expert_ids: i32[T]) -> (Y: bf16[T, N]) {
  par t in 0..T {
    par n in 0..N {
      let e = clamp_idx(expert_ids[t], E)
      Y[t, n] := contract(X[t, :], W[e, n, :]^T)
    }
  }
}
"""

MOE_GROUPED_BF16_OUTER = """
bean moe_grouped_gemm_bf16_outer(X: bf16[T, K], W: bf16[E, N, K], expert_ids: i32[T]) -> (Y: bf16[T, N]) {
  par t in 0..T {
    let e = clamp_idx(expert_ids[t], E)
    par n in 0..N {
      Y[t, n] := contract(X[t, :], W[e, n, :]^T)
    }
  }
}
"""


def _make_fp8_gqa_attn(qkv_dt: str = "f8e4m3", o_dt: str = "f16", mask_style: str = "score_absent") -> str:
    if mask_style == "score_absent":
        fold_tail = (
            "let sm = mask(causal == 0 || kv <= q, s, absent)\n"
            "          (lift_lse(sm), V[b, h_kv, kv, :])"
        )
    elif mask_style == "tuple_absent":
        fold_tail = "mask(causal == 0 || kv <= q, (lift_lse(s), V[b, h_kv, kv, :]), absent)"
    elif mask_style == "neg1e30":
        fold_tail = (
            "let sm = mask(causal == 0 || kv <= q, s, -1e30)\n"
            "          (lift_lse(sm), V[b, h_kv, kv, :])"
        )
    else:
        raise ValueError(mask_style)
    return f"""
bean fp8_gqa_flash_attn_fwd(
    Q: {qkv_dt}[B, H, N, D],
    K: {qkv_dt}[B, H_kv, M, D],
    V: {qkv_dt}[B, H_kv, M, D],
    head_scale: f32[H],
    causal: i32,
    gqa_ratio: i32
) -> (O: {o_dt}[B, H, N, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..N {{
        let h_kv = clamp_idx(floordiv(h, gqa_ratio), H_kv)
        let hs = head_scale[h]
        let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {{
          let s = contract(Q[b, h, q, :], K[b, h_kv, kv, :]^T) * hs
          {fold_tail}
        }}
        par d in 0..D {{
          O[b, h, q, d] := o[d] / l
        }}
      }}
    }}
  }}
}}
"""


def _compile(src: str, target: str = "cuda", sched_overrides: Optional[Dict[str, Any]] = None):
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    schema = derive_schedule_schema(tp, target=target)
    sd = schema.unpack(schema.default_vector())
    if sched_overrides:
        sd.update(sched_overrides)
    qv = schema.pack(sd)
    sd_run = schema.unpack(qv)
    if sched_overrides:
        for k, v in sched_overrides.items():
            if k not in sd_run:
                sd_run[k] = v
    km = lower_typed_program(tp, target, sd_run, qv)
    code = emit_cuda(km, prog.name) if target == "cuda" else emit_cpu(km, prog.name)
    return prog, tp, km, code


def _assert_strict_ok(res, label: str) -> None:
    assert res.ok, f"[{label}] expected strict_v1 PASS, got FAIL: {res.error}"
    assert set(res.axioms).issubset(ALLOWED_LEAN_AXIOMS), f"[{label}] unexpected axioms: {res.axioms}"
    assert "sorryAx" not in res.axioms


# ---------------------------------------------------------------------------
# 1. 3D & 4D Batched GEMM (Positive + Differential + Adversarial)
# ---------------------------------------------------------------------------

def test_1_batched_gemm_strict_and_adversarial() -> None:
    print("[TEST 1] 3D & 4D Batched GEMM strict_v1 + adversarial + differential...")
    # Positive: F32 CUDA, F32 CPU, BF16 TC legacy, BF16 TC multi-warp, 4D BF16 TC
    p_f32, _, km_f32_cu, code_f32_cu = _compile(BATCHED_GEMM_F32, "cuda")
    _assert_strict_ok(verify_ml_strict(p_f32, km_f32_cu, code_f32_cu, kernel_name=p_f32.name), "batched_f32_cuda")

    p_f32_c, _, km_f32_cpu, code_f32_cpu = _compile(BATCHED_GEMM_F32, "cpu")
    _assert_strict_ok(verify_ml_strict(p_f32_c, km_f32_cpu, code_f32_cpu, kernel_name=p_f32_c.name), "batched_f32_cpu")

    p_bf, _, km_bf_tc, code_bf_tc = _compile(BATCHED_GEMM_BF16, "cuda", {"c0.mma_mode": "tc_mma"})
    assert "mma.sync.aligned.m16n8k16" in code_bf_tc
    _assert_strict_ok(verify_ml_strict(p_bf, km_bf_tc, code_bf_tc, kernel_name=p_bf.name), "batched_bf16_tc_legacy")

    p_bf_mw, _, km_bf_mw, code_bf_mw = _compile(
        BATCHED_GEMM_BF16, "cuda",
        {"c0.mma_mode": "tc_mma", "p1.tile_m": 64, "p2.tile_n": 64, "c0.smem_prec": "native"},
    )
    _assert_strict_ok(
        verify_ml_strict(p_bf_mw, km_bf_mw, code_bf_mw, kernel_name=p_bf_mw.name, hw_contract="cuda_sm89"),
        "batched_bf16_tc_multiwarp",
    )

    p_4d, _, km_4d, code_4d = _compile(BATCHED_GEMM_4D_BF16, "cuda", {"c0.mma_mode": "tc_mma"})
    _assert_strict_ok(verify_ml_strict(p_4d, km_4d, code_4d, kernel_name=p_4d.name), "batched_4d_bf16_tc")

    # Adversarial 1a: Forged gridZExpr ("B" -> "1") on 3D batched GEMM MUST be rejected!
    km_bad_gz = copy.deepcopy(km_f32_cu)
    km_bad_gz.launch.grid_expr = (km_bad_gz.launch.grid_expr[0], km_bad_gz.launch.grid_expr[1], "1")
    assert not verify_ml_strict(p_f32, km_bad_gz, code_f32_cu, kernel_name=p_f32.name).ok, (
        "Must reject forged gridZExpr='1' on 3D batched GEMM!"
    )

    # Adversarial 1b: Forged gridZExpr ("B * H" -> "B") on 4D batched GEMM MUST be rejected!
    km_bad_4d = copy.deepcopy(km_4d)
    km_bad_4d.launch.grid_expr = (km_bad_4d.launch.grid_expr[0], km_bad_4d.launch.grid_expr[1], "B")
    assert not verify_ml_strict(p_4d, km_bad_4d, code_4d, kernel_name=p_4d.name).ok, (
        "Must reject truncated gridZExpr='B' on 4D batched GEMM!"
    )

    # Adversarial 1c: Corrupting batch index in emitted CUDA (`blockIdx.z` -> `0`) MUST be rejected!
    bad_bz_code = code_f32_cu.replace("int b = blockIdx.z;", "int b = 0;", 1)
    assert bad_bz_code != code_f32_cu
    assert not verify_ml_strict(p_f32, km_f32_cu, bad_bz_code, kernel_name=p_f32.name).ok, (
        "Must reject corrupted batch index `int b = 0;` in emitted CUDA!"
    )

    # Adversarial 1d: Corrupting output store batch offset in emitted CUDA MUST be rejected!
    bad_off_code = code_f32_cu.replace("((u64)(b) * (u64)(M))", "((u64)(0) * (u64)(M))", 1)
    assert bad_off_code != code_f32_cu
    assert not verify_ml_strict(p_f32, km_f32_cu, bad_off_code, kernel_name=p_f32.name).ok, (
        "Must reject corrupted batch offset in emitted CUDA!"
    )

    # Numerical differential check (CPU) against interpreter
    with tempfile.TemporaryDirectory() as td:
        bp = Path(td) / "batched_gemm.bean"
        bp.write_text(BATCHED_GEMM_F32)
        rep = verify_compiler_lowering(
            str(bp), [("b3_m17_n19_k24", {"B": 3, "M": 17, "N": 19, "K": 24}, False)],
            targets=["cpu"], check_lean=False,
        )
        assert rep["passed"], f"Batched GEMM CPU differential failed: {rep}"
    print("  [PASS] 3D & 4D Batched GEMM positive, adversarial, and differential checks OK")


# ---------------------------------------------------------------------------
# 2. MoE Grouped GEMM (Positive + Differential + Adversarial)
# ---------------------------------------------------------------------------

def test_2_moe_grouped_gemm_strict_and_adversarial() -> None:
    print("[TEST 2] MoE Grouped GEMM (inner & outer `let e`, F32 & BF16) strict_v1 + adversarial...")
    # Positive: inner `let e` (inside `par n`) on CUDA F32, CPU F32, CUDA BF16 (with tc_mma request)
    p_in, _, km_in_cu, code_in_cu = _compile(MOE_GROUPED_F32_INNER, "cuda")
    _assert_strict_ok(verify_ml_strict(p_in, km_in_cu, code_in_cu, kernel_name=p_in.name), "moe_inner_f32_cuda")

    p_in_c, _, km_in_cpu, code_in_cpu = _compile(MOE_GROUPED_F32_INNER, "cpu")
    _assert_strict_ok(verify_ml_strict(p_in_c, km_in_cpu, code_in_cpu, kernel_name=p_in_c.name), "moe_inner_f32_cpu")

    p_bf_in, _, km_bf_in, code_bf_in = _compile(MOE_GROUPED_BF16_INNER, "cuda", {"c0.mma_mode": "tc_mma"})
    _assert_strict_ok(verify_ml_strict(p_bf_in, km_bf_in, code_bf_in, kernel_name=p_bf_in.name), "moe_inner_bf16_cuda")

    # Positive: outer `let e` (inside `par t`, before `par n`) on CUDA/CPU F32 & BF16
    for label, src, tgt in [
        ("moe_outer_f32_cuda", MOE_GROUPED_F32_OUTER, "cuda"),
        ("moe_outer_f32_cpu", MOE_GROUPED_F32_OUTER, "cpu"),
        ("moe_outer_bf16_cuda", MOE_GROUPED_BF16_OUTER, "cuda"),
        ("moe_outer_bf16_cpu", MOE_GROUPED_BF16_OUTER, "cpu"),
    ]:
        p_o, _, km_o, code_o = _compile(src, tgt)
        _assert_strict_ok(verify_ml_strict(p_o, km_o, code_o, kernel_name=p_o.name), label)

    # Adversarial 2a: Dropping `bean_clamp_idx(expert_ids[t], E)` -> `0` in emitted CUDA MUST fail!
    bad_e_code = code_in_cu.replace("bean_clamp_idx((int)(expert_ids[(u64)(t)]), (int)(E))", "0", 1)
    assert bad_e_code != code_in_cu
    assert not verify_ml_strict(p_in, km_in_cu, bad_e_code, kernel_name=p_in.name).ok, (
        "Must reject dropped expert_ids routing in MoE CUDA!"
    )

    # Adversarial 2b: Corrupting W expert offset (`(u64)(e)` -> `(u64)(0)`) in emitted CUDA MUST fail!
    bad_w_code = code_in_cu.replace("(u64)(e)", "(u64)(0)", 1)
    assert bad_w_code != code_in_cu
    assert not verify_ml_strict(p_in, km_in_cu, bad_w_code, kernel_name=p_in.name).ok, (
        "Must reject corrupted expert weight offset in MoE CUDA!"
    )

    # Adversarial 2c: Corrupting CPU `bean_clamp_idx` -> `0` MUST fail!
    bad_e_cpu = code_in_cpu.replace("bean_clamp_idx((int)(expert_ids[(u64)(t)]), (int)(E))", "0", 1)
    assert bad_e_cpu != code_in_cpu
    assert not verify_ml_strict(p_in_c, km_in_cpu, bad_e_cpu, kernel_name=p_in_c.name).ok, (
        "Must reject dropped expert_ids routing in MoE CPU!"
    )

    # Adversarial 2d: Corrupting outer CPU `bean_dot_simd` length `K` -> `1` MUST fail!
    p_oc, _, km_oc, code_oc = _compile(MOE_GROUPED_F32_OUTER, "cpu")
    bad_klen_cpu = code_oc.replace(", K, 8);", ", 1, 8);", 1)
    assert bad_klen_cpu != code_oc
    assert not verify_ml_strict(p_oc, km_oc, bad_klen_cpu, kernel_name=p_oc.name).ok, (
        "Must reject truncated full-row dot length in outer MoE CPU!"
    )

    # Numerical differential check (CPU) for BOTH inner and outer `let e` variants
    # (catches any cross-token expert contamination or use-before-declare!)
    with tempfile.TemporaryDirectory() as td:
        for nm, src in [("moe_inner", MOE_GROUPED_F32_INNER), ("moe_outer", MOE_GROUPED_F32_OUTER)]:
            mp = Path(td) / f"{nm}.bean"
            mp.write_text(src)
            rep = verify_compiler_lowering(
                str(mp), [("t19_e5_n17_k24", {"T": 19, "E": 5, "N": 17, "K": 24}, False)],
                targets=["cpu"], check_lean=False,
            )
            assert rep["passed"], f"MoE ({nm}) CPU differential failed: {rep}"
    print("  [PASS] MoE Grouped GEMM positive, adversarial, and differential checks OK")


# ---------------------------------------------------------------------------
# 3. FP8 GQA FlashAttention (Positive + Adversarial)
# ---------------------------------------------------------------------------

def test_3_fp8_gqa_flash_attn_strict_and_adversarial() -> None:
    print("[TEST 3] FP8 GQA FlashAttention (reg/smem, tc_mma, e4m3/e5m2, f16/bf16/f32) strict_v1 + adversarial...")
    reg_tc_sched = {"p0.tile_q": 64, "f0.tile_chunk": 32, "f0.q_resident": "reg", "f0.mma_mode": "tc_mma"}
    smem_tc_sched = {"p0.tile_q": 64, "f0.tile_chunk": 32, "f0.q_resident": "smem", "f0.mma_mode": "tc_mma"}

    # Positive matrix across dtypes, output types, mask styles, q_resident modes, and hw_contracts
    pos_cases = [
        ("e4m3_f16_score_absent_reg_sm89", _make_fp8_gqa_attn("f8e4m3", "f16", "score_absent"), reg_tc_sched, "cuda_sm89", True),
        ("e4m3_f16_score_absent_reg_auto", _make_fp8_gqa_attn("f8e4m3", "f16", "score_absent"), reg_tc_sched, "auto", True),
        ("e4m3_f16_score_absent_smem_sm89", _make_fp8_gqa_attn("f8e4m3", "f16", "score_absent"), smem_tc_sched, "cuda_sm89", False),
        ("e4m3_bf16_score_absent_reg_sm89", _make_fp8_gqa_attn("f8e4m3", "bf16", "score_absent"), reg_tc_sched, "cuda_sm89", True),
        ("e4m3_f32_score_absent_reg_sm89", _make_fp8_gqa_attn("f8e4m3", "f32", "score_absent"), reg_tc_sched, "cuda_sm89", True),
        ("e5m2_f16_score_absent_reg_sm89", _make_fp8_gqa_attn("f8e5m2", "f16", "score_absent"), reg_tc_sched, "cuda_sm89", True),
        ("e4m3_f16_tuple_absent_reg_sm89", _make_fp8_gqa_attn("f8e4m3", "f16", "tuple_absent"), reg_tc_sched, "cuda_sm89", True),
        ("e4m3_f16_neg1e30_reg_sm89", _make_fp8_gqa_attn("f8e4m3", "f16", "neg1e30"), reg_tc_sched, "cuda_sm89", True),
    ]
    base_prog = base_km = base_code = None
    for label, src, sched, hw_c, expect_fp8_ptx in pos_cases:
        p, _, km, code = _compile(src, "cuda", sched)
        has_ptx = "mma.sync.aligned.m16n8k32.row.col.f32." in code
        assert has_ptx == expect_fp8_ptx, f"[{label}] expected FP8 m16n8k32 PTX={expect_fp8_ptx}, got {has_ptx}"
        res = verify_ml_strict(p, km, code, kernel_name=p.name, fp_contract="auto", hw_contract=hw_c)
        _assert_strict_ok(res, label)
        if label == "e4m3_f16_score_absent_reg_sm89":
            base_prog, base_km, base_code = p, km, code

    assert base_prog is not None and base_km is not None and base_code is not None

    # Adversarial 3a: FP8 kernel MUST be rejected under strict `exact` or `ieee` FPContract!
    assert not verify_ml_strict(
        base_prog, base_km, base_code, kernel_name=base_prog.name, fp_contract="exact", hw_contract="cuda_sm89"
    ).ok, "FP8 kernel must be rejected under fp_contract='exact'!"
    assert not verify_ml_strict(
        base_prog, base_km, base_code, kernel_name=base_prog.name, fp_contract="ieee", hw_contract="cuda_sm89"
    ).ok, "FP8 kernel must be rejected under fp_contract='ieee'!"

    # Adversarial 3b: Corrupting FP8 PTX dtype (`e4m3.e4m3` -> `e5m2.e5m2`) MUST be rejected!
    bad_ptx = base_code.replace("e4m3.e4m3", "e5m2.e5m2", 1)
    assert bad_ptx != base_code
    assert not verify_ml_strict(
        base_prog, base_km, bad_ptx, kernel_name=base_prog.name, fp_contract="auto", hw_contract="cuda_sm89"
    ).ok, "Must reject mutated FP8 PTX operand dtype e4m3->e5m2!"

    # Adversarial 3c: Corrupting `_Qh` pointer type (`unsigned char*` -> `unsigned short*`) MUST be rejected!
    bad_qptr = base_code.replace("const unsigned char* __restrict__ _Qh", "const unsigned short* __restrict__ _Qh", 1)
    assert bad_qptr != base_code
    assert not verify_ml_strict(
        base_prog, base_km, bad_qptr, kernel_name=base_prog.name, fp_contract="auto", hw_contract="cuda_sm89"
    ).ok, "Must reject mutated _Qh pointer width (u8x4_raw vs u16x2_raw)!"

    # Adversarial 3d: Corrupting `__kt` shift in FP8 QMMA (`(__ks >> 5)` -> `(__ks >> 4)`) MUST be rejected!
    bad_kt = base_code.replace("int __kt = (__ks >> 5);", "int __kt = (__ks >> 4);", 1)
    assert bad_kt != base_code
    assert not verify_ml_strict(
        base_prog, base_km, bad_kt, kernel_name=base_prog.name, fp_contract="auto", hw_contract="cuda_sm89"
    ).ok, "Must reject mutated FP8 __kt shift!"

    # Adversarial 3e: Corrupting warp shuffle mask (`0xFFFFFFFFu` -> `0x0000FFFFu`) MUST be rejected!
    bad_shfl = base_code.replace("__shfl_sync(0xFFFFFFFFu, _pa2", "__shfl_sync(0x0000FFFFu, _pa2", 1)
    assert bad_shfl != base_code
    assert not verify_ml_strict(
        base_prog, base_km, bad_shfl, kernel_name=base_prog.name, fp_contract="auto", hw_contract="cuda_sm89"
    ).ok, "Must reject corrupted lane mask in FP8 _p_frag shuffle!"

    # Adversarial 3f: Corrupting transposed-V 4-byte pack offset (`__k0B + 16` -> `__k0B + 8`) MUST be rejected!
    bad_vpack = base_code.replace("(__k0B + 16)", "(__k0B + 8)", 1)
    assert bad_vpack != base_code
    assert not verify_ml_strict(
        base_prog, base_km, bad_vpack, kernel_name=base_prog.name, fp_contract="auto", hw_contract="cuda_sm89"
    ).ok, "Must reject corrupted transposed-V byte pack offset!"

    # Adversarial 3g: Corrupting causal mask (`kv <= q` -> `kv < q`) against original source MUST be rejected!
    alt_src = _make_fp8_gqa_attn("f8e4m3", "f16", "score_absent").replace("kv <= q", "kv < q", 1)
    alt_prog = parse_bean_source(alt_src)
    assert not verify_ml_strict(
        alt_prog, base_km, base_code, kernel_name=base_prog.name, fp_contract="auto", hw_contract="cuda_sm89"
    ).ok, "Must reject causal mask mismatch (kv <= q vs kv < q)!"

    # Adversarial 3h: Dropping `head_scale` multiplication (`* hs`) against original source MUST be rejected!
    noscale_src = _make_fp8_gqa_attn("f8e4m3", "f16", "score_absent").replace(") * hs", ")", 1)
    noscale_prog = parse_bean_source(noscale_src)
    assert not verify_ml_strict(
        noscale_prog, base_km, base_code, kernel_name=base_prog.name, fp_contract="auto", hw_contract="cuda_sm89"
    ).ok, "Must reject head_scale scaling mismatch!"

    # Adversarial 3i: Dropping softmax normalization `/ l_acc[0]` in output store MUST be rejected!
    bad_ostore = base_code.replace("((O_acc[0][0][0]) / (l_acc[0]))", "(O_acc[0][0][0])", 1)
    assert bad_ostore != base_code
    assert not verify_ml_strict(
        base_prog, base_km, bad_ostore, kernel_name=base_prog.name, fp_contract="auto", hw_contract="cuda_sm89"
    ).ok, "Must reject dropped output normalization `/ l_acc[0]`!"

    print("  [PASS] FP8 GQA FlashAttention positive & 9 adversarial checks OK")


# ---------------------------------------------------------------------------
# 4. Lean 4 Axiom Audit
# ---------------------------------------------------------------------------

def test_4_lean_axiom_audit() -> None:
    print("[TEST 4] Lean 4 EndToEnd axiom audit...")
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as f:
        f.write("import Bean.Verified.EndToEnd\n#print axioms Bean.Verified.end_to_end_ml_sound\n")
        fname = f.name
    try:
        p = subprocess.run(
            ["lake", "env", "lean", fname],
            cwd=str(LEAN_DIR), capture_output=True, text=True, timeout=60,
        )
        assert p.returncode == 0, f"Axiom check failed: {p.stdout}\n{p.stderr}"
        out = p.stdout.strip()
        assert "sorryAx" not in out, f"sorryAx detected: {out}"
        assert "propext" in out and "Classical.choice" in out and "Quot.sound" in out, f"Unexpected axioms: {out}"
        # Parse exact bracketed axiom list
        lb, rb = out.find("["), out.rfind("]")
        axioms = {a.strip() for a in out[lb + 1 : rb].split(",") if a.strip()}
        assert axioms.issubset(ALLOWED_LEAN_AXIOMS), f"Forbidden axioms: {axioms - ALLOWED_LEAN_AXIOMS}"
        print(f"  [PASS] end_to_end_ml_sound axioms = {sorted(axioms)}")
    finally:
        Path(fname).unlink(missing_ok=True)


if __name__ == "__main__":
    test_1_batched_gemm_strict_and_adversarial()
    test_2_moe_grouped_gemm_strict_and_adversarial()
    test_3_fp8_gqa_flash_attn_strict_and_adversarial()
    test_4_lean_axiom_audit()
    print("\nALL STRICT_V1 BATCHED-GEMM / MOE / FP8 FLASHATTENTION TESTS PASSED!")
