#!/usr/bin/env python3
"""
Bean v0.4 P2-13: Comprehensive Formal Verification & Adversarial Counterexample Suite
for Extended Lean 4 `strict_v1` Coverage across all 6 v0.4 Areas:

  1. Multi-output 2-contract register-resident attention backward (`gqa_bwd_dq` / fused `dkv`)
  2. `reg_pack` and vectorised epilogues (BF16/FP16/FP8 packing + 32b/128b stores + scalar tails)
  3. Deterministic Split-K workspace pairs & `MegaGraph` expansions (`expand_mega_split_k`)
  4. Generalised transposed contractions (`NN`/`NT`/`TN`/`TT`, 2D/3D/4D non-trailing `:` slices,
     coalesced SMEM transpose bijection & XOR swizzle preservation)
  5. Causal boundary splitting (`TwoPhaseTilePlan`), tiled PairBias broadcast-strides &
     cross-GEMM compact 2D SMEM handoff bijection (`pack2D` / `_invert_smem_strided_2d`)
  6. FP8 operations under explicit numerical contracts (`FP8Contract` / `FPContract`)

Every positive test certifies real generated artifacts via the REAL Lean 4 kernel and audits
`#print axioms` to guarantee ZERO `sorryAx` and ONLY `{propext, Classical.choice, Quot.sound}`.
Every adversarial test mutates/corrupts the certificate, KIR, or emitted CUDA and verifies
Lean 4 rejects it (fail closed).
"""

from __future__ import annotations

import copy
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
RUNTIME = ROOT / "runtime"
for p in (str(SRC), str(RUNTIME)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bean_ast import parse_bean_source
from bean_emit import emit_cpu, emit_cuda
from bean_fp8_tc import (
    FP8GemmConfig,
    FP8NumericalContract,
    emit_fp8_gemm_cuda,
)
from bean_lower import lower_typed_program
from bean_mega_ir import BufferBinding, MegaBuffer, MegaEdge, MegaGraph, MegaNode
from bean_mega_splitk import expand_mega_split_k
from bean_p4_attn_opt import (
    TwoPhaseAttentionConfig,
    TwoPhaseInterval,
    TwoPhaseTilePlan,
    derive_two_phase_kv_plan,
    derive_two_phase_q_plan_for_dkv,
    emit_two_phase_p4_bwd_dkv_cuda,
    emit_two_phase_p4_bwd_dq_cuda,
)
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import (
    ALLOWED_LEAN_AXIOMS,
    StrictVerifyResult,
    verify_compact_2d_handoff_strict,
    verify_fp8_contract_strict,
    verify_general_contract_strict,
    verify_ml_strict,
    verify_p4_bwd_multi_output_strict,
    verify_pair_bias_strides_strict,
    verify_reg_pack_epilogue_strict,
    verify_splitk_pair_strict,
    verify_two_phase_plan_strict,
)


def _assert_lean_ok(res: StrictVerifyResult, label: str) -> None:
    assert res.ok, f"[{label}] expected Lean 4 PASS, got FAIL: {res.error}"
    assert set(res.axioms).issubset(ALLOWED_LEAN_AXIOMS), (
        f"[{label}] disallowed axioms: {res.axioms}"
    )
    assert "sorryAx" not in res.axioms, f"[{label}] sorryAx leaked!"


def _assert_lean_rejected(res: StrictVerifyResult, label: str) -> None:
    assert not res.ok, f"[{label}] adversarial counterexample MUST be rejected by Lean 4!"


def _compile(src: str, target: str = "cuda", overrides: Optional[Dict[str, Any]] = None):
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    sch = derive_schedule_schema(tp, target=target)
    sd = sch.unpack(sch.default_vector())
    if overrides:
        sd.update(overrides)
    qv = sch.pack(sd)
    sd_run = sch.unpack(qv)
    if overrides:
        for k, v in overrides.items():
            if k not in sd_run:
                sd_run[k] = v
    km = lower_typed_program(tp, target, sd_run, qv)
    code = emit_cuda(km, prog.name) if target == "cuda" else emit_cpu(km, prog.name)
    return prog, tp, km, code


# ---------------------------------------------------------------------------
# Kernel Sources
# ---------------------------------------------------------------------------

GQA_BWD_DQ_SRC = """
bean gqa_bwd_dq(
    Q: bf16[B, Hq, N, D], K: bf16[B, Hkv, M, D], V: bf16[B, Hkv, M, D],
    dO: bf16[B, Hq, N, D], LSE: f32[B, Hq, N], Delta: f32[B, Hq, N],
    scale: f32, gqa_groups: i32, causal: i32
) -> (dQ: bf16[B, Hq, N, D]) {
  par b in 0..B { par hq in 0..Hq { par q in 0..N {
    let dq_vec = tile_fold j in 0..M using SumVec(D) {
      let active = (causal == 0) || (j <= q)
      let hkv = clamp_idx(floordiv(hq, gqa_groups), Hkv)
      let s = contract(Q[b, hq, q, :], K[b, hkv, j, :]^T) * scale
      let dp = contract(dO[b, hq, q, :], V[b, hkv, j, :]^T)
      let p = exp(s - LSE[b, hq, q])
      let ds = p * (dp - Delta[b, hq, q]) * scale
      mask(active, ds * K[b, hkv, j, :], absent)
    }
    par d in 0..D { dQ[b, hq, q, d] := dq_vec[d] }
  } } }
}
"""

GQA_BWD_DKV_SRC = """
bean gqa_bwd_dkv(
    Q: bf16[B, Hq, N, D], K: bf16[B, Hkv, M, D], V: bf16[B, Hkv, M, D],
    dO: bf16[B, Hq, N, D], LSE: f32[B, Hq, N], Delta: f32[B, Hq, N],
    scale: f32, gqa_groups: i32, causal: i32
) -> (dK: bf16[B, Hkv, M, D], dV: bf16[B, Hkv, M, D]) {
  par b in 0..B { par hq in 0..Hq { par j in 0..M {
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
  } } }
}
"""

GEMM_REG_PACK_SILU_SRC = """
bean gemm_reg_pack_silu(X: bf16[M, K], W: bf16[N, K], B: bf16[N], R: bf16[M, N]) -> (Y: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let z = contract(X[m, :], W[n, :]^T) + B[n]
      let s = z / (1.0 + exp(-z))
      Y[m, n] := s + R[m, n]
    }
  }
}
"""

GEMM_NN_BF16 = """
bean gemm_nn_bf16(A: bf16[M, K], B: bf16[K, N]) -> (C: bf16[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[:, n]) } }
}
"""

GEMM_NT_BF16 = """
bean gemm_nt_bf16(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } }
}
"""

GEMM_TN_F32 = """
bean gemm_tn_f32(A: f32[K, M], B: f32[K, N]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[:, m], B[:, n]) } }
}
"""

GEMM_TT_F32 = """
bean gemm_tt_f32(A: f32[K, M], B: f32[N, K]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[:, m], B[n, :]) } }
}
"""

GEMM_3D_TN_F32 = """
bean gemm_3d_tn(A: f32[B, K, M], Bm: f32[B, K, N]) -> (C: f32[B, M, N]) {
  par b in 0..B {
    par m in 0..M {
      par n in 0..N {
        C[b, m, n] := contract(A[b, :, m], Bm[b, :, n])
      }
    }
  }
}
"""

GEMM_4D_TT_F32 = """
bean gemm_4d_tt(A: f32[B, H, K, M], Bm: f32[B, H, N, K]) -> (C: f32[B, H, M, N]) {
  par b in 0..B {
    par h in 0..H {
      par m in 0..M {
        par n in 0..N {
          C[b, h, m, n] := contract(A[b, h, :, m], Bm[b, h, n, :])
        }
      }
    }
  }
}
"""


class TestV04P2StrictLean(unittest.TestCase):
    # =========================================================================
    # Area 1: Multi-Output 2-Contract Register-Resident Attention Backward
    # =========================================================================

    def test_1_p4_bwd_multi_output_positive_and_adversarial(self) -> None:
        base = {
            "p0.tile_q": 64, "f0.tile_chunk": 32, "f0.math_mode": "ieee",
            "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg",
            "f0.head_dim_tile": 64, "f0.kv_buf_mode": "pipe_3slab",
        }
        # 1a. Real lowered gqa_bwd_dq & fused gqa_bwd_dkv from bean_lower.py
        _, _, km_dq, cu_dq = _compile(GQA_BWD_DQ_SRC, "cuda", base)
        _, _, km_dkv, cu_dkv = _compile(GQA_BWD_DKV_SRC, "cuda", {**base, "f0.gqa_group_fold": "on"})
        self.assertFalse(km_dkv.launch.uses_atomic)

        res_dq = verify_p4_bwd_multi_output_strict(
            kernel_name="gqa_bwd_dq",
            outputs=[{"output_tensor": "dQ", "acc_zero_init": True, "has_active_store": True, "is_atomic": False, "mma_chain_tag": "dQ_mma"}],
            score_contracts=[
                {"tag": "S", "lhs_tensor": "Q", "rhs_tensor": "K", "k_dim": "D", "present": True},
                {"tag": "dP", "lhs_tensor": "dO", "rhs_tensor": "V", "k_dim": "D", "present": True},
            ],
            update_contracts=[
                {"tag": "dQ_mma", "lhs_tensor": "dS", "rhs_tensor": "K", "k_dim": "M", "present": True},
            ],
            outer_dim=256, outer_tile=64, grid_x=4,
            gqa_group_folded=False, gqa_group_size=4,
            cuda_code=cu_dq,
        )
        _assert_lean_ok(res_dq, "area1_lowered_gqa_bwd_dq")

        res_dkv_lowered = verify_p4_bwd_multi_output_strict(
            kernel_name="gqa_bwd_dkv",
            outputs=[
                {"output_tensor": "dK", "acc_zero_init": True, "has_active_store": True, "is_atomic": False, "mma_chain_tag": "dK_mma"},
                {"output_tensor": "dV", "acc_zero_init": True, "has_active_store": True, "is_atomic": False, "mma_chain_tag": "dV_mma"},
            ],
            score_contracts=[
                {"tag": "S_T", "lhs_tensor": "K", "rhs_tensor": "Q", "k_dim": "D", "present": True},
                {"tag": "dP_T", "lhs_tensor": "V", "rhs_tensor": "dO", "k_dim": "D", "present": True},
            ],
            update_contracts=[
                {"tag": "dK_mma", "lhs_tensor": "dS_T", "rhs_tensor": "Q", "k_dim": "N", "present": True},
                {"tag": "dV_mma", "lhs_tensor": "P_T", "rhs_tensor": "dO", "k_dim": "N", "present": True},
            ],
            outer_dim=256, outer_tile=64, grid_x=4,
            gqa_group_folded=True, gqa_group_size=4,
            cuda_code=cu_dkv,
        )
        _assert_lean_ok(res_dkv_lowered, "area1_lowered_gqa_bwd_dkv_fused")

        # 1b. Real emitted two-phase fused dK+dV & dQ CUDA from bean_p4_attn_opt.py
        cfg = TwoPhaseAttentionConfig(br=64, bc=64, head_dim=64, dtype="bf16", two_phase_causal=True)
        cu_2p_dkv = emit_two_phase_p4_bwd_dkv_cuda(cfg, "p4_2p_dkv")
        cu_2p_dq = emit_two_phase_p4_bwd_dq_cuda(cfg, "p4_2p_dq")
        dkv_kwargs = dict(
            kernel_name="p4_2p_dkv",
            outputs=[
                {"output_tensor": "dK", "acc_zero_init": True, "has_active_store": True, "is_atomic": False, "mma_chain_tag": "dK_mma"},
                {"output_tensor": "dV", "acc_zero_init": True, "has_active_store": True, "is_atomic": False, "mma_chain_tag": "dV_mma"},
            ],
            score_contracts=[
                {"tag": "S_T", "lhs_tensor": "K", "rhs_tensor": "Q", "k_dim": "D", "present": True},
                {"tag": "dP_T", "lhs_tensor": "V", "rhs_tensor": "dO", "k_dim": "D", "present": True},
            ],
            update_contracts=[
                {"tag": "dK_mma", "lhs_tensor": "dS_T", "rhs_tensor": "Q", "k_dim": "N", "present": True},
                {"tag": "dV_mma", "lhs_tensor": "P_T", "rhs_tensor": "dO", "k_dim": "N", "present": True},
            ],
            outer_dim=512, outer_tile=64, grid_x=8,
            gqa_group_folded=True, gqa_group_size=4,
        )
        _assert_lean_ok(
            verify_p4_bwd_multi_output_strict(**dkv_kwargs, cuda_code=cu_2p_dkv),
            "area1_two_phase_dkv",
        )
        _assert_lean_ok(
            verify_p4_bwd_multi_output_strict(
                kernel_name="p4_2p_dq",
                outputs=[{"output_tensor": "dQ", "acc_zero_init": True, "has_active_store": True, "is_atomic": False, "mma_chain_tag": "dQ_mma"}],
                score_contracts=[
                    {"tag": "S", "lhs_tensor": "Q", "rhs_tensor": "K", "k_dim": "D", "present": True},
                    {"tag": "dP", "lhs_tensor": "dO", "rhs_tensor": "V", "k_dim": "D", "present": True},
                ],
                update_contracts=[{"tag": "dQ_mma", "lhs_tensor": "dS", "rhs_tensor": "K", "k_dim": "M", "present": True}],
                outer_dim=512, outer_tile=64, grid_x=8,
                gqa_group_folded=False, gqa_group_size=4,
                cuda_code=cu_2p_dq,
            ),
            "area1_two_phase_dq",
        )

        # Adversarial 1a: Drop dV output store from emitted CUDA -> MUST reject!
        cu_drop_dv = cu_2p_dkv.replace("dVh[", "// dropped_dVh[")
        _assert_lean_rejected(
            verify_p4_bwd_multi_output_strict(**dkv_kwargs, cuda_code=cu_drop_dv),
            "area1_adv_dropped_dv_store",
        )

        # Adversarial 1b: Duplicate output tensor ("dK", "dK") violates output disjointness -> MUST reject!
        bad_dup = copy.deepcopy(dkv_kwargs)
        bad_dup["outputs"][1]["output_tensor"] = "dK"
        _assert_lean_rejected(
            verify_p4_bwd_multi_output_strict(**bad_dup, cuda_code=cu_2p_dkv),
            "area1_adv_duplicate_output",
        )

        # Adversarial 1c: Drop second contraction dP^T -> MUST reject!
        bad_c2 = copy.deepcopy(dkv_kwargs)
        bad_c2["score_contracts"][1]["present"] = False
        _assert_lean_rejected(
            verify_p4_bwd_multi_output_strict(**bad_c2, cuda_code=cu_2p_dkv),
            "area1_adv_dropped_second_contract",
        )

        # Adversarial 1d: Drop dK accumulator zero-reset -> MUST reject!
        cu_no_reset = cu_2p_dkv.replace("dK_acc[td][0]=0.f;", "// dropped reset;")
        _assert_lean_rejected(
            verify_p4_bwd_multi_output_strict(**dkv_kwargs, cuda_code=cu_no_reset),
            "area1_adv_dropped_acc_reset",
        )

        # Adversarial 1e: Truncated tile grid (grid_x=7 * 64 = 448 < 512) -> MUST reject!
        bad_grid = copy.deepcopy(dkv_kwargs)
        bad_grid["grid_x"] = 7
        _assert_lean_rejected(
            verify_p4_bwd_multi_output_strict(**bad_grid, cuda_code=cu_2p_dkv),
            "area1_adv_truncated_grid",
        )

    # =========================================================================
    # Area 2: `reg_pack` & Vectorised Epilogues
    # =========================================================================

    def test_2_reg_pack_and_vectorised_epilogues_positive_and_adversarial(self) -> None:
        # 2a. Real lowered `reg_pack` BF16 GEMM + bias + SiLU + residual
        prog, _, km, cu = _compile(
            GEMM_REG_PACK_SILU_SRC,
            "cuda",
            {
                "p0.tile_m": 64,
                "p1.tile_n": 64,
                "c0.tile_k": 32,
                "c0.mma_mode": "tc_mma",
                "c0.smem_prec": "native",
                "c0.pipe_stages": 2,
                "c0.swz_B": 2,
                "p0.warps_m": 2,
                "p1.warps_n": 2,
                "p1.epilogue_mode": "reg_pack",
            },
        )
        self.assertIn("bean_pack_bf16x2", cu)

        # Full end-to-end ML Lean verification
        _assert_lean_ok(
            verify_ml_strict(prog, km, cu, kernel_name=prog.name, hw_contract="cuda_sm89"),
            "area2_reg_pack_end_to_end_ml",
        )

        # Dedicated `reg_pack` KIR + Target Lean verification
        _assert_lean_ok(
            verify_reg_pack_epilogue_strict(
                output_tensor="Y",
                pack_dtype="bf16x2",
                lane_mapping=[0, 1],
                vec_width=2,
                store_width_bits=32,
                has_alignment_guard=True,
                has_scalar_tail_fallback=True,
                prog=prog,
                km=km,
                target_code=cu,
                kernel_name=prog.name,
            ),
            "area2_reg_pack_kir_and_target",
        )

        # 2b. FP8 128-bit coalesced vector store (`f8e4m3x16`, 16 lanes)
        _assert_lean_ok(
            verify_reg_pack_epilogue_strict(
                output_tensor="C",
                pack_dtype="f8e4m3x16",
                lane_mapping=list(range(16)),
                vec_width=16,
                store_width_bits=128,
                has_alignment_guard=True,
                has_scalar_tail_fallback=True,
            ),
            "area2_fp8_128bit_vec_epilogue",
        )

        # Adversarial 2a: Swapped lanes `[1, 0]` -> MUST reject!
        _assert_lean_rejected(
            verify_reg_pack_epilogue_strict(
                output_tensor="Y",
                pack_dtype="bf16x2",
                lane_mapping=[1, 0],
                vec_width=2,
                store_width_bits=32,
                has_alignment_guard=True,
                has_scalar_tail_fallback=True,
            ),
            "area2_adv_swapped_lanes",
        )

        # Adversarial 2b: Duplicated lanes `[0, 0]` -> MUST reject!
        _assert_lean_rejected(
            verify_reg_pack_epilogue_strict(
                output_tensor="Y",
                pack_dtype="bf16x2",
                lane_mapping=[0, 0],
                vec_width=2,
                store_width_bits=32,
                has_alignment_guard=True,
                has_scalar_tail_fallback=True,
            ),
            "area2_adv_duplicated_lanes",
        )

        # Adversarial 2c: Dropped scalar tail fallback -> MUST reject!
        _assert_lean_rejected(
            verify_reg_pack_epilogue_strict(
                output_tensor="Y",
                pack_dtype="bf16x2",
                lane_mapping=[0, 1],
                vec_width=2,
                store_width_bits=32,
                has_alignment_guard=True,
                has_scalar_tail_fallback=False,
            ),
            "area2_adv_dropped_tail_flag",
        )

        # Adversarial 2d: Corrupted / swapped packed store & dropped scalar tail in emitted CUDA -> MUST reject!
        fn_pos = cu.find(f"\n{prog.name}(")
        assert fn_pos != -1
        cu_head, cu_tail = cu[:fn_pos], cu[fn_pos:]
        self.assertIn("bean_pack_bf16x2(", cu_tail)
        # Mutate lane order inside bean_pack_bf16x2(lane0, lane1) -> bean_pack_bf16x2(lane1, lane0)
        cu_swap = cu_head + cu_tail.replace(
            "bean_pack_bf16x2(((s_p0_0) + (bean_bf16_to_f32(R[(((u64)(gm_p0) * (u64)(N)) + (u64)(gn0_p0))]))), ((s_p0_1) + (bean_bf16_to_f32(R[(((u64)(gm_p0) * (u64)(N)) + (u64)(gn1_p0))]))))",
            "bean_pack_bf16x2(((s_p0_1) + (bean_bf16_to_f32(R[(((u64)(gm_p0) * (u64)(N)) + (u64)(gn1_p0))]))), ((s_p0_0) + (bean_bf16_to_f32(R[(((u64)(gm_p0) * (u64)(N)) + (u64)(gn0_p0))]))))",
            1,
        )
        self.assertNotEqual(cu_swap, cu)
        _assert_lean_rejected(
            verify_ml_strict(prog, km, cu_swap, kernel_name=prog.name, hw_contract="cuda_sm89"),
            "area2_adv_swapped_cuda_pack_lanes",
        )
        # Drop scalar tail store in emitted CUDA -> MUST reject!
        cu_drop_tail = cu_head + cu_tail.replace(
            "Y[(((u64)(gm_p0) * (u64)(N)) + (u64)(gn1_p0))] = bean_f32_to_bf16(",
            "// dropped tail: ",
            1,
        )
        self.assertNotEqual(cu_drop_tail, cu)
        _assert_lean_rejected(
            verify_ml_strict(prog, km, cu_drop_tail, kernel_name=prog.name, hw_contract="cuda_sm89"),
            "area2_adv_dropped_cuda_tail_store",
        )

    # =========================================================================
    # Area 3: Deterministic Split-K Workspace Pairs & MegaGraph Expansions
    # =========================================================================

    def test_3_splitk_workspace_pairs_positive_and_adversarial(self) -> None:
        gemm_gelu_src = """
bean gemm_bias_gelu(A: bf16[M, K], W: bf16[N, K], Bias: bf16[N]) -> (Y: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let z = contract(A[m, :], W[n, :]^T) + Bias[n]
      Y[m, n] := 0.5 * z * (1.0 + erf(z * 0.70710678))
    }
  }
}
"""
        dw_tile_fold_src = """
bean dw_tf(dY: f32[K, M], X: f32[K, N]) -> (dW: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let acc = tile_fold k in 0..K using Sum {
        dY[k, m] * X[k, n]
      }
      dW[m, n] := acc
    }
  }
}
"""

        def _make_graph(nid: str, src: str, dtype: str, sk: int, with_bias: bool = True) -> MegaGraph:
            bufs = [
                MegaBuffer("A", dtype, ("M", "K"), kind="input"),
                MegaBuffer("W", dtype, ("N", "K"), kind="weight"),
                MegaBuffer("Y", dtype, ("M", "N"), kind="output"),
            ]
            in_b = {"A": BufferBinding("A", 0), "W": BufferBinding("W", 0)}
            if with_bias:
                bufs.append(MegaBuffer("Bias", dtype, ("N",), kind="weight"))
                in_b["Bias"] = BufferBinding("Bias", 0)
            nd = MegaNode(
                node_id=nid,
                op_name=nid,
                bean_source=src,
                sched_overrides={"c0.split_k": sk, "c0.split_k_mode": "workspace"},
                input_bindings=in_b,
                output_bindings={"Y": BufferBinding("Y", 1)},
                dim_bindings={"M": "M", "N": "N", "K": "K"},
            )
            return MegaGraph(name=f"g_{nid}", buffers=bufs, nodes=[nd], edges=[], dim_args=("M", "N", "K"))

        # 3a. Real exact-divisible `reshaped_contract` (K=256, SK=4)
        g_div = _make_graph("proj_div", gemm_gelu_src, "bf16", 4, with_bias=True)
        g_div_exp, recs_div = expand_mega_split_k(g_div, {"M": 32, "N": 64, "K": 256}, return_records=True)
        self.assertEqual(len(recs_div), 1)
        rec_d = recs_div[0]
        self.assertEqual(rec_d.partial_strategy, "reshaped_contract")
        _assert_lean_ok(
            verify_splitk_pair_strict(
                orig_node_id=rec_d.orig_node_id,
                partial_node_id=rec_d.partial_node_id,
                reduce_node_id=rec_d.reduce_node_id,
                workspace_buf=rec_d.workspace_buffer,
                split_k=rec_d.split_k,
                k_dim_value=rec_d.k_value,
                strategy=rec_d.partial_strategy,
                expanded_graph=g_div_exp,
            ),
            "area3_splitk_reshaped_contract",
        )

        # 3b. Real non-divisible `masked_tile_fold` (K=130, SK=4 -> K % SK != 0!)
        g_nd = _make_graph("proj_nd", gemm_gelu_src, "bf16", 4, with_bias=True)
        g_nd_exp, recs_nd = expand_mega_split_k(g_nd, {"M": 32, "N": 64, "K": 130}, return_records=True)
        rec_nd = recs_nd[0]
        self.assertEqual(rec_nd.partial_strategy, "masked_tile_fold")
        _assert_lean_ok(
            verify_splitk_pair_strict(
                orig_node_id=rec_nd.orig_node_id,
                partial_node_id=rec_nd.partial_node_id,
                reduce_node_id=rec_nd.reduce_node_id,
                workspace_buf=rec_nd.workspace_buffer,
                split_k=rec_nd.split_k,
                k_dim_value=rec_nd.k_value,
                strategy=rec_nd.partial_strategy,
                expanded_graph=g_nd_exp,
            ),
            "area3_splitk_masked_tile_fold",
        )

        # 3c. Real non-trailing `tile_fold_sum` (dW training GEMM, K=130, SK=3)
        g_dw = MegaGraph(
            name="g_dw",
            buffers=[
                MegaBuffer("dY", "f32", ("K", "M"), kind="input"),
                MegaBuffer("X", "f32", ("K", "N"), kind="input"),
                MegaBuffer("dW", "f32", ("M", "N"), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="dw0", op_name="dw0", bean_source=dw_tile_fold_src,
                    sched_overrides={"split_k": 3, "split_k_mode": "deterministic"},
                    input_bindings={"dY": BufferBinding("dY", 0), "X": BufferBinding("X", 0)},
                    output_bindings={"dW": BufferBinding("dW", 1)},
                    dim_bindings={"M": "M", "N": "N", "K": "K"},
                )
            ],
            edges=[], dim_args=("M", "N", "K"),
        )
        g_dw_exp, recs_dw = expand_mega_split_k(g_dw, {"M": 16, "N": 16, "K": 130}, return_records=True)
        rec_dw = recs_dw[0]
        self.assertEqual(rec_dw.partial_strategy, "tile_fold_sum")
        _assert_lean_ok(
            verify_splitk_pair_strict(
                orig_node_id=rec_dw.orig_node_id,
                partial_node_id=rec_dw.partial_node_id,
                reduce_node_id=rec_dw.reduce_node_id,
                workspace_buf=rec_dw.workspace_buffer,
                split_k=rec_dw.split_k,
                k_dim_value=rec_dw.k_value,
                strategy=rec_dw.partial_strategy,
                expanded_graph=g_dw_exp,
            ),
            "area3_splitk_tile_fold_sum",
        )

        # Adversarial 3a: Truncated SK (only 3 slices for SK=4) -> MUST reject!
        _assert_lean_rejected(
            verify_splitk_pair_strict(
                orig_node_id=rec_nd.orig_node_id, partial_node_id=rec_nd.partial_node_id,
                reduce_node_id=rec_nd.reduce_node_id, workspace_buf=rec_nd.workspace_buffer,
                split_k=4, k_dim_value=130, strategy="masked_tile_fold",
                slices=[(0, 0, 33), (1, 33, 66), (2, 66, 99)],
            ),
            "area3_adv_truncated_sk",
        )

        # Adversarial 3b: Overlapping K slices -> MUST reject!
        _assert_lean_rejected(
            verify_splitk_pair_strict(
                orig_node_id=rec_nd.orig_node_id, partial_node_id=rec_nd.partial_node_id,
                reduce_node_id=rec_nd.reduce_node_id, workspace_buf=rec_nd.workspace_buffer,
                split_k=4, k_dim_value=130, strategy="masked_tile_fold",
                slices=[(0, 0, 40), (1, 33, 66), (2, 66, 99), (3, 99, 130)],
            ),
            "area3_adv_overlapping_k_slices",
        )

        # Adversarial 3c: Missing partial->reduce dep -> MUST reject!
        _assert_lean_rejected(
            verify_splitk_pair_strict(
                orig_node_id=rec_d.orig_node_id, partial_node_id=rec_d.partial_node_id,
                reduce_node_id=rec_d.reduce_node_id, workspace_buf=rec_d.workspace_buffer,
                split_k=4, k_dim_value=256, strategy="reshaped_contract",
                has_partial_to_reduce_dep=False,
            ),
            "area3_adv_missing_reduce_dep",
        )

        # Adversarial 3d: Corrupted ascending reduction order `[0, 2, 1, 3]` -> MUST reject!
        _assert_lean_rejected(
            verify_splitk_pair_strict(
                orig_node_id=rec_d.orig_node_id, partial_node_id=rec_d.partial_node_id,
                reduce_node_id=rec_d.reduce_node_id, workspace_buf=rec_d.workspace_buffer,
                split_k=4, k_dim_value=256, strategy="reshaped_contract",
                reduce_order=[0, 2, 1, 3],
            ),
            "area3_adv_corrupted_reduce_order",
        )

        # Adversarial 3e: Nonlinear epilogue applied BEFORE reduction (`∑ f(p_s)`) -> MUST reject!
        _assert_lean_rejected(
            verify_splitk_pair_strict(
                orig_node_id=rec_d.orig_node_id, partial_node_id=rec_d.partial_node_id,
                reduce_node_id=rec_d.reduce_node_id, workspace_buf=rec_d.workspace_buffer,
                split_k=4, k_dim_value=256, strategy="reshaped_contract",
                epilogue_stage="pre_reduce",
            ),
            "area3_adv_pre_reduce_epilogue",
        )

    # =========================================================================
    # Area 4: Generalised Transposed Contractions (`NN`/`NT`/`TN`/`TT`, 2D/3D/4D)
    # =========================================================================

    def test_4_generalised_transposed_contracts_positive_and_adversarial(self) -> None:
        # 4a. Full `verify_ml_strict` on real lowered NN, NT, TN, TT (CPU + CUDA FMA + CUDA TC-MMA!)
        p_nn_cpu, _, km_nn_cpu, cpp_nn = _compile(GEMM_NN_BF16, "cpu")
        _assert_lean_ok(verify_ml_strict(p_nn_cpu, km_nn_cpu, cpp_nn, kernel_name=p_nn_cpu.name), "area4_nn_cpu")

        p_nn_fma, _, km_nn_fma, cu_nn_fma = _compile(GEMM_NN_BF16, "cuda", {"c0.mma_mode": "fma"})
        _assert_lean_ok(verify_ml_strict(p_nn_fma, km_nn_fma, cu_nn_fma, kernel_name=p_nn_fma.name), "area4_nn_cuda_fma")

        p_nn_tc, _, km_nn_tc, cu_nn_tc = _compile(
            GEMM_NN_BF16, "cuda",
            {"c0.mma_mode": "tc_mma", "p0.tile_m": 64, "p1.tile_n": 64, "c0.smem_prec": "native"},
        )
        _assert_lean_ok(
            verify_ml_strict(p_nn_tc, km_nn_tc, cu_nn_tc, kernel_name=p_nn_tc.name, hw_contract="cuda_sm89"),
            "area4_nn_cuda_tc",
        )

        p_nt_tc, _, km_nt_tc, cu_nt_tc = _compile(
            GEMM_NT_BF16, "cuda",
            {"c0.mma_mode": "tc_mma", "p0.tile_m": 64, "p1.tile_n": 64, "c0.smem_prec": "native"},
        )
        _assert_lean_ok(
            verify_ml_strict(p_nt_tc, km_nt_tc, cu_nt_tc, kernel_name=p_nt_tc.name, hw_contract="cuda_sm89"),
            "area4_nt_cuda_tc",
        )

        p_tn, _, km_tn, cu_tn = _compile(GEMM_TN_F32, "cuda", {"c0.mma_mode": "fma"})
        _assert_lean_ok(verify_ml_strict(p_tn, km_tn, cu_tn, kernel_name=p_tn.name), "area4_tn_cuda_fma")

        p_tt, _, km_tt, cu_tt = _compile(GEMM_TT_F32, "cuda", {"c0.mma_mode": "fma"})
        _assert_lean_ok(verify_ml_strict(p_tt, km_tt, cu_tt, kernel_name=p_tt.name), "area4_tt_cuda_fma")

        # 4b. 3D & 4D non-trailing `:` slices
        p_3d, _, km_3d, cu_3d = _compile(GEMM_3D_TN_F32, "cuda", {"c0.mma_mode": "fma"})
        _assert_lean_ok(verify_ml_strict(p_3d, km_3d, cu_3d, kernel_name=p_3d.name), "area4_3d_tn_cuda")

        p_4d, _, km_4d, cu_4d = _compile(GEMM_4D_TT_F32, "cuda", {"c0.mma_mode": "fma"})
        _assert_lean_ok(verify_ml_strict(p_4d, km_4d, cu_4d, kernel_name=p_4d.name), "area4_4d_tt_cuda")

        # 4c. Coalesced SMEM transpose bijection + XOR swizzle preservation certificate
        _assert_lean_ok(
            verify_general_contract_strict(
                layout_mode="NN",
                lhs_tensor="A", lhs_shape=["M", "K"], lhs_k_axis=1,
                rhs_tensor="B", rhs_shape=["K", "N"], rhs_k_axis=0,
                k_dim="K", tile_bk=32, tile_bm=64, tile_bn=64, swz_mask=3, swz_chunk_pow2=2,
            ),
            "area4_layout_nn_swizzle",
        )
        _assert_lean_ok(
            verify_general_contract_strict(
                layout_mode="TN",
                lhs_tensor="A", lhs_shape=["B", "H", "K", "M"], lhs_k_axis=2,
                rhs_tensor="Bm", rhs_shape=["B", "H", "K", "N"], rhs_k_axis=2,
                k_dim="K", tile_bk=32, tile_bm=64, tile_bn=64, swz_mask=3, swz_chunk_pow2=2,
            ),
            "area4_layout_4d_tn_swizzle",
        )

        # Adversarial 4a: Transposed-axis swap in KIR (`A[m, k]` when spec requires `A[k, m]`) -> MUST reject!
        # Verify by passing TN spec (`A[:, m]`) against NT KIR (`A[m, :]`) with same shapes `[K, M]`!
        bad_swap_src = """
bean gemm_tn_f32(A: f32[K, M], B: f32[K, N]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[:, m], B[:, n]) } }
}
"""
        # Mutate emitted CUDA load of A from `gk * M + gm` to `gm * K + gk`!
        cu_tn_swapped = cu_tn.replace("((u64)(gk) * (u64)(M)) + (u64)(gm)", "((u64)(gm) * (u64)(K)) + (u64)(gk)")
        if cu_tn_swapped == cu_tn:
            # Fallback: corrupt stride M -> K in A load
            cu_tn_swapped = cu_tn.replace("* (u64)(M))", "* (u64)(K))", 1)
        self.assertNotEqual(cu_tn_swapped, cu_tn)
        _assert_lean_rejected(
            verify_ml_strict(parse_bean_source(bad_swap_src), km_tn, cu_tn_swapped, kernel_name="gemm_tn_f32"),
            "area4_adv_cuda_axis_swap",
        )

        # Adversarial 4b: Emitted axis swap (`lhs_emitted_k_axis=1` when spec `lhs_k_axis=0`) -> MUST reject!
        _assert_lean_rejected(
            verify_general_contract_strict(
                layout_mode="TN",
                lhs_tensor="A", lhs_shape=["K", "M"], lhs_k_axis=0, lhs_emitted_k_axis=1,
                rhs_tensor="B", rhs_shape=["K", "N"], rhs_k_axis=0,
                k_dim="K",
            ),
            "area4_adv_emitted_axis_swap",
        )

        # Adversarial 4c: Mismatched contraction stride (`lhs_k_stride_dims=["N"]` instead of `["M"]`) -> MUST reject!
        _assert_lean_rejected(
            verify_general_contract_strict(
                layout_mode="TN",
                lhs_tensor="A", lhs_shape=["K", "M"], lhs_k_axis=0, lhs_k_stride_dims=["N"],
                rhs_tensor="B", rhs_shape=["K", "N"], rhs_k_axis=0,
                k_dim="K",
            ),
            "area4_adv_mismatched_stride",
        )

        # Adversarial 4d: Invalid XOR swizzle mask exceeding chunk width -> MUST reject!
        _assert_lean_rejected(
            verify_general_contract_strict(
                layout_mode="NN",
                lhs_tensor="A", lhs_shape=["M", "K"], lhs_k_axis=1,
                rhs_tensor="B", rhs_shape=["K", "N"], rhs_k_axis=0,
                k_dim="K", swz_mask=8, swz_chunk_pow2=2,
            ),
            "area4_adv_bad_xor_swizzle",
        )

    # =========================================================================
    # Area 5: Two-Phase Causal Attention, Tiled PairBias & Compact 2D SMEM Handoff
    # =========================================================================

    def test_5_twophase_pairbias_compact2d_positive_and_adversarial(self) -> None:
        # 5a. Real TwoPhaseTilePlan from bean_p4_attn_opt.py (Forward/dQ kv_inner + Backward dK+dV q_inner)
        # Square causal
        plan_sq = derive_two_phase_kv_plan(128, 64, 256, 256, 64, causal=True, causal_offset=0)
        _assert_lean_ok(
            verify_two_phase_plan_strict(plan_sq, 256, 256, causal=True, causal_offset=0, outer_tile=64),
            "area5_twophase_kv_square_causal",
        )

        # Rectangular decode offset (M=300, N=128, offset=M-N=172, non-divisible tail!)
        plan_rect = derive_two_phase_kv_plan(64, 64, 128, 300, 64, causal=True, causal_offset=172)
        _assert_lean_ok(
            verify_two_phase_plan_strict(plan_rect, 128, 300, causal=True, causal_offset=172, outer_tile=64),
            "area5_twophase_kv_rect_tail",
        )

        # Sliding window + attention sinks
        plan_ws = derive_two_phase_kv_plan(192, 64, 320, 320, 32, causal=True, window_size=96, sinks=16)
        _assert_lean_ok(
            verify_two_phase_plan_strict(plan_ws, 320, 320, causal=True, window_size=96, sinks=16, outer_tile=64),
            "area5_twophase_kv_window_sinks",
        )

        # Custom mask disables mask-free interior promotion while still skipping dead suffix
        plan_cm = derive_two_phase_kv_plan(64, 64, 256, 256, 64, causal=True, has_custom_mask=True)
        _assert_lean_ok(
            verify_two_phase_plan_strict(plan_cm, 256, 256, causal=True, has_custom_mask=True, outer_tile=64),
            "area5_twophase_kv_custom_mask",
        )

        # Dual Backward dK+dV (`q_inner`) with causal + sliding window + sinks + non-divisible tail
        plan_dkv = derive_two_phase_q_plan_for_dkv(64, 64, 300, 300, 64, causal=True, window_size=128, sinks=16)
        _assert_lean_ok(
            verify_two_phase_plan_strict(plan_dkv, 300, 300, causal=True, window_size=128, sinks=16, outer_tile=64),
            "area5_twophase_q_dkv_window_sinks",
        )

        # Adversarial 5a: Skip an active tile -> MUST reject!
        bad_skip = replace(plan_sq, phases=(TwoPhaseInterval(0, 2, is_masked=False, label="interior_unmasked"),))
        _assert_lean_rejected(
            verify_two_phase_plan_strict(bad_skip, 256, 256, causal=True, outer_tile=64),
            "area5_adv_skip_active_tile",
        )

        # Adversarial 5b: Double-visit a tile -> MUST reject!
        bad_dup = replace(plan_sq, phases=(
            TwoPhaseInterval(0, 2, is_masked=False, label="interior_unmasked"),
            TwoPhaseInterval(1, 3, is_masked=True, label="boundary_masked"),
        ))
        _assert_lean_rejected(
            verify_two_phase_plan_strict(bad_dup, 256, 256, causal=True, outer_tile=64),
            "area5_adv_double_visit_tile",
        )

        # Adversarial 5c: Mark causal-diagonal tile as mask-free interior -> MUST reject!
        bad_diag = replace(plan_sq, phases=(TwoPhaseInterval(0, 3, is_masked=False, label="interior_unmasked"),))
        _assert_lean_rejected(
            verify_two_phase_plan_strict(bad_diag, 256, 256, causal=True, outer_tile=64),
            "area5_adv_diag_unmasked",
        )

        # Adversarial 5d: Mark custom-mask tile as mask-free interior -> MUST reject!
        bad_cm = replace(plan_cm, phases=(
            TwoPhaseInterval(0, 1, is_masked=False, label="interior_unmasked"),
            TwoPhaseInterval(1, 2, is_masked=True, label="boundary_masked"),
        ))
        _assert_lean_rejected(
            verify_two_phase_plan_strict(bad_cm, 256, 256, causal=True, has_custom_mask=True, outer_tile=64),
            "area5_adv_custom_mask_unmasked",
        )

        # 5b. Tiled PairBias broadcast strides: 4D, 3D shared-head, 2D shared-BH
        B, H, N, M = 2, 8, 64, 128
        _assert_lean_ok(
            verify_pair_bias_strides_strict(B=B, H=H, N=N, M=M, stride_b=H*N*M, stride_h=N*M, stride_q=M, stride_k=1),
            "area5_pairbias_4d",
        )
        _assert_lean_ok(
            verify_pair_bias_strides_strict(B=B, H=H, N=N, M=M, stride_b=N*M, stride_h=0, stride_q=M, stride_k=1, shared_head=True),
            "area5_pairbias_3d_shared_head",
        )
        _assert_lean_ok(
            verify_pair_bias_strides_strict(B=B, H=H, N=N, M=M, stride_b=0, stride_h=0, stride_q=M, stride_k=1, shared_batch=True, shared_head=True),
            "area5_pairbias_2d_shared_bh",
        )
        # Adversarial 5e: Corrupted head stride when shared_head=True -> MUST reject!
        _assert_lean_rejected(
            verify_pair_bias_strides_strict(B=B, H=H, N=N, M=M, stride_b=N*M, stride_h=N*M, stride_q=M, stride_k=1, shared_head=True),
            "area5_adv_pairbias_bad_head_stride",
        )

        # 5c. Compact 2D SMEM handoff bijection & multi-slice non-overlap
        _assert_lean_ok(
            verify_compact_2d_handoff_strict([
                {
                    "buffer_name": "gate_out", "tile_rows": 16, "tile_cols": 8,
                    "packed_w_elems": 8, "row_stride_elems": 4096, "elem_bytes": 2,
                    "slice_offset": 8192, "slice_bytes": 256, "max_smem_bytes": 49152,
                },
                {
                    "buffer_name": "up_out", "tile_rows": 16, "tile_cols": 8,
                    "packed_w_elems": 8, "row_stride_elems": 4096, "elem_bytes": 2,
                    "slice_offset": 8448, "slice_bytes": 256, "max_smem_bytes": 49152,
                },
            ]),
            "area5_compact2d_dual_slices",
        )
        # Adversarial 5f: Undersized packed_w < BN -> MUST reject!
        _assert_lean_rejected(
            verify_compact_2d_handoff_strict([
                {
                    "buffer_name": "gate_out", "tile_rows": 16, "tile_cols": 8,
                    "packed_w_elems": 4, "row_stride_elems": 4096, "elem_bytes": 2,
                    "slice_offset": 8192, "slice_bytes": 256, "max_smem_bytes": 49152,
                }
            ]),
            "area5_adv_compact2d_undersized_packed_w",
        )
        # Adversarial 5g: Overlapping packed sub-tiles in SMEM -> MUST reject!
        _assert_lean_rejected(
            verify_compact_2d_handoff_strict([
                {
                    "buffer_name": "gate_out", "tile_rows": 16, "tile_cols": 8,
                    "packed_w_elems": 8, "row_stride_elems": 4096, "elem_bytes": 2,
                    "slice_offset": 8192, "slice_bytes": 256, "max_smem_bytes": 49152,
                },
                {
                    "buffer_name": "up_out", "tile_rows": 16, "tile_cols": 8,
                    "packed_w_elems": 8, "row_stride_elems": 4096, "elem_bytes": 2,
                    "slice_offset": 8320, "slice_bytes": 256, "max_smem_bytes": 49152,
                },
            ]),
            "area5_adv_compact2d_overlap",
        )

    # =========================================================================
    # Area 6: FP8 Operations under Explicit Numerical Contracts (`FP8Contract`)
    # =========================================================================

    def test_6_fp8_contracts_positive_and_adversarial(self) -> None:
        # 6a. Real emitted CUDA from bean_fp8_tc.py across formats, granularities, and SM arches!
        cfg_e4e4 = FP8GemmConfig(
            a_format="e4m3", b_format="e4m3", scale_granularity="tensor",
            epilogue_mode="fp8_e4m3_static", BM=64, BN=64, BK=64, warps_m=2, warps_n=2,
        )
        c_e4e4 = FP8NumericalContract(a_format="e4m3", b_format="e4m3", out_dtype="e4m3", scale_granularity="tensor")
        cu_e4e4 = emit_fp8_gemm_cuda(cfg_e4e4, "fp8_gemm_e4e4")
        _assert_lean_ok(
            verify_fp8_contract_strict(
                fmt_a=c_e4e4.a_format, fmt_b=c_e4e4.b_format, granularity=c_e4e4.scale_granularity,
                target_sm_arch=89, uses_native_m16n8k32=True, has_portable_lut_fallback=True,
                rounding=c_e4e4.rounding, saturate=c_e4e4.saturate, accum_dtype=c_e4e4.acc_dtype,
                invalid_scale_policy=c_e4e4.invalid_scale_policy, k_block_size=c_e4e4.block_k,
                m_dim=256, n_dim=256, k_dim=256, cuda_code=cu_e4e4,
            ),
            "area6_fp8_e4e4_sm89_tensor",
        )

        # DeepSeek-style block_1x128 e4m3 x e5m2 on sm_89
        cfg_blk = FP8GemmConfig(
            a_format="e4m3", b_format="e5m2", scale_granularity="block_1x128",
            epilogue_mode="f32", BM=64, BN=64, BK=128, warps_m=2, warps_n=2,
        )
        cu_blk = emit_fp8_gemm_cuda(cfg_blk, "fp8_gemm_e4e5_blk")
        _assert_lean_ok(
            verify_fp8_contract_strict(
                fmt_a="e4m3", fmt_b="e5m2", granularity="block_1x128",
                target_sm_arch=89, uses_native_m16n8k32=True, has_portable_lut_fallback=True,
                k_block_size=128, m_dim=256, n_dim=256, k_dim=384, cuda_code=cu_blk,
            ),
            "area6_fp8_e4e5_sm89_block1x128",
        )

        # Portable LUT fallback allowed on <sm_89 (`sm_86`, uses_native_m16n8k32=False)
        _assert_lean_ok(
            verify_fp8_contract_strict(
                fmt_a="e4m3", fmt_b="e4m3", granularity="block_128x128",
                target_sm_arch=86, uses_native_m16n8k32=False, has_portable_lut_fallback=True,
                k_block_size=128, m_dim=256, n_dim=256, k_dim=256, cuda_code=cu_e4e4,
            ),
            "area6_fp8_sm86_portable_lut",
        )

        # Adversarial 6a: `m16n8k32` claimed on `sm_86` (<sm_89) -> MUST reject!
        _assert_lean_rejected(
            verify_fp8_contract_strict(
                fmt_a="e4m3", fmt_b="e4m3", granularity="tensor",
                target_sm_arch=86, uses_native_m16n8k32=True, has_portable_lut_fallback=True,
                cuda_code=cu_e4e4,
            ),
            "area6_adv_m16n8k32_on_sm86",
        )

        # Adversarial 6b: `<sm_89` without portable LUT fallback -> MUST reject!
        _assert_lean_rejected(
            verify_fp8_contract_strict(
                fmt_a="e4m3", fmt_b="e4m3", granularity="tensor",
                target_sm_arch=80, uses_native_m16n8k32=False, has_portable_lut_fallback=False,
            ),
            "area6_adv_no_lut_on_sm80",
        )

        # Adversarial 6c: Silent invalid-scale clamping policy -> MUST reject!
        _assert_lean_rejected(
            verify_fp8_contract_strict(
                fmt_a="e4m3", fmt_b="e4m3", granularity="tensor",
                target_sm_arch=89, uses_native_m16n8k32=True,
                invalid_scale_policy="silent_clamp", cuda_code=cu_e4e4,
            ),
            "area6_adv_silent_clamp_policy",
        )

        # Adversarial 6d: Injected silent scale clamp (`fmaxf(scale_a, 1e-6f)`) in emitted CUDA -> MUST reject!
        cu_clamped = cu_e4e4 + "\n// injected: float sa = fmaxf(scale_a, 1e-6f);\n"
        _assert_lean_rejected(
            verify_fp8_contract_strict(
                fmt_a="e4m3", fmt_b="e4m3", granularity="tensor",
                target_sm_arch=89, uses_native_m16n8k32=True,
                cuda_code=cu_clamped,
            ),
            "area6_adv_emitted_silent_scale_clamp",
        )

        # Adversarial 6e: Emitted PTX dtype pair mismatch (`e4m3.e5m2` when contract says `e4m3.e4m3`) -> MUST reject!
        cu_bad_pair = cu_e4e4.replace(".f32.e4m3.e4m3.f32", ".f32.e4m3.e5m2.f32")
        self.assertNotEqual(cu_bad_pair, cu_e4e4)
        _assert_lean_rejected(
            verify_fp8_contract_strict(
                fmt_a="e4m3", fmt_b="e4m3", granularity="tensor",
                target_sm_arch=89, uses_native_m16n8k32=True,
                cuda_code=cu_bad_pair,
            ),
            "area6_adv_ptx_dtype_pair_mismatch",
        )

        # Adversarial 6f: Non-FP32 accumulation (`f16`) -> MUST reject!
        _assert_lean_rejected(
            verify_fp8_contract_strict(
                fmt_a="e4m3", fmt_b="e4m3", granularity="tensor",
                target_sm_arch=89, uses_native_m16n8k32=True,
                accum_dtype="f16", cuda_code=cu_e4e4,
            ),
            "area6_adv_non_f32_accum",
        )

        # Adversarial 6g: Misaligned block_1x128 (`k_block_size=64`) -> MUST reject!
        _assert_lean_rejected(
            verify_fp8_contract_strict(
                fmt_a="e4m3", fmt_b="e5m2", granularity="block_1x128",
                target_sm_arch=89, uses_native_m16n8k32=True,
                k_block_size=64, cuda_code=cu_blk,
            ),
            "area6_adv_bad_block_size",
        )

        # Adversarial 6h: FP8 under `FPContract.strictExact` -> MUST reject!
        _assert_lean_rejected(
            verify_fp8_contract_strict(
                fmt_a="e4m3", fmt_b="e4m3", granularity="tensor",
                target_sm_arch=89, uses_native_m16n8k32=True,
                fp_contract="exact", cuda_code=cu_e4e4,
            ),
            "area6_adv_fp8_under_strict_exact",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
