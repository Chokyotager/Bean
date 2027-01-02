#!/usr/bin/env python3
"""Tests for Bean v0.6 Part 4 — Symbolic Computational Cost Algebra & Lean Cost Certificates."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_cost as cost
import bean_equiv as eq
import bean_sparse as sp
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


def test_symcost_polynomial_algebra_and_dominance() -> None:
    M = cost.SymCost.var("M")
    N = cost.SymCost.var("N")
    K = cost.SymCost.var("K")

    dense_flops = (M * N * K).scale(2)
    sparse_flops = (M * N * cost.SymCost.var("NB_ACT")).scale(32)
    assert dense_flops.format() == "2*K*M*N"
    assert sparse_flops.format() == "32*M*N*NB_ACT"

    # Evaluate concretely at 75% sparsity (K=128, NB_ACT=2 blocks of 16 -> 32 active)
    d = {"M": 64, "N": 64, "K": 128, "NB_ACT": 2}
    assert dense_flops.eval(d) == 2 * 64 * 64 * 128
    assert sparse_flops.eval(d) == 32 * 64 * 64 * 2
    assert sparse_flops.eval(d) < dense_flops.eval(d)

    # Symbolic universal dominance for all positive dims
    e1 = N.scale(2)
    e2 = N.scale(3)
    assert e1.dominates_lt(e2)
    assert e1.dominates_le(e2)
    assert not e2.dominates_lt(e1)
    assert e1.dominates_le(e1)
    assert not e1.dominates_lt(e1)
    print("  [PASS] SymCost polynomial algebra and symbolic dominance")


def test_abstract_logical_cost_layers_and_parallel_critical_path() -> None:
    src = """
bean parallel_eltwise(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        let a = A[i]
        let b = B[i]
        let s = exp(a) + a * b
        Y[i] := s / (b + 1.0)
    }
}
"""
    rep = cost.analyze_program_cost(
        src,
        sparsity_density_bounds=(0.1, 0.25, 1.0),
        offline_prep_ops=cost.SymCost.var("N").scale(10),
        packed_bytes_override={"A": 0.5},  # 4-bit packed input A
    )
    assert rep.layer == cost.CostLayer.ABSTRACT_LOGICAL
    assert rep.fp_special.format() == "N"
    assert rep.fp_mul.format() == "N"
    assert rep.fp_add_sub.format() == "2*N"
    assert rep.fp_div.format() == "N"
    assert rep.total_fp_ops.format() == "5*N"
    # Parallel loop critical path is O(1) independent of N!
    assert rep.critical_path_ops.eval({"N": 10000}) == rep.critical_path_ops.eval({"N": 1})
    assert rep.total_fp_ops.eval({"N": 1024}) == 5120
    # Packed storage bytes reflect 0.5 byte/elem for A + 4 for B + 4 for Y = 8.5*N
    assert rep.packed_storage_bytes.eval({"N": 100}) == 850.0
    # Data-dependent bounds [lower, expected, upper]
    assert rep.work_bounds is not None
    lo, ex, hi = rep.work_bounds.eval({"N": 100})
    assert lo < ex < hi
    # Offline preparation amortization strictly decreases as num_uses grows
    am1 = rep.amortized_ops(1).eval({"N": 100})
    am100 = rep.amortized_ops(100).eval({"N": 100})
    assert am100 < am1
    print(f"  [PASS] Abstract logical cost: total_fp={rep.total_fp_ops.format()}, crit={rep.critical_path_ops.format()}, am1={am1} -> am100={am100}")


def test_sparsity_dependent_complexity_and_lowered_ir_layer() -> None:
    dense_src = """
bean dense_gemm(A: f16[M, K], B: f16[K, N]) -> (C: f32[M, N]) {
    par m in 0..M {
        par n in 0..N {
            C[m, n] := contract(A[m, :], B[:, n])
        }
    }
}
"""
    sparse_src = sp.build_dynamic_block_sparse_gemm_bean(block_size=16, dtype="bf16")

    c_dense = cost.analyze_program_cost(dense_src)
    c_sparse = cost.analyze_program_cost(sparse_src)
    assert c_dense.layer == cost.CostLayer.ABSTRACT_LOGICAL
    assert c_sparse.layer == cost.CostLayer.ABSTRACT_LOGICAL

    # Evaluate at M=64, N=64, K=128, NB_ACT=2 (75% block-sparse: 2 of 8 blocks of 16 active)
    d = {"M": 64, "N": 64, "K": 128, "NB_ACT": 2}
    dense_fp = c_dense.total_fp_ops.eval(d)
    sparse_fp = c_sparse.total_fp_ops.eval(d)
    assert dense_fp == 2 * 64 * 64 * 128
    # Sparse FP ops scale with K_ACT * 16 (not K!)
    assert sparse_fp < dense_fp * 0.35, f"Expected sparse FP {sparse_fp} << dense FP {dense_fp}"

    # Lowered IR layer check on a concrete lowered KernelModule
    tp = typecheck_program(ast.parse_bean_source(dense_src))
    target = "cuda"
    sc = derive_schedule_schema(tp, target)
    sched = sc.unpack(sc.default_vector())
    km = lower_typed_program(tp, target, sched, [])
    c_low = cost.analyze_lowered_cost(km)
    assert c_low.layer == cost.CostLayer.LOWERED_IR
    assert c_low.layer != c_dense.layer
    assert c_low.total_fp_ops.eval({}) > 0
    print(f"  [PASS] Sparsity-dependent cost (sparse={sparse_fp} vs dense={dense_fp}) & LOWERED_IR layer")


def test_lean_certified_cost_reduction_positive_and_negative() -> None:
    # Positive 1: Distributive factoring A[i]*X[i] + A[i]*Z[i] (3*N ops) -> A[i]*(X[i] + Z[i]) (2*N ops)
    ref_dist = """
bean dist_ref(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := (A[i] * X[i]) + (A[i] * Z[i])
    }
}
"""
    cand_fact = """
bean dist_fact(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := A[i] * (X[i] + Z[i])
    }
}
"""
    res = cost.certify_cost_reduction_lean(
        ref_dist,
        cand_fact,
        arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC,
    )
    assert res.ok, f"Expected Lean cost reduction certificate to pass: {res.error}"
    assert res.cost_comparison.cand_strictly_cheaper_symbolically
    assert set(res.axioms) <= ALLOWED_LEAN_AXIOMS
    assert res.cost_comparison.ref_total_ops == "3*N"
    assert res.cost_comparison.cand_total_ops == "2*N"

    # Positive 2: Identity elimination (X[i] + 0.0) * 1.0 + Y[i] -> X[i] + Y[i]
    ref_id = """
bean id_ref(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
    par i in 0..N {
        Z[i] := ((X[i] + 0.0) * 1.0) + Y[i]
    }
}
"""
    cand_id = """
bean id_opt(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
    par i in 0..N {
        Z[i] := X[i] + Y[i]
    }
}
"""
    res2 = cost.certify_cost_reduction_lean(
        ref_id,
        cand_id,
        arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC,
    )
    assert res2.ok, f"Expected identity-elim cost reduction to pass: {res2.error}"
    assert set(res2.axioms) <= ALLOWED_LEAN_AXIOMS

    # Negative 1: Reversed direction (cand is MORE expensive than ref) -> Lean MUST reject!
    res_rev = cost.certify_cost_reduction_lean(
        cand_fact,
        ref_dist,
        arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC,
    )
    assert not res_rev.ok, "Reversed direction (more expensive candidate) MUST be rejected by Lean!"
    assert not res_rev.cost_comparison.cand_strictly_cheaper_symbolically

    # Negative 2: Cheaper but mathematically INEQUIVALENT program -> MUST reject!
    cand_wrong = """
bean dist_wrong(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := A[i] * X[i]
    }
}
"""
    res_wrong = cost.certify_cost_reduction_lean(
        ref_dist,
        cand_wrong,
        arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC,
    )
    assert not res_wrong.ok, "Inequivalent cheaper program MUST be rejected!"

    # Negative 3: Equivalent with EQUAL cost (commutativity) -> NOT strictly cheaper -> MUST reject!
    ref_eq = """
bean comm_a(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := A[i] + B[i]
    }
}
"""
    cand_eq = """
bean comm_b(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := B[i] + A[i]
    }
}
"""
    res_eq = cost.certify_cost_reduction_lean(
        ref_eq,
        cand_eq,
        arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC,
    )
    assert not res_eq.ok, "Equal-cost equivalent program MUST fail strict cost reduction!"
    assert res_eq.cost_comparison.cand_le_symbolically
    assert not res_eq.cost_comparison.cand_strictly_cheaper_symbolically
    print(f"  [PASS] Lean 4 joint Equiv + Strict Cost Reduction certificates (positive & negative), axioms={res.axioms}")


def main() -> int:
    print("=== Bean v0.6 Part 4: Symbolic Computational Cost Algebra ===")
    test_symcost_polynomial_algebra_and_dominance()
    test_abstract_logical_cost_layers_and_parallel_critical_path()
    test_sparsity_dependent_complexity_and_lowered_ir_layer()
    test_lean_certified_cost_reduction_positive_and_negative()
    print("=== ALL PART 4 COST ALGEBRA TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
