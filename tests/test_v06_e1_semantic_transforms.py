#!/usr/bin/env python3
"""Tests for Bean v0.6 Expansion Part 1 — Proof-Producing Semantic Transformations."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_cost as cost
import bean_equiv as eq
import bean_transform as tr
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


def test_01_arithmetic_model_gating_and_enumeration() -> None:
    prog = """
bean dist_demo(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := A[i] * (B[i] + C[i])
    }
}
"""
    # Under BITWISE_IEEE: left_expand and commute_mul MUST NOT be enumerated!
    bt_list = tr.enumerate_transformations(prog, tr.TransformContract(arithmetic_model=eq.ArithmeticModel.BITWISE_IEEE))
    bt_kinds = {t.kind for t in bt_list}
    assert "left_expand" not in bt_kinds, "BITWISE_IEEE must NEVER allow algebraic expansion!"
    assert "commute_mul" not in bt_kinds, "BITWISE_IEEE must NEVER allow FP commutation!"
    assert "let_introduce" in bt_kinds, "BITWISE_IEEE SHOULD allow pure intermediate variable introduction!"

    # Under IEEE_FINITE: commutation allowed, expansion still FORBIDDEN!
    fin_list = tr.enumerate_transformations(prog, tr.TransformContract(arithmetic_model=eq.ArithmeticModel.IEEE_FINITE))
    fin_kinds = {t.kind for t in fin_list}
    assert "commute_mul" in fin_kinds and "commute_add" in fin_kinds
    assert "left_expand" not in fin_kinds, "IEEE_FINITE must NEVER allow distributivity!"

    # Under REAL_ALGEBRAIC: left_expand IS enumerated (even though cost-increasing!)
    real_list = tr.enumerate_transformations(prog, tr.TransformContract(arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC))
    real_kinds = {t.kind for t in real_list}
    assert "left_expand" in real_kinds
    # If allow_cost_increasing=False, left_expand is filtered out
    no_inc = tr.enumerate_transformations(
        prog, tr.TransformContract(arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC, allow_cost_increasing=False)
    )
    assert "left_expand" not in {t.kind for t in no_inc}
    print(f"  [PASS] Arithmetic-model gating (BITWISE={sorted(bt_kinds)}, IEEE_FINITE={len(fin_kinds)} kinds, REAL={len(real_kinds)} kinds)")


def test_02_certified_non_monotone_cost_chain_up_then_down() -> None:
    """Demonstrate a genuine multi-step Lean-4-certified transformation chain that MUST pass
    through a STRICTLY MORE EXPENSIVE intermediate representation before achieving a
    STRICTLY CHEAPER final computation:
      Start  : `(A[i] * (X[i] + Z[i])) + (A[i] * W[i])`          [4*N ops]
      Step 1 : `left_expand` (COST-INCREASING!)
            -> `((A[i] * X[i]) + (A[i] * Z[i])) + (A[i] * W[i])` [5*N ops — MORE expensive!]
      Step 2 : `reassoc_add_lr`
            -> `(A[i] * X[i]) + ((A[i] * Z[i]) + (A[i] * W[i]))` [5*N ops]
      Step 3 : `left_factor` (inner)
            -> `(A[i] * X[i]) + (A[i] * (Z[i] + W[i]))`          [4*N ops]
      Step 4 : `left_factor` (outer, COST-DECREASING!)
            -> `A[i] * (X[i] + (Z[i] + W[i]))`                   [3*N ops — cheaper than start & peak!]
    AND certify the composed end-to-end equivalence AND strict cost reduction (`3*N < 4*N`) in Lean 4!
    """
    start_src = """
bean non_mono_start(A: f32[N], X: f32[N], Z: f32[N], W: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := (A[i] * (X[i] + Z[i])) + (A[i] * W[i])
    }
}
"""
    contract = tr.TransformContract(arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC)
    cur = start_src
    steps = []
    for target_kind in ("left_expand", "reassoc_add_lr", "left_factor", "left_factor"):
        cands = [t for t in tr.enumerate_transformations(cur, contract) if t.kind == target_kind]
        assert cands, f"Expected transformation {target_kind!r} to be enumerated on:\n{cur}"
        chosen = cands[0]
        steps.append(chosen)
        cur = tr.apply_transformation(cur, chosen, contract=contract, certify=False).program

    composed = tr.compose_transformations(steps, name="expand_reassoc_double_factor")
    res = tr.apply_composed_transformation(start_src, composed, contract=contract, certify=True)
    assert res.equiv_result is not None and res.equiv_result.ok, f"Composed Lean proof failed: {res.equiv_result}"
    assert res.certificate is not None
    assert set(res.equiv_result.axioms) <= ALLOWED_LEAN_AXIOMS

    # Verify cost trajectory went UP (4*N -> 5*N) then DOWN (5*N -> 4*N -> 3*N)!
    traj = [c.total_arith_ops.eval({"N": 1}) for c in res.step_costs]
    assert traj == [4, 5, 5, 4, 3], f"Expected non-monotone cost trajectory [4, 5, 5, 4, 3], got {traj}"

    # Independent certificate verification + Lean strict cost reduction (3*N < 4*N)!
    ver = tr.verify_transformation(start_src, res.program, res.certificate)
    assert ver.ok
    cost_cert = cost.certify_cost_reduction_lean(start_src, res.program, eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert cost_cert.ok and cost_cert.cost_comparison.ref_total_ops == "4*N" and cost_cert.cost_comparison.cand_total_ops == "3*N"
    print(f"  [PASS] Certified non-monotone transformation chain: op trajectory {traj}*N (4*N -> 5*N peak -> 3*N), Lean-checked!")


def test_03_cse_loop_interchange_fuse_distribute_reduction_and_seeded_sampling() -> None:
    # 1. CSE extract & let_eliminate round-trip (BITWISE_IEEE safe!)
    cse_src = """
bean cse_prog(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
    par i in 0..N {
        Z[i] := (X[i] * Y[i]) + (X[i] * Y[i])
    }
}
"""
    bt_contract = tr.TransformContract(arithmetic_model=eq.ArithmeticModel.BITWISE_IEEE)
    cse_t = [t for t in tr.enumerate_transformations(cse_src, bt_contract) if t.kind == "cse_extract"][0]
    r_cse = tr.apply_transformation(cse_src, cse_t, contract=bt_contract, certify=True)
    assert r_cse.equiv_result is not None and r_cse.equiv_result.ok
    assert r_cse.cost_after.total_arith_ops.eval({"N": 1}) < r_cse.cost_before.total_arith_ops.eval({"N": 1})

    # Reverse via let_eliminate!
    elim_t = [t for t in tr.enumerate_transformations(r_cse.program, bt_contract) if t.kind == "let_eliminate"][0]
    r_back = tr.apply_transformation(r_cse.program, elim_t, contract=bt_contract, certify=True)
    assert r_back.equiv_result is not None and r_back.equiv_result.ok

    # 2. Parallel loop interchange (BITWISE_IEEE safe!)
    nest_src = """
bean par2(A: f32[M, N]) -> (B: f32[M, N]) {
    par m in 0..M {
        par n in 0..N {
            B[m, n] := A[m, n] * 2.0
        }
    }
}
"""
    ic_t = [t for t in tr.enumerate_transformations(nest_src, bt_contract) if t.kind == "par_interchange"][0]
    r_ic = tr.apply_transformation(nest_src, ic_t, contract=bt_contract, certify=True)
    assert r_ic.equiv_result is not None and r_ic.equiv_result.ok

    # 3. Parallel loop fusion & distribution (BITWISE_IEEE safe!)
    two_par = """
bean two_par(X: f32[N], Y: f32[N]) -> (A: f32[N], B: f32[N]) {
    par i in 0..N { A[i] := X[i] + 1.0 }
    par i in 0..N { B[i] := Y[i] * 2.0 }
}
"""
    fuse_t = [t for t in tr.enumerate_transformations(two_par, bt_contract) if t.kind == "par_fuse"][0]
    r_fuse = tr.apply_transformation(two_par, fuse_t, contract=bt_contract, certify=True)
    assert r_fuse.equiv_result is not None and r_fuse.equiv_result.ok
    dist_t = [t for t in tr.enumerate_transformations(r_fuse.program, bt_contract) if t.kind == "par_distribute"][0]
    r_dist = tr.apply_transformation(r_fuse.program, dist_t, contract=bt_contract, certify=True)
    assert r_dist.equiv_result is not None and r_dist.equiv_result.ok

    # 4. Reduction scale push-in (cost-increasing) -> pull-out (cost-decreasing), Lean certified!
    red_src = """
bean red_s(A: f32[M, K], S: f32[M]) -> (Y: f32[M]) {
    par m in 0..M {
        let tot = tile_fold k in 0..K using Sum { A[m, k] }
        Y[m] := S[m] * tot
    }
}
"""
    real_c = tr.TransformContract(arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC)
    push_t = [t for t in tr.enumerate_transformations(red_src, real_c) if t.kind == "reduction_scale_pushin"][0]
    r_push = tr.apply_transformation(red_src, push_t, contract=real_c, certify=True)
    assert r_push.equiv_result is not None and r_push.equiv_result.ok
    pull_t = [t for t in tr.enumerate_transformations(r_push.program, real_c) if t.kind == "reduction_scale_pullout"][0]
    r_pull = tr.apply_transformation(r_push.program, pull_t, contract=real_c, certify=True)
    assert r_pull.equiv_result is not None and r_pull.equiv_result.ok

    # 5. Deterministic seeded sampling
    s1 = tr.sample_equivalent_mutation(cse_src, real_c, seed=42, certify=True)
    s2 = tr.sample_equivalent_mutation(cse_src, real_c, seed=42, certify=True)
    assert s1 is not None and s2 is not None
    assert s1.bean_source == s2.bean_source
    assert s1.equiv_result is not None and s1.equiv_result.ok
    print("  [PASS] CSE/let, loop interchange/fuse/distribute, reduction pushin/pullout, and deterministic seeded sampling")


def main() -> int:
    print("=== Bean v0.6 Expansion Part 1: Proof-Producing Semantic Transformations ===")
    test_01_arithmetic_model_gating_and_enumeration()
    test_02_certified_non_monotone_cost_chain_up_then_down()
    test_03_cse_loop_interchange_fuse_distribute_reduction_and_seeded_sampling()
    print("=== ALL PART 1 SEMANTIC TRANSFORMATION TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
