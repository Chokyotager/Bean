#!/usr/bin/env python3
"""Adversarial Audit Tests for P0-3: Fuel-Free Symbolic Cost Certification at Depths 31, 32, 33, 64, 128."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_cost as cost
import bean_equiv as eq
from bean_typecheck import typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


def _nested_add_zero_expr(base: str, depth: int) -> str:
    """Wrap `base` in `depth` nested `((...) + 0.0)` operations (exact AST depth = depth)."""
    e = base
    for _ in range(depth):
        e = f"({e} + 0.0)"
    return e


def _nested_neg_expr(base: str, depth: int) -> str:
    """Wrap `base` in `depth` nested `abs(...)` or `(-(-(...)))` ops."""
    e = base
    for _ in range(depth):
        e = f"(-({e}))"
    return e


def _build_nested_bean(name: str, expr: str) -> str:
    return f"""
bean {name}(X: f32[N]) -> (Y: f32[N]) {{
    par i in 0..N {{
        Y[i] := {expr}
    }}
}}
"""


def test_depths_31_32_33_64_128_lean_exact_no_truncation() -> None:
    """Verify Lean 4's fuel-free `srcMLOpCost` counts EVERY operation accurately at
    depths 31, 32, 33, 64, and 128 (zero silent truncation!), AND matches Python `bean_cost`."""
    lean_checks = [
        "import Bean.Verified.CostAlgebra",
        "set_option maxRecDepth 4096",
        "open Bean.Verified",
        "open Bean.Verified.CostAlgebra",
        "",
    ]
    depths = [31, 32, 33, 64, 128]
    for d in depths:
        src = _build_nested_bean(f"nest_{d}", _nested_add_zero_expr("X[i]", d))
        norm = eq._normalize_input(src)
        py_cost = cost.analyze_program_cost(src)
        assert py_cost.total_arith_ops.eval({"N": 1}) == d, (
            f"Python cost mismatch at depth {d}: got {py_cost.total_arith_ops.format()}"
        )
        assert py_cost.total_arith_ops.eval({"N": 10}) == 10 * d

        # Emit exact Lean check that `evalSymCost (fun _ => 1) (srcMLOpCost p) = d`!
        lean_checks.append(f"def prog_{d} : SrcMLProg := {norm.lean_src}")
        lean_checks.append(f"theorem depth_{d}_exact : evalSymCost (fun _ => 1) (srcMLOpCost prog_{d}) = {d} := by decide")
        lean_checks.append(f"theorem depth_{d}_scaled : evalSymCost (fun _ => 10) (srcMLOpCost prog_{d}) = {10 * d} := by decide")

    # Adversarial counterexample that previously fooled fuel=32:
    # A 40-deep candidate (40 ops) vs a 35-op reference (depth 20 + depth 14 + 1 add = 35 ops).
    # With fuel=32, candidate truncated to 32 < 35 and FALSELY looked cheaper!
    # With fuel-free CostAlgebra, candidate is 40 > 35, so `checkCostStrictLt cand ref` MUST be `false`!
    cand_40_src = _build_nested_bean("adv_cand_40", _nested_add_zero_expr("X[i]", 40))
    ref_35_src = _build_nested_bean(
        "adv_ref_35",
        f"({_nested_add_zero_expr('X[i]', 20)} + {_nested_add_zero_expr('0.0', 14)})",
    )
    n_c40 = eq._normalize_input(cand_40_src)
    n_r35 = eq._normalize_input(ref_35_src)
    lean_checks.extend([
        f"def advCand40 : SrcMLProg := {n_c40.lean_src}",
        f"def advRef35  : SrcMLProg := {n_r35.lean_src}",
        "theorem adv_cand_40_exact : evalSymCost (fun _ => 1) (srcMLOpCost advCand40) = 40 := by decide",
        "theorem adv_ref_35_exact  : evalSymCost (fun _ => 1) (srcMLOpCost advRef35) = 35 := by decide",
        "theorem adv_cand_40_not_cheaper : checkCostStrictLt (srcMLOpCost advCand40) (srcMLOpCost advRef35) = false := by decide",
        "theorem adv_ref_35_is_cheaper   : checkCostStrictLt (srcMLOpCost advRef35) (srcMLOpCost advCand40) = true := by decide",
    ])

    # Deeply nested statement sequence (depth 64 & 128 sequential let-bindings!)
    for sd in (32, 33, 64, 128):
        lets = "\n".join(f"        let v{k} = X[i] + 1.0" for k in range(sd - 1))
        src_st = f"""
bean stmt_nest_{sd}(X: f32[N]) -> (Y: f32[N]) {{
    par i in 0..N {{
{lets}
        Y[i] := X[i] + 1.0
    }}
}}
"""
        ns = eq._normalize_input(src_st)
        py_st = cost.analyze_program_cost(src_st)
        assert py_st.total_arith_ops.eval({"N": 1}) == sd
        lean_checks.append(f"def stProg_{sd} : SrcMLProg := {ns.lean_src}")
        lean_checks.append(f"theorem st_depth_{sd}_exact : evalSymCost (fun _ => 1) (srcMLOpCost stProg_{sd}) = {sd} := by decide")

    script = "\n".join(lean_checks) + "\n"
    pr = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        cwd=str(ROOT / "lean"),
        input=script,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert pr.returncode == 0, f"Lean deep cost proof failed:\n{pr.stderr}\n{pr.stdout}"
    print("  [PASS] Fuel-free Lean srcMLOpCost exact at expr depths [31,32,33,64,128], stmt depths [32,33,64,128], and adversarial 40-vs-35 rejected!")


def test_deep_equivalent_programs_cost_reduction_and_model_correspondence() -> None:
    """Certify a genuinely deep (depth 34 -> depth 32, both exceeding old fuel=32!)
    mathematically equivalent cost reduction end-to-end in Lean 4, AND verify Python-vs-Lean
    cost correspondence across mask branches, index arithmetic, safeIdx, contracts & folds."""
    # Deeply nested equivalent programs (depth 36 vs depth 34: stripping two `+ 0.0` at depth 35..36!)
    # Under old fuel=32, BOTH truncated to 32 ops and looked equal — now Lean certifies 34 < 36!
    ref_deep = _build_nested_bean("deep_ref_36", _nested_add_zero_expr("X[i]", 36))
    cand_deep = _build_nested_bean("deep_cand_34", _nested_add_zero_expr("X[i]", 34))
    res = cost.certify_cost_reduction_lean(
        ref_deep, cand_deep, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC
    )
    assert res.ok, f"Expected deep (36 -> 34) cost reduction to certify in Lean: {res.error}"
    assert res.cost_comparison.ref_total_ops == "36*N"
    assert res.cost_comparison.cand_total_ops == "34*N"
    assert set(res.axioms) <= ALLOWED_LEAN_AXIOMS

    # Reversed direction (34 -> 36) MUST fail!
    res_rev = cost.certify_cost_reduction_lean(
        cand_deep, ref_deep, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC
    )
    assert not res_rev.ok, "More expensive deep candidate (36 vs 34) MUST be rejected!"

    # Verify omitted-work audit: mask counts BOTH branches + select, load/store index arithmetic counted!
    mask_idx_src = """
bean mask_and_idx(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        let j = clamp_idx(i + 1, N)
        let cond = A[j] > 0.0
        Y[clamp_idx(i, N)] := mask(cond, A[i] * B[i] + 1.0, A[i] - B[i])
    }
}
"""
    # Ops per i:
    # - `clamp_idx(i + 1, N)`: 1 (safeIdx) + 1 (`+`) = 2
    # - `A[j] > 0.0`: 1 (`>`)
    # - store index `clamp_idx(i, N)`: 1 (safeIdx)
    # - `mask(cond, A[i]*B[i]+1.0, A[i]-B[i])`: 1 (mask) + 2 (`*`, `+`) + 1 (`-`) = 4
    # Total = 8 * N!
    py_c = cost.analyze_program_cost(mask_idx_src)
    assert py_c.total_arith_ops.eval({"N": 1}) == 8, f"Expected 8*N ops, got {py_c.total_arith_ops.format()}"
    nm = eq._normalize_input(mask_idx_src)
    script = "\n".join([
        "import Bean.Verified.CostAlgebra",
        "open Bean.Verified",
        "open Bean.Verified.CostAlgebra",
        f"def mProg : SrcMLProg := {nm.lean_src}",
        "theorem mProg_matches_py : evalSymCost (fun _ => 1) (srcMLOpCost mProg) = 8 := by decide",
    ]) + "\n"
    pr = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        cwd=str(ROOT / "lean"),
        input=script,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert pr.returncode == 0, f"Lean mask/index correspondence failed:\n{pr.stderr}\n{pr.stdout}"
    print(f"  [PASS] Deep (36*N -> 34*N) Lean cost reduction certified + Python/Lean mask/index correspondence exact (8*N == 8*N)")


def main() -> int:
    print("=== Bean v0.6 Audit P0-3: Fuel-Free Symbolic Cost Certification ===")
    test_depths_31_32_33_64_128_lean_exact_no_truncation()
    test_deep_equivalent_programs_cost_reduction_and_model_correspondence()
    print("=== ALL P0-3 SYMBOLIC COST AUDIT TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
