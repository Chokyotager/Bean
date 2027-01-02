#!/usr/bin/env python3
"""Adversarial Audit Tests for P0-4: Cross-Program Equivalence Soundness
(Reduction Transform Soundness + FP_REFINEMENT Cancellation/Overflow Hardening + Exceptional Values)."""

from __future__ import annotations

import math
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_equiv as eq
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def test_p0_4a_reduction_transform_soundness_and_forged_cert_rejection() -> None:
    """Verify that Lean's hardened `validateMLEquivCert` REJECTS forged reduction hops
    (wrong scalar, wrong inner op, wrong fold count) that previously slipped past
    the weak `checkFoldsAndContracts` + `chainHasNoRedTransform` escape hatch!"""
    # 1. Legitimate sumScalePullout under REAL_ALGEBRAIC -> PROVED!
    ref_scale = """
bean scale_out(A: f32[M, K], S: f32[M]) -> (Y: f32[M]) {
    par m in 0..M {
        let tot = tile_fold k in 0..K using Sum {
            A[m, k]
        }
        Y[m] := S[m] * tot
    }
}
"""
    cand_scale = """
bean scale_in(A: f32[M, K], S: f32[M]) -> (Y: f32[M]) {
    par m in 0..M {
        let tot = tile_fold k in 0..K using Sum {
            S[m] * A[m, k]
        }
        Y[m] := tot
    }
}
"""
    res_ok = eq.prove_equivalence(ref_scale, cand_scale, eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert res_ok.ok, f"Expected valid sumScalePullout to verify under REAL_ALGEBRAIC: {res_ok.error}"
    assert set(res_ok.axioms) <= ALLOWED_LEAN_AXIOMS

    # Must be REJECTED under BITWISE_IEEE, IEEE_FINITE, AND FP_REFINEMENT!
    for bad_model in (eq.ArithmeticModel.BITWISE_IEEE, eq.ArithmeticModel.IEEE_FINITE, eq.ArithmeticModel.FP_REFINEMENT):
        assump = eq._default_assumptions_for_model(bad_model)
        if bad_model == eq.ArithmeticModel.FP_REFINEMENT:
            assump = eq.EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=True, max_rel_err_ulp=100)
        res_bad = eq.prove_equivalence(ref_scale, cand_scale, bad_model, assump)
        assert not res_bad.ok, f"sumScalePullout MUST be rejected under {bad_model.value}!"

    # 2. Adversarial forged Lean certificate: `2.0 * sum_k A[m, k]` vs `sum_k (999.0 * A[m, k])`!
    # Previously `checkFoldsAndContracts` ONLY checked both had a Sum fold over K!
    # Now Lean MUST prove `validateMLEquivCert forgedScaleCert = false`!
    bad_ref = """
bean bad_s_ref(A: f32[M, K]) -> (Y: f32[M]) {
    par m in 0..M {
        let tot = tile_fold k in 0..K using Sum { A[m, k] }
        Y[m] := 2.0 * tot
    }
}
"""
    bad_cand = """
bean bad_s_cand(A: f32[M, K]) -> (Y: f32[M]) {
    par m in 0..M {
        let tot = tile_fold k in 0..K using Sum { 999.0 * A[m, k] }
        Y[m] := tot
    }
}
"""
    # Also adversarial forged `sumSplitFuse`: `sum_k (A[m,k] * B[m,k])` vs `(sum_k A[m,k]) + (sum_k B[m,k])`!
    bad_mul_sum = """
bean bad_f_ref(A: f32[M, K], B: f32[M, K]) -> (Y: f32[M]) {
    par m in 0..M {
        let tot = tile_fold k in 0..K using Sum { A[m, k] * B[m, k] }
        Y[m] := tot
    }
}
"""
    bad_add_split = """
bean bad_f_cand(A: f32[M, K], B: f32[M, K]) -> (Y: f32[M]) {
    par m in 0..M {
        let s1 = tile_fold k in 0..K using Sum { A[m, k] }
        let s2 = tile_fold k in 0..K using Sum { B[m, k] }
        Y[m] := s1 + s2
    }
}
"""
    nr1, nc1 = eq._normalize_input(bad_ref), eq._normalize_input(bad_cand)
    nr2, nc2 = eq._normalize_input(bad_mul_sum), eq._normalize_input(bad_add_split)

    lean_adv = "\n".join([
        "import Bean.Verified.EquivCert",
        "open Bean.Verified",
        "open Bean.Verified.EquivCert",
        "",
        "def advAssump : EquivAssumptions := { noNaNOrInf := true, noSignedZeroObs := true }",
        "def forgedScaleCert : MLEquivCertificate := {",
        "  model := .realAlgebraic, relation := .mathematicalReal, assumptions := advAssump,",
        f"  refSrc := {nr1.lean_src},",
        f"  candSrc := {nc1.lean_src},",
        '  chain := .last { mechanism := .reductionTransform, storeProofs := [], foldProofs := [], redTransform := some (.sumScalePullout "K") }',
        "}",
        "theorem forged_scale_rejected : validateMLEquivCert forgedScaleCert = false := by decide",
        "",
        "def forgedSplitCert : MLEquivCertificate := {",
        "  model := .realAlgebraic, relation := .mathematicalReal, assumptions := advAssump,",
        f"  refSrc := {nr2.lean_src},",
        f"  candSrc := {nc2.lean_src},",
        '  chain := .last { mechanism := .reductionTransform, storeProofs := [], foldProofs := [], redTransform := some (.sumSplitFuse "K") }',
        "}",
        "theorem forged_split_rejected : validateMLEquivCert forgedSplitCert = false := by decide",
    ]) + "\n"

    pr = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        cwd=str(ROOT / "lean"),
        input=lean_adv,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert pr.returncode == 0, f"Lean forged reduction rejection failed:\n{pr.stderr}\n{pr.stdout}"
    print("  [PASS] P0-4a Reduction transform soundness: valid sumScalePullout proved, forged scale/split certs REJECTED in Lean!")


def test_p0_4b_fp_refinement_cancellation_overflow_and_exact_bounds() -> None:
    """Verify concrete IEEE-754 catastrophic cancellation & overflow counterexamples
    AND confirm `FP_REFINEMENT` rejects unbounded-ULP rewrites (`addAssoc`, `distrib`, `expAdd`)
    while continuing to certify cancellation-free conditional rewrites (`rsqrt` vs `1/sqrt`)."""
    # 1. Concrete IEEE-754 float32 catastrophic cancellation counterexample for addAssoc:
    a, b, c = _f32(1e8), _f32(-1e8), _f32(1.0)
    lhs = _f32(_f32(a + b) + c)   # (1e8 + (-1e8)) + 1.0 = 1.0
    rhs = _f32(a + _f32(b + c))   # 1e8 + ((-1e8) + 1.0) = 0.0 -> 100% relative error (unbounded ULP!)
    assert lhs == 1.0 and rhs == 0.0

    ref_assoc = """
bean assoc_l(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := (A[i] + B[i]) + C[i] }
}
"""
    cand_assoc = """
bean assoc_r(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := A[i] + (B[i] + C[i]) }
}
"""
    fp_loose = eq.EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=True, max_rel_err_ulp=100)
    res_assoc_fp = eq.prove_equivalence(ref_assoc, cand_assoc, eq.ArithmeticModel.FP_REFINEMENT, fp_loose)
    assert not res_assoc_fp.ok, "addAssoc has UNBOUNDED IEEE-754 cancellation error and MUST be rejected under FP_REFINEMENT!"
    # Under exact REAL_ALGEBRAIC, addAssoc IS valid!
    assert eq.prove_equivalence(ref_assoc, cand_assoc, eq.ArithmeticModel.REAL_ALGEBRAIC).ok

    # 2. Invalid distributivity under FP_REFINEMENT (catastrophic cancellation / overflow!)
    ref_dist = """
bean d_l(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := A[i] * (B[i] + C[i]) }
}
"""
    cand_dist = """
bean d_r(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := (A[i] * B[i]) + (A[i] * C[i]) }
}
"""
    res_dist_fp = eq.prove_equivalence(ref_dist, cand_dist, eq.ArithmeticModel.FP_REFINEMENT, fp_loose)
    assert not res_dist_fp.ok, "Distributivity has unbounded IEEE-754 cancellation error and MUST be rejected under FP_REFINEMENT!"

    # 3. Overflow/underflow divergence in `exp(A + B)` vs `exp(A) * exp(B)` (A=100, B=-100 -> exp(0)=1 vs inf*0=NaN!)
    ref_exp = """
bean e_l(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := exp(A[i] + B[i]) }
}
"""
    cand_exp = """
bean e_r(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := exp(A[i]) * exp(B[i]) }
}
"""
    res_exp_fp = eq.prove_equivalence(ref_exp, cand_exp, eq.ArithmeticModel.FP_REFINEMENT, fp_loose)
    assert not res_exp_fp.ok, "exp(A+B) vs exp(A)*exp(B) diverges on overflow/underflow and MUST be rejected under FP_REFINEMENT!"
    assert eq.prove_equivalence(ref_exp, cand_exp, eq.ArithmeticModel.REAL_ALGEBRAIC).ok

    # 4. Cancellation-free conditional FP_REFINEMENT (`rsqrt` vs `1/sqrt`) succeeds with budget >= 4, fails with budget 1!
    ref_rms = """
bean r_rms(X: f32[N], V: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := X[i] * rsqrt(V[i] + 0.00001) }
}
"""
    cand_rms = """
bean c_rms(X: f32[N], V: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := X[i] / sqrt(V[i] + 0.00001) }
}
"""
    res_rms_ok = eq.prove_equivalence(
        ref_rms, cand_rms, eq.ArithmeticModel.FP_REFINEMENT,
        eq.EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=True, max_rel_err_ulp=8),
    )
    assert res_rms_ok.ok and res_rms_ok.certificate is not None and res_rms_ok.certificate.proven_error_ulp == 4
    res_rms_tight = eq.prove_equivalence(
        ref_rms, cand_rms, eq.ArithmeticModel.FP_REFINEMENT,
        eq.EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=True, max_rel_err_ulp=1),
    )
    assert not res_rms_tight.ok

    # 5. Exceptional value (signed zero `-0.0 + 0.0 = +0.0`) & altered assumptions
    ref_z = "bean rz(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] + 0.0 } }"
    cand_z = "bean cz(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] } }"
    assert not eq.prove_equivalence(ref_z, cand_z, eq.ArithmeticModel.BITWISE_IEEE).ok
    assert not eq.prove_equivalence(
        ref_z, cand_z, eq.ArithmeticModel.IEEE_FINITE,
        eq.EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=False),
    ).ok
    assert eq.prove_equivalence(
        ref_z, cand_z, eq.ArithmeticModel.IEEE_FINITE,
        eq.EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=True),
    ).ok

    print("  [PASS] P0-4b FP_REFINEMENT rejects cancellation/overflow (addAssoc, distrib, expAdd) + certifies cancellation-free rsqrt + signed-zero guards")


def main() -> int:
    print("=== Bean v0.6 Audit P0-4: Cross-Program Equivalence Soundness ===")
    test_p0_4a_reduction_transform_soundness_and_forged_cert_rejection()
    test_p0_4b_fp_refinement_cancellation_overflow_and_exact_bounds()
    print("=== ALL P0-4 EQUIVALENCE SOUNDNESS AUDIT TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
