#!/usr/bin/env python3
"""Minimal working example: P2 formal cross-program semantic equivalence certification.

Demonstrates:
  1. Untrusted proof-producing e-graph discovery + Lean 4 machine-checked
     certification for nontrivially different Bean computations (SiLU expansion
     and RMSNorm `rsqrt` vs `1/sqrt` with explicit FP refinement ULP bound).
  2. Independent certificate re-verification from serialized JSON.
  3. Sound rejection of invalid IEEE-754 reassociation (`DISPROVED`).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import bean_equiv as eq

SILU_REF = """
bean silu_ref(X: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := X[i] * sigmoid(X[i])
    }
}
"""

SILU_CAND = """
bean silu_cand(X: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := X[i] / (1.0 + exp(-X[i]))
    }
}
"""

RMS_REF = """
bean rms_ref(X: f32[N], V: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := X[i] * rsqrt(V[i] + 0.00001)
    }
}
"""

RMS_CAND = """
bean rms_cand(X: f32[N], V: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := X[i] / sqrt(V[i] + 0.00001)
    }
}
"""

REASSOC_L = """
bean reassoc_l(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := (A[i] + B[i]) + C[i] }
}
"""

REASSOC_R = """
bean reassoc_r(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := A[i] + (B[i] + C[i]) }
}
"""


def main() -> int:
    # 1. Prove SiLU equivalence under REAL_ALGEBRAIC and independently re-verify JSON cert
    res_silu = eq.prove_equivalence(SILU_REF, SILU_CAND, eq.ArithmeticModel.REAL_ALGEBRAIC)
    print(
        f"[SiLU REAL_ALGEBRAIC] status={res_silu.status.value} verified={res_silu.verified} "
        f"mechanism={res_silu.mechanism.value if res_silu.mechanism else None} axioms={res_silu.axioms}"
    )
    assert res_silu.ok and res_silu.certificate is not None
    recheck = eq.verify_equivalence_certificate(SILU_REF, SILU_CAND, res_silu.certificate.to_json())
    print(f"[SiLU JSON recheck]   status={recheck.status.value} verified={recheck.verified}")
    assert recheck.ok

    # 2. Prove RMSNorm rsqrt vs 1/sqrt under FP_REFINEMENT with explicit ULP budget
    assump = eq.EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=True, max_rel_err_ulp=8)
    res_rms = eq.prove_equivalence(RMS_REF, RMS_CAND, eq.ArithmeticModel.FP_REFINEMENT, assump)
    print(
        f"[RMS FP_REFINEMENT]   status={res_rms.status.value} relation={res_rms.relation_kind.value} "
        f"proven_ulp={res_rms.certificate.proven_error_ulp if res_rms.certificate else None}"
    )
    assert res_rms.ok

    # 3. Soundly reject invalid IEEE-754 reassociation under BITWISE_IEEE
    res_bad = eq.prove_equivalence(REASSOC_L, REASSOC_R, eq.ArithmeticModel.BITWISE_IEEE)
    print(
        f"[IEEE Reassoc]        status={res_bad.status.value} verified={res_bad.verified} "
        f"counterexample={res_bad.counterexample.kind if res_bad.counterexample else None}"
    )
    assert res_bad.status == eq.EquivalenceStatus.DISPROVED and not res_bad.verified
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
