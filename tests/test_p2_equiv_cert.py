#!/usr/bin/env python3
"""P2 Formal Cross-Program Semantic Equivalence Certification Test Suite.

Exercises BOTH:
  - Genuine Lean-4-checked positive equivalence certificates across every mechanism
    (canonical identity, alpha/schedule invariance, algebraic rewrite sequences,
    proof-producing equality saturation, operator fusion/decomposition via MegaGraph
    and .cbean, index/layout + CuTeLayout transforms, reduction transforms,
    transitive certificate composition, FP refinement ULP bounds, and stateful Alg).
  - Adversarial negative tests (missing terms, incorrect reductions, invalid IEEE
    reassociation, exceptional values, invalid indexing, corrupted certificates,
    forged proof steps with recomputed digests, altered assumptions, certificate
    replay, structural/empirical relation rejection, and UNKNOWN vs DISPROVED vs
    UNSUPPORTED separation).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_equiv as eq
from bean_cbean import (
    CBeanCapsule,
    CapsuleDagSpec,
    CapsuleIOSig,
    CapsuleStage,
)
from bean_gbean import GBeanFile
from bean_mega_ir import BufferBinding, MegaBuffer, MegaExternNode, MegaGraph, MegaNode
from bean_verify_strict import ALLOWED_LEAN_AXIOMS, _run_lean_certificate


def _assert_proved(res: eq.EquivalenceResult, expected_rel: eq.RelationKind | None = None) -> eq.EquivalenceCertificate:
    assert res.status == eq.EquivalenceStatus.PROVED, f"Expected PROVED, got {res.status}: {res.error}"
    assert res.verified is True, f"Expected verified=True, got error={res.error}"
    assert res.ok is True
    assert res.certificate is not None
    assert set(res.axioms).issubset(ALLOWED_LEAN_AXIOMS), f"Unexpected axioms: {res.axioms}"
    if expected_rel is not None:
        assert res.relation_kind == expected_rel
    return res.certificate


# ---------------------------------------------------------------------------
# 1. Positive Tests — All Progressive Proof Mechanisms
# ---------------------------------------------------------------------------

def test_01_canonical_identity_and_alpha_schedule():
    ref = """
    bean vec_add(A: f32[N], B: f32[N]) -> (C: f32[N]) {
        par i in 0..N {
            C[i] := A[i] + B[i]
        }
    }
    """
    # Identical canonical AST
    res_id = eq.prove_equivalence(ref, ref, eq.ArithmeticModel.BITWISE_IEEE)
    cert_id = _assert_proved(res_id, eq.RelationKind.BITWISE_FP_EQUIVALENCE)
    assert res_id.mechanism == eq.ProofMechanism.CANONICAL_IDENTITY
    # JSON round-trip + independent re-verification
    re_id = eq.verify_equivalence_certificate(ref, ref, cert_id.to_json())
    _assert_proved(re_id, eq.RelationKind.BITWISE_FP_EQUIVALENCE)

    # Alpha-renamed loop variable + let decomposition (still bitwise identical!)
    cand_alpha = """
    bean vec_add_v2(A: f32[N], B: f32[N]) -> (C: f32[N]) {
        par idx in 0..N {
            let a = A[idx]
            let b = B[idx]
            C[idx] := a + b
        }
    }
    """
    res_a = eq.prove_equivalence(ref, cand_alpha, eq.ArithmeticModel.BITWISE_IEEE)
    cert_a = _assert_proved(res_a, eq.RelationKind.BITWISE_FP_EQUIVALENCE)
    assert res_a.mechanism == eq.ProofMechanism.ALPHA_SCHEDULE
    re_a = eq.verify_equivalence_certificate(ref, cand_alpha, cert_a)
    _assert_proved(re_a, eq.RelationKind.BITWISE_FP_EQUIVALENCE)
    print("[PASS] test_01_canonical_identity_and_alpha_schedule")


def test_02_nontrivial_algebraic_and_egraph_equivalences():
    # (a) Distributivity / factoring: A*X + A*Z <-> A*(X + Z)
    ref_dist = """
    bean ax_plus_az(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
        par i in 0..N {
            Y[i] := A[i] * X[i] + A[i] * Z[i]
        }
    }
    """
    cand_dist = """
    bean a_times_xz(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
        par i in 0..N {
            Y[i] := A[i] * (X[i] + Z[i])
        }
    }
    """
    res_d = eq.prove_equivalence(ref_dist, cand_dist, eq.ArithmeticModel.REAL_ALGEBRAIC)
    cert_d = _assert_proved(res_d, eq.RelationKind.MATHEMATICAL_EQUIVALENCE)
    _assert_proved(eq.verify_equivalence_certificate(ref_dist, cand_dist, cert_d))

    # (b) SiLU <-> explicit sigmoid expansion: X * sigmoid(X) <-> X / (1.0 + exp(-X))
    # Requires multi-step proof-producing e-graph (sigmoidExpand + mulInvToDiv)!
    ref_silu = """
    bean silu_builtin(X: f32[N]) -> (Y: f32[N]) {
        par i in 0..N {
            Y[i] := X[i] * sigmoid(X[i])
        }
    }
    """
    cand_silu = """
    bean silu_expanded(X: f32[N]) -> (Y: f32[N]) {
        par i in 0..N {
            Y[i] := X[i] / (1.0 + exp(-X[i]))
        }
    }
    """
    res_s = eq.prove_equivalence(ref_silu, cand_silu, eq.ArithmeticModel.REAL_ALGEBRAIC)
    cert_s = _assert_proved(res_s, eq.RelationKind.MATHEMATICAL_EQUIVALENCE)
    assert res_s.mechanism == eq.ProofMechanism.EQUALITY_SATURATION
    _assert_proved(eq.verify_equivalence_certificate(ref_silu, cand_silu, cert_s))

    # (c) RMSNorm rsqrt vs 1/sqrt under BOTH REAL_ALGEBRAIC and FP_REFINEMENT (explicit ULP bound!)
    ref_rms = """
    bean rms_rsqrt(X: f32[N], V: f32[N]) -> (Y: f32[N]) {
        par i in 0..N {
            Y[i] := X[i] * rsqrt(V[i] + 0.00001)
        }
    }
    """
    cand_rms = """
    bean rms_div_sqrt(X: f32[N], V: f32[N]) -> (Y: f32[N]) {
        par i in 0..N {
            Y[i] := X[i] / sqrt(V[i] + 0.00001)
        }
    }
    """
    res_r_real = eq.prove_equivalence(ref_rms, cand_rms, eq.ArithmeticModel.REAL_ALGEBRAIC)
    _assert_proved(res_r_real, eq.RelationKind.MATHEMATICAL_EQUIVALENCE)

    fp_assump = eq.EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=True, max_rel_err_ulp=8)
    res_r_fp = eq.prove_equivalence(ref_rms, cand_rms, eq.ArithmeticModel.FP_REFINEMENT, fp_assump)
    cert_r_fp = _assert_proved(res_r_fp, eq.RelationKind.FP_REFINEMENT_BOUNDED)
    assert 0 < cert_r_fp.proven_error_ulp <= 8
    _assert_proved(eq.verify_equivalence_certificate(ref_rms, cand_rms, cert_r_fp), eq.RelationKind.FP_REFINEMENT_BOUNDED)

    # (d) Exponential law: exp(A[i] + B[i]) <-> exp(A[i]) * exp(B[i])
    ref_exp = """
    bean exp_sum(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := exp(A[i] + B[i]) }
    }
    """
    cand_exp = """
    bean exp_prod(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := exp(A[i]) * exp(B[i]) }
    }
    """
    res_e = eq.prove_equivalence(ref_exp, cand_exp, eq.ArithmeticModel.REAL_ALGEBRAIC)
    _assert_proved(res_e, eq.RelationKind.MATHEMATICAL_EQUIVALENCE)
    print("[PASS] test_02_nontrivial_algebraic_and_egraph_equivalences")


def test_03_operator_fusion_megagraph_and_cbean():
    stage1_src = """
    bean scale_x(X: f32[N], W: f32[N]) -> (T: f32[N]) {
        par i in 0..N { T[i] := X[i] * W[i] }
    }
    """
    stage2_src = """
    bean add_bias(T: f32[N], B: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := T[i] + B[i] }
    }
    """
    fused_src = """
    bean fused_affine(X: f32[N], W: f32[N], B: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := B[i] + W[i] * X[i] }
    }
    """
    # (a) MegaGraph 2-stage pipeline <-> fused kernel (with commuted ops!)
    mg = MegaGraph(
        name="two_stage_affine",
        buffers=[
            MegaBuffer("X", "f32", ("N",), kind="input"),
            MegaBuffer("W", "f32", ("N",), kind="input"),
            MegaBuffer("B", "f32", ("N",), kind="input"),
            MegaBuffer("T", "f32", ("N",), kind="scratch"),
            MegaBuffer("Y", "f32", ("N",), kind="output"),
        ],
        nodes=[
            MegaNode(
                node_id="s1",
                op_name="scale_x",
                bean_source=stage1_src,
                input_bindings={"X": BufferBinding("X"), "W": BufferBinding("W")},
                output_bindings={"T": BufferBinding("T")},
            ),
            MegaNode(
                node_id="s2",
                op_name="add_bias",
                bean_source=stage2_src,
                input_bindings={"T": BufferBinding("T"), "B": BufferBinding("B")},
                output_bindings={"Y": BufferBinding("Y")},
            ),
        ],
        dim_args=("N",),
    )
    res_mg = eq.prove_equivalence(mg, fused_src, eq.ArithmeticModel.REAL_ALGEBRAIC)
    cert_mg = _assert_proved(res_mg, eq.RelationKind.MATHEMATICAL_EQUIVALENCE)
    assert res_mg.mechanism == eq.ProofMechanism.FUSION_DECOMPOSITION
    _assert_proved(eq.verify_equivalence_certificate(mg, fused_src, cert_mg))

    # (b) CBeanCapsule 2-stage operator capsule <-> fused kernel
    cap = CBeanCapsule(
        name="affine_cap",
        io_sig=CapsuleIOSig(
            inputs=(
                ast.Param("X", "f32", ["N"], is_output=False),
                ast.Param("W", "f32", ["N"], is_output=False),
                ast.Param("B", "f32", ["N"], is_output=False),
            ),
            outputs=(ast.Param("Y", "f32", ["N"], is_output=True),),
        ),
        state_sig=(),
        fwd_dag=CapsuleDagSpec(
            name="fwd",
            intermediates=(MegaBuffer("T", "f32", ("N",), kind="scratch"),),
            stages=(
                CapsuleStage(
                    stage_id="st1",
                    kind="gbean_v2",
                    inputs={"X": "X", "W": "W"},
                    outputs={"T": "T"},
                    gbean_v2=GBeanFile.from_program_v2(ast.parse_bean_source(stage1_src)),
                ),
                CapsuleStage(
                    stage_id="st2",
                    kind="gbean_v2",
                    inputs={"T": "T", "B": "B"},
                    outputs={"Y": "Y"},
                    gbean_v2=GBeanFile.from_program_v2(ast.parse_bean_source(stage2_src)),
                ),
            ),
        ),
        dim_args=("N",),
    )
    res_cap = eq.prove_equivalence(cap, fused_src, eq.ArithmeticModel.REAL_ALGEBRAIC)
    cert_cap = _assert_proved(res_cap, eq.RelationKind.MATHEMATICAL_EQUIVALENCE)
    _assert_proved(eq.verify_equivalence_certificate(cap, fused_src, cert_cap))
    print("[PASS] test_03_operator_fusion_megagraph_and_cbean")


def test_04_index_and_cute_layout_transformations():
    ref = """
    bean idx_ref(A: f32[M, N]) -> (Y: f32[M, N]) {
        par i in 0..M {
            par j in 0..N {
                let jj = clamp_idx(j + 0, N)
                Y[i, j] := A[i, jj] + 1.0
            }
        }
    }
    """
    cand = """
    bean idx_cand(A: f32[M, N]) -> (Y: f32[M, N]) {
        par r in 0..M {
            par c in 0..N {
                let cc = clamp_idx(0 + c, N)
                Y[r, c] := A[r, cc] + 1.0
            }
        }
    }
    """
    # Also attach equivalent CuTeLayout mode decompositions: (2,4):(1,2) == (8):(1)
    assump = eq.EquivalenceAssumptions(
        no_nan_or_inf=True,
        no_signed_zero_obs=True,
        cute_layout_ref=((2, 1), (4, 2)),
        cute_layout_cand=((8, 1),),
    )
    res = eq.prove_equivalence(ref, cand, eq.ArithmeticModel.BITWISE_IEEE, assump)
    cert = _assert_proved(res, eq.RelationKind.BITWISE_FP_EQUIVALENCE)
    assert res.mechanism == eq.ProofMechanism.LAYOUT_TRANSFORM
    _assert_proved(eq.verify_equivalence_certificate(ref, cand, cert))
    print("[PASS] test_04_index_and_cute_layout_transformations")


def test_05_reduction_transformations():
    # (a) contract(A[i,:], B[j,:]) <-> tile_fold k in 0..K using Sum { A[i,k] * B[j,k] }
    ref_mat = """
    bean matmul_contract(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
        par i in 0..M {
            par j in 0..N {
                C[i, j] := contract(A[i, :], B[j, :])
            }
        }
    }
    """
    cand_mat = """
    bean matmul_fold(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
        par i in 0..M {
            par j in 0..N {
                let acc = tile_fold k in 0..K using Sum {
                    A[i, k] * B[j, k]
                }
                C[i, j] := acc
            }
        }
    }
    """
    res_m = eq.prove_equivalence(ref_mat, cand_mat, eq.ArithmeticModel.REAL_ALGEBRAIC)
    cert_m = _assert_proved(res_m, eq.RelationKind.MATHEMATICAL_EQUIVALENCE)
    assert res_m.mechanism == eq.ProofMechanism.REDUCTION_TRANSFORM
    _assert_proved(eq.verify_equivalence_certificate(ref_mat, cand_mat, cert_m))

    # Must NOT be proved under BITWISE_IEEE (reassociation/contract lowering differs bitwise!)
    res_m_bw = eq.prove_equivalence(ref_mat, cand_mat, eq.ArithmeticModel.BITWISE_IEEE)
    assert res_m_bw.status != eq.EquivalenceStatus.PROVED

    # (b) Sum scalar pull-out: S[i] * sum_k(A[i,k]) <-> sum_k(S[i] * A[i,k])
    ref_sc = """
    bean sum_scaled_out(A: f32[M, K], S: f32[M]) -> (Y: f32[M]) {
        par i in 0..M {
            let s = tile_fold k in 0..K using Sum { A[i, k] }
            Y[i] := S[i] * s
        }
    }
    """
    cand_sc = """
    bean sum_scaled_in(A: f32[M, K], S: f32[M]) -> (Y: f32[M]) {
        par i in 0..M {
            let s = tile_fold k in 0..K using Sum { S[i] * A[i, k] }
            Y[i] := s
        }
    }
    """
    res_sc = eq.prove_equivalence(ref_sc, cand_sc, eq.ArithmeticModel.REAL_ALGEBRAIC)
    cert_sc = _assert_proved(res_sc, eq.RelationKind.MATHEMATICAL_EQUIVALENCE)
    _assert_proved(eq.verify_equivalence_certificate(ref_sc, cand_sc, cert_sc))
    print("[PASS] test_05_reduction_transformations")


def test_06_transitive_composition():
    p0 = """
    bean p0(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := A[i] * X[i] + A[i] * Z[i] }
    }
    """
    p1 = """
    bean p1(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := A[i] * (X[i] + Z[i]) }
    }
    """
    p2 = """
    bean p2(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := (Z[i] + X[i]) * A[i] }
    }
    """
    c1 = _assert_proved(eq.prove_equivalence(p0, p1, eq.ArithmeticModel.REAL_ALGEBRAIC))
    c2 = _assert_proved(eq.prove_equivalence(p1, p2, eq.ArithmeticModel.REAL_ALGEBRAIC))

    res_comp = eq.compose_equivalence_certificates(c1, c2, p0, p1, p2)
    cert_comp = _assert_proved(res_comp, eq.RelationKind.MATHEMATICAL_EQUIVALENCE)
    assert cert_comp.mechanism == eq.ProofMechanism.COMPOSED_CHAIN
    assert cert_comp.provenance["num_hops"] == 2
    _assert_proved(eq.verify_equivalence_certificate(p0, p2, cert_comp))
    print("[PASS] test_06_transitive_composition")


def test_07_stateful_alg_equivalence():
    ref_alg = """
    bean alg_ref(X: f32[P, D]) state (S: f32[P, D]) -> (OUT: f32[P, D]) {
        for i in 0..P {
            for j in 0..D {
                let dead = 3.0
                let v = X[i, j] + (2.0 + 3.0)
                S[i, j] := v
                OUT[i, j] := S[i, j]
            }
        }
    }
    """
    cand_alg = """
    bean alg_cand(X: f32[P, D]) state (S: f32[P, D]) -> (OUT: f32[P, D]) {
        for i in 0..P {
            for j in 0..D {
                let v = 5.0 + X[i, j]
                S[i, j] := v
                OUT[i, j] := S[i, j]
            }
        }
    }
    """
    res = eq.prove_equivalence(ref_alg, cand_alg, eq.ArithmeticModel.REAL_ALGEBRAIC)
    cert = _assert_proved(res, eq.RelationKind.MATHEMATICAL_EQUIVALENCE)
    assert cert.program_domain == "alg"
    assert res.mechanism == eq.ProofMechanism.STATEFUL_ALG
    _assert_proved(eq.verify_equivalence_certificate(ref_alg, cand_alg, cert))
    print("[PASS] test_07_stateful_alg_equivalence")


# ---------------------------------------------------------------------------
# 2. Adversarial Negative Tests (All Required Failure Modes)
# ---------------------------------------------------------------------------

def test_08_adversarial_semantic_mismatches():
    # (a) Missing term: X[i] + Y[i] vs X[i]
    p_full = """
    bean full(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
        par i in 0..N { Z[i] := X[i] + Y[i] }
    }
    """
    p_miss = """
    bean miss(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
        par i in 0..N { Z[i] := X[i] }
    }
    """
    r_miss = eq.prove_equivalence(p_full, p_miss, eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert r_miss.status == eq.EquivalenceStatus.DISPROVED
    assert r_miss.counterexample is not None and r_miss.counterexample.kind == "numerical"
    assert not r_miss.verified

    # (b) Incorrect reduction: Sum vs Max
    p_sum = """
    bean r_sum(A: f32[M, K]) -> (Y: f32[M]) {
        par i in 0..M {
            let s = tile_fold k in 0..K using Sum { A[i, k] }
            Y[i] := s
        }
    }
    """
    p_max = """
    bean r_max(A: f32[M, K]) -> (Y: f32[M]) {
        par i in 0..M {
            let s = tile_fold k in 0..K using Max { A[i, k] }
            Y[i] := s
        }
    }
    """
    r_red = eq.prove_equivalence(p_sum, p_max, eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert r_red.status == eq.EquivalenceStatus.DISPROVED
    assert r_red.counterexample is not None

    # (c) Invalid indexing: X[i, j] vs X[j, i] on square [N, N]
    p_ij_sq = """
    bean copy_ij(X: f32[N, N]) -> (Y: f32[N, N]) {
        par i in 0..N { par j in 0..N { Y[i, j] := X[i, j] } }
    }
    """
    p_ji_sq = """
    bean copy_ji(X: f32[N, N]) -> (Y: f32[N, N]) {
        par i in 0..N { par j in 0..N { Y[i, j] := X[j, i] } }
    }
    """
    r_idx = eq.prove_equivalence(p_ij_sq, p_ji_sq, eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert r_idx.status == eq.EquivalenceStatus.DISPROVED
    assert r_idx.counterexample is not None

    # (d) Invalid shifted indexing on distinct dimensions [M, N]
    p_mn_ok = """
    bean copy_mn(X: f32[M, N]) -> (Y: f32[M, N]) {
        par i in 0..M { par j in 0..N { Y[i, j] := X[i, j] } }
    }
    """
    p_mn_shift = """
    bean copy_mn_shift(X: f32[M, N]) -> (Y: f32[M, N]) {
        par i in 0..M {
            par j in 0..N {
                let j1 = clamp_idx(j + 1, N)
                Y[i, j] := X[i, j1]
            }
        }
    }
    """
    r_shift = eq.prove_equivalence(p_mn_ok, p_mn_shift, eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert r_shift.status == eq.EquivalenceStatus.DISPROVED
    assert r_shift.counterexample is not None
    print("[PASS] test_08_adversarial_semantic_mismatches")


def test_09_adversarial_invalid_ieee_reassoc_and_exceptional_values():
    p_lhs = """
    bean reassoc_l(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := (A[i] + B[i]) + C[i] }
    }
    """
    p_rhs = """
    bean reassoc_r(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := A[i] + (B[i] + C[i]) }
    }
    """
    # Valid under REAL_ALGEBRAIC
    cert_real = _assert_proved(eq.prove_equivalence(p_lhs, p_rhs, eq.ArithmeticModel.REAL_ALGEBRAIC))

    # MUST NOT be proved under BITWISE_IEEE or IEEE_FINITE!
    r_bw = eq.prove_equivalence(p_lhs, p_rhs, eq.ArithmeticModel.BITWISE_IEEE)
    assert r_bw.status == eq.EquivalenceStatus.DISPROVED
    assert r_bw.counterexample is not None
    assert not r_bw.verified

    r_fin = eq.prove_equivalence(p_lhs, p_rhs, eq.ArithmeticModel.IEEE_FINITE)
    assert r_fin.status == eq.EquivalenceStatus.DISPROVED
    assert not r_fin.verified

    # Even if an adversary forges a certificate claiming `addAssocLR` under `IEEE_FINITE`
    # and recomputes all SHA-256 digests, the Lean 4 kernel MUST reject it!
    forged = copy.deepcopy(cert_real)
    forged.arithmetic_model = eq.ArithmeticModel.IEEE_FINITE
    forged.relation_kind = eq.RelationKind.MATHEMATICAL_EQUIVALENCE
    forged.certificate_sha256 = forged.compute_digest()
    re_forged = eq.verify_equivalence_certificate(p_lhs, p_rhs, forged)
    assert not re_forged.ok and not re_forged.verified
    assert "Lean 4 kernel rejected" in re_forged.error

    # Exceptional values: X * 0.0 vs 0.0 with no_nan_or_inf=False MUST NOT be proved!
    p_x0 = """
    bean mul0(X: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := X[i] * 0.0 }
    }
    """
    p_0 = """
    bean lit0(X: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := 0.0 }
    }
    """
    r_nan = eq.prove_equivalence(
        p_x0,
        p_0,
        eq.ArithmeticModel.REAL_ALGEBRAIC,
        eq.EquivalenceAssumptions(no_nan_or_inf=False),
    )
    assert r_nan.status != eq.EquivalenceStatus.PROVED
    assert not r_nan.verified

    # Division self-cancellation X / X vs 1.0 fails at X = 0.0 -> DISPROVED!
    p_xx = """
    bean div_self(X: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := X[i] / X[i] }
    }
    """
    p_1 = """
    bean lit1(X: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := 1.0 }
    }
    """
    r_div = eq.prove_equivalence(p_xx, p_1, eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert r_div.status == eq.EquivalenceStatus.DISPROVED
    assert r_div.counterexample is not None
    print("[PASS] test_09_adversarial_invalid_ieee_reassoc_and_exceptional_values")


def test_10_adversarial_tampering_replay_and_relation_rejection():
    ref = """
    bean ref_k(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := A[i] * X[i] + A[i] * Z[i] }
    }
    """
    cand = """
    bean cand_k(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := A[i] * (X[i] + Z[i]) }
    }
    """
    other_cand = """
    bean other_k(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := A[i] * (X[i] - Z[i]) }
    }
    """
    cert = _assert_proved(eq.prove_equivalence(ref, cand, eq.ArithmeticModel.REAL_ALGEBRAIC))

    # (a) Corrupted proof step without updating digests
    bad_step = copy.deepcopy(cert)
    bad_step.proof_witness["hops"][0]["store_proofs"][0]["steps"][0]["rule"] = "addComm"
    r1 = eq.verify_equivalence_certificate(ref, cand, bad_step)
    assert not r1.ok and "proof_witness SHA-256 mismatch" in r1.error

    # (b) Corrupted proof step WITH recomputed digests -> Lean MUST reject!
    bad_step_rehash = copy.deepcopy(bad_step)
    bad_step_rehash.proof_witness_sha256 = eq._sha256_text(eq._canonical_json(bad_step_rehash.proof_witness))
    bad_step_rehash.certificate_sha256 = bad_step_rehash.compute_digest()
    r2 = eq.verify_equivalence_certificate(ref, cand, bad_step_rehash)
    assert not r2.ok and "Lean 4 kernel rejected" in r2.error

    # (c) Altered assumptions
    bad_assump = copy.deepcopy(cert)
    bad_assump.assumptions = eq.EquivalenceAssumptions(no_nan_or_inf=False)
    r3 = eq.verify_equivalence_certificate(ref, cand, bad_assump)
    assert not r3.ok and "assumptions SHA-256 mismatch" in r3.error

    # (d) Certificate replay against a different candidate program
    r4 = eq.verify_equivalence_certificate(ref, other_cand, cert)
    assert not r4.ok and "Candidate program SHA-256 mismatch" in r4.error

    # (e) Certificate replay against a different reference program
    r5 = eq.verify_equivalence_certificate(other_cand, cand, cert)
    assert not r5.ok and "Reference program SHA-256 mismatch" in r5.error

    # (f) Reject STRUCTURAL_SAFETY_ONLY and EMPIRICAL_NUMERICAL_ONLY in Python AND Lean!
    for bad_rel in (eq.RelationKind.STRUCTURAL_SAFETY_ONLY, eq.RelationKind.EMPIRICAL_NUMERICAL_ONLY):
        bad_c = copy.deepcopy(cert)
        bad_c.relation_kind = bad_rel
        bad_c.certificate_sha256 = bad_c.compute_digest()
        r_rel = eq.verify_equivalence_certificate(ref, cand, bad_c)
        assert not r_rel.ok and "NOT a formal semantic equivalence relation" in r_rel.error

    # Also verify directly in Lean that `relationMatchesModel` rejects both!
    lean_check = """
import Bean.Verified.EquivCert
open Bean.Verified.EquivCert
theorem reject_structural :
    relationMatchesModel .realAlgebraic .structuralSafetyOnly { noNaNOrInf := true } = false := by decide
theorem reject_empirical :
    relationMatchesModel .realAlgebraic .empiricalNumericalOnly { noNaNOrInf := true } = false := by decide
#print axioms reject_structural
"""
    ok_l, _, err_l = _run_lean_certificate(lean_check, "reject_structural")
    assert ok_l, f"Lean check failed: {err_l}"
    print("[PASS] test_10_adversarial_tampering_replay_and_relation_rejection")


def test_11_unknown_vs_disproved_vs_unsupported():
    # (a) UNKNOWN: mathematically true identity outside current rule set, NO counterexample!
    p_sq = """
    bean sqrt_sq(X: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := sqrt(X[i] * X[i]) }
    }
    """
    p_abs = """
    bean abs_x(X: f32[N]) -> (Y: f32[N]) {
        par i in 0..N { Y[i] := abs(X[i]) }
    }
    """
    r_unk = eq.prove_equivalence(p_sq, p_abs, eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert r_unk.status == eq.EquivalenceStatus.UNKNOWN, f"Expected UNKNOWN, got {r_unk.status} ({r_unk.error})"
    assert r_unk.counterexample is None
    assert not r_unk.verified

    # (b) UNSUPPORTED: opaque MegaExternNode without Bean semantics
    mg_ext = MegaGraph(
        name="opaque_ext",
        buffers=[
            MegaBuffer("X", "f32", ("N",), kind="input"),
            MegaBuffer("Y", "f32", ("N",), kind="output"),
        ],
        nodes=[
            MegaExternNode(
                name="ext0",
                extern_kind="cublaslt_gemm",
                inputs=("X",),
                outputs=("Y",),
                input_bindings={"A": BufferBinding("X")},
                output_bindings={"C": BufferBinding("Y")},
            )
        ],
        dim_args=("N",),
    )
    r_unsup = eq.prove_equivalence(mg_ext, p_abs, eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert r_unsup.status == eq.EquivalenceStatus.UNSUPPORTED
    assert not r_unsup.verified
    print("[PASS] test_11_unknown_vs_disproved_vs_unsupported")


def main() -> int:
    tests = [
        test_01_canonical_identity_and_alpha_schedule,
        test_02_nontrivial_algebraic_and_egraph_equivalences,
        test_03_operator_fusion_megagraph_and_cbean,
        test_04_index_and_cute_layout_transformations,
        test_05_reduction_transformations,
        test_06_transitive_composition,
        test_07_stateful_alg_equivalence,
        test_08_adversarial_semantic_mismatches,
        test_09_adversarial_invalid_ieee_reassoc_and_exceptional_values,
        test_10_adversarial_tampering_replay_and_relation_rejection,
        test_11_unknown_vs_disproved_vs_unsupported,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} P2 equivalence certification tests PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
