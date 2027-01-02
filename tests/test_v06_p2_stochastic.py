#!/usr/bin/env python3
"""Bean v0.6 Part 2 — Stochastic Computation & Estimator Contract Test Suite.

Verifies:
  - Counter-based RNG reproducibility & explicit stream independence rejection
  - Sampling with & without replacement, importance sampling, Horvitz-Thompson,
    stratified sampling, control variates, antithetic variates
  - Evolvable sampling distributions (simplex & support preservation)
  - Executable randomized forward & backward sparse Bean matrix estimators
  - Lean 4 machine-checked unbiasedness proofs (`Bean.Verified.Stochastic`)
  - Adversarial rejection of invalid probability distributions, missing support,
    wrong inclusion probabilities / weights, and aliased streams
  - Explicit separation of mathematical unbiasedness vs floating-point error budget
"""

from __future__ import annotations

import math
import random
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_stochastic as st
from bean_interp import interpret_bean
from bean_typecheck import typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


def test_01_counter_rng_reproducibility_and_stream_independence():
    s1 = st.RandomStream("s1", seed=42, stream_id=1)
    s2 = st.RandomStream("s2", seed=42, stream_id=2)
    s1_dup = st.RandomStream("s1_dup", seed=42, stream_id=1)

    # Exact counter-based determinism
    assert [s1.u01(k) for k in range(16)] == [st.counter_u01(42, 1, k) for k in range(16)]
    assert [s1.u01(k) for k in range(16)] != [s2.u01(k) for k in range(16)]

    # Independence check accepts distinct streams and REJECTS aliased streams
    ok, _ = st.check_streams_independent([s1, s2])
    assert ok
    ok_bad, err_bad = st.check_streams_independent([s1, s1_dup])
    assert not ok_bad and "aliases" in err_bad
    print("[PASS] test_01_counter_rng_reproducibility_and_stream_independence")


def test_02_sampling_modes_and_variance_reduction_estimators():
    dist = st.DiscreteDistribution(probs=(Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(1, 8)))
    vals = [4.0, 2.0, 1.0, 1.0]  # Exact sum = 8.0, proportional to probs -> ZERO importance variance!
    stream = st.RandomStream("imp", seed=7, stream_id=1)

    # Sampling with & without replacement
    wr = dist.sample_with_replacement(stream, 20)
    assert len(wr) == 20 and all(0 <= i < 4 for i in wr)
    wor = dist.sample_without_replacement(stream, 3)
    assert len(wor) == 3 and len(set(wor)) == 3

    # Importance sampling (optimal proposal -> exact zero variance!)
    est, contract = st.evaluate_importance_estimator(dist, vals, stream, num_samples=8)
    assert contract.mathematically_unbiased is True
    assert contract.exact_expectation == Fraction(8)
    assert contract.exact_variance == Fraction(0)
    assert abs(est - 8.0) < 1e-12

    # Non-optimal proposal -> positive variance + valid Hoeffding & Chebyshev bounds + Monte Carlo mean convergence
    vals2 = [3.0, 5.0, 0.5, 1.5]  # Exact sum = 10.0
    mc_means = []
    for trial in range(400):
        e_t, c_t = st.evaluate_importance_estimator(dist, vals2, st.RandomStream("mc", 100 + trial, 1), num_samples=16)
        mc_means.append(e_t)
    emp_mean = sum(mc_means) / len(mc_means)
    assert abs(emp_mean - 10.0) < 0.25, f"Empirical mean {emp_mean} drifted from 10.0"
    assert c_t.hoeffding_tail_prob(2.0) is not None and 0.0 < c_t.hoeffding_tail_prob(2.0) <= 1.0
    assert c_t.chebyshev_tail_prob(2.0) is not None and 0.0 < c_t.chebyshev_tail_prob(2.0) <= 1.0

    # Horvitz-Thompson estimator
    ht_pis = [Fraction(1, 2), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)]
    ht_runs = [
        st.evaluate_horvitz_thompson(ht_pis, vals2, st.RandomStream("ht", 200 + t, 3))[0]
        for t in range(600)
    ]
    assert abs(sum(ht_runs) / len(ht_runs) - 10.0) < 0.5

    # Stratified sampling across 2 independent streams
    st_est, st_c = st.evaluate_stratified_estimator(
        [[0, 1], [2, 3]],
        vals2,
        [st.RandomStream("st0", 5, 1), st.RandomStream("st1", 5, 2)],
        samples_per_stratum=8,
    )
    assert st_c.exact_expectation == Fraction(10) and st_c.mathematically_unbiased

    # Control variates reduce variance compared to plain importance sampling!
    g_ctrl = [2.8, 5.2, 0.4, 1.6]
    _, plain_c = st.evaluate_importance_estimator(dist, vals2, stream, num_samples=8)
    _, cv_c = st.evaluate_control_variate_estimator(dist, vals2, g_ctrl, c_coeff=1.0, stream=stream, num_samples=8)
    assert cv_c.exact_expectation == plain_c.exact_expectation == Fraction(10)
    assert cv_c.exact_variance < plain_c.exact_variance

    # Antithetic sampling on monotone f(u) = exp(u) -> exact E[exp(U)] = e - 1
    anti = st.evaluate_antithetic_estimator(math.exp, st.RandomStream("anti", 9, 1), num_pairs=256)
    assert abs(anti - (math.e - 1.0)) < 0.03

    # Evolvable sampling distribution mutation preserves sum == 1 and strict support
    rng = random.Random(123)
    cur = dist
    for _ in range(10):
        cur = st.mutate_sampling_distribution(cur, rng)
        ok_d, _ = cur.validate()
        assert ok_d and all(p > 0 for p in cur.probs)
    print("[PASS] test_02_sampling_modes_and_variance_reduction_estimators")


def test_03_executable_randomized_forward_and_backward_bean():
    src_fwd = st.build_importance_sparse_matmul_bean()
    src_bwd = st.build_importance_sparse_matmul_bwd_bean()
    tp_fwd = typecheck_program(ast.parse_bean_source(src_fwd))
    tp_bwd = typecheck_program(ast.parse_bean_source(src_bwd))

    M, N, K, S = 2, 2, 4, 2
    A = [1.0, 2.0, 0.5, -1.5,   -0.5, 1.5, 2.0, 0.5]
    W = [0.5, -1.0, 1.5, 2.0,   1.0, 0.5, -0.5, 1.0]
    dC = [1.0, -0.5,   0.25, 1.5]
    probs = st.DiscreteDistribution(probs=(Fraction(1, 4),) * 4)

    # Exact dense forward C = A @ W^T and exact dense backward dA = dC @ W
    C_dense = [
        sum(A[m * K + k] * W[n * K + k] for k in range(K))
        for m in range(M) for n in range(N)
    ]
    dA_dense = [
        sum(dC[m * N + n] * W[n * K + k] for n in range(N))
        for m in range(M) for k in range(K)
    ]

    # Average 500 independent counter-based runs of the REAL executable Bean kernels!
    fwd_acc = [0.0] * (M * N)
    bwd_acc = [0.0] * (M * K)
    n_trials = 500
    for t in range(n_trials):
        sr = st.RandomStream("trial", seed=5000 + t, stream_id=1)
        k_idxs = probs.sample_with_replacement(sr, S)
        inv_p = [1.0 / float(probs.probs[k]) for k in k_idxs]
        c_hat = interpret_bean(tp_fwd, {"A": A, "W": W, "KIdx": k_idxs, "InvProb": inv_p}, {"M": M, "N": N, "K": K, "S": S})["C"]
        da_hat = interpret_bean(tp_bwd, {"dC": dC, "W": W, "KIdx": k_idxs, "InvProb": inv_p}, {"M": M, "N": N, "K": K, "S": S})["dA"]
        for i in range(len(fwd_acc)):
            fwd_acc[i] += c_hat[i] / n_trials
        for i in range(len(bwd_acc)):
            bwd_acc[i] += da_hat[i] / n_trials

    max_fwd_err = max(abs(a - b) for a, b in zip(fwd_acc, C_dense))
    max_bwd_err = max(abs(a - b) for a, b in zip(bwd_acc, dA_dense))
    assert max_fwd_err < 0.35, f"Randomized forward mean drift too large: {max_fwd_err}"
    assert max_bwd_err < 0.35, f"Randomized backward mean drift too large: {max_bwd_err}"
    print(f"[PASS] test_03_executable_randomized_forward_and_backward_bean (fwd_err={max_fwd_err:.3f}, bwd_err={max_bwd_err:.3f})")


def test_04_lean_unbiasedness_proof_and_adversarial_rejections():
    # (a) Genuine Lean 4 unbiasedness certificate for a nontrivial non-uniform importance-weighted sparse estimator!
    probs = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(1, 8)]
    vals = [Fraction(3, 2), Fraction(-2, 1), Fraction(0, 1), Fraction(5, 4)]
    weights = [Fraction(2, 1), Fraction(4, 1), Fraction(8, 1), Fraction(8, 1)]
    streams = [st.RandomStream("stA", 42, 1), st.RandomStream("stB", 42, 2)]

    cert_ok = st.certify_sparse_estimator_lean(
        st.EstimatorKind.IMPORTANCE_SAMPLING, probs, vals, weights, streams, num_samples=16, fp_impl_error_ulp=6
    )
    assert cert_ok.ok, f"Lean unbiasedness proof failed: {cert_ok.error}"
    assert set(cert_ok.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    assert cert_ok.fp_impl_error_ulp == 6

    # (b) Also certify Horvitz-Thompson inclusion-probability estimator in Lean 4!
    ht_pis = [Fraction(3, 4), Fraction(1, 2), Fraction(0, 1), Fraction(2, 3)]
    ht_ws = [Fraction(4, 3), Fraction(2, 1), Fraction(1, 1), Fraction(3, 2)]  # Index 2 has val==0 so pi=0 is valid!
    cert_ht = st.certify_sparse_estimator_lean(
        st.EstimatorKind.HORVITZ_THOMPSON, ht_pis, vals, ht_ws, streams, num_samples=1
    )
    assert cert_ht.ok, f"Lean Horvitz-Thompson proof failed: {cert_ht.error}"

    # (c) ADVERSARIAL 1: Invalid probability distribution (sums to 7/8 != 1) -> REJECTED by Lean!
    bad_probs = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(0, 1)]
    r_bad_dist = st.certify_sparse_estimator_lean(
        st.EstimatorKind.IMPORTANCE_SAMPLING, bad_probs, vals, weights, streams, num_samples=8
    )
    assert not r_bad_dist.ok, "Lean MUST reject invalid probability distribution (sum != 1)"

    # (d) ADVERSARIAL 2: Missing support (vals[3] = 5/4 != 0 has p[3] = 0, while sum == 1) -> REJECTED by Lean!
    missing_sup = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4), Fraction(0, 1)]
    r_bad_sup = st.certify_sparse_estimator_lean(
        st.EstimatorKind.IMPORTANCE_SAMPLING, missing_sup, vals, weights, streams, num_samples=8
    )
    assert not r_bad_sup.ok, "Lean MUST reject missing support on non-zero term"

    # (e) ADVERSARIAL 3: Incorrect importance weights / inclusion probabilities (w[0]=3 != 1/p[0]=2) -> REJECTED by Lean!
    bad_weights = [Fraction(3, 1), Fraction(4, 1), Fraction(8, 1), Fraction(8, 1)]
    r_bad_w = st.certify_sparse_estimator_lean(
        st.EstimatorKind.IMPORTANCE_SAMPLING, probs, vals, bad_weights, streams, num_samples=8
    )
    assert not r_bad_w.ok, "Lean MUST reject incorrect importance weights"

    # (f) ADVERSARIAL 4: Unjustified independence assumption (aliased streams!) -> REJECTED by Lean!
    aliased = [st.RandomStream("a", 42, 1), st.RandomStream("b", 42, 1)]
    r_bad_ind = st.certify_sparse_estimator_lean(
        st.EstimatorKind.IMPORTANCE_SAMPLING, probs, vals, weights, aliased, num_samples=8
    )
    assert not r_bad_ind.ok, "Lean MUST reject aliased streams claiming independence"
    print("[PASS] test_04_lean_unbiasedness_proof_and_adversarial_rejections")


def main() -> int:
    test_01_counter_rng_reproducibility_and_stream_independence()
    test_02_sampling_modes_and_variance_reduction_estimators()
    test_03_executable_randomized_forward_and_backward_bean()
    test_04_lean_unbiasedness_proof_and_adversarial_rejections()
    print("\nALL Part 2 stochastic computation & estimator contract tests PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
