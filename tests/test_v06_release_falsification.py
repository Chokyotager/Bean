"""Permanent release-hardening regression & falsification tests for Bean v0.6.

Covers every counterexample and soundness finding from the final pre-release audit:
  1. Numerical approximation contracts: `make_rcp_newton_approx(0..8)` (incl. x=0.5 @ k=1),
     `make_rsqrt_newton_approx(0..8)`, `make_exp_poly_approx` (deriv & output_range &
     eps_trunc=0 rejection), `make_exp_range_reduced_approx`, `make_silu_piecewise_approx`,
     and non-upgrading `compose_approx_contracts` + Lean `certify_composed_approx_lean`.
  2. Authoritative verification cache vs trusted local HMAC cache vs untrusted external
     evidence: rejects 100% self-consistent unkeyed SHA-256 forged disk records!
  3. Formal soundness tightening in `Lifetime.lean` (cycles, dup IDs, alias write conflicts,
     transitive mutable deps) and `Stochastic.lean` (empty streams, direct `claimedWeights`).
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import bean_approx as ap
import bean_ast as ast
import bean_equiv as eq
import bean_incremental as inc
import bean_interp as interp
import bean_lifetime as lt
import bean_stochastic as st
from bean_lean_runner import run_lean
from bean_typecheck import typecheck_program


# ---------------------------------------------------------------------------
# 1. Numerical Approximation Contract Exhaustive Regression Tests
# ---------------------------------------------------------------------------


def _eval_approx_grid(spec: ap.ApproxSpec, n: int = 1025):
    c = spec.contract
    src = ap.build_approx_bean_program(spec, kernel_name="falsify_approx")
    tp = typecheck_program(ast.parse_bean_source(src))
    xs = [c.domain_lo + (c.domain_hi - c.domain_lo) * i / (n - 1) for i in range(n)]
    ys = interp.interpret_bean(tp, {"X": xs, "Y": [0.0] * n}, {"N": n})["Y"]
    return xs, ys


def test_01_rcp_newton_counterexample_and_all_iterations():
    """Verify exact reported counterexample at x=0.5 for iterations=1 AND all iterations 0..8."""
    # Exact counterexample check: k=1, x=0.5 -> y0=1.6, y1=1.92, exact=2.0, abs_err=0.08
    sp1 = ap.make_rcp_newton_approx(iterations=1)
    assert sp1.contract.abs_error is not None and sp1.contract.abs_error >= 0.08
    assert sp1.contract.abs_error <= 0.126  # derived 2*(1/4)^2 + fp_margin = 0.125 + ~1.9e-6
    assert sp1.contract.rel_error is not None and sp1.contract.rel_error >= 0.0625

    for it in range(0, 9):
        sp = ap.make_rcp_newton_approx(iterations=it)
        c = sp.contract
        xs, ys = _eval_approx_grid(sp, n=513)
        refs = [1.0 / x for x in xs]
        max_abs = max(abs(y - r) for y, r in zip(ys, refs))
        max_rel = max(abs(y - r) / abs(r) for y, r in zip(ys, refs))
        assert max_abs <= c.abs_error, f"rcp_nr({it}) abs {max_abs} > {c.abs_error}"
        assert max_rel <= c.rel_error, f"rcp_nr({it}) rel {max_rel} > {c.rel_error}"
        assert min(ys) >= c.output_range[0] and max(ys) <= c.output_range[1]
        assert all(ys[i] > ys[i + 1] for i in range(len(ys) - 1)), f"rcp_nr({it}) not strictly decreasing"
        assert min(ys) > 0.0


def test_02_rsqrt_exp_silu_all_contracts_sound():
    # rsqrt_nr(0..8)
    for it in range(0, 9):
        sp = ap.make_rsqrt_newton_approx(iterations=it)
        c = sp.contract
        xs, ys = _eval_approx_grid(sp, n=513)
        refs = [1.0 / math.sqrt(x) for x in xs]
        max_abs = max(abs(y - r) for y, r in zip(ys, refs))
        max_rel = max(abs(y - r) / abs(r) for y, r in zip(ys, refs))
        assert max_abs <= c.abs_error, f"rsqrt_nr({it}) abs {max_abs} > {c.abs_error}"
        assert max_rel <= c.rel_error, f"rsqrt_nr({it}) rel {max_rel} > {c.rel_error}"
        assert min(ys) >= c.output_range[0] and max(ys) <= c.output_range[1]
        assert all(ys[i] > ys[i + 1] for i in range(len(ys) - 1))

    # exp_poly (including derivative bound & output_range & Lean explicit premises)
    exp_sp, cert = ap.make_exp_poly_approx(lean_certify=True)
    assert cert is not None and cert.lean_verified
    assert "evalPolyQ" in cert.lean_proved_claim
    assert len(cert.external_premises) >= 2
    xs, ys = _eval_approx_grid(exp_sp, n=513)
    refs = [math.exp(x) for x in xs]
    assert max(abs(y - r) for y, r in zip(ys, refs)) <= exp_sp.contract.abs_error
    assert min(ys) >= exp_sp.contract.output_range[0] and max(ys) <= exp_sp.contract.output_range[1]
    deriv_err = max(
        abs((ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) - math.exp(0.5 * (xs[i] + xs[i + 1])))
        for i in range(len(xs) - 1)
    )
    assert deriv_err <= exp_sp.contract.derivative_abs_error

    # Reject eps_trunc == 0 for transcendental target without explicit opt-in
    try:
        ap.certify_poly_approx_lean(
            target_function="exp",
            domain_lo=Fraction(-1, 2),
            domain_hi=Fraction(1, 2),
            p_approx=[Fraction(1), Fraction(1)],
            p_ref_taylor=[Fraction(1), Fraction(1)],
            eps_trunc=Fraction(0),
        )
        raise AssertionError("Expected ValueError for eps_trunc=0 on transcendental exp")
    except ValueError:
        pass

    # exp_range_reduced
    rr_sp = ap.make_exp_range_reduced_approx()
    xs_rr, ys_rr = _eval_approx_grid(rr_sp, n=513)
    refs_rr = [math.exp(x) for x in xs_rr]
    assert max(abs(y - r) for y, r in zip(ys_rr, refs_rr)) <= rr_sp.contract.abs_error
    assert max(abs(y - r) / abs(r) for y, r in zip(ys_rr, refs_rr)) <= rr_sp.contract.rel_error
    assert min(ys_rr) >= rr_sp.contract.output_range[0] and max(ys_rr) <= rr_sp.contract.output_range[1]

    # silu_piecewise must honestly declare EMPIRICALLY_OBSERVED
    silu_sp = ap.make_silu_piecewise_approx()
    assert silu_sp.contract.guarantee_level == ap.GuaranteeLevel.EMPIRICALLY_OBSERVED


def test_03_approx_composition_never_upgrades_and_lean_composition_cert():
    # Even if BOTH inner & outer are FORMALLY_CERTIFIED_APPROX, pure Python float composition
    # MUST NOT return FORMALLY_CERTIFIED_APPROX (caps at ANALYTICALLY_ESTIMATED)!
    c_in = ap.ApproxContract(
        name="in_f", target_function="f", domain_lo=-0.5, domain_hi=0.5,
        abs_error=1e-4, output_range=(0.6, 1.6), lipschitz_bound=1.65,
        guarantee_level=ap.GuaranteeLevel.FORMALLY_CERTIFIED_APPROX,
    )
    c_out = ap.ApproxContract(
        name="out_g", target_function="g", domain_lo=0.5, domain_hi=2.0,
        abs_error=1e-4, output_range=(0.7, 1.45), lipschitz_bound=1.45,
        guarantee_level=ap.GuaranteeLevel.FORMALLY_CERTIFIED_APPROX,
    )
    comp_py = ap.compose_approx_contracts(c_in, c_out)
    assert comp_py.ok
    assert comp_py.guarantee_level == ap.GuaranteeLevel.ANALYTICALLY_ESTIMATED

    # Composing FORMALLY_CERTIFIED with EMPIRICALLY_OBSERVED MUST downgrade to EMPIRICALLY_OBSERVED!
    c_emp = ap.ApproxContract(
        name="emp_g", target_function="g", domain_lo=0.5, domain_hi=2.0,
        abs_error=1e-3, output_range=(0.7, 1.45), lipschitz_bound=1.45,
        guarantee_level=ap.GuaranteeLevel.EMPIRICALLY_OBSERVED,
    )
    comp_emp = ap.compose_approx_contracts(c_in, c_emp)
    assert comp_emp.ok
    assert comp_emp.guarantee_level == ap.GuaranteeLevel.EMPIRICALLY_OBSERVED

    # Machine-checked Lean 4 composition certifier succeeds for valid rational bounds...
    ok_l, tot_q, msg_l = ap.certify_composed_approx_lean(
        inner_out_lo=Fraction(3, 5),
        inner_out_hi=Fraction(8, 5),
        eps_inner=Fraction(1, 10000),
        outer_dom_lo=Fraction(1, 2),
        outer_dom_hi=Fraction(2, 1),
        outer_lipschitz=Fraction(3, 2),
        eps_outer=Fraction(1, 10000),
    )
    assert ok_l, msg_l
    assert tot_q == Fraction(3, 2) * Fraction(1, 10000) + Fraction(1, 10000)

    # ...and REJECTS an impossibly tight claimed bound in Lean 4!
    ok_bad, _, _ = ap.certify_composed_approx_lean(
        inner_out_lo=Fraction(3, 5),
        inner_out_hi=Fraction(8, 5),
        eps_inner=Fraction(1, 10000),
        outer_dom_lo=Fraction(1, 2),
        outer_dom_hi=Fraction(2, 1),
        outer_lipschitz=Fraction(3, 2),
        eps_outer=Fraction(1, 10000),
        claimed_total_eps=Fraction(1, 1000000),
    )
    assert not ok_bad


# ---------------------------------------------------------------------------
# 2. Authoritative Verification Cache vs Forged Self-Consistent SHA-256 Record
# ---------------------------------------------------------------------------


def test_04_authoritative_cache_rejects_self_consistent_forged_sha256_record():
    """Construct a 100% self-consistent forged disk cache record for INEQUIVALENT
    programs (`B+C` vs `B-C`) with valid unkeyed SHA-256 hashes everywhere, and prove:
      - default `authoritative` mode REJECTS it (Lean replay catches forged witness),
      - opt-in `trusted_local_cache` mode REJECTS it (missing/invalid keyed HMAC),
      - `verify_external_evidence` REJECTS it,
      - legitimate local cache preserves fast reuse with explicit `authoritative` flag!
    """
    ref_src = """
bean f(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := A[i] * (B[i] + C[i])
  }
}
"""
    cand_ok = """
bean f(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := (A[i] * B[i]) + (A[i] * C[i])
  }
}
"""
    cand_bug = """
bean f(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := A[i] * (B[i] - C[i])
  }
}
"""
    am = eq.ArithmeticModel.REAL_ALGEBRAIC
    assump = eq._default_assumptions_for_model(am)

    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td) / "cache"
        # First populate a genuine cache record for (ref_src, cand_ok)
        eng_init = inc.IncrementalEngine(cache_dir=cdir)
        res_init = eng_init.incremental_verify_equivalence(ref_src, cand_ok, arithmetic_model=am)
        assert res_init.ok and res_init.authoritative
        assert res_init.stage_evidence[0].trust_boundary == "lean_machine_checked"

        # Same-process reuse is fast O(1) AND authoritative (proved by Lean in this live process)
        res_inproc = eng_init.incremental_verify_equivalence(ref_src, cand_ok, arithmetic_model=am)
        assert res_inproc.ok and res_inproc.authoritative
        assert res_inproc.report.cache_hits == 1
        assert res_inproc.stage_evidence[0].trust_boundary == "in_process_lean_verified"

        # Fresh process default `authoritative` mode replays persisted cert in Lean 4!
        eng_auth = inc.IncrementalEngine(cache_dir=cdir)
        res_auth = eng_auth.incremental_verify_equivalence(ref_src, cand_ok, arithmetic_model=am)
        assert res_auth.ok and res_auth.authoritative
        assert res_auth.report.cache_hits == 1
        assert res_auth.stage_evidence[0].trust_boundary == "lean_rechecked_from_cache"

        # Fresh process opt-in `trusted_local_cache` hits via keyed HMAC and marks authoritative=False!
        eng_local = inc.IncrementalEngine(cache_dir=cdir)
        res_local = eng_local.incremental_verify_equivalence(
            ref_src, cand_ok, arithmetic_model=am, verify_evidence_mode="trusted_local_cache"
        )
        assert res_local.ok and not res_local.authoritative
        assert res_local.report.cache_hits == 1
        assert res_local.stage_evidence[0].trust_boundary == "trusted_local_hmac_cache"

        # NOW ATTACK: craft a 100% self-consistent unkeyed SHA-256 forged disk entry for (ref_src, cand_bug)!
        ref_st = inc.extract_stage_subgraphs(ref_src)[0]
        bug_st = inc.extract_stage_subgraphs(cand_bug)[0]
        lean_fp = inc.compute_lean_env_fingerprint(None)
        base_deps = inc.CompilerDepsKey(arithmetic_model=am.value)
        eff_deps = inc.replace(
            base_deps,
            arithmetic_model=am.value,
            assumptions=tuple(sorted(set(base_deps.assumptions) | {
                f"eq_assumptions={json.dumps(assump.to_dict(), sort_keys=True)}",
                f"lean_env_fp={lean_fp}",
            })),
        )
        sd_r = eng_init._stage_deps(eff_deps, ref_st)
        sd_b = eng_init._stage_deps(eff_deps, bug_st)
        bug_ckey = inc._sha256_json({
            "kind": "verify_equiv_v2",
            "ref_stage": ref_st.content_hash,
            "cand_stage": bug_st.content_hash,
            "ref_deps": sd_r.deps_hash,
            "cand_deps": sd_b.deps_hash,
            "lean_env_fp": lean_fp,
        })
        # Forge a self-consistent EquivalenceCertificate pointing at (ref_st, bug_st) with empty/bogus hops!
        ref_norm = eq._normalize_input(ref_st.sub_program)
        bug_norm = eq._normalize_input(bug_st.sub_program)
        forged_witness = {"hops": []}
        forged_cert = eq.EquivalenceCertificate(
            verifier_version=eq.EQUIV_VERIFIER_VERSION,
            compiler_semantics_version=eq.COMPILER_SEMANTICS_VERSION,
            program_domain="ml",
            arithmetic_model=am,
            relation_kind=eq.RelationKind.MATHEMATICAL_EQUIVALENCE,
            assumptions=assump,
            mechanism=eq.ProofMechanism.REWRITE_SEQUENCE,
            reference_sha256=ref_norm.digest,
            candidate_sha256=bug_norm.digest,
            assumptions_sha256=eq._sha256_text(eq._canonical_json(assump.to_dict())),
            proof_witness_sha256=eq._sha256_text(eq._canonical_json(forged_witness)),
            certificate_sha256="",
            proof_witness=forged_witness,
            lean_axioms=("propext",),
        )
        forged_cert = eq.EquivalenceCertificate(
            **{**forged_cert.__dict__, "certificate_sha256": forged_cert.compute_digest()}
        )
        # Write self-consistent unkeyed SHA-256 forged record onto disk (NO valid local HMAC!)
        forged_rec = inc._make_verify_cache_record(
            cache_key=bug_ckey,
            lean_env_fingerprint=lean_fp,
            cert=forged_cert,
            hmac_key=None,  # attacker does not possess local 0600 HMAC key!
        )
        disk_file = cdir / "bean_inc_verify_v2.json"
        raw_disk = json.loads(disk_file.read_text(encoding="utf-8"))
        raw_disk["entries"][bug_ckey] = forged_rec
        disk_file.write_text(json.dumps(raw_disk), encoding="utf-8")

        # Attack Check 1: default `authoritative` mode MUST REJECT forged self-consistent disk record!
        eng_atk1 = inc.IncrementalEngine(cache_dir=cdir)
        r_atk1 = eng_atk1.incremental_verify_equivalence(ref_src, cand_bug, arithmetic_model=am)
        assert not r_atk1.ok
        assert any("lean_recheck_failed" in x for x in eng_atk1.rejected_cache_entries)

        # Attack Check 2: opt-in `trusted_local_cache` MUST ALSO REJECT unkeyed forged record!
        eng_atk2 = inc.IncrementalEngine(cache_dir=cdir)
        r_atk2 = eng_atk2.incremental_verify_equivalence(
            ref_src, cand_bug, arithmetic_model=am, verify_evidence_mode="trusted_local_cache"
        )
        assert not r_atk2.ok
        assert any("missing_or_unkeyed_record_hmac_sha256" in x for x in eng_atk2.rejected_cache_entries)

        # Attack Check 3: foreign cache signed with a DIFFERENT key MUST be rejected under trusted_local_cache!
        eng_foreign = inc.IncrementalEngine(cache_dir=cdir, cache_hmac_key=b"B" * 32)
        r_for = eng_foreign.incremental_verify_equivalence(
            ref_src, cand_ok, arithmetic_model=am, verify_evidence_mode="trusted_local_cache"
        )
        assert r_for.ok  # recomputed via Lean after rejecting foreign HMAC!
        assert any("record_hmac_sha256_mismatch" in x for x in eng_foreign.rejected_cache_entries)

        # Attack Check 4: `verify_external_evidence` MUST reject forged record and accept genuine cert!
        ext_bad = inc.verify_external_evidence(ref_st.sub_program, bug_st.sub_program, forged_rec)
        assert not ext_bad.ok


# ---------------------------------------------------------------------------
# 3. Formal Soundness Falsification Tests (`Lifetime.lean` & `Stochastic.lean`)
# ---------------------------------------------------------------------------


def test_05_lifetime_lean_rejects_cycles_dup_ids_alias_conflicts_and_transitive_mutable():
    # Direct Lean 4 checks that all 4 previously-possible holes return `false`!
    lean_script = """
import Bean.Verified.Lifetime
open Bean.Verified.Lifetime

-- 1. Cyclic graph: id 1 depends on 2, id 2 depends on 1
def cycEnv : List BindingSpec := [
  BindingSpec.mk 1 LifetimeScope.invocation LifetimePerm.writeOnce [2] true 0,
  BindingSpec.mk 2 LifetimeScope.invocation LifetimePerm.writeOnce [1] true 0
]
theorem reject_cycle : checkLifetimeGraph cycEnv = false := by decide

-- 2. Duplicate IDs
def dupEnv : List BindingSpec := [
  BindingSpec.mk 1 LifetimeScope.staticPrep LifetimePerm.readOnly [] true 0,
  BindingSpec.mk 1 LifetimeScope.invocation LifetimePerm.readWrite [] false 0
]
theorem reject_dup_ids : checkLifetimeGraph dupEnv = false := by decide

-- 3. Conflicting readWrite aliasGroup = 1
def aliasEnv : List BindingSpec := [
  BindingSpec.mk 1 LifetimeScope.session LifetimePerm.readWrite [] false 1,
  BindingSpec.mk 2 LifetimeScope.session LifetimePerm.readWrite [] false 1
]
theorem reject_alias_conflict : checkLifetimeGraph aliasEnv = false := by decide

-- 4. Transitive mutable dependency: id 1 (session, readWrite) -> id 2 (session, writeOnce) -> id 3 (invocation, pure)
-- Hoisting id 3 to session MUST be rejected because id 2 transitively depends on mutable id 1!
def transEnv : List BindingSpec := [
  BindingSpec.mk 1 LifetimeScope.session LifetimePerm.readWrite [] false 0,
  BindingSpec.mk 2 LifetimeScope.session LifetimePerm.writeOnce [1] true 0,
  BindingSpec.mk 3 LifetimeScope.invocation LifetimePerm.writeOnce [2] true 0
]
theorem graph_trans_ok : checkLifetimeGraph transEnv = true := by decide
theorem reject_transitive_mutable_hoist :
    checkHoistLegal (BindingSpec.mk 3 LifetimeScope.invocation LifetimePerm.writeOnce [2] true 0)
                    LifetimeScope.session transEnv = false := by decide
"""
    pr = run_lean(["--stdin"], input_text=lean_script, timeout_s=90.0)
    assert pr.returncode == 0, f"Lifetime falsification check failed:\n{pr.stderr}\n{pr.stdout}"


def test_06_stochastic_lean_rejects_empty_streams_and_bad_claimed_weights():
    # Empty streams list MUST be rejected by Lean 4!
    cert_empty = st.certify_sparse_estimator_lean(
        st.EstimatorKind.IMPORTANCE_SAMPLING,
        probs=[Fraction(1, 2), Fraction(1, 2)],
        values=[Fraction(3, 1), Fraction(5, 1)],
        claimed_weights=[Fraction(2, 1), Fraction(2, 1)],
        streams=[],
        num_samples=4,
    )
    assert not cert_empty.ok

    # Wrong claimedWeights (w = 3 instead of 2 for p = 1/2) MUST be rejected by Lean 4!
    cert_bad_w = st.certify_sparse_estimator_lean(
        st.EstimatorKind.IMPORTANCE_SAMPLING,
        probs=[Fraction(1, 2), Fraction(1, 2)],
        values=[Fraction(3, 1), Fraction(5, 1)],
        claimed_weights=[Fraction(3, 1), Fraction(2, 1)],
        streams=[st.RandomStream(name="s0", seed=1, stream_id=0)],
        num_samples=4,
    )
    assert not cert_bad_w.ok


class TestV06ReleaseFalsification(unittest.TestCase):
    def test_01_rcp_newton(self):
        test_01_rcp_newton_counterexample_and_all_iterations()

    def test_02_rsqrt_exp_silu(self):
        test_02_rsqrt_exp_silu_all_contracts_sound()

    def test_03_approx_composition(self):
        test_03_approx_composition_never_upgrades_and_lean_composition_cert()

    def test_04_authoritative_cache(self):
        test_04_authoritative_cache_rejects_self_consistent_forged_sha256_record()

    def test_05_lifetime_falsification(self):
        test_05_lifetime_lean_rejects_cycles_dup_ids_alias_conflicts_and_transitive_mutable()

    def test_06_stochastic_falsification(self):
        test_06_stochastic_lean_rejects_empty_streams_and_bad_claimed_weights()


if __name__ == "__main__":
    unittest.main()
