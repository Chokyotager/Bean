"""Tests for Bean v0.6 Expansion Part 2: First-Class Numerical Approximation Contracts."""

from __future__ import annotations

import math
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import bean_approx as ap
from bean_ast import parse_bean_source
from bean_interp import interpret_bean
from bean_typecheck import typecheck_program


def test_contract_and_spec_exact_lossless_serialization():
    spec, _ = ap.make_exp_poly_approx(lean_certify=False)
    # Perturb with an exact non-terminating float to verify bit-exact hex round-trip
    weird_coeff = 1.0 / 3.0 + 1e-16
    spec2 = ap.ApproxSpec(
        kind=ap.ApproxKind.POLYNOMIAL,
        contract=spec.contract,
        coeffs=(weird_coeff, 1.0 / 7.0, -math.pi / 11.0),
    )
    d = spec2.to_dict()
    reloaded = ap.ApproxSpec.from_dict(d)
    assert reloaded.coeffs == spec2.coeffs
    assert reloaded.digest() == spec2.digest()
    assert reloaded.contract.digest() == spec2.contract.digest()


def test_all_eight_approx_kinds_parse_typecheck_and_execute_cpu():
    base_contract = ap.ApproxContract(
        name="demo",
        target_function="demo",
        domain_lo=-1.0,
        domain_hi=1.0,
        abs_error=0.1,
        guarantee_level=ap.GuaranteeLevel.ANALYTICALLY_ESTIMATED,
    )
    specs = [
        ap.ApproxSpec(ap.ApproxKind.POLYNOMIAL, base_contract, coeffs=(1.0, 0.5, 0.125)),
        ap.ApproxSpec(ap.ApproxKind.RATIONAL, base_contract, coeffs=(1.0, 0.5), den_coeffs=(1.0, -0.5)),
        ap.ApproxSpec(
            ap.ApproxKind.PIECEWISE,
            base_contract,
            breakpoints=(0.0,),
            segment_polys=((0.0, 0.5), (0.0, 1.5)),
        ),
        ap.ApproxSpec(
            ap.ApproxKind.LUT_INTERP,
            base_contract,
            lut_lo=-1.0,
            lut_hi=1.0,
            lut_values=(0.0, 0.5, 1.0, 0.5, 0.0),
        ),
        ap.make_exp_range_reduced_approx(),
        ap.make_rsqrt_newton_approx(iterations=3),
        ap.ApproxSpec(
            ap.ApproxKind.MIXED_PRECISION,
            base_contract,
            coeffs=(1.0, 1.0, 0.5),
            inner_dtype="f64",
            outer_dtype="f32",
        ),
        ap.ApproxSpec(
            ap.ApproxKind.ADAPTIVE_CONDITIONAL,
            base_contract,
            adaptive_threshold=0.25,
            fast_coeffs=(1.0, 1.0),
            accurate_coeffs=(1.0, 1.0, 0.5, 1.0 / 6.0),
        ),
    ]
    xs = [-0.8, -0.2, 0.0, 0.2, 0.8]
    for idx, sp in enumerate(specs):
        src = ap.build_approx_bean_program(sp, kernel_name=f"approx_k{idx}")
        prog = parse_bean_source(src)
        typed = typecheck_program(prog)
        in_xs = [0.5 + 0.3 * i for i in range(len(xs))] if sp.kind == ap.ApproxKind.ITERATIVE_REFINEMENT else xs
        env = interpret_bean(typed, {"X": list(in_xs), "Y": [0.0] * len(in_xs)}, {"N": len(in_xs)})
        assert len(env["Y"]) == len(in_xs)
        assert all(math.isfinite(float(v)) for v in env["Y"])


def test_three_distinct_mathematical_functions_executable_accuracy():
    # 1. Transcendental: exp(x) (polynomial on [-0.5, 0.5] and range-reduced on [-4, 4])
    exp_poly, _ = ap.make_exp_poly_approx(lean_certify=False)
    rep_exp = ap.evaluate_approx_empirical(exp_poly, math.exp, n_samples=129)
    assert rep_exp.guarantee_level == ap.GuaranteeLevel.EMPIRICALLY_OBSERVED
    assert rep_exp.max_abs_error < 3e-5
    assert rep_exp.monotonic_observed
    assert rep_exp.positivity_observed
    assert rep_exp.nan_inf_propagated

    exp_rr = ap.make_exp_range_reduced_approx()
    rep_rr = ap.evaluate_approx_empirical(exp_rr, math.exp, n_samples=129)
    assert rep_rr.guarantee_level == ap.GuaranteeLevel.EMPIRICALLY_OBSERVED
    assert rep_rr.max_rel_error < 5e-5
    assert rep_rr.positivity_observed

    # 2. Activation: silu(x) = x / (1 + exp(-x)) on [-4, 4]
    silu_pw = ap.make_silu_piecewise_approx()
    silu_ref = lambda x: x / (1.0 + math.exp(-x))
    rep_silu = ap.evaluate_approx_empirical(silu_pw, silu_ref, n_samples=129)
    assert rep_silu.guarantee_level == ap.GuaranteeLevel.EMPIRICALLY_OBSERVED
    assert rep_silu.max_abs_error < 0.025

    # 3. Reciprocal square root & reciprocal via Newton-Raphson on [0.5, 2.0]
    rsqrt_nr = ap.make_rsqrt_newton_approx(iterations=3)
    rep_rsqrt = ap.evaluate_approx_empirical(rsqrt_nr, lambda x: 1.0 / math.sqrt(x), n_samples=129)
    assert rep_rsqrt.guarantee_level == ap.GuaranteeLevel.EMPIRICALLY_OBSERVED
    assert rep_rsqrt.max_abs_error < 1e-5
    assert rep_rsqrt.monotonic_observed and rep_rsqrt.positivity_observed

    rcp_nr = ap.make_rcp_newton_approx(iterations=4)
    rep_rcp = ap.evaluate_approx_empirical(rcp_nr, lambda x: 1.0 / x, n_samples=129)
    assert rep_rcp.guarantee_level == ap.GuaranteeLevel.EMPIRICALLY_OBSERVED
    assert rep_rcp.max_abs_error < 1e-5


def test_lean4_certified_nontrivial_exp_bound_and_adversarial_rejection():
    spec, cert = ap.make_exp_poly_approx(lean_certify=True)
    assert cert is not None
    assert cert.lean_verified is True, f"Lean certification failed: {cert.lean_error}"
    assert cert.guarantee_level == ap.GuaranteeLevel.FORMALLY_CERTIFIED_APPROX
    assert spec.contract.guarantee_level == ap.GuaranteeLevel.FORMALLY_CERTIFIED_APPROX
    # Check nontrivial tight bound (< 3e-5) and explicit separation of truncation & impl rounding
    assert cert.eps_poly_float() > 0.0
    assert cert.eps_trunc_float() > 0.0
    assert cert.total_eps_float() < 3e-5
    assert cert.impl_rounding_ulp == 6
    assert cert.impl_dtype == "f32"

    # Independent re-verification succeeds
    ok, msg = ap.verify_approx_certificate(cert)
    assert ok, msg

    # Adversarial 1: tampered digest must be rejected
    tampered = ap.ApproxCertificate(
        **{**{f: getattr(cert, f) for f in cert.__dataclass_fields__}, "total_eps": (1, 10**9)}
    )
    ok_t, msg_t = ap.verify_approx_certificate(tampered)
    assert not ok_t
    assert "digest" in msg_t.lower()

    # Adversarial 2: claiming an impossibly tight real bound (1e-9) MUST fail Lean 4 validation
    bad_cert = ap.certify_poly_approx_lean(
        target_function="exp",
        domain_lo=Fraction(-1, 2),
        domain_hi=Fraction(1, 2),
        p_approx=[Fraction(1), Fraction(1), Fraction(1, 2)],
        p_ref_taylor=[Fraction(1), Fraction(1), Fraction(1, 2), Fraction(1, 6), Fraction(1, 24)],
        eps_trunc=Fraction(1, 1000),
        total_eps=Fraction(1, 10**9),  # impossible!
        n_subdivisions=4,
    )
    assert not bad_cert.lean_verified
    assert bad_cert.guarantee_level == ap.GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED


def test_compositional_error_propagation_and_explicit_rejection():
    # Inner: exp(x) on [-0.5, 0.5] -> output in [0.6065, 1.6487] ⊂ [0.5, 2.0]
    exp_spec, cert = ap.make_exp_poly_approx(lean_certify=True)
    assert cert is not None and cert.lean_verified
    # Outer: rsqrt(y) on [0.5, 2.0] with Lipschitz <= 1.45
    rsqrt_spec = ap.make_rsqrt_newton_approx(iterations=3)

    comp = ap.compose_approx_contracts(exp_spec.contract, rsqrt_spec.contract)
    assert comp.ok and comp.contract is not None
    # Inner is FORMALLY_CERTIFIED_APPROX, outer is ANALYTICALLY_ESTIMATED -> weaker wins!
    assert comp.guarantee_level == ap.GuaranteeLevel.ANALYTICALLY_ESTIMATED
    expected_bound = rsqrt_spec.contract.lipschitz_bound * exp_spec.contract.abs_error + rsqrt_spec.contract.abs_error
    assert math.isclose(comp.composed_abs_error, expected_bound, rel_tol=1e-12)

    # Verify empirical composed error actually respects the derived bound
    for x in [-0.5, -0.25, 0.0, 0.25, 0.5]:
        y_hat = sum(c * (x ** k) for k, c in enumerate(exp_spec.coeffs))
        z_hat = 1.54 - 0.45 * y_hat
        for _ in range(3):
            z_hat = z_hat * (1.5 - 0.5 * y_hat * z_hat * z_hat)
        z_true = 1.0 / math.sqrt(math.exp(x))
        assert abs(z_hat - z_true) <= comp.composed_abs_error

    # Rejection 1: domain escape (range-reduced exp outputs up to 54.6, outside [0.5, 2.0])
    bad_dom = ap.compose_approx_contracts(ap.make_exp_range_reduced_approx().contract, rsqrt_spec.contract)
    assert not bad_dom.ok
    assert bad_dom.guarantee_level == ap.GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED
    assert "escapes" in bad_dom.reason.lower()

    # Rejection 2: missing Lipschitz bound on outer
    no_lip_outer = ap.ApproxContract(
        name="no_lip",
        target_function="rsqrt",
        domain_lo=0.5,
        domain_hi=2.0,
        abs_error=1e-5,
        lipschitz_bound=None,
        guarantee_level=ap.GuaranteeLevel.ANALYTICALLY_ESTIMATED,
    )
    bad_lip = ap.compose_approx_contracts(exp_spec.contract, no_lip_outer)
    assert not bad_lip.ok
    assert bad_lip.guarantee_level == ap.GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED


def test_mutation_respects_bounds_and_drops_guarantee():
    rng = random.Random(42)
    spec, _ = ap.make_exp_poly_approx(lean_certify=False)
    cur = spec
    for _ in range(20):
        cur, _op = ap.mutate_approx_spec(cur, rng)
        assert cur.contract.guarantee_level == ap.GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED
        assert len(cur.coeffs) - 1 <= cur.bounds.max_degree
        # Mutated program still parses & typechecks!
        prog = parse_bean_source(ap.build_approx_bean_program(cur, kernel_name="mut_exp"))
        typecheck_program(prog)


def test_cuda_real_execution_of_exp_silu_rsqrt_when_available():
    try:
        import torch
        if not torch.cuda.is_available():
            return
    except Exception:
        return

    import ctypes
    import bean_emit
    import bean_lower
    import bean_nvrtc
    from bean_sched import derive_schedule_schema

    eng = bean_nvrtc.get_default_engine()
    props = torch.cuda.get_device_properties(0)
    arch = f"sm_{props.major}{props.minor}"

    cases = [
        ("exp_poly", ap.make_exp_poly_approx(lean_certify=False)[0], math.exp, -0.5, 0.5, 5e-5),
        ("silu_pw", ap.make_silu_piecewise_approx(), lambda x: x / (1.0 + math.exp(-x)), -4.0, 4.0, 0.025),
        ("rsqrt_nr3", ap.make_rsqrt_newton_approx(3), lambda x: 1.0 / math.sqrt(x), 0.5, 2.0, 1e-5),
    ]
    n = 131  # non-aligned odd size
    for name, sp, ref_fn, lo, hi, tol in cases:
        kname = f"cuda_{name}"
        src = ap.build_approx_bean_program(sp, kernel_name=kname)
        prog = parse_bean_source(src)
        typed = typecheck_program(prog)
        schema = derive_schedule_schema(typed, "cuda")
        sched = schema.unpack(schema.default_vector())
        km = bean_lower.lower_typed_program(typed, "cuda", sched, [])
        cu = bean_emit.emit_cuda(km, kname)
        res = eng.compile(cu, arch=arch, name=kname, prefer_cubin=True)
        mod = eng.load(res, device_index=0)
        try:
            x = torch.linspace(lo, hi, n, dtype=torch.float32, device="cuda").contiguous()
            y = torch.zeros(n, dtype=torch.float32, device="cuda").contiguous()
            args = []
            for p in km.params:
                if p.name == "X":
                    args.append(ctypes.c_void_p(x.data_ptr()))
                elif p.name == "Y":
                    args.append(ctypes.c_void_p(y.data_ptr()))
            for _d in km.dim_args:
                args.append(ctypes.c_int(int(n)))
            blk = int(km.block_size) if getattr(km, "block_size", None) else 256
            grid = ((n + blk - 1) // blk, 1, 1)
            mod.launch(kname, grid, (blk, 1, 1), args)
            torch.cuda.synchronize()
            got = y.cpu().tolist()
            expected = [ref_fn(float(v)) for v in x.cpu().tolist()]
            max_err = max(abs(a - b) for a, b in zip(got, expected))
            assert max_err <= tol, f"{name} CUDA max_err={max_err} > {tol}"
        finally:
            mod.unload()


class TestV06E2ApproxContracts(unittest.TestCase):
    def test_serialization(self):
        test_contract_and_spec_exact_lossless_serialization()

    def test_all_eight_kinds(self):
        test_all_eight_approx_kinds_parse_typecheck_and_execute_cpu()

    def test_three_functions(self):
        test_three_distinct_mathematical_functions_executable_accuracy()

    def test_lean4_cert(self):
        test_lean4_certified_nontrivial_exp_bound_and_adversarial_rejection()

    def test_composition(self):
        test_compositional_error_propagation_and_explicit_rejection()

    def test_mutation(self):
        test_mutation_respects_bounds_and_drops_guarantee()

    def test_cuda_real(self):
        test_cuda_real_execution_of_exp_silu_rsqrt_when_available()


if __name__ == "__main__":
    unittest.main()
