#!/usr/bin/env python3
"""Bean v0.7 M1 — Mathematical and Computational Abstraction Tests."""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_exec
from bean_abstract import (
    AlgebraicLaw,
    BeanAbstractionError,
    BeanFunction,
    BeanModule,
    EBin,
    EConst,
    EUn,
    EVar,
    FnType,
    LawStatus,
    MAX_MONOID,
    MonoidSpec,
    NoneVal,
    ONLINE_SOFTMAX_MONOID,
    OptionType,
    RecordType,
    RecordVal,
    RefinementType,
    STANDARD_SEMIRING,
    SUM_MONOID,
    ScalarType,
    TROPICAL_MIN_PLUS_SEMIRING,
    TaggedUnionType,
    TraitDef,
    TraitImpl,
    TraitRegistry,
    TupleType,
    TypeVar,
    VariantVal,
    WELFORD_VARIANCE_MONOID,
    Some,
    bounded_fixpoint,
    bounded_mutual_recurse,
    bounded_recurse,
    compose,
    divide_and_conquer_reduce,
    generic_filter,
    generic_fold,
    generic_map,
    generic_reduce,
    generic_scan,
    generic_unfold,
    generic_zip,
    make_closure,
    match_variant,
    monomorphise_elementwise_to_bean,
    monomorphise_row_reduce_to_bean,
    monomorphise_semiring_matmul_to_bean,
    semiring_matmul,
    test_monoid_laws_empirically,
    unify_types,
)


def test_functional_abstraction_closures_composition_and_bounded_recursion() -> None:
    # 1. Lexically scoped closure + explicit capture check
    scale_shift = make_closure(
        "scale_shift",
        params=("x",),
        body_expr=EBin("+", EBin("*", EVar("x"), EVar("alpha")), EVar("beta")),
        captures={"alpha": 2.5, "beta": -1.0},
    )
    assert abs(scale_shift(4.0) - 9.0) < 1e-12

    # Uncaptured free variable MUST fail
    try:
        make_closure("bad", ("x",), EBin("+", EVar("x"), EVar("secret")), {})
        raise AssertionError("Expected BeanAbstractionError on uncaptured variable")
    except BeanAbstractionError:
        pass

    # 2. Partial application / currying + composition
    add_mul = BeanFunction(
        "add_mul",
        ("a", "b"),
        body_expr=EBin("+", EBin("*", EVar("a"), EConst(3.0)), EVar("b")),
    )
    curried = add_mul(2.0)  # partial application!
    assert isinstance(curried, BeanFunction) and abs(curried(5.0) - 11.0) < 1e-12

    sq = BeanFunction("sq", ("x",), body_expr=EBin("*", EVar("x"), EVar("x")))
    fused = compose(sq, scale_shift)
    assert abs(fused(4.0) - 81.0) < 1e-12

    # Zero-cost monomorphisation + native CPU execution!
    prog = monomorphise_elementwise_to_bean("fused_closure_sq", fused, rank=2)
    art = bean_exec.compile(prog, target="cpu")
    with art.load() as h:
        xs = [0.0, 1.0, 2.0, 4.0]
        res = h.execute({"X": xs}, dims={"D0": 2, "D1": 2})
        expected = [fused(x) for x in xs]
        assert max(abs(a - b) for a, b in zip(res.outputs["Y"], expected)) < 1e-5

    # 3. Structurally terminating recursion + mutual recursion
    fact = bounded_recurse(
        "fact",
        lambda self, n: 1 if n <= 1 else n * self(n - 1),
        max_depth=20,
        measure_fn=lambda n: n,
    )
    assert fact(6) == 720

    # Non-decreasing measure MUST fail cleanly
    bad_rec = bounded_recurse("bad", lambda self, n: self(n), max_depth=10, measure_fn=lambda n: n)
    try:
        bad_rec(5)
        raise AssertionError("Expected non-decreasing structural measure rejection")
    except BeanAbstractionError:
        pass

    eo = bounded_mutual_recurse(
        {
            "is_even": lambda env, n: True if n == 0 else env["is_odd"](n - 1),
            "is_odd": lambda env, n: False if n == 0 else env["is_even"](n - 1),
        },
        max_depth=32,
    )
    assert eo["is_even"](10) is True and eo["is_odd"](9) is True
    print("  [PASS] Functional abstraction (closures, currying, composition, zero-cost native lowering, bounded recursion)")


def test_type_data_traits_and_modules() -> None:
    # Records, tagged unions, Option + exhaustiveness checking
    opt_f32 = OptionType(ScalarType("f32"))
    assert match_variant(Some(3.5), {"Some": lambda v: v * 2.0, "None": lambda _: 0.0}, opt_f32) == 7.0
    assert match_variant(NoneVal(), {"Some": lambda v: v * 2.0, "None": lambda _: -1.0}, opt_f32) == -1.0

    # Missing match arm rejected when union type supplied
    try:
        match_variant(Some(1.0), {"Some": lambda v: v}, opt_f32)
        raise AssertionError("Expected non-exhaustive match rejection")
    except BeanAbstractionError:
        pass

    rec = RecordVal("Stats", (("mean", 1.5), ("var", 0.25)))
    assert rec.get("mean") == 1.5

    # Parametric unification
    t_a = TypeVar("T")
    pat = FnType((TupleType((t_a, t_a)),), t_a)
    conc = FnType((TupleType((ScalarType("f32"), ScalarType("f32"))),), ScalarType("f32"))
    subst = unify_types(pat, conc)
    assert subst["T"] == ScalarType("f32")

    # Refinement type
    pos_f32 = RefinementType(ScalarType("f32"), "x > 0", lambda x: x > 0.0)
    pos_f32.validate(1.0)
    try:
        pos_f32.validate(-0.5)
        raise AssertionError("Expected refinement violation")
    except BeanAbstractionError:
        pass

    # Traits with associated types
    reg = TraitRegistry()
    reg.define_trait(TraitDef("Numeric", "Self", ("zero", "add"), ("Accum",)))
    reg.register_impl(
        TraitImpl(
            "Numeric",
            ScalarType("f32"),
            {"zero": lambda: 0.0, "add": lambda a, b: a + b},
            {"Accum": ScalarType("f64")},
        )
    )
    impl = reg.resolve("Numeric", ScalarType("f32"))
    assert impl.methods["add"](2.0, 3.0) == 5.0 and impl.associated_type_bindings["Accum"] == ScalarType("f64")

    # Modules & visibility
    m_math = BeanModule("math_lib")
    m_math.define("pi", 3.14159265, public=True)
    m_math.define("_secret", 42, public=False)
    m_user = BeanModule("user_mod")
    m_user.import_module("M", m_math)
    assert abs(m_user.lookup("M.pi") - 3.14159265) < 1e-8
    try:
        m_user.lookup("M._secret")
        raise AssertionError("Expected private symbol access rejection")
    except BeanAbstractionError:
        pass
    print("  [PASS] Type & data abstraction (ADTs, Option, unification, refinement, traits, modules)")


def test_algebraic_structures_generic_reductions_and_semirings() -> None:
    # 1. Generic reduction instantiated with Sum, Max, OnlineSoftmax, and user-defined Welford structured monoid
    xs = [1.0, 2.0, 4.0, 3.0, 5.0]
    assert abs(generic_reduce(SUM_MONOID, xs) - 15.0) < 1e-12
    assert abs(divide_and_conquer_reduce(SUM_MONOID, xs) - 15.0) < 1e-12
    assert abs(generic_reduce(MAX_MONOID, xs) - 5.0) < 1e-12

    # Online softmax monoid vs exact two-pass softmax weighted average
    scores = [1.0, 3.0, 2.0, -1.0]
    vals = [10.0, 20.0, 30.0, 40.0]
    pairs = list(zip(scores, vals))
    seq_sm = generic_reduce(ONLINE_SOFTMAX_MONOID, pairs, apply_project=True)
    par_sm = divide_and_conquer_reduce(ONLINE_SOFTMAX_MONOID, pairs, apply_project=True)
    m = max(scores)
    ws = [math.exp(s - m) for s in scores]
    ref_sm = sum(w * v for w, v in zip(ws, vals)) / sum(ws)
    assert abs(seq_sm - ref_sm) < 1e-12 and abs(par_sm - ref_sm) < 1e-12

    # User-defined structured monoid (Welford parallel mean + variance)
    w_seq = generic_reduce(WELFORD_VARIANCE_MONOID, xs, apply_project=True)
    w_par = divide_and_conquer_reduce(WELFORD_VARIANCE_MONOID, xs, apply_project=True)
    ref_mean = sum(xs) / len(xs)
    ref_var = sum((x - ref_mean) ** 2 for x in xs) / len(xs)
    assert abs(w_seq[0] - ref_mean) < 1e-12 and abs(w_seq[1] - ref_var) < 1e-12
    assert abs(w_par[0] - ref_mean) < 1e-12 and abs(w_par[1] - ref_var) < 1e-12

    # Law provenance check: FORMALLY_PROVEN without proof_ref MUST fail!
    try:
        AlgebraicLaw("fake_proof", "associative", LawStatus.FORMALLY_PROVEN, proof_ref=None)
        raise AssertionError("Expected rejection of unproven FORMALLY_PROVEN law")
    except BeanAbstractionError:
        pass

    # Empirical law check detects non-associative operator!
    non_assoc = MonoidSpec("Sub", ScalarType("f32"), combine=lambda a, b: a - b, identity=0.0)
    ok_bad, viols = test_monoid_laws_empirically(non_assoc, [1.0, 2.0, 3.0])
    assert not ok_bad and len(viols) >= 1
    ok_good, _ = test_monoid_laws_empirically(SUM_MONOID, [1.0, 2.0, 3.0, -4.0])
    assert ok_good

    # 2. Polymorphic semiring matmul on BOTH StandardReal and TropicalMinPlus (shortest paths!)
    A = [[0.0, 2.0, 10.0], [10.0, 0.0, 3.0], [10.0, 10.0, 0.0]]
    B = [[0.0, 4.0, 10.0], [10.0, 0.0, 1.0], [10.0, 10.0, 0.0]]
    C_std = semiring_matmul(STANDARD_SEMIRING, A, B)
    C_trop = semiring_matmul(TROPICAL_MIN_PLUS_SEMIRING, A, B)
    # In tropical (min, +), path 0->1->2 has cost 2 + 1 = 3 < 10; in standard (+, *), 0*10 + 2*1 + 10*0 = 2
    assert C_trop[0][2] == 3.0 and C_std[0][2] == 2.0

    # Lower BOTH semirings to native CPU BeanPrograms and execute!
    for sr, ref_mat, kname in (
        (STANDARD_SEMIRING, C_std, "sr_std_mm"),
        (TROPICAL_MIN_PLUS_SEMIRING, C_trop, "sr_trop_mm"),
    ):
        p_mm = monomorphise_semiring_matmul_to_bean(kname, sr)
        with bean_exec.compile(p_mm, target="cpu").load() as h:
            r = h.execute({"A": A, "B": B}, dims={"M": 3, "K": 3, "N": 3})
            flat_ref = [v for row in ref_mat for v in row]
            assert max(abs(a - b) for a, b in zip(r.outputs["C"], flat_ref)) < 1e-4

    # 3. Row reduction monomorphisation + unfold + fixpoint + generic combinators
    p_red = monomorphise_row_reduce_to_bean("row_sum_sq", SUM_MONOID, BeanFunction("sq", ("x",), body_expr=EBin("*", EVar("x"), EVar("x"))))
    with bean_exec.compile(p_red, target="cpu").load() as h:
        r = h.execute({"X": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}, dims={"M": 2, "N": 3})
        assert abs(r.outputs["Y"][0] - 14.0) < 1e-5 and abs(r.outputs["Y"][1] - 77.0) < 1e-5

    assert generic_unfold(lambda s: None if s >= 5 else (s * s, s + 1), 1) == [1, 4, 9, 16]
    assert generic_scan(SUM_MONOID, [1.0, 2.0, 3.0], inclusive=True) == [1.0, 3.0, 6.0]
    assert generic_scan(SUM_MONOID, [1.0, 2.0, 3.0], inclusive=False) == [0.0, 1.0, 3.0]
    assert generic_filter(lambda x: x > 2, generic_map(lambda x: x + 1, [1, 2, 3])) == [3, 4]
    assert generic_zip([1, 2], ["a", "b"]) == [(1, "a"), (2, "b")]
    assert generic_fold(lambda a, b: a + b, 0, [1, 2, 3, 4]) == 10
    # Newton sqrt(2) via bounded_fixpoint
    val, iters, conv = bounded_fixpoint(lambda x: 0.5 * (x + 2.0 / x), 1.0, lambda a, b: abs(a - b) < 1e-12)
    assert conv and abs(val - math.sqrt(2.0)) < 1e-11 and iters < 20
    print("  [PASS] Algebraic structures, generic reductions, tropical/standard semiring native lowering, fixpoint")


if __name__ == "__main__":
    print("=== Bean v0.7 M1: Mathematical & Computational Abstraction ===")
    test_functional_abstraction_closures_composition_and_bounded_recursion()
    test_type_data_traits_and_modules()
    test_algebraic_structures_generic_reductions_and_semirings()
    print("ALL M1 TESTS PASSED!")
