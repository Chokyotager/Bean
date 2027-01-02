#!/usr/bin/env python3
"""Bean v0.7 M2 & M3 — Typed Reflection, Hygienic Metaprogramming & Compiler Extensibility Tests."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_exec
from bean_ast import BinOp, IndexExpr, LetExpr, LetStmt, NumLit, Param, ParStmt, StoreStmt, UnaryOp, VarRef, parse_bean_source
from bean_reflect import (
    BeanMetaprogram,
    HygienicMacro,
    MetaOp,
    QuotedExpr,
    QuotedProgram,
    SpliceHole,
    StageLevel,
    StagedValue,
    StagingViolationError,
    UnquoteHole,
    alpha_equivalent,
    compose_metaprograms,
    crossover_metaprograms,
    eval_metaprogram,
    hygienic_substitute,
    mutate_metaprogram,
    partial_eval_specialize_scalar,
    reflect_program,
)
from bean_ext import (
    CompilerPassSpec,
    CustomOpSpec,
    CustomTypeSpec,
    ExtensionError,
    ExtensionManifest,
    ExtensionRegistry,
    ExtensionTrustError,
    ExtensionVerificationStatus,
)


def test_typed_quotation_staging_and_hygiene() -> None:
    """Verify quotation/unquotation/splicing, staging separation, and variable-capture-free hygienic macros."""
    # 1. Typed quotation + unquotation with compile-time value
    q = QuotedExpr(BinOp("+", BinOp("*", UnquoteHole("x"), UnquoteHole("scale")), NumLit(1.0)))
    assert q.holes() == {"x", "scale"}
    inst = q.unquote({"x": IndexExpr("X", [VarRef("i")]), "scale": StagedValue(StageLevel.COMPILE_TIME, 3.0)})
    assert isinstance(inst, BinOp)

    # Staging violation: runtime StagedValue MUST NOT enter compile-time unquote!
    try:
        q.unquote({"x": VarRef("a"), "scale": StagedValue(StageLevel.RUNTIME, 3.0)})
        raise AssertionError("Expected StagingViolationError for runtime value in compile-time unquote")
    except StagingViolationError:
        pass

    # 2. QuotedProgram + SpliceHole generates a real executable BeanProgram!
    qprog = QuotedProgram(
        name="gen_affine",
        inputs=(Param("X", "f32", ["N"]),),
        outputs=(Param("Y", "f32", ["N"], is_output=True),),
        body=(
            ParStmt(
                "p0",
                "i",
                "N",
                [
                    SpliceHole("pre_stmts"),
                    StoreStmt("s0", "Y", [VarRef("i")], UnquoteHole("rhs")),
                ],
            ),
        ),
    )
    gen_prog = qprog.splice(
        stmt_splices={"pre_stmts": [LetStmt(["v"], IndexExpr("X", [VarRef("i")]))]},
        expr_holes={"rhs": BinOp("+", BinOp("*", VarRef("v"), NumLit(4.0)), NumLit(2.0))},
    )
    with bean_exec.compile(gen_prog, target="cpu").load() as h:
        r = h.execute({"X": [1.0, 2.0, 3.0]}, dims={"N": 3})
        assert r.outputs["Y"] == [6.0, 10.0, 14.0]

    # 3. Hygienic macro: classic variable-capture trap!
    # Macro defines local `let tmp = a + 1.0 in tmp * b`; caller passes `b = VarRef("tmp")`!
    # Without hygiene, `b` would be captured by the macro's `tmp`!
    mac = HygienicMacro(
        name="add1_mul",
        params=("a", "b"),
        template=LetExpr([LetStmt(["tmp"], BinOp("+", VarRef("a"), NumLit(1.0)))], BinOp("*", VarRef("tmp"), VarRef("b"))),
    )
    expanded = mac.expand([VarRef("x"), VarRef("tmp")])
    assert isinstance(expanded, LetExpr)
    bound_name = expanded.stmts[0].targets[0]
    assert bound_name != "tmp", f"Macro binder was not hygienically renamed: {bound_name}"
    assert isinstance(expanded.result, BinOp) and expanded.result.rhs == VarRef("tmp"), "Caller's free 'tmp' was captured!"

    # Alpha-equivalence check
    e1 = LetExpr([LetStmt(["u"], BinOp("+", VarRef("x"), NumLit(1.0)))], BinOp("*", VarRef("u"), VarRef("u")))
    e2 = LetExpr([LetStmt(["w"], BinOp("+", VarRef("x"), NumLit(1.0)))], BinOp("*", VarRef("w"), VarRef("w")))
    e3 = LetExpr([LetStmt(["w"], BinOp("+", VarRef("y"), NumLit(1.0)))], BinOp("*", VarRef("w"), VarRef("w")))
    assert alpha_equivalent(e1, e2) and not alpha_equivalent(e1, e3)

    # Partial evaluation / compile-time scalar specialization
    src_pe = (
        "bean scale_bias(X: f32[N], alpha: f32) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    Y[i] := X[i] * alpha + (alpha * 0.0)\n"
        "  }\n"
        "}\n"
    )
    spec_p = partial_eval_specialize_scalar(src_pe, "alpha", StagedValue(StageLevel.COMPILE_TIME, 1.0))
    assert len(spec_p.inputs) == 1  # alpha specialized away!
    with bean_exec.compile(spec_p, target="cpu").load() as h:
        assert h.execute({"X": [5.0, -2.0]}, dims={"N": 2}).outputs["Y"] == [5.0, -2.0]
    print("  [PASS] Typed quotation/splicing, staging safety, hygienic macros, alpha-equiv & partial eval")


def test_evolvable_metaprogram_and_lean_certified_pass() -> None:
    """Verify Bean-written metaprogram pass, reflection, mutation/crossover, and Lean 4 certification!"""
    src = (
        "bean poly_unopt(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    Y[i] := (A[i] * C[i] + B[i] * C[i]) * 1.0 + 0.0\n"
        "  }\n"
        "}\n"
    )
    r_before = reflect_program(src)
    assert r_before.expr_node_count >= 10

    # Bean-written optimization metaprogram: eliminate identities + factor common multiplier!
    opt_pass = BeanMetaprogram(
        name="bean_alg_opt",
        ops=(
            MetaOp("elim_add_zero"),
            MetaOp("elim_mul_one"),
            MetaOp("factor_common_mul"),
            MetaOp("const_fold"),
        ),
        max_rounds=4,
    )
    # Round-trip JSON serialization
    opt_pass2 = BeanMetaprogram.from_json(opt_pass.to_json())
    assert opt_pass2.fingerprint() == opt_pass.fingerprint()

    eval_res = eval_metaprogram(opt_pass2, src)
    r_after = reflect_program(eval_res.output_program)
    assert eval_res.changed and r_after.expr_node_count < r_before.expr_node_count

    # Higher-order composition + mutation + crossover of metaprograms
    m_mut = mutate_metaprogram(opt_pass, seed=42)
    m_xo = crossover_metaprograms(opt_pass, m_mut, seed=7)
    m_comp = compose_metaprograms(opt_pass, BeanMetaprogram("clean", (MetaOp("const_fold"),)))
    assert len(m_comp.ops) == len(opt_pass.ops) + 1 and len(m_xo.ops) >= 1

    # Register the Bean-written pass in ExtensionRegistry and verify END-TO-END in Lean 4!
    reg = ExtensionRegistry()
    reg.register_extension(ExtensionManifest(name="alg_ext", version="1.0.0"))
    reg.register_pass(
        CompilerPassSpec(
            name="bean_factor_pass",
            phase="opt",
            metaprogram=opt_pass,
        )
    )
    # Bundle export & reload reproducibility
    bundle_json = reg.export_metaprogram_bundle()
    reg2 = ExtensionRegistry.load_metaprogram_bundle(bundle_json)
    pipe = reg2.run_pass_pipeline(src, ["bean_factor_pass"], certify_lean=True, arithmetic_model="real_algebraic")
    assert pipe.lean_verified_end_to_end is True, f"Expected Lean 4 proof of Bean-written pass: {pipe.verification_detail}"
    assert "bean_factor_pass" in pipe.unverified_passes_run  # Registration itself stays honest!
    print(f"  [PASS] Bean-written metaprogram pass + ExtensionRegistry bundle + live Lean 4 proof ({pipe.verification_detail})")


def test_compiler_extensibility_and_trust_boundary_isolation() -> None:
    """Verify user ops/types, pass dependency ordering, cycle rejection, and trust boundary isolation."""
    reg = ExtensionRegistry()

    # 1. Trust boundary: cannot spoof trusted names or claim LEAN_CERTIFIED without proof_ref!
    try:
        ExtensionManifest(name="lean_verifier", version="1.0.0")
        raise AssertionError("Expected ExtensionTrustError for reserved name 'lean_verifier'")
    except ExtensionTrustError:
        pass
    try:
        ExtensionManifest(name="fake_cert", version="1.0.0", verification_status=ExtensionVerificationStatus.LEAN_CERTIFIED)
        raise AssertionError("Expected ExtensionTrustError for LEAN_CERTIFIED without proof_ref")
    except ExtensionTrustError:
        pass

    # Immutable frozen reference cannot be overwritten
    reg.register_frozen_reference("ref_0", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] } }")
    try:
        reg.register_frozen_reference("ref_0", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := 0.0 } }")
        raise AssertionError("Expected ExtensionTrustError when overwriting frozen reference")
    except ExtensionTrustError:
        pass

    # 2. Custom user op (`swish_beta`) & custom packed type (`fixed_q4_4`) without modifying host compiler!
    reg.register_op(
        CustomOpSpec(
            name="sq_plus_one",
            arity=1,
            dtype_rule=lambda dts: dts[0],
            eval_fallback=lambda x: x * x + 1.0,
            bean_lowering_fn=lambda args: BinOp("+", BinOp("*", args[0], args[0]), NumLit(1.0)),
        )
    )
    reg.register_type(
        CustomTypeSpec(
            name="fixed_q4_4",
            bit_width=8,
            storage_dtype="i8",
            encode_fn=lambda x: max(-128, min(127, int(round(x * 16.0)))),
            decode_fn=lambda q: float(q) / 16.0,
        )
    )
    op = reg.get_op("sq_plus_one")
    assert op.eval_fallback(3.0) == 10.0
    qt = reg.get_type("fixed_q4_4")
    assert qt.decode_fn(qt.encode_fn(1.25)) == 1.25

    # 3. Pass dependency ordering + cycle rejection
    reg.register_pass(CompilerPassSpec("p_a", phase="pre_opt", metaprogram=BeanMetaprogram("a", (MetaOp("const_fold"),))))
    reg.register_pass(CompilerPassSpec("p_b", phase="opt", depends_on=("p_a",), metaprogram=BeanMetaprogram("b", (MetaOp("elim_mul_one"),))))
    ordered = reg.resolve_pass_order(["p_b"])
    assert [p.name for p in ordered] == ["p_a", "p_b"]

    reg_cyc = ExtensionRegistry()
    reg_cyc.register_pass(CompilerPassSpec("c1", depends_on=("c2",), metaprogram=BeanMetaprogram("1", (MetaOp("const_fold"),))))
    reg_cyc.register_pass(CompilerPassSpec("c2", depends_on=("c1",), metaprogram=BeanMetaprogram("2", (MetaOp("const_fold"),))))
    try:
        reg_cyc.resolve_pass_order(["c1"])
        raise AssertionError("Expected ExtensionError on cyclic pass dependency")
    except ExtensionError:
        pass
    print("  [PASS] Compiler extensibility (custom ops/types, pass DAG/cycle checks, trust boundary isolation)")


if __name__ == "__main__":
    print("=== Bean v0.7 M2 & M3: Typed Reflection, Metaprogramming & Compiler Extensibility ===")
    test_typed_quotation_staging_and_hygiene()
    test_evolvable_metaprogram_and_lean_certified_pass()
    test_compiler_extensibility_and_trust_boundary_isolation()
    print("ALL M2 & M3 TESTS PASSED!")
