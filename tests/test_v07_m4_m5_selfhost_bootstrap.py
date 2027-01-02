#!/usr/bin/env python3
"""Bean v0.7 M4 & M5 — Self-Hosting Compiler Components & Reproducible Bootstrap Tests."""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import BeanCompileError, BinOp, IndexExpr, NumLit, UnaryOp, VarRef, parse_bean_source
from bean_bootstrap import run_reproducible_bootstrap
from bean_selfhost import (
    OP_ADD,
    OP_CONST,
    OP_MUL,
    SELFHOST_KERNEL_SOURCES,
    SelfHostedCompiler,
    decode_flat_ast_to_expr,
    encode_expr_to_flat_ast,
)


def test_self_hosted_bean_compiler_kernels_differential() -> None:
    """Verify every Bean-written compiler kernel (lexer, cost, const_fold, AD) natively against host references."""
    with SelfHostedCompiler(stage_label="test_sh") as sh:
        # 1. Bean-written lexer kernel on real Bean program
        src = (
            "bean sample_opt(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {\n"
            "  par i in 0..N {\n"
            "    Y[i] := (A[i] * C[i] + B[i] * C[i]) + (2.0 * 0.0)\n"
            "  }\n"
            "}\n"
        )
        toks = sh.tokenize_with_bean_kernel(src)
        tok_texts = [t for _, t in toks]
        assert tok_texts[0] == "bean" and tok_texts[1] == "sample_opt"
        assert ":=" in tok_texts and "par" in tok_texts and ".." in tok_texts

        # 2. Bean-written cost analyzer kernel vs direct AST count
        expr = BinOp("+", BinOp("*", IndexExpr("A", [VarRef("i")]), NumLit(2.0)), NumLit(3.0))
        flat = encode_expr_to_flat_ast(expr)
        arith_ops, mem_ops = sh.analyze_cost_with_bean_kernel(flat)
        assert arith_ops == 2 and mem_ops == 1, f"Expected (2, 1), got ({arith_ops}, {mem_ops})"

        # 3. Bean-written constant folder kernel: ((2.0 + 3.0) * 4.0) + (x * 0.0) -> 20.0!
        e_fold = BinOp(
            "+",
            BinOp("*", BinOp("+", NumLit(2.0), NumLit(3.0)), NumLit(4.0)),
            BinOp("*", VarRef("x"), NumLit(0.0)),
        )
        flat_f = encode_expr_to_flat_ast(e_fold)
        folded = sh.const_fold_with_bean_kernel(flat_f)
        assert folded.ops[folded.root_idx] == OP_CONST and abs(folded.vals[folded.root_idx] - 20.0) < 1e-5
        dec = decode_flat_ast_to_expr(folded)
        assert isinstance(dec, NumLit) and abs(dec.value - 20.0) < 1e-5

        # Identity simplification: (x * 1.0) + 0.0 -> x
        e_id = BinOp("+", BinOp("*", VarRef("x"), NumLit(1.0)), NumLit(0.0))
        folded_id = sh.const_fold_with_bean_kernel(encode_expr_to_flat_ast(e_id))
        assert decode_flat_ast_to_expr(folded_id) == VarRef("x")

        # 4. Bean-written forward-mode AD evaluator kernel: f(x) = x * x + exp(x)
        e_ad = BinOp("+", BinOp("*", VarRef("x"), VarRef("x")), UnaryOp("exp", VarRef("x")))
        flat_ad = encode_expr_to_flat_ast(e_ad)
        x_val = 1.5
        p_val, t_val = sh.eval_ad_with_bean_kernel(flat_ad, {"x": x_val}, {"x": 1.0})
        ref_p = x_val * x_val + math.exp(x_val)
        ref_t = 2.0 * x_val + math.exp(x_val)
        assert abs(p_val - ref_p) < 1e-4 and abs(t_val - ref_t) < 1e-4

        # 5. End-to-end self-hosted compile pipeline + diagnostic parity on invalid program
        out = sh.compile_program(src)
        assert out.program_name == "sample_opt"
        assert out.arith_ops == 2  # After const-fold & factoring: (A[i] + B[i]) * C[i] => 2 arith ops!
        assert len(out.emitted_cpp) > 200

        # Invalid program MUST fail cleanly just like host compiler
        try:
            sh.compile_program("bean broken(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := UnknownVar[i] } }")
            raise AssertionError("Expected BeanCompileError on undeclared tensor")
        except BeanCompileError:
            pass
    print("  [PASS] Self-hosted Bean compiler kernels (lexer, cost, const_fold, AD) differentially verified")


def test_reproducible_4_stage_bootstrap_fixed_point() -> None:
    """Verify Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 reaches a byte-identical fixed point!"""
    report = run_reproducible_bootstrap()
    assert report.stage2_eq_stage3_byte_identical is True, f"Bootstrap mismatch: {report.mismatched_kernels}"
    assert report.stage1_eq_stage2_byte_identical is True
    assert report.stage2.bundle_sha256 == report.stage3.bundle_sha256
    assert report.lean_verifier_outside_tcb is True
    assert len(report.stage3.kernel_cpp_hashes) == len(SELFHOST_KERNEL_SOURCES)
    print(
        f"  [PASS] 4-stage reproducible bootstrap fixed point achieved "
        f"(Stage2==Stage3 sha256={report.stage3.bundle_sha256[:16]}..., {report.total_elapsed_ms:.1f} ms)"
    )


if __name__ == "__main__":
    print("=== Bean v0.7 M4 & M5: Self-Hosting & Reproducible Bootstrapping ===")
    test_self_hosted_bean_compiler_kernels_differential()
    test_reproducible_4_stage_bootstrap_fixed_point()
    print("ALL M4 & M5 TESTS PASSED!")
