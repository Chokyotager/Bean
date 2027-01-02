#!/usr/bin/env python3
"""Tests for Bean v0.6 Part 5 — Automatic Vocabulary Expansion & Capsule Synthesis."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_equiv as eq
import bean_vocab as vocab
from bean_gbean import format_bean
from bean_gbean_v2 import decode_gbean_v2
from bean_interp import interpret_bean
from bean_typecheck import typecheck_program


def test_alpha_equivalence_and_repeated_subgraph_mining() -> None:
    p1 = """
bean train_silu_scale(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        let x = A[i]
        Y[i] := (x * sigmoid(x)) * B[i]
    }
}
"""
    p2 = """
bean train_silu_bias(U: f32[N], V: f32[N]) -> (W: f32[N]) {
    par j in 0..N {
        W[j] := (U[j] * sigmoid(U[j])) + V[j]
    }
}
"""
    p3 = """
bean train_double_silu(P: f32[N], Q: f32[N]) -> (R: f32[N]) {
    par k in 0..N {
        R[k] := (P[k] * sigmoid(P[k])) + (Q[k] * sigmoid(Q[k]))
    }
}
"""
    # Verify exact alpha-equivalence of canonicalization across different var/tensor names
    e1 = ast.BinOp("*", ast.VarRef("x"), ast.UnaryOp("sigmoid", ast.VarRef("x")))
    e2 = ast.BinOp("*", ast.IndexExpr("U", [ast.VarRef("j")]), ast.UnaryOp("sigmoid", ast.IndexExpr("U", [ast.VarRef("j")])))
    c1 = vocab.canonicalize_expr(e1)
    c2 = vocab.canonicalize_expr(e2)
    assert c1.structural_hash == c2.structural_hash
    assert c1.canonical_sexpr == "(* $0 (sigmoid $0))"
    assert c1.arity == 1
    assert c1.op_count == 2

    lv = vocab.LocalVocabulary("training_vocab")
    added = lv.mine_from_programs(
        [p1, p2, p3],
        min_ops=2,
        max_ops=5,
        min_frequency=2,
        source_task="train_silu_suite",
        semantic_dedup=False,
    )
    assert len(added) >= 1
    silu_caps = [c for c in lv.active_capsules() if c.canonical_sexpr == "(* $0 (sigmoid $0))"]
    assert len(silu_caps) == 1
    cap = silu_caps[0]
    assert cap.frequency >= 4  # Appears 4 times across p1, p2, p3!
    assert cap.arity == 1
    assert cap.cost_report is not None

    # Verify standalone capsule is typechecked, executable, and round-trips through `.gbean v2`!
    tp = typecheck_program(cap.bean_program)
    xs = [-2.0, -0.5, 0.0, 1.0, 2.5]
    out = interpret_bean(tp, {"P0": xs}, {"N": len(xs)})["OUT"]
    for x, y in zip(xs, out):
        expected = x / (1.0 + math.exp(-x))
        assert abs(y - expected) < 1e-6

    gb = cap.to_gbean_v2()
    dec = vocab.VocabCapsule.decode_gbean_v2_dict(gb)
    out2 = interpret_bean(typecheck_program(dec), {"P0": xs}, {"N": len(xs)})["OUT"]
    for y1, y2 in zip(out, out2):
        assert abs(y1 - y2) < 1e-6

    meta = cap.to_cbean_metadata()
    assert meta["bounded_execution"] is True
    assert meta["terminating"] is True
    assert meta["state_sig"] == []
    print(f"  [PASS] Alpha-equivalence & repeated subgraph mining (discovered {cap.name}: {cap.canonical_sexpr}, freq={cap.frequency})")


def test_lean_certified_semantic_deduplication() -> None:
    lv = vocab.LocalVocabulary("dedup_vocab")
    # First register expensive unfactored form: ($0 * $1) + ($0 * $2) [3 ops]
    e_unfact = ast.BinOp(
        "+",
        ast.BinOp("*", ast.VarRef("a"), ast.VarRef("b")),
        ast.BinOp("*", ast.VarRef("a"), ast.VarRef("c")),
    )
    c_unfact = vocab.canonicalize_expr(e_unfact)
    cap1, st1 = lv.register_canonical(c_unfact, name="dist_unfact", semantic_dedup=True)
    assert st1 == "added"
    assert cap1.op_count == 3

    # Now register factored form: $0 * ($1 + $2) [2 ops] — Lean 4 MUST certify equivalence
    # AND replace the vocabulary entry with the strictly cheaper representative!
    e_fact = ast.BinOp(
        "*",
        ast.VarRef("u"),
        ast.BinOp("+", ast.VarRef("v"), ast.VarRef("w")),
    )
    c_fact = vocab.canonicalize_expr(e_fact)
    cap2, st2 = lv.register_canonical(c_fact, name="dist_fact", semantic_dedup=True)
    assert st2 == "merged_semantic_replaced_cheaper", f"Expected semantic dedup replacement, got {st2}"
    assert cap2.vocab_id == cap1.vocab_id
    assert len(lv.active_capsules()) == 1  # Deduplicated to 1 entry!
    assert cap2.op_count == 2  # Kept the strictly cheaper version!
    assert len(cap2.dedup_equiv_certs) == 1
    assert cap2.dedup_equiv_certs[0]["cert_sha256"]

    # Registering an INEQUIVALENT 3-arg subgraph MUST NOT deduplicate!
    e_diff = ast.BinOp(
        "+",
        ast.BinOp("*", ast.VarRef("u"), ast.VarRef("v")),
        ast.VarRef("w"),
    )
    cap3, st3 = lv.register_canonical(vocab.canonicalize_expr(e_diff), name="fma", semantic_dedup=True)
    assert st3 == "added"
    assert len(lv.active_capsules()) == 2
    print(f"  [PASS] Lean-4-certified semantic deduplication (3 ops -> 2 ops kept, cert={cap2.dedup_equiv_certs[0]['cert_sha256'][:12]}...)")


def test_extraction_inlining_transplantation_mutation_and_pruning() -> None:
    # Build source vocabulary from training task
    lv_src = vocab.LocalVocabulary("problem_A")
    e_silu = ast.BinOp("*", ast.VarRef("x"), ast.UnaryOp("sigmoid", ast.VarRef("x")))
    cap_silu, _ = lv_src.register_canonical(
        vocab.canonicalize_expr(e_silu), name="silu", frequency=6, source_task="problem_A", semantic_dedup=False
    )

    # Extract & inline round-trip on a target program
    tgt_src = """
bean target_prog(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
    par i in 0..N {
        Z[i] := (X[i] * sigmoid(X[i])) + (Y[i] * sigmoid(Y[i]))
    }
}
"""
    tgt_prog = ast.parse_bean_source(tgt_src)
    extracted_prog, matches = vocab.extract_capsule_from_program(tgt_prog, cap_silu)
    assert len(matches) == 2
    re_inlined = vocab.inline_capsule_lets(extracted_prog)

    # Verify exact numerical & Lean equivalence between original and re-inlined!
    xs = [-1.5, 0.25, 1.2, 2.0]
    ys = [0.5, -0.75, 0.0, 1.5]
    o_orig = interpret_bean(typecheck_program(tgt_prog), {"X": xs, "Y": ys}, {"N": 4})["Z"]
    o_ext = interpret_bean(typecheck_program(extracted_prog), {"X": xs, "Y": ys}, {"N": 4})["Z"]
    o_inl = interpret_bean(typecheck_program(re_inlined), {"X": xs, "Y": ys}, {"N": 4})["Z"]
    for a, b, c in zip(o_orig, o_ext, o_inl):
        assert abs(a - b) < 1e-6 and abs(a - c) < 1e-6
    eq_res = eq.prove_equivalence(tgt_prog, re_inlined, eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert eq_res.ok, f"Expected extracted->inlined round-trip to be Lean equivalent: {eq_res.error}"

    # Transplant vocabulary into Problem B & apply hierarchical mutation + crossover
    lv_dst = vocab.LocalVocabulary("problem_B")
    tx = vocab.transplant_vocabulary(lv_src, lv_dst, semantic_dedup=False)
    assert len(tx) == 1
    assert len(lv_dst.active_capsules()) == 1

    seed_prog = ast.parse_bean_source("""
bean seed_b(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
    par i in 0..N {
        Z[i] := X[i]
    }
}
""")
    rng = random.Random(42)
    saw_vocab_mutation = False
    cur = seed_prog
    for _ in range(15):
        mut, mode = vocab.mutate_program_with_vocab(cur, lv_dst, rng, vocab_prob=0.8)
        if mode == "vocab_capsule":
            saw_vocab_mutation = True
            cur = mut
    assert saw_vocab_mutation, "Expected hierarchical vocabulary capsule mutation to fire"
    child = vocab.crossover_programs_with_vocab(cur, tgt_prog, rng)
    typecheck_program(child)

    # Complexity-aware pruning
    for k in range(5):
        e_noise = ast.BinOp("+", ast.VarRef("a"), ast.NumLit(float(k + 2)))
        lv_dst.register_canonical(vocab.canonicalize_expr(e_noise), frequency=1, semantic_dedup=False)
    assert len(lv_dst.active_capsules()) == 6
    deact = lv_dst.prune(max_active=2, min_utility=0.5)
    assert len(deact) >= 4
    assert len(lv_dst.active_capsules()) <= 2
    # High-utility transplanted SiLU capsule MUST survive pruning!
    assert any(c.canonical_sexpr == "(* $0 (sigmoid $0))" for c in lv_dst.active_capsules())
    # Serialization check
    js = json.loads(lv_dst.to_json())
    assert js["format"] == "bean_local_vocab_v1"

    # AdaptiveVocabController online credit assignment & negative-transfer pruning test
    ctrl = vocab.AdaptiveVocabController(lv_dst, init_vocab_share=0.4, learning_rate=0.8, prune_after_trials=20)
    cap_id = lv_dst.active_capsules()[0].vocab_id
    # Simulate negative transfer on cap_id while primitive mutations consistently improve
    for _ in range(25):
        ctrl.record_outcome(vocab.AdaptiveVocabController.PRIMITIVE_ARM, 1.0, 0.7)
        ctrl.record_outcome(cap_id, 1.0, 1.5)
    assert cap_id in ctrl.pruned_capsules, f"Unhelpful capsule should be auto-pruned: {ctrl.summary()}"
    assert ctrl.choose_arm(rng) == vocab.AdaptiveVocabController.PRIMITIVE_ARM
    print(f"  [PASS] Extraction/inlining (Lean equiv), transplantation, hierarchical mutation/crossover, pruning & adaptive bandit controller")


def main() -> int:
    print("=== Bean v0.6 Part 5: Automatic Vocabulary Expansion ===")
    test_alpha_equivalence_and_repeated_subgraph_mining()
    test_lean_certified_semantic_deduplication()
    test_extraction_inlining_transplantation_mutation_and_pruning()
    print("=== ALL PART 5 VOCABULARY EXPANSION TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
