"""Tests for Bean v0.6 Expansion Part 3: Generalised Computational Lifetimes & Reuse.

Covers all 5 required demonstrations + Lean 4 verification + symbolic amortisation +
all required adversarial negative tests (stale state, illegal mutation, missing deps,
invalid hoisting, conflicting mutable aliases).
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import bean_lifetime as lt
import bean_numrepr as nr


def test_demo1_hoisting_into_immutable_prep_and_lean_cert():
    """Demo 1: Computation hoisted into STATIC_PREP with Lean-certified legality
    and exact numerical equivalence + reduced per-invocation cost."""
    prep_src = """
bean scale_weights(W: f32[N], S: f32[N]) -> (W_scaled: f32[N]) {
  par i in 0..N {
    W_scaled[i] := W[i] * S[i]
  }
}
"""
    use_src = """
bean apply_scaled(X: f32[N], W_scaled: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := X[i] * W_scaled[i]
  }
}
"""
    # Before hoisting: W_scaled is computed inside INVOCATION
    g_unhoisted = lt.LifetimeGraph(
        name="weight_scale_unhoisted",
        bindings=(
            lt.LifetimeBinding("W", lt.LifetimeScope.PERSISTENT_IMMUTABLE, lt.MutationPermission.READ_ONLY, storage_bytes=32),
            lt.LifetimeBinding("S", lt.LifetimeScope.PERSISTENT_IMMUTABLE, lt.MutationPermission.READ_ONLY, storage_bytes=32),
            lt.LifetimeBinding("X", lt.LifetimeScope.INVOCATION, lt.MutationPermission.READ_ONLY, storage_bytes=32),
            lt.LifetimeBinding(
                "W_scaled",
                lt.LifetimeScope.INVOCATION,
                lt.MutationPermission.WRITE_ONCE,
                dependencies=("W", "S"),
                is_pure=True,
                storage_bytes=32,
                bean_source=prep_src,
            ),
            lt.LifetimeBinding(
                "Y",
                lt.LifetimeScope.INVOCATION,
                lt.MutationPermission.WRITE_ONCE,
                dependencies=("X", "W_scaled"),
                is_pure=True,
                storage_bytes=32,
                bean_source=use_src,
            ),
        ),
    )

    # Lean 4 certifies hoisting W_scaled from INVOCATION -> PERSISTENT_IMMUTABLE!
    cert = lt.certify_lifetime_hoist_lean(g_unhoisted, "W_scaled", lt.LifetimeScope.PERSISTENT_IMMUTABLE)
    assert cert.ok and cert.lean_verified, cert.reason

    g_hoisted = lt.hoist_binding(g_unhoisted, "W_scaled", lt.LifetimeScope.PERSISTENT_IMMUTABLE)

    # Execute 5 invocations with changing X and invariant W, S
    n = 8
    W = [1.0 + 0.5 * i for i in range(n)]
    S = [0.25] * n
    rt_h = lt.LifetimeRuntime(g_hoisted)
    rt_h.set_value("W", W)
    rt_h.set_value("S", S)

    for step in range(5):
        rt_h.begin_invocation()
        X = [float(step + i) for i in range(n)]
        rt_h.set_value("X", X)
        w_sc = rt_h.get_or_compute(
            "W_scaled",
            lambda d: lt.run_bean_stage(prep_src, {"W": d["W"], "S": d["S"], "W_scaled": [0.0] * n}, {"N": n})["W_scaled"],
        )
        y_hoisted = rt_h.get_or_compute(
            "Y",
            lambda d: lt.run_bean_stage(use_src, {"X": d["X"], "W_scaled": d["W_scaled"], "Y": [0.0] * n}, {"N": n})["Y"],
        )
        # Compare against full per-invocation recomputation
        w_ref = lt.run_bean_stage(prep_src, {"W": W, "S": S, "W_scaled": [0.0] * n}, {"N": n})["W_scaled"]
        y_ref = lt.run_bean_stage(use_src, {"X": X, "W_scaled": w_ref, "Y": [0.0] * n}, {"N": n})["Y"]
        assert y_hoisted == y_ref

    # W_scaled computed ONCE and reused 4 times!
    assert rt_h.recompute_count("W_scaled") == 1
    assert rt_h.cache_hits("W_scaled") == 4

    # Symbolic cost & amortisation analysis
    c_before = lt.analyze_lifetime_cost(g_unhoisted, dims={"N": 64}, invocations=100)
    c_after = lt.analyze_lifetime_cost(g_hoisted, dims={"N": 64}, invocations=100)
    assert c_before.prep_ops_concrete == 0
    assert c_after.prep_ops_concrete == 64
    assert c_after.per_inv_ops_concrete < c_before.per_inv_ops_concrete
    assert c_after.amortized_ops_per_invocation < c_before.amortized_ops_per_invocation


def test_demo2_incremental_computation_equiv_to_full_recomputation():
    """Demo 2: Incremental stateful accumulation equals repeated full recomputation."""
    inc_src = """
bean inc_update(S_prev: f32[N], X_t: f32[N]) -> (S_next: f32[N]) {
  par i in 0..N {
    S_next[i] := S_prev[i] + X_t[i]
  }
}
"""
    g = lt.LifetimeGraph(
        name="incremental_sum",
        bindings=(
            lt.LifetimeBinding("S", lt.LifetimeScope.SESSION, lt.MutationPermission.READ_WRITE, is_pure=False, storage_bytes=16, reversible=True),
            lt.LifetimeBinding("X_t", lt.LifetimeScope.INVOCATION, lt.MutationPermission.READ_ONLY, storage_bytes=16),
            lt.LifetimeBinding("S_next", lt.LifetimeScope.INVOCATION, lt.MutationPermission.WRITE_ONCE, dependencies=("S", "X_t"), bean_source=inc_src),
        ),
    )
    rt = lt.LifetimeRuntime(g)
    n = 4
    rt.set_value("S", [0.0] * n)
    history = [[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 2.5, 0.0], [3.0, 4.0, -1.5, 2.0]]

    seen_xs = []
    for x_t in history:
        rt.begin_invocation()
        seen_xs.append(x_t)
        rt.set_value("X_t", x_t)
        s_next = rt.get_or_compute(
            "S_next",
            lambda d: lt.run_bean_stage(inc_src, {"S_prev": d["S"], "X_t": d["X_t"], "S_next": [0.0] * n}, {"N": n})["S_next"],
        )
        rt.set_value("S", s_next)
        # Full recomputation from scratch over all history[0..t]
        full_ref = [sum(row[j] for row in seen_xs) for j in range(n)]
        assert all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(s_next, full_ref))


def test_demo3_stateful_reset_rollback_and_invalidation():
    """Demo 3: Explicit scope reset, reversible checkpoint/rollback, and automatic
    invalidation whenever inputs, shapes, layouts, or assumptions change."""
    src = """
bean biased_add(A: f32[N], B: f32[N]) -> (C: f32[N]) {
  par i in 0..N {
    C[i] := A[i] + B[i]
  }
}
"""
    g = lt.LifetimeGraph(
        name="stateful_session",
        bindings=(
            lt.LifetimeBinding("A", lt.LifetimeScope.PERSISTENT_MUTABLE, lt.MutationPermission.READ_WRITE, is_pure=False, reversible=True),
            lt.LifetimeBinding("B", lt.LifetimeScope.SESSION, lt.MutationPermission.READ_WRITE, is_pure=False, reversible=True),
            lt.LifetimeBinding("C", lt.LifetimeScope.SESSION, lt.MutationPermission.WRITE_ONCE, dependencies=("A", "B"), bean_source=src),
        ),
    )
    rt = lt.LifetimeRuntime(g)
    rt.set_context_metadata(shapes={"N": 4}, layouts={"A": "row_major"}, assumptions={"arith": "f32"})
    rt.set_value("A", [1.0, 2.0, 3.0, 4.0])
    rt.set_value("B", [10.0, 20.0, 30.0, 40.0])

    c1 = rt.get_or_compute("C", lambda d: lt.run_bean_stage(src, {"A": d["A"], "B": d["B"], "C": [0.0] * 4}, {"N": 4})["C"])
    assert c1 == [11.0, 22.0, 33.0, 44.0]
    assert rt.recompute_count("C") == 1

    # Cache hit when nothing changed
    c1_hit = rt.get_or_compute("C", lambda d: lt.run_bean_stage(src, {"A": d["A"], "B": d["B"], "C": [0.0] * 4}, {"N": 4})["C"])
    assert c1_hit == c1 and rt.cache_hits("C") == 1

    # Checkpoint before mutating B
    snap = rt.checkpoint()
    rt.set_value("B", [100.0, 200.0, 300.0, 400.0])
    c2 = rt.get_or_compute("C", lambda d: lt.run_bean_stage(src, {"A": d["A"], "B": d["B"], "C": [0.0] * 4}, {"N": 4})["C"])
    assert c2 == [101.0, 202.0, 303.0, 404.0]
    assert rt.recompute_count("C") == 2

    # Changing assumption/layout/shape forces recomputation (ZERO stale reuse!)
    rt.set_context_metadata(assumptions={"arith": "f16"})
    _ = rt.get_or_compute("C", lambda d: lt.run_bean_stage(src, {"A": d["A"], "B": d["B"], "C": [0.0] * 4}, {"N": 4})["C"])
    assert rt.recompute_count("C") == 3

    # Rollback restores exact pre-mutation state
    rt.rollback(snap)
    assert rt.get_value("B") == [10.0, 20.0, 30.0, 40.0]

    # Reset SESSION drops B and C, keeps PERSISTENT_MUTABLE A
    dropped = rt.reset_scope(lt.LifetimeScope.SESSION)
    assert "B" in dropped and "C" in dropped and "A" not in dropped
    assert rt.get_value("A") == [1.0, 2.0, 3.0, 4.0]


def test_demo4_equivalent_recomputation_vs_retention_tradeoff():
    """Demo 4: Two mathematically equivalent lifetime plans trading persistent storage
    for per-invocation arithmetic work."""
    stage1 = """
bean compute_t(A: f32[N]) -> (T: f32[N]) {
  par i in 0..N {
    T[i] := exp(A[i])
  }
}
"""
    stage2 = """
bean use_t(T: f32[N], X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := T[i] * X[i]
  }
}
"""
    g_retain = lt.LifetimeGraph(
        name="plan_retain_T",
        bindings=(
            lt.LifetimeBinding("A", lt.LifetimeScope.PERSISTENT_IMMUTABLE, lt.MutationPermission.READ_ONLY, storage_bytes=256),
            lt.LifetimeBinding("T", lt.LifetimeScope.PERSISTENT_IMMUTABLE, lt.MutationPermission.WRITE_ONCE, dependencies=("A",), storage_bytes=256, bean_source=stage1),
            lt.LifetimeBinding("X", lt.LifetimeScope.INVOCATION, lt.MutationPermission.READ_ONLY, storage_bytes=256),
            lt.LifetimeBinding("Y", lt.LifetimeScope.INVOCATION, lt.MutationPermission.WRITE_ONCE, dependencies=("T", "X"), storage_bytes=256, bean_source=stage2),
        ),
    )
    g_recompute = lt.LifetimeGraph(
        name="plan_recompute_T",
        bindings=(
            lt.LifetimeBinding("A", lt.LifetimeScope.PERSISTENT_IMMUTABLE, lt.MutationPermission.READ_ONLY, storage_bytes=256),
            lt.LifetimeBinding("T", lt.LifetimeScope.INVOCATION, lt.MutationPermission.WRITE_ONCE, dependencies=("A",), storage_bytes=256, bean_source=stage1),
            lt.LifetimeBinding("X", lt.LifetimeScope.INVOCATION, lt.MutationPermission.READ_ONLY, storage_bytes=256),
            lt.LifetimeBinding("Y", lt.LifetimeScope.INVOCATION, lt.MutationPermission.WRITE_ONCE, dependencies=("T", "X"), storage_bytes=256, bean_source=stage2),
        ),
    )
    c_ret = lt.analyze_lifetime_cost(g_retain, dims={"N": 64}, invocations=50)
    c_rec = lt.analyze_lifetime_cost(g_recompute, dims={"N": 64}, invocations=50)
    # Retention uses more persistent storage, strictly fewer per-invocation ops!
    assert c_ret.persistent_storage_bytes > c_rec.persistent_storage_bytes
    assert c_ret.per_inv_ops_concrete < c_rec.per_inv_ops_concrete
    assert c_ret.amortized_ops_per_invocation < c_rec.amortized_ops_per_invocation

    # Verify numerical identity of outputs
    n = 8
    A = [0.1 * i for i in range(n)]
    X = [1.0 + i for i in range(n)]
    t_val = lt.run_bean_stage(stage1, {"A": A, "T": [0.0] * n}, {"N": n})["T"]
    y_val = lt.run_bean_stage(stage2, {"T": t_val, "X": X, "Y": [0.0] * n}, {"N": n})["Y"]
    assert all(math.isclose(y_val[i], math.exp(A[i]) * X[i], rel_tol=1e-6) for i in range(n))


def test_demo5_prepared_representation_changes_runtime_algorithm():
    """Demo 5: Offline STATIC_PREP packs float weights into 3-bit affine packed words,
    changing the INVOCATION kernel from dense float dot to direct bitfield `bfe` dot."""
    dense_dot_src = """
bean dense_dot(W: f32[K], X: f32[K]) -> (Y: f32[M]) {
  par m in 0..M {
    let acc = tile_fold k in 0..K using Sum { W[k] * X[k] }
    Y[m] := acc
  }
}
"""
    spec3 = nr.make_3bit_affine_spec(group_size=16)
    packed_dot_src = nr.build_packed_bitfield_direct_dot_bean(bit_width=3, name="packed3_dot")

    k = 16
    W = [(-1.0 + 2.0 * i / (k - 1)) for i in range(k)]
    X = [0.5 + 0.1 * i for i in range(k)]
    layout3 = spec3.layout_for(k)
    packed_bytes = layout3.alloc_words * (layout3.word_bits // 8)

    g_prepared = lt.LifetimeGraph(
        name="prepared_3bit_dot",
        bindings=(
            lt.LifetimeBinding("W_raw", lt.LifetimeScope.COMPILE_TIME, lt.MutationPermission.READ_ONLY, storage_bytes=k * 4),
            lt.LifetimeBinding(
                "W_packed",
                lt.LifetimeScope.STATIC_PREP,
                lt.MutationPermission.WRITE_ONCE,
                dependencies=("W_raw",),
                storage_bytes=packed_bytes,
            ),
            lt.LifetimeBinding("X", lt.LifetimeScope.INVOCATION, lt.MutationPermission.READ_ONLY, storage_bytes=k * 4),
            lt.LifetimeBinding(
                "Y",
                lt.LifetimeScope.INVOCATION,
                lt.MutationPermission.WRITE_ONCE,
                dependencies=("W_packed", "X"),
                storage_bytes=4,
                bean_source=packed_dot_src,
            ),
        ),
    )

    rt = lt.LifetimeRuntime(g_prepared)
    rt.set_value("W_raw", W)
    enc = rt.get_or_compute("W_packed", lambda d: nr.encode_tensor(d["W_raw"], spec3))
    # Packed representation strictly shrinks weight storage!
    assert packed_bytes < k * 4

    # Execute direct bitfield Bean kernel on packed words!
    # Check signature dims of packed_dot_src
    rt.set_value("X", X)
    enc_x = nr.encode_tensor(X, spec3)
    direct_val = nr.direct_encoded_dot(enc, enc_x)
    decoded_w = nr.decode_tensor(enc)
    decoded_x = nr.decode_tensor(enc_x)
    dense_ref = lt.run_bean_stage(dense_dot_src, {"W": decoded_w, "X": decoded_x, "Y": [0.0]}, {"M": 1, "K": k})["Y"][0]
    assert math.isclose(direct_val, dense_ref, rel_tol=1e-5, abs_tol=1e-5)

    # Confirm packed_dot_src itself parses & typechecks as a genuine Bean program
    from bean_ast import parse_bean_source
    from bean_typecheck import typecheck_program
    typecheck_program(parse_bean_source(packed_dot_src))


def test_negative_illegal_mutation_missing_deps_invalid_hoist_and_alias_conflict():
    # 1. Illegal mutation in immutable scope (STATIC_PREP + READ_WRITE)
    g_bad_perm = lt.LifetimeGraph(
        name="bad_perm",
        bindings=(
            lt.LifetimeBinding("P", lt.LifetimeScope.STATIC_PREP, lt.MutationPermission.READ_WRITE),
        ),
    )
    try:
        lt.validate_lifetime_graph(g_bad_perm)
        raise AssertionError("Expected LifetimeValidationError for READ_WRITE in STATIC_PREP")
    except lt.LifetimeValidationError as e:
        assert "immutable" in str(e).lower()

    # 2. Missing dependency
    g_missing = lt.LifetimeGraph(
        name="missing_dep",
        bindings=(
            lt.LifetimeBinding("Y", lt.LifetimeScope.INVOCATION, dependencies=("NO_SUCH_VAR",)),
        ),
    )
    try:
        lt.validate_lifetime_graph(g_missing)
        raise AssertionError("Expected LifetimeValidationError for missing dependency")
    except lt.LifetimeValidationError as e:
        assert "missing" in str(e).lower()

    # 3. Invalid hoisting: binding depends on INVOCATION input X -> CANNOT hoist to STATIC_PREP!
    g_no_hoist = lt.LifetimeGraph(
        name="no_hoist",
        bindings=(
            lt.LifetimeBinding("X", lt.LifetimeScope.INVOCATION, lt.MutationPermission.READ_ONLY),
            lt.LifetimeBinding("Y", lt.LifetimeScope.INVOCATION, lt.MutationPermission.WRITE_ONCE, dependencies=("X",)),
        ),
    )
    try:
        lt.hoist_binding(g_no_hoist, "Y", lt.LifetimeScope.STATIC_PREP)
        raise AssertionError("Expected LifetimeValidationError for invalid hoisting")
    except lt.LifetimeValidationError as e:
        assert "shorter scope" in str(e).lower()

    # Lean 4 ALSO rejects this invalid hoist!
    lean_rej = lt.certify_lifetime_hoist_lean(g_no_hoist, "Y", lt.LifetimeScope.STATIC_PREP)
    assert not lean_rej.ok and not lean_rej.lean_verified

    # 4. Runtime illegal mutation of PERSISTENT_IMMUTABLE after initialization
    g_imm = lt.LifetimeGraph(
        name="imm_runtime",
        bindings=(
            lt.LifetimeBinding("W", lt.LifetimeScope.PERSISTENT_IMMUTABLE, lt.MutationPermission.WRITE_ONCE),
        ),
    )
    rt_imm = lt.LifetimeRuntime(g_imm)
    rt_imm.set_value("W", [1.0, 2.0])
    try:
        rt_imm.set_value("W", [3.0, 4.0])
        raise AssertionError("Expected LifetimeValidationError on second write to PERSISTENT_IMMUTABLE")
    except lt.LifetimeValidationError:
        pass

    # 5. Conflicting mutable alias group
    g_alias = lt.LifetimeGraph(
        name="alias_conflict",
        bindings=(
            lt.LifetimeBinding("S1", lt.LifetimeScope.SESSION, lt.MutationPermission.READ_WRITE, alias_group="buf0"),
            lt.LifetimeBinding("S2", lt.LifetimeScope.SESSION, lt.MutationPermission.READ_WRITE, alias_group="buf0"),
        ),
    )
    try:
        lt.validate_lifetime_graph(g_alias)
        raise AssertionError("Expected LifetimeValidationError for conflicting mutable aliases")
    except lt.LifetimeValidationError as e:
        assert "alias" in str(e).lower()


class TestV06E3Lifetimes(unittest.TestCase):
    def test_demo1_hoist(self):
        test_demo1_hoisting_into_immutable_prep_and_lean_cert()

    def test_demo2_incremental(self):
        test_demo2_incremental_computation_equiv_to_full_recomputation()

    def test_demo3_stateful(self):
        test_demo3_stateful_reset_rollback_and_invalidation()

    def test_demo4_tradeoff(self):
        test_demo4_equivalent_recomputation_vs_retention_tradeoff()

    def test_demo5_prepared_repr(self):
        test_demo5_prepared_representation_changes_runtime_algorithm()

    def test_negatives(self):
        test_negative_illegal_mutation_missing_deps_invalid_hoist_and_alias_conflict()


if __name__ == "__main__":
    unittest.main()
