#!/usr/bin/env python3
"""Tests for Bean v0.6 Part 6 — Dependency-Aware Incremental Compilation & Verification."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_equiv as eq
import bean_incremental as inc
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


def _build_multistage_bean(
    name: str,
    num_stages: int,
    overrides: Optional[Dict[int, str]] = None,
    in_dtype: str = "f32",
) -> str:
    ov = overrides or {}
    ins = ", ".join(f"X{k}: {in_dtype}[N], Y{k}: {in_dtype}[N]" for k in range(num_stages))
    outs = ", ".join(f"Z{k}: f32[N]" for k in range(num_stages))
    lines = [f"bean {name}({ins}) -> ({outs}) {{"]
    for k in range(num_stages):
        expr = ov.get(k, f"(X{k}[i] * Y{k}[i]) + (X{k}[i] * X{k}[i])")
        lines.append(f"    par i in 0..N {{")
        lines.append(f"        Z{k}[i] := {expr}")
        lines.append(f"    }}")
    lines.append("}")
    return "\n".join(lines)


def test_incremental_typecheck_compile_and_persistent_cache() -> None:
    src_v1 = _build_multistage_bean("pipe_v1", 6)
    # Mutate ONLY stage 3 (leave stages 0,1,2,4,5 untouched)
    src_v2 = _build_multistage_bean("pipe_v2", 6, overrides={3: "X3[i] * (Y3[i] + X3[i])"})

    with tempfile.TemporaryDirectory(prefix="bean_inc_test_") as td:
        eng = inc.IncrementalEngine(cache_dir=td)

        # Cold typecheck -> 0 hits, 6 misses
        tc1 = eng.incremental_typecheck(src_v1)
        assert tc1.report.stage_count == 6
        assert tc1.report.cache_hits == 0
        assert tc1.report.cache_misses == 6

        # Incremental typecheck after 1-stage mutation -> 5/6 hits, only stage 3 recomputed!
        tc2 = eng.incremental_typecheck(src_v2)
        assert tc2.report.cache_hits == 5
        assert tc2.report.recomputed_stages == (3,)

        # Cold compile -> 0 hits, 6 misses
        c1 = eng.incremental_compile(src_v1)
        assert c1.report.cache_hits == 0
        assert c1.report.cache_misses == 6

        # Incremental compile after 1-stage mutation -> 5/6 hits, ONLY stage 3 recompiled!
        c2 = eng.incremental_compile(src_v2)
        assert c2.report.cache_hits == 5
        assert c2.report.recomputed_stages == (3,)
        for idx in (0, 1, 2, 4, 5):
            assert c2.artifacts[idx].from_cache is True
            assert c2.artifacts[idx].cuda_source == c1.artifacts[idx].cuda_source
        assert c2.artifacts[3].from_cache is False

        # Persistent cache reload in a BRAND NEW engine instance -> 6/6 hits!
        eng2 = inc.IncrementalEngine(cache_dir=td)
        c3 = eng2.incremental_compile(src_v2)
        assert c3.report.cache_hits == 6
        assert c3.report.cache_misses == 0
        for a2, a3 in zip(c2.artifacts, c3.artifacts):
            assert a2.cuda_source == a3.cuda_source
    print("  [PASS] Incremental typecheck, partial compile, and persistent cache reload (5/6 & 6/6 hits)")


def test_strict_dependency_invalidation() -> None:
    src = _build_multistage_bean("dep_prog", 4)
    eng = inc.IncrementalEngine()
    base_deps = inc.CompilerDepsKey(
        target="cuda",
        arithmetic_model="real_algebraic",
        fp_contract="ieee754_strict",
        assumptions=("N >= 1",),
        layouts=(("X0", "row_major"), ("X1", "row_major")),
        schedule_sig="sched_v0",
    )
    r0 = eng.incremental_compile(src, deps=base_deps)
    assert r0.report.cache_hits == 0

    # Identical deps -> 4/4 hits
    r_same = eng.incremental_compile(src, deps=base_deps)
    assert r_same.report.cache_hits == 4

    # 1. Change layout ONLY for X1 -> ONLY stage 1 invalidated; stages 0,2,3 stay cached!
    deps_layout = inc.CompilerDepsKey(
        target="cuda",
        arithmetic_model="real_algebraic",
        fp_contract="ieee754_strict",
        assumptions=("N >= 1",),
        layouts=(("X0", "row_major"), ("X1", "col_major")),
        schedule_sig="sched_v0",
    )
    r_lay = eng.incremental_compile(src, deps=deps_layout)
    assert r_lay.report.recomputed_stages == (1,), f"Expected only stage 1 invalidated, got {r_lay.report.recomputed_stages}"
    assert r_lay.report.hit_stages == (0, 2, 3)

    # 2. Change schedule ONLY for stage 2 -> ONLY stage 2 invalidated!
    r_sched = eng.incremental_compile(src, deps=base_deps, schedule_vec_by_stage={2: [1, 0, 0, 0, 0, 0]})
    assert 2 in r_sched.report.recomputed_stages
    assert r_sched.report.hit_stages == (0, 1, 3)

    # 3. Change assumptions -> ALL 4 stages invalidated!
    deps_assump = inc.CompilerDepsKey(
        target="cuda",
        arithmetic_model="real_algebraic",
        fp_contract="ieee754_strict",
        assumptions=("N >= 1", "N % 16 == 0"),
        layouts=(("X0", "row_major"), ("X1", "row_major")),
        schedule_sig="sched_v0",
    )
    r_assump = eng.incremental_compile(src, deps=deps_assump)
    assert r_assump.report.cache_hits == 0
    assert r_assump.report.cache_misses == 4

    # 4. Change compiler_version -> ALL 4 stages invalidated!
    deps_ver = inc.CompilerDepsKey(
        target="cuda",
        arithmetic_model="real_algebraic",
        fp_contract="ieee754_strict",
        assumptions=("N >= 1",),
        layouts=(("X0", "row_major"), ("X1", "row_major")),
        schedule_sig="sched_v0",
        compiler_version="bean-compiler-v0.6.1-next",
    )
    r_ver = eng.incremental_compile(src, deps=deps_ver)
    assert r_ver.report.cache_hits == 0
    assert r_ver.report.cache_misses == 4

    # 5. Change tensor dtype binding (f32 -> f16) -> ALL stages invalidated!
    src_f16 = _build_multistage_bean("dep_prog", 4, in_dtype="f16")
    r_dt = eng.incremental_compile(src_f16, deps=base_deps)
    assert r_dt.report.cache_hits == 0
    print("  [PASS] Strict dependency invalidation (layout, schedule, assumptions, version, dtype)")


def test_incremental_batched_lean_verification_and_invalidation() -> None:
    ref_src = _build_multistage_bean("ref4", 4)
    # Candidate v1: all 4 stages factored (equivalent under REAL_ALGEBRAIC)
    cand_v1 = _build_multistage_bean(
        "cand4_v1",
        4,
        overrides={k: f"X{k}[i] * (Y{k}[i] + X{k}[i])" for k in range(4)},
    )
    # Candidate v2: mutate ONLY stage 2 to commuted equivalent form `(X2[i] + Y2[i]) * X2[i]`
    cand_v2 = _build_multistage_bean(
        "cand4_v2",
        4,
        overrides={
            0: "X0[i] * (Y0[i] + X0[i])",
            1: "X1[i] * (Y1[i] + X1[i])",
            2: "(Y2[i] + X2[i]) * X2[i]",
            3: "X3[i] * (Y3[i] + X3[i])",
        },
    )
    # Candidate v3: buggy mutation in stage 1 (missing X1*X1 term!)
    cand_bug = _build_multistage_bean(
        "cand4_bug",
        4,
        overrides={
            0: "X0[i] * (Y0[i] + X0[i])",
            1: "X1[i] * Y1[i]",
            2: "(Y2[i] + X2[i]) * X2[i]",
            3: "X3[i] * (Y3[i] + X3[i])",
        },
    )

    with tempfile.TemporaryDirectory(prefix="bean_inc_verify_") as td:
        eng = inc.IncrementalEngine(cache_dir=td)

        # 1. Cold batched parallel Lean verification (4 stages in parallel)
        v1 = eng.incremental_verify_equivalence(
            ref_src, cand_v1, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC, max_workers=4
        )
        assert v1.ok, f"Expected 4-stage ref==cand_v1 to verify in Lean: {v1.stage_evidence}"
        assert v1.report.cache_hits == 0 and v1.report.cache_misses == 4
        for ev in v1.stage_evidence:
            assert set(ev.axioms) <= ALLOWED_LEAN_AXIOMS

        # 2. Mutate ONLY stage 2 -> 3/4 Lean proofs reused, ONLY stage 2 verified!
        v2 = eng.incremental_verify_equivalence(
            ref_src, cand_v2, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC, max_workers=4
        )
        assert v2.ok
        assert v2.report.cache_hits == 3
        assert v2.report.recomputed_stages == (2,)
        assert v2.stage_evidence[0].from_cache is True
        assert v2.stage_evidence[2].from_cache is False

        # 3. Buggy mutation in stage 1 -> 3/4 reused, stage 1 re-checked and REJECTED!
        v_bug = eng.incremental_verify_equivalence(
            ref_src, cand_bug, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC, max_workers=4
        )
        assert not v_bug.ok, "Buggy stage 1 MUST cause composed verification to fail!"
        assert v_bug.report.cache_hits == 3
        assert v_bug.report.recomputed_stages == (1,)
        assert v_bug.stage_evidence[1].ok is False

        # 4. Change arithmetic model to BITWISE_IEEE -> MUST invalidate REAL_ALGEBRAIC proofs and reject!
        v_ieee = eng.incremental_verify_equivalence(
            ref_src, cand_v1, arithmetic_model=eq.ArithmeticModel.BITWISE_IEEE, max_workers=4
        )
        assert not v_ieee.ok, "Distributive factoring MUST be rejected under BITWISE_IEEE!"
        assert v_ieee.report.cache_hits == 0
        assert v_ieee.report.cache_misses == 4

        # 5. Change verifier_version -> MUST invalidate cached proofs!
        v_ver = eng.incremental_verify_equivalence(
            ref_src,
            cand_v1,
            deps=inc.CompilerDepsKey(verifier_version="bean-verifier-v0.6.99"),
            arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC,
            max_workers=4,
        )
        assert v_ver.ok
        assert v_ver.report.cache_hits == 0
        assert v_ver.report.cache_misses == 4
    print("  [PASS] Incremental batched Lean 4 verification, reuse (3/4), bug detection, & strict invalidation")


def main() -> int:
    print("=== Bean v0.6 Part 6: Incremental Compilation & Verification ===")
    test_incremental_typecheck_compile_and_persistent_cache()
    test_strict_dependency_invalidation()
    test_incremental_batched_lean_verification_and_invalidation()
    print("=== ALL PART 6 INCREMENTAL TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
