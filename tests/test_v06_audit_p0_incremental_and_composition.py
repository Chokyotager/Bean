#!/usr/bin/env python3
"""Adversarial Audit Tests for P0-1 (Incremental Cache Soundness) & P0-2 (Whole-Program Proof Composition)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_equiv as eq
import bean_incremental as inc
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


def _pipe2(name: str, e0: str, e1: str) -> str:
    return f"""
bean {name}(X0: f32[N], Y0: f32[N], X1: f32[N], Y1: f32[N]) -> (Z0: f32[N], Z1: f32[N]) {{
    par i in 0..N {{
        Z0[i] := {e0}
    }}
    par i in 0..N {{
        Z1[i] := {e1}
    }}
}}
"""


def test_p0_1_cache_tampering_bool_confusion_replay_corruption_and_lean_change() -> None:
    ref = _pipe2("ref", "(X0[i] * Y0[i]) + (X0[i] * X0[i])", "(X1[i] * Y1[i]) + (X1[i] * X1[i])")
    cand_ok = _pipe2("cand_ok", "X0[i] * (Y0[i] + X0[i])", "X1[i] * (Y1[i] + X1[i])")
    cand_bug = _pipe2("cand_bug", "X0[i] * (Y0[i] + X0[i])", "X1[i] * Y1[i]")  # Stage 1 is BUGGY!

    with tempfile.TemporaryDirectory(prefix="bean_p01_audit_") as td:
        eng = inc.IncrementalEngine(cache_dir=td)
        v1 = eng.incremental_verify_equivalence(ref, cand_ok, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC)
        assert v1.ok and v1.report.cache_misses == 2
        cache_file = Path(td) / "bean_inc_verify_v2.json"
        assert cache_file.exists()

        # --- Attack 1: Boolean/string confusion (`"ok": "false"` and `"ok": 1`) ---
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        k0 = next(iter(raw["entries"].keys()))
        raw["entries"][k0]["ok"] = "false"  # bool("false") == True in Python!
        cache_file.write_text(json.dumps(raw), encoding="utf-8")

        eng_b = inc.IncrementalEngine(cache_dir=td)
        vb = eng_b.incremental_verify_equivalence(ref, cand_ok, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC)
        assert vb.ok  # Re-verified legitimately from Lean, NOT accepted as tampered cache hit!
        assert any("cache_rejected" in r and "invalid_ok_type" in r for r in vb.report.invalidation_reasons), (
            f"Expected string 'false' ok field to be rejected, got reasons={vb.report.invalidation_reasons}"
        )
        assert vb.report.cache_misses >= 1

        # --- Attack 2: Altered verdict + recomputed envelope SHA-256 + REPLAYED valid cert on BUGGY stage ---
        # Compute exact cache key that buggy stage 1 would look up, and plant stage 0's valid cert there!
        raw2 = json.loads(cache_file.read_text(encoding="utf-8"))
        valid_cert_dict = next(iter(raw2["entries"].values()))["certificate"]
        am = eq.ArithmeticModel.REAL_ALGEBRAIC
        assump = eq._default_assumptions_for_model(am)
        lean_fp = inc.compute_lean_env_fingerprint()
        eff_deps = inc.CompilerDepsKey(
            arithmetic_model=am.value,
            assumptions=tuple(sorted({
                f"eq_assumptions={json.dumps(assump.to_dict(), sort_keys=True)}",
                f"lean_env_fp={lean_fp}",
            })),
        )
        rs1 = inc.extract_stage_subgraphs(ref)[1]
        cs1_bug = inc.extract_stage_subgraphs(cand_bug)[1]
        forged_key = inc._sha256_json({
            "kind": "verify_equiv_v2",
            "ref_stage": rs1.content_hash,
            "cand_stage": cs1_bug.content_hash,
            "ref_deps": eng._stage_deps(eff_deps, rs1).deps_hash,
            "cand_deps": eng._stage_deps(eff_deps, cs1_bug).deps_hash,
            "lean_env_fp": lean_fp,
        })
        forged_body = {
            "schema": inc.CACHE_SCHEMA_VERSION,
            "cache_key": forged_key,
            "lean_env_fingerprint": lean_fp,
            "ok": True,
            "status": "PROVED",
            "cert_sha256": valid_cert_dict["certificate_sha256"],
            "axioms": list(valid_cert_dict["lean_axioms"]),
            "certificate": valid_cert_dict,
        }
        forged_body["record_sha256"] = inc._sha256_json(forged_body)
        raw2["entries"][forged_key] = forged_body
        cache_file.write_text(json.dumps(raw2), encoding="utf-8")

        eng_forge = inc.IncrementalEngine(cache_dir=td)
        vf = eng_forge.incremental_verify_equivalence(ref, cand_bug, arithmetic_model=am)
        assert not vf.ok, "Forged/replayed cache entry on buggy stage 1 MUST be rejected!"
        assert any("cache_rejected:stage_1" in r for r in vf.report.invalidation_reasons), (
            f"Expected forged replay rejection reason, got {vf.report.invalidation_reasons}"
        )

        # --- Attack 3: Truncated / corrupted JSON (interrupted write) ---
        cache_file.write_text('{"schema": "bean_inc_cache_v2", "entries": {"k": {"ok": tru', encoding="utf-8")
        eng_corr = inc.IncrementalEngine(cache_dir=td)
        assert eng_corr.corrupted_cache_files_rejected == 1
        vc = eng_corr.incremental_verify_equivalence(ref, cand_ok, arithmetic_model=am)
        assert vc.ok and vc.report.cache_misses == 2
        # Cache file is atomically repaired!
        repaired = json.loads(cache_file.read_text(encoding="utf-8"))
        assert repaired["schema"] == inc.CACHE_SCHEMA_VERSION and len(repaired["entries"]) == 2

        # --- Attack 4: `lean_recheck` mode independently machine-checks persisted certificate in Lean 4 ---
        eng_rc = inc.IncrementalEngine(cache_dir=td)
        vrc = eng_rc.incremental_verify_equivalence(
            ref, cand_ok, arithmetic_model=am, verify_evidence_mode="lean_recheck"
        )
        assert vrc.ok and vrc.report.cache_hits == 2
        assert all(ev.trust_boundary == "lean_rechecked_from_cache" for ev in vrc.stage_evidence)
        assert all(set(ev.axioms) <= ALLOWED_LEAN_AXIOMS for ev in vrc.stage_evidence)

        # --- Attack 5: Concurrent writers sharing cache_dir ---
        def _worker(wi: int) -> bool:
            e = inc.IncrementalEngine(cache_dir=td)
            r = e.incremental_verify_equivalence(ref, cand_ok, arithmetic_model=am)
            return r.ok

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(pool.map(_worker, range(4)))
        assert json.loads(cache_file.read_text(encoding="utf-8"))["schema"] == inc.CACHE_SCHEMA_VERSION

        # --- Attack 6: Modified Lean source invalidates ALL cached verification entries! ---
        lean_copy = Path(td) / "lean_ws"
        shutil.copytree(ROOT / "lean", lean_copy, ignore=shutil.ignore_patterns(".lake"))
        # Symlink .lake so lake build artifacts work fast in the temporary copy
        (lean_copy / ".lake").symlink_to(ROOT / "lean" / ".lake")
        eng_l1 = inc.IncrementalEngine(cache_dir=Path(td) / "lean_cache")
        vl1 = eng_l1.incremental_verify_equivalence(ref, cand_ok, arithmetic_model=am, lean_dir=lean_copy)
        assert vl1.ok and vl1.report.cache_misses == 2
        # Hit before editing Lean source
        vl1_hit = eng_l1.incremental_verify_equivalence(ref, cand_ok, arithmetic_model=am, lean_dir=lean_copy)
        assert vl1_hit.ok and vl1_hit.report.cache_hits == 2
        # Edit Lean source comment -> fingerprint changes -> MUST invalidate 100% of cache!
        equiv_lean = lean_copy / "Bean" / "Verified" / "EquivCert.lean"
        equiv_lean.write_text(equiv_lean.read_text(encoding="utf-8") + "\n-- audit_touch\n", encoding="utf-8")
        vl2 = eng_l1.incremental_verify_equivalence(ref, cand_ok, arithmetic_model=am, lean_dir=lean_copy)
        assert vl2.ok and vl2.report.cache_hits == 0 and vl2.report.cache_misses == 2

    print("  [PASS] P0-1 Incremental cache soundness (bool/str confusion, forged replay, truncation, concurrency, Lean edit, lean_recheck)")


def test_p0_2_whole_program_composition_adversarial_counterexamples() -> None:
    eng = inc.IncrementalEngine()
    am = eq.ArithmeticModel.REAL_ALGEBRAIC

    # Counterexample 1: Swapped output tuple ordering `-> (Z0, Z1)` vs `-> (Z1, Z0)`
    ref_out_ord = _pipe2("r_oo", "X0[i] + Y0[i]", "X1[i] * Y1[i]")
    cand_out_swapped = """
bean c_oo(X0: f32[N], Y0: f32[N], X1: f32[N], Y1: f32[N]) -> (Z1: f32[N], Z0: f32[N]) {
    par i in 0..N { Z0[i] := X0[i] + Y0[i] }
    par i in 0..N { Z1[i] := X1[i] * Y1[i] }
}
"""
    r1 = eng.incremental_verify_equivalence(ref_out_ord, cand_out_swapped, arithmetic_model=am)
    assert not r1.ok, "Swapped output signature order MUST NEVER verify equivalent!"
    assert r1.composition is not None and not r1.composition.composable
    assert "output_signature_or_order_mismatch" in r1.composition.violations

    # Counterexample 2: Swapped input signature ordering `(X0, Y0)` vs `(Y0, X0)`
    ref_in_ord = """
bean r_io(X0: f32[N], Y0: f32[N]) -> (Z0: f32[N]) {
    par i in 0..N { Z0[i] := X0[i] - Y0[i] }
}
"""
    cand_in_swapped = """
bean c_io(Y0: f32[N], X0: f32[N]) -> (Z0: f32[N]) {
    par i in 0..N { Z0[i] := X0[i] - Y0[i] }
}
"""
    r2 = eng.incremental_verify_equivalence(ref_in_ord, cand_in_swapped, arithmetic_model=am)
    assert not r2.ok, "Swapped input signature order MUST NEVER verify equivalent!"
    assert r2.composition is not None and "input_signature_or_order_mismatch" in r2.composition.violations

    # Counterexample 3: WAW clobbering / reversed overwrite stages
    ref_waw = """
bean r_waw(X: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := X[i] + 1.0 }
    par i in 0..N { Y[i] := X[i] * 2.0 }
}
"""
    cand_waw = """
bean c_waw(X: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := X[i] * 2.0 }
    par i in 0..N { Y[i] := X[i] + 1.0 }
}
"""
    r3 = eng.incremental_verify_equivalence(ref_waw, cand_waw, arithmetic_model=am, fallback_whole_program=False)
    assert not r3.ok and r3.status == "UNKNOWN"
    assert r3.composition is not None and any("duplicate_write_WAW" in v for v in r3.composition.violations)

    # Counterexample 4: Reordered producer-consumer (WAR / reading output before producer writes it!)
    ref_pc = """
bean r_pc(X: f32[N]) -> (T: f32[N], Y: f32[N]) {
    par i in 0..N { T[i] := X[i] + 1.0 }
    par i in 0..N { Y[i] := T[i] * 2.0 }
}
"""
    cand_pc_bad_order = """
bean c_pc_bad(X: f32[N]) -> (T: f32[N], Y: f32[N]) {
    par i in 0..N { Y[i] := T[i] * 2.0 }
    par i in 0..N { T[i] := X[i] + 1.0 }
}
"""
    r4 = eng.incremental_verify_equivalence(ref_pc, cand_pc_bad_order, arithmetic_model=am, fallback_whole_program=False)
    assert not r4.ok and r4.status == "UNKNOWN"
    assert r4.composition is not None and any("reads_uninitialized_or_later_written_tensor" in v for v in r4.composition.violations)

    # Counterexample 5: Omitted stage (unwritten output Z1!)
    cand_omit = """
bean c_omit(X0: f32[N], Y0: f32[N], X1: f32[N], Y1: f32[N]) -> (Z0: f32[N], Z1: f32[N]) {
    par i in 0..N { Z0[i] := X0[i] + Y0[i] }
}
"""
    r5 = eng.incremental_verify_equivalence(ref_out_ord, cand_omit, arithmetic_model=am)
    assert not r5.ok
    assert r5.composition is not None and not r5.composition.composable

    # Counterexample 6: Duplicated stage
    cand_dup = """
bean c_dup(X0: f32[N], Y0: f32[N], X1: f32[N], Y1: f32[N]) -> (Z0: f32[N], Z1: f32[N]) {
    par i in 0..N { Z0[i] := X0[i] + Y0[i] }
    par i in 0..N { Z1[i] := X1[i] * Y1[i] }
    par i in 0..N { Z1[i] := X1[i] * Y1[i] }
}
"""
    r6 = eng.incremental_verify_equivalence(ref_out_ord, cand_dup, arithmetic_model=am, fallback_whole_program=False)
    assert not r6.ok and r6.composition is not None and not r6.composition.composable

    # Counterexample 7: Mutable state across stages -> blocked from stage composition!
    ref_state = """
bean r_st(X: f32[N]) state (S: f32[N]) -> (Y: f32[N]) {
    par i in 0..N { Y[i] := X[i] + S[i] }
}
"""
    r7 = eng.incremental_verify_equivalence(ref_state, ref_state, arithmetic_model=am, fallback_whole_program=False)
    assert not r7.ok and r7.status == "UNKNOWN"
    assert r7.composition is not None and "mutable_state_cross_stage_unsupported" in r7.composition.violations

    # Positive composition check: valid acyclic producer-consumer DAG (T -> Y) with factoring!
    ref_dag = """
bean r_dag(X: f32[N], W: f32[N]) -> (T: f32[N], Y: f32[N]) {
    par i in 0..N { T[i] := (X[i] * W[i]) + (X[i] * X[i]) }
    par i in 0..N { Y[i] := (T[i] + 0.0) * 1.0 }
}
"""
    cand_dag = """
bean c_dag(X: f32[N], W: f32[N]) -> (T: f32[N], Y: f32[N]) {
    par i in 0..N { T[i] := X[i] * (W[i] + X[i]) }
    par i in 0..N { Y[i] := T[i] }
}
"""
    rdag = eng.incremental_verify_equivalence(ref_dag, cand_dag, arithmetic_model=am)
    assert rdag.ok, f"Expected valid acyclic producer-consumer DAG to compose: {rdag}"
    assert rdag.composition is not None and rdag.composition.composable
    assert rdag.composition.dag_edges == ((0, 1, "T"),)

    print("  [PASS] P0-2 Whole-program proof composition (7 adversarial counterexamples rejected + valid acyclic DAG composed)")


def main() -> int:
    print("=== Bean v0.6 Audit P0-1 & P0-2: Incremental Cache & Composition Soundness ===")
    test_p0_1_cache_tampering_bool_confusion_replay_corruption_and_lean_change()
    test_p0_2_whole_program_composition_adversarial_counterexamples()
    print("=== ALL P0-1 & P0-2 AUDIT TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
