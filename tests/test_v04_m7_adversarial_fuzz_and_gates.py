#!/usr/bin/env python3
"""Bean v0.4 Milestone 7 — Adversarial Megakernel Fuzzing (`MegaFuzz`) & Release Gates.

Verifies Item 12 (`MegaFuzz`) in `src/bean_fuzz.py` Section 14:
  1. Baseline valid multi-stage & multi-layer megakernel certificate generation
     passes BOTH structural validation AND Lean 4 `Bean.Verified.MegaSound` with
     clean axioms (`⊆ {propext, Classical.choice, Quot.sound}`).
  2. ALL 12 required adversarial megakernel mutation families (plus all key
     sub-variants) are rejected by BOTH the structural validator AND real Lean 4
     `Bean.Verified.MegaSound.validateMegaEndToEnd`:
       - `missing_task`
       - `duplicate_task`
       - `deadlock_worker_cycle` (same-worker invert & 2-worker cross-cycle)
       - `deadlock_dep_cycle`
       - `residency_overcommit`
       - `missing_release_fence`
       - `missing_acquire_wait`
       - `wrong_counter_expected`
       - `stale_counter_epoch`
       - `scratch_lifetime_overlap`
       - `envelope_spill_or_smem_violation` (spill, max_regs, max_smem)
       - `tile_contract_violation` (undrained_async, raw_early_return,
         unverified_strict_v1, mismatched_block_threads, tampered_emitted_sha256)
  3. No-op / self-canceling / canonical-order-preserving mutations are explicitly
     classified as `"unknown_equivalence"` (NEVER false `"soundness_counterexample"`).
  4. Automatic delta-minimization (`minimize_mega_counterexample`) shrinks a
     multi-layer counterexample against synthetic defective validators down to
     minimal tasks/edges/counters/accesses, while production `MegaSound` rejects it.
  5. Per-case watchdog timeout enforcement cleanly classifies hanging checks as
     `"watchdog_timeout"`.
  6. Full `run_mega_fuzz_campaign` executes in BOTH fast structural mode and real
     Lean 4 `use_lean=True` mode with 100% kill rate, 0 false acceptances, and
     complete 12/12 family coverage.
  7. Backwards compatibility with existing v0.3 `BeanFuzz` symbols and APIs.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import bean_fuzz as bf
from bean_fuzz import (
    BeanFuzzEngine,
    EMPIRICAL_DISCLAIMER,
    MEGA_ADVERSARIAL_MUTATIONS,
    MEGA_ADVERSARIAL_MUTATION_MAP,
    MEGA_ADVERSARIAL_MUTATION_NAMES,
    MEGA_NOOP_EQUIVALENCE_MUTATIONS,
    MegaAdversarialMutation,
    MegaCertSpec,
    MegaFuzzCaseResult,
    MegaFuzzEngine,
    MegaFuzzReport,
    MegaMinimizedCounterexample,
    apply_mega_mutation,
    apply_mega_mutation_chain,
    generate_valid_mega_cert,
    minimize_mega_counterexample,
    run_mega_fuzz_campaign,
    validate_mega_cert_structural,
    verify_mega_cert_lean,
)

REQUIRED_12_FAMILIES = (
    "missing_task",
    "duplicate_task",
    "deadlock_worker_cycle",
    "deadlock_dep_cycle",
    "residency_overcommit",
    "missing_release_fence",
    "missing_acquire_wait",
    "wrong_counter_expected",
    "stale_counter_epoch",
    "scratch_lifetime_overlap",
    "envelope_spill_or_smem_violation",
    "tile_contract_violation",
)

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


class TestV04M7AdversarialMegaFuzz(unittest.TestCase):
    # ------------------------------------------------------------------
    # Test 1: Catalog completeness & baseline valid cert (Structural + Lean 4)
    # ------------------------------------------------------------------
    def test_1_catalog_and_baseline_valid_certs(self) -> None:
        self.assertEqual(len(MEGA_ADVERSARIAL_MUTATIONS), 12)
        self.assertEqual(set(MEGA_ADVERSARIAL_MUTATION_NAMES), set(REQUIRED_12_FAMILIES))
        for name in REQUIRED_12_FAMILIES:
            m = MEGA_ADVERSARIAL_MUTATION_MAP[name]
            self.assertIsInstance(m, MegaAdversarialMutation)
            self.assertTrue(len(m.variants) >= 1)

        rng = random.Random(42)
        # Multi-stage, multi-layer static persistent megakernel cert
        cert_static = generate_valid_mega_cert(
            rng, num_stages=3, tiles_per_stage=2, num_layers=2, scheduling_mode="static", include_cuda_src=True
        )
        ok_s, reasons_s = validate_mega_cert_structural(cert_static)
        self.assertTrue(ok_s, f"Baseline static multi-layer cert failed structural validation: {reasons_s}")
        self.assertIsNotNone(cert_static.layer_spec)
        self.assertEqual(cert_static.layer_spec["num_layers"], 2)

        # Serialization round-trip preserves canonical fingerprint
        rt = MegaCertSpec.from_dict(cert_static.to_dict())
        self.assertEqual(rt.canonical_fingerprint(), cert_static.canonical_fingerprint())

        # Real Lean 4 `Bean.Verified.MegaSound` verification + clean axioms
        lean_res = verify_mega_cert_lean(cert_static, timeout_s=60.0)
        self.assertTrue(lean_res.passed, f"Baseline static cert failed Lean MegaSound: {lean_res.errors}")
        self.assertTrue(lean_res.lean_verified)
        self.assertTrue(lean_res.axioms_clean)
        self.assertTrue(set(lean_res.axioms).issubset(ALLOWED_AXIOMS))

        # Dynamic-ready scheduling mode baseline
        cert_dyn = generate_valid_mega_cert(
            rng, num_stages=2, tiles_per_stage=2, num_layers=1, scheduling_mode="dynamic_ready", include_cuda_src=False
        )
        ok_d, reasons_d = validate_mega_cert_structural(cert_dyn)
        self.assertTrue(ok_d, f"Baseline dynamic cert failed structural validation: {reasons_d}")
        lean_dyn = verify_mega_cert_lean(cert_dyn, timeout_s=60.0)
        self.assertTrue(lean_dyn.passed, f"Baseline dynamic cert failed Lean MegaSound: {lean_dyn.errors}")

    # ------------------------------------------------------------------
    # Test 2: All 12 adversarial mutation families (Structural + Lean 4)
    # ------------------------------------------------------------------
    def test_2_all_12_adversarial_families_structural_and_lean(self) -> None:
        rng = random.Random(2026)
        base = generate_valid_mega_cert(
            rng, num_stages=2, tiles_per_stage=2, num_layers=2, scheduling_mode="static", include_cuda_src=True
        )
        self.assertTrue(validate_mega_cert_structural(base)[0])

        # Build mutated certs for all 12 families (plus explicit sub-variants for multi-variant families)
        cases: list[tuple[str, str | None, MegaCertSpec]] = []
        for idx, fam in enumerate(REQUIRED_12_FAMILIES):
            mut_cert, applied, desc = apply_mega_mutation(base, fam, rng=random.Random(100 + idx))
            self.assertTrue(applied, f"Mutation {fam} failed to apply: {desc}")
            self.assertNotEqual(
                mut_cert.canonical_fingerprint(),
                base.canonical_fingerprint(),
                f"Mutation {fam} must alter canonical certificate",
            )
            ok_st, reasons_st = validate_mega_cert_structural(mut_cert)
            self.assertFalse(ok_st, f"Structural validator falsely accepted {fam} ({desc})!")
            self.assertTrue(len(reasons_st) >= 1)
            cases.append((fam, None, mut_cert))

        # Verify ALL 12 mutated certs are rejected by REAL Lean 4 MegaSound (in parallel for speed)
        def _check_lean(item: tuple[str, str | None, MegaCertSpec]) -> tuple[str, bool, list[str]]:
            fam, var, c = item
            # For pure Lean-level check of every family (even when CUDA audit would also reject),
            # test both full verify_mega_cert_lean AND pure Lean cert (emitted_cuda_src=None)
            res_full = verify_mega_cert_lean(c, timeout_s=60.0)
            c_lean_only = c.clone()
            c_lean_only.emitted_cuda_src = None
            if fam == "tile_contract_violation" and var == "tampered_emitted_sha256":
                c_lean_only.emitted_sha256 = ""
            res_lean = verify_mega_cert_lean(c_lean_only, timeout_s=60.0)
            return fam, (not res_full.passed) and (not res_lean.passed), res_full.errors + res_lean.errors

        with ThreadPoolExecutor(max_workers=6) as pool:
            lean_outcomes = list(pool.map(_check_lean, cases))

        for fam, both_rejected, errs in lean_outcomes:
            self.assertTrue(both_rejected, f"Lean 4 MegaSound falsely accepted {fam}! errs={errs}")

    # ------------------------------------------------------------------
    # Test 3: Exhaustive sub-variants (envelope, tile_contract, deadlock, stale_epoch)
    # ------------------------------------------------------------------
    def test_3_all_critical_subvariants_structural_and_lean(self) -> None:
        base_cuda = generate_valid_mega_cert(
            random.Random(77), num_stages=2, tiles_per_stage=2, num_layers=2, scheduling_mode="static", include_cuda_src=True
        )
        base_no_cuda = generate_valid_mega_cert(
            random.Random(77), num_stages=2, tiles_per_stage=2, num_layers=2, scheduling_mode="static", include_cuda_src=False
        )

        subvariant_matrix = [
            ("deadlock_worker_cycle", "same_worker_invert", base_no_cuda),
            ("deadlock_worker_cycle", "two_worker_cross_cycle", base_no_cuda),
            ("stale_counter_epoch", "non_monotonic", base_no_cuda),
            ("stale_counter_epoch", "reused_epoch_conflict", base_no_cuda),
            ("scratch_lifetime_overlap", "write_write_overlap", base_no_cuda),
            ("scratch_lifetime_overlap", "write_read_overlap", base_no_cuda),
            ("envelope_spill_or_smem_violation", "spill", base_no_cuda),
            ("envelope_spill_or_smem_violation", "max_regs", base_no_cuda),
            ("envelope_spill_or_smem_violation", "max_smem", base_no_cuda),
            ("tile_contract_violation", "undrained_async", base_cuda),
            ("tile_contract_violation", "raw_early_return", base_cuda),
            ("tile_contract_violation", "unverified_strict_v1", base_no_cuda),
            ("tile_contract_violation", "mismatched_block_threads", base_no_cuda),
            ("tile_contract_violation", "tampered_emitted_sha256", base_cuda),
            ("tile_contract_violation", "tampered_emitted_sha256", base_no_cuda),
        ]

        mutated_items: list[tuple[str, str, MegaCertSpec]] = []
        for fam, var, b in subvariant_matrix:
            mc, applied, desc = apply_mega_mutation(b, fam, rng=random.Random(9), variant=var)
            self.assertTrue(applied, f"{fam}({var}) failed to apply")
            ok_st, _ = validate_mega_cert_structural(mc)
            self.assertFalse(ok_st, f"Structural validator falsely accepted {fam}({var}): {desc}")
            mutated_items.append((fam, var, mc))

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda it: (it[0], it[1], verify_mega_cert_lean(it[2], timeout_s=60.0)), mutated_items))

        for fam, var, res in results:
            self.assertFalse(res.passed, f"Lean MegaSound falsely accepted {fam}({var})!")

    # ------------------------------------------------------------------
    # Test 4: No-op / self-canceling mutations -> "unknown_equivalence"
    # ------------------------------------------------------------------
    def test_4_noop_and_self_canceling_classified_as_unknown_equivalence(self) -> None:
        base = generate_valid_mega_cert(
            random.Random(303), num_stages=2, tiles_per_stage=2, num_layers=1, scheduling_mode="static", include_cuda_src=True
        )
        engine_struct = MegaFuzzEngine(seed=303, use_lean=False)
        for idx, noop_name in enumerate(MEGA_NOOP_EQUIVALENCE_MUTATIONS):
            res = engine_struct.evaluate_case(idx, base, (noop_name,))
            self.assertEqual(
                res.outcome,
                "unknown_equivalence",
                f"No-op mutation {noop_name!r} MUST be 'unknown_equivalence', got {res.outcome!r}",
            )
            self.assertTrue(res.validator_accepted)
            self.assertTrue(res.structural_valid)
            self.assertIsNone(res.minimized_counterexample)

        # Also verify under real Lean 4 mode!
        engine_lean = MegaFuzzEngine(seed=303, use_lean=True, timeout_s_per_case=60.0)
        res_lean = engine_lean.evaluate_case(0, base, ("noop_self_cancel_fence",))
        self.assertEqual(res_lean.outcome, "unknown_equivalence")
        self.assertTrue(res_lean.validator_accepted)

    # ------------------------------------------------------------------
    # Test 5: Automatic Delta-Minimization on Synthetic Defective Validators
    # ------------------------------------------------------------------
    def test_5_minimize_mega_counterexample_on_defective_validators(self) -> None:
        # Build a large 2-layer, 3-stage, 2-tile-per-stage cert (12 tasks, 20 deps, 5 counters, 20 accesses)
        large_base = generate_valid_mega_cert(
            random.Random(505),
            num_stages=3,
            tiles_per_stage=2,
            num_layers=2,
            scheduling_mode="static",
            include_cuda_src=False,
        )
        self.assertEqual(len(large_base.tasks), 12)
        self.assertGreaterEqual(len(large_base.deps), 16)
        self.assertGreaterEqual(len(large_base.accesses), 16)

        # Case A: Defective validator forgets memory-race / scratch-overlap checking
        def buggy_no_race_check(cert: MegaCertSpec) -> tuple[bool, str]:
            ok, reasons = validate_mega_cert_structural(cert)
            non_race = [r for r in reasons if "data race" not in r and "scratch overlap" not in r]
            return (len(non_race) == 0), "; ".join(non_race)

        engine_buggy_a = MegaFuzzEngine(seed=505, use_lean=False, validator_fn=buggy_no_race_check)
        res_a = engine_buggy_a.evaluate_case(
            1, large_base, ("scratch_lifetime_overlap",), variants=("write_write_overlap",), auto_minimize=True
        )
        self.assertEqual(res_a.outcome, "soundness_counterexample")
        self.assertIsNotNone(res_a.minimized_counterexample)
        min_a = res_a.minimized_counterexample
        assert min_a is not None
        self.assertTrue(min_a.reproduces)
        self.assertLess(min_a.minimized_counts["tasks"], min_a.original_counts["tasks"])
        self.assertEqual(min_a.minimized_counts["tasks"], 2)
        self.assertEqual(min_a.minimized_counts["deps"], 0)
        self.assertEqual(min_a.minimized_counts["accesses"], 2)
        # Confirm minimized counterexample is STILL rejected by real production Lean 4 MegaSound!
        prod_lean_a = verify_mega_cert_lean(min_a.minimized_cert, timeout_s=60.0)
        self.assertFalse(prod_lean_a.passed, "Production Lean MegaSound MUST reject minimized race counterexample!")

        # Case B: Defective validator forgets release-fence checking
        def buggy_no_fence_check(cert: MegaCertSpec) -> tuple[bool, str]:
            ok, reasons = validate_mega_cert_structural(cert)
            non_fence = [r for r in reasons if "release fence" not in r and "has_release_fence" not in r]
            return (len(non_fence) == 0), "; ".join(non_fence)

        bad_fence_cert, applied_f, _ = apply_mega_mutation(
            large_base, "missing_release_fence", rng=random.Random(7)
        )
        self.assertTrue(applied_f)

        def repro_fence(cand: MegaCertSpec) -> bool:
            s_ok, _ = validate_mega_cert_structural(cand)
            b_ok, _ = buggy_no_fence_check(cand)
            return (not s_ok) and b_ok

        min_b = minimize_mega_counterexample(bad_fence_cert, repro_fence)
        self.assertTrue(min_b.reproduces)
        self.assertEqual(min_b.minimized_counts["tasks"], 2)
        self.assertEqual(min_b.minimized_counts["deps"], 1)
        self.assertEqual(min_b.minimized_counts["counters"], 1)
        # Hardened P0-1 validator requires per-task memory access coverage (deleted accesses are rejected!),
        # so 2 tasks retain 2 minimal accesses (1 per task) rather than 0.
        self.assertEqual(min_b.minimized_counts["accesses"], 2)
        prod_lean_b = verify_mega_cert_lean(min_b.minimized_cert, timeout_s=60.0)
        self.assertFalse(prod_lean_b.passed, "Production Lean MegaSound MUST reject minimized fence counterexample!")

    # ------------------------------------------------------------------
    # Test 6: Watchdog timeout & infrastructure exception classification (P1-6)
    # ------------------------------------------------------------------
    def test_6_watchdog_timeout_and_infra_error_classification(self) -> None:
        base = generate_valid_mega_cert(random.Random(606), num_stages=2, tiles_per_stage=2, num_layers=1)

        # 6a. Hanging validator -> watchdog_timeout (NEVER verified_rejected, NEVER inflates kill_rate!)
        def hanging_validator(_cert: MegaCertSpec) -> tuple[bool, str]:
            time.sleep(0.5)
            return True, ""

        engine_to = MegaFuzzEngine(
            seed=606,
            timeout_s_per_case=0.05,
            use_lean=False,
            validator_fn=hanging_validator,
        )
        res_to = engine_to.evaluate_case(0, base, ("missing_task",))
        self.assertEqual(res_to.outcome, "watchdog_timeout")
        self.assertIsNone(res_to.validator_accepted)
        self.assertIn("timeout", res_to.validator_error.lower())

        rep_to = engine_to.run_campaign(budget=3, include_noop_probes=False)
        self.assertEqual(rep_to.verified_rejected, 0)
        self.assertGreaterEqual(rep_to.watchdog_timeouts, 2)
        self.assertEqual(rep_to.kill_rate, 0.0)

        # 6b. Crashing validator -> infra_error (NEVER verified_rejected, NEVER inflates kill_rate!)
        def crashing_validator(_cert: MegaCertSpec) -> tuple[bool, str]:
            raise RuntimeError("simulated validator crash")

        engine_err = MegaFuzzEngine(
            seed=606,
            timeout_s_per_case=5.0,
            use_lean=False,
            validator_fn=crashing_validator,
        )
        res_err = engine_err.evaluate_case(0, base, ("missing_task",))
        self.assertEqual(res_err.outcome, "infra_error")
        self.assertIsNone(res_err.validator_accepted)
        self.assertIn("simulated validator crash", res_err.validator_error)

        rep_err = engine_err.run_campaign(budget=3, include_noop_probes=False)
        self.assertEqual(rep_err.verified_rejected, 0)
        self.assertGreaterEqual(rep_err.infra_errors, 2)
        self.assertEqual(rep_err.kill_rate, 0.0)

        # 6c. Genuine Lean subprocess timeout (0.001s) -> watchdog_timeout (NEVER verified_rejected!)
        engine_lean_to = MegaFuzzEngine(seed=606, timeout_s_per_case=0.001, use_lean=True)
        res_lean_to = engine_lean_to.evaluate_case(0, base, ("missing_task",))
        self.assertEqual(
            res_lean_to.outcome,
            "watchdog_timeout",
            f"Genuine Lean timeout MUST classify as watchdog_timeout, got {res_lean_to.outcome} ({res_lean_to.validator_error})",
        )
        self.assertIsNone(res_lean_to.validator_accepted)

        # 6d. Real-emitted-CUDA & joint certificate adversarial suite (P0-1 + P1-6)
        from bean_mega_ir import BufferBinding, MegaBuffer, MegaEdge, MegaGraph, MegaLayerLoop, MegaNode
        from bean_sched import MegaEnvelope
        from bean_fuzz import run_real_cuda_mega_adversarial_suite

        src_a = "bean s_a(X: f32[B, D]) -> (T: f32[B, D]) { par b in 0..B { par d in 0..D { T[b, d] := X[b, d] * 2.0 } } }"
        src_b = "bean s_b(T: f32[B, D]) -> (Y: f32[B, D]) { par b in 0..B { par d in 0..D { Y[b, d] := T[b, d] + 1.0 } } }"
        g = MegaGraph(
            name="fuzz_real_cuda",
            buffers=[
                MegaBuffer("X", "f32", ("B", "D"), kind="input", owner="caller"),
                MegaBuffer("T", "f32", ("B", "D"), kind="scratch", owner="megakernel"),
                MegaBuffer("Y", "f32", ("B", "D"), kind="output", owner="caller"),
            ],
            nodes=[
                MegaNode("n0", "s_a", bean_source=src_a, grid_dims=("auto", "auto", "auto"),
                         input_bindings={"X": BufferBinding("X", 0)}, output_bindings={"T": BufferBinding("T", 1)},
                         dim_bindings={"B": "B", "D": "D"}, stage=0, layer_scoped=True),
                MegaNode("n1", "s_b", bean_source=src_b, grid_dims=("auto", "auto", "auto"),
                         input_bindings={"T": BufferBinding("T", 1)}, output_bindings={"Y": BufferBinding("Y", 1)},
                         dim_bindings={"B": "B", "D": "D"}, stage=1, layer_scoped=True),
            ],
            edges=[MegaEdge("e0", "n0", "n1", "tile_dep", "T", 1)],
            dim_args=("B", "D", "NUM_LAYERS"),
            layer_loops=[MegaLayerLoop("lp", "NUM_LAYERS", ("n0", "n1"), "layer", (), (), "X", "Y")],
        )
        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)
        suite = run_real_cuda_mega_adversarial_suite(g, {"B": 2, "D": 32, "NUM_LAYERS": 2}, env, num_ctas=4)
        self.assertTrue(suite["baseline_accepted"], suite["outcomes"])
        self.assertEqual(suite["soundness_counterexamples"], 0, suite["outcomes"])
        self.assertEqual(suite["watchdog_timeouts"], 0, suite["outcomes"])
        self.assertEqual(suite["infra_errors"], 0, suite["outcomes"])
        self.assertAlmostEqual(suite["kill_rate"], 1.0)
        self.assertGreaterEqual(suite["verified_rejected"], 7)

    # ------------------------------------------------------------------
    # Test 7: Full `run_mega_fuzz_campaign` (Structural & Real Lean 4)
    # ------------------------------------------------------------------
    def test_7_full_campaigns_structural_and_lean(self) -> None:
        # 7a. High-budget structural campaign (40 cases: baselines, no-ops, all 12 families, composed chains)
        rep_fast = run_mega_fuzz_campaign(
            seed=2026,
            budget=40,
            timeout_s_per_case=10.0,
            use_lean=False,
            include_composed=True,
            include_noop_probes=True,
            include_cuda_src=True,
        )
        self.assertIsInstance(rep_fast, MegaFuzzReport)
        self.assertEqual(rep_fast.total_cases, 40)
        self.assertEqual(rep_fast.soundness_counterexamples, 0)
        self.assertEqual(rep_fast.false_acceptances, 0)
        self.assertEqual(rep_fast.baseline_rejected, 0)
        self.assertEqual(rep_fast.watchdog_timeouts, 0)
        self.assertGreaterEqual(rep_fast.baseline_accepted, 1)
        self.assertGreaterEqual(rep_fast.unknown_equivalence, 1)
        self.assertAlmostEqual(rep_fast.kill_rate, 1.0)
        for fam in REQUIRED_12_FAMILIES:
            self.assertIn(fam, rep_fast.per_family_stats, f"Missing family {fam} in campaign report")
            self.assertGreaterEqual(rep_fast.per_family_stats[fam]["verified_rejected"], 1)
            self.assertEqual(rep_fast.per_family_stats[fam]["soundness_counterexample"], 0)
        # JSON serialization check
        parsed = json.loads(rep_fast.to_json())
        self.assertEqual(parsed["false_acceptances"], 0)
        self.assertEqual(parsed["disclaimer"], EMPIRICAL_DISCLAIMER)

        # 7b. Real Lean 4 `MegaSound` campaign (16 cases: baseline + noop + all 12 families + 2 extra/composed)
        rep_lean = run_mega_fuzz_campaign(
            seed=4242,
            budget=16,
            timeout_s_per_case=60.0,
            use_lean=True,
            include_composed=True,
            include_noop_probes=True,
            include_cuda_src=True,
            max_workers=6,
        )
        self.assertTrue(rep_lean.use_lean)
        self.assertEqual(rep_lean.total_cases, 16)
        self.assertEqual(rep_lean.soundness_counterexamples, 0)
        self.assertEqual(rep_lean.false_acceptances, 0)
        self.assertEqual(rep_lean.baseline_rejected, 0)
        self.assertEqual(rep_lean.watchdog_timeouts, 0)
        self.assertGreaterEqual(rep_lean.baseline_accepted, 1)
        self.assertGreaterEqual(rep_lean.unknown_equivalence, 1)
        self.assertAlmostEqual(rep_lean.kill_rate, 1.0)
        for fam in REQUIRED_12_FAMILIES:
            self.assertIn(fam, rep_lean.per_family_stats, f"Missing family {fam} in Lean campaign")
            self.assertGreaterEqual(rep_lean.per_family_stats[fam]["verified_rejected"], 1)
            self.assertEqual(rep_lean.per_family_stats[fam]["soundness_counterexample"], 0)

    # ------------------------------------------------------------------
    # Test 8: Backwards compatibility gate for existing v0.3 BeanFuzz APIs
    # ------------------------------------------------------------------
    def test_8_v03_beanfuzz_backward_compat_gate(self) -> None:
        # Ensure all existing v0.3 public symbols remain intact and functional
        for sym in (
            "BeanFuzzEngine",
            "PopulationA",
            "PopulationB",
            "PopulationC",
            "PopulationD",
            "PopulationE",
            "PopulationF",
            "IsolatedSandbox",
            "EquivalenceFilter",
            "minimize_counterexample",
            "compare_evolutionary_vs_random",
            "run_historical_defect_rediscovery",
        ):
            self.assertTrue(hasattr(bf, sym), f"Missing v0.3 BeanFuzz symbol {sym}")

        # Quick smoke check of v0.3 BeanFuzzEngine
        eng = BeanFuzzEngine(seed=17)
        rep = eng.run_campaign(mode="ci", budget=2, strict_budget=0, run_native_exec=False)
        self.assertEqual(rep.metrics.total_evaluations, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
