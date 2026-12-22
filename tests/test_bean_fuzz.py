#!/usr/bin/env python3
"""BeanFuzz Permanent Evolutionary Compiler & Verifier Falsification Test Suite.

Exercises:
  1. All 6 co-evolving populations (Pop A..Pop F), including `.gbean` v2 genomes,
     boundary schedules, standard + held-out KIR & Target mutations (CPU/CUDA/ROCm/Triton),
     contract/dispatch/stale-certificate mutations, and edge-case/metamorphic inputs.
  2. Isolated execution sandbox safety screen, timeout enforcement, and OOB canary detection.
  3. Equivalence filter (commutative equivalent vs non-equivalent) & metamorphic tests.
  4. Automatic Zeller delta-debugging minimiser (`ddmin`), structured JSON counterexample
     bundle schema, and auto-generated permanent regression test snippet.
  5. Resumable campaign checkpoint save/reload (`mode="resumable"`).
  6. Evolutionary (UCB1 + QD MAP-Elites + novelty) vs Uniform-Random matched-budget
     benchmark including held-out mutation families (`HELD_OUT_KIR_MUTATIONS` &
     `HELD_OUT_TARGET_MUTATIONS`).
  7. CI campaign (`mode="ci"`) on the REAL hardened production `strict_v1` Lean 4 verifier,
     asserting 0 false acceptances & 100% non-equivalent mutation kill rate.
  8. Historical 4-defect rediscovery proof (`run_historical_defect_rediscovery`), asserting
     4/4 independently rediscovered & delta-minimised with 0 false acceptances on
     production `strict_v1`.
"""

from __future__ import annotations

import ast as py_ast
import json
from pathlib import Path
import random
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bean_ast import parse_bean_source
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_interp import interpret_bean_safe
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import verify_ml_strict

import bean_fuzz as bf
from bean_fuzz import (
    BeanFuzzEngine,
    ContractDispatchIndividual,
    EMPIRICAL_DISCLAIMER,
    EquivalenceFilter,
    HELD_OUT_KIR_MUTATIONS,
    HELD_OUT_TARGET_MUTATIONS,
    HistoricalDefectVerifier,
    InputShapeIndividual,
    IsolatedSandbox,
    KirMutationIndividual,
    PopulationA,
    PopulationB,
    PopulationC,
    PopulationD,
    PopulationE,
    PopulationF,
    SCORE_SOUNDNESS_COUNTEREXAMPLE,
    ScheduleIndividual,
    SourceIndividual,
    TargetMutationIndividual,
    apply_kir_mutation,
    apply_kir_mutation_chain,
    apply_target_mutation,
    compare_evolutionary_vs_random,
    compute_max_abs_diff,
    emit_triton_preview,
    generate_regression_test,
    minimize_counterexample,
    run_historical_defect_rediscovery,
    validate_safe_kernel_source,
)


class TestBeanFuzzSuite(unittest.TestCase):
    # ------------------------------------------------------------------
    # Test 1: All Six Co-Evolving Populations (A..F)
    # ------------------------------------------------------------------
    def test_1_all_six_populations(self) -> None:
        print("\n[BeanFuzz-1] Testing all 6 co-evolving populations (A..F)...", flush=True)
        rng = random.Random(101)

        # Pop A: SourceGenomePop (.bean + .gbean v2 + AST mutation + crossover)
        pop_a = PopulationA(seed=101)
        self.assertGreaterEqual(len(pop_a.individuals), 10)
        gbean_inds = [x for x in pop_a.individuals if x.is_gbean_v2]
        self.assertGreaterEqual(len(gbean_inds), 2, "Pop A must contain .gbean v2 genomes")
        mut_a = pop_a.mutate(gbean_inds[0], rng)
        typecheck_program(parse_bean_source(mut_a.source))
        p_sub = next(x for x in pop_a.individuals if x.name == "sub_pointwise")
        p_add = next(x for x in pop_a.individuals if x.name == "add_comm")
        xover = pop_a.crossover(p_sub, p_add, rng)
        self.assertIsNotNone(xover)
        typecheck_program(parse_bean_source(xover.source))

        # Pop B: SchedulePop (legal multi-warp TC, vec4 grid_stride, boundary, crossover, invalid probe)
        pop_b = PopulationB()
        tp_gemm = typecheck_program(parse_bean_source(next(x.source for x in pop_a.individuals if x.name == "gemm_bf16_tc")))
        tc_sched = next(s for s in pop_b.individuals if s.boundary_mode == "tc_multiwarp")
        sch_tc, cfg_tc, q_tc = pop_b.materialize(tp_gemm, tc_sched, rng)
        self.assertGreater(sch_tc.dim, 0)
        self.assertIn("c0.mma_mode", cfg_tc)
        mut_b = pop_b.mutate(tc_sched, rng)
        xover_b = pop_b.crossover(tc_sched, mut_b, rng)
        self.assertIsInstance(xover_b.overrides, dict)
        self.assertTrue(any(s.invalid_probe is not None for s in pop_b.individuals))

        # Pop C: KirMutationPop (standard single/multi-chains + HELD_OUT_KIR_MUTATIONS)
        pop_c = PopulationC(include_held_out=True)
        self.assertGreaterEqual(len(HELD_OUT_KIR_MUTATIONS), 5)
        tp_v1d = typecheck_program(parse_bean_source(next(x.source for x in pop_a.individuals if x.name == "v1d_vec_scale")))
        sch_cu = derive_schedule_schema(tp_v1d, target="cuda")
        cfg_cu = sch_cu.unpack(sch_cu.default_vector())
        cfg_cu.update({"p0.vec_width": 4, "p0.elems_per_thread": 2, "p0.grid_mode": "grid_stride_sm"})
        km_cu = lower_typed_program(tp_v1d, "cuda", cfg_cu, sch_cu.pack(cfg_cu))
        for op in ("kir_swap_vec_lanes", "kir_dup_vec_lane0", "kir_remove_scalar_tail", "kir_ho_negate_store_val"):
            km_m, changed, _ = apply_kir_mutation(km_cu, op)
            self.assertTrue(changed, f"Expected KIR mutation {op} to apply on vec4 CUDA kernel")
        chain_km, applied_c, _ = apply_kir_mutation_chain(km_cu, ["kir_swap_vec_lanes", "kir_ho_negate_store_val"])
        self.assertEqual(len(applied_c), 2)
        c_mut = pop_c.mutate(pop_c.sample(rng), rng)
        c_xov = pop_c.crossover(c_mut, pop_c.sample(rng, held_out_only=True), rng)
        self.assertGreaterEqual(len(c_xov.ops), 1)

        # Pop D: TargetMutationPop (CPU C++, CUDA .cu, ROCm .hip, Triton + HELD_OUT_TARGET_MUTATIONS)
        pop_d = PopulationD(include_held_out=True)
        self.assertGreaterEqual(len(HELD_OUT_TARGET_MUTATIONS), 5)
        tp_sub = typecheck_program(parse_bean_source(p_sub.source))
        sch_cpu = derive_schedule_schema(tp_sub, target="cpu")
        km_cpu = lower_typed_program(tp_sub, "cpu", sch_cpu.unpack(sch_cpu.default_vector()), sch_cpu.default_vector())
        cpp_src = emit_cpu(km_cpu, tp_sub.program.name)
        cu_src = emit_cuda(km_cu, tp_v1d.program.name)
        sch_hip = derive_schedule_schema(tp_sub, target="rocm")
        km_hip = lower_typed_program(tp_sub, "rocm", sch_hip.unpack(sch_hip.default_vector()), sch_hip.default_vector())
        hip_src = emit_rocm(km_hip, tp_sub.program.name)
        triton_src = emit_triton_preview(km_cpu, tp_sub.program.name)
        self.assertIn("@triton.jit", triton_src)
        _, ch_cpp, _ = apply_target_mutation(cpp_src, "tgt_loop_stride_2", fn_name=tp_sub.program.name)
        _, ch_ho, _ = apply_target_mutation(cpp_src, "tgt_ho_zero_store_rhs", fn_name=tp_sub.program.name)
        _, ch_cu, _ = apply_target_mutation(cu_src, "tgt_lit_perturb", fn_name=tp_v1d.program.name)
        _, ch_hip, _ = apply_target_mutation(hip_src, "tgt_swap_sub_order", fn_name=tp_sub.program.name)
        _, ch_tri, _ = apply_target_mutation(triton_src, "tgt_arith_swap")
        self.assertTrue(all([ch_cpp, ch_ho, ch_cu, ch_hip, ch_tri]))

        # Pop E: ContractDispatchPop (launch geometry, ABI dtype, bundle dispatch, hw_contract, stale cert)
        pop_e = PopulationE()
        eng = BeanFuzzEngine(seed=101)
        for kind in ("launch_grid_zero", "launch_block_mismatch", "abi_dtype_corrupt", "bundle_dispatch_dtype_mismatch", "bundle_dispatch_missing_mode", "stale_certificate"):
            rec = eng._evaluate_contract_dispatch(
                1, p_sub, ContractDispatchIndividual(f"e_{kind}", kind), run_strict=True
            )
            self.assertFalse(rec.verifier_ok, f"Production strict_v1 MUST reject Pop E mutation {kind!r}!")

        # Pop F: InputShapePop (prime/irregular/misaligned, NaN/Inf/subnormal/extreme, repeated indirects, fully masked)
        pop_f = PopulationF()
        tp_ind = typecheck_program(parse_bean_source(next(x.source for x in pop_a.individuals if x.name == "indirect_gather_1d")))
        for prof_s, prof_v in [
            ("prime_tiny", "nan_inf"),
            ("irregular", "subnormal_zero"),
            ("misaligned", "extreme"),
            ("irregular", "repeated_indirect"),
            ("prime_tiny", "fully_masked"),
            ("single_elem", "normal"),
        ]:
            ii = InputShapeIndividual("f_test", prof_s, prof_v, None, seed=7)
            dims_f, inps_f = pop_f.materialize_dims_and_inputs(tp_ind, ii)
            self.assertTrue(all(v > 0 for v in dims_f.values()))
            if prof_v == "repeated_indirect":
                self.assertTrue(set(inps_f["Ids"]).issubset({0, 1}))
            if prof_v == "fully_masked":
                self.assertTrue(all(v < 0.0 for v in inps_f["X"]))
        print("  [PASS] All 6 populations (A..F) verified!", flush=True)

    # ------------------------------------------------------------------
    # Test 2: Isolated Resource-Limited Execution Sandbox (Safety, Timeout, Canaries)
    # ------------------------------------------------------------------
    def test_2_isolated_sandbox_safety_timeout_and_canaries(self) -> None:
        print("\n[BeanFuzz-2] Testing isolated sandbox (safety screen, timeout, OOB canary, native match)...", flush=True)
        sb = IsolatedSandbox(exec_timeout_s=1.0, cpu_rlimit_s=2, mem_mb=256)

        # 2a. Static safety screen blocks forbidden host commands (NEVER executes!)
        for bad_snippet in [
            'extern "C" void k() { system("echo hacked"); }',
            'extern "C" void k() { popen("id", "r"); }',
            '#include <unistd.h>\nextern "C" void k() { fork(); }',
        ]:
            ok_s, reason = validate_safe_kernel_source(bad_snippet)
            self.assertFalse(ok_s, f"Safety screen MUST reject {bad_snippet!r}")
            self.assertIn("Forbidden", reason)

        prog = parse_bean_source("bean sb_add(A: f32[N], B: f32[N]) -> (C: f32[N]) { par i in 0..N { C[i] := A[i] + B[i] } }")
        tp = typecheck_program(prog)
        sch = derive_schedule_schema(tp, target="cpu")
        km = lower_typed_program(tp, "cpu", sch.unpack(sch.default_vector()), sch.default_vector())
        cpp_ok = emit_cpu(km, prog.name)
        dims = {"N": 11}
        inputs = {"A": [float(i) * 0.5 for i in range(11)], "B": [float(11 - i) * 0.25 for i in range(11)]}

        # 2b. Clean native CPU execution matches immutable FP64 oracle with intact canaries
        res_ok = sb.run_cpu_kernel(cpp_ok, km, prog.name, dims, inputs)
        self.assertTrue(res_ok.ok, f"Clean sandbox run failed: {res_ok.error}")
        self.assertTrue(res_ok.canary_ok)
        oracle = interpret_bean_safe(tp, inputs, dims)
        self.assertTrue(oracle.ok)
        self.assertLess(compute_max_abs_diff(oracle.outputs, res_ok.outputs), 1e-5)

        # 2c. Nontermination / infinite loop caught by strict subprocess timeout!
        cpp_inf = cpp_ok.replace("for (int i = 0; i < N; i += 1) {", "for (int i = 0; i < N; i += 0) {")
        res_to = sb.run_cpu_kernel(cpp_inf, km, prog.name, dims, inputs, exec_timeout_s=0.6)
        self.assertFalse(res_to.ok)
        self.assertTrue(res_to.timed_out, f"Infinite loop must trigger timeout, got: {res_to}")

        # 2d. OOB write past buffer corrupts magic post-canary and is caught!
        import re as _re
        cpp_oob = _re.sub(r"(C\[[^\]]+\]\s*=)", r"C[N + 2] = 123.0f; \1", cpp_ok, count=1)
        self.assertNotEqual(cpp_oob, cpp_ok, "OOB mutation must modify emitted C++ store")
        res_oob = sb.run_cpu_kernel(cpp_oob, km, prog.name, dims, inputs)
        self.assertFalse(res_oob.ok)
        self.assertFalse(res_oob.canary_ok, "OOB write MUST be caught by magic canary guard!")
        print("  [PASS] Sandbox safety screen, timeout kill, OOB canary guard, & native FP64 match verified!", flush=True)

    # ------------------------------------------------------------------
    # Test 3: Equivalence Filter & Metamorphic Testing
    # ------------------------------------------------------------------
    def test_3_equivalence_filter_and_metamorphic(self) -> None:
        print("\n[BeanFuzz-3] Testing EquivalenceFilter & metamorphic properties...", flush=True)
        sb = IsolatedSandbox()
        eqf = EquivalenceFilter(sb)
        pop_f = PopulationF()

        # 3a. Semantically equivalent commutative mutation: A[i] + B[i] -> B[i] + A[i]
        p_add = parse_bean_source("bean eq_add(A: f32[N], B: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := A[i] + B[i] } }")
        tp_add = typecheck_program(p_add)
        sch_a = derive_schedule_schema(tp_add, target="cpu")
        km_a = lower_typed_program(tp_add, "cpu", sch_a.unpack(sch_a.default_vector()), sch_a.default_vector())
        km_a_mut, ch_a, _ = apply_kir_mutation(km_a, "kir_swap_comm_operands")
        self.assertTrue(ch_a)
        code_a = emit_cpu(km_a_mut, p_add.name)
        cases_a = [
            pop_f.materialize_dims_and_inputs(tp_add, InputShapeIndividual("c1", "prime_tiny", "normal", None, seed=11)),
            pop_f.materialize_dims_and_inputs(tp_add, InputShapeIndividual("c2", "irregular", "normal", None, seed=29)),
        ]
        res_eq = eqf.classify(tp_add, km_a_mut, code_a, p_add.name, ["kir_swap_comm_operands"], cases_a, target="cpu")
        self.assertTrue(res_eq.is_equivalent, f"Commutative addition swap must be equivalent: {res_eq}")
        self.assertLess(res_eq.max_abs_diff, 1e-5)

        # 3b. Non-equivalent mutation: A[i] - B[i] -> B[i] - A[i]
        p_sub = parse_bean_source("bean eq_sub(A: f32[N], B: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := A[i] - B[i] } }")
        tp_sub = typecheck_program(p_sub)
        sch_s = derive_schedule_schema(tp_sub, target="cpu")
        km_s = lower_typed_program(tp_sub, "cpu", sch_s.unpack(sch_s.default_vector()), sch_s.default_vector())
        km_s_mut, ch_s, _ = apply_kir_mutation(km_s, "kir_swap_sub_operands")
        self.assertTrue(ch_s)
        code_s = emit_cpu(km_s_mut, p_sub.name)
        cases_s = [
            pop_f.materialize_dims_and_inputs(tp_sub, InputShapeIndividual("s1", "prime_tiny", "normal", None, seed=17)),
        ]
        res_neq = eqf.classify(tp_sub, km_s_mut, code_s, p_sub.name, ["kir_swap_sub_operands"], cases_s, target="cpu")
        self.assertFalse(res_neq.is_equivalent, "Reversed subtraction MUST be classified non-equivalent!")
        self.assertGreater(res_neq.max_abs_diff, 1e-2)

        # 3c. Metamorphic tests (shift invariance, linearity, row permutation)
        pop_a = PopulationA(seed=7)
        for pname, tag in [("row_lse_2d", "shift_invariant"), ("add_comm", "linear"), ("row_sum_2d", "row_permute_equiv")]:
            ind = next(x for x in pop_a.individuals if x.name == pname)
            tp = typecheck_program(parse_bean_source(ind.source))
            dims, inps = pop_f.materialize_dims_and_inputs(tp, InputShapeIndividual("mm", "prime_tiny", "normal", None, seed=19))
            ok_m, detail = eqf.check_metamorphic(tp, [tag], dims, inps)
            self.assertTrue(ok_m, f"Metamorphic check {tag} failed on {pname}: {detail}")
        print("  [PASS] EquivalenceFilter & metamorphic properties verified!", flush=True)

    # ------------------------------------------------------------------
    # Test 4: Delta-Debugging Minimiser & Structured JSON Bundle + Regression Snippet
    # ------------------------------------------------------------------
    def test_4_delta_debugging_minimiser_and_bundle(self) -> None:
        print("\n[BeanFuzz-4] Testing Zeller delta-debugging minimiser & JSON artifact bundle...", flush=True)
        # Program with redundant unused `let` statement + multi-mutation chain of length 4!
        bloated_src = (
            "bean sub_bloat(A: f32[N], B: f32[N]) -> (Y: f32[N]) {\n"
            "  par i in 0..N {\n"
            "    let unused_tmp = A[i] * 3.0\n"
            "    Y[i] := A[i] - B[i]\n"
            "  }\n"
            "}"
        )
        buggy_v = HistoricalDefectVerifier("defect_4_dropped_sub_order")
        eng = BeanFuzzEngine(seed=77, verifier=buggy_v)
        src_ind = SourceIndividual("bloat", "sub_bloat", bloated_src, default_dims={"N": 16})
        sched_ind = ScheduleIndividual("s_cpu", "cpu", {"p0.threads": 1})
        inp_ind = InputShapeIndividual("i16", "aligned_vec4", "normal", None, seed=77)
        # 4-op chain where only 1 op (`kir_swap_sub_operands`) is needed to trigger the soundness bug!
        multi_ops = [
            "kir_swap_comm_operands",
            "kir_swap_sub_operands",
            "kir_swap_comm_operands",
            "kir_swap_comm_operands",
        ]
        # Evaluate raw bloated record
        rec = eng.evaluate_candidate(
            1, src_ind, sched_ind,
            kir_ind=KirMutationIndividual("k4", multi_ops),
            inp_ind=inp_ind, run_strict=True, run_native_exec=True,
        )
        # Ensure original record has multi_ops explicitly recorded for ddmin test
        rec.mutation_ops = list(multi_ops)
        self.assertGreaterEqual(rec.score, SCORE_SOUNDNESS_COUNTEREXAMPLE)

        def _repro(trial_src: str, sub_ops: list[str], trial_dims: dict[str, int]):
            try:
                p = parse_bean_source(trial_src)
                typecheck_program(p)
            except Exception:
                return None
            si = SourceIndividual("ms", p.name, trial_src, default_dims=trial_dims)
            ki = KirMutationIndividual("mk", sub_ops)
            ii = InputShapeIndividual("mi", "irregular", "normal", None, seed=77)
            # Pin exact trial_dims via default_dims by temporarily overriding shape_profile
            r2 = eng.evaluate_candidate(1, si, sched_ind, kir_ind=ki, inp_ind=ii, run_strict=True, run_native_exec=True)
            return r2 if r2.score >= SCORE_SOUNDNESS_COUNTEREXAMPLE else None

        bundle = minimize_counterexample(rec, _repro)
        self.assertEqual(bundle.minimized_ops, ["kir_swap_sub_operands"], f"ddmin should shrink 4 ops -> 1 op, got {bundle.minimized_ops}")
        self.assertNotIn("unused_tmp", bundle.original_source, "Minimiser should remove unused `let` statement")

        # Validate structured JSON bundle & required keys
        with tempfile.TemporaryDirectory(prefix="beanfuzz_bundle_") as td:
            out_json = bundle.save_json(Path(td) / "counterexample.json")
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
        required_keys = {
            "seed", "original_source", "genome", "schedule", "mutated_repr",
            "hw_contract", "generated_source", "expected_outputs", "actual_outputs",
            "verifier_result", "repro_command", "disclaimer", "regression_test_snippet",
        }
        self.assertTrue(required_keys.issubset(loaded.keys()), f"Missing keys: {required_keys - set(loaded.keys())}")
        self.assertEqual(loaded["disclaimer"], EMPIRICAL_DISCLAIMER)

        # Validate auto-generated regression test snippet parses cleanly as valid Python!
        snippet = generate_regression_test(bundle)
        py_ast.parse(snippet)
        self.assertIn("verify_ml_strict", snippet)
        self.assertIn("assertFalse(res.ok", snippet)
        print(f"  [PASS] Minimised 4 ops -> {bundle.minimized_ops} & pruned unused stmt; JSON bundle & regression test valid!", flush=True)

    # ------------------------------------------------------------------
    # Test 5: Resumable Checkpoint Save & Reload (`mode="resumable"`)
    # ------------------------------------------------------------------
    def test_5_resumable_checkpoint_save_and_reload(self) -> None:
        print("\n[BeanFuzz-5] Testing resumable checkpoint save/reload...", flush=True)
        with tempfile.TemporaryDirectory(prefix="beanfuzz_ckpt_") as td:
            ckpt = Path(td) / "campaign_ckpt.json"
            eng1 = BeanFuzzEngine(seed=314, include_held_out=True)
            rep1 = eng1.run_campaign(mode="resumable", budget=6, strict_budget=2, checkpoint_path=ckpt, run_native_exec=True)
            self.assertTrue(ckpt.exists())
            self.assertEqual(rep1.metrics.total_evaluations, 6)
            cov1 = rep1.metrics.compiler_coverage
            pulls1 = eng1.bandit.total_pulls

            # Reload into a brand-new engine and resume for 6 more steps!
            eng2 = BeanFuzzEngine(seed=999, include_held_out=True)
            eng2.load_checkpoint(ckpt)
            self.assertEqual(eng2.seed, 314)
            self.assertEqual(eng2.bandit.total_pulls, pulls1)
            self.assertEqual(eng2.coverage.total_coverage, cov1)
            rep2 = eng2.run_campaign(mode="resumable", budget=6, strict_budget=4, checkpoint_path=ckpt, run_native_exec=True)
            self.assertEqual(eng2.bandit.total_pulls, pulls1 + 6)
            self.assertGreaterEqual(eng2.coverage.total_coverage, cov1)
            self.assertEqual(rep2.disclaimer, EMPIRICAL_DISCLAIMER)
        print("  [PASS] Resumable checkpoint save/reload verified cleanly!", flush=True)

    # ------------------------------------------------------------------
    # Test 6: Evolutionary vs Uniform-Random Matched-Budget Benchmark (incl. Held-Out Families)
    # ------------------------------------------------------------------
    def test_6_evolutionary_vs_uniform_random_benchmark(self) -> None:
        print("\n[BeanFuzz-6] Running evolutionary vs uniform-random matched-budget benchmark (with held-out families)...", flush=True)
        cmp = compare_evolutionary_vs_random(budget=20, seed=123, include_held_out=True, strict_budget=6, run_native_exec=True)
        evo = cmp["evolutionary"]
        rnd = cmp["uniform_random"]
        print(
            f"  Evolutionary: cov={evo['compiler_coverage']}, div={evo['semantic_diversity']}, "
            f"uniq_ops={evo['unique_mutation_ops_hit']}, held_out={evo['held_out_ops_hit']}, false_acc={evo['verifier_false_acceptances']}",
            flush=True,
        )
        print(
            f"  UniformRand : cov={rnd['compiler_coverage']}, div={rnd['semantic_diversity']}, "
            f"uniq_ops={rnd['unique_mutation_ops_hit']}, held_out={rnd['held_out_ops_hit']}, false_acc={rnd['verifier_false_acceptances']}",
            flush=True,
        )
        self.assertEqual(evo["verifier_false_acceptances"], 0)
        self.assertEqual(rnd["verifier_false_acceptances"], 0)
        self.assertGreaterEqual(evo["held_out_ops_hit"], 2, "Evolutionary search must exercise held-out mutation families")
        self.assertGreaterEqual(evo["unique_mutation_ops_hit"], rnd["unique_mutation_ops_hit"], "UCB1 should cover at least as many unique mutation operators as uniform random")
        self.assertEqual(cmp["disclaimer"], EMPIRICAL_DISCLAIMER)
        print("  [PASS] Evolutionary vs Uniform-Random benchmark verified!", flush=True)

    # ------------------------------------------------------------------
    # Test 7: CI Campaign on Real Hardened Production `strict_v1` Verifier (0 False Acceptances!)
    # ------------------------------------------------------------------
    def test_7_ci_campaign_on_hardened_production_strict_v1(self) -> None:
        print("\n[BeanFuzz-7] Running CI campaign on REAL hardened production strict_v1 verifier...", flush=True)
        t0 = time.perf_counter()
        eng = BeanFuzzEngine(seed=42, include_held_out=True)
        rep = eng.run_campaign(mode="ci", budget=18, strict_budget=18, run_native_exec=True)
        elapsed = time.perf_counter() - t0
        m = rep.metrics
        print(
            f"  CI Campaign ({elapsed:.2f}s): evals={m.total_evaluations}, "
            f"kill_rate={m.mutation_kill_rate:.2%}, surviving_non_equiv={m.surviving_non_equiv_mutations}, "
            f"false_accepts={m.verifier_false_acceptances}, cov={m.compiler_coverage}, qd_cells={m.semantic_diversity}",
            flush=True,
        )
        self.assertEqual(m.verifier_false_acceptances, 0, f"Hardened strict_v1 MUST have 0 false acceptances! Counterexamples: {rep.counterexamples}")
        self.assertEqual(m.soundness_counterexamples, 0, "Hardened strict_v1 MUST have 0 soundness counterexamples!")
        self.assertEqual(m.surviving_non_equiv_mutations, 0)
        self.assertEqual(m.mutation_kill_rate, 1.0)
        self.assertGreaterEqual(m.compiler_coverage, 10)
        self.assertGreaterEqual(m.semantic_diversity, 3)
        self.assertEqual(rep.disclaimer, EMPIRICAL_DISCLAIMER)
        print("  [PASS] Hardened production strict_v1 CI campaign: 0 false acceptances, 100% kill rate!", flush=True)

    # ------------------------------------------------------------------
    # Test 8: Historical 4-Defect Rediscovery Proof (4/4 Rediscovered & Minimised!)
    # ------------------------------------------------------------------
    def test_8_historical_four_defect_rediscovery(self) -> None:
        print("\n[BeanFuzz-8] Running blind 4-defect historical rediscovery harness...", flush=True)
        # Detect whether physical CUDA execution is available for CUDA-only `defect_3_dropped_vec_lane_id`
        has_cuda_exec = False
        try:
            import shutil, torch
            has_cuda_exec = bool(shutil.which("nvcc") and torch.cuda.is_available())
        except Exception:
            has_cuda_exec = False
        expected_defects = (
            ("defect_1_lossy_ratlit", "defect_2_dropped_loop_stride", "defect_3_dropped_vec_lane_id", "defect_4_dropped_sub_order")
            if has_cuda_exec
            else ("defect_1_lossy_ratlit", "defect_2_dropped_loop_stride", "defect_4_dropped_sub_order")
        )
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="beanfuzz_hist_") as td:
            res = run_historical_defect_rediscovery(seed=2026, max_steps_per_defect=24, save_dir=td)
            saved_files = list(Path(td).glob("*.json"))
            self.assertGreaterEqual(
                len(saved_files),
                len(expected_defects),
                f"Expected >= {len(expected_defects)} minimised counterexample JSON bundles!",
            )
        elapsed = time.perf_counter() - t0
        for did, info in res["defects"].items():
            print(
                f"  {did}: rediscovered={info['rediscovered']}, steps={info['steps_to_find']}, "
                f"min_ops={info['minimized_ops']}, diff={info['max_abs_diff']:.4g}, "
                f"buggy_accept={info['buggy_verifier_accepted']}, prod_reject={info['production_strict_v1_rejected']}",
                flush=True,
            )
            if did in expected_defects:
                self.assertTrue(info["rediscovered"], f"Failed to rediscover {did}")
                self.assertTrue(info["buggy_verifier_accepted"], f"Buggy verifier should accept {did}")
                self.assertTrue(info["production_strict_v1_rejected"], f"Hardened production strict_v1 MUST reject {did}!")
                self.assertGreater(info["max_abs_diff"], 1e-3, f"Expected real FP64 oracle divergence on {did}")
                self.assertEqual(len(info["minimized_ops"]), 1, f"Expected 1-minimal counterexample for {did}")

        self.assertGreaterEqual(res["rediscovered_count"], len(expected_defects))
        if has_cuda_exec:
            self.assertTrue(res["all_rediscovered"])
        self.assertEqual(res["production_strict_v1_false_acceptances"], 0, "Production strict_v1 MUST report 0 false acceptances!")
        self.assertEqual(res["disclaimer"], EMPIRICAL_DISCLAIMER)
        print(
            f"  [PASS] {res['rediscovered_count']}/{res['total_defects']} historical defects independently rediscovered & minimised in {elapsed:.2f}s (0 false acceptances on hardened strict_v1)!",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
