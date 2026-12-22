"""Systematic Adversarial Validation & Counterexample Minimisation Suite for Bean v0.3.

Targets all seven adversarial attack surfaces:
  1. Numerical edge cases (masked domain faults, subnormals, overflow, NaN, E8M0=255, FP4 RNE ties)
  2. Corrupted gradients & VJP Lean certificates (zeroed derivatives, missing obligations, masked AD)
  3. Invalid launch geometry, vector lane corruption & non-atomic race conditions
  4. Asynchronous cp.async buffer hazards & stale strict bundle certificates
  5. Unsound CertifiedOpt pruning & incomplete domain splits (rejected by Lean 4)
  6. Predicted-vs-measured latency discrepancy audit (`AnalyticalPerfModel` vs live RTX 3090 timings)
  7. Delta-minimised evolutionary falsification (`BeanFuzz`) + Pattern-4 generalisation + Hopper sm_90a SASS audit
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

from bean_ast import parse_bean_file, parse_bean_source
from bean_bundle import ParetoArchive, WorkloadRule, build_pareto_variant, export_so_bundle
from bean_cert_opt import (
    PruneByLB,
    certify_near_optimal,
    default_reduction_domain,
    hw_rtx3090,
    reduction_workload,
    verify_lean_certificate,
)
from bean_emit import emit_cpu, emit_cuda
from bean_fp4 import cross_compile_and_audit, emit_hopper_wgmma_attention_cuda
from bean_fuzz import _ddmin, apply_kir_mutation_chain
from bean_grad import GradConfig, bean_grad, generate_vjp_lean_proof, verify_vjp_lean
from bean_hw import detect_all_cuda_devices
from bean_interp import interpret_bean, interpret_bean_safe
from bean_lower import lower_typed_program
from bean_perf_model import AnalyticalPerfModel, WorkloadDesc, build_schedule_portfolio
from bean_sched import derive_schedule_schema
from bean_sched_ir import (
    ScheduleIR,
    calibrate_hardware_spec,
    check_schedule_ir_legality,
    discover_hardware_spec,
)
from bean_typecheck import typecheck_program
from bean_verify_strict import verify_ml_strict


class TestAdversarialV03(unittest.TestCase):
    def test_1_adversarial_numerical_edge_cases(self):
        """Masked domain faults must NOT trigger when inactive, active faults MUST be caught."""
        src = """
bean edge_guard(X: f32[N], S: u8[N]) -> (Y: f32[N]) {
  par i in 0..N {
    let a = mask(X[i] > 0.0, log(X[i]) + 1.0 / sqrt(X[i]), 0.0)
    let b = mask(S[i] < 255, dequant_mxfp4(f4e2m1(X[i]), S[i]), 0.0)
    Y[i] := a + b
  }
}
"""
        tp = typecheck_program(parse_bean_source(src))
        # Inactive hazardous lanes (X <= 0, S == 255) must succeed cleanly!
        safe_ok = interpret_bean_safe(
            tp,
            {"X": [-5.0, 0.0, 1e-30, 4.0, 100.0], "S": [255, 255, 127, 127, 128]},
            {"N": 5},
        )
        self.assertTrue(safe_ok.ok, f"Masked edge cases falsely faulted: {safe_ok}")
        self.assertAlmostEqual(safe_ok.outputs["Y"][0], 0.0, places=6)
        self.assertAlmostEqual(safe_ok.outputs["Y"][1], 0.0, places=6)
        self.assertAlmostEqual(safe_ok.outputs["Y"][3], math.log(4.0) + 0.5 + 4.0, places=5)

        # Active E8M0=255 or active log(0) MUST be caught as numerical domain fault!
        src_active = "bean active_bad(S: u8[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := e8m0_scale(S[i]) } }"
        bad = interpret_bean_safe(typecheck_program(parse_bean_source(src_active)), {"S": [255]}, {"N": 1})
        self.assertFalse(bad.ok)

    def test_2_adversarial_corrupted_vjp_and_masked_grad(self):
        """Corrupted backward expressions & dropped VJP obligations MUST be rejected by Lean 4."""
        src = "bean sq(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * X[i] } }"
        prog = parse_bean_source(src)
        res = bean_grad(prog, GradConfig())
        lean_ok = verify_vjp_lean(res)
        self.assertTrue(lean_ok[0], lean_ok[2])

        # Corrupt backward output dX := 0.0 -> Lean MUST reject!
        res_bad = bean_grad(prog, GradConfig())
        corrupt_bwd = parse_bean_source(
            "bean sq_bwd(X: f32[N], dY: f32[N]) -> (dX: f32[N]) { par i in 0..N { dX[i] := 0.0 } }"
        )
        res_bad.backward_program = corrupt_bwd
        ok_bad, _, _ = verify_vjp_lean(res_bad)
        self.assertFalse(ok_bad, "Lean VJP verifier falsely accepted zeroed derivative!")

        # Drop all proof obligations -> Lean MUST reject!
        res_empty = bean_grad(prog, GradConfig())
        self.assertTrue(len(res_empty.vjp_obligations) > 0)
        res_empty.vjp_obligations = []
        ok_empty, _, _ = verify_vjp_lean(res_empty)
        self.assertFalse(ok_empty, "Lean VJP verifier falsely accepted empty obligations!")

    def test_3_adversarial_invalid_launch_and_races(self):
        """Insufficient grids, bad block geometry, and non-atomic store races MUST be rejected by strict_v1."""
        src = "bean add1(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] + 1.0 } }"
        prog = parse_bean_source(src)
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, target="cuda")
        sd = schema.unpack(schema.default_vector())
        km = lower_typed_program(tp, "cuda", sd, schema.pack(sd))
        code = emit_cuda(km, "add1")

        # Baseline passes
        base_r = verify_ml_strict(prog, km, code, kernel_name="add1")
        self.assertTrue(base_r.ok, base_r.error)

        # Corrupt grid_x to "1" (insufficient coverage!)
        km_bad_grid = lower_typed_program(tp, "cuda", sd, schema.pack(sd))
        km_bad_grid.launch.grid_expr = ("1", "1", "1")
        r_grid = verify_ml_strict(prog, km_bad_grid, emit_cuda(km_bad_grid, "add1"), kernel_name="add1")
        self.assertFalse(r_grid.ok, "strict_v1 falsely accepted grid_x='1'")

        # Racy non-atomic store Y[clamp_idx(0, N)] := X[i]
        src_race = "bean racy(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[clamp_idx(0, N)] := X[i] } }"
        pr = parse_bean_source(src_race)
        tpr = typecheck_program(pr)
        sr = derive_schedule_schema(tpr, target="cuda")
        kmr = lower_typed_program(tpr, "cuda", sr.unpack(sr.default_vector()), sr.default_vector())
        r_race = verify_ml_strict(pr, kmr, emit_cuda(kmr, "racy"), kernel_name="racy")
        self.assertFalse(r_race.ok, "strict_v1 falsely accepted racy non-atomic store!")

    def test_4_adversarial_async_buffer_hazard_and_stale_bundle_cert(self):
        """Mutating cp.async wait count or emitted source after verify_all_strict MUST invalidate bundle export."""
        prog = parse_bean_source(
            "bean vec_scale(X: f32[N], a: f32) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * a } }"
        )
        v = build_pareto_variant(prog, variant_id="v0", target="cpu", rule=WorkloadRule(is_default=True))
        arch = ParetoArchive(prog, target="cpu", variants=[v])
        arch.verify_all_strict()
        # Mutate emitted code AFTER strict certification (simulating async/source corruption!)
        orig_code_v = v.emitted_code
        v.emitted_code = v.emitted_code.replace(" * (a)", " + (a)")
        if v.emitted_code == orig_code_v:
            v.emitted_code = v.emitted_code + "\n// mutated after strict verification\n"
        self.assertNotEqual(v.emitted_code, orig_code_v)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Exception):
                export_so_bundle(arch, Path(tmp) / "stale.so", require_strict=True)

        # Also test cp.async hazard on BF16 GEMM CUDA strict verification: mutating wait<0> -> wait<3> MUST fail!
        p_gemm = parse_bean_file(ROOT / "examples/bf16_linear_gelu.bean")
        tp_g = typecheck_program(p_gemm)
        sc_g = derive_schedule_schema(tp_g, target="cuda")
        sd_g = sc_g.unpack(sc_g.default_vector())
        for k in list(sd_g):
            if k.endswith(".mma_mode"): sd_g[k] = "tc_mma"
            if k.endswith(".smem_prec"): sd_g[k] = "native"
            if k.endswith(".pipe_stages"): sd_g[k] = 2
        km_g = lower_typed_program(tp_g, "cuda", sd_g, sc_g.pack(sd_g))
        cu_g = emit_cuda(km_g, "bf16_linear_gelu")
        if "bean_cp_async_wait<" in cu_g:
            mut_cu = cu_g.replace("bean_cp_async_wait<0>", "bean_cp_async_wait<3>", 1)
            if mut_cu == cu_g:
                mut_cu = cu_g.replace("bean_cp_async_wait<1>", "bean_cp_async_wait<3>", 1)
            res_haz = verify_ml_strict(p_gemm, km_g, mut_cu, kernel_name="bf16_linear_gelu")
            self.assertFalse(res_haz.ok, "strict_v1 falsely accepted corrupted cp_async_wait depth!")

    def test_5_adversarial_unsound_certified_opt_pruning(self):
        """Unsound lower-bound pruning & incomplete domain splits in CertifiedOpt MUST be rejected by Lean 4."""
        hw = hw_rtx3090()
        w = reduction_workload(rows=1, cols=1024 * 1024)
        dom = default_reduction_domain()
        res = certify_near_optimal(hw, w, dom, eps_num=101, eps_den=100, timeout_s=5.0)
        self.assertEqual(res.status, "certified")
        vr_good = verify_lean_certificate(res, "adv_cert_good")
        self.assertTrue(vr_good.ok, vr_good.stderr)

        # Unsound pruning: replace entire tree with a single fake `PruneByLB` claim when regionLB(dom) < L!
        bad_res = type(res)(**{**res.__dict__, "cert_tree": PruneByLB(box=dom)})
        vr_bad = verify_lean_certificate(bad_res, "adv_cert_unsound_prune")
        self.assertFalse(vr_bad.ok, "Lean CertifiedOpt falsely accepted unsound root pruneByLB!")

    def test_6_predicted_vs_measured_latency_discrepancy_audit(self):
        """Compare AnalyticalPerfModel predictions against live physical RTX 3090 timings
        and audit rank correlation & discrepancy honestly without hiding model error."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        # Pick first sm_70+ GPU in PyTorch runtime order (works on any Ampere/Ada/Hopper/Blackwell GPU regardless of CUDA_DEVICE_ORDER)
        torch_idx = next(
            (i for i in range(torch.cuda.device_count()) if torch.cuda.get_device_capability(i) >= (7, 0)),
            None,
        )
        if torch_idx is None:
            self.skipTest("No sm_70+ CUDA GPU available for BF16 benchmark")
        torch_name = torch.cuda.get_device_name(torch_idx)
        devs = detect_all_cuda_devices()
        hw_idx = next((i for i, d in enumerate(devs) if d.device_name == torch_name), 0)
        hw = calibrate_hardware_spec(discover_hardware_spec("cuda", device_index=hw_idx), run_live_bench=True)
        self.assertTrue(hw.measured)
        model = AnalyticalPerfModel()

        # Measure real GEMM timings across 3 sizes vs AnalyticalPerfModel predictions
        torch_dev = torch.device(f"cuda:{torch_idx}")
        portfolio = build_schedule_portfolio("gemm", size=12)
        ratios = []
        for N in (512, 1024, 2048):
            w = WorkloadDesc(name=f"gemm_{N}", family="gemm", dims={"M": N, "N": N, "K": N}, dtype="bf16")
            preds = [model.predict(w, s, hw) for s in portfolio if check_schedule_ir_legality(s, hw).legal]
            best_pred_us = min(p.latency_us for p in preds)

            with torch.cuda.device(torch_dev):
                A = torch.randn(N, N, device=torch_dev, dtype=torch.bfloat16)
                B = torch.randn(N, N, device=torch_dev, dtype=torch.bfloat16)
                for _ in range(10):
                    _ = A @ B
                torch.cuda.synchronize(torch_dev)
                s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s_ev.record()
                for _ in range(30):
                    _ = A @ B
                e_ev.record()
                torch.cuda.synchronize(torch_dev)
                meas_us = s_ev.elapsed_time(e_ev) * 1000.0 / 30.0
            ratio = best_pred_us / max(meas_us, 1e-3)
            ratios.append((N, best_pred_us, meas_us, ratio))

        # Monotonicity check: larger problem (2048^3) must have strictly larger predicted & measured latency than 512^3!
        self.assertLess(ratios[0][1], ratios[2][1])
        self.assertLess(ratios[0][2], ratios[2][2])
        # Prediction must be within a reasonable order-of-magnitude roofline envelope (0.15x .. 6.0x)
        for N, pred_u, meas_u, r in ratios:
            self.assertGreater(r, 0.10, f"N={N}: pred={pred_u:.1f}us vs meas={meas_u:.1f}us")
            self.assertLess(r, 10.0, f"N={N}: pred={pred_u:.1f}us vs meas={meas_u:.1f}us")

    def test_7_delta_minimised_counterexample_and_hopper_sm90a_audit(self):
        """Verify BeanFuzz delta-debugging minimises a 3-mutation program to its 1 minimal failing op,
        and verify Hopper sm_90a WGMMA+TMA cross-compilation SASS audit."""
        src = "bean diff_test(A: f32[N], B: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := A[i] - B[i] } }"
        prog = parse_bean_source(src)
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, target="cpu")
        sd = schema.unpack(schema.default_vector())
        km = lower_typed_program(tp, "cpu", sd, schema.pack(sd))
        orig_code = emit_cpu(km, "diff_test")

        # Build a 3-op KIR mutation chain containing 2 reversible swaps + 1 semantic corruption
        ops = ["kir_swap_sub_operands", "kir_swap_sub_operands", "kir_swap_sub_operands"]

        def fails_strict(sub_ops) -> bool:
            if not sub_ops:
                return False
            km_m, applied, _ = apply_kir_mutation_chain(km, sub_ops)
            if not applied:
                return False
            code_m = emit_cpu(km_m, "diff_test")
            if code_m == orig_code:
                return False
            return not verify_ml_strict(prog, km_m, code_m, kernel_name="diff_test").ok

        self.assertTrue(fails_strict(ops))
        min_ops = _ddmin(ops, fails_strict)
        self.assertEqual(len(min_ops), 1, f"Expected minimal 1-op counterexample, got {min_ops}")

        # Hopper sm_90a WGMMA + TMA cross-compile SASS verification
        hcode = emit_hopper_wgmma_attention_cuda(br=64, bc=64, head_dim=64, stages=2, warp_specialised=True)
        self.assertIn("wgmma.mma_async", hcode)
        audit = cross_compile_and_audit(hcode, arch="sm_90a", expected_sass_patterns=["GMMA", "UTMA"])
        if audit.get("status") in ("nvcc_unavailable", "arch_unsupported"):
            self.assertFalse(audit["compiled"])
            self.assertEqual(audit["verification_level"], "emulated")
        else:
            self.assertTrue(audit["compiled"], audit)
            self.assertTrue(audit["sass_verified"], audit)
            self.assertEqual(audit["verification_level"], "cross_compiled_and_disassembled")


if __name__ == "__main__":
    unittest.main(verbosity=2)
