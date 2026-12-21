#!/usr/bin/env python3
"""Comprehensive test suite for Bean v0.3 §4: Certified Near-Optimality.

Covers:
  1. Lean 4 module `Bean.Verified.CertifiedOpt`:
     - Zero `sorry`, zero `native_decide`, builds cleanly via `lake build Bean.Verified.CertifiedOpt`
     - `#print axioms` confirms ONLY standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`)
  2. All three concrete workload families (`.reduction`, `.gemm`, `.attention`):
     - Python branch-and-bound + dominance solver reaches `100 * U <= 101 * L` (`L > 0`)
     - Independent Lean 4 kernel (`lake env lean`) verifies generated proof certificates via `by decide`
     - Strict metadata distinction between `model_relative_bound`, `heuristic_estimate`,
       and `physical_measurement`
     - Exhaustive brute-force cross-check confirming true near-optimality & Python/Lean cost parity
     - Capability-restricted hardware (Pascal GTX 1070 Ti without cp.async / TC MMA)
  3. Honest timeout / node-budget exhaustion reporting (`max_nodes=2` -> `status="timeout_gap_reported"`,
     `achieved_ratio > 1.01`, `certified=False`, refuses Lean export).
  4. All six adversarial negative tests (rejected by BOTH Python verifier and Lean 4 kernel):
     1. Corrupt `L` to `0`
     2. Corrupt `best` to an infeasible schedule
     3. Unsound `pruneByLB` on a box whose `regionLB < L`
     4. Unsound `pruneByDom` with a non-dominating witness
     5. Incomplete domain split (dropping part of the domain)
     6. Fake gap (`100 * U > 101 * L`)
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = ROOT / "lean"
sys.path.insert(0, str(ROOT / "src"))

from bean_cert_opt import (
    AxisRange,
    CertOptResult,
    LEGAL_ATTN_BC,
    LEGAL_ATTN_BR,
    LeafFeasible,
    LeafInfeasible,
    PruneByDom,
    PruneByLB,
    SchedBox,
    SchedPoint,
    Split,
    attention_workload,
    box_all_infeasible,
    box_dominated_by,
    certify_near_optimal,
    ctas_per_sm,
    ctas_per_sm_ub,
    default_attention_domain,
    default_gemm_domain,
    default_reduction_domain,
    dominates,
    eff_peak_ops,
    eval_cost,
    exec_waves,
    exec_waves_lb,
    export_lean_certificate,
    export_lean_certificate_from_parts,
    gemm_workload,
    hw_b200,
    hw_from_gpu_info,
    hw_from_spec,
    hw_gtx1070ti,
    hw_h100,
    hw_mi300x,
    hw_rtx3090,
    hw_rtx4080_super,
    hw_rtx5070,
    in_box,
    is_feasible,
    is_legal_attn_bc,
    is_legal_attn_br,
    reduction_workload,
    region_lb,
    verify_cert,
    verify_lean_certificate,
    verify_lean_source,
)


def _lean_env() -> dict:
    env = dict(os.environ)
    elan_bin = "/home/hilbert/.elan/bin"
    if elan_bin not in env.get("PATH", ""):
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


class TestLeanCertifiedOptModuleAndAxioms(unittest.TestCase):
    def test_zero_sorry_zero_native_decide_and_standard_axioms_only(self):
        lean_file = LEAN_DIR / "Bean" / "Verified" / "CertifiedOpt.lean"
        txt = lean_file.read_text(encoding="utf-8")
        # Strip block comments and line comments before checking code tokens
        code_only = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
        code_only = re.sub(r"--[^\n]*", "", code_only)
        self.assertNotRegex(code_only, r"\bsorry\b")
        self.assertNotRegex(code_only, r"\bnative_decide\b")
        self.assertNotRegex(code_only, r"\baxiom\b")

        pr_build = subprocess.run(
            ["lake", "build", "Bean.Verified.CertifiedOpt"],
            cwd=str(LEAN_DIR),
            env=_lean_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            pr_build.returncode,
            0,
            f"lake build Bean.Verified.CertifiedOpt failed:\n{pr_build.stdout}\n{pr_build.stderr}",
        )

        axiom_script = """
import Bean.Verified.CertifiedOpt
#print axioms Bean.Verified.CertifiedOpt.rangeHasAttnBC_sound
#print axioms Bean.Verified.CertifiedOpt.rangeHasAttnBR_sound
#print axioms Bean.Verified.CertifiedOpt.ctasPerSmUB_sound
#print axioms Bean.Verified.CertifiedOpt.execWavesLB_sound
#print axioms Bean.Verified.CertifiedOpt.regionLB_sound
#print axioms Bean.Verified.CertifiedOpt.boxAllInfeasible_sound
#print axioms Bean.Verified.CertifiedOpt.dominates_sound
#print axioms Bean.Verified.CertifiedOpt.boxDominatedBy_sound
#print axioms Bean.Verified.CertifiedOpt.boxPartitionComplete_sound
#print axioms Bean.Verified.CertifiedOpt.verifyTree_sound
#print axioms Bean.Verified.CertifiedOpt.verifyCert_sound
"""
        pr_ax = subprocess.run(
            ["lake", "env", "lean", "--stdin"],
            cwd=str(LEAN_DIR),
            env=_lean_env(),
            input=axiom_script,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            pr_ax.returncode,
            0,
            f"Axiom check failed:\n{pr_ax.stdout}\n{pr_ax.stderr}",
        )
        out = pr_ax.stdout
        self.assertNotIn("sorryAx", out)
        self.assertNotIn("Lean.ofReduceBool", out)
        self.assertNotIn("Lean.trustCompiler", out)

        allowed = {"propext", "Classical.choice", "Quot.sound"}
        checked_lines = 0
        for ln in out.splitlines():
            if "depends on axioms:" in ln:
                checked_lines += 1
                ax_part = ln.split("[", 1)[1].split("]", 1)[0]
                used = {a.strip() for a in ax_part.split(",") if a.strip()}
                self.assertTrue(used.issubset(allowed), f"Unexpected axioms: {ln}")
        self.assertEqual(checked_lines, 11, f"Expected 11 axiom lines, got {checked_lines}:\n{out}")


class TestCertifiedNearOptimalityThreeFamilies(unittest.TestCase):
    def _assert_certified_and_lean_verified(self, res: CertOptResult, name: str):
        self.assertEqual(res.status, "certified", f"{name}: expected certified, got {res.status}")
        self.assertTrue(res.certified)
        self.assertIsNotNone(res.best_schedule)
        self.assertIsNotNone(res.upper_bound_U)
        self.assertIsNotNone(res.cert_tree)
        self.assertGreater(res.lower_bound_L, 0)
        self.assertTrue(is_feasible(res.hw, res.workload, res.best_schedule))
        self.assertTrue(in_box(res.best_schedule, res.domain))
        self.assertLessEqual(res.eps_den * res.upper_bound_U, res.eps_num * res.lower_bound_L)
        self.assertLessEqual(res.achieved_ratio, res.eps_num / res.eps_den)

        # Strict metadata separation check
        self.assertTrue(res.model_relative_bound["certified_within_model"])
        self.assertEqual(
            res.model_relative_bound["claim_scope"],
            "exact_analytical_cost_model_over_declared_domain",
        )
        self.assertFalse(res.heuristic_estimate["is_certified"])
        self.assertFalse(res.physical_measurement["measured"])
        self.assertIsNone(res.physical_measurement["hardware_time_ns"])

        # Python mirror verifier
        self.assertTrue(
            verify_cert(
                res.hw,
                res.workload,
                res.domain,
                res.best_schedule,
                res.lower_bound_L,
                res.eps_num,
                res.eps_den,
                res.cert_tree,
            )
        )

        # Independent Lean 4 kernel verification via `lake env lean`
        lv = verify_lean_certificate(res, name, lean_dir=LEAN_DIR)
        self.assertTrue(
            lv.ok,
            f"Lean 4 rejected valid certificate for {name} (rc={lv.returncode}):\n"
            f"STDOUT:\n{lv.stdout}\nSTDERR:\n{lv.stderr}",
        )
        print(
            f"  [PASS] {name}: U={res.upper_bound_U}ns, L={res.lower_bound_L}ns, "
            f"ratio={res.achieved_ratio:.6f} (<=1.01), nodes={res.nodes_explored}, "
            f"tree={res.leaf_counts['total']}, solve={res.elapsed_s*1000:.1f}ms, "
            f"lean={lv.elapsed_s:.3f}s, best={res.best_schedule.to_named_dict(res.workload.kind)}"
        )

    def test_01_reduction_1d_and_2d_certified_in_lean(self):
        hw = hw_rtx3090()
        # 1D reduction
        wl_1d = reduction_workload(rows=1, cols=1048576, elem_bytes=4)
        res_1d = certify_near_optimal(hw, wl_1d, default_reduction_domain())
        self._assert_certified_and_lean_verified(res_1d, "reduction_1d_rtx3090")

        # 2D reduction
        wl_2d = reduction_workload(rows=64, cols=65536, elem_bytes=4)
        res_2d = certify_near_optimal(hw, wl_2d, default_reduction_domain())
        self._assert_certified_and_lean_verified(res_2d, "reduction_2d_rtx3090")

    def test_02_gemm_certified_in_lean(self):
        hw = hw_rtx3090()
        wl = gemm_workload(m=2048, n=2048, k=2048, elem_bytes=2, require_tc=True)
        res = certify_near_optimal(hw, wl, default_gemm_domain())
        self._assert_certified_and_lean_verified(res, "gemm_2048_rtx3090")

        # Also test non-TC GEMM on legacy GTX 1070 Ti (no cp.async => stages >= 3 infeasible!)
        hw_old = hw_gtx1070ti()
        wl_old = gemm_workload(m=1024, n=1024, k=1024, elem_bytes=4, require_tc=False)
        dom_old = SchedBox(
            AxisRange(32, 128), AxisRange(32, 128), AxisRange(16, 32),
            AxisRange(1, 4), AxisRange(2, 8), AxisRange(1, 2),
        )
        res_old = certify_near_optimal(hw_old, wl_old, dom_old)
        self._assert_certified_and_lean_verified(res_old, "gemm_1024_gtx1070ti")
        # Legacy sm_61 lacks cp.async so certified schedule MUST have stages <= 2
        self.assertLessEqual(res_old.best_schedule.p3, 2)

    def test_03_attention_pattern4_certified_in_lean(self):
        hw = hw_rtx3090()
        wl64 = attention_workload(
            batch_heads=16, seq_q=2048, seq_kv=2048, head_dim=64, elem_bytes=2, require_tc=True
        )
        res64 = certify_near_optimal(hw, wl64, default_attention_domain(head_dim=64))
        self._assert_certified_and_lean_verified(res64, "attention_p4_d64_rtx3090")

        # Also test H100 with head_dim=128
        hw_hop = hw_h100()
        self.assertEqual(hw_hop.mma_backend, "wgmmaTma")
        self.assertEqual(hw_hop.mma_backend_boost_pct, 165)
        wl128 = attention_workload(
            batch_heads=32, seq_q=4096, seq_kv=4096, head_dim=128, elem_bytes=2, require_tc=True
        )
        res128 = certify_near_optimal(hw_hop, wl128, default_attention_domain(head_dim=128))
        self._assert_certified_and_lean_verified(res128, "attention_p4_d128_h100")
        self.assertIn(res64.best_schedule.p1, LEGAL_ATTN_BC)
        self.assertIn(res64.best_schedule.p5, (1, 2))
        self.assertEqual(res128.best_schedule.p1, 64)
        self.assertIn(res128.best_schedule.p5, (1, 2))

    def test_05_attention_bc_legality_and_discrete_occupancy_waves(self):
        """Verify Bean Pattern-4 BC in {16,32,64} legality, discrete occupancy ctasPerSm/waves
        bounds, and Ada/5070/H100/B200/MI300X backend contracts."""
        hw_4080s = hw_rtx4080_super()
        hw_5070 = hw_rtx5070()
        hw_hop = hw_h100()
        wl64 = attention_workload(
            batch_heads=16, seq_q=2048, seq_kv=2048, head_dim=64, elem_bytes=2, require_tc=True
        )
        wl128 = attention_workload(
            batch_heads=32, seq_q=4096, seq_kv=4096, head_dim=128, elem_bytes=2, require_tc=True
        )

        # 1. Illegal BC tiles (48, 80, 96, 128) and illegal BR tiles (48, 80, 96) MUST be infeasible
        for bad_bc in (48, 80, 96, 128):
            self.assertFalse(is_legal_attn_bc(bad_bc))
            pt_bad = SchedPoint(64, bad_bc, 64, 4, 1, 1)
            self.assertFalse(is_feasible(hw_4080s, wl64, pt_bad))
        for bad_br in (48, 80, 96):
            self.assertFalse(is_legal_attn_br(bad_br))
            pt_bad = SchedPoint(bad_br, 64, 64, 4, 1, 1)
            self.assertFalse(is_feasible(hw_4080s, wl64, pt_bad))
        for good_bc in (16, 32, 64):
            self.assertTrue(is_legal_attn_bc(good_bc))
            self.assertTrue(is_feasible(hw_4080s, wl64, SchedPoint(64, good_bc, 64, 4, 1, 1)))

        # Box-level infeasibility rejects pure illegal BC ranges (e.g. [48,48], [65,128], [33,63])
        base_dom = default_attention_domain(head_dim=64)
        for bad_rng in (AxisRange(48, 48), AxisRange(65, 128), AxisRange(33, 63)):
            bad_box = base_dom.set_axis(1, bad_rng)
            self.assertTrue(box_all_infeasible(hw_4080s, wl64, bad_box))

        # 2. Discrete occupancy step on Ada 100 KiB SMEM/SM for D=128, BR=64, BC=64, BK=128, q_res=1:
        #    pipe_3slab (49.7 KiB) -> 2 CTAs/SM; dbl_4slab (66.0 KiB) -> 1 CTA/SM (waves double!)
        p_pipe3 = SchedPoint(64, 64, 128, 4, 1, 1)
        p_dbl4 = SchedPoint(64, 64, 128, 4, 1, 2)
        self.assertTrue(is_feasible(hw_4080s, wl128, p_pipe3))
        self.assertTrue(is_feasible(hw_4080s, wl128, p_dbl4))
        self.assertEqual(ctas_per_sm(hw_4080s, wl128, p_pipe3), 2)
        self.assertEqual(ctas_per_sm(hw_4080s, wl128, p_dbl4), 1)
        self.assertLess(exec_waves(hw_4080s, wl128, p_pipe3), exec_waves(hw_4080s, wl128, p_dbl4))

        # Exhaustive soundness check of ctasPerSmUB and execWavesLB over default_attention_domain
        dom64 = default_attention_domain(head_dim=64)
        ub_ctas = ctas_per_sm_ub(hw_4080s, wl64, dom64)
        lb_waves = exec_waves_lb(hw_4080s, wl64, dom64)
        for br in LEGAL_ATTN_BR:
            for bc in LEGAL_ATTN_BC:
                for bk in (16, 32, 64):
                    for w in range(2, 9):
                        for qr in (0, 1):
                            for kv in (0, 1, 2):
                                pt = SchedPoint(br, bc, bk, w, qr, kv)
                                if is_feasible(hw_4080s, wl64, pt):
                                    self.assertLessEqual(ctas_per_sm(hw_4080s, wl64, pt), ub_ctas)
                                    self.assertLessEqual(lb_waves, exec_waves(hw_4080s, wl64, pt))
                                    self.assertLessEqual(region_lb(hw_4080s, wl64, dom64), eval_cost(hw_4080s, wl64, pt))

        # 3. Ada RTX 4080 SUPER (80 SMs) & Consumer Blackwell RTX 5070 (48 SMs):
        #    MUST certify legal BC in {16,32,64} and pipe_3slab/dbl_4slab (NEVER sync_2slab!) in Lean 4
        res_4080s = certify_near_optimal(hw_4080s, wl64, dom64)
        self._assert_certified_and_lean_verified(res_4080s, "attention_p4_d64_rtx4080s")
        self.assertIn(res_4080s.best_schedule.p1, LEGAL_ATTN_BC)
        self.assertIn(res_4080s.best_schedule.p5, (1, 2))

        res_5070 = certify_near_optimal(hw_5070, wl64, dom64)
        self._assert_certified_and_lean_verified(res_5070, "attention_p4_d64_rtx5070")
        self.assertIn(res_5070.best_schedule.p1, LEGAL_ATTN_BC)
        self.assertIn(res_5070.best_schedule.p5, (1, 2))

        # 4. Architecture MMA backend rate scaling & HardwareSpec/GpuHardwareInfo integration
        from bean_hw import get_hardware_profile
        from bean_sched_ir import discover_hardware_spec

        hw_spec_89 = hw_from_spec(discover_hardware_spec("sm_89"))
        hw_spec_90a = hw_from_spec(discover_hardware_spec("sm_90a"))
        hw_spec_100 = hw_from_spec(discover_hardware_spec("sm_100"))
        hw_spec_120 = hw_from_spec(discover_hardware_spec("sm_120"))
        hw_spec_cdna = hw_from_gpu_info(get_hardware_profile("gfx942"))

        self.assertEqual(hw_spec_89.mma_backend, "mmaSync")
        self.assertEqual(hw_spec_89.mma_backend_boost_pct, 100)
        self.assertEqual(hw_spec_90a.mma_backend, "wgmmaTma")
        self.assertEqual(hw_spec_90a.mma_backend_boost_pct, 165)
        self.assertEqual(hw_spec_100.mma_backend, "tcgen05")
        self.assertEqual(hw_spec_100.mma_backend_boost_pct, 200)
        self.assertEqual(hw_spec_120.mma_backend, "mmaSync")
        self.assertEqual(hw_spec_120.mma_backend_boost_pct, 100)
        self.assertEqual(hw_spec_cdna.mma_backend, "mfma")
        self.assertEqual(hw_spec_cdna.mma_backend_boost_pct, 115)

        # wgmmaTma & tcgen05 boost eff_peak_ops over raw peak_ops_per_us when require_tc=True
        self.assertGreater(eff_peak_ops(hw_hop, wl64), hw_hop.peak_ops_per_us)
        self.assertGreater(eff_peak_ops(hw_b200(), wl64), hw_b200().peak_ops_per_us)
        self.assertGreater(eff_peak_ops(hw_mi300x(), wl64), hw_mi300x().peak_ops_per_us)

        # Legacy Pascal without cp.async rejects kv_buf_mode >= 1 and forces sync_2slab (0)
        hw_old = hw_gtx1070ti()
        wl_old_attn = attention_workload(
            batch_heads=8, seq_q=512, seq_kv=512, head_dim=64, elem_bytes=2, require_tc=False
        )
        self.assertFalse(is_feasible(hw_old, wl_old_attn, SchedPoint(64, 32, 64, 4, 1, 1)))
        self.assertFalse(is_feasible(hw_old, wl_old_attn, SchedPoint(64, 32, 64, 4, 1, 2)))
        self.assertTrue(is_feasible(hw_old, wl_old_attn, SchedPoint(64, 32, 64, 4, 1, 0)))

    def test_04_exhaustive_bruteforce_soundness_and_dominance_check(self):
        """Cross-check certified optimum against exhaustive enumeration of every feasible point
        and verify point-level `dominates` soundness."""
        hw = hw_rtx3090()
        wl = reduction_workload(rows=16, cols=16384, elem_bytes=4)
        dom = default_reduction_domain()
        res = certify_near_optimal(hw, wl, dom)
        self.assertTrue(res.certified)

        # Exhaustively enumerate all feasible points in dom
        feasible_costs = []
        for vec in (1, 2, 4):
            for bs in (64, 128, 256, 512, 1024):
                for unroll in range(1, 9):
                    for ipt in range(1, 17):
                        pt = SchedPoint(vec, bs, unroll, ipt, 1, 0)
                        if is_feasible(hw, wl, pt):
                            c = eval_cost(hw, wl, pt)
                            feasible_costs.append((c, pt))
                            # Certified near-optimality invariant must hold for EVERY feasible point
                            self.assertLessEqual(100 * res.upper_bound_U, 101 * c)
                            # Sound global LB must be <= every feasible point's cost
                            self.assertLessEqual(res.lower_bound_L, c)

        true_opt_cost = min(c for c, _ in feasible_costs)
        self.assertLessEqual(res.lower_bound_L, true_opt_cost)
        self.assertLessEqual(100 * res.upper_bound_U, 101 * true_opt_cost)

        # Point-level dominance sanity: vec=4 strictly dominates vec=1 at identical (bs, unroll, ipt)
        s_dom = SchedPoint(4, 256, 4, 8, 1, 0)
        s_sub = SchedPoint(1, 256, 4, 8, 1, 0)
        self.assertTrue(dominates(hw, wl, s_dom, s_sub))
        self.assertLessEqual(eval_cost(hw, wl, s_dom), eval_cost(hw, wl, s_sub))
        self.assertFalse(dominates(hw, wl, s_sub, s_dom))


class TestHonestTimeoutReporting(unittest.TestCase):
    def test_timeout_node_budget_exhaustion_reports_honest_gap_without_certification(self):
        hw = hw_rtx3090()
        wl = gemm_workload(m=2048, n=2048, k=2048, elem_bytes=2, require_tc=True)
        dom = default_gemm_domain()

        # Tiny max_nodes=2 MUST stop honestly without claiming certification
        res = certify_near_optimal(hw, wl, dom, eps_num=101, eps_den=100, timeout_s=10.0, max_nodes=2)
        self.assertEqual(res.status, "timeout_gap_reported")
        self.assertFalse(res.certified)
        self.assertIsNone(res.cert_tree)
        self.assertIsNotNone(res.upper_bound_U)
        self.assertGreater(res.lower_bound_L, 0)
        self.assertIsNotNone(res.achieved_ratio)
        self.assertGreater(res.achieved_ratio, 1.01)
        self.assertFalse(res.model_relative_bound["certified_within_model"])
        self.assertEqual(res.model_relative_bound["status"], "timeout_gap_reported")
        self.assertFalse(res.physical_measurement["measured"])

        # Attempting to export a Lean certificate for an uncertified timeout result must raise
        with self.assertRaises(ValueError):
            export_lean_certificate(res, "must_fail_timeout")
        print(
            f"  [PASS] honest_timeout: status={res.status}, U={res.upper_bound_U}, "
            f"L={res.lower_bound_L}, achieved_ratio={res.achieved_ratio:.4f} (> 1.01), "
            f"nodes={res.nodes_explored}"
        )


class TestAdversarialNegativeCertificates(unittest.TestCase):
    """All 6 required adversarial negative tests: every corrupted certificate MUST be
    rejected by both the Python mirror and the independent Lean 4 kernel (`lake env lean`)."""

    @classmethod
    def setUpClass(cls):
        cls.hw = hw_rtx3090()
        cls.wl = reduction_workload(rows=64, cols=65536, elem_bytes=4)
        cls.dom = default_reduction_domain()
        cls.base_res = certify_near_optimal(cls.hw, cls.wl, cls.dom)
        assert cls.base_res.certified and cls.base_res.cert_tree is not None

    def _assert_rejected_by_python_and_lean(
        self,
        name: str,
        best: SchedPoint,
        L: int,
        eps_num: int,
        eps_den: int,
        tree,
    ):
        # 1. Python mirror must reject
        self.assertFalse(
            verify_cert(self.hw, self.wl, self.dom, best, L, eps_num, eps_den, tree),
            f"Adversarial case {name} unexpectedly passed Python verifier!",
        )
        # 2. Independent Lean 4 kernel must reject (`by decide` fails!)
        src = export_lean_certificate_from_parts(
            self.hw, self.wl, self.dom, best, L, eps_num, eps_den, tree, name
        )
        lv = verify_lean_source(src, lean_dir=LEAN_DIR)
        self.assertFalse(
            lv.ok,
            f"Adversarial case {name} unexpectedly passed Lean 4 verifier!\n{lv.stdout}\n{lv.stderr}",
        )
        self.assertNotEqual(lv.returncode, 0)
        print(f"  [PASS-REJECTED] {name}: Lean rejected (rc={lv.returncode}, {lv.elapsed_s:.3f}s)")

    def test_neg1_corrupt_L_to_zero(self):
        """Adversarial #1: Corrupt L to 0 -> Lean rejects."""
        self._assert_rejected_by_python_and_lean(
            "neg1_zero_L",
            best=self.base_res.best_schedule,
            L=0,
            eps_num=101,
            eps_den=100,
            tree=self.base_res.cert_tree,
        )

    def test_neg2_corrupt_best_to_infeasible_schedule(self):
        """Adversarial #2: Corrupt best to an infeasible schedule (vec=3 not pow2) -> Lean rejects."""
        infeasible_best = SchedPoint(3, 256, 4, 8, 1, 0)
        self.assertTrue(in_box(infeasible_best, self.dom))
        self.assertFalse(is_feasible(self.hw, self.wl, infeasible_best))
        self._assert_rejected_by_python_and_lean(
            "neg2_infeasible_best",
            best=infeasible_best,
            L=self.base_res.lower_bound_L,
            eps_num=101,
            eps_den=100,
            tree=self.base_res.cert_tree,
        )

    def test_neg3_unsound_pruneByLB_below_L(self):
        """Adversarial #3: Claim pruneByLB on entire domain whose regionLB < L -> Lean rejects."""
        root_lb = region_lb(self.hw, self.wl, self.dom)
        self.assertLess(root_lb, self.base_res.lower_bound_L)
        fake_tree = PruneByLB(self.dom)
        self._assert_rejected_by_python_and_lean(
            "neg3_unsound_prune_lb",
            best=self.base_res.best_schedule,
            L=self.base_res.lower_bound_L,
            eps_num=101,
            eps_den=100,
            tree=fake_tree,
        )

    def test_neg4_unsound_pruneByDom_non_dominating_witness(self):
        """Adversarial #4: Claim pruneByDom with a non-dominating witness -> Lean rejects."""
        bad_witness = SchedPoint(1, 64, 1, 1, 1, 0)
        self.assertTrue(is_feasible(self.hw, self.wl, bad_witness))
        self.assertFalse(box_dominated_by(self.hw, self.wl, bad_witness, self.dom))
        fake_tree = PruneByDom(self.dom, bad_witness)
        self._assert_rejected_by_python_and_lean(
            "neg4_unsound_prune_dom",
            best=self.base_res.best_schedule,
            L=self.base_res.lower_bound_L,
            eps_num=101,
            eps_den=100,
            tree=fake_tree,
        )

    def test_neg5_incomplete_domain_split_dropping_region(self):
        """Adversarial #5: Incomplete domain split dropping part of the domain -> Lean rejects."""
        # Take the root split of the valid certificate and shrink right_box so pivot+1 is dropped!
        root = self.base_res.cert_tree
        self.assertIsInstance(root, Split)
        r_axis = root.right_box.get_axis(root.axis)
        # Drop the slice `r_axis.lo` by shifting right_box.lo upward by 1
        dropped_right = root.right_box.set_axis(root.axis, AxisRange(r_axis.lo + 1, r_axis.hi))
        corrupted_tree = Split(
            axis=root.axis,
            pivot=root.pivot,
            left_box=root.left_box,
            right_box=dropped_right,
            left=root.left,
            right=PruneByLB(dropped_right),
        )
        self._assert_rejected_by_python_and_lean(
            "neg5_incomplete_split",
            best=self.base_res.best_schedule,
            L=self.base_res.lower_bound_L,
            eps_num=101,
            eps_den=100,
            tree=corrupted_tree,
        )

    def test_neg6_fake_gap_exceeding_1_01x(self):
        """Adversarial #6: Fake gap where 100 * U > 101 * L -> Lean rejects."""
        # Lower L artificially so 100 * U > 101 * L (even though all pruneByLB leaves remain valid!)
        fake_L = (100 * self.base_res.upper_bound_U) // 101 - 10
        self.assertGreater(100 * self.base_res.upper_bound_U, 101 * fake_L)
        self.assertGreater(fake_L, 0)
        self._assert_rejected_by_python_and_lean(
            "neg6_fake_gap",
            best=self.base_res.best_schedule,
            L=fake_L,
            eps_num=101,
            eps_den=100,
            tree=self.base_res.cert_tree,
        )

    def test_neg7_illegal_attention_bc48_rejected_by_python_and_lean(self):
        """Adversarial #7: Attention schedule with illegal BC=48 (not in {16,32,64}) -> Lean rejects."""
        hw = hw_rtx4080_super()
        wl = attention_workload(
            batch_heads=16, seq_q=2048, seq_kv=2048, head_dim=64, elem_bytes=2, require_tc=True
        )
        dom = default_attention_domain(head_dim=64)
        res = certify_near_optimal(hw, wl, dom)
        self.assertTrue(res.certified and res.cert_tree is not None)
        bad_best = SchedPoint(64, 48, 64, 4, 1, 1)
        self.assertTrue(in_box(bad_best, dom))
        self.assertFalse(is_feasible(hw, wl, bad_best))
        self.assertFalse(verify_cert(hw, wl, dom, bad_best, res.lower_bound_L, 101, 100, res.cert_tree))
        src = export_lean_certificate_from_parts(
            hw, wl, dom, bad_best, res.lower_bound_L, 101, 100, res.cert_tree, "neg7_illegal_bc48"
        )
        lv = verify_lean_source(src, lean_dir=LEAN_DIR)
        self.assertFalse(lv.ok, f"Lean unexpectedly accepted illegal BC=48!\n{lv.stdout}\n{lv.stderr}")
        print(f"  [PASS-REJECTED] neg7_illegal_bc48: Lean rejected (rc={lv.returncode}, {lv.elapsed_s:.3f}s)")

    def test_neg8_illegal_attention_warps5_rejected_by_python_and_lean(self):
        """Adversarial #8: Attention schedule with BR=128 and W=5 (violates BR == warps * 16) -> Lean rejects."""
        from bean_cert_opt import certify_workload_near_optimal, hw_h100

        hw = hw_h100()
        wl = attention_workload(
            batch_heads=16, seq_q=2048, seq_kv=2048, head_dim=64, elem_bytes=2, require_tc=True
        )
        dom = default_attention_domain(head_dim=64)
        res = certify_near_optimal(hw, wl, dom)
        self.assertTrue(res.certified and res.cert_tree is not None)
        best = res.best_schedule
        # Certified schedule MUST match BR == warps * 16 (warps in {1, 2, 4, 8}, never 5)
        self.assertEqual(best.p0, best.p3 * 16, f"Expected BR == warps * 16, got {best}")
        self.assertIn(best.p3, (1, 2, 4, 8))

        # Corrupt best to BR=128, warps=5 -> both Python mirror and Lean 4 kernel MUST reject
        bad_best = SchedPoint(128, 64, 64, 5, 1, 1)
        self.assertTrue(in_box(bad_best, dom))
        self.assertFalse(is_feasible(hw, wl, bad_best))
        self.assertFalse(verify_cert(hw, wl, dom, bad_best, res.lower_bound_L, 101, 100, res.cert_tree))
        src = export_lean_certificate_from_parts(
            hw, wl, dom, bad_best, res.lower_bound_L, 101, 100, res.cert_tree, "neg8_illegal_warps5"
        )
        lv = verify_lean_source(src, lean_dir=LEAN_DIR)
        self.assertFalse(lv.ok, f"Lean unexpectedly accepted BR=128, W=5!\n{lv.stdout}\n{lv.stderr}")
        print(f"  [PASS-REJECTED] neg8_illegal_warps5: Lean rejected (rc={lv.returncode}, {lv.elapsed_s:.3f}s)")

        # Unknown hw_name must raise ValueError instead of silently falling back to rtx3090
        for bad_hw in ("rtx4080_super", "rtx_3090", "unknown_gpu", ""):
            with self.assertRaises(ValueError):
                certify_workload_near_optimal("attention", hw_name=bad_hw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
