#!/usr/bin/env python3
"""Bean v0.5.0 Milestone P4 — CertifiedOpt v2 (Exact 1.00x + Top-k), MegaOpt.lean,
3-Way CI Manifest Parity, and v0.5.0 Release-Gate Verification Suite.

Verifies:
1. Exact 1.00x (`epsNum=1, epsDen=1`) ScheduleIR Lean 4 certificates across GEMM,
   dual-contract SwiGLU (P0-FixB), sub-warp LayerNorm, FlashAttention with IntervalSkip,
   and Pattern-2B FP8 GEMM (all checking in Lean via `by decide` inside a temp dir).
2. Certified Top-k Prune-and-Measure (`verifyTopKCert_sound`, k=5) + `autotune_certified_topk`
   strict separation of `model_optimality` vs `physical_measurement`, plus adversarial
   Lean rejection of corrupted Top-k certificates.
3. Exact 1.00x `MegaOpt.lean` (`verifyMegaCert_sound`) fusion-cut optimality on:
   (a) pure-Bean multi-node transformer subgraphs,
   (b) hybrid `MegaNode` + `MegaExternNode` (`cuBLASLt` QKV -> Bean RoPE+RMSNorm ->
       `cuBLASLt` OutProj -> Bean SwiGLU+FP8) layer graphs via `plan_mega_graph`,
   (c) SMEM-capacity-forced cut graphs where fusing heavy contracts exceeds `smemCapBytes`,
   (d) adversarial suboptimal partition rejected by Lean.
4. `MAX_CERT_NODES = 2048` graceful `timeout_gap_reported` fallback on `CertTree`,
   Top-k `CertTree`, and `MegaCertTree` with exact `[best_lb, best_ub]` ratio.
5. v0.5.0 packaging & release invariants: `__version__ == "0.5.0"`, `pyproject.toml`
   version/zero-dependency core/optional extras/`py-modules` 100% completeness,
   57-suite 3-way manifest parity (`Makefile` == `ci.yml` == `run_tests_parallel.py`),
   CPU JAX Pallas CI job presence, and zero tracked build/cubin/ptx artifacts.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import beanc
from bean_ast import parse_bean_source
from bean_autotune import autotune_certified_topk
from bean_cert_opt import (
    AxisRange,
    MAX_CERT_NODES,
    MegaCostParams,
    MegaOptGraph,
    MegaPartition,
    SchedBox,
    SchedPoint,
    attention_workload,
    certify_mega_opt,
    certify_mega_plan_optimality,
    certify_schedule_ir_exact_1x,
    certify_topk_schedules,
    certify_workload_near_optimal,
    eval_cost,
    eval_mega_cost,
    export_lean_mega_certificate,
    export_lean_topk_certificate,
    gemm_workload,
    is_feasible,
    reduction_workload,
    resolve_hw_contract,
    valid_mega_partition,
    verify_lean_source,
    verify_mega_cert,
)
from bean_mega_ir import (
    BufferBinding,
    MegaBuffer,
    MegaExternNode,
    MegaGraph,
    MegaNode,
)
from bean_mega_plan import plan_mega_graph
from bean_typecheck import typecheck_program


try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None


def _parse_pyproject_fallback(text: str) -> dict:
    """Pure-stdlib minimal TOML parser fallback for Python 3.9/3.10."""
    if tomllib is not None:
        return tomllib.loads(text)
    version_m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    deps_m = re.search(r"^dependencies\s*=\s*\[(.*?)\]", text, re.MULTILINE | re.DOTALL)
    py_mods_m = re.search(r"py-modules\s*=\s*\[(.*?)\]", text, re.DOTALL)
    opt_m = re.search(r"\[project\.optional-dependencies\](.*?)(?:\n\[|\Z)", text, re.DOTALL)
    opt_keys = re.findall(r"^([a-zA-Z0-9_-]+)\s*=", opt_m.group(1), re.MULTILINE) if opt_m else []
    py_mods = re.findall(r'"([^"]+)"', py_mods_m.group(1)) if py_mods_m else []
    deps = re.findall(r'"([^"]+)"', deps_m.group(1)) if deps_m else []
    return {
        "project": {
            "version": version_m.group(1) if version_m else "",
            "dependencies": deps,
            "optional-dependencies": {k: [] for k in opt_keys},
        },
        "tool": {"setuptools": {"py-modules": py_mods}},
    }


def _extract_test_suites(text: str) -> list[str]:
    found = re.findall(r"tests/test_[A-Za-z0-9_]+\.py", text)
    # Preserve order while deduplicating (ci.yml runs test_v05_p2_cute_pallas.py in two jobs)
    out: list[str] = []
    seen: set[str] = set()
    for item in found:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class TestV05P4CertifiedOptAndRelease(unittest.TestCase):
    """P4-12b, P4-13, and P4-14 comprehensive verification suite."""

    # ------------------------------------------------------------------
    # 1. Exact 1.00x ScheduleIR Lean-Verified Certificates (All 5 Workloads)
    # ------------------------------------------------------------------
    def test_1_exact_1x_schedule_ir_five_workloads_lean_verified(self) -> None:
        cases = [
            (
                "gemm_swizzle_group",
                gemm_workload(
                    8192, 8192, 8192, elem_bytes=2, require_tc=True, swizzle_log2=3, cta_group_m=4
                ),
                "sm_90",
            ),
            (
                "dual_contract_swiglu_p0fixb",
                gemm_workload(
                    1024, 2048, 1024, elem_bytes=2, require_tc=True, swizzle_log2=3, dual_contract_fuse=2
                ),
                "sm_89",
            ),
            (
                "subwarp_layernorm",
                reduction_workload(4096, 128, elem_bytes=2, subwarp_threads=8),
                "sm_86",
            ),
            (
                "flash_attn_interval_skip",
                attention_workload(
                    32, 1024, 1024, 64, elem_bytes=2, require_tc=True, interval_skip_num=1, interval_skip_den=2
                ),
                "sm_90",
            ),
            (
                "pattern2b_fp8_gemm",
                gemm_workload(
                    2048, 2048, 2048, elem_bytes=1, require_tc=True, swizzle_log2=3, fp8_elems_per_16b=16
                ),
                "sm_89",
            ),
        ]

        for label, wl, arch in cases:
            with self.subTest(case=label, arch=arch):
                rep = certify_schedule_ir_exact_1x(wl, hw_name=arch, verify_lean=True)
                self.assertEqual(rep["status"], "certified", f"{label}: {rep}")
                self.assertTrue(rep["certified"])
                self.assertEqual(rep["eps_num"], 1)
                self.assertEqual(rep["eps_den"], 1)
                self.assertEqual(rep["achieved_ratio"], 1.0)
                self.assertTrue(rep["lean_verified"], f"{label} Lean check failed")
                self.assertIsNotNone(rep["lean_elapsed_s"])
                self.assertLessEqual(rep["tree_nodes"], MAX_CERT_NODES)
                # Ensure Lean check stays well under CI latency budget
                self.assertLess(rep["lean_elapsed_s"], 5.0, f"{label} Lean took {rep['lean_elapsed_s']:.2f}s")
                print(
                    f"  [CertifiedOpt 1.00x] {label:28s} ({arch}): "
                    f"cost={rep['upper_bound_U']} ns, tree={rep['tree_nodes']} nodes, "
                    f"lean={rep['lean_elapsed_s']:.3f}s PASS"
                )

        # Verify P0-FixB dual_contract_fuse=2 SMEM difference is reflected in feasibility
        hw_86 = resolve_hw_contract("sm_86")
        wl_single = gemm_workload(1024, 2048, 1024, elem_bytes=2, require_tc=True, dual_contract_fuse=0)
        wl_dual = gemm_workload(1024, 2048, 1024, elem_bytes=2, require_tc=True, dual_contract_fuse=2)
        # BM=64, BN=64, BK=64, stages=4, warps=4, splitK=1:
        # single: 4*(64*64 + 64*64)*2 = 65536 <= 101376 (feasible on sm_86)
        # dual:   4*(64*64 + 2*64*64)*2 = 98304 <= 101376 (still feasible), stages=5 -> 122880 > 101376 (infeasible!)
        pt_s5 = SchedPoint(64, 64, 64, 5, 4, 1)
        self.assertTrue(is_feasible(hw_86, wl_single, pt_s5))
        self.assertFalse(is_feasible(hw_86, wl_dual, pt_s5))

    # ------------------------------------------------------------------
    # 2. Certified Top-k Prune-and-Measure (`verifyTopKCert_sound`)
    # ------------------------------------------------------------------
    def test_2_certified_topk_and_autotune_report_separation(self) -> None:
        wl_red = reduction_workload(16, 4096, elem_bytes=4)
        rep = certify_topk_schedules(wl_red, hw_name="sm_86", k=5, verify_lean=True)
        self.assertEqual(rep["status"], "certified")
        self.assertTrue(rep["certified"])
        self.assertTrue(rep["lean_verified"])
        self.assertEqual(len(rep["top_k"]), 5)
        self.assertLessEqual(rep["tree_nodes"], MAX_CERT_NODES)

        # Independent brute-force check over the entire domain confirming top-5 soundness
        hw = rep["hw"]
        dom = rep["domain"]
        topk_set = {pt.coords() for pt in rep["top_k"]}
        kth_cost = rep["kth_cost"]
        for pt in rep["top_k"]:
            self.assertTrue(is_feasible(hw, wl_red, pt))
            self.assertLessEqual(eval_cost(hw, wl_red, pt), kth_cost)
        for p0 in (1, 2, 4):
            for p1 in (64, 128, 256, 512, 1024):
                for p2 in range(1, 9):
                    for p3 in range(1, 17):
                        pt = SchedPoint(p0, p1, p2, p3, 1, 0)
                        if is_feasible(hw, wl_red, pt) and pt.coords() not in topk_set:
                            self.assertGreaterEqual(eval_cost(hw, wl_red, pt), kth_cost)

        # Adversarial negative test: corrupt kthCost below actual top-k cost -> Lean MUST reject
        bad_lean = export_lean_topk_certificate(
            hw, wl_red, dom, rep["top_k"], max(0, kth_cost - 1), rep["cert_tree"], "bad_topk_kth"
        )
        lv_bad = verify_lean_source(bad_lean)
        self.assertFalse(lv_bad.ok, "Corrupted Top-k certificate MUST be rejected by Lean!")

        # Test `autotune_certified_topk` strict separation of `model_optimality` vs `physical_measurement`
        src_rmsnorm = """
        bean rmsnorm_topk(X: f32[R, C]) -> (Y: f32[R, C]) {
          par r in 0..R {
            let s = tile_fold c in 0..C using Sum { X[r, c] * X[r, c] }
            let inv = rsqrt(s * 0.000244140625 + 0.00001)
            par c in 0..C {
              Y[r, c] := X[r, c] * inv
            }
          }
        }
        """
        tp = typecheck_program(parse_bean_source(src_rmsnorm))
        # Offline call (no dims -> analytical model only, physical_measurement.measured_on_gpu must be False)
        at_off = autotune_certified_topk(tp, hw_name="sm_86", k=5, verify_lean=True)
        mo = at_off["model_optimality"]
        pm = at_off["physical_measurement"]
        self.assertEqual(mo["status"], "certified_exact_1.00x")
        self.assertEqual(mo["eps_num"], 1)
        self.assertEqual(mo["eps_den"], 1)
        self.assertEqual(mo["topk_k"], 5)
        self.assertTrue(mo["lean_verified"])
        self.assertFalse(pm["measured_on_gpu"])
        self.assertIsNone(pm["winner_ms"])
        # Verify strictly separated top-level fields (no conflation)
        self.assertNotIn("winner_ms", mo)
        self.assertNotIn("lean_verified", pm)
        print(
            f"  [CertifiedTopK] reduction k=5: best={mo['best_cost_ns']} ns, "
            f"kth={mo['kth_cost_ns']} ns, lean={mo['lean_elapsed_s']:.3f}s PASS"
        )

    # ------------------------------------------------------------------
    # 3. Exact 1.00x `MegaOpt.lean` Fusion-Cut Optimality (3 Scenarios + Adversarial)
    # ------------------------------------------------------------------
    def _make_node_specs(self) -> dict[str, str]:
        return {
            "rms": "bean rms(X: f32[N], W: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * W[i] } }",
            "rope": "bean rope(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] + 1.0 } }",
            "swiglu": "bean swiglu(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * 0.5 } }",
            "fp8": "bean fp8_out(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * 0.25 } }",
        }

    def test_3a_mega_opt_pure_bean_transformer_subgraph(self) -> None:
        specs = self._make_node_specs()
        g = MegaGraph(
            name="pure_bean_xformer_block",
            buffers=[
                MegaBuffer("X", "f32", ("N",), kind="input"),
                MegaBuffer("W", "f32", ("N",), kind="weight"),
                MegaBuffer("H0", "f32", ("N",), kind="activation", owner="megakernel"),
                MegaBuffer("H1", "f32", ("N",), kind="activation", owner="megakernel"),
                MegaBuffer("H2", "f32", ("N",), kind="activation", owner="megakernel"),
                MegaBuffer("Y", "f32", ("N",), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="rms",
                    op_name="rms",
                    bean_source=specs["rms"],
                    input_bindings={"X": BufferBinding("X"), "W": BufferBinding("W")},
                    output_bindings={"Y": BufferBinding("H0")},
                    sched_overrides={"smem_bytes": 4096, "reg_est": 48},
                ),
                MegaNode(
                    node_id="rope",
                    op_name="rope",
                    bean_source=specs["rope"],
                    input_bindings={"X": BufferBinding("H0")},
                    output_bindings={"Y": BufferBinding("H1")},
                    sched_overrides={"smem_bytes": 4096, "reg_est": 48},
                ),
                MegaNode(
                    node_id="swiglu",
                    op_name="swiglu",
                    bean_source=specs["swiglu"],
                    input_bindings={"X": BufferBinding("H1")},
                    output_bindings={"Y": BufferBinding("H2")},
                    sched_overrides={"smem_bytes": 4096, "reg_est": 48},
                ),
                MegaNode(
                    node_id="fp8",
                    op_name="fp8_out",
                    bean_source=specs["fp8"],
                    input_bindings={"X": BufferBinding("H2")},
                    output_bindings={"Y": BufferBinding("Y")},
                    sched_overrides={"smem_bytes": 4096, "reg_est": 48},
                ),
            ],
        )
        plan = plan_mega_graph(g, dims={"N": 4096}, certify_optimal_cuts=True, arch="sm_90", verify_in_lean=True)
        cert = plan.cut_optimality_cert
        self.assertIsNotNone(cert)
        self.assertEqual(cert["status"], "certified")
        self.assertTrue(cert["certified"])
        self.assertTrue(cert["lean_verified"])
        self.assertEqual(cert["achieved_ratio"], 1.0)
        # All 4 light Bean nodes fit in SMEM cap -> 1 fused segment is exact 1.00x optimal
        self.assertEqual(cert["best_partition"]["num_segs"], 1)
        self.assertEqual(cert["best_partition"]["seg_of"], [0, 0, 0, 0])
        self.assertLess(cert["lean_elapsed_s"], 5.0)
        print(
            f"  [MegaOpt 1.00x] pure-Bean 4-node chain: segs={cert['best_partition']['num_segs']}, "
            f"tree={cert['tree_nodes']} nodes, lean={cert['lean_elapsed_s']:.3f}s PASS"
        )

    def test_3b_mega_opt_hybrid_extern_layer_graph(self) -> None:
        # cuBLASLt QKV -> Bean RoPE -> Bean RMSNorm -> cuBLASLt OutProj -> Bean SwiGLU -> Bean FP8
        specs = self._make_node_specs()
        g = MegaGraph(
            name="hybrid_llama_layer",
            buffers=[
                MegaBuffer("X", "f32", ("N",), kind="input"),
                MegaBuffer("W", "f32", ("N",), kind="weight"),
                MegaBuffer("QKV", "f32", ("N",), kind="activation", owner="megakernel"),
                MegaBuffer("QKV_rope", "f32", ("N",), kind="activation", owner="megakernel"),
                MegaBuffer("QKV_norm", "f32", ("N",), kind="activation", owner="megakernel"),
                MegaBuffer("OutP", "f32", ("N",), kind="activation", owner="megakernel"),
                MegaBuffer("Act", "f32", ("N",), kind="activation", owner="megakernel"),
                MegaBuffer("Y", "f32", ("N",), kind="output"),
            ],
            nodes=[
                MegaExternNode(
                    name="cublaslt_qkv",
                    extern_kind="cublaslt_gemm",
                    inputs=("X",),
                    outputs=("QKV",),
                    c_symbol_or_desc={"symbol": "cublasLtMatmul"},
                    workspace_bytes=16384,
                ),
                MegaNode(
                    node_id="bean_rope",
                    op_name="rope",
                    bean_source=specs["rope"],
                    input_bindings={"X": BufferBinding("QKV")},
                    output_bindings={"Y": BufferBinding("QKV_rope")},
                    sched_overrides={"smem_bytes": 4096, "reg_est": 48},
                ),
                MegaNode(
                    node_id="bean_rms",
                    op_name="rms",
                    bean_source=specs["rms"],
                    input_bindings={"X": BufferBinding("QKV_rope"), "W": BufferBinding("W")},
                    output_bindings={"Y": BufferBinding("QKV_norm")},
                    sched_overrides={"smem_bytes": 4096, "reg_est": 48},
                ),
                MegaExternNode(
                    name="cublaslt_outproj",
                    extern_kind="cublaslt_gemm",
                    inputs=("QKV_norm",),
                    outputs=("OutP",),
                    c_symbol_or_desc={"symbol": "cublasLtMatmul"},
                    workspace_bytes=16384,
                ),
                MegaNode(
                    node_id="bean_swiglu",
                    op_name="swiglu",
                    bean_source=specs["swiglu"],
                    input_bindings={"X": BufferBinding("OutP")},
                    output_bindings={"Y": BufferBinding("Act")},
                    sched_overrides={"smem_bytes": 4096, "reg_est": 48},
                ),
                MegaNode(
                    node_id="bean_fp8",
                    op_name="fp8_out",
                    bean_source=specs["fp8"],
                    input_bindings={"X": BufferBinding("Act")},
                    output_bindings={"Y": BufferBinding("Y")},
                    sched_overrides={"smem_bytes": 4096, "reg_est": 48},
                ),
            ],
        )
        plan = plan_mega_graph(g, dims={"N": 4096}, certify_optimal_cuts=True, arch="sm_90", verify_in_lean=True)
        cert = plan.cut_optimality_cert
        self.assertIsNotNone(cert)
        self.assertEqual(cert["status"], "certified")
        self.assertTrue(cert["certified"])
        self.assertTrue(cert["lean_verified"])
        self.assertEqual(cert["achieved_ratio"], 1.0)
        # Extern0=[0], Bean(rope+rms)=[1,1], Extern1=[2], Bean(swiglu+fp8)=[3,3] -> 4 segments optimal!
        self.assertEqual(cert["best_partition"]["num_segs"], 4)
        self.assertEqual(cert["best_partition"]["seg_of"], [0, 1, 1, 2, 3, 3])
        self.assertLessEqual(cert["tree_nodes"], MAX_CERT_NODES)
        print(
            f"  [MegaOpt 1.00x] hybrid extern 6-node layer: segOf={cert['best_partition']['seg_of']}, "
            f"tree={cert['tree_nodes']} nodes, lean={cert['lean_elapsed_s']:.3f}s PASS"
        )

    def test_3c_mega_opt_smem_capacity_forced_cut_and_adversarial(self) -> None:
        # Four nodes: n0 (40 KiB), n1 (12 KiB), n2 (40 KiB), n3 (12 KiB); smemCap = 64 KiB.
        # Heavy contract n0 + heavy contract n2 = 80 KiB > 64 KiB -> MUST split into 2 segments.
        # Optimal exact 1.00x cut fuses (n0, n1) in seg 0 (52 KiB) and (n2, n3) in seg 1 (52 KiB).
        g = MegaOptGraph(
            num_nodes=4,
            edges=((0, 1), (1, 2), (2, 3)),
            is_extern=(False, False, False, False),
            smem_bytes=(40960, 12288, 40960, 12288),
            reg_est=(96, 64, 96, 64),
            output_bytes=(65536, 16384, 65536, 16384),
        )
        params = MegaCostParams(
            hbm_byte_weight=1,
            kernel_launch_penalty=20000,
            persistent_barrier_penalty=5000,
            smem_cap_bytes=65536,
            reg_cap=128,
        )
        rep = certify_mega_opt(g, params, eps_num=1, eps_den=1, verify_in_lean=True, theorem_name="smem_forced_cut")
        self.assertEqual(rep["status"], "certified")
        self.assertTrue(rep["certified"])
        self.assertTrue(rep["lean_verified"])
        self.assertEqual(rep["best_partition"].num_segs, 2)
        self.assertEqual(rep["best_partition"].seg_of, (0, 0, 1, 1))
        self.assertLess(rep["lean_elapsed_s"], 5.0)

        # Verify fusing all into 1 segment is indeed invalid under smem_cap_bytes
        self.assertFalse(valid_mega_partition(g, params, MegaPartition((0, 0, 0, 0), 1)))

        # Adversarial negative test: claim suboptimal 3-segment partition (0, 1, 2, 2) is optimal -> Lean MUST reject
        bad_part = MegaPartition((0, 1, 2, 2), 3)
        self.assertTrue(valid_mega_partition(g, params, bad_part))
        self.assertGreater(eval_mega_cost(g, params, bad_part), rep["best_cost"])
        self.assertFalse(verify_mega_cert(g, params, bad_part, 1, 1, rep["cert_tree"]))
        bad_lean = export_lean_mega_certificate(g, params, bad_part, 1, 1, rep["cert_tree"], "bad_subopt_mega")
        lv_bad = verify_lean_source(bad_lean)
        self.assertFalse(lv_bad.ok, "Suboptimal MegaPartition MUST be rejected by Lean!")
        print(
            f"  [MegaOpt 1.00x] SMEM-forced cut: segOf={list(rep['best_partition'].seg_of)}, "
            f"cost={rep['best_cost']}, tree={rep['tree_nodes']} nodes, lean={rep['lean_elapsed_s']:.3f}s PASS"
        )

    # ------------------------------------------------------------------
    # 4. MAX_CERT_NODES = 2048 Graceful `timeout_gap_reported` Fallback
    # ------------------------------------------------------------------
    def test_4_max_cert_nodes_graceful_fallback(self) -> None:
        self.assertEqual(MAX_CERT_NODES, 2048)

        # 4a. ScheduleIR CertTree cap
        wl_g = gemm_workload(2048, 2048, 2048, elem_bytes=2, require_tc=True)
        rep_s = certify_workload_near_optimal(wl_g, hw_name="sm_86", verify_lean=False, max_cert_nodes=3)
        self.assertEqual(rep_s["status"], "timeout_gap_reported")
        self.assertFalse(rep_s["certified"])
        self.assertIsNotNone(rep_s["lower_bound_L"])
        self.assertIsNotNone(rep_s["upper_bound_U"])
        self.assertLessEqual(rep_s["lower_bound_L"], rep_s["upper_bound_U"])
        self.assertGreaterEqual(rep_s["achieved_ratio"], 1.0)

        # 4b. Top-k CertTree cap
        rep_k = certify_topk_schedules(wl_g, hw_name="sm_86", k=5, verify_lean=False, max_cert_nodes=3)
        self.assertEqual(rep_k["status"], "timeout_gap_reported")
        self.assertFalse(rep_k["certified"])
        self.assertFalse(rep_k["lean_verified"])
        self.assertIsNotNone(rep_k["achieved_ratio"])
        self.assertGreaterEqual(rep_k["achieved_ratio"], 1.0)

        # 4c. MegaCertTree cap
        g_cap = MegaOptGraph(
            num_nodes=6,
            edges=((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)),
            is_extern=(False, False, False, False, False, False),
            smem_bytes=(40000, 40000, 40000, 40000, 40000, 40000),
            reg_est=(64, 64, 64, 64, 64, 64),
            output_bytes=(8192, 8192, 8192, 8192, 8192, 8192),
        )
        p_cap = MegaCostParams(1, 10000, 2000, 65536, 128)
        rep_m = certify_mega_opt(g_cap, p_cap, verify_in_lean=False, max_cert_nodes=5)
        self.assertEqual(rep_m["status"], "timeout_gap_reported")
        self.assertFalse(rep_m["certified"])
        self.assertFalse(rep_m["lean_verified"])
        self.assertLessEqual(rep_m["lower_bound"], rep_m["upper_bound"])
        self.assertGreaterEqual(rep_m["achieved_ratio"], 1.0)

    # ------------------------------------------------------------------
    # 5. v0.5.0 Packaging, 3-Way CI Manifest Parity & Repo Cleanliness
    # ------------------------------------------------------------------
    def test_5_v050_packaging_and_manifest_invariants(self) -> None:
        # 5a. Version parity
        self.assertEqual(beanc.__version__, "0.6.0")
        pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        pyp = _parse_pyproject_fallback(pyproject_text)
        self.assertEqual(pyp["project"]["version"], "0.6.0")

        # 5b. Pure-stdlib zero-dependency core
        self.assertEqual(pyp["project"]["dependencies"], [])

        # 5c. Optional extras include cute, pallas, triton, torch, dev, all
        opt_deps = pyp["project"]["optional-dependencies"]
        for extra in ("cute", "pallas", "triton", "torch", "dev", "all"):
            self.assertIn(extra, opt_deps, f"Missing optional extra {extra!r} in pyproject.toml")

        # 5d. py-modules 100% completeness against src/*.py on disk
        py_modules = set(pyp["tool"]["setuptools"]["py-modules"])
        disk_modules = {p.stem for p in (ROOT / "src").glob("*.py")}
        missing = sorted(disk_modules - py_modules)
        extra_listed = sorted(py_modules - disk_modules)
        self.assertEqual(missing, [], f"src/*.py modules missing from pyproject.toml py-modules: {missing}")
        self.assertEqual(extra_listed, [], f"Stale entries in pyproject.toml py-modules: {extra_listed}")

        # 5e. 3-way test manifest parity: Makefile == ci.yml == scripts/run_tests_parallel.py (60 suites)
        mk_suites = _extract_test_suites((ROOT / "Makefile").read_text(encoding="utf-8"))
        ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        ci_suites = _extract_test_suites(ci_text)
        par_suites = _extract_test_suites(
            (ROOT / "scripts" / "run_tests_parallel.py").read_text(encoding="utf-8")
        )
        self.assertGreaterEqual(len(mk_suites), 60, f"Expected >= 60 suites in Makefile, got {len(mk_suites)}")
        self.assertEqual(set(mk_suites), set(ci_suites), "Makefile vs ci.yml suite mismatch")
        self.assertEqual(set(mk_suites), set(par_suites), "Makefile vs run_tests_parallel.py suite mismatch")
        # Confirm every registered suite file actually exists on disk
        for rel in mk_suites:
            self.assertTrue((ROOT / rel).is_file(), f"Registered test suite missing on disk: {rel}")

        # 5f. CPU JAX Pallas live differential CI job present and non-skipping
        self.assertIn("pallas-jax-cpu-differential", ci_text)
        self.assertIn("jax[cpu]>=0.4.35", ci_text)
        self.assertIn('BEAN_REQUIRE_JAX: "1"', ci_text)

        # 5g. Completion matrix exists & documents all v0.5.0 trust tiers
        cm_path = ROOT / "docs" / "COMPLETION_MATRIX_V05.md"
        self.assertTrue(cm_path.is_file(), "docs/COMPLETION_MATRIX_V05.md missing")
        cm_text = cm_path.read_text(encoding="utf-8")
        for token in (
            "target_validator_v1",
            "structural_dsl_v1",
            "cute_layout_lean_v1",
            "extern_assumed_abi",
            "certified_opt_v2_1.00x",
            "mega_opt_v2_1.00x",
        ):
            self.assertIn(token, cm_text, f"Trust tier {token!r} missing from COMPLETION_MATRIX_V05.md")

        # 5h. Zero tracked .cubin / .ptx / .so / dist / build / egg-info bloat in git index
        tracked = subprocess.run(
            ["git", "ls-files"], cwd=str(ROOT), capture_output=True, text=True, check=True
        ).stdout.splitlines()
        forbidden_exts = (".cubin", ".ptx", ".so", ".whl", ".tar.gz")
        bad_tracked = [
            f
            for f in tracked
            if f.endswith(forbidden_exts)
            or f.startswith("dist/")
            or f.startswith("build/")
            or ".egg-info/" in f
        ]
        self.assertEqual(bad_tracked, [], f"Forbidden build/binary artifacts tracked in git: {bad_tracked}")
        print(
            f"  [Release Gate v0.6.0] {len(py_modules)}/{len(disk_modules)} py-modules, 0 core deps, "
            f"{len(mk_suites)}/{len(mk_suites)} 3-way CI suites, 0 tracked binary artifacts PASS"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
