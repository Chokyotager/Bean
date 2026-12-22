#!/usr/bin/env python3
"""Comprehensive Verification Suite for Bean v0.4 P3-15 (Hopper sm_90a & Blackwell
sm_100a/sm_120a) and P3-16 (Multi-GPU Compositional Execution & Formal Verification).

Covers:
  1. P3-15 Hopper sm_90a GEMM (`m64n64k16`, `m64n128k16`, `m64n64k32`) & FlashAttention-3
     style Attention (`stages in {2, 3, 4}`, WG0 TMA producer `setmaxnreg.dec` + WG1..2
     WGMMA consumers `setmaxnreg.inc`): live `nvcc -arch=sm_90a` cross-compile +
     `cuobjdump --dump-sass` confirming `HGMMA`/`QGMMA`, `UTMALDG.2D`, `USETMAXREG`,
     `MUFU.EX2`, and 0 B spills.
  2. P3-15 Blackwell `sm_100a` (`tcgen05.mma` + TMEM) vs `sm_120a` (`mma.sync.aligned...`
     `.scale_vec::4X.ue4m3` / `.scale_vec::2X.ue8m0`) strict ISA separation, negative
     cross-ISA/scale-combo rejections, honest toolchain probing (`status="arch_unsupported"`
     on `nvcc 12.5`), and physical RTX 3090 portable FP4 execution with 0 B spills.
  3. P3-15 Lean 4 `Bean.Verified.NextGenHW` proofs & axiom audit.
  4. P3-16 Multi-GPU collectives (`all_reduce` sum/max/min, `reduce_scatter`, `all_gather`),
     NVLink/PCIe-aware algorithm selection & overlap scheduling, chunked GEMM+AllReduce
     comm-compute overlap, Megatron Tensor-Parallel MLP (fwd+bwd + sequence-parallel),
     and Tensor-Parallel Attention (fwd+bwd) vs single-GPU PyTorch reference on BOTH
     multi-rank CPU simulation AND physical 2-GPU CUDA execution (RTX 3090 + GTX 1070 Ti).
  5. P3-16 Adversarial deadlock/race/mismatch rejections in Python AND Lean 4
     `Bean.Verified.MultiGPU` + live Lean 4 verification of exported `MultiGpuCert`.
"""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_fp4 import (
    STATUS_ARCH_UNSUPPORTED,
    STATUS_CROSS_COMPILED,
    STATUS_PTX_ONLY,
    compile_cuda_shared_lib,
    cross_compile_and_audit,
    emit_blackwell_sm100a_tcgen05_cuda,
    emit_blackwell_sm120a_mma_cuda,
    emit_hopper_wgmma_attention_cuda,
    emit_hopper_wgmma_gemm_cuda,
    find_physical_cuda_device_by_arch,
    probe_and_audit_blackwell,
    quantize_mxfp4_matrix,
    quantize_nvfp4_matrix,
    ref_block_scaled_matmul_fp4,
    validate_blackwell_isa_separation,
)
from bean_hw import detect_all_cuda_devices, detect_toolchain
from bean_multigpu import (
    BufferOwnership,
    CollectiveDeadlockError,
    CollectiveMismatchError,
    CommTileSpec,
    DeviceTopology,
    MultiGpuEdge,
    MultiGpuExecutor,
    MultiGpuGraphError,
    MultiGpuMegaGraph,
    MultiGpuNode,
)

LEAN_DIR = ROOT / "lean"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _flatten_u8(mat) -> bytes:
    out = bytearray()
    for row in mat:
        out.extend(row)
    return bytes(out)


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    return re.sub(r"--[^\n]*", "", no_block)


def _select_pytorch_ref_device() -> str:
    import torch

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            if torch.cuda.get_device_capability(i) >= (7, 0):
                return f"cuda:{i}"
    return "cpu"


# ============================================================================
# Part A — P3-15: Hopper sm_90a & Blackwell sm_100a / sm_120a Tests
# ============================================================================

class TestP315HopperSM90aBackend(unittest.TestCase):
    def test_hopper_gemm_m64nNk16_ring_stages_and_warp_spec_sass(self):
        tc = detect_toolchain(probe_python_pkgs=False)
        if not tc.supports_cuda_arch("sm_90a"):
            self.skipTest("nvcc does not support sm_90a")

        cases = [
            ("bf16_m64n64_s2_1wg", dict(bn=64, stages=2, consumer_warpgroups=1, dtype="bf16"), r"HGMMA\.64x64x16\.F32\.BF16", "232"),
            ("bf16_m64n128_s3_2wg", dict(bn=128, stages=3, consumer_warpgroups=2, dtype="bf16"), r"HGMMA\.64x128x16\.F32\.BF16", "168"),
            ("f16_m64n64_s4_2wg", dict(bn=64, stages=4, consumer_warpgroups=2, dtype="f16"), r"HGMMA\.64x64x16\.F32\b", "168"),
            ("fp8_m64n64_s4_2wg", dict(bn=64, stages=4, consumer_warpgroups=2, dtype="f8e4m3"), r"QGMMA\.64x64x32\.F32\.E4M3\.E4M3", "168"),
        ]
        for label, kw, mma_pat, inc_regs in cases:
            src = emit_hopper_wgmma_gemm_cuda(warp_specialised=True, **kw)
            # Confirm WG0 producer setmaxnreg.dec + WG1..2 consumer setmaxnreg.inc + ring mbarrier
            self.assertIn("if (wg_id == 0)", src, label)
            self.assertIn("setmaxnreg.dec.sync.aligned.u32 40", src, label)
            self.assertIn(f"setmaxnreg.inc.sync.aligned.u32 {inc_regs}", src, label)
            self.assertIn("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", src, label)
            self.assertIn("mbarrier.init.shared.b64", src, label)
            self.assertIn("mbarrier.arrive.expect_tx.shared.b64", src, label)
            self.assertIn("mbarrier.try_wait.parity.shared.b64", src, label)

            res = cross_compile_and_audit(
                src,
                arch="sm_90a",
                expected_sass_patterns=[
                    mma_pat,
                    r"UTMALDG\.2D",
                    r"USETMAXREG\.DEALLOC\.CTAPOOL",
                    r"USETMAXREG\.TRY_ALLOC\.CTAPOOL",
                    r"WARPGROUP\.DEPBAR\.LE",
                ],
                extra_nvcc_flags=["-O3"],
            )
            self.assertTrue(res["compiled"], f"{label}: {res}")
            self.assertTrue(res["sass_verified"], f"{label}: {res}")
            self.assertEqual(res["spill_bytes"], 0, f"{label} had spills: {res}")
            self.assertEqual(res["verification_level"], STATUS_CROSS_COMPILED)

    def test_hopper_attention_fa3_ring_stages_2_3_4_sass(self):
        tc = detect_toolchain(probe_python_pkgs=False)
        if not tc.supports_cuda_arch("sm_90a"):
            self.skipTest("nvcc does not support sm_90a")

        cases = [
            ("attn_bf16_s2", "bf16", 2, r"HGMMA\.64x64x16\.F32\.BF16"),
            ("attn_bf16_s3", "bf16", 3, r"HGMMA\.64x64x16\.F32\.BF16"),
            ("attn_f16_s4", "f16", 4, r"HGMMA\.64x64x16\.F32\b"),
            ("attn_fp8_s3", "f8e4m3", 3, r"QGMMA\.64x64x32\.F32\.E4M3\.E4M3"),
        ]
        for label, dtype, stages, mma_pat in cases:
            src = emit_hopper_wgmma_attention_cuda(
                stages=stages, dtype=dtype, warp_specialised=True, ping_pong=True
            )
            self.assertIn("if (wg_id == 0)", src, label)
            self.assertIn("setmaxnreg.dec.sync.aligned.u32 40", src, label)
            self.assertIn("setmaxnreg.inc.sync.aligned.u32 168", src, label)
            self.assertIn("mbar_k_full[STAGES]", src, label)
            self.assertIn("mbar_k_empty[STAGES]", src, label)
            self.assertIn("ex2.approx.ftz.f32", src, label)

            res = cross_compile_and_audit(
                src,
                arch="sm_90a",
                expected_sass_patterns=[
                    mma_pat,
                    r"UTMALDG\.2D",
                    r"USETMAXREG\.DEALLOC\.CTAPOOL",
                    r"USETMAXREG\.TRY_ALLOC\.CTAPOOL",
                    r"MUFU\.EX2",
                    r"WARPGROUP\.DEPBAR\.LE",
                ],
                extra_nvcc_flags=["-O3"],
            )
            self.assertTrue(res["compiled"], f"{label}: {res}")
            self.assertTrue(res["sass_verified"], f"{label}: {res}")
            self.assertEqual(res["spill_bytes"], 0, f"{label} had spills: {res}")
            self.assertEqual(res["verification_level"], STATUS_CROSS_COMPILED)


class TestP315BlackwellStrictISASeparation(unittest.TestCase):
    def test_sm100a_vs_sm120a_strict_isa_separation_and_honest_probing(self):
        tc = detect_toolchain(probe_python_pkgs=False)

        # Datacenter Blackwell sm_100a: tcgen05.mma + TMEM ONLY, ZERO mma.sync.kind::mxf4nvf4
        for mode in ("nvfp4", "mxfp4", "fp8"):
            src_100 = emit_blackwell_sm100a_tcgen05_cuda(mode=mode)
            self.assertIn("tcgen05.mma", src_100)
            self.assertIn("tcgen05.commit", src_100)
            self.assertIn("tcgen05.alloc", src_100)
            self.assertIn("tcgen05.dealloc", src_100)
            self.assertNotIn("mma.sync.aligned.kind::mxf4nvf4", src_100)

            rep = probe_and_audit_blackwell(src_100, arch="sm_100a", mode=mode)
            self.assertTrue(rep["isa_separation_ok"], rep)
            self.assertTrue(rep["ptx_syntax_ok"], rep)
            if tc.nvcc_path and not tc.supports_cuda_arch("sm_100a"):
                self.assertEqual(rep["status"], STATUS_ARCH_UNSUPPORTED)
                self.assertFalse(rep["compiled"])
                self.assertFalse(rep["sass_verified"])
                self.assertEqual(rep["verification_level"], STATUS_PTX_ONLY)

        # Consumer Blackwell sm_120a: warp mma.sync.aligned...m16n8k64 ONLY, ZERO tcgen05
        for mode, expected_scale in [
            ("nvfp4", "scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"),
            ("mxfp4", "scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0"),
        ]:
            src_120 = emit_blackwell_sm120a_mma_cuda(mode=mode)
            self.assertIn(f"mma.sync.aligned.kind::mxf4nvf4.block_scale.{expected_scale}", src_120)
            self.assertNotIn("tcgen05.", src_120)

            rep = probe_and_audit_blackwell(src_120, arch="sm_120a", mode=mode)
            self.assertTrue(rep["isa_separation_ok"], rep)
            self.assertTrue(rep["ptx_syntax_ok"], rep)
            if tc.nvcc_path and not tc.supports_cuda_arch("sm_120a"):
                self.assertEqual(rep["status"], STATUS_ARCH_UNSUPPORTED)
                self.assertFalse(rep["compiled"])
                self.assertFalse(rep["sass_verified"])
                self.assertEqual(rep["verification_level"], STATUS_PTX_ONLY)

    def test_negative_blackwell_isa_violations_rejected(self):
        # 1. Illegal warp-level mma.sync.kind::mxf4nvf4 on sm_100a MUST fail
        bad_100 = emit_blackwell_sm120a_mma_cuda(mode="nvfp4")
        v1 = validate_blackwell_isa_separation(bad_100, target_arch="sm_100a", mode="nvfp4")
        self.assertFalse(v1["isa_separation_ok"])
        self.assertTrue(any("sm_100a" in e for e in v1["errors"]))

        # 2. Illegal datacenter tcgen05 on sm_120a MUST fail
        bad_120 = emit_blackwell_sm100a_tcgen05_cuda(mode="nvfp4")
        v2 = validate_blackwell_isa_separation(bad_120, target_arch="sm_120a", mode="nvfp4")
        self.assertFalse(v2["isa_separation_ok"])
        self.assertTrue(any("sm_120a" in e for e in v2["errors"]))

        # 3. Illegal .scale_vec::2X with .ue4m3 on sm_120a MUST fail
        bad_scale = emit_blackwell_sm120a_mma_cuda(mode="nvfp4").replace("scale_vec::4X", "scale_vec::2X")
        v3 = validate_blackwell_isa_separation(bad_scale, target_arch="sm_120a", mode="nvfp4")
        self.assertFalse(v3["isa_separation_ok"])
        self.assertTrue(any("scale_vec::2X" in e for e in v3["errors"]))

        # 4. Illegal .scale_vec::4X with .ue8m0 on sm_120a MUST fail
        bad_scale2 = emit_blackwell_sm120a_mma_cuda(mode="mxfp4").replace("scale_vec::2X", "scale_vec::4X")
        v4 = validate_blackwell_isa_separation(bad_scale2, target_arch="sm_120a", mode="mxfp4")
        self.assertFalse(v4["isa_separation_ok"])
        self.assertTrue(any("scale_vec::4X" in e for e in v4["errors"]))

    def test_physical_rtx3090_portable_fp4_from_sm100a_and_sm120a_emitters(self):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        found = find_physical_cuda_device_by_arch("sm_86")
        if found is None:
            self.skipTest("Physical RTX 3090 (sm_86) not present on host")
        dev_id, dev_info = found
        rng = random.Random(2026)
        M, N, K = 32, 32, 64
        A_f = [[rng.uniform(-3.0, 3.0) for _ in range(K)] for _ in range(M)]
        B_f = [[rng.uniform(-3.0, 3.0) for _ in range(K)] for _ in range(N)]

        for mode, emitter in [
            ("nvfp4", emit_blackwell_sm100a_tcgen05_cuda),
            ("mxfp4", emit_blackwell_sm120a_mma_cuda),
        ]:
            if mode == "mxfp4":
                A_p, A_s = quantize_mxfp4_matrix(A_f)
                B_p, B_s = quantize_mxfp4_matrix(B_f)
                gs = 1.0
            else:
                A_p, A_s, gs_a = quantize_nvfp4_matrix(A_f)
                B_p, B_s, gs_b = quantize_nvfp4_matrix(B_f)
                gs = float(struct.unpack("<f", struct.pack("<f", gs_a * gs_b))[0])
            ref_C = ref_block_scaled_matmul_fp4(A_p, A_s, B_p, B_s, mode=mode, global_scale=gs)

            kname = f"rtx3090_bw_{mode}"
            src = emitter(mode=mode, kernel_name=kname, include_host_launcher=True)
            with tempfile.TemporaryDirectory(prefix=f"bean_p315_{mode}_") as tmp:
                so_path, metrics = compile_cuda_shared_lib(src, arch="sm_86", out_dir=Path(tmp))
                self.assertEqual(metrics["spill_bytes"], 0, f"{mode} had spills on sm_86: {metrics}")
                lib = ct.CDLL(str(so_path))
                fn = getattr(lib, f"launch_{kname}")
                fn.argtypes = [
                    ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_char_p,
                    ct.POINTER(ct.c_float), ct.c_int, ct.c_int, ct.c_int, ct.c_float,
                    ct.c_int, ct.POINTER(ct.c_float),
                ]
                fn.restype = ct.c_int
                out = (ct.c_float * (M * N))()
                ms = ct.c_float(0.0)
                rc = fn(
                    _flatten_u8(A_p), _flatten_u8(A_s), _flatten_u8(B_p), _flatten_u8(B_s),
                    out, M, N, K, ct.c_float(gs), dev_id, ct.byref(ms),
                )
                self.assertEqual(rc, 0, f"Launch failed on {dev_info.device_name}: rc={rc}")
                max_err = max(abs(float(out[m * N + n]) - ref_C[m][n]) for m in range(M) for n in range(N))
                self.assertLess(max_err, 1e-4, f"sm_86 portable {mode} max_err={max_err}")


# ============================================================================
# Part B — P3-16: Multi-GPU Compositional Execution & Overlap Tests
# ============================================================================

class TestP316MultiGpuTopologyAndValidation(unittest.TestCase):
    def test_nvlink_vs_pcie_vs_host_staged_algorithm_and_overlap_scheduler(self):
        nvlink_4 = DeviceTopology.synthetic_topology(world_size=4, link_kind="nvlink")
        pcie_2 = DeviceTopology.synthetic_topology(world_size=2, link_kind="pcie")
        host_2 = DeviceTopology.synthetic_topology(world_size=2, link_kind="host_staged")

        # Small latency-bound 4-rank NVLink AllReduce selects tree; large payload selects ring
        self.assertEqual(nvlink_4.select_collective_algorithm("all_reduce", 4096, (0, 1, 2, 3)), "tree")
        self.assertEqual(nvlink_4.select_collective_algorithm("all_reduce", 8 * 1024 * 1024, (0, 1, 2, 3)), "ring")
        self.assertEqual(pcie_2.select_collective_algorithm("all_reduce", 1024 * 1024, (0, 1)), "direct_p2p")
        self.assertEqual(host_2.select_collective_algorithm("all_reduce", 1024 * 1024, (0, 1)), "host_staged")

        # NVLink must be strictly faster than PCIe and host_staged for large payloads
        t_nvl = nvlink_4.estimate_collective_time_us("all_reduce", 8 * 1024 * 1024, (0, 1))
        t_pcie = pcie_2.estimate_collective_time_us("all_reduce", 8 * 1024 * 1024, (0, 1))
        t_host = host_2.estimate_collective_time_us("all_reduce", 8 * 1024 * 1024, (0, 1))
        self.assertLess(t_nvl, t_pcie)
        self.assertLess(t_pcie, t_host)

        # Chunked comm-compute overlap hides communication latency & speeds up makespan
        g = MultiGpuMegaGraph(name="overlap_model", topology=nvlink_4)
        rep = g.schedule_comm_compute_overlap(
            total_compute_us=500.0, comm_op="all_reduce", payload_bytes=64 * 1024 * 1024, num_chunks=4
        )
        self.assertGreater(rep.overlap_speedup, 1.2)
        self.assertGreater(rep.hidden_comm_fraction, 0.5)
        self.assertLess(rep.overlapped_us, rep.sequential_us)
        self.assertEqual(rep.events_inserted, 16)

    def test_adversarial_graph_deadlock_mismatch_and_race_rejections(self):
        topo = DeviceTopology.synthetic_topology(world_size=2, link_kind="nvlink")
        ar0 = CommTileSpec(comm_id=0, comm_op="all_reduce", reduce_op="sum", participants=(0, 1), elem_count=1024)
        ar1 = CommTileSpec(comm_id=1, comm_op="all_reduce", reduce_op="sum", participants=(0, 1), elem_count=1024)

        # 1. Rank-order inversion deadlock: rank 0 runs AR0->AR1, rank 1 runs AR1->AR0
        g_deadlock = MultiGpuMegaGraph(name="deadlock_rank_order", topology=topo)
        g_deadlock.add_node(MultiGpuNode(0, 0, "collective", "ar0", local_order=0, stream_id=1, comm_spec=ar0))
        g_deadlock.add_node(MultiGpuNode(1, 0, "collective", "ar1", local_order=1, stream_id=1, comm_spec=ar1))
        g_deadlock.add_node(MultiGpuNode(2, 1, "collective", "ar1", local_order=0, stream_id=1, comm_spec=ar1))
        g_deadlock.add_node(MultiGpuNode(3, 1, "collective", "ar0", local_order=1, stream_id=1, comm_spec=ar0))
        rep_dl = g_deadlock.validate(raise_on_error=False)
        self.assertFalse(rep_dl.valid)
        self.assertFalse(rep_dl.deadlock_free)
        self.assertFalse(rep_dl.collective_matching_ok)
        with self.assertRaises(CollectiveDeadlockError):
            g_deadlock.validate(raise_on_error=True)

        # 2. Missing participant rank 1
        g_miss = MultiGpuMegaGraph(name="missing_participant", topology=topo)
        g_miss.add_node(MultiGpuNode(0, 0, "collective", "ar0", local_order=0, stream_id=1, comm_spec=ar0))
        g_miss.add_node(MultiGpuNode(1, 1, "compute", "local_only", local_order=0, stream_id=0))
        with self.assertRaises(CollectiveMismatchError):
            g_miss.validate(raise_on_error=True)

        # 3. Mismatched element count across ranks
        ar0_bad = CommTileSpec(comm_id=0, comm_op="all_reduce", reduce_op="sum", participants=(0, 1), elem_count=512)
        g_cnt = MultiGpuMegaGraph(name="elem_mismatch", topology=topo)
        g_cnt.add_node(MultiGpuNode(0, 0, "collective", "ar0", local_order=0, stream_id=1, comm_spec=ar0))
        g_cnt.add_node(MultiGpuNode(1, 1, "collective", "ar0", local_order=0, stream_id=1, comm_spec=ar0_bad))
        with self.assertRaises(CollectiveMismatchError):
            g_cnt.validate(raise_on_error=True)

        # 4. Unsynchronized cross-device memory race
        g_race = MultiGpuMegaGraph(name="cross_dev_race", topology=topo)
        g_race.add_buffer(BufferOwnership(0, "shared", 0, (64,), "f32", 256, 0, 1))
        g_race.add_buffer(BufferOwnership(0, "shared", 1, (64,), "f32", 256, 0, 1))
        g_race.add_node(MultiGpuNode(0, 0, "compute", "writer", local_order=0, stream_id=0, write_bufs=(0,)))
        g_race.add_node(MultiGpuNode(1, 1, "compute", "reader", local_order=0, stream_id=0, read_bufs=(0,)))
        rep_race = g_race.validate(raise_on_error=False)
        self.assertFalse(rep_race.valid)
        self.assertFalse(rep_race.cross_device_race_free)
        with self.assertRaises(MultiGpuGraphError):
            g_race.validate(raise_on_error=True)


class TestP316MultiGpuExecutionSimAndPhysical(unittest.TestCase):
    def _run_full_suite_for_executor(self, ex: MultiGpuExecutor) -> None:
        import torch
        import torch.nn.functional as F

        ref_dev = _select_pytorch_ref_device()
        P = ex.world_size
        rng = np.random.default_rng(123 + P)

        # 1. Collectives: all_reduce (sum/max/min), reduce_scatter, all_gather
        inputs = [rng.standard_normal((P * 8, 16)).astype(np.float32) for _ in range(P)]
        for rop, np_fn in [("sum", np.add), ("max", np.maximum), ("min", np.minimum)]:
            out = ex.all_reduce(inputs, reduce_op=rop, num_chunks=2)
            expected = inputs[0].copy()
            for r in range(1, P):
                expected = np_fn(expected, inputs[r])
            for r in range(P):
                self.assertLess(float(np.max(np.abs(out[r] - expected))), 1e-5, f"{ex.backend} all_reduce {rop}")

        rs_out = ex.reduce_scatter(inputs, reduce_op="sum")
        sum_all = sum(inputs)
        for r in range(P):
            self.assertLess(float(np.max(np.abs(rs_out[r] - sum_all[r * 8:(r + 1) * 8]))), 1e-5)

        ag_out = ex.all_gather(rs_out)
        for r in range(P):
            self.assertLess(float(np.max(np.abs(ag_out[r] - sum_all))), 1e-5)

        # 2. Chunked GEMM + AllReduce comm-compute overlap
        M, N, K = 128, 128, 64
        As = [rng.standard_normal((M, K)).astype(np.float32) * 0.2 for _ in range(P)]
        Bs = [rng.standard_normal((N, K)).astype(np.float32) * 0.2 for _ in range(P)]
        ovl = ex.gemm_allreduce_overlap_benchmark(As, Bs, num_chunks=4)
        ref_gemm = sum(As[r] @ Bs[r].T for r in range(P))
        self.assertLess(ovl["max_seq_vs_ovl_diff"], 1e-4)
        self.assertLess(float(np.max(np.abs(ovl["outputs_ovl"][0] - ref_gemm))), 1e-3)

        # 3. Megatron Tensor-Parallel MLP forward + backward (+ Sequence-Parallel variant)
        B, D, H = P * 8, 32, P * 32
        X = rng.standard_normal((B, D)).astype(np.float32) * 0.25
        W1 = rng.standard_normal((H, D)).astype(np.float32) * 0.25
        b1 = rng.standard_normal((H,)).astype(np.float32) * 0.1
        W2 = rng.standard_normal((D, H)).astype(np.float32) * 0.25
        b2 = rng.standard_normal((D,)).astype(np.float32) * 0.1
        dY = rng.standard_normal((B, D)).astype(np.float32) * 0.25

        mlp = ex.run_tp_mlp(X, W1, b1, W2, b2, dY=dY, num_chunks=2)
        self.assertTrue(mlp["validation"].valid)

        tX = torch.tensor(X, device=ref_dev, requires_grad=True)
        tW1 = torch.tensor(W1, device=ref_dev, requires_grad=True)
        tb1 = torch.tensor(b1, device=ref_dev, requires_grad=True)
        tW2 = torch.tensor(W2, device=ref_dev, requires_grad=True)
        tb2 = torch.tensor(b2, device=ref_dev, requires_grad=True)
        tY = F.linear(F.gelu(F.linear(tX, tW1, tb1)), tW2, tb2)
        tY.backward(torch.tensor(dY, device=ref_dev))

        for key, ref_t in [
            ("Y", tY), ("dX", tX.grad), ("dW1", tW1.grad), ("db1", tb1.grad), ("dW2", tW2.grad), ("db2", tb2.grad),
        ]:
            err = float(np.max(np.abs(mlp[key] - ref_t.detach().cpu().numpy())))
            self.assertLess(err, 1e-4, f"{ex.backend} TP-MLP {key} err={err}")

        sp_mlp = ex.run_tp_mlp(X, W1, b1, W2, b2, sequence_parallel=True)
        self.assertTrue(sp_mlp["validation"].valid)
        self.assertLess(float(np.max(np.abs(sp_mlp["Y"] - tY.detach().cpu().numpy()))), 1e-4)

        # 4. Megatron Tensor-Parallel Multi-Head Attention forward + backward
        S, D_a, nH = 16, 32, P * 2
        Xa = rng.standard_normal((S, D_a)).astype(np.float32) * 0.25
        Wq = rng.standard_normal((D_a, D_a)).astype(np.float32) * 0.25
        Wk = rng.standard_normal((D_a, D_a)).astype(np.float32) * 0.25
        Wv = rng.standard_normal((D_a, D_a)).astype(np.float32) * 0.25
        Wo = rng.standard_normal((D_a, D_a)).astype(np.float32) * 0.25
        dO = rng.standard_normal((S, D_a)).astype(np.float32) * 0.25

        attn = ex.run_tp_attention(Xa, Wq, Wk, Wv, Wo, num_heads=nH, dO=dO)
        self.assertTrue(attn["validation"].valid)

        tXa = torch.tensor(Xa, device=ref_dev, requires_grad=True)
        tWq = torch.tensor(Wq, device=ref_dev, requires_grad=True)
        tWk = torch.tensor(Wk, device=ref_dev, requires_grad=True)
        tWv = torch.tensor(Wv, device=ref_dev, requires_grad=True)
        tWo = torch.tensor(Wo, device=ref_dev, requires_grad=True)
        Q = F.linear(tXa, tWq).view(S, nH, D_a // nH).transpose(0, 1)
        K = F.linear(tXa, tWk).view(S, nH, D_a // nH).transpose(0, 1)
        V = F.linear(tXa, tWv).view(S, nH, D_a // nH).transpose(0, 1)
        P_att = F.softmax((Q @ K.transpose(-2, -1)) / (D_a // nH) ** 0.5, dim=-1)
        ctx = (P_att @ V).transpose(0, 1).contiguous().view(S, D_a)
        O_ref = F.linear(ctx, tWo)
        O_ref.backward(torch.tensor(dO, device=ref_dev))

        for key, ref_t in [
            ("O", O_ref), ("dX", tXa.grad), ("dWq", tWq.grad), ("dWk", tWk.grad), ("dWv", tWv.grad), ("dWo", tWo.grad),
        ]:
            err = float(np.max(np.abs(attn[key] - ref_t.detach().cpu().numpy())))
            self.assertLess(err, 1e-4, f"{ex.backend} TP-Attention {key} err={err}")

    def test_multi_rank_cpu_simulation_2_and_4_ranks(self):
        for ws in (2, 4):
            ex = MultiGpuExecutor(world_size=ws, backend="cpu_sim")
            self.assertEqual(ex.backend, "cpu_sim")
            self.assertFalse(ex.is_physical_cuda)
            self._run_full_suite_for_executor(ex)

    def test_physical_two_gpu_execution_rtx3090_and_gtx1070ti(self):
        phys = [d for d in detect_all_cuda_devices() if d.available]
        if len(phys) < 2:
            self.skipTest(f"Need >= 2 physical CUDA GPUs, found {len(phys)}")
        ex = MultiGpuExecutor(world_size=2, backend="auto")
        self.assertTrue(ex.is_physical_cuda, f"Expected physical CUDA backend, got {ex.backend}")
        self._run_full_suite_for_executor(ex)


# ============================================================================
# Part C — Lean 4 Verification & Axiom Audits (NextGenHW.lean & MultiGPU.lean)
# ============================================================================

class TestLean4NextGenAndMultiGPUProofs(unittest.TestCase):
    def test_lean_source_hygiene_and_build(self):
        for rel in ("Bean/Verified/NextGenHW.lean", "Bean/Verified/MultiGPU.lean"):
            path = LEAN_DIR / rel
            self.assertTrue(path.exists(), f"Missing {path}")
            clean = _strip_lean_comments(path.read_text(encoding="utf-8"))
            self.assertNotRegex(clean, r"\bsorry\b", f"sorry found in {rel}")
            self.assertNotRegex(clean, r"\bnative_decide\b", f"native_decide found in {rel}")
            self.assertNotRegex(clean, r"^\s*axiom\s+", f"custom axiom found in {rel}")

        pr = subprocess.run(
            ["lake", "build", "Bean.Verified.NextGenHW", "Bean.Verified.MultiGPU"],
            cwd=str(LEAN_DIR),
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(pr.returncode, 0, f"lake build failed:\n{pr.stdout}\n{pr.stderr}")

    def test_lean_axioms_and_exported_python_cert_check(self):
        theorems = [
            "Bean.Verified.NextGenHW.hopper_gemm_1wg_reg_budget_valid",
            "Bean.Verified.NextGenHW.hopper_pingpong_2wg_reg_budget_valid",
            "Bean.Verified.NextGenHW.hopper_warp_spec_roles_disjoint",
            "Bean.Verified.NextGenHW.ring_parity_flips_per_wrap",
            "Bean.Verified.NextGenHW.hopper_ring_pipeline_sound",
            "Bean.Verified.NextGenHW.fp4_block_scale_k64_contract",
            "Bean.Verified.NextGenHW.sm100a_rejects_warp_mma_mxf4nvf4",
            "Bean.Verified.NextGenHW.sm120a_rejects_tcgen05",
            "Bean.Verified.NextGenHW.blackwell_isa_disjoint",
            "Bean.Verified.NextGenHW.sm86_rejects_nextgen_native",
            "Bean.Verified.NextGenHW.sm120a_rejects_scale2x_ue4m3",
            "Bean.Verified.NextGenHW.sm120a_rejects_scale4x_ue8m0",
            "Bean.Verified.NextGenHW.sm100a_rejects_m16n8k64_nvfp4",
            "Bean.Verified.NextGenHW.sm120a_accepts_nvfp4_4x_ue4m3",
            "Bean.Verified.NextGenHW.sm120a_accepts_mxfp4_2x_ue8m0",
            "Bean.Verified.NextGenHW.sm100a_accepts_tcgen05_nvfp4",
            "Bean.Verified.MultiGPU.multiGpu_collective_matching",
            "Bean.Verified.MultiGPU.multiGpu_no_cross_device_race",
            "Bean.Verified.MultiGPU.multiGpu_deadlock_free",
            "Bean.Verified.MultiGPU.tp_mlp_2gpu_valid",
            "Bean.Verified.MultiGPU.reject_mismatched_rank_order",
            "Bean.Verified.MultiGPU.reject_missing_participant",
            "Bean.Verified.MultiGPU.reject_mismatched_elem_count",
            "Bean.Verified.MultiGPU.reject_cross_device_race",
        ]

        # Also export a live Python TP-MLP & TP-Attention graph to Lean 4 and verify via `rfl`!
        ex = MultiGpuExecutor(world_size=2, backend="cpu_sim")
        mlp_cert = ex.build_tp_mlp_graph(16, 32, 64, include_backward=True).to_lean_cert("pyTpMlpCert")
        attn_cert = ex.build_tp_attention_graph(16, 32, 4, include_backward=True).to_lean_cert("pyTpAttnCert")

        lines = [
            "import Bean.Verified.NextGenHW",
            "import Bean.Verified.MultiGPU",
            mlp_cert,
            attn_cert,
            "theorem py_tp_mlp_ok : Bean.Verified.MultiGPU.validateMultiGpuCert pyTpMlpCert = true := rfl",
            "theorem py_tp_attn_ok : Bean.Verified.MultiGPU.validateMultiGpuCert pyTpAttnCert = true := rfl",
        ] + [f"#print axioms {t}" for t in theorems]

        pr = subprocess.run(
            ["lake", "env", "lean", "--stdin"],
            cwd=str(LEAN_DIR),
            input="\n".join(lines) + "\n",
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(pr.returncode, 0, f"Lean check failed:\n{pr.stdout}\n{pr.stderr}")
        out = pr.stdout
        self.assertNotIn("sorryAx", out)
        self.assertNotIn("Lean.ofReduceBool", out)
        self.assertNotIn("Lean.trustCompiler", out)
        for thm in theorems:
            m_dep = re.search(rf"'{re.escape(thm)}'\s+depends on axioms:\s*\[([^\]]*)\]", out)
            m_none = re.search(rf"'{re.escape(thm)}'\s+does not depend on any axioms", out)
            self.assertTrue(m_dep or m_none, f"Missing axiom output for {thm}:\n{out}")
            if m_dep:
                used = {a.strip() for a in m_dep.group(1).split(",") if a.strip()}
                self.assertTrue(used.issubset(ALLOWED_AXIOMS), f"Disallowed axioms in {thm}: {used}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
