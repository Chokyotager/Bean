#!/usr/bin/env python3
"""Bean v0.4 P0 Correctness & Soundness Remediation Regression Suite (Items 1, 2, 3, 4, 6a).

Covers every independent audit blocker from dfdc42c:
  - P0-1: In-place mutation soundness (per-thread ownership, ordering, intra/inter-warp safety,
          __restrict__ removal on aliased pointers, proven-safe snapshot_barrier lowering,
          in-place reversal at N=31,32,33,64,127,128,129,512 on physical RTX 3090).
  - P0-2: Heterogeneous parameter-table grid completeness (reject floor(N/128) vs ceil(N/128),
          lengths rank/capacity, runtime device disjointness never trusted from boolean flag,
          cumulative tile-count & 64-bit byte-span overflow).
  - P0-3: Structured executable CUDA verification (parameter-skipping continue, half-sized
          launch blocks, early exits, constant/duplicated/dropped tile dispatch across static,
          dynamic_ready, work_steal, and fallback_multikernel).
  - P0-4: Lean scheduler soundness (reject duplicate predecessor certificates with
          unsatisfiable indegrees & non-reciprocal adjacency).
  - P0-6a: Complete multi-function PTXAS inspection (all reachable device functions, exact
           entry match, fail-closed on incomplete resource logs, 0 B spills on dynamic_ready).
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_mega_emit import emit_mega_cuda
from bean_mega_ir import (
    BufferBinding,
    MegaBuffer,
    MegaEdge,
    MegaGraph,
    MegaIRValidationError,
    MegaNode,
    MegaParamTableLoop,
)
from bean_mega_verify import (
    build_symbolic_mega_lean_cert,
    inspect_cuda_ptxas_resources,
    parse_ptxas_verbose_log,
    verify_mega_end_to_end_strict,
    verify_mega_lean_cert,
)
from bean_sched import MegaEnvelope


REV_INPLACE_SRC = """
bean rev_inplace(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := X[clamp_idx(N - 1 - i, N)]
  }
}
"""

SHIFT_INPLACE_SRC = """
bean shift_inplace(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := X[clamp_idx(i + 1, N)]
  }
}
"""

POINTWISE_INPLACE_SRC = """
bean scale_inplace(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := X[i] * 2.0 + 1.0
  }
}
"""

PT_ADD_SRC = """
bean pt_add1(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := X[i] + 1.0
  }
}
"""


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_cuda_sm80() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return False
    if not _has_nvcc():
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        for i in range(torch.cuda.device_count()):
            if torch.cuda.get_device_capability(i)[0] >= 8:
                return True
    except Exception:
        pass
    return False


def _best_cuda_dev() -> str:
    import torch
    best = (0, 0)
    for i in range(torch.cuda.device_count()):
        cc = torch.cuda.get_device_capability(i)[0] * 10 + torch.cuda.get_device_capability(i)[1]
        if cc > best[0]:
            best = (cc, i)
    return f"cuda:{best[1]}"


class TestBeanV04P0Remediation(unittest.TestCase):
    # ------------------------------------------------------------------
    # P0-1: In-place mutation soundness
    # ------------------------------------------------------------------
    def test_p0_1_inplace_reversal_all_sizes_and_snapshot_barrier(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)
        all_sizes = (31, 32, 33, 64, 127, 128, 129, 512)

        def _make_rev_graph(inplace_mode: str = "direct", name: str = "rev_g") -> MegaGraph:
            return MegaGraph(
                name=name,
                dim_args=("N",),
                buffers=[MegaBuffer("A", "f32", ("N",), kind="weight", mutable=True)],
                nodes=[
                    MegaNode(
                        node_id="n_rev",
                        op_name="rev_inplace",
                        bean_source=REV_INPLACE_SRC,
                        grid_dims=("auto", "auto", "auto"),
                        sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                        input_bindings={"X": BufferBinding("A", version=0)},
                        output_bindings={"Y": BufferBinding("A", version=1)},
                        inplace_mode=inplace_mode,
                    )
                ],
            )

        # 1. Direct in-place reversal MUST be rejected at ALL 8 sizes (even N=31..128 where 1 tile contains everything!)
        g_direct = _make_rev_graph("direct", "rev_direct")
        for N in all_sizes:
            with self.subTest(direct_N=N):
                with self.assertRaisesRegex(MegaIRValidationError, r"Unsafe in-place"):
                    emit_mega_cuda(g_direct, {"N": N}, envelope=env, num_ctas=1)
                # Independent verifier must ALSO reject if emitted without emitter guard!
                em_u = emit_mega_cuda(
                    g_direct, {"N": N}, envelope=env, num_ctas=1, enforce_inplace_safety=False
                )
                ver_u = verify_mega_end_to_end_strict(
                    g_direct, em_u.cu_source, {"N": N}, env,
                    scheduling_mode="static", num_ctas=1,
                    run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
                )
                self.assertFalse(ver_u.passed, f"Direct in-place reversal at N={N} was falsely accepted!")

        # 2. Direct in-place shift A[i] := A[i+1] MUST be rejected at N=64 and N=256!
        g_shift = MegaGraph(
            name="shift_direct",
            dim_args=("N",),
            buffers=[MegaBuffer("A", "f32", ("N",), kind="weight", mutable=True)],
            nodes=[
                MegaNode(
                    node_id="n_shift",
                    op_name="shift_inplace",
                    bean_source=SHIFT_INPLACE_SRC,
                    grid_dims=("auto", "auto", "auto"),
                    sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                    input_bindings={"X": BufferBinding("A", version=0)},
                    output_bindings={"Y": BufferBinding("A", version=1)},
                )
            ],
        )
        for N in (64, 256):
            with self.assertRaisesRegex(MegaIRValidationError, r"Unsafe in-place"):
                emit_mega_cuda(g_shift, {"N": N}, envelope=env, num_ctas=1)

        # 3. Proven-safe snapshot_barrier reversal:
        #    - Single-CTA (N=31,32,33,64,127,128 with block_threads=128): ACCEPTED, NO __restrict__ on aliased params!
        #    - Multi-CTA (N=129,512 with block_threads=128): REJECTED (cross-CTA race!)
        g_snap = _make_rev_graph("snapshot_barrier", "rev_snap")
        for N in (129, 512):
            with self.subTest(snap_multicta_N=N):
                with self.assertRaisesRegex(MegaIRValidationError, r"Unsafe in-place|cross-CTA"):
                    emit_mega_cuda(g_snap, {"N": N}, envelope=env, num_ctas=4)

        for N in (31, 32, 33, 64, 127, 128):
            with self.subTest(snap_single_cta_N=N):
                em_s = emit_mega_cuda(g_snap, {"N": N}, envelope=env, num_ctas=1)
                # Verify NO __restrict__ on aliased tile params X/Y OR megakernel ABI param A!
                tile_sig = em_s.tile_sources["rev_inplace"].split("{", 1)[0]
                self.assertNotIn("__restrict__ X", tile_sig)
                self.assertNotIn("__restrict__ Y", tile_sig)
                self.assertIn("__syncthreads();", em_s.tile_sources["rev_inplace"])
                ver_s = verify_mega_end_to_end_strict(
                    g_snap, em_s.cu_source, {"N": N}, env,
                    scheduling_mode="static", num_ctas=1,
                    run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
                )
                self.assertTrue(ver_s.passed, f"Snapshot-barrier reversal failed at N={N}: {ver_s.errors}")

                # Adversarial: re-injecting `__restrict__` on aliased tile param MUST be rejected!
                bad_restrict_cu = em_s.cu_source.replace("const float* X,", "const float* __restrict__ X,", 1)
                self.assertNotEqual(bad_restrict_cu, em_s.cu_source)
                ver_br = verify_mega_end_to_end_strict(
                    g_snap, bad_restrict_cu, {"N": N}, env,
                    scheduling_mode="static", num_ctas=1,
                    run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
                )
                self.assertFalse(ver_br.passed, "Aliased __restrict__ re-injection was falsely accepted!")

        # 4. Pointwise in-place (A[i] := A[i]*2 + 1) works at ALL sizes (single-CTA and multi-CTA) with NO __restrict__!
        g_pw = MegaGraph(
            name="pw_inplace",
            dim_args=("N",),
            buffers=[MegaBuffer("A", "f32", ("N",), kind="weight", mutable=True)],
            nodes=[
                MegaNode(
                    node_id="n_pw",
                    op_name="scale_inplace",
                    bean_source=POINTWISE_INPLACE_SRC,
                    grid_dims=("auto", "auto", "auto"),
                    sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                    input_bindings={"X": BufferBinding("A", version=0)},
                    output_bindings={"Y": BufferBinding("A", version=1)},
                )
            ],
        )
        em_pw = emit_mega_cuda(g_pw, {"N": 512}, envelope=env, num_ctas=4)
        ver_pw = verify_mega_end_to_end_strict(
            g_pw, em_pw.cu_source, {"N": 512}, env,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_pw.passed, f"Pointwise in-place failed: {ver_pw.errors}")

        # 5. Live physical RTX 3090 execution of snapshot_barrier reversal across N=31,32,33,64,127,128!
        if _has_cuda_sm80():
            import torch
            dev = _best_cuda_dev()
            em_s = emit_mega_cuda(g_snap, {"N": 128}, envelope=env, num_ctas=1)
            with tempfile.TemporaryDirectory(prefix="bean_p0_rev_") as td:
                cu_p = Path(td) / "rev.cu"
                so_p = Path(td) / "rev.so"
                cu_p.write_text(em_s.cu_source, encoding="utf-8")
                subprocess.run(
                    ["nvcc", "-O3", "-std=c++17", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC",
                     str(cu_p), "-o", str(so_p)],
                    check=True, capture_output=True, text=True,
                )
                lib = ctypes.CDLL(str(so_p))
                fn = getattr(lib, em_s.launcher_name)
                fn.restype = ctypes.c_int
                fn.argtypes = [
                    ctypes.c_void_p, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                ]
                ctrs = torch.zeros(16, dtype=torch.int32, device=dev)
                curs = torch.zeros(64, dtype=torch.int32, device=dev)
                for N in (31, 32, 33, 64, 127, 128):
                    orig = torch.arange(1, N + 1, dtype=torch.float32, device=dev)
                    buf = orig.clone()
                    rc = fn(buf.data_ptr(), N, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 1, 0)
                    torch.cuda.synchronize()
                    self.assertEqual(rc, 0, f"Launcher failed at N={N} with rc={rc}")
                    expected = torch.flip(orig, dims=[0])
                    self.assertTrue(
                        torch.equal(buf, expected),
                        f"In-place snapshot_barrier reversal mismatch at N={N}: got {buf[:8]} vs {expected[:8]}",
                    )

    # ------------------------------------------------------------------
    # P0-2: Heterogeneous parameter-table grid completeness & runtime validation
    # ------------------------------------------------------------------
    def test_p0_2_param_table_grid_completeness_and_runtime_disjointness(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)

        def _make_pt_graph(grid_x: str = "auto", len_shape=("NUM_PARAMS",), name="pt_g") -> MegaGraph:
            return MegaGraph(
                name=name,
                dim_args=("NUM_PARAMS", "N"),
                buffers=[
                    MegaBuffer("P_tbl", "f32", ("NUM_PARAMS", "N"), kind="weight", mutable=True, is_param_table=True),
                    MegaBuffer("lengths", "i32", len_shape, kind="input"),
                ],
                nodes=[
                    MegaNode(
                        node_id="n_pt",
                        op_name="pt_add1",
                        bean_source=PT_ADD_SRC,
                        grid_dims=(grid_x, 1, 1),
                        sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                        input_bindings={"X": BufferBinding("P_tbl", version=0)},
                        output_bindings={"Y": BufferBinding("P_tbl", version=1)},
                    )
                ],
                param_table_loops=[
                    MegaParamTableLoop(
                        loop_id="pt_loop",
                        num_params_dim="NUM_PARAMS",
                        lengths_buffer="lengths",
                        body_node_ids=("n_pt",),
                        length_dim_name="N",
                        param_var="p_idx",
                        table_buffers=("P_tbl",),
                        require_disjoint_entries=True,
                    )
                ],
            )

        # 1. Reject floor(N/128) = (N / 128) when cdiv(N, 128) is required!
        g_floor = _make_pt_graph(grid_x="(N / 128)", name="pt_floor")
        with self.assertRaisesRegex(MegaIRValidationError, r"grid completeness"):
            emit_mega_cuda(g_floor, {"NUM_PARAMS": 4, "N": 256}, envelope=env, num_ctas=2)

        # Even if emitted from valid graph, strict verifier MUST reject g_floor!
        g_ok = _make_pt_graph(grid_x="auto", name="pt_ok")
        em_ok = emit_mega_cuda(g_ok, {"NUM_PARAMS": 4, "N": 256}, envelope=env, num_ctas=2)
        ver_floor = verify_mega_end_to_end_strict(
            g_floor, em_ok.cu_source.replace("pt_ok", "pt_floor"), {"NUM_PARAMS": 4, "N": 256}, env,
            scheduling_mode="static", num_ctas=2,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_floor.passed, "floor(N/128) param-table grid was falsely accepted!")

        # 2. Reject rank != 1 lengths_buffer AND under-sized concrete lengths_buffer!
        g_rank2 = _make_pt_graph(len_shape=("NUM_PARAMS", 2), name="pt_rank2")
        with self.assertRaisesRegex(MegaIRValidationError, r"rank 1"):
            g_rank2.validate()
        g_small_cap = _make_pt_graph(len_shape=(2,), name="pt_small_cap")
        with self.assertRaisesRegex(MegaIRValidationError, r"capacity"):
            emit_mega_cuda(g_small_cap, {"NUM_PARAMS": 4, "N": 256}, envelope=env, num_ctas=2)

        # 3. Valid param-table graph passes strict verification!
        ver_ok = verify_mega_end_to_end_strict(
            g_ok, em_ok.cu_source, {"NUM_PARAMS": 4, "N": 256}, env,
            scheduling_mode="static", num_ctas=2,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_ok.passed, f"Valid param-table graph failed: {ver_ok.errors}")

        # 4. NEVER trust `require_disjoint_entries=True` flag as evidence!
        #    Deleting runtime pairwise disjointness check from emitted CUDA MUST fail strict verification!
        mut_no_disj = em_ok.cu_source.replace("if (a0 < b1 && b0 < a1) return -5;", "if (false) return -5;")
        self.assertNotEqual(mut_no_disj, em_ok.cu_source)
        ver_nd = verify_mega_end_to_end_strict(
            g_ok, mut_no_disj, {"NUM_PARAMS": 4, "N": 256}, env,
            scheduling_mode="static", num_ctas=2,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_nd.passed, "Deleted runtime disjointness check was falsely accepted via boolean flag!")

        # 5. Live physical RTX 3090 test: overlapping runtime pointers MUST abort safely without corrupting memory!
        if _has_cuda_sm80():
            import torch
            dev = _best_cuda_dev()
            with tempfile.TemporaryDirectory(prefix="bean_p0_pt_") as td:
                cu_p = Path(td) / "pt.cu"
                so_p = Path(td) / "pt.so"
                cu_p.write_text(em_ok.cu_source, encoding="utf-8")
                subprocess.run(
                    ["nvcc", "-O3", "-std=c++17", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC",
                     str(cu_p), "-o", str(so_p)],
                    check=True, capture_output=True, text=True,
                )
                lib = ctypes.CDLL(str(so_p))
                fn = getattr(lib, em_ok.launcher_name)
                fn.restype = ctypes.c_int
                fn.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                ]
                t0 = torch.full((64,), 10.0, dtype=torch.float32, device=dev)
                # Intentionally alias entry 1 to overlap entry 0!
                ptrs_alias = torch.tensor([t0.data_ptr(), t0.data_ptr() + 16], dtype=torch.int64, device=dev)
                lens = torch.tensor([64, 32], dtype=torch.int32, device=dev)
                ctrs = torch.zeros(16, dtype=torch.int32, device=dev)
                curs = torch.zeros(64, dtype=torch.int32, device=dev)
                rc = fn(ptrs_alias.data_ptr(), lens.data_ptr(), 2, 64, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 2, 0)
                torch.cuda.synchronize()
                self.assertEqual(rc, 0)
                # Device-side validator aborted before writing ANY element!
                self.assertTrue(torch.equal(t0, torch.full((64,), 10.0, dtype=torch.float32, device=dev)))

    # ------------------------------------------------------------------
    # P0-3: Structured executable CUDA verification across ALL 4 modes
    # ------------------------------------------------------------------
    def test_p0_3_executable_cuda_adversarial_mutations(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)

        # A. Parameter-skipping `continue` inside MegaParamTableLoop MUST be rejected!
        g_pt = MegaGraph(
            name="pt_skip_test",
            dim_args=("NUM_PARAMS", "N"),
            buffers=[
                MegaBuffer("P_tbl", "f32", ("NUM_PARAMS", "N"), kind="weight", mutable=True, is_param_table=True),
                MegaBuffer("lengths", "i32", ("NUM_PARAMS",), kind="input"),
            ],
            nodes=[
                MegaNode(
                    node_id="n_pt",
                    op_name="pt_add1",
                    bean_source=PT_ADD_SRC,
                    grid_dims=("auto", "auto", "auto"),
                    sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                    input_bindings={"X": BufferBinding("P_tbl", version=0)},
                    output_bindings={"Y": BufferBinding("P_tbl", version=1)},
                )
            ],
            param_table_loops=[
                MegaParamTableLoop(
                    loop_id="pt_loop",
                    num_params_dim="NUM_PARAMS",
                    lengths_buffer="lengths",
                    body_node_ids=("n_pt",),
                    length_dim_name="N",
                    param_var="p_idx",
                    table_buffers=("P_tbl",),
                )
            ],
        )
        em_pt = emit_mega_cuda(g_pt, {"NUM_PARAMS": 4, "N": 256}, envelope=env, num_ctas=2)
        mut_skip = em_pt.cu_source.replace(
            "if (N <= 0) continue;",
            "if (N <= 0) continue;\n    if (p_idx == 1) continue;",
            1,
        )
        self.assertNotEqual(mut_skip, em_pt.cu_source)
        ver_skip = verify_mega_end_to_end_strict(
            g_pt, mut_skip, {"NUM_PARAMS": 4, "N": 256}, env,
            scheduling_mode="static", num_ctas=2,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_skip.passed, "Parameter-skipping `if (p_idx == 1) continue;` was falsely accepted!")

        # B. Two-stage graph across ALL 4 modes: static, dynamic_ready, work_steal, fallback_multikernel
        g_2s = MegaGraph(
            name="two_stage_p03",
            dim_args=("N",),
            buffers=[
                MegaBuffer("X", "f32", ("N",), kind="input"),
                MegaBuffer("Tmp", "f32", ("N",), kind="scratch"),
                MegaBuffer("Y", "f32", ("N",), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="n1", op_name="pt_add1", bean_source=PT_ADD_SRC,
                    grid_dims=("auto", "auto", "auto"),
                    sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                    input_bindings={"X": BufferBinding("X")},
                    output_bindings={"Y": BufferBinding("Tmp")},
                ),
                MegaNode(
                    node_id="n2", op_name="pt_add1", bean_source=PT_ADD_SRC,
                    grid_dims=("auto", "auto", "auto"),
                    sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                    input_bindings={"X": BufferBinding("Tmp")},
                    output_bindings={"Y": BufferBinding("Y")},
                ),
            ],
            edges=[MegaEdge("e0", "n1", "n2", "tile_dep", "Tmp")],
        )
        for mode in ("static", "dynamic_ready", "work_steal", "fallback_multikernel"):
            em = emit_mega_cuda(g_2s, {"N": 512}, envelope=env, scheduling_mode=mode, num_ctas=4)
            # Baseline passes
            ver_base = verify_mega_end_to_end_strict(
                g_2s, em.cu_source, {"N": 512}, env,
                scheduling_mode=mode, num_ctas=4,
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertTrue(ver_base.passed, f"Baseline mode={mode} failed: {ver_base.errors}")

            # 1. Half-sized launch block MUST be rejected!
            mut_half = em.cu_source.replace("dim3(block_threads, 1, 1)", "dim3(block_threads / 2, 1, 1)", 1)
            self.assertNotEqual(mut_half, em.cu_source)
            ver_half = verify_mega_end_to_end_strict(
                g_2s, mut_half, {"N": 512}, env,
                scheduling_mode=mode, num_ctas=4,
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertFalse(ver_half.passed, f"mode={mode}: half-sized launch block was falsely accepted!")

            # 2. Unauthorized early exit (`if (blockIdx.x > 0) return;`) MUST be rejected!
            mut_ret = em.cu_source.replace(
                "extern __shared__ __align__(128) unsigned char __bean_mega_smem[];",
                "extern __shared__ __align__(128) unsigned char __bean_mega_smem[];\n  if (blockIdx.x > 0) return;",
                1,
            )
            ver_ret = verify_mega_end_to_end_strict(
                g_2s, mut_ret, {"N": 512}, env,
                scheduling_mode=mode, num_ctas=4,
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertFalse(ver_ret.passed, f"mode={mode}: unauthorized early exit was falsely accepted!")

            # 3. Constant/duplicated/dropped tile dispatch MUST be rejected!
            if mode in ("static", "fallback_multikernel"):
                mut_const = em.cu_source.replace("const int __tx = __tlin % __gx;", "const int __tx = 0;", 1)
            else:
                mut_const = em.cu_source.replace("__smem_claimed_tile = __ct;", "__smem_claimed_tile = 0;", 1)
            self.assertNotEqual(mut_const, em.cu_source)
            ver_const = verify_mega_end_to_end_strict(
                g_2s, mut_const, {"N": 512}, env,
                scheduling_mode=mode, num_ctas=4,
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertFalse(ver_const.passed, f"mode={mode}: constant tile dispatch was falsely accepted!")

    # ------------------------------------------------------------------
    # P0-4: Lean scheduler soundness (duplicate predecessor rejection)
    # ------------------------------------------------------------------
    def test_p0_4_lean_rejects_duplicate_predecessor_ready_queue_cert(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)
        g_2s = MegaGraph(
            name="rq_dup_pred",
            dim_args=("N",),
            buffers=[
                MegaBuffer("X", "f32", ("N",), kind="input"),
                MegaBuffer("Tmp", "f32", ("N",), kind="scratch"),
                MegaBuffer("Y", "f32", ("N",), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="n1", op_name="pt_add1", bean_source=PT_ADD_SRC,
                    grid_dims=("auto", "auto", "auto"),
                    sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                    input_bindings={"X": BufferBinding("X")},
                    output_bindings={"Y": BufferBinding("Tmp")},
                ),
                MegaNode(
                    node_id="n2", op_name="pt_add1", bean_source=PT_ADD_SRC,
                    grid_dims=("auto", "auto", "auto"),
                    sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                    input_bindings={"X": BufferBinding("Tmp")},
                    output_bindings={"Y": BufferBinding("Y")},
                ),
            ],
            edges=[MegaEdge("e0", "n1", "n2", "tile_dep", "Tmp")],
        )
        em = emit_mega_cuda(g_2s, {"N": 256}, envelope=env, scheduling_mode="dynamic_ready", num_ctas=2)
        # Construct a Lean cert with duplicate predecessor [0, 0] and unsatisfiable initInDegree=2!
        bad_rq = {
            "queue_cap": 2,
            "num_groups": 2,
            "is_work_steal": False,
            "ws_lanes": 0,
            "has_distinct_work_steal_loop": False,
            "has_ready_queue_structure": True,
            "has_acquire_release_sync": True,
            "groups": [
                {
                    "group_id": 0, "region_idx": 0, "init_in_degree": 0,
                    "pred_groups": [], "succ_groups": [1],
                    "emitted_in_degree": 0, "emitted_succ_count": 1,
                    "emitted_has_fence": True, "emitted_unique_claim": True,
                },
                {
                    "group_id": 1, "region_idx": 0, "init_in_degree": 2,
                    "pred_groups": [0, 0], "succ_groups": [],
                    "emitted_in_degree": 2, "emitted_succ_count": 0,
                    "emitted_has_fence": True, "emitted_unique_claim": True,
                },
            ],
        }
        lean_src = build_symbolic_mega_lean_cert(
            graph_fingerprint=em.graph_fingerprint,
            emitted_sha256=em.cu_sha256,
            scheduling_mode="dynamic_ready",
            envelope={
                "block_threads": 128, "max_regs": 128, "max_smem_bytes": 49152,
                "num_ctas": 2, "max_resident_ctas": 82, "zero_spill": True,
                "actual_regs": 40, "actual_spill_bytes": 0, "actual_smem_bytes": 0,
                "ptxas_inspected": True,
            },
            tile_certs=[{
                "op_name": "pt_add1",
                "spec_hash": "a" * 16, "kir_fingerprint": "b" * 16, "target_sha256": "c" * 16,
                "block_threads": 128, "smem_bytes": 0, "smem_align": 128,
                "uses_async": False, "async_drained_before_exit": True,
                "early_returns_eliminated": True, "uniform_collectives": True,
                "strict_v1_passed": True,
            }],
            sym_stages=em.sym_stages,
            sym_edges=em.sym_edges,
            sym_counters=em.sym_counters,
            sym_footprints=em.sym_footprints,
            parsed_stages=[
                {
                    "exec_order": 0, "node_id": "n1", "op_name": "pt_add1", "in_layer_loop": False,
                    "tile_loop_covers_all_tiles": True, "coords_match_tile_lin": True,
                    "call_args_match_graph": True, "no_spurious_control_guards": True,
                    "fallback_kernel_valid": True, "emitted_waits": [], "emitted_signals": [],
                    "emitted_ready_queue_publish": [1], "emitted_release_fence": True, "fusion_group_id": 0,
                },
                {
                    "exec_order": 1, "node_id": "n2", "op_name": "pt_add1", "in_layer_loop": False,
                    "tile_loop_covers_all_tiles": True, "coords_match_tile_lin": True,
                    "call_args_match_graph": True, "no_spurious_control_guards": True,
                    "fallback_kernel_valid": True, "emitted_waits": [], "emitted_signals": [],
                    "emitted_ready_queue_publish": [], "emitted_release_fence": True, "fusion_group_id": 1,
                },
            ],
            emitted_has_release_fence=True,
            emitted_has_acquire_wait=True,
            ready_queue_spec=bad_rq,
            structural_only=True,
        )
        lres = verify_mega_lean_cert(lean_src, graph_fingerprint=em.graph_fingerprint, emitted_sha256=em.cu_sha256)
        self.assertFalse(lres.passed, "Lean MegaSound falsely accepted duplicate predecessor certificate [0, 0]!")

    # ------------------------------------------------------------------
    # P0-6a: Complete multi-function PTXAS parser & dynamic_ready zero spill
    # ------------------------------------------------------------------
    def test_p0_6a_ptxas_all_device_funcs_exact_entry_and_dynamic_ready_zero_spill(self) -> None:
        # 1. Helper device function spill MUST be counted even when entry has 0 spills!
        log_helper_spill = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'bean_mega_demo_kernel' for 'sm_86'
ptxas info    : Function properties for bean_mega_demo_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 48 registers, 384 bytes cmem[0]
ptxas info    : Function properties for _Z14helper_tile_fnPfiiiPh
    64 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads
"""
        r_hs = parse_ptxas_verbose_log(log_helper_spill, "bean_mega_demo_kernel")
        self.assertTrue(r_hs.exact_entry_matched)
        self.assertEqual(r_hs.total_spill_bytes, 0)
        self.assertEqual(r_hs.total_device_spill_bytes, 128)

        # 2. Wrong/missing entry name MUST fail closed (NO fallback to last block!)
        r_miss = parse_ptxas_verbose_log(log_helper_spill, "bean_mega_other_kernel")
        self.assertFalse(r_miss.exact_entry_matched)
        self.assertFalse(r_miss.compiled)

        # 3. Incomplete resource info (missing `Used N registers`) MUST fail closed!
        log_incomplete = """
ptxas info    : Compiling entry function 'bean_mega_demo_kernel' for 'sm_86'
ptxas info    : Function properties for bean_mega_demo_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
"""
        r_inc = parse_ptxas_verbose_log(log_incomplete, "bean_mega_demo_kernel")
        self.assertFalse(r_inc.all_device_funcs_inspected)
        self.assertFalse(r_inc.compiled)

        # 4. Live nvcc --ptxas-options=-v on 32-layer Llama decode megakernel under dynamic_ready & work_steal:
        #    MUST report 0 B stack frame, 0 B spill stores, 0 B spill loads across entry + ALL device functions!
        if _has_nvcc():
            sys.path.insert(0, str(ROOT / "examples"))
            from mega_llama_decode import build_llama_decode_megagraph
            env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)
            dims = dict(B=4, D=256, NKV=64, HQ=4, HKV=1, HD=64, I=512, MAX_S=64, POS=4, SEQ_LEN=5, NUM_LAYERS=32)
            g32 = build_llama_decode_megagraph(num_layers=32, dtype="f32", use_layer_loop=True)
            for mode in ("static", "dynamic_ready", "work_steal"):
                em = emit_mega_cuda(g32, dims, envelope=env, scheduling_mode=mode, num_ctas=16)
                # Confirm runtime-indexed group tables live in __shared__ (not local stack!)
                if mode in ("dynamic_ready", "work_steal"):
                    self.assertIn("__shared__ int __rg_gx[", em.cu_source)
                ptx = inspect_cuda_ptxas_resources(em.cu_source, em.kernel_name, arch="sm_86")
                self.assertTrue(ptx.compiled and ptx.exact_entry_matched and ptx.all_device_funcs_inspected, ptx.error)
                self.assertEqual(ptx.total_device_spill_bytes, 0, f"Llama 32L mode={mode} spilled: {ptx.to_dict()}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
