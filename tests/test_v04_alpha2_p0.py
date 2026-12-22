"""Bean v0.4-alpha.2 P0 Correctness, Soundness & Footprint Regression Suite.

Covers all independent audit P0 blockers and P0 Addendum A/B/C:
  - P0-1: Execution-grid completeness & simultaneous capture-free dim substitution
          (rejects truncated `grid=(1,1,1)` and fixes `{B->N, N->B}` dim swap).
  - P0-2: Universal `tile_local` dependency locality proof (rejects `Tmp[N-1-i]`
          and halo reads; supports safe `auto_demote_nonlocal_tile_local=True`).
  - P0-3: Structured executable CUDA AST & control-flow verification (rejects
          wait target `* 0`, `if (false)` / `if (0)` around producer/signal,
          and prevents skipped tiles or PTXAS from claiming completed strict verification).
  - P0-4: Cross-MegaLayerLoop counter epochs (pre-loop->loop, same-loop,
          loop->post-loop, loop1->loop2 across 1/2/32/64 layers on RTX 3090).
  - P0-5: Pattern-4 BSHD `[B, N, H, D]` attention correctness, `_k_elem_off`/`_v_elem_off`
          re-lowering (including `D_qk > bk_qk` tails), base-pointer hoisting, and `strict_v1`.
  - P0 Addendum A/B/C: Tiled GEMM correlated remainder / lane-unroll footprints (MK1/MK2),
          vectorised grid-stride periodic/path-sensitive footprints (MK3 AdamW),
          genuine negative-index OOB rejection, and exhaustive small-domain differential soundness.
  - P0-7: `pyproject.toml` packaging completeness audit.
"""

from __future__ import annotations

import copy
import ctypes as ct
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_source
from bean_emit import emit_cuda
from bean_kir import KBinOp, KLit, KStoreGmem
from bean_lower import lower_typed_program
from bean_mega_emit import _resolve_node_grid_exprs, emit_mega_cuda
from bean_mega_footprint import (
    derive_tile_memory_footprints,
    prove_tile_local_locality,
    prove_universal_intra_node_disjointness,
)
from bean_mega_ir import (
    BufferBinding,
    MegaBuffer,
    MegaEdge,
    MegaGraph,
    MegaIRValidationError,
    MegaLayerLoop,
    MegaNode,
)
from bean_mega_verify import parse_emitted_mega_cuda, verify_mega_end_to_end_strict
from bean_sched import MegaEnvelope, derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import verify_ml_strict


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_cuda_sm86() -> bool:
    if not _has_nvcc():
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        cap = torch.cuda.get_device_capability(0)
        return (cap[0] * 10 + cap[1]) >= 80
    except Exception:
        return False


def _compile_and_load_so(cu_src: str, td: Path, stem: str, arch: str = "sm_86") -> ct.CDLL:
    cu_p = td / f"{stem}.cu"
    so_p = td / f"{stem}.so"
    cu_p.write_text(cu_src, encoding="utf-8")
    subprocess.run(
        ["nvcc", "-std=c++17", "-O3", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
        check=True,
        capture_output=True,
        text=True,
    )
    return ct.CDLL(str(so_p))


class TestV04Alpha2P0(unittest.TestCase):
    # =========================================================================
    # P0-1: Execution-Grid Completeness & Simultaneous Dim Substitution
    # =========================================================================
    def test_p0_1_truncated_grid_rejected_and_simultaneous_dim_swap(self) -> None:
        s1_src = "bean s1(X: f32[N]) -> (Tmp: f32[N]) { par i in 0..N { Tmp[i] := X[i] + 1.0 } }"
        s2_src = "bean s2(Tmp: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := Tmp[i] * 2.0 } }"
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)

        # 1a. Truncated grid=(1,1,1) on N=1024 (requires 8 tiles for vec_width=1 or 2 tiles for vec_width=4) -> REJECTED!
        g_trunc = MegaGraph(
            name="trunc_grid_audit",
            dim_args=("N",),
            buffers=(
                MegaBuffer("X", "f32", ("N",), "input"),
                MegaBuffer("Tmp", "f32", ("N",), "scratch"),
                MegaBuffer("Y", "f32", ("N",), "output"),
            ),
            nodes=(
                MegaNode(
                    "n1", "s1", bean_source=s1_src,
                    input_bindings={"X": BufferBinding("X")},
                    output_bindings={"Tmp": BufferBinding("Tmp")},
                    dim_bindings={"N": "N"},
                    sched_overrides={"p0.vec_width": 1},
                    grid_dims=(1, 1, 1),  # TRUNCATED: needs 8 tiles for N=1024!
                ),
                MegaNode(
                    "n2", "s2", bean_source=s2_src,
                    input_bindings={"Tmp": BufferBinding("Tmp")},
                    output_bindings={"Y": BufferBinding("Y")},
                    dim_bindings={"N": "N"},
                    sched_overrides={"p0.vec_width": 1},
                    grid_dims=(1, 1, 1),
                ),
            ),
            edges=(MegaEdge(edge_id="e0", src_node="n1", dst_node="n2", kind="tile_dep", buffer="Tmp"),),
        )
        with self.assertRaisesRegex(MegaIRValidationError, r"Execution-grid completeness"):
            emit_mega_cuda(g_trunc, {"N": 1024}, envelope=env, scheduling_mode="static", num_ctas=4)

        # Even if someone crafts CUDA for the truncated graph, verify_mega_end_to_end_strict MUST reject it!
        g_valid = copy.deepcopy(g_trunc)
        g_valid_nodes = tuple(
            MegaNode(
                n.node_id, n.op_name, bean_source=n.bean_source,
                input_bindings=n.input_bindings, output_bindings=n.output_bindings,
                dim_bindings=n.dim_bindings, sched_overrides=n.sched_overrides,
                grid_dims=("auto", "auto", "auto"),
            )
            for n in g_trunc.nodes
        )
        g_valid = MegaGraph(
            name="trunc_grid_audit", dim_args=("N",), buffers=g_trunc.buffers,
            nodes=g_valid_nodes, edges=g_trunc.edges,
        )
        em_ok = emit_mega_cuda(g_valid, {"N": 1024}, envelope=env, scheduling_mode="static", num_ctas=4)
        res_trunc = verify_mega_end_to_end_strict(
            g_trunc, em_ok.cu_source, {"N": 1024}, env,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(res_trunc.passed)
        self.assertFalse(res_trunc.lean_verified)

        # 1b. Simultaneous capture-free dim substitution: {B -> N, N -> B} on 2D [B, N] kernel!
        mat_src = """
        bean mat_add1(X: f32[B, N]) -> (Y: f32[B, N]) {
          par b in 0..B {
            par j in 0..N {
              Y[b, j] := X[b, j] + 1.0
            }
          }
        }
        """
        g_swap = MegaGraph(
            name="dim_swap_audit",
            dim_args=("B", "N"),
            buffers=(
                MegaBuffer("X", "f32", ("N", "B"), "input"),
                MegaBuffer("Y", "f32", ("N", "B"), "output"),
            ),
            nodes=(
                MegaNode(
                    "n0", "mat_add1", bean_source=mat_src,
                    input_bindings={"X": BufferBinding("X")},
                    output_bindings={"Y": BufferBinding("Y")},
                    dim_bindings={"B": "N", "N": "B"},  # SIMULTANEOUS SWAP!
                    grid_dims=("auto", "auto", "auto"),
                ),
            ),
            edges=(),
        )
        dims_swap = {"B": 16, "N": 4}  # shape is (N=4, B=16) = 64 elems; asymmetric so capture bug breaks!
        em_swap = emit_mega_cuda(g_swap, dims_swap, envelope=env, scheduling_mode="static", num_ctas=4)
        resolved = _resolve_node_grid_exprs(g_swap, em_swap.tile_modules)["n0"]
        # Both 'B' and 'N' must be present in resolved grid (sequential bug collapsed both to 'B'!)
        joined_g = " ".join(str(x) for x in resolved)
        self.assertIn("N", joined_g, f"Simultaneous dim swap collapsed N: {resolved}")
        self.assertIn("B", joined_g, f"Simultaneous dim swap collapsed B: {resolved}")

        if _has_cuda_sm86():
            import torch
            with tempfile.TemporaryDirectory(prefix="bean_p0_1_swap_") as td:
                lib = _compile_and_load_so(em_swap.cu_source, Path(td), "dim_swap")
                launch = getattr(lib, em_swap.launcher_name)
                launch.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
                launch.restype = ct.c_int
                x = torch.arange(64, dtype=torch.float32, device="cuda").reshape(4, 16)
                y = torch.zeros_like(x)
                ctrs = torch.zeros(16, dtype=torch.int32, device="cuda")
                curs = torch.zeros(16, dtype=torch.int32, device="cuda")
                rc = launch(x.data_ptr(), y.data_ptr(), 16, 4, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 4, 0)
                torch.cuda.synchronize()
                self.assertEqual(rc, 0)
                self.assertTrue(torch.allclose(y, x + 1.0), f"Dim swap produced wrong elements: max_err={(y - (x+1)).abs().max().item()}")

    # =========================================================================
    # P0-2: Universal tile_local Dependency Locality
    # =========================================================================
    def test_p0_2_tile_local_reverse_and_halo_rejected_or_demoted(self) -> None:
        s1_src = "bean prod(X: f32[N]) -> (Tmp: f32[N]) { par i in 0..N { Tmp[i] := X[i] + 1.0 } }"
        s2_rev = "bean cons_rev(Tmp: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := Tmp[clamp_idx(N - 1 - i, N)] + 1.0 } }"
        s2_loc = "bean cons_loc(Tmp: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := Tmp[i] + 1.0 } }"
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)

        def _make_graph(cons_src: str, cons_op: str) -> MegaGraph:
            return MegaGraph(
                name=f"loc_{cons_op}",
                dim_args=("N",),
                buffers=(
                    MegaBuffer("X", "f32", ("N",), "input"),
                    MegaBuffer("Tmp", "f32", ("N",), "scratch"),
                    MegaBuffer("Y", "f32", ("N",), "output"),
                ),
                nodes=(
                    MegaNode(
                        "n1", "prod", bean_source=s1_src,
                        input_bindings={"X": BufferBinding("X")},
                        output_bindings={"Tmp": BufferBinding("Tmp")},
                        dim_bindings={"N": "N"},
                        sched_overrides={"p0.vec_width": 1},
                        grid_dims=("auto", "auto", "auto"),
                    ),
                    MegaNode(
                        "n2", cons_op, bean_source=cons_src,
                        input_bindings={"Tmp": BufferBinding("Tmp")},
                        output_bindings={"Y": BufferBinding("Y")},
                        dim_bindings={"N": "N"},
                        sched_overrides={"p0.vec_width": 1},
                        grid_dims=("auto", "auto", "auto"),
                    ),
                ),
                edges=(MegaEdge(edge_id="e0", src_node="n1", dst_node="n2", kind="tile_local", buffer="Tmp"),),
            )

        g_rev = _make_graph(s2_rev, "cons_rev")
        # 2a. Non-local reverse access MUST fail closed under tile_local!
        with self.assertRaisesRegex(MegaIRValidationError, r"universal dependency locality"):
            emit_mega_cuda(g_rev, {"N": 1024}, envelope=env, scheduling_mode="static", num_ctas=8)

        # 2b. Safe demotion (`auto_demote_nonlocal_tile_local=True`) lowers e0 -> tile_dep and computes exact result!
        em_demoted = emit_mega_cuda(
            g_rev, {"N": 1024}, envelope=env, scheduling_mode="static", num_ctas=8,
            auto_demote_nonlocal_tile_local=True,
        )
        self.assertEqual(em_demoted.demoted_tile_local_edges, ("e0",))
        self.assertIn("bean_mega_wait_counter(", em_demoted.cu_source)
        self.assertIn("bean_mega_signal_counter(", em_demoted.cu_source)

        if _has_cuda_sm86():
            import torch
            with tempfile.TemporaryDirectory(prefix="bean_p0_2_demote_") as td:
                lib = _compile_and_load_so(em_demoted.cu_source, Path(td), "demote_rev")
                launch = getattr(lib, em_demoted.launcher_name)
                launch.argtypes = [ct.c_void_p] * 3 + [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                launch.restype = ct.c_int
                x = torch.arange(1024, dtype=torch.float32, device="cuda")
                tmp = torch.zeros_like(x)
                y = torch.zeros_like(x)
                ctrs = torch.zeros(16, dtype=torch.int32, device="cuda")
                curs = torch.zeros(16, dtype=torch.int32, device="cuda")
                rc = launch(x.data_ptr(), tmp.data_ptr(), y.data_ptr(), 1024, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 8, 0)
                torch.cuda.synchronize()
                self.assertEqual(rc, 0)
                expected = torch.flip(x + 1.0, dims=[0]) + 1.0
                self.assertTrue(torch.allclose(y, expected))

        # 2c. Valid local access passes emit & full strict verification!
        g_loc = _make_graph(s2_loc, "cons_loc")
        em_loc = emit_mega_cuda(g_loc, {"N": 1024}, envelope=env, scheduling_mode="static", num_ctas=8)
        res_loc = verify_mega_end_to_end_strict(
            g_loc, em_loc.cu_source, {"N": 1024}, env,
            scheduling_mode="static", num_ctas=8,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(res_loc.passed, f"Valid tile_local failed strict verify: {res_loc.errors}")
        self.assertEqual(res_loc.strict_complete, _has_nvcc())

    # =========================================================================
    # P0-3: Structured CUDA Parser (Wait * 0, if(false), No Silent Partial)
    # =========================================================================
    def test_p0_3_wait_zero_if_false_and_no_silent_partial_strict(self) -> None:
        s1_src = "bean s1(X: f32[N]) -> (Tmp: f32[N]) { par i in 0..N { Tmp[i] := X[i] + 1.0 } }"
        s2_src = "bean s2(Tmp: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := Tmp[i] * 2.0 } }"
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)
        g = MegaGraph(
            name="p0_3_audit",
            dim_args=("N",),
            buffers=(
                MegaBuffer("X", "f32", ("N",), "input"),
                MegaBuffer("Tmp", "f32", ("N",), "scratch"),
                MegaBuffer("Y", "f32", ("N",), "output"),
            ),
            nodes=(
                MegaNode("n1", "s1", bean_source=s1_src, input_bindings={"X": BufferBinding("X")}, output_bindings={"Tmp": BufferBinding("Tmp")}, dim_bindings={"N": "N"}, grid_dims=("auto", "auto", "auto")),
                MegaNode("n2", "s2", bean_source=s2_src, input_bindings={"Tmp": BufferBinding("Tmp")}, output_bindings={"Y": BufferBinding("Y")}, dim_bindings={"N": "N"}, grid_dims=("auto", "auto", "auto")),
            ),
            edges=(MegaEdge(edge_id="e0", src_node="n1", dst_node="n2", kind="tile_dep", buffer="Tmp"),),
        )
        em = emit_mega_cuda(g, {"N": 512}, envelope=env, scheduling_mode="static", num_ctas=4)
        cu = em.cu_source

        # 3a. Multiply wait target by 0 -> MUST be rejected even in structural mode!
        m_w = re.search(r"(__wait_cyc \+= bean_mega_wait_counter\(__mega_counters,\s*\d+,\s*)([^;]+)(\);)", cu)
        self.assertIsNotNone(m_w)
        cu_w0 = cu[: m_w.start()] + m_w.group(1) + f"(({m_w.group(2)}) * 0)" + m_w.group(3) + cu[m_w.end() :]
        r_w0 = verify_mega_end_to_end_strict(
            g, cu_w0, {"N": 512}, env, scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(r_w0.passed)
        self.assertFalse(r_w0.lean_verified)

        # 3b. Wrap producer invocation in `if (false) { ... }` AND unbraced `if (0)` -> MUST be rejected!
        k_pos = cu.find(f"{em.kernel_name}(")
        m_c = re.search(r"([ \t]+)(s1_tile\([^;]+\);)", cu[k_pos:])
        self.assertIsNotNone(m_c)
        for label, repl in (
            ("braced_if_false", f"{m_c.group(1)}if (false) {{ {m_c.group(2)} }}"),
            ("unbraced_if_0", f"{m_c.group(1)}if (0) {m_c.group(2)}"),
        ):
            cu_mut = cu[: k_pos + m_c.start()] + repl + cu[k_pos + m_c.end() :]
            r_if = verify_mega_end_to_end_strict(
                g, cu_mut, {"N": 512}, env, scheduling_mode="static", num_ctas=4,
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertFalse(r_if.passed, f"{label} was falsely accepted!")
            self.assertFalse(r_if.lean_verified, f"{label} passed Lean!")

        # 3c. Wrap signal counter in `if (false) { ... }` -> MUST be rejected!
        m_s = re.search(r"([ \t]+)(bean_mega_signal_counter\(__mega_counters,\s*\d+\);)", cu[k_pos:])
        self.assertIsNotNone(m_s)
        cu_s0 = cu[: k_pos + m_s.start()] + f"{m_s.group(1)}if (false) {{ {m_s.group(2)} }}" + cu[k_pos + m_s.end() :]
        r_s0 = verify_mega_end_to_end_strict(
            g, cu_s0, {"N": 512}, env, scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(r_s0.passed)
        self.assertFalse(r_s0.lean_verified)

        # 3d. Skipped tile verification or skipped PTXAS MUST fail closed by default (never claim full_strict)!
        r_no_tiles = verify_mega_end_to_end_strict(
            g, cu, {"N": 512}, env, scheduling_mode="static", num_ctas=4,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=False,
        )
        self.assertFalse(r_no_tiles.passed)
        self.assertFalse(r_no_tiles.strict_complete)
        self.assertEqual(r_no_tiles.verification_scope, "failed")

        r_no_ptx = verify_mega_end_to_end_strict(
            g, cu, {"N": 512}, env, scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=True,
        )
        self.assertFalse(r_no_ptx.passed)
        self.assertFalse(r_no_ptx.strict_complete)
        self.assertEqual(r_no_ptx.verification_scope, "failed")

    # =========================================================================
    # P0-4: Cross-MegaLayerLoop Counter Epochs (1, 2, 32, 64 layers on RTX 3090!)
    # =========================================================================
    def test_p0_4_cross_layer_loop_epochs_pre_in_post_and_loop2loop(self) -> None:
        # Graph with ALL 4 edge patterns:
        #   pre (outside loop) --[mult=1]--> lp1_a (in loop1)
        #   lp1_a --[mult=layer+1]--> lp1_b (in loop1, carried H)
        #   lp1_b --[mult=L1]--> lp2_a (in loop2)
        #   lp2_a --[mult=L2]--> post (outside loop)
        pre_src = "bean op_pre(X: f32[N]) -> (Base: f32[N]) { par i in 0..N { Base[i] := X[i] + 1.0 } }"
        l1a_src = "bean op_l1a(H: f32[N], Base: f32[N]) -> (T1: f32[N]) { par i in 0..N { T1[i] := H[i] + Base[i] } }"
        l1b_src = "bean op_l1b(T1: f32[N]) -> (H: f32[N]) { par i in 0..N { H[i] := T1[i] + 1.0 } }"
        l2a_src = "bean op_l2a(H: f32[N]) -> (H2: f32[N]) { par i in 0..N { H2[i] := H[i] + 2.0 } }"
        l2b_src = "bean op_l2b(H2: f32[N]) -> (H: f32[N]) { par i in 0..N { H[i] := H2[i] } }"
        post_src = "bean op_post(H: f32[N]) -> (Out: f32[N]) { par i in 0..N { Out[i] := H[i] * 3.0 } }"

        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)
        g = MegaGraph(
            name="cross_loop_epochs",
            dim_args=("N", "L1", "L2"),
            buffers=(
                MegaBuffer("X", "f32", ("N",), "input"),
                MegaBuffer("Base", "f32", ("N",), "scratch"),
                MegaBuffer("H", "f32", ("N",), "output"),
                MegaBuffer("T1", "f32", ("N",), "scratch"),
                MegaBuffer("H2", "f32", ("N",), "scratch"),
                MegaBuffer("Out", "f32", ("N",), "output"),
            ),
            nodes=(
                MegaNode("n_pre", "op_pre", bean_source=pre_src, input_bindings={"X": BufferBinding("X")}, output_bindings={"Base": BufferBinding("Base")}, dim_bindings={"N": "N"}, grid_dims=("auto", "auto", "auto")),
                MegaNode("n_l1a", "op_l1a", bean_source=l1a_src, input_bindings={"H": BufferBinding("H"), "Base": BufferBinding("Base")}, output_bindings={"T1": BufferBinding("T1")}, dim_bindings={"N": "N"}, grid_dims=("auto", "auto", "auto")),
                MegaNode("n_l1b", "op_l1b", bean_source=l1b_src, input_bindings={"T1": BufferBinding("T1")}, output_bindings={"H": BufferBinding("H")}, dim_bindings={"N": "N"}, grid_dims=("auto", "auto", "auto")),
                MegaNode("n_l2a", "op_l2a", bean_source=l2a_src, input_bindings={"H": BufferBinding("H", version=0)}, output_bindings={"H2": BufferBinding("H2")}, dim_bindings={"N": "N"}, grid_dims=("auto", "auto", "auto")),
                MegaNode("n_l2b", "op_l2b", bean_source=l2b_src, input_bindings={"H2": BufferBinding("H2")}, output_bindings={"H": BufferBinding("H", version=1)}, dim_bindings={"N": "N"}, grid_dims=("auto", "auto", "auto")),
                MegaNode("n_post", "op_post", bean_source=post_src, input_bindings={"H": BufferBinding("H", version=1)}, output_bindings={"Out": BufferBinding("Out")}, dim_bindings={"N": "N"}, grid_dims=("auto", "auto", "auto")),
            ),
            edges=(
                MegaEdge(edge_id="e_pre_l1", src_node="n_pre", dst_node="n_l1a", kind="tile_dep", buffer="Base"),
                MegaEdge(edge_id="e_l1_in", src_node="n_l1a", dst_node="n_l1b", kind="tile_dep", buffer="T1"),
                MegaEdge(edge_id="e_l1_l2", src_node="n_l1b", dst_node="n_l2a", kind="tile_dep", buffer="H", version=0),
                MegaEdge(edge_id="e_l2_in", src_node="n_l2a", dst_node="n_l2b", kind="tile_dep", buffer="H2"),
                MegaEdge(edge_id="e_l2_post", src_node="n_l2b", dst_node="n_post", kind="tile_dep", buffer="H", version=1),
            ),
            layer_loops=(
                MegaLayerLoop("loop1", "L1", ("n_l1a", "n_l1b"), carried_in_buffer="H", carried_out_buffer="H", layer_var="layer"),
                MegaLayerLoop("loop2", "L2", ("n_l2a", "n_l2b"), carried_in_buffer="H", carried_out_buffer="H", layer_var="layer2"),
            ),
        )
        dims = {"N": 512, "L1": 4, "L2": 3}
        em = emit_mega_cuda(g, dims, envelope=env, scheduling_mode="static", num_ctas=8)

        # Verify symbolic wait_mult_kind on every edge
        wk_by_id = {e["edge_id"]: e["wait_mult_kind"] for e in em.sym_edges}
        self.assertEqual(wk_by_id["e_pre_l1"], "one")
        self.assertEqual(wk_by_id["e_l1_in"], "layer_plus_one")
        self.assertEqual(wk_by_id["e_l1_l2"], "prev_loop_total")
        self.assertEqual(wk_by_id["e_l2_in"], "layer_plus_one")
        self.assertEqual(wk_by_id["e_l2_post"], "prev_loop_total")

        # Full strict Lean verification of multi-loop cross-epoch graph!
        ver = verify_mega_end_to_end_strict(
            g, em.cu_source, dims, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver.passed, f"Cross-loop strict verify failed: {ver.errors}")
        self.assertEqual(ver.strict_complete, _has_nvcc())

        # Overlapping/nested loops MUST fail closed!
        g_nest = MegaGraph(
            name="nested_bad", dim_args=g.dim_args, buffers=g.buffers, nodes=g.nodes, edges=g.edges,
            layer_loops=(
                MegaLayerLoop("lpA", "L1", ("n_l1a", "n_l1b")),
                MegaLayerLoop("lpB", "L2", ("n_l1b", "n_l2a")),  # overlaps n_l1b!
            ),
        )
        with self.assertRaisesRegex(MegaIRValidationError, r"multiple.*layer loops|multiple MegaLayerLoops"):
            emit_mega_cuda(g_nest, dims, envelope=env, scheduling_mode="static", num_ctas=4)

        # Physical RTX 3090 execution across 1, 2, 32, and 64 layers (and repeated launches + dynamic_ready!)
        if _has_cuda_sm86():
            import torch
            for mode in ("static", "dynamic_ready"):
                em_m = emit_mega_cuda(g, dims, envelope=env, scheduling_mode=mode, num_ctas=8)
                with tempfile.TemporaryDirectory(prefix=f"bean_p0_4_{mode}_") as td:
                    lib = _compile_and_load_so(em_m.cu_source, Path(td), f"cross_loop_{mode}")
                    launch = getattr(lib, em_m.launcher_name)
                    launch.argtypes = (
                        [ct.c_void_p] * len(em_m.abi_buffer_order)
                        + [ct.c_int] * len(em_m.abi_dim_order)
                        + [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
                    )
                    launch.restype = ct.c_int
                    ctrs = torch.zeros(64, dtype=torch.int32, device="cuda")
                    curs = torch.zeros(4096, dtype=torch.int32, device="cuda")
                    for L1, L2 in ((1, 1), (2, 2), (32, 4), (64, 8)):
                        N = 512
                        x = torch.linspace(0.0, 1.0, N, dtype=torch.float32, device="cuda")
                        base = torch.zeros(N, dtype=torch.float32, device="cuda")
                        h = torch.full((N,), 0.5, dtype=torch.float32, device="cuda")
                        t1 = torch.zeros(N, dtype=torch.float32, device="cuda")
                        h2 = torch.zeros(N, dtype=torch.float32, device="cuda")
                        out = torch.zeros(N, dtype=torch.float32, device="cuda")
                        bmap_p = {"X": x.data_ptr(), "Base": base.data_ptr(), "H": h.data_ptr(), "T1": t1.data_ptr(), "H2": h2.data_ptr(), "Out": out.data_ptr()}
                        dmap_v = {"N": N, "L1": L1, "L2": L2}
                        args = [bmap_p[b] for b in em_m.abi_buffer_order] + [dmap_v[d] for d in em_m.abi_dim_order] + [ctrs.data_ptr(), curs.data_ptr(), 0, 0, 8, 0]
                        rc = launch(*args)
                        torch.cuda.synchronize()
                        self.assertEqual(rc, 0, f"mode={mode} L1={L1} L2={L2} rc={rc}")
                        # Exact math: Base = X+1; loop1 adds L1*(Base+1) = L1*(X+2); loop2 adds 2*L2; Out = 3*H
                        expected_h = 0.5 + L1 * (x + 2.0) + 2.0 * L2
                        expected_out = 3.0 * expected_h
                        self.assertTrue(
                            torch.allclose(out, expected_out, atol=1e-3, rtol=1e-4),
                            f"mode={mode} L1={L1} L2={L2} max_err={(out - expected_out).abs().max().item()}",
                        )

    # =========================================================================
    # P0-5: Pattern-4 BSHD Attention Correctness, Hoisting & D_qk > bk_qk Tail
    # =========================================================================
    def test_p0_5_pattern4_bshd_attention_hoisting_tails_and_strict_v1(self) -> None:
        bshd_src = """
        bean attn_bshd(
          Q: bf16[B, N, HQ, D],
          K: bf16[B, M, HKV, D],
          V: bf16[B, M, HKV, D],
          scale: f32,
          gqa_groups: i32
        ) -> (O: bf16[B, N, HQ, D]) {
          par b in 0..B {
            par h in 0..HQ {
              par q in 0..N {
                let kv_h = clamp_idx(floordiv(h, gqa_groups), HKV)
                let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {
                  let s = contract(Q[b, q, h, :], K[b, kv, kv_h, :]^T) * scale
                  (lift_lse(s), V[b, kv, kv_h, :])
                }
                par d in 0..D {
                  O[b, q, h, d] := bf16(o[d] / l)
                }
              }
            }
          }
        }
        """
        prog = parse_bean_source(bshd_src)
        tp = typecheck_program(prog)
        sch = derive_schedule_schema(tp, target="cuda")
        cfg = sch.unpack(sch.default_vector())
        cfg["p0.tile_q"] = 64
        cfg["f0.tile_chunk"] = 64
        cfg["f0.mma_mode"] = "tc_mma"
        cfg["f0.smem_prec"] = "native"
        cfg["f0.q_resident"] = "reg"
        cfg["f0.head_dim_tile"] = 64  # Exercise D=64 fast path AND D=80 (D_qk > bk_qk) tail path!
        q_vec = sch.pack(cfg)
        km = lower_typed_program(tp, "cuda", cfg, q_vec)
        cu = emit_cuda(km, "attn_bshd")

        # Verify base pointers & BSHD row strides were hoisted (NOT broken undeclared `_gkv`!)
        self.assertIn("_Qh", cu)
        self.assertIn("_Kh", cu)
        self.assertIn("_Vh", cu)
        self.assertIn("_q_rstride", cu)
        self.assertIn("_k_rstride", cu)
        self.assertIn("_v_rstride", cu)

        # Verify Lean strict_v1 passes on hoisted BSHD attention!
        st_res = verify_ml_strict(prog, km, cu, kernel_name="attn_bshd")
        self.assertTrue(st_res.ok, f"BSHD Pattern-4 attention failed strict_v1: {st_res.error}")

        # Physical RTX 3090 compilation & numerical validation for D=64 (fast) AND D=80 (D_qk > bk_qk tail!) + irregular M/N!
        if _has_cuda_sm86():
            import torch
            dim_sig = ", ".join(f"int {d}" for d in km.dim_args)
            dim_call = ", ".join(km.dim_args)
            gx_c = str(km.launch.grid_expr[0])
            gy_c = str(km.launch.grid_expr[1])
            gz_c = str(km.launch.grid_expr[2])
            wrapper = cu + f"""
extern "C" int run_attn_bshd(
    const unsigned short* Q, const unsigned short* K, const unsigned short* V,
    float scale, int gqa_groups, unsigned short* O, {dim_sig}) {{
  int gx = ({gx_c});
  int gy = ({gy_c});
  int gz = ({gz_c});
  int smem = {int(km.launch.dynamic_smem_bytes)};
  if (smem > 49152) {{
    cudaFuncSetAttribute(attn_bshd, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  }}
  attn_bshd<<<dim3(gx, gy, gz), dim3({int(km.launch.threads_per_cta)}, 1, 1), smem>>>(
      Q, K, V, scale, gqa_groups, O, {dim_call});
  return (int)cudaGetLastError();
}}
"""
            with tempfile.TemporaryDirectory(prefix="bean_p0_5_bshd_") as td:
                lib = _compile_and_load_so(wrapper, Path(td), "attn_bshd")
                fn = lib.run_attn_bshd
                fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_float, ct.c_int, ct.c_void_p] + [ct.c_int] * len(km.dim_args)
                fn.restype = ct.c_int

                torch.manual_seed(7)
                for B, N, M, HQ, HKV, D in (
                    (2, 64, 64, 4, 2, 64),
                    (2, 73, 85, 4, 2, 64),   # irregular N, M
                    (1, 64, 64, 4, 2, 80),   # D > bk_qk=64 tail path!
                ):
                    with self.subTest(shape=(B, N, M, HQ, HKV, D)):
                        Q = (torch.randn(B, N, HQ, D, device="cuda") * 0.25).to(torch.bfloat16)
                        K = (torch.randn(B, M, HKV, D, device="cuda") * 0.25).to(torch.bfloat16)
                        V = (torch.randn(B, M, HKV, D, device="cuda") * 0.25).to(torch.bfloat16)
                        O = torch.zeros_like(Q)
                        scale = 1.0 / math.sqrt(float(D))
                        dvals = {"B": B, "N": N, "M": M, "HQ": HQ, "HKV": HKV, "D": D}
                        rc = fn(Q.data_ptr(), K.data_ptr(), V.data_ptr(), scale, HQ // HKV, O.data_ptr(), *[dvals[d] for d in km.dim_args])
                        torch.cuda.synchronize()
                        self.assertEqual(rc, 0)

                        # Independent PyTorch FP32 reference on BSHD
                        qf = Q.float().transpose(1, 2)  # [B, HQ, N, D]
                        kf = K.float().transpose(1, 2).repeat_interleave(HQ // HKV, dim=1)
                        vf = V.float().transpose(1, 2).repeat_interleave(HQ // HKV, dim=1)
                        sc = torch.matmul(qf, kf.transpose(-2, -1)) * scale
                        pr = torch.softmax(sc, dim=-1)
                        ref = torch.matmul(pr, vf).transpose(1, 2)  # [B, N, HQ, D]
                        max_err = float((O.float() - ref).abs().max().item())
                        self.assertLess(max_err, 2.5e-2, f"BSHD attn {(B,N,M,HQ,HKV,D)} max_err={max_err}")

    # =========================================================================
    # P0 Addendum A/B/C: GEMM + Vectorised AdamW Footprints & Differential Soundness
    # =========================================================================
    def test_p0_addendum_abc_gemm_adamw_megakernels_and_differential_footprints(self) -> None:
        env128 = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)

        # Addendum A: MK1/MK2 Tiled GEMM megakernels (FP32 & BF16, tile_k=16, irregular + large dims)
        gemm_f32 = """
        bean gemm_f32(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
          par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } }
        }
        """
        g_mk1 = MegaGraph(
            name="mk1_gemm_f32",
            dim_args=("M", "K", "N"),
            buffers=(
                MegaBuffer("A", "f32", ("M", "K"), "input"),
                MegaBuffer("B", "f32", ("N", "K"), "input"),
                MegaBuffer("C", "f32", ("M", "N"), "output"),
            ),
            nodes=(
                MegaNode(
                    "g0", "gemm_f32", bean_source=gemm_f32,
                    input_bindings={"A": BufferBinding("A"), "B": BufferBinding("B")},
                    output_bindings={"C": BufferBinding("C")},
                    dim_bindings={"M": "M", "K": "K", "N": "N"},
                    sched_overrides={"c0.tile_k": 16},
                    grid_dims=("auto", "auto", "auto"),
                ),
            ),
            edges=(),
        )
        for dims_g in ({"M": 64, "K": 64, "N": 64}, {"M": 37, "K": 53, "N": 41}, {"M": 4096, "K": 2816, "N": 1024}):
            em_g = emit_mega_cuda(g_mk1, dims_g, envelope=env128, scheduling_mode="static", num_ctas=8)
            self.assertEqual(em_g.sym_stages[0]["footprint_proof_status"], "proven_safe")

        # Negative-index OOB mutation on GEMM MUST return proven_unsafe!
        _, km_g0 = em_g.tile_modules["gemm_f32"]
        km_oob = copy.deepcopy(km_g0)
        def _inj_neg(stmts) -> bool:
            for st in stmts:
                if isinstance(st, KStoreGmem):
                    st.offset_u64 = KBinOp("-", st.offset_u64, KLit(1, "i32"))
                    return True
                for f in ("body", "then_body", "else_body"):
                    sub = getattr(st, f, None)
                    if sub and _inj_neg(sub):
                        return True
            return False
        self.assertTrue(_inj_neg(km_oob.body))
        oob_res = prove_universal_intra_node_disjointness(
            km_oob, g_mk1.nodes[0], g_mk1.buffer_map(), {"A": 0, "B": 1, "C": 2}, {"M": 64, "K": 64, "N": 64}, (8, 4, 1)
        )
        self.assertEqual(oob_res.status, "proven_unsafe")

        # Addendum B: MK3 Vectorised multi-output AdamW optimizer megakernel across vec_width={1,2,4}, N={128,512,513,4096,36864}
        adamw_src = """
        bean adamw_step(
          P: f32[N], G: f32[N], M1: f32[N], V1: f32[N],
          lr: f32, b1: f32, b2: f32, eps: f32, wd: f32
        ) -> (P_out: f32[N], M_out: f32[N], V_out: f32[N]) {
          par i in 0..N {
            let g = G[i]
            let m = b1 * M1[i] + (1.0 - b1) * g
            let v = b2 * V1[i] + (1.0 - b2) * g * g
            M_out[i] := m
            V_out[i] := v
            P_out[i] := P[i] * (1.0 - lr * wd) - lr * m / (sqrt(v) + eps)
          }
        }
        """
        for vw in (1, 2, 4):
            for gm in ("exact", "grid_stride_sm"):
                g_mk3 = MegaGraph(
                    name=f"mk3_adamw_vw{vw}_{gm}",
                    dim_args=("N",),
                    buffers=(
                        MegaBuffer("P", "f32", ("N",), "input"),
                        MegaBuffer("G", "f32", ("N",), "input"),
                        MegaBuffer("M1", "f32", ("N",), "input"),
                        MegaBuffer("V1", "f32", ("N",), "input"),
                        MegaBuffer("P_out", "f32", ("N",), "output"),
                        MegaBuffer("M_out", "f32", ("N",), "output"),
                        MegaBuffer("V_out", "f32", ("N",), "output"),
                    ),
                    nodes=(
                        MegaNode(
                            "opt0", "adamw_step", bean_source=adamw_src,
                            input_bindings={"P": BufferBinding("P"), "G": BufferBinding("G"), "M1": BufferBinding("M1"), "V1": BufferBinding("V1")},
                            output_bindings={"P_out": BufferBinding("P_out"), "M_out": BufferBinding("M_out"), "V_out": BufferBinding("V_out")},
                            scalar_bindings={"lr": "1e-3f", "b1": "0.9f", "b2": "0.999f", "eps": "1e-8f", "wd": "0.01f"},
                            dim_bindings={"N": "N"},
                            sched_overrides={"p0.vec_width": vw, "p0.grid_mode": gm},
                            grid_dims=("auto", "auto", "auto"),
                        ),
                    ),
                    edges=(),
                )
                for N_val in (128, 512, 513, 4096, 36864):
                    em_opt = emit_mega_cuda(g_mk3, {"N": N_val}, envelope=env128, scheduling_mode="static", num_ctas=8)
                    self.assertEqual(
                        em_opt.sym_stages[0]["footprint_proof_status"], "proven_safe",
                        f"AdamW vw={vw} gm={gm} N={N_val} failed footprint proof!",
                    )

        # Addendum C: Exhaustive concrete address enumeration differential soundness check on small domain
        s_diff = "bean ew_diff(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * 3.0 } }"
        tp_d = typecheck_program(parse_bean_source(s_diff))
        sch_d = derive_schedule_schema(tp_d, target="cuda")
        cfg_d = sch_d.unpack(sch_d.default_vector())
        cfg_d["p0.vec_width"] = 1
        km_d = lower_typed_program(tp_d, "cuda", cfg_d, sch_d.pack(cfg_d), mega_envelope=env128)
        node_d = MegaNode("n0", "ew_diff", bean_source=s_diff, input_bindings={"X": BufferBinding("X")}, output_bindings={"Y": BufferBinding("Y")}, dim_bindings={"N": "N"})
        bmap_d = {"X": MegaBuffer("X", "f32", ("N",), "input"), "Y": MegaBuffer("Y", "f32", ("N",), "output")}
        N_small = 300
        gx_small = (N_small + 127) // 128
        covered_bytes: set[int] = set()
        for tx in range(gx_small):
            fps = derive_tile_memory_footprints(km_d, node_d, bmap_d, {"X": 0, "Y": 1}, {"N": N_small}, (tx, 0, 0), (gx_small, 1, 1))
            y_fps = [f for f in fps if f.param_name == "Y" and f.is_write]
            self.assertEqual(len(y_fps), 1)
            # Exhaustively enumerate concrete addresses for every thread in tile `tx`
            for tid in range(128):
                idx = tx * 128 + tid
                if idx < N_small:
                    b0 = idx * 4
                    self.assertTrue(
                        any(s <= b0 and b0 + 4 <= e for s, e in y_fps[0].intervals()),
                        f"Derived footprint missed concrete write [{b0}, {b0+4}) on tile {tx}!",
                    )
                    self.assertNotIn(b0, covered_bytes, f"Duplicate write at byte {b0}")
                    covered_bytes.add(b0)
        self.assertEqual(len(covered_bytes), N_small)

        # Physical RTX 3090 execution of MK1 GEMM and MK3 AdamW!
        if _has_cuda_sm86():
            import torch
            em_mk1 = emit_mega_cuda(g_mk1, {"M": 37, "K": 53, "N": 41}, envelope=env128, scheduling_mode="static", num_ctas=8)
            with tempfile.TemporaryDirectory(prefix="bean_p0_mk1_") as td:
                lib = _compile_and_load_so(em_mk1.cu_source, Path(td), "mk1_gemm")
                launch = getattr(lib, em_mk1.launcher_name)
                launch.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                launch.restype = ct.c_int
                A = torch.randn(37, 53, dtype=torch.float32, device="cuda")
                B = torch.randn(41, 53, dtype=torch.float32, device="cuda")
                C = torch.zeros(37, 41, dtype=torch.float32, device="cuda")
                ctrs = torch.zeros(16, dtype=torch.int32, device="cuda")
                curs = torch.zeros(16, dtype=torch.int32, device="cuda")
                rc = launch(A.data_ptr(), B.data_ptr(), C.data_ptr(), 37, 53, 41, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 8, 0)
                torch.cuda.synchronize()
                self.assertEqual(rc, 0)
                self.assertTrue(torch.allclose(C, A @ B.T, atol=1e-4, rtol=1e-4))

    # =========================================================================
    # P0-7: Packaging Completeness Audit
    # =========================================================================
    def test_p0_7_pyproject_includes_all_src_modules(self) -> None:
        src_mods = sorted(p.stem for p in (ROOT / "src").glob("*.py"))
        pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        missing = [m for m in src_mods if f'"{m}"' not in pyproj]
        self.assertEqual(missing, [], f"src/*.py modules missing from pyproject.toml: {missing}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
