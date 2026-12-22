"""Bean v0.4-alpha.2 P1-9 & P1-10 Megakernel Verification & Physical GPU Suite.

Covers:
  - P1-9: Genuine CTA-local SMEM/register-resident `tile_local` handoff:
      * Eligibility & legality analysis (P0-2 locality, scratch buffer, no cross-CTA consumers,
        KIR compatibility, constant-width affine tile-shifted slice, SMEM budget),
      * Multi-stage chains (`RMSNorm -> Scale+Bias`, 3-stage `Op1 -> Op2 -> Op3`) with
        disjoint 16B-aligned SMEM slices, GMEM shrinkage & `nullptr` elision,
      * Graceful GMEM fallback with exact reason on oversized slices, external/output buffers,
        cross-CTA fan-out consumers, and `handoff_mode="gmem"`, plus error on forced illegal `"smem"`,
      * Full end-to-end Lean 4 `Bean.Verified.MegaSound` + extracted-tile `strict_v1` verification
        and adversarial mutation rejections (dropped `__syncthreads()`, overflowed SMEM offset,
        corrupted SMEM-variant arithmetic),
      * Physical RTX 3090 numerical accuracy, latency comparison (SMEM vs GMEM), and
        `compute-sanitizer --tool memcheck`, `--tool racecheck`, and `--tool synccheck` (0 errors).
  - P1-10: Unified DAG-wide dependency-aware `dynamic_ready` queue & distinct `work_steal`:
      * Multi-branch Q/K/V Diamond DAG, Gate/Up MLP Diamond DAG, and 32-layer Llama decoder,
      * Distinct emitted CUDA structure (`__bean_ready_q` / `__bean_grp_cursor` vs
        `__bean_ws_deques` / `bean_mega_ws_pop_local` / `bean_mega_ws_steal_victim`),
      * Full end-to-end Lean 4 `Bean.Verified.MegaSound` (`sym_ready_queue_deadlock_free_and_complete`)
        and real-CUDA adversarial rejections (dropped `__threadfence()`, dropped `grp_done_deps`,
        corrupted `__rg_q_cap`, broken victim steal),
      * Physical RTX 3090 CTA sweep `num_ctas ∈ {1, 2, 8, 32, 82}` (including `num_ctas = 1`
        deadlock-freedom stress test), GPU `clock64()` telemetry proving true concurrent
        overlapping execution of parallel branches across CTAs, and
        `compute-sanitizer --tool memcheck`, `--tool racecheck`, and `--tool synccheck` (0 errors).
"""

from __future__ import annotations

import ctypes as ct
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

from bean_fuzz import run_real_cuda_mega_adversarial_suite
from bean_mega_emit import emit_mega_cuda
from bean_mega_ir import (
    BufferBinding,
    MegaBuffer,
    MegaEdge,
    MegaGraph,
    MegaIRValidationError,
    MegaNode,
)
from bean_mega_verify import verify_mega_end_to_end_strict
from bean_sched import MegaEnvelope
from mega_llama_decode import LINEAR_BEAN, RMSNORM_BEAN, SWIGLU_ELEM_BEAN, build_llama_decode_megagraph


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_rtx3090() -> bool:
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


def _compile_so(cu_src: str, td: Path, stem: str, arch: str = "sm_86") -> ct.CDLL:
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


def _run_compute_sanitizer_suite(exe_bin: Path, tools: tuple[str, ...] = ("memcheck", "racecheck", "synccheck")) -> dict[str, str]:
    """Run compute-sanitizer across memcheck, racecheck, and synccheck and assert 0 errors/hazards."""
    san = shutil.which("compute-sanitizer")
    if san is None:
        return {}
    outputs: dict[str, str] = {}
    for tool in tools:
        pr = subprocess.run(
            [san, "--tool", tool, str(exe_bin)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        out = (pr.stdout or "") + "\n" + (pr.stderr or "")
        outputs[tool] = out
        if pr.returncode != 0:
            raise AssertionError(f"compute-sanitizer --tool {tool} failed (rc={pr.returncode}):\n{out}")
        if tool == "racecheck":
            if "0 hazards" not in out and "0 errors" not in out:
                raise AssertionError(f"compute-sanitizer --tool racecheck reported hazards:\n{out}")
        else:
            if "0 errors" not in out:
                raise AssertionError(f"compute-sanitizer --tool {tool} reported errors:\n{out}")
    return outputs


class _TelemetryRec(ct.Structure):
    _fields_ = [
        ("start_cycle", ct.c_uint64),
        ("end_cycle", ct.c_uint64),
        ("wait_cycles", ct.c_uint64),
        ("task_id", ct.c_int32),
        ("node_idx", ct.c_int32),
        ("layer_idx", ct.c_int32),
        ("cta_id", ct.c_int32),
    ]


# ============================================================================
# Helper Graph Builders
# ============================================================================

ROW_SCALE_BIAS_BEAN = """
bean row_scale_bias(X: f32[B, D], S: f32[D], Bias: f32[D]) -> (Y: f32[B, D]) {
  par b in 0..B {
    let dummy = tile_fold d in 0..D using Sum { X[b, d] * 0.0 }
    par d in 0..D {
      Y[b, d] := (X[b, d] + dummy) * S[d] + Bias[d]
    }
  }
}
"""

EW1D_ADD1_BEAN = """
bean ew1d_add1(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N { Y[i] := X[i] + 1.0 }
}
"""

EW1D_MUL2_BEAN = """
bean ew1d_mul2(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N { Y[i] := X[i] * 2.0 + 0.25 }
}
"""

EW1D_SQ_BEAN = """
bean ew1d_sq(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N { Y[i] := X[i] * X[i] - 0.5 }
}
"""

COMBINE3_BEAN = """
bean combine3(Q: f32[B, D], K: f32[B, D], V: f32[B, D]) -> (Out: f32[B, D]) {
  par b in 0..B {
    par d in 0..D {
      Out[b, d] := Q[b, d] + 0.5 * K[b, d] - 0.25 * V[b, d]
    }
  }
}
"""


def _build_rmsnorm_scale_chain(
    *,
    name: str = "rmsnorm_scale_smem",
    handoff_mode: str = "auto",
    mid_kind: str = "scratch",
    add_cross_cta_consumer: bool = False,
) -> MegaGraph:
    bufs = [
        MegaBuffer("X", "f32", ("B", "D"), kind="input", owner="caller"),
        MegaBuffer("W_rms", "f32", ("D",), kind="weight", owner="caller"),
        MegaBuffer("X_norm", "f32", ("B", "D"), kind=mid_kind, owner="megakernel" if mid_kind == "scratch" else "caller"),
        MegaBuffer("S_w", "f32", ("D",), kind="weight", owner="caller"),
        MegaBuffer("Bias", "f32", ("D",), kind="weight", owner="caller"),
        MegaBuffer("Y", "f32", ("B", "D"), kind="output", owner="caller"),
    ]
    nodes = [
        MegaNode(
            "n_rms", "llama_rmsnorm", bean_source=RMSNORM_BEAN,
            input_bindings={"X": BufferBinding("X"), "W": BufferBinding("W_rms")},
            output_bindings={"Y": BufferBinding("X_norm", 1)},
            dim_bindings={"B": "B", "D": "D"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_scale", "row_scale_bias", bean_source=ROW_SCALE_BIAS_BEAN,
            input_bindings={"X": BufferBinding("X_norm", 1), "S": BufferBinding("S_w"), "Bias": BufferBinding("Bias")},
            output_bindings={"Y": BufferBinding("Y", 1)},
            dim_bindings={"B": "B", "D": "D"},
            grid_dims=("auto", "auto", "auto"),
        ),
    ]
    edges = [
        MegaEdge("e_rms_sc", "n_rms", "n_scale", "tile_local", "X_norm", 1, handoff_mode=handoff_mode),
    ]
    if add_cross_cta_consumer:
        bufs.append(MegaBuffer("Y_side", "f32", ("B", "D"), kind="output", owner="caller"))
        nodes.append(
            MegaNode(
                "n_side", "row_scale_bias", bean_source=ROW_SCALE_BIAS_BEAN,
                input_bindings={"X": BufferBinding("X_norm", 1), "S": BufferBinding("S_w"), "Bias": BufferBinding("Bias")},
                output_bindings={"Y": BufferBinding("Y_side", 1)},
                dim_bindings={"B": "B", "D": "D"},
                grid_dims=("auto", "auto", "auto"),
            )
        )
        edges.append(MegaEdge("e_rms_side", "n_rms", "n_side", "tile_dep", "X_norm", 1))
    g = MegaGraph(name=name, buffers=bufs, nodes=nodes, edges=edges, dim_args=("B", "D"))
    g.validate()
    return g


def _build_3stage_ew1d_chain(*, name: str = "ew1d_3stage_smem", handoff_mode: str = "auto") -> MegaGraph:
    bufs = [
        MegaBuffer("X", "f32", ("N",), kind="input", owner="caller"),
        MegaBuffer("T1", "f32", ("N",), kind="scratch", owner="megakernel"),
        MegaBuffer("T2", "f32", ("N",), kind="scratch", owner="megakernel"),
        MegaBuffer("Y", "f32", ("N",), kind="output", owner="caller"),
    ]
    nodes = [
        MegaNode(
            "n0", "ew1d_add1", bean_source=EW1D_ADD1_BEAN,
            input_bindings={"X": BufferBinding("X")}, output_bindings={"Y": BufferBinding("T1", 1)},
            dim_bindings={"N": "N"}, sched_overrides={"p0.vec_width": 1}, grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n1", "ew1d_mul2", bean_source=EW1D_MUL2_BEAN,
            input_bindings={"X": BufferBinding("T1", 1)}, output_bindings={"Y": BufferBinding("T2", 1)},
            dim_bindings={"N": "N"}, sched_overrides={"p0.vec_width": 1}, grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n2", "ew1d_sq", bean_source=EW1D_SQ_BEAN,
            input_bindings={"X": BufferBinding("T2", 1)}, output_bindings={"Y": BufferBinding("Y", 1)},
            dim_bindings={"N": "N"}, sched_overrides={"p0.vec_width": 1}, grid_dims=("auto", "auto", "auto"),
        ),
    ]
    edges = [
        MegaEdge("e01", "n0", "n1", "tile_local", "T1", 1, handoff_mode=handoff_mode),
        MegaEdge("e12", "n1", "n2", "tile_local", "T2", 1, handoff_mode=handoff_mode),
    ]
    g = MegaGraph(name=name, buffers=bufs, nodes=nodes, edges=edges, dim_args=("N",))
    g.validate()
    return g


def _build_qkv_diamond_dag(*, name: str = "qkv_diamond") -> MegaGraph:
    """Diamond DAG: RMSNorm -> parallel {Q_proj, K_proj, V_proj} -> Combine3."""
    bufs = [
        MegaBuffer("X", "f32", ("B", "D"), kind="input", owner="caller"),
        MegaBuffer("W_rms", "f32", ("D",), kind="weight", owner="caller"),
        MegaBuffer("X_norm", "f32", ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("W_q", "f32", ("D", "D"), kind="weight", owner="caller"),
        MegaBuffer("W_k", "f32", ("D", "D"), kind="weight", owner="caller"),
        MegaBuffer("W_v", "f32", ("D", "D"), kind="weight", owner="caller"),
        MegaBuffer("Q_out", "f32", ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("K_out", "f32", ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("V_out", "f32", ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("Y", "f32", ("B", "D"), kind="output", owner="caller"),
    ]
    nodes = [
        MegaNode(
            "n_rms", "llama_rmsnorm", bean_source=RMSNORM_BEAN,
            input_bindings={"X": BufferBinding("X"), "W": BufferBinding("W_rms")},
            output_bindings={"Y": BufferBinding("X_norm", 1)},
            dim_bindings={"B": "B", "D": "D"}, grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_q", "llama_linear", bean_source=LINEAR_BEAN,
            input_bindings={"X": BufferBinding("X_norm", 1), "W": BufferBinding("W_q")},
            output_bindings={"Y": BufferBinding("Q_out", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "D"},
            sched_overrides={"c0.skinny_gemv": 1}, grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_k", "llama_linear", bean_source=LINEAR_BEAN,
            input_bindings={"X": BufferBinding("X_norm", 1), "W": BufferBinding("W_k")},
            output_bindings={"Y": BufferBinding("K_out", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "D"},
            sched_overrides={"c0.skinny_gemv": 1}, grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_v", "llama_linear", bean_source=LINEAR_BEAN,
            input_bindings={"X": BufferBinding("X_norm", 1), "W": BufferBinding("W_v")},
            output_bindings={"Y": BufferBinding("V_out", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "D"},
            sched_overrides={"c0.skinny_gemv": 1}, grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_merge", "combine3", bean_source=COMBINE3_BEAN,
            input_bindings={"Q": BufferBinding("Q_out", 1), "K": BufferBinding("K_out", 1), "V": BufferBinding("V_out", 1)},
            output_bindings={"Out": BufferBinding("Y", 1)},
            dim_bindings={"B": "B", "D": "D"}, grid_dims=("auto", "auto", "auto"),
        ),
    ]
    edges = [
        MegaEdge("e_rq", "n_rms", "n_q", "tile_dep", "X_norm", 1),
        MegaEdge("e_rk", "n_rms", "n_k", "tile_dep", "X_norm", 1),
        MegaEdge("e_rv", "n_rms", "n_v", "tile_dep", "X_norm", 1),
        MegaEdge("e_qm", "n_q", "n_merge", "tile_dep", "Q_out", 1),
        MegaEdge("e_km", "n_k", "n_merge", "tile_dep", "K_out", 1),
        MegaEdge("e_vm", "n_v", "n_merge", "tile_dep", "V_out", 1),
    ]
    g = MegaGraph(name=name, buffers=bufs, nodes=nodes, edges=edges, dim_args=("B", "D"))
    g.validate()
    return g


def _build_gate_up_mlp_diamond(*, name: str = "gate_up_mlp_diamond") -> MegaGraph:
    """MLP Diamond DAG: RMSNorm -> parallel {Gate_proj, Up_proj} -> SwiGLU."""
    bufs = [
        MegaBuffer("X", "f32", ("B", "D"), kind="input", owner="caller"),
        MegaBuffer("W_rms", "f32", ("D",), kind="weight", owner="caller"),
        MegaBuffer("X_norm", "f32", ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("W_gate", "f32", ("I", "D"), kind="weight", owner="caller"),
        MegaBuffer("W_up", "f32", ("I", "D"), kind="weight", owner="caller"),
        MegaBuffer("Gate", "f32", ("B", "I"), kind="scratch", owner="megakernel"),
        MegaBuffer("Up", "f32", ("B", "I"), kind="scratch", owner="megakernel"),
        MegaBuffer("Out", "f32", ("B", "I"), kind="output", owner="caller"),
    ]
    nodes = [
        MegaNode(
            "n_rms", "llama_rmsnorm", bean_source=RMSNORM_BEAN,
            input_bindings={"X": BufferBinding("X"), "W": BufferBinding("W_rms")},
            output_bindings={"Y": BufferBinding("X_norm", 1)},
            dim_bindings={"B": "B", "D": "D"}, grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_gate", "llama_linear", bean_source=LINEAR_BEAN,
            input_bindings={"X": BufferBinding("X_norm", 1), "W": BufferBinding("W_gate")},
            output_bindings={"Y": BufferBinding("Gate", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "I"},
            sched_overrides={"c0.skinny_gemv": 1}, grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_up", "llama_linear", bean_source=LINEAR_BEAN,
            input_bindings={"X": BufferBinding("X_norm", 1), "W": BufferBinding("W_up")},
            output_bindings={"Y": BufferBinding("Up", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "I"},
            sched_overrides={"c0.skinny_gemv": 1}, grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_swiglu", "llama_swiglu_mul", bean_source=SWIGLU_ELEM_BEAN,
            input_bindings={"Gate": BufferBinding("Gate", 1), "Up": BufferBinding("Up", 1)},
            output_bindings={"Out": BufferBinding("Out", 1)},
            dim_bindings={"B": "B", "I": "I"}, grid_dims=("auto", "auto", "auto"),
        ),
    ]
    edges = [
        MegaEdge("e_rg", "n_rms", "n_gate", "tile_dep", "X_norm", 1),
        MegaEdge("e_ru", "n_rms", "n_up", "tile_dep", "X_norm", 1),
        MegaEdge("e_gs", "n_gate", "n_swiglu", "tile_dep", "Gate", 1),
        MegaEdge("e_us", "n_up", "n_swiglu", "tile_dep", "Up", 1),
    ]
    g = MegaGraph(name=name, buffers=bufs, nodes=nodes, edges=edges, dim_args=("B", "D", "I"))
    g.validate()
    return g


class TestV04Alpha2P1Mega(unittest.TestCase):
    # =========================================================================
    # P1-9 Test 1: Eligibility, Multi-Hop Disjoint Slices, Fallbacks, Lean & Adversarial
    # =========================================================================
    def test_p1_9_smem_handoff_eligibility_fallbacks_strict_lean_and_adversarial(self) -> None:
        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)

        # 1a. Eligible RMSNorm -> Scale+Bias chain (tile_smem > 0 + vec4 stores + SMEM handoff!)
        g_rms = _build_rmsnorm_scale_chain()
        dims_rms = {"B": 8, "D": 256}
        em_rms = emit_mega_cuda(g_rms, dims_rms, envelope=env, scheduling_mode="static", num_ctas=8)
        hp = em_rms.tile_local_handoff_plan["e_rms_sc"]
        self.assertTrue(hp["smem_handoff"], f"Expected SMEM handoff active: {hp}")
        self.assertGreaterEqual(hp["smem_slice_offset"], em_rms.max_tile_smem_bytes)
        self.assertEqual(hp["smem_slice_offset"] % 16, 0)
        self.assertEqual(hp["smem_slice_bytes"], 256 * 4)
        self.assertEqual(em_rms.smem_elided_buffers, ("X_norm",))
        self.assertEqual(em_rms.total_gmem_bytes_saved, 8 * 256 * 4)
        self.assertIn("llama_rmsnorm__smem_Y_tile", em_rms.cu_source)
        self.assertIn("row_scale_bias__smem_X_tile", em_rms.cu_source)

        # Strict end-to-end Lean verification on RMSNorm -> Scale+Bias SMEM handoff!
        ver_rms = verify_mega_end_to_end_strict(
            g_rms, em_rms.cu_source, dims_rms, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_rms.passed, f"RMSNorm SMEM handoff failed strict verify: {ver_rms.errors}")
        self.assertEqual(ver_rms.strict_complete, _has_nvcc())
        self.assertTrue(ver_rms.lean_verified)
        self.assertTrue(ver_rms.axioms_clean)

        # 1b. 3-stage chain with TWO simultaneously live disjoint SMEM slices inside ONE fusion group!
        g_3s = _build_3stage_ew1d_chain()
        dims_3s = {"N": 2048}
        em_3s = emit_mega_cuda(g_3s, dims_3s, envelope=env, scheduling_mode="static", num_ctas=8)
        hp01 = em_3s.tile_local_handoff_plan["e01"]
        hp12 = em_3s.tile_local_handoff_plan["e12"]
        self.assertTrue(hp01["smem_handoff"] and hp12["smem_handoff"])
        # Verify disjointness in SMEM!
        self.assertLessEqual(hp01["smem_slice_offset"] + hp01["smem_slice_bytes"], hp12["smem_slice_offset"])
        self.assertEqual(em_3s.smem_elided_buffers, ("T1", "T2"))
        self.assertEqual(em_3s.total_gmem_bytes_saved, 2 * 2048 * 4)

        ver_3s = verify_mega_end_to_end_strict(
            g_3s, em_3s.cu_source, dims_3s, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_3s.passed, f"3-stage SMEM handoff failed strict verify: {ver_3s.errors}")
        self.assertTrue(ver_3s.lean_verified)

        # 1c. Adversarial P1-9 mutations MUST be rejected by BOTH parser AND Lean!
        # Mutation 1: Remove __syncthreads() between producer & consumer SMEM handoff
        m_bar = re.search(r"(llama_rmsnorm__smem_Y_tile\([^;]+\);\s*\n\s*)(__syncthreads\(\);)", em_rms.cu_source)
        self.assertIsNotNone(m_bar)
        cu_no_bar = em_rms.cu_source[: m_bar.start(2)] + "/* dropped */" + em_rms.cu_source[m_bar.end(2) :]
        r_nobar = verify_mega_end_to_end_strict(
            g_rms, cu_no_bar, dims_rms, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(r_nobar.passed)
        self.assertFalse(r_nobar.lean_verified)

        # Mutation 2: Overflow SMEM offset (`__bean_mega_smem + 999999`)
        cu_ovf = re.sub(r"(__bean_mega_smem\s*\+\s*)(\d+)", r"\g<1>999999", em_rms.cu_source, count=1)
        r_ovf = verify_mega_end_to_end_strict(
            g_rms, cu_ovf, dims_rms, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(r_ovf.passed)
        self.assertFalse(r_ovf.lean_verified)

        # Mutation 3: Corrupt arithmetic inside extracted SMEM-handoff variant `ew1d_add1__smem_Y_tile`
        idx_v = em_3s.cu_source.find("void ew1d_add1__smem_Y_tile(")
        idx_eq = em_3s.cu_source.find("] = ", idx_v)
        idx_semi = em_3s.cu_source.find(";", idx_eq)
        cu_bad_arith = em_3s.cu_source[: idx_eq + 4] + "0.0f" + em_3s.cu_source[idx_semi:]
        r_arith = verify_mega_end_to_end_strict(
            g_3s, cu_bad_arith, dims_3s, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=False, verify_tiles_strict_v1=True, allow_partial=True,
        )
        self.assertFalse(r_arith.passed)
        self.assertFalse(r_arith.per_tile_strict_v1["ew1d_add1"])

        # 1d. Graceful GMEM fallback cases with exact fallback reasons!
        # Oversized slice: D=2048 -> 8192 B > 4096 B max_smem_bytes envelope
        env_small_smem = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=4096)
        em_ovsz = emit_mega_cuda(g_rms, {"B": 4, "D": 2048}, envelope=env_small_smem, scheduling_mode="static", num_ctas=4)
        self.assertFalse(em_ovsz.tile_local_handoff_plan["e_rms_sc"]["smem_handoff"])
        self.assertEqual(em_ovsz.tile_local_handoff_plan["e_rms_sc"]["fallback_reason"], "exceeds_max_smem_bytes")
        self.assertEqual(em_ovsz.smem_elided_buffers, ())

        # External output buffer -> fallback
        g_ext = _build_rmsnorm_scale_chain(name="rms_ext_out", mid_kind="output")
        em_ext = emit_mega_cuda(g_ext, dims_rms, envelope=env, scheduling_mode="static", num_ctas=4)
        self.assertFalse(em_ext.tile_local_handoff_plan["e_rms_sc"]["smem_handoff"])
        self.assertEqual(em_ext.tile_local_handoff_plan["e_rms_sc"]["fallback_reason"], "non_scratch_buffer_kind:output")

        # Cross-CTA consumer reading same buffer -> fallback
        g_xcta = _build_rmsnorm_scale_chain(name="rms_xcta_cons", add_cross_cta_consumer=True)
        em_xcta = emit_mega_cuda(g_xcta, dims_rms, envelope=env, scheduling_mode="static", num_ctas=4)
        self.assertFalse(em_xcta.tile_local_handoff_plan["e_rms_sc"]["smem_handoff"])
        self.assertEqual(em_xcta.tile_local_handoff_plan["e_rms_sc"]["fallback_reason"], "external_or_cross_cta_consumer")

        # Explicit handoff_mode="gmem" -> fallback
        g_gmem = _build_rmsnorm_scale_chain(name="rms_force_gmem", handoff_mode="gmem")
        em_gmem = emit_mega_cuda(g_gmem, dims_rms, envelope=env, scheduling_mode="static", num_ctas=4)
        self.assertFalse(em_gmem.tile_local_handoff_plan["e_rms_sc"]["smem_handoff"])
        self.assertEqual(em_gmem.tile_local_handoff_plan["e_rms_sc"]["fallback_reason"], "forced_gmem")

        # Forced handoff_mode="smem" on oversized slice -> MUST raise MegaIRValidationError!
        g_force_bad = _build_rmsnorm_scale_chain(name="rms_force_smem_bad", handoff_mode="smem")
        with self.assertRaisesRegex(MegaIRValidationError, r"Forced SMEM handoff.*exceeds_max_smem_bytes"):
            emit_mega_cuda(g_force_bad, {"B": 4, "D": 2048}, envelope=env_small_smem, scheduling_mode="static", num_ctas=4)

    # =========================================================================
    # P1-9 Test 2: Physical RTX 3090 Accuracy, nullptr Elision, Sanitizers & Speedup
    # =========================================================================
    def test_p1_9_rtx3090_accuracy_nullptr_elision_sanitizers_and_speedup(self) -> None:
        if not _has_rtx3090():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        import torch

        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)

        # 2a. RMSNorm -> Scale+Bias with SMEM handoff (passing nullptr for elided X_norm!) vs GMEM vs PyTorch
        B, D = 256, 512
        dims_rms = {"B": B, "D": D}
        g_smem = _build_rmsnorm_scale_chain(name="rms_sc_smem_gpu", handoff_mode="auto")
        g_gmem = _build_rmsnorm_scale_chain(name="rms_sc_gmem_gpu", handoff_mode="gmem")
        em_smem = emit_mega_cuda(g_smem, dims_rms, envelope=env, scheduling_mode="static", num_ctas=32)
        em_gmem = emit_mega_cuda(g_gmem, dims_rms, envelope=env, scheduling_mode="static", num_ctas=32)
        self.assertTrue(em_smem.tile_local_handoff_plan["e_rms_sc"]["smem_handoff"])
        self.assertFalse(em_gmem.tile_local_handoff_plan["e_rms_sc"]["smem_handoff"])
        self.assertEqual(em_smem.smem_elided_buffers, ("X_norm",))
        self.assertGreater(em_smem.total_gmem_bytes_saved, 0)

        torch.manual_seed(17)
        X = torch.randn(B, D, dtype=torch.float32, device="cuda")
        W_rms = torch.randn(D, dtype=torch.float32, device="cuda") * 0.5 + 1.0
        S_w = torch.randn(D, dtype=torch.float32, device="cuda") * 0.5 + 1.0
        Bias = torch.randn(D, dtype=torch.float32, device="cuda") * 0.2
        ref_rms = X * torch.rsqrt((X * X).mean(dim=-1, keepdim=True) + 1e-6) * W_rms
        ref_y = ref_rms * S_w + Bias

        with tempfile.TemporaryDirectory(prefix="bean_p1_9_gpu_") as td:
            td_p = Path(td)
            lib_s = _compile_so(em_smem.cu_source, td_p, "rms_smem")
            lib_g = _compile_so(em_gmem.cu_source, td_p, "rms_gmem")
            fn_s = getattr(lib_s, em_smem.launcher_name)
            fn_g = getattr(lib_g, em_gmem.launcher_name)
            argtypes = [ct.c_void_p] * 6 + [ct.c_int, ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            fn_s.argtypes = argtypes; fn_s.restype = ct.c_int
            fn_g.argtypes = argtypes; fn_g.restype = ct.c_int

            Y_smem = torch.zeros_like(X)
            Y_gmem = torch.zeros_like(X)
            X_norm_gmem = torch.zeros_like(X)
            ctrs = torch.zeros(32, dtype=torch.int32, device="cuda")
            curs = torch.zeros(64, dtype=torch.int32, device="cuda")

            # Launch SMEM-handoff with nullptr (0) for X_norm (ZERO GMEM allocated for X_norm!)
            bmap_s = {"X": X.data_ptr(), "W_rms": W_rms.data_ptr(), "X_norm": 0, "S_w": S_w.data_ptr(), "Bias": Bias.data_ptr(), "Y": Y_smem.data_ptr()}
            bmap_g = dict(bmap_s, X_norm=X_norm_gmem.data_ptr(), Y=Y_gmem.data_ptr())
            args_s = [bmap_s[b] for b in em_smem.abi_buffer_order] + [B, D, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 32, 0]
            args_g = [bmap_g[b] for b in em_gmem.abi_buffer_order] + [B, D, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 32, 0]

            self.assertEqual(fn_s(*args_s), 0)
            self.assertEqual(fn_g(*args_g), 0)
            torch.cuda.synchronize()
            self.assertTrue(torch.allclose(Y_smem, ref_y, atol=1e-4, rtol=1e-4), f"max_err={(Y_smem - ref_y).abs().max().item()}")
            self.assertTrue(torch.allclose(Y_smem, Y_gmem, atol=1e-6, rtol=1e-6))

            # 2b. 3-stage chain bandwidth benchmark (SMEM handoff vs GMEM) on N=8388608 (32 MiB > RTX 3090 6 MiB L2)
            N_bench = 8388608
            g3_s = _build_3stage_ew1d_chain(name="ew3_smem_b", handoff_mode="auto")
            g3_g = _build_3stage_ew1d_chain(name="ew3_gmem_b", handoff_mode="gmem")
            em3_s = emit_mega_cuda(g3_s, {"N": N_bench}, envelope=env, scheduling_mode="static", num_ctas=82)
            em3_g = emit_mega_cuda(g3_g, {"N": N_bench}, envelope=env, scheduling_mode="static", num_ctas=82)
            self.assertEqual(em3_s.smem_elided_buffers, ("T1", "T2"))
            self.assertEqual(em3_s.total_gmem_bytes_saved, 2 * N_bench * 4)

            lib3_s = _compile_so(em3_s.cu_source, td_p, "ew3_s")
            lib3_g = _compile_so(em3_g.cu_source, td_p, "ew3_g")
            fn3_s = getattr(lib3_s, em3_s.launcher_name)
            fn3_g = getattr(lib3_g, em3_g.launcher_name)
            at3 = [ct.c_void_p] * 4 + [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            fn3_s.argtypes = at3; fn3_s.restype = ct.c_int
            fn3_g.argtypes = at3; fn3_g.restype = ct.c_int

            x3 = torch.randn(N_bench, dtype=torch.float32, device="cuda")
            t1_g = torch.zeros_like(x3)
            t2_g = torch.zeros_like(x3)
            y3_s = torch.zeros_like(x3)
            y3_g = torch.zeros_like(x3)
            ref3 = (((x3 + 1.0) * 2.0 + 0.25) ** 2) - 0.5

            # SMEM passes nullptr (0) for BOTH T1 and T2!
            args3_s = [x3.data_ptr(), 0, 0, y3_s.data_ptr(), N_bench, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 82, 0]
            args3_g = [x3.data_ptr(), t1_g.data_ptr(), t2_g.data_ptr(), y3_g.data_ptr(), N_bench, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 82, 0]
            self.assertEqual(fn3_s(*args3_s), 0)
            self.assertEqual(fn3_g(*args3_g), 0)
            torch.cuda.synchronize()
            self.assertTrue(torch.allclose(y3_s, ref3, atol=1e-4, rtol=1e-4))
            self.assertEqual(float((y3_s - y3_g).abs().max().item()), 0.0)

            def _bench_ms(fn, args, iters: int = 40) -> float:
                for _ in range(10):
                    assert fn(*args) == 0
                torch.cuda.synchronize()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(iters):
                    assert fn(*args) == 0
                e.record()
                torch.cuda.synchronize()
                return s.elapsed_time(e) / float(iters)

            ms_smem = _bench_ms(fn3_s, args3_s)
            ms_gmem = _bench_ms(fn3_g, args3_g)
            print(f"\n[P1-9 BENCHMARK] 3-stage chain N={N_bench}: SMEM={ms_smem:.4f} ms vs GMEM={ms_gmem:.4f} ms (speedup={ms_gmem / max(1e-6, ms_smem):.2f}x, saved={em3_s.total_gmem_bytes_saved} B)")
            self.assertLess(ms_smem, ms_gmem, f"Expected SMEM handoff faster than GMEM ({ms_smem:.4f} vs {ms_gmem:.4f} ms)")

            # 2c. Compute Sanitizer (memcheck, racecheck, synccheck) on RMSNorm->Scale SMEM handoff!
            san_cu = td_p / "san_p1_9.cu"
            san_bin = td_p / "san_p1_9_bin"
            san_cu.write_text(
                em_smem.cu_source + f"""
int main() {{
  int B = 16, D = 256;
  float *d_X, *d_W, *d_S, *d_Bias, *d_Y;
  unsigned int *d_cnt, *d_cur;
  cudaMalloc(&d_X, B * D * sizeof(float)); cudaMemset(d_X, 0, B * D * sizeof(float));
  cudaMalloc(&d_W, D * sizeof(float)); cudaMemset(d_W, 0, D * sizeof(float));
  cudaMalloc(&d_S, D * sizeof(float)); cudaMemset(d_S, 0, D * sizeof(float));
  cudaMalloc(&d_Bias, D * sizeof(float)); cudaMemset(d_Bias, 0, D * sizeof(float));
  cudaMalloc(&d_Y, B * D * sizeof(float)); cudaMemset(d_Y, 0, B * D * sizeof(float));
  cudaMalloc(&d_cnt, 32 * sizeof(unsigned int));
  cudaMalloc(&d_cur, 64 * sizeof(unsigned int));
  int rc = {em_smem.launcher_name}(d_X, d_W, nullptr, d_S, d_Bias, d_Y, B, D, d_cnt, d_cur, nullptr, 0, 8, nullptr);
  cudaDeviceSynchronize();
  cudaFree(d_X); cudaFree(d_W); cudaFree(d_S); cudaFree(d_Bias); cudaFree(d_Y);
  cudaFree(d_cnt); cudaFree(d_cur);
  return rc;
}}
""",
                encoding="utf-8",
            )
            subprocess.run(
                ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(san_cu), "-o", str(san_bin)],
                check=True, capture_output=True, text=True,
            )
            _run_compute_sanitizer_suite(san_bin, ("memcheck", "racecheck", "synccheck"))

    # =========================================================================
    # P1-10 Test 3: Distinct dynamic_ready & work_steal Structure, Lean & Adversarial
    # =========================================================================
    def test_p1_10_distinct_schedulers_strict_lean_and_adversarial(self) -> None:
        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)
        g_qkv = _build_qkv_diamond_dag()
        dims = {"B": 4, "D": 256}

        em_dyn = emit_mega_cuda(g_qkv, dims, envelope=env, scheduling_mode="dynamic_ready", num_ctas=8)
        em_ws = emit_mega_cuda(g_qkv, dims, envelope=env, scheduling_mode="work_steal", num_ctas=8)

        # Verify genuinely distinct CUDA scheduler structure!
        self.assertIn("__bean_ready_q", em_dyn.cu_source)
        self.assertIn("__bean_grp_cursor", em_dyn.cu_source)
        self.assertIn("__bean_grp_done_deps", em_dyn.cu_source)
        self.assertNotIn("bean_mega_ws_steal_victim", em_dyn.cu_source)

        self.assertIn("__bean_ws_deques", em_ws.cu_source)
        self.assertIn("bean_mega_ws_pop_local", em_ws.cu_source)
        self.assertIn("bean_mega_ws_steal_victim", em_ws.cu_source)
        self.assertIn("(__my_lane + __voff) % __ws_lanes", em_ws.cu_source)
        self.assertNotEqual(em_dyn.cu_sha256, em_ws.cu_sha256)

        # Verify DAG ready-queue metadata: Q, K, V all have n_rms (group 0) as sole pred -> unlocked simultaneously!
        assert em_dyn.ready_queue_spec is not None and em_ws.ready_queue_spec is not None
        self.assertEqual(em_dyn.ready_queue_spec["groups"][0]["succ_groups"], [1, 2, 3])
        self.assertEqual(em_dyn.ready_queue_spec["groups"][4]["init_in_degree"], 3)
        self.assertTrue(em_ws.ready_queue_spec["is_work_steal"])
        self.assertTrue(em_ws.ready_queue_spec["has_distinct_work_steal_loop"])

        # Full end-to-end Lean 4 strict verification on BOTH dynamic_ready and work_steal!
        for mode, em in (("dynamic_ready", em_dyn), ("work_steal", em_ws)):
            ver = verify_mega_end_to_end_strict(
                g_qkv, em.cu_source, dims, env, scheduling_mode=mode, num_ctas=8,
                run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
            )
            self.assertTrue(ver.passed, f"QKV diamond {mode} failed strict verify: {ver.errors}")
            self.assertEqual(ver.strict_complete, _has_nvcc())
            self.assertTrue(ver.lean_verified)
            self.assertTrue(ver.axioms_clean)

            # Real-CUDA adversarial mutation suite (dropped __threadfence(), dropped grp_done_deps, q_cap=0, broken victim steal)!
            suite = run_real_cuda_mega_adversarial_suite(g_qkv, dims, env, scheduling_mode=mode, num_ctas=8)
            self.assertTrue(suite["baseline_accepted"], f"{mode} baseline rejected: {suite['outcomes']}")
            self.assertEqual(suite["soundness_counterexamples"], 0, f"{mode} soundness CE: {suite['outcomes']}")
            self.assertAlmostEqual(suite["kill_rate"], 1.0, msg=f"{mode} kill rate < 1.0: {suite['outcomes']}")
            self.assertIn("p1_10_drop_rq_release_fence", suite["outcomes"])
            self.assertIn("p1_10_drop_grp_done_deps_publish", suite["outcomes"])
            self.assertIn("p1_10_corrupt_q_cap_zero", suite["outcomes"])
            if mode == "work_steal":
                self.assertIn("p1_10_break_work_steal_victim_claim", suite["outcomes"])

        # Also strictly verify 32-layer Llama decoder under BOTH dynamic_ready AND work_steal!
        dims_l = dict(B=2, D=256, NKV=64, HQ=4, HKV=1, HD=64, I=512, MAX_S=32, POS=3, SEQ_LEN=4, NUM_LAYERS=32)
        g_l = build_llama_decode_megagraph(num_layers=32, dtype="f32", use_layer_loop=True)
        for mode in ("dynamic_ready", "work_steal"):
            em_l = emit_mega_cuda(g_l, dims_l, envelope=env, scheduling_mode=mode, num_ctas=16)
            ver_l = verify_mega_end_to_end_strict(
                g_l, em_l.cu_source, dims_l, env, scheduling_mode=mode, num_ctas=16,
                run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
            )
            self.assertTrue(ver_l.passed, f"32L Llama {mode} failed strict verify: {ver_l.errors}")
            self.assertTrue(ver_l.lean_verified)

    # =========================================================================
    # P1-10 Test 4: Physical RTX 3090 CTA Sweep (1..82), Concurrent Telemetry & Sanitizers
    # =========================================================================
    def test_p1_10_rtx3090_concurrency_telemetry_cta_sweep_and_sanitizers(self) -> None:
        if not _has_rtx3090():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        import torch
        import torch.nn.functional as F

        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)

        # 4a. Multi-branch Q/K/V Diamond DAG across static, dynamic_ready, work_steal & num_ctas ∈ {1, 2, 8, 32, 82}!
        B, D = 8, 512
        dims = {"B": B, "D": D}
        g_qkv = _build_qkv_diamond_dag(name="qkv_diamond_gpu")

        torch.manual_seed(42)
        X = torch.randn(B, D, dtype=torch.float32, device="cuda") * 0.5
        W_rms = torch.randn(D, dtype=torch.float32, device="cuda") * 0.1 + 1.0
        W_q = torch.randn(D, D, dtype=torch.float32, device="cuda") * 0.1
        W_k = torch.randn(D, D, dtype=torch.float32, device="cuda") * 0.1
        W_v = torch.randn(D, D, dtype=torch.float32, device="cuda") * 0.1

        x_norm_ref = X * torch.rsqrt((X * X).mean(dim=-1, keepdim=True) + 1e-6) * W_rms
        q_ref = x_norm_ref @ W_q.T
        k_ref = x_norm_ref @ W_k.T
        v_ref = x_norm_ref @ W_v.T
        y_ref = q_ref + 0.5 * k_ref - 0.25 * v_ref

        with tempfile.TemporaryDirectory(prefix="bean_p1_10_gpu_") as td:
            td_p = Path(td)
            x_norm_b = torch.zeros(B, D, dtype=torch.float32, device="cuda")
            q_b = torch.zeros(B, D, dtype=torch.float32, device="cuda")
            k_b = torch.zeros(B, D, dtype=torch.float32, device="cuda")
            v_b = torch.zeros(B, D, dtype=torch.float32, device="cuda")
            y_b = torch.zeros(B, D, dtype=torch.float32, device="cuda")
            ctrs = torch.zeros(64, dtype=torch.int32, device="cuda")
            curs = torch.zeros(1024, dtype=torch.int32, device="cuda")

            for mode in ("static", "dynamic_ready", "work_steal"):
                em = emit_mega_cuda(g_qkv, dims, envelope=env, scheduling_mode=mode, num_ctas=32, enable_telemetry=True)
                lib = _compile_so(em.cu_source, td_p, f"qkv_{mode}")
                fn = getattr(lib, em.launcher_name)
                fn.argtypes = [ct.c_void_p] * len(em.abi_buffer_order) + [ct.c_int, ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                fn.restype = ct.c_int

                bptrs = {
                    "X": X.data_ptr(), "W_rms": W_rms.data_ptr(), "X_norm": x_norm_b.data_ptr(),
                    "W_q": W_q.data_ptr(), "W_k": W_k.data_ptr(), "W_v": W_v.data_ptr(),
                    "Q_out": q_b.data_ptr(), "K_out": k_b.data_ptr(), "V_out": v_b.data_ptr(), "Y": y_b.data_ptr(),
                }
                tel_buf = torch.zeros(em.total_tasks * 8, dtype=torch.int64, device="cuda")

                # Sweep num_ctas ∈ {1, 2, 8, 32, 82} (including num_ctas=1 deadlock-freedom stress!)
                for n_ctas in (1, 2, 8, 32, 82):
                    y_b.zero_()
                    tel_buf.zero_()
                    use_tel = 1 if (n_ctas == 32 and mode in ("dynamic_ready", "work_steal")) else 0
                    args = [bptrs[b] for b in em.abi_buffer_order] + [B, D, ctrs.data_ptr(), curs.data_ptr(), tel_buf.data_ptr() if use_tel else 0, use_tel, n_ctas, 0]
                    rc = fn(*args)
                    torch.cuda.synchronize()
                    self.assertEqual(rc, 0, f"QKV diamond mode={mode} num_ctas={n_ctas} rc={rc}")
                    max_err = float((y_b - y_ref).abs().max().item())
                    self.assertLess(max_err, 5e-4, f"QKV diamond mode={mode} num_ctas={n_ctas} max_err={max_err}")

                    # Verify concurrent overlapping execution of parallel branches Q (node 1), K (node 2), V (node 3)!
                    if use_tel:
                        raw = tel_buf.cpu().numpy().tobytes()
                        rec_sz = ct.sizeof(_TelemetryRec)
                        branch_recs = []
                        for i in range(em.total_tasks):
                            r = _TelemetryRec.from_buffer_copy(raw[i * rec_sz : (i + 1) * rec_sz])
                            if r.end_cycle > r.start_cycle and r.node_idx in (1, 2, 3):
                                branch_recs.append((r.node_idx, r.cta_id, r.start_cycle, r.end_cycle))
                        # Count pairs of DIFFERENT branches (e.g. Q vs K, Q vs V, K vs V) executing concurrently on DIFFERENT CTAs!
                        overlap_pairs = 0
                        for i in range(len(branch_recs)):
                            n1, c1, s1, e1 = branch_recs[i]
                            for j in range(i + 1, len(branch_recs)):
                                n2, c2, s2, e2 = branch_recs[j]
                                if n1 != n2 and c1 != c2 and max(s1, s2) < min(e1, e2):
                                    overlap_pairs += 1
                        print(f"\n[P1-10 TELEMETRY] mode={mode} num_ctas={n_ctas}: {len(branch_recs)} Q/K/V tiles, {overlap_pairs} concurrent cross-branch CTA overlaps")
                        self.assertGreater(
                            overlap_pairs, 0,
                            f"Expected concurrent overlapping execution of Q/K/V branches in {mode}!",
                        )

            # 4b. Gate/Up MLP Diamond DAG under dynamic_ready and work_steal
            g_mlp = _build_gate_up_mlp_diamond()
            B_m, D_m, I_m = 4, 256, 512
            dims_m = {"B": B_m, "D": D_m, "I": I_m}
            Xm = torch.randn(B_m, D_m, dtype=torch.float32, device="cuda") * 0.5
            Wrm = torch.ones(D_m, dtype=torch.float32, device="cuda")
            Wg = torch.randn(I_m, D_m, dtype=torch.float32, device="cuda") * 0.1
            Wu = torch.randn(I_m, D_m, dtype=torch.float32, device="cuda") * 0.1
            xn_m = Xm * torch.rsqrt((Xm * Xm).mean(dim=-1, keepdim=True) + 1e-6) * Wrm
            ref_m = F.silu(xn_m @ Wg.T) * (xn_m @ Wu.T)

            xnm_b = torch.zeros(B_m, D_m, dtype=torch.float32, device="cuda")
            gm_b = torch.zeros(B_m, I_m, dtype=torch.float32, device="cuda")
            um_b = torch.zeros(B_m, I_m, dtype=torch.float32, device="cuda")
            om_b = torch.zeros(B_m, I_m, dtype=torch.float32, device="cuda")
            for mode in ("dynamic_ready", "work_steal"):
                em_m = emit_mega_cuda(g_mlp, dims_m, envelope=env, scheduling_mode=mode, num_ctas=16)
                lib_m = _compile_so(em_m.cu_source, td_p, f"mlp_{mode}")
                fn_m = getattr(lib_m, em_m.launcher_name)
                fn_m.argtypes = [ct.c_void_p] * len(em_m.abi_buffer_order) + [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                fn_m.restype = ct.c_int
                bm_p = {"X": Xm.data_ptr(), "W_rms": Wrm.data_ptr(), "X_norm": xnm_b.data_ptr(),
                        "W_gate": Wg.data_ptr(), "W_up": Wu.data_ptr(), "Gate": gm_b.data_ptr(),
                        "Up": um_b.data_ptr(), "Out": om_b.data_ptr()}
                for nc in (1, 16):
                    om_b.zero_()
                    rc = fn_m(*([bm_p[b] for b in em_m.abi_buffer_order] + [B_m, D_m, I_m, ctrs.data_ptr(), curs.data_ptr(), 0, 0, nc, 0]))
                    torch.cuda.synchronize()
                    self.assertEqual(rc, 0)
                    self.assertLess(float((om_b - ref_m).abs().max().item()), 5e-4)

            # 4c. Compute Sanitizer (memcheck, racecheck, synccheck) on BOTH dynamic_ready AND work_steal!
            for mode in ("dynamic_ready", "work_steal"):
                em_san = emit_mega_cuda(g_qkv, {"B": 2, "D": 128}, envelope=env, scheduling_mode=mode, num_ctas=8)
                san_cu = td_p / f"san_p1_10_{mode}.cu"
                san_bin = td_p / f"san_p1_10_{mode}_bin"
                san_cu.write_text(
                    em_san.cu_source + f"""
int main() {{
  int B = 2, D = 128;
  float *X, *W_rms, *X_norm, *W_q, *W_k, *W_v, *Q_out, *K_out, *V_out, *Y;
  unsigned int *d_cnt, *d_cur;
  cudaMalloc(&X, B * D * sizeof(float)); cudaMemset(X, 0, B * D * sizeof(float));
  cudaMalloc(&W_rms, D * sizeof(float)); cudaMemset(W_rms, 0, D * sizeof(float));
  cudaMalloc(&X_norm, B * D * sizeof(float)); cudaMemset(X_norm, 0, B * D * sizeof(float));
  cudaMalloc(&W_q, D * D * sizeof(float)); cudaMemset(W_q, 0, D * D * sizeof(float));
  cudaMalloc(&W_k, D * D * sizeof(float)); cudaMemset(W_k, 0, D * D * sizeof(float));
  cudaMalloc(&W_v, D * D * sizeof(float)); cudaMemset(W_v, 0, D * D * sizeof(float));
  cudaMalloc(&Q_out, B * D * sizeof(float)); cudaMemset(Q_out, 0, B * D * sizeof(float));
  cudaMalloc(&K_out, B * D * sizeof(float)); cudaMemset(K_out, 0, B * D * sizeof(float));
  cudaMalloc(&V_out, B * D * sizeof(float)); cudaMemset(V_out, 0, B * D * sizeof(float));
  cudaMalloc(&Y, B * D * sizeof(float)); cudaMemset(Y, 0, B * D * sizeof(float));
  cudaMalloc(&d_cnt, 64 * sizeof(unsigned int));
  cudaMalloc(&d_cur, 1024 * sizeof(unsigned int));
  int rc = {em_san.launcher_name}(X, W_rms, X_norm, W_q, W_k, W_v, Q_out, K_out, V_out, Y, B, D, d_cnt, d_cur, nullptr, 0, 8, nullptr);
  cudaDeviceSynchronize();
  cudaFree(X); cudaFree(W_rms); cudaFree(X_norm); cudaFree(W_q); cudaFree(W_k); cudaFree(W_v);
  cudaFree(Q_out); cudaFree(K_out); cudaFree(V_out); cudaFree(Y);
  cudaFree(d_cnt); cudaFree(d_cur);
  return rc;
}}
""",
                    encoding="utf-8",
                )
                subprocess.run(
                    ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(san_cu), "-o", str(san_bin)],
                    check=True, capture_output=True, text=True,
                )
                _run_compute_sanitizer_suite(san_bin, ("memcheck", "racecheck", "synccheck"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
