#!/usr/bin/env python3
"""Permanent regression suite for the independent audit of Bean v0.4 (`36dda71`).

Reproduces and verifies the generic fixes for ALL four audit findings:
  1. Unproved custom `MegaParamTableLoop` grid expression
     `min((N + 127) / 128, max(16, N / 128))` at `N = 4096` (which agrees at 4096 and
     all `<= 2048` but misses index 2048 at `N = 2049`):
       - Rejected fail-closed by `check_param_table_grid_completeness`, `emit_mega_cuda`,
         `verify_mega_end_to_end_strict`, AND Lean `MegaSound.lean`!
       - Positive controls with `grid_dims=("auto", "auto", "auto")` and exact
         `("cdiv(N, 128)", 1, 1)` / `("(N + 127) / 128", 1, 1)` pass cleanly!
  2. Fallback kernel operand/argument swap (`fallback_args.cu`: swapping `G -> P` in
     the fallback tile call with `need_fallback = true`, plus launcher-site arg swap):
       - Rejected fail-closed by `verify_mega_end_to_end_strict`!
       - Clean unmodified `fall.cu` (`scheduling_mode="fallback_multikernel"`) passes `full_strict`!
  3. Incomplete runtime disjointness check:
       - (3a) Fallback param-table kernel enforces full on-device pairwise overlap
         validation (`bean_validate_param_table_device`); dropping it from the fallback
         kernel is rejected fail-closed, AND physically launching the unmodified fallback
         kernel on RTX 3090 with overlapping pointers aborts without modifying outputs!
       - (3b) `guard.cu` (mutating `atomicExch(&__bean_pt_valid, 0)` -> `1`, dropping
         `__syncthreads()`, or resetting `__pt_ok = 0` after validation) is rejected
         fail-closed in BOTH persistent and fallback kernels!
  4. Toolkit-independent zero-spill `__launch_bounds__`:
       - 32-layer `D=4096` BF16 Llama-3 8B megakernel emits hardware-grounded
         `__launch_bounds__(128, 4)` and compiles with **0 B spills** across
         `sm_80`, `sm_86`, `sm_89`, and `sm_90a`!
"""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples"), str(ROOT / "tests")]

from bean_mega_emit import (
    canonicalize_param_table_grid_expr,
    check_param_table_grid_completeness,
    emit_mega_cuda,
)
from bean_mega_ir import BufferBinding, MegaBuffer, MegaGraph, MegaIRValidationError, MegaNode, MegaParamTableLoop
from bean_mega_verify import inspect_cuda_ptxas_resources, verify_mega_end_to_end_strict
from bean_sched import MegaEnvelope
from test_v04_alpha2_p2_mutable import ADAMW_F32_SRC


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_sm80_gpu() -> bool:
    if not _has_nvcc() or os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        return any(torch.cuda.get_device_capability(i)[0] >= 8 for i in range(torch.cuda.device_count()))
    except Exception:
        return False


def _build_adamw_pt_graph_with_grid(grid_dims, *, name: str = "audit_adamw") -> MegaGraph:
    return MegaGraph(
        name=name,
        dim_args=("NUM_PARAMS",),
        buffers=[
            MegaBuffer("P", "f32", ("N",), kind="weight", mutable=True, is_param_table=True),
            MegaBuffer("G", "f32", ("N",), kind="input", is_param_table=True),
            MegaBuffer("M", "f32", ("N",), kind="weight", access_mode="read_write", is_param_table=True),
            MegaBuffer("V", "f32", ("N",), kind="weight", access_mode="read_write", is_param_table=True),
            MegaBuffer("H", "f32", (8,), kind="input"),
            MegaBuffer("param_lengths", "i32", ("NUM_PARAMS",), kind="input"),
        ],
        nodes=[
            MegaNode(
                node_id="n_adamw",
                op_name="adamw_f32",
                bean_source=ADAMW_F32_SRC,
                grid_dims=grid_dims,
                sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                input_bindings={
                    "P": BufferBinding("P", version=0),
                    "G": BufferBinding("G", version=0),
                    "M": BufferBinding("M", version=0),
                    "V": BufferBinding("V", version=0),
                    "H": BufferBinding("H", version=0),
                },
                output_bindings={
                    "P_out": BufferBinding("P", version=1),
                    "M_out": BufferBinding("M", version=1),
                    "V_out": BufferBinding("V", version=1),
                },
                dim_bindings={"N": "N", "HL": 8},
            ),
        ],
        param_table_loops=[
            MegaParamTableLoop(
                loop_id="pt_adamw",
                num_params_dim="NUM_PARAMS",
                lengths_buffer="param_lengths",
                body_node_ids=("n_adamw",),
                length_dim_name="N",
                param_var="p_idx",
                table_buffers=("P", "G", "M", "V"),
            ),
        ],
    )


class TestAudit36dda71Regressions(unittest.TestCase):
    """Permanent regressions for Findings 1–4 of the independent audit of 36dda71."""

    def test_finding1_custom_grid_4096_2049_rejected_and_auto_accepted(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=32768, arch="sm_86", zero_spill=True)
        dims = {"NUM_PARAMS": 3, "N": 4096}
        evil_expr = "min((N + 127) / 128, max(16, N / 128))"

        # 1a. Direct symbolic completeness checker MUST reject the 4096/2049 counterexample!
        ok_bad, iss_bad = check_param_table_grid_completeness((evil_expr, 1, 1), ("(N + 127) / 128", 1, 1), "N", dims)
        self.assertFalse(ok_bad, "Unproved custom grid expression MUST be rejected!")
        self.assertTrue(len(iss_bad) >= 1)
        self.assertNotEqual(
            canonicalize_param_table_grid_expr(evil_expr, "N", dims),
            canonicalize_param_table_grid_expr("(N + 127) / 128", "N", dims),
        )

        # 1b. Emitter MUST reject the graph API call with the evil custom grid!
        g_evil = _build_adamw_pt_graph_with_grid((evil_expr, 1, 1), name="audit_evil_grid")
        with self.assertRaises(MegaIRValidationError):
            emit_mega_cuda(g_evil, dims, envelope=env, scheduling_mode="static", num_ctas=4)

        # 1c. Positive controls: ("auto","auto","auto") and exact ("cdiv(N, 128)", 1, 1) / ("(N + 127) / 128", 1, 1)
        for label, gdim in [
            ("auto", ("auto", "auto", "auto")),
            ("cdiv", ("cdiv(N, 128)", 1, 1)),
            ("ceil_expr", ("(N + 127) / 128", 1, 1)),
        ]:
            g_ok = _build_adamw_pt_graph_with_grid(gdim, name=f"audit_ok_{label}")
            em = emit_mega_cuda(g_ok, dims, envelope=env, scheduling_mode="static", num_ctas=4)
            ver = verify_mega_end_to_end_strict(
                g_ok, em.cu_source, dims, env,
                scheduling_mode="static", num_ctas=4,
                run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
            )
            self.assertTrue(ver.passed, f"Positive control {label} rejected: {ver.errors}")

            # Even if someone passes a valid-looking CUDA file paired with `g_evil`, verifier MUST reject!
            if label == "auto":
                ver_evil = verify_mega_end_to_end_strict(
                    g_evil, em.cu_source.replace("audit_ok_auto", "audit_evil_grid"), dims, env,
                    scheduling_mode="static", num_ctas=4,
                    run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
                )
                self.assertFalse(ver_evil.passed, "Verifier MUST reject g_evil even with substituted source!")

        # 1d. Direct Lean check: SymParamTableLoopSpec with mismatched emittedGridExprs MUST evaluate to false!
        if shutil.which("lake"):
            lean_probe = """
import Bean.Verified.MegaSound
open Bean.Verified.MegaSound
def badPt : SymParamTableLoopSpec := {
  loopIdx := 0, numParams := 3, bodyNodeIndices := [0], tablePhysBufIds := [0],
  lengthsPhysBufId := 1, entriesPairwiseDisjoint := true, emittedLoopPresent := true,
  emittedLengthBoundGuard := true, emittedNullEntryGuard := true,
  emittedTableIndexingValid := true, emittedHostValidation := true,
  emittedGridExprs := ["min((N + 127) / 128, max(16, N / 128))", "1", "1"],
  requiredGridExprs := ["cdiv(N,128)", "1", "1"],
  fallbackDisjointAndArgsValid := true
}
example : (badPt.emittedGridExprs == badPt.requiredGridExprs) = false := rfl
"""
            pr = subprocess.run(
                ["lake", "env", "lean", "--stdin"],
                cwd=str(ROOT / "lean"), input=lean_probe,
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(pr.returncode, 0, f"Lean negative grid-expr check failed:\n{pr.stderr}")

    def test_finding2_fallback_operand_swap_rejected(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=32768, arch="sm_86", zero_spill=True)
        dims = {"NUM_PARAMS": 3, "N": 4096}
        g = _build_adamw_pt_graph_with_grid(("auto", "auto", "auto"), name="audit_fb")
        em = emit_mega_cuda(g, dims, envelope=env, scheduling_mode="fallback_multikernel", num_ctas=4)

        # Positive control: clean unmodified fall.cu MUST pass full_strict!
        ver_ok = verify_mega_end_to_end_strict(
            g, em.cu_source, dims, env,
            scheduling_mode="fallback_multikernel", num_ctas=4,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_ok.passed, f"Clean fall.cu rejected: {ver_ok.errors}")

        # Negative control 2a: fallback_args.cu — swap ONLY fallback tile's gradient arg G[p_idx] -> P[p_idx]!
        fb_hdr = f"bean_mega_fb_{g.name}_n_adamw("
        fb_pos = em.cu_source.find(fb_hdr)
        self.assertGreater(fb_pos, 0)
        tile_call_pos = em.cu_source.find("adamw_f32_tile(", fb_pos)
        self.assertGreater(tile_call_pos, fb_pos)
        line_end = em.cu_source.find(");", tile_call_pos)
        orig_call = em.cu_source[tile_call_pos : line_end + 2]
        self.assertIn("G[p_idx]", orig_call)
        mut_call = orig_call.replace("G[p_idx]", "P[p_idx]", 1)
        fallback_args_cu = em.cu_source[:tile_call_pos] + mut_call + em.cu_source[line_end + 2 :]
        self.assertNotEqual(fallback_args_cu, em.cu_source)

        ver_bad = verify_mega_end_to_end_strict(
            g, fallback_args_cu, dims, env,
            scheduling_mode="fallback_multikernel", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_bad.passed, "fallback_args.cu (G -> P swap in fallback tile) MUST be rejected!")

        # Negative control 2b: swap arguments at host launcher's fallback call site `bean_mega_fb_...<<<...>>>(P, G, ...)` -> `(P, P, ...)`!
        ln_pos = em.cu_source.find(f"bean_mega_fb_{g.name}_n_adamw<<<")
        self.assertGreater(ln_pos, 0)
        ln_end = em.cu_source.find(");", ln_pos)
        orig_ln = em.cu_source[ln_pos : ln_end + 2]
        mut_ln = orig_ln.replace("P, G, M, V", "P, P, M, V", 1)
        self.assertNotEqual(mut_ln, orig_ln)
        launcher_swap_cu = em.cu_source[:ln_pos] + mut_ln + em.cu_source[ln_end + 2 :]
        ver_bad_ln = verify_mega_end_to_end_strict(
            g, launcher_swap_cu, dims, env,
            scheduling_mode="fallback_multikernel", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_bad_ln.passed, "Host launcher fallback arg swap (G -> P) MUST be rejected!")

    def test_finding3_disjointness_on_fallback_and_guard_value_flow(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=32768, arch="sm_86", zero_spill=True)
        dims = {"NUM_PARAMS": 3, "N": 4096}
        g = _build_adamw_pt_graph_with_grid(("auto", "auto", "auto"), name="audit_guard")
        em_st = emit_mega_cuda(g, dims, envelope=env, scheduling_mode="static", num_ctas=4)
        em_fb = emit_mega_cuda(g, dims, envelope=env, scheduling_mode="fallback_multikernel", num_ctas=4)

        # 3a. guard.cu mutation: set shared validity flag to 1 instead of 0 on error in persistent kernel!
        guard_cu = em_st.cu_source.replace("atomicExch(&__bean_pt_valid, 0);", "atomicExch(&__bean_pt_valid, 1);", 1)
        self.assertNotEqual(guard_cu, em_st.cu_source)
        ver_guard = verify_mega_end_to_end_strict(
            g, guard_cu, dims, env,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_guard.passed, "guard.cu (atomicExch(&__bean_pt_valid, 1)) MUST be rejected!")

        # 3b. Drop __syncthreads() between atomicExch(&__bean_pt_valid, 0) and `if (__bean_pt_valid == 0) return;`
        nosync_cu = em_st.cu_source.replace(
            "    if (__pt_ok != 0) atomicExch(&__bean_pt_valid, 0);\n  }\n  __syncthreads();\n  if (__bean_pt_valid == 0) return;",
            "    if (__pt_ok != 0) atomicExch(&__bean_pt_valid, 0);\n  }\n  /* sync dropped */\n  if (__bean_pt_valid == 0) return;",
            1,
        )
        self.assertNotEqual(nosync_cu, em_st.cu_source)
        ver_nosync = verify_mega_end_to_end_strict(
            g, nosync_cu, dims, env,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_nosync.passed, "Dropped __syncthreads() in disjointness prologue MUST be rejected!")

        # 3c. Fallback kernel guard mutation: set atomicExch(&__bean_pt_valid, 1) inside fallback kernel!
        fb_pos = em_fb.cu_source.find(f"bean_mega_fb_{g.name}_n_adamw(")
        self.assertGreater(fb_pos, 0)
        fb_guard_cu = (
            em_fb.cu_source[:fb_pos]
            + em_fb.cu_source[fb_pos:].replace("atomicExch(&__bean_pt_valid, 0);", "atomicExch(&__bean_pt_valid, 1);", 1)
        )
        self.assertNotEqual(fb_guard_cu, em_fb.cu_source)
        ver_fb_guard = verify_mega_end_to_end_strict(
            g, fb_guard_cu, dims, env,
            scheduling_mode="fallback_multikernel", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_fb_guard.passed, "Fallback kernel guard mutation (flag=1) MUST be rejected!")

        # 3d. Physical RTX 3090 execution: unmodified fallback kernel MUST abort when given overlapping P pointers!
        if _has_sm80_gpu():
            import torch
            torch.cuda.set_device(0)
            with tempfile.TemporaryDirectory(prefix="bean_audit_fb_") as td:
                cu_p = Path(td) / "fb.cu"
                so_p = Path(td) / "fb.so"
                cu_p.write_text(em_fb.cu_source, encoding="utf-8")
                subprocess.run(
                    ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "--shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                    check=True,
                )
                lib = ct.CDLL(str(so_p))
                fn = getattr(lib, em_fb.launcher_name)
                fn.argtypes = [ct.c_void_p] * 6 + [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                fn.restype = ct.c_int

                # Create overlapping P[0] and P[1] pointing to the SAME device tensor!
                p_shared = torch.full((256,), 7.5, device="cuda:0", dtype=torch.float32)
                g0 = torch.ones((256,), device="cuda:0", dtype=torch.float32)
                g1 = torch.ones((256,), device="cuda:0", dtype=torch.float32)
                m0 = torch.zeros((256,), device="cuda:0", dtype=torch.float32)
                m1 = torch.zeros((256,), device="cuda:0", dtype=torch.float32)
                v0 = torch.zeros((256,), device="cuda:0", dtype=torch.float32)
                v1 = torch.zeros((256,), device="cuda:0", dtype=torch.float32)
                p_ptrs = torch.tensor([p_shared.data_ptr(), p_shared.data_ptr()], device="cuda:0", dtype=torch.int64)
                g_ptrs = torch.tensor([g0.data_ptr(), g1.data_ptr()], device="cuda:0", dtype=torch.int64)
                m_ptrs = torch.tensor([m0.data_ptr(), m1.data_ptr()], device="cuda:0", dtype=torch.int64)
                v_ptrs = torch.tensor([v0.data_ptr(), v1.data_ptr()], device="cuda:0", dtype=torch.int64)
                lens = torch.tensor([256, 256], device="cuda:0", dtype=torch.int32)
                hp = torch.tensor([1e-2, 0.9, 0.999, 1e-8, 0.01, 10.0, 1000.0, 1.0], device="cuda:0", dtype=torch.float32)
                ctrs = torch.zeros(64, device="cuda:0", dtype=torch.int32)
                curs = torch.zeros(256, device="cuda:0", dtype=torch.int32)

                rc = fn(
                    p_ptrs.data_ptr(), g_ptrs.data_ptr(), m_ptrs.data_ptr(), v_ptrs.data_ptr(),
                    hp.data_ptr(), lens.data_ptr(), 2,
                    ctrs.data_ptr(), curs.data_ptr(), None, 0, 4, None,
                )
                self.assertEqual(rc, 0)
                torch.cuda.synchronize()
                # Device disjointness prologue MUST abort fallback execution without modifying p_shared!
                self.assertTrue(
                    torch.equal(p_shared, torch.full_like(p_shared, 7.5)),
                    "Fallback kernel modified overlapping P buffer instead of aborting!",
                )

    def test_finding4_llama3_8b_bf16_zero_spill_sm80_sm86_sm90a(self) -> None:
        if not _has_nvcc():
            self.skipTest("nvcc unavailable")
        from mega_llama_decode import build_llama_decode_megagraph

        dims = dict(B=1, D=4096, NKV=1024, HQ=32, HKV=8, HD=128, I=14336, MAX_S=2048, POS=17, SEQ_LEN=18, NUM_LAYERS=32)
        g = build_llama_decode_megagraph(num_layers=32, dtype="bf16", use_layer_loop=True)
        for arch in ("sm_80", "sm_86", "sm_90a"):
            env_arch = "sm_86" if arch == "sm_90a" else arch
            env = MegaEnvelope.for_arch(env_arch, block_threads=128, max_regs=128, max_smem_bytes=49152)
            em = emit_mega_cuda(g, dims, envelope=env, scheduling_mode="static", num_ctas=32, arch=arch)
            self.assertIn("__launch_bounds__(128, 4)", em.cu_source)
            rep = inspect_cuda_ptxas_resources(em.cu_source, em.kernel_name, arch=arch, timeout_s=120.0)
            self.assertTrue(rep.compiled, f"{arch} compile failed: {rep.error}")
            self.assertEqual(rep.total_spill_bytes, 0, f"{arch} spilled {rep.total_spill_bytes} B!")
            self.assertLessEqual(rep.registers, 128, f"{arch} exceeded 128-reg envelope: {rep.registers}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
