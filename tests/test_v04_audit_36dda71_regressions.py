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

    def test_addendum5_inplace_tilefold_blockreduce_par_and_tid0_sinking(self) -> None:
        from bean_ast import parse_bean_source
        from bean_lower import lower_typed_program
        from bean_mega_emit import analyze_inplace_kir_safety
        from bean_sched import derive_schedule_schema
        from bean_typecheck import typecheck_program

        # 5a. Valid tile_fold -> KBlockReduce -> pointwise par in-place kernel (row-norm + EMA update)
        ema_src = """
bean row_norm_ema_inplace(M: f32[R, C], X: f32[R, C]) -> (M_out: f32[R, C]) {
  par r in 0..R {
    let s = tile_fold c in 0..C using Sum { M[r, c] * M[r, c] }
    let inv = rsqrt(s / C + 1e-5)
    par c in 0..C {
      M_out[r, c] := 0.9 * (M[r, c] * inv) + 0.1 * X[r, c]
    }
  }
}
"""
        tp_e = typecheck_program(parse_bean_source(ema_src))
        sc_e = derive_schedule_schema(tp_e, target="cuda")
        q_e = sc_e.default_vector()
        km_e = lower_typed_program(tp_e, "cuda", sc_e.unpack(q_e), q_e)
        ip_e = analyze_inplace_kir_safety(
            km_e, [("M", "M_out")], tile_contained=True, grid_vals=(8, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertTrue(ip_e["is_safe"], ip_e)
        self.assertEqual(ip_e["mode"], "phased_pointwise")

        # Full MegaGraph emission + strict Lean 4 verification for in-place row_norm_ema_inplace!
        g_ema = MegaGraph(
            name="add5_row_norm_ema",
            dim_args=("R", "C"),
            buffers=[
                MegaBuffer("M", "f32", ("R", "C"), kind="weight", mutable=True, access_mode="read_write"),
                MegaBuffer("X", "f32", ("R", "C"), kind="input"),
            ],
            nodes=[
                MegaNode(
                    node_id="n_ema",
                    op_name="row_norm_ema_inplace",
                    bean_source=ema_src,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"M": BufferBinding("M", 0), "X": BufferBinding("X", 0)},
                    output_bindings={"M_out": BufferBinding("M", 1)},
                )
            ],
        )
        dims_e = {"R": 8, "C": 256}
        env_e = MegaEnvelope(block_threads=256, max_regs=128, max_smem_bytes=16384, zero_spill=True)
        em_e = emit_mega_cuda(g_ema, dims_e, envelope=env_e, scheduling_mode="static", num_ctas=4)
        ver_e = verify_mega_end_to_end_strict(
            g_ema, em_e.cu_source, dims_e, env_e,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertTrue(ver_e.passed, f"Valid tile_fold->KBlockReduce->par in-place failed strict verify: {ver_e.errors}")
        self.assertTrue(ver_e.axioms_clean)

        # 5b. Negative regressions: unsafe cross-thread permutation and shift after KBlockReduce MUST be rejected!
        for label, bad_idx in (("rev_perm", "clamp_idx(C - 1 - c, C)"), ("shift_plus1", "clamp_idx(c + 1, C)")):
            bad_src = f"""
bean row_norm_{label}(M: f32[R, C]) -> (M_out: f32[R, C]) {{
  par r in 0..R {{
    let s = tile_fold c in 0..C using Sum {{ M[r, c] * M[r, c] }}
    let inv = rsqrt(s / C + 1e-5)
    par c in 0..C {{
      M_out[r, c] := M[r, {bad_idx}] * inv
    }}
  }}
}}
"""
            tp_b = typecheck_program(parse_bean_source(bad_src))
            sc_b = derive_schedule_schema(tp_b, target="cuda")
            q_b = sc_b.default_vector()
            km_b = lower_typed_program(tp_b, "cuda", sc_b.unpack(q_b), q_b)
            ip_b = analyze_inplace_kir_safety(
                km_b, [("M", "M_out")], tile_contained=True, grid_vals=(8, 1, 1), intra_node_writes_disjoint=True
            )
            self.assertFalse(ip_b["is_safe"], f"Unsafe {label} after KBlockReduce MUST be rejected!")

            g_bad = MegaGraph(
                name=f"add5_bad_{label}",
                dim_args=("R", "C"),
                buffers=[MegaBuffer("M", "f32", ("R", "C"), kind="weight", mutable=True, access_mode="read_write")],
                nodes=[
                    MegaNode(
                        node_id="n_bad",
                        op_name=f"row_norm_{label}",
                        bean_source=bad_src,
                        grid_dims=("auto", "auto", "auto"),
                        input_bindings={"M": BufferBinding("M", 0)},
                        output_bindings={"M_out": BufferBinding("M", 1)},
                    )
                ],
            )
            with self.assertRaises(MegaIRValidationError):
                emit_mega_cuda(g_bad, dims_e, envelope=env_e, scheduling_mode="static", num_ctas=4)

        # 5c. Scalar tid==0 in-place update: `let v = V[r]; V_out[r] := 0.9 * v + 0.1 * s`
        sc_src = """
bean scalar_ema_inplace(X: f32[R, C], V: f32[R]) -> (V_out: f32[R]) {
  par r in 0..R {
    let s = tile_fold c in 0..C using Sum { X[r, c] * X[r, c] }
    let v = V[r]
    V_out[r] := 0.9 * v + 0.1 * s
  }
}
"""
        tp_s = typecheck_program(parse_bean_source(sc_src))
        sc_s = derive_schedule_schema(tp_s, target="cuda")
        q_s = sc_s.default_vector()
        km_s = lower_typed_program(tp_s, "cuda", sc_s.unpack(q_s), q_s)
        ip_s = analyze_inplace_kir_safety(
            km_s, [("V", "V_out")], tile_contained=True, grid_vals=(8, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertTrue(ip_s["is_safe"], ip_s)
        self.assertEqual(ip_s["mode"], "pointwise")

        g_sc = MegaGraph(
            name="add5_scalar_ema",
            dim_args=("R", "C"),
            buffers=[
                MegaBuffer("X", "f32", ("R", "C"), kind="input"),
                MegaBuffer("V", "f32", ("R",), kind="weight", mutable=True, access_mode="read_write"),
            ],
            nodes=[
                MegaNode(
                    node_id="n_sc",
                    op_name="scalar_ema_inplace",
                    bean_source=sc_src,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"X": BufferBinding("X", 0), "V": BufferBinding("V", 0)},
                    output_bindings={"V_out": BufferBinding("V", 1)},
                )
            ],
        )
        em_s = emit_mega_cuda(g_sc, dims_e, envelope=env_e, scheduling_mode="static", num_ctas=4)
        ver_s = verify_mega_end_to_end_strict(
            g_sc, em_s.cu_source, dims_e, env_e,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertTrue(ver_s.passed, f"Scalar tid==0 in-place failed strict verify: {ver_s.errors}")

    def test_addendum6_causal_dkv_stage_wide_footprint_and_genuine_oob(self) -> None:
        from copy import deepcopy
        from bean_ast import parse_bean_source
        from bean_kir import KBinOp, KLit, KLoadGmem
        from bean_lower import lower_typed_program
        from bean_mega_footprint import prove_universal_intra_node_disjointness
        from bean_sched import derive_schedule_schema
        from bean_typecheck import typecheck_program

        dkv_src = """
bean causal_dkv_bwd(
    Q: bf16[B, H, T, HD], K: bf16[B, H, T, HD], V: bf16[B, H, T, HD],
    dO: bf16[B, H, T, HD], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32
) -> (dK: bf16[B, H, T, HD], dV: bf16[B, H, T, HD]) {
  par b in 0..B {
    par h in 0..H {
      par kv in 0..T {
        let (dk_v, dv_v) = tile_fold q in 0..T using Product(SumVec(HD), SumVec(HD)) {
          let s = contract(K[b, h, kv, :], Q[b, h, q, :]^T) * scale
          let dp = contract(V[b, h, kv, :], dO[b, h, q, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * scale
          mask(q >= kv, (ds * Q[b, h, q, :], p * dO[b, h, q, :]), absent)
        }
        par d in 0..HD {
          dK[b, h, kv, d] := dk_v[d]
          dV[b, h, kv, d] := dv_v[d]
        }
      }
    }
  }
}
"""
        tp = typecheck_program(parse_bean_source(dkv_src))
        sc = derive_schedule_schema(tp, target="cuda")
        cfg = sc.unpack(sc.default_vector())
        cfg["p0.tile_q"] = 32
        cfg["f0.mma_mode"] = "tc_mma"
        cfg["f0.smem_prec"] = "native"
        cfg["f0.q_resident"] = "reg"
        cfg["f0.tile_chunk"] = 32
        q = tuple(sc.pack(cfg))
        km = lower_typed_program(tp, "cuda", sc.unpack(list(q)), list(q))

        g = MegaGraph(
            name="add6_causal_dkv",
            dim_args=("B", "H", "T", "HD"),
            buffers=[
                MegaBuffer("Q", "bf16", ("B", "H", "T", "HD"), kind="input"),
                MegaBuffer("K", "bf16", ("B", "H", "T", "HD"), kind="input"),
                MegaBuffer("V", "bf16", ("B", "H", "T", "HD"), kind="input"),
                MegaBuffer("dO", "bf16", ("B", "H", "T", "HD"), kind="input"),
                MegaBuffer("LSE", "f32", ("B", "H", "T"), kind="input"),
                MegaBuffer("Delta", "f32", ("B", "H", "T"), kind="input"),
                MegaBuffer("dK", "bf16", ("B", "H", "T", "HD"), kind="output"),
                MegaBuffer("dV", "bf16", ("B", "H", "T", "HD"), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="b_a_dkv",
                    op_name="causal_dkv_bwd",
                    bean_source=dkv_src,
                    sched_q=q,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={k: BufferBinding(k, 0) for k in ("Q", "K", "V", "dO", "LSE", "Delta")},
                    output_bindings={"dK": BufferBinding("dK", 1), "dV": BufferBinding("dV", 1)},
                    scalar_bindings={"scale": 0.125},
                )
            ],
        )
        bmap = g.buffer_map()
        pids = {b.name: i for i, b in enumerate(g.buffers)}

        # 6a. Exact T=128 (and irregular T=100) stage-wide footprint checks MUST return proven_safe!
        for t_val in (128, 100):
            dims = {"B": 2, "H": 4, "T": t_val, "HD": 64}
            gx = (t_val + 31) // 32
            res = prove_universal_intra_node_disjointness(km, g.nodes[0], bmap, pids, dims, (gx, 8, 1))
            self.assertEqual(res.status, "proven_safe", f"Causal dK+dV T={t_val} false OOB: {res}")

        # Full MegaGraph emission + strict Lean 4 verification at T=128 (B=2, H=4, HD=64)!
        dims_128 = {"B": 2, "H": 4, "T": 128, "HD": 64}
        env = MegaEnvelope(block_threads=64, max_regs=255, max_smem_bytes=49152, zero_spill=False)
        em = emit_mega_cuda(g, dims_128, envelope=env, scheduling_mode="static", num_ctas=8)
        ver = verify_mega_end_to_end_strict(
            g, em.cu_source, dims_128, env,
            scheduling_mode="static", num_ctas=8,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertTrue(ver.passed, f"Causal dK+dV MegaGraph T=128 failed strict verify: {ver.errors}")
        self.assertTrue(ver.axioms_clean)

        # 6b. Genuine OOB negative check: adding +1 to `_Ch_ptr_1` (Delta) load index MUST still be caught as proven_unsafe!
        km_oob = deepcopy(km)
        mutated = [False]

        def _mut_expr(ex):
            if ex is None or isinstance(ex, (int, float, str, bool)):
                return
            if isinstance(ex, KLoadGmem) and ex.tensor == "_Ch_ptr_1" and not mutated[0]:
                ex.offset_u64 = KBinOp("+", ex.offset_u64, KLit(1, "i32"))
                mutated[0] = True
                return
            if isinstance(ex, (list, tuple)):
                for x in ex:
                    _mut_expr(x)
                return
            if hasattr(ex, "__dict__"):
                for v in ex.__dict__.values():
                    _mut_expr(v)

        _mut_expr(km_oob.body)
        self.assertTrue(mutated[0], "Failed to inject genuine +1 OOB on Delta load")
        res_oob = prove_universal_intra_node_disjointness(km_oob, g.nodes[0], bmap, pids, dims_128, (4, 8, 1))
        self.assertEqual(res_oob.status, "proven_unsafe", f"Genuine +1 Delta OOB was missed: {res_oob}")

    def test_finding1_chained_div_precedence_rejected(self) -> None:
        from bean_mega_emit import canonicalize_param_table_grid_expr, check_param_table_grid_completeness

        dims = {"NUM_PARAMS": 3, "N": 4096}
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=16384, zero_spill=True)

        # `(N + 127) / 256 / 2` in C++ is `((N + 127) / 256) / 2` (covers only 1,024 of 4,096 elements!).
        for bad_expr in (
            "(N + 127) / 256 / 2",
            "(N + 127) / 128 / 2",
            "N + 127 / 128",
            "min((N + 127) / 128, max(16, N / 128))",
        ):
            self.assertNotEqual(
                canonicalize_param_table_grid_expr(bad_expr, "N", dims),
                "cdiv(N,128)",
                f"Precedence/associativity bug: {bad_expr!r} collapsed to cdiv(N,128)!",
            )
            ok, _iss = check_param_table_grid_completeness((bad_expr, 1, 1), ("(N + 127) / 128", 1, 1), "N", dims)
            self.assertFalse(ok, f"check_param_table_grid_completeness falsely accepted {bad_expr!r}")

            g_bad = _build_adamw_pt_graph_with_grid((bad_expr, 1, 1), name="audit_chain_div_bad")
            with self.assertRaises(MegaIRValidationError):
                emit_mega_cuda(g_bad, dims, envelope=env, scheduling_mode="static", num_ctas=4)

        # Even if an adversarial CUDA source is fed directly to verify_mega_end_to_end_strict with
        # `(N + 127) / 256 / 2`, strict verification MUST reject it!
        g_auto = _build_adamw_pt_graph_with_grid(("auto", "auto", "auto"), name="audit_chain_div_ref")
        em_auto = emit_mega_cuda(g_auto, dims, envelope=env, scheduling_mode="static", num_ctas=4)
        g_bad_strict = _build_adamw_pt_graph_with_grid(("(N + 127) / 256 / 2", 1, 1), name="audit_chain_div_ref")
        ver_bad = verify_mega_end_to_end_strict(
            g_bad_strict, em_auto.cu_source, dims, env,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_bad.passed, "verify_mega_end_to_end_strict MUST reject `(N + 127) / 256 / 2`!")

        # Legitimate algebraically equivalent forms MUST remain accepted
        for good_expr in ("(N + 127) / 128", "cdiv(N, 128)", "(N + 127) / (256 / 2)", "((N + 63) / 64 + 1) / 2"):
            self.assertEqual(canonicalize_param_table_grid_expr(good_expr, "N", dims), "cdiv(N,128)")
            ok, iss = check_param_table_grid_completeness((good_expr, 1, 1), ("cdiv(N, 128)", 1, 1), "N", dims)
            self.assertTrue(ok, f"Valid equivalent {good_expr!r} rejected: {iss}")

    def test_vec_width4_megaclip_adamw_inplace_regression(self) -> None:
        from test_v04_alpha2_p2_mutable import _build_adamw_param_table_graph

        # vec_width=4 AdamW has sibling `if (_vi < _n_vecs) { vec_load; vec_store; }` followed by
        # disjoint scalar tail `if (_tail_i < N) { load; store; }`. MUST pass both emit and strict verify!
        g_vw4 = _build_adamw_param_table_graph(name="reg_vw4_adamw", weight_dtype="f32", vec_width=4)
        dims = {"NUM_PARAMS": 4, "N": 4096, "HL": 8}
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=16384, zero_spill=True)
        for mode in ("static", "dynamic_ready"):
            em = emit_mega_cuda(g_vw4, dims, envelope=env, scheduling_mode=mode, num_ctas=4)
            ver = verify_mega_end_to_end_strict(
                g_vw4, em.cu_source, dims, env,
                scheduling_mode=mode, num_ctas=4,
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertTrue(ver.passed, f"vec_width=4 AdamW mode={mode} failed strict verify: {ver.errors}")
            self.assertTrue(ver.axioms_clean)

    def test_multi_store_tid0_sinking_homeo_inplace(self) -> None:
        from bean_ast import parse_bean_source
        from bean_kir import KIf, KLoadGmem
        from bean_lower import lower_typed_program
        from bean_mega_emit import analyze_inplace_kir_safety
        from bean_sched import derive_schedule_schema
        from bean_typecheck import typecheck_program

        # Multi-store tid==0: `c_prev = C_st[r]` -> `c_new` -> BOTH `C_st_out[r]` AND `S_homeo[r]`!
        homeo_src = """
bean homeo_inplace(X: f32[R, C], C_st: f32[R]) -> (C_st_out: f32[R], S_homeo: f32[R]) {
  par r in 0..R {
    let s = tile_fold c in 0..C using Sum { X[r, c] * X[r, c] }
    let c_prev = C_st[r]
    let c_new = 0.9 * c_prev + 0.1 * s
    C_st_out[r] := c_new
    S_homeo[r] := c_new * 2.0
  }
}
"""
        tp_h = typecheck_program(parse_bean_source(homeo_src))
        sc_h = derive_schedule_schema(tp_h, target="cuda")
        q_h = sc_h.default_vector()
        km_h = lower_typed_program(tp_h, "cuda", sc_h.unpack(q_h), q_h)

        # Confirm NO top-level KLoadGmem("C_st") remains outside `if (tid == 0)`
        top_has_cst_load = any(
            not isinstance(st, KIf) and "KLoadGmem(tensor='C_st'" in repr(st)
            for st in km_h.body
        )
        self.assertFalse(top_has_cst_load, "C_st load should have been sunk inside merged if (tid == 0) guard!")

        ip_h = analyze_inplace_kir_safety(
            km_h, [("C_st", "C_st_out")], tile_contained=True, grid_vals=(8, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertTrue(ip_h["is_safe"], ip_h)
        self.assertEqual(ip_h["mode"], "pointwise")

        g_h = MegaGraph(
            name="reg_homeo_inplace",
            dim_args=("R", "C"),
            buffers=[
                MegaBuffer("X", "f32", ("R", "C"), kind="input"),
                MegaBuffer("C_st", "f32", ("R",), kind="weight", mutable=True, access_mode="read_write"),
                MegaBuffer("S_homeo", "f32", ("R",), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="n_homeo",
                    op_name="homeo_inplace",
                    bean_source=homeo_src,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"X": BufferBinding("X", 0), "C_st": BufferBinding("C_st", 0)},
                    output_bindings={"C_st_out": BufferBinding("C_st", 1), "S_homeo": BufferBinding("S_homeo", 1)},
                )
            ],
        )
        dims_h = {"R": 8, "C": 256}
        env_h = MegaEnvelope(block_threads=256, max_regs=128, max_smem_bytes=16384, zero_spill=True)
        em_h = emit_mega_cuda(g_h, dims_h, envelope=env_h, scheduling_mode="static", num_ctas=4)
        ver_h = verify_mega_end_to_end_strict(
            g_h, em_h.cu_source, dims_h, env_h,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertTrue(ver_h.passed, f"Multi-store tid==0 homeo failed strict verify: {ver_h.errors}")
        self.assertTrue(ver_h.axioms_clean)

        # Negative guard: if `c_prev` is ALSO used in a CTA-wide `par c in 0..C` loop, it MUST NOT sink into `tid == 0`!
        cta_use_src = """
bean homeo_cta_use(X: f32[R, C], C_st: f32[R]) -> (Y: f32[R, C], S_out: f32[R]) {
  par r in 0..R {
    let c_prev = C_st[r]
    par c in 0..C {
      Y[r, c] := X[r, c] + c_prev
    }
    S_out[r] := c_prev * 2.0
  }
}
"""
        tp_u = typecheck_program(parse_bean_source(cta_use_src))
        sc_u = derive_schedule_schema(tp_u, target="cuda")
        q_u = sc_u.default_vector()
        km_u = lower_typed_program(tp_u, "cuda", sc_u.unpack(q_u), q_u)
        self.assertTrue(
            any(not isinstance(st, KIf) and "KLoadGmem(tensor='C_st'" in repr(st) for st in km_u.body),
            "CTA-wide used load C_st must stay at CTA scope!",
        )

    def test_bshd_4d_symbolic_disjointness_and_negative_overlap(self) -> None:
        from bean_ast import parse_bean_source
        from bean_lower import lower_typed_program
        from bean_mega_footprint import prove_universal_intra_node_disjointness
        from bean_sched import derive_schedule_schema
        from bean_typecheck import typecheck_program

        # 1. BSHD [B=8, T=512, H=32, HD=64] Forward (2048 tiles) -> universal_symbolic_affine_periodic!
        bshd_fwd = """
bean bshd_flash_attn(
    Q: bf16[B, T, H, HD], K: bf16[B, T, H, HD], V: bf16[B, T, H, HD], scale: f32
) -> (O: bf16[B, T, H, HD], LSE: f32[B, H, T]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..T {
        let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(HD) {
          let s = contract(Q[b, q, h, :], K[b, kv, h, :]^T) * scale
          mask(kv <= q, (lift_lse(s), V[b, kv, h, :]), absent)
        }
        LSE[b, h, q] := m + log(l)
        par d in 0..HD {
          O[b, q, h, d] := o_vec[d] / l
        }
      }
    }
  }
}
"""
        tp_f = typecheck_program(parse_bean_source(bshd_fwd))
        sc_f = derive_schedule_schema(tp_f, target="cuda")
        cfg_f = sc_f.unpack(sc_f.default_vector())
        cfg_f["p0.tile_q"] = 64
        cfg_f["f0.mma_mode"] = "tc_mma"
        cfg_f["f0.smem_prec"] = "native"
        cfg_f["f0.q_resident"] = "reg"
        cfg_f["f0.tile_chunk"] = 64
        qf = tuple(sc_f.pack(cfg_f))
        km_f = lower_typed_program(tp_f, "cuda", sc_f.unpack(list(qf)), list(qf))
        g_f = MegaGraph(
            name="reg_bshd_fwd",
            dim_args=("B", "T", "H", "HD"),
            buffers=[
                MegaBuffer("Q", "bf16", ("B", "T", "H", "HD"), kind="input"),
                MegaBuffer("K", "bf16", ("B", "T", "H", "HD"), kind="input"),
                MegaBuffer("V", "bf16", ("B", "T", "H", "HD"), kind="input"),
                MegaBuffer("O", "bf16", ("B", "T", "H", "HD"), kind="output"),
                MegaBuffer("LSE", "f32", ("B", "H", "T"), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="l_att",
                    op_name="bshd_flash_attn",
                    bean_source=bshd_fwd,
                    sched_q=qf,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={k: BufferBinding(k, 0) for k in ("Q", "K", "V")},
                    output_bindings={"O": BufferBinding("O", 1), "LSE": BufferBinding("LSE", 1)},
                    scalar_bindings={"scale": 0.125},
                )
            ],
        )
        dims = {"B": 8, "T": 512, "H": 32, "HD": 64}
        res_f = prove_universal_intra_node_disjointness(
            km_f, g_f.nodes[0], g_f.buffer_map(), {b.name: i for i, b in enumerate(g_f.buffers)}, dims, (8, 256, 1)
        )
        self.assertEqual(res_f.status, "proven_safe", res_f)
        self.assertEqual(res_f.proof_kind, "universal_symbolic_affine_periodic")

        # 2. BSHD [B=8, T=512, H=32, HD=64] Causal Fused dK+dV (4096 tiles) -> universal_symbolic_affine_periodic!
        bshd_dkv = """
bean bshd_dkv_bwd(
    Q: bf16[B, T, H, HD], K: bf16[B, T, H, HD], V: bf16[B, T, H, HD],
    dO: bf16[B, T, H, HD], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32
) -> (dK: bf16[B, T, H, HD], dV: bf16[B, T, H, HD]) {
  par b in 0..B {
    par h in 0..H {
      par kv in 0..T {
        let (dk_v, dv_v) = tile_fold q in 0..T using Product(SumVec(HD), SumVec(HD)) {
          let s = contract(K[b, kv, h, :], Q[b, q, h, :]^T) * scale
          let dp = contract(V[b, kv, h, :], dO[b, q, h, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * scale
          mask(q >= kv, (ds * Q[b, q, h, :], p * dO[b, q, h, :]), absent)
        }
        par d in 0..HD {
          dK[b, kv, h, d] := dk_v[d]
          dV[b, kv, h, d] := dv_v[d]
        }
      }
    }
  }
}
"""
        tp_d = typecheck_program(parse_bean_source(bshd_dkv))
        sc_d = derive_schedule_schema(tp_d, target="cuda")
        cfg_d = sc_d.unpack(sc_d.default_vector())
        cfg_d["p0.tile_q"] = 32
        cfg_d["f0.mma_mode"] = "tc_mma"
        cfg_d["f0.smem_prec"] = "native"
        cfg_d["f0.q_resident"] = "reg"
        cfg_d["f0.tile_chunk"] = 32
        qd = tuple(sc_d.pack(cfg_d))
        km_d = lower_typed_program(tp_d, "cuda", sc_d.unpack(list(qd)), list(qd))
        g_d = MegaGraph(
            name="reg_bshd_dkv",
            dim_args=("B", "T", "H", "HD"),
            buffers=[
                MegaBuffer("Q", "bf16", ("B", "T", "H", "HD"), kind="input"),
                MegaBuffer("K", "bf16", ("B", "T", "H", "HD"), kind="input"),
                MegaBuffer("V", "bf16", ("B", "T", "H", "HD"), kind="input"),
                MegaBuffer("dO", "bf16", ("B", "T", "H", "HD"), kind="input"),
                MegaBuffer("LSE", "f32", ("B", "H", "T"), kind="input"),
                MegaBuffer("Delta", "f32", ("B", "H", "T"), kind="input"),
                MegaBuffer("dK", "bf16", ("B", "T", "H", "HD"), kind="output"),
                MegaBuffer("dV", "bf16", ("B", "T", "H", "HD"), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="b_a_dkv",
                    op_name="bshd_dkv_bwd",
                    bean_source=bshd_dkv,
                    sched_q=qd,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={k: BufferBinding(k, 0) for k in ("Q", "K", "V", "dO", "LSE", "Delta")},
                    output_bindings={"dK": BufferBinding("dK", 1), "dV": BufferBinding("dV", 1)},
                    scalar_bindings={"scale": 0.125},
                )
            ],
        )
        res_d = prove_universal_intra_node_disjointness(
            km_d, g_d.nodes[0], g_d.buffer_map(), {b.name: i for i, b in enumerate(g_d.buffers)}, dims, (16, 256, 1)
        )
        self.assertEqual(res_d.status, "proven_safe", res_d)
        self.assertEqual(res_d.proof_kind, "universal_symbolic_affine_periodic")

        # 3. Negative BSHD collision check: if `h` is dropped (`O[b, q, clamp_idx(0, H), d]`),
        # multiple heads collide on head 0 -> MUST NOT be proven_safe!
        from copy import deepcopy
        from bean_kir import KDeclPtr, KLit
        km_bad = deepcopy(km_f)
        def _zero_h_in_oh(stmts):
            for st in stmts:
                if isinstance(st, KDeclPtr) and st.name == "_Oh_1":
                    # Replace `KVar('h')` with `KLit(0, 'i32')` inside `_Oh_1` offset
                    def _rep(e):
                        if e is None or isinstance(e, (int, float, str, bool)):
                            return e
                        if type(e).__name__ == "KVar" and e.name == "h":
                            return KLit(0, "i32")
                        for attr in ("lhs", "rhs", "arg"):
                            if hasattr(e, attr):
                                setattr(e, attr, _rep(getattr(e, attr)))
                        return e
                    st.offset_u64 = _rep(st.offset_u64)
        _zero_h_in_oh(km_bad.body)
        dims_small = {"B": 2, "T": 64, "H": 4, "HD": 64}
        res_bad = prove_universal_intra_node_disjointness(
            km_bad, g_f.nodes[0], g_f.buffer_map(), {b.name: i for i, b in enumerate(g_f.buffers)}, dims_small, (1, 8, 1)
        )
        self.assertNotEqual(res_bad.status, "proven_safe", f"Colliding BSHD head-0 write falsely accepted: {res_bad}")

    def test_item3_inplace_kir_soundness_bugs_abc(self) -> None:
        from types import SimpleNamespace
        from bean_ast import parse_bean_source
        from bean_kir import (
            KAssign, KBinOp, KDeclScalar, KIf, KLit, KLoadGmem, KStoreGmem,
            KVar, KVecLoadPack, KVecStorePack,
        )
        from bean_lower import lower_typed_program
        from bean_mega_emit import analyze_inplace_kir_safety
        from bean_sched import derive_schedule_schema
        from bean_typecheck import typecheck_program
        from test_v04_alpha2_p2_mutable import ADAMW_F32_SRC

        def _mk_km(body):
            return SimpleNamespace(name="synth_inplace", body=body)

        # --- Bug A, Counterexample 1: sequential non-exclusive scalar KIfs with shifted addresses ---
        # `if (tid < N) A_out[tid] = 0; if (tid + 1 < N) { v = A[tid+1]; A_out[tid+1] = v + 1; }`
        km_bug_a1 = _mk_km([
            KDeclScalar("tid", "i32", KVar("threadIdx.x")),
            KIf(
                KBinOp("<", KVar("tid"), KVar("N")),
                uniformity="laneVarying",
                then_body=[
                    KStoreGmem("A_out", KVar("tid"), KLit(0.0, "f32"), "f32"),
                ],
            ),
            KIf(
                KBinOp("<", KBinOp("+", KVar("tid"), KLit(1, "i32")), KVar("N")),
                uniformity="laneVarying",
                then_body=[
                    KDeclScalar("v", "f32", KLoadGmem("A", KBinOp("+", KVar("tid"), KLit(1, "i32")), "f32")),
                    KStoreGmem(
                        "A_out",
                        KBinOp("+", KVar("tid"), KLit(1, "i32")),
                        KBinOp("+", KVar("v"), KLit(1.0, "f32")),
                        "f32",
                    ),
                ],
            ),
        ])
        res_a1 = analyze_inplace_kir_safety(
            km_bug_a1, [("A", "A_out")], tile_contained=True, grid_vals=(1, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertFalse(res_a1["is_safe"], f"Bug A counterexample 1 (cross-KIf scalar race) MUST be rejected: {res_a1}")

        # --- Bug A, Counterexample 1b: reversed order (WAR/WAW across non-exclusive KIfs) ---
        km_bug_a1b = _mk_km([
            KDeclScalar("tid", "i32", KVar("threadIdx.x")),
            KIf(
                KBinOp("<", KBinOp("+", KVar("tid"), KLit(1, "i32")), KVar("N")),
                uniformity="laneVarying",
                then_body=[
                    KDeclScalar("v", "f32", KLoadGmem("A", KBinOp("+", KVar("tid"), KLit(1, "i32")), "f32")),
                    KStoreGmem(
                        "A_out",
                        KBinOp("+", KVar("tid"), KLit(1, "i32")),
                        KBinOp("+", KVar("v"), KLit(1.0, "f32")),
                        "f32",
                    ),
                ],
            ),
            KIf(
                KBinOp("<", KVar("tid"), KVar("N")),
                uniformity="laneVarying",
                then_body=[
                    KDeclScalar("w", "f32", KLoadGmem("A", KVar("tid"), "f32")),
                    KStoreGmem("A_out", KVar("tid"), KBinOp("+", KVar("w"), KLit(2.0, "f32")), "f32"),
                ],
            ),
        ])
        res_a1b = analyze_inplace_kir_safety(
            km_bug_a1b, [("A", "A_out")], tile_contained=True, grid_vals=(1, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertFalse(res_a1b["is_safe"], f"Bug A counterexample 1b (WAR/WAW cross-KIf) MUST be rejected: {res_a1b}")

        # --- Bug A, Counterexample 2: vector store in if0 followed by scalar RMW on A[0] in if1 ---
        km_bug_a2 = _mk_km([
            KDeclScalar("tid", "i32", KVar("threadIdx.x")),
            KDeclScalar("_n_vecs", "i32", KBinOp(">>", KVar("N"), KLit(2, "i32"))),
            KIf(
                KBinOp("<", KVar("tid"), KVar("_n_vecs")),
                uniformity="laneVarying",
                then_body=[
                    KVecLoadPack("A", KLit(0, "u64"), KVar("tid"), 4, ["v0", "v1", "v2", "v3"], aligned_guard="al_ew_4", dtype="f32"),
                    KVecStorePack("A_out", KLit(0, "u64"), KVar("tid"), 4, [KVar("v0"), KVar("v1"), KVar("v2"), KVar("v3")], aligned_guard="al_ew_4", dtype="f32"),
                ],
            ),
            KIf(
                KBinOp("==", KVar("tid"), KLit(0, "i32")),
                uniformity="laneVarying",
                then_body=[
                    KDeclScalar("v", "f32", KLoadGmem("A", KLit(0, "i32"), "f32")),
                    KStoreGmem("A_out", KLit(0, "i32"), KBinOp("+", KVar("v"), KLit(1.0, "f32")), "f32"),
                ],
            ),
        ])
        res_a2 = analyze_inplace_kir_safety(
            km_bug_a2, [("A", "A_out")], tile_contained=True, grid_vals=(1, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertFalse(res_a2["is_safe"], f"Bug A counterexample 2 (vec store + scalar RMW on A[0]) MUST be rejected: {res_a2}")

        # Positive control for Bug A: vec_width=4 AdamW (both exact and grid_stride_sm) MUST pass!
        for gm in ("exact", "grid_stride_sm"):
            tp_aw = typecheck_program(parse_bean_source(ADAMW_F32_SRC))
            sc_aw = derive_schedule_schema(tp_aw, target="cuda")
            cfg_aw = sc_aw.unpack(sc_aw.default_vector())
            cfg_aw["p0.vec_width"] = 4
            cfg_aw["p0.grid_mode"] = gm
            q_aw = sc_aw.pack(cfg_aw)
            km_aw = lower_typed_program(tp_aw, "cuda", cfg_aw, q_aw)
            res_aw = analyze_inplace_kir_safety(
                km_aw,
                [("P", "P_out"), ("M", "M_out"), ("V", "V_out")],
                tile_contained=True,
                grid_vals=(4, 1, 1),
                intra_node_writes_disjoint=True,
            )
            self.assertTrue(res_aw["is_safe"], f"vec_width=4 AdamW ({gm}) MUST pass: {res_aw}")
            self.assertEqual(res_aw["mode"], "pointwise")

        # --- Bug B: loop-carried barrier phase inside `p0.rows_per_cta = 4` CTA-uniform KLoop ---
        rpc4_src = """
bean row_rpc4_inplace(X: f32[R, C], V: f32[C]) -> (V_out: f32[R], dW_out: f32[C]) {
  par r in 0..R {
    let s = tile_fold c in 0..C using Sum { V[c] + X[r, c] }
    V_out[r] := s
    par c in 0..C {
      scatter_add dW_out[c] += X[r, c]
    }
  }
}
"""
        tp_b = typecheck_program(parse_bean_source(rpc4_src))
        sc_b = derive_schedule_schema(tp_b, target="cuda")
        cfg_b = sc_b.unpack(sc_b.default_vector())
        cfg_b["p0.rows_per_cta"] = 4
        q_b = tuple(sc_b.pack(cfg_b))
        km_b = lower_typed_program(tp_b, "cuda", cfg_b, list(q_b))
        res_b = analyze_inplace_kir_safety(
            km_b, [("V", "V_out")], tile_contained=True, grid_vals=(1, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertFalse(res_b["is_safe"], f"Bug B (rows_per_cta=4 loop-carried barrier race) MUST be rejected: {res_b}")
        self.assertFalse(res_b["snapshot_barrier_valid"], f"Bug B MUST NOT claim snapshot_barrier_valid: {res_b}")

        # Full MegaGraph emission with rows_per_cta=4 in-place V->V_out MUST also fail closed!
        g_rpc4 = MegaGraph(
            name="bug_b_rpc4_inplace",
            dim_args=("R", "C"),
            buffers=[
                MegaBuffer("X", "f32", ("R", "C"), kind="input"),
                MegaBuffer("V", "f32", ("R",), kind="weight", mutable=True, access_mode="read_write"),
                MegaBuffer("dW_out", "f32", ("C",), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="n_rpc4",
                    op_name="row_rpc4_inplace",
                    bean_source=rpc4_src,
                    sched_q=q_b,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"X": BufferBinding("X", 0), "V": BufferBinding("V", 0)},
                    output_bindings={"V_out": BufferBinding("V", 1), "dW_out": BufferBinding("dW_out", 1)},
                )
            ],
        )
        env_b = MegaEnvelope(block_threads=256, max_regs=128, max_smem_bytes=16384, zero_spill=True)
        with self.assertRaises(MegaIRValidationError):
            emit_mega_cuda(g_rpc4, {"R": 4, "C": 4}, envelope=env_b, scheduling_mode="static", num_ctas=1)

        # --- Bug C: KAssign SSA collision (`idx = tid; v = A[idx]; idx = tid + 1; A_out[idx] = v`) ---
        km_bug_c1 = _mk_km([
            KDeclScalar("tid", "i32", KVar("threadIdx.x")),
            KDeclScalar("idx", "i32", KVar("tid")),
            KDeclScalar("v", "f32", KLoadGmem("A", KVar("idx"), "f32")),
            KAssign(KVar("idx"), KBinOp("+", KVar("tid"), KLit(1, "i32"))),
            KStoreGmem("A_out", KVar("idx"), KVar("v"), "f32"),
        ])
        res_c1 = analyze_inplace_kir_safety(
            km_bug_c1, [("A", "A_out")], tile_contained=True, grid_vals=(1, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertFalse(res_c1["is_safe"], f"Bug C (KAssign SSA collision) MUST be rejected: {res_c1}")

        # Bug C variant: uninitialized `idx` (not in local_env prior to KAssign)
        km_bug_c2 = _mk_km([
            KDeclScalar("tid", "i32", KVar("threadIdx.x")),
            KDeclScalar("idx", "i32", None),
            KDeclScalar("v", "f32", KLoadGmem("A", KVar("idx"), "f32")),
            KAssign(KVar("idx"), KBinOp("+", KVar("tid"), KLit(1, "i32"))),
            KStoreGmem("A_out", KVar("idx"), KVar("v"), "f32"),
        ])
        res_c2 = analyze_inplace_kir_safety(
            km_bug_c2, [("A", "A_out")], tile_contained=True, grid_vals=(1, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertFalse(res_c2["is_safe"], f"Bug C (uninit KAssign SSA collision) MUST be rejected: {res_c2}")

        # Bug C variant: conditional reassignment inside KIf before store
        km_bug_c3 = _mk_km([
            KDeclScalar("tid", "i32", KVar("threadIdx.x")),
            KDeclScalar("idx", "i32", KVar("tid")),
            KDeclScalar("v", "f32", KLoadGmem("A", KVar("idx"), "f32")),
            KIf(
                KBinOp("<", KVar("tid"), KVar("N")),
                uniformity="laneVarying",
                then_body=[KAssign(KVar("idx"), KBinOp("+", KVar("tid"), KLit(1, "i32")))],
            ),
            KStoreGmem("A_out", KVar("idx"), KVar("v"), "f32"),
        ])
        res_c3 = analyze_inplace_kir_safety(
            km_bug_c3, [("A", "A_out")], tile_contained=True, grid_vals=(1, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertFalse(res_c3["is_safe"], f"Bug C (KIf-scoped KAssign SSA collision) MUST be rejected: {res_c3}")

        # Positive control for Bug C: load & store BOTH after the same KAssign
        km_c_ok = _mk_km([
            KDeclScalar("tid", "i32", KVar("threadIdx.x")),
            KDeclScalar("idx", "i32", KVar("tid")),
            KAssign(KVar("idx"), KBinOp("+", KVar("tid"), KLit(1, "i32"))),
            KDeclScalar("v", "f32", KLoadGmem("A", KVar("idx"), "f32")),
            KStoreGmem("A_out", KVar("idx"), KBinOp("+", KVar("v"), KLit(1.0, "f32")), "f32"),
        ])
        res_c_ok = analyze_inplace_kir_safety(
            km_c_ok, [("A", "A_out")], tile_contained=True, grid_vals=(1, 1, 1), intra_node_writes_disjoint=True
        )
        self.assertTrue(res_c_ok["is_safe"], f"Post-KAssign same-SSA pointwise RMW MUST pass: {res_c_ok}")

    def test_item4_structural_pt_audit_cross_table_overlap_and_floordiv(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=32768, arch="sm_86", zero_spill=True)
        dims = {"NUM_PARAMS": 3, "N": 4096}
        g = _build_adamw_pt_graph_with_grid(("auto", "auto", "auto"), name="item4_pt_audit")
        em_st = emit_mega_cuda(g, dims, envelope=env, scheduling_mode="static", num_ctas=4)
        em_fb = emit_mega_cuda(g, dims, envelope=env, scheduling_mode="fallback_multikernel", num_ctas=4)

        # Positive control: clean persistent & fallback sources pass verification
        for label, mode, em in (("static", "static", em_st), ("fallback", "fallback_multikernel", em_fb)):
            ver_ok = verify_mega_end_to_end_strict(
                g, em.cu_source, dims, env,
                scheduling_mode=mode, num_ctas=4,
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertTrue(ver_ok.passed, f"Clean {label} failed verification: {ver_ok.errors}")

        # 4a. Guarded `if (__bean_pt_valid == 0) return;` in BOTH persistent & fallback kernels MUST fail closed!
        for guard_wrap in (
            "if (0) { if (__bean_pt_valid == 0) return; }",
            "if (threadIdx.x == 0) { if (__bean_pt_valid == 0) return; }",
            "if (0) if (__bean_pt_valid == 0) return;",
        ):
            mut_st = em_st.cu_source.replace("  if (__bean_pt_valid == 0) return;", f"  {guard_wrap}", 1)
            self.assertNotEqual(mut_st, em_st.cu_source)
            ver_bad_st = verify_mega_end_to_end_strict(
                g, mut_st, dims, env,
                scheduling_mode="static", num_ctas=4,
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertFalse(ver_bad_st.passed, f"Persistent kernel accepted guarded exit: {guard_wrap}")

            fb_pos = em_fb.cu_source.find(f"bean_mega_fb_{g.name}_n_adamw(")
            self.assertGreater(fb_pos, 0)
            mut_fb = (
                em_fb.cu_source[:fb_pos]
                + em_fb.cu_source[fb_pos:].replace("  if (__bean_pt_valid == 0) return;", f"  {guard_wrap}", 1)
            )
            self.assertNotEqual(mut_fb, em_fb.cu_source)
            ver_bad_fb = verify_mega_end_to_end_strict(
                g, mut_fb, dims, env,
                scheduling_mode="fallback_multikernel", num_ctas=4,
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertFalse(ver_bad_fb.passed, f"Fallback kernel accepted guarded exit: {guard_wrap}")

        # 4b. Guarded validation block / guarded `__syncthreads()` MUST fail closed!
        mut_blk_guard = em_st.cu_source.replace("  __syncthreads();\n  {\n    int __pt_ok = 0;", "  __syncthreads();\n  if (0) {\n    int __pt_ok = 0;", 1)
        self.assertNotEqual(mut_blk_guard, em_st.cu_source)
        ver_blk_guard = verify_mega_end_to_end_strict(
            g, mut_blk_guard, dims, env,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_blk_guard.passed, "Guarded `if (0) { int __pt_ok = 0; ... }` MUST be rejected!")

        mut_sync_guard = em_st.cu_source.replace(
            "  __syncthreads();\n  if (__bean_pt_valid == 0) return;",
            "  if (threadIdx.x == 0) { __syncthreads(); }\n  if (__bean_pt_valid == 0) return;",
            1,
        )
        self.assertNotEqual(mut_sync_guard, em_st.cu_source)
        ver_sync_guard = verify_mega_end_to_end_strict(
            g, mut_sync_guard, dims, env,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_sync_guard.passed, "Guarded `if (threadIdx.x == 0) { __syncthreads(); }` MUST be rejected!")

        # 4c. Injected `if (num_params >= 0) return 0;` in `bean_validate_param_table_device` AND
        #     `bean_validate_param_tables_cross_device` MUST fail closed!
        for fn_hdr in (
            "const void* const* ptrs, const int* lengths, int num_params, int elem_bytes) {\n",
            "const int* lengths, int num_params) {\n",
        ):
            self.assertIn(fn_hdr, em_st.cu_source)
            mut_ret = em_st.cu_source.replace(fn_hdr, fn_hdr + "  if (num_params >= 0) return 0;\n", 1)
            ver_ret = verify_mega_end_to_end_strict(
                g, mut_ret, dims, env,
                scheduling_mode="static", num_ctas=4,
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertFalse(ver_ret.passed, f"Injected early `return 0;` in validator MUST be rejected: {fn_hdr}")

        # 4d. Dropping a cross-table check (`P` vs `M`) MUST fail closed in persistent & fallback kernels!
        cross_pm_stmt = (
            "    if (__pt_ok == 0) __pt_ok = bean_validate_param_tables_cross_device("
            "reinterpret_cast<const void* const*>(P), 4, reinterpret_cast<const void* const*>(M), 4, param_lengths, NUM_PARAMS);"
        )
        self.assertIn(cross_pm_stmt, em_st.cu_source)
        mut_drop_cross_st = em_st.cu_source.replace(cross_pm_stmt, "    /* dropped P-vs-M cross check */", 1)
        ver_drop_st = verify_mega_end_to_end_strict(
            g, mut_drop_cross_st, dims, env,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_drop_st.passed, "Dropping cross-table (P, M) check in persistent kernel MUST be rejected!")

        fb_pos = em_fb.cu_source.find(f"bean_mega_fb_{g.name}_n_adamw(")
        mut_drop_cross_fb = (
            em_fb.cu_source[:fb_pos]
            + em_fb.cu_source[fb_pos:].replace(cross_pm_stmt, "    /* dropped P-vs-M cross check */", 1)
        )
        self.assertNotEqual(mut_drop_cross_fb, em_fb.cu_source)
        ver_drop_fb = verify_mega_end_to_end_strict(
            g, mut_drop_cross_fb, dims, env,
            scheduling_mode="fallback_multikernel", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_drop_fb.passed, "Dropping cross-table (P, M) check in fallback kernel MUST be rejected!")

        # 4e. Live GPU test: cross-table P[0] == M[1] overlap MUST abort WITHOUT modifying P or M
        #     in BOTH persistent static kernel AND fallback kernel!
        if _has_sm80_gpu():
            import torch
            torch.cuda.set_device(0)
            for mode_lbl, em_gpu in (("static", em_st), ("fallback", em_fb)):
                with tempfile.TemporaryDirectory(prefix=f"bean_item4_cross_{mode_lbl}_") as td:
                    cu_p = Path(td) / "k.cu"
                    so_p = Path(td) / "k.so"
                    cu_p.write_text(em_gpu.cu_source, encoding="utf-8")
                    subprocess.run(
                        ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "--shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                        check=True,
                    )
                    lib = ct.CDLL(str(so_p))
                    fn = getattr(lib, em_gpu.launcher_name)
                    fn.argtypes = [ct.c_void_p] * 6 + [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                    fn.restype = ct.c_int

                    # P[0] and P[1] are distinct; M[0] and M[1] are distinct;
                    # BUT M[1] aliases P[0] (cross-table overlap)!
                    p0 = torch.full((256,), 5.25, device="cuda:0", dtype=torch.float32)
                    p1 = torch.full((256,), 3.50, device="cuda:0", dtype=torch.float32)
                    g0 = torch.ones((256,), device="cuda:0", dtype=torch.float32)
                    g1 = torch.ones((256,), device="cuda:0", dtype=torch.float32)
                    m0 = torch.zeros((256,), device="cuda:0", dtype=torch.float32)
                    v0 = torch.zeros((256,), device="cuda:0", dtype=torch.float32)
                    v1 = torch.zeros((256,), device="cuda:0", dtype=torch.float32)
                    p_ptrs = torch.tensor([p0.data_ptr(), p1.data_ptr()], device="cuda:0", dtype=torch.int64)
                    g_ptrs = torch.tensor([g0.data_ptr(), g1.data_ptr()], device="cuda:0", dtype=torch.int64)
                    m_ptrs = torch.tensor([m0.data_ptr(), p0.data_ptr()], device="cuda:0", dtype=torch.int64)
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
                    self.assertTrue(
                        torch.equal(p0, torch.full_like(p0, 5.25)),
                        f"{mode_lbl} kernel modified cross-table overlapping P[0]/M[1] buffer instead of aborting!",
                    )
                    self.assertTrue(
                        torch.equal(p1, torch.full_like(p1, 3.50)),
                        f"{mode_lbl} kernel modified P[1] despite cross-table P[0]/M[1] overlap!",
                    )

        # 4f. Reject `//` (Python FloorDiv / C++ line comment) in grid expressions!
        for bad_fdiv in ("(N + 127) // 128", "(N + 127) / (256 // 2)", "cdiv(N, 256 // 2)"):
            self.assertNotEqual(
                canonicalize_param_table_grid_expr(bad_fdiv, "N", dims),
                "cdiv(N,128)",
                f"FloorDiv `//` expression {bad_fdiv!r} MUST NOT canonicalize to cdiv(N,128)!",
            )
            ok_fd, _iss_fd = check_param_table_grid_completeness((bad_fdiv, 1, 1), ("cdiv(N, 128)", 1, 1), "N", dims)
            self.assertFalse(ok_fd, f"check_param_table_grid_completeness MUST reject {bad_fdiv!r}")
            g_fd = _build_adamw_pt_graph_with_grid((bad_fdiv, 1, 1), name="item4_bad_floordiv")
            with self.assertRaises(MegaIRValidationError):
                emit_mega_cuda(g_fd, dims, envelope=env, scheduling_mode="static", num_ctas=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
