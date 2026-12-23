"""Bean v0.5.0 Phase B Verification Suite:
  - P2-8:   Standalone NVIDIA CuTe DSL emitter (`bean_emit_cute.py`) + `verify_cute_strict`
  - P2-9:   Standalone JAX Pallas emitter (`bean_emit_pallas.py`) + `verify_pallas_strict`
            + 600+ randomised differential checks under live `pallas_call(..., interpret=True)` when JAX is installed
  - CLI:    `beanc compile --targets cute,pallas` (fail-closed `--verify-strict` & `--allow-structural-dsl-cert`)
            and `beanc decompile --to cute` / `--to pallas`
  - P4-12a: Lean 4 `Bean.Verified.CuTeLayout` (`verify_cute_layout_strict`) & P1 `strict_v1` proofs
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_source
from bean_emit import emit_cpu, emit_cuda
from bean_emit_cute import (
    CuteSchedule,
    emit_cute_module,
    load_cute_module,
    verify_cute_strict,
)
from bean_emit_pallas import (
    PallasSchedule,
    compile_pallas_callable,
    emit_pallas_module,
    verify_pallas_strict,
)
from bean_interp import bf16_u16_to_f32, f32_to_bf16_u16, f8e4m3_u8_to_f32, interpret_bean
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_tile_ir import classify_tile_program
from bean_typecheck import typecheck_program
from bean_verify_strict import verify_cute_layout_strict, verify_ml_strict

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except Exception:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    HAS_JAX = False


SPEC_ELEM_ASSUME = """
bean elem_assume(X: f32[N], Y_in: f32[N]) -> (Out: f32[N])
  assume N % 8 == 0, N >= 8
{
  par i in 0..N {
    Out[i] := X[i] * 1.5 + Y_in[i] - 0.25
  }
}
"""

SPEC_ROW_RMSNORM = """
bean row_rmsnorm(X: f32[M, D], W: f32[D]) -> (Y: f32[M, D]) {
  par m in 0..M {
    let ss = tile_fold d in 0..D using Sum { X[m, d] * X[m, d] }
    let inv = rsqrt(ss / f32(D) + 0.00001)
    par d in 0..D {
      Y[m, d] := X[m, d] * inv * W[d]
    }
  }
}
"""

SPEC_ROW_SOFTMAX = """
bean row_softmax(X: f32[M, D]) -> (Y: f32[M, D]) {
  par m in 0..M {
    let (mx, denom) = tile_fold d in 0..D using OnlineLSE { lift_lse(X[m, d]) }
    par d in 0..D {
      Y[m, d] := exp(X[m, d] - mx) / denom
    }
  }
}
"""

SPEC_GEMM_BF16 = """
bean gemm_bf16_nt(A: bf16[M, K], B: bf16[N, K]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :])
    }
  }
}
"""

SPEC_GEMM_F32 = """
bean gemm_f32_nt(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :])
    }
  }
}
"""

SPEC_DUAL_SWIGLU = """
bean dual_swiglu_gemm(X: f32[M, K], Wg: f32[N, K], Wu: f32[N, K]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let g = contract(X[m, :], Wg[n, :])
      let u = contract(X[m, :], Wu[n, :])
      Y[m, n] := (g / (1.0 + exp(-g))) * u
    }
  }
}
"""

SPEC_GATHER_GEMM = """
bean p15_gather_gemm(A: f32[M_src, K], W: f32[N, K], idx: i32[K_sel]) -> (Y: f32[K_sel, N]) {
  par m in 0..K_sel {
    let row = clamp_idx(idx[m], M_src)
    par n in 0..N {
      Y[m, n] := contract(A[row, :], W[n, :])
    }
  }
}
"""

SPEC_RAGGED_GEMM = """
bean p15_ragged_gemm(X: f32[TotalTokens, K], W: f32[E, N, K], offsets: i32[E_plus_1]) -> (Y: f32[TotalTokens, N]) {
  par e in 0..E {
    par m in 0..TotalTokens {
      par n in 0..N {
        let s0 = offsets[clamp_idx(e, E_plus_1)]
        let s1 = offsets[clamp_idx(e + 1, E_plus_1)]
        if m >= s0 && m < s1 {
          Y[m, n] := contract(X[m, :], W[e, n, :])
        }
      }
    }
  }
}
"""

SPEC_STREAMING_FP8 = """
bean p17_swiglu_fp8(X: f32[M, K], Wg: f32[N, K], Wu: f32[N, K]) -> (Y_fp8: f8e4m3[M, N], Scale: f32[M], Tap: f32[M, N]) {
  par m in 0..M {
    let amax = tile_fold n in 0..N using Max {
      let g = contract(X[m, :], Wg[n, :])
      let u = contract(X[m, :], Wu[n, :])
      let h = (g / (1.0 + exp(-g))) * u
      abs(h)
    }
    let sc = max(amax, 0.000001) / 448.0
    Scale[m] := sc
    par n in 0..N {
      let g = contract(X[m, :], Wg[n, :])
      let u = contract(X[m, :], Wu[n, :])
      let h = (g / (1.0 + exp(-g))) * u
      Tap[m, n] := h
      Y_fp8[m, n] := quant_f8e4m3(h, sc)
    }
  }
}
"""

SPEC_ATTN_CAUSAL = """
bean p16_attn_causal(Q: f32[B, H, N, D], K: f32[B, H, N, D], V: f32[B, H, N, D], scale: f32) -> (O: f32[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let (m, l, o) = tile_fold kv in 0..N using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]) * scale
          mask(kv <= q, (lift_lse(s), V[b, h, kv, :]), absent)
        }
        par d in 0..D {
          O[b, h, q, d] := o[d] / l
        }
      }
    }
  }
}
"""

SPEC_ATTN_PREFIX_LM = """
bean p16_attn_prefix_lm(Q: bf16[B, H, N, D], K: bf16[B, H, N, D], V: bf16[B, H, N, D], prefix_len: i32, scale: f32) -> (O: f32[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let (m, l, o) = tile_fold kv in 0..N using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]) * scale
          let ok = kv <= q || kv < prefix_len
          mask(ok, (lift_lse(s), V[b, h, kv, :]), absent)
        }
        par d in 0..D {
          O[b, h, q, d] := o[d] / l
        }
      }
    }
  }
}
"""

SPEC_ATTN_BLOCK_MASK_2D = """
bean p16_attn_bmask2d(Q: f32[B, H, N, D], K: f32[B, H, M, D], V: f32[B, H, M, D], bmask: u8[Q_blks, KV_blks], scale: f32) -> (O: f32[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]) * scale
          let qb = clamp_idx(floordiv(q, 16), Q_blks)
          let kb = clamp_idx(floordiv(kv, 16), KV_blks)
          let ok = bmask[qb, kb] != 0
          mask(ok, (lift_lse(s), V[b, h, kv, :]), absent)
        }
        par d in 0..D {
          O[b, h, q, d] := o[d] / l
        }
      }
    }
  }
}
"""


class TestV05PhaseBCuTeBackend(unittest.TestCase):
    """P2-8: CuTe DSL emission, disk-cached loading, and Lean CuTeLayout verification."""

    def test_cute_all_5_classes_and_p0_p1_with_lean_layout_verify(self):
        specs = [
            ("elem_assume", SPEC_ELEM_ASSUME, "elementwise"),
            ("row_rmsnorm", SPEC_ROW_RMSNORM, "row_block"),
            ("gemm_bf16_nt", SPEC_GEMM_BF16, "gemm"),
            ("dual_swiglu_gemm", SPEC_DUAL_SWIGLU, "gemm"),
            ("p15_gather_gemm", SPEC_GATHER_GEMM, "gemm"),
            ("p15_ragged_gemm", SPEC_RAGGED_GEMM, "gemm"),
            ("p17_swiglu_fp8", SPEC_STREAMING_FP8, "streaming_contract_fold"),
            ("p16_attn_prefix_lm", SPEC_ATTN_PREFIX_LM, "attention"),
            ("p16_attn_bmask2d", SPEC_ATTN_BLOCK_MASK_2D, "attention"),
        ]
        for nm, src, exp_kind in specs:
            tp = typecheck_program(parse_bean_source(src))
            tir = classify_tile_program(tp)
            self.assertEqual(tir.kind, exp_kind)
            cute_src = emit_cute_module(tp, nm)
            ast.parse(cute_src)
            self.assertIn("import cutlass.cute as cute", cute_src)
            self.assertIn("@cute.kernel", cute_src)
            self.assertIn("@cute.jit", cute_src)
            self.assertIn(f"def launch_{nm}(", cute_src)
            self.assertIn("1 << 31", cute_src)

            rep = verify_cute_strict(tir, cute_src, run_lean_layout_check=True)
            self.assertTrue(rep.passed, f"CuTe strict verify failed on {nm}: {rep.errors}")
            self.assertIn("structural_dsl_v1", rep.cert_tier)
            if rep.layouts_checked:
                self.assertTrue(rep.lean_layout_verified, f"Expected Lean CuTeLayout verification on {nm}")
                self.assertEqual(rep.cert_tier, "structural_dsl_v1+cute_layout_lean_v1")

    def test_cute_negative_adversarial_rejections(self):
        tp = typecheck_program(parse_bean_source(SPEC_ELEM_ASSUME))
        tir = classify_tile_program(tp)
        good_src = emit_cute_module(tp, "elem_assume")

        # 1. Mid-kernel `return` inside `@cute.kernel` MUST be rejected
        bad_ret = good_src.replace("@cute.kernel\ndef _elem_assume_cute_kernel(", "@cute.kernel\ndef _elem_assume_cute_kernel(")
        lines = bad_ret.splitlines()
        for idx, ln in enumerate(lines):
            if ln.strip().startswith("def _elem_assume_cute_kernel("):
                # Find the closing ): line
                j = idx
                while j < len(lines) and not lines[j].rstrip().endswith(":"):
                    j += 1
                lines.insert(j + 1, "    return")
                break
        rep_ret = verify_cute_strict(tir, "\n".join(lines), run_lean_layout_check=False)
        self.assertFalse(rep_ret.passed, "verify_cute_strict MUST reject mid-kernel return!")

        # 2. Missing 1 << 31 bounds guard MUST be rejected
        bad_31 = good_src.replace("1 << 31", "1 << 62")
        rep_31 = verify_cute_strict(tir, bad_31, run_lean_layout_check=False)
        self.assertFalse(rep_31.passed, "verify_cute_strict MUST reject missing 1 << 31 guard!")

        # 3. Missing `assume` guard MUST be rejected
        bad_ass = good_src.replace("% 8", "% 1")
        rep_ass = verify_cute_strict(tir, bad_ass, run_lean_layout_check=False)
        self.assertFalse(rep_ass.passed, "verify_cute_strict MUST reject missing assume guard!")

        # 4. Aliasing layout `(4, 4)` with stride `(1, 1)` MUST be rejected
        tp_g = typecheck_program(parse_bean_source(SPEC_GEMM_BF16))
        tir_g = classify_tile_program(tp_g)
        good_g = emit_cute_module(tp_g, "gemm_bf16_nt")
        bad_alias = good_g + "\n_bad_layout = cute.make_layout((4, 4), stride=(1, 1))  # buf_len=16\n"
        rep_al = verify_cute_strict(tir_g, bad_alias, run_lean_layout_check=False)
        self.assertFalse(rep_al.passed, "verify_cute_strict MUST reject aliasing CuTe layout!")

        # 5. Out-of-cosize layout MUST be rejected
        bad_oos = good_g + "\n_bad_oos = cute.make_layout((8, 8), stride=(1, 16))  # buf_len=64\n"
        rep_oos = verify_cute_strict(tir_g, bad_oos, run_lean_layout_check=True)
        self.assertFalse(rep_oos.passed, "verify_cute_strict MUST reject out-of-cosize layout!")

    def test_cute_no_exec_and_disk_cache_loading(self):
        # Verify bean_emit_cute.py never calls exec()
        src_path = ROOT / "src" / "bean_emit_cute.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, "exec", "bean_emit_cute.py must NEVER call exec()!")

        # Verify load_cute_module writes a real file on disk so inspect.getsourcelines works
        import inspect
        with tempfile.TemporaryDirectory() as td:
            dummy_src = "def dummy_fn(x):\n    return x + 1\n"
            mod = load_cute_module(dummy_src, kernel_name="dummy_cute_test", cache_dir=td)
            self.assertEqual(mod.dummy_fn(41), 42)
            src_lines, _ = inspect.getsourcelines(mod.dummy_fn)
            self.assertTrue(any("return x + 1" in s for s in src_lines))
            py_files = list(Path(td).glob("*.py"))
            self.assertEqual(len(py_files), 1)


class TestV05PhaseBPallasBackend(unittest.TestCase):
    """P2-9: JAX Pallas emission, static verification, and 600+ live interpret=True differential checks."""

    def test_pallas_all_5_classes_backends_and_negative_rejections(self):
        specs = [
            ("elem_assume", SPEC_ELEM_ASSUME, "elementwise"),
            ("row_rmsnorm", SPEC_ROW_RMSNORM, "row_block"),
            ("row_softmax", SPEC_ROW_SOFTMAX, "row_block"),
            ("gemm_bf16_nt", SPEC_GEMM_BF16, "gemm"),
            ("dual_swiglu_gemm", SPEC_DUAL_SWIGLU, "gemm"),
            ("p15_gather_gemm", SPEC_GATHER_GEMM, "gemm"),
            ("p15_ragged_gemm", SPEC_RAGGED_GEMM, "gemm"),
            ("p17_swiglu_fp8", SPEC_STREAMING_FP8, "streaming_contract_fold"),
            ("p16_attn_prefix_lm", SPEC_ATTN_PREFIX_LM, "attention"),
            ("p16_attn_bmask2d", SPEC_ATTN_BLOCK_MASK_2D, "attention"),
        ]
        for nm, src, exp_kind in specs:
            tp = typecheck_program(parse_bean_source(src))
            tir = classify_tile_program(tp)
            self.assertEqual(tir.kind, exp_kind)
            for backend in ("interpret", "gpu_triton", "mosaic_tpu"):
                p_src = emit_pallas_module(tp, nm, backend=backend, tpu_align_8x128=True)
                ast.parse(p_src)
                self.assertIn("pl.pallas_call(", p_src)
                self.assertIn(f"def run_{nm}(", p_src)
                if backend == "mosaic_tpu":
                    self.assertIn("dimension_semantics=", p_src)
                rep = verify_pallas_strict(tir, p_src)
                self.assertTrue(rep.passed, f"verify_pallas_strict failed on {nm} [{backend}]: {rep.errors}")
                self.assertEqual(rep.cert_tier, "structural_dsl_v1")
                if exp_kind in ("gemm", "streaming_contract_fold", "attention"):
                    self.assertTrue(rep.float32_accum_verified)

        # Negative adversarial rejections
        tp_g = typecheck_program(parse_bean_source(SPEC_GEMM_F32))
        tir_g = classify_tile_program(tp_g)
        good_g = emit_pallas_module(tp_g, "gemm_f32_nt")

        # 1. Dropping float32 dot accumulation MUST be rejected
        bad_acc = good_g.replace("preferred_element_type=jnp.float32", "preferred_element_type=jnp.bfloat16")
        self.assertFalse(verify_pallas_strict(tir_g, bad_acc).passed)

        # 2. Impure write to input Ref inside kernel MUST be rejected
        lines = good_g.splitlines()
        for idx, ln in enumerate(lines):
            if ln.strip().startswith("def _gemm_f32_nt_pallas_kernel("):
                j = idx
                while j < len(lines) and not lines[j].rstrip().endswith(":"):
                    j += 1
                lines.insert(j + 1, "    A_ref[...] = 0.0")
                break
        self.assertFalse(verify_pallas_strict(tir_g, "\n".join(lines)).passed)

        # 3. Missing host `assume` guard MUST be rejected
        tp_e = typecheck_program(parse_bean_source(SPEC_ELEM_ASSUME))
        tir_e = classify_tile_program(tp_e)
        bad_ass = emit_pallas_module(tp_e, "elem_assume").replace("% 8", "% 1")
        self.assertFalse(verify_pallas_strict(tir_e, bad_ass).passed)

    def test_pallas_600_randomised_interpret_differential(self):
        """Run 600+ randomised differential checks under live `pallas_call(..., interpret=True)` when JAX is installed."""
        require_jax = os.environ.get("BEAN_REQUIRE_JAX", "0") == "1"
        if not HAS_JAX:
            if require_jax:
                self.fail("BEAN_REQUIRE_JAX=1 is set, but `jax` could not be imported!")
            # Verify actionable ImportError when jax is absent
            tp_e = typecheck_program(parse_bean_source(SPEC_ELEM_ASSUME))
            with self.assertRaises(ImportError) as ctx:
                compile_pallas_callable(tp_e, "elem_assume", interpret=True)
            self.assertIn("bean-lang[pallas]", str(ctx.exception))
            return

        rng = np.random.default_rng(2025)
        py_rng = random.Random(2025)

        # Precompile 8 diverse Pallas kernels across all 5 TileClassKinds + P1 descriptors
        tp_elem = typecheck_program(parse_bean_source(SPEC_ELEM_ASSUME))
        tp_rms = typecheck_program(parse_bean_source(SPEC_ROW_RMSNORM))
        tp_sm = typecheck_program(parse_bean_source(SPEC_ROW_SOFTMAX))
        tp_gemm = typecheck_program(parse_bean_source(SPEC_GEMM_F32))
        tp_dual = typecheck_program(parse_bean_source(SPEC_DUAL_SWIGLU))
        tp_gath = typecheck_program(parse_bean_source(SPEC_GATHER_GEMM))
        tp_rag = typecheck_program(parse_bean_source(SPEC_RAGGED_GEMM))
        tp_fp8 = typecheck_program(parse_bean_source(SPEC_STREAMING_FP8))
        tp_attn = typecheck_program(parse_bean_source(SPEC_ATTN_CAUSAL))
        tp_bm = typecheck_program(parse_bean_source(SPEC_ATTN_BLOCK_MASK_2D))

        fn_elem = compile_pallas_callable(tp_elem, "elem_assume", interpret=True)
        fn_rms = compile_pallas_callable(tp_rms, "row_rmsnorm", interpret=True)
        fn_sm = compile_pallas_callable(tp_sm, "row_softmax", interpret=True)
        fn_gemm = compile_pallas_callable(tp_gemm, "gemm_f32_nt", interpret=True)
        fn_dual = compile_pallas_callable(tp_dual, "dual_swiglu_gemm", interpret=True)
        fn_gath = compile_pallas_callable(tp_gath, "p15_gather_gemm", interpret=True)
        fn_rag = compile_pallas_callable(tp_rag, "p15_ragged_gemm", interpret=True)
        fn_fp8 = compile_pallas_callable(tp_fp8, "p17_swiglu_fp8", interpret=True)
        fn_attn = compile_pallas_callable(tp_attn, "p16_attn_causal", interpret=True)
        fn_bm = compile_pallas_callable(tp_bm, "p16_attn_bmask2d", interpret=True)

        total_checks = 0

        # 1. 100 randomised elementwise checks
        for _ in range(100):
            N = py_rng.choice([8, 16, 24, 32, 48])
            X = rng.standard_normal(N).astype(np.float32)
            Y_in = rng.standard_normal(N).astype(np.float32)
            out = np.asarray(fn_elem(jnp.asarray(X), jnp.asarray(Y_in)))
            ref = interpret_bean(tp_elem, {"X": X.tolist(), "Y_in": Y_in.tolist()}, {"N": N})["Out"]
            np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
            total_checks += 1

        # 2. 100 randomised row_block RMSNorm & OnlineLSE Softmax checks
        for i in range(100):
            M = py_rng.choice([2, 3, 5, 8])
            D = py_rng.choice([4, 8, 13, 16])
            X = (rng.standard_normal((M, D)) * 0.7).astype(np.float32)
            if i % 2 == 0:
                W = rng.standard_normal(D).astype(np.float32)
                out = np.asarray(fn_rms(jnp.asarray(X), jnp.asarray(W)))
                ref = np.asarray(interpret_bean(tp_rms, {"X": X.ravel().tolist(), "W": W.tolist()}, {"M": M, "D": D})["Y"]).reshape(M, D)
                np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
            else:
                out = np.asarray(fn_sm(jnp.asarray(X)))
                ref = np.asarray(interpret_bean(tp_sm, {"X": X.ravel().tolist()}, {"M": M, "D": D})["Y"]).reshape(M, D)
                np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
            total_checks += 1

        # 3. 100 randomised GEMM & dual-contract SwiGLU checks
        for i in range(100):
            M = py_rng.choice([3, 5, 8])
            N = py_rng.choice([4, 7, 10])
            K = py_rng.choice([4, 8, 12])
            A = (rng.standard_normal((M, K)) * 0.5).astype(np.float32)
            if i % 2 == 0:
                B = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
                out = np.asarray(fn_gemm(jnp.asarray(A), jnp.asarray(B)))
                ref = np.asarray(interpret_bean(tp_gemm, {"A": A.ravel().tolist(), "B": B.ravel().tolist()}, {"M": M, "N": N, "K": K})["C"]).reshape(M, N)
                np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
            else:
                Wg = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
                Wu = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
                out = np.asarray(fn_dual(jnp.asarray(A), jnp.asarray(Wg), jnp.asarray(Wu)))
                ref = np.asarray(interpret_bean(tp_dual, {"X": A.ravel().tolist(), "Wg": Wg.ravel().tolist(), "Wu": Wu.ravel().tolist()}, {"M": M, "N": N, "K": K})["Y"]).reshape(M, N)
                np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
            total_checks += 1

        # 4. 100 randomised P1-5 Gather & Ragged CSR GEMM checks
        for i in range(100):
            if i % 2 == 0:
                M_src = py_rng.choice([4, 7])
                K_sel = py_rng.choice([3, 6])
                N = py_rng.choice([4, 7])
                K = py_rng.choice([4, 8])
                A = (rng.standard_normal((M_src, K)) * 0.5).astype(np.float32)
                W = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
                idx = np.array([py_rng.randint(-2, M_src + 2) for _ in range(K_sel)], dtype=np.int32)
                out = np.asarray(fn_gath(jnp.asarray(A), jnp.asarray(W), jnp.asarray(idx)))
                ref = np.asarray(interpret_bean(tp_gath, {"A": A.ravel().tolist(), "W": W.ravel().tolist(), "idx": idx.tolist()}, {"M_src": M_src, "K": K, "N": N, "K_sel": K_sel})["Y"]).reshape(K_sel, N)
                np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
            else:
                Tot = py_rng.choice([5, 8])
                E = 3
                N = py_rng.choice([4, 6])
                K = 4
                X = (rng.standard_normal((Tot, K)) * 0.5).astype(np.float32)
                W = (rng.standard_normal((E, N, K)) * 0.5).astype(np.float32)
                p1 = py_rng.randint(0, Tot)
                p2 = py_rng.randint(p1, Tot)
                offs = np.array([0, p1, p2, Tot], dtype=np.int32)
                out = np.asarray(fn_rag(jnp.asarray(X), jnp.asarray(W), jnp.asarray(offs)))
                ref = np.asarray(interpret_bean(tp_rag, {"X": X.ravel().tolist(), "W": W.ravel().tolist(), "offsets": offs.tolist()}, {"TotalTokens": Tot, "K": K, "E": E, "N": N, "E_plus_1": E + 1})["Y"]).reshape(Tot, N)
                np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
            total_checks += 1

        # 5. 100 randomised P1-7 FP8 SwiGLU checks
        for _ in range(100):
            M = py_rng.choice([2, 4])
            N = py_rng.choice([4, 8])
            K = py_rng.choice([4, 8])
            X = (rng.standard_normal((M, K)) * 0.4).astype(np.float32)
            Wg = (rng.standard_normal((N, K)) * 0.4).astype(np.float32)
            Wu = (rng.standard_normal((N, K)) * 0.4).astype(np.float32)
            y_fp8, sc, tap = fn_fp8(jnp.asarray(X), jnp.asarray(Wg), jnp.asarray(Wu))
            ref = interpret_bean(tp_fp8, {"X": X.ravel().tolist(), "Wg": Wg.ravel().tolist(), "Wu": Wu.ravel().tolist()}, {"M": M, "N": N, "K": K})
            np.testing.assert_allclose(np.asarray(sc), ref["Scale"], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(np.asarray(tap).ravel(), ref["Tap"], rtol=1e-4, atol=1e-4)
            self.assertEqual(np.asarray(y_fp8).shape, (M, N))
            total_checks += 1

        # 6. 105 randomised P1-6 FlashAttention (causal & 2D block-mask including all-masked rows)
        for i in range(105):
            B, H, D = 1, 2, 8
            scale = float(D ** -0.5)
            if i % 2 == 0:
                N = py_rng.choice([4, 8, 12])
                Q = (rng.standard_normal((B, H, N, D)) * 0.5).astype(np.float32)
                K = (rng.standard_normal((B, H, N, D)) * 0.5).astype(np.float32)
                V = (rng.standard_normal((B, H, N, D)) * 0.5).astype(np.float32)
                out = np.asarray(fn_attn(jnp.asarray(Q), jnp.asarray(K), jnp.asarray(V), scale))
                ref = np.asarray(interpret_bean(tp_attn, {"Q": Q.ravel().tolist(), "K": K.ravel().tolist(), "V": V.ravel().tolist(), "scale": scale}, {"B": B, "H": H, "N": N, "D": D})["O"]).reshape(B, H, N, D)
                np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
            else:
                N = M = 32
                Q = (rng.standard_normal((B, H, N, D)) * 0.5).astype(np.float32)
                K = (rng.standard_normal((B, H, M, D)) * 0.5).astype(np.float32)
                V = (rng.standard_normal((B, H, M, D)) * 0.5).astype(np.float32)
                bmask = np.array([[2, 0], [0, 0]], dtype=np.uint8)
                out = np.asarray(fn_bm(jnp.asarray(Q), jnp.asarray(K), jnp.asarray(V), jnp.asarray(bmask), scale))
                self.assertTrue(np.isfinite(out).all())
                self.assertEqual(float(np.max(np.abs(out[:, :, 16:, :]))), 0.0)
            total_checks += 1

        self.assertGreaterEqual(total_checks, 600)


class TestV05PhaseBCliAndLeanCuTeLayout(unittest.TestCase):
    """CLI `beanc compile/decompile` wiring, Lean `CuTeLayout`, and P1 `strict_v1` proofs."""

    def test_beanc_compile_and_decompile_cute_pallas_and_fail_closed_strict(self):
        beanc = str(ROOT / "src" / "beanc.py")
        spec_file = str(ROOT / "examples" / "bf16_linear_gelu.bean")

        with tempfile.TemporaryDirectory() as td:
            # 1. Fail-closed: `--verify-strict` WITHOUT `--allow-structural-dsl-cert` MUST fail on cute/pallas/triton
            r_fail = subprocess.run(
                [sys.executable, beanc, "compile", spec_file, "--targets", "cute,pallas", "--verify-strict", "--out-dir", td],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_fail.returncode, 0, "beanc --verify-strict must fail closed on cute,pallas without opt-in flag!")
            self.assertIn("--allow-structural-dsl-cert", r_fail.stderr)

            # 2. Opt-in: `--verify-strict --allow-structural-dsl-cert` MUST pass and stamp `structural_dsl_v1`
            r_ok = subprocess.run(
                [
                    sys.executable, beanc, "compile", spec_file,
                    "--targets", "cute,pallas,triton",
                    "--verify-strict", "--allow-structural-dsl-cert",
                    "--out-dir", td,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_ok.returncode, 0, f"beanc compile failed:\n{r_ok.stdout}\n{r_ok.stderr}")
            self.assertTrue((Path(td) / "bf16_linear_gelu_cute.py").exists())
            self.assertTrue((Path(td) / "bf16_linear_gelu_pallas.py").exists())
            self.assertTrue((Path(td) / "bf16_linear_gelu_triton.py").exists())
            manifest = json.loads((Path(td) / "bf16_linear_gelu_manifest.json").read_text(encoding="utf-8"))
            for tgt in ("pallas", "triton"):
                sv = manifest["targets"][tgt]["strict_verify"]
                self.assertEqual(sv["cert_tier"], "structural_dsl_v1")
                self.assertNotEqual(sv["cert_tier"], "target_validator_v1")
                self.assertTrue(sv["passed"])
            sv_cute = manifest["targets"]["cute"]["strict_verify"]
            self.assertEqual(sv_cute["cert_tier"], "structural_dsl_v1+cute_layout_lean_v1")
            self.assertNotEqual(sv_cute["cert_tier"], "target_validator_v1")
            self.assertTrue(sv_cute["passed"])
            self.assertTrue(sv_cute["lean_layout_verified"])

            # 2b. Fail-closed CLI check: strip `lake` from PATH and point BEAN_LEAN_DIR to an empty dir -> MUST fail!
            with tempfile.TemporaryDirectory() as td_nolean, tempfile.TemporaryDirectory() as td_out_fail:
                env_no_lean = dict(os.environ)
                env_no_lean["PATH"] = "/usr/bin:/bin"
                env_no_lean["BEAN_LEAN_DIR"] = td_nolean
                r_no_lean = subprocess.run(
                    [
                        sys.executable, beanc, "compile", spec_file,
                        "--targets", "cute",
                        "--verify-strict", "--allow-structural-dsl-cert",
                        "--out-dir", td_out_fail,
                    ],
                    capture_output=True,
                    text=True,
                    env=env_no_lean,
                )
                self.assertNotEqual(
                    r_no_lean.returncode,
                    0,
                    f"beanc --targets cute --verify-strict --allow-structural-dsl-cert MUST fail closed when lake/Lean is missing!\nstdout={r_no_lean.stdout}\nstderr={r_no_lean.stderr}",
                )
                self.assertIn("BEAN_LEAN_DIR", r_no_lean.stderr)
                self.assertIn("lake", r_no_lean.stderr)
                self.assertFalse(
                    (Path(td_out_fail) / "bf16_linear_gelu_cute.py").exists(),
                    "Fail-closed CLI must NOT write cute output file when Lean verification did not complete",
                )

            # 3. `beanc decompile --to cute` and `--to pallas`
            for to_tgt, marker in [("cute", "@cute.kernel"), ("pallas", "pl.pallas_call(")]:
                out_p = Path(td) / f"dec_{to_tgt}.py"
                r_dec = subprocess.run(
                    [sys.executable, beanc, "decompile", spec_file, "--to", to_tgt, "-o", str(out_p)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_dec.returncode, 0, r_dec.stderr)
                txt = out_p.read_text(encoding="utf-8")
                ast.parse(txt)
                self.assertIn(marker, txt)

    def test_lean_cute_layout_strict_and_p1_strict_v1(self):
        # 1. Direct Lean `CuTeLayout.checkLayoutSafe` positive & negative checks
        r_ok = verify_cute_layout_strict([(64, 1), (32, 64)], buf_len=2048, check_2d_injective=True)
        self.assertTrue(r_ok.ok, f"Expected Lean CuTeLayout safe: {r_ok.error}")

        r_pad = verify_cute_layout_strict([(64, 1), (32, 72)], buf_len=64 + 31 * 72, check_2d_injective=True)
        self.assertTrue(r_pad.ok, f"Expected padded 2D SMEM layout safe: {r_pad.error}")

        r_oob = verify_cute_layout_strict([(64, 1), (32, 72)], buf_len=2048, check_2d_injective=True)
        self.assertFalse(r_oob.ok, "Out-of-cosize layout MUST be rejected by Lean CuTeLayout!")

        r_alias = verify_cute_layout_strict([(64, 1), (32, 32)], buf_len=4096, check_2d_injective=True)
        self.assertFalse(r_alias.ok, "Aliasing 2D layout (ld < minor_dim) MUST be rejected by Lean CuTeLayout!")

        # 2. P1 strict_v1 proofs (`target_validator_v1`) for P1-5 CPU gather, P1-6 Prefix-LM, and P1-7 Pattern-2B FP8
        for label, src, tgt in [
            ("p15_gather_cpu", SPEC_GATHER_GEMM, "cpu"),
            ("p16_prefix_lm_cuda", SPEC_ATTN_PREFIX_LM, "cuda"),
            ("p17_swiglu_fp8_cuda", SPEC_STREAMING_FP8, "cuda"),
        ]:
            prog = parse_bean_source(src)
            tp = typecheck_program(prog)
            sch = derive_schedule_schema(tp, target=tgt)
            km = lower_typed_program(tp, tgt, sch.unpack(sch.default_vector()), sch.default_vector())
            code = emit_cpu(km, prog.name) if tgt == "cpu" else emit_cuda(km, prog.name)
            sres = verify_ml_strict(prog, km, code, kernel_name=prog.name)
            self.assertTrue(sres.ok, f"P1 strict_v1 failed for {label}: {sres.error}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
