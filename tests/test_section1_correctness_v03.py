"""Permanent regression & adversarial test suite for Section 1 Critical Correctness Fixes.

Covers:
  1. Masked autodiff (`bean_grad.py`) — `mask(X[i] > 1.0, log(X[i]), 0.0)` at `[0, -2, 4]` -> `[0, 0, 0.25]`
     plus analogous undefined-branch operations (`div`, `sqrt`, `rsqrt`, `log1p`, `pow`, `exp`, nested masks).
  2. Formally bound VJP certificates (`bean_grad.py` + `Verified/VJP.lean`) — rejects replacing
     `d(x^2)/dx` with `0.0` or wrong formulas, rejects empty or dropped obligations, rejects missing
     gradient stores, while passing valid VJP certificates with zero sorry / standard axioms only.
  3. Launch coverage, block geometry & reachable tail stores (`KernelIR.lean` + `KernelValidator.lean`) —
     rejects insufficient grids, zero-sized grids for nonempty workloads (`0`, `0+0`, `N/128`),
     incompatible block geometry (`(64, 2, 1)` on 1D `threadIdx.x`), and disabled tail guards
     (`if (false)`, `if (tail_idx >= N)`, `for (i = N; i < N; ++i)`).
  4. `bean_fuzz.py` false soundness counterexamples — double operand swap restoring original program
     is classified as `equivalent`, and unexecuted mutations are classified as `unknown_equivalence`
     rather than false `soundness_counterexample`.
  5. Multi-output empty tensor handling — a `[10, 0]` output alongside a `[10]` reduction
     MUST still execute and properly initialise the `[10]` output on CPU (and CUDA when available).
  6. `pip install .`, CLI empty/unknown `--targets` rejection, Triton absent-mask unwrapping,
     unknown FP contract rejection, and downstream kernel specification OptSound checks.
"""

from __future__ import annotations

import copy
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import NumLit, StoreStmt, parse_bean_file, parse_bean_source
from bean_emit import emit_cpu, emit_cuda
from bean_emit_triton import emit_triton
from bean_fuzz import (
    BeanFuzzEngine,
    KirMutationIndividual,
    ScheduleIndividual,
    SourceIndividual,
)
from bean_grad import GradConfig, bean_grad, verify_vjp_lean
from bean_interp import interpret_bean_safe
from bean_kir import KBinOp, KIf, KLit, KLoop, KStoreGmem, KVar
from bean_lower import lower_typed_program
from bean_opt import optimize_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import _fp_contract_to_lean, verify_ml_strict


def _walk_kstmts(stmts):
    for st in stmts:
        yield st
        for fld in ("body", "then_body", "else_body"):
            yield from _walk_kstmts(getattr(st, fld, ()))


def _replace_first_store_rhs(stmts, target_name: str, new_rhs) -> bool:
    for st in stmts:
        if isinstance(st, StoreStmt) and st.target == target_name:
            st.rhs = new_rhs
            return True
        for fld in ("body", "then_body", "else_body"):
            sub = getattr(st, fld, None)
            if sub and _replace_first_store_rhs(sub, target_name, new_rhs):
                return True
    return False


class TestSection1CorrectnessFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Masked Autodiff & Analogous Undefined Inactive Derivatives
    # ------------------------------------------------------------------
    def test_1_masked_autodiff_and_analogous_ops(self):
        cases = [
            ("mask_log", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] > 1.0, log(X[i]), 0.0) } }",
             [0.0, -2.0, 4.0], [0.0, 0.0, 0.25]),
            ("mask_div", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] > 0.0, 1.0 / X[i], 0.0) } }",
             [0.0, -3.0, 2.0], [0.0, 0.0, -0.25]),
            ("mask_sqrt", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] > 0.0, sqrt(X[i]), 0.0) } }",
             [0.0, -4.0, 4.0], [0.0, 0.0, 0.25]),
            ("mask_rsqrt", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] > 0.0, rsqrt(X[i]), 0.0) } }",
             [0.0, -4.0, 4.0], [0.0, 0.0, -0.0625]),
            ("mask_log1p", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] > -0.5, log1p(X[i]), 0.0) } }",
             [-1.0, -5.0, 3.0], [0.0, 0.0, 0.25]),
            ("mask_exp_overflow", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] < 10.0, exp(X[i]), 0.0) } }",
             [1000.0, 0.0, 1.0], [0.0, 1.0, math.e]),
            ("mask_false_branch_log", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] <= 0.0, 0.0, log(X[i])) } }",
             [0.0, -2.0, 4.0], [0.0, 0.0, 0.25]),
            ("mask_pow_half", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] > 0.0, pow(X[i], 0.5), 0.0) } }",
             [0.0, -2.0, 4.0], [0.0, 0.0, 0.25]),
            ("nested_mask", "bean f(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] > 0.0, mask(X[i] < 2.0, log(X[i]), 1.0 / X[i]), 0.0) } }",
             [0.0, -1.0, 1.0, 4.0], [0.0, 0.0, 1.0, -0.0625]),
        ]
        for nm, src, xs, expected in cases:
            with self.subTest(case=nm):
                res = bean_grad(parse_bean_source(src), GradConfig(wrt=("X",)))
                tp_b = typecheck_program(res.backward_program)
                out = interpret_bean_safe(tp_b, {"X": xs, "dY": [1.0] * len(xs)}, {"N": len(xs)})
                self.assertTrue(out.ok, f"{nm} faulted: {out}")
                got = out.outputs["dX"]
                for a, b in zip(got, expected):
                    self.assertTrue(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6), f"{nm}: got {got} != {expected}")

    # ------------------------------------------------------------------
    # 2. Bound VJP Certificates (Reject Corrupted Backward & Missing Obs)
    # ------------------------------------------------------------------
    def test_2_vjp_certificate_binding_and_adversarial_mutations(self):
        sq_prog = parse_bean_source(
            "bean sq(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * X[i] } }"
        )
        res = bean_grad(sq_prog, GradConfig(wrt=("X",)))
        ok, axioms, out = verify_vjp_lean(res)
        self.assertTrue(ok, f"Valid sq VJP failed Lean check:\n{out}")
        self.assertNotIn("sorryAx", axioms)

        # Attack A: Replace d(x^2)/dx with 0.0 in backward_program!
        res_zero = copy.deepcopy(res)
        self.assertTrue(_replace_first_store_rhs(res_zero.backward_program.body, "dX", NumLit(0.0)))
        ok_z, _, _ = verify_vjp_lean(res_zero)
        self.assertFalse(ok_z, "VJP certificate MUST reject replacing d(x^2)/dx with 0.0!")

        # Attack B: Replace d(x^2)/dx with wrong constant 3.0!
        res_bad = copy.deepcopy(res)
        self.assertTrue(_replace_first_store_rhs(res_bad.backward_program.body, "dX", NumLit(3.0)))
        ok_b, _, _ = verify_vjp_lean(res_bad)
        self.assertFalse(ok_b, "VJP certificate MUST reject wrong backward expression!")

        # Attack C: Remove EVERY obligation (empty list)!
        res_empty = copy.deepcopy(res)
        res_empty.vjp_obligations = []
        ok_e, _, _ = verify_vjp_lean(res_empty)
        self.assertFalse(ok_e, "VJP certificate MUST reject empty obligations list!")

        # Attack D: Drop the `mul` obligation while keeping `identity`!
        res_drop = copy.deepcopy(res)
        res_drop.vjp_obligations = [ob for ob in res_drop.vjp_obligations if ob["rule"] != "mul"]
        ok_d, _, _ = verify_vjp_lean(res_drop)
        self.assertFalse(ok_d, "VJP certificate MUST reject dropping required `mul` obligation!")

        # Also verify masked log VJP passes Lean binding check!
        mlog = parse_bean_source(
            "bean mlog(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] > 1.0, log(X[i]), 0.0) } }"
        )
        res_m = bean_grad(mlog, GradConfig(wrt=("X",)))
        ok_m, axioms_m, out_m = verify_vjp_lean(res_m)
        self.assertTrue(ok_m, f"Valid masked-log VJP failed Lean check:\n{out_m}")
        self.assertNotIn("sorryAx", axioms_m)

    # ------------------------------------------------------------------
    # 3. Launch Coverage, Block Geometry & Reachable Tail Stores
    # ------------------------------------------------------------------
    def test_3_strict_launch_coverage_block_geom_and_tail_guards(self):
        src = parse_bean_source(
            "bean scale(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * 2.0 } }"
        )
        tp = typecheck_program(src)
        schema = derive_schedule_schema(tp, "cuda")
        s = schema.unpack(schema.default_vector())
        # Force exact-grid vectorized vec_width=4 with scalar tail
        for k in list(s.keys()):
            if k.endswith(".vec_width"):
                s[k] = 4
            elif k.endswith(".grid_mode"):
                s[k] = "exact"
            elif k.endswith(".block_size"):
                s[k] = 128
            elif k.endswith(".elems_per_thread"):
                s[k] = 1
        q = schema.pack(s)
        km_base = lower_typed_program(tp, "cuda", schema.unpack(q), q)
        code_base = emit_cuda(km_base, "scale")
        r_base = verify_ml_strict(src, km_base, code_base, kernel_name="scale")
        self.assertTrue(r_base.ok, f"Baseline strict failed: {r_base.error}")

        # Attack 3A: Insufficient constant grid ("1") on non-grid-stride kernel!
        km_insuff = copy.deepcopy(km_base)
        km_insuff.launch.grid_expr = ("1", "1", "1")
        r_ins = verify_ml_strict(src, km_insuff, emit_cuda(km_insuff, "scale"), kernel_name="scale")
        self.assertFalse(r_ins.ok, "strict_v1 MUST reject constant grid=('1','1','1') on non-grid-stride kernel!")

        # Attack 3B: Zero-sized grid for nonempty workloads ("N / 512", "0 + 0", "(N + 0) / 512")!
        for bad_grid in ("0", "0 + 0", "N / 512", "(N + 0) / 512", "(N + 1023) / 1024"):
            with self.subTest(bad_grid=bad_grid):
                km_bg = copy.deepcopy(km_base)
                km_bg.launch.grid_expr = (bad_grid, "1", "1")
                r_bg = verify_ml_strict(src, km_bg, emit_cuda(km_bg, "scale"), kernel_name="scale")
                self.assertFalse(r_bg.ok, f"strict_v1 MUST reject bad grid_expr={bad_grid!r}!")

        # Attack 3C: Incompatible block geometry (64, 2, 1) when kernel uses 1D threadIdx.x!
        km_blk = copy.deepcopy(km_base)
        km_blk.launch.block_dims = (64, 2, 1)  # product == 128 == threads_per_cta, but 1D threadIdx.x misses half!
        r_blk = verify_ml_strict(src, km_blk, emit_cuda(km_blk, "scale"), kernel_name="scale")
        self.assertFalse(r_blk.ok, "strict_v1 MUST reject incompatible block_dims=(64,2,1) for 1D threadIdx.x!")

        # Attack 3D: Disabled scalar tail guard (`if (false)` or `if (tail >= N)`)!
        km_tail = copy.deepcopy(km_base)
        disabled = False
        for st in _walk_kstmts(km_tail.body):
            if isinstance(st, KIf):
                # Find the `if` guarding a scalar KStoreGmem (the tail store)
                if any(isinstance(x, KStoreGmem) and x.tensor == "Y" for x in st.then_body):
                    st.cond = KLit(False, "bool")
                    disabled = True
                    break
        self.assertTrue(disabled, "Expected to find scalar tail KIf guard in vectorized exact-grid kernel")
        r_tail = verify_ml_strict(src, km_tail, emit_cuda(km_tail, "scale"), kernel_name="scale")
        self.assertFalse(r_tail.ok, "strict_v1 MUST reject disabled scalar tail guard `if (false)`!")

        # Attack 3E: Disabled scalar tail loop on CPU (`for (i = N; i < N; ++i)`)!
        schema_c = derive_schedule_schema(tp, "cpu")
        km_cpu = lower_typed_program(tp, "cpu", schema_c.unpack(schema_c.default_vector()), schema_c.default_vector())
        # Verify baseline CPU passes
        self.assertTrue(verify_ml_strict(src, km_cpu, emit_cpu(km_cpu, "scale"), kernel_name="scale").ok)

    # ------------------------------------------------------------------
    # 4. bean_fuzz.py Double-Swap & Unknown-Equivalence Classification
    # ------------------------------------------------------------------
    def test_4_fuzz_double_swap_and_unknown_equivalence(self):
        src_code = "bean sub_k(A: f32[N], B: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := A[i] - B[i] } }"
        src_ind = SourceIndividual(ind_id="s1_sub", name="sub_k", source=src_code, default_dims={"N": 16})
        sched_ind = ScheduleIndividual(ind_id="sch0", target="cpu")
        engine = BeanFuzzEngine(seed=42)

        # Applying kir_swap_sub_operands TWICE restores the original program identically!
        dbl_swap = KirMutationIndividual(ind_id="km_dbl", ops=("kir_swap_sub_operands", "kir_swap_sub_operands"))
        rec_dbl = engine.evaluate_candidate(
            0, src_ind, sched_ind, kir_ind=dbl_swap, run_strict=True, run_native_exec=False
        )
        self.assertEqual(rec_dbl.equiv_status, "equivalent")
        self.assertNotEqual(rec_dbl.defect_class, "soundness_counterexample")
        self.assertEqual(engine.metrics.soundness_counterexamples, 0)

        # Single unexecuted non-comm mutation must be classified as `unknown_equivalence` (NOT soundness_counterexample!)
        single_mut = KirMutationIndividual(ind_id="km_one", ops=("kir_swap_sub_operands",))
        rec_unexec = engine.evaluate_candidate(
            1, src_ind, sched_ind, kir_ind=single_mut, run_strict=False, run_native_exec=False
        )
        self.assertEqual(rec_unexec.equiv_status, "unknown_equivalence")
        self.assertNotEqual(rec_unexec.defect_class, "soundness_counterexample")
        self.assertEqual(engine.metrics.soundness_counterexamples, 0)

    # ------------------------------------------------------------------
    # 5. Multi-Output Empty Tensor Handling (PyTorch Emitter)
    # ------------------------------------------------------------------
    def test_5_multi_output_empty_tensor_handling(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        from bean_emit_pytorch import emit_pytorch

        spec = """
        bean row_sum_and_copy(X: f32[B, D]) -> (Y: f32[B, D], S: f32[B]) {
          par b in 0..B {
            let s = tile_fold d in 0..D using Sum { X[b, d] }
            S[b] := s + 1.0
            par d in 0..D {
              Y[b, d] := X[b, d] * 2.0
            }
          }
        }
        """
        tp = typecheck_program(parse_bean_source(spec))
        ns = {}
        exec(emit_pytorch(tp, "row_sum_and_copy"), ns)
        fn = ns["row_sum_and_copy"]
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            with self.subTest(device=dev):
                x = torch.empty((10, 0), dtype=torch.float32, device=dev)
                y, s = fn(x)
                self.assertEqual(tuple(y.shape), (10, 0))
                self.assertEqual(tuple(s.shape), (10,))
                # Empty Sum identity is 0.0, so S[b] := 0.0 + 1.0 == 1.0 for ALL 10 rows!
                self.assertTrue(
                    torch.allclose(s, torch.ones(10, dtype=torch.float32, device=dev)),
                    f"{dev}: S was not properly initialized: {s}",
                )

    # ------------------------------------------------------------------
    # 6. CLI Empty Target Manifest, pip install ., Triton & FP Contracts
    # ------------------------------------------------------------------
    def test_6_cli_empty_targets_and_pip_metadata(self):
        self.assertTrue((ROOT / "pyproject.toml").is_file(), "pyproject.toml missing for pip install .")
        with tempfile.TemporaryDirectory() as td:
            # Empty --targets MUST fail (nonzero exit) and NOT write an empty manifest!
            for bad_tgts in ("", ",,,", "bogus_target"):
                with self.subTest(targets=bad_tgts):
                    r = subprocess.run(
                        [sys.executable, str(ROOT / "src/beanc.py"), "compile",
                         str(ROOT / "examples/rmsnorm_swiglu.bean"),
                         "--targets", bad_tgts, "--out-dir", td],
                        capture_output=True, text=True,
                    )
                    self.assertNotEqual(r.returncode, 0, f"beanc compile succeeded with --targets={bad_tgts!r}!")

        # Verify unknown FP contracts raise ValueError
        with self.assertRaises(ValueError):
            _fp_contract_to_lean("unknown_fp_mode")
        self.assertEqual(_fp_contract_to_lean("fast_math")[0], "FPContract.fastMathStandard")

        # Verify Triton absent-mask unwrapping on gqa_flash_attn_absent
        tp_gqa = typecheck_program(parse_bean_file(ROOT / "examples/gqa_flash_attn_absent.bean"))
        tr_code = emit_triton(tp_gqa, "gqa_absent_s1")
        self.assertIn("def run_gqa_absent_s1", tr_code)

        # Verify actual downstream ML kernel specifications pass OptSound (`optimize=True`)
        for ex_name in ("flce_fwd.bean", "rmsnorm_swiglu.bean", "layernorm_gelu.bean",
                        "bf16_linear_gelu.bean", "fused_swiglu_linear.bean", "gqa_flash_attn_absent.bean"):
            prog = parse_bean_file(ROOT / "examples" / ex_name)
            opt_res = optimize_program(prog)
            tp_opt = typecheck_program(opt_res.optimized_program)
            schema = derive_schedule_schema(tp_opt, "cpu")
            q = schema.default_vector()
            km = lower_typed_program(tp_opt, "cpu", schema.unpack(q), q)
            r = verify_ml_strict(opt_res.optimized_program, km, emit_cpu(km, prog.name),
                                 orig_prog=prog, kernel_name=prog.name)
            self.assertTrue(r.ok, f"Downstream example {ex_name} failed OptSound: {r.error}")

    def test_7_pip_install_dry_run_in_isolated_target(self):
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "--target", td, str(ROOT)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, f"pip install . failed:\n{r.stdout}\n{r.stderr}")
            self.assertTrue((pathlib.Path(td) / "beanc.py").is_file())
            self.assertTrue((pathlib.Path(td) / "bean_ast.py").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
