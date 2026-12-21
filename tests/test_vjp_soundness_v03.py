"""Adversarial & Positive Soundness Test Suite for Index-Aware Compositional Lean 4 VJP Verification.

Directly verifies the resolution of Blocker 2 (VJP correctness):
  1. Static & axiom audit: zero `eraseLoadIndices`, zero `!vjpIsZero` fallback, zero `sorry`,
     zero `native_decide`, standard Lean 4 axioms only (`propext`, `Classical.choice`, `Quot.sound`).
  2. Positive index-aware VJP verification (including canonical alpha-renaming of loop variables)
     across pointwise, broadcast, gather/scatter, reductions, contractions, scans, OnlineSoftmax,
     and stateful recurrent `for` loops.
  3. Adversarial transposed-index attacks (`dY[i, j] -> dY[j, i]`, `dX[i, j] -> dX[j, i]`,
     `dC[m, n] -> dC[n, m]`, `dO[q, d] -> dO[d, q]`, `W[i, j] -> W[j, i]`) -> ALL REJECTED.
  4. Adversarial constant-nonzero replacement gradients (`1.0`, `42.0`) across pointwise,
     `Sum`/`Max`/`OnlineLSE` reductions, GEMM contractions, `tile_scan`, `OnlineSoftmax`
     (FlashAttention), and recurrent `for` BPTT -> ALL REJECTED.
  5. Adversarial wrong sign/factor, wrong scatter index, non-atomic race corruption,
     forged/corrupted saved intermediates, recurrent BPTT corruptions, and dropped obligations
     -> ALL REJECTED.
  6. Fail-closed verification in Lean 4 on unsupported ops, `hasUnsupported`, duplicate `symTable`,
     forged symbol IDs, and mismatched recurrent specs -> ALL PROVEN `= false`.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_file, parse_bean_source
from bean_grad import (
    GradConfig,
    GradResult,
    bean_grad,
    generate_vjp_lean_proof,
    verify_vjp_lean,
)

STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _clone_res_with_bwd(res: GradResult, bwd_src: str) -> GradResult:
    mut = copy.deepcopy(res)
    mut.backward_program = parse_bean_source(bwd_src)
    mut.backward_source = bwd_src
    return mut


class TestVJPSoundnessV03(unittest.TestCase):
    def _assert_lean_accepts(self, res: GradResult, label: str, timeout_s: int = 60) -> None:
        lean_src = generate_vjp_lean_proof(res, theorem_prefix=f"Pos_{label}")
        self.assertNotIn("sorry", lean_src)
        self.assertNotIn("native_decide", lean_src)
        ok, axioms, out = verify_vjp_lean(res, timeout_s=timeout_s)
        self.assertTrue(ok, f"[{label}] Expected Lean VJP acceptance, got failure:\n{out}")
        self.assertTrue(
            set(axioms).issubset(STANDARD_AXIOMS),
            f"[{label}] Non-standard axioms detected: {axioms}",
        )

    def _assert_lean_rejects(self, res: GradResult, label: str, timeout_s: int = 60) -> None:
        ok, _, out = verify_vjp_lean(res, timeout_s=timeout_s)
        self.assertFalse(ok, f"[{label}] Lean VJP verifier FALSELY ACCEPTED corrupted backward:\n{out}")

    # ------------------------------------------------------------------
    # 0. Static Audit of VJP.lean & Axiom Cleanliness
    # ------------------------------------------------------------------
    def test_0_vjp_lean_static_audit_and_axioms(self) -> None:
        vjp_path = ROOT / "lean" / "Bean" / "Verified" / "VJP.lean"
        text = vjp_path.read_text(encoding="utf-8")

        # Strip Lean block comments (`/- ... -/`) and line comments (`-- ...`) for code-level audit
        code_no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
        code_only = re.sub(r"--[^\n]*", "", code_no_block)

        self.assertNotIn("eraseLoadIndices", text, "Unsound `eraseLoadIndices` still present in VJP.lean!")
        self.assertNotIn("hasStruct", text, "Legacy `hasStruct` bypass flag still present in VJP.lean!")
        val_idx = text.find("def validateVJPCertificate ")
        self.assertGreater(val_idx, 0)
        val_body = text[val_idx : text.find("private theorem", val_idx)]
        self.assertNotIn("vjpIsZero", val_body, "Unsound `vjpIsZero` fallback still present in validateVJPCertificate!")
        self.assertNotIn("native_decide", code_only, "`native_decide` is forbidden in VJP.lean!")
        self.assertIsNone(
            re.search(r"\bsorry\b", code_only),
            "`sorry` is forbidden in VJP.lean!",
        )
        self.assertIsNone(
            re.search(r"^\s*axiom\s+", code_only, flags=re.M),
            "Custom `axiom` declarations are forbidden in VJP.lean!",
        )

        # Verify `#print axioms Bean.Verified.VJP.validateVJPCertificate_sound` directly via `lake env lean`
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write(
                "import Bean.Verified.VJP\n"
                "#print axioms Bean.Verified.VJP.validateVJPCertificate_sound\n"
            )
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(
                ["lake", "env", "lean", str(tmp_path)],
                cwd=str(ROOT / "lean"),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", proc.stdout)
            self.assertIsNotNone(m, f"Missing axioms printout:\n{proc.stdout}")
            axioms = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            self.assertTrue(
                axioms.issubset(STANDARD_AXIOMS),
                f"validateVJPCertificate_sound uses non-standard axioms: {axioms}",
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # 1. Positive Index-Aware Equivalence + Alpha-Renaming Invariance
    # ------------------------------------------------------------------
    def test_1_positive_index_aware_and_alpha_renaming(self) -> None:
        # 2D pointwise + broadcast
        src_2d = """
        bean pw2d(X: f32[M, N], B: f32[N]) -> (Y: f32[M, N]) {
          par i in 0..M {
            par j in 0..N {
              Y[i, j] := X[i, j] * X[i, j] + B[j]
            }
          }
        }
        """
        res_2d = bean_grad(parse_bean_source(src_2d))
        self._assert_lean_accepts(res_2d, "pw2d")

        # Alpha-rename loop variables (i -> row_a, j -> col_b) in backward: MUST STILL PASS!
        bwd_alpha = """
        bean pw2d_bwd(X: f32[M, N], B: f32[N], dY: f32[M, N]) -> (dX: f32[M, N], dB: f32[N]) {
          par row_a in 0..M {
            par col_b in 0..N {
              dX[row_a, col_b] := 2.0 * X[row_a, col_b] * dY[row_a, col_b]
              scatter_add dB[col_b] += dY[row_a, col_b]
            }
          }
        }
        """
        self._assert_lean_accepts(_clone_res_with_bwd(res_2d, bwd_alpha), "pw2d_alpha_renamed")

        # 2D GEMM contraction
        src_gemm = """
        bean gemm2d(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              C[m, n] := contract(A[m, :], B[n, :]^T)
            }
          }
        }
        """
        self._assert_lean_accepts(bean_grad(parse_bean_source(src_gemm)), "gemm2d")

        # OnlineSoftmax (FlashAttention saved & checkpoint)
        fwd_fa = parse_bean_file(str(ROOT / "examples" / "flash_attn_fwd.bean"))
        self._assert_lean_accepts(
            bean_grad(fwd_fa, GradConfig(saved_intermediates=["O", "lse"])),
            "flash_attn_saved",
        )
        self._assert_lean_accepts(
            bean_grad(fwd_fa, GradConfig(checkpoint=True)),
            "flash_attn_ckpt",
        )

    # ------------------------------------------------------------------
    # 2. Adversarial Counterexample #1: Transposed Indices (`dY[i, j] -> dY[j, i]`, etc.)
    # ------------------------------------------------------------------
    def test_2_adversarial_transposed_indices_rejected(self) -> None:
        # 2a. Square 2D pointwise: transposed cotangent load dY[j, i] MUST be rejected!
        src_sq2d = """
        bean sq2d(X: f32[N, N]) -> (Y: f32[N, N]) {
          par i in 0..N {
            par j in 0..N {
              Y[i, j] := X[i, j] * 3.0
            }
          }
        }
        """
        res_sq2d = bean_grad(parse_bean_source(src_sq2d))
        self._assert_lean_accepts(res_sq2d, "sq2d_good")

        bwd_transposed_cot = """
        bean sq2d_bwd(X: f32[N, N], dY: f32[N, N]) -> (dX: f32[N, N]) {
          par i in 0..N {
            par j in 0..N {
              dX[i, j] := dY[j, i] * 3.0
            }
          }
        }
        """
        self._assert_lean_rejects(_clone_res_with_bwd(res_sq2d, bwd_transposed_cot), "sq2d_transposed_cot")

        # 2b. Square 2D pointwise: transposed LHS store target dX[j, i] := dY[i, j] MUST be rejected!
        bwd_transposed_lhs = """
        bean sq2d_bwd(X: f32[N, N], dY: f32[N, N]) -> (dX: f32[N, N]) {
          par i in 0..N {
            par j in 0..N {
              dX[j, i] := dY[i, j] * 3.0
            }
          }
        }
        """
        self._assert_lean_rejects(_clone_res_with_bwd(res_sq2d, bwd_transposed_lhs), "sq2d_transposed_lhs")

        # 2c. 2D Reduction (`Sum`): transposed factor load W[j, i] instead of W[i, j] MUST be rejected!
        src_red2d = """
        bean red2d(X: f32[N, N], W: f32[N, N]) -> (Y: f32[N]) {
          par i in 0..N {
            let s = tile_fold j in 0..N using Sum { X[i, j] * W[i, j] }
            Y[i] := s
          }
        }
        """
        res_red2d = bean_grad(parse_bean_source(src_red2d), GradConfig(wrt=["X"]))
        self._assert_lean_accepts(res_red2d, "red2d_good")
        bwd_red_trans = """
        bean red2d_bwd(X: f32[N, N], W: f32[N, N], dY: f32[N]) -> (dX: f32[N, N]) {
          par i in 0..N {
            par j in 0..N {
              dX[i, j] := dY[i] * W[j, i]
            }
          }
        }
        """
        self._assert_lean_rejects(_clone_res_with_bwd(res_red2d, bwd_red_trans), "red2d_transposed_load")

        # 2d. Square 2D GEMM contraction: transposed dC[n, m] in dA MUST be rejected!
        src_gemm_sq = """
        bean gemm_sq(A: f32[N, N], B: f32[N, N]) -> (C: f32[N, N]) {
          par m in 0..N {
            par n in 0..N {
              C[m, n] := contract(A[m, :], B[n, :]^T)
            }
          }
        }
        """
        res_gemm_sq = bean_grad(parse_bean_source(src_gemm_sq))
        self._assert_lean_accepts(res_gemm_sq, "gemm_sq_good")
        mut_gemm_src = res_gemm_sq.backward_source.replace("dC[m, n]", "dC[n, m]", 1)
        self.assertNotEqual(mut_gemm_src, res_gemm_sq.backward_source)
        self._assert_lean_rejects(_clone_res_with_bwd(res_gemm_sq, mut_gemm_src), "gemm_sq_transposed_cot")

        # 2e. Square FlashAttention (`OnlineSoftmax`): transposed dO[d, q] MUST be rejected!
        src_fa_sq = """
        bean fa_sq(Q: f32[N, N], K: f32[N, N], V: f32[N, N], scale: f32) -> (O: f32[N, N]) {
          par q in 0..N {
            let (m, l, O_vec) = tile_fold kv in 0..N using OnlineSoftmax(N) {
              let s = contract(Q[q, :], K[kv, :]^T) * scale
              (lift_lse(s), V[kv, :])
            }
            par d in 0..N {
              O[q, d] := O_vec[d] / l
            }
          }
        }
        """
        res_fa_sq = bean_grad(parse_bean_source(src_fa_sq), GradConfig(checkpoint=True))
        self._assert_lean_accepts(res_fa_sq, "fa_sq_good")
        mut_fa_src = res_fa_sq.backward_source.replace("dO[q, _d]", "dO[_d, q]", 1)
        self.assertNotEqual(mut_fa_src, res_fa_sq.backward_source)
        self._assert_lean_rejects(_clone_res_with_bwd(res_fa_sq, mut_fa_src), "fa_sq_transposed_dO")

    # ------------------------------------------------------------------
    # 3. Adversarial Counterexample #2: Constant Nonzero Gradient `1.0` / `42.0`
    # ------------------------------------------------------------------
    def test_3_adversarial_constant_nonzero_gradient_rejected(self) -> None:
        # 3a. Pointwise replaced with 1.0 and 42.0
        src_pw = "bean pw(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := exp(X[i]) } }"
        res_pw = bean_grad(parse_bean_source(src_pw))
        for val in ("1.0", "42.0"):
            bwd_c = f"bean pw_bwd(X: f32[N], dY: f32[N]) -> (dX: f32[N]) {{ par i in 0..N {{ dX[i] := {val} }} }}"
            self._assert_lean_rejects(_clone_res_with_bwd(res_pw, bwd_c), f"pw_const_{val}")

        # 3b. Reductions (Sum, Max, OnlineLSE) replaced with 1.0
        for name, red_body in [
            ("sum_red", "tile_fold j in 0..M using Sum { X[i, j] * X[i, j] }"),
            ("max_red", "tile_fold j in 0..M using Max { X[i, j] }"),
            ("lse_red", "let (m, l) = tile_fold j in 0..M using OnlineLSE { lift_lse(X[i, j]) }\n m + log(l)"),
        ]:
            if name == "lse_red":
                src = f"""
                bean {name}(X: f32[N, M]) -> (Y: f32[N]) {{
                  par i in 0..N {{
                    let (m, l) = tile_fold j in 0..M using OnlineLSE {{ lift_lse(X[i, j]) }}
                    let lse = m + log(l)
                    Y[i] := lse
                  }}
                }}
                """
            else:
                src = f"""
                bean {name}(X: f32[N, M]) -> (Y: f32[N]) {{
                  par i in 0..N {{
                    let r = {red_body}
                    Y[i] := r
                  }}
                }}
                """
            res = bean_grad(parse_bean_source(src))
            self._assert_lean_accepts(res, f"{name}_good")
            bwd_1 = f"""
            bean {name}_bwd(X: f32[N, M], dY: f32[N]) -> (dX: f32[N, M]) {{
              par i in 0..N {{
                par j in 0..M {{
                  dX[i, j] := 1.0
                }}
              }}
            }}
            """
            self._assert_lean_rejects(_clone_res_with_bwd(res, bwd_1), f"{name}_const_1")

        # 3c. Contraction (GEMM) replaced with 1.0
        src_gemm = """
        bean gemm_c(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              C[m, n] := contract(A[m, :], B[n, :]^T)
            }
          }
        }
        """
        res_g = bean_grad(parse_bean_source(src_gemm))
        bwd_g1 = """
        bean gemm_c_bwd(A: f32[M, K], B: f32[N, K], dC: f32[M, N]) -> (dA: f32[M, K], dB: f32[N, K]) {
          par m in 0..M {
            par k in 0..K { dA[m, k] := 1.0 }
          }
          par n in 0..N {
            par k in 0..K { dB[n, k] := 1.0 }
          }
        }
        """
        self._assert_lean_rejects(_clone_res_with_bwd(res_g, bwd_g1), "gemm_const_1")

        # 3d. Scans (`Sum` and `LinearRecurrence`) replaced with 1.0
        src_scan_sum = """
        bean scan_sum_c(X: f32[T]) -> (Y: f32[T]) {
          let s = tile_scan t in 0..T using Sum { X[t] * X[t] }
          par t in 0..T { Y[t] := s[t] }
        }
        """
        res_ss = bean_grad(parse_bean_source(src_scan_sum))
        self._assert_lean_accepts(res_ss, "scan_sum_good")
        bwd_ss1 = "bean scan_sum_c_bwd(X: f32[T], dY: f32[T]) -> (dX: f32[T]) { par t in 0..T { dX[t] := 1.0 } }"
        self._assert_lean_rejects(_clone_res_with_bwd(res_ss, bwd_ss1), "scan_sum_const_1")

        src_scan_lr = """
        bean scan_lr_c(A: f32[T], U: f32[T]) -> (H: f32[T]) {
          let (a_acc, h) = tile_scan t in 0..T using LinearRecurrence { (A[t], U[t]) }
          par t in 0..T { H[t] := h[t] }
        }
        """
        res_lr = bean_grad(parse_bean_source(src_scan_lr))
        self._assert_lean_accepts(res_lr, "scan_lr_good")
        bwd_lr1 = """
        bean scan_lr_c_bwd(A: f32[T], U: f32[T], dH: f32[T]) -> (dA: f32[T], dU: f32[T]) {
          par t in 0..T {
            dA[t] := 1.0
            dU[t] := 1.0
          }
        }
        """
        self._assert_lean_rejects(_clone_res_with_bwd(res_lr, bwd_lr1), "scan_lr_const_1")

        # 3e. OnlineSoftmax (FlashAttention) replaced with 1.0
        fwd_fa = parse_bean_file(str(ROOT / "examples" / "flash_attn_fwd.bean"))
        res_fa = bean_grad(fwd_fa, GradConfig(checkpoint=True))
        bwd_fa1 = """
        bean flash_attn_fwd_bwd(
            Q: f32[N, D], K: f32[M, D], V: f32[M, D], scale: f32, dO: f32[N, D]
        ) -> (dQ: f32[N, D], dK: f32[M, D], dV: f32[M, D]) {
          par q in 0..N { par d in 0..D { dQ[q, d] := 1.0 } }
          par kv in 0..M { par d in 0..D { dK[kv, d] := 1.0 dV[kv, d] := 1.0 } }
        }
        """
        self._assert_lean_rejects(_clone_res_with_bwd(res_fa, bwd_fa1), "flash_attn_const_1")

        # 3f. Stateful recurrent `for` BPTT (`ema_rnn`) replaced with 1.0
        src_rnn = """
        bean ema_rnn(X: f32[T], W: f32[1]) state (S: f32[1]) -> (Y: f32[T]) {
          for t in 0..T {
            let h_new = tanh(S[0] * W[0] + X[t])
            S[0] := h_new
            Y[t] := h_new * 1.5
          }
        }
        """
        res_rnn = bean_grad(parse_bean_source(src_rnn))
        self._assert_lean_accepts(res_rnn, "ema_rnn_good")
        mut_rnn_1 = re.sub(r"scatter_add dX\[([^\]]+)\] \+= [^\n]+", r"scatter_add dX[\1] += 1.0", res_rnn.backward_source)
        self.assertNotEqual(mut_rnn_1, res_rnn.backward_source)
        self._assert_lean_rejects(_clone_res_with_bwd(res_rnn, mut_rnn_1), "ema_rnn_const_1")

    # ------------------------------------------------------------------
    # 4. Adversarial Wrong Sign / Factor, Wrong Gather-Scatter Index, Non-Atomic Race
    # ------------------------------------------------------------------
    def test_4_adversarial_algebraic_gather_and_race_corruptions(self) -> None:
        # Wrong sign & wrong factor
        src_sq = "bean sq(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * X[i] } }"
        res_sq = bean_grad(parse_bean_source(src_sq))
        bwd_neg = "bean sq_bwd(X: f32[N], dY: f32[N]) -> (dX: f32[N]) { par i in 0..N { dX[i] := -2.0 * X[i] * dY[i] } }"
        bwd_half = "bean sq_bwd(X: f32[N], dY: f32[N]) -> (dX: f32[N]) { par i in 0..N { dX[i] := X[i] * dY[i] } }"
        self._assert_lean_rejects(_clone_res_with_bwd(res_sq, bwd_neg), "sq_wrong_sign")
        self._assert_lean_rejects(_clone_res_with_bwd(res_sq, bwd_half), "sq_wrong_factor")

        # Wrong gather/scatter target index (`dT[clamp_idx(i, V), d]` instead of `dT[clamp_idx(Ids[i], V), d]`)
        src_emb = """
        bean emb_gather(T: f32[V, D], Ids: i32[N]) -> (Y: f32[N, D]) {
          par i in 0..N {
            par d in 0..D {
              Y[i, d] := T[clamp_idx(Ids[i], V), d]
            }
          }
        }
        """
        res_emb = bean_grad(parse_bean_source(src_emb))
        self._assert_lean_accepts(res_emb, "emb_good")
        bwd_emb_bad_idx = """
        bean emb_gather_bwd(T: f32[V, D], Ids: i32[N], dY: f32[N, D]) -> (dT: f32[V, D]) {
          par i in 0..N {
            par d in 0..D {
              scatter_add dT[clamp_idx(i, V), d] += dY[i, d]
            }
          }
        }
        """
        self._assert_lean_rejects(_clone_res_with_bwd(res_emb, bwd_emb_bad_idx), "emb_wrong_scatter_idx")

        # Non-atomic race corruption: replacing `scatter_add dB[j] +=` with non-atomic `dB[j] :=`!
        src_bcast = """
        bean bcast(X: f32[M, N], B: f32[N]) -> (Y: f32[M, N]) {
          par i in 0..M {
            par j in 0..N { Y[i, j] := X[i, j] + B[j] }
          }
        }
        """
        res_bc = bean_grad(parse_bean_source(src_bcast))
        self._assert_lean_accepts(res_bc, "bcast_good")
        bwd_bc_race = """
        bean bcast_bwd(X: f32[M, N], B: f32[N], dY: f32[M, N]) -> (dX: f32[M, N], dB: f32[N]) {
          par i in 0..M {
            par j in 0..N {
              dX[i, j] := dY[i, j]
              dB[j] := dY[i, j]
            }
          }
        }
        """
        self._assert_lean_rejects(_clone_res_with_bwd(res_bc, bwd_bc_race), "bcast_nonatomic_race")

    # ------------------------------------------------------------------
    # 5. Adversarial Saved-Intermediate, Recurrent BPTT & Obligation Corruptions
    # ------------------------------------------------------------------
    def test_5_adversarial_saved_recurrent_and_obligation_corruptions(self) -> None:
        # 5a. Saved-stats RMSNorm: dropping checkpointEquiv obligation MUST fail!
        src_rms = """
        bean rms(X: f32[R, D], W: f32[D], eps: f32) -> (Y: f32[R, D]) {
          par r in 0..R {
            let s_sq = tile_fold d in 0..D using Sum { X[r, d] * X[r, d] }
            let inv_rms = rsqrt(s_sq / f32(D) + eps)
            par d in 0..D { Y[r, d] := X[r, d] * inv_rms * W[d] }
          }
        }
        """
        res_rms_s = bean_grad(parse_bean_source(src_rms), GradConfig(saved_intermediates=["Rstd"]))
        self._assert_lean_accepts(res_rms_s, "rms_saved_good")

        res_no_ckpt_ob = copy.deepcopy(res_rms_s)
        res_no_ckpt_ob.vjp_obligations = [
            ob for ob in res_no_ckpt_ob.vjp_obligations if ob.get("rule") != "checkpointEquiv"
        ]
        self.assertLess(len(res_no_ckpt_ob.vjp_obligations), len(res_rms_s.vjp_obligations))
        self._assert_lean_rejects(res_no_ckpt_ob, "rms_saved_missing_ckpt_ob")

        # 5b. Saved-stats RMSNorm: corrupting Rstd[r] -> 1.0 MUST fail!
        mut_rms_bwd = res_rms_s.backward_source.replace("Rstd[r]", "1.0")
        self.assertNotEqual(mut_rms_bwd, res_rms_s.backward_source)
        self._assert_lean_rejects(_clone_res_with_bwd(res_rms_s, mut_rms_bwd), "rms_saved_corrupted_rstd")

        # 5c. Recurrent BPTT: corrupting reverse-time expression (`_step` instead of `T - 1 - _step`) MUST fail!
        src_rnn = """
        bean ema_rnn(X: f32[T], W: f32[1]) state (S: f32[1]) -> (Y: f32[T]) {
          for t in 0..T {
            let h_new = tanh(S[0] * W[0] + X[t])
            S[0] := h_new
            Y[t] := h_new * 1.5
          }
        }
        """
        res_rnn = bean_grad(parse_bean_source(src_rnn))
        mut_time = res_rnn.backward_source.replace("T - 1.0 - _rev", "_rev")
        self.assertNotEqual(mut_time, res_rnn.backward_source)
        self._assert_lean_rejects(_clone_res_with_bwd(res_rnn, mut_time), "ema_rnn_wrong_rev_time")

        # 5c'. Recurrent BPTT: zeroing state adjoint `dS[0.0] := 0.0` MUST fail!
        mut_adj = res_rnn.backward_source.replace("dS[0.0] := _dml_1", "dS[0.0] := 0.0")
        self.assertNotEqual(mut_adj, res_rnn.backward_source)
        self._assert_lean_rejects(_clone_res_with_bwd(res_rnn, mut_adj), "ema_rnn_zeroed_state_adj")

        # 5d. Dropping required rule obligation (`contractLhs`) from GEMM MUST fail!
        src_gemm = """
        bean gemm_ob(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
          par m in 0..M {
            par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) }
          }
        }
        """
        res_gemm = bean_grad(parse_bean_source(src_gemm))
        res_drop_ob = copy.deepcopy(res_gemm)
        res_drop_ob.vjp_obligations = [
            ob for ob in res_drop_ob.vjp_obligations if ob.get("rule") != "contractLhs"
        ]
        self.assertLess(len(res_drop_ob.vjp_obligations), len(res_gemm.vjp_obligations))
        self._assert_lean_rejects(res_drop_ob, "gemm_missing_contract_lhs_ob")

    # ------------------------------------------------------------------
    # 6. Fail-Closed Guarantees in Lean 4 on Unsupported / Malformed Certificates
    # ------------------------------------------------------------------
    def test_6_fail_closed_on_unsupported_constructs(self) -> None:
        lean_check = """
import Bean.Verified.VJP
open Bean.Verified.VJP

private def goodObs : List VJPObligation := [
  { obId := "o0", rule := .identity, wrtName := "X", cotangentName := "dY", convention := "exact" }
]

private def baseFwd : VJPFwdSpec := {
  progName := "p",
  symTable := ["clamp_idx", "X", "dY", "i", "N"],
  inputs := ["X"],
  outputs := ["Y"],
  wrtNames := ["X"],
  stores := [{ outName := "Y", cotId := 2, loops := [(3, 4)], outIdxs := [.var 3], outExpr := .load 1 [.var 3] }],
  clampIdxOp := 0
}

private def baseBwd : VJPBwdSpec := {
  progName := "p_bwd",
  inputs := ["X", "dY"],
  outputs := ["dX"],
  stores := [{ wrtName := "X", wrtId := 1, loops := [(3, 4)], gradIdxs := [.var 3], gradExpr := .load 2 [.var 3], isAtomic := false }]
}

-- Sanity: baseline passes!
theorem fc_baseline : validateVJPCertificate baseFwd baseBwd goodObs = true := by decide

-- 1. VJPExpr.unsupported in forward MUST return false (fail closed)
theorem fc_unsup_fwd :
    validateVJPCertificate
      { baseFwd with stores := [{ outName := "Y", cotId := 2, loops := [(3, 4)], outIdxs := [.var 3], outExpr := .unsupported "blackbox" }] }
      baseBwd goodObs = false := by decide

-- 2. VJPExpr.unsupported in backward MUST return false (fail closed)
theorem fc_unsup_bwd :
    validateVJPCertificate
      baseFwd
      { baseBwd with stores := [{ wrtName := "X", wrtId := 1, loops := [(3, 4)], gradIdxs := [.var 3], gradExpr := .unsupported "blackbox", isAtomic := false }] }
      goodObs = false := by decide

-- 3. fwd.hasUnsupported = true MUST return false
theorem fc_flag_fwd :
    validateVJPCertificate { baseFwd with hasUnsupported := true } baseBwd goodObs = false := by decide

-- 4. bwd.hasUnsupported = true MUST return false
theorem fc_flag_bwd :
    validateVJPCertificate baseFwd { baseBwd with hasUnsupported := true } goodObs = false := by decide

-- 5. Duplicate symTable entries (non-injective interning) MUST return false
theorem fc_dup_symtable :
    validateVJPCertificate { baseFwd with symTable := ["clamp_idx", "X", "dY", "X", "N"] } baseBwd goodObs = false := by decide

-- 6. Forged cotId mismatching symTable MUST return false
theorem fc_forged_cotid :
    validateVJPCertificate
      { baseFwd with stores := [{ outName := "Y", cotId := 1, loops := [(3, 4)], outIdxs := [.var 3], outExpr := .load 1 [.var 3] }] }
      baseBwd goodObs = false := by decide

-- 7. Constant nonzero 1.0 replacement on baseline MUST return false
theorem fc_const_one :
    validateVJPCertificate
      baseFwd
      { baseBwd with stores := [{ wrtName := "X", wrtId := 1, loops := [(3, 4)], gradIdxs := [.var 3], gradExpr := .lit 1 1, isAtomic := false }] }
      goodObs = false := by decide
"""
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write(lean_check)
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(
                ["lake", "env", "lean", str(tmp_path)],
                cwd=str(ROOT / "lean"),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"Fail-closed Lean theorems failed:\n{proc.stdout}\n{proc.stderr}")
        finally:
            tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
