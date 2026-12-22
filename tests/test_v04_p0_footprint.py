"""Bean v0.4 P0-5 Footprint Analysis Regression & Differential Soundness Suite.

Covers:
  1. Exact positive-strided loop bounds (`last = lo + ((hi - 1 - lo) // s) * s`)
     across nonzero starts, non-divisible tails, symbolic/interval bounds, and
     empty domains (`lo >= hi` -> 0 iterations, unreachable body skipped cleanly).
  2. Generic relational upper-bound tracking (`min(C, B - iv)`, `KSelect`, `KIf`,
     direct `iv + j < B` guards) eliminating scalar `tile_q=1` Pattern-4 attention
     false OOB reports for both non-causal and causal attention across aligned and
     irregular sequence lengths `T in {1, 17, 31, 32, 33, 63, 64, 65, 513, 550, 640}`,
     as well as TC-MMA Pattern-4 attention with irregular `M`.
  3. Genuine OOB preservation: `c0 + j + 1`, `c0 + (j + 1)`, `c_len = 32` without
     `min`, off-by-one loop bounds (`T + 1`, `c_len + 1`), and negative indices are
     ALL still flagged as `out_of_bounds_detected=True` / `proven_unsafe`.
  4. Differential concrete-vs-abstract soundness validation via
     `verify_footprints_against_concrete_execution` over small concrete domains.
  5. Preservation of all previous footprint capabilities (GEMM correlated remainder,
     lane-unrolling, vectorised `AffinePeriodicSet`, and `UniformPath` guards).
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_source
from bean_kir import (
    KAssign,
    KAsyncCopyG2S,
    KBinOp,
    KDeclScalar,
    KIf,
    KLit,
    KLoadGmem,
    KLoop,
    KSelect,
    KStoreGmem,
    KVar,
    KVecStorePack,
    KernelModule,
    LaunchMeta,
    Param,
)
from bean_lower import lower_typed_program
from bean_mega_footprint import (
    _eval_dim_expr,
    _strided_loop_last_reachable,
    derive_stage_memory_footprints,
    derive_tile_memory_footprints,
    prove_tile_local_locality,
    prove_universal_intra_node_disjointness,
    verify_footprints_against_concrete_execution,
)
from bean_mega_ir import BufferBinding, MegaBuffer, MegaNode
from bean_sched import MegaEnvelope, derive_schedule_schema
from bean_typecheck import typecheck_program


def _make_synthetic_km(
    name: str,
    body,
    *,
    dim_args=("T",),
    buf_specs=(("A", "f32", ("T",), False), ("Y", "f32", ("T",), True)),
    threads_per_cta: int = 32,
) -> tuple[KernelModule, MegaNode, dict[str, MegaBuffer], dict[str, int]]:
    params = [
        Param(name=nm, dtype=dt, shape=sh, is_output=is_out)
        for nm, dt, sh, is_out in buf_specs
    ]
    km = KernelModule(
        name=name,
        target="cuda",
        program=None,
        params=params,
        dim_args=list(dim_args),
        launch=LaunchMeta(
            target="cuda",
            grid_expr=("1", "1", "1"),
            block_dims=(threads_per_cta, 1, 1),
            dynamic_smem_bytes=0,
            threads_per_cta=threads_per_cta,
            uses_atomic=False,
            atomic_outputs=set(),
        ),
        body=list(body),
        sched_dict={},
        q_vec=[],
        output_ast_exprs={},
    )
    in_b = {nm: BufferBinding(nm) for nm, _, _, is_out in buf_specs if not is_out}
    out_b = {nm: BufferBinding(nm) for nm, _, _, is_out in buf_specs if is_out}
    node = MegaNode(
        node_id="n0",
        op_name=name,
        bean_source=f"bean {name}() -> () {{}}",
        input_bindings=in_b,
        output_bindings=out_b,
        dim_bindings={d: d for d in dim_args},
    )
    bmap = {
        nm: MegaBuffer(nm, dt, sh, "output" if is_out else "input")
        for nm, dt, sh, is_out in buf_specs
    }
    pids = {nm: idx for idx, (nm, _, _, _) in enumerate(buf_specs)}
    return km, node, bmap, pids


class TestV04P0Footprint(unittest.TestCase):
    # =========================================================================
    # 1. Exhaustive Brute-Force Verification of `_strided_loop_last_reachable`
    # =========================================================================
    def test_strided_loop_last_reachable_exact_and_sound(self) -> None:
        # Constant start & step cases: exact match with `lo + ((hi - 1 - lo) // s) * s`
        for lo in (-7, 0, 1, 5, 13):
            for hi in range(-8, 45):
                for s in (1, 2, 3, 4, 7, 16, 32):
                    got = _strided_loop_last_reachable(lo, lo, hi, s, s)
                    if lo >= hi:
                        self.assertIsNone(got, f"Expected None for empty loop lo={lo}, hi={hi}, s={s}")
                    else:
                        expected = lo + ((hi - 1 - lo) // s) * s
                        self.assertEqual(got, expected, f"Mismatch lo={lo}, hi={hi}, s={s}")

        # Interval start `[s_lo, s_hi]` & constant/interval step `[st_lo, st_hi]`
        for s_lo in (-3, 0, 4):
            for s_hi in range(s_lo, s_lo + 6):
                for e_hi in range(-2, 22):
                    for st_lo in (1, 3, 5):
                        for st_hi in (st_lo, st_lo + 2):
                            got = _strided_loop_last_reachable(s_lo, s_hi, e_hi, st_lo, st_hi)
                            concrete_vals = []
                            for st0 in range(s_lo, s_hi + 1):
                                if st0 >= e_hi:
                                    continue
                                for step in range(st_lo, st_hi + 1):
                                    concrete_vals.append(st0 + ((e_hi - 1 - st0) // step) * step)
                            if not concrete_vals:
                                self.assertIsNone(got)
                            else:
                                max_c = max(concrete_vals)
                                self.assertIsNotNone(got)
                                self.assertGreaterEqual(got, max_c, "Soundness violation: missed reachable value!")
                                if st_lo == st_hi:
                                    self.assertEqual(got, max_c, "Precision violation for constant step!")

    # =========================================================================
    # 2. Positive-Strided KLoop Tight Bounds & Empty Domains (Synthetic KIR)
    # =========================================================================
    def test_positive_strided_kloop_nonzero_start_tails_and_empty_domains(self) -> None:
        # 2a. Zero-start aligned loop with >16 trips (does NOT unroll):
        #     `for (c0 = 0; c0 < 640; c0 += 32) { Y[c0 + 31] = A[c0 + 31]; }`
        #     Old analyzer set c0 <= 639 -> c0 + 31 = 670 >= 640 (FALSE OOB!).
        #     Exact last reachable c0 = 608 -> c0 + 31 = 639 < 640 (ZERO OOB!).
        body_aligned = [
            KLoop(
                "c0", KLit(0, "i32"), KVar("T"), KLit(32, "i32"),
                [
                    KStoreGmem(
                        "Y",
                        KBinOp("+", KVar("c0"), KLit(31, "i32")),
                        KLoadGmem("A", KBinOp("+", KVar("c0"), KLit(31, "i32")), dtype="f32"),
                        dtype="f32",
                    )
                ],
            )
        ]
        km, node, bmap, pids = _make_synthetic_km("strided_aligned", body_aligned, threads_per_cta=4)
        fps = derive_tile_memory_footprints(km, node, bmap, pids, {"T": 640}, (0, 0, 0), (1, 1, 1))
        self.assertEqual(len(fps), 2)
        for fp in fps:
            self.assertFalse(fp.out_of_bounds_detected, f"False OOB on aligned strided loop: {fp}")
            self.assertEqual(fp.byte_start, 31 * 4)
            self.assertEqual(fp.byte_end, 640 * 4)
            self.assertTrue(fp.periodic_sets and fp.periodic_sets[0].sym_aff is not None)
            self.assertEqual(fp.periodic_sets[0].sym_aff.local_hi, 639 * 4)
        dv = verify_footprints_against_concrete_execution(km, node, bmap, pids, {"T": 640}, (1, 1, 1))
        self.assertTrue(dv.sound, f"Differential soundness failed: {dv.missed_accesses}")
        self.assertFalse(dv.concrete_oob_detected)
        self.assertFalse(dv.abstract_oob_detected)

        # 2b. Nonzero start + non-divisible tails (>16 trips so no unroll!):
        #     `for (k = 5; k < T; k += 4) { Y[k] = A[k]; }`
        #     Check exact last reachable `k` across T = 78, 79, 80, 81, 82!
        body_nz = [
            KLoop(
                "k", KLit(5, "i32"), KVar("T"), KLit(4, "i32"),
                [KStoreGmem("Y", KVar("k"), KLoadGmem("A", KVar("k"), dtype="f32"), dtype="f32")],
            )
        ]
        km_nz, node_nz, bmap_nz, pids_nz = _make_synthetic_km("strided_nz", body_nz, threads_per_cta=4)
        for T_val, exp_last in ((78, 77), (79, 77), (80, 77), (81, 77), (82, 81)):
            fps_nz = derive_tile_memory_footprints(km_nz, node_nz, bmap_nz, pids_nz, {"T": T_val}, (0, 0, 0), (1, 1, 1))
            for fp in fps_nz:
                self.assertFalse(fp.out_of_bounds_detected)
                self.assertEqual(fp.byte_start, 5 * 4)
                self.assertEqual(fp.byte_end, (exp_last + 1) * 4, f"T={T_val} expected last={exp_last}")
                self.assertEqual(fp.periodic_sets[0].sym_aff.local_hi, exp_last * 4)
            dv_nz = verify_footprints_against_concrete_execution(km_nz, node_nz, bmap_nz, pids_nz, {"T": T_val}, (1, 1, 1))
            self.assertTrue(dv_nz.sound, f"T={T_val}: {dv_nz.missed_accesses}")
            self.assertFalse(dv_nz.abstract_oob_detected)

        # 2c. Empty domains (`lo == hi`, `lo > hi`, `T == 0`, lane start >= hi):
        #     Body deliberately accesses OOB indices `-999` and `999999`!
        #     Since loop executes 0 times, ZERO accesses and ZERO OOBs may be recorded.
        empty_cases = [
            ("eq_bounds", KLit(10, "i32"), KLit(10, "i32"), KLit(4, "i32"), {"T": 16}),
            ("gt_bounds", KLit(32, "i32"), KLit(16, "i32"), KLit(4, "i32"), {"T": 16}),
            ("zero_dim", KLit(0, "i32"), KVar("T"), KLit(32, "i32"), {"T": 0}),
            ("lane_above_end", KBinOp("+", KVar("threadIdx.x"), KLit(64, "i32")), KLit(64, "i32"), KLit(32, "i32"), {"T": 64}),
        ]
        for label, s_e, e_e, st_e, dims_e in empty_cases:
            with self.subTest(empty_case=label):
                body_e = [
                    KLoop(
                        "iv", s_e, e_e, st_e,
                        [
                            KStoreGmem("Y", KLit(-999, "i32"), KLoadGmem("A", KLit(999999, "i32"), dtype="f32"), dtype="f32")
                        ],
                    )
                ]
                km_e, node_e, bmap_e, pids_e = _make_synthetic_km(f"empty_{label}", body_e, threads_per_cta=8)
                tfps = derive_tile_memory_footprints(km_e, node_e, bmap_e, pids_e, dims_e, (0, 0, 0), (1, 1, 1))
                sfps = derive_stage_memory_footprints(km_e, node_e, bmap_e, pids_e, dims_e, (1, 1, 1))
                self.assertEqual(tfps, [], f"{label}: unreachable loop body recorded accesses {tfps}")
                self.assertEqual(sfps, [], f"{label}: unreachable stage loop body recorded accesses {sfps}")
                dv_e = verify_footprints_against_concrete_execution(km_e, node_e, bmap_e, pids_e, dims_e, (1, 1, 1))
                self.assertTrue(dv_e.sound)
                self.assertEqual(dv_e.concrete_access_count, 0)
                self.assertFalse(dv_e.concrete_oob_detected)
                self.assertFalse(dv_e.abstract_oob_detected)

    # =========================================================================
    # 3. Generic `min(STEP, BOUND - iv)` & Affine Upper-Bound Relations
    # =========================================================================
    def test_generic_min_bound_minus_iv_all_forms(self) -> None:
        # Use arbitrary variable names (`blk_off`, `chunk_n`, `sub_i`) and arbitrary step sizes
        # (NOT hardcoded to `c0` or `32`!), testing ALL 5 syntactic encodings across >16-trip
        # and <=16-trip lengths, nonzero starts, and non-divisible tails.
        def _build_body(form: str, lo: int, step: int) -> list:
            iv = KVar("blk_off")
            B = KVar("T")
            C = KLit(step, "i32")
            rem_e = KBinOp("-", B, iv)
            if form == "min_c_rem":
                chunk_stmts = [KDeclScalar("chunk_n", "i32", KBinOp("min", C, rem_e))]
            elif form == "min_rem_c":
                chunk_stmts = [KDeclScalar("chunk_n", "i32", KBinOp("min", rem_e, C))]
            elif form == "select_lt":
                chunk_stmts = [KDeclScalar("chunk_n", "i32", KSelect(KBinOp("<", KBinOp("+", iv, C), B), C, rem_e))]
            elif form == "select_le":
                chunk_stmts = [KDeclScalar("chunk_n", "i32", KSelect(KBinOp("<=", KBinOp("+", iv, C), B), C, rem_e))]
            elif form == "select_rem_lt":
                chunk_stmts = [
                    KDeclScalar("rem_tmp", "i32", rem_e),
                    KDeclScalar("chunk_n", "i32", KSelect(KBinOp("<", KVar("rem_tmp"), C), KVar("rem_tmp"), C)),
                ]
            elif form == "kif_clamp":
                chunk_stmts = [
                    KDeclScalar("chunk_n", "i32", C),
                    KIf(KBinOp(">", KBinOp("+", iv, C), B), uniformity="ctaUniform", then_body=[KAssign(KVar("chunk_n"), rem_e)]),
                ]
            elif form == "kif_direct_guard":
                # No chunk_n clamp at all; inner loop runs 0..C with `if (blk_off + sub_i < T)` guard!
                return [
                    KLoop(
                        "blk_off", KLit(lo, "i32"), B, C,
                        [
                            KLoop(
                                "sub_i", KLit(0, "i32"), C, KLit(1, "i32"),
                                [
                                    KIf(
                                        KBinOp("<", KBinOp("+", iv, KVar("sub_i")), B),
                                        uniformity="ctaUniform",
                                        then_body=[
                                            KDeclScalar("idx", "i32", KBinOp("+", iv, KVar("sub_i"))),
                                            KStoreGmem("Y", KVar("idx"), KLoadGmem("A", KVar("idx"), dtype="f32"), dtype="f32"),
                                        ],
                                    )
                                ],
                            )
                        ],
                    )
                ]
            else:
                raise ValueError(form)

            return [
                KLoop(
                    "blk_off", KLit(lo, "i32"), B, C,
                    [
                        *chunk_stmts,
                        KLoop(
                            "sub_i", KLit(0, "i32"), KVar("chunk_n"), KLit(1, "i32"),
                            [
                                KDeclScalar("idx", "i32", KBinOp("+", iv, KVar("sub_i"))),
                                KStoreGmem("Y", KVar("idx"), KLoadGmem("A", KVar("idx"), dtype="f32"), dtype="f32"),
                            ],
                        ),
                    ],
                )
            ]

        forms = ("min_c_rem", "min_rem_c", "select_lt", "select_le", "select_rem_lt", "kif_clamp", "kif_direct_guard")
        configs = [
            (0, 7, 130),   # 19 trips (>16, non-divisible tail 130 = 18*7 + 4)
            (0, 13, 250),  # 20 trips (>16, non-divisible tail 250 = 19*13 + 3)
            (3, 5, 100),   # nonzero start lo=3, 20 trips, tail 100 = 3 + 19*5 + 2
            (0, 32, 550),  # 18 trips (>16, non-divisible tail 550 = 17*32 + 6)
            (0, 32, 17),   # single partial trip
        ]
        for form in forms:
            for lo, step, T_val in configs:
                with self.subTest(form=form, lo=lo, step=step, T=T_val):
                    km, node, bmap, pids = _make_synthetic_km(f"gen_{form}", _build_body(form, lo, step), threads_per_cta=4)
                    dv = verify_footprints_against_concrete_execution(km, node, bmap, pids, {"T": T_val}, (1, 1, 1))
                    self.assertTrue(dv.sound, f"Soundness failed for {form} ({lo},{step},{T_val}): {dv.missed_accesses}")
                    self.assertFalse(dv.concrete_oob_detected)
                    self.assertFalse(dv.abstract_oob_detected, f"False OOB for {form} ({lo},{step},{T_val}): {dv.abstract_oob_params}")

    # =========================================================================
    # 4. Real Lowered Scalar `tile_q=1` Pattern-4 Attention (Non-Causal & Causal)
    # =========================================================================
    def test_scalar_tile_q1_pattern4_attention_noncausal_and_causal(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)
        noncausal_src = """
        bean attn_q1_nc(Q: f32[B, H, T, D], K: f32[B, H, T, D], V: f32[B, H, T, D], scale: f32) -> (O: f32[B, H, T, D]) {
          par b in 0..B {
            par h in 0..H {
              par q in 0..T {
                let (m, l, o) = tile_fold kv in 0..T using OnlineSoftmax(D) {
                  let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
                  (lift_lse(s), V[b, h, kv, :])
                }
                par d in 0..D {
                  O[b, h, q, d] := o[d] / l
                }
              }
            }
          }
        }
        """
        causal_src = """
        bean attn_q1_causal(Q: f32[B, H, T, D], K: f32[B, H, T, D], V: f32[B, H, T, D], scale: f32) -> (O: f32[B, H, T, D]) {
          par b in 0..B {
            par h in 0..H {
              par q in 0..T {
                let (m, l, o) = tile_fold kv in 0..T using OnlineSoftmax(D) {
                  let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
                  let s_m = mask(kv <= q, s, absent)
                  (lift_lse(s_m), V[b, h, kv, :])
                }
                par d in 0..D {
                  O[b, h, q, d] := o[d] / l
                }
              }
            }
          }
        }
        """
        for label, src in (("noncausal", noncausal_src), ("causal", causal_src)):
            prog = parse_bean_source(src)
            tp = typecheck_program(prog)
            sch = derive_schedule_schema(tp, target="cuda")
            cfg = sch.unpack(sch.default_vector())
            cfg["p0.tile_q"] = 1
            cfg["f0.tile_chunk"] = 32
            km = lower_typed_program(tp, "cuda", cfg, sch.pack(cfg), mega_envelope=env)
            node = MegaNode(
                "n0", prog.name, bean_source=src,
                input_bindings={"Q": BufferBinding("Q"), "K": BufferBinding("K"), "V": BufferBinding("V")},
                output_bindings={"O": BufferBinding("O")},
                scalar_bindings={"scale": "0.125f"},
                dim_bindings={"B": "B", "H": "H", "T": "T", "D": "D"},
            )
            bmap = {
                nm: MegaBuffer(nm, "f32", ("B", "H", "T", "D"), "output" if nm == "O" else "input")
                for nm in ("Q", "K", "V", "O")
            }
            pids = {"Q": 0, "K": 1, "V": 2, "O": 3}

            for T_val in (1, 17, 31, 32, 33, 63, 64, 65, 513, 550, 640):
                with self.subTest(kind=label, T=T_val):
                    dims = {"B": 1, "H": 1, "T": T_val, "D": 32}
                    grid = (T_val, 1, 1)
                    res = prove_universal_intra_node_disjointness(km, node, bmap, pids, dims, grid)
                    self.assertEqual(res.status, "proven_safe", f"{label} T={T_val} failed: {res.reasons}")
                    sfps = derive_stage_memory_footprints(km, node, bmap, pids, dims, grid)
                    self.assertFalse(any(f.out_of_bounds_detected for f in sfps))

                    # Differential concrete-vs-abstract validation on representative boundary & interior tiles!
                    if T_val <= 65:
                        check_tiles = sorted({(0, 0, 0), (T_val // 2, 0, 0), (T_val - 1, 0, 0)})
                        dv = verify_footprints_against_concrete_execution(
                            km, node, bmap, pids, dims, grid, tile_coords_list=check_tiles, check_stage_footprint=True
                        )
                        self.assertTrue(dv.sound, f"{label} T={T_val} differential failure: {dv.missed_accesses}")
                        self.assertFalse(dv.concrete_oob_detected)
                        self.assertFalse(dv.abstract_oob_detected)

        # Multi-batch, multi-head causal check
        prog_c = parse_bean_source(causal_src)
        tp_c = typecheck_program(prog_c)
        sch_c = derive_schedule_schema(tp_c, target="cuda")
        cfg_c = sch_c.unpack(sch_c.default_vector())
        cfg_c["p0.tile_q"] = 1
        cfg_c["f0.tile_chunk"] = 32
        km_c = lower_typed_program(tp_c, "cuda", cfg_c, sch_c.pack(cfg_c), mega_envelope=env)
        node_c = MegaNode(
            "n0", prog_c.name, bean_source=causal_src,
            input_bindings={"Q": BufferBinding("Q"), "K": BufferBinding("K"), "V": BufferBinding("V")},
            output_bindings={"O": BufferBinding("O")},
            scalar_bindings={"scale": "0.125f"},
            dim_bindings={"B": "B", "H": "H", "T": "T", "D": "D"},
        )
        bmap_c = {
            nm: MegaBuffer(nm, "f32", ("B", "H", "T", "D"), "output" if nm == "O" else "input")
            for nm in ("Q", "K", "V", "O")
        }
        pids_c = {"Q": 0, "K": 1, "V": 2, "O": 3}
        dims_bh = {"B": 2, "H": 2, "T": 33, "D": 32}
        res_bh = prove_universal_intra_node_disjointness(km_c, node_c, bmap_c, pids_c, dims_bh, (2 * 2 * 33, 1, 1))
        self.assertEqual(res_bh.status, "proven_safe", f"Multi-BH causal failed: {res_bh.reasons}")

    def test_tc_mma_pattern4_irregular_M_zero_false_oobs(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)
        src_tc = """
        bean attn_tc(Q: bf16[B, N, H, D], K: bf16[B, M, H, D], V: bf16[B, M, H, D], scale: f32) -> (O: bf16[B, N, H, D]) {
          par b in 0..B {
            par h in 0..H {
              par q in 0..N {
                let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {
                  let s = contract(Q[b, q, h, :], K[b, kv, h, :]^T) * scale
                  (lift_lse(s), V[b, kv, h, :])
                }
                par d in 0..D {
                  O[b, q, h, d] := bf16(o[d] / l)
                }
              }
            }
          }
        }
        """
        prog = parse_bean_source(src_tc)
        tp = typecheck_program(prog)
        sch = derive_schedule_schema(tp, target="cuda")
        cfg = sch.unpack(sch.default_vector())
        cfg["p0.tile_q"] = 64
        cfg["f0.tile_chunk"] = 64
        cfg["f0.mma_mode"] = "tc_mma"
        cfg["f0.smem_prec"] = "native"
        km = lower_typed_program(tp, "cuda", cfg, sch.pack(cfg), mega_envelope=env)
        node = MegaNode(
            "n0", "attn_tc", bean_source=src_tc,
            input_bindings={"Q": BufferBinding("Q"), "K": BufferBinding("K"), "V": BufferBinding("V")},
            output_bindings={"O": BufferBinding("O")},
            scalar_bindings={"scale": "0.125f"},
            dim_bindings={"B": "B", "N": "N", "M": "M", "H": "H", "D": "D"},
        )
        bmap = {
            nm: MegaBuffer(nm, "bf16", ("B", "N" if nm in ("Q", "O") else "M", "H", "D"), "output" if nm == "O" else "input")
            for nm in ("Q", "K", "V", "O")
        }
        pids = {"Q": 0, "K": 1, "V": 2, "O": 3}
        for M_val in (1, 17, 63, 64, 65, 1024, 1050):
            with self.subTest(M=M_val):
                dims = {"B": 1, "N": 64, "M": M_val, "H": 1, "D": 64}
                sfps = derive_stage_memory_footprints(km, node, bmap, pids, dims, (1, 1, 1))
                self.assertFalse(any(f.out_of_bounds_detected for f in sfps), f"TC-MMA M={M_val} false OOB!")

    # =========================================================================
    # 5. Soundness: Genuine OOBs MUST Still Be Flagged!
    # =========================================================================
    def test_genuine_oobs_still_flagged_synthetic_and_lowered(self) -> None:
        # 5a. Synthetic genuine OOB mutations (both small & >16-trip sizes!)
        oob_cases = [
            (
                "plus_one_outer",
                [
                    KLoop(
                        "c0", KLit(0, "i32"), KVar("T"), KLit(32, "i32"),
                        [
                            KDeclScalar("c_len", "i32", KBinOp("min", KLit(32, "i32"), KBinOp("-", KVar("T"), KVar("c0")))),
                            KLoop(
                                "j", KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"),
                                [
                                    KDeclScalar("idx", "i32", KBinOp("+", KBinOp("+", KVar("c0"), KVar("j")), KLit(1, "i32"))),
                                    KStoreGmem("Y", KVar("idx"), KLoadGmem("A", KVar("idx"), dtype="f32"), dtype="f32"),
                                ],
                            ),
                        ],
                    )
                ],
                550,
            ),
            (
                "plus_one_inner_assoc",
                [
                    KLoop(
                        "c0", KLit(0, "i32"), KVar("T"), KLit(32, "i32"),
                        [
                            KDeclScalar("c_len", "i32", KBinOp("min", KLit(32, "i32"), KBinOp("-", KVar("T"), KVar("c0")))),
                            KLoop(
                                "j", KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"),
                                [
                                    KDeclScalar("idx", "i32", KBinOp("+", KVar("c0"), KBinOp("+", KVar("j"), KLit(1, "i32")))),
                                    KStoreGmem("Y", KVar("idx"), KLoadGmem("A", KVar("idx"), dtype="f32"), dtype="f32"),
                                ],
                            ),
                        ],
                    )
                ],
                550,
            ),
            (
                "clen_32_without_min",
                [
                    KLoop(
                        "c0", KLit(0, "i32"), KVar("T"), KLit(32, "i32"),
                        [
                            KDeclScalar("c_len", "i32", KLit(32, "i32")),
                            KLoop(
                                "j", KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"),
                                [
                                    KDeclScalar("idx", "i32", KBinOp("+", KVar("c0"), KVar("j"))),
                                    KStoreGmem("Y", KVar("idx"), KLoadGmem("A", KVar("idx"), dtype="f32"), dtype="f32"),
                                ],
                            ),
                        ],
                    )
                ],
                550,
            ),
            (
                "off_by_one_loop_bound_T_plus_1",
                [
                    KLoop(
                        "c0", KLit(0, "i32"), KBinOp("+", KVar("T"), KLit(1, "i32")), KLit(32, "i32"),
                        [
                            KDeclScalar(
                                "c_len", "i32",
                                KBinOp("min", KLit(32, "i32"), KBinOp("-", KBinOp("+", KVar("T"), KLit(1, "i32")), KVar("c0"))),
                            ),
                            KLoop(
                                "j", KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"),
                                [
                                    KDeclScalar("idx", "i32", KBinOp("+", KVar("c0"), KVar("j"))),
                                    KStoreGmem("Y", KVar("idx"), KLoadGmem("A", KVar("idx"), dtype="f32"), dtype="f32"),
                                ],
                            ),
                        ],
                    )
                ],
                550,
            ),
            (
                "off_by_one_inner_j_le_clen",
                [
                    KLoop(
                        "c0", KLit(0, "i32"), KVar("T"), KLit(32, "i32"),
                        [
                            KDeclScalar("c_len", "i32", KBinOp("min", KLit(32, "i32"), KBinOp("-", KVar("T"), KVar("c0")))),
                            KLoop(
                                "j", KLit(0, "i32"), KBinOp("+", KVar("c_len"), KLit(1, "i32")), KLit(1, "i32"),
                                [
                                    KDeclScalar("idx", "i32", KBinOp("+", KVar("c0"), KVar("j"))),
                                    KStoreGmem("Y", KVar("idx"), KLoadGmem("A", KVar("idx"), dtype="f32"), dtype="f32"),
                                ],
                            ),
                        ],
                    )
                ],
                550,
            ),
            (
                "negative_index_oob",
                [
                    KLoop(
                        "c0", KLit(0, "i32"), KVar("T"), KLit(32, "i32"),
                        [
                            KDeclScalar("c_len", "i32", KBinOp("min", KLit(32, "i32"), KBinOp("-", KVar("T"), KVar("c0")))),
                            KLoop(
                                "j", KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"),
                                [
                                    KDeclScalar("idx", "i32", KBinOp("-", KBinOp("+", KVar("c0"), KVar("j")), KLit(1, "i32"))),
                                    KStoreGmem("Y", KVar("idx"), KLoadGmem("A", KVar("idx"), dtype="f32"), dtype="f32"),
                                ],
                            ),
                        ],
                    )
                ],
                65,
            ),
        ]

        for label, body, T_val in oob_cases:
            with self.subTest(oob=label):
                km, node, bmap, pids = _make_synthetic_km(f"oob_{label}", body, threads_per_cta=4)
                dv = verify_footprints_against_concrete_execution(km, node, bmap, pids, {"T": T_val}, (1, 1, 1))
                self.assertTrue(dv.sound, f"{label}: abstract suppressed genuine concrete OOB! {dv.missed_accesses}")
                self.assertTrue(dv.concrete_oob_detected, f"{label}: test bug, expected concrete OOB!")
                self.assertTrue(dv.abstract_oob_detected, f"{label}: genuine OOB NOT flagged by abstract analyzer!")
                res = prove_universal_intra_node_disjointness(km, node, bmap, pids, {"T": T_val}, (1, 1, 1))
                self.assertEqual(res.status, "proven_unsafe", f"{label}: expected proven_unsafe, got {res}")

        # 5b. Mutate real lowered scalar `tile_q=1` Pattern-4 attention KIR:
        #     (i) `c_idx = c0 + _tj` -> `c0 + _tj + 1`
        #     (ii) `c_len = select(...)` -> `c_len = 32` (missing `min`)
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)
        src = """
        bean attn_mut(Q: f32[B, H, T, D], K: f32[B, H, T, D], V: f32[B, H, T, D], scale: f32) -> (O: f32[B, H, T, D]) {
          par b in 0..B { par h in 0..H { par q in 0..T {
            let (m, l, o) = tile_fold kv in 0..T using OnlineSoftmax(D) {
              let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
              (lift_lse(s), V[b, h, kv, :])
            }
            par d in 0..D { O[b, h, q, d] := o[d] / l }
          } } }
        }
        """
        prog = parse_bean_source(src)
        tp = typecheck_program(prog)
        sch = derive_schedule_schema(tp, target="cuda")
        cfg = sch.unpack(sch.default_vector())
        cfg["p0.tile_q"] = 1
        cfg["f0.tile_chunk"] = 32
        km_base = lower_typed_program(tp, "cuda", cfg, sch.pack(cfg), mega_envelope=env)
        node = MegaNode(
            "n0", "attn_mut", bean_source=src,
            input_bindings={"Q": BufferBinding("Q"), "K": BufferBinding("K"), "V": BufferBinding("V")},
            output_bindings={"O": BufferBinding("O")},
            scalar_bindings={"scale": "0.125f"},
            dim_bindings={"B": "B", "H": "H", "T": "T", "D": "D"},
        )
        bmap = {
            nm: MegaBuffer(nm, "f32", ("B", "H", "T", "D"), "output" if nm == "O" else "input")
            for nm in ("Q", "K", "V", "O")
        }
        pids = {"Q": 0, "K": 1, "V": 2, "O": 3}

        # Mutation (i): c_idx = (c0 + _tj) + 1
        km_m1 = copy.deepcopy(km_base)
        def _mut_cidx(stmts) -> bool:
            for st in stmts:
                if isinstance(st, KDeclScalar) and st.name == "c_idx" and st.init is not None:
                    st.init = KBinOp("+", st.init, KLit(1, "i32"))
                    return True
                for f in ("body", "then_body", "else_body"):
                    sub = getattr(st, f, None)
                    if sub and _mut_cidx(sub):
                        return True
            return False
        self.assertTrue(_mut_cidx(km_m1.body))
        for T_m in (65, 550):
            res_m1 = prove_universal_intra_node_disjointness(km_m1, node, bmap, pids, {"B": 1, "H": 1, "T": T_m, "D": 32}, (T_m, 1, 1))
            self.assertEqual(res_m1.status, "proven_unsafe", f"Mutated c_idx+1 T={T_m} MUST be proven_unsafe!")

        # Mutation (ii): c_len = 32 (missing min clamp)
        km_m2 = copy.deepcopy(km_base)
        def _mut_clen(stmts) -> bool:
            for st in stmts:
                if isinstance(st, KDeclScalar) and st.name == "c_len":
                    st.init = KLit(32, "i32")
                    return True
                for f in ("body", "then_body", "else_body"):
                    sub = getattr(st, f, None)
                    if sub and _mut_clen(sub):
                        return True
            return False
        self.assertTrue(_mut_clen(km_m2.body))
        for T_m in (65, 550):
            res_m2 = prove_universal_intra_node_disjointness(km_m2, node, bmap, pids, {"B": 1, "H": 1, "T": T_m, "D": 32}, (T_m, 1, 1))
            self.assertEqual(res_m2.status, "proven_unsafe", f"Unclamped c_len=32 T={T_m} MUST be proven_unsafe!")
            if T_m == 65:
                dv_m2 = verify_footprints_against_concrete_execution(
                    km_m2, node, bmap, pids, {"B": 1, "H": 1, "T": T_m, "D": 32}, (T_m, 1, 1), tile_coords_list=[(0, 0, 0)]
                )
                self.assertTrue(dv_m2.sound)
                self.assertTrue(dv_m2.concrete_oob_detected)
                self.assertTrue(dv_m2.abstract_oob_detected)

    # =========================================================================
    # 6. Preserved Capabilities + Differential Soundness Across All Domains
    # =========================================================================
    def test_preserved_gemm_periodic_and_path_sensitive_footprints_with_differential(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)

        # 6a. Tiled GEMM (correlated remainder + lane unrolling)
        gemm_src = """
        bean gemm_p(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
          par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } }
        }
        """
        tp_g = typecheck_program(parse_bean_source(gemm_src))
        sch_g = derive_schedule_schema(tp_g, target="cuda")
        cfg_g = sch_g.unpack(sch_g.default_vector())
        cfg_g["c0.tile_k"] = 16
        km_g = lower_typed_program(tp_g, "cuda", cfg_g, sch_g.pack(cfg_g), mega_envelope=env)
        node_g = MegaNode(
            "g0", "gemm_p", bean_source=gemm_src,
            input_bindings={"A": BufferBinding("A"), "B": BufferBinding("B")},
            output_bindings={"C": BufferBinding("C")},
            dim_bindings={"M": "M", "K": "K", "N": "N"},
        )
        bmap_g = {
            "A": MegaBuffer("A", "f32", ("M", "K"), "input"),
            "B": MegaBuffer("B", "f32", ("N", "K"), "input"),
            "C": MegaBuffer("C", "f32", ("M", "N"), "output"),
        }
        pids_g = {"A": 0, "B": 1, "C": 2}
        dims_g = {"M": 37, "K": 53, "N": 41}
        res_g = prove_universal_intra_node_disjointness(km_g, node_g, bmap_g, pids_g, dims_g, (2, 2, 1))
        self.assertEqual(res_g.status, "proven_safe", f"GEMM regressed: {res_g.reasons}")
        dv_g = verify_footprints_against_concrete_execution(km_g, node_g, bmap_g, pids_g, dims_g, (2, 2, 1))
        self.assertTrue(dv_g.sound, f"GEMM differential soundness failed: {dv_g.missed_accesses}")
        self.assertFalse(dv_g.concrete_oob_detected)
        self.assertFalse(dv_g.abstract_oob_detected)

        # 6b. Vectorised grid-stride periodic set + path-sensitive alignment branches + tile_local locality
        ew1 = "bean ew_p(X: f32[N]) -> (Tmp: f32[N]) { par i in 0..N { Tmp[i] := X[i] + 1.0 } }"
        ew2 = "bean ew_c(Tmp: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := Tmp[i] * 2.0 } }"
        tp1 = typecheck_program(parse_bean_source(ew1))
        sc1 = derive_schedule_schema(tp1, target="cuda")
        c1 = sc1.unpack(sc1.default_vector())
        c1["p0.vec_width"] = 4
        c1["p0.grid_mode"] = "grid_stride_sm"
        km1 = lower_typed_program(tp1, "cuda", c1, sc1.pack(c1), mega_envelope=env)

        tp2 = typecheck_program(parse_bean_source(ew2))
        sc2 = derive_schedule_schema(tp2, target="cuda")
        c2 = sc2.unpack(sc2.default_vector())
        c2["p0.vec_width"] = 4
        c2["p0.grid_mode"] = "grid_stride_sm"
        km2 = lower_typed_program(tp2, "cuda", c2, sc2.pack(c2), mega_envelope=env)

        n1 = MegaNode("n1", "ew_p", bean_source=ew1, input_bindings={"X": BufferBinding("X")}, output_bindings={"Tmp": BufferBinding("Tmp")}, dim_bindings={"N": "N"})
        n2 = MegaNode("n2", "ew_c", bean_source=ew2, input_bindings={"Tmp": BufferBinding("Tmp")}, output_bindings={"Y": BufferBinding("Y")}, dim_bindings={"N": "N"})
        bm = {
            "X": MegaBuffer("X", "f32", ("N",), "input"),
            "Tmp": MegaBuffer("Tmp", "f32", ("N",), "scratch"),
            "Y": MegaBuffer("Y", "f32", ("N",), "output"),
        }
        pm = {"X": 0, "Tmp": 1, "Y": 2}
        for N_v in (512, 513, 1029):
            res_d = prove_universal_intra_node_disjointness(km1, n1, bm, pm, {"N": N_v}, (4, 1, 1))
            self.assertEqual(res_d.status, "proven_safe", f"Grid-stride vec4 N={N_v}: {res_d.reasons}")
            res_l = prove_tile_local_locality(km1, n1, km2, n2, "Tmp", bm, pm, {"N": N_v}, (4, 1, 1))
            self.assertEqual(res_l.status, "proven_safe", f"tile_local vec4 N={N_v}: {res_l.reasons}")
            dv_p = verify_footprints_against_concrete_execution(km1, n1, bm, pm, {"N": N_v}, (4, 1, 1))
            self.assertTrue(dv_p.sound, f"Grid-stride vec4 N={N_v} differential: {dv_p.missed_accesses}")
            self.assertFalse(dv_p.abstract_oob_detected)

    # =========================================================================
    # 7. Blocker 1: TC-MMA `tile_q >= 32` Pattern-4 `KAsyncCopyG2S` & Precomputed Offsets
    # =========================================================================
    def test_blocker1_tcmma_pattern4_async_copy_and_weakened_row_valid(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)
        src_attn = """
        bean attn_b1(Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D], scale: f32) -> (O: bf16[B, H, T, D]) {
          par b in 0..B {
            par h in 0..H {
              par q in 0..T {
                let (m, l, o) = tile_fold kv in 0..T using OnlineSoftmax(D) {
                  let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
                  (lift_lse(s), V[b, h, kv, :])
                }
                par d in 0..D {
                  O[b, h, q, d] := bf16(o[d] / l)
                }
              }
            }
          }
        }
        """
        tp = typecheck_program(parse_bean_source(src_attn))
        sch = derive_schedule_schema(tp, target="cuda")
        cfg = sch.unpack(sch.default_vector())
        node = MegaNode(
            "n0", "attn_b1", bean_source=src_attn,
            input_bindings={"Q": BufferBinding("Q"), "K": BufferBinding("K"), "V": BufferBinding("V")},
            output_bindings={"O": BufferBinding("O")},
            scalar_bindings={"scale": "0.125f"},
            dim_bindings={"B": "B", "H": "H", "T": "T", "D": "D"},
        )
        bmap = {
            nm: MegaBuffer(nm, "bf16", ("B", "H", "T", "D"), "output" if nm == "O" else "input")
            for nm in ("Q", "K", "V", "O")
        }
        pids = {"Q": 0, "K": 1, "V": 2, "O": 3}

        # Positive: real TC-MMA Pattern-4 across tile_q in {32, 64}, q_resident in {per_kv, smem, reg},
        # T in {128, 137, 256}, and both aligned (D=64) and non-aligned (D=48, 50) head dims!
        km_for_mut = None
        for tq, tc in ((32, 32), (64, 64)):
            for qr in ("per_kv", "smem", "reg"):
                c = dict(cfg)
                c.update({
                    "p0.tile_q": tq,
                    "f0.tile_chunk": tc,
                    "f0.mma_mode": "tc_mma",
                    "f0.smem_prec": "native",
                    "f0.q_resident": qr,
                    "f0.pipe_stages": 2,
                })
                km = lower_typed_program(tp, "cuda", c, sch.pack(c), mega_envelope=env)
                if tq == 32 and qr == "per_kv":
                    km_for_mut = km
                for T_val, D_val in ((128, 64), (137, 64), (256, 64), (128, 48), (128, 50)):
                    with self.subTest(tq=tq, tc=tc, qr=qr, T=T_val, D=D_val):
                        dims = {"B": 1, "H": 2, "T": T_val, "D": D_val}
                        gx = _eval_dim_expr(km.launch.grid_expr[0], dims) or 1
                        gy = _eval_dim_expr(km.launch.grid_expr[1], dims) or 1
                        res = prove_universal_intra_node_disjointness(km, node, bmap, pids, dims, (gx, gy, 1))
                        self.assertEqual(res.status, "proven_safe", f"TC-MMA failed: {res.reasons}")
                        sfps = derive_stage_memory_footprints(km, node, bmap, pids, dims, (gx, gy, 1))
                        self.assertFalse(any(f.out_of_bounds_detected for f in sfps))

        # Positive synthetic KAsyncCopyG2S: (a) row_valid = (row < T) with precomputed row_off = row * D,
        # (b) unconditionally false row_valid = KLit(False) skips read even with OOB offset!
        body_async_ok = [
            KLoop(
                "c0", KLit(0, "i32"), KVar("T"), KLit(32, "i32"),
                [
                    KDeclScalar("r_loc", "i32", KVar("threadIdx.x")),
                    KDeclScalar("row", "i32", KBinOp("+", KVar("c0"), KVar("r_loc"))),
                    KDeclScalar("row_off", "i32", KBinOp("*", KVar("row"), KVar("D"))),
                    KAsyncCopyG2S(
                        "sK", None, KVar("r_loc"), KLit(0, "i32"),
                        "A", KVar("row_off"),
                        KBinOp("<", KVar("row"), KVar("T")),
                        KLit(0, "i32"), KVar("D"),
                        "bf16", 64, 0, None, 32, 32, unpredicated=False,
                    ),
                    KAsyncCopyG2S(
                        "sK", None, KVar("r_loc"), KLit(0, "i32"),
                        "A", KLit(999999, "i32"),
                        KLit(False, "bool"),
                        KLit(0, "i32"), KVar("D"),
                        "bf16", 64, 0, None, 32, 32, unpredicated=False,
                    ),
                ],
            )
        ]
        km_aok, node_aok, bmap_aok, pids_aok = _make_synthetic_km(
            "async_ok", body_async_ok, dim_args=("T", "D"),
            buf_specs=(("A", "bf16", ("T", "D"), False), ("Y", "bf16", ("T", "D"), True)),
            threads_per_cta=32,
        )
        for T_a in (128, 137, 256):
            dv_a = verify_footprints_against_concrete_execution(km_aok, node_aok, bmap_aok, pids_aok, {"T": T_a, "D": 64}, (1, 1, 1))
            self.assertTrue(dv_a.sound, f"Synthetic async T={T_a}: {dv_a.missed_accesses}")
            self.assertFalse(dv_a.abstract_oob_detected)

        # Adversarial negative 1: weaken synthetic KAsyncCopyG2S `row_valid` to `row < T + 8` -> MUST catch OOB!
        body_async_weak = [
            KLoop(
                "c0", KLit(0, "i32"), KVar("T"), KLit(32, "i32"),
                [
                    KDeclScalar("r_loc", "i32", KVar("threadIdx.x")),
                    KDeclScalar("row", "i32", KBinOp("+", KVar("c0"), KVar("r_loc"))),
                    KDeclScalar("row_off", "i32", KBinOp("*", KVar("row"), KVar("D"))),
                    KAsyncCopyG2S(
                        "sK", None, KVar("r_loc"), KLit(0, "i32"),
                        "A", KVar("row_off"),
                        KBinOp("<", KVar("row"), KBinOp("+", KVar("T"), KLit(8, "i32"))),
                        KLit(0, "i32"), KVar("D"),
                        "bf16", 64, 0, None, 32, 32, unpredicated=False,
                    ),
                ],
            )
        ]
        km_awk, node_awk, bmap_awk, pids_awk = _make_synthetic_km(
            "async_weak", body_async_weak, dim_args=("T", "D"),
            buf_specs=(("A", "bf16", ("T", "D"), False), ("Y", "bf16", ("T", "D"), True)),
            threads_per_cta=32,
        )
        res_awk = prove_universal_intra_node_disjointness(km_awk, node_awk, bmap_awk, pids_awk, {"T": 137, "D": 64}, (1, 1, 1))
        self.assertEqual(res_awk.status, "proven_unsafe", f"Weakened row_valid (row < T+8) MUST fail: {res_awk}")
        dv_awk = verify_footprints_against_concrete_execution(km_awk, node_awk, bmap_awk, pids_awk, {"T": 137, "D": 64}, (1, 1, 1))
        self.assertTrue(dv_awk.sound)
        self.assertTrue(dv_awk.concrete_oob_detected)
        self.assertTrue(dv_awk.abstract_oob_detected)

        # Adversarial negative 2: weaken `row_valid` in REAL lowered TC-MMA Pattern-4 `KAsyncCopyG2S` (`row < T + 8`)!
        self.assertIsNotNone(km_for_mut)
        km_mut = copy.deepcopy(km_for_mut)
        mutated_async = False
        def _weaken_async(stmts) -> None:
            nonlocal mutated_async
            for st in stmts:
                if isinstance(st, KAsyncCopyG2S) and not getattr(st, "unpredicated", False):
                    if isinstance(st.row_valid, KBinOp) and st.row_valid.op == "<":
                        st.row_valid = KBinOp("<", st.row_valid.lhs, KBinOp("+", st.row_valid.rhs, KLit(8, "i32")))
                        mutated_async = True
                for fld in ("body", "then_body", "else_body"):
                    sub = getattr(st, fld, None)
                    if sub:
                        _weaken_async(sub)
        _weaken_async(km_mut.body)
        self.assertTrue(mutated_async, "Expected predicated KAsyncCopyG2S in TC-MMA Pattern-4 KIR")
        dims_m = {"B": 1, "H": 1, "T": 137, "D": 64}
        gx_m = _eval_dim_expr(km_mut.launch.grid_expr[0], dims_m) or 1
        gy_m = _eval_dim_expr(km_mut.launch.grid_expr[1], dims_m) or 1
        res_mut = prove_universal_intra_node_disjointness(km_mut, node, bmap, pids, dims_m, (gx_m, gy_m, 1))
        self.assertEqual(res_mut.status, "proven_unsafe", f"Weakened real TC-MMA KAsyncCopyG2S MUST fail: {res_mut}")

    # =========================================================================
    # 8. Blocker 2: Arena `alias_byte_offset > 0` on 2D GEMM, Transpose & Multi-Output
    # =========================================================================
    def test_blocker2_arena_alias_offset_disjoint_and_overlap_rejected(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)

        # 8a. 2D-tiled GEMM with `alias_byte_offset = 65536` (>128 tiles!)
        gemm_src = """
        bean gemm_b2(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
          par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } }
        }
        """
        tp_g = typecheck_program(parse_bean_source(gemm_src))
        sch_g = derive_schedule_schema(tp_g, target="cuda")
        cfg_g = sch_g.unpack(sch_g.default_vector())
        km_g = lower_typed_program(tp_g, "cuda", cfg_g, sch_g.pack(cfg_g), mega_envelope=env)
        node_g = MegaNode(
            "g0", "gemm_b2", bean_source=gemm_src,
            input_bindings={"A": BufferBinding("A"), "B": BufferBinding("B")},
            output_bindings={"C": BufferBinding("C")},
            dim_bindings={"M": "M", "K": "K", "N": "N"},
        )
        dims_g = {"M": 512, "K": 64, "N": 512}
        gx_g = _eval_dim_expr(km_g.launch.grid_expr[0], dims_g) or 1
        gy_g = _eval_dim_expr(km_g.launch.grid_expr[1], dims_g) or 1
        self.assertGreater(gx_g * gy_g, 128)
        bmap_g = {
            "A": MegaBuffer("A", "f32", ("M", "K"), "input"),
            "B": MegaBuffer("B", "f32", ("N", "K"), "input"),
            "arena": MegaBuffer("arena", "u8", ("2097152",), "scratch"),
            "C": MegaBuffer("C", "f32", ("M", "N"), "scratch", alias_of="arena", alias_byte_offset=65536),
        }
        res_g = prove_universal_intra_node_disjointness(km_g, node_g, bmap_g, {"A": 0, "B": 1, "arena": 2}, dims_g, (gx_g, gy_g, 1))
        self.assertEqual(res_g.status, "proven_safe", f"GEMM alias=65536 failed: {res_g}")
        self.assertEqual(res_g.proof_kind, "universal_symbolic_affine_periodic")

        # 8b. 2D-tiled transpose with `alias_byte_offset = 65536` (>128 tiles!)
        tr_src = """
        bean tr_b2(X: f32[R, C]) -> (Y: f32[C, R]) {
          par r in 0..R { par c in 0..C { Y[c, r] := X[r, c] } }
        }
        """
        tp_tr = typecheck_program(parse_bean_source(tr_src))
        sch_tr = derive_schedule_schema(tp_tr, target="cuda")
        cfg_tr = sch_tr.unpack(sch_tr.default_vector())
        km_tr = lower_typed_program(tp_tr, "cuda", cfg_tr, sch_tr.pack(cfg_tr), mega_envelope=env)
        node_tr = MegaNode(
            "tr0", "tr_b2", bean_source=tr_src,
            input_bindings={"X": BufferBinding("X")},
            output_bindings={"Y": BufferBinding("Y")},
            dim_bindings={"R": "R", "C": "C"},
        )
        dims_tr = {"R": 512, "C": 128}
        gx_tr = _eval_dim_expr(km_tr.launch.grid_expr[0], dims_tr) or 1
        gy_tr = _eval_dim_expr(km_tr.launch.grid_expr[1], dims_tr) or 1
        self.assertGreater(gx_tr * gy_tr, 128)
        bmap_tr = {
            "X": MegaBuffer("X", "f32", ("R", "C"), "input"),
            "arena": MegaBuffer("arena", "u8", ("4194304",), "scratch"),
            "Y": MegaBuffer("Y", "f32", ("C", "R"), "scratch", alias_of="arena", alias_byte_offset=65536),
        }
        res_tr = prove_universal_intra_node_disjointness(km_tr, node_tr, bmap_tr, {"X": 0, "arena": 1}, dims_tr, (gx_tr, gy_tr, 1))
        self.assertEqual(res_tr.status, "proven_safe", f"Transpose alias=65536 failed: {res_tr}")

        # 8c. Multi-output kernel sharing a single scratch arena:
        #     - Non-overlapping offsets (`OutA @ 0`, `OutB @ 65536` with `size_A = 65536`) -> `proven_safe`!
        #     - Overlapping offsets (`OutA @ 0`, `OutB @ 32768` where `0 + 65536 > 32768`) -> `proven_unsafe`!
        #     - Arena overflow (`OutB @ 65536` with `arena = 100000 < 65536 + 65536`) -> `proven_unsafe`!
        dual_src = """
        bean dual_out(X: f32[M, N]) -> (Y1: f32[M, N], Y2: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y1[m, n] := X[m, n] + 1.0
              Y2[m, n] := X[m, n] * 2.0
            }
          }
        }
        """
        tp_d = typecheck_program(parse_bean_source(dual_src))
        sch_d = derive_schedule_schema(tp_d, target="cuda")
        cfg_d = sch_d.unpack(sch_d.default_vector())
        km_d = lower_typed_program(tp_d, "cuda", cfg_d, sch_d.pack(cfg_d), mega_envelope=env)
        node_d = MegaNode(
            "d0", "dual_out", bean_source=dual_src,
            input_bindings={"X": BufferBinding("X")},
            output_bindings={"Y1": BufferBinding("Y1"), "Y2": BufferBinding("Y2")},
            dim_bindings={"M": "M", "N": "N"},
        )
        dims_d = {"M": 128, "N": 128}  # 128 * 128 * 4 = 65536 bytes each
        gx_d = _eval_dim_expr(km_d.launch.grid_expr[0], dims_d) or 1
        gy_d = _eval_dim_expr(km_d.launch.grid_expr[1], dims_d) or 1

        bmap_ok = {
            "X": MegaBuffer("X", "f32", ("M", "N"), "input"),
            "arena": MegaBuffer("arena", "u8", ("131072",), "scratch"),
            "Y1": MegaBuffer("Y1", "f32", ("M", "N"), "scratch", alias_of="arena", alias_byte_offset=0),
            "Y2": MegaBuffer("Y2", "f32", ("M", "N"), "scratch", alias_of="arena", alias_byte_offset=65536),
        }
        res_ok = prove_universal_intra_node_disjointness(km_d, node_d, bmap_ok, {"X": 0, "arena": 1}, dims_d, (gx_d, gy_d, 1))
        self.assertEqual(res_ok.status, "proven_safe", f"Disjoint dual arena outputs failed: {res_ok}")

        bmap_ov = {
            "X": MegaBuffer("X", "f32", ("M", "N"), "input"),
            "arena": MegaBuffer("arena", "u8", ("131072",), "scratch"),
            "Y1": MegaBuffer("Y1", "f32", ("M", "N"), "scratch", alias_of="arena", alias_byte_offset=0),
            "Y2": MegaBuffer("Y2", "f32", ("M", "N"), "scratch", alias_of="arena", alias_byte_offset=32768),
        }
        res_ov = prove_universal_intra_node_disjointness(km_d, node_d, bmap_ov, {"X": 0, "arena": 1}, dims_d, (gx_d, gy_d, 1))
        self.assertEqual(res_ov.status, "proven_unsafe", f"Overlapping arena offsets MUST be rejected: {res_ov}")

        bmap_oflow = {
            "X": MegaBuffer("X", "f32", ("M", "N"), "input"),
            "arena": MegaBuffer("arena", "u8", ("100000",), "scratch"),
            "Y1": MegaBuffer("Y1", "f32", ("M", "N"), "scratch", alias_of="arena", alias_byte_offset=0),
            "Y2": MegaBuffer("Y2", "f32", ("M", "N"), "scratch", alias_of="arena", alias_byte_offset=65536),
        }
        res_oflow = prove_universal_intra_node_disjointness(km_d, node_d, bmap_oflow, {"X": 0, "arena": 1}, dims_d, (gx_d, gy_d, 1))
        self.assertEqual(res_oflow.status, "proven_unsafe", f"Arena overflow MUST be rejected: {res_oflow}")

    # =========================================================================
    # 9. Blocker 3: `epilogue_mode=reg_pack/smem_vec` (>128 tiles) & `cta_order=swizzle4/swizzle8`
    # =========================================================================
    def test_blocker3_gemm_reg_pack_smem_vec_and_cta_swizzle(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)
        gemm_bf16 = """
        bean gemm_b3(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) {
          par m in 0..M { par n in 0..N { C[m, n] := bf16(contract(A[m, :], B[n, :]^T)) } }
        }
        """
        tp_gb = typecheck_program(parse_bean_source(gemm_bf16))
        sch_gb = derive_schedule_schema(tp_gb, target="cuda")
        cfg_gb = sch_gb.unpack(sch_gb.default_vector())
        node_gb = MegaNode(
            "g0", "gemm_b3", bean_source=gemm_bf16,
            input_bindings={"A": BufferBinding("A"), "B": BufferBinding("B")},
            output_bindings={"C": BufferBinding("C")},
            dim_bindings={"M": "M", "K": "K", "N": "N"},
        )
        bmap_gb = {
            "A": MegaBuffer("A", "bf16", ("M", "K"), "input"),
            "B": MegaBuffer("B", "bf16", ("N", "K"), "input"),
            "C": MegaBuffer("C", "bf16", ("M", "N"), "output"),
        }
        pids_gb = {"A": 0, "B": 1, "C": 2}

        kms: dict[tuple[str, str], KernelModule] = {}
        for ep in ("direct", "reg_pack", "smem_vec"):
            for cta in ("row", "swizzle4", "swizzle8"):
                c = dict(cfg_gb)
                c.update({
                    "c0.mma_mode": "tc_mma",
                    "c0.smem_prec": "native",
                    "p0.tile_m": 64,
                    "p1.tile_n": 64,
                    "p0.warps_m": 2,
                    "p1.warps_n": 2,
                    "p1.epilogue_mode": ep,
                    "p0.cta_order": cta,
                })
                km3 = lower_typed_program(tp_gb, "cuda", c, sch_gb.pack(c), mega_envelope=env)
                kms[(ep, cta)] = km3
                # Both aligned (2048x2048 -> 1024 tiles >> 128) and irregular non-divisible (1999x2003)!
                for dims3 in ({"M": 2048, "K": 64, "N": 2048}, {"M": 1999, "K": 64, "N": 2003}):
                    with self.subTest(ep=ep, cta=cta, M=dims3["M"], N=dims3["N"]):
                        gx3 = _eval_dim_expr(km3.launch.grid_expr[0], dims3) or 1
                        gy3 = _eval_dim_expr(km3.launch.grid_expr[1], dims3) or 1
                        self.assertEqual(gx3 * gy3, 1024)
                        res3 = prove_universal_intra_node_disjointness(km3, node_gb, bmap_gb, pids_gb, dims3, (gx3, gy3, 1))
                        self.assertEqual(res3.status, "proven_safe", f"ep={ep} cta={cta} {dims3} failed: {res3}")
                        self.assertEqual(res3.proof_kind, "universal_symbolic_affine_periodic")

        # Also verify combined Blocker 2 + Blocker 3: `reg_pack` + `swizzle8` + `alias_byte_offset=65536`!
        bmap_comb = {
            "A": MegaBuffer("A", "bf16", ("M", "K"), "input"),
            "B": MegaBuffer("B", "bf16", ("N", "K"), "input"),
            "arena": MegaBuffer("arena", "u8", ("16777216",), "scratch"),
            "C": MegaBuffer("C", "bf16", ("M", "N"), "scratch", alias_of="arena", alias_byte_offset=65536),
        }
        res_comb = prove_universal_intra_node_disjointness(
            kms[("reg_pack", "swizzle8")], node_gb, bmap_comb, {"A": 0, "B": 1, "arena": 2},
            {"M": 2048, "K": 64, "N": 2048}, (32, 32, 1),
        )
        self.assertEqual(res_comb.status, "proven_safe", f"Combined reg_pack+swizzle8+alias failed: {res_comb}")

        # Differential concrete-vs-abstract soundness on small swizzled `reg_pack` and `smem_vec`!
        for ep in ("reg_pack", "smem_vec"):
            dv3 = verify_footprints_against_concrete_execution(
                kms[(ep, "swizzle4")], node_gb, bmap_gb, pids_gb,
                {"M": 130, "K": 32, "N": 195}, (4, 3, 1),
                tile_coords_list=[(0, 0, 0), (1, 0, 0), (3, 2, 0)],
            )
            self.assertTrue(dv3.sound, f"{ep}+swizzle4 differential failed: {dv3.missed_accesses}")
            self.assertFalse(dv3.concrete_oob_detected)
            self.assertFalse(dv3.abstract_oob_detected)

        # Adversarial negatives: mutated OOB stores in `reg_pack`, `smem_vec`, and `swizzle8` MUST be rejected!
        def _mutate_store_oob(stmts) -> bool:
            found = False
            for st in stmts:
                if isinstance(st, KVecStorePack) and st.tensor == "C":
                    st.base_offset_u64 = KBinOp("+", st.base_offset_u64, KLit(64, "i32"))
                    found = True
                elif isinstance(st, KStoreGmem) and st.tensor == "C":
                    st.offset_u64 = KBinOp("+", st.offset_u64, KLit(64, "i32"))
                    found = True
                for fld in ("body", "then_body", "else_body"):
                    sub = getattr(st, fld, None)
                    if sub and _mutate_store_oob(sub):
                        found = True
            return found

        for ep, cta in (("reg_pack", "row"), ("smem_vec", "row"), ("direct", "swizzle8"), ("reg_pack", "swizzle4")):
            km_bad = copy.deepcopy(kms[(ep, cta)])
            self.assertTrue(_mutate_store_oob(km_bad.body), f"No C store found in {ep}/{cta}")
            res_bad = prove_universal_intra_node_disjointness(
                km_bad, node_gb, bmap_gb, pids_gb, {"M": 2048, "K": 64, "N": 2048}, (32, 32, 1)
            )
            self.assertEqual(res_bad.status, "proven_unsafe", f"Mutated OOB store in {ep}/{cta} MUST fail: {res_bad}")

        # Adversarial negative: broken swizzle `_grp_sz` (non-bijective remapping!) MUST NOT pass!
        km_bad_swz = copy.deepcopy(kms[("direct", "swizzle4")])
        mut_swz = False
        for st in km_bad_swz.body:
            if isinstance(st, KDeclScalar) and st.name == "_grp_sz" and st.init is not None:
                st.init = KBinOp("*", KVar("_grid_m"), KLit(3, "i32"))  # mismatches grp_w=4!
                mut_swz = True
                break
        self.assertTrue(mut_swz)
        res_bad_swz = prove_universal_intra_node_disjointness(
            km_bad_swz, node_gb, bmap_gb, pids_gb, {"M": 2048, "K": 64, "N": 2048}, (32, 32, 1)
        )
        self.assertNotEqual(res_bad_swz.status, "proven_safe", f"Broken non-bijective swizzle MUST NOT pass: {res_bad_swz}")

    # =========================================================================
    # 10. Blocker 4: Periodic Loops > 16 Iters (`V >= 4096` Softmax/CE & `R >= 4096` Transpose)
    # =========================================================================
    def test_blocker4_periodic_loops_gt16_iters_softmax_ce_transpose(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)

        # 10a. Row-parallel log-softmax with V = 4096, 4097, 65536 (>16 periodic iterations)
        sm_src = """
        bean log_softmax_b4(X: f32[R, V]) -> (Y: f32[R, V]) {
          par r in 0..R {
            let (m, l) = tile_fold c in 0..V using OnlineLSE { lift_lse(X[r, c]) }
            let lse = m + log(l)
            par c in 0..V { Y[r, c] := X[r, c] - lse }
          }
        }
        """
        tp_sm = typecheck_program(parse_bean_source(sm_src))
        sch_sm = derive_schedule_schema(tp_sm, target="cuda")
        cfg_sm = sch_sm.unpack(sch_sm.default_vector())
        km_sm = lower_typed_program(tp_sm, "cuda", cfg_sm, sch_sm.pack(cfg_sm), mega_envelope=env)
        node_sm = MegaNode(
            "sm0", "log_softmax_b4", bean_source=sm_src,
            input_bindings={"X": BufferBinding("X")},
            output_bindings={"Y": BufferBinding("Y")},
            dim_bindings={"R": "R", "V": "V"},
        )
        bmap_sm = {"X": MegaBuffer("X", "f32", ("R", "V"), "input"), "Y": MegaBuffer("Y", "f32", ("R", "V"), "output")}
        for V_val in (4096, 4097, 65536):
            res_sm = prove_universal_intra_node_disjointness(km_sm, node_sm, bmap_sm, {"X": 0, "Y": 1}, {"R": 128, "V": V_val}, (128, 1, 1))
            self.assertEqual(res_sm.status, "proven_safe", f"Softmax V={V_val} failed: {res_sm}")
            # Verify exact finite upper bound on periodic loop writes (NOT None / inconclusive!)
            t0_sm = derive_tile_memory_footprints(km_sm, node_sm, bmap_sm, {"X": 0, "Y": 1}, {"R": 128, "V": V_val}, (0, 0, 0), (128, 1, 1))
            w_sm = [f for f in t0_sm if f.is_write][0]
            self.assertEqual(w_sm.byte_start, 0)
            self.assertEqual(w_sm.byte_end, V_val * 4)
            self.assertTrue(all(ps.sym_aff is not None and ps.sym_aff.exact for ps in w_sm.periodic_sets))

        # 10b. Row-parallel CrossEntropy backward (V = 4096)
        ce_src = """
        bean ce_bwd_b4(X: f32[R, V], target: i32[R]) -> (dX: f32[R, V], loss: f32[R]) {
          par r in 0..R {
            let (m, l) = tile_fold c in 0..V using OnlineLSE { lift_lse(X[r, c]) }
            let lse = m + log(l)
            let tgt = target[r]
            loss[r] := lse - X[r, clamp_idx(tgt, V)]
            par c in 0..V { dX[r, c] := exp(X[r, c] - lse) - mask(c == tgt, 1.0, 0.0) }
          }
        }
        """
        tp_ce = typecheck_program(parse_bean_source(ce_src))
        sch_ce = derive_schedule_schema(tp_ce, target="cuda")
        cfg_ce = sch_ce.unpack(sch_ce.default_vector())
        km_ce = lower_typed_program(tp_ce, "cuda", cfg_ce, sch_ce.pack(cfg_ce), mega_envelope=env)
        node_ce = MegaNode(
            "ce0", "ce_bwd_b4", bean_source=ce_src,
            input_bindings={"X": BufferBinding("X"), "target": BufferBinding("target")},
            output_bindings={"dX": BufferBinding("dX"), "loss": BufferBinding("loss")},
            dim_bindings={"R": "R", "V": "V"},
        )
        bmap_ce = {
            "X": MegaBuffer("X", "f32", ("R", "V"), "input"),
            "target": MegaBuffer("target", "i32", ("R",), "input"),
            "dX": MegaBuffer("dX", "f32", ("R", "V"), "output"),
            "loss": MegaBuffer("loss", "f32", ("R",), "output"),
        }
        res_ce = prove_universal_intra_node_disjointness(
            km_ce, node_ce, bmap_ce, {"X": 0, "target": 1, "dX": 2, "loss": 3}, {"R": 128, "V": 4096}, (128, 1, 1)
        )
        self.assertEqual(res_ce.status, "proven_safe", f"CE backward V=4096 failed: {res_ce}")

        # 10c. Row-parallel transpose with R = 4096, 4097, 65536 (>16 periodic strided column writes!)
        tr_rp = """
        bean tr_rp_b4(X: f32[C, R]) -> (Y: f32[R, C]) {
          par c in 0..C {
            let m = tile_fold r in 0..R using Sum { X[c, r] }
            par r in 0..R { Y[r, c] := X[c, r] + m * 0.0 }
          }
        }
        """
        tp_tr = typecheck_program(parse_bean_source(tr_rp))
        sch_tr = derive_schedule_schema(tp_tr, target="cuda")
        cfg_tr = sch_tr.unpack(sch_tr.default_vector())
        km_tr = lower_typed_program(tp_tr, "cuda", cfg_tr, sch_tr.pack(cfg_tr), mega_envelope=env)
        node_tr = MegaNode(
            "tr0", "tr_rp_b4", bean_source=tr_rp,
            input_bindings={"X": BufferBinding("X")},
            output_bindings={"Y": BufferBinding("Y")},
            dim_bindings={"R": "R", "C": "C"},
        )
        bmap_tr = {"X": MegaBuffer("X", "f32", ("C", "R"), "input"), "Y": MegaBuffer("Y", "f32", ("R", "C"), "output")}
        for R_val in (4096, 4097, 65536):
            res_tr = prove_universal_intra_node_disjointness(km_tr, node_tr, bmap_tr, {"X": 0, "Y": 1}, {"R": R_val, "C": 128}, (128, 1, 1))
            self.assertEqual(res_tr.status, "proven_safe", f"Row-parallel transpose R={R_val} failed: {res_tr}")

        # 10d. Synthetic arbitrary-iteration periodic loops (17, 64, 512, 4096, 65536 iters) + mutated `V + 1` OOB!
        body_per_ok = [
            KDeclScalar("r", "i32", KVar("blockIdx.x")),
            KLoop(
                "c", KVar("threadIdx.x"), KVar("V"), KLit(32, "i32"),
                [
                    KStoreGmem(
                        "Y",
                        KBinOp("+", KBinOp("*", KVar("r"), KVar("V")), KVar("c")),
                        KLoadGmem("A", KBinOp("+", KBinOp("*", KVar("r"), KVar("V")), KVar("c")), dtype="f32"),
                        dtype="f32",
                    )
                ],
            ),
        ]
        km_pok, node_pok, bmap_pok, pids_pok = _make_synthetic_km(
            "per_ok", body_per_ok, dim_args=("R", "V"),
            buf_specs=(("A", "f32", ("R", "V"), False), ("Y", "f32", ("R", "V"), True)),
            threads_per_cta=32,
        )
        for iters in (17, 64, 512, 4096):
            V_i = iters * 32 + 7  # irregular non-divisible bound!
            res_pok = prove_universal_intra_node_disjointness(km_pok, node_pok, bmap_pok, pids_pok, {"R": 128, "V": V_i}, (128, 1, 1))
            self.assertEqual(res_pok.status, "proven_safe", f"Periodic iters={iters} V={V_i} failed: {res_pok}")

        # Adversarial negative: mutate `c < V` to `c < V + 1` -> MUST be `proven_unsafe`!
        km_pbad = copy.deepcopy(km_pok)
        for st in km_pbad.body:
            if isinstance(st, KLoop) and st.var == "c":
                st.end = KBinOp("+", KVar("V"), KLit(1, "i32"))
        res_pbad = prove_universal_intra_node_disjointness(km_pbad, node_pok, bmap_pok, pids_pok, {"R": 128, "V": 4096}, (128, 1, 1))
        self.assertEqual(res_pbad.status, "proven_unsafe", f"Mutated V+1 periodic store MUST fail: {res_pbad}")

        # Adversarial negative on real lowered CE backward: mutate `par c` loop bound `V` -> `V + 1`!
        km_ce_bad = copy.deepcopy(km_ce)
        mut_ce = False
        def _mut_ce_loop(stmts) -> None:
            nonlocal mut_ce
            for st in stmts:
                if isinstance(st, KLoop) and isinstance(st.end, KVar) and st.end.name == "V":
                    # Only mutate loop that writes dX
                    if any(isinstance(b, KStoreGmem) and b.tensor == "dX" for b in st.body):
                        st.end = KBinOp("+", KVar("V"), KLit(1, "i32"))
                        mut_ce = True
                for fld in ("body", "then_body", "else_body"):
                    sub = getattr(st, fld, None)
                    if sub:
                        _mut_ce_loop(sub)
        _mut_ce_loop(km_ce_bad.body)
        self.assertTrue(mut_ce, "Expected dX write KLoop with end=V in CE backward KIR")
        res_ce_bad = prove_universal_intra_node_disjointness(
            km_ce_bad, node_ce, bmap_ce, {"X": 0, "target": 1, "dX": 2, "loss": 3}, {"R": 128, "V": 4096}, (128, 1, 1)
        )
        self.assertEqual(res_ce_bad.status, "proven_unsafe", f"Mutated V+1 CE store MUST fail: {res_ce_bad}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
