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
    KBinOp,
    KDeclScalar,
    KIf,
    KLit,
    KLoadGmem,
    KLoop,
    KSelect,
    KStoreGmem,
    KVar,
    KernelModule,
    LaunchMeta,
    Param,
)
from bean_lower import lower_typed_program
from bean_mega_footprint import (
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
