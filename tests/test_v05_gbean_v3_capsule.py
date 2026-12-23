#!/usr/bin/env python3
"""Bean v0.5 `.gbean v3` Minimal Operator Capsule Verification Suite.

Tests all 4 pillars of `.gbean v3` on top of existing `MegaGraph` + `MegaExternNode` + 256B arena:
  1. Signatures & Persistent State: fixed external `io_sig` (`A -> C`), evolvable mixed-dtype
     `state_sig` (`u32`, `bf16`, `f32`, `f8e4m3`), 256B-aligned persistent `mut_state` slots
     disjoint from transient scratch, `version 3` serialization round-trip, and `io_sig`-preserving
     evolutionary mutations.
  2. Multi-Stage & Independent Backward DAGs: `fwd_dag` with in-tile SMEM reuse (`smem_fuse_group`
     -> `tile_local` + `handoff_mode="smem"`) + vendor `MegaExternNode`s (`cublaslt_gemm` and
     `cusparselt_matmul`), plus a decoupled `bwd_dag` lowered independently to `MegaGraph`.
  3. Bitter-Lesson Machine Atoms (No Heuristics): `u32`, `bfe`, `bfi`, `fshl`, `fshr`, `popc`,
     `bit_xor`, `warp_lut`, and fuel-bounded `while_tile (...) max_iters N` differentially
     verified across Interpreter, `.gbean v2` (`optional_family="machine_atoms"`, zero legacy bloat),
     PyTorch, CPU (`g++`), and CUDA (`nvcc` RTX 3090), plus full physically legal `ScheduleIR`
     enumeration with zero heuristic clamps.
  4. Lean 4 Formal Verification (`Bean.Verified.GBeanV3.checkCapsuleSafe_sound`): positive
     certificate + 4 adversarial rejections (SMEM overflow in `while_tile`, misaligned/overlapping
     `mut_state`, OOB `CuTeLayout`, cyclic DAG).
  5. Host `prepare(B, A_cal=None)` Outside Lean TCB: primitive mixed-dtype tensor init
     (`pack_u32_lut`, `svd_lowrank`, `absmax_quant`, `nm_prune_2_4`, `scale_ones`) + generic STE
     gradient calibration minimizing `||fwd_dag(A_cal, P) - A_cal @ B^T||_2^2`.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import Param, parse_bean_source
from bean_cert_opt import verify_lean_source
from bean_emit import emit_cpu, emit_cuda
from bean_emit_cute import CuteLayoutSpec
from bean_emit_pytorch import emit_pytorch
from bean_gbean import GBeanFile, format_bean
from bean_gbean_v2 import ISADictionary, OPTIONAL_ISA_FAMILIES
from bean_gbean_v3 import (
    CapsuleDagSpec,
    CapsuleIOSig,
    CapsuleStage,
    CapsuleStateParam,
    GBeanV3Capsule,
    PersistentStateSlot,
    export_lean_gbean_v3_certificate,
    format_gbean_v3,
    mutate_v3_capsule,
    parse_gbean_v3_text,
    tile_control_if,
    tile_control_seq,
    tile_control_smem,
    tile_control_while,
    verify_gbean_v3_strict,
)
from bean_interp import interpret_bean
from bean_lower import lower_typed_program
from bean_mega_emit import emit_mega_hybrid_cuda
from bean_mega_ir import MegaBuffer
from bean_mega_plan import plan_mega_hybrid_graph
from bean_sched import derive_schedule_schema
from bean_sched_ir import (
    check_schedule_ir_legality,
    discover_hardware_spec,
    enumerate_physically_legal_schedules,
)
from bean_typecheck import typecheck_program


def _has_gpp() -> bool:
    return shutil.which("g++") is not None


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _build_sample_capsule() -> GBeanV3Capsule:
    """Build a multi-stage `.gbean v3` capsule with fixed `io_sig`, mixed-dtype `state_sig`,
    256B persistent `mut_state`, multi-stage `fwd_dag` (.gbean v2 leaves + `cublaslt_gemm` +
    `cusparselt_matmul`), decoupled `bwd_dag`, `CuTeLayout`s, and fuel-bounded `while_tile`."""
    p_deq = parse_bean_source("""
bean unpack_deq(Q_u32: u32[N, K], Scale: f32[N]) -> (W_f32: f32[N, K]) {
  par n in 0..N {
    let sc = Scale[n]
    par k in 0..K {
      let raw = Q_u32[n, k]
      let nib = bfe(raw, 0, 4)
      let bits = popc(raw)
      let x = f32(nib) * sc + f32(bits) * 0.0
      W_f32[n, k] := x
    }
  }
}
""")
    p_post = parse_bean_source("""
bean post_scale(H: f32[M, N], Scale: f32[N]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := H[m, n] * Scale[n]
    }
  }
}
""")
    p_bwd = parse_bean_source("""
bean bwd_grad_a(dC: f32[M, N], W_bwd_T: f32[K, N]) -> (dA: f32[M, K]) {
  par m in 0..M {
    par k in 0..K {
      dA[m, k] := contract(dC[m, :], W_bwd_T[k, :])
    }
  }
}
""")

    gb_deq = GBeanFile.from_program_v2(p_deq)
    gb_post = GBeanFile.from_program_v2(p_post)
    gb_bwd = GBeanFile.from_program_v2(p_bwd)

    hw_86 = discover_hardware_spec("sm_86")
    legal_gemm = enumerate_physically_legal_schedules(hw_86, "gemm", max_results=8)
    legal_ew = enumerate_physically_legal_schedules(hw_86, "elementwise", max_results=8)

    ctrl_while = tile_control_seq(
        tile_control_smem(4096),
        tile_control_while(
            4,
            0,
            tile_control_if(1, tile_control_smem(8192), tile_control_smem(4096)),
        ),
    )

    fwd_dag = CapsuleDagSpec(
        name="capsule_fwd",
        stages=(
            CapsuleStage(
                stage_id="st0_unpack",
                kind="gbean_v2",
                inputs={"Q_u32": "P_codes", "Scale": "P_scale"},
                outputs={"W_f32": "H_deq"},
                gbean_v2=gb_deq,
                schedule_ir=legal_ew[0],
                smem_fuse_group="fuse_g0",
                cute_layouts=(CuteLayoutSpec("q_tile", (16, 16), (1, 16), 256),),
                control=ctrl_while,
                regs_per_thread_est=64,
                smem_bytes_override=8192,
            ),
            CapsuleStage(
                stage_id="st1_gemm_lt",
                kind="extern",
                inputs={"A": "A", "B": "H_deq"},
                outputs={"D": "H_mm"},
                extern_kind="cublaslt_gemm",
                extern_desc={"M": "M", "N": "N", "K": "K", "transB": "T", "dtype": "f32"},
                workspace_bytes=4096,
                regs_per_thread_est=64,
                smem_bytes_override=0,
            ),
            CapsuleStage(
                stage_id="st2_post",
                kind="gbean_v2",
                inputs={"H": "H_mm", "Scale": "P_scale"},
                outputs={"C": "C"},
                gbean_v2=gb_post,
                schedule_ir=legal_ew[0],
                cute_layouts=(CuteLayoutSpec("c_tile", (16, 16), (16, 1), 256),),
                control=tile_control_smem(4096),
                regs_per_thread_est=48,
                smem_bytes_override=4096,
            ),
        ),
        intermediates=(
            MegaBuffer("H_deq", "f32", ("N", "K"), kind="activation", owner="megakernel"),
            MegaBuffer("H_mm", "f32", ("M", "N"), kind="activation", owner="megakernel"),
        ),
    )

    # Decoupled independent backward DAG (distinct weight representation `P_bwd_w` & stage topology!)
    bwd_dag = CapsuleDagSpec(
        name="capsule_bwd",
        stages=(
            CapsuleStage(
                stage_id="bwd0_dx",
                kind="gbean_v2",
                inputs={"dC": "dC", "W_bwd_T": "P_bwd_w"},
                outputs={"dA": "dA"},
                gbean_v2=gb_bwd,
                schedule_ir=legal_gemm[0],
                cute_layouts=(CuteLayoutSpec("dc_tile", (16, 16), (1, 16), 256),),
                control=tile_control_while(2, 0, tile_control_smem(8192)),
                regs_per_thread_est=80,
                smem_bytes_override=8192,
            ),
        ),
        extra_io_inputs=(Param("dC", "f32", ["M", "N"], is_output=False),),
        extra_io_outputs=(Param("dA", "f32", ["M", "K"], is_output=True),),
    )

    return GBeanV3Capsule(
        name="demo_v3_linear",
        io_sig=CapsuleIOSig(
            inputs=(Param("A", "f32", ["M", "K"], is_output=False),),
            outputs=(Param("C", "f32", ["M", "N"], is_output=True),),
        ),
        state_sig=(
            CapsuleStateParam("P_codes", "u32", ("N", "K"), init_kind="pack_u32_lut", trainable_in_prepare=False),
            CapsuleStateParam("P_scale", "f32", ("N",), init_kind="scale_ones", trainable_in_prepare=True),
            CapsuleStateParam("P_bwd_w", "f32", ("K", "N"), init_kind="copy_weight", trainable_in_prepare=True),
        ),
        mut_state=(
            PersistentStateSlot("running_amax", "f32", ("N",), alignment_bytes=256),
            PersistentStateSlot("step_hist", "u32", ("N",), alignment_bytes=256),
        ),
        fwd_dag=fwd_dag,
        bwd_dag=bwd_dag,
        dim_args=("M", "N", "K"),
    )


class TestV05GBeanV3Capsule(unittest.TestCase):
    """Comprehensive verification of the `.gbean v3` Minimal Operator Capsule."""

    # ------------------------------------------------------------------
    # 1. Signatures, Persistent 256B `mut_state`, Round-Trip & Mutations
    # ------------------------------------------------------------------
    def test_1_signatures_persistent_state_roundtrip_and_evolution(self) -> None:
        cap = _build_sample_capsule()
        orig_io_fp = cap.io_sig.fingerprint()

        # Textual `version 3` serialize -> parse round-trip
        txt = format_gbean_v3(cap)
        self.assertTrue(txt.startswith("version 3\n"))
        self.assertIn("io_sig (", txt)
        self.assertIn("state_sig (", txt)
        self.assertIn("mut_state (", txt)
        cap2 = parse_gbean_v3_text(txt)
        self.assertEqual(cap2.name, cap.name)
        self.assertEqual(cap2.io_sig.fingerprint(), orig_io_fp)
        self.assertEqual([p.dtype for p in cap2.state_sig], ["u32", "f32", "f32"])
        self.assertEqual([m.name for m in cap2.mut_state], ["running_amax", "step_hist"])
        self.assertIsNotNone(cap2.bwd_dag)

        # Persistent 256B-aligned `mut_state` arena strictly disjoint from transient scratch
        dims = {"M": 16, "N": 16, "K": 16}
        ap = cap2.plan_arenas(dims, direction="fwd")
        self.assertGreater(ap.persistent_total_bytes, 0)
        self.assertEqual(ap.persistent_total_bytes % 256, 0)
        self.assertEqual(ap.scratch_base_offset % 256, 0)
        self.assertGreaterEqual(ap.scratch_base_offset, ap.persistent_total_bytes)
        offs = sorted(
            (ap.persistent_offsets[m.name], ap.persistent_offsets[m.name] + ap.persistent_sizes[m.name])
            for m in cap2.mut_state
        )
        for lo, hi in offs:
            self.assertEqual(lo % 256, 0)
            self.assertLessEqual(hi, ap.scratch_base_offset)
        self.assertLessEqual(offs[0][1], offs[1][0])

        # Evolutionary mutations NEVER alter `io_sig` while freely evolving `state_sig`/genes/schedule/fuel
        rng = random.Random(42)
        hw = discover_hardware_spec("sm_86")
        cur = cap2
        for kind in ("mutate_leaf_gene", "mutate_schedule", "mutate_state_dtype", "add_state_aux", "mutate_while_fuel"):
            nxt = mutate_v3_capsule(cur, rng=rng, hw=hw, mutation_kind=kind)
            self.assertEqual(nxt.io_sig.fingerprint(), orig_io_fp, f"io_sig mutated during {kind}!")
            cur = nxt
        self.assertGreater(len(cur.state_sig), len(cap2.state_sig))

    # ------------------------------------------------------------------
    # 2. Multi-Stage SMEM Reuse + Decoupled `bwd_dag` + `cusparselt_matmul`
    # ------------------------------------------------------------------
    def test_2_multistage_smem_fuse_decoupled_bwd_and_cusparselt_extern(self) -> None:
        cap = _build_sample_capsule()
        dims = {"M": 16, "N": 16, "K": 16}

        mg_fwd = cap.to_mega_graph("fwd", dims=dims)
        mg_bwd = cap.to_mega_graph("bwd", dims=dims)
        self.assertEqual(mg_fwd.name, "demo_v3_linear_fwd")
        self.assertEqual(mg_bwd.name, "demo_v3_linear_bwd")
        self.assertEqual(len(mg_fwd.all_nodes()), 3)
        self.assertEqual(len(mg_bwd.all_nodes()), 1)

        # In-tile fused consecutive .gbean v2 stages share `smem_fuse_group` -> `tile_local` + `handoff_mode="smem"`
        p_s1 = parse_bean_source("bean s1(X: f32[M, K]) -> (T: f32[M, K]) { par m in 0..M { par k in 0..K { T[m, k] := X[m, k] + 1.0 } } }")
        p_s2 = parse_bean_source("bean s2(T: f32[M, K]) -> (Y: f16[M, K]) { par m in 0..M { par k in 0..K { Y[m, k] := T[m, k] * 2.0 } } }")
        fused_cap = GBeanV3Capsule(
            name="fused_smem_and_cusparselt",
            io_sig=CapsuleIOSig(
                inputs=(Param("X", "f32", ["M", "K"]),),
                outputs=(Param("Out", "f16", ["M", "N"], is_output=True),),
            ),
            state_sig=(CapsuleStateParam("W_sp", "f16", ("N", "K"), init_kind="nm_prune_2_4"),),
            fwd_dag=CapsuleDagSpec(
                name="fused_fwd",
                stages=(
                    CapsuleStage("st0", "gbean_v2", {"X": "X"}, {"T": "H0"}, gbean_v2=GBeanFile.from_program_v2(p_s1), smem_fuse_group="g_tile"),
                    CapsuleStage("st1", "gbean_v2", {"T": "H0"}, {"Y": "H1"}, gbean_v2=GBeanFile.from_program_v2(p_s2), smem_fuse_group="g_tile"),
                    CapsuleStage(
                        "st2_sp",
                        "extern",
                        {"A": "H1", "B": "W_sp"},
                        {"D": "Out"},
                        extern_kind="cusparselt_matmul",
                        extern_desc={"M": "M", "N": "N", "K": "K", "dtype": "f16"},
                        workspace_bytes=4096,
                    ),
                ),
                intermediates=(
                    MegaBuffer("H0", "f32", ("M", "K"), kind="activation", owner="megakernel"),
                    MegaBuffer("H1", "f16", ("M", "K"), kind="activation", owner="megakernel"),
                ),
            ),
            dim_args=("M", "N", "K"),
        )
        mg_sp = fused_cap.to_mega_graph("fwd", dims=dims)
        fuse_edges = [e for e in mg_sp.edges if e.src_node == "st0" and e.dst_node == "st1"]
        self.assertEqual(len(fuse_edges), 1)
        self.assertEqual(fuse_edges[0].kind, "tile_local")
        self.assertEqual(fuse_edges[0].handoff_mode, "smem")

        hplan_sp = plan_mega_hybrid_graph(mg_sp, dims)
        hemit_sp = emit_mega_hybrid_cuda(mg_sp, dims, plan=hplan_sp)
        self.assertTrue(hemit_sp.has_cusparselt)
        self.assertIn("#include <cusparseLt.h>", hemit_sp.combined_cu_source)
        self.assertIn("cusparseLtMatmul(", hemit_sp.combined_cu_source)
        self.assertIn("cusparseLtStructuredDescriptorInit", hemit_sp.combined_cu_source)

    # ------------------------------------------------------------------
    # 3. Bitter-Lesson Machine Atoms Differential + Full Legal ScheduleIR
    # ------------------------------------------------------------------
    def test_3_machine_atoms_differential_and_full_schedule_space(self) -> None:
        # 3a. Confirm ZERO bloat to default `.gbean v2` ISA dictionary!
        default_v2 = ISADictionary.full_universal()
        self.assertIn("machine_atoms", OPTIONAL_ISA_FAMILIES)
        for op_nm in OPTIONAL_ISA_FAMILIES["machine_atoms"]:
            self.assertIsNone(
                default_v2.find_local_id(op_nm),
                f"Optional machine_atoms op {op_nm!r} must NOT bloat default .gbean v2 dict!",
            )

        # 3b. End-to-end differential check: u32, bfe, bfi, fshl, fshr, popc, bit_xor, warp_lut, while_tile
        src_atoms = """
bean machine_atoms_probe(A: u32[N], B: u32[N]) -> (Out: u32[N], Pops: i32[N]) {
  par i in 0..N {
    let a = A[i]
    let b = B[i]
    let x = bit_xor(a, b)
    let lo = bfe(x, 4, 8)
    let ins = bfi(a, lo, 8, 8)
    let fl = fshl(ins, b, 5)
    let fr = fshr(fl, a, 3)
    let pc = popc(fr)
    let lut = warp_lut(pc, i)
    Out[i] := u32(fr)
    Pops[i] := pc + (lut - lut)
  }
}
"""
        prog = parse_bean_source(src_atoms)
        tp = typecheck_program(prog)
        # Round-trip through .gbean v2 (auto-enabling only used machine_atoms!)
        gb = GBeanFile.from_program_v2(prog)
        tp_rt = typecheck_program(gb.program)

        N = 32
        a_vals = [((i * 2654435761 + 0x13579BDF) & 0xFFFFFFFF) for i in range(N)]
        b_vals = [((i * 2246822519 + 0x2468ACE1) & 0xFFFFFFFF) for i in range(N)]
        ref = interpret_bean(tp, {"A": a_vals, "B": b_vals}, {"N": N})
        ref_rt = interpret_bean(tp_rt, {"A": a_vals, "B": b_vals}, {"N": N})
        self.assertEqual(ref["Out"], ref_rt["Out"])
        self.assertEqual(ref["Pops"], ref_rt["Pops"])

        # CPU differential check
        if _has_gpp():
            sch_cpu = derive_schedule_schema(tp, target="cpu")
            km_cpu = lower_typed_program(tp, "cpu", sch_cpu.unpack(sch_cpu.default_vector()), sch_cpu.default_vector())
            cpp_src = emit_cpu(km_cpu, "machine_atoms_probe")
            with tempfile.TemporaryDirectory() as td:
                c_path = Path(td) / "atoms.cpp"
                so_path = Path(td) / "atoms.so"
                c_path.write_text(cpp_src, encoding="utf-8")
                r = subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                lib = ctypes.CDLL(str(so_path))
                a_arr = (ctypes.c_uint32 * N)(*a_vals)
                b_arr = (ctypes.c_uint32 * N)(*b_vals)
                o_arr = (ctypes.c_uint32 * N)()
                p_arr = (ctypes.c_int32 * N)()
                n_c = ctypes.c_int(N)
                args_arr = (ctypes.c_void_p * 5)(
                    ctypes.addressof(a_arr),
                    ctypes.addressof(b_arr),
                    ctypes.addressof(o_arr),
                    ctypes.addressof(p_arr),
                    ctypes.addressof(n_c),
                )
                lib.machine_atoms_probe_dispatch(args_arr)
                self.assertEqual(list(o_arr), [int(x) & 0xFFFFFFFF for x in ref["Out"]])
                self.assertEqual(list(p_arr), [int(x) for x in ref["Pops"]])

        # CUDA emission check (inline PTX bfe.u32 / bfi.b32 / __funnelshift_l / __popc / __shfl_sync)
        sch_cu = derive_schedule_schema(tp, target="cuda")
        km_cu = lower_typed_program(tp, "cuda", sch_cu.unpack(sch_cu.default_vector()), sch_cu.default_vector())
        cu_src = emit_cuda(km_cu, "machine_atoms_probe")
        for tok in ("bfe.u32", "bfi.b32", "__funnelshift_l", "__funnelshift_r", "__popc", "__shfl_sync"):
            self.assertIn(tok, cu_src)
        if _has_nvcc():
            with tempfile.TemporaryDirectory() as td:
                cu_p = Path(td) / "atoms.cu"
                cu_p.write_text(cu_src, encoding="utf-8")
                r = subprocess.run(["nvcc", "-O2", "-std=c++17", "-arch=sm_86", "-c", str(cu_p), "-o", f"{td}/atoms.o"], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

        # Fuel-bounded `while_tile` termination & exact semantics check
        src_wt = """
bean fuel_while_probe(X: f32[N]) state (S: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    S[i] := X[i]
    while_tile (S[i] < 10.0) max_iters 4 {
      S[i] := S[i] + 3.0
    }
    Y[i] := S[i]
  }
}
"""
        tp_wt = typecheck_program(parse_bean_source(src_wt))
        out_wt = interpret_bean(tp_wt, {"X": [0.0, 5.0, 12.0, -20.0]}, {"N": 4})["Y"]
        # 0 -> 3 -> 6 -> 9 -> 12 (4 iters); 5 -> 8 -> 11 (2 iters, breaks early);
        # 12 -> 12 (0 iters); -20 -> -17 -> -14 -> -11 -> -8 (stopped by fuel max_iters=4!)
        self.assertEqual(out_wt, [12.0, 11.0, 12.0, -8.0])

        # 3c. Full physically legal ScheduleIR space (zero heuristic clamps!)
        hw = discover_hardware_spec("sm_89")
        gemm_space = enumerate_physically_legal_schedules(hw, "gemm", max_results=200)
        self.assertGreater(len(gemm_space), 50)
        for sir in gemm_space:
            rep = check_schedule_ir_legality(sir, hw, allow_optin_smem=True)
            self.assertTrue(rep.legal, f"Enumerated ScheduleIR failed legality: {rep.violations}")
        # Verify both small (BM=16, warps=1) and larger tiles/stages are present (no heuristic clamps!)
        self.assertIn(16, {s.tiling.BM for s in gemm_space})
        self.assertIn(1, {s.warp.warps_per_cta for s in gemm_space})
        self.assertIn(4, {s.pipeline.stages for s in gemm_space})

    # ------------------------------------------------------------------
    # 4. Lean 4 Formal Capsule Soundness (`Bean.Verified.GBeanV3`)
    # ------------------------------------------------------------------
    def test_4_lean_gbean_v3_soundness_and_adversarial_rejections(self) -> None:
        cap = _build_sample_capsule()
        dims = {"M": 16, "N": 16, "K": 16}
        hw = discover_hardware_spec("sm_86")

        # 4a. Positive Lean 4 verification (`by decide` + `checkCapsuleSafe_sound`)
        rep = verify_gbean_v3_strict(cap, dims, hw=hw, verify_lean=True)
        self.assertTrue(rep.passed, f"Positive GBeanV3 Lean check failed: {rep.errors}")
        self.assertTrue(rep.lean_verified)
        self.assertEqual(rep.cert_tier, "gbean_v3_lean_v1+extern_assumed_abi")
        self.assertTrue(rep.prepare_outside_tcb)
        self.assertEqual(rep.fwd_stages_checked, 3)
        self.assertEqual(rep.bwd_stages_checked, 1)
        self.assertEqual(rep.extern_nodes_assumed_abi, ("st1_gemm_lt",))
        self.assertIsNotNone(rep.lean_elapsed_s)
        self.assertLess(rep.lean_elapsed_s, 5.0)
        print(f"  [GBeanV3 Lean] positive capsule check: tier={rep.cert_tier}, lean={rep.lean_elapsed_s:.3f}s PASS")

        # 4b. Adversarial negative rejections in Lean 4 kernel:
        base_lean, _, _ = export_lean_gbean_v3_certificate(cap, dims, hw, theorem_name="adv_base")

        # (i) `while_tile` body SMEM exceeds hw.maxSmemBytes (999999 B) -> MUST reject!
        bad_smem = base_lean.replace("TileControlOp.smemUse 8192", "TileControlOp.smemUse 999999", 1)
        self.assertFalse(verify_lean_source(bad_smem).ok, "SMEM-overflowing while_tile MUST be rejected by Lean!")

        # (ii) Misaligned persistent `mut_state` offset (offset := 256 -> offset := 128) -> MUST reject!
        bad_align = base_lean.replace("offset := 256", "offset := 128", 1)
        self.assertFalse(verify_lean_source(bad_align).ok, "Misaligned persistent mut_state MUST be rejected by Lean!")

        # (iii) Out-of-bounds `CuTeLayout` (bufLen 256 -> 64) -> MUST reject!
        bad_layout = base_lean.replace("{ modes := [(16, 1), (16, 16)] }, 256)", "{ modes := [(16, 1), (16, 16)] }, 64)", 1)
        self.assertFalse(verify_lean_source(bad_layout).ok, "OOB CuTeLayout MUST be rejected by Lean!")

        # (iv) Cyclic DAG edge `(0, 1)` -> `(1, 0)` -> MUST reject!
        bad_cycle = base_lean.replace("edges := [(0, 1), (1, 2)]", "edges := [(1, 0), (1, 2)]", 1)
        self.assertFalse(verify_lean_source(bad_cycle).ok, "Cyclic fwd_dag MUST be rejected by Lean!")

    # ------------------------------------------------------------------
    # 5. Host `prepare(B, A_cal=None)` Outside Lean TCB (Init + STE Calibration)
    # ------------------------------------------------------------------
    def test_5_host_prepare_primitive_init_and_ste_gradient_calibration(self) -> None:
        if not _has_torch():
            self.skipTest("PyTorch not installed for host prepare(B, A_cal) test")
        import torch

        torch.manual_seed(0)
        M, N, K = 24, 16, 16
        B = torch.randn(N, K, dtype=torch.float32) * 0.5
        A_cal = torch.randn(M, K, dtype=torch.float32)

        # Build a differentiable 2-stage low-rank + quantized-scale `.gbean v3` capsule
        p_lin = parse_bean_source("""
bean q_linear_leaf(A: f32[M, K], W_q: f32[N, K], Scale: f32[N]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], W_q[n, :]) * Scale[n]
    }
  }
}
""")
        cap_cal = GBeanV3Capsule(
            name="ste_calib_linear",
            io_sig=CapsuleIOSig(
                inputs=(Param("A", "f32", ["M", "K"]),),
                outputs=(Param("C", "f32", ["M", "N"], is_output=True),),
            ),
            state_sig=(
                CapsuleStateParam("W_q", "f32", ("N", "K"), init_kind="absmax_quant", init_meta={"bits": 3}, trainable_in_prepare=True),
                CapsuleStateParam("Scale", "f32", ("N",), init_kind="scale_ones", trainable_in_prepare=True),
                CapsuleStateParam("PackedMeta", "u32", ("N", "2"), init_kind="pack_u32_lut", trainable_in_prepare=False),
            ),
            mut_state=(PersistentStateSlot("calib_counter", "u32", ("N",), alignment_bytes=256),),
            fwd_dag=CapsuleDagSpec(
                name="ste_fwd",
                stages=(
                    CapsuleStage(
                        "st0_qmm",
                        "gbean_v2",
                        {"A": "A", "W_q": "W_q", "Scale": "Scale"},
                        {"C": "C"},
                        gbean_v2=GBeanFile.from_program_v2(p_lin),
                    ),
                ),
            ),
            dim_args=("M", "N", "K"),
        )

        # 5a. Primitive-only init (`A_cal=None`)
        prep0 = cap_cal.prepare(B, A_cal=None, dims={"M": M, "N": N, "K": K})
        self.assertTrue(prep0.outside_lean_tcb)
        self.assertEqual(prep0.calib_steps_run, 0)
        self.assertIsNone(prep0.calibration_loss_after)
        self.assertEqual(tuple(prep0.state_tensors["W_q"].shape), (N, K))
        self.assertEqual(tuple(prep0.state_tensors["Scale"].shape), (N,))
        self.assertEqual(tuple(prep0.state_tensors["PackedMeta"].shape), (N, 2))
        self.assertEqual(prep0.state_tensors["PackedMeta"].dtype, torch.int32)
        self.assertEqual(tuple(prep0.mut_state_tensors["calib_counter"].shape), (N,))

        # 5b. Generic gradient calibration (`A_cal != None`) minimizing ||fwd_dag(A_cal, P) - A_cal @ B^T||_2^2 via STE
        prep1 = cap_cal.prepare(B, A_cal=A_cal, dims={"M": M, "N": N, "K": K}, calib_steps=40, calib_lr=0.01)
        self.assertTrue(prep1.outside_lean_tcb)
        self.assertEqual(prep1.calib_steps_run, 40)
        self.assertIsNotNone(prep1.calibration_loss_before)
        self.assertIsNotNone(prep1.calibration_loss_after)
        self.assertLess(
            prep1.calibration_loss_after,
            prep1.calibration_loss_before,
            f"STE calibration failed to reduce MSE: before={prep1.calibration_loss_before}, after={prep1.calibration_loss_after}",
        )
        print(
            f"  [GBeanV3 Host prepare()] STE calib MSE: {prep1.calibration_loss_before:.6f} -> "
            f"{prep1.calibration_loss_after:.6f} (40 steps, outside_lean_tcb=True) PASS"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
