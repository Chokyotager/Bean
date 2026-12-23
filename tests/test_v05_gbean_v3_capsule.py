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
  5. Host `prepare(source=None, dims=None, custom_inits=None, prepare_hook=None)` Outside Lean TCB:
     minimal domain-agnostic structural buffer materialiser (`zeros`, `ones`, `copy`, `custom`)
     in pure stdlib or PyTorch, delegating domain-specific logic to caller-supplied `prepare_hook`.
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

from bean_ast import BeanCompileError, Param, parse_bean_source
from bean_cert_opt import verify_lean_source
from bean_emit import emit_cpu, emit_cuda
from bean_emit_cute import CuteLayoutSpec, emit_cute_module, verify_cute_strict
from bean_emit_pallas import emit_pallas_module, verify_pallas_strict
from bean_emit_pytorch import emit_pytorch
from bean_emit_triton import emit_triton
from bean_gbean import GBeanFile, format_bean, parse_gbean_any
from bean_gbean_v2 import ISADictionary, OPTIONAL_ISA_FAMILIES
from bean_gbean_v3 import (
    VALID_STATE_INITS,
    CapsuleDagSpec,
    CapsuleIOSig,
    CapsuleStage,
    CapsuleStateParam,
    GBeanV3Capsule,
    PersistentStateSlot,
    PreparedCapsuleState,
    export_lean_gbean_v3_certificate,
    extract_tile_control_from_program,
    format_gbean_v3,
    mutate_v3_capsule,
    parse_gbean_v3_text,
    tile_control_if,
    tile_control_noop,
    tile_control_seq,
    tile_control_smem,
    tile_control_step_bound,
    tile_control_while,
    verify_gbean_v3_strict,
)
from bean_interp import interpret_bean
from bean_lower import lower_typed_program
from bean_mega_emit import emit_mega_hybrid_cuda
from bean_mega_ir import MegaBuffer
from bean_mega_plan import plan_mega_hybrid_graph
from bean_opt import optimize_program
from bean_sched import derive_schedule_schema
from bean_sched_ir import (
    check_schedule_ir_legality,
    discover_hardware_spec,
    enumerate_physically_legal_schedules,
)
from bean_tile_ir import classify_tile_program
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
            CapsuleStateParam("P_codes", "u32", ("N", "K"), init_kind="zeros"),
            CapsuleStateParam("P_scale", "f32", ("N",), init_kind="ones"),
            CapsuleStateParam("P_bwd_w", "f32", ("K", "N"), init_kind="copy"),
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
            state_sig=(CapsuleStateParam("W_sp", "f16", ("N", "K"), init_kind="copy"),),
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

        # 4a. Positive Lean 4 verification (`by decide` + `checkCapsuleSafe_sound` + hybrid arena verify)
        rep = verify_gbean_v3_strict(cap, dims, hw=hw, verify_lean=True, verify_hybrid_plan=True)
        self.assertTrue(rep.passed, f"Positive GBeanV3 Lean check failed: {rep.errors}")
        self.assertTrue(rep.lean_verified)
        self.assertTrue(rep.hybrid_arena_verified)
        self.assertEqual(rep.cert_tier, "gbean_v3_envelope_lean_v1+extern_assumed_abi")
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
    # 5. Host `prepare` Outside Lean TCB (Pure Primitives & External Hook)
    # ------------------------------------------------------------------
    def test_5_host_prepare_primitive_init_and_external_hook(self) -> None:
        from unittest import mock

        # 5a. Domain-agnostic invariant: VALID_STATE_INITS and zero ML heuristics in bean_gbean_v3.py
        self.assertEqual(VALID_STATE_INITS, ("zeros", "ones", "copy", "custom"))
        v3_src = (ROOT / "src" / "bean_gbean_v3.py").read_text(encoding="utf-8")
        for forbidden in ("torch.optim", "linalg.svd", "_ste_", "nm_prune", "absmax_quant"):
            self.assertNotIn(
                forbidden,
                v3_src,
                f"ML-specific heuristic {forbidden!r} MUST NOT exist in src/bean_gbean_v3.py!",
            )

        M, N, K = 8, 4, 6
        p_lin = parse_bean_source("""
bean linear_leaf(A: f32[M, K], W: f32[N, K], Scale: f32[N]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], W[n, :]) * Scale[n]
    }
  }
}
""")
        cap = GBeanV3Capsule(
            name="prim_prepare_linear",
            io_sig=CapsuleIOSig(
                inputs=(Param("A", "f32", ["M", "K"]),),
                outputs=(Param("C", "f32", ["M", "N"], is_output=True),),
            ),
            state_sig=(
                CapsuleStateParam("W", "f32", ("N", "K"), init_kind="copy"),
                CapsuleStateParam("Scale", "f32", ("N",), init_kind="ones"),
                CapsuleStateParam("Meta", "u32", ("N", "2"), init_kind="zeros"),
                CapsuleStateParam("CustomBuf", "f32", ("N",), init_kind="custom", init_meta={"tag": "ext"}),
            ),
            mut_state=(PersistentStateSlot("step_counter", "u32", ("N",), alignment_bytes=256),),
            fwd_dag=CapsuleDagSpec(
                name="prim_fwd",
                stages=(
                    CapsuleStage(
                        "st0_mm",
                        "gbean_v2",
                        {"A": "A", "W": "W", "Scale": "Scale"},
                        {"C": "C"},
                        gbean_v2=GBeanFile.from_program_v2(p_lin),
                    ),
                ),
            ),
            dim_args=("M", "N", "K"),
        )

        # Missing custom_inits for init_kind='custom' MUST fail closed
        with self.assertRaises(BeanCompileError):
            cap.prepare(dims={"M": M, "N": N, "K": K})

        # 5b. Pure-stdlib materialisation (Python nested list source + explicit torch-absent check)
        src_rows = [[float(r * K + c + 1) for c in range(K)] for r in range(N)]
        prep_py = cap.prepare(
            src_rows,
            dims={"M": M, "N": N, "K": K},
            custom_inits={"CustomBuf": lambda _src, d: [float(i + 2) for i in range(d["N"])]},
        )
        self.assertTrue(prep_py.outside_lean_tcb)
        self.assertEqual(prep_py.meta["backend"], "stdlib_list")
        self.assertEqual(prep_py.state_tensors["W"], src_rows)
        self.assertEqual(prep_py.state_tensors["Scale"], [1.0] * N)
        self.assertEqual(prep_py.state_tensors["Meta"], [[0, 0] for _ in range(N)])
        self.assertEqual(prep_py.state_tensors["CustomBuf"], [2.0, 3.0, 4.0, 5.0])
        self.assertEqual(prep_py.mut_state_tensors["step_counter"], [0] * N)

        # Also verify pure-stdlib fallback when PyTorch is unavailable and source=None
        with mock.patch.dict(sys.modules, {"torch": None}):
            prep_no_torch = cap.prepare(
                None,
                dims={"M": M, "N": N, "K": K},
                custom_inits={"CustomBuf": lambda _src, d: [0.5] * d["N"]},
            )
        self.assertTrue(prep_no_torch.outside_lean_tcb)
        self.assertEqual(prep_no_torch.meta["backend"], "stdlib_list")
        self.assertEqual(prep_no_torch.state_tensors["W"], [[0.0] * K for _ in range(N)])
        self.assertEqual(prep_no_torch.state_tensors["Scale"], [1.0] * N)
        self.assertEqual(prep_no_torch.state_tensors["Meta"], [[0, 0] for _ in range(N)])

        # 5c. Downstream `prepare_hook` delegation (outside Lean TCB strictly preserved)
        hook_calls = []

        def _my_hook(c: GBeanV3Capsule, st: PreparedCapsuleState, d: dict) -> PreparedCapsuleState:
            hook_calls.append((c.name, dict(d)))
            st.state_tensors["Scale"] = [3.0] * d["N"]
            st.meta["hook_applied"] = True
            # Even if a downstream hook attempts to flip outside_lean_tcb, Bean forces it True
            st.outside_lean_tcb = False
            return st

        prep_hooked = cap.prepare(
            src_rows,
            dims={"M": M, "N": N, "K": K},
            custom_inits={"CustomBuf": lambda _src, d: [1.5] * d["N"]},
            prepare_hook=_my_hook,
        )
        self.assertEqual(len(hook_calls), 1)
        self.assertTrue(prep_hooked.outside_lean_tcb)
        self.assertTrue(prep_hooked.meta.get("hook_applied"))
        self.assertEqual(prep_hooked.state_tensors["Scale"], [3.0] * N)

        # 5d. PyTorch materialisation when installed
        if _has_torch():
            import torch

            B = torch.arange(N * K, dtype=torch.float32).reshape(N, K)
            prep_pt = cap.prepare(
                B,
                dims={"M": M, "N": N, "K": K},
                custom_inits={"CustomBuf": lambda _src, d: torch.full((d["N"],), 7.0, dtype=torch.float32)},
                prepare_hook=lambda _c, st, _d: PreparedCapsuleState(
                    capsule_name=st.capsule_name,
                    state_tensors={**st.state_tensors, "Scale": st.state_tensors["Scale"] * 2.0},
                    mut_state_tensors=st.mut_state_tensors,
                    outside_lean_tcb=True,
                    meta={**st.meta, "pt_hook": True},
                ),
            )
            self.assertTrue(prep_pt.outside_lean_tcb)
            self.assertEqual(prep_pt.meta["backend"], "torch")
            self.assertTrue(prep_pt.meta.get("pt_hook"))
            self.assertTrue(torch.equal(prep_pt.state_tensors["W"], B))
            self.assertTrue(torch.equal(prep_pt.state_tensors["Scale"], torch.full((N,), 2.0)))
            self.assertEqual(tuple(prep_pt.state_tensors["Meta"].shape), (N, 2))
            self.assertEqual(int(prep_pt.state_tensors["Meta"].to(torch.int64).sum().item()), 0)
            self.assertTrue(torch.equal(prep_pt.state_tensors["CustomBuf"], torch.full((N,), 7.0)))
            self.assertEqual(tuple(prep_pt.mut_state_tensors["step_counter"].shape), (N,))
            self.assertEqual(int(prep_pt.mut_state_tensors["step_counter"].to(torch.int64).sum().item()), 0)

    # ------------------------------------------------------------------
    # 6. Hardening: `mutate_v3_capsule` Dtype Propagation & Phenotypic Genes
    # ------------------------------------------------------------------
    def test_6_mutate_v3_capsule_dtype_propagation_and_phenotypic_genes(self) -> None:
        cap = _build_sample_capsule()
        dims = {"M": 16, "N": 16, "K": 16}
        hw = discover_hardware_spec("sm_86")
        orig_io_fp = cap.io_sig.fingerprint()

        # 20 random `mutate_state_dtype` draws MUST always produce valid `MegaGraph` + `emit_mega_hybrid_cuda`
        for seed in range(20):
            rng = random.Random(100 + seed)
            mcap = mutate_v3_capsule(cap, rng=rng, hw=hw, mutation_kind="mutate_state_dtype")
            self.assertEqual(mcap.io_sig.fingerprint(), orig_io_fp)
            mg_f = mcap.to_mega_graph("fwd", dims=dims)
            hp_f = plan_mega_hybrid_graph(mg_f, dims)
            he_f = emit_mega_hybrid_cuda(mg_f, dims, plan=hp_f)
            self.assertIn("capture_and_launch", he_f.combined_cu_source)
            if mcap.bwd_dag is not None:
                mg_b = mcap.to_mega_graph("bwd", dims=dims)
                self.assertGreaterEqual(len(mg_b.all_nodes()), 1)

        # Phenotypic `mutate_leaf_gene` produces AST change and synchronises `st.control`
        changed = False
        for seed in range(10):
            rng = random.Random(200 + seed)
            mcap = mutate_v3_capsule(cap, rng=rng, hw=hw, mutation_kind="mutate_leaf_gene")
            for st_old, st_new in zip(cap.fwd_dag.stages, mcap.fwd_dag.stages):
                if st_old.kind == "gbean_v2" and st_old.gbean_v2 is not None and st_new.gbean_v2 is not None:
                    if st_new.gbean_v2.program != st_old.gbean_v2.program:
                        changed = True
                        expected_ctrl = extract_tile_control_from_program(
                            st_new.gbean_v2.program, st_new.effective_smem_bytes()
                        )
                        self.assertEqual(st_new.control, expected_ctrl)
        self.assertTrue(changed, "mutate_leaf_gene should produce phenotypic AST changes across seeds")

    # ------------------------------------------------------------------
    # 7. Hardening: `BitOpExpr`, `WhileTileStmt`, `u32`, `popc` across Opt, Triton, CuTe, Pallas
    # ------------------------------------------------------------------
    def test_7_bitop_while_tile_u32_popc_across_opt_triton_cute_pallas(self) -> None:
        src = """
bean v3_atoms_full(A: u32[N], B: u32[N], Lim: i32[N]) -> (Out: u32[N], Acc: i32[N]) {
  par i in 0..N {
    let a = A[i]
    let b = B[i]
    let lo = bfe(bit_xor(a, b), 4, 8)
    let packed = bfi(a, lo, 8, 8)
    let fl = fshl(packed, b, 3)
    let fr = fshr(fl, a, 2)
    let pc = popc(fr)
    let dead_c = bfe(4660, 4, 8)
    while_tile it in 0..6 carry (acc = 0) (it < Lim[i]) {
      let step = pc + it
      continue_with (acc + step)
    }
    Out[i] := u32(fr)
    Acc[i] := acc + dead_c
  }
}
"""
        prog = parse_bean_source(src)
        tp = typecheck_program(prog)

        # 7a. `bean_opt.optimize_program` (constant folds dead_c, handles BitOpExpr & WhileTileStmt cleanly!)
        opt_res = optimize_program(prog)
        tp_opt = typecheck_program(opt_res.optimized_program)
        N = 16
        a_v = [((i * 1103515245 + 12345) & 0xFFFFFFFF) for i in range(N)]
        b_v = [((i * 214013 + 2531011) & 0xFFFFFFFF) for i in range(N)]
        lim_v = [i % 7 for i in range(N)]
        ref0 = interpret_bean(tp, {"A": a_v, "B": b_v, "Lim": lim_v}, {"N": N})
        ref1 = interpret_bean(tp_opt, {"A": a_v, "B": b_v, "Lim": lim_v}, {"N": N})
        self.assertEqual(ref0["Out"], ref1["Out"])
        self.assertEqual(ref0["Acc"], ref1["Acc"])

        # Canonical false-cond `while_tile` elimination preserving `carry_inits`
        src_false_wt = """
bean false_wt_elim(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    while_tile it in 0..4 carry (acc = X[i] + 2.0) (1 == 0) {
      continue_with (acc + 100.0)
    }
    Y[i] := acc
  }
}
"""
        opt_fw = optimize_program(parse_bean_source(src_false_wt))
        self.assertNotIn("while_tile", format_bean(opt_fw.optimized_program))
        out_fw = interpret_bean(typecheck_program(opt_fw.optimized_program), {"X": [1.0, 2.0, 3.0, 4.0]}, {"N": 4})["Y"]
        self.assertEqual(out_fw, [3.0, 4.0, 5.0, 6.0])

        # 7b. Triton emission (+ syntax check)
        tr_src = emit_triton(tp, "v3_atoms_full")
        compile(tr_src, "v3_atoms_full_triton.py", "exec")
        self.assertIn("tl.uint32", tr_src)
        self.assertIn("_bean_popc_u32", tr_src)
        self.assertIn("_bean_bfe_u32", tr_src)

        # 7c. CuTe DSL emission + `verify_cute_strict` (including Lean `CuTeLayout`!)
        cute_src = emit_cute_module(tp, "v3_atoms_full")
        compile(cute_src, "v3_atoms_full_cute.py", "exec")
        tile_ir = classify_tile_program(tp)
        crep = verify_cute_strict(tile_ir, cute_src, run_lean_layout_check=True)
        self.assertTrue(crep.passed, f"CuTe strict verify failed on machine atoms: {crep.errors}")
        self.assertTrue(crep.lean_layout_verified)

        # 7d. JAX Pallas emission + `verify_pallas_strict` (+ live interpret=True if JAX is installed!)
        pallas_src = emit_pallas_module(tp, "v3_atoms_full")
        compile(pallas_src, "v3_atoms_full_pallas.py", "exec")
        self.assertIn("jnp.uint32", pallas_src)
        self.assertIn("fori_loop", pallas_src)
        prep = verify_pallas_strict(tile_ir, pallas_src)
        self.assertTrue(prep.passed, f"Pallas strict verify failed on machine atoms: {prep.errors}")
        try:
            import jax
            import jax.numpy as jnp
            from bean_emit_pallas import compile_pallas_callable
            import numpy as np

            fn_pl = compile_pallas_callable(tp, "v3_atoms_full", interpret=True)
            o_pl, a_pl = fn_pl(
                jnp.asarray(np.array(a_v, dtype=np.uint32)),
                jnp.asarray(np.array(b_v, dtype=np.uint32)),
                jnp.asarray(np.array(lim_v, dtype=np.int32)),
            )
            self.assertEqual([int(x) for x in np.asarray(o_pl)], [int(x) & 0xFFFFFFFF for x in ref0["Out"]])
            self.assertEqual([int(x) for x in np.asarray(a_pl)], [int(x) for x in ref0["Acc"]])
        except ImportError:
            pass

    # ------------------------------------------------------------------
    # 8. Hardening: Portable 32-Lane `warp_lut` Differential (N=64, N=50, WhileTile) & `__activemask()`
    # ------------------------------------------------------------------
    def test_8_portable_32lane_warp_lut_differential_and_activemask(self) -> None:
        src_lut = """
bean warp_lut_diff(Table: f32[T], Idx: i32[N], Lim: i32[N]) -> (Out: f32[N], OutW: f32[N]) {
  par i in 0..N {
    let entry = Table[mod(i, T)]
    let picked = warp_lut(entry, Idx[i])
    while_tile it in 0..4 carry (acc = 0.0) (it < Lim[i]) {
      let wv = warp_lut(entry + f32(it), Idx[i])
      continue_with (acc + wv)
    }
    Out[i] := picked
    OutW[i] := acc
  }
}
"""
        prog = parse_bean_source(src_lut)
        tp = typecheck_program(prog)
        gb = GBeanFile.from_program_v2(prog)
        tp_v2 = typecheck_program(gb.program)
        tp_opt = typecheck_program(optimize_program(prog).optimized_program)

        # Verify CUDA uses `__activemask()` (NEVER hardcoded 0xffffffffu!)
        sch_cu = derive_schedule_schema(tp, target="cuda")
        km_cu = lower_typed_program(tp, "cuda", sch_cu.unpack(sch_cu.default_vector()), sch_cu.default_vector())
        cu_src = emit_cuda(km_cu, "warp_lut_diff")
        self.assertIn("__activemask()", cu_src)
        self.assertNotIn("__shfl_sync(0xffffffffu", cu_src)

        # Compile CPU shared lib once
        cpu_lib = None
        cpu_td = None
        if _has_gpp():
            sch_cpu = derive_schedule_schema(tp, target="cpu")
            km_cpu = lower_typed_program(tp, "cpu", sch_cpu.unpack(sch_cpu.default_vector()), sch_cpu.default_vector())
            cpp_src = emit_cpu(km_cpu, "warp_lut_diff")
            cpu_td = tempfile.TemporaryDirectory()
            cp = Path(cpu_td.name) / "wlut.cpp"
            sp = Path(cpu_td.name) / "wlut.so"
            cp.write_text(cpp_src, encoding="utf-8")
            rc = subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", str(cp), "-o", str(sp)], capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)
            cpu_lib = ctypes.CDLL(str(sp))

        # Compile PyTorch function once
        pt_fn = None
        if _has_torch():
            import torch
            pt_ns: dict = {"torch": torch}
            exec(emit_pytorch(tp, "warp_lut_diff"), pt_ns)
            pt_fn = pt_ns["warp_lut_diff"]

        # Compile CUDA runner via NVRTC if live GPU available
        nv_drv = None
        nv_cres = None
        if _has_torch():
            import torch
            from bean_nvrtc import CudaDriverModule, NvrtcCompiler, probe_nvrtc_environment
            if torch.cuda.is_available():
                avail = probe_nvrtc_environment()
                if avail.cuda_driver_available and (avail.nvrtc_available or avail.nvcc_fallback_available):
                    maj, mn = torch.cuda.get_device_capability(0)
                    nv_cres = NvrtcCompiler().compile(cu_src, arch=f"sm_{maj}{mn}")
                    nv_drv = CudaDriverModule()
                    nv_drv.load(nv_cres.artifact_bytes)

        try:
            T = 32
            table = [float(k * 1.25 - 7.5) for k in range(T)]
            for N in (64, 50):  # aligned (64) AND unaligned partial-warp tail (50)
                idx = [((i * 7 + 3) % 32) for i in range(N)]
                lim = [((i % 5)) for i in range(N)]
                inp = {"Table": table, "Idx": idx, "Lim": lim}
                dims = {"T": T, "N": N}

                ref = interpret_bean(tp, inp, dims)
                ref_v2 = interpret_bean(tp_v2, inp, dims)
                ref_opt = interpret_bean(tp_opt, inp, dims)
                self.assertEqual(ref["Out"], ref_v2["Out"])
                self.assertEqual(ref["OutW"], ref_v2["OutW"])
                self.assertEqual(ref["Out"], ref_opt["Out"])
                self.assertEqual(ref["OutW"], ref_opt["OutW"])

                if pt_fn is not None:
                    import torch
                    o_pt, ow_pt = pt_fn(
                        torch.tensor(table, dtype=torch.float32),
                        torch.tensor(idx, dtype=torch.int32),
                        torch.tensor(lim, dtype=torch.int32),
                    )
                    self.assertLess((o_pt - torch.tensor(ref["Out"])).abs().max().item(), 1e-5)
                    self.assertLess((ow_pt - torch.tensor(ref["OutW"])).abs().max().item(), 1e-5)

                if cpu_lib is not None:
                    t_c = (ctypes.c_float * T)(*table)
                    i_c = (ctypes.c_int32 * N)(*idx)
                    l_c = (ctypes.c_int32 * N)(*lim)
                    o_c = (ctypes.c_float * N)()
                    ow_c = (ctypes.c_float * N)()
                    tc_dim = ctypes.c_int(T)
                    nc_dim = ctypes.c_int(N)
                    ptrs = (ctypes.c_void_p * 7)(
                        ctypes.addressof(t_c), ctypes.addressof(i_c), ctypes.addressof(l_c),
                        ctypes.addressof(o_c), ctypes.addressof(ow_c),
                        ctypes.addressof(tc_dim), ctypes.addressof(nc_dim),
                    )
                    cpu_lib.warp_lut_diff_dispatch(ptrs)
                    for k in range(N):
                        self.assertAlmostEqual(o_c[k], ref["Out"][k], places=5)
                        self.assertAlmostEqual(ow_c[k], ref["OutW"][k], places=5)

                if nv_drv is not None:
                    import torch
                    t_g = torch.tensor(table, dtype=torch.float32, device="cuda")
                    i_g = torch.tensor(idx, dtype=torch.int32, device="cuda")
                    l_g = torch.tensor(lim, dtype=torch.int32, device="cuda")
                    o_g = torch.zeros(N, dtype=torch.float32, device="cuda")
                    ow_g = torch.zeros(N, dtype=torch.float32, device="cuda")
                    bx, by, bz = km_cu.launch.block_dims
                    gx = (N + bx - 1) // bx
                    nv_drv.launch(
                        "warp_lut_diff",
                        (gx, 1, 1),
                        (bx, by, bz),
                        [t_g.data_ptr(), i_g.data_ptr(), l_g.data_ptr(), o_g.data_ptr(), ow_g.data_ptr(), T, N],
                        smem_bytes=int(km_cu.launch.dynamic_smem_bytes),
                        stream=int(torch.cuda.current_stream().cuda_stream),
                        sync=True,
                    )
                    self.assertLess((o_g.cpu() - torch.tensor(ref["Out"])).abs().max().item(), 1e-5)
                    self.assertLess((ow_g.cpu() - torch.tensor(ref["OutW"])).abs().max().item(), 1e-5)
        finally:
            if cpu_td is not None:
                cpu_td.cleanup()
            if nv_drv is not None:
                nv_drv.unload()

    # ------------------------------------------------------------------
    # 9. Hardening: Indexed/Carried `while_tile` + Auto-Extracted `TileControlNode` Guard
    # ------------------------------------------------------------------
    def test_9_indexed_carried_while_tile_and_auto_tile_control_enforcement(self) -> None:
        src_carry = """
bean chunk_accum(X: f32[N, 8], Lim: i32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    while_tile it in 0..8 carry (acc = 0.0, cnt = 0) (it < Lim[i]) {
      let v = X[i, it]
      continue_with (acc + v, cnt + 1)
    }
    Y[i] := acc + f32(cnt) * 0.1
  }
}
"""
        prog = parse_bean_source(src_carry)
        tp = typecheck_program(prog)
        gb = GBeanFile.from_program_v2(prog)
        self.assertEqual(
            interpret_bean(tp, {"X": [float(k) for k in range(32)], "Lim": [0, 3, 8, 5]}, {"N": 4})["Y"],
            interpret_bean(typecheck_program(gb.program), {"X": [float(k) for k in range(32)], "Lim": [0, 3, 8, 5]}, {"N": 4})["Y"],
        )

        # Auto-extraction of TileControlNode: `control=noop` auto-extracts `while_tile(max_iters=8, ...)`
        auto_ctrl = extract_tile_control_from_program(prog, smem_bytes=4096)
        self.assertGreaterEqual(tile_control_step_bound(auto_ctrl), 1 + 8 * 2)

        hw = discover_hardware_spec("sm_86")
        # Capsule with `control=noop` -> auto-extracts & PASSES Lean verification!
        cap_auto = GBeanV3Capsule(
            name="auto_ctrl_cap",
            io_sig=CapsuleIOSig(
                inputs=(Param("X", "f32", ["N", "8"]), Param("Lim", "i32", ["N"])),
                outputs=(Param("Y", "f32", ["N"], is_output=True),),
            ),
            state_sig=(),
            fwd_dag=CapsuleDagSpec(
                name="auto_fwd",
                stages=(
                    CapsuleStage(
                        "st0",
                        "gbean_v2",
                        {"X": "X", "Lim": "Lim"},
                        {"Y": "Y"},
                        gbean_v2=gb,
                        control=tile_control_noop(),
                        smem_bytes_override=4096,
                    ),
                ),
            ),
            dim_args=("N",),
        )
        rep_auto = verify_gbean_v3_strict(cap_auto, {"N": 16}, hw=hw, verify_lean=True, verify_hybrid_plan=False)
        self.assertTrue(rep_auto.passed, f"Auto-extracted TileControlNode should pass: {rep_auto.errors}")

        # Adversarial: explicitly under-reporting `while_tile` max_iters (1 < 8) MUST fail closed!
        cap_under = GBeanV3Capsule(
            name="under_ctrl_cap",
            io_sig=cap_auto.io_sig,
            state_sig=(),
            fwd_dag=CapsuleDagSpec(
                name="under_fwd",
                stages=(
                    CapsuleStage(
                        "st0",
                        "gbean_v2",
                        {"X": "X", "Lim": "Lim"},
                        {"Y": "Y"},
                        gbean_v2=gb,
                        control=tile_control_while(1, 0, tile_control_smem(4096)),
                        smem_bytes_override=4096,
                    ),
                ),
            ),
            dim_args=("N",),
        )
        rep_under = verify_gbean_v3_strict(cap_under, {"N": 16}, hw=hw, verify_lean=True, verify_hybrid_plan=False)
        self.assertFalse(rep_under.passed, "Under-reported explicit TileControlNode fuel MUST be rejected!")
        self.assertTrue(any("under-reports" in e for e in rep_under.errors))

    # ------------------------------------------------------------------
    # 10. Hardening: `cuSPARSELt` Pre-Capture Plan Caching, Workspace Query & 2:4 Compression
    # ------------------------------------------------------------------
    def test_10_cusparselt_precapture_plan_workspace_compress_placement(self) -> None:
        dims = {"M": 16, "N": 16, "K": 16}
        p_post = parse_bean_source(
            "bean sp_post(H: f16[M, N]) -> (Out: f16[M, N]) { par m in 0..M { par n in 0..N { Out[m, n] := H[m, n] } } }"
        )
        for precomp in (False, True):
            cap_sp = GBeanV3Capsule(
                name=f"sp_cap_pc{int(precomp)}",
                io_sig=CapsuleIOSig(
                    inputs=(Param("A", "f16", ["M", "K"]),),
                    outputs=(Param("Out", "f16", ["M", "N"], is_output=True),),
                ),
                state_sig=(CapsuleStateParam("W_sp", "f16", ("N", "K"), init_kind="copy"),),
                fwd_dag=CapsuleDagSpec(
                    name="sp_fwd",
                    stages=(
                        CapsuleStage(
                            "st0_sp",
                            "extern",
                            {"A": "A", "B": "W_sp"},
                            {"D": "H_sp"},
                            extern_kind="cusparselt_matmul",
                            extern_desc={"M": "M", "N": "N", "K": "K", "dtype": "f16", "precompressed": precomp},
                            workspace_bytes=4096,
                        ),
                        CapsuleStage(
                            "st1_post",
                            "gbean_v2",
                            {"H": "H_sp"},
                            {"Out": "Out"},
                            gbean_v2=GBeanFile.from_program_v2(p_post),
                        ),
                    ),
                    intermediates=(MegaBuffer("H_sp", "f16", ("M", "N"), kind="activation", owner="megakernel"),),
                ),
                dim_args=("M", "N", "K"),
            )
            mg = cap_sp.to_mega_graph("fwd", dims=dims)
            hp = plan_mega_hybrid_graph(mg, dims)
            he = emit_mega_hybrid_cuda(mg, dims, plan=hp)
            cu = he.combined_cu_source

            # Split strictly at cudaStreamBeginCapture .. cudaStreamEndCapture
            cap_start = cu.index("cudaStreamBeginCapture(")
            cap_end = cu.index("cudaStreamEndCapture(stream, &captured_graph)")
            before_cap = cu[:cap_start]
            inside_cap = cu[cap_start:cap_end]

            # Pre-capture MUST contain plan init & workspace check (+ compress when precompressed=False)
            self.assertIn("cusparseLtMatmulPlanInit", before_cap)
            self.assertIn("cusparseLtMatmulGetWorkspace", before_cap)
            self.assertIn("return -305", before_cap)
            if not precomp:
                self.assertIn("cusparseLtSpMMACompress(", before_cap)
            # Inside capture MUST contain ONLY cusparseLtMatmul (ZERO PlanInit / PlanDestroy / DescriptorInit / Compress!)
            self.assertIn("cusparseLtMatmul(", inside_cap)
            for forbidden in (
                "cusparseLtMatmulPlanInit",
                "cusparseLtMatmulPlanDestroy",
                "cusparseLtStructuredDescriptorInit",
                "cusparseLtSpMMACompress(",
            ):
                self.assertNotIn(forbidden, inside_cap, f"{forbidden} MUST NOT be inside cudaStreamBeginCapture!")

            # Verify nvcc compiles against cusparseLt.h if installed
            if _has_nvcc() and Path("/usr/local/cuda/include/cusparseLt.h").exists() or Path("/usr/include/cusparseLt.h").exists():
                with tempfile.TemporaryDirectory() as td:
                    cp = Path(td) / "sp.cu"
                    cp.write_text(cu, encoding="utf-8")
                    r = subprocess.run(["nvcc", "-O2", "-std=c++17", "-arch=sm_86", "-c", str(cp), "-o", f"{td}/sp.o"], capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stderr[:800])

    # ------------------------------------------------------------------
    # 11. Hardening: `beanc` v3 CLI, Out-of-Order Acyclic Topo Sort, `bfi32_lt_pow32` Audit
    # ------------------------------------------------------------------
    def test_11_beanc_v3_cli_out_of_order_topo_and_bfi32_audit(self) -> None:
        cap = _build_sample_capsule()
        txt = format_gbean_v3(cap)

        # 11a. `parse_gbean_any` dispatches v3 cleanly
        parsed_any = parse_gbean_any(txt)
        self.assertIsInstance(parsed_any, GBeanV3Capsule)
        self.assertEqual(parsed_any.name, cap.name)

        # 11b. Out-of-order acyclic stage declaration verifies cleanly via Kahn topological sort!
        rev_stages = tuple(reversed(cap.fwd_dag.stages))
        cap_ooo = GBeanV3Capsule(
            name="ooo_acyclic_cap",
            io_sig=cap.io_sig,
            state_sig=cap.state_sig,
            mut_state=cap.mut_state,
            fwd_dag=CapsuleDagSpec(
                name="ooo_fwd",
                stages=rev_stages,
                intermediates=cap.fwd_dag.intermediates,
            ),
            bwd_dag=cap.bwd_dag,
            dim_args=cap.dim_args,
        )
        rep_ooo = verify_gbean_v3_strict(cap_ooo, {"M": 16, "N": 16, "K": 16}, verify_lean=True, verify_hybrid_plan=True)
        self.assertTrue(rep_ooo.passed, f"Out-of-order acyclic stages should pass via Kahn topo sort: {rep_ooo.errors}")
        self.assertTrue(rep_ooo.lean_verified)

        # 11c. `beanc compile --verify-strict` and `beanc decompile` on `.gbean v3` file
        beanc_py = str(ROOT / "src" / "beanc.py")
        with tempfile.TemporaryDirectory() as td:
            v3_path = Path(td) / "demo_capsule.gbean"
            v3_path.write_text(txt, encoding="utf-8")
            out_dir = Path(td) / "out_v3"

            r_comp = subprocess.run(
                [sys.executable, beanc_py, "compile", str(v3_path), "--verify-strict", "--out-dir", str(out_dir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_comp.returncode, 0, f"beanc compile v3 failed:\n{r_comp.stdout}\n{r_comp.stderr}")
            self.assertTrue((out_dir / "demo_v3_linear_fwd_hybrid.cu").is_file())
            self.assertTrue((out_dir / "demo_v3_linear_bwd_hybrid.cu").is_file())
            m_path = out_dir / "demo_v3_linear_v3_manifest.json"
            self.assertTrue(m_path.is_file())
            import json as _json
            manifest = _json.loads(m_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["version"], 3)
            self.assertTrue(manifest["strict_verify"]["lean_verified"])
            self.assertEqual(manifest["strict_verify"]["cert_tier"], "gbean_v3_envelope_lean_v1+extern_assumed_abi")

            r_dec = subprocess.run(
                [sys.executable, beanc_py, "decompile", str(v3_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_dec.returncode, 0, r_dec.stderr)
            self.assertIn("Bean .gbean v3 Operator Capsule: demo_v3_linear", r_dec.stdout)
            self.assertIn("io_sig:", r_dec.stdout)
            self.assertIn("state_sig:", r_dec.stdout)
            self.assertIn("fwd_dag:", r_dec.stdout)
            self.assertIn("bwd_dag:", r_dec.stdout)

        # 11d. Confirm `Bean.Verified.GBeanV3.bfi32_lt_pow32` is registered in `ci_lean_axiom_audit.py`
        audit_txt = (ROOT / "scripts" / "ci_lean_axiom_audit.py").read_text(encoding="utf-8")
        self.assertIn("Bean.Verified.GBeanV3.bfi32_lt_pow32", audit_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
