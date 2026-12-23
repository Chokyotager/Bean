"""Bean v0.5.0 Phase A Verification Suite:
  - P0-FixA: MegaGraph `assume` kernel-entry guards & `strict_v1` tile reconstruction
  - P0-FixB: ScheduleIR `dual_contract_fuse` & `subwarp_threads` SMEM parity
  - P1-5:    Gather-indexed & ragged CSR `varlen` contractions (CUDA/CPU/PyTorch/Triton/.gbean v2)
  - P1-6:    Generalised 2D block-mask `IntervalSkip` & two-phase FlashAttention (Fwd/dQ/dK+dV)
  - P1-7:    Pattern-2B fused GEMM / shared-A SwiGLU + online FP8 `amax` & requantisation
"""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_source
from bean_emit import emit_cpu, emit_cuda
from bean_emit_pytorch import emit_pytorch
from bean_emit_triton import compile_triton_callable, emit_triton
from bean_gbean_v2 import decode_gbean_v2, encode_bean_to_gbean_v2
from bean_interp import f8e4m3_u8_to_f32, f32_to_bf16_u16, bf16_u16_to_f32, interpret_bean
from bean_interval import extract_block_mask_plan, extract_fold_skip_plan
from bean_lower import lower_typed_program
from bean_mega_emit import emit_mega_cuda
from bean_mega_ir import BufferBinding, MegaBuffer, MegaGraph, MegaIRValidationError, MegaNode
from bean_mega_verify import verify_mega_end_to_end_strict
from bean_p4_attn_opt import (
    TwoPhaseAttentionConfig,
    build_block_bounds,
    build_block_mask_2d,
    derive_two_phase_kv_plan,
    derive_two_phase_q_plan_for_dkv,
    emit_two_phase_p4_bwd_dkv_cuda,
    emit_two_phase_p4_bwd_dq_cuda,
    emit_two_phase_p4_fwd_cuda,
    verify_two_phase_plan_exact,
)
from bean_sched import MegaEnvelope, derive_schedule_schema
from bean_sched_ir import ScheduleIR, estimate_schedule_smem_bytes
from bean_tile_ir import (
    classify_tile_program,
    schedule_ir_to_tile_config,
    tile_config_to_schedule_ir,
)
from bean_typecheck import typecheck_program

try:
    import torch
except Exception:
    torch = None  # type: ignore[assignment]


def _has_cuda_gpu() -> bool:
    if torch is None or not torch.cuda.is_available():
        return False
    if shutil.which("nvcc") is None:
        return False
    try:
        cap = torch.cuda.get_device_capability(0)
        return cap >= (7, 0)
    except Exception:
        return False


def _has_triton_gpu() -> bool:
    if not _has_cuda_gpu():
        return False
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


def _has_gpp() -> bool:
    return shutil.which("g++") is not None


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _cuda_arch_flag() -> str:
    if torch is not None and torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability(0)
        return f"sm_{maj}{min_}"
    return "sm_86"


def _compile_cuda_with_launcher(km, td: str, name: str) -> ct.CDLL:
    cu = emit_cuda(km, name)
    p_decls = []
    p_args = []
    cty_map = {
        "f32": "float*",
        "bf16": "unsigned short*",
        "f16": "unsigned short*",
        "i32": "int*",
        "f8e4m3": "unsigned char*",
        "f8e5m2": "unsigned char*",
        "u8": "unsigned char*",
    }
    for p in km.params:
        qual = "const " if not p.is_output else ""
        p_decls.append(f"{qual}{cty_map[p.dtype]} {p.name}")
        p_args.append(p.name)
    for d in km.dim_args:
        p_decls.append(f"int {d}")
        p_args.append(d)
    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    smem = int(km.launch.dynamic_smem_bytes)
    wrapper = (
        f'\nextern "C" int run_{name}({", ".join(p_decls)}) {{\n'
        f"  dim3 grid((unsigned int)({gx}), (unsigned int)({gy}), (unsigned int)({gz}));\n"
        f"  dim3 block({bx}, {by}, {bz});\n"
        f"  if (grid.x == 0 || grid.y == 0 || grid.z == 0) return 0;\n"
        f"  {name}<<<grid, block, {smem}>>>({', '.join(p_args)});\n"
        f"  return (int)cudaDeviceSynchronize();\n"
        f"}}\n"
    )
    cu_p = os.path.join(td, f"{name}.cu")
    so_p = os.path.join(td, f"{name}.so")
    with open(cu_p, "w") as f:
        f.write(cu + wrapper)
    r = subprocess.run(
        ["nvcc", "-O2", f"-arch={_cuda_arch_flag()}", "--shared", "-Xcompiler", "-fPIC", cu_p, "-o", so_p],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"nvcc failed for {name}:\n{r.stderr[:1200]}")
    return ct.CDLL(so_p)


def _compile_cpu_so(km, td: str, name: str) -> ct.CDLL:
    cpp = emit_cpu(km, name)
    cpp_p = os.path.join(td, f"{name}.cpp")
    so_p = os.path.join(td, f"{name}.so")
    with open(cpp_p, "w") as f:
        f.write(cpp)
    r = subprocess.run(
        ["g++", "-O2", "-std=c++17", "-shared", "-fPIC", cpp_p, "-o", so_p],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"g++ failed for {name}:\n{r.stderr[:1200]}")
    return ct.CDLL(so_p)


def _exec_pytorch_src(pt_src: str, fn_name: str):
    ns = {}
    exec(compile(pt_src, f"<{fn_name}_pt>", "exec"), ns)
    return ns[fn_name]


class TestV05PhaseAP0WrapUp(unittest.TestCase):
    """P0-FixA (MegaGraph assume guards + strict_v1 tile reconstruction) and P0-FixB (ScheduleIR SMEM)."""

    def test_p0_fixa_mega_assume_guards_and_strict_v1_tile_recon(self):
        src = """
bean vec_scale_div8(X: f32[K]) -> (Y: f32[K])
  assume K % 8 == 0, K >= 8
{
  par i in 0..K {
    Y[i] := X[i] * 2.0 + 1.0
  }
}
"""
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=32768)

        # 1. Static dim violating `assume K % 8 == 0` MUST be rejected at compile time
        g_bad = MegaGraph(
            name="bad_assume_graph",
            buffers=[
                MegaBuffer("X_g", "f32", ("K_STATIC",), "input"),
                MegaBuffer("Y_g", "f32", ("K_STATIC",), "output"),
            ],
            nodes=[
                MegaNode(
                    node_id="n0",
                    op_name="vec_scale_div8",
                    bean_source=src,
                    input_bindings={"X": BufferBinding("X_g")},
                    output_bindings={"Y": BufferBinding("Y_g")},
                    dim_bindings={"K": "K_STATIC"},
                )
            ],
            dim_args=(),
        )
        with self.assertRaises(MegaIRValidationError):
            emit_mega_cuda(g_bad, dims={"K_STATIC": 65}, envelope=env)

        # 2. Valid dynamic ABI dim emits persistent, fallback, and host assume guards
        #    and passes full verify_mega_end_to_end_strict(..., verify_tiles_strict_v1=True)
        g_ok = MegaGraph(
            name="ok_assume_graph",
            buffers=[
                MegaBuffer("X_g", "f32", ("K_ABI",), "input"),
                MegaBuffer("Y_g", "f32", ("K_ABI",), "output"),
            ],
            nodes=[
                MegaNode(
                    node_id="n0",
                    op_name="vec_scale_div8",
                    bean_source=src,
                    input_bindings={"X": BufferBinding("X_g")},
                    output_bindings={"Y": BufferBinding("Y_g")},
                    dim_bindings={"K": "K_ABI"},
                )
            ],
            dim_args=("K_ABI",),
        )
        em = emit_mega_cuda(g_ok, dims={"K_ABI": 64}, envelope=env)
        self.assertIn("(K_ABI % 8) != 0", em.cu_source)
        self.assertIn("(K_ABI) < 8", em.cu_source)

        v_ok = verify_mega_end_to_end_strict(
            g_ok,
            em.cu_source,
            dims={"K_ABI": 64},
            envelope=env,
            verify_tiles_strict_v1=True,
            run_ptxas=_has_nvcc(),
        )
        if _has_nvcc():
            self.assertTrue(v_ok.passed, f"Expected strict_v1 mega verify to pass, got: {v_ok.errors}")
        else:
            # On CPU-only hosts without nvcc, verify that tile strict_v1 & assume guard checks succeeded
            non_ptxas_errs = [e for e in v_ok.errors if "ptxas" not in e.lower() and "validateSymbolicMegaEndToEnd" not in e]
            self.assertEqual(non_ptxas_errs, [], f"Unexpected non-ptxas errors: {non_ptxas_errs}")

        # 3. Negative adversarial mutation: removing the persistent kernel-entry assume guard MUST fail!
        mutated = em.cu_source.replace("if ((K_ABI % 8) != 0) return;", "/* stripped guard */", 1)
        self.assertNotEqual(mutated, em.cu_source)
        v_mut = verify_mega_end_to_end_strict(
            g_ok,
            mutated,
            dims={"K_ABI": 64},
            envelope=env,
            verify_tiles_strict_v1=False,
            run_ptxas=_has_nvcc(),
        )
        self.assertFalse(v_mut.passed, "Mutated megakernel missing kernel-entry assume guard was accepted!")

    def test_p0_fixb_schedule_ir_dual_contract_fuse_and_smem_parity(self):
        src = """
bean dual_proj(X: bf16[M, K], Wg: bf16[N, K], Wu: bf16[N, K]) -> (Y: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let g = contract(X[m, :], Wg[n, :])
      let u = contract(X[m, :], Wu[n, :])
      Y[m, n] := (g / (1.0 + exp(-g))) * u
    }
  }
}
"""
        tp = typecheck_program(parse_bean_source(src))
        tir = classify_tile_program(tp)
        self.assertEqual(tir.kind, "gemm")
        self.assertEqual(len(tir.shared_lhs_groups), 1)
        self.assertEqual(len(tir.shared_lhs_groups[0]), 2)

        sch = derive_schedule_schema(tp, target="cuda")
        legacy = dict(sch.unpack(sch.default_vector()))
        legacy.update({
            "p0.tile_m": 128,
            "p1.tile_n": 64,
            "p0.warps_m": 2,
            "p1.warps_n": 2,
            "c0.tile_k": 32,
            "c1.tile_k": 32,
            "c0.smem_prec": "native",
            "c0.pipe_stages": 2,
            "c0.dual_contract_fuse": "auto",
            "c0.mma_mode": "tc_mma",
        })
        km = lower_typed_program(tp, "cuda", legacy, sch.default_vector())
        sir = ScheduleIR.from_legacy_schedule(tp, "cuda", legacy)
        sir = ScheduleIR.from_dict({
            **sir.to_dict(),
            "dual_contract_fuse": 1,
            "subwarp_threads": 8,
            "node_bindings": {**sir.node_bindings, "shared_a_contract_count": 2},
        })
        est_fused = estimate_schedule_smem_bytes(sir)
        self.assertEqual(est_fused, 32768)
        self.assertEqual(est_fused, int(km.launch.dynamic_smem_bytes))

        # Sequential non-overlapping contracts (`dual_contract_fuse=0`) take max_i = 24576
        sir_seq = ScheduleIR.from_dict({**sir.to_dict(), "dual_contract_fuse": 0})
        est_seq = estimate_schedule_smem_bytes(sir_seq, contract_shapes=[(128, 64, 32, 2, 2), (128, 64, 32, 2, 2)])
        self.assertEqual(est_seq, 24576)

        # Lossless round-trip across to_dict/from_dict, to_legacy_schedule, and tile config bridge
        sir_rt = ScheduleIR.from_dict(sir.to_dict())
        self.assertEqual(sir_rt.dual_contract_fuse, 1)
        self.assertEqual(sir_rt.subwarp_threads, 8)
        leg_rt = sir_rt.to_legacy_schedule(tp, "cuda")
        self.assertEqual(leg_rt.get("dual_contract_fuse", sir_rt.dual_contract_fuse), 1)
        self.assertEqual(leg_rt.get("subwarp_threads", sir_rt.subwarp_threads), 8)
        tcfg = schedule_ir_to_tile_config(sir_rt, tir)
        self.assertEqual(tcfg["dual_contract_fuse"], 1)
        self.assertEqual(tcfg["subwarp_threads"], 8)
        sir_back = tile_config_to_schedule_ir(tcfg, tir, target="cuda")
        self.assertEqual(sir_back.dual_contract_fuse, 1)
        self.assertEqual(sir_back.subwarp_threads, 8)


class TestV05PhaseAP15GatherAndRagged(unittest.TestCase):
    """P1-5: Gather-indexed contractions, predicated scatter-write, and ragged CSR contractions."""

    GATHER_SPEC = """
bean mod_gather_proj(A: bf16[M_src, K], W: bf16[N, K], idx: i32[K_sel]) -> (Y: f32[K_sel, N]) {
  par m in 0..K_sel {
    let row = clamp_idx(idx[m], M_src)
    par n in 0..N {
      Y[m, n] := contract(A[row, :], W[n, :])
    }
  }
}
"""

    SCATTER_SPEC = """
bean mod_gather_scatter(A: bf16[M_src, K], W: bf16[N, K], idx: i32[K_sel], out_idx: i32[K_sel]) -> (Out: f32[M_dst, N]) {
  par m in 0..K_sel {
    let row = clamp_idx(idx[m], M_src)
    par n in 0..N {
      let v = contract(A[row, :], W[n, :])
      if out_idx[m] >= 0 && out_idx[m] < M_dst {
        Out[clamp_idx(out_idx[m], M_dst), n] := v
      }
    }
  }
}
"""

    RAGGED_SPEC = """
bean moe_ragged_csr(X: bf16[TotalTokens, K], W: bf16[E, N, K], offsets: i32[E_plus_1]) -> (Y: f32[TotalTokens, N]) {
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

    RAGGED_SHARED_W_SPEC = """
bean varlen_shared_w(X: bf16[TotalTokens, K], W: bf16[N, K], offsets: i32[E_plus_1], seg_scale: f32[E]) -> (Y: f32[TotalTokens, N]) {
  par e in 0..E {
    par m in 0..TotalTokens {
      par n in 0..N {
        let s0 = offsets[clamp_idx(e, E_plus_1)]
        let s1 = offsets[clamp_idx(e + 1, E_plus_1)]
        if m >= s0 && m < s1 {
          Y[m, n] := contract(X[m, :], W[n, :]) * seg_scale[e]
        }
      }
    }
  }
}
"""

    def test_p1_5_tile_ir_descriptors_and_gbean_v2_roundtrip(self):
        # Gather descriptor
        tp_g = typecheck_program(parse_bean_source(self.GATHER_SPEC))
        tir_g = classify_tile_program(tp_g)
        self.assertEqual(tir_g.kind, "gemm")
        self.assertEqual(len(tir_g.gathers), 1)
        self.assertEqual(tir_g.gathers[0].operand, "lhs")
        self.assertEqual(tir_g.gathers[0].index_buf, "idx")
        self.assertEqual(tir_g.gathers[0].bound_expr, "M_src")

        # Gather + predicated scatter descriptor
        tp_s = typecheck_program(parse_bean_source(self.SCATTER_SPEC))
        tir_s = classify_tile_program(tp_s)
        self.assertEqual(len(tir_s.gathers), 2)
        out_g = [g for g in tir_s.gathers if g.operand == "out"]
        self.assertEqual(len(out_g), 1)
        self.assertTrue(out_g[0].predicated)
        self.assertEqual(out_g[0].index_buf, "out_idx")

        # Ragged CSR descriptor (3D expert W and 2D shared W)
        tp_r = typecheck_program(parse_bean_source(self.RAGGED_SPEC))
        tir_r = classify_tile_program(tp_r)
        self.assertIsNotNone(tir_r.ragged)
        assert tir_r.ragged is not None
        self.assertEqual(tir_r.ragged.offsets_buf, "offsets")
        self.assertEqual(tir_r.ragged.num_segments, "E")
        self.assertEqual(tir_r.ragged.total_tokens, "TotalTokens")
        self.assertEqual(tir_r.ragged.expert_weight_axis, 0)

        tp_r2 = typecheck_program(parse_bean_source(self.RAGGED_SHARED_W_SPEC))
        tir_r2 = classify_tile_program(tp_r2)
        self.assertIsNotNone(tir_r2.ragged)
        assert tir_r2.ragged is not None
        self.assertIsNone(tir_r2.ragged.expert_weight_axis)

        # .gbean v2 lossless round-trip for gather, scatter, and ragged specs
        rng = np.random.default_rng(105)
        for tp_case, inp, dims in [
            (
                tp_g,
                {
                    "A": [bf16_u16_to_f32(f32_to_bf16_u16(float(x))) for x in rng.standard_normal(6 * 8)],
                    "W": [bf16_u16_to_f32(f32_to_bf16_u16(float(x))) for x in rng.standard_normal(5 * 8)],
                    "idx": [-3, 0, 5, 99, 2],
                },
                {"M_src": 6, "K": 8, "N": 5, "K_sel": 5},
            ),
            (
                tp_r,
                {
                    "X": [bf16_u16_to_f32(f32_to_bf16_u16(float(x))) for x in rng.standard_normal(7 * 8)],
                    "W": [bf16_u16_to_f32(f32_to_bf16_u16(float(x))) for x in rng.standard_normal(3 * 4 * 8)],
                    "offsets": [0, 3, 3, 7],
                },
                {"TotalTokens": 7, "K": 8, "E": 3, "N": 4, "E_plus_1": 4},
            ),
        ]:
            enc = encode_bean_to_gbean_v2(tp_case.program)
            dec_prog = decode_gbean_v2(
                tp_case.program.name,
                tp_case.program.inputs,
                tp_case.program.outputs,
                enc["genes"],
                isa_dict=enc.get("isa_dict"),
                const_pool=enc.get("const_pool"),
                int_const_pool=enc.get("int_const_pool"),
                reg_banks=enc.get("reg_banks"),
                assumptions=enc.get("assumptions"),
            )
            tp_dec = typecheck_program(dec_prog)
            ref_out = interpret_bean(tp_case, inp, dims)
            dec_out = interpret_bean(tp_dec, inp, dims)
            for k in ref_out:
                np.testing.assert_allclose(dec_out[k], ref_out[k], rtol=1e-6, atol=1e-6)

    def test_p1_5_cpu_and_pytorch_differential(self):
        tp_g = typecheck_program(parse_bean_source(self.GATHER_SPEC))
        tp_r = typecheck_program(parse_bean_source(self.RAGGED_SPEC))

        # Verify CPU codegen + g++ compilation and execution for both gather and ragged
        if _has_gpp():
            with tempfile.TemporaryDirectory() as td:
                sch_g = derive_schedule_schema(tp_g, target="cpu")
                km_g = lower_typed_program(tp_g, "cpu", sch_g.unpack(sch_g.default_vector()), sch_g.default_vector())
                lib_g = _compile_cpu_so(km_g, td, "mod_gather_proj")
                M_src, K, N, K_sel = 7, 16, 9, 6
                rng = np.random.default_rng(11)
                A_f = rng.standard_normal((M_src, K)).astype(np.float32)
                W_f = rng.standard_normal((N, K)).astype(np.float32)
                A_u16 = np.fromiter((f32_to_bf16_u16(float(x)) for x in A_f.ravel()), dtype=np.uint16).reshape(M_src, K)
                W_u16 = np.fromiter((f32_to_bf16_u16(float(x)) for x in W_f.ravel()), dtype=np.uint16).reshape(N, K)
                idx = np.array([-4, 0, 6, 999, 2, 1], dtype=np.int32)
                Y = np.zeros((K_sel, N), dtype=np.float32)
                fn = lib_g.mod_gather_proj
                fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 4
                fn(A_u16.ctypes.data, W_u16.ctypes.data, idx.ctypes.data, Y.ctypes.data, M_src, K, N, K_sel)
                A_q = np.fromiter((bf16_u16_to_f32(int(x)) for x in A_u16.ravel()), dtype=np.float32).reshape(M_src, K)
                W_q = np.fromiter((bf16_u16_to_f32(int(x)) for x in W_u16.ravel()), dtype=np.float32).reshape(N, K)
                ref = A_q[np.clip(idx, 0, M_src - 1)] @ W_q.T
                np.testing.assert_allclose(Y, ref, rtol=1e-4, atol=1e-4)

                # Ragged CSR on CPU
                sch_r = derive_schedule_schema(tp_r, target="cpu")
                km_r = lower_typed_program(tp_r, "cpu", sch_r.unpack(sch_r.default_vector()), sch_r.default_vector())
                lib_r = _compile_cpu_so(km_r, td, "moe_ragged_csr")
                Tot, E = 9, 4
                X_f = rng.standard_normal((Tot, K)).astype(np.float32)
                W3_f = rng.standard_normal((E, N, K)).astype(np.float32)
                X_u16 = np.fromiter((f32_to_bf16_u16(float(x)) for x in X_f.ravel()), dtype=np.uint16).reshape(Tot, K)
                W3_u16 = np.fromiter((f32_to_bf16_u16(float(x)) for x in W3_f.ravel()), dtype=np.uint16).reshape(E, N, K)
                offs = np.array([0, 4, 4, 7, 9], dtype=np.int32)
                Yr = np.zeros((Tot, N), dtype=np.float32)
                fn_r = lib_r.moe_ragged_csr
                fn_r.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 5
                fn_r(X_u16.ctypes.data, W3_u16.ctypes.data, offs.ctypes.data, Yr.ctypes.data, Tot, K, E, N, E + 1)
                X_q = np.fromiter((bf16_u16_to_f32(int(x)) for x in X_u16.ravel()), dtype=np.float32).reshape(Tot, K)
                W3_q = np.fromiter((bf16_u16_to_f32(int(x)) for x in W3_u16.ravel()), dtype=np.float32).reshape(E, N, K)
                ref_r = np.zeros_like(Yr)
                for e in range(E):
                    if offs[e + 1] > offs[e]:
                        ref_r[offs[e]:offs[e + 1]] = X_q[offs[e]:offs[e + 1]] @ W3_q[e].T
                np.testing.assert_allclose(Yr, ref_r, rtol=1e-4, atol=1e-4)

        # PyTorch reference execution for gather, predicated scatter, and ragged CSR
        if torch is not None:
            fn_pt_r = _exec_pytorch_src(emit_pytorch(tp_r, "moe_ragged_csr"), "moe_ragged_csr")
            X_t = torch.randn(9, 16, dtype=torch.bfloat16)
            W_t = torch.randn(4, 9, 16, dtype=torch.bfloat16)
            offs_t = torch.tensor([0, 4, 4, 7, 9], dtype=torch.int32)
            Y_pt = fn_pt_r(X_t, W_t, offs_t)
            ref_pt = torch.zeros(9, 9, dtype=torch.float32)
            for e in range(4):
                s0, s1 = int(offs_t[e]), int(offs_t[e + 1])
                if s1 > s0:
                    ref_pt[s0:s1] = X_t[s0:s1].float() @ W_t[e].float().T
            torch.testing.assert_close(Y_pt, ref_pt, rtol=1e-4, atol=1e-4)

    def test_p1_5_cuda_and_triton_physical_gpu(self):
        tp_g = typecheck_program(parse_bean_source(self.GATHER_SPEC))
        tp_s = typecheck_program(parse_bean_source(self.SCATTER_SPEC))
        tp_r = typecheck_program(parse_bean_source(self.RAGGED_SPEC))

        # Always verify CUDA & Triton emission even on CPU-only CI!
        sch_g = derive_schedule_schema(tp_g, target="cuda")
        cfg_g = {**sch_g.unpack(sch_g.default_vector()), "p0.tile_m": 32, "p1.tile_n": 32, "c0.smem_prec": "native", "c0.pipe_stages": 2}
        km_g = lower_typed_program(tp_g, "cuda", cfg_g, sch_g.default_vector())
        cu_g = emit_cuda(km_g, "mod_gather_proj")
        self.assertIn("sIdx_m", cu_g)
        self.assertIn("mma.sync", cu_g)
        self.assertNotIn("for (int idx =", cu_g)

        sch_r = derive_schedule_schema(tp_r, target="cuda")
        cfg_r = {**sch_r.unpack(sch_r.default_vector()), "p1.tile_m": 32, "p2.tile_n": 32, "c0.smem_prec": "native", "c0.pipe_stages": 2}
        km_r = lower_typed_program(tp_r, "cuda", cfg_r, sch_r.default_vector())
        cu_r = emit_cuda(km_r, "moe_ragged_csr")
        self.assertIn("sRagMeta", cu_r)
        self.assertIn("mma.sync", cu_r)

        tr_g = emit_triton(tp_g, "mod_gather_proj")
        tr_r = emit_triton(tp_r, "moe_ragged_csr")
        self.assertIn("idx_ptr", tr_g)
        self.assertIn("offsets_ptr", tr_r)

        if not _has_cuda_gpu():
            return

        with tempfile.TemporaryDirectory() as td:
            lib_g = _compile_cuda_with_launcher(km_g, td, "mod_gather_proj")
            M_src, K, N, K_sel = 19, 32, 37, 25
            A = torch.randn(M_src, K, device="cuda", dtype=torch.bfloat16)
            W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
            idx_np = np.array([-5, 0, 18, 999, 3, 7, 12, -1, 18, 2, 10, 4, 15, 6, 1, 9, 14, 11, 5, 8, 13, 16, 17, 0, 200], dtype=np.int32)
            idx_t = torch.tensor(idx_np, device="cuda", dtype=torch.int32)
            Y = torch.zeros(K_sel, N, device="cuda", dtype=torch.float32)
            fn_g = lib_g.run_mod_gather_proj
            fn_g.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 4
            self.assertEqual(fn_g(A.data_ptr(), W.data_ptr(), idx_t.data_ptr(), Y.data_ptr(), M_src, K, N, K_sel), 0)
            ref_g = A.float()[np.clip(idx_np, 0, M_src - 1)] @ W.float().T
            self.assertLess((Y - ref_g).abs().max().item(), 1e-2)

            # Predicated scatter-write (sentinel -1 and >= M_dst skipped!)
            sch_s = derive_schedule_schema(tp_s, target="cuda")
            cfg_s = {**sch_s.unpack(sch_s.default_vector()), "p0.tile_m": 32, "p1.tile_n": 32, "c0.smem_prec": "native", "c0.pipe_stages": 2}
            km_s = lower_typed_program(tp_s, "cuda", cfg_s, sch_s.default_vector())
            lib_s = _compile_cuda_with_launcher(km_s, td, "mod_gather_scatter")
            M_dst = 30
            out_idx_np = np.array([-1, 0, 5, 999, 2, 10, 12, -7, 18, 4, 29, 30, 15, 6, 1, 9, 14, 11, 7, 8, 13, 16, 17, 20, -2], dtype=np.int32)
            out_idx_t = torch.tensor(out_idx_np, device="cuda", dtype=torch.int32)
            Out = torch.full((M_dst, N), -55.0, device="cuda", dtype=torch.float32)
            fn_s = lib_s.run_mod_gather_scatter
            fn_s.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 5
            self.assertEqual(fn_s(A.data_ptr(), W.data_ptr(), idx_t.data_ptr(), out_idx_t.data_ptr(), Out.data_ptr(), M_src, K, N, K_sel, M_dst), 0)
            ref_out = torch.full((M_dst, N), -55.0, device="cuda", dtype=torch.float32)
            for mi in range(K_sel):
                oi = int(out_idx_np[mi])
                if 0 <= oi < M_dst:
                    ref_out[oi] = ref_g[mi]
            self.assertLess((Out - ref_out).abs().max().item(), 1e-2)

            # Ragged CSR (empty experts, unaligned tails, and adversarial/unsorted offsets)
            lib_r = _compile_cuda_with_launcher(km_r, td, "moe_ragged_csr")
            Tot, E = 41, 5
            X = torch.randn(Tot, K, device="cuda", dtype=torch.bfloat16)
            W3 = torch.randn(E, N, K, device="cuda", dtype=torch.bfloat16)
            offs_l = [0, 19, 19, 33, 33, 41]
            offs = torch.tensor(offs_l, device="cuda", dtype=torch.int32)
            Yr = torch.zeros(Tot, N, device="cuda", dtype=torch.float32)
            fn_r = lib_r.run_moe_ragged_csr
            fn_r.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 5
            self.assertEqual(fn_r(X.data_ptr(), W3.data_ptr(), offs.data_ptr(), Yr.data_ptr(), Tot, K, E, N, E + 1), 0)
            ref_r = torch.zeros_like(Yr)
            for e in range(E):
                if offs_l[e + 1] > offs_l[e]:
                    ref_r[offs_l[e]:offs_l[e + 1]] = X[offs_l[e]:offs_l[e + 1]].float() @ W3[e].float().T
            self.assertLess((Yr - ref_r).abs().max().item(), 1e-2)

            adv_offs = torch.tensor([-10, 15, 5, 999, 20, 10], device="cuda", dtype=torch.int32)
            Yr_adv = torch.zeros(Tot, N, device="cuda", dtype=torch.float32)
            self.assertEqual(fn_r(X.data_ptr(), W3.data_ptr(), adv_offs.data_ptr(), Yr_adv.data_ptr(), Tot, K, E, N, E + 1), 0)
            self.assertTrue(torch.isfinite(Yr_adv).all().item())

            if _has_triton_gpu():
                fn_tg = compile_triton_callable(tp_g, kernel_name="mod_gather_proj")
                Yg_tr = fn_tg(A, W, idx_t)
                self.assertLess((Yg_tr - ref_g).abs().max().item(), 1e-2)

                fn_tr = compile_triton_callable(tp_r, kernel_name="moe_ragged_csr")
                Yr_tr = fn_tr(X, W3, offs)
                self.assertLess((Yr_tr - ref_r).abs().max().item(), 1e-2)


class TestV05PhaseAP16BlockMaskAttention(unittest.TestCase):
    """P1-6: Generalised 2D block-mask IntervalSkip & two-phase FlashAttention (Fwd/dQ/dK+dV)."""

    PREFIX_LM_SPEC = """
bean attn_prefix_lm(Q: bf16[B, H, N, D], K: bf16[B, H, M, D], V: bf16[B, H, M, D], prefix_len: i32, scale: f32) -> (O: f32[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {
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

    DOC_ID_SPEC = """
bean attn_doc_id(Q: bf16[B, H, N, D], K: bf16[B, H, N, D], V: bf16[B, H, N, D], doc_id: i32[N], scale: f32) -> (O: f32[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let (m, l, o) = tile_fold kv in 0..N using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]) * scale
          let ok = (doc_id[q] == doc_id[kv]) && (kv <= q)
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

    BLOCK_MASK_2D_SPEC = """
bean attn_block_mask_2d(Q: bf16[B, H, N, D], K: bf16[B, H, M, D], V: bf16[B, H, M, D], bmask: u8[Q_blks, KV_blks], scale: f32) -> (O: f32[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]) * scale
          let qb = clamp_idx(floordiv(q, 64), Q_blks)
          let kb = clamp_idx(floordiv(kv, 64), KV_blks)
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

    def test_p1_6_block_mask_descriptors_plans_and_gbean_roundtrip(self):
        # 1. Prefix-LM descriptor & interval plan
        tp_plm = typecheck_program(parse_bean_source(self.PREFIX_LM_SPEC))
        tir_plm = classify_tile_program(tp_plm)
        self.assertEqual(tir_plm.kind, "attention")
        self.assertIsNotNone(tir_plm.block_mask)
        assert tir_plm.block_mask is not None
        self.assertEqual(tir_plm.block_mask.mask_kind, "prefix_lm")
        self.assertTrue(tir_plm.block_mask.two_phase_eligible)
        plan_plm = extract_fold_skip_plan(tir_plm.folds[0][1], tir_plm.folds[0][2], tp_plm, ["b", "h", "q", "B", "H", "N", "M", "D", "prefix_len"])
        self.assertIsNotNone(plan_plm)

        # 2. Doc-ID descriptor & block-mask plan
        tp_doc = typecheck_program(parse_bean_source(self.DOC_ID_SPEC))
        tir_doc = classify_tile_program(tp_doc)
        assert tir_doc.block_mask is not None
        self.assertEqual(tir_doc.block_mask.mask_kind, "doc_id")
        self.assertEqual(tir_doc.block_mask.doc_id_buf, "doc_id")
        bm_doc = extract_block_mask_plan(tp_doc, tir_doc.folds[0][1], "q")
        self.assertIsNotNone(bm_doc.doc_id)

        # 3. 2D block-mask bitmap descriptor + .gbean v2 round-trip
        tp_bm = typecheck_program(parse_bean_source(self.BLOCK_MASK_2D_SPEC))
        tir_bm = classify_tile_program(tp_bm)
        assert tir_bm.block_mask is not None
        self.assertEqual(tir_bm.block_mask.mask_kind, "block_mask_2d")
        self.assertEqual(tir_bm.block_mask.block_mask_buf, "bmask")
        self.assertEqual(tir_bm.block_mask.block_mask_q_tile, 64)
        self.assertEqual(tir_bm.block_mask.block_mask_kv_tile, 64)
        enc_bm = encode_bean_to_gbean_v2(tp_bm.program)
        tp_bm_dec = typecheck_program(decode_gbean_v2(
            tp_bm.program.name, tp_bm.program.inputs, tp_bm.program.outputs, enc_bm["genes"],
            isa_dict=enc_bm.get("isa_dict"),
            const_pool=enc_bm.get("const_pool"), int_const_pool=enc_bm.get("int_const_pool"),
            reg_banks=enc_bm.get("reg_banks"), assumptions=enc_bm.get("assumptions"),
        ))
        tir_bm_dec = classify_tile_program(tp_bm_dec)
        self.assertIsNotNone(tir_bm_dec.block_mask)

        # 4. Exhaustive two-phase plans across Prefix-LM, Sink+Window, Doc-ID, Bounds, and 2D Bitmap
        doc_ids = [0] * 70 + [1] * 60 + [2] * 62
        N = M = len(doc_ids)
        br, bc = 64, 64
        bmask = build_block_mask_2d(N, M, br, bc, causal=True, doc_ids=doc_ids)
        bbounds = build_block_bounds(N, M, br, bc, causal=True, doc_ids=doc_ids)

        for q0 in range(0, N, br):
            qb = q0 // br
            for kwargs in [
                dict(causal=True, prefix_len=80),
                dict(causal=True, window_size=48, sinks=8),
                dict(causal=True, doc_ids=doc_ids),
                dict(causal=True, doc_ids=doc_ids, kv_block_bounds=bbounds[qb]),
                dict(causal=False, block_mask_row=bmask[qb]),
            ]:
                plan = derive_two_phase_kv_plan(q0, br, N, M, bc, **kwargs)
                ok, errs = verify_two_phase_plan_exact(plan, N, M, **kwargs)
                self.assertTrue(ok, f"KV plan failed for q0={q0} {kwargs}: {errs}")

        for c0 in range(0, M, bc):
            kb = c0 // bc
            col = [bmask[qb][kb] for qb in range(len(bmask))]
            for kwargs in [
                dict(causal=True, prefix_len=80),
                dict(causal=True, window_size=48, sinks=8),
                dict(causal=True, doc_ids=doc_ids),
                dict(causal=False, block_mask_row=col),
            ]:
                plan = derive_two_phase_q_plan_for_dkv(c0, bc, N, M, br, **kwargs)
                ok, errs = verify_two_phase_plan_exact(plan, N, M, **kwargs)
                self.assertTrue(ok, f"Q-for-dKV plan failed for c0={c0} {kwargs}: {errs}")

    def test_p1_6_cuda_and_triton_two_phase_execution(self):
        # Always verify CUDA emission for Fwd, dQ, dK+dV across prefix_lm, doc_id, and 2D block_mask
        for cfg_kw, emit_kw in [
            (dict(two_phase_causal=True, head_dim=64), dict(prefix_len=64)),
            (dict(two_phase_causal=True, head_dim=64), dict(has_doc_id=True)),
            (dict(two_phase_causal=False, head_dim=64), dict(has_block_mask_2d=True)),
        ]:
            cfg_p4 = TwoPhaseAttentionConfig(**cfg_kw)
            fwd_cu = emit_two_phase_p4_fwd_cuda(cfg_p4, "p16_fwd", **emit_kw)
            dq_cu = emit_two_phase_p4_bwd_dq_cuda(cfg_p4, "p16_dq", **emit_kw)
            dkv_cu = emit_two_phase_p4_bwd_dkv_cuda(cfg_p4, "p16_dkv", **emit_kw)
            self.assertIn("mma.sync", fwd_cu)
            self.assertIn("mma.sync", dq_cu)
            self.assertIn("mma.sync", dkv_cu)

        # Always verify Triton emission
        tp_plm = typecheck_program(parse_bean_source(self.PREFIX_LM_SPEC))
        tp_doc = typecheck_program(parse_bean_source(self.DOC_ID_SPEC))
        tp_bm = typecheck_program(parse_bean_source(self.BLOCK_MASK_2D_SPEC))
        self.assertIn("@triton.jit", emit_triton(tp_plm, "attn_prefix_lm"))
        self.assertIn("@triton.jit", emit_triton(tp_doc, "attn_doc_id"))
        self.assertIn("@triton.jit", emit_triton(tp_bm, "attn_block_mask_2d"))

        if not _has_triton_gpu():
            return

        # Physical RTX 3090 differential verification of Triton two-phase attention including all-masked rows!
        B, H, N, M, D = 1, 2, 128, 128, 64
        scale = float(D ** -0.5)
        Q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.5
        K = torch.randn(B, H, M, D, device="cuda", dtype=torch.bfloat16) * 0.5
        V = torch.randn(B, H, M, D, device="cuda", dtype=torch.bfloat16) * 0.5

        # 1. Prefix-LM
        fn_plm = compile_triton_callable(tp_plm, kernel_name="attn_prefix_lm")
        O_plm = fn_plm(Q, K, V, 48, scale)
        scores = torch.matmul(Q.float(), K.float().transpose(-1, -2)) * scale
        qi = torch.arange(N, device="cuda")[:, None]
        ki = torch.arange(M, device="cuda")[None, :]
        m_plm = (ki <= qi) | (ki < 48)
        p_plm = torch.softmax(scores.masked_fill(~m_plm, float("-inf")), dim=-1)
        ref_plm = torch.matmul(p_plm, V.float())
        self.assertLess((O_plm - ref_plm).abs().max().item(), 2e-2)

        # 2. Doc-ID + causal
        doc_id = torch.tensor([0] * 40 + [1] * 50 + [2] * 38, device="cuda", dtype=torch.int32)
        fn_doc = compile_triton_callable(tp_doc, kernel_name="attn_doc_id")
        O_doc = fn_doc(Q, K, V, doc_id, scale)
        m_doc = (doc_id[:, None] == doc_id[None, :]) & (ki <= qi)
        p_doc = torch.softmax(scores.masked_fill(~m_doc, float("-inf")), dim=-1)
        ref_doc = torch.matmul(p_doc, V.float())
        self.assertLess((O_doc - ref_doc).abs().max().item(), 2e-2)

        # 3. 2D block-mask bitmap with an ALL-ZERO Q-block row (must yield exact 0.0, ZERO NaNs!)
        bmask = torch.tensor([[2, 0], [0, 0]], device="cuda", dtype=torch.uint8)
        fn_bm = compile_triton_callable(tp_bm, kernel_name="attn_block_mask_2d")
        O_bm = fn_bm(Q, K, V, bmask, scale)
        self.assertTrue(torch.isfinite(O_bm).all().item())
        self.assertEqual(O_bm[:, :, 64:, :].abs().max().item(), 0.0)
        p_top = torch.softmax(scores[:, :, :64, :64], dim=-1)
        ref_top = torch.matmul(p_top, V[:, :, :64, :].float())
        self.assertLess((O_bm[:, :, :64, :] - ref_top).abs().max().item(), 2e-2)


class TestV05PhaseAP17Pattern2BFP8Requant(unittest.TestCase):
    """P1-7: Pattern-2B fused GEMM / dual-contract SwiGLU + online FP8 amax & requantisation."""

    SINGLE_GEMM_FP8_SPEC = """
bean gemm_relu_fp8(X: bf16[M, K], W: bf16[N, K]) -> (Y_fp8: f8e4m3[M, N], Scale: f32[M]) {
  par m in 0..M {
    let amax = tile_fold n in 0..N using Max {
      let h = max(contract(X[m, :], W[n, :]), 0.0)
      abs(h)
    }
    let sc = max(amax, 0.000001) / 448.0
    Scale[m] := sc
    par n in 0..N {
      let h = max(contract(X[m, :], W[n, :]), 0.0)
      Y_fp8[m, n] := quant_f8e4m3(h, sc)
    }
  }
}
"""

    SWIGLU_FP8_1X128_SPEC = """
bean swiglu_fp8_1x128(X: bf16[M, K], Wg: bf16[N_blks, B_COL, K], Wu: bf16[N_blks, B_COL, K]) -> (Y_fp8: f8e4m3[M, N_blks, B_COL], Scale: f32[M, N_blks], Tap: f32[M, N_blks, B_COL]) {
  par m in 0..M {
    par blk in 0..N_blks {
      let amax = tile_fold c in 0..B_COL using Max {
        let g = contract(X[m, :], Wg[blk, c, :])
        let u = contract(X[m, :], Wu[blk, c, :])
        let h = (g / (1.0 + exp(-g))) * u
        abs(h)
      }
      let sc = max(amax, 0.000001) / 448.0
      Scale[m, blk] := sc
      par c in 0..B_COL {
        let g = contract(X[m, :], Wg[blk, c, :])
        let u = contract(X[m, :], Wu[blk, c, :])
        let h = (g / (1.0 + exp(-g))) * u
        Tap[m, blk, c] := h
        Y_fp8[m, blk, c] := quant_f8e4m3(h, sc)
      }
    }
  }
}
"""

    def test_p1_7_descriptors_sm89_ptx_cpu_and_gbean_v2(self):
        tp_s = typecheck_program(parse_bean_source(self.SINGLE_GEMM_FP8_SPEC))
        tir_s = classify_tile_program(tp_s)
        self.assertEqual(tir_s.kind, "streaming_contract_fold")
        self.assertIsNotNone(tir_s.epilogue_quant)
        assert tir_s.epilogue_quant is not None
        self.assertEqual(tir_s.epilogue_quant.quant_dtype, "f8e4m3")
        self.assertEqual(tir_s.epilogue_quant.granularity, "per_row")
        self.assertFalse(tir_s.epilogue_quant.dual_contract_shared_a)

        tp_sw = typecheck_program(parse_bean_source(self.SWIGLU_FP8_1X128_SPEC))
        tir_sw = classify_tile_program(tp_sw)
        assert tir_sw.epilogue_quant is not None
        self.assertEqual(tir_sw.epilogue_quant.quant_dtype, "f8e4m3")
        self.assertEqual(tir_sw.epilogue_quant.granularity, "block_1x128")
        self.assertEqual(tir_sw.epilogue_quant.block_size, 128)
        self.assertTrue(tir_sw.epilogue_quant.dual_contract_shared_a)
        self.assertEqual(tir_sw.epilogue_quant.aux_outputs, ("Tap",))

        # Verify CUDA sm_89 PTX emits native cvt.rn.satfinite.e4m3x2.f32
        sch_sw = derive_schedule_schema(tp_sw, target="cuda")
        km_sw = lower_typed_program(tp_sw, "cuda", sch_sw.unpack(sch_sw.default_vector()), sch_sw.default_vector())
        cu_sw = emit_cuda(km_sw, "swiglu_fp8_1x128")
        self.assertIn("cvt.rn.satfinite.e4m3x2.f32", cu_sw)
        if _has_nvcc():
            with tempfile.TemporaryDirectory() as td:
                cu_p = os.path.join(td, "sw.cu")
                ptx_p = os.path.join(td, "sw.ptx")
                with open(cu_p, "w") as f:
                    f.write(cu_sw)
                r89 = subprocess.run(["nvcc", "-O2", "-arch=sm_89", "--ptx", cu_p, "-o", ptx_p], capture_output=True, text=True)
                self.assertEqual(r89.returncode, 0, r89.stderr[:800])
                with open(ptx_p) as pf:
                    self.assertIn("cvt.rn.satfinite.e4m3x2.f32", pf.read())

        # .gbean v2 round-trip on interpreter
        rng = np.random.default_rng(17)
        M, K, NB, BC = 2, 8, 1, 8
        inp = {
            "X": [bf16_u16_to_f32(f32_to_bf16_u16(float(x))) for x in rng.standard_normal(M * K) * 0.5],
            "Wg": [bf16_u16_to_f32(f32_to_bf16_u16(float(x))) for x in rng.standard_normal(NB * BC * K) * 0.5],
            "Wu": [bf16_u16_to_f32(f32_to_bf16_u16(float(x))) for x in rng.standard_normal(NB * BC * K) * 0.5],
        }
        dims = {"M": M, "K": K, "N_blks": NB, "B_COL": BC}
        ref_i = interpret_bean(tp_sw, inp, dims)
        enc_sw = encode_bean_to_gbean_v2(tp_sw.program)
        dec_tp = typecheck_program(decode_gbean_v2(
            tp_sw.program.name, tp_sw.program.inputs, tp_sw.program.outputs, enc_sw["genes"],
            isa_dict=enc_sw.get("isa_dict"),
            const_pool=enc_sw.get("const_pool"), int_const_pool=enc_sw.get("int_const_pool"),
            reg_banks=enc_sw.get("reg_banks"), assumptions=enc_sw.get("assumptions"),
        ))
        dec_i = interpret_bean(dec_tp, inp, dims)
        for k in ref_i:
            np.testing.assert_allclose(dec_i[k], ref_i[k], rtol=1e-6, atol=1e-6)

        # CPU C++ compilation & execution check
        if _has_gpp():
            with tempfile.TemporaryDirectory() as td:
                sch_c = derive_schedule_schema(tp_sw, target="cpu")
                km_c = lower_typed_program(tp_sw, "cpu", sch_c.unpack(sch_c.default_vector()), sch_c.default_vector())
                lib_c = _compile_cpu_so(km_c, td, "swiglu_fp8_1x128")
                X_u16 = np.fromiter((f32_to_bf16_u16(float(x)) for x in inp["X"]), dtype=np.uint16)
                Wg_u16 = np.fromiter((f32_to_bf16_u16(float(x)) for x in inp["Wg"]), dtype=np.uint16)
                Wu_u16 = np.fromiter((f32_to_bf16_u16(float(x)) for x in inp["Wu"]), dtype=np.uint16)
                Y_u8 = np.zeros(M * NB * BC, dtype=np.uint8)
                Sc = np.zeros(M * NB, dtype=np.float32)
                Tap = np.zeros(M * NB * BC, dtype=np.float32)
                fn_c = lib_c.swiglu_fp8_1x128
                fn_c.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 4
                fn_c(X_u16.ctypes.data, Wg_u16.ctypes.data, Wu_u16.ctypes.data, Y_u8.ctypes.data, Sc.ctypes.data, Tap.ctypes.data, M, K, NB, BC)
                np.testing.assert_allclose(Sc, ref_i["Scale"], rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(Tap, ref_i["Tap"], rtol=1e-5, atol=1e-5)

    def test_p1_7_physical_gpu_cuda_triton_pytorch_parity(self):
        tp_sw = typecheck_program(parse_bean_source(self.SWIGLU_FP8_1X128_SPEC))
        if not _has_cuda_gpu():
            return

        M, K, NB, BC = 8, 32, 2, 128
        X = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        Wg = torch.randn(NB, BC, K, device="cuda", dtype=torch.bfloat16) * 0.5
        Wu = torch.randn(NB, BC, K, device="cuda", dtype=torch.bfloat16) * 0.5

        # PyTorch reference
        fn_pt = _exec_pytorch_src(emit_pytorch(tp_sw, "swiglu_fp8_1x128"), "swiglu_fp8_1x128")
        Y_pt, Sc_pt, Tap_pt = fn_pt(X, Wg, Wu)

        # CUDA C++ execution
        sch_sw = derive_schedule_schema(tp_sw, target="cuda")
        km_sw = lower_typed_program(tp_sw, "cuda", sch_sw.unpack(sch_sw.default_vector()), sch_sw.default_vector())
        with tempfile.TemporaryDirectory() as td:
            lib = _compile_cuda_with_launcher(km_sw, td, "swiglu_fp8_1x128")
            Y_cu = torch.zeros(M, NB, BC, device="cuda", dtype=torch.uint8)
            Sc_cu = torch.zeros(M, NB, device="cuda", dtype=torch.float32)
            Tap_cu = torch.zeros(M, NB, BC, device="cuda", dtype=torch.float32)
            fn_cu = lib.run_swiglu_fp8_1x128
            fn_cu.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 4
            self.assertEqual(fn_cu(X.data_ptr(), Wg.data_ptr(), Wu.data_ptr(), Y_cu.data_ptr(), Sc_cu.data_ptr(), Tap_cu.data_ptr(), M, K, NB, BC), 0)

        self.assertLess((Tap_cu - Tap_pt).abs().max().item(), 1e-4)
        self.assertLess((Sc_cu - Sc_pt).abs().max().item(), 1e-5)
        y_cu_u8 = Y_cu.cpu().numpy()
        y_pt_u8 = Y_pt.view(torch.uint8).cpu().numpy() if Y_pt.dtype != torch.uint8 else Y_pt.cpu().numpy()
        # Dequantised value parity
        cu_deq = np.fromiter((f8e4m3_u8_to_f32(int(x)) for x in y_cu_u8.ravel()), dtype=np.float32).reshape(M, NB, BC) * Sc_cu.cpu().numpy()[:, :, None]
        pt_deq = np.fromiter((f8e4m3_u8_to_f32(int(x)) for x in y_pt_u8.ravel()), dtype=np.float32).reshape(M, NB, BC) * Sc_pt.cpu().numpy()[:, :, None]
        self.assertLess(float(np.max(np.abs(cu_deq - pt_deq))), 1e-3)

        # Triton execution
        if _has_triton_gpu():
            fn_tr = compile_triton_callable(tp_sw, kernel_name="swiglu_fp8_1x128")
            Y_tr, Sc_tr, Tap_tr = fn_tr(X, Wg, Wu)
            self.assertLess((Tap_tr - Tap_pt).abs().max().item(), 1e-3)
            self.assertLess((Sc_tr - Sc_pt).abs().max().item(), 1e-4)
            y_tr_u8 = Y_tr.view(torch.uint8).cpu().numpy()
            tr_deq = np.fromiter((f8e4m3_u8_to_f32(int(x)) for x in y_tr_u8.ravel()), dtype=np.float32).reshape(M, NB, BC) * Sc_tr.cpu().numpy()[:, :, None]
            self.assertLess(float(np.max(np.abs(tr_deq - pt_deq))), 1e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
