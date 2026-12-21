"""Comprehensive verification, dual-GPU differential, and PTXAS audit tests for
the Pattern-4 High-Performance Attention Emitter (6-Lever `q_resident="reg"` path)
plus Triton `absent` unwrapping (Tiny Fix A) and strict `fp_contract` validation (Tiny Fix B).
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_file, parse_bean_source
from bean_emit import emit_cuda, emit_rocm
from bean_emit_triton import emit_triton
from bean_hw import detect_toolchain
from bean_interp import interpret_bean
from bean_lean_runner import map_parallel
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import _fp_contract_to_lean, verify_ml_strict


def _has_nvcc() -> bool:
    try:
        return subprocess.run(["nvcc", "--version"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def _has_torch_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _active_cuda_arch() -> str:
    import torch
    maj, mn = torch.cuda.get_device_capability(0)
    return f"sm_{maj}{mn}"


def _compile_cuda_so(cu_src: str, arch: str, workdir: pathlib.Path, stem: str) -> tuple[pathlib.Path, str]:
    cu_p = workdir / f"{stem}.cu"
    so_p = workdir / f"{stem}.so"
    cu_p.write_text(cu_src)
    r = subprocess.run(
        ["nvcc", "-O3", f"-arch={arch}", "--ptxas-options=-v", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"nvcc ({arch}) failed:\n{r.stderr}")
    return so_p, r.stderr


def _build_gqa_launcher(km, cu_src: str, kname: str) -> str:
    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    smem = km.launch.dynamic_smem_bytes
    return cu_src + f"""
extern "C" int launch_{kname}(
    const unsigned short* Q, const unsigned short* K, const unsigned short* V,
    const float* head_scale, int causal, int gqa_groups,
    unsigned short* O, float* LSE,
    int B, int H, int N, int D, int H_kv, int M) {{
  int smem = {smem};
  if (smem > 49152) {{
    cudaError_t attr_err = cudaFuncSetAttribute({kname}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (attr_err != cudaSuccess) return (int)attr_err;
  }}
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  {kname}<<<grid, block, smem>>>(Q, K, V, head_scale, causal, gqa_groups, O, LSE, B, H, N, D, H_kv, M);
  return (int)cudaGetLastError();
}}
"""


FLEX_SINKS_WINDOW_SPEC = """
bean flex_sinks_window(
    Q: bf16[B, H, N, D],
    K: bf16[B, H_kv, M, D],
    V: bf16[B, H_kv, M, D],
    head_scale: f32[H],
    gqa_groups: i32,
    sink: i32,
    win: i32
) -> (O: bf16[B, H, N, D], LSE: f32[B, H, N]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let kv_h = clamp_idx(floordiv(h, gqa_groups), H_kv)
        let hs = head_scale[h]
        let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
          let raw = contract(Q[b, h, q, :], K[b, kv_h, kv, :]^T) * hs
          let s = 30.0 * tanh(raw / 30.0)
          mask(kv < sink || (kv >= q - win && kv <= q), (lift_lse(s), V[b, kv_h, kv, :]), absent)
        }
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {
          O[b, h, q, d] := mask(l > 0.0, O_vec[d] / l, 0.0)
        }
      }
    }
  }
}
"""

SHIFTED_MASK_SPEC = """
bean shifted_empty_rows(
    Q: bf16[B, H, N, D],
    K: bf16[B, H_kv, M, D],
    V: bf16[B, H_kv, M, D],
    head_scale: f32[H],
    causal: i32,
    gqa_groups: i32
) -> (O: bf16[B, H, N, D], LSE: f32[B, H, N]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let kv_h = clamp_idx(floordiv(h, gqa_groups), H_kv)
        let hs = head_scale[h]
        let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, kv_h, kv, :]^T) * hs
          mask(causal == 0 || kv <= q - 5, (lift_lse(s), V[b, kv_h, kv, :]), absent)
        }
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {
          O[b, h, q, d] := mask(l > 0.0, O_vec[d] / l, 0.0)
        }
      }
    }
  }
}
"""


class TestTinyFixesAndSchema(unittest.TestCase):
    def test_tiny_fix_b_fp_contract_validation(self):
        self.assertEqual(_fp_contract_to_lean("fast"), ("FPContract.fastMathStandard", "FPContract.fastMathStandard"))
        self.assertEqual(_fp_contract_to_lean("fast_math"), ("FPContract.fastMathStandard", "FPContract.fastMathStandard"))
        self.assertEqual(_fp_contract_to_lean("fast_math_standard"), ("FPContract.fastMathStandard", "FPContract.fastMathStandard"))
        self.assertEqual(_fp_contract_to_lean("ieee"), ("FPContract.ieeeStandard", "FPContract.ieeeStandard"))
        for bad in ("bogus", "fastmath", "ieee_fast", ""):
            with self.assertRaises(ValueError):
                _fp_contract_to_lean(bad)

    def test_tiny_fix_a_triton_absent_gqa_and_flex(self):
        prog = parse_bean_file(ROOT / "examples/gqa_flash_attn_absent.bean")
        tp = typecheck_program(prog)
        code = emit_triton(tp, "triton_gqa_absent")
        self.assertIn("def run_triton_gqa_absent", code)
        self.assertIn("@triton.jit", code)

        prog_flex = parse_bean_source(FLEX_SINKS_WINDOW_SPEC)
        tp_flex = typecheck_program(prog_flex)
        code_flex = emit_triton(tp_flex, "triton_flex_sinks")
        self.assertIn("def run_triton_flex_sinks", code_flex)

        if not _has_torch_cuda():
            self.skipTest("CUDA PyTorch unavailable for Triton execution")
        import torch
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "triton_gqa_absent.py"
            p.write_text(code)
            spec = importlib.util.spec_from_file_location("triton_gqa_absent", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            torch.manual_seed(7)
            B, H, Hkv, N, M, D = 2, 8, 2, 128, 128, 64
            gqa = H // Hkv
            Q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
            K = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16)
            V = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16)
            hs = torch.full((H,), 1.0 / math.sqrt(D), device="cuda", dtype=torch.float32)
            for causal in (0, 1):
                O_tr, LSE_tr = mod.run_triton_gqa_absent(Q, K, V, hs, causal, gqa)
                Ke, Ve = K.repeat_interleave(gqa, dim=1), V.repeat_interleave(gqa, dim=1)
                ref = torch.nn.functional.scaled_dot_product_attention(Q.float(), Ke.float(), Ve.float(), is_causal=bool(causal))
                self.assertLess((O_tr.float() - ref).abs().max().item(), 0.02)

    def test_schedule_v02_compat_and_canonicalization(self):
        prog = parse_bean_file(ROOT / "examples/gqa_flash_attn_absent.bean")
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, "cuda")
        # Legacy v0.2 3-element vector [block_size, tile_chunk, math_mode] still migrates cleanly
        migrated = schema.migrate_vector([1, 1, 0], from_version="v0.2")
        self.assertEqual(len(migrated), len(schema.knobs))
        s_mig = schema.unpack(migrated)
        self.assertEqual(s_mig["p0.tile_q"], 1)
        self.assertEqual(s_mig["f0.q_resident"], "per_kv")
        self.assertEqual(s_mig["f0.head_dim_tile"], 64)

        # Canonicalization collapses inactive p_reuse & pipe_stages under q_resident="reg"
        s1 = schema.unpack(schema.default_vector())
        s1.update({"p0.tile_q": 64, "f0.tile_chunk": 64, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg", "f0.p_reuse": "smem", "f0.pipe_stages": 1})
        s2 = dict(s1)
        s2.update({"f0.p_reuse": "reg_frag", "f0.pipe_stages": 3})
        self.assertEqual(schema.canonicalize(schema.pack(s1)), schema.canonicalize(schema.pack(s2)))

    def test_strict_v1_certifies_reg_path_positive(self):
        std_axioms = {"propext", "Classical.choice", "Quot.sound"}
        prog = parse_bean_file(ROOT / "examples/gqa_flash_attn_absent.bean")
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, "cuda")

        # 1. pipe_3slab + math_mode="fast" under fp_contract="fast_math"
        s = schema.unpack(schema.default_vector())
        s.update({
            "p0.tile_q": 64, "f0.tile_chunk": 64, "f0.mma_mode": "tc_mma",
            "f0.smem_prec": "native", "f0.q_resident": "reg",
            "f0.head_dim_tile": 64, "f0.kv_buf_mode": "pipe_3slab", "f0.math_mode": "fast",
        })
        q = schema.pack(s)
        km = lower_typed_program(tp, "cuda", schema.unpack(q), q)
        cu = emit_cuda(km, "gqa_reg_strict_fast")
        # 2. pipe_3slab + math_mode="ieee" under fp_contract="mixed_bf16"
        s_ieee = dict(s)
        s_ieee["f0.math_mode"] = "ieee"
        q_ieee = schema.pack(s_ieee)
        km_ieee = lower_typed_program(tp, "cuda", schema.unpack(q_ieee), q_ieee)
        cu_ieee = emit_cuda(km_ieee, "gqa_reg_strict_ieee")

        # Execute all 3 independent Lean 4 kernel certificates in parallel (identical `by decide` checks)
        res, res_bad_fp, res_ieee = map_parallel(
            lambda kw: verify_ml_strict(**kw),
            [
                dict(prog=prog, km=km, target_code=cu, kernel_name="gqa_reg_strict_fast", fp_contract="fast_math"),
                dict(prog=prog, km=km, target_code=cu, kernel_name="gqa_reg_strict_fast", fp_contract="mixed_bf16"),
                dict(prog=prog, km=km_ieee, target_code=cu_ieee, kernel_name="gqa_reg_strict_ieee", fp_contract="mixed_bf16"),
            ],
        )
        self.assertTrue(res.ok, f"strict_v1 must certify q_resident='reg' fast_math path: {res.error}")
        self.assertTrue(set(res.axioms).issubset(std_axioms), f"Unexpected axioms: {res.axioms}")
        self.assertNotIn("sorryAx", res.axioms)
        # Honest FP contract: math_mode="fast" (bean_exp2_approx_ftz) MUST FAIL under mixed_bf16
        self.assertFalse(res_bad_fp.ok, "strict_v1 must reject fast exp2 intrinsic under mixed_bf16")
        self.assertTrue(res_ieee.ok, f"strict_v1 must certify q_resident='reg' ieee/mixed_bf16 path: {res_ieee.error}")
        self.assertTrue(set(res_ieee.axioms).issubset(std_axioms), f"Unexpected axioms: {res_ieee.axioms}")
        self.assertNotIn("sorryAx", res_ieee.axioms)

    def test_strict_v1_rejects_adversarial_reg_mutations(self):
        prog = parse_bean_file(ROOT / "examples/gqa_flash_attn_absent.bean")
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, "cuda")
        s = schema.unpack(schema.default_vector())
        s.update({
            "p0.tile_q": 64, "f0.tile_chunk": 64, "f0.mma_mode": "tc_mma",
            "f0.smem_prec": "native", "f0.q_resident": "reg",
            "f0.head_dim_tile": 64, "f0.kv_buf_mode": "pipe_3slab", "f0.math_mode": "fast",
        })
        q = schema.pack(s)
        km = lower_typed_program(tp, "cuda", schema.unpack(q), q)
        cu = emit_cuda(km, "gqa_reg_adv")

        # 1. Corrupt hoisted base pointer _Kh offset (K + ... -> K + 0ULL)
        m1 = re.sub(r"(const unsigned short\* __restrict__ _Kh = K \+ )[^;]+;", r"\g<1>0ULL;", cu, count=1)
        # 2a. Corrupt _s_mult expression (* -> +)
        m2a = re.sub(r"(float _s_mult = \([^;]+)\*(?=[^;]+;)", r"\g<1>+", cu, count=1)
        # 2b. Flip _need_mask to false
        m2b = re.sub(r"bool _need_mask = [^;]+;", "bool _need_mask = false;", cu, count=1)
        # 3. Corrupt ldmatrix.x4 ping-pong / MMA operand (__kv[__cur][2] -> __kv[__cur][0])
        m3 = cu.replace("__kv[__cur][2]", "__kv[__cur][0]", 1)
        # 4a. Corrupt cp.async unpredicated target (sK_c0 -> sV)
        m4a = re.sub(r"(bean_cp_async_cg_16_unpred\(&)sK_c0(\[)", r"\g<1>sV\g<2>", cu, count=1)
        # 4b. Remove bean_cp_async_wait<0>();
        m4b = cu.replace("bean_cp_async_wait<0>();", "", 1)

        muts = [
            (m1, "Corrupted hoisted _Kh base pointer offset must be rejected"),
            (m2a, "Corrupted _s_mult expression must be rejected"),
            (m2b, "Flipped _need_mask guard must be rejected"),
            (m3, "Corrupted ldmatrix.x4 ping-pong MMA operand must be rejected"),
            (m4a, "Corrupted unpredicated cp.async SMEM target must be rejected"),
            (m4b, "Removed bean_cp_async_wait<0>() barrier must be rejected"),
        ]
        for mut_src, _ in muts:
            self.assertNotEqual(mut_src, cu)

        results = map_parallel(
            lambda item: verify_ml_strict(prog, km, item[0], kernel_name="gqa_reg_adv", fp_contract="fast_math"),
            muts,
        )
        for res, (_, msg) in zip(results, muts):
            self.assertFalse(res.ok, msg)


class TestPattern4SixLeversAuditAndGPU(unittest.TestCase):
    def test_structural_and_ptxas_audit(self):
        prog = parse_bean_file(ROOT / "examples/gqa_flash_attn_absent.bean")
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, "cuda")

        # D=64, BR=64, BC=64
        s64 = schema.unpack(schema.default_vector())
        s64.update({"p0.tile_q": 64, "f0.tile_chunk": 64, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg", "f0.head_dim_tile": 64, "f0.math_mode": "fast", "p0.cta_order": "gqa_swizzle"})
        q64 = schema.pack(s64)
        km64 = lower_typed_program(tp, "cuda", schema.unpack(q64), q64)
        cu64 = emit_cuda(km64, "kern_d64")
        self.assertEqual(km64.launch.dynamic_smem_bytes, 24576)
        self.assertEqual(km64.launch.threads_per_cta, 128)
        self.assertEqual(km64.launch.min_blocks_per_sm, 4)
        self.assertNotIn("sQ_", cu64)
        self.assertNotIn("_sc_buf", cu64)
        self.assertNotIn("_vw_buf", cu64)
        self.assertNotIn("_act_buf", cu64)
        self.assertNotIn("_cnt_loc", cu64)
        self.assertNotIn("_p_frag", cu64)
        self.assertIn("bean_ldmatrix_x4(", cu64)
        self.assertIn("bean_ldmatrix_x4_trans(", cu64)
        self.assertIn("unsigned int __kv[2][4];", cu64)
        self.assertIn("bean_cp_async_cg_16_unpred(", cu64)
        self.assertIn("bean_exp2_approx_ftz(", cu64)
        self.assertIn("bean_pack_bf16x2(", cu64)
        self.assertIn("__launch_bounds__(128, 4)", cu64)

        # D=128, BR=128, BC=64
        s128 = dict(s64)
        s128.update({"p0.tile_q": 128, "f0.head_dim_tile": 128})
        q128 = schema.pack(s128)
        km128 = lower_typed_program(tp, "cuda", schema.unpack(q128), q128)
        cu128 = emit_cuda(km128, "kern_d128")
        self.assertEqual(km128.launch.dynamic_smem_bytes, 49152)
        self.assertEqual(km128.launch.threads_per_cta, 256)
        self.assertEqual(km128.launch.min_blocks_per_sm, 1)

        # ROCm emission also succeeds structurally
        km_rocm = lower_typed_program(tp, "rocm", schema.unpack(q64), q64)
        hip_src = emit_rocm(km_rocm, "kern_d64_rocm")
        self.assertIn("__float_as_uint", hip_src)
        self.assertIn("__shfl(", hip_src)

        if not _has_nvcc():
            self.skipTest("nvcc unavailable for PTXAS audit")
        tc = detect_toolchain(probe_python_pkgs=False)
        audit_arches = [a for a in ("sm_86", "sm_89", "sm_61") if tc.supports_cuda_arch(a)]
        if not audit_arches:
            self.skipTest("No supported CUDA architectures available in nvcc toolchain")
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            compile_jobs = [(cu64, arch, f"d64_{arch}") for arch in audit_arches] + [
                (cu128, arch, f"d128_{arch}") for arch in audit_arches
            ]
            compiled = map_parallel(
                lambda job: _compile_cuda_so(job[0], job[1], tdp, job[2]),
                compile_jobs,
            )
            n_a = len(audit_arches)
            for idx, arch in enumerate(audit_arches):
                _, stderr64 = compiled[idx]
                regs64 = int(re.search(r"Used (\d+) registers", stderr64).group(1))
                sp64 = re.search(r"(\d+) bytes spill stores", stderr64)
                spill64 = int(sp64.group(1)) if sp64 else 0
                if arch in ("sm_86", "sm_89"):
                    self.assertLessEqual(regs64, 128, f"{arch} D=64 regs={regs64} > 128")
                    self.assertEqual(spill64, 0, f"{arch} D=64 spill={spill64}B != 0")
                _, stderr128 = compiled[n_a + idx]
                sp128 = re.search(r"(\d+) bytes spill stores", stderr128)
                spill128 = int(sp128.group(1)) if sp128 else 0
                self.assertEqual(spill128, 0, f"{arch} D=128 spill={spill128}B != 0")

    def test_rtx3090_differential_matrix(self):
        if not (_has_nvcc() and _has_torch_cuda()):
            self.skipTest("CUDA + PyTorch required")
        import torch
        arch = _active_cuda_arch()
        tc = detect_toolchain(probe_python_pkgs=False)
        if not tc.supports_cuda_arch(arch):
            self.skipTest(f"Active CUDA arch {arch} not supported by nvcc")

        prog = parse_bean_file(ROOT / "examples/gqa_flash_attn_absent.bean")
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, "cuda")

        cases = [
            # (label, cfg, B, H, Hkv, N, M, D, causal, scales)
            ("D64_causal_fast_gqa",    {"p0.tile_q": 64,  "f0.tile_chunk": 64, "f0.head_dim_tile": 64,  "f0.math_mode": "fast", "p0.cta_order": "gqa_swizzle"}, 2, 8, 2, 256, 256, 64, 1, None),
            ("D64_noncausal_ieee_rev", {"p0.tile_q": 64,  "f0.tile_chunk": 64, "f0.head_dim_tile": 64,  "f0.math_mode": "ieee", "p0.cta_order": "rev_causal"},  2, 8, 2, 256, 192, 64, 0, None),
            ("D128_BR128_causal_fast", {"p0.tile_q": 128, "f0.tile_chunk": 64, "f0.head_dim_tile": 128, "f0.math_mode": "fast", "p0.cta_order": "gqa_swizzle"}, 2, 8, 2, 256, 256, 128, 1, None),
            ("D128_BR64_persistent",   {"p0.tile_q": 64,  "f0.tile_chunk": 64, "f0.head_dim_tile": 128, "f0.math_mode": "fast", "p0.cta_order": "persistent"},  1, 4, 2, 192, 256, 128, 1, None),
            ("Irregular_odd_N_M_D",    {"p0.tile_q": 64,  "f0.tile_chunk": 64, "f0.head_dim_tile": 64,  "f0.math_mode": "fast", "p0.cta_order": "gqa_swizzle"}, 2, 6, 3, 73,  109, 37,  1, None),
            ("Runtime_D_gt_hdtile",    {"p0.tile_q": 64,  "f0.tile_chunk": 64, "f0.head_dim_tile": 64,  "f0.math_mode": "fast", "p0.cta_order": "row"},         1, 4, 2, 96,  96,  96,  1, None),
            ("Neg_and_zero_scales",    {"p0.tile_q": 64,  "f0.tile_chunk": 64, "f0.head_dim_tile": 64,  "f0.math_mode": "fast", "p0.cta_order": "gqa_swizzle"}, 1, 4, 2, 128, 128, 64,  1, [-0.25, 0.0, 0.125, 0.5]),
        ]

        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            # Lower & nvcc-compile all 7 matrix kernels in parallel, then run sequentially on GPU
            def _prep_case(item):
                label, ov = item[0], item[1]
                s = schema.unpack(schema.default_vector())
                s.update({"f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg"})
                s.update(ov)
                q = schema.pack(s)
                km = lower_typed_program(tp, "cuda", schema.unpack(q), q)
                cu = emit_cuda(km, f"k_{label}")
                so_p, _ = _compile_cuda_so(_build_gqa_launcher(km, cu, f"k_{label}"), arch, tdp, label)
                return so_p

            so_paths = map_parallel(_prep_case, cases)
            for (label, ov, B, H, Hkv, N, M, D, causal, custom_scales), so_p in zip(cases, so_paths):
                with self.subTest(case=label):
                    lib = ctypes.CDLL(str(so_p))
                    fn = getattr(lib, f"launch_k_{label}")
                    fn.restype = ctypes.c_int
                    fn.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p]*2 + [ctypes.c_int]*6

                    torch.manual_seed(123)
                    Q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
                    K = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16)
                    V = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16)
                    if custom_scales is not None:
                        hs = torch.tensor(custom_scales, device="cuda", dtype=torch.float32)
                    else:
                        hs = torch.full((H,), 1.0 / math.sqrt(D), device="cuda", dtype=torch.float32)
                    O = torch.full_like(Q, -99.0)
                    LSE = torch.full((B, H, N), -99.0, device="cuda", dtype=torch.float32)
                    gqa = H // Hkv

                    err_code = fn(Q.data_ptr(), K.data_ptr(), V.data_ptr(), hs.data_ptr(), causal, gqa, O.data_ptr(), LSE.data_ptr(), B, H, N, D, Hkv, M)
                    self.assertEqual(err_code, 0)
                    torch.cuda.synchronize()

                    # Exact FP32 reference for both O and LSE
                    Ke = K.repeat_interleave(gqa, dim=1).float()
                    Ve = V.repeat_interleave(gqa, dim=1).float()
                    scores = torch.matmul(Q.float(), Ke.transpose(-1, -2)) * hs.view(1, H, 1, 1)
                    if causal:
                        q_idx = torch.arange(N, device="cuda")[:, None]
                        k_idx = torch.arange(M, device="cuda")[None, :]
                        scores = scores.masked_fill(k_idx > q_idx, float("-inf"))
                    ref_lse = torch.logsumexp(scores, dim=-1)
                    probs = torch.softmax(scores, dim=-1)
                    ref_o = torch.matmul(probs, Ve)

                    o_err = (O.float() - ref_o).abs().max().item()
                    lse_err = (LSE - ref_lse).abs().max().item()
                    self.assertFalse(torch.isnan(O.float()).any().item(), f"{label}: NaN in O")
                    self.assertFalse(torch.isnan(LSE).any().item(), f"{label}: NaN in LSE")
                    self.assertLess(o_err, 0.03, f"{label}: O max_err={o_err}")
                    self.assertLess(lse_err, 0.05, f"{label}: LSE max_err={lse_err}")

    def test_rtx3090_fully_masked_rows_and_flex_sinks_window(self):
        if not (_has_nvcc() and _has_torch_cuda()):
            self.skipTest("CUDA + PyTorch required")
        import torch
        arch = _active_cuda_arch()
        tc = detect_toolchain(probe_python_pkgs=False)
        if not tc.supports_cuda_arch(arch):
            self.skipTest(f"Active CUDA arch {arch} not supported by nvcc")

        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)

            # 1. Fully masked rows (q = 0..4 have ZERO active keys!)
            prog_sh = parse_bean_source(SHIFTED_MASK_SPEC)
            tp_sh = typecheck_program(prog_sh)
            sc_sh = derive_schedule_schema(tp_sh, "cuda")
            s = sc_sh.unpack(sc_sh.default_vector())
            s.update({"p0.tile_q": 64, "f0.tile_chunk": 64, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg", "f0.head_dim_tile": 64, "f0.math_mode": "fast", "p0.cta_order": "gqa_swizzle"})
            q = sc_sh.pack(s)
            km = lower_typed_program(tp_sh, "cuda", sc_sh.unpack(q), q)
            cu = emit_cuda(km, "k_shifted")
            so_p, _ = _compile_cuda_so(_build_gqa_launcher(km, cu, "k_shifted"), arch, tdp, "shifted")
            lib = ctypes.CDLL(str(so_p))
            lib.launch_k_shifted.restype = ctypes.c_int
            lib.launch_k_shifted.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p]*2 + [ctypes.c_int]*6
            B, H, Hkv, N, M, D = 1, 4, 2, 128, 128, 64
            torch.manual_seed(9)
            Q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
            K = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16)
            V = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16)
            hs = torch.full((H,), 1.0 / math.sqrt(D), device="cuda", dtype=torch.float32)
            O = torch.full_like(Q, -77.0)
            LSE = torch.full((B, H, N), -77.0, device="cuda", dtype=torch.float32)
            self.assertEqual(lib.launch_k_shifted(Q.data_ptr(), K.data_ptr(), V.data_ptr(), hs.data_ptr(), 1, H // Hkv, O.data_ptr(), LSE.data_ptr(), B, H, N, D, Hkv, M), 0)
            torch.cuda.synchronize()
            self.assertFalse(torch.isnan(O.float()).any().item())
            self.assertFalse(torch.isnan(LSE).any().item())
            # Rows 0..4 must be exact 0.0 in O and -1e30 in LSE!
            self.assertEqual(O[:, :, :5, :].float().abs().max().item(), 0.0)
            self.assertTrue(torch.allclose(LSE[:, :, :5], torch.full((B, H, 5), -1e30, device="cuda")))

            # 2. FlexAttention: softcap tanh + attention sinks + sliding window (multi-segment disjoint union!)
            prog_fl = parse_bean_source(FLEX_SINKS_WINDOW_SPEC)
            tp_fl = typecheck_program(prog_fl)
            sc_fl = derive_schedule_schema(tp_fl, "cuda")
            sf = sc_fl.unpack(sc_fl.default_vector())
            sf.update({"p0.tile_q": 64, "f0.tile_chunk": 64, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg", "f0.head_dim_tile": 64, "f0.math_mode": "fast", "p0.cta_order": "gqa_swizzle"})
            qf = sc_fl.pack(sf)
            kmf = lower_typed_program(tp_fl, "cuda", sc_fl.unpack(qf), qf)
            cuf = emit_cuda(kmf, "k_flex")
            gx, gy, gz = kmf.launch.grid_expr
            bx, by, bz = kmf.launch.block_dims
            smem = kmf.launch.dynamic_smem_bytes
            wrap = cuf + f"""
extern "C" int launch_k_flex(
    const unsigned short* Q, const unsigned short* K, const unsigned short* V,
    const float* head_scale, int gqa_groups, int sink, int win,
    unsigned short* O, float* LSE,
    int B, int H, int N, int D, int H_kv, int M) {{
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  k_flex<<<grid, block, {smem}>>>(Q, K, V, head_scale, gqa_groups, sink, win, O, LSE, B, H, N, D, H_kv, M);
  return (int)cudaGetLastError();
}}
"""
            so_f, _ = _compile_cuda_so(wrap, arch, tdp, "flex")
            libf = ctypes.CDLL(str(so_f))
            libf.launch_k_flex.restype = ctypes.c_int
            libf.launch_k_flex.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*3 + [ctypes.c_void_p]*2 + [ctypes.c_int]*6
            B, H, Hkv, N, M, D, sink, win = 1, 4, 2, 192, 192, 64, 4, 32
            Q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
            K = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16)
            V = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16)
            hs = torch.full((H,), 1.0 / math.sqrt(D), device="cuda", dtype=torch.float32)
            O = torch.empty_like(Q)
            LSE = torch.empty(B, H, N, device="cuda", dtype=torch.float32)
            self.assertEqual(libf.launch_k_flex(Q.data_ptr(), K.data_ptr(), V.data_ptr(), hs.data_ptr(), H // Hkv, sink, win, O.data_ptr(), LSE.data_ptr(), B, H, N, D, Hkv, M), 0)
            torch.cuda.synchronize()
            Ke = K.repeat_interleave(H // Hkv, dim=1).float()
            Ve = V.repeat_interleave(H // Hkv, dim=1).float()
            raw = torch.matmul(Q.float(), Ke.transpose(-1, -2)) * hs.view(1, H, 1, 1)
            sc = 30.0 * torch.tanh(raw / 30.0)
            q_idx = torch.arange(N, device="cuda")[:, None]
            k_idx = torch.arange(M, device="cuda")[None, :]
            active = (k_idx < sink) | ((k_idx >= q_idx - win) & (k_idx <= q_idx))
            sc = sc.masked_fill(~active, float("-inf"))
            ref_o = torch.matmul(torch.softmax(sc, dim=-1), Ve)
            ref_lse = torch.logsumexp(sc, dim=-1)
            self.assertLess((O.float() - ref_o).abs().max().item(), 0.025)
            self.assertLess((LSE - ref_lse).abs().max().item(), 0.04)

    def test_gtx1070ti_sm61_shuffle_fma_fallback_physical(self):
        """Physically execute the sm_61 shuffle-FMA fallback on GTX 1070 Ti (PCI 0) if present."""
        if not _has_nvcc():
            self.skipTest("nvcc unavailable")
        tc = detect_toolchain(probe_python_pkgs=False)
        if not tc.supports_cuda_arch("sm_61"):
            self.skipTest("nvcc toolchain does not support sm_61 (e.g. CUDA 13+)")
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
        if smi.returncode != 0 or "1070" not in smi.stdout:
            self.skipTest("GTX 1070 Ti (sm_61) not attached")

        prog = parse_bean_file(ROOT / "examples/gqa_flash_attn_absent.bean")
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, "cuda")
        s = schema.unpack(schema.default_vector())
        s.update({"p0.tile_q": 64, "f0.tile_chunk": 64, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg", "f0.head_dim_tile": 64, "f0.math_mode": "fast", "p0.cta_order": "gqa_swizzle"})
        q = schema.pack(s)
        km = lower_typed_program(tp, "cuda", schema.unpack(q), q)
        cu = emit_cuda(km, "k_sm61")
        gx, gy, gz = km.launch.grid_expr
        bx, by, bz = km.launch.block_dims
        smem = km.launch.dynamic_smem_bytes

        # Standalone CUDA C++ driver targeting the sm_61 device directly (no PyTorch sm_61 needed!)
        driver = cu + f"""
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
int main() {{
  int dev_cnt = 0;
  cudaGetDeviceCount(&dev_cnt);
  int target_dev = -1;
  for (int d = 0; d < dev_cnt; ++d) {{
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, d);
    if (p.major == 6 && p.minor == 1) {{ target_dev = d; break; }}
  }}
  if (target_dev < 0) return 2;
  cudaSetDevice(target_dev);
  int B = 1, H = 4, H_kv = 2, N = 73, M = 73, D = 64, causal = 1, gqa_groups = 2;
  std::vector<unsigned short> hQ(B*H*N*D), hK(B*H_kv*M*D), hV(B*H_kv*M*D), hO(B*H*N*D, 0);
  std::vector<float> hS(H, 1.0f / std::sqrt((float)D)), hLSE(B*H*N, 0.0f);
  for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = (unsigned short)(0x3E80u + ((i * 131u) & 0xFFu));
  for (size_t i = 0; i < hK.size(); ++i) hK[i] = (unsigned short)(0x3E40u + ((i * 73u) & 0xFFu));
  for (size_t i = 0; i < hV.size(); ++i) hV[i] = (unsigned short)(0x3E00u + ((i * 97u) & 0xFFu));
  unsigned short *dQ, *dK, *dV, *dO;
  float *dS, *dLSE;
  cudaMalloc(&dQ, hQ.size()*2); cudaMalloc(&dK, hK.size()*2); cudaMalloc(&dV, hV.size()*2); cudaMalloc(&dO, hO.size()*2);
  cudaMalloc(&dS, hS.size()*4); cudaMalloc(&dLSE, hLSE.size()*4);
  cudaMemcpy(dQ, hQ.data(), hQ.size()*2, cudaMemcpyHostToDevice);
  cudaMemcpy(dK, hK.data(), hK.size()*2, cudaMemcpyHostToDevice);
  cudaMemcpy(dV, hV.data(), hV.size()*2, cudaMemcpyHostToDevice);
  cudaMemcpy(dS, hS.data(), hS.size()*4, cudaMemcpyHostToDevice);
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  k_sm61<<<grid, block, {smem}>>>(dQ, dK, dV, dS, causal, gqa_groups, dO, dLSE, B, H, N, D, H_kv, M);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {{ std::fprintf(stderr, "CUDA err %s\\n", cudaGetErrorString(err)); return 1; }}
  cudaMemcpy(hO.data(), dO, hO.size()*2, cudaMemcpyDeviceToHost);
  cudaMemcpy(hLSE.data(), dLSE, hLSE.size()*4, cudaMemcpyDeviceToHost);
  auto bf2f = [](unsigned short u) -> float {{
    unsigned int w = ((unsigned int)u) << 16;
    float f; std::memcpy(&f, &w, 4); return f;
  }};
  double max_err = 0.0;
  for (int h = 0; h < H; ++h) {{
    int kvh = h / gqa_groups;
    for (int q = 0; q < N; ++q) {{
      std::vector<double> sc(q + 1);
      double mx = -1e30;
      for (int kv = 0; kv <= q; ++kv) {{
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += (double)bf2f(hQ[(h*N+q)*D+d]) * (double)bf2f(hK[(kvh*M+kv)*D+d]);
        sc[kv] = dot * hS[h];
        if (sc[kv] > mx) mx = sc[kv];
      }}
      double l = 0.0;
      for (int kv = 0; kv <= q; ++kv) l += std::exp(sc[kv] - mx);
      for (int d = 0; d < D; ++d) {{
        double acc = 0.0;
        for (int kv = 0; kv <= q; ++kv) acc += (std::exp(sc[kv] - mx) / l) * (double)bf2f(hV[(kvh*M+kv)*D+d]);
        double got = (double)bf2f(hO[(h*N+q)*D+d]);
        double e = std::fabs(got - acc);
        if (e > max_err) max_err = e;
      }}
    }}
  }}
  std::printf("sm61_max_err=%.6f\\n", max_err);
  return (max_err < 0.02) ? 0 : 3;
}}
"""
        with tempfile.TemporaryDirectory() as td:
            cu_p = pathlib.Path(td) / "sm61_test.cu"
            bin_p = pathlib.Path(td) / "sm61_test"
            cu_p.write_text(driver)
            subprocess.run(["nvcc", "-O3", "-arch=sm_61", str(cu_p), "-o", str(bin_p)], check=True, capture_output=True, text=True)
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
            run = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"sm_61 test failed: {run.stdout} {run.stderr}")

    def test_fp8_non_divergent_shfl_sync_ptx_audit(self):
        """Blocker 3 regression: FP8 P-packing executes all 4 full-mask __shfl_sync calls
        unconditionally before lane-dependent selection, producing 0 predicated shfl.sync in PTX."""
        fp8_spec = """
bean fp8_gqa_shfl_audit(
    Q: f8e4m3[B, H, N, D],
    K: f8e4m3[B, H_kv, M, D],
    V: f8e4m3[B, H_kv, M, D],
    head_scale: f32[H],
    causal: i32,
    gqa_ratio: i32
) -> (O: f16[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let h_kv = clamp_idx(floordiv(h, gqa_ratio), H_kv)
        let hs = head_scale[h]
        let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, h_kv, kv, :]^T) * hs
          let sm = mask(causal == 0 || kv <= q, s, absent)
          (lift_lse(sm), V[b, h_kv, kv, :])
        }
        par d in 0..D {
          O[b, h, q, d] := o[d] / l
        }
      }
    }
  }
}
"""
        prog = parse_bean_source(fp8_spec)
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, "cuda")
        s = schema.unpack(schema.default_vector())
        s.update({
            "f0.mma_mode": "tc_mma",
            "f0.q_resident": "reg",
            "p0.tile_q": 64,
            "f0.tile_chunk": 64,
            "f0.head_dim_tile": 64,
        })
        qvec = schema.pack(s)
        km = lower_typed_program(tp, "cuda", schema.unpack(qvec), qvec)
        cu = emit_cuda(km, "fp8_shfl_audit")
        shfl_lines = [ln.strip() for ln in cu.splitlines() if "__shfl_sync" in ln]
        self.assertGreater(len(shfl_lines), 0)
        for ln in shfl_lines:
            self.assertIsNone(
                re.search(r"\?[^;]*__shfl_sync", ln),
                f"Divergent ternary __shfl_sync found in FP8 CUDA: {ln}",
            )
        if not _has_nvcc():
            return
        tc = detect_toolchain(probe_python_pkgs=False)
        ptx_arches = [a for a in ("sm_89", "sm_86") if tc.supports_cuda_arch(a)]
        if not ptx_arches:
            return
        with tempfile.TemporaryDirectory() as td:
            cu_p = pathlib.Path(td) / "fp8_shfl.cu"
            ptx_p = pathlib.Path(td) / "fp8_shfl.ptx"
            cu_p.write_text(cu)
            for arch in ptx_arches:
                r = subprocess.run(
                    ["nvcc", "-O3", f"-arch={arch}", "-ptx", str(cu_p), "-o", str(ptx_p)],
                    capture_output=True, text=True,
                )
                self.assertEqual(r.returncode, 0, f"nvcc -ptx ({arch}) failed:\n{r.stderr}")
                ptx = ptx_p.read_text()
                ptx_shfl = [ln.strip() for ln in ptx.splitlines() if "shfl.sync" in ln]
                pred_shfl = [ln for ln in ptx_shfl if re.match(r"@!?\s*%p\d+", ln)]
                self.assertGreater(len(ptx_shfl), 0, f"Expected shfl.sync in {arch} PTX")
                self.assertEqual(
                    len(pred_shfl), 0,
                    f"Divergent predicated shfl.sync in {arch} PTX:\n" + "\n".join(pred_shfl[:10]),
                )

    def test_disjoint_interval_skip_sinks_window_both_orders_and_all_kv_modes(self):
        """Blocker 4 regression: Disjoint IntervalSkip with q_resident='reg'/'smem', sinks=4,
        window=64, N=M=256, tile_chunk=32 across sync_2slab/pipe_3slab/dbl_4slab and BOTH
        predicate orders (`kv < sinks || window` AND `window || kv < sinks`) must match FP64
        and dense masked attention for all q (including q >= 128)."""
        if not (_has_nvcc() and _has_torch_cuda()):
            self.skipTest("CUDA + PyTorch required")
        import torch

        arch = _active_cuda_arch()
        tc = detect_toolchain(probe_python_pkgs=False)
        if not tc.supports_cuda_arch(arch):
            self.skipTest(f"Active CUDA arch {arch} not supported by nvcc")

        B, H, Hkv, N, M, D = 1, 4, 2, 256, 256, 64
        torch.manual_seed(42)
        Q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
        K = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16)
        V = torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.bfloat16)
        hs = torch.full((H,), 1.0 / math.sqrt(D), device="cuda", dtype=torch.float32)

        def _make_spec(name: str, pred: str) -> str:
            return f"""
bean {name}(
    Q: bf16[B, H, N, D], K: bf16[B, H_kv, M, D], V: bf16[B, H_kv, M, D],
    head_scale: f32[H], gqa_groups: i32, sinks: i32, window: i32
) -> (O: bf16[B, H, N, D], LSE: f32[B, H, N]) {{
  par b in 0..B {{ par h in 0..H {{ par q in 0..N {{
    let kv_h = clamp_idx(floordiv(h, gqa_groups), H_kv)
    let hs = head_scale[h]
    let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {{
      let s = contract(Q[b, h, q, :], K[b, kv_h, kv, :]^T) * hs
      let s_m = mask({pred}, s, absent)
      (lift_lse(s_m), V[b, kv_h, kv, :])
    }}
    LSE[b, h, q] := m + log(l)
    par d in 0..D {{ O[b, h, q, d] := O_vec[d] / l }}
  }} }} }}
}}
"""

        # Dense masked attention reference (non-skippable predicate via extra runtime guard `always_zero == 0 && ...`)
        # compared alongside exact FP64 PyTorch reference.
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            dense_prog = parse_bean_source(
                _make_spec("k_dense_ref", "kv < sinks || (kv >= q - window && kv <= q)").replace(
                    "sinks: i32, window: i32", "sinks: i32, window: i32"
                )
            )
            dense_tp = typecheck_program(dense_prog)
            dense_sch = derive_schedule_schema(dense_tp, "cuda")
            ds = dense_sch.unpack(dense_sch.default_vector())
            ds.update({
                "p0.tile_q": 64, "f0.tile_chunk": 32, "f0.mma_mode": "tc_mma",
                "f0.smem_prec": "native", "f0.q_resident": "per_kv", "f0.head_dim_tile": 64,
                "f0.math_mode": "fast",
            })
            dq = dense_sch.pack(ds)
            dkm = lower_typed_program(dense_tp, "cuda", dense_sch.unpack(dq), dq)
            dcu = emit_cuda(dkm, "k_dense_ref")
            dgx, dgy, dgz = dkm.launch.grid_expr
            dbx, dby, dbz = dkm.launch.block_dims
            dsmem = dkm.launch.dynamic_smem_bytes
            dwrap = dcu + f"""
extern "C" int launch_dense(
    const unsigned short* Q, const unsigned short* K, const unsigned short* V,
    const float* head_scale, int gqa_groups, int sinks, int window,
    unsigned short* O, float* LSE,
    int B, int H, int N, int D, int H_kv, int M) {{
  dim3 grid({dgx}, {dgy}, {dgz});
  dim3 block({dbx}, {dby}, {dbz});
  if ({dsmem} > 48 * 1024) cudaFuncSetAttribute(k_dense_ref, cudaFuncAttributeMaxDynamicSharedMemorySize, {dsmem});
  k_dense_ref<<<grid, block, {dsmem}>>>(Q, K, V, head_scale, gqa_groups, sinks, window, O, LSE, B, H, N, D, H_kv, M);
  return (int)cudaGetLastError();
}}
"""
            dso, _ = _compile_cuda_so(dwrap, arch, tdp, "dense_ref")
            dlib = ctypes.CDLL(str(dso))
            dlib.launch_dense.restype = ctypes.c_int
            dlib.launch_dense.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*3 + [ctypes.c_void_p]*2 + [ctypes.c_int]*6
            dense_outs = {}
            for sinks in (0, 4):
                Od = torch.full_like(Q, -99.0)
                LSEd = torch.full((B, H, N), -99.0, device="cuda", dtype=torch.float32)
                self.assertEqual(
                    dlib.launch_dense(Q.data_ptr(), K.data_ptr(), V.data_ptr(), hs.data_ptr(), H // Hkv, sinks, 64, Od.data_ptr(), LSEd.data_ptr(), B, H, N, D, Hkv, M),
                    0,
                )
                torch.cuda.synchronize()
                dense_outs[sinks] = (Od, LSEd)

            variant_specs = []
            for order_name, pred in (
                ("sinks_first", "kv < sinks || (kv >= q - window && kv <= q)"),
                ("window_first", "(kv >= q - window && kv <= q) || kv < sinks"),
            ):
                prog = parse_bean_source(_make_spec(f"k_{order_name}", pred))
                tp = typecheck_program(prog)
                sch = derive_schedule_schema(tp, "cuda")
                for q_res, kv_modes in (("reg", ("sync_2slab", "pipe_3slab", "dbl_4slab")), ("smem", ("pipe_3slab",))):
                    for kv_mode in kv_modes:
                        s = sch.unpack(sch.default_vector())
                        s.update({
                            "p0.tile_q": 64, "f0.tile_chunk": 32, "f0.mma_mode": "tc_mma",
                            "f0.smem_prec": "native", "f0.q_resident": q_res, "f0.head_dim_tile": 64,
                            "f0.math_mode": "fast", "p0.cta_order": "gqa_swizzle",
                            "f0.kv_buf_mode": kv_mode, "f0.pipe_stages": (1 if kv_mode == "sync_2slab" else 2),
                        })
                        qvec = sch.pack(s)
                        km = lower_typed_program(tp, "cuda", sch.unpack(qvec), qvec)
                        kname = f"k_{order_name}_{q_res}_{kv_mode}"
                        cu = emit_cuda(km, kname)
                        # Confirm disjoint IntervalSkip actually emitted 2 segments!
                        self.assertIn("_bseg_lo_0", cu)
                        self.assertIn("_bseg_lo_1", cu)
                        gx, gy, gz = km.launch.grid_expr
                        bx, by, bz = km.launch.block_dims
                        smem = km.launch.dynamic_smem_bytes
                        wrap = cu + f"""
extern "C" int launch_{kname}(
    const unsigned short* Q, const unsigned short* K, const unsigned short* V,
    const float* head_scale, int gqa_groups, int sinks, int window,
    unsigned short* O, float* LSE,
    int B, int H, int N, int D, int H_kv, int M) {{
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  if ({smem} > 48 * 1024) cudaFuncSetAttribute({kname}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});
  {kname}<<<grid, block, {smem}>>>(Q, K, V, head_scale, gqa_groups, sinks, window, O, LSE, B, H, N, D, H_kv, M);
  return (int)cudaGetLastError();
}}
"""
                        variant_specs.append((order_name, q_res, kv_mode, kname, wrap))

            # Compile all 8 disjoint-skip variants in parallel, then run sequentially on GPU
            compiled_vars = map_parallel(
                lambda item: _compile_cuda_so(item[4], arch, tdp, item[3])[0],
                variant_specs,
            )
            for (order_name, q_res, kv_mode, kname, _), so_p in zip(variant_specs, compiled_vars):
                with self.subTest(order=order_name, q_res=q_res, kv_mode=kv_mode):
                    lib = ctypes.CDLL(str(so_p))
                    fn = getattr(lib, f"launch_{kname}")
                    fn.restype = ctypes.c_int
                    fn.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*3 + [ctypes.c_void_p]*2 + [ctypes.c_int]*6
                    for sinks in (0, 4):
                        O = torch.full_like(Q, -99.0)
                        LSE = torch.full((B, H, N), -99.0, device="cuda", dtype=torch.float32)
                        self.assertEqual(
                            fn(Q.data_ptr(), K.data_ptr(), V.data_ptr(), hs.data_ptr(), H // Hkv, sinks, 64, O.data_ptr(), LSE.data_ptr(), B, H, N, D, Hkv, M),
                            0,
                        )
                        torch.cuda.synchronize()
                        Ke = K.repeat_interleave(H // Hkv, dim=1).double()
                        Ve = V.repeat_interleave(H // Hkv, dim=1).double()
                        raw = torch.matmul(Q.double(), Ke.transpose(-1, -2)) * hs.double().view(1, H, 1, 1)
                        qi = torch.arange(N, device="cuda")[:, None]
                        ki = torch.arange(M, device="cuda")[None, :]
                        act = (ki < sinks) | ((ki >= qi - 64) & (ki <= qi))
                        sc_t = raw.masked_fill(~act, float("-inf"))
                        ref_o = torch.matmul(torch.softmax(sc_t, dim=-1), Ve).float()
                        ref_lse = torch.logsumexp(sc_t, dim=-1).float()
                        err_lo = (O[:, :, :128, :].float() - ref_o[:, :, :128, :]).abs().max().item()
                        err_hi = (O[:, :, 128:, :].float() - ref_o[:, :, 128:, :]).abs().max().item()
                        lse_err = (LSE - ref_lse).abs().max().item()
                        Od, LSEd = dense_outs[sinks]
                        dense_diff = (O.float() - Od.float()).abs().max().item()
                        dense_lse_diff = (LSE - LSEd).abs().max().item()
                        self.assertLess(err_lo, 0.015, f"{kname} sinks={sinks} q<128 O err={err_lo}")
                        self.assertLess(err_hi, 0.015, f"{kname} sinks={sinks} q>=128 O err={err_hi}")
                        self.assertLess(lse_err, 0.015, f"{kname} sinks={sinks} LSE err={lse_err}")
                        self.assertLess(dense_diff, 0.015, f"{kname} sinks={sinks} vs dense O diff={dense_diff}")
                        self.assertLess(dense_lse_diff, 0.015, f"{kname} sinks={sinks} vs dense LSE diff={dense_lse_diff}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
