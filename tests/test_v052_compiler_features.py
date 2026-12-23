#!/usr/bin/env python3
"""Bean v0.5.2 Compiler Features — Differential, Structural, Evolutionary & Lean Regression Suite.

Covers all 6 v0.5.2 deliverables:
  1. .gbean v2 constant-pool evolution (int_const_pool + multi-scale log/additive const_pool)
     and optional operand_views / sparse_24 ISA families with lossless round-trip & total decoding.
  2. Hoisted output-tile IfStmt skipping (affine + CTA ballot) and explicit sub-K SliceRange /
     mask(..., absent) K-tile skipping in _lower_par2d (CPU == bean_interp == CUDA + IntervalSkip.lean).
  3. Mixed-dtype / mixed-K multi-contract (i8 IMMA.16832 + bf16 HMMA.16816, f8e4m3 QMMA.16832 + f16 HMMA)
     with sequential dynamic SMEM reuse, plus k_gather (sIdx_k) into swizzled SMEM + mma.sync.
  4. AST-explicit global->SMEM operand view fusion (explicit f8e4m3/i8 casts, strided linear K-folds,
     1xBK block_scale MMA promotion, auto-disabled cp.async, ResourceEstimate ALU/reg accounting) and
     strict @cuda schedule semantic invariance.
  5. Explicit 2:4 structured-sparse contraction primitive contract_sp24(A_nz, A_meta_u32, B) across
     bf16/f16/i8/f8e4m3 (native mma.sp::ordered_metadata.sync.aligned on sm_80+/sm_89+, portable
     fallback on CPU & <sm_80, bit-exact bean_interp, Lean Sparse24.lean proofs).
  6. Zero ML pruning/quantisation heuristics in src/ and optimize_program/format_bean round-trip.
"""

from __future__ import annotations

import ctypes
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import (
    BlockScaleExpr,
    ContractSp24Expr,
    SliceRange,
    parse_bean_source,
)
from bean_emit import emit_cpu, emit_cuda
from bean_gbean import format_bean
from bean_gbean_v2 import (
    DictMutationConfig,
    ISADictionary,
    decode_gbean_v2,
    encode_bean_to_gbean_v2,
    mutate_int_const_pool,
    mutate_v2_genome,
    mutate_v2_genome_full,
)
from bean_hw import estimate_kernel_resources
from bean_interp import (
    bf16_u16_to_f32,
    f16_u16_to_f32,
    f32_to_bf16_u16,
    f32_to_f16_u16,
    f32_to_f8e4m3_u8,
    f8e4m3_u8_to_f32,
    interpret_bean,
)
from bean_interval import analyze_par2d_if_tile_skip
from bean_lower import lower_typed_program
from bean_opt import optimize_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


def _has_gpp() -> bool:
    return shutil.which("g++") is not None


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _detect_cuda_cc() -> Optional[int]:
    if not _has_nvcc():
        return None
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        first = out.splitlines()[0].strip()
        maj, minor = first.split(".")
        return int(maj) * 10 + int(minor)
    except Exception:
        return None


def _nvcc_supports_arch(arch: str) -> bool:
    if not _has_nvcc():
        return False
    with tempfile.TemporaryDirectory(prefix="bean_arch_chk_") as td:
        cu = Path(td) / "probe.cu"
        cu.write_text("__global__ void _p(int *x){ if(threadIdx.x==0) x[0]=1; }\n", encoding="utf-8")
        r = subprocess.run(
            ["nvcc", f"-arch={arch}", "-cubin", str(cu), "-o", str(Path(td) / "probe.cubin")],
            capture_output=True,
            text=True,
        )
        return r.returncode == 0


def _quantize_input_arr(arr: np.ndarray, dtype: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (raw_c_buffer, f64_semantic_values_for_interp) using pure stdlib/numpy."""
    flat = np.asarray(arr).reshape(-1)
    if dtype == "bf16":
        u16 = np.array([f32_to_bf16_u16(float(x)) for x in flat], dtype=np.uint16).reshape(arr.shape)
        f32 = np.array([bf16_u16_to_f32(int(u)) for u in u16.reshape(-1)], dtype=np.float32).reshape(arr.shape)
        return np.ascontiguousarray(u16), f32
    if dtype == "f16":
        u16 = np.array([f32_to_f16_u16(float(x)) for x in flat], dtype=np.uint16).reshape(arr.shape)
        f32 = np.array([f16_u16_to_f32(int(u)) for u in u16.reshape(-1)], dtype=np.float32).reshape(arr.shape)
        return np.ascontiguousarray(u16), f32
    if dtype == "f8e4m3":
        u8 = np.array([f32_to_f8e4m3_u8(float(x)) for x in flat], dtype=np.uint8).reshape(arr.shape)
        f32 = np.array([f8e4m3_u8_to_f32(int(u)) for u in u8.reshape(-1)], dtype=np.float32).reshape(arr.shape)
        return np.ascontiguousarray(u8), f32
    if dtype == "i8":
        a = np.ascontiguousarray(arr, dtype=np.int8)
        return a, a.astype(np.int32)
    if dtype == "i32":
        a = np.ascontiguousarray(arr, dtype=np.int32)
        return a, a
    if dtype == "u32":
        a = np.ascontiguousarray(arr, dtype=np.uint32)
        return a, a
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return a, a


def _c_type(dt: str) -> str:
    return {
        "f32": "float",
        "f16": "unsigned short",
        "bf16": "unsigned short",
        "f8e4m3": "unsigned char",
        "f8e5m2": "unsigned char",
        "i8": "signed char",
        "i32": "int",
        "u32": "unsigned int",
    }[dt]


def _make_sp24_meta(M: int, K: int, rng: np.random.Generator) -> np.ndarray:
    G = K // 4
    nwords = K // 32
    meta = np.zeros((M, nwords), dtype=np.uint32)
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for r in range(M):
        for g in range(G):
            i0, i1 = pairs[int(rng.integers(0, len(pairs)))]
            w = g // 8
            sh = (g % 8) * 4
            meta[r, w] |= np.uint32((i0 & 3) | ((i1 & 3) << 2)) << np.uint32(sh)
    return meta


def _run_differential(
    testcase: unittest.TestCase,
    name: str,
    src: str,
    inputs_np: Dict[str, np.ndarray],
    dims: Dict[str, int],
    *,
    sched_overrides: Optional[Dict[str, Any]] = None,
    atol: float = 5e-2,
    rtol: float = 2e-2,
    check_cu: Optional[Callable[[str, Any, Any], None]] = None,
    also_cubin_arch: Optional[str] = None,
) -> Tuple[Dict[str, np.ndarray], str, Any]:
    """Run bean_interp, compiled CPU C++, and (when GPU is available) compiled CUDA differential checks."""
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)

    raw_inputs: Dict[str, np.ndarray] = {}
    interp_inputs: Dict[str, List[Any]] = {}
    for p in tp.program.inputs:
        raw, sem = _quantize_input_arr(inputs_np[p.name], p.dtype)
        raw_inputs[p.name] = raw
        interp_inputs[p.name] = sem.reshape(-1).tolist()

    out_interp_raw = interpret_bean(tp, interp_inputs, dims)
    out_interp: Dict[str, np.ndarray] = {}
    for p in tp.program.outputs:
        sh = tuple(dims[d] if isinstance(d, str) else int(d) for d in p.shape)
        out_interp[p.name] = np.asarray(out_interp_raw[p.name], dtype=np.float64).reshape(sh)

    c_params = (
        ", ".join(f"const {_c_type(p.dtype)}* {p.name}" for p in tp.program.inputs)
        + ", "
        + ", ".join(f"{_c_type(p.dtype)}* {p.name}" for p in tp.program.outputs)
        + "".join(f", int {d}" for d in tp.dims)
    )
    c_args = ", ".join([p.name for p in tp.program.inputs] + [p.name for p in tp.program.outputs] + list(tp.dims))

    with tempfile.TemporaryDirectory(prefix=f"bean_v052_{name}_") as td:
        # 1. CPU C++ execution
        if _has_gpp():
            sc_cpu = derive_schedule_schema(tp, target="cpu")
            q_cpu = sc_cpu.default_vector()
            km_cpu = lower_typed_program(tp, target="cpu", sched=sc_cpu.unpack(q_cpu), q_vec=q_cpu)
            cpp_src = emit_cpu(km_cpu, name)
            cpp_path = os.path.join(td, f"{name}_cpu.cpp")
            so_cpu = os.path.join(td, f"{name}_cpu.so")
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(cpp_src + f'\nextern "C" void run_{name}({c_params}) {{ {name}({c_args}); }}\n')
            r_gpp = subprocess.run(
                ["g++", "-O2", "-shared", "-fPIC", cpp_path, "-o", so_cpu],
                capture_output=True,
                text=True,
            )
            testcase.assertEqual(r_gpp.returncode, 0, f"g++ failed for {name}: {r_gpp.stderr[:1500]}")
            lib_cpu = ctypes.CDLL(so_cpu)
            fn_cpu = getattr(lib_cpu, f"run_{name}")
            fn_cpu.argtypes = (
                [ctypes.c_void_p] * (len(tp.program.inputs) + len(tp.program.outputs))
                + [ctypes.c_int] * len(tp.dims)
            )
            keep: List[Any] = []
            ptrs: List[Any] = []
            for p in tp.program.inputs:
                buf = raw_inputs[p.name]
                keep.append(buf)
                ptrs.append(buf.ctypes.data_as(ctypes.c_void_p))
            out_cpu: Dict[str, np.ndarray] = {}
            for p in tp.program.outputs:
                sh = tuple(dims[d] if isinstance(d, str) else int(d) for d in p.shape)
                dt_np = np.int32 if p.dtype == "i32" else (np.uint32 if p.dtype == "u32" else np.float32)
                buf = np.zeros(sh, dtype=dt_np)
                out_cpu[p.name] = buf
                keep.append(buf)
                ptrs.append(buf.ctypes.data_as(ctypes.c_void_p))
            for d in tp.dims:
                ptrs.append(int(dims[d]))
            fn_cpu(*ptrs)
            for p in tp.program.outputs:
                np.testing.assert_allclose(
                    out_cpu[p.name].astype(np.float64),
                    out_interp[p.name],
                    atol=atol,
                    rtol=rtol,
                    err_msg=f"CPU vs bean_interp mismatch in {name}:{p.name}",
                )

        # 2. CUDA lowering + codegen check (+ optional sm_89 cubin + live GPU execution)
        sc_cu = derive_schedule_schema(tp, target="cuda")
        cfg_cu = sc_cu.unpack(sc_cu.default_vector())
        if sched_overrides:
            for k, v in sched_overrides.items():
                if k in cfg_cu:
                    cfg_cu[k] = v
        q_cu = sc_cu.pack(cfg_cu)
        km_cu = lower_typed_program(tp, target="cuda", sched=cfg_cu, q_vec=q_cu)
        cu_src = emit_cuda(km_cu, name)
        kbody = cu_src[cu_src.find("__global__"):]
        if check_cu is not None:
            check_cu(kbody, km_cu, tp)

        gx, gy, gz = km_cu.launch.grid_expr
        bx, by, bz = km_cu.launch.block_dims
        smem_b = km_cu.launch.dynamic_smem_bytes

        if also_cubin_arch and _nvcc_supports_arch(also_cubin_arch):
            cu_cubin_src = os.path.join(td, f"{name}_cubin.cu")
            cubin_out = os.path.join(td, f"{name}_{also_cubin_arch}.cubin")
            with open(cu_cubin_src, "w", encoding="utf-8") as f:
                f.write(cu_src)
            r_cb = subprocess.run(
                ["nvcc", "-O2", f"-arch={also_cubin_arch}", "-cubin", cu_cubin_src, "-o", cubin_out],
                capture_output=True,
                text=True,
            )
            testcase.assertEqual(
                r_cb.returncode,
                0,
                f"nvcc {also_cubin_arch} cubin compile failed for {name}: {r_cb.stderr[:1500]}",
            )

        cc = _detect_cuda_cc()
        if cc is not None:
            arch_flag = f"sm_{cc}"
            if _nvcc_supports_arch(arch_flag):
                d_allocs: List[str] = []
                h2ds: List[str] = []
                d2hs: List[str] = []
                frees: List[str] = []
                k_args: List[str] = []
                for p in tp.program.inputs:
                    ct = _c_type(p.dtype)
                    nbytes = raw_inputs[p.name].nbytes
                    d_allocs.append(f"{ct}* d_{p.name}; cudaMalloc(&d_{p.name}, {nbytes});")
                    h2ds.append(f"cudaMemcpy(d_{p.name}, {p.name}, {nbytes}, cudaMemcpyHostToDevice);")
                    frees.append(f"cudaFree(d_{p.name});")
                    k_args.append(f"d_{p.name}")
                for p in tp.program.outputs:
                    ct = _c_type(p.dtype)
                    sh = tuple(dims[d] if isinstance(d, str) else int(d) for d in p.shape)
                    nbytes = int(np.prod(sh)) * 4
                    d_allocs.append(
                        f"{ct}* d_{p.name}; cudaMalloc(&d_{p.name}, {nbytes}); cudaMemset(d_{p.name}, 0, {nbytes});"
                    )
                    d2hs.append(f"cudaMemcpy({p.name}, d_{p.name}, {nbytes}, cudaMemcpyDeviceToHost);")
                    frees.append(f"cudaFree(d_{p.name});")
                    k_args.append(f"d_{p.name}")
                for d in tp.dims:
                    k_args.append(d)
                wrap_cu = f'''
extern "C" int run_{name}_cuda({c_params}) {{
  {" ".join(d_allocs)}
  {" ".join(h2ds)}
  dim3 grid((unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}));
  dim3 block({bx}, {by}, {bz});
  size_t smem = (size_t)({smem_b});
  if (smem > 49152) cudaFuncSetAttribute({name}, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  {name}<<<grid, block, smem>>>({", ".join(k_args)});
  cudaError_t err = cudaDeviceSynchronize();
  {" ".join(d2hs)}
  {" ".join(frees)}
  return (int)err;
}}
'''
                cu_path = os.path.join(td, f"{name}.cu")
                so_cu = os.path.join(td, f"{name}_cu.so")
                with open(cu_path, "w", encoding="utf-8") as f:
                    f.write(cu_src + wrap_cu)
                r_nv = subprocess.run(
                    ["nvcc", "-O2", f"-arch={arch_flag}", "-shared", "-Xcompiler", "-fPIC", cu_path, "-o", so_cu],
                    capture_output=True,
                    text=True,
                )
                testcase.assertEqual(r_nv.returncode, 0, f"nvcc {arch_flag} failed for {name}: {r_nv.stderr[:1500]}")
                lib_cu = ctypes.CDLL(so_cu)
                fn_cu = getattr(lib_cu, f"run_{name}_cuda")
                fn_cu.restype = ctypes.c_int
                fn_cu.argtypes = (
                    [ctypes.c_void_p] * (len(tp.program.inputs) + len(tp.program.outputs))
                    + [ctypes.c_int] * len(tp.dims)
                )
                keep_g: List[Any] = []
                ptrs_g: List[Any] = []
                for p in tp.program.inputs:
                    buf = raw_inputs[p.name]
                    keep_g.append(buf)
                    ptrs_g.append(buf.ctypes.data_as(ctypes.c_void_p))
                out_gpu: Dict[str, np.ndarray] = {}
                for p in tp.program.outputs:
                    sh = tuple(dims[d] if isinstance(d, str) else int(d) for d in p.shape)
                    dt_np = np.int32 if p.dtype == "i32" else (np.uint32 if p.dtype == "u32" else np.float32)
                    buf = np.zeros(sh, dtype=dt_np)
                    out_gpu[p.name] = buf
                    keep_g.append(buf)
                    ptrs_g.append(buf.ctypes.data_as(ctypes.c_void_p))
                for d in tp.dims:
                    ptrs_g.append(int(dims[d]))
                rc = fn_cu(*ptrs_g)
                testcase.assertEqual(rc, 0, f"CUDA kernel {name} returned error {rc}")
                for p in tp.program.outputs:
                    np.testing.assert_allclose(
                        out_gpu[p.name].astype(np.float64),
                        out_interp[p.name],
                        atol=atol,
                        rtol=rtol,
                        err_msg=f"CUDA ({arch_flag}) vs bean_interp mismatch in {name}:{p.name}",
                    )
        return out_interp, kbody, km_cu


class TestBeanV052CompilerFeatures(unittest.TestCase):
    # =========================================================================
    # Item 1: .gbean v2 Constant Pool Evolution & Optional ISA Families
    # =========================================================================

    def test_1_gbean_v2_const_pool_and_int_const_evolution(self) -> None:
        cfg = DictMutationConfig()
        self.assertGreater(cfg.p_int_const_mut, 0.0)
        self.assertGreater(cfg.const_log_sigma, 0.0)
        self.assertGreater(cfg.p_const_log_scale, 0.0)

        rng = random.Random(12345)
        # Anchor preservation for 0 and 1, non-trivial evolution of higher indices
        base_ic = [0, 1, 4, 16, 32, 64]
        mutated_seen = False
        cur_ic = list(base_ic)
        for _ in range(80):
            cur_ic = mutate_int_const_pool(cur_ic, rng=rng)
            self.assertEqual(cur_ic[0], 0, "int_const_pool[0] anchor 0 must be preserved")
            self.assertEqual(cur_ic[1], 1, "int_const_pool[1] anchor 1 must be preserved")
            if cur_ic != base_ic:
                mutated_seen = True
        self.assertTrue(mutated_seen, "int_const_pool should mutate indices >= 2")

        # Multi-scale const_pool evolution: small constant 1e-5 stays in smooth log-neighborhood
        src = "bean eps_probe(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] + 0.00001 } }"
        prog = parse_bean_source(src)
        enc = encode_bean_to_gbean_v2(prog)
        small_idx = [i for i, v in enumerate(enc["const_pool"]) if abs(v - 1e-5) < 1e-9]
        self.assertTrue(len(small_idx) >= 1)
        si = small_idx[0]

        log_cfg = DictMutationConfig(
            allow_dict_mutation=False,
            dataflow_aware=False,
            p_const_mut=1.0,
            p_int_const_mut=1.0,
            p_const_log_scale=1.0,
            const_log_sigma=0.20,
        )
        # 3-tuple backward compatibility: (genes, isa_dict, const_pool)
        b3, d3, cp3 = mutate_v2_genome(
            enc["genes"], enc["isa_dict"], enc["const_pool"], random.Random(7), cfg=log_cfg
        )
        self.assertIsInstance(b3, list)
        self.assertGreater(abs(cp3[si]), 1e-7)
        self.assertLess(abs(cp3[si]), 1e-3, f"Small constant 1e-5 blew up under log perturbation: {cp3[si]}")

        # 4-tuple opt-in int_const_pool mutation + mutate_v2_genome_full
        b4, d4, cp4, ic4 = mutate_v2_genome(
            enc["genes"], enc["isa_dict"], enc["const_pool"], random.Random(9), cfg=log_cfg, int_const_pool=[0, 1, 8, 32]
        )
        self.assertEqual(ic4[0], 0)
        self.assertEqual(ic4[1], 1)
        bf, df, cpf, icf = mutate_v2_genome_full(
            enc["genes"], enc["isa_dict"], enc["const_pool"], [0, 1, 8, 32], random.Random(11), cfg=log_cfg
        )
        self.assertEqual(icf[0], 0)
        self.assertEqual(icf[1], 1)

    def test_1b_gbean_v2_optional_isa_families_roundtrip_and_total_decode(self) -> None:
        base_isa = ISADictionary.full_universal()
        ext_isa = ISADictionary.full_universal(include_families=("operand_views", "sparse_24"))
        # Zero bloat on default universal ISA
        base_ops = {e.op_name for e in base_isa.entries.values()}
        ext_ops = {e.op_name for e in ext_isa.entries.values()}
        self.assertNotIn("contract_view", base_ops)
        self.assertNotIn("contract_sp24", base_ops)
        self.assertIn("contract_view", ext_ops)
        self.assertIn("contract_sp24", ext_ops)

        sp24_src = """
        bean sp24_rt(A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)
            }
          }
        }
        """
        view_src = """
        bean view_rt(X: f32[M, K], W: i8[N, K], SA: f32[M, KB], SB: f32[N, KB]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(block_scale(i8(X[m, :]), SA[m, :], 32), block_scale(W[n, :], SB[n, :], 32)^T)
            }
          }
        }
        """
        for s in (sp24_src, view_src):
            p0 = parse_bean_source(s)
            enc = encode_bean_to_gbean_v2(p0)
            p1 = decode_gbean_v2(
                p0.name, p0.inputs, p0.outputs, enc["genes"],
                isa_dict=enc["isa_dict"], const_pool=enc["const_pool"], int_const_pool=enc["int_const_pool"],
            )
            tp0 = typecheck_program(p0)
            tp1 = typecheck_program(p1)
            self.assertEqual(len(tp0.contracts), len(tp1.contracts))

        # 200 random byte sequences decode totally and typecheck cleanly under extended ISA
        rng = random.Random(2026)
        ref_prog = parse_bean_source(sp24_src)
        ref_enc = encode_bean_to_gbean_v2(ref_prog)
        for _ in range(200):
            rgenes = [rng.randrange(256) for _ in range(rng.randint(8, 96))]
            dec = decode_gbean_v2(
                ref_prog.name, ref_prog.inputs, ref_prog.outputs, rgenes,
                isa_dict=ext_isa, const_pool=ref_enc["const_pool"], int_const_pool=ref_enc["int_const_pool"],
            )
            typecheck_program(dec)

    # =========================================================================
    # Item 2: Hoisted Output-Tile & Explicit Sub-K Skipping in _lower_par2d
    # =========================================================================

    def test_2_hoisted_tile_skip_affine_and_ballot(self) -> None:
        rng = np.random.default_rng(101)
        causal_src = """
        bean causal_hoist_gemm(A: bf16[M, K], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              if m >= n {
                Y[m, n] := contract(A[m, :], B[n, :]^T)
              } else {
                Y[m, n] := -1.5
              }
            }
          }
        }
        """
        tp = typecheck_program(parse_bean_source(causal_src))
        p0 = tp.program.body[0]
        p1 = p0.body[0]
        plan = analyze_par2d_if_tile_skip(p1.body[0].cond, p0.var, p1.var, set(tp.dims))
        self.assertIsNotNone(plan)
        self.assertEqual(plan.mode, "affine")
        self.assertEqual(plan.lean_affine_pred, "AffineTilePred.mGeN")

        def _chk_affine(kbody: str, km: Any, _tp: Any) -> None:
            self.assertIn("_cta_tile_active", kbody)
            self.assertIn("mma.sync.aligned", kbody)
            # Ensure _cta_tile_active guard appears BEFORE the K-loop
            self.assertLess(kbody.find("if (_cta_tile_active)"), kbody.find("for (int _ks"))

        _run_differential(
            self,
            "causal_hoist_gemm",
            causal_src,
            {"A": rng.standard_normal((37, 64)), "B": rng.standard_normal((35, 64))},
            {"M": 37, "N": 35, "K": 64},
            check_cu=_chk_affine,
        )

        # Data-dependent block mask -> CTA ballot hoist (__syncthreads_or)
        bm_arr = np.array([[1, 0, 1], [0, 0, 1], [1, 1, 0]], dtype=np.int32)
        ballot_src = """
        bean ballot_hoist_gemm(A: bf16[M, K], B: bf16[N, K], BM: i32[MB, NB]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              if BM[clamp_idx(m / 16, MB), clamp_idx(n / 16, NB)] != 0 {
                Y[m, n] := contract(A[m, :], B[n, :]^T)
              } else {
                Y[m, n] := 0.25
              }
            }
          }
        }
        """

        def _chk_ballot(kbody: str, km: Any, _tp: Any) -> None:
            self.assertIn("_cta_tile_active", kbody)
            self.assertIn("__syncthreads_or", kbody)
            self.assertIn("mma.sync.aligned", kbody)

        _run_differential(
            self,
            "ballot_hoist_gemm",
            ballot_src,
            {"A": rng.standard_normal((40, 32)), "B": rng.standard_normal((42, 32)), "BM": bm_arr},
            {"M": 40, "N": 42, "K": 32, "MB": 3, "NB": 3},
            check_cu=_chk_ballot,
        )

    def test_2b_explicit_subk_slice_and_kmask_skip(self) -> None:
        rng = np.random.default_rng(102)
        subk_src = """
        bean subk_strided_gemm(A: bf16[M, K], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(A[m, 4..60:2], B[n, 4..60:2]^T)
            }
          }
        }
        """
        _run_differential(
            self,
            "subk_strided_gemm",
            subk_src,
            {"A": rng.standard_normal((33, 64)), "B": rng.standard_normal((31, 64))},
            {"M": 33, "N": 31, "K": 64},
            check_cu=lambda kb, km, tp: self.assertIn("mma.sync.aligned", kb),
        )

        km_arr = np.zeros(64, dtype=np.int32)
        km_arr[32:64] = 1
        km_arr[35] = 0
        kmask_src = """
        bean kmask_skip_gemm(A: bf16[M, K], B: bf16[N, K], KM: i32[K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(mask(KM[:] != 0, A[m, :], absent), B[n, :]^T)
            }
          }
        }
        """
        _run_differential(
            self,
            "kmask_skip_gemm",
            kmask_src,
            {"A": rng.standard_normal((32, 64)), "B": rng.standard_normal((32, 64)), "KM": km_arr},
            {"M": 32, "N": 32, "K": 64},
            check_cu=lambda kb, km, tp: (
                self.assertIn("__syncthreads_or", kb),
                self.assertIn("mma.sync.aligned", kb),
            ),
        )

    # =========================================================================
    # Item 3: Mixed-Dtype / Mixed-K Multi-Contract & k_gather
    # =========================================================================

    def test_3_mixed_dtype_mixed_k_multi_contract_and_smem_reuse(self) -> None:
        rng = np.random.default_rng(103)
        mixed_src = """
        bean mixed_imma_hmma(Aq: i8[M, K], Bq: i8[N, K], Ah: bf16[M, R], Bh: bf16[N, R]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              let c_i = contract(Aq[m, :], Bq[n, :]^T)
              let c_h = contract(Ah[m, :], Bh[n, :]^T)
              Y[m, n] := c_i * 0.01 + c_h
            }
          }
        }
        """

        def _chk_mixed(kb: str, km: Any, _tp: Any) -> None:
            self.assertIn("m16n8k32.row.col.s32.s8.s8.s32", kb)
            self.assertIn("m16n8k16.row.col.f32.bf16.bf16.f32", kb)
            # Sequential dynamic SMEM reuse: both sA_c0 and sA_c1 start at raw offset + 0!
            self.assertIn("sA_c0 = reinterpret_cast", kb)
            self.assertIn("sA_c1 = reinterpret_cast", kb)
            self.assertIn("(__bean_dyn_smem_raw + 0)", kb)

        _run_differential(
            self,
            "mixed_imma_hmma",
            mixed_src,
            {
                "Aq": rng.integers(-8, 9, size=(35, 64), dtype=np.int8),
                "Bq": rng.integers(-8, 9, size=(33, 64), dtype=np.int8),
                "Ah": rng.standard_normal((35, 32)),
                "Bh": rng.standard_normal((33, 32)),
            },
            {"M": 35, "N": 33, "K": 64, "R": 32},
            check_cu=_chk_mixed,
        )

        # Mixed f8e4m3 QMMA.16832 + f16 HMMA.16816 (+ sm_89 cubin cross-compile)
        qmma_src = """
        bean mixed_qmma_hmma(Aq: f8e4m3[M, K], Bq: f8e4m3[N, K], Ah: f16[M, R], Bh: f16[N, R]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              let c_q = contract(Aq[m, :], Bq[n, :]^T)
              let c_h = contract(Ah[m, :], Bh[n, :]^T)
              Y[m, n] := c_q + c_h
            }
          }
        }
        """
        _run_differential(
            self,
            "mixed_qmma_hmma",
            qmma_src,
            {
                "Aq": rng.uniform(-2.0, 2.0, size=(32, 64)).astype(np.float32),
                "Bq": rng.uniform(-2.0, 2.0, size=(32, 64)).astype(np.float32),
                "Ah": rng.standard_normal((32, 32)),
                "Bh": rng.standard_normal((32, 32)),
            },
            {"M": 32, "N": 32, "K": 64, "R": 32},
            check_cu=lambda kb, km, tp: (
                self.assertIn("m16n8k32.row.col.f32.e4m3.e4m3.f32", kb),
                self.assertIn("m16n8k16.row.col.f32.f16.f16.f32", kb),
            ),
            also_cubin_arch="sm_89",
        )

    def test_3b_kgather_smem_tc_mma(self) -> None:
        rng = np.random.default_rng(104)
        kidx = rng.integers(0, 64, size=(48,), dtype=np.int32)
        kg_src = """
        bean kgather_tc_gemm(A: bf16[M, KS], B: bf16[N, K], KIdx: i32[K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(A[m, clamp_idx(KIdx[:], KS)], B[n, :]^T)
            }
          }
        }
        """
        _run_differential(
            self,
            "kgather_tc_gemm",
            kg_src,
            {"A": rng.standard_normal((33, 64)), "B": rng.standard_normal((31, 48)), "KIdx": kidx},
            {"M": 33, "N": 31, "KS": 64, "K": 48},
            check_cu=lambda kb, km, tp: (
                self.assertIn("sIdx_k", kb),
                self.assertIn("mma.sync.aligned", kb),
            ),
        )

    # =========================================================================
    # Item 4: AST-Explicit Global->SMEM Operand View Fusion & Schedule Invariance
    # =========================================================================

    def test_4_operand_view_fusion_block_scale_and_fp8_linear(self) -> None:
        rng = np.random.default_rng(105)
        blk_src = """
        bean fused_view_blkscale(X: f32[M, K], W: i8[N, K], SA: f32[M, KB], SB: f32[N, KB]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(block_scale(i8(X[m, :]), SA[m, :], 32), block_scale(W[n, :], SB[n, :], 32)^T)
            }
          }
        }
        """

        def _chk_blk(kb: str, km: Any, _tp: Any) -> None:
            self.assertIn("m16n8k32.row.col.s32.s8.s8.s32", kb)
            self.assertNotIn("cp_async", kb)
            self.assertNotIn("cp.async", kb)
            re = estimate_kernel_resources(km)
            self.assertGreater(re.est_alu_ops_per_tile, 0)

        _run_differential(
            self,
            "fused_view_blkscale",
            blk_src,
            {
                "X": rng.uniform(-10.0, 10.0, size=(33, 64)).astype(np.float32),
                "W": rng.integers(-8, 9, size=(31, 64), dtype=np.int8),
                "SA": rng.uniform(0.1, 1.5, size=(33, 2)).astype(np.float32),
                "SB": rng.uniform(0.1, 1.5, size=(31, 2)).astype(np.float32),
            },
            {"M": 33, "N": 31, "K": 64, "KB": 2},
            check_cu=_chk_blk,
        )

        fp8_lin_src = """
        bean fused_view_fp8_linear(X: f32[M, K], W: f8e4m3[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(f8e4m3(X[m, 0..K:2] * 0.5 + 0.25), W[n, 0..K:2]^T)
            }
          }
        }
        """
        _run_differential(
            self,
            "fused_view_fp8_linear",
            fp8_lin_src,
            {
                "X": rng.uniform(-3.0, 3.0, size=(32, 64)).astype(np.float32),
                "W": rng.uniform(-2.0, 2.0, size=(32, 64)).astype(np.float32),
            },
            {"M": 32, "N": 32, "K": 64},
            check_cu=lambda kb, km, tp: (
                self.assertIn("e4m3", kb),
                self.assertNotIn("cp_async", kb),
                self.assertGreater(estimate_kernel_resources(km).est_alu_ops_per_tile, 0),
            ),
            also_cubin_arch="sm_89",
        )

    def test_4b_cuda_schedule_semantic_invariance(self) -> None:
        """Varying @cuda schedules (mma_mode, tile_m/n/k, smem_prec) never introduces lossy approximations."""
        rng = np.random.default_rng(106)
        src = """
        bean inv_gemm(A: bf16[M, K], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(A[m, :], B[n, :]^T)
            }
          }
        }
        """
        inputs = {"A": rng.standard_normal((35, 64)), "B": rng.standard_normal((33, 64))}
        dims = {"M": 35, "N": 33, "K": 64}
        for idx, ov in enumerate([
            {"c0.mma_mode": "fma", "p0.tile_m": 16, "p1.tile_n": 16, "c0.tile_k": 16},
            {"c0.mma_mode": "tc_mma", "p0.tile_m": 16, "p1.tile_n": 16, "c0.tile_k": 32, "c0.smem_prec": "f32"},
            {"c0.mma_mode": "tc_mma", "p0.tile_m": 32, "p1.tile_n": 32, "c0.tile_k": 32, "c0.smem_prec": "native"},
        ]):
            _run_differential(
                self,
                f"inv_gemm_s{idx}",
                src,
                inputs,
                dims,
                sched_overrides=ov,
                atol=1e-4,
                rtol=1e-4,
            )

    # =========================================================================
    # Item 5: Explicit 2:4 Structured-Sparse Contraction Primitive (contract_sp24)
    # =========================================================================

    def test_5_contract_sp24_bf16_f16_i8_f8e4m3(self) -> None:
        rng = np.random.default_rng(107)
        M_sp, N_sp, K_sp = 35, 29, 64
        meta_sp = _make_sp24_meta(M_sp, K_sp, rng)

        # bf16
        bf16_src = """
        bean sp24_bf16_gemm(A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)
            }
          }
        }
        """
        _run_differential(
            self,
            "sp24_bf16_gemm",
            bf16_src,
            {"A_nz": rng.standard_normal((M_sp, K_sp // 2)), "A_meta": meta_sp, "B": rng.standard_normal((N_sp, K_sp))},
            {"M": M_sp, "N": N_sp, "K": K_sp, "KH": K_sp // 2, "KM": K_sp // 32},
            check_cu=lambda kb, km, tp: self.assertIn("mma.sp::ordered_metadata.sync.aligned.m16n8k32", kb),
            also_cubin_arch="sm_61",
        )

        # f16
        f16_src = bf16_src.replace("sp24_bf16_gemm", "sp24_f16_gemm").replace("bf16", "f16")
        _run_differential(
            self,
            "sp24_f16_gemm",
            f16_src,
            {"A_nz": rng.standard_normal((M_sp, K_sp // 2)), "A_meta": meta_sp, "B": rng.standard_normal((N_sp, K_sp))},
            {"M": M_sp, "N": N_sp, "K": K_sp, "KH": K_sp // 2, "KM": K_sp // 32},
            check_cu=lambda kb, km, tp: self.assertIn("mma.sp::ordered_metadata.sync.aligned.m16n8k32", kb),
        )

        # i8 exact integer accumulation (0.0 error!)
        i8_src = """
        bean sp24_i8_gemm(A_nz: i8[M, KH], A_meta: u32[M, KM], B: i8[N, K]) -> (Y: i32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)
            }
          }
        }
        """
        _run_differential(
            self,
            "sp24_i8_gemm",
            i8_src,
            {
                "A_nz": rng.integers(-8, 9, size=(M_sp, K_sp // 2), dtype=np.int8),
                "A_meta": meta_sp,
                "B": rng.integers(-8, 9, size=(N_sp, K_sp), dtype=np.int8),
            },
            {"M": M_sp, "N": N_sp, "K": K_sp, "KH": K_sp // 2, "KM": K_sp // 32},
            atol=0.0,
            rtol=0.0,
            check_cu=lambda kb, km, tp: self.assertIn("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", kb),
            also_cubin_arch="sm_61",
        )

        # f8e4m3 (m16n8k64 on sm_89+ + portable fallback on <sm_89)
        f8_src = """
        bean sp24_f8e4m3_gemm(A_nz: f8e4m3[M, KH], A_meta: u32[M, KM], B: f8e4m3[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)
            }
          }
        }
        """
        _run_differential(
            self,
            "sp24_f8e4m3_gemm",
            f8_src,
            {
                "A_nz": rng.uniform(-2.0, 2.0, size=(32, 64)).astype(np.float32),
                "A_meta": _make_sp24_meta(32, 128, rng),
                "B": rng.uniform(-2.0, 2.0, size=(32, 128)).astype(np.float32),
            },
            {"M": 32, "N": 32, "K": 128, "KH": 64, "KM": 4},
            check_cu=lambda kb, km, tp: self.assertIn("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f32.e4m3.e4m3.f32", kb),
            also_cubin_arch="sm_89",
        )

    # =========================================================================
    # Item 6: Optimizer Round-Trip, Lean Files & Zero ML Heuristics Guard
    # =========================================================================

    def test_6_opt_format_roundtrip_and_zero_ml_heuristics(self) -> None:
        specs = [
            """bean o1(A: bf16[M, K], B: bf16[N, K]) -> (Y: f32[M, N]) {
              par m in 0..M { par n in 0..N { Y[m, n] := contract(A[m, 4..60:2], B[n, 4..60:2]^T) } }
            }""",
            """bean o2(X: f32[M, K], W: i8[N, K], SA: f32[M, KB], SB: f32[N, KB]) -> (Y: f32[M, N]) {
              par m in 0..M { par n in 0..N { Y[m, n] := contract(block_scale(i8(X[m, :]), SA[m, :], 32), block_scale(W[n, :], SB[n, :], 32)^T) } }
            }""",
            """bean o3(A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[N, K]) -> (Y: f32[M, N]) {
              par m in 0..M { par n in 0..N { Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T) } }
            }""",
        ]
        for s in specs:
            prog = parse_bean_source(s)
            opt_res = optimize_program(prog)
            txt = format_bean(opt_res.optimized_program)
            tp = typecheck_program(parse_bean_source(txt))
            self.assertEqual(len(tp.contracts), 1)

        # Verify Lean 4 proof modules exist and contain zero sorry/native_decide outside comments
        import re
        for rel in ("lean/Bean/Verified/IntervalSkip.lean", "lean/Bean/Verified/Sparse24.lean"):
            content = (ROOT / rel).read_text(encoding="utf-8")
            stripped = re.sub(r"/-.*?-/", "", content, flags=re.S)
            stripped = re.sub(r"--[^\n]*", "", stripped)
            self.assertIsNone(re.search(r"\bsorry\b", stripped), f"Found sorry in {rel}")
            self.assertIsNone(re.search(r"\bnative_decide\b", stripped), f"Found native_decide in {rel}")
        sp24_lean = (ROOT / "lean/Bean/Verified/Sparse24.lean").read_text(encoding="utf-8")
        self.assertIn("theorem sp24_dot_eq_dense_masked", sp24_lean)
        iv_lean = (ROOT / "lean/Bean/Verified/IntervalSkip.lean").read_text(encoding="utf-8")
        self.assertIn("theorem ctaTileSkip_sound", iv_lean)
        self.assertIn("theorem subKSliceSkip_sound", iv_lean)

        # Zero ML pruning/calibration/SVD heuristics in src/
        forbidden = ("torch.optim", "torch.linalg.svd", "_ste_nm_mask", "_ste_quantize")
        for py_file in sorted((ROOT / "src").glob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            for tok in forbidden:
                self.assertNotIn(tok, text, f"Forbidden ML heuristic token {tok!r} found in {py_file.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
