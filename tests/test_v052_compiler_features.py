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
    f32_to_f8e5m2_u8,
    f8e4m3_u8_to_f32,
    f8e5m2_u8_to_f32,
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
        ccs: List[int] = []
        for line in out.splitlines():
            s = line.strip()
            if "." in s:
                maj, minor = s.split(".", 1)
                ccs.append(int(maj) * 10 + int(minor))
        # CUDA default device ordering (FASTEST_FIRST) puts highest-CC GPU at device 0 (e.g. RTX 3090 sm_86)
        return max(ccs) if ccs else None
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
    if dtype == "f8e5m2":
        u8 = np.array([f32_to_f8e5m2_u8(float(x)) for x in flat], dtype=np.uint8).reshape(arr.shape)
        f32 = np.array([f8e5m2_u8_to_f32(int(u)) for u in u8.reshape(-1)], dtype=np.float32).reshape(arr.shape)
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
                sk_red_km = getattr(km_cu, "splitk_reduce_km", None)
                if sk_red_km is not None:
                    ws_expr = km_cu.splitk_workspace_elems_expr
                    part_name = f"{name}_partial"
                    red_name = f"{name}_reduce"
                    rgx, rgy, rgz = sk_red_km.launch.grid_expr
                    rbx, rby, rbz = sk_red_km.launch.block_dims
                    k_args_ws = (
                        [f"d_{p.name}" for p in tp.program.inputs]
                        + [f"d_{p.name}" for p in tp.program.outputs]
                        + ["d___bean_sk_ws"]
                        + list(tp.dims)
                    )
                    wrap_cu = f'''
extern "C" int run_{name}_cuda({c_params}) {{
  {" ".join(d_allocs)}
  {" ".join(h2ds)}
  float* d___bean_sk_ws = nullptr;
  size_t ws_bytes = (size_t)({ws_expr}) * sizeof(float);
  cudaMalloc(&d___bean_sk_ws, ws_bytes);
  cudaMemset(d___bean_sk_ws, 0, ws_bytes);
  dim3 grid((unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}));
  dim3 block({bx}, {by}, {bz});
  size_t smem = (size_t)({smem_b});
  if (smem > 49152) cudaFuncSetAttribute({part_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  {part_name}<<<grid, block, smem>>>({", ".join(k_args_ws)});
  dim3 rgrid((unsigned)({rgx}), (unsigned)({rgy}), (unsigned)({rgz}));
  dim3 rblock({rbx}, {rby}, {rbz});
  {red_name}<<<rgrid, rblock>>>({", ".join(k_args_ws)});
  cudaError_t err = cudaDeviceSynchronize();
  cudaFree(d___bean_sk_ws);
  {" ".join(d2hs)}
  {" ".join(frees)}
  return (int)err;
}}
'''
                else:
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
            # Operand A transits registers (`i8(X[m, :])`) so sA_c0 MUST NOT use cp.async,
            # while plain operand B (`W[n, :]^T`) uses per-operand cp.async!
            self.assertNotIn("cp_async_cg_16(&sA_c0", kb)
            self.assertIn("sB_c0", kb)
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

        # i8 exact integer accumulation (0.0 error!): bk >= 64 -> m16n8k64, bk == 32 -> m16n8k32
        i8_src = """
        bean sp24_i8_gemm(A_nz: i8[M, KH], A_meta: u32[M, KM], B: i8[N, K]) -> (Y: i32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)
            }
          }
        }
        """
        i8_in = {
            "A_nz": rng.integers(-8, 9, size=(M_sp, K_sp // 2), dtype=np.int8),
            "A_meta": meta_sp,
            "B": rng.integers(-8, 9, size=(N_sp, K_sp), dtype=np.int8),
        }
        i8_dims = {"M": M_sp, "N": N_sp, "K": K_sp, "KH": K_sp // 2, "KM": K_sp // 32}
        _run_differential(
            self,
            "sp24_i8_gemm_k64",
            i8_src,
            i8_in,
            i8_dims,
            atol=0.0,
            rtol=0.0,
            check_cu=lambda kb, km, tp: self.assertIn("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32", kb),
            also_cubin_arch="sm_61",
        )
        _run_differential(
            self,
            "sp24_i8_gemm_k32",
            i8_src,
            i8_in,
            i8_dims,
            sched_overrides={"c0.tile_k": 32},
            atol=0.0,
            rtol=0.0,
            check_cu=lambda kb, km, tp: self.assertIn("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", kb),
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

    # =========================================================================
    # Hardening Regression Suite (Items 1-7 on top of 5feadd5)
    # =========================================================================

    def test_7a_slicerange_clamping_multislice_and_axis_dep_fallback(self) -> None:
        rng = np.random.default_rng(201)
        # 1. Negative start (`i32(-1)..K`), mismatched strides (`0..K:1` vs `0..K:2`), odd-K linear K-fold (`0..K:2 + 1..K:2`)
        neg_src = """
        bean neg_lo_gemm(A: bf16[M, K], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(A[m, i32(-1)..K], B[n, i32(-1)..K]^T)
            }
          }
        }
        """
        _run_differential(
            self, "neg_lo_gemm", neg_src,
            {"A": rng.standard_normal((19, 32)), "B": rng.standard_normal((17, 32))},
            {"M": 19, "N": 17, "K": 32},
        )

        mismatched_src = """
        bean mismatched_stride_gemm(A: bf16[M, K], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(A[m, 0..K:1], B[n, 0..K:2]^T)
            }
          }
        }
        """
        _run_differential(
            self, "mismatched_stride_gemm", mismatched_src,
            {"A": rng.standard_normal((19, 35)), "B": rng.standard_normal((17, 35))},
            {"M": 19, "N": 17, "K": 35},
        )

        odd_kfold_src = """
        bean odd_kfold_gemm(A: bf16[M, K], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(bf16(A[m, 0..K:2] + A[m, 1..K:2]), B[n, 0..K:2]^T)
            }
          }
        }
        """
        _run_differential(
            self, "odd_kfold_gemm", odd_kfold_src,
            {"A": rng.standard_normal((19, 35)), "B": rng.standard_normal((17, 35))},
            {"M": 19, "N": 17, "K": 35},
        )

        # 2. Axis-dependent SliceRange (`m..K`) falls back cleanly from tc_mma to per-cell FMA (no undeclared `m` in SMEM load!)
        axis_sr_src = """
        bean axis_sr_gemm(A: bf16[M, K], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(A[m, m..K], B[n, m..K]^T)
            }
          }
        }
        """
        _run_differential(
            self, "axis_sr_gemm", axis_sr_src,
            {"A": rng.standard_normal((19, 32)), "B": rng.standard_normal((17, 32))},
            {"M": 19, "N": 17, "K": 32},
            check_cu=lambda kb, km, tp: self.assertNotIn("mma.sync.aligned", kb),
        )

    def test_7b_hoisted_if_pre_contract_let_substitution_and_unhoisted_guard(self) -> None:
        rng = np.random.default_rng(202)
        # 1. Single-axis pre-contract `let e_m = RowE[m]; if e_m > 0.5` -> substituted & hoisted with CTA ballot!
        hoist_let_src = """
        bean hoist_prelet_gemm(A: bf16[M, K], B: bf16[N, K], RowE: f32[M]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              let e_m = RowE[m]
              if e_m > 0.5 {
                Y[m, n] := contract(A[m, :], B[n, :]^T)
              } else {
                Y[m, n] := -0.25
              }
            }
          }
        }
        """
        row_e = np.array([1.0 if (i % 32) < 16 else 0.0 for i in range(35)], dtype=np.float32)
        _run_differential(
            self, "hoist_prelet_gemm", hoist_let_src,
            {"A": rng.standard_normal((35, 32)), "B": rng.standard_normal((33, 32)), "RowE": row_e},
            {"M": 35, "N": 33, "K": 32},
            check_cu=lambda kb, km, tp: (
                self.assertIn("_cta_tile_active", kb),
                self.assertIn("__syncthreads_or", kb),
                self.assertIn("mma.sync.aligned", kb),
            ),
        )

        # 2. Two-axis unhoisted local `let e_mn = RowE[m] + ColE[n]; if e_mn > 0.5` -> skips hoisting safely!
        unhoist_src = """
        bean unhoist_local_gemm(A: bf16[M, K], B: bf16[N, K], RowE: f32[M], ColE: f32[N]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              let e_mn = RowE[m] + ColE[n]
              if e_mn > 0.5 {
                Y[m, n] := contract(A[m, :], B[n, :]^T)
              } else {
                Y[m, n] := 0.125
              }
            }
          }
        }
        """
        _run_differential(
            self, "unhoist_local_gemm", unhoist_src,
            {
                "A": rng.standard_normal((33, 32)),
                "B": rng.standard_normal((31, 32)),
                "RowE": rng.uniform(-0.5, 1.0, size=(33,)).astype(np.float32),
                "ColE": rng.uniform(-0.5, 1.0, size=(31,)).astype(np.float32),
            },
            {"M": 33, "N": 31, "K": 32},
            check_cu=lambda kb, km, tp: self.assertNotIn("_cta_tile_active", kb),
        )

    def test_7c_par1d_tile_fold_and_expr_has_warp_lut_soundness(self) -> None:
        from bean_lower import _expr_has_warp_lut
        rng = np.random.default_rng(203)

        # 1. _expr_has_warp_lut handles ContractSp24Expr, BlockScaleExpr, SliceRange without AttributeError
        p_chk = parse_bean_source("""
        bean wl_chk(A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M { par n in 0..N { Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T) } }
        }
        """)
        self.assertFalse(_expr_has_warp_lut(p_chk.body[0].body[0].body[0].rhs))

        # 2. Pattern-2 (par + scalar tile_fold) with contract_sp24 & operand view
        M_p2, N_p2, K_p2 = 17, 19, 32
        meta_p2 = _make_sp24_meta(M_p2, K_p2, rng)
        p2_sp24_src = """
        bean p2_sp24_sum(A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[N, K]) -> (Y: f32[M]) {
          par m in 0..M {
            let s = tile_fold n in 0..N using Sum {
              let d = contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)
              d
            }
            Y[m] := s
          }
        }
        """
        _run_differential(
            self, "p2_sp24_sum", p2_sp24_src,
            {"A_nz": rng.standard_normal((M_p2, K_p2 // 2)), "A_meta": meta_p2, "B": rng.standard_normal((N_p2, K_p2))},
            {"M": M_p2, "N": N_p2, "K": K_p2, "KH": K_p2 // 2, "KM": K_p2 // 32},
        )

        # 3. Pattern-4 (OnlineSoftmax tile_fold) with contract_sp24 and SliceRange view
        p4_sp24_src = """
        bean p4_sp24_attn(Q_nz: bf16[M, KH], Q_meta: u32[M, KM], K_t: bf16[N, K], V: bf16[N, D]) -> (O: f32[M, D]) {
          par m in 0..M {
            let (mx, ls, out_v) = tile_fold n in 0..N using OnlineSoftmax(D) {
              let sc = contract_sp24(Q_nz[m, :], Q_meta[m, :], K_t[n, :]^T) * 0.25
              (lift_lse(sc), V[n, :])
            }
            par d in 0..D {
              O[m, d] := out_v[d]
            }
          }
        }
        """
        _run_differential(
            self, "p4_sp24_attn", p4_sp24_src,
            {
                "Q_nz": rng.standard_normal((16, 16)),
                "Q_meta": _make_sp24_meta(16, 32, rng),
                "K_t": rng.standard_normal((18, 32)),
                "V": rng.standard_normal((18, 16)),
            },
            {"M": 16, "N": 18, "K": 32, "KH": 16, "KM": 1, "D": 16},
        )

        # 4. par1d with nested par containing operand-view contract & contract_sp24
        par1d_view_src = """
        bean par1d_view_gemm(X: f32[M, K], W: i8[N, K], SA: f32[M, KB], SB: f32[N, KB]) -> (Y: f32[M, N], OutRow: f32[M]) {
          par m in 0..M {
            let bias = SA[m, clamp_idx(0, KB)]
            OutRow[m] := bias
            par n in 0..N {
              Y[m, n] := contract(block_scale(i8(X[m, :]), SA[m, :], 32), block_scale(W[n, :], SB[n, :], 32)^T) + bias
            }
          }
        }
        """
        _run_differential(
            self, "par1d_view_gemm", par1d_view_src,
            {
                "X": rng.uniform(-6.0, 6.0, size=(17, 32)).astype(np.float32),
                "W": rng.integers(-6, 7, size=(15, 32), dtype=np.int8),
                "SA": rng.uniform(0.2, 1.2, size=(17, 1)).astype(np.float32),
                "SB": rng.uniform(0.2, 1.2, size=(15, 1)).astype(np.float32),
            },
            {"M": 17, "N": 15, "K": 32, "KB": 1},
        )

    def test_7d_sp24_km_bounds_and_f8e5m2_mixed_fp8(self) -> None:
        rng = np.random.default_rng(204)
        # 1. Truncated KM: K=64, KH=32, KM=1 => n_groups = min(16, 16, 8) = 8 (must zero sA past 2*n_groups!)
        M_t, N_t, K_t = 19, 17, 64
        meta_trunc = _make_sp24_meta(M_t, 32, rng)  # KM = 1 (only 8 groups = 32 dense cols!)
        sp24_trunc_src = """
        bean sp24_km_trunc(A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)
            }
          }
        }
        """
        _run_differential(
            self, "sp24_km_trunc", sp24_trunc_src,
            {"A_nz": rng.standard_normal((M_t, K_t // 2)), "A_meta": meta_trunc, "B": rng.standard_normal((N_t, K_t))},
            {"M": M_t, "N": N_t, "K": K_t, "KH": K_t // 2, "KM": 1},
        )

        # 2. Pure f8e5m2 and mixed (f8e4m3, f8e5m2) contract_sp24 -> m16n8k64 on sm_89+ & per-operand fallback
        sp24_mixed_fp8_src = """
        bean sp24_mixed_fp8(A_nz: f8e4m3[M, KH], A_meta: u32[M, KM], B: f8e5m2[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)
            }
          }
        }
        """
        _run_differential(
            self, "sp24_mixed_fp8", sp24_mixed_fp8_src,
            {
                "A_nz": rng.uniform(-2.0, 2.0, size=(32, 64)).astype(np.float32),
                "A_meta": _make_sp24_meta(32, 128, rng),
                "B": rng.uniform(-2.0, 2.0, size=(32, 128)).astype(np.float32),
            },
            {"M": 32, "N": 32, "K": 128, "KH": 64, "KM": 4},
            check_cu=lambda kb, km, tp: (
                self.assertIn("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f32.e4m3.e5m2.f32", kb),
                self.assertIn("bean_f8e4m3_to_f32", kb),
                self.assertIn("bean_f8e5m2_to_f32", kb),
            ),
            also_cubin_arch="sm_89",
        )

    def test_7e_clamp_expr_in_operand_views_and_gbean_v2_roundtrip(self) -> None:
        rng = np.random.default_rng(205)
        clamp_src = """
        bean clamped_i8_view(A: f32[M, K], W: i8[N, K], SC: f32[M]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(i8(clamp(A[m, :] * SC[m], -127.0, 127.0)), W[n, :]^T)
            }
          }
        }
        """
        _run_differential(
            self, "clamped_i8_view", clamp_src,
            {
                "A": rng.uniform(-100.0, 100.0, size=(33, 64)).astype(np.float32),
                "W": rng.integers(-6, 7, size=(31, 64), dtype=np.int8),
                "SC": rng.uniform(0.5, 3.0, size=(33,)).astype(np.float32),
            },
            {"M": 33, "N": 31, "K": 64},
            check_cu=lambda kb, km, tp: self.assertIn("m16n8k32.row.col.s32.s8.s8.s32", kb),
        )
        # Lossless .gbean v2 round-trip for ClampExpr in operand view
        p0 = parse_bean_source(clamp_src)
        enc = encode_bean_to_gbean_v2(p0)
        p1 = decode_gbean_v2(
            p0.name, p0.inputs, p0.outputs, enc["genes"],
            isa_dict=enc["isa_dict"], const_pool=enc["const_pool"], int_const_pool=enc["int_const_pool"],
        )
        tp0 = typecheck_program(p0)
        tp1 = typecheck_program(p1)
        A_d = rng.uniform(-80.0, 80.0, size=(4, 16)).astype(np.float32)
        W_d = rng.integers(-5, 6, size=(4, 16), dtype=np.int8)
        SC_d = rng.uniform(0.5, 3.0, size=(4,)).astype(np.float32)
        in_d = {"A": A_d.reshape(-1).tolist(), "W": W_d.astype(np.int32).reshape(-1).tolist(), "SC": SC_d.tolist()}
        dims_d = {"M": 4, "N": 4, "K": 16}
        np.testing.assert_allclose(interpret_bean(tp0, in_d, dims_d)["Y"], interpret_bean(tp1, in_d, dims_d)["Y"], atol=0.0, rtol=0.0)

    def test_7f_multistage_pipelining_and_split_k_for_v052_contractions(self) -> None:
        rng = np.random.default_rng(206)
        M_p, N_p, K_p = 35, 33, 128
        meta_p = _make_sp24_meta(M_p, K_p, rng)
        sp24_src = """
        bean sp24_pipe_sk(A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)
            }
          }
        }
        """
        sp24_in = {"A_nz": rng.standard_normal((M_p, K_p // 2)), "A_meta": meta_p, "B": rng.standard_normal((N_p, K_p))}
        sp24_dims = {"M": M_p, "N": N_p, "K": K_p, "KH": K_p // 2, "KM": K_p // 32}
        # 1. Multi-stage cp.async pipelining (`pipe_stages=2`) + Split-K atomic (`split_k=2`) on contract_sp24
        _run_differential(
            self, "sp24_pipe2_sk2_atomic", sp24_src, sp24_in, sp24_dims,
            sched_overrides={"c0.pipe_stages": 2, "c0.split_k": 2, "c0.split_k_mode": "atomic", "c0.tile_k": 32},
            check_cu=lambda kb, km, tp: (
                self.assertIn("cp_async", kb),
                self.assertIn("ks_beg_c0", kb),
                self.assertIn("atomicAdd", kb),
            ),
        )
        # 2. Split-K workspace (`split_k=2, split_k_mode="workspace"`) on contract_sp24
        _run_differential(
            self, "sp24_pipe2_sk2_ws", sp24_src, sp24_in, sp24_dims,
            sched_overrides={"c0.pipe_stages": 2, "c0.split_k": 2, "c0.split_k_mode": "workspace", "c0.tile_k": 32},
            check_cu=lambda kb, km, tp: (
                self.assertIsNotNone(km.splitk_reduce_km),
                self.assertIn("ks_beg_c0", kb),
            ),
        )
        # 3. Multi-stage (`pipe_stages=2`) + Split-K workspace on operand-view block_scale + multi-stage k_gather
        blk_src = """
        bean blk_pipe_sk(X: f32[M, K], W: i8[N, K], SA: f32[M, KB], SB: f32[N, KB]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(block_scale(i8(X[m, :]), SA[m, :], 32), block_scale(W[n, :], SB[n, :], 32)^T)
            }
          }
        }
        """
        _run_differential(
            self, "blk_pipe2_sk2_ws", blk_src,
            {
                "X": rng.uniform(-8.0, 8.0, size=(33, 128)).astype(np.float32),
                "W": rng.integers(-6, 7, size=(31, 128), dtype=np.int8),
                "SA": rng.uniform(0.1, 1.2, size=(33, 4)).astype(np.float32),
                "SB": rng.uniform(0.1, 1.2, size=(31, 4)).astype(np.float32),
            },
            {"M": 33, "N": 31, "K": 128, "KB": 4},
            sched_overrides={"c0.pipe_stages": 2, "c0.split_k": 2, "c0.split_k_mode": "workspace", "c0.tile_k": 32},
            check_cu=lambda kb, km, tp: (
                self.assertIsNotNone(km.splitk_reduce_km),
                self.assertIn("ks_beg_c0", kb),
                self.assertIn("cp_async", kb),
            ),
        )
        kg_src = """
        bean kg_pipe2_sk2(A: bf16[M, KS], B: bf16[N, K], KIdx: i32[K]) -> (Y: f32[M, N]) {
          par m in 0..M {
            par n in 0..N {
              Y[m, n] := contract(A[m, clamp_idx(KIdx[:], KS)], B[n, :]^T)
            }
          }
        }
        """
        _run_differential(
            self, "kg_pipe2_sk2", kg_src,
            {
                "A": rng.standard_normal((33, 64)),
                "B": rng.standard_normal((31, 96)),
                "KIdx": rng.integers(0, 64, size=(96,), dtype=np.int32),
            },
            {"M": 33, "N": 31, "KS": 64, "K": 96},
            sched_overrides={"c0.pipe_stages": 2, "c0.split_k": 2, "c0.split_k_mode": "atomic", "c0.tile_k": 32},
            check_cu=lambda kb, km, tp: (
                self.assertIn("sIdx_ka_c0", kb),
                self.assertIn("ks_beg_c0", kb),
            ),
        )

    def test_7g_multi_backend_fail_closed_and_ast_serializers(self) -> None:
        from bean_ast import BeanCompileError, IndexExpr, VarRef
        from bean_emit_cute import emit_cute_module
        from bean_emit_pallas import emit_pallas_module
        from bean_emit_pytorch import emit_pytorch
        from bean_emit_triton import emit_triton
        from bean_evo_api import expr_from_dict, expr_to_dict
        from bean_grad import bean_grad
        from bean_verify_strict import verify_ml_strict

        # 1. Fail-closed checks across all 6 backends on sp24 and operand-view specs
        for src in (
            """bean fc_sp24(A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[N, K]) -> (Y: f32[M, N]) {
              par m in 0..M { par n in 0..N { Y[m, n] := contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T) } }
            }""",
            """bean fc_view(X: f32[M, K], W: i8[N, K], SA: f32[M, KB]) -> (Y: f32[M, N]) {
              par m in 0..M { par n in 0..N { Y[m, n] := contract(block_scale(i8(X[m, :]), SA[m, :], 32), W[n, :]^T) } }
            }""",
        ):
            prog = parse_bean_source(src)
            tp = typecheck_program(prog)
            with self.assertRaises(BeanCompileError):
                emit_triton(tp)
            with self.assertRaises(BeanCompileError):
                emit_cute_module(tp)
            with self.assertRaises(BeanCompileError):
                emit_pallas_module(tp)
            with self.assertRaises(BeanCompileError):
                emit_pytorch(tp)
            with self.assertRaises(BeanCompileError):
                bean_grad(prog)
            sc = derive_schedule_schema(tp, target="cpu")
            q = sc.default_vector()
            km = lower_typed_program(tp, target="cpu", sched=sc.unpack(q), q_vec=q)
            res = verify_ml_strict(prog, km, emit_cpu(km, prog.name))
            self.assertFalse(res.ok, f"verify_ml_strict must fail closed on {prog.name}")

        # 2. bean_evo_api expr_to_dict / expr_from_dict round-trip + None SliceRange in opt/format_bean
        sr_none = SliceRange(start=None, stop=None, step=None)
        bs_ex = BlockScaleExpr(
            expr=IndexExpr("A", [VarRef("m"), sr_none], transposed=False),
            scale=IndexExpr("S", [VarRef("m"), None], transposed=False),
            block_size=32,
        )
        sp_ex = ContractSp24Expr(
            node_id="c0",
            a_nz=IndexExpr("Anz", [VarRef("m"), None], transposed=False),
            a_meta=IndexExpr("Am", [VarRef("m"), None], transposed=False),
            b=IndexExpr("B", [VarRef("n"), None], transposed=True),
        )
        for ex in (sr_none, bs_ex, sp_ex):
            rt = expr_from_dict(expr_to_dict(ex))
            self.assertEqual(rt, ex)

        # None-bounded SliceRange formatting & optimization safety
        p_none = parse_bean_source("""
        bean sr_none_test(A: bf16[M, K], B: bf16[N, K]) -> (Y: f32[M, N]) {
          par m in 0..M { par n in 0..N { Y[m, n] := contract(A[m, 0..K:2], B[n, 0..K:2]^T) } }
        }
        """)
        p_none.body[0].body[0].body[0].rhs.lhs.indices[1] = SliceRange(None, None, None)
        self.assertIn(":", format_bean(p_none))
        optimize_program(p_none)

    def test_7h_pattern1_outer_inline_contracts_bare_1d_and_nested3_par(self) -> None:
        """Pattern-1 _lower_row_block outer inline contractions: bare 1D row sp24+view,
        3-level nested par with outer LetStmt contract, and outer IfStmt contract (incl. subwarp _row_valid guard)."""
        rng = np.random.default_rng(208)
        M_r, K_r = 19, 32
        meta_r = _make_sp24_meta(M_r, K_r, rng)

        # 1. Bare 1D row-contraction kernel combining contract_sp24 + clamped sub-K slice contract
        bare_1d_src = """
        bean bare_1d_row_sp24_view(
            A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[M, K],
            A: bf16[M, K], W: bf16[M, K]
        ) -> (C: f32[M]) {
          par m in 0..M {
            C[m] := contract_sp24(A_nz[m, :], A_meta[m, :], B[m, :]^T)
                  + contract(clamp(A[m, 0..K:2], -2.0, 2.0), W[m, 0..K:2]^T)
          }
        }
        """
        bare_inputs = {
            "A_nz": rng.standard_normal((M_r, K_r // 2)),
            "A_meta": meta_r,
            "B": rng.standard_normal((M_r, K_r)),
            "A": rng.standard_normal((M_r, K_r)) * 3.0,
            "W": rng.standard_normal((M_r, K_r)),
        }
        bare_dims = {"M": M_r, "K": K_r, "KH": K_r // 2, "KM": K_r // 32}
        _run_differential(self, "bare_1d_row_sp24_view", bare_1d_src, bare_inputs, bare_dims)

        # 2. Evolved 3-level nested `par` kernel with outer `let v = contract(...)` + outer `if` contract + inner `par k`
        nested3_src = """
        bean nested3_par_outer_contract(
            A: bf16[M, K], B: bf16[N, K], X: f32[M, N, K2], Gate: f32[M]
        ) -> (Y: f32[M, N, K2]) {
          par m in 0..M {
            par n in 0..N {
              let v = contract(clamp(A[m, 0..K:2], -1.5, 1.5), B[n, 0..K:2]^T)
              if Gate[m] > 0.0 {
                let w = contract(A[m, :], B[n, :]^T)
                par k in 0..K2 {
                  Y[m, n, k] := X[m, n, k] + v + 0.5 * w
                }
              } else {
                par k in 0..K2 {
                  Y[m, n, k] := X[m, n, k] - v
                }
              }
            }
          }
        }
        """
        n3_inputs = {
            "A": rng.standard_normal((7, 32)) * 2.5,
            "B": rng.standard_normal((5, 32)),
            "X": rng.standard_normal((7, 5, 11)).astype(np.float32),
            "Gate": np.array([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float32),
        }
        n3_dims = {"M": 7, "N": 5, "K": 32, "K2": 11}
        _run_differential(self, "nested3_par_outer_contract", nested3_src, n3_inputs, n3_dims)

        # Direct 3-level nested `par` without outer `if`: `par m { par n { let v = contract(...); par k { ... } } }`
        nested3_direct_src = """
        bean nested3_direct_outer_contract(
            A: bf16[M, K], B: bf16[N, K], X: f32[M, N, K2]
        ) -> (Y: f32[M, N, K2]) {
          par m in 0..M {
            par n in 0..N {
              let v = contract(A[m, :], B[n, :]^T)
              par k in 0..K2 {
                Y[m, n, k] := X[m, n, k] + v
              }
            }
          }
        }
        """
        _run_differential(
            self,
            "nested3_direct_outer_contract",
            nested3_direct_src,
            {"A": n3_inputs["A"], "B": n3_inputs["B"], "X": n3_inputs["X"]},
            n3_dims,
        )

        # 3. Subwarp (`can_subwarp=True`, M=19 not a multiple of rows_per_block=16) outer inline contracts guarded by `_row_valid`
        subwarp_src = """
        bean subwarp_outer_contract(
            X: f32[M, D], A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[M, K]
        ) -> (C: f32[M]) {
          par m in 0..M {
            let s = tile_fold d in 0..D using Sum { X[m, d] }
            let d_sp = contract_sp24(A_nz[m, :], A_meta[m, :], B[m, :]^T)
            C[m] := s + d_sp
          }
        }
        """
        sw_inputs = {
            "X": rng.standard_normal((M_r, 8)).astype(np.float32),
            "A_nz": bare_inputs["A_nz"],
            "A_meta": meta_r,
            "B": bare_inputs["B"],
        }
        sw_dims = {"M": M_r, "D": 8, "K": K_r, "KH": K_r // 2, "KM": K_r // 32}
        _run_differential(
            self,
            "subwarp_outer_contract",
            subwarp_src,
            sw_inputs,
            sw_dims,
            sched_overrides={"p0.block_size": 64, "p0.subwarp_threads": 4},
            check_cu=lambda kb, km, tp: (
                self.assertIn("bool _row_valid", kb),
                self.assertLess(kb.find("if (_row_valid)"), kb.find("_g_sp_")),
            ),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
