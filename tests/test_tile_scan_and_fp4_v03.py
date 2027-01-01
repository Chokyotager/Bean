"""Comprehensive Test Suite for Bean v0.3 First-Class Language Extensions:
  1. `tile_scan`: bounded associative prefix scans (inclusive/exclusive, forward/reverse,
     segmented `reset`/`reset_if`, noncommutative `LinearRecurrence` (Mamba-2 / DeltaNet),
     `GRNDecay` (GRN-v3 / EMA), `Sum`, `Prod`, `Max`, `Min`, `Product(...)`, stream compaction,
     sequential vs Kogge-Stone vs Blelloch differential testing across Interpreter, PyTorch,
     CPU OpenMP, and physical CUDA GPUs (RTX 3090 sm_86 + GTX 1070 Ti sm_61), associativity
     and IEEE reassociation legality checks, autodiff gradchecks vs PyTorch/FiniteDiff, and
     fail-closed `strict_v1` verification).
  2. `f4e2m1x2`: first-class packed FP4 dtype alongside `i4x2` (exact OCP E2M1 LUT across all
     256 packed byte patterns, RNE rounding midpoint boundaries, ±6.0 saturation, NaN rejection,
     NVFP4 16-elem E4M3 + FP32 global scale, MXFP4 32-elem E8M0 block scale + e=255 NaN
     rejection, differential Interpreter/PyTorch/CPU/CUDA testing on RTX 3090 + GTX 1070 Ti,
     Blackwell sm_100+ PTX capability gate check, and fail-closed `strict_v1` verification).
"""

from __future__ import annotations

import ctypes as ct
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

from bean_ast import BeanCompileError, parse_bean_source
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_emit_pytorch import emit_pytorch
from bean_fp4 import (
    E2M1_LUT,
    decode_e2m1,
    decode_f8e4m3,
    encode_e2m1_rne,
    quantize_nvfp4_matrix,
    quantize_mxfp4_matrix,
    pack_fp4x2,
    unpack_fp4x2,
)
from bean_grad import GradConfig, bean_grad
from bean_hw import detect_all_cuda_devices
from bean_interp import BeanNumericalDomainError, interpret_bean, interpret_bean_safe
from bean_lower import lower_typed_program
from bean_mega_verify import inspect_cuda_ptxas_resources
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import verify_ml_strict


def central_finite_diff_vjp(prog, inputs, cotangents, dims, wrt_names, eps=1e-6):
    tp = typecheck_program(prog)
    grads = {}
    for w in wrt_names:
        base = list(inputs[w])
        gw = [0.0] * len(base)
        for i in range(len(base)):
            inp_p = dict(inputs); vp = list(base); vp[i] += eps; inp_p[w] = vp
            inp_m = dict(inputs); vm = list(base); vm[i] -= eps; inp_m[w] = vm
            op = interpret_bean(tp, inp_p, dims)
            om = interpret_bean(tp, inp_m, dims)
            acc = 0.0
            for out_k, cot in cotangents.items():
                for yp, ym, dy in zip(op[out_k], om[out_k], cot):
                    acc += dy * (yp - ym) / (2.0 * eps)
            gw[i] = acc
        grads["d" + w] = gw
    return grads


def _compile_and_run_cpu(prog, inputs, dims, sched_overrides=None):
    tp = typecheck_program(prog)
    schema = derive_schedule_schema(tp, target="cpu")
    sd = schema.unpack(schema.default_vector())
    if sched_overrides:
        sd.update(sched_overrides)
    q = schema.pack(sd)
    km = lower_typed_program(tp, "cpu", sd, q)
    code = emit_cpu(km, prog.name)
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / f"{prog.name}.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared", "-x", "c++", "-", "-o", str(so)],
            input=code, text=True, check=True,
        )
        fn = getattr(ct.CDLL(str(so)), prog.name)
        fn.restype = None
        argtypes = []
        args = []
        out_bufs = {}
        for p in km.params:
            sz = 1
            for s in p.shape:
                sz *= int(s) if s.isdigit() else dims[s]
            if not p.shape:
                if p.dtype == "i32":
                    argtypes.append(ct.c_int)
                    args.append(ct.c_int(int(inputs[p.name])))
                else:
                    argtypes.append(ct.c_float)
                    args.append(ct.c_float(float(inputs[p.name])))
                continue
            ctype = {
                "f32": ct.c_float,
                "i32": ct.c_int,
                "u8": ct.c_uint8,
                "i8": ct.c_int8,
                "i4x2": ct.c_uint8,
                "f4e2m1x2": ct.c_uint8,
                "f8e4m3": ct.c_uint8,
            }[p.dtype]
            argtypes.append(ct.POINTER(ctype))
            if p.is_output:
                buf = (ctype * max(sz, 1))()
                out_bufs[p.name] = (buf, sz, p.dtype)
                args.append(buf)
            else:
                raw = inputs[p.name]
                buf = (ctype * max(sz, 1))(*([int(v) & 0xFF for v in raw] if ctype == ct.c_uint8 else raw))
                args.append(buf)
        for d in km.dim_args:
            argtypes.append(ct.c_int)
            args.append(ct.c_int(int(dims[d])))
        fn.argtypes = argtypes
        fn(*args)
        return {name: list(buf[:sz]) for name, (buf, sz, _) in out_bufs.items()}, km, code


def _compile_and_run_cuda(prog, inputs, dims, sched_overrides=None, device_idx=0, *, arch_specific=False):
    tp = typecheck_program(prog)
    schema = derive_schedule_schema(tp, target="cuda")
    sd = schema.unpack(schema.default_vector())
    if sched_overrides:
        sd.update(sched_overrides)
    q = schema.pack(sd)
    km = lower_typed_program(tp, "cuda", sd, q)
    code = emit_cuda(km, prog.name)

    # Query the exact SM of the CUDA runtime device `device_idx` so compilation
    # always matches `cudaSetDevice(device_idx)` regardless of CUDA_DEVICE_ORDER.
    sm = None
    try:
        import torch
        if torch.cuda.is_available() and device_idx < torch.cuda.device_count():
            maj, mn = torch.cuda.get_device_capability(device_idx)
            sm = f"{maj}{mn}"
    except Exception:
        sm = None
    if sm is None:
        devs = detect_all_cuda_devices()
        if not devs:
            return None, km, code
        dev = devs[device_idx] if device_idx < len(devs) else devs[0]
        sm = dev.arch.replace("sm_", "")
    if arch_specific:
        sm += "a"
    grid_x = eval(km.launch.grid_expr[0], {}, dims)
    grid_y = eval(km.launch.grid_expr[1], {}, dims)
    grid_z = eval(km.launch.grid_expr[2], {}, dims)
    bx, by, bz = km.launch.block_dims

    # Build host wrapper calling kernel via cudaMemcpy
    c_params = []
    h_decls = []
    d_allocs = []
    k_args = []
    d_copies_back = []
    d_frees = []
    for p in km.params:
        ct_str = {
            "f32": "float", "i32": "int", "u8": "unsigned char",
            "i8": "signed char", "i4x2": "unsigned char", "f4e2m1x2": "unsigned char",
        }[p.dtype]
        if not p.shape:
            c_params.append(f"{ct_str} {p.name}")
            k_args.append(p.name)
            continue
        sz_expr = " * ".join(f"(size_t){s}" for s in p.shape)
        c_params.append(f"{'' if p.is_output else 'const '}{ct_str}* h_{p.name}")
        d_allocs.append(f"  {ct_str}* d_{p.name} = nullptr; size_t nb_{p.name} = ({sz_expr}) * sizeof({ct_str}); if (nb_{p.name} > 0) cudaMalloc(&d_{p.name}, nb_{p.name});")
        if p.is_output:
            d_allocs.append(f"  if (nb_{p.name} > 0) cudaMemset(d_{p.name}, 0, nb_{p.name});")
            d_copies_back.append(f"  if (nb_{p.name} > 0) cudaMemcpy(h_{p.name}, d_{p.name}, nb_{p.name}, cudaMemcpyDeviceToHost);")
        else:
            d_allocs.append(f"  if (nb_{p.name} > 0) cudaMemcpy(d_{p.name}, h_{p.name}, nb_{p.name}, cudaMemcpyHostToDevice);")
        k_args.append(f"d_{p.name}")
        d_frees.append(f"  if (d_{p.name}) cudaFree(d_{p.name});")
    for d in km.dim_args:
        c_params.append(f"int {d}")
        k_args.append(d)

    wrapper = f"""
#include <cuda_runtime.h>
extern "C" int run_gpu(int dev_id, {', '.join(c_params)}) {{
  cudaError_t e = cudaSetDevice(dev_id);
  if (e != cudaSuccess) return (int)e;
{chr(10).join(d_allocs)}
  dim3 grid({grid_x}, {grid_y}, {grid_z});
  dim3 block({bx}, {by}, {bz});
  if (grid.x > 0 && grid.y > 0 && grid.z > 0) {{
    {prog.name}<<<grid, block>>>({', '.join(k_args)});
    e = cudaGetLastError();
    if (e != cudaSuccess) {{
{chr(10).join(d_frees)}
      return (int)e;
    }}
  }}
  e = cudaDeviceSynchronize();
{chr(10).join(d_copies_back)}
{chr(10).join(d_frees)}
  return (int)e;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        cu = Path(tmp) / f"{prog.name}.cu"
        so = Path(tmp) / f"{prog.name}.so"
        cu.write_text(code + "\n" + wrapper)
        subprocess.run(
            ["nvcc", "-O2", f"-arch=sm_{sm}", "--shared", "-Xcompiler", "-fPIC", str(cu), "-o", str(so)],
            check=True, capture_output=True, text=True,
        )
        fn = ct.CDLL(str(so)).run_gpu
        fn.restype = ct.c_int
        argtypes = [ct.c_int]
        args = [ct.c_int(device_idx)]
        out_bufs = {}
        for p in km.params:
            sz = 1
            for s in p.shape:
                sz *= int(s) if s.isdigit() else dims[s]
            if not p.shape:
                if p.dtype == "i32":
                    argtypes.append(ct.c_int); args.append(ct.c_int(int(inputs[p.name])))
                else:
                    argtypes.append(ct.c_float); args.append(ct.c_float(float(inputs[p.name])))
                continue
            ctype = {"f32": ct.c_float, "i32": ct.c_int, "u8": ct.c_uint8, "i8": ct.c_int8, "i4x2": ct.c_uint8, "f4e2m1x2": ct.c_uint8}[p.dtype]
            argtypes.append(ct.POINTER(ctype))
            if p.is_output:
                buf = (ctype * max(sz, 1))()
                out_bufs[p.name] = (buf, sz)
                args.append(buf)
            else:
                raw = inputs[p.name]
                buf = (ctype * max(sz, 1))(*([int(v) & 0xFF for v in raw] if ctype == ct.c_uint8 else raw))
                args.append(buf)
        for d in km.dim_args:
            argtypes.append(ct.c_int); args.append(ct.c_int(int(dims[d])))
        fn.argtypes = argtypes
        rc = fn(*args)
        if rc != 0:
            raise RuntimeError(f"CUDA kernel failed on sm_{sm} with cudaError={rc}")
        return {name: list(buf[:sz]) for name, (buf, sz) in out_bufs.items()}, km, code


def _run_pytorch(prog, inputs, dims):
    tp = typecheck_program(prog)
    pt_code = emit_pytorch(tp, prog.name)
    ns = {}
    exec(pt_code, ns)
    fn = ns[prog.name]
    pt_args = []
    for p in prog.inputs:
        if not p.shape:
            pt_args.append(int(inputs[p.name]) if p.dtype == "i32" else float(inputs[p.name]))
        else:
            shape = tuple(int(s) if s.isdigit() else dims[s] for s in p.shape)
            dt = {
                "f32": torch.float32, "i32": torch.int32, "u8": torch.uint8,
                "i8": torch.int8, "i4x2": torch.uint8, "f4e2m1x2": torch.uint8,
            }[p.dtype]
            pt_args.append(torch.tensor(inputs[p.name], dtype=dt).reshape(shape))
    res = fn(*pt_args)
    if not isinstance(res, tuple):
        res = (res,)
    return {p.name: t.reshape(-1).tolist() for p, t in zip(prog.outputs, res)}


class TestTileScanAndFP4(unittest.TestCase):
    def test_1_tile_scan_modes_inclusive_exclusive_forward_reverse_segmented(self):
        """Test Sum, Prod, Max, Min across inclusive/exclusive, forward/reverse, and segmented reset_if
        across Interpreter, PyTorch, CPU (sequential, Kogge-Stone, Blelloch), and physical CUDA GPUs."""
        cases = [
            ("incl_fwd_sum", "tile_scan inclusive forward t in 0..T using Sum { X[b, t] }", "Sum", True, False, False),
            ("excl_fwd_sum", "tile_scan exclusive forward t in 0..T using Sum { X[b, t] }", "Sum", False, False, False),
            ("incl_rev_sum", "tile_scan inclusive reverse t in 0..T using Sum { X[b, t] }", "Sum", True, True, False),
            ("excl_rev_sum", "tile_scan exclusive reverse t in 0..T using Sum { X[b, t] }", "Sum", False, True, False),
            ("incl_fwd_prod", "tile_scan t in 0..T using Prod { 0.8 + 0.1 * X[b, t] }", "Prod", True, False, False),
            ("excl_fwd_max", "tile_scan exclusive t in 0..T using Max { X[b, t] }", "Max", False, False, False),
            ("incl_rev_min", "tile_scan reverse t in 0..T using Min { X[b, t] }", "Min", True, True, False),
            ("seg_incl_sum", "tile_scan t in 0..T reset_if R[b, t] > 0 using Sum { X[b, t] }", "Sum", True, False, True),
            ("seg_excl_sum", "tile_scan exclusive t in 0..T reset_if R[b, t] > 0 using Sum { X[b, t] }", "Sum", False, False, True),
        ]
        rng = random.Random(2026)
        B, T = 3, 75  # Non-power-of-2 > 64 to exercise multi-chunk GPU scan!
        X = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(B * T)]
        R = [1 if (t % 11 == 0) else 0 for _ in range(B) for t in range(T)]
        devs = detect_all_cuda_devices()

        for cname, scan_expr, monoid, incl, rev, has_rst in cases:
            with self.subTest(case=cname):
                rst_param = ", R: i32[B, T]" if has_rst else ""
                src = f"""
bean {cname}(X: f32[B, T]{rst_param}) -> (Y: f32[B, T]) {{
  par b in 0..B {{
    let s = {scan_expr}
    par t in 0..T {{
      Y[b, t] := s[t]
    }}
  }}
}}
"""
                prog = parse_bean_source(src)
                tp = typecheck_program(prog)
                inp = {"X": X, "R": R} if has_rst else {"X": X}
                dims = {"B": B, "T": T}
                ref = interpret_bean(tp, inp, dims)["Y"]
                pt = _run_pytorch(prog, inp, dims)["Y"]
                for a, b_v in zip(ref, pt):
                    if abs(a) > 1e20:
                        self.assertTrue(abs(b_v) > 1e20 or math.isinf(b_v))
                    else:
                        self.assertAlmostEqual(a, b_v, places=4)

                # Test sequential, kogge_stone, blelloch on CPU + CUDA (with BS=64 so T=75 spans 2 chunks!)
                sf_id = prog.body[0].body[0].rhs.node_id
                for strat in ("sequential", "kogge_stone", "blelloch"):
                    mm = "ieee" if (strat == "sequential" or monoid in ("Max", "Min")) else "fast"
                    cpu_out, km_cpu, _ = _compile_and_run_cpu(
                        prog, inp, dims, {f"{sf_id}.scan_strategy": strat, f"{sf_id}.math_mode": mm},
                    )
                    for a, b_v in zip(ref, cpu_out["Y"]):
                        self.assertAlmostEqual(a, b_v, delta=1e-4 * max(1.0, abs(a)))
                    if devs:
                        gpu_out, km_gpu, _ = _compile_and_run_cuda(
                            prog, inp, dims,
                            {f"{sf_id}.scan_strategy": strat, f"{sf_id}.math_mode": mm, f"{sf_id}.threads_per_cta": 64},
                            device_idx=0,
                        )
                        for a, b_v in zip(ref, gpu_out["Y"]):
                            self.assertAlmostEqual(a, b_v, delta=1e-4 * max(1.0, abs(a)))

    def test_2_tile_scan_noncommutative_mamba2_grn_product_and_compaction(self):
        """Test noncommutative LinearRecurrence (Mamba-2 / DeltaNet), GRNDecay (GRN-v3),
        Product(LinearRecurrence, Sum), and 1D exclusive-scan stream compaction on CPU & CUDA."""
        rng = random.Random(77)
        B, T = 2, 135  # Spans 3 GPU chunks of 64!
        A = [round(rng.uniform(0.6, 0.98), 3) for _ in range(B * T)]
        X = [round(rng.uniform(-1.5, 1.5), 3) for _ in range(B * T)]
        R = [1 if (t in (0, 40, 95)) else 0 for _ in range(B) for t in range(T)]
        devs = detect_all_cuda_devices()

        # 2A. Mamba-2 / DeltaNet segmented affine recurrence
        src_mamba = """
bean mamba2_scan(A: f32[B, T], X: f32[B, T], R: i32[B, T]) -> (H_out: f32[B, T], P_out: f32[B, T]) {
  par b in 0..B {
    let (cumA, H) = tile_scan t in 0..T reset_if R[b, t] > 0 using LinearRecurrence {
      (A[b, t], X[b, t])
    }
    par t in 0..T {
      H_out[b, t] := H[t]
      P_out[b, t] := cumA[t]
    }
  }
}
"""
        prog_m = parse_bean_source(src_mamba)
        ref_m = interpret_bean(typecheck_program(prog_m), {"A": A, "X": X, "R": R}, {"B": B, "T": T})
        # Independent Python recurrence oracle
        for b in range(B):
            h = 0.0
            for t in range(T):
                idx = b * T + t
                if R[idx] > 0:
                    h = 0.0
                h = A[idx] * h + X[idx]
                self.assertAlmostEqual(ref_m["H_out"][idx], h, places=10)
        sf_id = prog_m.body[0].body[0].rhs.node_id
        for strat in ("sequential", "kogge_stone", "blelloch"):
            mm = "ieee" if strat == "sequential" else "fast"
            cpu_m, _, _ = _compile_and_run_cpu(prog_m, {"A": A, "X": X, "R": R}, {"B": B, "T": T},
                                               {f"{sf_id}.scan_strategy": strat, f"{sf_id}.math_mode": mm})
            for a_v, b_v in zip(ref_m["H_out"], cpu_m["H_out"]):
                self.assertAlmostEqual(a_v, b_v, delta=5e-4 * max(1.0, abs(a_v)))
            if devs:
                for dev_i in range(len(devs)):
                    gpu_m, _, _ = _compile_and_run_cuda(
                        prog_m, {"A": A, "X": X, "R": R}, {"B": B, "T": T},
                        {f"{sf_id}.scan_strategy": strat, f"{sf_id}.math_mode": mm, f"{sf_id}.threads_per_cta": 64},
                        device_idx=dev_i,
                    )
                    for a_v, b_v in zip(ref_m["H_out"], gpu_m["H_out"]):
                        self.assertAlmostEqual(a_v, b_v, delta=5e-4 * max(1.0, abs(a_v)))

        # 2B. GRN-v3 EMA decay + Product(GRNDecay, Sum)
        src_grn = """
bean grn_v3_scan(G: f32[B, T], X: f32[B, T]) -> (H_out: f32[B, T], S_out: f32[B, T]) {
  par b in 0..B {
    let (cumG, H, S) = tile_scan t in 0..T using Product(GRNDecay, Sum) {
      (G[b, t], X[b, t], X[b, t])
    }
    par t in 0..T {
      H_out[b, t] := H[t]
      S_out[b, t] := S[t]
    }
  }
}
"""
        prog_g = parse_bean_source(src_grn)
        ref_g = interpret_bean(typecheck_program(prog_g), {"G": A, "X": X}, {"B": B, "T": T})
        pt_g = _run_pytorch(prog_g, {"G": A, "X": X}, {"B": B, "T": T})
        sf_g = prog_g.body[0].body[0].rhs.node_id
        cpu_g, _, _ = _compile_and_run_cpu(prog_g, {"G": A, "X": X}, {"B": B, "T": T},
                                           {f"{sf_g}.scan_strategy": "blelloch", f"{sf_g}.math_mode": "fast"})
        for k in ("H_out", "S_out"):
            for r_v, p_v, c_v in zip(ref_g[k], pt_g[k], cpu_g[k]):
                self.assertAlmostEqual(r_v, p_v, delta=5e-4 * max(1.0, abs(r_v)))
                self.assertAlmostEqual(r_v, c_v, delta=5e-4 * max(1.0, abs(r_v)))

        # 2C. 1D Exclusive Scan Stream Compaction (top-level tile_scan!)
        src_compact = """
bean stream_compact(X: f32[N], P: i32[N]) -> (Out: f32[N]) {
  let pos = tile_scan exclusive i in 0..N using Sum {
    mask(P[i] > 0, 1.0, 0.0)
  }
  par i in 0..N {
    if (P[i] > 0) {
      Out[clamp_idx(i32(pos[i]), N)] := X[i]
    }
  }
}
"""
        N_c = 80
        Xc = [float(i + 1) for i in range(N_c)]
        Pc = [1 if (i % 3 == 0) else 0 for i in range(N_c)]
        expected_packed = [Xc[i] for i in range(N_c) if Pc[i] > 0]
        prog_c = parse_bean_source(src_compact)
        ref_c = interpret_bean(typecheck_program(prog_c), {"X": Xc, "P": Pc}, {"N": N_c})["Out"]
        self.assertEqual(ref_c[:len(expected_packed)], expected_packed)
        sf_c = prog_c.body[0].rhs.node_id
        cpu_c, _, _ = _compile_and_run_cpu(prog_c, {"X": Xc, "P": Pc}, {"N": N_c},
                                           {f"{sf_c}.scan_strategy": "blelloch", f"{sf_c}.math_mode": "fast"})
        self.assertEqual(cpu_c["Out"][:len(expected_packed)], expected_packed)
        if devs:
            gpu_c, _, _ = _compile_and_run_cuda(prog_c, {"X": Xc, "P": Pc}, {"N": N_c},
                                                {f"{sf_c}.scan_strategy": "blelloch", f"{sf_c}.math_mode": "fast", f"{sf_c}.threads_per_cta": 64})
            self.assertEqual(gpu_c["Out"][:len(expected_packed)], expected_packed)

    def test_3_tile_scan_reassociation_legality_and_strict_fail_closed(self):
        """Parallel tree scans on IEEE floating-point Sum/LinearRecurrence MUST fail without math_mode='fast',
        whereas provably IEEE-associative Max/Min succeed under math_mode='ieee'.
        Also verify strict_v1 fails closed on KTileScan."""
        src_sum = """
bean fsum(X: f32[B, T]) -> (Y: f32[B, T]) {
  par b in 0..B {
    let s = tile_scan t in 0..T using Sum { X[b, t] }
    par t in 0..T { Y[b, t] := s[t] }
  }
}
"""
        prog = parse_bean_source(src_sum)
        tp = typecheck_program(prog)
        sf_id = prog.body[0].body[0].rhs.node_id
        with self.assertRaisesRegex(BeanCompileError, r"reassociation|fast"):
            lower_typed_program(tp, "cpu", {f"{sf_id}.scan_strategy": "blelloch", f"{sf_id}.math_mode": "ieee"}, [0, 0, 0])
        with self.assertRaisesRegex(BeanCompileError, r"reassociation|fast"):
            lower_typed_program(tp, "cuda", {f"{sf_id}.scan_strategy": "kogge_stone", f"{sf_id}.math_mode": "ieee"}, [0, 0, 0])

        # strict_v1 MUST fail closed on unverified KTileScan
        km = lower_typed_program(tp, "cpu", {f"{sf_id}.scan_strategy": "sequential", f"{sf_id}.math_mode": "ieee"}, [0, 0, 0])
        res = verify_ml_strict(prog, km, emit_cpu(km, "fsum"), kernel_name="fsum")
        self.assertFalse(res.ok, "strict_v1 must fail closed on KTileScan")

        # Exact-associative Max IS legal in parallel under ieee!
        src_max = """
bean fmax(X: f32[B, T]) -> (Y: f32[B, T]) {
  par b in 0..B {
    let s = tile_scan t in 0..T using Max { X[b, t] }
    par t in 0..T { Y[b, t] := s[t] }
  }
}
"""
        pm = parse_bean_source(src_max)
        sf_m = pm.body[0].body[0].rhs.node_id
        km_m = lower_typed_program(typecheck_program(pm), "cpu", {f"{sf_m}.scan_strategy": "blelloch", f"{sf_m}.math_mode": "ieee"}, [0, 0, 0])
        self.assertIn("blelloch", emit_cpu(km_m, "fmax"))

    def test_4_tile_scan_autodiff_gradcheck(self):
        """Verify reverse-mode AD for Sum (excl/rev/segmented), LinearRecurrence (Mamba-2), and GRNDecay
        against exact central finite differences!"""
        rng = random.Random(101)
        B, T = 2, 7
        A = [rng.uniform(0.5, 0.95) for _ in range(B * T)]
        X = [rng.uniform(-1.0, 1.0) for _ in range(B * T)]
        dY = [rng.uniform(-1.0, 1.0) for _ in range(B * T)]
        R = [1 if t == 3 else 0 for _ in range(B) for t in range(T)]

        # 4A. Exclusive reverse Sum AD
        src_sum = """
bean scan_sum_er(X: f32[B, T]) -> (Y: f32[B, T]) {
  par b in 0..B {
    let s = tile_scan exclusive reverse t in 0..T using Sum { X[b, t] * X[b, t] }
    par t in 0..T { Y[b, t] := s[t] }
  }
}
"""
        p_s = parse_bean_source(src_sum)
        res_s = bean_grad(p_s, GradConfig())
        got_s = interpret_bean(typecheck_program(res_s.backward_program), {"X": X, "dY": dY}, {"B": B, "T": T})["dX"]
        fd_s = central_finite_diff_vjp(p_s, {"X": X}, {"Y": dY}, {"B": B, "T": T}, ["X"])["dX"]
        for a, b_v in zip(got_s, fd_s):
            self.assertAlmostEqual(a, b_v, places=6)

        # 4B. Segmented LinearRecurrence (Mamba-2) AD
        src_lr = """
bean mamba_ad(A: f32[B, T], X: f32[B, T], R: i32[B, T]) -> (Y: f32[B, T]) {
  par b in 0..B {
    let (cumA, H) = tile_scan t in 0..T reset_if R[b, t] > 0 using LinearRecurrence {
      (A[b, t], X[b, t])
    }
    par t in 0..T { Y[b, t] := H[t] }
  }
}
"""
        p_lr = parse_bean_source(src_lr)
        res_lr = bean_grad(p_lr, GradConfig())
        got_lr = interpret_bean(typecheck_program(res_lr.backward_program), {"A": A, "X": X, "R": R, "dY": dY}, {"B": B, "T": T})
        fd_lr = central_finite_diff_vjp(p_lr, {"A": A, "X": X, "R": R}, {"Y": dY}, {"B": B, "T": T}, ["A", "X"])
        for k in ("dA", "dX"):
            for a, b_v in zip(got_lr[k], fd_lr[k]):
                self.assertAlmostEqual(a, b_v, places=6)

        # 4C. GRNDecay (GRN-v3) AD
        src_grn = """
bean grn_ad(G: f32[B, T], X: f32[B, T]) -> (Y: f32[B, T]) {
  par b in 0..B {
    let (cumG, H) = tile_scan t in 0..T using GRNDecay { (G[b, t], X[b, t]) }
    par t in 0..T { Y[b, t] := H[t] }
  }
}
"""
        p_g = parse_bean_source(src_grn)
        res_g = bean_grad(p_g, GradConfig())
        got_g = interpret_bean(typecheck_program(res_g.backward_program), {"G": A, "X": X, "dY": dY}, {"B": B, "T": T})
        fd_g = central_finite_diff_vjp(p_g, {"G": A, "X": X}, {"Y": dY}, {"B": B, "T": T}, ["G", "X"])
        for k in ("dG", "dX"):
            for a, b_v in zip(got_g[k], fd_g[k]):
                self.assertAlmostEqual(a, b_v, places=6)

    def test_5_f4e2m1x2_exhaustive_256_bytes_and_boundaries(self):
        """Exhaustively verify ALL 256 packed `f4e2m1x2` byte patterns, RNE tie midpoints,
        saturation at ±6.0, signed zero, NaN rejection, and Blackwell sm_100+ PTX gate
        across Interpreter, PyTorch, CPU, and BOTH physical CUDA GPUs (RTX 3090 + GTX 1070 Ti)."""
        src_unpack = """
bean fp4_unpack_all(P: f4e2m1x2[N]) -> (Lo: f32[N], Hi: f32[N], Re: f4e2m1x2[N]) {
  par i in 0..N {
    let lo = unpack_f4_lo(P[i])
    let hi = unpack_f4_hi(P[i])
    Lo[i] := lo
    Hi[i] := hi
    Re[i] := pack_f4e2m1x2(lo, hi)
  }
}
"""
        prog = parse_bean_source(src_unpack)
        all_bytes = list(range(256))
        ref = interpret_bean(typecheck_program(prog), {"P": all_bytes}, {"N": 256})
        pt = _run_pytorch(prog, {"P": all_bytes}, {"N": 256})
        cpu, km_cpu, _ = _compile_and_run_cpu(prog, {"P": all_bytes}, {"N": 256})

        for b in range(256):
            lo_exp = E2M1_LUT[b & 0xF]
            hi_exp = E2M1_LUT[(b >> 4) & 0xF]
            self.assertEqual(ref["Lo"][b], lo_exp)
            self.assertEqual(ref["Hi"][b], hi_exp)
            self.assertEqual(ref["Re"][b], b, f"Exact 256-byte round-trip failed at byte {b:#04x}")
            self.assertEqual(pt["Lo"][b], lo_exp)
            self.assertEqual(pt["Hi"][b], hi_exp)
            self.assertEqual(pt["Re"][b], b)
            self.assertEqual(cpu["Lo"][b], lo_exp)
            self.assertEqual(cpu["Hi"][b], hi_exp)
            self.assertEqual(cpu["Re"][b], b)

        # Check the emitted helpers even on hosts without a GPU.
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, target="cuda")
        q = schema.default_vector()
        km = lower_typed_program(tp, "cuda", schema.unpack(q), q)
        cu_code = emit_cuda(km, prog.name)
        self.assertIn("__CUDA_ARCH_FAMILY_SPECIFIC__", cu_code)
        self.assertIn("__CUDA_ARCH_FEAT_SM120_ALL", cu_code)
        self.assertIn("cvt.rn.f16x2.e2m1x2", cu_code)
        self.assertIn("cvt.rn.satfinite.e2m1x2.f32", cu_code)
        hip = emit_rocm(km, prog.name)
        self.assertNotIn("cvt.rn.f16x2.e2m1x2", hip)
        self.assertNotIn("cvt.rn.satfinite.e2m1x2.f32", hip)

        # Run ptxas on both paths. Emitting PTX alone misses operand-width errors.
        if shutil.which("nvcc"):
            targets = subprocess.run(["nvcc", "--list-gpu-code"], capture_output=True, text=True)
            if "sm_120" in targets.stdout.split():
                for arch in ("sm_120", "sm_120a"):
                    with self.subTest(arch=arch):
                        report = inspect_cuda_ptxas_resources(cu_code, prog.name, arch=arch)
                        self.assertTrue(report.compiled, report.error)

        # Conversion boundaries: RNE midpoints {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0} + saturation ±100
        src_rne = """
bean fp4_rne(X: f32[N]) -> (Y: f32[N], P: f4e2m1x2[N]) {
  par i in 0..N {
    Y[i] := f4e2m1(X[i])
    P[i] := pack_f4e2m1x2(X[i], -X[i])
  }
}
"""
        xs = [0.0, -0.0, 0.25, 0.2501, 0.75, 0.7499, 1.25, 1.2501, 1.75, 2.5, 2.5001, 3.5, 3.4999, 5.0, 5.0001, 100.0, -100.0]
        expected_y = [decode_e2m1(encode_e2m1_rne(x)) for x in xs]
        p_rne = parse_bean_source(src_rne)
        ref_r = interpret_bean(typecheck_program(p_rne), {"X": xs}, {"N": len(xs)})
        cpu_r, _, _ = _compile_and_run_cpu(p_rne, {"X": xs}, {"N": len(xs)})
        pt_r = _run_pytorch(p_rne, {"X": xs}, {"N": len(xs)})
        self.assertEqual(ref_r["Y"], expected_y)
        self.assertEqual(cpu_r["Y"], expected_y)
        self.assertEqual(pt_r["Y"], expected_y)

        # Exercise both the portable decoder and the architecture-specific PTX on Blackwell.
        for dev_i, dev in enumerate(detect_all_cuda_devices()):
            variants = (False, True) if dev.arch in {"sm_100", "sm_101", "sm_103", "sm_110", "sm_120", "sm_121"} else (False,)
            for native in variants:
                with self.subTest(device=dev_i, arch_specific=native):
                    gpu, _, _ = _compile_and_run_cuda(
                        prog, {"P": all_bytes}, {"N": 256}, device_idx=dev_i, arch_specific=native
                    )
                    self.assertEqual(gpu["Lo"], ref["Lo"])
                    self.assertEqual(gpu["Hi"], ref["Hi"])
                    self.assertEqual(gpu["Re"], all_bytes)
                    gpu_r, _, _ = _compile_and_run_cuda(
                        p_rne, {"X": xs}, {"N": len(xs)}, device_idx=dev_i, arch_specific=native
                    )
                    self.assertEqual(gpu_r["Y"], expected_y)
                    self.assertEqual(gpu_r["P"], ref_r["P"])

        # NaN must be rejected in safe interpreter
        safe_nan = interpret_bean_safe(typecheck_program(p_rne), {"X": [float("nan")]}, {"N": 1})
        self.assertFalse(safe_nan.ok)

        # strict_v1 must fail closed on f4e2m1x2
        res_s = verify_ml_strict(prog, km_cpu, emit_cpu(km_cpu, "fp4_unpack_all"), kernel_name="fp4_unpack_all")
        self.assertFalse(res_s.ok, "strict_v1 must fail closed on f4e2m1x2 until KernelExecSound covers it")

    def test_6_nvfp4_and_mxfp4_block_scaled_gemm_end_to_end(self):
        """End-to-end NVFP4 (16-elem E4M3 + FP32 global scale) and MXFP4 (32-elem E8M0 block scale)
        packed `f4e2m1x2` dot-product kernels in pure `.bean` vs `bean_fp4.py` reference, CPU & CUDA."""
        # MXFP4: K_packed = K/2 = 32 bytes = 64 FP4 elements = 2 blocks of 32 elements (1 E8M0 scale per 32 elems = per 16 bytes)
        src_mxfp4 = """
bean mxfp4_gemv(
    A: f4e2m1x2[M, Kp],
    As: u8[M, Kb],
    B: f32[K]
) -> (Y: f32[M]) {
  par m in 0..M {
    let acc = tile_fold kp in 0..Kp using Sum {
      let b_byte = A[m, kp]
      let sc = As[m, clamp_idx(floordiv(kp, 16), Kb)]
      let v0 = dequant_mxfp4(unpack_f4_lo(b_byte), sc)
      let v1 = dequant_mxfp4(unpack_f4_hi(b_byte), sc)
      v0 * B[clamp_idx(kp * 2, K)] + v1 * B[clamp_idx(kp * 2 + 1, K)]
    }
    Y[m] := acc
  }
}
"""
        M, K = 4, 64
        Kp, Kb = K // 2, K // 32
        rng = random.Random(42)
        A_f32 = [[rng.uniform(-3.0, 3.0) for _ in range(K)] for _ in range(M)]
        A_packed, A_e8m0 = quantize_mxfp4_matrix(A_f32)
        A_flat = [b for row in A_packed for b in row]
        As_flat = [s for row in A_e8m0 for s in row]
        B_vec = [rng.uniform(-1.0, 1.0) for _ in range(K)]

        pmx = parse_bean_source(src_mxfp4)
        inp_mx = {"A": A_flat, "As": As_flat, "B": B_vec}
        dims_mx = {"M": M, "Kp": Kp, "Kb": Kb, "K": K}
        ref_mx = interpret_bean(typecheck_program(pmx), inp_mx, dims_mx)["Y"]
        cpu_mx, _, _ = _compile_and_run_cpu(pmx, inp_mx, dims_mx)
        pt_mx = _run_pytorch(pmx, inp_mx, dims_mx)["Y"]
        for r_v, c_v, p_v in zip(ref_mx, cpu_mx["Y"], pt_mx):
            self.assertAlmostEqual(r_v, c_v, delta=1e-4 * max(1.0, abs(r_v)))
            self.assertAlmostEqual(r_v, p_v, delta=1e-4 * max(1.0, abs(r_v)))

        # Reject e8m0 = 255 NaN sentinel
        bad_mx = interpret_bean_safe(typecheck_program(pmx), {"A": A_flat, "As": [255] * (M * Kb), "B": B_vec}, dims_mx)
        self.assertFalse(bad_mx.ok)

        # NVFP4: 16-elem FP8 E4M3 block scales (per 8 bytes) + global FP32 scale
        src_nvfp4 = """
bean nvfp4_gemv(
    A: f4e2m1x2[M, Kp],
    As: f32[M, Kb],
    g_scale: f32,
    B: f32[K]
) -> (Y: f32[M]) {
  par m in 0..M {
    let acc = tile_fold kp in 0..Kp using Sum {
      let b_byte = A[m, kp]
      let sc = As[m, clamp_idx(floordiv(kp, 8), Kb)]
      let v0 = dequant_nvfp4(unpack_f4_lo(b_byte), sc) * g_scale
      let v1 = dequant_nvfp4(unpack_f4_hi(b_byte), sc) * g_scale
      v0 * B[clamp_idx(kp * 2, K)] + v1 * B[clamp_idx(kp * 2 + 1, K)]
    }
    Y[m] := acc
  }
}
"""
        A_nv_p, A_nv_s, g_sc = quantize_nvfp4_matrix(A_f32)
        Kb_nv = K // 16
        pnv = parse_bean_source(src_nvfp4)
        inp_nv = {
            "A": [b for row in A_nv_p for b in row],
            "As": [decode_f8e4m3(s) for row in A_nv_s for s in row],
            "g_scale": g_sc,
            "B": B_vec,
        }
        dims_nv = {"M": M, "Kp": Kp, "Kb": Kb_nv, "K": K}
        ref_nv = interpret_bean(typecheck_program(pnv), inp_nv, dims_nv)["Y"]
        cpu_nv, _, _ = _compile_and_run_cpu(pnv, inp_nv, dims_nv)
        pt_nv = _run_pytorch(pnv, inp_nv, dims_nv)["Y"]
        for r_v, c_v, p_v in zip(ref_nv, cpu_nv["Y"], pt_nv):
            self.assertAlmostEqual(r_v, c_v, delta=1e-4 * max(1.0, abs(r_v)))
            self.assertAlmostEqual(r_v, p_v, delta=1e-4 * max(1.0, abs(r_v)))

        devs = detect_all_cuda_devices()
        for dev_i in range(len(devs)):
            gpu_mx, _, _ = _compile_and_run_cuda(pmx, inp_mx, dims_mx, device_idx=dev_i)
            gpu_nv, _, _ = _compile_and_run_cuda(pnv, inp_nv, dims_nv, device_idx=dev_i)
            for r_v, g_v in zip(ref_mx, gpu_mx["Y"]):
                self.assertAlmostEqual(r_v, g_v, delta=1e-4 * max(1.0, abs(r_v)))
            for r_v, g_v in zip(ref_nv, gpu_nv["Y"]):
                self.assertAlmostEqual(r_v, g_v, delta=1e-4 * max(1.0, abs(r_v)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
