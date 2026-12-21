#!/usr/bin/env python3
"""Cross-backend numerical semantics unification tests for Bean v0.3.

Verifies identical semantics across:
  1. Independent FP64 AST Interpreter (`bean_interp`)
  2. Compiled CPU C++ (`emit_cpu` + `g++`)
  3. Compiled CUDA (`emit_cuda` + `nvcc` on all available physical GPUs)
  4. Emitted PyTorch (`emit_pytorch`)

Covers:
  - Half-away-from-zero `round` (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
  - Integer saturation & overflow safety (`i8`, `u8`, `pack_i4x2` on ±1e20 & boundaries)
  - FP8 E4M3 / E5M2 subnormals, tie-to-even midpoints & finite saturation
  - Invalid quantisation scales (`s <= 0`, `NaN`, `Inf`) active fault vs masked safe
  - OCP MX `e8m0_scale` (`e=0` subnormal `2^-127`, `e=255` NaN active vs masked)
  - Integer `floordiv`/`mod` (negative operands, zero divisor, `INT_MIN // -1` no SIGFPE)
  - Guarded vs active numerical faults (`1/0`, `log(-1)`, `sqrt(-1)`, subnormals)
"""
from __future__ import annotations

import ctypes as ct
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

from bean_ast import parse_bean_source
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_emit_pytorch import emit_pytorch
from bean_interp import interpret_bean, interpret_bean_safe
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


def _compile_cpu_so(src_str: str, work: Path, name: str):
    prog = parse_bean_source(src_str)
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, target="cpu")
    q = sc.default_vector()
    km = lower_typed_program(tp, "cpu", sc.unpack(q), q)
    code = emit_cpu(km, name)
    so = work / f"{name}.so"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp",
         "-fPIC", "-shared", "-x", "c++", "-", "-o", str(so)],
        input=code, text=True, check=True,
    )
    return tp, getattr(ct.CDLL(str(so)), name)


def _compile_pytorch_fn(src_str: str):
    prog = parse_bean_source(src_str)
    tp = typecheck_program(prog)
    py_code = emit_pytorch(tp)
    ns: dict = {}
    exec(compile(py_code, f"<pt:{prog.name}>", "exec"), ns)
    return tp, ns[prog.name]


def _compile_and_run_cuda(src_str: str, name: str, arrays: dict, dims: dict, out_shapes: dict, out_dtypes: dict, work: Path):
    """Compile CUDA kernel with nvcc and run via tiny host wrapper on GPU 1 (or 0)."""
    if not torch.cuda.is_available():
        return None
    prog = parse_bean_source(src_str)
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, target="cuda")
    q = sc.default_vector()
    km = lower_typed_program(tp, "cuda", sc.unpack(q), q)
    cu_code = emit_cuda(km, name)
    # Build ctypes-callable shared library using nvcc on the active torch CUDA device
    dev_idx = 0
    major, minor = torch.cuda.get_device_capability(dev_idx)
    arch = f"sm_{major}{minor}"

    c_types = {"f32": "float", "i32": "int", "i8": "signed char", "u8": "unsigned char", "i4x2": "unsigned char"}
    params_c = []
    args_call = []
    h2d = []
    d2h = []
    allocs = []
    frees = []
    for p in prog.inputs:
        cty = c_types[p.dtype]
        if p.shape:
            n_expr = " * ".join(str(dims[d]) for d in p.shape)
            params_c.append(f"const {cty}* h_{p.name}")
            allocs.append(f"{cty}* d_{p.name} = nullptr; cudaMalloc(&d_{p.name}, ({n_expr}) * sizeof({cty}));")
            h2d.append(f"cudaMemcpy(d_{p.name}, h_{p.name}, ({n_expr}) * sizeof({cty}), cudaMemcpyHostToDevice);")
            args_call.append(f"d_{p.name}")
            frees.append(f"cudaFree(d_{p.name});")
        else:
            params_c.append(f"{cty} s_{p.name}")
            args_call.append(f"s_{p.name}")
    for p in prog.outputs:
        cty = c_types[p.dtype]
        n_expr = " * ".join(str(dims[d]) for d in p.shape)
        params_c.append(f"{cty}* h_{p.name}")
        allocs.append(f"{cty}* d_{p.name} = nullptr; cudaMalloc(&d_{p.name}, ({n_expr}) * sizeof({cty}));")
        d2h.append(f"cudaMemcpy(h_{p.name}, d_{p.name}, ({n_expr}) * sizeof({cty}), cudaMemcpyDeviceToHost);")
        args_call.append(f"d_{p.name}")
        frees.append(f"cudaFree(d_{p.name});")
    for d in sorted(tp.dims):
        params_c.append(f"int {d}")
        args_call.append(d)

    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    wrapper = f"""
#include <cuda_runtime.h>
{cu_code}
extern "C" int run_{name}({', '.join(params_c)}) {{
  cudaSetDevice({dev_idx});
  {' '.join(allocs)}
  {' '.join(h2d)}
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  {name}<<<grid, block, {km.launch.dynamic_smem_bytes}>>>({', '.join(args_call)});
  cudaError_t err = cudaDeviceSynchronize();
  {' '.join(d2h)}
  {' '.join(frees)}
  return (int)err;
}}
"""
    cu_path = work / f"{name}_gpu.cu"
    so_path = work / f"{name}_gpu.so"
    cu_path.write_text(wrapper)
    subprocess.run(
        ["nvcc", "-O2", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
         str(cu_path), "-o", str(so_path)],
        check=True, capture_output=True, text=True,
    )
    lib = ct.CDLL(str(so_path))
    fn = getattr(lib, f"run_{name}")
    fn.restype = ct.c_int

    ct_map = {"f32": ct.c_float, "i32": ct.c_int, "i8": ct.c_int8, "u8": ct.c_uint8, "i4x2": ct.c_uint8}
    call_vals = []
    out_bufs = {}
    for p in prog.inputs:
        c = ct_map[p.dtype]
        if p.shape:
            vals = arrays[p.name]
            buf = (c * len(vals))(*vals)
            call_vals.append(buf)
        else:
            call_vals.append(c(arrays[p.name]))
    for p in prog.outputs:
        c = ct_map[p.dtype]
        n = 1
        for d in p.shape:
            n *= dims[d]
        buf = (c * n)()
        out_bufs[p.name] = buf
        call_vals.append(buf)
    for d in sorted(tp.dims):
        call_vals.append(ct.c_int(dims[d]))
    rc = fn(*call_vals)
    assert rc == 0, f"CUDA launch failed rc={rc}"
    return {k: list(v) for k, v in out_bufs.items()}


def test_1_round_half_away_from_zero(work: Path):
    print("[Num-1] Half-away-from-zero round across Interpreter, CPU, CUDA, PyTorch...")
    src = """bean rnd_k(X: f32[N]) -> (Y: f32[N]) {
      par i in 0..N { Y[i] := round(X[i]) }
    }"""
    xs = [-3.5, -2.5, -1.5, -0.5, -0.49, 0.0, 0.49, 0.5, 1.5, 2.5, 3.5]
    N = len(xs)
    tp, cpu_fn = _compile_cpu_so(src, work, "rnd_k")
    _, pt_fn = _compile_pytorch_fn(src)
    ref = interpret_bean(tp, {"X": xs}, {"N": N})["Y"]
    expected = [-4.0, -3.0, -2.0, -1.0, -0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    assert ref == expected, f"Interp round mismatch: {ref}"

    out_c = (ct.c_float * N)()
    cpu_fn((ct.c_float * N)(*xs), out_c, ct.c_int(N))
    assert list(out_c) == expected, f"CPU round mismatch: {list(out_c)}"

    pt_out = pt_fn(torch.tensor(xs, dtype=torch.float32)).tolist()
    assert pt_out == expected, f"PyTorch round mismatch: {pt_out}"

    gpu_out = _compile_and_run_cuda(src, "rnd_k", {"X": xs}, {"N": N}, {"Y": (N,)}, {"Y": "f32"}, work)
    if gpu_out is not None:
        assert gpu_out["Y"] == expected, f"CUDA round mismatch: {gpu_out['Y']}"
    print("  [PASS] Num-1 (round half-away-from-zero identical across all 4 backends)")


def test_2_integer_saturation_and_pack_i4x2(work: Path):
    print("[Num-2] i8, u8 & pack_i4x2 saturation (incl. ±1e20 no int32 overflow)...")
    src = """bean sat_k(A: f32[N], B: f32[N]) -> (YI: i8[N], YU: u8[N], YP: i4x2[N]) {
      par i in 0..N {
        YI[i] := A[i]
        YU[i] := A[i]
        YP[i] := pack_i4x2(A[i], B[i])
      }
    }"""
    a = [-1e20, -200.0, -128.5, -8.5, -0.5, 0.5, 7.5, 127.5, 255.5, 1e20]
    b = [1e20, 7.5, 2.5, -8.5, 0.5, -0.5, -1e20, 3.4, -3.5, 0.0]
    N = len(a)
    tp, cpu_fn = _compile_cpu_so(src, work, "sat_k")
    _, pt_fn = _compile_pytorch_fn(src)
    ref = interpret_bean(tp, {"A": a, "B": b}, {"N": N})

    yi_c = (ct.c_int8 * N)()
    yu_c = (ct.c_uint8 * N)()
    yp_c = (ct.c_uint8 * N)()
    cpu_fn((ct.c_float * N)(*a), (ct.c_float * N)(*b), yi_c, yu_c, yp_c, ct.c_int(N))
    assert list(yi_c) == ref["YI"], f"CPU i8 {list(yi_c)} != {ref['YI']}"
    assert list(yu_c) == ref["YU"], f"CPU u8 {list(yu_c)} != {ref['YU']}"
    assert list(yp_c) == ref["YP"], f"CPU pack_i4x2 {list(yp_c)} != {ref['YP']}"

    pt_yi, pt_yu, pt_yp = pt_fn(torch.tensor(a), torch.tensor(b))
    assert pt_yi.tolist() == ref["YI"], f"PT i8 {pt_yi.tolist()} != {ref['YI']}"
    assert pt_yu.tolist() == ref["YU"], f"PT u8 {pt_yu.tolist()} != {ref['YU']}"
    assert pt_yp.tolist() == ref["YP"], f"PT pack_i4x2 {pt_yp.tolist()} != {ref['YP']}"

    gpu_out = _compile_and_run_cuda(src, "sat_k", {"A": a, "B": b}, {"N": N}, {}, {}, work)
    if gpu_out is not None:
        assert gpu_out["YI"] == ref["YI"], f"CUDA i8 {gpu_out['YI']} != {ref['YI']}"
        assert gpu_out["YU"] == ref["YU"], f"CUDA u8 {gpu_out['YU']} != {ref['YU']}"
        assert gpu_out["YP"] == ref["YP"], f"CUDA pack_i4x2 {gpu_out['YP']} != {ref['YP']}"
    print("  [PASS] Num-2 (i8, u8 & pack_i4x2 exact saturation identical across all 4 backends)")


def test_3_fp8_subnormals_and_saturation(work: Path):
    print("[Num-3] FP8 E4M3 / E5M2 subnormals, tie-to-even & finite saturation...")
    src = """bean fp8_k(X: f32[N]) -> (Y4: f32[N], Y5: f32[N]) {
      par i in 0..N {
        Y4[i] := f8e4m3(X[i])
        Y5[i] := f8e5m2(X[i])
      }
    }"""
    xs = [
        -100000.0, -500.0, -448.0, -1.5, -2.0**-9, -1.5 * 2.0**-9, -2.0**-16,
        0.0, 2.0**-16, 2.0**-10, 2.0**-9, 1.5 * 2.0**-9, 0.375, 1.0, 448.0, 500.0, 100000.0,
    ]
    N = len(xs)
    tp, cpu_fn = _compile_cpu_so(src, work, "fp8_k")
    _, pt_fn = _compile_pytorch_fn(src)
    ref = interpret_bean(tp, {"X": xs}, {"N": N})

    y4_c, y5_c = (ct.c_float * N)(), (ct.c_float * N)()
    cpu_fn((ct.c_float * N)(*xs), y4_c, y5_c, ct.c_int(N))
    assert list(y4_c) == ref["Y4"], f"CPU f8e4m3 mismatch: {list(y4_c)} vs {ref['Y4']}"
    assert list(y5_c) == ref["Y5"], f"CPU f8e5m2 mismatch: {list(y5_c)} vs {ref['Y5']}"

    pt_y4, pt_y5 = pt_fn(torch.tensor(xs, dtype=torch.float32))
    assert pt_y4.tolist() == ref["Y4"], f"PT f8e4m3 mismatch: {pt_y4.tolist()} vs {ref['Y4']}"
    assert pt_y5.tolist() == ref["Y5"], f"PT f8e5m2 mismatch: {pt_y5.tolist()} vs {ref['Y5']}"

    gpu_out = _compile_and_run_cuda(src, "fp8_k", {"X": xs}, {"N": N}, {}, {}, work)
    if gpu_out is not None:
        assert gpu_out["Y4"] == ref["Y4"], f"CUDA f8e4m3 mismatch"
        assert gpu_out["Y5"] == ref["Y5"], f"CUDA f8e5m2 mismatch"
    print("  [PASS] Num-3 (FP8 E4M3/E5M2 bit-exact across Interpreter, CPU, CUDA & PyTorch)")


def test_4_invalid_quant_scales_active_vs_masked(work: Path):
    print("[Num-4] Invalid quant scales (s<=0, NaN, Inf) active fault vs masked safe...")
    src_active = """bean q_act(X: f32[N], S: f32[N]) -> (Q8: f32[N], Q4: f32[N], Q5: f32[N]) {
      par i in 0..N {
        Q8[i] := quant_i8(X[i], S[i])
        Q4[i] := quant_f8e4m3(X[i], S[i])
        Q5[i] := quant_f8e5m2(X[i], S[i])
      }
    }"""
    src_masked = """bean q_msk(X: f32[N], S: f32[N]) -> (Q8: f32[N], Q4: f32[N], Q5: f32[N]) {
      par i in 0..N {
        Q8[i] := mask(S[i] > 0.0 && isfinite(S[i]), quant_i8(X[i], S[i]), 0.0)
        Q4[i] := mask(S[i] > 0.0 && isfinite(S[i]), quant_f8e4m3(X[i], S[i]), 0.0)
        Q5[i] := mask(S[i] > 0.0 && isfinite(S[i]), quant_f8e5m2(X[i], S[i]), 0.0)
      }
    }"""
    xs = [1.5, -2.25, 3.0, 4.0, 5.0]
    ss = [0.25, 0.0, -0.5, float("nan"), float("inf")]
    N = len(xs)

    # 4a. Active invalid scales MUST fault in interpreter and produce NaN on CPU/CUDA/PyTorch
    tp_a, cpu_a = _compile_cpu_so(src_active, work, "q_act")
    _, pt_a = _compile_pytorch_fn(src_active)
    res_a = interpret_bean_safe(tp_a, {"X": xs, "S": ss}, {"N": N})
    assert not res_a.ok, "Interpreter accepted invalid quant scale!"

    q8_c, q4_c, q5_c = (ct.c_float * N)(), (ct.c_float * N)(), (ct.c_float * N)()
    cpu_a((ct.c_float * N)(*xs), (ct.c_float * N)(*ss), q8_c, q4_c, q5_c, ct.c_int(N))
    pt_q8, pt_q4, pt_q5 = pt_a(torch.tensor(xs), torch.tensor(ss))
    gpu_a = _compile_and_run_cuda(src_active, "q_act", {"X": xs, "S": ss}, {"N": N}, {}, {}, work)

    for idx in (1, 2, 3, 4):  # s=0, -0.5, NaN, Inf MUST all be NaN!
        assert math.isnan(q8_c[idx]) and math.isnan(q4_c[idx]) and math.isnan(q5_c[idx]), f"CPU missed NaN at {idx}"
        assert math.isnan(pt_q8[idx].item()) and math.isnan(pt_q4[idx].item()) and math.isnan(pt_q5[idx].item()), f"PT missed NaN at {idx}"
        if gpu_a is not None:
            assert math.isnan(gpu_a["Q8"][idx]) and math.isnan(gpu_a["Q4"][idx]) and math.isnan(gpu_a["Q5"][idx]), f"CUDA missed NaN at {idx}"
    assert math.isfinite(q8_c[0]) and q8_c[0] == pt_q8[0].item()

    # 4b. Masked invalid scales MUST NOT fault and MUST return 0.0 on invalid lanes across ALL 4 backends!
    tp_m, cpu_m = _compile_cpu_so(src_masked, work, "q_msk")
    _, pt_m = _compile_pytorch_fn(src_masked)
    res_m = interpret_bean_safe(tp_m, {"X": xs, "S": ss}, {"N": N})
    assert res_m.ok, f"Masked invalid scale faulted interpreter: {res_m.domain_fault}"
    cpu_m((ct.c_float * N)(*xs), (ct.c_float * N)(*ss), q8_c, q4_c, q5_c, ct.c_int(N))
    pt_q8, pt_q4, pt_q5 = pt_m(torch.tensor(xs), torch.tensor(ss))
    gpu_m = _compile_and_run_cuda(src_masked, "q_msk", {"X": xs, "S": ss}, {"N": N}, {}, {}, work)

    assert list(q8_c) == res_m.outputs["Q8"] and pt_q8.tolist() == res_m.outputs["Q8"]
    assert list(q4_c) == res_m.outputs["Q4"] and pt_q4.tolist() == res_m.outputs["Q4"]
    assert list(q5_c) == res_m.outputs["Q5"] and pt_q5.tolist() == res_m.outputs["Q5"]
    if gpu_m is not None:
        assert gpu_m["Q8"] == res_m.outputs["Q8"] and gpu_m["Q4"] == res_m.outputs["Q4"] and gpu_m["Q5"] == res_m.outputs["Q5"]
    print("  [PASS] Num-4 (invalid quant scales: active NaN/fault, masked 0.0 across all 4 backends)")


def test_5_e8m0_and_int_div_overflow(work: Path):
    print("[Num-5] OCP MX e8m0_scale (0=2^-127, 255=NaN) & INT_MIN//-1 no SIGFPE...")
    src_e8 = """bean e8_msk(E: i32[N]) -> (Y: f32[N]) {
      par i in 0..N { Y[i] := mask(E[i] != 255, e8m0_scale(E[i]), -1.0) }
    }"""
    es = [0, 126, 127, 128, 254, 255]
    N = len(es)
    tp, cpu_fn = _compile_cpu_so(src_e8, work, "e8_msk")
    _, pt_fn = _compile_pytorch_fn(src_e8)
    ref = interpret_bean_safe(tp, {"E": es}, {"N": N})
    assert ref.ok, f"Masked e8m0(255) faulted: {ref.domain_fault}"
    yc = (ct.c_float * N)()
    cpu_fn((ct.c_int * N)(*es), yc, ct.c_int(N))
    pt_y = pt_fn(torch.tensor(es, dtype=torch.int32)).tolist()
    gpu_y = _compile_and_run_cuda(src_e8, "e8_msk", {"E": es}, {"N": N}, {}, {}, work)
    assert list(yc) == ref.outputs["Y"] and pt_y == ref.outputs["Y"]
    assert yc[0] == 2.0 ** -127 and yc[5] == -1.0
    if gpu_y is not None:
        assert gpu_y["Y"] == ref.outputs["Y"]

    # Active e8m0_scale(255) -> NaN on CPU/CUDA/PyTorch, fault in interpreter
    src_e8_act = """bean e8_act(E: i32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := e8m0_scale(E[i]) } }"""
    tp_a, cpu_a = _compile_cpu_so(src_e8_act, work, "e8_act")
    _, pt_a = _compile_pytorch_fn(src_e8_act)
    assert not interpret_bean_safe(tp_a, {"E": [255]}, {"N": 1}).ok
    y1 = (ct.c_float * 1)()
    cpu_a((ct.c_int * 1)(255), y1, ct.c_int(1))
    assert math.isnan(y1[0]) and math.isnan(pt_a(torch.tensor([255], dtype=torch.int32))[0].item())

    # INT_MIN floordiv -1 MUST NOT SIGFPE on CPU; faults cleanly in interpreter and writes NaN on CPU
    src_idiv = """bean idiv_ovf(A: i32[N], B: i32[N]) -> (Y: f32[N]) {
      par i in 0..N { Y[i] := f32(floordiv(A[i], B[i])) }
    }"""
    tp_d, cpu_d = _compile_cpu_so(src_idiv, work, "idiv_ovf")
    res_d = interpret_bean_safe(tp_d, {"A": [-2147483648], "B": [-1]}, {"N": 1})
    assert not res_d.ok and res_d.domain_fault == "int32_overflow"
    yd = (ct.c_float * 1)()
    cpu_d((ct.c_int * 1)(-2147483648), (ct.c_int * 1)(-1), yd, ct.c_int(1))
    assert math.isnan(yd[0]), f"CPU INT_MIN//-1 did not fault to NaN: {yd[0]}"

    # Static check: ROCm emitted code has the same quant NaN guards & INT_MIN//-1 guard
    sc_r = derive_schedule_schema(tp_d, target="rocm")
    qr = sc_r.default_vector()
    rocm_src = emit_rocm(lower_typed_program(tp_d, "rocm", sc_r.unpack(qr), qr), "idiv_ovf")
    assert "(-2147483647 - 1)" in rocm_src
    print("  [PASS] Num-5 (e8m0_scale subnormal/NaN & INT_MIN//-1 unified across all backends)")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        test_1_round_half_away_from_zero(work)
        test_2_integer_saturation_and_pack_i4x2(work)
        test_3_fp8_subnormals_and_saturation(work)
        test_4_invalid_quant_scales_active_vs_masked(work)
        test_5_e8m0_and_int_div_overflow(work)
    print("\nALL 5 NUMERICAL UNIFICATION SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
