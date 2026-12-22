"""Bean v0.4 P1-7 Comprehensive Test Suite — Generalised `contract()` Operands.

Tests:
  1. All 4 GEMM layouts (NN, NT, TN, TT) + optional `^T` + swapped operands + `permute()` views
     + negative typecheck rejections (0 slices, 2 slices, mismatched K dim).
  2. Batched 3D & 4D contractions with non-trailing `:` axes (`A[b, :, m]`, `B[b, h, :, n]`).
  3. Pattern-2 streaming contract-folds (`OnlineLSE` / `Sum`) with NN & TN layouts.
  4. Irregular non-divisible shapes (`M=37, N=41, K=53`) across FP32, BF16, and FP16.
  5. Differential parity: FP64 interpreter == CPU == PyTorch == Triton == RTX 3090 CUDA
     (both FMA and TC-MMA `m16n8k16` with `smem_prec="f32"` & `"native"`, XOR swizzle,
      `pipe_stages=2`, and Split-K workspace/atomic).
  6. ROCm HIP codegen verification (FMA + CDNA MFMA, zero materialised transpose).
  7. Representative Llama Linear Backward megakernel (`dX = dY @ W` NN + `dW = dY^T @ X` TN
     in one `MegaGraph`, 0 transpose nodes, 0 transpose scratch buffers) verified against
     `torch.autograd` on physical RTX 3090!
"""

from __future__ import annotations

import ctypes as ct
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "runtime")]

import torch

from bean_ast import BeanCompileError, parse_bean_source
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_emit_pytorch import emit_pytorch
from bean_emit_triton import TritonSchedule, compile_triton_callable, emit_triton
from bean_hw import get_hardware_profile
from bean_interp import (
    bf16_u16_to_f32,
    f16_u16_to_f32,
    f32_to_bf16_u16,
    f32_to_f16_u16,
    interpret_bean,
)
from bean_lower import lower_typed_program
from bean_mega_emit import emit_mega_cuda
from bean_mega_ir import BufferBinding, MegaBuffer, MegaEdge, MegaGraph, MegaNode
from bean_sched import MegaEnvelope, derive_schedule_schema
from bean_typecheck import typecheck_program


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_gxx() -> bool:
    return shutil.which("g++") is not None


def _has_rtx3090() -> bool:
    if not _has_nvcc():
        return False
    try:
        if not torch.cuda.is_available():
            return False
        cc = torch.cuda.get_device_capability(0)
        return (cc[0] * 10 + cc[1]) >= 80
    except Exception:
        return False


def _has_triton() -> bool:
    if not _has_rtx3090():
        return False
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


def _torch_dtype(dt: str) -> torch.dtype:
    return {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16, "i32": torch.int32}[dt]


def _tensor_to_interp_list(t: torch.Tensor, dt: str) -> List[float]:
    flat = t.detach().cpu().contiguous().reshape(-1)
    if dt == "bf16":
        u16 = flat.view(torch.uint16).tolist()
        return [bf16_u16_to_f32(int(x)) for x in u16]
    if dt == "f16":
        u16 = flat.view(torch.uint16).tolist()
        return [f16_u16_to_f32(int(x)) for x in u16]
    return [float(x) for x in flat.float().tolist()]


def _run_pytorch_emitter(tp, tensor_args: List[torch.Tensor]) -> torch.Tensor:
    src = emit_pytorch(tp, "bean_pt_fn")
    assert ".contiguous()" not in src, f"PyTorch emitter unexpectedly materialised transpose copy:\n{src}"
    ns: Dict[str, Any] = {}
    exec(src, ns)
    res = ns["bean_pt_fn"](*tensor_args)
    return res[0] if isinstance(res, tuple) else res


def _run_cpu_compiled(tp, inputs_t: Dict[str, torch.Tensor], dims: Dict[str, int], td: Path, stem: str) -> Dict[str, torch.Tensor]:
    schema = derive_schedule_schema(tp, "cpu")
    q = schema.default_vector()
    sched = schema.unpack(q)
    km = lower_typed_program(tp, "cpu", sched, q)
    cpp_src = emit_cpu(km, stem)
    # Verify zero temporary transposed buffer allocation inside the emitted kernel function body
    fn_body = cpp_src.split(f"void {stem}(")[1]
    assert "malloc" not in fn_body and "new " not in fn_body and "std::vector" not in fn_body
    cpp_p = td / f"{stem}.cpp"
    so_p = td / f"{stem}.so"
    cpp_p.write_text(cpp_src, encoding="utf-8")
    subprocess.run(
        ["g++", "-std=c++17", "-O3", "-fopenmp", "-mavx2", "-mfma", "-shared", "-fPIC", str(cpp_p), "-o", str(so_p)],
        check=True, capture_output=True, text=True,
    )
    lib = ct.CDLL(str(so_p))
    fn = getattr(lib, f"{stem}_dispatch")
    fn.argtypes = [ct.POINTER(ct.c_void_p)]
    fn.restype = None

    ptrs: List[int] = []
    keepalive: List[Any] = []
    out_tensors: Dict[str, torch.Tensor] = {}

    for p in km.params:
        if p.is_output:
            shape = tuple(int(s) if s.isdigit() else dims[s] for s in p.shape)
            t = torch.zeros(shape, dtype=_torch_dtype(p.dtype), device="cpu").contiguous()
            out_tensors[p.name] = t
            keepalive.append(t)
            ptrs.append(t.data_ptr())
        else:
            t = inputs_t[p.name].detach().cpu().contiguous()
            keepalive.append(t)
            ptrs.append(t.data_ptr())
    for d in km.dim_args:
        iv = ct.c_int(int(dims[d]))
        keepalive.append(iv)
        ptrs.append(ct.addressof(iv))

    arr = (ct.c_void_p * len(ptrs))(*ptrs)
    fn(arr)
    return out_tensors


def _c_param_type(p) -> str:
    base = {"f32": "float", "f16": "unsigned short", "bf16": "unsigned short", "i32": "int", "i8": "signed char", "u8": "unsigned char"}[p.dtype]
    if not p.shape:
        return base
    return f"{base}*" if p.is_output else f"const {base}*"


def _run_cuda_compiled(
    tp,
    inputs_t: Dict[str, torch.Tensor],
    dims: Dict[str, int],
    td: Path,
    stem: str,
    sched_overrides: Dict[str, Any] | None = None,
    arch: str = "sm_86",
) -> Tuple[Dict[str, torch.Tensor], str]:
    schema = derive_schedule_schema(tp, "cuda")
    q = schema.default_vector()
    sched = schema.unpack(q)
    if sched_overrides:
        sched.update(sched_overrides)
    km = lower_typed_program(tp, "cuda", sched, q)
    cu_src = emit_cuda(km, stem)

    # Append a clean C launcher trampoline around the emitted `__global__` kernel
    sig_parts = [f"{_c_param_type(p)} {p.name}" for p in km.params if p.name != "__bean_sk_ws"]
    sig_parts += [f"int {d}" for d in km.dim_args]
    call_parts = [p.name for p in km.params if p.name != "__bean_sk_ws"] + list(km.dim_args)
    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    smem = int(km.launch.dynamic_smem_bytes)
    launcher_cu = f"""
extern "C" int {stem}_launch({', '.join(sig_parts)}, cudaStream_t stream) {{
  dim3 grid((unsigned int)({gx}), (unsigned int)({gy}), (unsigned int)({gz}));
  dim3 block({bx}u, {by}u, {bz}u);
  if ({smem} > 49152) {{
    cudaFuncSetAttribute({stem}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});
  }}
  {stem}<<<grid, block, {smem}, stream>>>({', '.join(call_parts)});
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : (int)err;
}}
"""
    cu_p = td / f"{stem}.cu"
    so_p = td / f"{stem}.so"
    cu_p.write_text(cu_src + "\n" + launcher_cu, encoding="utf-8")
    subprocess.run(
        ["nvcc", "-std=c++17", "-O3", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
        check=True, capture_output=True, text=True,
    )
    lib = ct.CDLL(str(so_p))
    fn = getattr(lib, f"{stem}_launch")
    fn.restype = ct.c_int

    c_args: List[Any] = []
    out_tensors: Dict[str, torch.Tensor] = {}
    keepalive: List[Any] = []
    for p in km.params:
        if p.name == "__bean_sk_ws":
            continue
        if p.is_output:
            shape = tuple(int(s) if s.isdigit() else dims[s] for s in p.shape)
            t = torch.zeros(shape, dtype=_torch_dtype(p.dtype), device="cuda").contiguous()
            out_tensors[p.name] = t
            keepalive.append(t)
            c_args.append(ct.c_void_p(t.data_ptr()))
        else:
            t = inputs_t[p.name].detach().cuda().contiguous()
            keepalive.append(t)
            c_args.append(ct.c_void_p(t.data_ptr()))
    for d in km.dim_args:
        c_args.append(ct.c_int(int(dims[d])))
    c_args.append(ct.c_void_p(0))  # default CUDA stream

    rc = fn(*c_args)
    torch.cuda.synchronize()
    assert rc == 0, f"CUDA launch {stem} returned error {rc}"
    return out_tensors, cu_src


# ============================================================================
# Bean Kernel Specifications for Generalised `contract()` Layouts
# ============================================================================

def _gemm_bean(dtype: str, layout: str, transpose_mark: str = "") -> str:
    """Build 2D GEMM `.bean` program for NN, NT, TN, TT with optional `^T` annotation."""
    if layout == "NT":
        a_sh, b_sh = "[M, K]", "[N, K]"
        lhs_s, rhs_s = "A[m, :]", f"B[n, :]{transpose_mark}"
    elif layout == "NN":
        a_sh, b_sh = "[M, K]", "[K, N]"
        lhs_s, rhs_s = "A[m, :]", f"B[:, n]{transpose_mark}"
    elif layout == "TN":
        a_sh, b_sh = "[K, M]", "[K, N]"
        lhs_s, rhs_s = f"A[:, m]{transpose_mark}", "B[:, n]"
    elif layout == "TT":
        a_sh, b_sh = "[K, M]", "[N, K]"
        lhs_s, rhs_s = "A[:, m]", f"B[n, :]{transpose_mark}"
    else:
        raise ValueError(layout)
    return f"""
bean gemm_{layout.lower()}_{dtype}(A: {dtype}{a_sh}, B: {dtype}{b_sh}) -> (C: {dtype}[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := contract({lhs_s}, {rhs_s})
    }}
  }}
}}
"""


GEMM_3D_TN_BEAN = """
bean bmm_3d_tn(A: {dt}[B, K, M], B_mat: {dt}[B, K, N]) -> (C: {dt}[B, M, N]) {{
  par b in 0..B {{
    par m in 0..M {{
      par n in 0..N {{
        C[b, m, n] := contract(A[b, :, m], B_mat[b, :, n])
      }}
    }}
  }}
}}
"""

GEMM_4D_NN_BEAN = """
bean bmm_4d_nn(A: {dt}[B, H, M, K], B_mat: {dt}[B, H, K, N]) -> (C: {dt}[B, H, M, N]) {{
  par b in 0..B {{
    par h in 0..H {{
      par m in 0..M {{
        par n in 0..N {{
          C[b, h, m, n] := contract(A[b, h, m, :], B_mat[b, h, :, n])
        }}
      }}
    }}
  }}
}}
"""

GEMM_4D_TN_BEAN = """
bean bmm_4d_tn(A: {dt}[B, H, K, M], B_mat: {dt}[B, H, K, N]) -> (C: {dt}[B, H, M, N]) {{
  par b in 0..B {{
    par h in 0..H {{
      par m in 0..M {{
        par n in 0..N {{
          C[b, h, m, n] := contract(A[b, h, :, m], B_mat[b, h, :, n])
        }}
      }}
    }}
  }}
}}
"""

GEMM_SWAPPED_TN_BEAN = """
bean gemm_swapped_tn(A: {dt}[K, M], B: {dt}[K, N]) -> (C: {dt}[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := contract(B[:, n], A[:, m])
    }}
  }}
}}
"""

GEMM_PERMUTE_VIEW_BEAN = """
bean gemm_permute_view(A: f32[K, M], B: f32[K, N]) -> (C: f32[M, N]) {
  let At = permute(A, 1, 0)
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(At[m, :], B[:, n])
    }
  }
}
"""

P2_FOLD_NN_BEAN = """
bean p2_lse_nn(H: {dt}[T, D], W: {dt}[D, V]) -> (LSE: f32[T]) {{
  par t in 0..T {{
    let (m, l) = tile_fold v in 0..V using OnlineLSE {{
      let z = contract(H[t, :], W[:, v])
      lift_lse(z)
    }}
    LSE[t] := m + log(l)
  }}
}}
"""

P2_FOLD_TN_BEAN = """
bean p2_sum_tn(H: {dt}[D, T], W: {dt}[D, V]) -> (S: f32[T]) {{
  par t in 0..T {{
    let s = tile_fold v in 0..V using Sum {{
      let z = contract(H[:, t], W[:, v])
      z * z
    }}
    S[t] := s
  }}
}}
"""

# Representative Llama Linear Backward kernels (0 transpose stages, 0 transpose scratch!)
LINEAR_BWD_DX_BEAN = """
bean llama_linear_bwd_dx(dY: {dt}[B, N], W: {dt}[N, K]) -> (dX: {dt}[B, K]) {{
  par b in 0..B {{
    par k in 0..K {{
      dX[b, k] := contract(dY[b, :], W[:, k])
    }}
  }}
}}
"""

LINEAR_BWD_DW_BEAN = """
bean llama_linear_bwd_dw(dY: {dt}[B, N], X: {dt}[B, K]) -> (dW: {dt}[N, K]) {{
  par n in 0..N {{
    par k in 0..K {{
      dW[n, k] := contract(dY[:, n], X[:, k])
    }}
  }}
}}
"""


def _ref_gemm_torch(A: torch.Tensor, B: torch.Tensor, layout: str) -> torch.Tensor:
    a32, b32 = A.float(), B.float()
    if layout == "NT":
        return a32 @ b32.transpose(-1, -2)
    if layout == "NN":
        return a32 @ b32
    if layout == "TN":
        return a32.transpose(-1, -2) @ b32
    if layout == "TT":
        return a32.transpose(-1, -2) @ b32.transpose(-1, -2)
    raise ValueError(layout)


class TestGeneralisedContractOperands(unittest.TestCase):
    """P1-7: Generalised `contract()` operands across ALL layouts and ALL backends."""

    # ------------------------------------------------------------------
    # 1. Parser & Typechecker Validation (Positive + Negative)
    # ------------------------------------------------------------------
    def test_01_ast_typecheck_all_layouts_and_rejections(self) -> None:
        for layout, tmark, exp_lk, exp_rk in (
            ("NT", "^T", 1, 1),
            ("NT", "",   1, 1),
            ("NN", "",   1, 0),
            ("NN", "^T", 1, 0),
            ("TN", "",   0, 0),
            ("TN", "^T", 0, 0),
            ("TT", "^T", 0, 1),
            ("TT", "",   0, 1),
        ):
            prog = parse_bean_source(_gemm_bean("f32", layout, tmark))
            tp = typecheck_program(prog)
            self.assertEqual(len(tp.contracts), 1)
            ci = next(iter(tp.contracts.values()))
            self.assertEqual(ci.lhs_k_axis_resolved, exp_lk, f"{layout} {tmark}")
            self.assertEqual(ci.rhs_k_axis_resolved, exp_rk, f"{layout} {tmark}")
            self.assertEqual(ci.layout_2d, layout)

        # 3D and 4D non-trailing contraction axes
        tp3 = typecheck_program(parse_bean_source(GEMM_3D_TN_BEAN.format(dt="f32")))
        ci3 = next(iter(tp3.contracts.values()))
        self.assertEqual((ci3.lhs_k_axis_resolved, ci3.rhs_k_axis_resolved), (1, 1))
        self.assertEqual(ci3.k_dim, "K")

        tp4 = typecheck_program(parse_bean_source(GEMM_4D_NN_BEAN.format(dt="bf16")))
        ci4 = next(iter(tp4.contracts.values()))
        self.assertEqual((ci4.lhs_k_axis_resolved, ci4.rhs_k_axis_resolved), (3, 2))
        self.assertEqual(ci4.k_dim, "K")

        # Negative: 0 slices
        with self.assertRaises(BeanCompileError):
            typecheck_program(parse_bean_source("""
bean bad0(A: f32[M, K], B: f32[K, N]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, m], B[:, n]) } }
}
"""))
        # Negative: 2 slices
        with self.assertRaises(BeanCompileError):
            typecheck_program(parse_bean_source("""
bean bad2(A: f32[M, K], B: f32[K, N]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[:, :], B[:, n]) } }
}
"""))
        # Negative: mismatched K dim on non-trailing axis
        with self.assertRaises(BeanCompileError):
            typecheck_program(parse_bean_source("""
bean badk(A: f32[K, M], B: f32[N, K]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[:, m], B[:, n]) } }
}
"""))

    # ------------------------------------------------------------------
    # 2. All 4 GEMM Layouts (NN, NT, TN, TT) + Irregular Shape (37x41x53)
    #    FP64 Interpreter == CPU == PyTorch == Triton == CUDA (FMA + TC-MMA)
    # ------------------------------------------------------------------
    def test_02_all_four_layouts_irregular_all_backends_fp32(self) -> None:
        M, N, K = 37, 41, 53
        torch.manual_seed(107)
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            for layout, tmark in (("NN", ""), ("NT", "^T"), ("TN", ""), ("TT", "^T")):
                tp = typecheck_program(parse_bean_source(_gemm_bean("f32", layout, tmark)))
                a_shape = (M, K) if layout[0] == "N" else (K, M)
                b_shape = (K, N) if layout[1] == "N" else (N, K)
                A = torch.randn(a_shape, dtype=torch.float32) * 0.3
                B = torch.randn(b_shape, dtype=torch.float32) * 0.3
                dims = {"M": M, "N": N, "K": K}

                # 1. FP64 Interpreter oracle
                interp_out = interpret_bean(
                    tp,
                    {"A": _tensor_to_interp_list(A, "f32"), "B": _tensor_to_interp_list(B, "f32")},
                    dims,
                )["C"]
                ref_interp = torch.tensor(interp_out, dtype=torch.float32).reshape(M, N)
                ref_torch = _ref_gemm_torch(A, B, layout)
                self.assertLess((ref_interp - ref_torch).abs().max().item(), 1e-5, f"{layout} interp vs torch")

                # 2. PyTorch emitter (zero-copy views)
                pt_out = _run_pytorch_emitter(tp, [A, B])
                self.assertLess((pt_out - ref_interp).abs().max().item(), 1e-5, f"{layout} pytorch")

                # 3. CPU compiled backend (strided dot without transpose buffer)
                if _has_gxx():
                    cpu_out = _run_cpu_compiled(tp, {"A": A, "B": B}, dims, td, f"cpu_{layout}_f32")["C"]
                    self.assertLess((cpu_out - ref_interp).abs().max().item(), 1e-5, f"{layout} cpu")

                # 4. Triton GPU backend
                if _has_triton():
                    tr_fn = compile_triton_callable(tp, TritonSchedule(block_m=32, block_n=32, block_k=32))
                    tr_out = tr_fn(A.cuda(), B.cuda()).cpu()
                    self.assertLess((tr_out - ref_interp).abs().max().item(), 1e-4, f"{layout} triton")

                # 5. Physical RTX 3090 CUDA FMA backend
                if _has_rtx3090():
                    cu_out, cu_src = _run_cuda_compiled(
                        tp, {"A": A, "B": B}, dims, td, f"cu_{layout}_f32",
                        sched_overrides={"p0.tile_m": 16, "p1.tile_n": 16, "c0.tile_k": 16, "c0.swz_B": 2},
                    )
                    self.assertLess((cu_out["C"].cpu() - ref_interp).abs().max().item(), 1e-4, f"{layout} cuda fma")

    def test_03_all_four_layouts_bf16_fp16_tcmma_and_fma(self) -> None:
        """Irregular shapes (M=37, N=41, K=53) in BF16 & FP16 across FMA, TC-MMA f32-SMEM,
        TC-MMA native-SMEM + XOR swizzle + 2-stage pipeline, CPU, PyTorch, Triton, and Interpreter."""
        M, N, K = 37, 41, 53
        torch.manual_seed(207)
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            for dt in ("bf16", "f16"):
                tol = 3e-2 if dt == "bf16" else 1e-2
                for layout in ("NN", "NT", "TN", "TT"):
                    tp = typecheck_program(parse_bean_source(_gemm_bean(dt, layout, "^T" if layout[1] == "T" else "")))
                    a_shape = (M, K) if layout[0] == "N" else (K, M)
                    b_shape = (K, N) if layout[1] == "N" else (N, K)
                    A = (torch.randn(a_shape, dtype=torch.float32) * 0.25).to(_torch_dtype(dt))
                    B = (torch.randn(b_shape, dtype=torch.float32) * 0.25).to(_torch_dtype(dt))
                    dims = {"M": M, "N": N, "K": K}

                    interp_out = interpret_bean(
                        tp,
                        {"A": _tensor_to_interp_list(A, dt), "B": _tensor_to_interp_list(B, dt)},
                        dims,
                    )["C"]
                    ref_interp = torch.tensor(interp_out, dtype=torch.float32).reshape(M, N)

                    pt_out = _run_pytorch_emitter(tp, [A, B]).float()
                    self.assertLess((pt_out - ref_interp).abs().max().item(), tol, f"{dt} {layout} pytorch")

                    if _has_gxx():
                        cpu_out = _run_cpu_compiled(tp, {"A": A, "B": B}, dims, td, f"cpu_{layout}_{dt}")["C"].float()
                        self.assertLess((cpu_out - ref_interp).abs().max().item(), tol, f"{dt} {layout} cpu")

                    if _has_triton():
                        tr_fn = compile_triton_callable(tp, TritonSchedule(block_m=32, block_n=32, block_k=32))
                        tr_out = tr_fn(A.cuda(), B.cuda()).float().cpu()
                        self.assertLess((tr_out - ref_interp).abs().max().item(), tol, f"{dt} {layout} triton")

                    if _has_rtx3090():
                        # (a) FMA mode
                        cu_fma, _ = _run_cuda_compiled(
                            tp, {"A": A, "B": B}, dims, td, f"cu_{layout}_{dt}_fma",
                            sched_overrides={"c0.mma_mode": "fma", "p0.tile_m": 16, "p1.tile_n": 16, "c0.tile_k": 16},
                        )
                        self.assertLess((cu_fma["C"].float().cpu() - ref_interp).abs().max().item(), tol, f"{dt} {layout} cuda fma")

                        # (b) Legacy 16x16 TC-MMA mode (f32 SMEM)
                        cu_leg, _ = _run_cuda_compiled(
                            tp, {"A": A, "B": B}, dims, td, f"cu_{layout}_{dt}_tc16",
                            sched_overrides={
                                "c0.mma_mode": "tc_mma", "p0.tile_m": 16, "p1.tile_n": 16,
                                "p0.warps_m": 1, "p1.warps_n": 2, "c0.smem_prec": "f32",
                                "c0.pipe_stages": 1, "c0.tile_k": 16,
                            },
                        )
                        self.assertLess((cu_leg["C"].float().cpu() - ref_interp).abs().max().item(), tol, f"{dt} {layout} cuda tc16")

                        # (c) Multi-warp TC-MMA with native SMEM + XOR swizzle + 2-stage pipeline + m16n8k16!
                        cu_mw, cu_src = _run_cuda_compiled(
                            tp, {"A": A, "B": B}, dims, td, f"cu_{layout}_{dt}_tcmw",
                            sched_overrides={
                                "c0.mma_mode": "tc_mma", "p0.tile_m": 32, "p1.tile_n": 32,
                                "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native",
                                "c0.pipe_stages": 2, "c0.tile_k": 32, "c0.swz_B": 2,
                            },
                        )
                        self.assertIn("mma.sync.aligned.m16n8k16", cu_src)
                        self.assertLess((cu_mw["C"].float().cpu() - ref_interp).abs().max().item(), tol, f"{dt} {layout} cuda tcmw native")

    # ------------------------------------------------------------------
    # 3. Higher-Rank Batched 3D & 4D Contractions, Swapped Operands, Permute Views
    # ------------------------------------------------------------------
    def test_04_batched_3d_4d_swapped_and_permute_views(self) -> None:
        torch.manual_seed(307)
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)

            # (A) 3D batched TN: contract(A[b, :, m], B_mat[b, :, n]) in BF16 (TC-MMA native + CPU + PyTorch + Triton)
            B_d, M, N, K = 3, 21, 19, 27
            tp3 = typecheck_program(parse_bean_source(GEMM_3D_TN_BEAN.format(dt="bf16")))
            A3 = (torch.randn((B_d, K, M), dtype=torch.float32) * 0.25).to(torch.bfloat16)
            B3 = (torch.randn((B_d, K, N), dtype=torch.float32) * 0.25).to(torch.bfloat16)
            dims3 = {"B": B_d, "M": M, "N": N, "K": K}
            ref3 = torch.tensor(
                interpret_bean(tp3, {"A": _tensor_to_interp_list(A3, "bf16"), "B_mat": _tensor_to_interp_list(B3, "bf16")}, dims3)["C"],
                dtype=torch.float32,
            ).reshape(B_d, M, N)
            self.assertLess((_run_pytorch_emitter(tp3, [A3, B3]).float() - ref3).abs().max().item(), 3e-2)
            if _has_gxx():
                c3 = _run_cpu_compiled(tp3, {"A": A3, "B_mat": B3}, dims3, td, "cpu_3d_tn")["C"].float()
                self.assertLess((c3 - ref3).abs().max().item(), 3e-2)
            if _has_triton():
                tr3 = compile_triton_callable(tp3, TritonSchedule(block_m=32, block_n=32, block_k=32))
                self.assertLess((tr3(A3.cuda(), B3.cuda()).float().cpu() - ref3).abs().max().item(), 3e-2)
            if _has_rtx3090():
                g3, _ = _run_cuda_compiled(
                    tp3, {"A": A3, "B_mat": B3}, dims3, td, "cu_3d_tn_tc",
                    sched_overrides={
                        "c0.mma_mode": "tc_mma", "p1.tile_m": 32, "p2.tile_n": 32,
                        "p1.warps_m": 2, "p2.warps_n": 2, "c0.smem_prec": "native",
                        "c0.pipe_stages": 2, "c0.tile_k": 32, "c0.swz_B": 2,
                    },
                )
                self.assertLess((g3["C"].float().cpu() - ref3).abs().max().item(), 3e-2)

            # (B) 4D batched NN & TN: contract(A[b, h, m, :], B_mat[b, h, :, n]) and contract(A[b, h, :, m], B_mat[b, h, :, n])
            B_d, H_d, M4, N4, K4 = 2, 3, 19, 23, 29
            dims4 = {"B": B_d, "H": H_d, "M": M4, "N": N4, "K": K4}
            for tag, src_t, a_sh in (
                ("4d_nn", GEMM_4D_NN_BEAN, (B_d, H_d, M4, K4)),
                ("4d_tn", GEMM_4D_TN_BEAN, (B_d, H_d, K4, M4)),
            ):
                tp4 = typecheck_program(parse_bean_source(src_t.format(dt="f32")))
                A4 = torch.randn(a_sh, dtype=torch.float32) * 0.25
                B4 = torch.randn((B_d, H_d, K4, N4), dtype=torch.float32) * 0.25
                ref4 = torch.tensor(
                    interpret_bean(tp4, {"A": _tensor_to_interp_list(A4, "f32"), "B_mat": _tensor_to_interp_list(B4, "f32")}, dims4)["C"],
                    dtype=torch.float32,
                ).reshape(B_d, H_d, M4, N4)
                self.assertLess((_run_pytorch_emitter(tp4, [A4, B4]) - ref4).abs().max().item(), 1e-5, f"{tag} pt")
                if _has_gxx():
                    c4 = _run_cpu_compiled(tp4, {"A": A4, "B_mat": B4}, dims4, td, f"cpu_{tag}")["C"]
                    self.assertLess((c4 - ref4).abs().max().item(), 1e-5, f"{tag} cpu")
                if _has_triton():
                    tr4 = compile_triton_callable(tp4, TritonSchedule(block_m=32, block_n=32, block_k=32))
                    self.assertLess((tr4(A4.cuda(), B4.cuda()).cpu() - ref4).abs().max().item(), 1e-4, f"{tag} triton")
                if _has_rtx3090():
                    g4, _ = _run_cuda_compiled(tp4, {"A": A4, "B_mat": B4}, dims4, td, f"cu_{tag}")
                    self.assertLess((g4["C"].cpu() - ref4).abs().max().item(), 1e-4, f"{tag} cuda")

            # (C) Swapped TN operand order: contract(B[:, n], A[:, m])
            tp_sw = typecheck_program(parse_bean_source(GEMM_SWAPPED_TN_BEAN.format(dt="bf16")))
            As = (torch.randn((33, 25), dtype=torch.float32) * 0.25).to(torch.bfloat16)
            Bs = (torch.randn((33, 29), dtype=torch.float32) * 0.25).to(torch.bfloat16)
            dims_sw = {"M": 25, "N": 29, "K": 33}
            ref_sw = torch.tensor(
                interpret_bean(tp_sw, {"A": _tensor_to_interp_list(As, "bf16"), "B": _tensor_to_interp_list(Bs, "bf16")}, dims_sw)["C"],
                dtype=torch.float32,
            ).reshape(25, 29)
            self.assertLess((_run_pytorch_emitter(tp_sw, [As, Bs]).float() - ref_sw).abs().max().item(), 3e-2)
            if _has_gxx():
                cs = _run_cpu_compiled(tp_sw, {"A": As, "B": Bs}, dims_sw, td, "cpu_sw_tn")["C"].float()
                self.assertLess((cs - ref_sw).abs().max().item(), 3e-2)
            if _has_triton():
                trs = compile_triton_callable(tp_sw, TritonSchedule(block_m=32, block_n=32, block_k=32))
                self.assertLess((trs(As.cuda(), Bs.cuda()).float().cpu() - ref_sw).abs().max().item(), 3e-2)
            if _has_rtx3090():
                gs, _ = _run_cuda_compiled(
                    tp_sw, {"A": As, "B": Bs}, dims_sw, td, "cu_sw_tn_tc",
                    sched_overrides={"c0.mma_mode": "tc_mma", "p0.tile_m": 32, "p1.tile_n": 32, "c0.smem_prec": "native", "c0.tile_k": 32},
                )
                self.assertLess((gs["C"].float().cpu() - ref_sw).abs().max().item(), 3e-2)

            # (D) Permuted view operand in contract(): At = permute(A, 1, 0); contract(At[m, :], B[:, n])
            tp_pv = typecheck_program(parse_bean_source(GEMM_PERMUTE_VIEW_BEAN))
            Ap = torch.randn((27, 19), dtype=torch.float32) * 0.25
            Bp = torch.randn((27, 23), dtype=torch.float32) * 0.25
            dims_pv = {"M": 19, "N": 23, "K": 27}
            ref_pv = torch.tensor(
                interpret_bean(tp_pv, {"A": _tensor_to_interp_list(Ap, "f32"), "B": _tensor_to_interp_list(Bp, "f32")}, dims_pv)["C"],
                dtype=torch.float32,
            ).reshape(19, 23)
            self.assertLess((_run_pytorch_emitter(tp_pv, [Ap, Bp]) - ref_pv).abs().max().item(), 1e-5)
            if _has_gxx():
                cp = _run_cpu_compiled(tp_pv, {"A": Ap, "B": Bp}, dims_pv, td, "cpu_pv")["C"]
                self.assertLess((cp - ref_pv).abs().max().item(), 1e-5)
            if _has_rtx3090():
                gp, _ = _run_cuda_compiled(tp_pv, {"A": Ap, "B": Bp}, dims_pv, td, "cu_pv")
                self.assertLess((gp["C"].cpu() - ref_pv).abs().max().item(), 1e-4)

    # ------------------------------------------------------------------
    # 4. Pattern-2 Streaming Contract-Fold (OnlineLSE NN & Sum TN)
    # ------------------------------------------------------------------
    def test_05_pattern2_streaming_contract_fold_nn_and_tn(self) -> None:
        T_d, D_d, V_d = 29, 37, 45
        torch.manual_seed(407)
        dims = {"T": T_d, "D": D_d, "V": V_d}
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)

            # Pattern-2 NN OnlineLSE in BF16 (TC-MMA + FMA + CPU + PyTorch + Triton)
            tp_nn = typecheck_program(parse_bean_source(P2_FOLD_NN_BEAN.format(dt="bf16")))
            H_nn = (torch.randn((T_d, D_d)) * 0.25).to(torch.bfloat16)
            W_nn = (torch.randn((D_d, V_d)) * 0.25).to(torch.bfloat16)
            ref_nn = torch.tensor(
                interpret_bean(tp_nn, {"H": _tensor_to_interp_list(H_nn, "bf16"), "W": _tensor_to_interp_list(W_nn, "bf16")}, dims)["LSE"],
                dtype=torch.float32,
            )
            self.assertLess((_run_pytorch_emitter(tp_nn, [H_nn, W_nn]).float() - ref_nn).abs().max().item(), 2e-2)
            if _has_gxx():
                c_nn = _run_cpu_compiled(tp_nn, {"H": H_nn, "W": W_nn}, dims, td, "cpu_p2_nn")["LSE"]
                self.assertLess((c_nn - ref_nn).abs().max().item(), 2e-2)
            if _has_triton():
                tr_nn = compile_triton_callable(tp_nn, TritonSchedule(block_m=32, block_n=32, block_k=32))
                self.assertLess((tr_nn(H_nn.cuda(), W_nn.cuda()).cpu() - ref_nn).abs().max().item(), 2e-2)
            if _has_rtx3090():
                g_nn_fma, _ = _run_cuda_compiled(
                    tp_nn, {"H": H_nn, "W": W_nn}, dims, td, "cu_p2_nn_fma",
                    sched_overrides={"c0.mma_mode": "fma"},
                )
                self.assertLess((g_nn_fma["LSE"].cpu() - ref_nn).abs().max().item(), 2e-2)
                g_nn_tc, _ = _run_cuda_compiled(
                    tp_nn, {"H": H_nn, "W": W_nn}, dims, td, "cu_p2_nn_tc",
                    sched_overrides={"c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 32, "f0.pipe_stages": 2},
                )
                self.assertLess((g_nn_tc["LSE"].cpu() - ref_nn).abs().max().item(), 2e-2)

            # Pattern-2 TN Sum in FP32 (FMA + CPU + PyTorch + Triton)
            tp_tn = typecheck_program(parse_bean_source(P2_FOLD_TN_BEAN.format(dt="f32")))
            H_tn = torch.randn((D_d, T_d), dtype=torch.float32) * 0.25
            W_tn = torch.randn((D_d, V_d), dtype=torch.float32) * 0.25
            ref_tn = torch.tensor(
                interpret_bean(tp_tn, {"H": _tensor_to_interp_list(H_tn, "f32"), "W": _tensor_to_interp_list(W_tn, "f32")}, dims)["S"],
                dtype=torch.float32,
            )
            self.assertLess((_run_pytorch_emitter(tp_tn, [H_tn, W_tn]) - ref_tn).abs().max().item(), 1e-4)
            if _has_gxx():
                c_tn = _run_cpu_compiled(tp_tn, {"H": H_tn, "W": W_tn}, dims, td, "cpu_p2_tn")["S"]
                self.assertLess((c_tn - ref_tn).abs().max().item(), 1e-4)
            if _has_triton():
                tr_tn = compile_triton_callable(tp_tn, TritonSchedule(block_m=32, block_n=32, block_k=32))
                self.assertLess((tr_tn(H_tn.cuda(), W_tn.cuda()).cpu() - ref_tn).abs().max().item(), 1e-3)
            if _has_rtx3090():
                g_tn, _ = _run_cuda_compiled(tp_tn, {"H": H_tn, "W": W_tn}, dims, td, "cu_p2_tn")
                self.assertLess((g_tn["S"].cpu() - ref_tn).abs().max().item(), 1e-3)

    # ------------------------------------------------------------------
    # 5. ROCm HIP Codegen Verification (NN/NT/TN/TT, FMA + CDNA MFMA)
    # ------------------------------------------------------------------
    def test_06_rocm_hip_codegen_all_layouts(self) -> None:
        hw_cdna = get_hardware_profile("gfx942")
        for dt, mma_mode in (("f32", "fma"), ("bf16", "tc_mma")):
            for layout in ("NN", "NT", "TN", "TT"):
                tp = typecheck_program(parse_bean_source(_gemm_bean(dt, layout)))
                schema = derive_schedule_schema(tp, "rocm")
                q = schema.default_vector()
                sched = schema.unpack(q)
                if dt == "bf16":
                    sched.update({
                        "c0.mma_mode": mma_mode, "p0.tile_m": 32, "p1.tile_n": 32,
                        "p0.warps_m": 1, "p1.warps_n": 2, "c0.smem_prec": "native",
                        "c0.tile_k": 32, "c0.swz_B": 2, "p0.wave_size": 64,
                    })
                km = lower_typed_program(tp, "rocm", sched, q, hw_info=hw_cdna)
                hip_src = emit_rocm(km, f"rocm_{layout.lower()}_{dt}")
                self.assertIn("__global__", hip_src)
                self.assertNotIn("hipMalloc", hip_src)
                self.assertNotIn("transpose_scratch", hip_src)
                if dt == "bf16":
                    self.assertIn("__builtin_amdgcn_mfma_f32_16x16x16bf16_1k", hip_src)

    # ------------------------------------------------------------------
    # 6. Representative Llama Linear Backward Megakernel (0 Transpose Nodes,
    #    0 Transpose Scratch Buffers!) Verified vs PyTorch Autograd on RTX 3090
    # ------------------------------------------------------------------
    def test_07_llama_linear_backward_megakernel_zero_transpose_rtx3090(self) -> None:
        if not _has_rtx3090():
            self.skipTest("Requires physical RTX 3090 / sm_80+ CUDA GPU")

        for dt_name, (B, N, K), tol, bt, env_sched_extra in (
            ("f32", (37, 45, 53), 1e-4, 256, {"p0.tile_m": 16, "p1.tile_n": 16, "c0.tile_k": 16}),
            ("bf16", (37, 45, 53), 4e-2, 128, {
                "c0.mma_mode": "tc_mma", "p0.tile_m": 32, "p1.tile_n": 32,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "f32",
                "c0.tile_k": 32, "c0.pipe_stages": 2,
            }),
            ("bf16", (37, 64, 128), 6e-2, 128, {
                "c0.mma_mode": "tc_mma", "p0.tile_m": 32, "p1.tile_n": 32,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native",
                "c0.tile_k": 32, "c0.pipe_stages": 2, "c0.swz_B": 2,
            }),
        ):
            dx_src = LINEAR_BWD_DX_BEAN.format(dt=dt_name)
            dw_src = LINEAR_BWD_DW_BEAN.format(dt=dt_name)

            # Build MegaGraph with BOTH `dX = dY @ W` (NN) and `dW = dY^T @ X` (TN):
            # ZERO transpose nodes, ZERO transpose scratch buffers!
            g = MegaGraph(
                name=f"llama_linear_bwd_{dt_name}_{B}x{N}x{K}",
                buffers=[
                    MegaBuffer("X",  dt_name, ("B", "K"), kind="input",  owner="caller"),
                    MegaBuffer("W",  dt_name, ("N", "K"), kind="weight", owner="caller"),
                    MegaBuffer("dY", dt_name, ("B", "N"), kind="input",  owner="caller"),
                    MegaBuffer("dX", dt_name, ("B", "K"), kind="output", owner="caller"),
                    MegaBuffer("dW", dt_name, ("N", "K"), kind="output", owner="caller"),
                ],
                nodes=[
                    MegaNode(
                        "n_bwd_dx", "llama_linear_bwd_dx", bean_source=dx_src,
                        input_bindings={"dY": BufferBinding("dY"), "W": BufferBinding("W")},
                        output_bindings={"dX": BufferBinding("dX", 1)},
                        dim_bindings={"B": "B", "N": "N", "K": "K"},
                        sched_overrides=dict(env_sched_extra),
                        grid_dims=("auto", "auto", "auto"),
                    ),
                    MegaNode(
                        "n_bwd_dw", "llama_linear_bwd_dw", bean_source=dw_src,
                        input_bindings={"dY": BufferBinding("dY"), "X": BufferBinding("X")},
                        output_bindings={"dW": BufferBinding("dW", 1)},
                        dim_bindings={"B": "B", "N": "N", "K": "K"},
                        sched_overrides=dict(env_sched_extra),
                        grid_dims=("auto", "auto", "auto"),
                    ),
                ],
                edges=[],
                dim_args=("B", "N", "K"),
            )
            g.validate()

            # Structural guarantee: 0 transpose nodes & 0 scratch buffers!
            self.assertEqual(len(g.nodes), 2)
            self.assertEqual([b.name for b in g.buffers if b.kind == "scratch"], [])
            self.assertFalse(any("transpose" in n.node_id.lower() or "transpose" in n.op_name.lower() for n in g.nodes))

            env = MegaEnvelope.for_arch(
                "sm_86",
                block_threads=bt,
                max_regs=128,
                max_smem_bytes=48 * 1024,
            )
            em = emit_mega_cuda(
                g, {"B": B, "N": N, "K": K},
                envelope=env, scheduling_mode="dynamic_ready", num_ctas=16, arch="sm_86",
            )
            cu_src = em.cu_source
            if dt_name == "bf16":
                self.assertIn("mma.sync.aligned.m16n8k16", cu_src)

            # Reference via PyTorch autograd on Y = X @ W^T
            t_dt = _torch_dtype(dt_name)
            X_ref = (torch.randn((B, K), device="cuda", dtype=torch.float32) * 0.25).to(t_dt).detach().requires_grad_(True)
            W_ref = (torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.25).to(t_dt).detach().requires_grad_(True)
            dY_ref = (torch.randn((B, N), device="cuda", dtype=torch.float32) * 0.25).to(t_dt)
            Y_ref = torch.nn.functional.linear(X_ref.float(), W_ref.float())
            Y_ref.backward(dY_ref.float())
            assert X_ref.grad is not None and W_ref.grad is not None
            dX_ref = X_ref.grad.detach()
            dW_ref = W_ref.grad.detach()

            # Compile and execute the megakernel on RTX 3090!
            with tempfile.TemporaryDirectory() as td_s:
                td = Path(td_s)
                cu_p = td / f"mega_lin_bwd_{dt_name}.cu"
                so_p = td / f"mega_lin_bwd_{dt_name}.so"
                cu_p.write_text(cu_src, encoding="utf-8")
                subprocess.run(
                    ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                    check=True, capture_output=True, text=True,
                )
                lib = ct.CDLL(str(so_p))
                launch_fn = getattr(lib, em.launcher_name)
                n_bufs = len(em.abi_buffer_order)
                launch_fn.argtypes = (
                    [ct.c_void_p] * n_bufs
                    + [ct.c_int, ct.c_int, ct.c_int]
                    + [ct.c_void_p] * 3
                    + [ct.c_int, ct.c_int, ct.c_void_p]
                )
                launch_fn.restype = ct.c_int

                dX_out = torch.zeros((B, K), device="cuda", dtype=t_dt).contiguous()
                dW_out = torch.zeros((N, K), device="cuda", dtype=t_dt).contiguous()
                X_c = X_ref.detach().contiguous()
                W_c = W_ref.detach().contiguous()
                dY_c = dY_ref.detach().contiguous()
                ctrs = torch.zeros(64, dtype=torch.int32, device="cuda")
                curs = torch.zeros(256, dtype=torch.int32, device="cuda")

                bmap = {
                    "X": X_c.data_ptr(),
                    "W": W_c.data_ptr(),
                    "dY": dY_c.data_ptr(),
                    "dX": dX_out.data_ptr(),
                    "dW": dW_out.data_ptr(),
                }
                call_args = (
                    [bmap[bn] for bn in em.abi_buffer_order]
                    + [B, N, K, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 16, 0]
                )
                rc = launch_fn(*call_args)
                torch.cuda.synchronize()
                self.assertEqual(int(rc), 0)

                err_dx = (dX_out.float() - dX_ref.float()).abs().max().item()
                err_dw = (dW_out.float() - dW_ref.float()).abs().max().item()
                self.assertLess(err_dx, tol, f"MegaGraph {dt_name} dX max err {err_dx}")
                self.assertLess(err_dw, tol, f"MegaGraph {dt_name} dW max err {err_dw}")

    # ------------------------------------------------------------------
    # 7. Split-K TC-MMA on TN `dW = dY^T @ X` + Compute Sanitizer Audit
    # ------------------------------------------------------------------
    def test_08_splitk_tn_and_compute_sanitizer_rtx3090(self) -> None:
        if not _has_rtx3090():
            self.skipTest("Requires physical RTX 3090 / sm_80+ CUDA GPU")

        # (a) Split-K (atomic mode) on TN BF16 `dW = dY^T @ X` with irregular K=197
        M, N, K = 37, 41, 197
        torch.manual_seed(808)
        tp_tn = typecheck_program(parse_bean_source(_gemm_bean("bf16", "TN")))
        A = (torch.randn((K, M), dtype=torch.float32) * 0.15).to(torch.bfloat16)
        B = (torch.randn((K, N), dtype=torch.float32) * 0.15).to(torch.bfloat16)
        ref = _ref_gemm_torch(A, B, "TN")
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            out_sk, cu_sk = _run_cuda_compiled(
                tp_tn, {"A": A, "B": B}, {"M": M, "N": N, "K": K}, td, "cu_tn_bf16_sk4",
                sched_overrides={
                    "c0.mma_mode": "tc_mma", "p0.tile_m": 32, "p1.tile_n": 32,
                    "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native",
                    "c0.pipe_stages": 2, "c0.tile_k": 32, "c0.swz_B": 2,
                    "c0.split_k": 4, "c0.split_k_mode": "atomic",
                },
            )
            self.assertIn("mma.sync.aligned.m16n8k16", cu_sk)
            self.assertLess((out_sk["C"].float().cpu() - ref).abs().max().item(), 5e-2)

            # (b) compute-sanitizer (memcheck, racecheck, synccheck) on native-SMEM XOR-swizzled
            #     2-stage pipelined BF16 TC-MMA TN kernel with irregular shape (37x41x53)
            cs = shutil.which("compute-sanitizer")
            if cs is not None:
                schema = derive_schedule_schema(tp_tn, "cuda")
                q = schema.default_vector()
                sched = schema.unpack(q)
                sched.update({
                    "c0.mma_mode": "tc_mma", "p0.tile_m": 32, "p1.tile_n": 32,
                    "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native",
                    "c0.pipe_stages": 2, "c0.tile_k": 32, "c0.swz_B": 2,
                })
                km = lower_typed_program(tp_tn, "cuda", sched, q)
                cu_src = emit_cuda(km, "san_tn_bf16")
                smem_b = int(km.launch.dynamic_smem_bytes)
                gx, gy, gz = km.launch.grid_expr
                bx, by, bz = km.launch.block_dims
                dim_call_s = ", ".join(km.dim_args)
                driver = f"""
#include <cstdio>
#include <cuda_runtime.h>
{cu_src}
int main() {{
  const int M = 37, N = 41, K = 53;
  unsigned short *dA = nullptr, *dB = nullptr, *dC = nullptr;
  cudaMalloc(&dA, (size_t)K * M * sizeof(unsigned short));
  cudaMalloc(&dB, (size_t)K * N * sizeof(unsigned short));
  cudaMalloc(&dC, (size_t)M * N * sizeof(unsigned short));
  cudaMemset(dA, 0x3C, (size_t)K * M * sizeof(unsigned short));
  cudaMemset(dB, 0x3C, (size_t)K * N * sizeof(unsigned short));
  cudaMemset(dC, 0, (size_t)M * N * sizeof(unsigned short));
  dim3 grid((unsigned int)({gx}), (unsigned int)({gy}), (unsigned int)({gz}));
  dim3 block({bx}u, {by}u, {bz}u);
  san_tn_bf16<<<grid, block, {smem_b}>>>(dA, dB, dC, {dim_call_s});
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {{ printf("CUDA ERR: %s\\n", cudaGetErrorString(err)); return 2; }}
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  return 0;
}}
"""
                drv_cu = td / "san_tn_bf16.cu"
                drv_bin = td / "san_tn_bf16"
                drv_cu.write_text(driver, encoding="utf-8")
                subprocess.run(
                    ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(drv_cu), "-o", str(drv_bin)],
                    check=True, capture_output=True, text=True,
                )
                for tool in ("memcheck", "racecheck", "synccheck"):
                    res = subprocess.run(
                        [cs, "--tool", tool, "--error-exitcode", "99", str(drv_bin)],
                        capture_output=True, text=True, timeout=120,
                    )
                    self.assertEqual(
                        res.returncode, 0,
                        f"compute-sanitizer --tool {tool} failed:\n{res.stdout}\n{res.stderr}",
                    )

    # ------------------------------------------------------------------
    # 8. Transposed 128-bit cp.async + ldmatrix.trans (NN/TN/TT/ADD2_NN)
    # ------------------------------------------------------------------
    def test_09_transposed_cp_async_ldmatrix_trans_and_fail_closed_strict_v1(self) -> None:
        """Transposed BF16/FP16 contract operands (NN, TN, TT, multi-contract ADD2_NN,
        3D batched TN) must use 128-bit cp.async + ldmatrix.trans with zero scalar
        bf16->f32->bf16 SMEM transpose loops, 0 B spills, and fail-closed strict_v1."""
        import re
        from bean_verify_strict import _kstmt_to_lean

        add2_nn_src = (
            "bean add2_nn(A1: bf16[M, K], B1: bf16[K, N], A2: bf16[M, K], B2: bf16[K, N]) -> (Y: bf16[M, N]) {\n"
            "  par m in 0..M { par n in 0..N {\n"
            "    Y[m, n] := contract(A1[m, :], B1[:, n]) + contract(A2[m, :], B2[:, n])\n"
            "  } }\n"
            "}\n"
        )
        specs = [
            ("NN_bf16", _gemm_bean("bf16", "NN"), False, False),
            ("TN_bf16", _gemm_bean("bf16", "TN"), False, False),
            ("TT_bf16", _gemm_bean("bf16", "TT"), False, False),
            ("TN_f16", _gemm_bean("f16", "TN"), False, False),
            ("ADD2_NN", add2_nn_src, True, False),
            ("B3D_TN", GEMM_3D_TN_BEAN.format(dt="bf16"), False, True),
        ]
        nvcc = shutil.which("nvcc")
        for tag, src, is_add2, is_3d in specs:
            tp = typecheck_program(parse_bean_source(src))
            schema = derive_schedule_schema(tp, "cuda")
            q = schema.default_vector()
            sched = schema.unpack(q)
            if is_3d:
                sched.update({
                    "p1.tile_m": 64, "p2.tile_n": 64, "p1.warps_m": 2, "p2.warps_n": 2,
                    "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 64,
                    "c0.pipe_stages": 2, "c0.swz_B": 3, "p2.epilogue_mode": "reg_pack",
                })
            else:
                sched.update({
                    "p0.tile_m": 64, "p1.tile_n": 64, "p0.warps_m": 2, "p1.warps_n": 2,
                    "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 64,
                    "c0.pipe_stages": 2, "c0.swz_B": 3, "p1.epilogue_mode": "reg_pack",
                })
                if is_add2:
                    sched.update({"c1.tile_k": 64, "c1.swz_B": 3})
            km = lower_typed_program(tp, "cuda", sched, q)
            cu = emit_cuda(km, f"tr_{tag}")
            kbody = cu[cu.index("__global__"):]
            self.assertIn("bean_cp_async_cg_16_unpred(", kbody, f"{tag} missing unpred cp.async")
            self.assertTrue(
                ("bean_ldmatrix_x2_trans(" in kbody) or ("bean_ldmatrix_x4_trans(" in kbody),
                f"{tag} missing hardware ldmatrix.trans",
            )
            self.assertIsNone(
                re.search(r"s[AB]_c\d+\[.*\]\s*=\s*bean_f32_to_(bf16|f16)\(", kbody),
                f"{tag} regressed to scalar bf16/f16->f32->bf16 SMEM transpose loop",
            )
            # Fail-closed strict_v1 guard for trans_a=True (TN & TT)
            if tag in ("TN_bf16", "TT_bf16"):
                def _find_mma(stmts):
                    from bean_kir import KIf, KLoop, KTcMmaGrid
                    for st in stmts:
                        if isinstance(st, KTcMmaGrid):
                            return st
                        if isinstance(st, KLoop):
                            r = _find_mma(st.body)
                            if r is not None:
                                return r
                        if isinstance(st, KIf):
                            r = _find_mma(st.then_body) or _find_mma(st.else_body)
                            if r is not None:
                                return r
                    return None

                mma_st = _find_mma(km.body)
                self.assertIsNotNone(mma_st)
                self.assertTrue(getattr(mma_st, "trans_a", False))
                with self.assertRaises(ValueError):
                    _kstmt_to_lean(mma_st)

            if nvcc is not None:
                with tempfile.TemporaryDirectory() as td_s:
                    cu_p = Path(td_s) / f"tr_{tag}.cu"
                    cb_p = Path(td_s) / f"tr_{tag}.cubin"
                    cu_p.write_text(cu, encoding="utf-8")
                    r = subprocess.run(
                        [nvcc, "-O3", "-arch=sm_86", "-cubin", "-Xptxas=-v", "-o", str(cb_p), str(cu_p)],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(r.returncode, 0, f"nvcc failed on {tag}:\n{r.stderr}")
                    sp = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", r.stderr)
                    if sp:
                        self.assertEqual((int(sp.group(1)), int(sp.group(2))), (0, 0), f"Spills on {tag}: {r.stderr}")

        if _has_rtx3090():
            torch.manual_seed(909)
            with tempfile.TemporaryDirectory() as td_s:
                td = Path(td_s)
                for layout, dt in (("NN", "bf16"), ("TN", "bf16"), ("TT", "bf16"), ("TN", "f16")):
                    tp = typecheck_program(parse_bean_source(_gemm_bean(dt, layout)))
                    tdt = _torch_dtype(dt)
                    tol = 0.0625 if dt == "bf16" else 0.015
                    for M, N, K in ((64, 64, 128), (73, 97, 113), (13, 17, 19)):
                        a_sh = (M, K) if layout[0] == "N" else (K, M)
                        b_sh = (K, N) if layout[1] == "N" else (N, K)
                        A = (torch.randn(a_sh, dtype=torch.float32) * 0.25).to(tdt)
                        B = (torch.randn(b_sh, dtype=torch.float32) * 0.25).to(tdt)
                        ref = _ref_gemm_torch(A, B, layout)
                        out, cu_src = _run_cuda_compiled(
                            tp, {"A": A, "B": B}, {"M": M, "N": N, "K": K}, td, f"r_{layout}_{dt}_{M}",
                            sched_overrides={
                                "p0.tile_m": 64, "p1.tile_n": 64, "p0.warps_m": 2, "p1.warps_n": 2,
                                "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 64,
                                "c0.pipe_stages": 2, "c0.swz_B": 3, "p1.epilogue_mode": "reg_pack",
                            },
                        )
                        self.assertIn("bean_cp_async_cg_16_unpred(", cu_src)
                        self.assertLess((out["C"].float().cpu() - ref).abs().max().item(), tol, f"{layout}/{dt} {M}x{N}x{K}")

    # ------------------------------------------------------------------
    # 9. 256-thread (4x2 warps) 128x128 + smem_vec uint4 & MegaGraph
    # ------------------------------------------------------------------
    def test_10_256thread_128x128_smem_vec_uint4_and_megagraph(self) -> None:
        """256-thread (4x2 warps) 128x128x{32,64} TC-MMA with offset-0 aliased sEpi,
        direct 128-bit SMEM->GMEM uint4 epilogue copy, ldmatrix.x4 ping-pong, and
        multi-stage MegaGraph Lean 4 verification + physical RTX 3090 execution."""
        import re
        from bean_mega_verify import verify_mega_end_to_end_strict

        fwd_src = (
            "bean fwd_nt(X: bf16[M, K], W: bf16[N, K]) -> (Y: bf16[M, N]) {\n"
            "  par m in 0..M { par n in 0..N { Y[m, n] := contract(X[m, :], W[n, :]) } }\n"
            "}\n"
        )
        dx_src = (
            "bean dx_nn(dY: bf16[M, N], W: bf16[N, K]) -> (dX: bf16[M, K]) {\n"
            "  par m in 0..M { par k in 0..K { dX[m, k] := contract(dY[m, :], W[:, k]) } }\n"
            "}\n"
        )
        dw_src = (
            "bean dw_tn(dY: bf16[M, N], X: bf16[M, K]) -> (dW: bf16[N, K]) {\n"
            "  par n in 0..N { par k in 0..K { dW[n, k] := contract(dY[:, n], X[:, k]) } }\n"
            "}\n"
        )
        env256 = MegaEnvelope(block_threads=256, max_regs=128, max_smem_bytes=65536)
        sched128_s3 = {
            "p0.tile_m": 128, "p1.tile_n": 128, "p0.warps_m": 4, "p1.warps_n": 2,
            "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 32,
            "c0.pipe_stages": 3, "c0.swz_B": 3, "p1.epilogue_mode": "smem_vec",
        }
        sched128_s2 = dict(sched128_s3, **{"c0.tile_k": 64, "c0.pipe_stages": 2})

        for tag, src in (("fwd_nt", fwd_src), ("dx_nn", dx_src), ("dw_tn", dw_src)):
            tp = typecheck_program(parse_bean_source(src))
            schema = derive_schedule_schema(tp, "cuda")
            q = schema.default_vector()
            for cfg_nm, ov, exp_smem in (("s3_k32", sched128_s3, 49152), ("s2_k64", sched128_s2, 65536)):
                sched = schema.unpack(q)
                sched.update(ov)
                km = lower_typed_program(tp, "cuda", sched, q)
                self.assertEqual(km.launch.dynamic_smem_bytes, exp_smem, f"{tag}/{cfg_nm} sEpi offset-0 aliasing")
                chk = env256.check_pre_compile(km)
                self.assertTrue(chk.feasible, f"{tag}/{cfg_nm} envelope check failed: {chk.reasons}")
                self.assertEqual(chk.smem_bytes, exp_smem)
                cu = emit_cuda(km, f"{tag}_{cfg_nm}")
                kbody = cu[cu.index("__global__"):]
                self.assertIn("*reinterpret_cast<const uint4*>(&sEpi[", kbody, f"{tag}/{cfg_nm} missing direct uint4 sEpi")
                self.assertIn("__kv[2][4]", kbody, f"{tag}/{cfg_nm} missing ldmatrix.x4 ping-pong")

        # Multi-stage 256-thread MegaGraph: FWD_NT -> DX_NN & DW_TN at irregular shape
        dims_rt = {"M": 137, "K": 149, "N": 163}
        g = MegaGraph(
            name="mk2_256_bwd_reg",
            dim_args=("M", "K", "N"),
            buffers=[
                MegaBuffer("X", "bf16", ("M", "K"), kind="input"),
                MegaBuffer("W", "bf16", ("N", "K"), kind="weight"),
                MegaBuffer("Y", "bf16", ("M", "N"), kind="activation"),
                MegaBuffer("dX", "bf16", ("M", "K"), kind="output"),
                MegaBuffer("dW", "bf16", ("N", "K"), kind="output"),
            ],
            nodes=[
                MegaNode(
                    "fwd", "fwd_nt", fwd_src, grid_dims=("auto", "auto", "auto"), inline_policy="forceinline",
                    input_bindings={"X": BufferBinding("X"), "W": BufferBinding("W")},
                    output_bindings={"Y": BufferBinding("Y")}, sched_overrides=sched128_s3,
                ),
                MegaNode(
                    "dx", "dx_nn", dx_src, grid_dims=("auto", "auto", "auto"), inline_policy="forceinline",
                    input_bindings={"dY": BufferBinding("Y"), "W": BufferBinding("W")},
                    output_bindings={"dX": BufferBinding("dX")}, sched_overrides=sched128_s3,
                ),
                MegaNode(
                    "dw", "dw_tn", dw_src, grid_dims=("auto", "auto", "auto"), inline_policy="forceinline",
                    input_bindings={"dY": BufferBinding("Y"), "X": BufferBinding("X")},
                    output_bindings={"dW": BufferBinding("dW")}, sched_overrides=sched128_s3,
                ),
            ],
            edges=[
                MegaEdge("e_dx", "fwd", "dx", "tile_dep", "Y"),
                MegaEdge("e_dw", "fwd", "dw", "tile_dep", "Y"),
            ],
        )
        em = emit_mega_cuda(g, envelope=env256, dims=dims_rt)
        self.assertEqual(em.required_smem_bytes, 49152)
        self.assertIn("*reinterpret_cast<const uint4*>(&sEpi[", em.cu_source)
        self.assertIn("bean_ldmatrix_x4_trans(", em.cu_source)
        self.assertIn("bean_cp_async_cg_16_unpred(", em.cu_source)

        has_nvcc = shutil.which("nvcc") is not None
        vres = verify_mega_end_to_end_strict(
            g, em.cu_source, dims=dims_rt, envelope=env256,
            run_ptxas=has_nvcc, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertTrue(vres.passed, f"256-thread MegaGraph verify failed: {vres.errors}")
        self.assertTrue(vres.lean_verified)
        self.assertTrue(vres.axioms_clean)
        if has_nvcc:
            self.assertEqual(vres.ptxas_report.get("total_spill_bytes", -1), 0)

        if _has_rtx3090():
            M, K, N = dims_rt["M"], dims_rt["K"], dims_rt["N"]
            torch.manual_seed(1010)
            X = (torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
            W = (torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
            Y_out = torch.zeros((M, N), device="cuda", dtype=torch.bfloat16).contiguous()
            dX_out = torch.zeros((M, K), device="cuda", dtype=torch.bfloat16).contiguous()
            dW_out = torch.zeros((N, K), device="cuda", dtype=torch.bfloat16).contiguous()
            ctrs = torch.zeros(64, dtype=torch.int32, device="cuda")
            curs = torch.zeros(256, dtype=torch.int32, device="cuda")
            with tempfile.TemporaryDirectory() as td_s:
                td = Path(td_s)
                cu_p = td / "mk2_256.cu"
                so_p = td / "libmk2_256.so"
                cu_p.write_text(em.cu_source, encoding="utf-8")
                subprocess.run(
                    ["nvcc", "-O3", "-arch=sm_86", "--shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                    check=True, capture_output=True, text=True,
                )
                lib = ct.CDLL(str(so_p))
                m_sig = re.search(r'extern "C" int\s+(\w+)\s*\(', em.cu_source)
                self.assertIsNotNone(m_sig)
                fn = getattr(lib, m_sig.group(1))
                fn.restype = ct.c_int
                fn.argtypes = (
                    [ct.c_void_p] * len(em.abi_buffer_order)
                    + [ct.c_int, ct.c_int, ct.c_int]
                    + [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
                )
                bmap = {
                    "X": X.data_ptr(), "W": W.data_ptr(),
                    "Y": Y_out.data_ptr(), "dX": dX_out.data_ptr(), "dW": dW_out.data_ptr(),
                }
                call_args = (
                    [bmap[bn] for bn in em.abi_buffer_order]
                    + [M, K, N, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 8, 0]
                )
                rc = fn(*call_args)
                torch.cuda.synchronize()
                self.assertEqual(int(rc), 0)
                ref_Y = (X.double() @ W.double().T).to(torch.bfloat16)
                ref_dX = (Y_out.double() @ W.double()).to(torch.bfloat16)
                ref_dW = (Y_out.double().T @ X.double()).to(torch.bfloat16)
                self.assertLess((Y_out.float() - ref_Y.float()).abs().max().item(), 0.0625)
                self.assertLess((dX_out.float() - ref_dX.float()).abs().max().item(), 0.125)
                self.assertLess((dW_out.float() - ref_dW.float()).abs().max().item(), 0.125)

    # ------------------------------------------------------------------
    # 10. strict_v1 End-to-End Lean 4 Certification of 4x2-warp 128x128x32_s3
    #     BF16 NT (`use_ldmatrix_x4_pingpong` wm_t=2/wn_t=8 + `sEpi` alias0 + direct uint4)
    # ------------------------------------------------------------------
    def test_11_strict_v1_128x128_4x2_x4pp_u4_sepi_and_adversarial(self) -> None:
        """Standalone 4x2-warp 128x128x32_s3 BF16 NT (direct uint4 sEpi + alias_offset_zero=True
        + ldmatrix.x4 ping-pong with wm_t=2, wn_t=8) passes full Lean 4 `verify_ml_strict`
        (both row and persistent CTA orders) and rejects adversarial CUDA & KIR mutations."""
        import copy
        import bean_kir as kir_mod
        from bean_verify_strict import ALLOWED_LEAN_AXIOMS, verify_ml_strict

        fwd_src = (
            "bean fwd_nt_128x128(X: bf16[M, K], W: bf16[N, K]) -> (Y: bf16[M, N]) {\n"
            "  par m in 0..M { par n in 0..N { Y[m, n] := contract(X[m, :], W[n, :]) } }\n"
            "}\n"
        )
        prog = parse_bean_source(fwd_src)
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, "cuda")
        q = schema.default_vector()
        base_ov = {
            "p0.tile_m": 128, "p1.tile_n": 128, "p0.warps_m": 4, "p1.warps_n": 2,
            "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 32,
            "c0.pipe_stages": 3, "c0.swz_B": 3, "p1.epilogue_mode": "smem_vec",
        }

        # (a) Positive: row-order 4x2 128x128x32_s3 BF16 NT passes full strict_v1!
        sched_row = schema.unpack(q)
        sched_row.update(base_ov)
        km_row = lower_typed_program(tp, "cuda", sched_row, q)
        cu_row = emit_cuda(km_row, prog.name)
        self.assertEqual(km_row.launch.dynamic_smem_bytes, 49152)
        self.assertIn("*reinterpret_cast<const uint4*>(&sEpi[", cu_row)
        self.assertIn("for (int __tm = 0; __tm < 2; ++__tm) {", cu_row)
        res_row = verify_ml_strict(prog, km_row, cu_row, kernel_name=prog.name, hw_contract="cuda_ampere")
        self.assertTrue(res_row.ok, f"128x128 4x2 row strict_v1 failed: {res_row.error}")
        self.assertTrue(set(res_row.axioms).issubset(ALLOWED_LEAN_AXIOMS))

        # (b) Positive: persistent-CTA 4x2 128x128x32_s3 BF16 NT (barrier-separated sEpi reuse) passes strict_v1!
        sched_pers = schema.unpack(q)
        sched_pers.update(base_ov)
        sched_pers["p0.cta_order"] = "persistent"
        km_pers = lower_typed_program(tp, "cuda", sched_pers, q)
        cu_pers = emit_cuda(km_pers, prog.name)
        res_pers = verify_ml_strict(prog, km_pers, cu_pers, kernel_name=prog.name, hw_contract="cuda_ampere")
        self.assertTrue(res_pers.ok, f"128x128 4x2 persistent strict_v1 failed: {res_pers.error}")
        self.assertTrue(set(res_pers.axioms).issubset(ALLOWED_LEAN_AXIOMS))

        # (c) Adversarial CUDA mutations must ALL be rejected fail-closed!
        pre, mk, kbody = cu_row.rpartition('extern "C" __global__')
        self.assertTrue(bool(mk))
        cuda_muts = [
            ("x4pp_tm_bound", "for (int __tm = 0; __tm < 2; ++__tm) {", "for (int __tm = 0; __tm < 1; ++__tm) {"),
            ("x4pp_fa_reg_swap", '"r"(__fA[__tm][0]), "r"(__fA[__tm][1])', '"r"(__fA[__tm][1]), "r"(__fA[__tm][0])'),
            ("x4pp_kv_reg_swap", '"r"(__kv[__cur][0]), "r"(__kv[__cur][1])', '"r"(__kv[__cur][1]), "r"(__kv[__cur][0])'),
            ("x4pp_acc_swap", '"+f"(acc_c0[__tm][2 * __tp][0]), "+f"(acc_c0[__tm][2 * __tp][1])', '"+f"(acc_c0[__tm][2 * __tp][1]), "+f"(acc_c0[__tm][2 * __tp][0])'),
            ("u4_smem_idx", "*reinterpret_cast<const uint4*>(&sEpi[((((_er) * (128))) + (((_ecv) << (3))))])", "*reinterpret_cast<const uint4*>(&sEpi[((((_er) * (64))) + (((_ecv) << (3))))])"),
            ("u4_smem_unaligned", "*reinterpret_cast<const uint4*>(&sEpi[((((_er) * (128))) + (((_ecv) << (3))))])", "*reinterpret_cast<const uint4*>(&sEpi[((((_er) * (128))) + (((_ecv) << (2))))])"),
            ("u4_smem_buf_swap", "*reinterpret_cast<const uint4*>(&sEpi[", "*reinterpret_cast<const uint4*>(&sA_c0["),
            ("sepi_offset_mut", "unsigned short* sEpi = reinterpret_cast<unsigned short*>(__bean_dyn_smem_raw + 0);", "unsigned short* sEpi = reinterpret_cast<unsigned short*>(__bean_dyn_smem_raw + 24576);"),
        ]
        for label, old, new in cuda_muts:
            self.assertIn(old, kbody, f"Missing target snippet for mutation {label}")
            bad_cu = pre + mk + kbody.replace(old, new, 1)
            r_bad = verify_ml_strict(prog, km_row, bad_cu, kernel_name=prog.name, hw_contract="cuda_ampere")
            self.assertFalse(r_bad.ok, f"strict_v1 ACCEPTED adversarial CUDA mutation {label}!")

        # (d) Adversarial KIR mutations on offset-0 aliasing & barrier separation must be rejected fail-closed!
        km_nobar = copy.deepcopy(km_row)
        idx_bar = next(i for i, st in enumerate(km_nobar.body) if isinstance(st, kir_mod.KCtaBarrier))
        km_nobar.body.pop(idx_bar)
        self.assertFalse(
            verify_ml_strict(prog, km_nobar, emit_cuda(km_nobar, prog.name), kernel_name=prog.name, hw_contract="cuda_ampere").ok,
            "strict_v1 ACCEPTED offset-0 sEpi KIR without separating barrier!",
        )

        km_sb0 = copy.deepcopy(km_row)
        for st in km_sb0.body:
            if isinstance(st, kir_mod.KDeclSmem) and st.name == "sB_c0":
                st.alias_offset_zero = True
        km_sb0.launch.dynamic_smem_bytes = 32768
        self.assertFalse(
            verify_ml_strict(prog, km_sb0, emit_cuda(km_sb0, prog.name), kernel_name=prog.name, hw_contract="cuda_ampere").ok,
            "strict_v1 ACCEPTED KIR with live sB_c0 aliased to offset 0!",
        )

        km_pers_nobar = copy.deepcopy(km_pers)
        ptile_loop = [st for st in km_pers_nobar.body if isinstance(st, kir_mod.KLoop) and st.var == "_ptile"][0]
        self.assertIsInstance(ptile_loop.body[-1], kir_mod.KCtaBarrier)
        ptile_loop.body.pop()
        self.assertFalse(
            verify_ml_strict(prog, km_pers_nobar, emit_cuda(km_pers_nobar, prog.name), kernel_name=prog.name, hw_contract="cuda_ampere").ok,
            "strict_v1 ACCEPTED persistent KIR missing trailing barrier before offset-0 SMEM reuse!",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
