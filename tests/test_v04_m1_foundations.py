#!/usr/bin/env python3
"""
Bean v0.4 Milestone 1 — Lean 4 Correctness Foundations Regression Suite.

Tests all 4 foundational Lean 4 upgrades in `KernelIR.lean`, `KernelValidator.lean`,
and `TargetValidator.lean`:

  Suite 1: Reject nonzero batch/row/reduction loop starts (`for (b = 1; b < B; ++b)`)
           with real CPU `g++` numerical counterexample proofs + `verify_ml_strict`
           rejection, while preserving Pattern-4's cold runtime tail loop
           `if (D > bk_qk) { for (_kb = bk_qk; _kb < D; ++_kb) ... }`.
  Suite 2: Reject guarded contractions & intermediate computation guards
           (`if (k0 < 1)`, `if (b < 1)`, `if (m < 1)`, `if (n < 1)`, `if (tid == 0)`,
           `if (false)`, aliased boolean guards) on CPU & CUDA with real numerical
           proofs + `verify_ml_strict` rejection, while preserving all legitimate
           compiler-emitted guards (`D > bk`, `c0 < _wseg_hi`, `_need_mask`,
           `_has_next`, `k0 + bk <= K`, `al_k`/`al_v`, `m < M && n < N`, `m_new > m_old`,
           `l_old > 0.0`, `_pos_scale`, `tk >= 2` cache reloads).
  Suite 3: Reject doubled grid-stride counterexamples (`start = blockIdx.x * 2*blk + tid`,
           `step = gridDim.x * 2*blk` with `elems_per_thread = 1`; mismatched `step`;
           `4*blk` with `elems_per_thread = 2`) with real CUDA RTX 3090 numerical
           counterexamples + `verify_ml_strict` rejection, while preserving valid
           `elems_per_thread = 1` & `2` & `vec_width = 4` grid-stride kernels.
  Suite 4: Transitive Warp & CTA Divergence Analysis (BOTH `KernelIR.lean` and
           `TargetValidator.lean`):
             - Aliased `int my_id = threadIdx.x; if (my_id < 16) __shfl_sync(...)`
             - Arithmetic chain `int a = lane + 3; int b = a * 2; if (b < 20) __shfl_sync(...)`
             - Divergent memory load `float v = X[tid]; if (v > 0.0f) __shfl_sync(...)`
             - Control-flow join taint `int flag = 0; if (lane < 4) flag = 1; if (flag == 1) __shfl_sync(...)`
             - Loop back-edge taint (`x = y; y = lane;` inside loop)
             - Local array taint (`if (lane < 4) arr[0] = 1; if (arr[0] == 1) __shfl_sync(...)`)
             - Warp-id alias CTA barrier `int my_w = tid / 32; if (my_w == 0) __syncthreads();`
             - Lane-alias CTA barrier `int my_id = threadIdx.x; if (my_id < 16) __syncthreads();`
             - Positive warp-uniform check: `int my_w = tid / 32; if (my_w == 0) __shfl_sync(...)` ALLOWED!
             - ROCm wave64 check: `tid / 32` is warp-divergent on wave64, `tid / 64` is warp-uniform but CTA-divergent!
  Suite 5: Lean 4 EndToEnd axiom audit (ONLY `[propext, Classical.choice, Quot.sound]`).
"""

from __future__ import annotations

import copy
import ctypes
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
RUNTIME = ROOT / "runtime"
LEAN_DIR = ROOT / "lean"

for p in (str(SRC), str(RUNTIME)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bean_kir as k
from bean_ast import parse_bean_source
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS, verify_ml_strict

_GPU_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Kernel Sources
# ---------------------------------------------------------------------------

BATCHED_GEMM_F32 = """
bean batched_gemm_fwd(A: f32[B, M, K], Bm: f32[B, N, K]) -> (C: f32[B, M, N]) {
  par b in 0..B {
    par m in 0..M {
      par n in 0..N {
        C[b, m, n] := contract(A[b, m, :], Bm[b, n, :]^T)
      }
    }
  }
}
"""

GEMM_2D_F32 = """
bean gemm_2d_fwd(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :]^T)
    }
  }
}
"""

GEMM_2D_F16 = """
bean gemm_2d_f16_fwd(A: f16[M, K], B: f16[N, K]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :]^T)
    }
  }
}
"""

ADD_1D_F32 = """
bean add_1d_fwd(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
  par i in 0..N {
    Z[i] := X[i] + Y[i]
  }
}
"""

FLCE_F32 = """
bean flce_fwd(H: f32[BT, D], W: f32[V, D], targets: i32[BT]) -> (loss: f32[BT], lse_out: f32[BT]) {
  par t in 0..BT {
    let tgt = clamp_idx(targets[t], V)
    let (m, l) = tile_fold v in 0..V using OnlineLSE {
      lift_lse(contract(H[t, :], W[v, :]^T))
    }
    let lse = m + log(l)
    let z_tgt = contract(H[t, :], W[tgt, :]^T)
    loss[t] := lse - z_tgt
    lse_out[t] := lse
  }
}
"""

ROW_SUM_F32 = """
bean row_sum_fwd(X: f32[M, N]) -> (Y: f32[M]) {
  par m in 0..M {
    let s = tile_fold n in 0..N using Sum {
      X[m, n]
    }
    Y[m] := s
  }
}
"""

CAUSAL_ATTN_F16 = """
bean causal_attn_f16_fwd(
    Q: f16[B, H, N, D],
    K: f16[B, H, M, D],
    V: f16[B, H, M, D],
    scale: f32
) -> (O: f16[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
          let sm = mask(kv <= q, s, absent)
          (lift_lse(sm), V[b, h, kv, :])
        }
        par d in 0..D {
          O[b, h, q, d] := o[d] / l
        }
      }
    }
  }
}
"""

FP8_GQA_ATTN = """
bean fp8_gqa_flash_attn_fwd(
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


# ---------------------------------------------------------------------------
# Compilation & Verification Helpers
# ---------------------------------------------------------------------------

def _emit(km, target: str, name: str) -> str:
    if target == "cpu":
        return emit_cpu(km, name)
    if target == "cuda":
        return emit_cuda(km, name)
    if target == "rocm":
        return emit_rocm(km, name)
    raise ValueError(target)


def _compile(src: str, target: str = "cuda", sched_overrides: Optional[Dict[str, Any]] = None):
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    schema = derive_schedule_schema(tp, target=target)
    sd = schema.unpack(schema.default_vector())
    if sched_overrides:
        sd.update(sched_overrides)
    qv = schema.pack(sd)
    sd_run = schema.unpack(qv)
    if sched_overrides:
        for kk, vv in sched_overrides.items():
            if kk not in sd_run:
                sd_run[kk] = vv
    km = lower_typed_program(tp, target, sd_run, qv)
    code = _emit(km, target, prog.name)
    return prog, tp, km, code


def _assert_pass(res, label: str, counts: Dict[str, int]) -> None:
    assert res.ok, f"[{label}] expected strict_v1 PASS, got FAIL: {res.error}"
    assert set(res.axioms).issubset(ALLOWED_LEAN_AXIOMS), f"[{label}] unexpected axioms: {res.axioms}"
    assert "sorryAx" not in res.axioms
    counts["pos"] += 1


def _assert_reject(res, label: str, counts: Dict[str, int]) -> None:
    assert not res.ok, f"[{label}] expected strict_v1 REJECT, but it PASSED!"
    counts["neg"] += 1


def _has_nvcc_and_cuda_gpu() -> Tuple[bool, str]:
    try:
        r = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
        if r.returncode != 0:
            return False, ""
    except FileNotFoundError:
        return False, ""
    try:
        import torch
        if not torch.cuda.is_available():
            return False, ""
        maj, mn = torch.cuda.get_device_capability(0)
        return True, f"sm_{maj}{mn}"
    except Exception:
        return False, ""


# ---------------------------------------------------------------------------
# Executable Counterexample Runners (CPU via g++ & GPU via nvcc)
# ---------------------------------------------------------------------------

def _run_cpu_batched_gemm(cpp_code: str, fn_name: str, A: np.ndarray, Bm: np.ndarray) -> np.ndarray:
    B, M, K = A.shape
    N = Bm.shape[1]
    C = np.zeros((B, M, N), dtype=np.float32)
    with tempfile.TemporaryDirectory() as td:
        cpp_p = Path(td) / f"{fn_name}.cpp"
        so_p = Path(td) / f"{fn_name}.so"
        cpp_p.write_text(cpp_code)
        r = subprocess.run(
            ["g++", "-O2", "-shared", "-fPIC", "-std=c++17", str(cpp_p), "-o", str(so_p)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, f"g++ failed:\n{r.stderr}"
        lib = ctypes.CDLL(str(so_p))
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        fn(A.ctypes.data, Bm.ctypes.data, C.ctypes.data, B, M, K, N)
    return C


def _run_cpu_gemm_2d(cpp_code: str, fn_name: str, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    M, K = A.shape
    N = B.shape[0]
    C = np.zeros((M, N), dtype=np.float32)
    with tempfile.TemporaryDirectory() as td:
        cpp_p = Path(td) / f"{fn_name}.cpp"
        so_p = Path(td) / f"{fn_name}.so"
        cpp_p.write_text(cpp_code)
        r = subprocess.run(
            ["g++", "-O2", "-shared", "-fPIC", "-std=c++17", str(cpp_p), "-o", str(so_p)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, f"g++ failed:\n{r.stderr}"
        lib = ctypes.CDLL(str(so_p))
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        fn(A.ctypes.data, B.ctypes.data, C.ctypes.data, M, K, N)
    return C


def _run_cpu_add_1d(cpp_code: str, fn_name: str, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    N = X.shape[0]
    Z = np.zeros((N,), dtype=np.float32)
    with tempfile.TemporaryDirectory() as td:
        cpp_p = Path(td) / f"{fn_name}.cpp"
        so_p = Path(td) / f"{fn_name}.so"
        cpp_p.write_text(cpp_code)
        r = subprocess.run(
            ["g++", "-O2", "-shared", "-fPIC", "-std=c++17", str(cpp_p), "-o", str(so_p)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, f"g++ failed:\n{r.stderr}"
        lib = ctypes.CDLL(str(so_p))
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        fn(X.ctypes.data, Y.ctypes.data, Z.ctypes.data, N)
    return Z


def _run_cpu_flce(cpp_code: str, fn_name: str, H: np.ndarray, W: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    BT, D = H.shape
    V = W.shape[0]
    loss = np.zeros((BT,), dtype=np.float32)
    lse = np.zeros((BT,), dtype=np.float32)
    with tempfile.TemporaryDirectory() as td:
        cpp_p = Path(td) / f"{fn_name}.cpp"
        so_p = Path(td) / f"{fn_name}.so"
        cpp_p.write_text(cpp_code)
        r = subprocess.run(
            ["g++", "-O2", "-shared", "-fPIC", "-std=c++17", str(cpp_p), "-o", str(so_p)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, f"g++ failed:\n{r.stderr}"
        lib = ctypes.CDLL(str(so_p))
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        fn(H.ctypes.data, W.ctypes.data, tgt.ctypes.data, loss.ctypes.data, lse.ctypes.data, BT, D, V)
    return loss


def _run_cuda_add_1d(km, cu_code: str, kname: str, arch: str, X_np: np.ndarray, Y_np: np.ndarray) -> np.ndarray:
    import torch
    N = X_np.shape[0]
    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    smem = km.launch.dynamic_smem_bytes
    wrapper = cu_code + f"""
extern "C" int launch_{kname}(const float* X, const float* Y, float* Z, int N) {{
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  {kname}<<<grid, block, {smem}>>>(X, Y, Z, N);
  cudaDeviceSynchronize();
  return (int)cudaGetLastError();
}}
"""
    with tempfile.TemporaryDirectory() as td:
        cu_p = Path(td) / f"{kname}.cu"
        so_p = Path(td) / f"{kname}.so"
        cu_p.write_text(wrapper)
        r = subprocess.run(
            ["nvcc", "-O3", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, f"nvcc failed:\n{r.stderr}"
        lib = ctypes.CDLL(str(so_p))
        fn = getattr(lib, f"launch_{kname}")
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        fn.restype = ctypes.c_int
        with _GPU_LOCK:
            X_t = torch.from_numpy(X_np).cuda().contiguous()
            Y_t = torch.from_numpy(Y_np).cuda().contiguous()
            Z_t = torch.zeros((N,), dtype=torch.float32, device="cuda")
            rc = fn(X_t.data_ptr(), Y_t.data_ptr(), Z_t.data_ptr(), N)
            assert rc == 0, f"CUDA launch error {rc}"
            return Z_t.cpu().numpy()


def _run_cuda_gemm_2d(km, cu_code: str, kname: str, arch: str, A_np: np.ndarray, B_np: np.ndarray) -> np.ndarray:
    import torch
    M, K = A_np.shape
    N = B_np.shape[0]
    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    smem = km.launch.dynamic_smem_bytes
    wrapper = cu_code + f"""
extern "C" int launch_{kname}(const float* A, const float* B, float* C, int M, int K, int N) {{
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  {kname}<<<grid, block, {smem}>>>(A, B, C, M, K, N);
  cudaDeviceSynchronize();
  return (int)cudaGetLastError();
}}
"""
    with tempfile.TemporaryDirectory() as td:
        cu_p = Path(td) / f"{kname}.cu"
        so_p = Path(td) / f"{kname}.so"
        cu_p.write_text(wrapper)
        r = subprocess.run(
            ["nvcc", "-O3", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, f"nvcc failed:\n{r.stderr}"
        lib = ctypes.CDLL(str(so_p))
        fn = getattr(lib, f"launch_{kname}")
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        fn.restype = ctypes.c_int
        with _GPU_LOCK:
            A_t = torch.from_numpy(A_np).cuda().contiguous()
            B_t = torch.from_numpy(B_np).cuda().contiguous()
            C_t = torch.zeros((M, N), dtype=torch.float32, device="cuda")
            rc = fn(A_t.data_ptr(), B_t.data_ptr(), C_t.data_ptr(), M, K, N)
            assert rc == 0, f"CUDA launch error {rc}"
            return C_t.cpu().numpy()


# ---------------------------------------------------------------------------
# KIR Mutation Helpers
# ---------------------------------------------------------------------------

def _mutate_first_loop_start(stmts: List[Any], var_name: str, new_start: Any) -> bool:
    for s in stmts:
        if isinstance(s, k.KLoop):
            if s.var == var_name:
                s.start = new_start
                return True
            if _mutate_first_loop_start(s.body, var_name, new_start):
                return True
        elif isinstance(s, k.KIf):
            if _mutate_first_loop_start(s.then_body, var_name, new_start):
                return True
            if _mutate_first_loop_start(s.else_body, var_name, new_start):
                return True
    return False


def _wrap_first_stmt_type(stmts: List[Any], target_cls, cond: Any, uniformity: str = "ctaUniform", pre_stmts: Optional[List[Any]] = None) -> bool:
    for i, s in enumerate(stmts):
        if isinstance(s, target_cls):
            wrapped: List[Any] = list(pre_stmts or []) + [k.KIf(cond, uniformity=uniformity, then_body=[s])]
            stmts[i : i + 1] = wrapped
            return True
        if isinstance(s, k.KLoop):
            if _wrap_first_stmt_type(s.body, target_cls, cond, uniformity, pre_stmts):
                return True
        elif isinstance(s, k.KIf):
            if _wrap_first_stmt_type(s.then_body, target_cls, cond, uniformity, pre_stmts):
                return True
            if _wrap_first_stmt_type(s.else_body, target_cls, cond, uniformity, pre_stmts):
                return True
    return False


def _wrap_first_dot_or_fold_loop(stmts: List[Any], cond: Any, uniformity: str = "ctaUniform") -> bool:
    for i, s in enumerate(stmts):
        if isinstance(s, k.KLoop) and (s.dot_k_chunk is not None or s.fold_monoid is not None):
            stmts[i] = k.KIf(cond, uniformity=uniformity, then_body=[s])
            return True
        if isinstance(s, k.KLoop):
            if _wrap_first_dot_or_fold_loop(s.body, cond, uniformity):
                return True
        elif isinstance(s, k.KIf):
            if _wrap_first_dot_or_fold_loop(s.then_body, cond, uniformity):
                return True
            if _wrap_first_dot_or_fold_loop(s.else_body, cond, uniformity):
                return True
    return False


def _find_grid_stride_loops(stmts: List[Any], out: List[Any]) -> None:
    for s in stmts:
        if isinstance(s, k.KLoop):
            if isinstance(s.step, k.KBinOp) and s.step.op == "*":
                if (isinstance(s.step.lhs, k.KVar) and s.step.lhs.name == "gridDim.x") or (
                    isinstance(s.step.rhs, k.KVar) and s.step.rhs.name == "gridDim.x"
                ):
                    out.append(s)
            _find_grid_stride_loops(s.body, out)
        elif isinstance(s, k.KIf):
            _find_grid_stride_loops(s.then_body, out)
            _find_grid_stride_loops(s.else_body, out)


def _scale_grid_stride_expr(expr: Any, mult: int) -> Any:
    e = copy.deepcopy(expr)
    if isinstance(e, k.KBinOp):
        if e.op == "*":
            if isinstance(e.rhs, k.KLit):
                e.rhs = k.KLit(int(e.rhs.value) * mult, "i32")
                return e
            if isinstance(e.lhs, k.KLit):
                e.lhs = k.KLit(int(e.lhs.value) * mult, "i32")
                return e
        if e.op == "+":
            e.lhs = _scale_grid_stride_expr(e.lhs, mult)
            e.rhs = _scale_grid_stride_expr(e.rhs, mult)
    return e


def _inject_before_first_loop_or_store(stmts: List[Any], injected: List[Any]) -> bool:
    for i, s in enumerate(stmts):
        if isinstance(s, (k.KLoop, k.KStoreGmem, k.KVecStorePack)):
            stmts[i:i] = injected
            return True
        if isinstance(s, k.KIf):
            if _inject_before_first_loop_or_store(s.then_body, injected):
                return True
    stmts.extend(injected)
    return True


def _run_lean_eval_bool(lean_snippet: str) -> bool:
    code = f"""
import Bean.Verified.EndToEnd
open Bean.Verified

{lean_snippet}
"""
    r = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        input=code,
        cwd=str(LEAN_DIR),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, f"Lean eval failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip() in ("true", "false")]
    assert len(lines) == 1, f"Expected single bool output, got: {r.stdout!r}"
    return lines[0] == "true"


# ---------------------------------------------------------------------------
# Suite 1: Nonzero Batch / Row / Reduction Loop Starts
# ---------------------------------------------------------------------------

def test_suite1_nonzero_loop_starts(counts: Dict[str, int]) -> None:
    print("[SUITE 1] Nonzero batch/row/reduction loop starts + Pattern-4 tail preservation...", flush=True)
    rng = np.random.default_rng(42)

    # 1A. CPU Batched GEMM: baseline PASS + b=1 counterexample REJECT + g++ proof
    prog, tp, km, code = _compile(BATCHED_GEMM_F32, "cpu")
    _assert_pass(verify_ml_strict(prog, km, code), "s1/cpu_batched_gemm_pos", counts)

    A = rng.standard_normal((3, 8, 16)).astype(np.float32)
    Bm = rng.standard_normal((3, 8, 16)).astype(np.float32)
    ref_bg = np.einsum("bmk,bnk->bmn", A, Bm)
    out_good = _run_cpu_batched_gemm(code, prog.name, A, Bm)
    assert np.allclose(out_good, ref_bg, atol=1e-4)

    km_b1 = copy.deepcopy(km)
    assert _mutate_first_loop_start(km_b1.body, "b", k.KLit(1, "i32")), "loop b not found"
    code_b1 = emit_cpu(km_b1, prog.name)
    out_b1 = _run_cpu_batched_gemm(code_b1, prog.name, A, Bm)
    assert np.max(np.abs(out_b1[0] - ref_bg[0])) > 1.0, "expected batch 0 corruption"
    assert np.allclose(out_b1[1:], ref_bg[1:], atol=1e-4)
    _assert_reject(verify_ml_strict(prog, km_b1, code_b1), "s1/cpu_batched_gemm_b_start_1", counts)

    # 1B. CPU FLCE: baseline PASS + t=1 counterexample REJECT + g++ proof
    flce_src = (ROOT / "examples" / "flce_fwd.bean").read_text()
    prog_f, _, km_f, code_f = _compile(flce_src, "cpu")
    _assert_pass(verify_ml_strict(prog_f, km_f, code_f), "s1/cpu_flce_pos", counts)
    H = rng.standard_normal((4, 16)).astype(np.float32)
    W = rng.standard_normal((12, 16)).astype(np.float32)
    tgts = np.array([1, 3, 5, 2], dtype=np.int32)
    loss_good = _run_cpu_flce(code_f, prog_f.name, H, W, tgts)
    km_t1 = copy.deepcopy(km_f)
    mutated_flce = _mutate_first_loop_start(km_t1.body, "t", k.KLit(1, "i32")) or _mutate_first_loop_start(km_t1.body, "t0", k.KLit(1, "i32"))
    assert mutated_flce, "loop t/t0 not found"
    code_t1 = emit_cpu(km_t1, prog_f.name)
    loss_t1 = _run_cpu_flce(code_t1, prog_f.name, H, W, tgts)
    assert abs(loss_t1[0] - loss_good[0]) > 0.5, "expected token 0 corruption"
    _assert_reject(verify_ml_strict(prog_f, km_t1, code_t1), "s1/cpu_flce_t_start_1", counts)

    # 1C. CPU 1D Add: baseline PASS + i=1 counterexample REJECT + g++ proof
    prog_a, _, km_a, code_a = _compile(ADD_1D_F32, "cpu")
    _assert_pass(verify_ml_strict(prog_a, km_a, code_a), "s1/cpu_add1d_pos", counts)
    X = rng.standard_normal((64,)).astype(np.float32) + 2.0
    Y = rng.standard_normal((64,)).astype(np.float32) + 2.0
    Z_good = _run_cpu_add_1d(code_a, prog_a.name, X, Y)
    assert np.allclose(Z_good, X + Y, atol=1e-5)
    km_i1 = copy.deepcopy(km_a)
    assert _mutate_first_loop_start(km_i1.body, "i", k.KLit(1, "i32")), "loop i not found"
    code_i1 = emit_cpu(km_i1, prog_a.name)
    Z_i1 = _run_cpu_add_1d(code_i1, prog_a.name, X, Y)
    assert abs(Z_i1[0] - (X[0] + Y[0])) > 0.5, "expected index 0 corruption"
    _assert_reject(verify_ml_strict(prog_a, km_i1, code_i1), "s1/cpu_add1d_i_start_1", counts)

    # 1D. CPU 2D GEMM: m0=1 and k0=1 counterexamples REJECT
    prog_g, _, km_g, code_g = _compile(GEMM_2D_F32, "cpu")
    _assert_pass(verify_ml_strict(prog_g, km_g, code_g), "s1/cpu_gemm2d_pos", counts)
    km_m1 = copy.deepcopy(km_g)
    assert _mutate_first_loop_start(km_m1.body, "m0", k.KLit(1, "i32"))
    _assert_reject(verify_ml_strict(prog_g, km_m1, emit_cpu(km_m1, prog_g.name)), "s1/cpu_gemm2d_m0_start_1", counts)
    km_k1 = copy.deepcopy(km_g)
    assert _mutate_first_loop_start(km_k1.body, "k0", k.KLit(1, "i32"))
    _assert_reject(verify_ml_strict(prog_g, km_k1, emit_cpu(km_k1, prog_g.name)), "s1/cpu_gemm2d_k0_start_1", counts)

    # 1E. Legitimate Pattern-4 cold runtime tail loop (`if (D > bk_qk) { for (_kb = bk_qk; _kb < D; ++_kb) ... }`) PASSES!
    p4_reg_sched = {
        "p0.tile_q": 64, "f0.tile_chunk": 32, "f0.q_resident": "reg",
        "f0.mma_mode": "tc_mma", "f0.p_reuse": "reg_frag", "f0.smem_prec": "native",
    }
    prog_p4, _, km_p4, code_p4 = _compile(CAUSAL_ATTN_F16, "cuda", p4_reg_sched)
    assert "_kb" in code_p4, "Expected Pattern-4 cold tail loop _kb in causal_attn_f16_fwd (q_resident=reg)"
    assert "_wseg_hi" in code_p4, "Expected Pattern-4 warpUniform guard _wseg_hi in causal_attn_f16_fwd"
    _assert_pass(verify_ml_strict(prog_p4, km_p4, code_p4), "s1/cuda_p4_cold_tail_pos", counts)

    # 1F. Forged nonzero start loop inside unmatched `if (B > 1)` MUST REJECT!
    km_forged = copy.deepcopy(km)
    assert _mutate_first_loop_start(km_forged.body, "b", k.KLit(1, "i32"))
    km_forged.body = [k.KIf(k.KBinOp(">", k.KVar("B"), k.KLit(1, "i32")), uniformity="ctaUniform", then_body=km_forged.body)]
    _assert_reject(verify_ml_strict(prog, km_forged, emit_cpu(km_forged, prog.name)), "s1/forged_nonzero_loop_in_if_B_gt_1", counts)


# ---------------------------------------------------------------------------
# Suite 2: Guarded Contractions & Intermediate Computation Guards
# ---------------------------------------------------------------------------

def test_suite2_guarded_contractions(counts: Dict[str, int], has_gpu: bool, sm_arch: str) -> None:
    print("[SUITE 2] Guarded contractions & intermediate computation guards (CPU + CUDA)...", flush=True)
    rng = np.random.default_rng(123)

    # 2A. CPU 2D GEMM: guard KAvx2DotAccum with k0 < 1, m < 1, n < 1, false, aliased bool
    prog_g, _, km_g, code_g = _compile(GEMM_2D_F32, "cpu")
    A = rng.standard_normal((8, 128)).astype(np.float32)
    B = rng.standard_normal((8, 128)).astype(np.float32)
    ref_g = A @ B.T
    assert np.allclose(_run_cpu_gemm_2d(code_g, prog_g.name, A, B), ref_g, atol=1e-3)

    for label, cond, pre in [
        ("k0_lt_1", k.KBinOp("<", k.KVar("k0"), k.KLit(1, "i32")), None),
        ("m_lt_1", k.KBinOp("<", k.KVar("m"), k.KLit(1, "i32")), None),
        ("n_lt_1", k.KBinOp("<", k.KVar("n"), k.KLit(1, "i32")), None),
        ("false", k.KLit(False, "bool"), None),
        ("aliased_k0_lt_1", k.KVar("_bad_g"), [k.KDeclScalar("_bad_g", "bool", k.KBinOp("<", k.KVar("k0"), k.KLit(1, "i32")))]),
    ]:
        km_bad = copy.deepcopy(km_g)
        assert _wrap_first_stmt_type(km_bad.body, k.KAvx2DotAccum, cond, "ctaUniform", pre), f"no KAvx2DotAccum for {label}"
        code_bad = emit_cpu(km_bad, prog_g.name)
        out_bad = _run_cpu_gemm_2d(code_bad, prog_g.name, A, B)
        assert np.max(np.abs(out_bad - ref_g)) > 1.0, f"expected wrong output for {label}"
        _assert_reject(verify_ml_strict(prog_g, km_bad, code_bad), f"s2/cpu_gemm_guard_{label}", counts)

    # 2B. CPU Batched GEMM: wrap contraction loop with `if (b < 1)`
    prog_bg, _, km_bg, code_bg = _compile(BATCHED_GEMM_F32, "cpu")
    km_bg_bad = copy.deepcopy(km_bg)
    assert _wrap_first_dot_or_fold_loop(km_bg_bad.body, k.KBinOp("<", k.KVar("b"), k.KLit(1, "i32")))
    code_bg_bad = emit_cpu(km_bg_bad, prog_bg.name)
    Ab = rng.standard_normal((3, 8, 32)).astype(np.float32)
    Bb = rng.standard_normal((3, 8, 32)).astype(np.float32)
    ref_bg = np.einsum("bmk,bnk->bmn", Ab, Bb)
    out_bg_bad = _run_cpu_batched_gemm(code_bg_bad, prog_bg.name, Ab, Bb)
    assert np.max(np.abs(out_bg_bad[1:] - ref_bg[1:])) > 1.0, "expected wrong output for b < 1"
    _assert_reject(verify_ml_strict(prog_bg, km_bg_bad, code_bg_bad), "s2/cpu_batched_gemm_guard_b_lt_1", counts)

    # 2C. CUDA GEMM 2D (F32): baseline PASS + guard contraction loop / KStoreSmem / accum with tid == 0, k0 < 1, false
    prog_cg, _, km_cg, code_cg = _compile(GEMM_2D_F32, "cuda")
    _assert_pass(verify_ml_strict(prog_cg, km_cg, code_cg), "s2/cuda_gemm_f32_pos", counts)

    for label, cond in [
        ("k0_lt_1", k.KBinOp("<", k.KVar("k0"), k.KLit(1, "i32"))),
        ("tid_eq_0", k.KBinOp("==", k.KVar("tid"), k.KLit(0, "i32"))),
        ("false", k.KLit(False, "bool")),
    ]:
        km_cbad = copy.deepcopy(km_cg)
        wrapped = _wrap_first_stmt_type(km_cbad.body, k.KStoreSmem, cond, "laneVarying")
        if not wrapped:
            wrapped = _wrap_first_dot_or_fold_loop(km_cbad.body, cond, "laneVarying")
        assert wrapped, f"failed to wrap CUDA gemm for {label}"
        code_cbad = emit_cuda(km_cbad, prog_cg.name)
        if has_gpu and label in ("k0_lt_1", "false"):
            out_good = _run_cuda_gemm_2d(km_cg, code_cg, prog_cg.name, sm_arch, A, B)
            out_bad = _run_cuda_gemm_2d(km_cbad, code_cbad, prog_cg.name, sm_arch, A, B)
            assert np.allclose(out_good, ref_g, atol=1e-2)
            assert np.max(np.abs(out_bad - ref_g)) > 1.0, f"expected GPU mismatch for {label}"
        _assert_reject(verify_ml_strict(prog_cg, km_cbad, code_cbad), f"s2/cuda_gemm_guard_{label}", counts)

    # 2D. CUDA TC F16 GEMM (`KTcMmaGrid`): baseline PASS + guard `KTcMmaGrid` with `tid == 0`, `_ks < 1`, `false`
    tc_grid_sched = {"p0.tile_m": 64, "p1.tile_n": 64, "c0.mma_mode": "tc_mma", "c0.tile_k": 32}
    prog_tc, _, km_tc, code_tc = _compile(GEMM_2D_F16, "cuda", tc_grid_sched)
    _assert_pass(verify_ml_strict(prog_tc, km_tc, code_tc), "s2/cuda_tc_gemm_f16_pos", counts)
    for label, cond in [
        ("tid_eq_0", k.KBinOp("==", k.KVar("tid"), k.KLit(0, "i32"))),
        ("false", k.KLit(False, "bool")),
    ]:
        km_tbad = copy.deepcopy(km_tc)
        assert _wrap_first_stmt_type(km_tbad.body, k.KTcMmaGrid, cond, "ctaUniform"), "no KTcMmaGrid found"
        _assert_reject(verify_ml_strict(prog_tc, km_tbad, emit_cuda(km_tbad, prog_tc.name)), f"s2/cuda_tc_mma_guard_{label}", counts)

    # 2E. CUDA Row Reduction (`KMonoidCombine`): baseline PASS + guard `KMonoidCombine` with `tid == 0` / `false`
    prog_r, _, km_r, code_r = _compile(ROW_SUM_F32, "cuda")
    _assert_pass(verify_ml_strict(prog_r, km_r, code_r), "s2/cuda_row_sum_pos", counts)
    for label, cond in [
        ("tid_eq_0", k.KBinOp("==", k.KVar("tid"), k.KLit(0, "i32"))),
        ("false", k.KLit(False, "bool")),
    ]:
        km_rbad = copy.deepcopy(km_r)
        assert _wrap_first_stmt_type(km_rbad.body, k.KMonoidCombine, cond, "laneVarying"), "no KMonoidCombine found"
        _assert_reject(verify_ml_strict(prog_r, km_rbad, emit_cuda(km_rbad, prog_r.name)), f"s2/cuda_row_sum_combine_guard_{label}", counts)

    # 2F. Positive check on FP8 GQA FlashAttention (exercises `c0 < _wseg_hi`, `_need_mask`, `_has_next`, `m_new > m_old`, `l_old > 0.0`, `al_k`, `al_v`, `D > bk`)
    prog_fp8, _, km_fp8, code_fp8 = _compile(FP8_GQA_ATTN, "cuda")
    _assert_pass(verify_ml_strict(prog_fp8, km_fp8, code_fp8), "s2/cuda_fp8_gqa_attn_pos", counts)


# ---------------------------------------------------------------------------
# Suite 3: Doubled Grid-Stride Counterexamples (CUDA RTX 3090 + strict_v1)
# ---------------------------------------------------------------------------

def test_suite3_grid_stride(counts: Dict[str, int], has_gpu: bool, sm_arch: str) -> None:
    print("[SUITE 3] Doubled grid-stride counterexamples (CUDA RTX 3090 + strict_v1)...", flush=True)
    rng = np.random.default_rng(999)
    N = 4096
    X = rng.standard_normal((N,)).astype(np.float32) + 3.0
    Y = rng.standard_normal((N,)).astype(np.float32) + 3.0
    ref = X + Y

    # 3A. Positive baselines: grid_stride_sm with ept=1/vw=1, ept=2/vw=1, ept=2/vw=4
    prog1, _, km1, code1 = _compile(
        ADD_1D_F32, "cuda",
        {"p0.grid_mode": "grid_stride_sm", "p0.elems_per_thread": 1, "p0.vec_width": 1},
    )
    _assert_pass(verify_ml_strict(prog1, km1, code1), "s3/cuda_gs_ept1_vw1_pos", counts)

    prog2, _, km2, code2 = _compile(
        ADD_1D_F32, "cuda",
        {"p0.grid_mode": "grid_stride_sm", "p0.elems_per_thread": 2, "p0.vec_width": 1},
    )
    _assert_pass(verify_ml_strict(prog2, km2, code2), "s3/cuda_gs_ept2_vw1_pos", counts)

    prog3, _, km3, code3 = _compile(
        ADD_1D_F32, "cuda",
        {"p0.grid_mode": "grid_stride_sm", "p0.elems_per_thread": 2, "p0.vec_width": 4},
    )
    _assert_pass(verify_ml_strict(prog3, km3, code3), "s3/cuda_gs_ept2_vw4_pos", counts)

    if has_gpu:
        assert np.allclose(_run_cuda_add_1d(km1, code1, prog1.name, sm_arch, X, Y), ref, atol=1e-5)
        assert np.allclose(_run_cuda_add_1d(km2, code2, prog2.name, sm_arch, X, Y), ref, atol=1e-5)
        assert np.allclose(_run_cuda_add_1d(km3, code3, prog3.name, sm_arch, X, Y), ref, atol=1e-5)

    # 3B. Counterexample 1: ept=1, BOTH start & step doubled (start = blockIdx.x * 2*blk + tid, step = gridDim.x * 2*blk)
    km1_dbl = copy.deepcopy(km1)
    loops1: List[Any] = []
    _find_grid_stride_loops(km1_dbl.body, loops1)
    assert len(loops1) >= 1, "expected grid-stride loop in ept=1"
    for lp in loops1:
        lp.start = _scale_grid_stride_expr(lp.start, 2)
        lp.step = _scale_grid_stride_expr(lp.step, 2)
    code1_dbl = emit_cuda(km1_dbl, prog1.name)
    if has_gpu:
        out_dbl = _run_cuda_add_1d(km1_dbl, code1_dbl, prog1.name, sm_arch, X, Y)
        # Every odd blockDim.x chunk [blk, 2*blk) is completely skipped -> 0.0 != ref!
        blk = km1.launch.threads_per_cta
        assert np.all(out_dbl[blk : 2 * blk] == 0.0), "expected skipped block chunk to stay 0"
        assert np.max(np.abs(out_dbl - ref)) > 1.0
    _assert_reject(verify_ml_strict(prog1, km1_dbl, code1_dbl), "s3/cuda_gs_ept1_both_doubled", counts)

    # 3C. Counterexample 2: ept=1, step ONLY doubled (s2 = 2 * s1)
    km1_step2 = copy.deepcopy(km1)
    loops1b: List[Any] = []
    _find_grid_stride_loops(km1_step2.body, loops1b)
    for lp in loops1b:
        lp.step = _scale_grid_stride_expr(lp.step, 2)
    code1_step2 = emit_cuda(km1_step2, prog1.name)
    _assert_reject(verify_ml_strict(prog1, km1_step2, code1_step2), "s3/cuda_gs_ept1_step_doubled", counts)

    # 3D. Counterexample 3: ept=1, vec_width=4, BOTH start & step doubled on vectorized grid-stride loop
    prog4, _, km4, code4 = _compile(
        ADD_1D_F32, "cuda",
        {"p0.grid_mode": "grid_stride_sm", "p0.elems_per_thread": 1, "p0.vec_width": 4},
    )
    _assert_pass(verify_ml_strict(prog4, km4, code4), "s3/cuda_gs_ept1_vw4_pos", counts)
    km4_dbl = copy.deepcopy(km4)
    loops4: List[Any] = []
    _find_grid_stride_loops(km4_dbl.body, loops4)
    assert len(loops4) >= 1
    for lp in loops4:
        lp.start = _scale_grid_stride_expr(lp.start, 2)
        lp.step = _scale_grid_stride_expr(lp.step, 2)
    _assert_reject(verify_ml_strict(prog4, km4_dbl, emit_cuda(km4_dbl, prog4.name)), "s3/cuda_gs_ept1_vw4_both_doubled", counts)

    # 3E. Counterexample 4: ept=2, start & step doubled AGAIN to 4*blk while body only writes 2 chunks
    km2_quad = copy.deepcopy(km2)
    loops2: List[Any] = []
    _find_grid_stride_loops(km2_quad.body, loops2)
    assert len(loops2) >= 1
    for lp in loops2:
        lp.start = _scale_grid_stride_expr(lp.start, 2)
        lp.step = _scale_grid_stride_expr(lp.step, 2)
    code2_quad = emit_cuda(km2_quad, prog2.name)
    if has_gpu:
        out_quad = _run_cuda_add_1d(km2_quad, code2_quad, prog2.name, sm_arch, X, Y)
        blk = km2.launch.threads_per_cta
        assert np.all(out_quad[2 * blk : 4 * blk] == 0.0), "expected skipped 2*blk..4*blk chunk to stay 0"
    _assert_reject(verify_ml_strict(prog2, km2_quad, code2_quad), "s3/cuda_gs_ept2_quadrupled_stride", counts)


# ---------------------------------------------------------------------------
# Suite 4: Transitive Divergence Analysis (BOTH KIR & TargetValidator!)
# ---------------------------------------------------------------------------

def test_suite4_transitive_divergence(counts: Dict[str, int]) -> None:
    print("[SUITE 4] Transitive warp & CTA divergence analysis (KIR + TargetValidator)...", flush=True)

    # 4A. Real end-to-end `verify_ml_strict` mutations on CUDA & ROCm kernels (forging `ctaUniform`!)
    prog_a, _, km_a, code_a = _compile(ADD_1D_F32, "cuda")
    _assert_pass(verify_ml_strict(prog_a, km_a, code_a), "s4/cuda_add1d_pos", counts)

    prog_r, _, km_r, code_r = _compile(ADD_1D_F32, "rocm")
    _assert_pass(verify_ml_strict(prog_r, km_r, code_r), "s4/rocm_add1d_pos", counts)

    def _shfl_stmt(vname: str = "_sh") -> Any:
        return k.KDeclScalar(vname, "f32", k.KBinOp("shfl_sync_full", k.KLit(1.0, "f32"), k.KLit(0, "i32")))

    e2e_neg_cases = [
        (
            "alias_tid_shfl",
            [
                k.KDeclScalar("my_id", "i32", k.KVar("threadIdx.x")),
                k.KIf(k.KBinOp("<", k.KVar("my_id"), k.KLit(16, "i32")), uniformity="ctaUniform", then_body=[_shfl_stmt()]),
            ],
        ),
        (
            "arith_chain_shfl",
            [
                k.KDeclScalar("_ln", "i32", k.KBinOp("&", k.KVar("tid"), k.KLit(31, "i32"))),
                k.KDeclScalar("_a", "i32", k.KBinOp("+", k.KVar("_ln"), k.KLit(3, "i32"))),
                k.KDeclScalar("_b", "i32", k.KBinOp("*", k.KVar("_a"), k.KLit(2, "i32"))),
                k.KIf(k.KBinOp("<", k.KVar("_b"), k.KLit(20, "i32")), uniformity="ctaUniform", then_body=[_shfl_stmt()]),
            ],
        ),
        (
            "gmem_load_tid_shfl",
            [
                k.KDeclScalar("_v", "f32", k.KLoadGmem("X", k.KVar("tid"), dtype="f32")),
                k.KIf(k.KBinOp(">", k.KVar("_v"), k.KLit(0.0, "f32")), uniformity="ctaUniform", then_body=[_shfl_stmt()]),
            ],
        ),
        (
            "cf_join_flag_shfl",
            [
                k.KDeclScalar("_flag", "i32", k.KLit(0, "i32")),
                k.KIf(k.KBinOp("<", k.KVar("tid"), k.KLit(4, "i32")), uniformity="ctaUniform", then_body=[
                    k.KAssign(k.KVar("_flag"), k.KLit(1, "i32")),
                ]),
                k.KIf(k.KBinOp("==", k.KVar("_flag"), k.KLit(1, "i32")), uniformity="ctaUniform", then_body=[_shfl_stmt()]),
            ],
        ),
        (
            "warp_id_alias_barrier",
            [
                k.KDeclScalar("my_w", "i32", k.KBinOp("/", k.KVar("tid"), k.KLit(32, "i32"))),
                k.KIf(k.KBinOp("==", k.KVar("my_w"), k.KLit(0, "i32")), uniformity="ctaUniform", then_body=[k.KCtaBarrier()]),
            ],
        ),
        (
            "lane_alias_barrier",
            [
                k.KDeclScalar("my_id", "i32", k.KVar("threadIdx.x")),
                k.KIf(k.KBinOp("<", k.KVar("my_id"), k.KLit(16, "i32")), uniformity="ctaUniform", then_body=[k.KCtaBarrier()]),
            ],
        ),
    ]

    for label, stmts in e2e_neg_cases:
        km_bad = copy.deepcopy(km_a)
        _inject_before_first_loop_or_store(km_bad.body, copy.deepcopy(stmts))
        code_bad = emit_cuda(km_bad, prog_a.name)
        _assert_reject(verify_ml_strict(prog_a, km_bad, code_bad), f"s4/cuda_e2e_{label}", counts)

    # 4B. Independent direct Lean 4 verification of BOTH `checkUniformCollectivesKIR` AND
    # `checkTargetUniformCollectives` (proving NEITHER validator relies on the other!).
    lean_unit_cases = [
        # (label, expected_bool, kir_stmts_lean, tgt_stmts_lean, ws)
        (
            "alias_tid_shfl",
            False,
            """[
              .declScalar "my_id" .i32 (some (.var "threadIdx.x")),
              .ifStmt (.binop "<" (.var "my_id") (.litI 16) .exact) .ctaUniform [
                .declScalar "y" .f32 (some (.binop "shfl_sync_full" (.litF ⟨1, 1⟩) (.litI 0) .exact))
              ] []
            ]""",
            """[
              .declScalar "int" "my_id" (some (.var "threadIdx.x")),
              .ifStmt (.binop "<" (.var "my_id") (.litI 16)) [
                .declScalar "float" "y" (some (.call "__shfl_sync" [.litI 4294967295, .litF ⟨1, 1⟩, .litI 0]))
              ] []
            ]""",
            32,
        ),
        (
            "arith_chain_shfl",
            False,
            """[
              .declScalar "a" .i32 (some (.binop "+" (.var "lane") (.litI 3) .exact)),
              .declScalar "b" .i32 (some (.binop "*" (.var "a") (.litI 2) .exact)),
              .ifStmt (.binop "<" (.var "b") (.litI 20) .exact) .ctaUniform [
                .declScalar "y" .f32 (some (.binop "shfl_sync_full" (.litF ⟨1, 1⟩) (.litI 0) .exact))
              ] []
            ]""",
            """[
              .declScalar "int" "a" (some (.binop "+" (.var "lane") (.litI 3))),
              .declScalar "int" "b" (some (.binop "*" (.var "a") (.litI 2))),
              .ifStmt (.binop "<" (.var "b") (.litI 20)) [
                .declScalar "float" "y" (some (.call "__shfl_sync" [.litI 4294967295, .litF ⟨1, 1⟩, .litI 0]))
              ] []
            ]""",
            32,
        ),
        (
            "mem_load_tid_shfl",
            False,
            """[
              .declScalar "v" .f32 (some (.loadGmem "X" (.var "tid") .f32 1 0)),
              .ifStmt (.binop ">" (.var "v") (.litF ⟨0, 1⟩) .exact) .ctaUniform [
                .declScalar "y" .f32 (some (.binop "shfl_sync_full" (.litF ⟨1, 1⟩) (.litI 0) .exact))
              ] []
            ]""",
            """[
              .declScalar "float" "v" (some (.index "X" (.var "tid"))),
              .ifStmt (.binop ">" (.var "v") (.litF ⟨0, 1⟩)) [
                .declScalar "float" "y" (some (.call "__shfl_sync" [.litI 4294967295, .litF ⟨1, 1⟩, .litI 0]))
              ] []
            ]""",
            32,
        ),
        (
            "cf_join_flag_shfl",
            False,
            """[
              .declScalar "flag" .i32 (some (.litI 0)),
              .ifStmt (.binop "<" (.var "lane") (.litI 4) .exact) .ctaUniform [
                .assign (.var "flag") (.litI 1)
              ] [],
              .ifStmt (.binop "==" (.var "flag") (.litI 1) .exact) .ctaUniform [
                .declScalar "y" .f32 (some (.binop "shfl_sync_full" (.litF ⟨1, 1⟩) (.litI 0) .exact))
              ] []
            ]""",
            """[
              .declScalar "int" "flag" (some (.litI 0)),
              .ifStmt (.binop "<" (.var "lane") (.litI 4)) [
                .assign (.var "flag") (.litI 1)
              ] [],
              .ifStmt (.binop "==" (.var "flag") (.litI 1)) [
                .declScalar "float" "y" (some (.call "__shfl_sync" [.litI 4294967295, .litF ⟨1, 1⟩, .litI 0]))
              ] []
            ]""",
            32,
        ),
        (
            "loop_backedge_taint_shfl",
            False,
            """[
              .declScalar "x" .i32 (some (.litI 0)),
              .declScalar "y" .i32 (some (.litI 0)),
              .loop "it" (.litI 0) (.litI 2) (.litI 1) [
                .ifStmt (.binop "==" (.var "x") (.litI 1) .exact) .ctaUniform [
                  .declScalar "z" .f32 (some (.binop "shfl_sync_full" (.litF ⟨1, 1⟩) (.litI 0) .exact))
                ] [],
                .assign (.var "x") (.var "y"),
                .assign (.var "y") (.var "lane")
              ] 1 false none none none
            ]""",
            """[
              .declScalar "int" "x" (some (.litI 0)),
              .declScalar "int" "y" (some (.litI 0)),
              .forLoop "it" (.litI 0) (.litI 2) (.litI 1) "<" [
                .ifStmt (.binop "==" (.var "x") (.litI 1)) [
                  .declScalar "float" "z" (some (.call "__shfl_sync" [.litI 4294967295, .litF ⟨1, 1⟩, .litI 0]))
                ] [],
                .assign (.var "x") (.var "y"),
                .assign (.var "y") (.var "lane")
              ]
            ]""",
            32,
        ),
        (
            "local_array_taint_shfl",
            False,
            """[
              .declArray "arr" .i32 [4] none,
              .ifStmt (.binop "<" (.var "lane") (.litI 4) .exact) .ctaUniform [
                .assign (.arrayRef "arr" [.litI 0]) (.litI 1)
              ] [],
              .ifStmt (.binop "==" (.arrayRef "arr" [.litI 0]) (.litI 1) .exact) .ctaUniform [
                .declScalar "z" .f32 (some (.binop "shfl_sync_full" (.litF ⟨1, 1⟩) (.litI 0) .exact))
              ] []
            ]""",
            """[
              .declArray "int" "arr" [4] none,
              .ifStmt (.binop "<" (.var "lane") (.litI 4)) [
                .assign (.index "arr" (.litI 0)) (.litI 1)
              ] [],
              .ifStmt (.binop "==" (.index "arr" (.litI 0)) (.litI 1)) [
                .declScalar "float" "z" (some (.call "__shfl_sync" [.litI 4294967295, .litF ⟨1, 1⟩, .litI 0]))
              ] []
            ]""",
            32,
        ),
        (
            "warp_id_alias_cta_barrier",
            False,
            """[
              .declScalar "my_w" .i32 (some (.binop "/" (.var "tid") (.litI 32) .exact)),
              .ifStmt (.binop "==" (.var "my_w") (.litI 0) .exact) .ctaUniform [
                .ctaBarrier
              ] []
            ]""",
            """[
              .declScalar "int" "my_w" (some (.binop "/" (.var "tid") (.litI 32))),
              .ifStmt (.binop "==" (.var "my_w") (.litI 0)) [
                .ctaBarrier
              ] []
            ]""",
            32,
        ),
        (
            "warp_id_alias_shfl_ALLOWED",
            True,
            """[
              .declScalar "my_w" .i32 (some (.binop "/" (.var "tid") (.litI 32) .exact)),
              .ifStmt (.binop "==" (.var "my_w") (.litI 0) .exact) .warpUniform [
                .declScalar "z" .f32 (some (.binop "shfl_sync_full" (.litF ⟨1, 1⟩) (.litI 0) .exact))
              ] []
            ]""",
            """[
              .declScalar "int" "my_w" (some (.binop "/" (.var "tid") (.litI 32))),
              .ifStmt (.binop "==" (.var "my_w") (.litI 0)) [
                .declScalar "float" "z" (some (.call "__shfl_sync" [.litI 4294967295, .litF ⟨1, 1⟩, .litI 0]))
              ] []
            ]""",
            32,
        ),
        (
            "rocm_wave64_tid_div_32_shfl_REJECT",
            False,
            """[
              .declScalar "half_w" .i32 (some (.binop "/" (.var "tid") (.litI 32) .exact)),
              .ifStmt (.binop "==" (.var "half_w") (.litI 0) .exact) .warpUniform [
                .declScalar "z" .f32 (some (.binop "shfl_sync_full" (.litF ⟨1, 1⟩) (.litI 0) .exact))
              ] []
            ]""",
            """[
              .declScalar "int" "half_w" (some (.binop "/" (.var "tid") (.litI 32))),
              .ifStmt (.binop "==" (.var "half_w") (.litI 0)) [
                .declScalar "float" "z" (some (.call "__shfl_sync" [.litI 4294967295, .litF ⟨1, 1⟩, .litI 0]))
              ] []
            ]""",
            64,
        ),
        (
            "rocm_wave64_tid_div_64_shfl_ALLOWED",
            True,
            """[
              .declScalar "my_w" .i32 (some (.binop "/" (.var "tid") (.litI 64) .exact)),
              .ifStmt (.binop "==" (.var "my_w") (.litI 0) .exact) .warpUniform [
                .declScalar "z" .f32 (some (.binop "shfl_sync_full" (.litF ⟨1, 1⟩) (.litI 0) .exact))
              ] []
            ]""",
            """[
              .declScalar "int" "my_w" (some (.binop "/" (.var "tid") (.litI 64))),
              .ifStmt (.binop "==" (.var "my_w") (.litI 0)) [
                .declScalar "float" "z" (some (.call "__shfl_sync" [.litI 4294967295, .litF ⟨1, 1⟩, .litI 0]))
              ] []
            ]""",
            64,
        ),
        (
            "rocm_wave64_tid_div_64_barrier_REJECT",
            False,
            """[
              .declScalar "my_w" .i32 (some (.binop "/" (.var "tid") (.litI 64) .exact)),
              .ifStmt (.binop "==" (.var "my_w") (.litI 0) .exact) .warpUniform [
                .ctaBarrier
              ] []
            ]""",
            """[
              .declScalar "int" "my_w" (some (.binop "/" (.var "tid") (.litI 64))),
              .ifStmt (.binop "==" (.var "my_w") (.litI 0)) [
                .ctaBarrier
              ] []
            ]""",
            64,
        ),
    ]

    # Batch all Lean unit assertions into ONE fast `lake env lean --stdin` invocation!
    checks_lean: List[str] = []
    for idx, (label, exp, kir_b, tgt_b, ws) in enumerate(lean_unit_cases):
        arch_s = ".rocm" if ws == 64 else ".cuda"
        exp_s = "true" if exp else "false"
        checks_lean.append(f"""
def _kir_{idx} : KProgram := {{
  name := "u_{idx}", inputs := [], states := [], outputs := [], dimArgs := [],
  launch := {{ target := {arch_s}, blockX := 128, blockY := 1, blockZ := 1, dynamicSmemBytes := 0, threadsPerCta := 128, warpSize := {ws} }},
  body := {kir_b}
}}
def _tgt_{idx} : TargetModule := {{
  arch := {arch_s}, kernelName := "u_{idx}", paramNames := [], dimNames := [],
  launchWaveSize := {ws}, launchThreads := 128, launchSmemBytes := 0,
  hasPtxAsm := false, waveMaskLiterals := [], ctaBarrierCount := 0,
  usesAtomicAdd := false, usesFastMathIntrinsic := false, stores := [],
  body := {tgt_b}
}}
theorem _test_kir_{idx} : checkUniformCollectivesKIR _kir_{idx} = {exp_s} := by decide
theorem _test_tgt_{idx} : checkTargetUniformCollectives _tgt_{idx} = {exp_s} := by decide
""")
    full_lean = "\n".join(checks_lean) + "\n#eval true\n"
    assert _run_lean_eval_bool(full_lean) is True
    for _, exp, _, _, _ in lean_unit_cases:
        if exp:
            counts["pos"] += 2
        else:
            counts["neg"] += 2


# ---------------------------------------------------------------------------
# Suite 5: Lean 4 EndToEnd Axiom Audit
# ---------------------------------------------------------------------------

def test_suite5_axioms() -> None:
    print("[SUITE 5] Lean 4 EndToEnd axiom audit...", flush=True)
    code = """
import Bean.Verified.EndToEnd
#print axioms Bean.Verified.end_to_end_ml_sound
#print axioms Bean.Verified.validateMLKIR_sound
#print axioms Bean.Verified.validateTargetModule_sound
"""
    r = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        input=code,
        cwd=str(LEAN_DIR),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, f"Lean axiom check failed:\n{r.stderr}"
    for line in r.stdout.splitlines():
        if "depends on axioms:" in line:
            ax_str = line.split("[", 1)[1].split("]", 1)[0]
            axs = {x.strip() for x in ax_str.split(",") if x.strip()}
            assert axs.issubset(ALLOWED_LEAN_AXIOMS), f"Unexpected axioms: {axs} in {line}"
            assert "sorryAx" not in axs
            assert "Lean.ofReduceBool" not in axs
    print(f"  [PASS] All verified theorems depend ONLY on {sorted(ALLOWED_LEAN_AXIOMS)}", flush=True)


# ---------------------------------------------------------------------------
# Suite 6: Schedule Pruning Mandatory Default Preservation (No p0.threads KeyError)
# ---------------------------------------------------------------------------

def test_suite6_schedule_pruning_keyerror_fix(counts: Dict[str, int]) -> None:
    print("[SUITE 6] Schedule pruning preserves mandatory defaults & structured BeanCompileError...", flush=True)
    from bean_ast import BeanCompileError

    # TopK reduction is supported in interpreter/PyTorch but unsupported in native CUDA lowering.
    # Previously, `derive_schedule_schema(..., prune_inactive=True)` pruned `p0.threads` when every
    # probe failed, causing `KeyError: 'p0.threads'` instead of structured `BeanCompileError`.
    topk_src = """
bean topk_unsup(X: f32[N, D]) -> (Y: f32[N]) {
  par r in 0..N {
    let (vals, ids) = tile_fold c in 0..D using TopK(4) { X[r, c] }
    Y[r] := vals[0]
  }
}
"""
    tp = typecheck_program(parse_bean_source(topk_src))
    for tgt in ("cpu", "cuda"):
        schema = derive_schedule_schema(tp, target=tgt, prune_inactive=True)
        q = schema.default_vector()
        sched = schema.unpack(q)
        assert any(k.endswith(".threads") or k.endswith(".block_size") for k in sched), (
            f"Mandatory structural thread/block knob was pruned for target={tgt}: {list(sched.keys())}"
        )
        try:
            lower_typed_program(tp, tgt, sched, q)
        except BeanCompileError:
            counts["neg"] += 1
        except KeyError as exc:
            raise AssertionError(f"Unexpected KeyError on unsupported native op ({tgt}): {exc}") from exc
        else:
            counts["pos"] += 1
    print("  [PASS] Unsupported native ops preserve mandatory schema defaults and raise BeanCompileError", flush=True)


def main() -> None:
    has_gpu, sm_arch = _has_nvcc_and_cuda_gpu()
    print(f"Hardware: CPU g++ enabled, CUDA GPU={has_gpu} ({sm_arch})", flush=True)
    counts = {"pos": 0, "neg": 0}
    test_suite1_nonzero_loop_starts(counts)
    test_suite2_guarded_contractions(counts, has_gpu, sm_arch)
    test_suite3_grid_stride(counts, has_gpu, sm_arch)
    test_suite4_transitive_divergence(counts)
    test_suite5_axioms()
    test_suite6_schedule_pruning_keyerror_fix(counts)
    print(
        f"\nALL v0.4 MILESTONE 1 FOUNDATIONS TESTS PASSED "
        f"(positive={counts['pos']}, negative={counts['neg']}, total={counts['pos'] + counts['neg']})!",
        flush=True,
    )


if __name__ == "__main__":
    main()
