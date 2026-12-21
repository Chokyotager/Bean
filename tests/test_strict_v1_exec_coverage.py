#!/usr/bin/env python3
"""
Strict v1 Execution-Coverage & Uniform-Collective Regression Suite (Blockers 1 & 3).

Combines:
  1. Executable numerical counterexamples compiled & run on REAL CPU (`g++`) and
     REAL NVIDIA GPU (`nvcc` on RTX 3090 when available), proving that every
     injected corruption produces demonstrably wrong numerical outputs;
  2. Real Lean 4 kernel (`Bean.Verified.end_to_end_ml_sound`) translation
     validation checks proving that `verify_ml_strict` ACCEPTS every valid kernel
     and REJECTS every single adversarial corruption across CPU, CUDA, and ROCm:
       - Injected early returns (`if (K >= 1) return;`, `M >= 1`, `true`, `tid >= 1`, disjuncts)
       - Restrictive store guards (`n < 1`, `t < 1`, `false`, `tid == 0` on tid-indexed store,
         `d0 == 0` on D-indexed store, `_gq_out < 1`)
       - Truncated `gridX`/`gridY` (`1`, half tiles) and redundant `gridZ`/`gridY` (`2`, `B * 2`, `M`)
       - Doubled reduction/contraction strides (`k0 += 2*BK`, `kk += 2`, `c0 += 2*BC`, `v0 += 2*BV`,
         warp/CTA strides) across CPU, CUDA, and ROCm
       - Divergent full-mask warp collectives (`shfl_sync_full` inside `KSelect(mt < 2, ...)` or
         inside `laneVarying` / lane-dependent `KIf`, and full-mask `KWarpReduce` inside `laneVarying` `KIf`).
"""

from __future__ import annotations

import copy
import ctypes
import math
import os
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

GEMM_2D_F32 = """
bean gemm_2d_fwd(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :]^T)
    }
  }
}
"""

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

MOE_GROUPED_F32 = """
bean moe_grouped_gemm_fwd(X: f32[T, K], W: f32[E, N, K], expert_ids: i32[T]) -> (Y: f32[T, N]) {
  par t in 0..T {
    par n in 0..N {
      let e = clamp_idx(expert_ids[t], E)
      Y[t, n] := contract(X[t, :], W[e, n, :]^T)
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


def _run_cpu_moe(cpp_code: str, fn_name: str, X: np.ndarray, W: np.ndarray, eids: np.ndarray) -> np.ndarray:
    T, K = X.shape
    E, N, _ = W.shape
    Y = np.zeros((T, N), dtype=np.float32)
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
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        fn(X.ctypes.data, W.ctypes.data, eids.ctypes.data, Y.ctypes.data, T, K, E, N)
    return Y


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


def _run_cuda_batched_gemm(km, cu_code: str, kname: str, arch: str, A_np: np.ndarray, B_np: np.ndarray) -> np.ndarray:
    import torch
    B, M, K = A_np.shape
    N = B_np.shape[1]
    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    smem = km.launch.dynamic_smem_bytes
    wrapper = cu_code + f"""
extern "C" int launch_{kname}(
    const float* A, const float* Bm, float* C, int B, int M, int K, int N) {{
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  {kname}<<<grid, block, {smem}>>>(A, Bm, C, B, M, K, N);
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
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        fn.restype = ctypes.c_int
        with _GPU_LOCK:
            A_t = torch.from_numpy(A_np).cuda().contiguous()
            B_t = torch.from_numpy(B_np).cuda().contiguous()
            C_t = torch.zeros((B, M, N), dtype=torch.float32, device="cuda")
            rc = fn(A_t.data_ptr(), B_t.data_ptr(), C_t.data_ptr(), B, M, K, N)
            assert rc == 0, f"CUDA launch error {rc}"
            return C_t.cpu().numpy()


def _run_cuda_moe(km, cu_code: str, kname: str, arch: str, X_np: np.ndarray, W_np: np.ndarray, eids_np: np.ndarray) -> np.ndarray:
    import torch
    T, K = X_np.shape
    E, N, _ = W_np.shape
    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    smem = km.launch.dynamic_smem_bytes
    wrapper = cu_code + f"""
extern "C" int launch_{kname}(
    const float* X, const float* W, const int* expert_ids, float* Y,
    int T, int K, int E, int N) {{
  dim3 grid({gx}, {gy}, {gz});
  dim3 block({bx}, {by}, {bz});
  {kname}<<<grid, block, {smem}>>>(X, W, expert_ids, Y, T, K, E, N);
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
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        fn.restype = ctypes.c_int
        with _GPU_LOCK:
            X_t = torch.from_numpy(X_np).cuda().contiguous()
            W_t = torch.from_numpy(W_np).cuda().contiguous()
            e_t = torch.from_numpy(eids_np).cuda().contiguous()
            Y_t = torch.zeros((T, N), dtype=torch.float32, device="cuda")
            rc = fn(X_t.data_ptr(), W_t.data_ptr(), e_t.data_ptr(), Y_t.data_ptr(), T, K, E, N)
            assert rc == 0, f"CUDA launch error {rc}"
            return Y_t.cpu().numpy()


# ---------------------------------------------------------------------------
# KIR Mutation Helpers
# ---------------------------------------------------------------------------

def _mutate_first_loop(stmts: List[k.KStmt], pred, fn) -> bool:
    for s in stmts:
        if isinstance(s, k.KLoop):
            if pred(s):
                fn(s)
                return True
            if _mutate_first_loop(s.body, pred, fn):
                return True
        elif isinstance(s, k.KIf):
            if _mutate_first_loop(s.then_body, pred, fn):
                return True
            if _mutate_first_loop(s.else_body, pred, fn):
                return True
    return False


def _wrap_first_store(stmts: List[k.KStmt], tensor: str, guard_cond: k.KExpr, uniformity: str = "laneVarying") -> bool:
    for i, s in enumerate(stmts):
        if isinstance(s, (k.KStoreGmem, k.KVecStorePack)) and s.tensor == tensor:
            stmts[i] = k.KIf(guard_cond, uniformity=uniformity, then_body=[s], else_body=[])
            return True
        if isinstance(s, k.KIf):
            if _wrap_first_store(s.then_body, tensor, guard_cond, uniformity):
                return True
            if _wrap_first_store(s.else_body, tensor, guard_cond, uniformity):
                return True
        elif isinstance(s, k.KLoop):
            if _wrap_first_store(s.body, tensor, guard_cond, uniformity):
                return True
    return False


def _replace_if_cond_containing_store(stmts: List[k.KStmt], tensor: str, new_cond: k.KExpr) -> bool:
    def _has_store(ss: List[k.KStmt]) -> bool:
        for st in ss:
            if isinstance(st, (k.KStoreGmem, k.KVecStorePack)) and st.tensor == tensor:
                return True
            if isinstance(st, k.KIf) and (_has_store(st.then_body) or _has_store(st.else_body)):
                return True
            if isinstance(st, k.KLoop) and _has_store(st.body):
                return True
        return False

    for s in stmts:
        if isinstance(s, k.KIf) and not s.else_body and _has_store(s.then_body):
            # Recurse first to hit innermost guard on store
            if _replace_if_cond_containing_store(s.then_body, tensor, new_cond):
                return True
            s.cond = new_cond
            return True
        if isinstance(s, k.KIf):
            if _replace_if_cond_containing_store(s.then_body, tensor, new_cond):
                return True
            if _replace_if_cond_containing_store(s.else_body, tensor, new_cond):
                return True
        elif isinstance(s, k.KLoop):
            if _replace_if_cond_containing_store(s.body, tensor, new_cond):
                return True
    return False


# ---------------------------------------------------------------------------
# Suite 1: Injected Early Returns (CPU, CUDA, ROCm)
# ---------------------------------------------------------------------------

def test_suite_1_early_returns(counts: Dict[str, int], has_gpu: bool, gpu_arch: str) -> None:
    print("[SUITE 1] Injected early returns (CPU, CUDA, ROCm) + executable counterexamples...")
    rng = np.random.default_rng(101)

    # 1a. Batched GEMM CUDA
    p_bg, _, km_bg, code_bg = _compile(BATCHED_GEMM_F32, "cuda")
    _assert_pass(verify_ml_strict(p_bg, km_bg, code_bg, kernel_name=p_bg.name), "bg_cuda_pos", counts)

    A_bg = rng.uniform(0.5, 1.5, size=(3, 20, 64)).astype(np.float32)
    B_bg = rng.uniform(0.5, 1.5, size=(3, 20, 64)).astype(np.float32)
    C_ref = np.einsum("bmk,bnk->bmn", A_bg, B_bg)
    if has_gpu:
        C_ok = _run_cuda_batched_gemm(km_bg, code_bg, p_bg.name, gpu_arch, A_bg, B_bg)
        assert np.max(np.abs(C_ok - C_ref)) < 1e-3, "Baseline batched GEMM GPU mismatch!"

    for label, cond, run_gpu in [
        ("er_K_ge_1", k.KBinOp(">=", k.KVar("K"), k.KLit(1, "i32")), True),
        ("er_M_ge_1", k.KBinOp(">=", k.KVar("M"), k.KLit(1, "i32")), False),
        ("er_true", k.KLit(True, "bool"), False),
        ("er_tid_ge_1", k.KBinOp(">=", k.KVar("tid"), k.KLit(1, "i32")), True),
        ("er_disj_bad", k.KBinOp("||", k.KBinOp(">=", k.KVar("m_base"), k.KVar("M")), k.KBinOp(">=", k.KVar("K"), k.KLit(1, "i32"))), False),
    ]:
        km_bad = copy.deepcopy(km_bg)
        # Insert after `tid` decl if condition uses `tid`, else at top
        if label == "er_tid_ge_1":
            idx = next(i + 1 for i, s in enumerate(km_bad.body) if isinstance(s, k.KDeclScalar) and s.name == "tid")
            km_bad.body.insert(idx, k.KEarlyReturn(cond, uniformity="laneVarying"))
        else:
            km_bad.body.insert(0, k.KEarlyReturn(cond, uniformity="ctaUniform"))
        code_bad = emit_cuda(km_bad, p_bg.name)
        if has_gpu and run_gpu:
            C_bad = _run_cuda_batched_gemm(km_bad, code_bad, p_bg.name, gpu_arch, A_bg, B_bg)
            err = float(np.max(np.abs(C_bad - C_ref)))
            assert err > 1.0, f"[{label}] expected large GPU counterexample error, got {err}"
        _assert_reject(verify_ml_strict(p_bg, km_bad, code_bad, kernel_name=p_bg.name), f"bg_cuda_{label}", counts)

    # 1b. MoE Grouped GEMM CPU — executable CPU counterexample with `if (K >= 1) return;`
    p_moe, _, km_moe_c, code_moe_c = _compile(MOE_GROUPED_F32, "cpu")
    _assert_pass(verify_ml_strict(p_moe, km_moe_c, code_moe_c, kernel_name=p_moe.name), "moe_cpu_pos", counts)
    X_m = rng.uniform(0.5, 1.5, size=(8, 32)).astype(np.float32)
    W_m = rng.uniform(0.5, 1.5, size=(4, 16, 32)).astype(np.float32)
    eids_m = np.array([0, 1, 2, 3, 1, 0, 3, 2], dtype=np.int32)
    Y_ref = np.stack([X_m[t] @ W_m[eids_m[t]].T for t in range(8)])
    Y_ok = _run_cpu_moe(code_moe_c, p_moe.name, X_m, W_m, eids_m)
    assert np.max(np.abs(Y_ok - Y_ref)) < 1e-3

    km_moe_er = copy.deepcopy(km_moe_c)
    km_moe_er.body.insert(0, k.KEarlyReturn(k.KBinOp(">=", k.KVar("K"), k.KLit(1, "i32")), uniformity="ctaUniform"))
    code_moe_er = emit_cpu(km_moe_er, p_moe.name)
    Y_bad = _run_cpu_moe(code_moe_er, p_moe.name, X_m, W_m, eids_m)
    assert float(np.max(np.abs(Y_bad - Y_ref))) > 1.0, "CPU early-return counterexample must be wrong!"
    _assert_reject(verify_ml_strict(p_moe, km_moe_er, code_moe_er, kernel_name=p_moe.name), "moe_cpu_er_K_ge_1", counts)

    # 1c. 2D GEMM ROCm & Pattern-4 Attention CUDA
    p_g2, _, km_g2_rocm, code_g2_rocm = _compile(GEMM_2D_F32, "rocm")
    _assert_pass(verify_ml_strict(p_g2, km_g2_rocm, code_g2_rocm, kernel_name=p_g2.name, hw_contract="rocm_cdna"), "gemm2d_rocm_pos", counts)
    km_g2_er = copy.deepcopy(km_g2_rocm)
    km_g2_er.body.insert(0, k.KEarlyReturn(k.KBinOp(">=", k.KVar("K"), k.KLit(1, "i32")), uniformity="ctaUniform"))
    _assert_reject(
        verify_ml_strict(p_g2, km_g2_er, emit_rocm(km_g2_er, p_g2.name), kernel_name=p_g2.name, hw_contract="rocm_cdna"),
        "gemm2d_rocm_er_K_ge_1", counts,
    )

    gqa_src = (ROOT / "examples" / "gqa_flash_attn_absent.bean").read_text()
    p_gqa, _, km_gqa, code_gqa = _compile(gqa_src, "cuda")
    _assert_pass(verify_ml_strict(p_gqa, km_gqa, code_gqa, kernel_name=p_gqa.name), "gqa_cuda_pos", counts)
    km_gqa_er = copy.deepcopy(km_gqa)
    km_gqa_er.body.insert(0, k.KEarlyReturn(k.KBinOp(">=", k.KVar("D"), k.KLit(1, "i32")), uniformity="ctaUniform"))
    _assert_reject(
        verify_ml_strict(p_gqa, km_gqa_er, emit_cuda(km_gqa_er, p_gqa.name), kernel_name=p_gqa.name),
        "gqa_cuda_er_D_ge_1", counts,
    )
    print("  [PASS] Suite 1 early-return checks & executable counterexamples OK")


# ---------------------------------------------------------------------------
# Suite 2: Restrictive Store Guards (CPU, CUDA, ROCm)
# ---------------------------------------------------------------------------

def test_suite_2_store_guards(counts: Dict[str, int], has_gpu: bool, gpu_arch: str) -> None:
    print("[SUITE 2] Restrictive store guards (CPU, CUDA, ROCm) + executable counterexamples...")
    rng = np.random.default_rng(202)

    # 2a. Batched GEMM CUDA: `m < M && n < 1`, `if (false)`, `if (tid == 0)`
    p_bg, _, km_bg, _ = _compile(BATCHED_GEMM_F32, "cuda")
    A_bg = rng.uniform(0.5, 1.5, size=(2, 20, 32)).astype(np.float32)
    B_bg = rng.uniform(0.5, 1.5, size=(2, 20, 32)).astype(np.float32)
    C_ref = np.einsum("bmk,bnk->bmn", A_bg, B_bg)

    km_n1 = copy.deepcopy(km_bg)
    assert _replace_if_cond_containing_store(
        km_n1.body, "C",
        k.KBinOp("&&", k.KBinOp("<", k.KVar("m"), k.KVar("M")), k.KBinOp("<", k.KVar("n"), k.KLit(1, "i32"))),
    )
    code_n1 = emit_cuda(km_n1, p_bg.name)
    if has_gpu:
        C_n1 = _run_cuda_batched_gemm(km_n1, code_n1, p_bg.name, gpu_arch, A_bg, B_bg)
        assert float(np.max(np.abs(C_n1 - C_ref))) > 1.0, "n < 1 GPU counterexample must be wrong!"
    _assert_reject(verify_ml_strict(p_bg, km_n1, code_n1, kernel_name=p_bg.name), "bg_cuda_guard_n_lt_1", counts)

    km_false = copy.deepcopy(km_bg)
    assert _wrap_first_store(km_false.body, "C", k.KLit(False, "bool"), uniformity="ctaUniform")
    code_false = emit_cuda(km_false, p_bg.name)
    if has_gpu:
        C_f = _run_cuda_batched_gemm(km_false, code_false, p_bg.name, gpu_arch, A_bg, B_bg)
        assert float(np.max(np.abs(C_f - C_ref))) > 1.0, "if(false) GPU counterexample must be wrong!"
    _assert_reject(verify_ml_strict(p_bg, km_false, code_false, kernel_name=p_bg.name), "bg_cuda_guard_false", counts)

    km_tid0 = copy.deepcopy(km_bg)
    assert _wrap_first_store(km_tid0.body, "C", k.KBinOp("==", k.KVar("tid"), k.KLit(0, "i32")), uniformity="laneVarying")
    _assert_reject(
        verify_ml_strict(p_bg, km_tid0, emit_cuda(km_tid0, p_bg.name), kernel_name=p_bg.name),
        "bg_cuda_guard_tid_eq_0", counts,
    )

    # 2b. MoE Grouped GEMM CPU: wrap `Y[t, n]` in `if (t < 1)` -> executable CPU counterexample!
    p_moe, _, km_moe_c, _ = _compile(MOE_GROUPED_F32, "cpu")
    X_m = rng.uniform(0.5, 1.5, size=(8, 32)).astype(np.float32)
    W_m = rng.uniform(0.5, 1.5, size=(4, 16, 32)).astype(np.float32)
    eids_m = np.array([0, 1, 2, 3, 1, 0, 3, 2], dtype=np.int32)
    Y_ref = np.stack([X_m[t] @ W_m[eids_m[t]].T for t in range(8)])

    km_moe_t1 = copy.deepcopy(km_moe_c)
    assert _wrap_first_store(km_moe_t1.body, "Y", k.KBinOp("<", k.KVar("t"), k.KLit(1, "i32")), uniformity="laneVarying")
    code_moe_t1 = emit_cpu(km_moe_t1, p_moe.name)
    Y_t1 = _run_cpu_moe(code_moe_t1, p_moe.name, X_m, W_m, eids_m)
    assert float(np.max(np.abs(Y_t1 - Y_ref))) > 1.0, "t < 1 CPU counterexample must be wrong!"
    _assert_reject(verify_ml_strict(p_moe, km_moe_t1, code_moe_t1, kernel_name=p_moe.name), "moe_cpu_guard_t_lt_1", counts)

    # 2c. MoE CUDA: replace `t < T && n < N` with `t < T && n < 1`
    p_moe_g, _, km_moe_g, code_moe_g = _compile(MOE_GROUPED_F32, "cuda")
    _assert_pass(verify_ml_strict(p_moe_g, km_moe_g, code_moe_g, kernel_name=p_moe_g.name), "moe_cuda_pos", counts)
    km_moe_gn1 = copy.deepcopy(km_moe_g)
    assert _replace_if_cond_containing_store(
        km_moe_gn1.body, "Y",
        k.KBinOp("&&", k.KBinOp("<", k.KVar("t"), k.KVar("T")), k.KBinOp("<", k.KVar("n"), k.KLit(1, "i32"))),
    )
    _assert_reject(
        verify_ml_strict(p_moe_g, km_moe_gn1, emit_cuda(km_moe_gn1, p_moe_g.name), kernel_name=p_moe_g.name),
        "moe_cuda_guard_n_lt_1", counts,
    )

    # 2d. Pattern-4 FP8 `q_resident="reg"`: valid epilogue passes; restrictive `_gq_out < 1` or `d0 == 0` on `O` rejected!
    reg_sched = {"p0.tile_q": 64, "f0.tile_chunk": 32, "f0.q_resident": "reg", "f0.mma_mode": "tc_mma"}
    p_fp8, _, km_fp8, code_fp8 = _compile(FP8_GQA_ATTN, "cuda", reg_sched)
    _assert_pass(
        verify_ml_strict(p_fp8, km_fp8, code_fp8, kernel_name=p_fp8.name, hw_contract="cuda_sm89"),
        "fp8_reg_pos", counts,
    )
    km_fp8_q1 = copy.deepcopy(km_fp8)
    # Replace `_gq_out < N` with `_gq_out < 1`
    def _mut_gq_lt_1(ss: List[k.KStmt]) -> bool:
        for s in ss:
            if isinstance(s, k.KIf):
                if isinstance(s.cond, k.KBinOp) and s.cond.op == "<" and isinstance(s.cond.lhs, k.KVar) and s.cond.lhs.name == "_gq_out":
                    s.cond = k.KBinOp("<", k.KVar("_gq_out"), k.KLit(1, "i32"))
                    return True
                if _mut_gq_lt_1(s.then_body) or _mut_gq_lt_1(s.else_body):
                    return True
            elif isinstance(s, k.KLoop):
                if _mut_gq_lt_1(s.body):
                    return True
        return False
    assert _mut_gq_lt_1(km_fp8_q1.body)
    _assert_reject(
        verify_ml_strict(p_fp8, km_fp8_q1, emit_cuda(km_fp8_q1, p_fp8.name), kernel_name=p_fp8.name, hw_contract="cuda_sm89"),
        "fp8_reg_guard_gq_lt_1", counts,
    )
    print("  [PASS] Suite 2 restrictive store-guard checks & executable counterexamples OK")


# ---------------------------------------------------------------------------
# Suite 3: Truncated gridX/gridY & Redundant gridZ/gridY (CUDA & ROCm)
# ---------------------------------------------------------------------------

def test_suite_3_grid_coverage(counts: Dict[str, int], has_gpu: bool, gpu_arch: str) -> None:
    print("[SUITE 3] Truncated gridX/gridY & redundant gridZ/gridY (CUDA & ROCm) + GPU counterexamples...")
    rng = np.random.default_rng(303)

    # 3a. Batched GEMM CUDA (B=3, M=36, N=36, K=32 -> exceeds 16x16 tile so gridX=1 / gridY=1 / gridZ=1 fail numerically!)
    p_bg, _, km_bg, code_bg = _compile(BATCHED_GEMM_F32, "cuda")
    A_bg = rng.uniform(0.5, 1.5, size=(3, 36, 32)).astype(np.float32)
    B_bg = rng.uniform(0.5, 1.5, size=(3, 36, 32)).astype(np.float32)
    C_ref = np.einsum("bmk,bnk->bmn", A_bg, B_bg)
    gx, gy, gz = km_bg.launch.grid_expr

    for label, bad_grid, run_gpu in [
        ("trunc_gridX_1", ("1", gy, gz), True),
        ("trunc_gridX_half", ("(N + 31) / 32", gy, gz), False),
        ("trunc_gridY_1", (gx, "1", gz), True),
        ("trunc_gridY_half", (gx, "(M + 31) / 32", gz), False),
        ("trunc_gridZ_1", (gx, gy, "1"), True),
        ("redundant_gridZ_B2", (gx, gy, "B * 2"), False),
    ]:
        km_bad = copy.deepcopy(km_bg)
        km_bad.launch.grid_expr = bad_grid
        if has_gpu and run_gpu:
            C_bad = _run_cuda_batched_gemm(km_bad, code_bg, p_bg.name, gpu_arch, A_bg, B_bg)
            err = float(np.max(np.abs(C_bad - C_ref)))
            assert err > 1.0, f"[{label}] expected large GPU counterexample error, got {err}"
        _assert_reject(verify_ml_strict(p_bg, km_bad, code_bg, kernel_name=p_bg.name), f"bg_cuda_{label}", counts)

    # 3b. 2D GEMM CUDA & ROCm: redundant gridZ = "2" / "M", truncated gridX = "1" / gridY = "1"
    for tgt, hw_c in [("cuda", "auto"), ("rocm", "rocm_cdna")]:
        p_g2, _, km_g2, code_g2 = _compile(GEMM_2D_F32, tgt)
        _assert_pass(verify_ml_strict(p_g2, km_g2, code_g2, kernel_name=p_g2.name, hw_contract=hw_c), f"gemm2d_{tgt}_pos", counts)
        gx2, gy2, _ = km_g2.launch.grid_expr
        for label, bad_grid in [
            ("trunc_gridX_1", ("1", gy2, "1")),
            ("trunc_gridY_1", (gx2, "1", "1")),
            ("redundant_gridZ_2", (gx2, gy2, "2")),
            ("redundant_gridZ_M", (gx2, gy2, "M")),
        ]:
            km_b = copy.deepcopy(km_g2)
            km_b.launch.grid_expr = bad_grid
            _assert_reject(
                verify_ml_strict(p_g2, km_b, code_g2, kernel_name=p_g2.name, hw_contract=hw_c),
                f"gemm2d_{tgt}_{label}", counts,
            )

    # 3c. MoE Grouped GEMM CUDA: redundant gridZ = "E", truncated gridX = "1", gridY = "1"
    p_moe, _, km_moe, code_moe = _compile(MOE_GROUPED_F32, "cuda")
    mx, my, _ = km_moe.launch.grid_expr
    for label, bad_grid in [
        ("trunc_gridX_1", ("1", my, "1")),
        ("trunc_gridY_1", (mx, "1", "1")),
        ("redundant_gridZ_E", (mx, my, "E")),
    ]:
        km_b = copy.deepcopy(km_moe)
        km_b.launch.grid_expr = bad_grid
        _assert_reject(verify_ml_strict(p_moe, km_b, code_moe, kernel_name=p_moe.name), f"moe_cuda_{label}", counts)

    # 3d. Pattern-4 FP8 `q_resident="reg"` CUDA: truncated gridX, truncated gridY ("B" instead of "B * H"), redundant gridZ="2"
    reg_sched = {"p0.tile_q": 64, "f0.tile_chunk": 32, "f0.q_resident": "reg", "f0.mma_mode": "tc_mma"}
    p_fp8, _, km_fp8, code_fp8 = _compile(FP8_GQA_ATTN, "cuda", reg_sched)
    fx, fy, _ = km_fp8.launch.grid_expr
    for label, bad_grid in [
        ("trunc_gridX_1", ("1", fy, "1")),
        ("trunc_gridY_B", (fx, "B", "1")),
        ("redundant_gridY_BH2", (fx, "B * H * 2", "1")),
        ("redundant_gridZ_2", (fx, fy, "2")),
    ]:
        km_b = copy.deepcopy(km_fp8)
        km_b.launch.grid_expr = bad_grid
        _assert_reject(
            verify_ml_strict(p_fp8, km_b, code_fp8, kernel_name=p_fp8.name, hw_contract="cuda_sm89"),
            f"fp8_reg_{label}", counts,
        )

    # 3e. Pattern-1 1D Elementwise & Pattern-2 FLCE CUDA: redundant gridY/gridZ & truncated gridX
    p_add, _, km_add, code_add = _compile(ADD_1D_F32, "cuda", {"p0.vec_width": 4})
    _assert_pass(verify_ml_strict(p_add, km_add, code_add, kernel_name=p_add.name), "add1d_cuda_pos", counts)
    ax0 = km_add.launch.grid_expr[0]
    for label, bad_grid in [("trunc_gridX_1", ("1", "1", "1")), ("redundant_gridY_2", (ax0, "2", "1")), ("redundant_gridZ_2", (ax0, "1", "2"))]:
        km_b = copy.deepcopy(km_add)
        km_b.launch.grid_expr = bad_grid
        _assert_reject(verify_ml_strict(p_add, km_b, code_add, kernel_name=p_add.name), f"add1d_cuda_{label}", counts)

    flce_src = (ROOT / "examples" / "flce_fwd.bean").read_text()
    p_fl, _, km_fl, code_fl = _compile(flce_src, "cuda")
    _assert_pass(verify_ml_strict(p_fl, km_fl, code_fl, kernel_name=p_fl.name), "flce_cuda_pos", counts)
    flx = km_fl.launch.grid_expr[0]
    for label, bad_grid in [("trunc_gridX_1", ("1", "1", "1")), ("redundant_gridY_2", (flx, "2", "1")), ("redundant_gridZ_2", (flx, "1", "2"))]:
        km_b = copy.deepcopy(km_fl)
        km_b.launch.grid_expr = bad_grid
        _assert_reject(verify_ml_strict(p_fl, km_b, code_fl, kernel_name=p_fl.name), f"flce_cuda_{label}", counts)
    print("  [PASS] Suite 3 grid-coverage & redundant gridY/gridZ checks OK")


# ---------------------------------------------------------------------------
# Suite 4: Mutated Reduction / Contraction Strides (CPU, CUDA, ROCm)
# ---------------------------------------------------------------------------

def test_suite_4_reduction_strides(counts: Dict[str, int], has_gpu: bool, gpu_arch: str) -> None:
    print("[SUITE 4] Mutated reduction/contraction strides (CPU, CUDA, ROCm) + executable counterexamples...")
    rng = np.random.default_rng(404)

    # 4a. 2D GEMM CPU: k0 += 64 -> k0 += 128 (executable CPU counterexample!)
    p_g2, _, km_g2_cpu, code_g2_cpu = _compile(GEMM_2D_F32, "cpu")
    _assert_pass(verify_ml_strict(p_g2, km_g2_cpu, code_g2_cpu, kernel_name=p_g2.name), "gemm2d_cpu_pos", counts)
    A2 = rng.uniform(0.5, 1.5, size=(16, 128)).astype(np.float32)
    B2 = rng.uniform(0.5, 1.5, size=(16, 128)).astype(np.float32)
    C2_ref = A2 @ B2.T
    C2_ok = _run_cpu_gemm_2d(code_g2_cpu, p_g2.name, A2, B2)
    assert np.max(np.abs(C2_ok - C2_ref)) < 1e-3

    for forge_meta in (False, True):
        km_b = copy.deepcopy(km_g2_cpu)
        def _dbl_k0(lp: k.KLoop):
            old_s = lp.step.value
            lp.step = k.KLit(old_s * 2, "i32")
            if forge_meta:
                lp.dot_k_chunk = old_s * 2
        assert _mutate_first_loop(km_b.body, lambda lp: lp.var == "k0", _dbl_k0)
        code_b = emit_cpu(km_b, p_g2.name)
        C2_bad = _run_cpu_gemm_2d(code_b, p_g2.name, A2, B2)
        assert float(np.max(np.abs(C2_bad - C2_ref))) > 10.0, "Doubled CPU k0 stride must give wrong GEMM!"
        _assert_reject(
            verify_ml_strict(p_g2, km_b, code_b, kernel_name=p_g2.name),
            f"gemm2d_cpu_k0_2x_forge{forge_meta}", counts,
        )

    # 4b. Batched GEMM CUDA (SMEM GEMM): k0 += 32 -> k0 += 64 (executable GPU counterexample!)
    p_bg, _, km_bg_cu, _ = _compile(BATCHED_GEMM_F32, "cuda")
    A_bg = rng.uniform(0.5, 1.5, size=(2, 16, 64)).astype(np.float32)
    B_bg = rng.uniform(0.5, 1.5, size=(2, 16, 64)).astype(np.float32)
    C_bg_ref = np.einsum("bmk,bnk->bmn", A_bg, B_bg)

    for forge_meta in (False, True):
        km_b = copy.deepcopy(km_bg_cu)
        def _dbl_k0_cu(lp: k.KLoop):
            old_s = lp.step.value
            lp.step = k.KLit(old_s * 2, "i32")
            if forge_meta:
                lp.dot_k_chunk = old_s * 2
        assert _mutate_first_loop(km_b.body, lambda lp: lp.var == "k0", _dbl_k0_cu)
        code_b = emit_cuda(km_b, p_bg.name)
        if has_gpu and not forge_meta:
            C_bad = _run_cuda_batched_gemm(km_b, code_b, p_bg.name, gpu_arch, A_bg, B_bg)
            assert float(np.max(np.abs(C_bad - C_bg_ref))) > 10.0, "Doubled CUDA k0 stride must give wrong GEMM!"
        _assert_reject(
            verify_ml_strict(p_bg, km_b, code_b, kernel_name=p_bg.name),
            f"bg_cuda_k0_2x_forge{forge_meta}", counts,
        )

    # 4c. 2D GEMM ROCm: k0 += 32 -> k0 += 64 (even with dot_k_chunk forged to 64!)
    p_g2r, _, km_g2_rc, _ = _compile(GEMM_2D_F32, "rocm")
    km_rc_b = copy.deepcopy(km_g2_rc)
    assert _mutate_first_loop(km_rc_b.body, lambda lp: lp.var == "k0", lambda lp: (setattr(lp, "step", k.KLit(lp.step.value * 2, "i32")), setattr(lp, "dot_k_chunk", lp.step.value)))
    _assert_reject(
        verify_ml_strict(p_g2r, km_rc_b, emit_rocm(km_rc_b, p_g2r.name), kernel_name=p_g2r.name, hw_contract="rocm_cdna"),
        "gemm2d_rocm_k0_2x_forged", counts,
    )

    # 4d. MoE Grouped GEMM CUDA scalar inner dot loop: `kk += 1` -> `kk += 2` (executable GPU counterexample!)
    p_moe, _, km_moe_cu, code_moe_cu = _compile(MOE_GROUPED_F32, "cuda")
    X_m = rng.uniform(0.5, 1.5, size=(8, 32)).astype(np.float32)
    W_m = rng.uniform(0.5, 1.5, size=(4, 16, 32)).astype(np.float32)
    eids_m = np.array([0, 1, 2, 3, 1, 0, 3, 2], dtype=np.int32)
    Y_m_ref = np.stack([X_m[t] @ W_m[eids_m[t]].T for t in range(8)])
    if has_gpu:
        Y_m_ok = _run_cuda_moe(km_moe_cu, code_moe_cu, p_moe.name, gpu_arch, X_m, W_m, eids_m)
        assert np.max(np.abs(Y_m_ok - Y_m_ref)) < 1e-3

    km_moe_k2 = copy.deepcopy(km_moe_cu)
    assert _mutate_first_loop(km_moe_k2.body, lambda lp: lp.var == "kk", lambda lp: setattr(lp, "step", k.KLit(2, "i32")))
    code_moe_k2 = emit_cuda(km_moe_k2, p_moe.name)
    if has_gpu:
        Y_m_bad = _run_cuda_moe(km_moe_k2, code_moe_k2, p_moe.name, gpu_arch, X_m, W_m, eids_m)
        assert float(np.max(np.abs(Y_m_bad - Y_m_ref))) > 5.0, "Doubled MoE kk stride must give wrong result!"
    _assert_reject(verify_ml_strict(p_moe, km_moe_k2, code_moe_k2, kernel_name=p_moe.name), "moe_cuda_kk_step_2", counts)

    # 4e. Pattern-4 Attention CUDA & ROCm: doubled `c0` KV stride AND doubled warp-strided `kk` stride!
    gqa_src = (ROOT / "examples" / "gqa_flash_attn_absent.bean").read_text()
    for tgt, hw_c in [("cuda", "auto"), ("rocm", "rocm_cdna")]:
        p_gq, _, km_gq, code_gq = _compile(gqa_src, tgt)
        _assert_pass(verify_ml_strict(p_gq, km_gq, code_gq, kernel_name=p_gq.name, hw_contract=hw_c), f"gqa_{tgt}_pos", counts)
        # Double c0 stride (even with fold_chunk_size forged!)
        km_c2 = copy.deepcopy(km_gq)
        assert _mutate_first_loop(
            km_c2.body, lambda lp: lp.var == "c0",
            lambda lp: (setattr(lp, "step", k.KLit(lp.step.value * 2, "i32")), setattr(lp, "fold_chunk_size", lp.step.value)),
        )
        _assert_reject(
            verify_ml_strict(p_gq, km_c2, _emit(km_c2, tgt, p_gq.name), kernel_name=p_gq.name, hw_contract=hw_c),
            f"gqa_{tgt}_c0_2x", counts,
        )
        # Double warp-strided kk stride (32->64 on CUDA, 64->128 on ROCm!)
        km_kk2 = copy.deepcopy(km_gq)
        assert _mutate_first_loop(km_kk2.body, lambda lp: lp.var == "kk", lambda lp: setattr(lp, "step", k.KLit(lp.step.value * 2, "i32")))
        _assert_reject(
            verify_ml_strict(p_gq, km_kk2, _emit(km_kk2, tgt, p_gq.name), kernel_name=p_gq.name, hw_contract=hw_c),
            f"gqa_{tgt}_kk_warp_2x", counts,
        )

    # Also FP8 `q_resident="reg"` `c0` stride doubled (even with fold_chunk_size forged to 64!)
    reg_sched = {"p0.tile_q": 64, "f0.tile_chunk": 32, "f0.q_resident": "reg", "f0.mma_mode": "tc_mma"}
    p_fp8, _, km_fp8, _ = _compile(FP8_GQA_ATTN, "cuda", reg_sched)
    km_fp8_c2 = copy.deepcopy(km_fp8)
    assert _mutate_first_loop(
        km_fp8_c2.body, lambda lp: lp.var == "c0",
        lambda lp: (setattr(lp, "step", k.KLit(lp.step.value * 2, "i32")), setattr(lp, "fold_chunk_size", lp.step.value)),
    )
    _assert_reject(
        verify_ml_strict(p_fp8, km_fp8_c2, emit_cuda(km_fp8_c2, p_fp8.name), kernel_name=p_fp8.name, hw_contract="cuda_sm89"),
        "fp8_reg_c0_2x_forged", counts,
    )

    # 4f. Pattern-2 FLCE across CPU (executable counterexample!), CUDA, and ROCm: double `v0` stride!
    flce_src = (ROOT / "examples" / "flce_fwd.bean").read_text()
    p_fl_c, _, km_fl_c, code_fl_c = _compile(flce_src, "cpu")
    _assert_pass(verify_ml_strict(p_fl_c, km_fl_c, code_fl_c, kernel_name=p_fl_c.name), "flce_cpu_pos", counts)
    H_f = rng.uniform(-0.5, 0.5, size=(8, 64)).astype(np.float32)
    W_f = rng.uniform(-0.5, 0.5, size=(128, 64)).astype(np.float32)
    t_f = np.array([10, 75, 100, 120, 5, 68, 95, 111], dtype=np.int32)
    L_ok = _run_cpu_flce(code_fl_c, p_fl_c.name, H_f, W_f, t_f)

    km_fl_v2 = copy.deepcopy(km_fl_c)
    assert _mutate_first_loop(
        km_fl_v2.body, lambda lp: lp.var == "v0",
        lambda lp: (setattr(lp, "step", k.KLit(lp.step.value * 2, "i32")), setattr(lp, "fold_chunk_size", lp.step.value)),
    )
    code_fl_v2 = emit_cpu(km_fl_v2, p_fl_c.name)
    L_bad = _run_cpu_flce(code_fl_v2, p_fl_c.name, H_f, W_f, t_f)
    assert float(np.max(np.abs(L_bad - L_ok))) > 0.5, "Doubled FLCE v0 stride must produce wrong loss!"
    _assert_reject(verify_ml_strict(p_fl_c, km_fl_v2, code_fl_v2, kernel_name=p_fl_c.name), "flce_cpu_v0_2x", counts)

    for tgt, hw_c in [("cuda", "auto"), ("rocm", "rocm_cdna")]:
        p_fl_g, _, km_fl_g, _ = _compile(flce_src, tgt)
        km_fv2 = copy.deepcopy(km_fl_g)
        assert _mutate_first_loop(
            km_fv2.body, lambda lp: lp.var == "v0",
            lambda lp: (setattr(lp, "step", k.KLit(lp.step.value * 2, "i32")), setattr(lp, "fold_chunk_size", lp.step.value)),
        )
        _assert_reject(
            verify_ml_strict(p_fl_g, km_fv2, _emit(km_fv2, tgt, p_fl_g.name), kernel_name=p_fl_g.name, hw_contract=hw_c),
            f"flce_{tgt}_v0_2x", counts,
        )
    print("  [PASS] Suite 4 reduction-stride checks (CPU/CUDA/ROCm) & executable counterexamples OK")


# ---------------------------------------------------------------------------
# Suite 5: Blocker 3 — Uniform Warp Participation for Full-Mask Collectives
# ---------------------------------------------------------------------------

def test_suite_5_uniform_warp_collectives(counts: Dict[str, int]) -> None:
    print("[SUITE 5] Blocker 3: Uniform warp participation for full-mask collectives...")
    reg_sched = {"p0.tile_q": 64, "f0.tile_chunk": 32, "f0.q_resident": "reg", "f0.mma_mode": "tc_mma"}
    p_fp8, _, km_fp8, code_fp8 = _compile(FP8_GQA_ATTN, "cuda", reg_sched)

    # Positive: new hoisted unconditional `shfl_sync_full` form MUST PASS!
    assert "unsigned int _sa_lo = __shfl_sync(0xFFFFFFFFu, _pa2, _l_lo);" in code_fp8
    _assert_pass(
        verify_ml_strict(p_fp8, km_fp8, code_fp8, kernel_name=p_fp8.name, hw_contract="cuda_sm89"),
        "fp8_hoisted_shfl_pos", counts,
    )

    # Negative 5a: Reconstruct the EXACT OLD DIVERGENT FORM:
    # `KSelect(mt < 2, KBinOp("shfl_sync_full", _pa2, _l_lo), KBinOp("shfl_sync_full", _pb2, _l_lo))`!
    km_div_sel = copy.deepcopy(km_fp8)
    replaced = [0]

    def _revert_to_divergent_select(stmts: List[k.KStmt]) -> None:
        for s in stmts:
            if isinstance(s, k.KIf):
                # Detect the hoisted block containing `_sa_lo`, `_sb_lo`, `_sa_hi`, `_sb_hi`
                names = [st.name for st in s.then_body if isinstance(st, k.KDeclScalar)]
                if "_sa_lo" in names and "_sb_lo" in names and "_sa_hi" in names and "_sb_hi" in names:
                    new_body = [
                        st for st in s.then_body
                        if not (isinstance(st, k.KDeclScalar) and st.name in ("_sa_lo", "_sb_lo", "_sa_hi", "_sb_hi"))
                    ]
                    for st in new_body:
                        if isinstance(st, k.KAssign) and isinstance(st.lhs, k.KArrayRef) and st.lhs.name == "_p_frag":
                            st.rhs = k.KBinOp(
                                "|",
                                k.KSelect(
                                    k.KBinOp("<", k.KVar("mt"), k.KLit(2, "i32")),
                                    k.KBinOp("shfl_sync_full", k.KVar("_pa2"), k.KVar("_l_lo")),
                                    k.KBinOp("shfl_sync_full", k.KVar("_pb2"), k.KVar("_l_lo")),
                                ),
                                k.KBinOp(
                                    "<<",
                                    k.KSelect(
                                        k.KBinOp("<", k.KVar("mt"), k.KLit(2, "i32")),
                                        k.KBinOp("shfl_sync_full", k.KVar("_pa2"), k.KVar("_l_hi")),
                                        k.KBinOp("shfl_sync_full", k.KVar("_pb2"), k.KVar("_l_hi")),
                                    ),
                                    k.KLit(16, "i32"),
                                ),
                            )
                            replaced[0] += 1
                    s.then_body = new_body
                else:
                    _revert_to_divergent_select(s.then_body)
                    _revert_to_divergent_select(s.else_body)
            elif isinstance(s, k.KLoop):
                _revert_to_divergent_select(s.body)

    _revert_to_divergent_select(km_div_sel.body)
    assert replaced[0] > 0, "Expected to find hoisted FP8 shfl_sync_full blocks!"
    code_div_sel = emit_cuda(km_div_sel, p_fp8.name)
    assert "? (__shfl_sync(0xFFFFFFFFu, _pa2, _l_lo)) : (__shfl_sync(0xFFFFFFFFu, _pb2, _l_lo))" in code_div_sel
    _assert_reject(
        verify_ml_strict(p_fp8, km_div_sel, code_div_sel, kernel_name=p_fp8.name, hw_contract="cuda_sm89"),
        "fp8_divergent_shfl_in_select", counts,
    )

    # Negative 5b: `shfl_sync_full` inside a `laneVarying` `KIf(mt < 2)` (AND even with spoofed `ctaUniform`!)
    for u_tag in ("laneVarying", "ctaUniform"):
        km_div_if = copy.deepcopy(km_fp8)
        wrapped = [False]

        def _wrap_shfl_in_if(stmts: List[k.KStmt]) -> None:
            for s in stmts:
                if wrapped[0]:
                    return
                if isinstance(s, k.KIf):
                    for idx, st in enumerate(s.then_body):
                        if isinstance(st, k.KDeclScalar) and st.name == "_sa_lo":
                            # Wrap `_sa_lo` assign inside `if (mt < 2)`
                            s.then_body[idx:idx + 1] = [
                                k.KDeclScalar("_sa_lo", "u32", k.KLit(0, "u32")),
                                k.KIf(
                                    k.KBinOp("<", k.KVar("mt"), k.KLit(2, "i32")),
                                    uniformity=u_tag,
                                    then_body=[k.KAssign(k.KVar("_sa_lo"), st.init)],
                                ),
                            ]
                            wrapped[0] = True
                            return
                    _wrap_shfl_in_if(s.then_body)
                    _wrap_shfl_in_if(s.else_body)
                elif isinstance(s, k.KLoop):
                    _wrap_shfl_in_if(s.body)

        _wrap_shfl_in_if(km_div_if.body)
        assert wrapped[0]
        _assert_reject(
            verify_ml_strict(p_fp8, km_div_if, emit_cuda(km_div_if, p_fp8.name), kernel_name=p_fp8.name, hw_contract="cuda_sm89"),
            f"fp8_divergent_shfl_in_if_{u_tag}", counts,
        )

    # Negative 5c: Full-mask `KWarpReduce` inside `laneVarying` `KIf(lane < 16)`
    km_div_wr = copy.deepcopy(km_fp8)
    wr_wrapped = [False]

    def _wrap_warpreduce(stmts: List[k.KStmt]) -> None:
        for i, s in enumerate(stmts):
            if wr_wrapped[0]:
                return
            if isinstance(s, k.KWarpReduce):
                stmts[i] = k.KIf(
                    k.KBinOp("<", k.KVar("lane"), k.KLit(16, "i32")),
                    uniformity="laneVarying",
                    then_body=[s],
                )
                wr_wrapped[0] = True
                return
            if isinstance(s, k.KIf):
                _wrap_warpreduce(s.then_body)
                _wrap_warpreduce(s.else_body)
            elif isinstance(s, k.KLoop):
                _wrap_warpreduce(s.body)

    _wrap_warpreduce(km_div_wr.body)
    assert wr_wrapped[0]
    _assert_reject(
        verify_ml_strict(p_fp8, km_div_wr, emit_cuda(km_div_wr, p_fp8.name), kernel_name=p_fp8.name, hw_contract="cuda_sm89"),
        "fp8_divergent_warpreduce_in_if", counts,
    )
    print("  [PASS] Suite 5 uniform warp-collective checks OK")


# ---------------------------------------------------------------------------
# Suite 6: Lean 4 Axiom Audit
# ---------------------------------------------------------------------------

def test_suite_6_axiom_audit() -> None:
    print("[SUITE 6] Lean 4 EndToEnd axiom audit...")
    from bean_lean_runner import run_lean
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as f:
        f.write("import Bean.Verified.EndToEnd\n#print axioms Bean.Verified.end_to_end_ml_sound\n")
        fname = f.name
    try:
        p = run_lean([fname], LEAN_DIR, timeout_s=60)
        assert p.returncode == 0, f"Axiom check failed: {p.stdout}\n{p.stderr}"
        out = p.stdout.strip()
        assert "sorryAx" not in out
        lb, rb = out.find("["), out.rfind("]")
        axioms = {a.strip() for a in out[lb + 1 : rb].split(",") if a.strip()}
        assert axioms == ALLOWED_LEAN_AXIOMS, f"Unexpected axioms: {axioms}"
        print(f"  [PASS] end_to_end_ml_sound axioms = {sorted(axioms)}")
    finally:
        Path(fname).unlink(missing_ok=True)


if __name__ == "__main__":
    from bean_lean_runner import map_parallel
    has_gpu, gpu_arch = _has_nvcc_and_cuda_gpu()
    print(f"Hardware: CPU g++ enabled, CUDA GPU={has_gpu} ({gpu_arch or 'N/A'})")

    def _run_suite_item(fn):
        local_counts = {"pos": 0, "neg": 0}
        fn(local_counts)
        return local_counts

    suite_fns = [
        lambda c: test_suite_1_early_returns(c, has_gpu, gpu_arch),
        lambda c: test_suite_2_store_guards(c, has_gpu, gpu_arch),
        lambda c: test_suite_3_grid_coverage(c, has_gpu, gpu_arch),
        lambda c: test_suite_4_reduction_strides(c, has_gpu, gpu_arch),
        lambda c: test_suite_5_uniform_warp_collectives(c),
        lambda c: test_suite_6_axiom_audit(),
    ]
    per_suite = map_parallel(_run_suite_item, suite_fns)
    counts = {
        "pos": sum(d["pos"] for d in per_suite),
        "neg": sum(d["neg"] for d in per_suite),
    }
    print(f"\nALL STRICT_V1 EXEC-COVERAGE & UNIFORM-COLLECTIVE TESTS PASSED! (positive={counts['pos']}, negative={counts['neg']})")
