#!/usr/bin/env python3
"""Bean v0.6 Part 0 — Regression Hardening for Split-K Skinny GEMV, TC GEMM, and Packed FP4.

Explicitly distinguishes:
  - Physical CUDA execution (on local RTX 3050 `sm_86` when available)
  - Compilation / NVRTC / nvcc / ROCm source emission validation
  - Structural & mathematical contract validation
"""

from __future__ import annotations

import ctypes
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_nvrtc
from bean_analyze import analyze_kernel_ir
from bean_emit import emit_cuda, emit_cuda_device_tile, emit_rocm
from bean_fp4 import (
    E2M1_LUT,
    decode_e2m1,
    encode_e2m1_rne,
    pack_e2m1_stream,
    pack_fp4x2,
    unpack_e2m1_stream,
    unpack_fp4x2,
)
from bean_interp import interpret_bean
from bean_lower import CUDA_MAX_GRID_Z, lower_typed_program, validate_split_k_grid_z
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


def _has_physical_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _run_cuda_kernel_torch(
    src: str,
    kernel_name: str,
    tp,
    km,
    inputs_host: Dict[str, List[float]],
    dims: Dict[str, int],
    *,
    is_bf16_in: bool = False,
    is_f16_in: bool = False,
) -> Dict[str, List[float]]:
    """Compile via `bean_nvrtc` and execute on the real physical CUDA GPU via PyTorch device pointers."""
    import torch

    dev = torch.device("cuda:0")
    sm_cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{sm_cap[0]}{sm_cap[1]}"

    engine = bean_nvrtc.get_default_engine()
    res = engine.compile(src, arch=arch, name=kernel_name, prefer_cubin=True)
    mod = engine.load(res, device_index=0)

    def _shape_of(p) -> List[int]:
        return [int(s) if isinstance(s, int) or str(s).isdigit() else int(dims[str(s)]) for s in p.shape]

    in_tensors: Dict[str, Any] = {}
    out_tensors: Dict[str, Any] = {}
    arg_vals: List[Any] = []

    for p in km.params:
        sh = _shape_of(p)
        numel = 1
        for d in sh:
            numel *= d
        if not p.is_output:
            raw = inputs_host[p.name]
            if p.dtype == "bf16":
                t = torch.tensor(raw, dtype=torch.float32, device=dev).to(torch.bfloat16).contiguous()
            elif p.dtype == "f16":
                t = torch.tensor(raw, dtype=torch.float32, device=dev).to(torch.float16).contiguous()
            elif p.dtype in ("f4e2m1x2", "u8"):
                t = torch.tensor([int(x) for x in raw], dtype=torch.uint8, device=dev).contiguous()
            elif p.dtype == "i32":
                t = torch.tensor([int(x) for x in raw], dtype=torch.int32, device=dev).contiguous()
            else:
                t = torch.tensor(raw, dtype=torch.float32, device=dev).contiguous()
            in_tensors[p.name] = t
            arg_vals.append(ctypes.c_void_p(t.data_ptr()))
        else:
            if p.dtype == "bf16":
                t = torch.zeros(numel, dtype=torch.bfloat16, device=dev).contiguous()
            elif p.dtype == "f16":
                t = torch.zeros(numel, dtype=torch.float16, device=dev).contiguous()
            elif p.dtype in ("f4e2m1x2", "u8"):
                t = torch.zeros(numel, dtype=torch.uint8, device=dev).contiguous()
            else:
                t = torch.zeros(numel, dtype=torch.float32, device=dev).contiguous()
            out_tensors[p.name] = t
            arg_vals.append(ctypes.c_void_p(t.data_ptr()))

    for d_name in km.dim_args:
        arg_vals.append(ctypes.c_int(int(dims[d_name])))

    env = {k: int(v) for k, v in dims.items()}
    gx = max(1, int(eval(km.launch.grid_expr[0].replace("/", "//"), {"__builtins__": {}}, env)))
    gy = max(1, int(eval(km.launch.grid_expr[1].replace("/", "//"), {"__builtins__": {}}, env)))
    gz = max(1, int(eval(km.launch.grid_expr[2].replace("/", "//"), {"__builtins__": {}}, env)))
    bx, by, bz = km.launch.block_dims

    assert 1 <= gz <= CUDA_MAX_GRID_Z, f"grid.z={gz} out of hardware bounds"
    mod.launch(
        kernel_name,
        (gx, gy, gz),
        (bx, by, bz),
        arg_vals,
        smem_bytes=int(km.launch.dynamic_smem_bytes),
        sync=True,
    )
    torch.cuda.synchronize()
    return {k: v.float().cpu().tolist() for k, v in out_tensors.items()}


def _make_asym_inputs(tp, dims: Dict[str, int], seed: int) -> Dict[str, List[float]]:
    rng = random.Random(seed)
    out: Dict[str, List[float]] = {}
    for p_idx, p in enumerate(tp.program.inputs):
        n = 1
        for s in p.shape:
            n *= int(s) if isinstance(s, int) or str(s).isdigit() else dims[str(s)]
        # Distinct asymmetric values per tensor & position so any transpose/batch bug explodes!
        vals = [
            round((rng.uniform(-1.5, 1.5) + 0.07 * ((i % 13) - 6) + 0.11 * (p_idx + 1)), 3)
            for i in range(n)
        ]
        out[p.name] = vals
    return out


# ---------------------------------------------------------------------------
# 1. Split-K Skinny GEMV & TC GEMM: Asymmetric Rectangular, 0..3+ Batch Axes,
#    Singletons, Odd Dims, Non-Aligned K, K < split_k, Transposed Outputs & Strides
# ---------------------------------------------------------------------------

def test_01_splitk_asymmetric_rectangular_and_batches():
    has_gpu = _has_physical_cuda()
    cases: List[Tuple[str, str, Dict[str, int], int, Dict[str, Any], float]] = [
        # (name, bean_src, dims, split_k, extra_sched, tol)
        (
            "k_0d_asym_rect_skinny",
            """
            bean gemv_0d(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
                par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]) } }
            }
            """,
            {"M": 3, "N": 11, "K": 17},
            4,
            {"skinny_gemv": 1},
            1e-4,
        ),
        (
            "k_0d_transposed_output_skinny",
            """
            bean gemv_0d_t(A: f32[M, K], B: f32[N, K]) -> (C: f32[N, M]) {
                par m in 0..M { par n in 0..N { C[n, m] := contract(A[m, :], B[n, :]) } }
            }
            """,
            {"M": 5, "N": 9, "K": 23},
            4,
            {"skinny_gemv": 1},
            1e-4,
        ),
        (
            "k_1d_batch_asym_skinny",
            """
            bean gemv_1d(A: f32[B, M, K], W: f32[B, N, K]) -> (C: f32[B, M, N]) {
                par b in 0..B {
                    par m in 0..M {
                        par n in 0..N { C[b, m, n] := contract(A[b, m, :], W[b, n, :]) }
                    }
                }
            }
            """,
            {"B": 3, "M": 5, "N": 7, "K": 33},
            4,
            {"skinny_gemv": 1},
            1e-4,
        ),
        (
            "k_1d_batch_transposed_out_and_broadcast",
            """
            bean gemv_1d_bc(A: f32[B, M, K], W: f32[N, K]) -> (C: f32[B, N, M]) {
                par b in 0..B {
                    par m in 0..M {
                        par n in 0..N { C[b, n, m] := contract(A[b, m, :], W[n, :]) }
                    }
                }
            }
            """,
            {"B": 3, "M": 4, "N": 7, "K": 19},
            3,
            {"skinny_gemv": 1},
            1e-4,
        ),
        (
            "k_2d_batch_permuted_strides_skinny",
            """
            bean gemv_2d_perm(A: f32[B0, M, B1, K], W: f32[B1, N, B0, K]) -> (C: f32[B0, B1, M, N]) {
                par b0 in 0..B0 {
                    par b1 in 0..B1 {
                        par m in 0..M {
                            par n in 0..N { C[b0, b1, m, n] := contract(A[b0, m, b1, :], W[b1, n, b0, :]) }
                        }
                    }
                }
            }
            """,
            {"B0": 2, "B1": 3, "M": 5, "N": 7, "K": 29},
            4,
            {"skinny_gemv": 1},
            1e-4,
        ),
        (
            "k_3d_batch_asym_skinny",
            """
            bean gemv_3d(A: f32[B0, B1, B2, M, K], W: f32[B0, B1, B2, N, K]) -> (C: f32[B0, B1, B2, M, N]) {
                par b0 in 0..B0 {
                    par b1 in 0..B1 {
                        par b2 in 0..B2 {
                            par m in 0..M {
                                par n in 0..N { C[b0, b1, b2, m, n] := contract(A[b0, b1, b2, m, :], W[b0, b1, b2, n, :]) }
                            }
                        }
                    }
                }
            }
            """,
            {"B0": 2, "B1": 3, "B2": 2, "M": 3, "N": 5, "K": 21},
            4,
            {"skinny_gemv": 1},
            1e-4,
        ),
        (
            "singleton_and_k_lt_splitk_1",
            """
            bean gemv_sing(A: f32[B, M, K], W: f32[B, N, K]) -> (C: f32[B, M, N]) {
                par b in 0..B {
                    par m in 0..M {
                        par n in 0..N { C[b, m, n] := contract(A[b, m, :], W[b, n, :]) }
                    }
                }
            }
            """,
            {"B": 1, "M": 1, "N": 1, "K": 1},
            4,
            {"skinny_gemv": 1},
            1e-4,
        ),
        (
            "k_smaller_than_split_count",
            """
            bean gemv_klt(A: f32[B, M, K], W: f32[B, N, K]) -> (C: f32[B, M, N]) {
                par b in 0..B {
                    par m in 0..M {
                        par n in 0..N { C[b, m, n] := contract(A[b, m, :], W[b, n, :]) }
                    }
                }
            }
            """,
            {"B": 2, "M": 3, "N": 7, "K": 3},
            8,
            {"skinny_gemv": 1},
            1e-4,
        ),
        # Tensor Core GEMM sharing `_emit_split_k_z_prelude` (2D & 3D batched, asymmetric M!=N, non-aligned K!)
        (
            "tc_gemm_2d_batch_splitk_atomic",
            """
            bean tc_2d(A: bf16[B0, B1, M, K], W: bf16[B0, B1, N, K]) -> (C: f32[B0, B1, M, N]) {
                par b0 in 0..B0 {
                    par b1 in 0..B1 {
                        par m in 0..M {
                            par n in 0..N { C[b0, b1, m, n] := contract(A[b0, b1, m, :], W[b0, b1, n, :]) }
                        }
                    }
                }
            }
            """,
            {"B0": 2, "B1": 3, "M": 19, "N": 23, "K": 37},
            4,
            {"mma_mode": "tc_mma", "split_k_mode": "atomic"},
            5e-2,
        ),
        (
            "tc_gemm_3d_batch_splitk_klt",
            """
            bean tc_3d(A: f16[B0, B1, B2, M, K], W: f16[B0, B1, B2, N, K]) -> (C: f32[B0, B1, B2, M, N]) {
                par b0 in 0..B0 {
                    par b1 in 0..B1 {
                        par b2 in 0..B2 {
                            par m in 0..M {
                                par n in 0..N { C[b0, b1, b2, m, n] := contract(A[b0, b1, b2, m, :], W[b0, b1, b2, n, :]) }
                            }
                        }
                    }
                }
            }
            """,
            {"B0": 2, "B1": 2, "B2": 3, "M": 17, "N": 19, "K": 5},
            8,
            {"mma_mode": "tc_mma", "split_k_mode": "atomic"},
            5e-2,
        ),
    ]

    gpu_executed = 0
    for idx, (cname, src, dims, sk, extra_sched, tol) in enumerate(cases):
        prog = ast.parse_bean_source(src)
        tp = typecheck_program(prog)
        cid = next(iter(tp.contracts.keys()))
        sched: Dict[str, Any] = {f"{cid}.split_k": sk}
        for k, v in extra_sched.items():
            sched[f"{cid}.{k}"] = v

        km_cu = lower_typed_program(tp, "cuda", sched, [])
        cu_src = emit_cuda(km_cu, cname)
        rocm_km = lower_typed_program(tp, "rocm", sched, [])
        rocm_src = emit_rocm(rocm_km, cname)

        assert "_sk_id" in cu_src, f"{cname}: missing _sk_id in CUDA output"
        assert "atomicAdd" in cu_src, f"{cname}: expected atomicAdd in Split-K atomic mode"
        if any(k.startswith("B") for k in dims):
            assert "u64 _bz_tot" in cu_src, f"{cname}: expected u64 _bz_tot overflow-safe guard"
            assert "_b_lin" in cu_src, f"{cname}: expected decoded _b_lin batch index"
        assert "_sk_id" in rocm_src, f"{cname}: missing _sk_id in ROCm emission"
        assert "asm(" not in rocm_src or "amdgcn" in rocm_src or "mfma" in rocm_src or "shfl" in rocm_src

        # Verify atomic FP contract explicitly accounts for nondeterminism
        analysis = analyze_kernel_ir(km_cu)
        assert any(
            (p[0] if isinstance(p, tuple) else getattr(p, "tag", "")) == "atomic_f32_add"
            for p in analysis.precision_sites
        ), f"{cname}: missing atomic_f32_add precision site"
        _, tile_contract = emit_cuda_device_tile(km_cu, f"{cname}_tile", return_contract=True)
        assert tile_contract.uses_atomic is True
        assert tile_contract.fp_contract == "relaxed_reassoc", (
            f"{cname}: expected relaxed_reassoc fp_contract for atomic Split-K, got {tile_contract.fp_contract!r}"
        )

        # Physical CUDA execution vs exact AST interpreter reference!
        if has_gpu:
            inputs_host = _make_asym_inputs(tp, dims, seed=900 + idx)
            ref_outs = interpret_bean(tp, inputs_host, dims)
            gpu_outs = _run_cuda_kernel_torch(cu_src, cname, tp, km_cu, inputs_host, dims)
            for out_nm, ref_v in ref_outs.items():
                got_v = gpu_outs[out_nm]
                assert len(ref_v) == len(got_v)
                max_err = max((abs(a - b) for a, b in zip(ref_v, got_v)), default=0.0)
                assert max_err <= tol, (
                    f"{cname} ({out_nm}): max_err={max_err:.6g} > tol={tol} (dims={dims}, sk={sk})"
                )
            gpu_executed += 1

    print(
        f"[PASS] test_01_splitk_asymmetric_rectangular_and_batches "
        f"({len(cases)} lowered/ROCm-audited, {gpu_executed} physically executed on CUDA)"
    )


def test_02_splitk_grid_z_limits_overflow_and_workspace_guard():
    # Exact limit boundary
    ok, sk, _ = validate_split_k_grid_z([16, 16, 16], 16)  # 4096 * 16 = 65536 > 65535!
    assert not ok and sk == 15

    ok2, sk2, _ = validate_split_k_grid_z([65535], 1)
    assert ok2 and sk2 == 1

    # Signed int32 overflow (1024 * 1024 * 4096 = 2^32)
    ok3, sk3, msg3 = validate_split_k_grid_z([1024, 1024, 512], 8)
    assert not ok3 and sk3 == 1 and "overflows signed int32" in msg3

    # Safe fallback when batch_prod <= 65535 but batch_prod * split_k > 65535
    ok4, sk4, _ = validate_split_k_grid_z([100, 100], 8)  # 10000 * 8 = 80000 -> fallback split_k=6
    assert not ok4 and sk4 == 6

    # Workspace Split-K host launcher emits runtime `> 65535ULL` guard returning -22
    src = """
    bean tc_ws(A: bf16[B0, B1, M, K], W: bf16[B0, B1, N, K]) -> (C: f32[B0, B1, M, N]) {
        par b0 in 0..B0 {
            par b1 in 0..B1 {
                par m in 0..M {
                    par n in 0..N { C[b0, b1, m, n] := contract(A[b0, b1, m, :], W[b0, b1, n, :]) }
                }
            }
        }
    }
    """
    tp = typecheck_program(ast.parse_bean_source(src))
    cid = next(iter(tp.contracts.keys()))
    km_ws = lower_typed_program(
        tp, "cuda", {f"{cid}.mma_mode": "tc_mma", f"{cid}.split_k": 4, f"{cid}.split_k_mode": "workspace"}, []
    )
    ws_cu = emit_cuda(km_ws, "tc_ws")
    assert "__gz_p_u64 > 65535ULL" in ws_cu and "return -22;" in ws_cu
    assert "u64 _bz_tot" in ws_cu

    # Static split_k > 65535 gets safely clamped by `_static_safe_split_k`
    src_huge = """
    bean huge_batch(A: f32[B0, B1, M, K], W: f32[B0, B1, N, K]) -> (C: f32[B0, B1, M, N]) {
        par b0 in 0..B0 {
            par b1 in 0..B1 {
                par m in 0..M {
                    par n in 0..N { C[b0, b1, m, n] := contract(A[b0, b1, m, :], W[b0, b1, n, :]) }
                }
            }
        }
    }
    """
    tp_h = typecheck_program(ast.parse_bean_source(src_huge))
    cid_h = next(iter(tp_h.contracts.keys()))
    km_h = lower_typed_program(tp_h, "cuda", {f"{cid_h}.skinny_gemv": 1, f"{cid_h}.split_k": 70000}, [])
    assert f"* {CUDA_MAX_GRID_Z}" in km_h.launch.grid_expr[2]
    ok_h, safe_h, _ = validate_split_k_grid_z([256, 256], 4)
    assert not ok_h and safe_h == 1
    print("[PASS] test_02_splitk_grid_z_limits_overflow_and_workspace_guard")


# ---------------------------------------------------------------------------
# 2. Packed FP4 (`f4e2m1x2`) & Blackwell Codegen Hardening Audit
# ---------------------------------------------------------------------------

def test_03_fp4_packing_odd_counts_ordering_and_arch_guards():
    # (a) Exhaustive all 256 packed byte patterns: nibble ordering (lo = bits 0..3, hi = bits 4..7)
    for b in range(256):
        lo, hi = unpack_fp4x2(b)
        assert lo == (b & 0xF) and hi == ((b >> 4) & 0xF)
        assert pack_fp4x2(lo, hi) == b
        v_lo, v_hi = decode_e2m1(lo), decode_e2m1(hi)
        assert math.copysign(1.0, v_lo) == (-1.0 if (lo & 8) else 1.0)
        assert math.copysign(1.0, v_hi) == (-1.0 if (hi & 8) else 1.0)
        # Re-encode round-trip is bit-exact (including -0.0!)
        assert encode_e2m1_rne(v_lo) == lo
        assert encode_e2m1_rne(v_hi) == hi

    # (b) Exact RNE midpoint & saturation boundaries
    boundary_expected = [
        (0.0, 0), (-0.0, 8), (0.25, 0), (-0.25, 8), (0.26, 1), (0.75, 2),
        (1.25, 2), (1.75, 4), (2.5, 4), (3.5, 6), (5.0, 6), (5.01, 7),
        (100.0, 7), (-100.0, 15), (float("inf"), 7), (float("-inf"), 15),
    ]
    for val, code in boundary_expected:
        assert encode_e2m1_rne(val) == code, f"encode_e2m1_rne({val}) != {code}"

    # (c) Odd element counts: explicit zero-padded high nibble & exact count truncation
    for count in (0, 1, 3, 5, 17, 33):
        vals = [E2M1_LUT[(i * 7 + 3) % 16] for i in range(count)]
        packed, n = pack_e2m1_stream(vals)
        assert n == count and len(packed) == (count + 1) // 2
        if count % 2 == 1:
            assert (packed[-1] >> 4) == 0, f"Odd tail high nibble must be zero-padded (count={count})"
        unpacked = unpack_e2m1_stream(packed, count)
        assert len(unpacked) == count
        for a, b in zip(vals, unpacked):
            assert a == b and math.copysign(1.0, a) == math.copysign(1.0, b)

    # (d) Architecture guards & ROCm/generic CUDA fallback + physical CUDA execution of all 256 byte patterns!
    src_fp4 = """
    bean fp4_roundtrip(P: f4e2m1x2[N]) -> (LO: f32[N], HI: f32[N], REPACK: f4e2m1x2[N]) {
        par i in 0..N {
            let b = P[i]
            let lo = unpack_f4_lo(b)
            let hi = unpack_f4_hi(b)
            LO[i] := lo
            HI[i] := hi
            REPACK[i] := pack_f4e2m1x2(lo, hi)
        }
    }
    """
    tp_f4 = typecheck_program(ast.parse_bean_source(src_fp4))
    s_cu = derive_schedule_schema(tp_f4, "cuda")
    s_rc = derive_schedule_schema(tp_f4, "rocm")
    km_cu = lower_typed_program(tp_f4, "cuda", s_cu.unpack(s_cu.default_vector()), s_cu.default_vector())
    cu_src = emit_cuda(km_cu, "fp4_roundtrip")
    km_rc = lower_typed_program(tp_f4, "rocm", s_rc.unpack(s_rc.default_vector()), s_rc.default_vector())
    rocm_src = emit_rocm(km_rc, "fp4_roundtrip")

    # Audit Blackwell feature-specific guards (NEVER generic `__CUDA_ARCH__ >= 1000`!)
    assert "__CUDA_ARCH_FAMILY_SPECIFIC__" in cu_src
    assert "__CUDA_ARCH_FEAT_SM100_ALL" in cu_src
    assert ".reg .b8 pair" in cu_src
    assert '"f"(hi), "f"(lo)' in cu_src
    # ROCm emission MUST be PTX-free
    assert "cvt.rn.f16x2.e2m1x2" not in rocm_src
    assert "cvt.rn.satfinite.e2m1x2.f32" not in rocm_src

    # Physical CUDA execution on local GPU (RTX 3050 sm_86 -> portable bit-exact E2M1 decode/encode!)
    if _has_physical_cuda():
        all_bytes = list(range(256))
        gpu_out = _run_cuda_kernel_torch(
            cu_src, "fp4_roundtrip", tp_f4, km_cu, {"P": all_bytes}, {"N": 256}
        )
        for b in range(256):
            lo_exp = decode_e2m1(b & 0xF)
            hi_exp = decode_e2m1((b >> 4) & 0xF)
            assert gpu_out["LO"][b] == lo_exp, f"byte {b}: LO got {gpu_out['LO'][b]} != {lo_exp}"
            assert gpu_out["HI"][b] == hi_exp, f"byte {b}: HI got {gpu_out['HI'][b]} != {hi_exp}"
            assert int(gpu_out["REPACK"][b]) == b, f"byte {b}: REPACK got {int(gpu_out['REPACK'][b])} != {b}"

    print(
        f"[PASS] test_03_fp4_packing_odd_counts_ordering_and_arch_guards "
        f"(256/256 patterns {'physically executed on CUDA' if _has_physical_cuda() else 'emulated/audited'})"
    )


def main() -> int:
    test_01_splitk_asymmetric_rectangular_and_batches()
    test_02_splitk_grid_z_limits_overflow_and_workspace_guard()
    test_03_fp4_packing_odd_counts_ordering_and_arch_guards()
    print("\nALL Part 0 Split-K GEMV & FP4 regression hardening tests PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
