#!/usr/bin/env python3
"""Adversarial & Hardware Integration Audit Tests for P1-1:
Stochastic RNG / Probability Quantisation / Non-Power-of-Two / Stream Separation
AND Real CUDA Execution on RTX 3050 for:
  1. Non-affine 5-bit sign-logarithmic packed direct-dot Bean kernel (`bfe` + direct add-exp mul)
  2. 3-bit packed affine `bfe` direct-dot Bean kernel
  3. Hierarchical 2-level sparse GEMM Bean kernel (with poisoned skipped blocks!)
  4. Stochastic importance-weighted sparse matmul FORWARD & BACKWARD (`scatter_add` w/ duplicates!)
"""

from __future__ import annotations

import ctypes
from fractions import Fraction
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_numrepr as nr
import bean_nvrtc
import bean_sparse as sp
import bean_stochastic as st
from bean_emit import emit_cuda
from bean_interp import interpret_bean
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


def _has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _exec_cuda_bean(
    src: str,
    kernel_name: str,
    inputs_host: Dict[str, Any],
    dims: Dict[str, int],
) -> Dict[str, List[float]]:
    import torch

    tp = typecheck_program(ast.parse_bean_source(src))
    sc = derive_schedule_schema(tp, "cuda")
    sched = sc.unpack(sc.default_vector())
    km = lower_typed_program(tp, "cuda", sched, [])
    cu = emit_cuda(km, kernel_name)
    dev = torch.device("cuda:0")
    sm = torch.cuda.get_device_capability(0)
    arch = f"sm_{sm[0]}{sm[1]}"
    eng = bean_nvrtc.get_default_engine()
    res = eng.compile(cu, arch=arch, name=kernel_name, prefer_cubin=True)
    mod = eng.load(res, device_index=0)

    def _sh(p) -> List[int]:
        return [int(s) if isinstance(s, int) or str(s).isdigit() else int(dims[str(s)]) for s in p.shape]

    in_t: Dict[str, Any] = {}
    out_t: Dict[str, Any] = {}
    args: List[Any] = []
    for p in km.params:
        sh = _sh(p)
        numel = 1
        for d in sh:
            numel *= d
        if not p.is_output:
            if not sh:
                val = inputs_host[p.name]
                args.append(ctypes.c_int(int(val)) if p.dtype in ("i32", "u32") else ctypes.c_float(float(val)))
                continue
            raw = inputs_host[p.name]
            if p.dtype == "bf16":
                t = torch.tensor(raw, dtype=torch.float32, device=dev).to(torch.bfloat16).contiguous()
            elif p.dtype == "f16":
                t = torch.tensor(raw, dtype=torch.float32, device=dev).to(torch.float16).contiguous()
            elif p.dtype in ("i32", "u32"):
                # Map unsigned 32-bit ints cleanly into int32 storage bit pattern
                signed = [int(x) - (1 << 32) if int(x) >= (1 << 31) else int(x) for x in raw]
                t = torch.tensor(signed, dtype=torch.int32, device=dev).contiguous()
            else:
                t = torch.tensor(raw, dtype=torch.float32, device=dev).contiguous()
            in_t[p.name] = t
            args.append(ctypes.c_void_p(t.data_ptr()))
        else:
            t = torch.zeros(numel, dtype=torch.float32, device=dev).contiguous()
            out_t[p.name] = t
            args.append(ctypes.c_void_p(t.data_ptr()))
    for d in km.dim_args:
        args.append(ctypes.c_int(int(dims[d])))

    env = {k: int(v) for k, v in dims.items()}
    gx = max(1, int(eval(km.launch.grid_expr[0].replace("/", "//"), {"__builtins__": {}}, env)))
    gy = max(1, int(eval(km.launch.grid_expr[1].replace("/", "//"), {"__builtins__": {}}, env)))
    gz = max(1, int(eval(km.launch.grid_expr[2].replace("/", "//"), {"__builtins__": {}}, env)))
    bx, by, bz = km.launch.block_dims
    mod.launch(kernel_name, (gx, gy, gz), (bx, by, bz), args, smem_bytes=int(km.launch.dynamic_smem_bytes), sync=True)
    torch.cuda.synchronize()
    return {k: v.float().cpu().tolist() for k, v in out_t.items()}


def test_stochastic_quantisation_non_pow2_support_and_streams() -> None:
    # 1. Non-power-of-two exact unbiased sampling (`bound in {3, 5, 7, 13}`)
    for bound in (3, 5, 7, 13):
        counts = [0] * bound
        N = 4000 * bound
        for step in range(N):
            idx = st.counter_idx_unbiased(seed=42, stream_id=bound, step=step, bound=bound)
            assert 0 <= idx < bound
            counts[idx] += 1
        expected = N / bound
        # Chi-square sanity check (very loose 5-sigma guard, deterministic seed)
        chi2 = sum((c - expected) ** 2 / expected for c in counts)
        assert chi2 < 3.0 * bound + 20.0, f"Unexpected bias for bound={bound}: counts={counts}, chi2={chi2}"

    # 2. Probability quantisation drift: exact rational (1/3, 1/3, 1/3) vs f32 inverse-prob weights!
    d_third = st.DiscreteDistribution(probs=(Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)))
    qinfo = st.quantization_bias_bound(d_third, [100.0, -25.0, 50.0])
    assert qinfo["exact_target"] == 125.0
    assert qinfo["abs_quant_bias"] < 1e-4
    assert qinfo["max_inv_prob_rel_err"] < 1e-6

    # 3. Support preservation under evolvable distribution mutation
    rng = random.Random(123)
    d_orig = st.DiscreteDistribution.normalized_from_weights([1.0, 2.0, 0.5, 4.0, 0.1])
    for _ in range(25):
        d_mut = st.mutate_sampling_distribution(d_orig, rng)
        ok_valid, _ = d_mut.validate()
        assert ok_valid
        # Every originally positive support element must remain strictly positive!
        assert all(p > 0 for p in d_mut.probs)

    # 4. RNG stream separation: distinct stream IDs produce uncorrelated draws
    s0 = st.RandomStream(name="s0", seed=777, stream_id=0)
    s1 = st.RandomStream(name="s1", seed=777, stream_id=1)
    assert st.check_streams_independent([s0, s1])[0]
    xs = [s0.u01(t) for t in range(1000)]
    ys = [s1.u01(t) for t in range(1000)]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / len(xs)
    assert abs(cov) < 0.02, f"Unexpected cross-stream correlation: cov={cov}"
    print(f"  [PASS] Stochastic audit: non-pow2 unbiased draws, f32 quant bias={qinfo['abs_quant_bias']:.2e}, support preservation, stream sep (cov={cov:.4f})")


def test_real_cuda_non_affine_slog5_and_affine_u3() -> None:
    # 1. Non-affine 5-bit sign-logarithmic packed direct-dot Bean kernel!
    spec_log = nr.make_5bit_sign_log_spec()
    slog_src = nr.build_sign_log5_direct_dot_bean()
    tp_log = typecheck_program(ast.parse_bean_source(slog_src))

    # 2 rows x 10 elements (non-multiple of 6 elems/word -> exercises partial tail word too!)
    R, N = 2, 10
    row0_a = [0.25, -0.5, 1.0, -2.0, 4.0, 0.0, -0.125, 0.5, -1.0, 2.0]
    row0_b = [-2.0, 0.5, -0.25, 1.0, 0.125, 4.0, -4.0, 2.0, 0.5, -0.5]
    row1_a = [1.0, 1.0, -2.0, 0.5, 0.25, -4.0, 0.0, 0.0, 2.0, -1.0]
    row1_b = [0.5, -1.0, 0.25, -2.0, 4.0, -0.5, 1.0, -1.0, 0.5, 2.0]

    ea0, eb0 = nr.encode_tensor(row0_a, spec_log), nr.encode_tensor(row0_b, spec_log)
    ea1, eb1 = nr.encode_tensor(row1_a, spec_log), nr.encode_tensor(row1_b, spec_log)
    ref0 = nr.direct_encoded_dot(ea0, eb0)
    ref1 = nr.direct_encoded_dot(ea1, eb1)
    assert abs(ref0 - sum(x * y for x, y in zip(row0_a, row0_b))) < 1e-6
    assert abs(ref1 - sum(x * y for x, y in zip(row1_a, row1_b))) < 1e-6

    NW = len(ea0.packed_words)
    inps_log = {
        "A_words": list(ea0.packed_words) + list(ea1.packed_words),
        "B_words": list(eb0.packed_words) + list(eb1.packed_words),
        "ActiveN": list(range(N)),
    }
    dims_log = {"R": R, "NW": NW, "N": N}
    out_cpu = interpret_bean(tp_log, inps_log, dims_log)["Out"]
    assert abs(out_cpu[0] - ref0) < 1e-4 and abs(out_cpu[1] - ref1) < 1e-4

    # 2. 3-bit packed affine `bfe` direct-dot kernel
    aff_src = nr.build_packed_bitfield_direct_dot_bean(bit_width=3)
    codes_a = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3]
    codes_b = [2, 1, 3, 2, 1, 4, 2, 5, 3, 1]
    wa, wb = nr.pack_codes_u32(codes_a, 3), nr.pack_codes_u32(codes_b, 3)
    inps_aff = {
        "A_words": wa, "B_words": wb,
        "scaleA": 0.25, "zpA": 3.0, "scaleB": 0.5, "zpB": 2.0,
        "ActiveN": list(range(10)),
    }
    dims_aff = {"R": 1, "NW": len(wa), "N": 10}
    ref_aff = sum((0.25 * (a - 3.0)) * (0.5 * (b - 2.0)) for a, b in zip(codes_a, codes_b))

    hw_note = "CPU only"
    if _has_cuda():
        out_gpu_log = _exec_cuda_bean(slog_src, "p1_slog5_direct_dot", inps_log, dims_log)["Out"]
        err_log = max(abs(out_gpu_log[0] - ref0), abs(out_gpu_log[1] - ref1))
        assert err_log < 1e-4, f"CUDA 5-bit sign-log direct-dot error {err_log}"

        out_gpu_aff = _exec_cuda_bean(aff_src, "p1_u3_affine_direct_dot", inps_aff, dims_aff)["Out"]
        err_aff = abs(out_gpu_aff[0] - ref_aff)
        assert err_aff < 1e-4, f"CUDA 3-bit affine direct-dot error {err_aff}"
        hw_note = f"CUDA executed on RTX 3050 (slog5_err={err_log:.2e}, u3_aff_err={err_aff:.2e})"
    print(f"  [PASS] Non-affine 5-bit sign-log & 3-bit affine packed `bfe` kernels ({hw_note})")


def test_real_cuda_hierarchical_sparse_and_stochastic_fwd_bwd() -> None:
    # 1. Hierarchical 2-level sparse GEMM (coarse + fine two-level indirection, skipped blocks poisoned!)
    hier_src = sp.build_hierarchical_sparse_gemm_gpu_bean(fine_block=4)
    tp_h = typecheck_program(ast.parse_bean_source(hier_src))
    M, N, K = 4, 4, 32
    # Coarse block 0 (base=0) has fine sub-block 2 (8..11) active; coarse block 1 (base=16) has fine sub-block 1 (20..23) active
    coarse_base = [0, 16]
    fine_off = [2, 1]
    slot_coarse = [0, 1]
    slot_fine = [0, 0]
    active_k = set(range(8, 12)) | set(range(20, 24))
    rng = random.Random(31)
    A = [1e6 if k not in active_k else round(rng.uniform(-1.0, 1.0), 2) for _ in range(M) for k in range(K)]
    W = [1e6 if k not in active_k else round(rng.uniform(-1.0, 1.0), 2) for _ in range(N) for k in range(K)]
    ref_h = [sum(A[m * K + k] * W[n * K + k] for k in sorted(active_k)) for m in range(M) for n in range(N)]
    inps_h = {
        "A": A, "W": W, "CoarseBase": coarse_base, "FineOff": fine_off,
        "SlotCoarse": slot_coarse, "SlotFine": slot_fine,
    }
    dims_h = {"M": M, "N": N, "K": K, "NC_ACT": 2, "NF_ACT": 1, "NS_ACT": 2}
    out_h_cpu = interpret_bean(tp_h, inps_h, dims_h)["C"]
    assert max(abs(a - b) for a, b in zip(out_h_cpu, ref_h)) < 1e-4

    # 2. Stochastic importance-weighted forward AND backward (`scatter_add` with DUPLICATE sampled indices!)
    fwd_src = st.build_importance_sparse_matmul_bean()
    bwd_src = st.build_importance_sparse_matmul_bwd_bean()
    tp_fwd = typecheck_program(ast.parse_bean_source(fwd_src))
    tp_bwd = typecheck_program(ast.parse_bean_source(bwd_src))

    M2, N2, K2 = 4, 4, 7  # Non-power-of-two K=7!
    A2 = [round(rng.uniform(-1.0, 1.0), 2) for _ in range(M2 * K2)]
    W2 = [round(rng.uniform(-1.0, 1.0), 2) for _ in range(N2 * K2)]
    dC2 = [round(rng.uniform(-1.0, 1.0), 2) for _ in range(M2 * N2)]
    # Deliberately include DUPLICATE index `2` twice to stress conflict-aware atomic `scatter_add`!
    k_idx = [2, 2, 5, 0]
    inv_prob = [7.0, 7.0, 7.0, 7.0]
    dims_s = {"M": M2, "N": N2, "K": K2, "S": len(k_idx)}
    inps_fwd = {"A": A2, "W": W2, "KIdx": k_idx, "InvProb": inv_prob}
    inps_bwd = {"dC": dC2, "W": W2, "KIdx": k_idx, "InvProb": inv_prob}

    out_fwd_cpu = interpret_bean(tp_fwd, inps_fwd, dims_s)["C"]
    out_bwd_cpu = interpret_bean(tp_bwd, inps_bwd, dims_s)["dA"]

    hw_note = "CPU only"
    if _has_cuda():
        out_h_gpu = _exec_cuda_bean(hier_src, "p1_hier_sparse_gemm", inps_h, dims_h)["C"]
        err_h = max(abs(a - b) for a, b in zip(out_h_gpu, ref_h))
        assert err_h < 1e-4, f"CUDA hierarchical sparse GEMM mismatch: {err_h}"

        out_fwd_gpu = _exec_cuda_bean(fwd_src, "p1_stoch_fwd", inps_fwd, dims_s)["C"]
        err_f = max(abs(a - b) for a, b in zip(out_fwd_gpu, out_fwd_cpu))
        assert err_f < 1e-4, f"CUDA stochastic fwd mismatch: {err_f}"

        out_bwd_gpu = _exec_cuda_bean(bwd_src, "p1_stoch_bwd_dup", inps_bwd, dims_s)["dA"]
        err_b = max(abs(a - b) for a, b in zip(out_bwd_gpu, out_bwd_cpu))
        assert err_b < 1e-4, f"CUDA stochastic bwd (duplicate scatter_add) mismatch: {err_b}"
        hw_note = f"CUDA executed on RTX 3050 (hier_err={err_h:.2e}, stoch_fwd_err={err_f:.2e}, stoch_bwd_dup_err={err_b:.2e})"
    print(f"  [PASS] Hierarchical 2-level sparse GEMM & stochastic fwd/bwd w/ duplicates ({hw_note})")


def main() -> int:
    print("=== Bean v0.6 Audit P1-1: Stochastic, Non-Affine NumRepr & Hierarchical Sparsity CUDA Integration ===")
    test_stochastic_quantisation_non_pow2_support_and_streams()
    test_real_cuda_non_affine_slog5_and_affine_u3()
    test_real_cuda_hierarchical_sparse_and_stochastic_fwd_bwd()
    print("=== ALL P1-1 INTEGRATION & CUDA TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
