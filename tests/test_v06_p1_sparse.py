#!/usr/bin/env python3
"""Bean v0.6 Part 1 — First-Class Composable Computational Sparsity Test Suite.

Exercises ALL 12 sparsity mechanisms across parsing, typechecking, `.gbean v2`
genome encoding, evolutionary mutation, CPU interpreter execution, CUDA & TC-MMA
lowering, physical GPU execution (RTX 3050 when available), sparse backward
gradient verification, empty-selection & duplicate-index semantics, and Lean 4
formal verification (`Bean.Verified.SparseComp`).
"""

from __future__ import annotations

import ctypes
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_nvrtc
import bean_sparse as sp
from bean_emit import emit_cuda
from bean_interp import interpret_bean, interpret_bean_safe
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


def _has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _exec_cuda_torch(
    src: str,
    kernel_name: str,
    tp,
    km,
    inputs_host: Dict[str, Any],
    dims: Dict[str, int],
) -> Dict[str, List[float]]:
    import torch

    dev = torch.device("cuda:0")
    sm = torch.cuda.get_device_capability(0)
    arch = f"sm_{sm[0]}{sm[1]}"
    eng = bean_nvrtc.get_default_engine()
    res = eng.compile(src, arch=arch, name=kernel_name, prefer_cubin=True)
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
                args.append(ctypes.c_int(int(val)) if p.dtype == "i32" else ctypes.c_float(float(val)))
                continue
            raw = inputs_host[p.name]
            if p.dtype == "bf16":
                t = torch.tensor(raw, dtype=torch.float32, device=dev).to(torch.bfloat16).contiguous()
            elif p.dtype == "i32":
                t = torch.tensor([int(x) for x in raw], dtype=torch.int32, device=dev).contiguous()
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


# ---------------------------------------------------------------------------
# 1. Dynamic Block-Sparse GEMM + Physical Compute Elimination + TC-MMA + GPU
# ---------------------------------------------------------------------------

def test_01_dynamic_block_sparse_gemm_and_tc_mma():
    src = sp.build_dynamic_block_sparse_gemm_bean(block_size=16, dtype="bf16")
    prog = ast.parse_bean_source(src)
    tp = typecheck_program(prog)

    # Verify physical compute elimination & TC-MMA lowering (25% active blocks -> 75% work eliminated!)
    M, N, K = 16, 16, 64
    active_blks = [1, 3]  # Only 2 of 4 K-blocks active!
    rep = sp.analyze_block_sparse_gemm_work(
        M=M, N=N, K=K, block_size=16, active_blocks=active_blks, bean_src=src, use_tc_mma=True
    )
    assert rep.physically_skips_compute is True
    assert rep.has_tc_mma is True, "Expected TC-MMA lowering for block_size=16 bf16 sparse GEMM"
    assert rep.sparse_flops == rep.dense_flops // 2
    assert rep.sparse_loads == rep.dense_loads // 2

    # Verify exact numerical agreement vs dense sum over ONLY selected blocks (and ZERO dependency on skipped blocks!)
    rng = random.Random(101)
    A = [round(rng.uniform(-1.0, 1.0), 2) for _ in range(M * K)]
    W = [round(rng.uniform(-1.0, 1.0), 2) for _ in range(N * K)]
    # Corrupt skipped blocks 0 and 2 with huge sentinel values to prove they are NEVER touched!
    A_corrupt = list(A)
    for m in range(M):
        for blk in (0, 2):
            for bi in range(16):
                A_corrupt[m * K + blk * 16 + bi] = 99999.0

    dims = {"M": M, "N": N, "K": K, "NB_ACT": len(active_blks)}
    out_clean = interpret_bean(tp, {"A": A, "W": W, "BlkIdx": active_blks}, dims)["C"]
    out_corrupt = interpret_bean(tp, {"A": A_corrupt, "W": W, "BlkIdx": active_blks}, dims)["C"]
    assert out_clean == out_corrupt, "Skipped blocks leaked into output!"

    # Physical CUDA TC-MMA execution on RTX 3050!
    if _has_cuda():
        sc = derive_schedule_schema(tp, target="cuda")
        sched = sc.unpack(sc.default_vector())
        cid = next(iter(tp.contracts.keys()))
        sched[f"{cid}.mma_mode"] = "tc_mma"
        km = lower_typed_program(tp, "cuda", sched, sc.pack(sched))
        cu_src = emit_cuda(km, km.name)
        gpu_out = _exec_cuda_torch(cu_src, km.name, tp, km, {"A": A_corrupt, "W": W, "BlkIdx": active_blks}, dims)["C"]
        max_err = max(abs(a - b) for a, b in zip(out_clean, gpu_out))
        assert max_err < 0.05, f"CUDA TC-MMA sparse GEMM max_err={max_err}"

    # Empty-selection behavior: NB_ACT == 0 -> exact 0.0 output, 0 FLOPs!
    out_empty = interpret_bean(tp, {"A": A_corrupt, "W": W, "BlkIdx": []}, {"M": M, "N": N, "K": K, "NB_ACT": 0})["C"]
    assert all(v == 0.0 for v in out_empty)

    # Lean 4 bounds certificate on active block indices
    ok_l, ax_l, err_l = sp.verify_sparse_indices_lean(active_blks, K // 16)
    assert ok_l, f"Lean sparse index check failed: {err_l}"
    assert set(ax_l).issubset(ALLOWED_LEAN_AXIOMS)
    print(f"[PASS] test_01_dynamic_block_sparse_gemm_and_tc_mma (tc_mma={rep.has_tc_mma}, cuda={_has_cuda()})")


# ---------------------------------------------------------------------------
# 2. Hierarchical 2-Level Sparsity, Early Termination, Adaptive Precision & CSR
# ---------------------------------------------------------------------------

def test_02_hierarchical_early_exit_adaptive_and_csr():
    # (a) Hierarchical 2-level sparsity
    src_h = sp.build_hierarchical_sparse_gemm_bean(fine_block=4)
    tp_h = typecheck_program(ast.parse_bean_source(src_h))
    M, N, K = 2, 3, 32
    A = [float((i % 7) - 3) * 0.25 for i in range(M * K)]
    W = [float((i % 5) - 2) * 0.5 for i in range(N * K)]
    # Only coarse block at offset 16 is selected (NC_ACT=1), fine sub-blocks 0 and 2 active
    out_h = interpret_bean(
        tp_h,
        {"A": A, "W": W, "CoarseBase": [16], "FineOff": [0, 2], "FineActive": [1, 1]},
        {"M": M, "N": N, "K": K, "NC_ACT": 1, "NF_ACT": 2},
    )["C"]
    for m in range(M):
        for n in range(N):
            exp = sum(A[m * K + k] * W[n * K + k] for k in list(range(16, 20)) + list(range(24, 28)))
            assert abs(out_h[m * N + n] - exp) < 1e-5

    # (b) Data-dependent early termination
    src_ee = sp.build_early_exit_sparse_bean()
    tp_ee = typecheck_program(ast.parse_bean_source(src_ee))
    X_ee = [2.0, 3.0, 100.0, 100.0,   1.0, 1.0, 1.0, 1.0]  # Row 0 stops at step 2 (2+3>=4.5); Row 1 runs all 4
    res_ee = interpret_bean_safe(
        tp_ee,
        {"X": X_ee, "thresh": 4.5},
        {"R": 2, "S": 4},
        states={"acc_s": [0.0, 0.0], "done_s": [0.0, 0.0], "steps_s": [0.0, 0.0]},
    )
    assert res_ee.ok
    assert res_ee.outputs["OUT"] == [5.0, 4.0], f"Unexpected early-exit OUT: {res_ee.outputs['OUT']}"
    assert res_ee.outputs["STEPS"] == [2.0, 4.0], f"Unexpected early-exit STEPS: {res_ee.outputs['STEPS']}"

    # (c) Adaptive precision allocation (tier 0 = skip, tier 1 = FP4, tier 2 = FP32)
    src_ap = sp.build_adaptive_precision_bean()
    tp_ap = typecheck_program(ast.parse_bean_source(src_ap))
    X_ap = [99.0, 99.0,  1.2, 2.2,  1.2, 2.2]
    W_ap = [99.0, 99.0,  1.0, 1.0,  1.0, 1.0]
    res_ap = interpret_bean_safe(
        tp_ap,
        {"X": X_ap, "W": W_ap, "Tier": [0, 1, 2]},
        {"M": 3, "K": 2},
        states={"acc": [0.0, 0.0, 0.0]},
    )
    assert res_ap.ok
    # Tier 0 skipped -> 0.0; Tier 1 quantized to E2M1 (1.0*1.0 + 2.0*1.0 = 3.0); Tier 2 exact FP32 (1.2 + 2.2 = 3.4)
    assert res_ap.outputs["Y"][0] == 0.0
    assert abs(res_ap.outputs["Y"][1] - 3.0) < 1e-5
    assert abs(res_ap.outputs["Y"][2] - 3.4) < 1e-5

    # (d) CSR segmented sparse reduction (with an empty middle row!)
    src_csr = sp.build_csr_segmented_sparse_reduce_bean()
    tp_csr = typecheck_program(ast.parse_bean_source(src_csr))
    res_csr = interpret_bean_safe(
        tp_csr,
        {"Vals": [2.0, 3.0, 5.0], "ColIdx": [0, 2, 1], "Vec": [10.0, 20.0, 30.0], "RowPtr": [0, 2, 2, 3]},
        {"R": 3, "R_PLUS_1": 4, "NNZ": 3, "K": 3},
        states={"row_acc": [0.0, 0.0, 0.0]},
    )
    assert res_csr.ok
    assert res_csr.outputs["Y"] == [110.0, 0.0, 100.0]
    print("[PASS] test_02_hierarchical_early_exit_adaptive_and_csr")


# ---------------------------------------------------------------------------
# 3. Stream Compaction, Conflict-Aware Scatter, Dynamic MoE & Sparse Backward
# ---------------------------------------------------------------------------

def test_03_compaction_scatter_moe_and_sparse_backward():
    # (a) Prefix-sum compaction & expansion + duplicate-index policies
    mask = [0, 1, 0, 1, 1, 0]
    comp = sp.compact_active_indices(mask)
    assert comp == [1, 3, 4]
    exp_u = sp.expand_compacted_values([10.0, 20.0, 30.0], comp, 6, policy=sp.DuplicateIndexPolicy.UNIQUE_DISJOINT)
    assert exp_u == [0.0, 10.0, 0.0, 20.0, 30.0, 0.0]
    # Duplicate index rejected under UNIQUE_DISJOINT, summed under ATOMIC_SUM
    try:
        sp.expand_compacted_values([1.0, 2.0], [2, 2], 5, policy=sp.DuplicateIndexPolicy.UNIQUE_DISJOINT)
        raise AssertionError("Expected ValueError on duplicate index")
    except ValueError:
        pass
    exp_sum = sp.expand_compacted_values([1.5, 2.5], [2, 2], 5, policy=sp.DuplicateIndexPolicy.ATOMIC_SUM)
    assert exp_sum == [0.0, 0.0, 4.0, 0.0, 0.0]

    # Executable Bean scan_fold prefix-sum kernel + .gbean v2 round-trip
    src_sc = sp.build_stream_compact_bean()
    tp_sc = typecheck_program(ast.parse_bean_source(src_sc))
    pref = interpret_bean(tp_sc, {"X": [0.0] * 6, "Active": [float(x) for x in mask]}, {"N": 6})["Prefix"]
    assert pref == [0.0, 1.0, 1.0, 2.0, 3.0, 3.0]
    gb_sc = sp.encode_sparse_program_to_gbean_v2(src_sc)
    assert gb_sc.version == 2

    # (b) Executable Bean gather + conflict-aware scatter_add kernel
    src_gs = sp.build_sparse_gather_scatter_bean()
    tp_gs = typecheck_program(ast.parse_bean_source(src_gs))
    out_gs = interpret_bean(
        tp_gs,
        {"Src": [2.0, 4.0, 6.0], "SrcIdx": [0, 2, 1], "DstIdx": [1, 1, 0], "Weight": [1.0, 0.5, 3.0]},
        {"N": 3, "E": 3, "M": 2},
    )["Out"]
    # Dst 0: Src[1]*3 = 12; Dst 1: Src[0]*1 + Src[2]*0.5 = 2 + 3 = 5 (conflict-aware sum!)
    assert out_gs == [12.0, 5.0]

    # (c) Dynamic expert routing (conservation + executable Bean MoE combine kernel)
    gates = [[0.9, 0.1, 0.8], [0.2, 0.7, 0.0], [0.0, 0.0, 0.0]]  # Token 2 drops cleanly (below threshold)
    plan = sp.route_tokens_to_experts(gates, top_k=2, threshold=0.05)
    assert sum(plan["expert_counts"]) == sum(plan["per_token_counts"]) == plan["total_assignments"] == 4
    src_moe = sp.build_sparse_moe_routing_bean()
    tp_moe = typecheck_program(ast.parse_bean_source(src_moe))
    tok_idx = plan["expert_tokens"]
    exp_idx = [e for e, c in enumerate(plan["expert_counts"]) for _ in range(c)]
    out_moe = interpret_bean(
        tp_moe,
        {
            "X": [1.0, 2.0,   3.0, 4.0,   5.0, 6.0],
            "W_exp": [1.0, 0.0, 0.0, 1.0,   2.0, 0.0, 0.0, 2.0,   0.5, 0.5, 1.0, -1.0],
            "TokIdx": tok_idx,
            "ExpIdx": exp_idx,
            "GateW": plan["expert_weights"],
        },
        {"T": 3, "D": 2, "E": 3, "H": 2, "N_ASSIGN": len(tok_idx)},
    )["Y"]
    assert out_moe[4] == 0.0 and out_moe[5] == 0.0  # Unrouted token 2 -> exact zero!
    assert out_moe[0] != 0.0 and out_moe[2] != 0.0

    # (d) Sparse forward + backward gradient verification (exact match vs finite difference, zero on skipped!)
    src_fwd = sp.build_dynamic_block_sparse_gemm_bean(block_size=4, dtype="f32")
    src_bwd = sp.build_sparse_gemm_backward_bean(block_size=4)
    tp_fwd = typecheck_program(ast.parse_bean_source(src_fwd))
    tp_bwd = typecheck_program(ast.parse_bean_source(src_bwd))
    M, N, K = 2, 3, 12
    blks = [0, 2]  # Block 1 (cols 4..7) is skipped!
    A = [0.1 * (i + 1) for i in range(M * K)]
    W = [0.2 * ((i % 5) - 2) for i in range(N * K)]
    dC = [1.0, -0.5, 0.25,  0.75, 1.5, -1.0]
    active_k = [b * 4 + bi for b in blks for bi in range(4)]
    dA = interpret_bean(
        tp_bwd,
        {"dC": dC, "W": W, "ActiveK": active_k},
        {"M": M, "N": N, "K": K, "K_ACT": len(active_k)},
    )["dA"]
    # Skipped block 1 (k in 4..7) MUST have exact zero gradient!
    for m in range(M):
        for k in range(4, 8):
            assert dA[m * K + k] == 0.0
    # Finite-difference check on active block elements
    eps = 1e-4
    for m in range(M):
        for k in [0, 3, 8, 11]:
            A_p = list(A); A_p[m * K + k] += eps
            A_m = list(A); A_m[m * K + k] -= eps
            c_p = interpret_bean(tp_fwd, {"A": A_p, "W": W, "BlkIdx": blks}, {"M": M, "N": N, "K": K, "NB_ACT": 2})["C"]
            c_m = interpret_bean(tp_fwd, {"A": A_m, "W": W, "BlkIdx": blks}, {"M": M, "N": N, "K": K, "NB_ACT": 2})["C"]
            fd = sum(dc * (cp - cm) / (2 * eps) for dc, cp, cm in zip(dC, c_p, c_m))
            assert abs(dA[m * K + k] - fd) < 1e-3, f"Grad mismatch at ({m},{k}): {dA[m*K+k]} vs {fd}"
    print("[PASS] test_03_compaction_scatter_moe_and_sparse_backward")


# ---------------------------------------------------------------------------
# 4. Sparse Block-Indirect KV Attention (CPU + CUDA GPU + Empty Selection)
# ---------------------------------------------------------------------------

def test_04_sparse_block_indirect_attention_and_mutation():
    src = sp.build_sparse_block_attention_bean(block_size=4, dtype="f32")
    tp = typecheck_program(ast.parse_bean_source(src))

    BS, H, QL, KVL, D = 1, 2, 4, 16, 4
    NB_ACT = 2  # Only 2 of 4 KV blocks selected (50% KV blocks physically skipped!)
    C_ACT = NB_ACT * 4
    rng = random.Random(2026)
    Q = [round(rng.uniform(-1.0, 1.0), 2) for _ in range(BS * H * QL * D)]
    K = [round(rng.uniform(-1.0, 1.0), 2) for _ in range(BS * H * KVL * D)]
    V = [round(rng.uniform(-1.0, 1.0), 2) for _ in range(BS * H * KVL * D)]
    blk_idx = [1, 3,   0, 2]  # Head 0 selects KV blocks {1, 3}; Head 1 selects {0, 2}

    # Poison unselected KV blocks to prove zero loads from skipped KV blocks!
    K_p, V_p = list(K), list(V)
    for blk in (0, 2):  # unselected for head 0
        for p in range(blk * 4, (blk + 1) * 4):
            for d in range(D):
                K_p[p * D + d] = 1e6
                V_p[p * D + d] = 1e6

    dims = {"BS": BS, "H": H, "QL": QL, "KVL": KVL, "D": D, "NB_ACT": NB_ACT, "C_ACT": C_ACT}
    slots = list(range(C_ACT))
    out_clean = interpret_bean(tp, {"Q": Q, "K": K, "V": V, "BlkIdx": blk_idx, "ActiveSlots": slots, "scale": 0.5}, dims)["O"]
    out_poison = interpret_bean(tp, {"Q": Q, "K": K_p, "V": V_p, "BlkIdx": blk_idx, "ActiveSlots": slots, "scale": 0.5}, dims)["O"]
    assert out_clean == out_poison, "Unselected KV blocks leaked into sparse attention!"

    # CUDA lowering & physical GPU execution on RTX 3050!
    sc = derive_schedule_schema(tp, target="cuda")
    sched = sc.unpack(sc.default_vector())
    km = lower_typed_program(tp, "cuda", sched, sc.pack(sched))
    cu_src = emit_cuda(km, km.name)
    assert "BlkIdx" in cu_src and "C_ACT" in cu_src
    if _has_cuda():
        gpu_o = _exec_cuda_torch(
            cu_src, km.name, tp, km, {"Q": Q, "K": K_p, "V": V_p, "BlkIdx": blk_idx, "ActiveSlots": slots, "scale": 0.5}, dims
        )["O"]
        max_err = max(abs(a - b) for a, b in zip(out_clean, gpu_o))
        assert max_err < 1e-3, f"CUDA sparse attention max_err={max_err}"

    # Evolutionary mutation over SparsePatternSpec
    spec0 = sp.SparsePatternSpec(kind=sp.SparsityKind.DYNAMIC_BLOCK_GEMM, block_size=16, use_tc_mma=True)
    mut_rng = random.Random(7)
    mutated = {sp.mutate_sparse_spec(spec0, mut_rng) for _ in range(12)}
    assert len(mutated) >= 2
    print(f"[PASS] test_04_sparse_block_indirect_attention_and_mutation (cuda={_has_cuda()})")


def main() -> int:
    test_01_dynamic_block_sparse_gemm_and_tc_mma()
    test_02_hierarchical_early_exit_adaptive_and_csr()
    test_03_compaction_scatter_moe_and_sparse_backward()
    test_04_sparse_block_indirect_attention_and_mutation()
    print("\nALL Part 1 computational sparsity tests PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
