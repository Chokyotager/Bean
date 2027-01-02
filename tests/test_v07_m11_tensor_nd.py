#!/usr/bin/env python3
"""Bean v0.7 M1.1 — Generalised N-D Tensor Algebra, Einsum & N-D Gather/Scatter Tests."""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_exec
from bean_tensor import (
    BeanTensorError,
    LayoutContract,
    StridedTensor,
    einsum_vjp_equations,
    einsum_vjp_reference,
    eval_einsum_reference,
    lower_einsum_to_bean,
    lower_embedding_gather_to_bean,
    lower_scatter_add_to_bean,
    nd_gather,
    nd_gather_backward,
    nd_scatter_add,
    nd_scatter_reduce,
    nd_scatter_set,
    nd_scatter_set_backward,
    parse_einsum_equation,
    segmented_ragged_reduce,
)


def _make_tensor(shape, seed: int = 1) -> StridedTensor:
    lc = LayoutContract.row_major(shape)
    vals = [math.sin(0.37 * (i + 1) + 0.19 * seed) for i in range(lc.numel)]
    return StridedTensor(vals, lc)


def test_4d_attention_and_moe_einsum_native_cpu_and_cuda() -> None:
    """Verify flagship 3D/4D einsums lower to native BeanPrograms and execute identically on CPU + CUDA."""
    # 1. Attention QK^T: einsum("bhtd,bhsd->bhts", Q, K)
    B, H, T, S, D = 2, 3, 5, 7, 4
    Q = _make_tensor((B, H, T, D), seed=1)
    K = _make_tensor((B, H, S, D), seed=2)
    ref_qk = eval_einsum_reference("bhtd,bhsd->bhts", Q, K)

    p_qk, dmap = lower_einsum_to_bean("attn_qk", "bhtd,bhsd->bhts", operand_names=("Q", "K"), output_name="Scores")
    dims_qk = {dmap["b"]: B, dmap["h"]: H, dmap["t"]: T, dmap["s"]: S, dmap["d"]: D}
    with bean_exec.compile(p_qk, target="cpu").load() as h_cpu:
        r_cpu = h_cpu.execute({"Q": Q.data, "K": K.data}, dims=dims_qk)
        err_cpu = max(abs(a - b) for a, b in zip(r_cpu.outputs["Scores"], ref_qk.data))
        assert err_cpu < 1e-4, f"QK CPU err={err_cpu}"

    # Verify against physical CUDA when available
    try:
        import bean_nvrtc, torch
        has_cuda = bean_nvrtc.probe_nvrtc_environment().cuda_driver_available and torch.cuda.is_available()
    except Exception:
        has_cuda = False
    if has_cuda:
        with bean_exec.compile(p_qk, target="cuda").load() as h_cu:
            r_cu = h_cu.execute({"Q": Q.data, "K": K.data}, dims=dims_qk)
            err_cu = max(abs(a - b) for a, b in zip(r_cu.outputs["Scores"], ref_qk.data))
            assert err_cu < 1e-4, f"QK CUDA err={err_cu}"

    # 2. Attention PV: einsum("bhts,bhsd->bhtd", P, V)
    P = _make_tensor((B, H, T, S), seed=3)
    V = _make_tensor((B, H, S, D), seed=4)
    ref_pv = eval_einsum_reference("bhts,bhsd->bhtd", P, V)
    p_pv, dmap_pv = lower_einsum_to_bean("attn_pv", "bhts,bhsd->bhtd", operand_names=("P", "V"), output_name="O")
    dims_pv = {dmap_pv["b"]: B, dmap_pv["h"]: H, dmap_pv["t"]: T, dmap_pv["s"]: S, dmap_pv["d"]: D}
    with bean_exec.compile(p_pv, target="cpu").load() as h_pv:
        r_pv = h_pv.execute({"P": P.data, "V": V.data}, dims=dims_pv)
        assert max(abs(a - b) for a, b in zip(r_pv.outputs["O"], ref_pv.data)) < 1e-4

    # 3. Batched MoE contraction: einsum("bd,bkde->bke", X, W)
    B2, K2, D2, E2 = 3, 2, 5, 4
    X = _make_tensor((B2, D2), seed=5)
    W = _make_tensor((B2, K2, D2, E2), seed=6)
    ref_moe = eval_einsum_reference("bd,bkde->bke", X, W)
    p_moe, dmap_m = lower_einsum_to_bean("moe_proj", "bd,bkde->bke", operand_names=("X", "W"), output_name="Out")
    dims_m = {dmap_m["b"]: B2, dmap_m["k"]: K2, dmap_m["d"]: D2, dmap_m["e"]: E2}
    with bean_exec.compile(p_moe, target="cpu").load() as h_m:
        r_m = h_m.execute({"X": X.data, "W": W.data}, dims=dims_m)
        assert max(abs(a - b) for a, b in zip(r_m.outputs["Out"], ref_moe.data)) < 1e-4

    # 4. Multi-contraction (2 contracted axes: c, d): einsum("abcd,cdef->abef", A, B)
    A4 = _make_tensor((2, 3, 2, 3), seed=7)
    B4 = _make_tensor((2, 3, 2, 2), seed=8)
    ref_mc = eval_einsum_reference("abcd,cdef->abef", A4, B4)
    p_mc, dmap_mc = lower_einsum_to_bean("multi_cont", "abcd,cdef->abef", operand_names=("A", "B"), output_name="C")
    dims_mc = {dmap_mc["a"]: 2, dmap_mc["b"]: 3, dmap_mc["c"]: 2, dmap_mc["d"]: 3, dmap_mc["e"]: 2, dmap_mc["f"]: 2}
    with bean_exec.compile(p_mc, target="cpu").load() as h_mc:
        r_mc = h_mc.execute({"A": A4.data, "B": B4.data}, dims=dims_mc)
        assert max(abs(a - b) for a, b in zip(r_mc.outputs["C"], ref_mc.data)) < 1e-4

    print(f"  [PASS] 3D/4D/multi-contract einsums native CPU{' + CUDA' if has_cuda else ''} verified")


def test_einsum_vjp_broadcast_diagonal_views_and_empty() -> None:
    """Verify einsum VJP (against finite diffs), strided views, broadcasting, diagonals, and empty tensors."""
    # Analytical VJP for 4D QK^T verified against central finite differences!
    B, H, T, S, D = 1, 2, 3, 2, 3
    Q = _make_tensor((B, H, T, D), seed=11)
    K = _make_tensor((B, H, S, D), seed=12)
    dY = _make_tensor((B, H, T, S), seed=13)
    eqs = einsum_vjp_equations("bhtd,bhsd->bhts")
    assert eqs == ["bhts,bhsd->bhtd", "bhts,bhtd->bhsd"]

    dQ, dK = einsum_vjp_reference("bhtd,bhsd->bhts", dY, Q, K)
    # Also verify lowering the VJP equation directly to native BeanProgram!
    p_dq, dm_dq = lower_einsum_to_bean("vjp_dq", eqs[0], operand_names=("dY", "K"), output_name="dQ")
    with bean_exec.compile(p_dq, target="cpu").load() as h:
        r_dq = h.execute({"dY": dY.data, "K": K.data}, dims={dm_dq["b"]: B, dm_dq["h"]: H, dm_dq["t"]: T, dm_dq["s"]: S, dm_dq["d"]: D})
        assert max(abs(a - b) for a, b in zip(r_dq.outputs["dQ"], dQ.data)) < 1e-4

    # Finite-difference check on Q
    eps = 1e-5
    for idx in range(len(Q.data)):
        qp = StridedTensor(list(Q.data), Q.layout)
        qm = StridedTensor(list(Q.data), Q.layout)
        qp.data[idx] += eps
        qm.data[idx] -= eps
        fp = sum(a * b for a, b in zip(eval_einsum_reference("bhtd,bhsd->bhts", qp, K).data, dY.data))
        fm = sum(a * b for a, b in zip(eval_einsum_reference("bhtd,bhsd->bhts", qm, K).data, dY.data))
        fd = (fp - fm) / (2.0 * eps)
        assert abs(fd - dQ.data[idx]) < 1e-4, f"FD mismatch at {idx}: {fd} vs {dQ.data[idx]}"

    # Diagonal extraction, trace, broadcasting, noncontiguous strided/permuted/sliced views
    M3 = StridedTensor.from_flat([1, 2, 3, 4, 5, 6, 7, 8, 9], (3, 3))
    diag = eval_einsum_reference("ii->i", M3)
    assert diag.data == [1.0, 5.0, 9.0]
    tr = eval_einsum_reference("ii->", M3)
    assert tr.data == [15.0]

    # Noncontiguous transposed & sliced view
    Mt = M3.transpose(0, 1)
    assert not Mt.layout.contiguous
    assert Mt.get((0, 1)) == 4.0 and Mt.get((1, 0)) == 2.0
    Ms = M3.slice_view([slice(0, 3, 2), slice(1, 3, 1)])
    assert Ms.shape == (2, 2) and Ms.to_contiguous_flat() == [2.0, 3.0, 8.0, 9.0]

    # Broadcasting (singleton axis)
    A_b = StridedTensor.from_flat([1.0, 2.0, 3.0], (1, 3))
    B_b = StridedTensor.from_flat([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], (2, 3))
    C_b = eval_einsum_reference("ij,ij->ij", A_b, B_b)
    assert C_b.shape == (2, 3) and C_b.data == [10.0, 40.0, 90.0, 40.0, 100.0, 180.0]

    # Empty tensor (K=0 contraction => zero output)
    E1 = StridedTensor([], LayoutContract.row_major((2, 0)))
    E2 = StridedTensor([], LayoutContract.row_major((0, 3)))
    E_out = eval_einsum_reference("ik,kj->ij", E1, E2)
    assert E_out.shape == (2, 3) and E_out.data == [0.0] * 6
    print("  [PASS] Einsum VJP (FD + native), diagonal/trace, noncontiguous views, broadcasting, empty tensors")


def test_nd_gather_scatter_and_segmented_reduce() -> None:
    """Verify N-D gather + repeated-index gather backward, scatter_add/set/reduce, ambiguity rejection, and native lowering."""
    table = StridedTensor.from_flat([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], (4, 2))
    # Repeated indices [2, 0, 2, 1]
    idx = [2, 0, 2, 1]
    gathered = nd_gather(table, idx, axis=0)
    assert gathered.shape == (4, 2)
    assert gathered.data == [5.0, 6.0, 1.0, 2.0, 5.0, 6.0, 3.0, 4.0]

    # Backward MUST accumulate gradients for repeated index 2!
    g_out = StridedTensor.from_flat([10.0, 1.0, 20.0, 2.0, 30.0, 3.0, 40.0, 4.0], (4, 2))
    g_tab = nd_gather_backward(g_out, (4, 2), idx, axis=0)
    # Row 0: [20, 2], Row 1: [40, 4], Row 2: [10+30, 1+3] = [40, 4], Row 3: [0, 0]
    assert g_tab.data == [20.0, 2.0, 40.0, 4.0, 40.0, 4.0, 0.0, 0.0]

    # Native BeanProgram lowering & CPU execution of embedding gather + scatter_add!
    p_g = lower_embedding_gather_to_bean("emb_g")
    with bean_exec.compile(p_g, target="cpu").load() as hg:
        rg = hg.execute({"Table": table.data, "Idx": idx}, dims={"V": 4, "D": 2, "B": 4})
        assert rg.outputs["Y"] == gathered.data

    p_sa = lower_scatter_add_to_bean("emb_sa")
    with bean_exec.compile(p_sa, target="cpu").load() as hsa:
        rsa = hsa.execute({"dY": g_out.data, "Idx": idx}, dims={"V": 4, "D": 2, "B": 4})
        assert rsa.outputs["dTable"] == g_tab.data

    # Batched 2D indices + masked OOB gather
    g2d = nd_gather(table, [[0, 3], [99, 1]], axis=0, oob_mode="zero", mask=[True, True, False, True])
    assert g2d.shape == (2, 2, 2)
    assert g2d.get((1, 0, 0)) == 0.0 and g2d.get((0, 1, 1)) == 8.0

    # scatter_set MUST reject duplicate indices under default conflict_mode='reject_ambiguous'
    upd = StridedTensor.from_flat([1.0, 2.0, 3.0, 4.0], (2, 2))
    try:
        nd_scatter_set((3, 2), [1, 1], upd, conflict_mode="reject_ambiguous")
        raise AssertionError("Expected BeanTensorError on ambiguous duplicate scatter_set")
    except BeanTensorError:
        pass

    # Deterministic last-write-wins scatter_set + exact backward
    ss_out, wmap = nd_scatter_set((3, 2), [1, 1], upd, conflict_mode="deterministic")
    assert ss_out.data == [0.0, 0.0, 3.0, 4.0, 0.0, 0.0]
    g_upd = nd_scatter_set_backward(StridedTensor.from_flat([9.0] * 6, (3, 2)), (2, 2), wmap)
    assert g_upd.data == [0.0, 0.0, 9.0, 9.0]  # Only winning write (pos 1) gets gradient!

    # scatter_reduce max
    sr_max = nd_scatter_reduce((3, 2), [1, 1], StridedTensor.from_flat([5.0, 1.0, 2.0, 8.0], (2, 2)), reduce_op="max")
    assert sr_max.data == [0.0, 0.0, 5.0, 8.0, 0.0, 0.0]

    # Segmented / ragged reduction including empty segment
    seg = segmented_ragged_reduce([1.0, 2.0, 10.0, 20.0, 30.0], [0, 2, 2, 5], op="sum")
    assert seg == [3.0, 0.0, 60.0]
    print("  [PASS] N-D gather/backward, native embedding gather & scatter_add, scatter_set ambiguity rejection, ragged reduce")


if __name__ == "__main__":
    print("=== Bean v0.7 M1.1: Generalised N-D Tensor Algebra & Indexing ===")
    test_4d_attention_and_moe_einsum_native_cpu_and_cuda()
    test_einsum_vjp_broadcast_diagonal_views_and_empty()
    test_nd_gather_scatter_and_segmented_reduce()
    print("ALL M1.1 TESTS PASSED!")
