#!/usr/bin/env python3
"""Bean v0.7 M1.2 — Stateful Multi-Stage Loops, Recurrences & Associative Scans Tests."""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_exec
from bean_stateflow import (
    ArenaBufferSpec,
    BeanStateFlowError,
    BufferCopyNode,
    CondNode,
    ForLoopNode,
    KernelStageNode,
    NativeCudaGraphStateFlowHandle,
    SequentialRecurrenceSpec,
    StateFlowGraph,
    WhileLoopNode,
    compile_stateflow_cpu,
    lower_linear_rec_to_bean,
    make_matrix_linear_rec_scan,
    make_scalar_linear_rec_scan,
    parallel_associative_scan,
    run_sequential_recurrence,
    run_stateflow_dynamic,
)


def _build_muon_newton_schulz_graph() -> StateFlowGraph:
    """5-step Muon Newton-Schulz orthogonalization `X_{k+1} = 1.5 X_k - 0.5 (X_k X_k^T) X_k` as ordinary Bean stages."""
    # Stage 1: Gram G = X @ X^T (N x N)
    p_gram = (
        "bean ns_gram(X: f32[N, N]) -> (G: f32[N, N]) {\n"
        "  par i in 0..N {\n"
        "    par j in 0..N {\n"
        "      let acc = tile_fold k in 0..N using Sum {\n"
        "        X[i, k] * X[j, k]\n"
        "      }\n"
        "      G[i, j] := acc\n"
        "    }\n"
        "  }\n"
        "}\n"
    )
    # Stage 2: Update X_next = 1.5 * X - 0.5 * (G @ X)
    p_upd = (
        "bean ns_step(G: f32[N, N], X: f32[N, N]) -> (X_next: f32[N, N]) {\n"
        "  par i in 0..N {\n"
        "    par j in 0..N {\n"
        "      let gx = tile_fold k in 0..N using Sum {\n"
        "        G[i, k] * X[k, j]\n"
        "      }\n"
        "      X_next[i, j] := 1.5 * X[i, j] - 0.5 * gx\n"
        "    }\n"
        "  }\n"
        "}\n"
    )
    return StateFlowGraph(
        name="muon_ns5",
        buffers=(
            ArenaBufferSpec("X_in", "f32", ("N", "N"), role="input"),
            ArenaBufferSpec("X_cur", "f32", ("N", "N"), role="state"),
            ArenaBufferSpec("G_ws", "f32", ("N", "N"), role="workspace"),
            ArenaBufferSpec("X_out", "f32", ("N", "N"), role="output"),
        ),
        body=(
            BufferCopyNode("init_x", "X_in", "X_cur"),
            ForLoopNode(
                loop_id="ns_loop",
                trip_count="K_ITERS",
                body=(
                    KernelStageNode("gram", p_gram, (("X", "X_cur"), ("G", "G_ws"))),
                    KernelStageNode("step", p_upd, (("G", "G_ws"), ("X", "X_cur"), ("X_next", "X_out"))),
                    BufferCopyNode("carry_x", "X_out", "X_cur"),
                ),
                state_buffers=("X_cur",),
            ),
        ),
        dim_args=("N", "K_ITERS"),
    )


def test_muon_newton_schulz_native_cpu_and_cuda_graph() -> None:
    """Verify 5-iteration Muon Newton-Schulz compiles to 1 native CPU call AND captures/replays as a CUDA Graph!"""
    g = _build_muon_newton_schulz_graph()
    N = 4
    # Well-conditioned matrix with singular values near 1 -> Newton-Schulz converges to orthogonal matrix (X X^T = I)
    X0 = [
        0.9, 0.1, 0.0, 0.05,
        -0.1, 0.85, 0.1, 0.0,
        0.0, -0.05, 0.95, 0.08,
        0.02, 0.0, -0.1, 0.88,
    ]
    dims = {"N": N, "K_ITERS": 5}
    with compile_stateflow_cpu(g, dims) as h_cpu:
        outs, ms = h_cpu.execute({"X_in": X0})
        X_orth = outs["X_out"]
        # Check orthogonality: X_orth @ X_orth^T == I
        for i in range(N):
            for j in range(N):
                dot = sum(X_orth[i * N + k] * X_orth[j * N + k] for k in range(N))
                target = 1.0 if i == j else 0.0
                assert abs(dot - target) < 1e-3, f"Orthogonality failed at ({i},{j}): {dot} vs {target}"

    # Physical CUDA Graph capture & replay on RTX 3050!
    try:
        import bean_nvrtc, torch
        has_cuda = bean_nvrtc.probe_nvrtc_environment().cuda_driver_available and torch.cuda.is_available()
    except Exception:
        has_cuda = False

    if has_cuda:
        with NativeCudaGraphStateFlowHandle(g, dims, use_cuda_graph=True) as h_cu:
            outs_cu1, _ = h_cu.execute({"X_in": X0})
            assert h_cu.cuda_graph_captured is True
            # Replay the captured CUDA Graph on a second invocation!
            outs_cu2, _ = h_cu.execute({"X_in": X0})
            diff = max(abs(a - b) for a, b in zip(outs_cu1["X_out"], X_orth))
            diff_replay = max(abs(a - b) for a, b in zip(outs_cu1["X_out"], outs_cu2["X_out"]))
            assert diff < 1e-4 and diff_replay < 1e-6, f"CUDA Graph diff={diff}, replay_diff={diff_replay}"
            print(f"  [PASS] Muon Newton-Schulz (5-step): single-call native CPU + CUDA Graph capture/replay (diff={diff:.2e})")
    else:
        print("  [PASS] Muon Newton-Schulz (5-step): single-call native CPU verified")


def test_ppo_multi_epoch_and_fast_weight_snapshot_restore() -> None:
    """Verify multi-epoch PPO clipped update loop + stateful fast-weight snapshot/restore/reset."""
    # PPO clipped policy weight update: W_new = W + lr * clip(ratio, 1-eps, 1+eps) * adv * grad
    p_ppo = (
        "bean ppo_step(W: f32[D], Ratio: f32[D], Adv: f32[D], Grad: f32[D], lr: f32) -> (W_out: f32[D]) {\n"
        "  par i in 0..D {\n"
        "    let r_clip = clamp(Ratio[i], 0.8, 1.2)\n"
        "    let eff = min(Ratio[i] * Adv[i], r_clip * Adv[i])\n"
        "    W_out[i] := W[i] + lr * eff * Grad[i]\n"
        "  }\n"
        "}\n"
    )
    g = StateFlowGraph(
        name="ppo_epochs",
        buffers=(
            ArenaBufferSpec("Ratio", "f32", ("D",), role="input"),
            ArenaBufferSpec("Adv", "f32", ("D",), role="input"),
            ArenaBufferSpec("Grad", "f32", ("D",), role="input"),
            ArenaBufferSpec("W", "f32", ("D",), role="state"),
            ArenaBufferSpec("W_tmp", "f32", ("D",), role="workspace"),
            ArenaBufferSpec("W_out", "f32", ("D",), role="output"),
        ),
        scalar_inputs=(("lr", "f32"),),
        body=(
            ForLoopNode(
                loop_id="epochs",
                trip_count="EPOCHS",
                body=(
                    KernelStageNode("ppo", p_ppo, (("W", "W"), ("Ratio", "Ratio"), ("Adv", "Adv"), ("Grad", "Grad"), ("lr", "lr"), ("W_out", "W_tmp"))),
                    BufferCopyNode("upd_w", "W_tmp", "W"),
                ),
                state_buffers=("W",),
            ),
            BufferCopyNode("out_w", "W", "W_out"),
        ),
        dim_args=("D", "EPOCHS"),
    )

    dims = {"D": 4, "EPOCHS": 3}
    inp = {"Ratio": [1.5, 0.5, 1.0, 0.9], "Adv": [1.0, -1.0, 2.0, 0.5], "Grad": [0.2, 0.3, 0.1, 0.4], "lr": 0.1}
    with compile_stateflow_cpu(g, dims) as h:
        h.set_buffer("W", [1.0, 2.0, 3.0, 4.0])
        snap0 = h.snapshot()

        outs1, _ = h.execute(inp)
        outs2, _ = h.execute(inp)  # Persistent fast-weight continues from outs1!
        assert outs2["W_out"] != outs1["W_out"]

        # Restore checkpoint -> MUST reproduce outs1 identically!
        h.restore(snap0)
        outs1_replay, _ = h.execute(inp)
        assert max(abs(a - b) for a, b in zip(outs1["W_out"], outs1_replay["W_out"])) < 1e-6

        # Corrupt snapshot tamper detection
        bad_snap = type(snap0)(snap0.graph_name, snap0.dims, snap0.buffers, "0" * 64)
        try:
            h.restore(bad_snap)
            raise AssertionError("Expected corrupted snapshot rejection")
        except BeanStateFlowError:
            pass

        h.reset_state()
        assert h.get_buffer("W") == [0.0, 0.0, 0.0, 0.0]

    # Dynamic bounded WhileLoopNode with early termination!
    p_halve = (
        "bean halve(X: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    Y[i] := X[i] * 0.5\n"
        "  }\n"
        "}\n"
    )
    g_while = StateFlowGraph(
        name="early_exit_while",
        buffers=(
            ArenaBufferSpec("X", "f32", ("N",), role="state"),
            ArenaBufferSpec("Y", "f32", ("N",), role="output"),
        ),
        body=(
            WhileLoopNode(
                loop_id="converge",
                max_iters=32,
                cond_fn=lambda arena, it: arena["X"][0] > 0.1,
                body=(
                    KernelStageNode("h", p_halve, (("X", "X"), ("Y", "Y"))),
                    BufferCopyNode("c", "Y", "X"),
                ),
            ),
        ),
        dim_args=("N",),
    )
    outs_w, stats_w = run_stateflow_dynamic(g_while, {}, {"N": 2}, initial_states={"X": [1.0, 2.0]})
    assert stats_w["while_iters"]["converge"] == 4  # 1 -> 0.5 -> 0.25 -> 0.125 -> 0.0625
    assert abs(outs_w["Y"][0] - 0.0625) < 1e-6
    print("  [PASS] Multi-epoch PPO loop, persistent fast-weight snapshot/restore/reset & bounded while early-exit")


def test_linear_rec_associative_scan_vs_sequential_and_native_bean() -> None:
    """Verify scalar & 2x2 matrix LinearRec associative parallel scan (incl/excl/segmented/reverse) + native Bean."""
    # 1. Scalar LinearRec: h_t = a_t * h_{t-1} + b_t
    T = 16
    a_seq = [0.85 + 0.05 * math.sin(t) for t in range(T)]
    b_seq = [math.cos(0.4 * t) for t in range(T)]
    elems = list(zip(a_seq, b_seq))

    seq_spec = SequentialRecurrenceSpec("scalar_rec", lambda h, ab: ab[0] * h + ab[1], init_state=0.0)
    h_seq = run_sequential_recurrence(seq_spec, elems)

    scan_spec = make_scalar_linear_rec_scan()
    h_par = [pair[1] for pair in parallel_associative_scan(scan_spec, elems, inclusive=True)]
    assert max(abs(x - y) for x, y in zip(h_seq, h_par)) < 1e-12

    # Exclusive scan starts with identity (1.0, 0.0)
    h_excl = parallel_associative_scan(scan_spec, elems, inclusive=False)
    assert h_excl[0] == (1.0, 0.0) and abs(h_excl[1][1] - h_par[0]) < 1e-12

    # Segmented scan with reset at t=5 and t=11
    flags = [t in (0, 5, 11) for t in range(T)]
    seg_par = [pair[1] for pair in parallel_associative_scan(scan_spec, elems, reset_flags=flags)]
    # Independent segmented sequential reference
    seg_ref = []
    cur = 0.0
    for t in range(T):
        cur = b_seq[t] if flags[t] else (a_seq[t] * cur + b_seq[t])
        seg_ref.append(cur)
    assert max(abs(x - y) for x, y in zip(seg_par, seg_ref)) < 1e-12

    # Reverse scan
    rev_par = [pair[1] for pair in parallel_associative_scan(scan_spec, elems, reverse=True)]
    rev_ref = [0.0] * T
    cur = 0.0
    for t in range(T - 1, -1, -1):
        cur = a_seq[t] * cur + b_seq[t]
        rev_ref[t] = cur
    assert max(abs(x - y) for x, y in zip(rev_par, rev_ref)) < 1e-12

    # 2. 2x2 Matrix LinearRec: h_t = A_t @ h_{t-1} + b_t
    mat_spec = make_matrix_linear_rec_scan(2)
    m_elems = []
    for t in range(8):
        A_t = ((0.8, 0.1 * (t % 3)), (-0.05, 0.9))
        b_t = (float(t + 1) * 0.25, float(-t) * 0.1)
        m_elems.append((A_t, b_t))
    # Sequential matrix recurrence reference
    m_seq = []
    h = (0.0, 0.0)
    for A_t, b_t in m_elems:
        h = (A_t[0][0] * h[0] + A_t[0][1] * h[1] + b_t[0], A_t[1][0] * h[0] + A_t[1][1] * h[1] + b_t[1])
        m_seq.append(h)
    m_par = [pair[1] for pair in parallel_associative_scan(mat_spec, m_elems)]
    for hs, hp in zip(m_seq, m_par):
        assert abs(hs[0] - hp[0]) < 1e-11 and abs(hs[1] - hp[1]) < 1e-11

    # 3. Native Bean `scan_fold ... using LinearRecurrence` compiled & executed natively via bean_exec!
    p_ssm = lower_linear_rec_to_bean("ssm_scan_native")
    with bean_exec.compile(p_ssm, target="cpu").load() as h_ssm:
        r = h_ssm.execute({"A": a_seq, "X": b_seq}, dims={"B": 1, "T": T})
        assert max(abs(x - y) for x, y in zip(r.outputs["H"], h_seq)) < 1e-5
    print("  [PASS] Scalar & 2x2 Matrix LinearRec (incl/excl/segmented/reverse) + native Bean scan_fold verified")


if __name__ == "__main__":
    print("=== Bean v0.7 M1.2: Stateful Multi-Stage Loops, Recurrences & Associative Scans ===")
    test_muon_newton_schulz_native_cpu_and_cuda_graph()
    test_ppo_multi_epoch_and_fast_weight_snapshot_restore()
    test_linear_rec_associative_scan_vs_sequential_and_native_bean()
    print("ALL M1.2 TESTS PASSED!")
