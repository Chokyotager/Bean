#!/usr/bin/env python3
"""Bean v0.7 M7.1 — Unified Native Execution (`bean_cpu_runner`, `bean_exec`) & Structured `LaunchMeta`."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_kir import LaunchMeta
from bean_launch import (
    CUDA_LAUNCH_LIMITS,
    LaunchResolutionError,
    SymBinOp,
    SymConst,
    SymVar,
    eval_sym_expr,
    parse_sym_expr,
)
from bean_cpu_runner import (
    CpuCompileOptions,
    CpuExecutionError,
    CpuRunnerEngine,
    probe_cpu_environment,
)
import bean_exec


def test_structured_launch_meta_and_adversarial_checks() -> None:
    """Validate typed SymExpr parsing, overflow detection, hardware limit checks, and zero-eval safety."""
    e = parse_sym_expr("cdiv(M * H, 64) + min(N, max(1, K // 16))")
    val = eval_sym_expr(e, {"M": 100, "H": 4, "N": 10, "K": 48})
    # cdiv(400, 64) = 7; max(1, 3) = 3; min(10, 3) = 3 -> 10
    assert val == 10, f"Expected 10, got {val}"

    # Round-trip serialization
    d = e.to_dict()
    assert parse_sym_expr(e.format()).format() == e.format()
    assert SymBinOp.from_dict(d) == e

    # LaunchMeta resolution on symbolic grid, block, and shared memory
    lm = LaunchMeta(
        target="cuda",
        grid_expr=("(M + 63) / 64", "H", "B"),
        block_dims=(128, 1, 1),
        dynamic_smem_bytes=4096,
        threads_per_cta=128,
        uses_atomic=False,
        smem_expr="4096 + K * 4",
        workspace_bytes_expr="M * 4",
    )
    assert lm.resolve_grid({"M": 130, "H": 8, "B": 2}) == (3, 8, 2)
    assert lm.resolve_block({"M": 130}) == (128, 1, 1)
    assert lm.resolve_shared_memory({"K": 256}) == 5120
    assert lm.resolve_workspace_bytes({"M": 130}) == 520
    assert set(lm.free_dims()) == {"B", "H", "K", "M"}

    # Adversarial 1: missing dimension
    try:
        lm.resolve_grid({"M": 64, "H": 4})
        raise AssertionError("Expected LaunchResolutionError on missing dim B")
    except LaunchResolutionError as exc:
        assert "B" in str(exc)

    # Adversarial 2: hardware grid.z > 65535 limit on CUDA
    try:
        lm.resolve_grid({"M": 64, "H": 4, "B": 70000})
        raise AssertionError("Expected LaunchResolutionError on CUDA grid.z > 65535")
    except LaunchResolutionError:
        pass

    # Adversarial 3: signed 64-bit overflow
    try:
        eval_sym_expr("A * B", {"A": 1 << 40, "B": 1 << 40})
        raise AssertionError("Expected overflow LaunchResolutionError")
    except LaunchResolutionError as exc:
        assert "overflow" in str(exc).lower()

    # Adversarial 4: divide by zero
    try:
        eval_sym_expr("M // K", {"M": 64, "K": 0})
        raise AssertionError("Expected divide-by-zero LaunchResolutionError")
    except LaunchResolutionError:
        pass

    # Adversarial 5: Python injection attempt (must fail cleanly without eval)
    for bad in ("__import__('os').system('echo hi')", "M; 1", "open('/etc/passwd')", "1 ** 999999"):
        try:
            parse_sym_expr(bad)
            raise AssertionError(f"Expected LaunchResolutionError for injection {bad!r}")
        except LaunchResolutionError:
            pass

    # Adversarial 6: excessive shared memory
    try:
        lm.resolve_shared_memory({"K": 100000}, limits=CUDA_LAUNCH_LIMITS)
        raise AssertionError("Expected shared memory limit violation")
    except LaunchResolutionError:
        pass

    print("  [PASS] Structured LaunchMeta & SymExpr validation (overflow, limits, no-eval)")


def test_stdlib_cpu_runner_lifecycle_cache_concurrency_and_state() -> None:
    """Verify stdlib-only bean_cpu_runner: symbolic shapes, caching, concurrency, persistent state, ABI checks."""
    env = probe_cpu_environment()
    assert env.available, f"g++/clang++ required: {env.detail}"

    prog_src = (
        "bean affine_relu(X: f32[M, N], alpha: f32, bias: f32[N]) -> (Y: f32[M, N]) {\n"
        "  par m in 0..M {\n"
        "    par n in 0..N {\n"
        "      let v = X[m, n] * alpha + bias[n]\n"
        "      Y[m, n] := max(v, 0.0)\n"
        "    }\n"
        "  }\n"
        "}\n"
    )

    with tempfile.TemporaryDirectory(prefix="bean_m71_cpu_") as td:
        eng = CpuRunnerEngine(cache_dir=td)
        # Cold compile
        cr1 = eng.compile(prog_src, options=CpuCompileOptions(openmp=True))
        assert not cr1.from_cache
        # Warm cache hit
        cr2 = eng.compile(prog_src, options=CpuCompileOptions(openmp=True))
        assert cr2.from_cache and cr2.artifact_key == cr1.artifact_key
        # Flag change -> cache miss (invalidation!)
        cr3 = eng.compile(prog_src, options=CpuCompileOptions(openmp=False, opt_level="-O2"))
        assert not cr3.from_cache and cr3.artifact_key != cr1.artifact_key

        # Execute one compiled artifact across multiple distinct symbolic shapes using pure Python lists!
        with eng.load(cr1) as h:
            for M, N in ((3, 5), (7, 4), (1, 1)):
                x = [float((i % 7) - 3) for i in range(M * N)]
                bias = [0.5 * (j + 1) for j in range(N)]
                alpha = 1.5
                res = h.execute({"X": x, "alpha": alpha, "bias": bias}, dims={"M": M, "N": N})
                expected = [max(x[m * N + n] * alpha + bias[n], 0.0) for m in range(M) for n in range(N)]
                assert len(res.outputs["Y"]) == M * N
                max_err = max(abs(a - b) for a, b in zip(res.outputs["Y"], expected))
                assert max_err < 1e-5, f"CPU mismatch max_err={max_err}"

            info = h.inspect()
            assert info.invocation_count == 3 and not info.released

            # ABI mismatch rejection
            try:
                h.execute({"X": [1.0, 2.0], "alpha": 1.0, "bias": [0.0, 0.0]}, dims={"M": 3, "N": 2})
                raise AssertionError("Expected CpuExecutionError on ABI size mismatch")
            except CpuExecutionError:
                pass

            # Missing dim rejection
            try:
                h.execute({"X": [1.0], "alpha": 1.0, "bias": [0.0]}, dims={"M": 1})
                raise AssertionError("Expected CpuExecutionError on missing dim N")
            except CpuExecutionError:
                pass

        # Use-after-release rejection
        assert h.released
        try:
            h.execute({"X": [1.0], "alpha": 1.0, "bias": [0.0]}, dims={"M": 1, "N": 1})
            raise AssertionError("Expected CpuExecutionError after release")
        except CpuExecutionError:
            pass

        # Concurrent compilation safety (4 threads compiling identical program simultaneously)
        eng2 = CpuRunnerEngine(cache_dir=Path(td) / "concurrent")
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(eng2.compile, prog_src) for _ in range(4)]
            crs = [f.result() for f in futs]
        assert len({c.artifact_key for c in crs}) == 1
        assert all(Path(c.so_path).is_file() for c in crs)

        # Persistent state handle execution
        state_src = (
            "bean running_accum(X: f32[N]) state (S: f32[N]) -> (Y: f32[N]) {\n"
            "  par i in 0..N {\n"
            "    let nxt = S[i] + X[i]\n"
            "    S[i] := nxt\n"
            "    Y[i] := nxt\n"
            "  }\n"
            "}\n"
        )
        cr_st = eng.compile(state_src)
        with eng.load(cr_st) as hs:
            hs.init_state({"N": 4}, initial_states={"S": [1.0, 2.0, 3.0, 4.0]})
            r1 = hs.execute({"X": [1.0, 1.0, 1.0, 1.0]}, dims={"N": 4}, use_persistent_state=True)
            assert r1.outputs["Y"] == [2.0, 3.0, 4.0, 5.0]
            r2 = hs.execute({"X": [10.0, 20.0, 30.0, 40.0]}, dims={"N": 4}, use_persistent_state=True)
            assert r2.outputs["Y"] == [12.0, 23.0, 34.0, 45.0]
            assert hs.get_state()["S"] == [12.0, 23.0, 34.0, 45.0]
            hs.reset_state()
            assert hs.get_state()["S"] == [0.0, 0.0, 0.0, 0.0]

    print("  [PASS] Stdlib-only bean_cpu_runner (cache, invalidation, concurrency, ABI, persistent state)")


def test_unified_bean_exec_cpu_and_cuda() -> None:
    """Verify unified bean_exec.compile -> load -> execute -> release on CPU and (when present) physical CUDA."""
    src = (
        "bean dot_add(A: f32[M, N], B: f32[M, N]) -> (C: f32[M, N]) {\n"
        "  par m in 0..M {\n"
        "    par n in 0..N {\n"
        "      C[m, n] := A[m, n] * 2.0 + B[m, n]\n"
        "    }\n"
        "  }\n"
        "}\n"
    )
    M, N = 16, 24
    A = [float((i % 11) * 0.25) for i in range(M * N)]
    B = [float((i % 7) * -0.5) for i in range(M * N)]
    expected = [2.0 * a + b for a, b in zip(A, B)]

    art_cpu = bean_exec.compile(src, target="cpu")
    with art_cpu.load() as h_cpu:
        res_cpu = h_cpu.execute({"A": A, "B": B}, dims={"M": M, "N": N})
        assert max(abs(x - y) for x, y in zip(res_cpu.outputs["C"], expected)) < 1e-5
        assert h_cpu.inspect()["invocations"] == 1

    # Physical CUDA test when hardware + NVRTC available
    try:
        import bean_nvrtc
        import torch
        nv = bean_nvrtc.probe_nvrtc_environment()
        has_cuda = nv.nvrtc_available and nv.cuda_driver_available and torch.cuda.is_available()
    except Exception:
        has_cuda = False

    if has_cuda:
        art_cu = bean_exec.compile(src, target="cuda")
        assert art_cu.launch.resolve_grid({"M": M, "N": N})[0] >= 1
        with art_cu.load() as h_cu:
            res_cu = h_cu.execute({"A": A, "B": B}, dims={"M": M, "N": N})
            max_diff = max(abs(x - y) for x, y in zip(res_cu.outputs["C"], res_cpu.outputs["C"]))
            assert max_diff < 1e-5, f"CPU vs CUDA diff={max_diff}"
            print(f"  [PASS] Unified bean_exec CPU + physical CUDA execution verified (grid={res_cu.grid}, diff={max_diff:.2e})")
    else:
        print("  [PASS] Unified bean_exec CPU execution verified (CUDA unavailable on this host)")


if __name__ == "__main__":
    print("=== Bean v0.7 M7.1: Unified Native Execution & Structured LaunchMeta ===")
    test_structured_launch_meta_and_adversarial_checks()
    test_stdlib_cpu_runner_lifecycle_cache_concurrency_and_state()
    test_unified_bean_exec_cpu_and_cuda()
    print("ALL M7.1 TESTS PASSED!")
