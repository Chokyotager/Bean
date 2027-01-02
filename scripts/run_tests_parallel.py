#!/usr/bin/env python3
"""Parallel test runner for Bean v0.4 separating CPU/Lean suites from physical-GPU suites.

Runs all independent CPU/Lean verification suites concurrently across worker processes while
executing physical-GPU and Compute Sanitizer suites sequentially on a dedicated GPU lane so
hardware timings and sanitizer checks never suffer GPU contention.

Every single test executes with ZERO weakening of Lean 4 kernel checks (`by decide`),
`#print axioms` audits, differential comparisons, or Compute Sanitizer checks.

Usage:
    python3 scripts/run_tests_parallel.py
    python3 scripts/run_tests_parallel.py --build-lean --cpu-jobs 4
    python3 scripts/run_tests_parallel.py --no-gpu
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent

# Pure CPU / Lean verification suites (safe to run concurrently across CPU cores)
CPU_LEAN_SUITES: List[str] = [
    "tests/test_bean_suite.py",
    "tests/test_bean_opt.py",
    "tests/test_bean_extensions.py",
    "tests/test_gbean_v2.py",
    "tests/test_gbean_v2_differential.py",
    "tests/test_audit_v03.py",
    "tests/test_numerical_unification.py",
    "tests/test_bean_scans.py",
    "tests/test_strict_v1_exec_coverage.py",
    "tests/test_strict_v1_batched_moe_fp8.py",
    "tests/test_vjp_soundness_v03.py",
    "tests/test_certified_opt_v03.py",
    "tests/test_verified_compiler.py",
    "tests/test_bean_fuzz.py",
    "tests/test_adversarial_v03.py",
    "tests/test_section1_correctness_v03.py",
    "tests/test_v03_extensions.py",
    "tests/test_v04_m4_genome_and_cache.py",
    "tests/test_v04_m7_adversarial_fuzz_and_gates.py",
    "tests/test_v04_p0_footprint.py",
    "tests/test_v04_p2_strict_lean.py",
    "tests/test_v04_p2_evolution.py",
    "tests/test_p0_packaging_lean_torch_cpp.py",
    "tests/test_p2_equiv_cert.py",
    "tests/test_v06_p2_stochastic.py",
    "tests/test_v06_p3_numrepr.py",
    "tests/test_v06_p4_cost_algebra.py",
    "tests/test_v06_p5_vocab_expansion.py",
    "tests/test_v06_p6_incremental.py",
    "tests/test_v06_audit_p0_incremental_and_composition.py",
    "tests/test_v06_audit_p0_cost_depths.py",
    "tests/test_v06_audit_p0_equiv_soundness.py",
    "tests/test_v06_e1_semantic_transforms.py",
    "tests/test_v06_e3_lifetimes.py",
    "tests/test_v06_e4_introspection.py",
    "tests/test_v06_e5_composable_interfaces.py",
    "tests/test_v06_release_falsification.py",
    "tests/test_v07_m0_foundations.py",
    "tests/test_v07_m1_abstraction.py",
    "tests/test_v07_m13_higher_order_ad.py",
    "tests/test_v07_m2_m3_reflect_ext.py",
    "tests/test_v07_m4_m5_selfhost_bootstrap.py",
    "tests/test_v07_m9_acceptance_and_adversarial.py",
]

# Suites that execute kernels on physical GPUs or run Compute Sanitizer (serialized GPU lane)
GPU_SUITES: List[str] = [
    "tests/test_ws7_gpu_lowering.py",
    "tests/test_triton_emitter.py",
    "tests/test_p4_attention_fast.py",
    "tests/test_nextgen_legacy_hw.py",
    "tests/test_sched_ir_and_perf_v03.py",
    "tests/test_bean_grad.py",
    "tests/test_tile_scan_and_fp4_v03.py",
    "tests/test_universal_perf_and_backends_v03.py",
    "tests/test_hw_and_bundles_v03.py",
    "tests/test_release_gate_v03.py",
    "tests/test_v04_m1_foundations.py",
    "tests/test_v04_m2_device_tiles_and_envelope.py",
    "tests/test_v04_m3_mega_ir_emit_verify.py",
    "tests/test_v04_m5_companion_lowerings.py",
    "tests/test_v04_m6_llama_e2e_bench.py",
    "tests/test_v04_audit_remediation.py",
    "tests/test_v04_alpha2_p0.py",
    "tests/test_v04_alpha2_p1_kernels.py",
    "tests/test_v04_alpha2_p1_mega.py",
    "tests/test_v04_alpha2_p2_mutable.py",
    "tests/test_v04_p0_remediation.py",
    "tests/test_v04_p0_spills.py",
    "tests/test_v04_p1_contract_general.py",
    "tests/test_v04_p1_causal_pairbias.py",
    "tests/test_v04_p1_mega_splitk_handoff.py",
    "tests/test_v04_p1_fp8_tc.py",
    "tests/test_v04_p3_nextgen_multigpu.py",
    "tests/test_v04_surgical_additions.py",
    "tests/test_v04_p4_validation_and_sanitizer.py",
    "tests/test_v04_audit_36dda71_regressions.py",
    "tests/test_v05_p0_foundations.py",
    "tests/test_v05_p1_sparse_ragged_fp8.py",
    "tests/test_v05_p2_cute_pallas.py",
    "tests/test_v05_p3_hybrid_mega_nvrtc.py",
    "tests/test_v05_p4_certified_opt_and_release.py",
    "tests/test_v05_cbean_capsule.py",
    "tests/test_v052_compiler_features.py",
    "tests/test_v052_block_indirect_tc.py",
    "tests/test_p1_nvrtc_throughput.py",
    "tests/test_v06_p0_splitk_fp4_hardening.py",
    "tests/test_v06_p1_sparse.py",
    "tests/test_v06_p7_acceptance.py",
    "tests/test_v06_audit_p1_stochastic_numrepr_cuda.py",
    "tests/test_v06_e2_approx_contracts.py",
    "tests/test_v06_e7_compositional_acceptance.py",
    "tests/test_v07_m71_exec_and_launch.py",
    "tests/test_v07_m11_tensor_nd.py",
    "tests/test_v07_m12_stateflow_scans.py",
    "tests/test_v07_m6_m7_m8.py",
]


def _run_suite(rel_path: str, env: Dict[str, str]) -> Tuple[str, int, float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(ROOT / rel_path)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    dt = time.perf_counter() - t0
    out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return rel_path, proc.returncode, dt, out


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Bean v0.4 CPU/Lean suites in parallel alongside a serialized GPU lane.")
    ap.add_argument("--build-lean", action="store_true", help="Run `lake build Bean.Verified` before tests.")
    ap.add_argument("--cpu-jobs", type=int, default=4, help="Max concurrent CPU/Lean test suites (default: 4).")
    ap.add_argument("--inner-workers", type=int, default=4, help="BEAN_TEST_WORKERS per suite (default: 4).")
    ap.add_argument("--no-gpu", action="store_true", help="Skip GPU/sanitizer suites.")
    args = ap.parse_args()

    env = dict(os.environ)
    elan_bin = str(Path.home() / ".elan" / "bin")
    if Path(elan_bin).is_dir() and elan_bin not in env.get("PATH", ""):
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    if Path("/usr/local/cuda/bin").is_dir() and "/usr/local/cuda/bin" not in env.get("PATH", ""):
        env["PATH"] = f"/usr/local/cuda/bin:{env.get('PATH', '')}"
    env["BEAN_TEST_WORKERS"] = str(max(1, args.inner_workers))

    t_start = time.perf_counter()
    if args.build_lean:
        print("[runner] Building Lean 4 Bean.Verified...", flush=True)
        tb0 = time.perf_counter()
        br = subprocess.run(["lake", "build", "Bean.Verified", "Bean.Verified.MegaSound", "Bean.Verified.NextGenHW", "Bean.Verified.MultiGPU"], cwd=str(ROOT / "lean"), env=env)
        if br.returncode != 0:
            print("[runner] FAIL: lake build Bean.Verified failed!", file=sys.stderr)
            return br.returncode
        print(f"[runner] Lean build succeeded in {time.perf_counter() - tb0:.1f}s", flush=True)

    results: List[Tuple[str, int, float, str]] = []
    failures: List[Tuple[str, int, float, str]] = []

    def _run_gpu_lane() -> List[Tuple[str, int, float, str]]:
        lane_res: List[Tuple[str, int, float, str]] = []
        gpu_env = dict(env)
        gpu_env["BEAN_TEST_WORKERS"] = str(max(4, args.inner_workers * 2))
        for suite in GPU_SUITES:
            r = _run_suite(suite, gpu_env)
            lane_res.append(r)
            status = "PASS" if r[1] == 0 else f"FAIL(rc={r[1]})"
            print(f"  [GPU ] {status:11s} {r[2]:6.1f}s  {r[0]}", flush=True)
        return lane_res

    with ThreadPoolExecutor(max_workers=max(1, args.cpu_jobs) + (0 if args.no_gpu else 1)) as ex:
        gpu_fut = None if args.no_gpu else ex.submit(_run_gpu_lane)
        cpu_futs = {ex.submit(_run_suite, s, env): s for s in CPU_LEAN_SUITES}
        for fut in as_completed(cpu_futs):
            r = fut.result()
            results.append(r)
            status = "PASS" if r[1] == 0 else f"FAIL(rc={r[1]})"
            print(f"  [CPU ] {status:11s} {r[2]:6.1f}s  {r[0]}", flush=True)
        if gpu_fut is not None:
            results.extend(gpu_fut.result())

    total_s = time.perf_counter() - t_start
    for r in results:
        if r[1] != 0:
            failures.append(r)

    print(f"\n[runner] Completed {len(results)} suites in {total_s:.1f}s ({len(results) - len(failures)} passed, {len(failures)} failed).")
    if failures:
        for path, rc, dt, out in failures:
            print(f"\n=== FAILURE: {path} (rc={rc}, {dt:.1f}s) ===")
            print(out[-2500:])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
