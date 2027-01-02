#!/usr/bin/env python3
"""Bean v0.6 Part 6 — Incremental vs Full Compilation & Verification Scaling Benchmark.

Measures small single-stage mutations to increasingly large multi-stage genomes
(`4, 8, 16, 32` stages for typecheck + lowering + CUDA emission; `4, 8` stages for
Lean 4 formal equivalence verification), comparing:
  - Full cold execution (fresh engine per mutation)
  - Incremental execution (warm engine reusing untouched stages)
Reports exact correctness parity, latency (ms), speedup, cache hit rate, and
peak traced memory (`tracemalloc`).
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_equiv as eq
import bean_incremental as inc


def _make_genome(name: str, n_stages: int, overrides: Optional[Dict[int, str]] = None) -> str:
    ov = overrides or {}
    ins = ", ".join(f"X{k}: f32[N], Y{k}: f32[N]" for k in range(n_stages))
    outs = ", ".join(f"Z{k}: f32[N]" for k in range(n_stages))
    lines = [f"bean {name}({ins}) -> ({outs}) {{"]
    for k in range(n_stages):
        expr = ov.get(k, f"(X{k}[i] * Y{k}[i]) + (X{k}[i] * X{k}[i])")
        lines.append("    par i in 0..N {")
        lines.append(f"        Z{k}[i] := {expr}")
        lines.append("    }")
    lines.append("}")
    return "\n".join(lines)


def _measure_compile(n_stages: int, num_mutations: int = 5) -> Dict[str, object]:
    base_src = _make_genome(f"g{n_stages}_base", n_stages)
    mutated = [
        _make_genome(
            f"g{n_stages}_m{m}",
            n_stages,
            overrides={m % n_stages: f"(X{m % n_stages}[i] * Y{m % n_stages}[i]) + ({float(m + 1):.1f} * X{m % n_stages}[i])"},
        )
        for m in range(num_mutations)
    ]

    # Full cold compilation for every mutation
    tracemalloc.start()
    t0 = time.perf_counter()
    full_outputs: List[List[str]] = []
    for src in mutated:
        cold = inc.IncrementalEngine()
        res = cold.incremental_compile(src)
        full_outputs.append([a.cuda_source for a in res.artifacts])
    full_ms = (time.perf_counter() - t0) * 1000.0
    _, full_peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Incremental compilation (prime once with base, then measure the exact same mutations)
    warm = inc.IncrementalEngine()
    warm.incremental_compile(base_src)
    tracemalloc.start()
    t1 = time.perf_counter()
    inc_outputs: List[List[str]] = []
    total_hits = 0
    total_stages = 0
    for src in mutated:
        res = warm.incremental_compile(src)
        inc_outputs.append([a.cuda_source for a in res.artifacts])
        total_hits += res.report.cache_hits
        total_stages += res.report.stage_count
    inc_ms = (time.perf_counter() - t1) * 1000.0
    _, inc_peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Exact bit-for-bit output parity check
    exact_match = full_outputs == inc_outputs
    assert exact_match, f"Incremental compile output mismatch at n_stages={n_stages}!"

    return {
        "n_stages": n_stages,
        "num_mutations": num_mutations,
        "full_ms": round(full_ms, 2),
        "inc_ms": round(inc_ms, 2),
        "speedup": round(full_ms / max(inc_ms, 1e-6), 2),
        "hit_rate_pct": round(100.0 * total_hits / max(1, total_stages), 1),
        "full_peak_kib": round(full_peak_b / 1024.0, 1),
        "inc_peak_kib": round(inc_peak_b / 1024.0, 1),
        "exact_match": exact_match,
    }


def _measure_lean_verify(n_stages: int) -> Dict[str, object]:
    ref_src = _make_genome(f"vref{n_stages}", n_stages)
    cand_base = _make_genome(
        f"vcand{n_stages}_0",
        n_stages,
        overrides={k: f"X{k}[i] * (Y{k}[i] + X{k}[i])" for k in range(n_stages)},
    )
    # Single-stage mutation on stage 0 (commuted equivalent factor)
    ov_mut = {k: f"X{k}[i] * (Y{k}[i] + X{k}[i])" for k in range(n_stages)}
    ov_mut[0] = "(Y0[i] + X0[i]) * X0[i]"
    cand_mut = _make_genome(f"vcand{n_stages}_1", n_stages, overrides=ov_mut)

    # Full cold Lean verification of mutated genome
    cold = inc.IncrementalEngine()
    t0 = time.perf_counter()
    r_full = cold.incremental_verify_equivalence(
        ref_src, cand_mut, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC, max_workers=4
    )
    full_ms = (time.perf_counter() - t0) * 1000.0
    assert r_full.ok

    # Incremental Lean verification (warm on cand_base, then verify 1-stage mutated cand_mut)
    with tempfile.TemporaryDirectory(prefix="bean_bench_inc_") as td:
        warm = inc.IncrementalEngine(cache_dir=td)
        r_prime = warm.incremental_verify_equivalence(
            ref_src, cand_base, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC, max_workers=4
        )
        assert r_prime.ok
        t1 = time.perf_counter()
        r_inc = warm.incremental_verify_equivalence(
            ref_src, cand_mut, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC, max_workers=4
        )
        inc_ms = (time.perf_counter() - t1) * 1000.0
        assert r_inc.ok
        assert r_inc.report.cache_hits == n_stages - 1
        assert r_inc.report.cache_misses == 1

    return {
        "n_stages": n_stages,
        "full_ms": round(full_ms, 1),
        "inc_ms": round(inc_ms, 1),
        "speedup": round(full_ms / max(inc_ms, 1e-6), 2),
        "hit_rate_pct": round(100.0 * r_inc.report.hit_rate, 1),
        "exact_ok": r_full.ok == r_inc.ok,
    }


def main() -> int:
    print("=== Bean v0.6 Part 6: Incremental vs Full Scaling Benchmark ===")
    compile_rows = [_measure_compile(n, num_mutations=5) for n in (4, 8, 16, 32)]
    print("\n1. Typecheck + Lowering + CUDA Emission (5 single-stage mutations):")
    for r in compile_rows:
        print(
            f"  stages={r['n_stages']:2d}: full={r['full_ms']:7.2f} ms, inc={r['inc_ms']:6.2f} ms "
            f"({r['speedup']:5.2f}x speedup, hit_rate={r['hit_rate_pct']}%, "
            f"peak_mem full={r['full_peak_kib']} KiB vs inc={r['inc_peak_kib']} KiB)"
        )

    verify_rows = [_measure_lean_verify(n) for n in (4, 8)]
    print("\n2. Lean 4 Formal Equivalence Verification (1-stage mutation):")
    for r in verify_rows:
        print(
            f"  stages={r['n_stages']:2d}: full={r['full_ms']:7.1f} ms, inc={r['inc_ms']:6.1f} ms "
            f"({r['speedup']:5.2f}x speedup, hit_rate={r['hit_rate_pct']}%)"
        )

    print("\nJSON_SUMMARY=" + json.dumps({"compile": compile_rows, "lean_verify": verify_rows}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
