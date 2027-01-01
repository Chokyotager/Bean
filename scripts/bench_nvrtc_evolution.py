#!/usr/bin/env python3
"""Benchmark high-throughput evolutionary NVRTC compilation, caching & memory stability.

Measures:
  1. Cold sequential compilation latency & candidates/sec (individual NVRTC)
  2. Cold parallel compilation (`compile_batch`, multi-threaded)
  3. Cold fused-parallel compilation (`compile_fused_batch`, shared-preamble batching)
  4. Warm L1 in-memory cache & L2 disk cache latency & candidates/sec
  5. Prolonged sustained compilation + GPU module load/execute/evict across 1,024 distinct
     evolutionary candidates with bounded RAM and bounded GPU module pool (RSS & tracemalloc).
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
import tracemalloc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_source
from bean_emit import emit_cuda
from bean_lower import lower_typed_program
from bean_nvrtc import NvrtcEngine, probe_nvrtc_environment
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


def _rss_mb() -> float:
    # ru_maxrss on Linux is in KiB; /proc/self/statm gives current RSS
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return (pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _gen_candidates(n: int, offset: int = 0) -> list[tuple[str, str]]:
    out = []
    # Reuse lowered template once and vary kernel name + numeric constants to isolate NVRTC throughput
    base_prog = parse_bean_source(
        "bean evo_tpl(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := exp(X[i] * 0.5) * 1.123456 + 0.654321 } }"
    )
    tp = typecheck_program(base_prog)
    sch = derive_schedule_schema(tp, target="cuda")
    q = sch.default_vector()
    km = lower_typed_program(tp, "cuda", sch.unpack(q), q)
    tpl_cu = emit_cuda(km, "evo_tpl")
    for k in range(n):
        idx = offset + k
        nm = f"evo_k_{idx}"
        c1 = f"{1.0 + 0.0001 * idx:.6f}"
        c2 = f"{0.1 + 0.0002 * idx:.6f}"
        src = (
            tpl_cu.replace("evo_tpl", nm)
            .replace("1.123456", c1)
            .replace("0.654321", c2)
        )
        out.append((nm, src))
    return out


def main() -> int:
    avail = probe_nvrtc_environment()
    if not avail.nvrtc_available:
        print("NVRTC unavailable on this host; skipping benchmark.", file=sys.stderr)
        return 1

    arch = "sm_86"
    has_gpu = False
    try:
        import torch
        if torch.cuda.is_available():
            maj, mn = torch.cuda.get_device_capability(0)
            arch = f"sm_{maj}{mn}"
            has_gpu = True
    except Exception:
        pass

    report: dict = {
        "arch": arch,
        "nvrtc_version": avail.nvrtc_version,
        "has_gpu": has_gpu,
    }

    with tempfile.TemporaryDirectory(prefix="bean_nvrtc_bench_") as td:
        # 1. Cold sequential (64 distinct candidates)
        c64 = _gen_candidates(64, offset=0)
        with NvrtcEngine(cache_dir=f"{td}/seq", allow_nvcc_fallback=False) as eng:
            t0 = time.perf_counter()
            for nm, src in c64:
                eng.compile(src, arch=arch, name=f"{nm}.cu", use_cache=False)
            dt = time.perf_counter() - t0
            report["cold_sequential_64"] = {
                "total_ms": round(dt * 1000.0, 2),
                "ms_per_candidate": round(dt * 1000.0 / 64, 3),
                "candidates_per_sec": round(64 / dt, 1),
            }

        # 2. Cold parallel (64 distinct candidates, 4 workers)
        c64_p = _gen_candidates(64, offset=1000)
        with NvrtcEngine(cache_dir=f"{td}/par", allow_nvcc_fallback=False, max_workers=4) as eng:
            t0 = time.perf_counter()
            eng.compile_batch([s for _, s in c64_p], arch=arch, use_cache=False, max_workers=4)
            dt = time.perf_counter() - t0
            report["cold_parallel_4w_64"] = {
                "total_ms": round(dt * 1000.0, 2),
                "ms_per_candidate": round(dt * 1000.0 / 64, 3),
                "candidates_per_sec": round(64 / dt, 1),
            }

        # 3. Cold fused-parallel (256 distinct candidates, batch_size=16, 4 workers)
        c256_f = _gen_candidates(256, offset=2000)
        with NvrtcEngine(cache_dir=f"{td}/fused", allow_nvcc_fallback=False, max_workers=4) as eng:
            t0 = time.perf_counter()
            eng.compile_fused_batch([s for _, s in c256_f], arch=arch, batch_size=16, max_workers=4, use_cache=True)
            dt = time.perf_counter() - t0
            report["cold_fused_parallel_bs16_4w_256"] = {
                "total_ms": round(dt * 1000.0, 2),
                "ms_per_candidate": round(dt * 1000.0 / 256, 3),
                "candidates_per_sec": round(256 / dt, 1),
            }

            # 4a. Warm L1 memory cache (256 candidates)
            t0 = time.perf_counter()
            for nm, src in c256_f:
                r = eng.compile(src, arch=arch, name=f"{nm}.cu", use_cache=True)
                assert r.from_cache and r.cache_level == "memory"
            dt_mem = time.perf_counter() - t0
            report["warm_memory_cache_256"] = {
                "total_ms": round(dt_mem * 1000.0, 3),
                "us_per_candidate": round(dt_mem * 1e6 / 256, 2),
                "candidates_per_sec": round(256 / dt_mem, 1),
            }

        # 4b. Warm L2 disk cache (64 individual candidates, fresh memory cache)
        with NvrtcEngine(cache_dir=f"{td}/disk_warm", allow_nvcc_fallback=False, max_workers=4) as eng:
            eng.compile_batch([s for _, s in c64], arch=arch, use_cache=True, max_workers=4)
            eng.release(clear_memory_cache=True)
            t0 = time.perf_counter()
            for nm, src in c64:
                r = eng.compile(src, arch=arch, name=f"{nm}.cu", use_cache=True)
                assert r.from_cache and r.cache_level == "disk"
            dt_disk = time.perf_counter() - t0
            report["warm_disk_cache_64"] = {
                "total_ms": round(dt_disk * 1000.0, 3),
                "us_per_candidate": round(dt_disk * 1e6 / 64, 2),
                "candidates_per_sec": round(64 / dt_disk, 1),
            }

        # 5. Sustained 1,024-candidate evolutionary stability & memory benchmark
        gc.collect()
        tracemalloc.start()
        rss_start = _rss_mb()
        _, peak_before = tracemalloc.get_traced_memory()
        n_total = 1024
        wave_size = 64
        with NvrtcEngine(
            cache_dir=f"{td}/sustained",
            allow_nvcc_fallback=False,
            max_memory_entries=128,
            max_memory_bytes=16 * 1024 * 1024,
            max_disk_entries=128,
            max_loaded_modules=32,
            max_workers=4,
        ) as eng:
            if has_gpu:
                import torch
                x = torch.randn(256, device="cuda", dtype=torch.float32)
                y = torch.empty(256, device="cuda", dtype=torch.float32)
                stream = int(torch.cuda.current_stream().cuda_stream)
            t0 = time.perf_counter()
            for wave in range(n_total // wave_size):
                cands = _gen_candidates(wave_size, offset=10000 + wave * wave_size)
                res_list = eng.compile_fused_batch(
                    [s for _, s in cands], arch=arch, batch_size=16, max_workers=4, use_cache=True
                )
                if has_gpu:
                    for (nm, _), r in zip(cands, res_list):
                        eng.execute(r, nm, (1, 1, 1), (256, 1, 1), [x.data_ptr(), y.data_ptr(), 256], stream=stream)
                    torch.cuda.synchronize()
            dt_sus = time.perf_counter() - t0
            insp = eng.inspect()
            gc.collect()
            cur_py, peak_py = tracemalloc.get_traced_memory()
            rss_end = _rss_mb()
            tracemalloc.stop()
            report["sustained_1024_evolutionary"] = {
                "total_s": round(dt_sus, 3),
                "candidates_per_sec": round(n_total / dt_sus, 1),
                "rss_start_mb": round(rss_start, 2),
                "rss_end_mb": round(rss_end, 2),
                "rss_delta_mb": round(rss_end - rss_start, 2),
                "python_traced_current_mb": round(cur_py / (1024 * 1024), 2),
                "python_traced_peak_mb": round(peak_py / (1024 * 1024), 2),
                "bounded_cache_entries": insp["cache"]["memory_entries"],
                "bounded_cache_bytes": insp["cache"]["memory_bytes"],
                "bounded_active_modules": insp["module_pool"]["active_modules"],
                "module_evictions": insp["module_pool"]["evictions"],
                "module_unloads": insp["module_pool"]["unloads"],
            }

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
