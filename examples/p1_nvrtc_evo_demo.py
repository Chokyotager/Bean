#!/usr/bin/env python3
"""Minimal working example: P1 high-throughput evolutionary NVRTC compilation.

Demonstrates the PyTorch-independent `bean_nvrtc` compile / load / execute /
inspect / release lifecycle, content-addressed L1/L2 caching, and fused-batch
parallel compilation for evolutionary candidate streams.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import bean_nvrtc


def make_candidate_src(idx: int, alpha: float) -> tuple[str, str]:
    name = f"evo_cand_{idx}"
    src = f"""
extern "C" __global__ void {name}(const float* __restrict__ X, float* __restrict__ Y, int N) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {{
        float x = X[i];
        Y[i] = x * {alpha:.6f}f + 1.0f;
    }}
}}
"""
    return name, src


def main() -> int:
    engine = bean_nvrtc.NvrtcEngine(
        max_memory_entries=256,
        max_loaded_modules=32,
        max_workers=4,
    )
    try:
        batch = [make_candidate_src(idx, 1.0 + 0.1 * idx) for idx in range(8)]
        artifacts = engine.compile_fused_batch(batch, batch_size=4)
        print(f"Compiled {len(artifacts)} distinct candidates via fused-batch NVRTC.")

        # Inspect register / shared-memory footprint of candidate 0 (if CUDA GPU is available)
        art0 = artifacts[0]
        name0, src0 = batch[0]
        if engine.compiler.nvrtc_available:
            info = engine.inspect(art0, name0)
            kinfo = info["kernel"]
            print(
                f"Candidate 0 ({name0}): "
                f"regs={kinfo['num_regs']}, smem={kinfo['shared_size_bytes']}B, "
                f"max_threads/block={kinfo['max_threads_per_block']}"
            )

        # Warm cache hit check
        art0_cached = engine.compile(src0, name=name0)
        print(f"Warm cache hit: from_cache={art0_cached.from_cache}, compiler_used={art0_cached.compiler_used}")
        print(f"Engine telemetry: {engine.inspect()['cache']}")
    finally:
        engine.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
