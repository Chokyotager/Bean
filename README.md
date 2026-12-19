# Bean

Bean is a small kernel language (`.bean`) that compiles one pure mathematical specification simultaneously to **Lean 4**, **CUDA**, and **CPU (OpenMP + SIMD)**.

## Example

[`examples/flce_fwd.bean`](examples/flce_fwd.bean) — Fused Linear Cross-Entropy without materializing the `[BT, V]` logits matrix:

```text
bean flce_fwd(
    H: f32[BT, D],
    W: f32[V, D],
    target: i32[BT]
) -> (loss: f32[BT], lse: f32[BT]) {
  par t in 0..BT {
    let (m, l, z_tgt) = tile_fold v in 0..V using Product(OnlineLSE, Sum) {
      let z     = contract(H[t, :], W[v, :]^T)
      let lse_v = lift_lse(z)
      let hit   = mask(v == target[t], z, 0.0)
      (lse_v, hit)
    }
    let lse_val = m + log(l)
    lse[t]     := lse_val
    loss[t]    := lse_val - z_tgt
  }
}
```

Also included: [`examples/rmsnorm_swiglu.bean`](examples/rmsnorm_swiglu.bean).

## Usage

Requires Lean 4 (`lake`), Python 3 (stdlib only), `g++`, and CUDA (`nvcc` + NVRTC) for GPU targets.

```bash
# Build the Lean 4 core, compile both examples to Lean + CUDA + CPU, and verify:
make all

# Compile a single .bean file with custom schedule overrides:
python3 src/beanc.py compile examples/flce_fwd.bean \
    --targets lean,cuda,cpu --check-lean \
    --sched p0.warps=8,p0.tile_m=64,f0.tile_chunk=64

# Inspect the compiler-derived per-node schedule parameters for any .bean file:
python3 src/beanc.py schema examples/flce_fwd.bean --target cuda
```

## Layout

- `lean/Bean/` — Pure core Lean 4 verification library (zero external deps, zero `sorry`, zero custom axioms): associative `OnlineMonoid` chunk-fusion (`Monoid.lean`), domain-closed XOR swizzles, warp-phase bank checks & `u64` aligned bounds (`Layout.lean`), uniformity deadlock checks, SMEM ring-buffer epoch safety & exact vs. precision-refining audit tags (`Semantics.lean`).
- `src/` — Standalone `.bean` parser, per-node `ScheduleSchema` & target-neutral `ScheduleIR` lowerer, and simultaneous Lean 4 / CUDA / CPU emitters (`beanc.py`).
- `examples/` — Example `.bean` kernels.
- `runtime/` — Standalone CUDA (NVRTC + `ptxas` spill audit) and CPU (`g++` + `dlopen`) numerical verifiers against FP64 oracles on aligned, non-divisible, and spike inputs.

## Verification Boundary

- **Lean 4 checks** exact-real chunk/tiling equivalence, uniformity deadlock freedom, SMEM ring-buffer epoch disjointness, swizzle involution + domain closure, warp-phase bank-conflict audit, output coverage bijection, `u64`/alignment bounds, and an explicit list of precision-refining steps.
- **Runtime verifiers check** finite-precision floating-point accuracy against FP64 oracles, guard canaries, register spills, and cache-flushed runtime. The final text pretty-printer (`ScheduleIR -> CUDA/C++`) is part of the TCB.
