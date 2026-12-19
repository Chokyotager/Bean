# Bean

Bean is a semantics-driven kernel language (`.bean`) with a **100% total evolvable byte-genome form (`.gbean`)** that lowers a typed mathematical AST into executable `KernelIR`, from which **Lean 4**, **CUDA**, and **CPU (OpenMP + SIMD)** outputs are independently derived.

## Example

[`examples/flce_fwd.gbean`](examples/flce_fwd.gbean) — **29-byte** total genome for Fused Linear Cross-Entropy (literally *any* byte sequence after `gene` — empty, mutated, or random — decodes to a valid, type-checked, terminating `.bean` program that compiles cleanly to Lean 4, CUDA, and CPU):

```text
sig flce_fwd(H: f32[BT, D], W: f32[V, D], target: i32[BT]) -> (loss: f32[BT], lse: f32[BT])
gene 0 0 3 2 14 0 0 0 13 1 2 11 1 0 3 6 12 0 0 0 11 14 0 1 15 13 0 0 1
@cuda 1 1 1 1 0 1 4 0 2
@cpu  3 2 2 2 1 1
```

Expanding with `python3 src/beanc.py expand examples/flce_fwd.gbean` produces readable `.bean`:

```text
bean flce_fwd(
    H: f32[BT, D],
    W: f32[V, D],
    target: i32[BT]
) -> (loss: f32[BT], lse: f32[BT]) {
  par t in 0..BT {
    let (m, l, z_tgt) = tile_fold v in 0..V using Product(OnlineLSE, Sum) {
      let fv0 = contract(H[t, :], W[v, :]^T)
      let fv1 = mask(v == target[t], fv0, 0.0)
      (lift_lse(fv0), fv1)
    }
    let sv0 = log(l)
    let sv1 = m + sv0
    let sv2 = sv1 - z_tgt
    loss[t] := sv2
    lse[t] := sv1
  }
}
```

Included examples:
- `examples/flce_fwd.{bean,gbean}` — Fused Linear Cross-Entropy forward (`29 B` genome)
- `examples/rmsnorm_swiglu.{bean,gbean}` — Fused RMSNorm + SwiGLU (`51 B` genome)
- `examples/layernorm_gelu.bean` — Fused LayerNorm + tanh-GELU
- `examples/online_softmax.bean` — Temperature-scaled online Softmax
- `examples/fused_swiglu_linear.bean` — Dual-contraction SwiGLU linear projection

## Usage

Requires Lean 4 (`lake`), Python 3 (stdlib only), `g++`, and CUDA (`nvcc` + NVRTC) for GPU targets.

```bash
# Build Lean 4 core, generic CUDA/CPU runtimes, compile all 5 examples, and run all 9 test suites:
make all

# Expand a total .gbean byte genome into readable .bean:
python3 src/beanc.py expand examples/flce_fwd.gbean

# Compile any .bean or .gbean file to Lean 4 (checked), CUDA, and CPU:
python3 src/beanc.py compile examples/flce_fwd.gbean --targets lean,cuda,cpu --check-lean

# Inspect the auto-pruned per-node schedule schema:
python3 src/beanc.py schema examples/fused_swiglu_linear.bean --target cuda
```
