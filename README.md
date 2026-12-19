# Bean

Bean is a semantics-driven kernel language (`.bean` / `.gbean`) that lowers a typed mathematical AST into executable `KernelIR`, from which **Lean 4**, **CUDA**, and **CPU (OpenMP + SIMD)** outputs are independently derived.

## Example

[`examples/flce_fwd.gbean`](examples/flce_fwd.gbean) — compact genomic form of Fused Linear Cross-Entropy:

```text
flce_fwd(H:f32[BT,D],W:f32[V,D],target:i32[BT])->(loss:f32[BT],lse:f32[BT])
P t:BT{ (m,l,z_tgt)=F v:V,LSE*+{ z=C(H[t,:],W[v,:]^T); lse_v=L(z); hit=M(v==target[t],z,0.0); (lse_v,hit) }; lse_val=m+G(l); lse[t]:=lse_val; loss[t]:=lse_val-z_tgt }
@cuda 1 1 1 1 0 1 4 2 0 2
@cpu  3 2 2 2 0 2 2 1
```

Expanding with `python3 src/beanc.py expand examples/flce_fwd.gbean` produces [`examples/flce_fwd.bean`](examples/flce_fwd.bean):

```text
bean flce_fwd(
    H: f32[BT, D],
    W: f32[V, D],
    target: i32[BT]
) -> (loss: f32[BT], lse: f32[BT]) {
  par t in 0..BT {
    let (m, l, z_tgt) = tile_fold v in 0..V using Product(OnlineLSE, Sum) {
      let z = contract(H[t, :], W[v, :]^T)
      let lse_v = lift_lse(z)
      let hit = mask(v == target[t], z, 0.0)
      (lse_v, hit)
    }
    let lse_val = m + log(l)
    lse[t] := lse_val
    loss[t] := lse_val - z_tgt
  }
}
```

Included examples:
- `examples/flce_fwd.{bean,gbean}` — Fused Linear Cross-Entropy forward
- `examples/rmsnorm_swiglu.{bean,gbean}` — Fused RMSNorm + SwiGLU
- `examples/layernorm_gelu.bean` — Fused LayerNorm + tanh-GELU
- `examples/online_softmax.bean` — Temperature-scaled online Softmax
- `examples/fused_swiglu_linear.bean` — Dual-contraction SwiGLU linear projection

## Usage

Requires Lean 4 (`lake`), Python 3 (stdlib only), `g++`, and CUDA (`nvcc` + NVRTC) for GPU targets.

```bash
# Build Lean 4 core, generic CUDA/CPU runtimes, compile all 5 examples, and run all 8 test suites:
make all

# Expand a compact .gbean genome into readable .bean:
python3 src/beanc.py expand examples/flce_fwd.gbean

# Compile any .bean or .gbean file to Lean 4 (checked), CUDA, and CPU:
python3 src/beanc.py compile examples/layernorm_gelu.bean --targets lean,cuda,cpu --check-lean

# Inspect the auto-pruned per-node schedule schema:
python3 src/beanc.py schema examples/fused_swiglu_linear.bean --target cuda
```
