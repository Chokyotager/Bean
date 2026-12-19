# Bean

Bean is a small kernel language (`.bean`) — with a compact genomic shorthand (`.gbean`) — that compiles one pure mathematical specification simultaneously to **Lean 4**, **CUDA**, and **CPU (OpenMP + SIMD)**.

## Example

[`examples/flce_fwd.gbean`](examples/flce_fwd.gbean) — compact genomic form of Fused Linear Cross-Entropy (with optional `@cuda` / `@cpu` schedule byte vectors):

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

Also included: [`examples/rmsnorm_swiglu.gbean`](examples/rmsnorm_swiglu.gbean) and [`examples/rmsnorm_swiglu.bean`](examples/rmsnorm_swiglu.bean).

## Usage

Requires Lean 4 (`lake`), Python 3 (stdlib only), `g++`, and CUDA (`nvcc` + NVRTC) for GPU targets.

```bash
# Build the Lean 4 core, expand & compile examples to Lean + CUDA + CPU, and verify:
make all

# Translate a compact .gbean genome to readable .bean:
python3 src/beanc.py expand examples/flce_fwd.gbean

# Compile a .bean or .gbean file directly to Lean 4, CUDA, and CPU:
python3 src/beanc.py compile examples/flce_fwd.gbean --targets lean,cuda,cpu --check-lean

# Inspect the compiler-derived per-node schedule parameters:
python3 src/beanc.py schema examples/flce_fwd.bean --target cuda
```
