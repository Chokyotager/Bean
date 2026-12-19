# Bean

Bean is a semantics-driven kernel and bounded algorithmic language (`.bean`) with a **100% total evolvable byte-genome form (`.gbean`)** that lowers a typed mathematical AST into executable `KernelIR`, compiling simultaneously to **Lean 4**, **CUDA**, **ROCm/HIP**, **CPU (OpenMP + SIMD)**, and **standalone PyTorch**.

## Example

[`examples/flce_fwd.gbean`](examples/flce_fwd.gbean) — **29-byte** total genome for Fused Linear Cross-Entropy (any finite byte sequence after `gene` — empty, mutated, or random — decodes to a valid, type-checked, terminating `.bean` program):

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

Decompiling directly to standalone PyTorch with `python3 src/beanc.py decompile examples/flce_fwd.gbean --to pytorch`:

```python
import torch

def flce_fwd(H: torch.Tensor, W: torch.Tensor, target: torch.Tensor):
    BT, D = H.shape
    V = W.shape[0]
    _dev = H.device
    v = torch.arange(V, device=_dev, dtype=torch.int64)
    fv0 = torch.matmul(H.float(), W.float().transpose(-1, -2))
    fv1 = torch.where((v.unsqueeze(0) == target.to(torch.int64).unsqueeze(-1)), fv0, torch.tensor(0.0, device=_dev, dtype=torch.float32))
    m = fv0.amax(dim=-1)
    l = torch.exp(fv0 - m.unsqueeze(-1)).sum(dim=-1)
    z_tgt = (fv1).sum(dim=-1)
    sv0 = torch.log(l)
    sv1 = (m + sv0)
    sv2 = (sv1 - z_tgt)
    return (sv2.to(torch.float32), sv1.to(torch.float32))
```

## Included Examples

**ML Kernels:**
- `examples/flce_fwd.{bean,gbean}` & `examples/flce_bwd_dh.bean` — Fused Linear Cross-Entropy (forward & backward)
- `examples/rmsnorm_swiglu.{bean,gbean}` & `examples/rmsnorm_bwd.bean` — Fused RMSNorm + SwiGLU (forward & backward)
- `examples/flash_attn_fwd.bean` — FlashAttention forward (`OnlineSoftmax` vector fold)
- `examples/bf16_linear_gelu.bean` — BF16 Tensor Core linear projection + GELU
- `examples/layernorm_gelu.bean` — Fused LayerNorm + tanh-GELU
- `examples/online_softmax.bean` — Temperature-scaled online Softmax
- `examples/fused_swiglu_linear.bean` — Dual-contraction SwiGLU linear projection
- `examples/rope_fwd.bean` — 4D Rotary Position Embedding (RoPE)
- `examples/groupnorm_fwd.bean` — 3D GroupNorm

**Stateful / Algorithmic & Meta-Optimization:**
- `examples/meta_anneal_opt.bean` — Bounded stateful stochastic search with counter PRNG & external oracle
- `examples/meta_pop_opt.bean` — Bounded population-based search with gather/scatter & population reductions

## Usage

Requires Lean 4 (`lake`), Python 3 (stdlib only), `g++`, and CUDA (`nvcc` + NVRTC) for NVIDIA GPUs or ROCm (`hipcc` + HIPRTC) for AMD GPUs.

```bash
# Build Lean 4 core, CUDA/CPU runtimes + batched CUDA VM, compile examples, and run all 16 test suites:
make all

# On AMD ROCm hosts, build the HIP kernel runner and batched ROCm VM:
make runtime_rocm

# Expand a compact .gbean genome to readable .bean:
python3 src/beanc.py expand examples/flce_fwd.gbean

# Decompile any .gbean or .bean file into standalone PyTorch:
python3 src/beanc.py decompile examples/flce_fwd.gbean --to pytorch

# Compile to Lean 4 (checked), CUDA, ROCm/HIP, CPU, and/or PyTorch:
python3 src/beanc.py compile examples/flce_fwd.gbean --targets lean,cuda,rocm,cpu,pytorch --check-lean

# Inspect the auto-pruned per-node schedule schema (cuda, rocm, or cpu):
python3 src/beanc.py schema examples/fused_swiglu_linear.bean --target rocm
```

## License

MIT License — Copyright (c) 2026 Hilbert Lam. See [`LICENSE`](LICENSE).
