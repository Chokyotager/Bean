# Bean

Bean is a semantics-driven kernel and bounded algorithmic language (`.bean`) with a **100% total evolvable byte-genome form (`.gbean`)** that lowers a typed mathematical AST into executable `KernelIR`, compiling simultaneously to **Lean 4**, **CUDA**, **ROCm/HIP**, **CPU (OpenMP + SIMD)**, and **standalone PyTorch**.

Bean supports both legacy **`.gbean` v1** (unversioned files, decoded bit-for-bit identically for full backwards compatibility) and the universal **`.gbean` v2** evolutionary ISA (`version 2`) featuring an evolvable **genome-local ISA dictionary** with stable local identifiers, independently mutable active instruction subsets, configurable proposal weights, preserved neutral genetic material, and lossless `.bean` ↔ `.gbean` v2 round-tripping across the entire supported language — while keeping hardware schedules (`@cuda`, `@rocm`, `@cpu`) cleanly separated from mathematical semantics.

## Examples

### Legacy `.gbean` v1 (29-byte compact genome)

[`examples/flce_fwd.gbean`](examples/flce_fwd.gbean) — **29-byte** total v1 genome for Fused Linear Cross-Entropy (any finite byte sequence after `gene` — empty, mutated, or random — decodes to a valid, type-checked, terminating `.bean` program):

```text
sig flce_fwd(H: f32[BT, D], W: f32[V, D], target: i32[BT]) -> (loss: f32[BT], lse: f32[BT])
gene 0 0 3 2 14 0 0 0 13 1 2 11 1 0 3 6 12 0 0 0 11 14 0 1 15 13 0 0 1
@cuda 1 1 1 1 0 1 4 0 2
@cpu  3 2 2 2 1 1
```

### Universal `.gbean` v2 (Genome-Local ISA Dictionary)

[`examples/flce_fwd_v2.gbean`](examples/flce_fwd_v2.gbean) expresses the exact same mathematical specification using the universal v2 ISA with a compact genome-local dictionary (`local_id:op_name:active:weight`) and fixed-width 6-byte instruction words. Adding, removing, or deactivating dictionary entries never shifts byte offsets or silently reinterprets existing instructions, and deactivated words remain preserved as neutral genetic material:

```text
version 2
sig flce_fwd(H: f32[BT, D], W: f32[V, D], target: i32[BT]) -> (loss: f32[BT], lse: f32[BT])
isa_dict 0:enter_par:1:1.2 1:enter_tile_fold:1:1.2 2:contract:1:1.4 3:lift_lse:1:0.8 ...
consts 0.0 1.0 -1.0 0.5 2.0 -0.5 0.25 0.1 ...
iconsts 0 1 2 -1 4 8 16 32
gene 0 0 0 0 7 0 1 11 11 2 3 0 ...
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

Every example below is provided in both readable `.bean` and lossless universal-ISA `.gbean` v2 form (with legacy v1 genomes preserved untouched at `examples/flce_fwd.gbean` and `examples/rmsnorm_swiglu.gbean`):

**ML Kernels:**
- `examples/flce_fwd.{bean,gbean}` & `examples/flce_fwd_v2.gbean`, `examples/flce_bwd_dh.{bean,gbean}` — Fused Linear Cross-Entropy (forward & backward)
- `examples/rmsnorm_swiglu.{bean,gbean}` & `examples/rmsnorm_swiglu_v2.gbean`, `examples/rmsnorm_bwd.{bean,gbean}` — Fused RMSNorm + SwiGLU (forward & backward)
- `examples/flash_attn_fwd.{bean,gbean}` — FlashAttention forward (`OnlineSoftmax` vector fold)
- `examples/gqa_flash_attn.{bean,gbean}` — 4D Grouped-Query FlashAttention (higher-rank contractions, `floordiv`, indexed broadcasting, and causal mode)
- `examples/bf16_linear_gelu.{bean,gbean}` — BF16 Tensor Core linear projection + GELU
- `examples/layernorm_gelu.{bean,gbean}` — Fused LayerNorm + tanh-GELU
- `examples/online_softmax.{bean,gbean}` — Temperature-scaled online Softmax
- `examples/fused_swiglu_linear.{bean,gbean}` — Dual-contraction SwiGLU linear projection
- `examples/rope_fwd.{bean,gbean}` — 4D Rotary Position Embedding (RoPE)
- `examples/groupnorm_fwd.{bean,gbean}` — 3D GroupNorm

**Stateful / Algorithmic & Meta-Optimisation:**
- `examples/meta_anneal_opt.{bean,gbean}` — Bounded stateful stochastic search with counter PRNG & external oracle
- `examples/meta_pop_opt.{bean,gbean}` — Bounded population-based search with gather/scatter & population reductions

The universal `.gbean` v2 ISA also supports arbitrary-rank contractions, FlexAttention-style masks with explicit `absent` reduction contributions, sparse Top-K FFNs (`TopK(K)`), recurrent/segmented scans (`scan_fold ... reset (...)`), `Welford`/`Min`/`ArgMin`/`ArgMax`/`Entropy`/N-ary `Product(...)` monoids, stable nonlinearities (`erf`, `sin`, `cos`, `log1p`, `expm1`, `sigmoid`, `softplus`, `logsigmoid`, `pow`, `clamp`, rounding, and finite checks), explicit precision conversions, quantisation (`quant_i8`), bitwise operations, `outer`/`permute`/`sort`, and gradient primitives (`stop_grad`, `straight_through`, `scatter_add`).

## Usage

Requires Lean 4 (`lake`), Python 3 (stdlib only), `g++`, and CUDA (`nvcc` + NVRTC) for NVIDIA GPUs or ROCm (`hipcc` + HIPRTC) for AMD GPUs.

```bash
# Build Lean 4 core + verified compiler, CUDA/CPU runtimes + batched CUDA VM, compile examples, and run all test suites:
make all

# On AMD ROCm hosts, build the HIP kernel runner and batched ROCm VM:
make runtime_rocm

# Losslessly encode any .bean specification into a compact universal-ISA v2 .gbean genome:
python3 src/beanc.py encode examples/flash_attn_fwd.bean -o /tmp/flash_attn_fwd.gbean

# Expand a compact .gbean (v1 or v2) genome to readable .bean:
python3 src/beanc.py expand examples/flce_fwd_v2.gbean

# Optimise and canonicalise a .bean or .gbean file whilst preserving its original genome bit-for-bit:
python3 src/beanc.py optimize examples/flce_fwd_v2.gbean --canonical

# Decompile any .gbean or .bean file into standalone PyTorch:
python3 src/beanc.py decompile examples/flce_fwd_v2.gbean --to pytorch

# Compile to Lean 4 (checked), CUDA, ROCm/HIP, CPU, and/or PyTorch (with opt-in strict_v1 formal translation validation):
python3 src/beanc.py compile examples/flce_fwd_v2.gbean --targets lean,cuda,rocm,cpu,pytorch --check-lean --verify-strict

# Export a specialised multi-schedule Pareto bundle (.so or .cuh + PyTorch wrapper):
python3 src/beanc.py bundle examples/gqa_flash_attn.bean --target cpu --dtypes f32,bf16 --out-dir out_bundle

# Inspect the auto-pruned per-node schedule schema (cuda, rocm, or cpu):
python3 src/beanc.py schema examples/fused_swiglu_linear.bean --target rocm
```

See [`VERIFICATION_REPORT.md`](VERIFICATION_REPORT.md) for the machine-checked Lean 4 `strict_v1` verification coverage, adversarial mutation tests, and trusted computing boundary.

## Licence

MIT License — Copyright (c) 2026 Hilbert Lam. See [`LICENSE`](LICENSE).
