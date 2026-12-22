# Bean 🫘

Bean is a semantics-driven kernel and bounded algorithmic language (`.bean`) with a **100% total evolvable byte-genome form (`.gbean`)** that lowers a typed mathematical AST into executable `KernelIR`, compiling simultaneously to **Lean 4**, **CUDA**, **ROCm/HIP**, **CPU (OpenMP + SIMD)**, and **standalone PyTorch**.

Each `.gbean` file carries an evolvable **genome-local ISA dictionary** with stable local identifiers, independently mutable active instruction subsets, configurable proposal weights, and preserved neutral genetic material, whilst keeping hardware schedules (`@cuda`, `@rocm`, `@cpu`) cleanly separated from mathematical semantics. Any finite byte sequence after `gene` — empty, mutated, or random — decodes deterministically to a valid, type-checked, terminating `.bean` program.

## Example

[`examples/flce_fwd_v2.gbean`](examples/flce_fwd_v2.gbean) — universal `.gbean` genome for Fused Linear Cross-Entropy (`local_id:op_name:active:weight` dictionary entries + fixed 6-byte instruction words):

```text
version 2
sig flce_fwd(H: f32[BT, D], W: f32[V, D], target: i32[BT]) -> (loss: f32[BT], lse: f32[BT])
isa_dict 0:enter_par:1:1.2 1:enter_tile_fold:1:1.2 2:contract:1:1.4 3:lift_lse:1:0.8 4:load_tensor:1:1.6 5:cmp_i:1:1 6:const_f:1:1.2 7:mask_f:1:1.1 8:fold_yield:1:1.3 9:end_block:1:1.4 10:log_f:1:1 11:add_f:1:1.5 12:store_out:1:1.5 13:sub_f:1:1.4
consts 0.0 1.0 -1.0 0.5 2.0 -0.5 0.25 0.1 0.79788456 0.044715 0.70710678 1e-05 -1e+30 10.0 0.01 -2.0
iconsts 0 1 2 -1 4 8 16 32
gene 0 0 0 0 7 0 1 11 11 2 3 0 2 1 11 0 0 0 3 0 0 11 0 0 4 2 8 0 0 0 5 4 2 63 8 0 6 0 12 0 0 0 7 0 13 2 11 12 8 1 0 0 13 0 9 0 0 0 0 0 10 0 14 12 0 0 11 0 15 11 14 0 12 1 15 0 0 0 13 0 16 15 13 0 12 0 16 0 0 0 9 0 0 0 0 0
@cuda 1 1 1 1 0 1 4 0 2
@cpu 3 2 2 2 1 1
```

Expanding with `python3 src/beanc.py expand examples/flce_fwd_v2.gbean` produces readable `.bean`:

```text
bean flce_fwd(
    H: f32[BT, D],
    W: f32[V, D],
    target: i32[BT]
) -> (loss: f32[BT], lse: f32[BT]) {
  par p0 in 0..BT {
    let (v6, v7, v8) = tile_fold f0 in 0..V using Product(OnlineLSE, Sum) {
      let v0 = contract(H[p0, :], W[f0, :]^T)
      let v1 = lift_lse(v0)
      let v2 = target[p0]
      let v3 = f0 == v2
      let v4 = 0.0
      let v5 = mask(v3, v0, v4)
      (v1, v5)
    }
    let v9 = log(v7)
    let v10 = v6 + v9
    lse[p0] := v10
    let v11 = v10 - v8
    loss[p0] := v11
  }
}
```

Decompiling directly to standalone PyTorch with `python3 src/beanc.py decompile examples/flce_fwd_v2.gbean --to pytorch`:

```python
import torch

def flce_fwd(H: torch.Tensor, W: torch.Tensor, target: torch.Tensor):
    BT, D = H.shape
    V = W.shape[0]
    _dev = H.device
    f0 = torch.arange(V, device=_dev, dtype=torch.int64)
    v0 = torch.matmul(H.float(), W.float().transpose(-1, -2))
    v2 = target.to(torch.int64)
    v3 = (f0.unsqueeze(0) == v2.unsqueeze(-1))
    v5 = torch.where(v3, v0, torch.tensor(0.0, device=_dev, dtype=torch.float32))
    v6 = v0.amax(dim=-1)
    v7 = torch.exp(v0 - v6.unsqueeze(-1)).sum(dim=-1)
    v8 = v5.sum(dim=-1)
    v9 = torch.log(v7)
    v10 = (v6 + v9)
    v11 = (v10 - v8)
    return (v11.to(torch.float32), v10.to(torch.float32))
```

## Examples & Scheduling

[`examples/`](examples/) includes paired `.bean` and `.gbean` implementations covering **ML kernels** (FLCE forward/backward, RMSNorm + SwiGLU forward/backward, FlashAttention & 4D GQA FlashAttention, LayerNorm + GELU, BF16 Tensor Core linear + GELU, online Softmax, fused SwiGLU linear, 4D RoPE, and 3D GroupNorm) as well as **bounded stateful meta-optimisers** (`meta_anneal_opt`, `meta_pop_opt`). The universal ISA also supports FlexAttention masks with `absent`, sparse `TopK(K)` FFNs, segmented `scan_fold` recurrences, `Welford`/`Min`/`ArgMin`/`ArgMax`/`Entropy`/N-ary `Product(...)` monoids, stable nonlinearities, quantisation (`quant_i8`), bitwise ops, `outer`/`permute`/`sort`, and gradient primitives (`stop_grad`, `straight_through`, `scatter_add`).

Hardware schedules (`@cuda`, `@rocm`, `@cpu`) are cleanly separated from mathematical semantics and expose multi-warp Tensor Core CTA tiling (`16×16` up to `128×128`), generalised `NN`/`NT`/`TN`/`TT` contractions, native BF16/FP16/FP8 shared memory with XOR bank-conflict swizzles, 1–4 stage `cp.async` + `ldmatrix` pipelines (with portable `<sm_80`/ROCm fallbacks and CDNA MFMA / Hopper `sm_90a` TMA+WGMMA / Blackwell `sm_100a`/`sm_120a` FP4 backends), deterministic Split-K and Pattern-2 Split-V, persistent/swizzled CTA traversal, `reg_pack` and vectorised SMEM epilogues, two-phase causal and tiled PairBias Pattern-4 FlashAttention/GQA, formally verified compositional megakernels (with chunked `dynamic_ready`/`work_steal` schedulers, parallel `MegaParamTableLoop` reductions, and compact 2D SMEM handoffs), multi-GPU collective graphs, automatic inactive-knob pruning, canonicalisation, zero-spill compile gating, and pre-compilation hardware resource gating. See [`docs/COMPLETION_MATRIX_V04.md`](docs/COMPLETION_MATRIX_V04.md) for the formal verification and hardware support matrix.

## Usage

Requires Lean 4 (`lake`), Python 3 (stdlib only), `g++`, and CUDA (`nvcc` + NVRTC) for NVIDIA GPUs or ROCm (`hipcc` + HIPRTC) for AMD GPUs.

```bash
# Build Lean 4 core + verified compiler, CUDA/CPU runtimes + batched CUDA VM, compile examples, and run all test suites:
make all

# On AMD ROCm hosts, build the HIP kernel runner and batched ROCm VM:
make runtime_rocm

# Losslessly encode any .bean specification into a compact .gbean genome:
python3 src/beanc.py encode examples/flash_attn_fwd.bean -o /tmp/flash_attn_fwd.gbean

# Expand a compact .gbean genome to readable .bean:
python3 src/beanc.py expand examples/flce_fwd_v2.gbean

# Optimise and canonicalise a .bean or .gbean file whilst preserving its original genome bit-for-bit:
python3 src/beanc.py optimize examples/flce_fwd_v2.gbean --canonical

# Decompile any .gbean or .bean file into standalone PyTorch:
python3 src/beanc.py decompile examples/flce_fwd_v2.gbean --to pytorch

# Compile to Lean 4 (checked), CUDA, ROCm/HIP, and CPU with opt-in strict_v1 formal translation validation
# (strict_v1 intentionally fails closed on PyTorch, which has no Lean 4 TargetValidator certificate):
python3 src/beanc.py compile examples/flce_fwd_v2.gbean --targets lean,cuda,rocm,cpu --check-lean --verify-strict

# Compile all backends including standalone PyTorch (standard mode):
python3 src/beanc.py compile examples/flce_fwd_v2.gbean --targets lean,cuda,rocm,cpu,pytorch --check-lean

# Export a specialised multi-schedule Pareto bundle (.so or .cuh + PyTorch wrapper):
python3 src/beanc.py bundle examples/gqa_flash_attn.bean --target cpu --dtypes f32,bf16 --out-dir out_bundle

# Inspect the auto-pruned per-node schedule schema (cuda, rocm, or cpu):
python3 src/beanc.py schema examples/fused_swiglu_linear.bean --target rocm
```

See [`docs/VERIFICATION_REPORT.md`](docs/VERIFICATION_REPORT.md) for the machine-checked Lean 4 `strict_v1` verification coverage (pinned to [`lean/lean-toolchain`](lean/lean-toolchain)), adversarial mutation tests, and trusted computing boundary.

## Licence

MIT License — Copyright (c) 2026 Hilbert Lam. See [`LICENSE`](LICENSE).
