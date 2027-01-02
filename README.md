# Bean 🫘

Bean is a semantics-driven kernel and bounded algorithmic language (`.bean`) with a **100% total evolvable byte-genome form (`.gbean`)** that lowers a typed mathematical AST into executable `KernelIR` and `TileProgramIR`, compiling simultaneously to **Lean 4**, **CUDA**, **ROCm/HIP**, **CPU (OpenMP + SIMD)**, **Triton**, **CuTe DSL (`cutlass.cute`)**, **JAX Pallas (`jax.experimental.pallas`)**, and **standalone PyTorch** — with **100% Python stdlib core (`dependencies = []`)**.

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

## `.cbean` Operator Capsules

While `.gbean` (`version 2`) remains the 100% total byte-genome format for individual leaf kernels, Bean v0.5 introduces `.cbean` **Operator Capsules** ([`src/bean_cbean.py`](src/bean_cbean.py)) for evolving multi-stage operators on top of `MegaGraph` without compromising `.gbean` totality or bloating single-kernel genomes:

- **Fixed `io_sig` vs. Evolvable `state_sig` & Persistent `mut_state`**: Keeps the external operator signature (`A -> C`) invariant under evolution while allowing arbitrary mixed-dtype internal state tensors (`u32`, `bf16`, `f16`, `f32`, `f8e4m3`, `i8`, `i4x2`, `f4e2m1x2`) and 256B-aligned persistent arena slots disjoint from transient scratch.
- **Multi-Stage `fwd_dag` & Decoupled `bwd_dag`**: Composes `1..N` `.gbean v2` leaf stages (with in-tile SMEM handoffs) alongside vendor `MegaExternNode`s (`cublaslt_gemm` and `cusparselt_matmul` with pre-capture plan caching, workspace checks, and 2:4 compression), plus an optional independent backward DAG.
- **Universal Machine Atoms & Bounded Control**: Exposes low-level `u32` bit-slice/pack ops (`bfe`, `bfi`, `fshl`, `fshr`, `popc`, `bit_xor`), portable 32-lane active-mask `warp_lut`, `CuTeLayout` tuples, fuel-bounded `while_tile` / `if_tile` control, and the full physically legal `ScheduleIR` space.
- **Lean 4 Safety & Outside-TCB `prepare`**: Verified in [`lean/Bean/Verified/CBean.lean`](lean/Bean/Verified/CBean.lean) (bounded termination, SMEM budgets, 256B `mut_state` disjointness, `CuTeLayout` bounds, exact 32-bit `bfi32`, and DAG acyclicity). Structural host buffer materialisation (`zeros`, `ones`, `copy`, `custom`) and any downstream `prepare_hook` run strictly outside the Lean TCB (`prepare_outside_tcb = True`).

[`examples/packed_linear.cbean`](examples/packed_linear.cbean) — minimal `.cbean` capsule composing a `u32` bit-unpacking `.gbean v2` leaf (`bfe`) with a `cublaslt_gemm` extern in `fwd_dag` and a decoupled `bwd_dag`:

```text
cbean 1
capsule packed_linear
io_sig (A:f32[M,K]) -> (C:f32[M,N])
state_sig (P_codes:u32[N,K], P_scale:f32[N], P_bwd:f32[K,N])
mut_state (running_amax:f32[N])
capsule_json <<EOF
{ ... "fwd_dag": [st0_unpack (gbean_v2), st1_gemm (cublaslt_gemm)], "bwd_dag": [bwd0_dx (gbean_v2)] ... }
EOF
```

Decompiling with `python3 src/beanc.py decompile examples/packed_linear.cbean` inspects the full capsule DAG and expands each embedded `.gbean v2` leaf:

```text
// Bean .cbean Operator Capsule: packed_linear
// io_sig:    (A: f32[M, K]) -> (C: f32[M, N])
// state_sig: (P_codes: u32[N, K] (init=zeros), P_scale: f32[N] (init=ones), P_bwd: f32[K, N] (init=copy))
// mut_state: (running_amax: f32[N] (align=256B))

// === fwd_dag: packed_linear_fwd (2 stage(s)) ===
// Stage [0] st0_unpack (gbean_v2, fuse_group=None, in={'Q_u32': 'P_codes', 'Scale': 'P_scale'}, out={'W_f32': 'H_w'})
bean unpack_u32_deq(Q_u32: u32[N, K], Scale: f32[N]) -> (W_f32: f32[N, K]) { ... }

// Stage [1] st1_gemm (extern=cublaslt_gemm, workspace=4096B, in={'A': 'A', 'B': 'H_w'}, out={'D': 'C'}, ...)

// === bwd_dag: packed_linear_bwd (1 stage(s)) ===
// Stage [0] bwd0_dx (gbean_v2, fuse_group=None, in={'W_bwd': 'P_bwd', 'dC': 'dC'}, out={'dA': 'dA'})
bean bwd_dx(dC: f32[M, N], W_bwd: f32[K, N]) -> (dA: f32[M, K]) { ... }
```

## Examples & Scheduling

[`examples/`](examples/) includes paired `.bean` and `.gbean` implementations covering **ML kernels** (FLCE forward/backward, RMSNorm + SwiGLU forward/backward, FlashAttention & 4D GQA FlashAttention, LayerNorm + GELU, BF16 Tensor Core linear + GELU, online Softmax, fused SwiGLU linear, 4D RoPE, and 3D GroupNorm) as well as **bounded stateful meta-optimisers** (`meta_anneal_opt`, `meta_pop_opt`). The universal ISA also supports FlexAttention masks with `absent`, sparse `TopK(K)` FFNs, segmented `scan_fold` recurrences, `Welford`/`Min`/`ArgMin`/`ArgMax`/`Entropy`/N-ary `Product(...)` monoids, stable nonlinearities, quantisation (`quant_i8`), bitwise ops, `outer`/`permute`/`sort`, and gradient primitives (`stop_grad`, `straight_through`, `scatter_add`).

Hardware schedules (`@cuda`, `@rocm`, `@cpu`) are cleanly separated from mathematical semantics and expose multi-warp Tensor Core CTA tiling (`16×16` up to `128×128`), generalised `NN`/`NT`/`TN`/`TT` contractions, gather-indexed and CSR-ragged contractions, native BF16/FP16/FP8 shared memory with XOR bank-conflict swizzles, 1–4 stage `cp.async` + `ldmatrix` pipelines (with portable `<sm_80`/ROCm fallbacks and CDNA MFMA / Hopper `sm_90a` TMA+WGMMA / Blackwell `sm_100a`/`sm_120a` FP4 backends), Pattern-2B fused GEMM + online FP8 `amax`/requantisation epilogues, deterministic Split-K and Pattern-2 Split-V, persistent/swizzled CTA traversal, `reg_pack` and vectorised SMEM epilogues, generalised 2D block-mask / Prefix-LM / Sink+Window / Doc-ID two-phase Pattern-4 FlashAttention/GQA, formally verified compositional and hybrid `MegaExternNode` CUDA-Graph megakernels (with 256B-aligned unified arenas, chunked `dynamic_ready`/`work_steal` schedulers, parallel `MegaParamTableLoop` reductions, and compact 2D SMEM handoffs), in-process `ctypes` NVRTC JIT (`bean_nvrtc.py`), zero-Python-overhead C++17 `TORCH_LIBRARY` (`CUDA`+`Meta`+C ABI) export, multi-GPU collective graphs, proof-producing exact `1.00x` `CertifiedOpt v2` (`ScheduleIR` + Top-$k$ prune-and-measure + `MegaOpt.lean` fusion-cut optimality), automatic inactive-knob pruning, canonicalisation, zero-spill compile gating, and pre-compilation hardware resource gating. See [`docs/COMPLETION_MATRIX_V05.md`](docs/COMPLETION_MATRIX_V05.md) for the v0.5.0 matrix and [`docs/V06_CAPABILITY_MATRIX.md`](docs/V06_CAPABILITY_MATRIX.md), [`docs/V06_REPORT.md`](docs/V06_REPORT.md), [`docs/V06_SOUNDNESS_AUDIT.md`](docs/V06_SOUNDNESS_AUDIT.md), and [`docs/V06_RELEASE_READINESS.md`](docs/V06_RELEASE_READINESS.md) for the complete v0.6 pre-freeze capabilities, formal Lean 4 verification guarantees (37 Lean files, 201 audited core theorems, 0 `sorry`, 0 `native_decide`), adversarial soundness audit, and 19-layer integration matrix.

### v0.6 First-Class Algorithmic & Verifiable Capabilities

- **Proof-Producing Semantic Transformations (`bean_transform`)**: Bidirectional algebraic, CSE, loop, and reduction transformations with strict arithmetic-model gating (`BITWISE_IEEE`, `IEEE_FINITE`, `REAL_ALGEBRAIC`, `FP_REFINEMENT`) and non-monotone Lean-4-checked proof chains (`beanc transforms`, `beanc equiv`).
- **Numerical Approximation Contracts (`bean_approx` + `ApproxCert.lean`)**: First-class approximation contracts, 8 evolvable implementation forms (`polynomial`, `rational`, `piecewise`, `lut_interp`, `range_reduced`, `iterative_refinement`, `mixed_precision`, `adaptive_conditional`), Lipschitz composition, and Lean-4-checked rational interval bounds explicitly separated from implementation FP rounding.
- **Generalised Computational Lifetimes (`bean_lifetime` + `Lifetime.lean`)**: Generic scope hierarchy (`compile_time` through `tile_workspace`), Lean-verified pure hoisting, dependency-fingerprinted zero-stale-reuse caching, explicit reset/rollback, and amortised symbolic cost analysis.
- **Computational Sparsity, Stochastic Estimators & Evolvable Numerical Representations (`bean_sparse`, `bean_stochastic`, `bean_numrepr`)**: Dynamic block-indirect sparsity physically eliminating loads/FLOPs, counter-based reproducible stochastic estimators with Lean-checked exact finite-distribution unbiasedness, and arbitrary bit-width packed representations (`bfe`/`bfi`) executing directly on CPU and CUDA.
- **Symbolic Cost Algebra, Vocabulary Expansion, Genome Introspection & Composable Interfaces (`bean_cost`, `bean_vocab`, `bean_introspect`, `bean_compose`, `bean_incremental`)**: Fuel-free Lean-checked cost dominance (`beanc cost`), adaptive capsule mining, 10-level identity spectra & executable deduplication preserving neutral diversity (`beanc introspect`), schedule transplantation with automatic repair diagnostics, and authenticated incremental verification (`bean_inc_cache_v2`).

## Installation & Usage

Install `bean-lang` (`0.6.0`, 100% pure Python stdlib core with packaged `lean/` and `runtime/` resources):

```bash
pip install bean-lang==0.6.0
beanc --version   # beanc 0.6.0
```

Formal verification requires Lean 4 (`lake`); native GPU execution requires CUDA (`nvcc` + NVRTC) for NVIDIA GPUs or ROCm (`hipcc` + HIPRTC) for AMD GPUs; CPU compilation requires `g++`.

```bash
# Inspect 10-level identity spectrum, symbolic cost algebra, proof-producing transforms, or equivalence:
beanc introspect examples/flce_fwd.bean --target cpu
beanc cost examples/flce_fwd.bean --dims BT=64,V=128,D=64
beanc transforms examples/flce_fwd.bean --model real_algebraic
beanc equiv ref.bean cand.bean --model real_algebraic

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

# Decompile any .gbean or .bean file into standalone PyTorch, CuTe DSL, or JAX Pallas:
python3 src/beanc.py decompile examples/flce_fwd_v2.gbean --to pytorch
python3 src/beanc.py decompile examples/flce_fwd_v2.gbean --to cute
python3 src/beanc.py decompile examples/flce_fwd_v2.gbean --to pallas

# Compile to Lean 4 (checked), CUDA, ROCm/HIP, and CPU with opt-in strict_v1 formal translation validation
# (strict_v1 fails closed on DSL targets unless --allow-structural-dsl-cert is explicitly opted in):
python3 src/beanc.py compile examples/flce_fwd_v2.gbean --targets lean,cuda,rocm,cpu --check-lean --verify-strict

# Compile CuTe DSL & JAX Pallas with static structural + Lean CuTeLayout certification:
python3 src/beanc.py compile examples/bf16_linear_gelu.bean --targets cute,pallas --verify-strict --allow-structural-dsl-cert

# Compile all backends including standalone PyTorch, Triton, CuTe DSL, and JAX Pallas (standard mode):
python3 src/beanc.py compile examples/flce_fwd_v2.gbean --targets lean,cuda,rocm,cpu,pytorch,triton,cute,pallas --check-lean

# Compile and Lean-verify a `.cbean` Operator Capsule (hybrid CUDA + manifest), or inspect its DAG:
python3 src/beanc.py compile examples/packed_linear.cbean --verify-strict --out-dir out_cbean
python3 src/beanc.py decompile examples/packed_linear.cbean

# Export a specialised multi-schedule Pareto bundle (.so / .cuh + PyTorch wrapper, or C++17/C++20 TORCH_LIBRARY ABI):
python3 src/beanc.py bundle examples/gqa_flash_attn.bean --target cpu --dtypes f32,bf16 --out-dir out_bundle
python3 src/beanc.py bundle examples/bf16_linear_gelu.bean --target cuda --dtypes bf16 --out-dir out_bundle --export-cpp-torch-ext out_cpp_ext --cpp-std auto

# Certify exact 1.00x global schedule optimality in Lean 4:
python3 src/beanc.py certify-opt --workload gemm --hw h100 --eps 1.00 --verify-lean

# Inspect the auto-pruned per-node schedule schema (cuda, rocm, or cpu):
python3 src/beanc.py schema examples/fused_swiglu_linear.bean --target rocm
```

## Packaging, High-Throughput NVRTC & Cross-Program Equivalence Certification

- **Self-Contained Wheel Packaging & Dynamic Lean Workspace Resolution** ([`src/bean_resources/__init__.py`](src/bean_resources/__init__.py), [`src/bean_lean_runner.py`](src/bean_lean_runner.py)):
  - Wheels and sdists package `lean/` sources, `lakefile.lean`, `lean-toolchain`, and `runtime/` headers/sources under `bean_resources` without build caches (`.lake/`, `*.olean`, `build/`).
  - `bean_verify_strict` and `bean_lean_runner.resolve_lean_dir()` resolve the Lean workspace dynamically at call time with precedence: explicit `lean_dir` argument -> `BEAN_LEAN_DIR` environment variable -> installed package resources -> repository checkout fallback.
- **Modern PyTorch C++17 / C++20 Compatibility** ([`src/bean_bundle.py`](src/bean_bundle.py)):
  - `export_cpp_torch_extension(..., cpp_std="auto" | "c++17" | "c++20")` inspects the installed PyTorch `ATen/ATen.h` header guard (`__cplusplus < 202002L` vs `201703L`) and version (`>= 2.13` -> C++20, older -> C++17), applying the selected standard consistently across generated `setup.py`, `CMakeLists.txt`, `nvcc`, and host CXX flags, with explicit `--cpp-std` / `BEAN_TORCH_CPP_STANDARD` overrides.
- **High-Throughput Evolutionary NVRTC Compilation** ([`src/bean_nvrtc.py`](src/bean_nvrtc.py), [`examples/p1_nvrtc_evo_demo.py`](examples/p1_nvrtc_evo_demo.py), [`scripts/bench_nvrtc_evolution.py`](scripts/bench_nvrtc_evolution.py)):
  - Pure stdlib, PyTorch-independent `NvrtcEngine` with cached `libnvrtc`/`libcuda` handles, zero-header fast path + virtual in-memory standard headers, bounded LRU L1 memory + L2 disk content-addressed caches, persistent thread-pool parallel `compile_batch` and shared-preamble `compile_fused_batch`, and bounded LRU GPU `CUmodule` unloading.
  - Stable public APIs: `bean_nvrtc.compile`, `compile_batch`, `compile_fused_batch`, `load`, `execute`, `inspect`, `release`.
- **Formal Cross-Program Semantic Equivalence Certification** ([`src/bean_equiv.py`](src/bean_equiv.py), [`lean/Bean/Verified/EquivCert.lean`](lean/Bean/Verified/EquivCert.lean), [`examples/p2_equiv_cert_demo.py`](examples/p2_equiv_cert_demo.py)):
  - Public APIs `prove_equivalence(reference, candidate, arithmetic_model, assumptions)`, `verify_equivalence_certificate(reference, candidate, certificate)`, and `compose_equivalence_certificates(...)`.
  - Separates untrusted proof discovery (proof-producing equality saturation, algebraic rewrite search, multi-stage `MegaGraph`/`.cbean` composition, index/`CuTeLayout` proofs, reduction transformations, stateful `SrcAlgProg` proofs, and counterexample falsification) from deterministic, independently reproducible Lean 4 proof checking with SHA-256 bindings and `#print axioms` audits.
  - Explicitly distinguishes `BITWISE_FP_EQUIVALENCE`, `MATHEMATICAL_EQUIVALENCE`, `FP_REFINEMENT_BOUNDED`, `STRUCTURAL_SAFETY_ONLY` (never accepted as semantic equivalence), and `EMPIRICAL_NUMERICAL_ONLY` (never accepted as semantic equivalence), as well as `PROVED`, `DISPROVED` (with concrete counterexample), `UNKNOWN`, and `UNSUPPORTED`.

See [`docs/VERIFICATION_REPORT.md`](docs/VERIFICATION_REPORT.md) for the machine-checked Lean 4 `strict_v1` verification coverage (pinned to [`lean/lean-toolchain`](lean/lean-toolchain)), adversarial mutation tests, and trusted computing boundary.

## Bean v0.6 — Expressive Algorithmic Discovery, Verification & Scaling

Bean v0.6 expands the class of algorithms that evolution can express, compile, and formally verify (see [`docs/V06_IMPLEMENTATION.md`](docs/V06_IMPLEMENTATION.md), [`docs/V06_REPORT.md`](docs/V06_REPORT.md), and the adversarial soundness audit in [`docs/V06_SOUNDNESS_AUDIT.md`](docs/V06_SOUNDNESS_AUDIT.md)):

- **Split-K & Packed FP4 Regression Hardening** (`src/bean_lower.py`, `src/bean_emit.py`, `src/bean_fp4.py`, `runtime/bean_run_cuda.cu`): overflow-safe `u64` split-K batch indexing, `grid.z <= 65535` launch validation & safe fallback, explicit `relaxed_reassoc` atomic FP contracts, and odd-length `pack_e2m1_stream`/`unpack_e2m1_stream`.
- **First-Class Computational Sparsity** ([`src/bean_sparse.py`](src/bean_sparse.py), [`lean/Bean/Verified/SparseComp.lean`](lean/Bean/Verified/SparseComp.lean)): composable, evolvable sparsity that physically eliminates loads and FLOPs (dynamic block-sparse TC-MMA GEMM, block-indirect KV attention, hierarchical sparsity, stream compaction, gather/scatter, expert routing, bounded early exit, adaptive precision, and sparse backward).
- **Stochastic Computation & Estimator Contracts** ([`src/bean_stochastic.py`](src/bean_stochastic.py), [`lean/Bean/Verified/Stochastic.lean`](lean/Bean/Verified/Stochastic.lean)): counter-based RNG, independent random streams, sampling with/without replacement, importance sampling, Horvitz-Thompson, stratified, control variates, antithetic variates, randomized forward/backward kernels, and exact-rational Lean 4 unbiasedness certificates.
- **Evolvable Numerical Representations** ([`src/bean_numrepr.py`](src/bean_numrepr.py), [`lean/Bean/Verified/NumRepr.lean`](lean/Bean/Verified/NumRepr.lean)): unified `NumReprSpec` covering arbitrary bit widths (`1..16`), packed `u32` storage contracts, groupwise affine (`bfe` direct int-domain Bean kernel), nonstandard 5-bit sign-logarithmic direct exponent-addition arithmetic, 2b codebook + 2b residual + FP32 outlier channels, and hierarchical mixed-precision blocks.
- **Symbolic Computational Cost Algebra** ([`src/bean_cost.py`](src/bean_cost.py), [`lean/Bean/Verified/CostAlgebra.lean`](lean/Bean/Verified/CostAlgebra.lean)): GPU-free multivariate polynomial cost analysis across `ABSTRACT_LOGICAL`, `LOWERED_IR`, `ESTIMATED_PHYSICAL`, and `MEASURED_HARDWARE` layers, plus joint Lean 4 certificates proving both equivalence and strict symbolic op reduction for all positive dimensions.
- **Automatic Vocabulary Expansion** ([`src/bean_vocab.py`](src/bean_vocab.py)): alpha-canonical repeated subgraph mining, typed `.gbean v2`/`.cbean`-compatible capsule synthesis, Lean-certified semantic deduplication, complexity-aware pruning, cross-problem transplantation, and hierarchical mutation/crossover.
- **Incremental Compilation & Verification** ([`src/bean_incremental.py`](src/bean_incremental.py)): content-addressed per-stage typechecking, partial lowering/CUDA codegen, batched parallel Lean 4 verification, persistent caching, and strict dependency-aware invalidation across assumptions, arithmetic models, layouts, bindings, schedules, and compiler/verifier versions.

## Licence

MIT License — Copyright (c) 2026 Hilbert Lam. See [`LICENSE`](LICENSE).
