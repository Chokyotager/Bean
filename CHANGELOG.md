# Changelog

All notable changes to `bean-lang` are documented in this file.

## [0.6.0] — 2027-01-02

### Major Additions
- **Self-Contained Packaging & Dynamic Lean Resolution (`bean_resources`, `bean_lean_runner`)**:
  - Wheels and sdists package all 37 Lean 4 sources, Lake configuration, toolchain metadata, and `runtime/` files without build caches (`.lake/`, `*.olean`).
  - Dynamic call-time workspace resolution (`lean_dir` arg -> `BEAN_LEAN_DIR` -> packaged `bean_resources/lean` auto-materialized to user cache -> repo checkout).
- **Modern PyTorch C++17/C++20 Extension Compatibility (`bean_bundle`)**:
  - Auto-selects C++17 or C++20 across generated `setup.py`, `CMakeLists.txt`, `nvcc`, and host CXX flags based on installed PyTorch/`ATen.h`, with explicit `--cpp-std` / `BEAN_TORCH_CPP_STANDARD` overrides.
- **High-Throughput PyTorch-Independent NVRTC Compiler (`bean_nvrtc`)**:
  - Content-addressed L1/L2 caching, persistent parallel `compile_batch` and shared-preamble `compile_fused_batch`, bounded LRU `CUmodule` unloading, and stable `compile`/`load`/`execute`/`inspect`/`release` APIs.
- **Formal Cross-Program Semantic Equivalence Certification (`bean_equiv` + `EquivCert.lean`)**:
  - Independently Lean-4-checked equivalence certificates (`prove_equivalence`, `verify_equivalence_certificate`, `compose_equivalence_certificates`) with strict `ArithmeticModel` separation (`BITWISE_IEEE`, `IEEE_FINITE`, `REAL_ALGEBRAIC`, cancellation-safe `FP_REFINEMENT`), unconditional `validateMLHop_sound`, and explicit `PROVED`/`DISPROVED`/`UNKNOWN`/`UNSUPPORTED` verdicts.
- **Split-K Skinny GEMV & Packed FP4 Hardening (`bean_lower`, `bean_emit`, `bean_fp4`)**:
  - Overflow-safe `u64` split-K indexing, `grid.z <= 65535` launch validation & safe fallback, explicit `relaxed_reassoc` atomic FP contracts, odd-length FP4 stream packing/unpacking, and architecture guards.
- **First-Class Computational Sparsity (`bean_sparse` + `SparseComp.lean`)**:
  - Composable dynamic block-sparse TC-MMA GEMM, block-indirect KV attention, hierarchical sparsity, stream compaction, conflict-aware gather/scatter, expert routing, bounded early exit, adaptive precision, and sparse backward — physically eliminating loads and FLOPs.
- **Stochastic Computation & Estimator Contracts (`bean_stochastic` + `Stochastic.lean`)**:
  - Reproducible counter-based RNG, unbiased non-power-of-two sampling, independent streams, importance sampling, Horvitz-Thompson, stratified, control variates, antithetic variates, randomized forward/backward kernels, and exact-rational Lean 4 unbiasedness certificates directly over `claimedWeights`.
- **Evolvable Numerical Representations (`bean_numrepr` + `NumRepr.lean`)**:
  - Composable `NumReprSpec` covering arbitrary packed bit widths (`1..16`), groupwise affine `bfe` direct arithmetic, nonstandard 5-bit sign-logarithmic direct exponent-addition arithmetic, residual+outlier codebooks, and hierarchical mixed-precision blocks.
- **Symbolic Computational Cost Algebra (`bean_cost` + `CostAlgebra.lean`)**:
  - Fuel-free Lean-4-checked multivariate polynomial cost dominance and joint equivalence + strict symbolic op reduction certificates for all positive dimensions.
- **Automatic Vocabulary Expansion (`bean_vocab`)**:
  - Alpha-canonical repeated subgraph mining, typed `.gbean v2`/`.cbean` capsule synthesis, Lean-certified semantic deduplication, cross-problem transplantation, and domain-agnostic `AdaptiveVocabController`.
- **Authoritative Incremental Compilation & Verification (`bean_incremental`)**:
  - Content-addressed per-stage typechecking, partial compilation, whole-program `CompositionCertificate` validation, authoritative default (`verify_evidence_mode="authoritative"`) replaying disk-loaded certificates in Lean 4, opt-in `trusted_local_cache` protected by keyed `0600` HMAC-SHA256 (`authoritative=False`), and `verify_external_evidence(...)`.
- **Proof-Producing Semantic Transformations (`bean_transform`)**:
  - Bidirectional algebraic, CSE, loop, and reduction transformations with strict arithmetic-model gating and non-monotone Lean-verified proof chains.
- **First-Class Numerical Approximation Contracts (`bean_approx` + `ApproxCert.lean`)**:
  - 8 evolvable approximation forms, exact recurrence/Lagrange conservative bounds across all built-in constructors (`exp`, `silu`, `rsqrt`, `rcp`), Lean-4-checked rational interval bounds (`validateApproxCert_sound`), and Lean-checked Lipschitz composition (`certify_composed_approx_lean`).
- **Generalised Computational Lifetimes & Reuse (`bean_lifetime` + `Lifetime.lean`)**:
  - Generic scope hierarchy (`compile_time` through `tile_workspace`), Lean-4-checked acyclicity/uniqueness/alias-disjointness and transitive hoisting legality, zero-stale-reuse dependency fingerprinting, explicit reset/rollback, and amortised symbolic cost analysis.
- **Genome Introspection, Neutrality & Composable Interfaces (`bean_introspect`, `bean_compose`, `beanc`)**:
  - 10-level identity spectra, dead-gene / unused-constant / inactive-knob detection, `ExecutableDeduplicator` preserving neutral genotype diversity, schedule transplantation with automatic repair diagnostics, and new CLI subcommands (`beanc introspect`, `beanc cost`, `beanc transforms`, `beanc equiv`).

### Verification & Soundness Summary
- **37 Lean 4 files**, **201/201 audited core theorems**, **0 `sorry`**, **0 `native_decide`**, **0 custom axioms** (`{Classical.choice, Quot.sound, propext}` only).
- **59/59** packaged `py-modules`, **0** core third-party dependencies (`dependencies = []`), **82/82** 3-way parity CI test suites.
- See [`docs/V06_RELEASE_READINESS.md`](docs/V06_RELEASE_READINESS.md), [`docs/V06_CAPABILITY_MATRIX.md`](docs/V06_CAPABILITY_MATRIX.md), [`docs/V06_SOUNDNESS_AUDIT.md`](docs/V06_SOUNDNESS_AUDIT.md), and [`docs/V06_REPORT.md`](docs/V06_REPORT.md).

## [0.5.3] and Earlier
- See git tags `v0.5.3`, `v0.5.2`, `v0.5.1`, `v0.5.0`, `v0.4.0` and [`docs/COMPLETION_MATRIX_V05.md`](docs/COMPLETION_MATRIX_V05.md).
