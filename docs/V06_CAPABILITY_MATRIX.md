# Bean v0.6 End-to-End Language Integration Capability Matrix

This document is the mandatory release-gate integration audit for Bean v0.6.
Every v0.6 capability (both foundational v0.6 Parts 0–7 and final pre-freeze expansion Parts 1–5) is audited across all **19 language, compiler, backend, verification, and tooling layers**.

## Classification Legend

| Status | Meaning |
|---|---|
| **COMPLETE** | First-class, end-to-end support exercised by automated tests (including real hardware execution where applicable). |
| **PARTIAL** | Real working subset implemented and tested; documented boundaries remain (e.g., programmatic AST builder rather than dedicated new `.bean` surface syntax, or generic Lean theorems rather than per-kernel concrete lowering proof). |
| **UNSUPPORTED** | Explicitly not implemented; raises structured error or returns `UNKNOWN` / `UNSUPPORTED`. |
| **N/A** | Not applicable to the capability (e.g., autodiff for packaging or genome introspection). |
| **EXP-UNVERIFIED** | Code generation / compilation succeeds, but physical hardware execution was not run in this environment (e.g., ROCm/AMD GPU hardware absent on this RTX 3050 host). |

> **Audit Discipline:**
> - A Python helper that emits a fixed example is NEVER classified as `COMPLETE` for general `.bean` syntax or general lowering.
> - A numerical Python reference implementation is NEVER classified as native GPU lowering.
> - A generic Lean 4 theorem is NEVER classified as concrete generated-kernel equivalence (`PARTIAL` unless concrete per-program proof exists).
> - Successful CUDA/ROCm compilation is NEVER classified as physical execution (`EXP-UNVERIFIED` when physical hardware was absent).

---

## Master 19-Layer Integration Matrix

| Capability | 1. `.bean` Syntax / AST | 2. Parser & Typecheck | 3. `.gbean` v2 | 4. `.cbean` Capsule | 5. MegaGraph | 6. Encode / Decode | 7. Mutate / Crossover | 8. Interpreter | 9. Shape / Resource | 10. CPU Lowering | 11. CUDA Lowering & Exec | 12. ROCm Lowering | 13. Other Backends (Triton/CuTe/Pallas) | 14. Autodiff | 15. Formal Verification (Lean 4) | 16. Serialization Round-Trip | 17. Public Python API | 18. CLI (`beanc`) | 19. Docs & Examples |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **P0 Wheel/Sdist Packaging & `BEAN_LEAN_DIR`** | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | COMPLETE | COMPLETE | EXP-UNVERIFIED | PARTIAL | N/A | COMPLETE | COMPLETE | COMPLETE (`bean_resources`, `bean_lean_runner`) | COMPLETE (`--lean-dir`) | COMPLETE |
| **P0 PyTorch C++17/C++20 `TORCH_LIBRARY`** | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | COMPLETE | COMPLETE (RTX 3050) | EXP-UNVERIFIED | N/A | N/A | N/A | COMPLETE | COMPLETE (`bean_bundle`) | COMPLETE (`beanc bundle --cpp-std`) | COMPLETE |
| **P1 High-Throughput `bean_nvrtc`** | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | COMPLETE | N/A | COMPLETE (RTX 3050, 1000+ warm) | N/A | N/A | N/A | N/A | COMPLETE | COMPLETE (`bean_nvrtc`) | PARTIAL | COMPLETE |
| **P2 Cross-Program Semantic Equivalence** | COMPLETE | COMPLETE | COMPLETE | PARTIAL (per-stage + composition check) | PARTIAL | COMPLETE | N/A | COMPLETE | COMPLETE | N/A | N/A | N/A | N/A | N/A | COMPLETE (`EquivCert.lean`, unconditional `validateMLHop_sound`) | COMPLETE | COMPLETE (`bean_equiv`) | COMPLETE (`beanc equiv`) | COMPLETE |
| **Part 0 Split-K GEMV & Packed FP4** | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE (RTX 3050; Blackwell PTX compile-checked) | EXP-UNVERIFIED | PARTIAL | PARTIAL | COMPLETE (`NextGenHW`, `KernelExecSound`) | COMPLETE | COMPLETE (`bean_fp4`, `bean_lower`) | COMPLETE | COMPLETE |
| **Part 1 Computational Sparsity** | COMPLETE (`if`, `mask`, `gather`, `scatter_add`, `contract_sp24`, `while_tile`, `absent`) | COMPLETE | COMPLETE | COMPLETE | PARTIAL | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE (RTX 3050 incl. block-indirect & hier sparse) | EXP-UNVERIFIED | PARTIAL | PARTIAL (sparse fwd+bwd) | PARTIAL (generic `SparseComp.lean` + concrete `IntervalSkip`/`Sparse24`) | COMPLETE | COMPLETE (`bean_sparse`) | PARTIAL | COMPLETE |
| **Part 2 Stochastic Computation & Estimators** | COMPLETE (`rand_u01`, `rand_norm`, `rand_idx`) | COMPLETE | COMPLETE | PARTIAL | PARTIAL | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE (RTX 3050 fwd+bwd `scatter_add`) | EXP-UNVERIFIED | UNSUPPORTED | PARTIAL (straight-through / sparse bwd) | PARTIAL (exact discrete `Stochastic.lean`; FP rounding separate) | COMPLETE | COMPLETE (`bean_stochastic`) | PARTIAL | COMPLETE |
| **Part 3 Evolvable Numerical Representations** | COMPLETE (`bfe`, `bfi`, `bit_xor`, `shl`, `shr`, `quant_*`, `dequant*`) | COMPLETE | COMPLETE | PARTIAL | PARTIAL | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE (RTX 3050 3b affine & 5b sign-log) | EXP-UNVERIFIED | UNSUPPORTED | PARTIAL (`straight_through`) | PARTIAL (`NumRepr.lean` concrete layout + generic direct-dot) | COMPLETE | COMPLETE (`bean_numrepr`) | PARTIAL | COMPLETE |
| **Part 4 Symbolic Cost Algebra** | COMPLETE (analyzes full `.bean` AST) | COMPLETE | COMPLETE | PARTIAL (per-stage sum) | PARTIAL | N/A | N/A | N/A | COMPLETE | PARTIAL (`analyze_lowered_cost`) | PARTIAL (`analyze_lowered_cost`) | EXP-UNVERIFIED | UNSUPPORTED | N/A | COMPLETE (fuel-free `CostAlgebra.lean` + `validateEquivCostReduction_sound`) | COMPLETE | COMPLETE (`bean_cost`) | COMPLETE (`beanc cost`) | COMPLETE |
| **Part 5 Automatic Vocabulary Expansion** | COMPLETE (inlines/extracts valid `.bean`) | COMPLETE | COMPLETE | COMPLETE | N/A | COMPLETE | COMPLETE (`AdaptiveVocabController`) | COMPLETE | COMPLETE | COMPLETE | COMPLETE | EXP-UNVERIFIED | N/A | N/A | PARTIAL (semantic dedup via `bean_equiv`) | COMPLETE | COMPLETE (`bean_vocab`) | PARTIAL | COMPLETE |
| **Part 6 Incremental Compile & Verify** | COMPLETE | COMPLETE | COMPLETE | COMPLETE (multi-stage DAG + `CompositionCertificate`) | PARTIAL | COMPLETE | N/A | COMPLETE | COMPLETE | COMPLETE | COMPLETE (content-addressed cache) | EXP-UNVERIFIED | N/A | N/A | COMPLETE (`authoritative` Lean replay + keyed HMAC `trusted_local_cache` + `verify_external_evidence`) | COMPLETE (atomic `flock`+`fsync`) | COMPLETE (`bean_incremental`) | PARTIAL | COMPLETE |
| **Exp 1 Proof-Producing Semantic Transforms** | COMPLETE | COMPLETE | COMPLETE | PARTIAL (per-stage) | N/A | COMPLETE | COMPLETE (`sample_equivalent_mutation`) | COMPLETE | COMPLETE | COMPLETE | COMPLETE | EXP-UNVERIFIED | PARTIAL | N/A | COMPLETE (Lean-checked via `bean_equiv` + `CostAlgebra`) | COMPLETE | COMPLETE (`bean_transform`) | COMPLETE (`beanc transforms`) | COMPLETE |
| **Exp 2 Numerical Approximation Contracts** | PARTIAL (emits valid `.bean` AST from `ApproxSpec`) | COMPLETE | PARTIAL (encodable via `gbean_v2`) | PARTIAL | UNSUPPORTED | PARTIAL | COMPLETE (`mutate_approx_spec`) | COMPLETE | COMPLETE | COMPLETE | COMPLETE (RTX 3050 `exp`/`silu`/`rsqrt`) | EXP-UNVERIFIED | UNSUPPORTED | PARTIAL (derivative contract declared; autodiff via `bean_grad` for smooth polys) | COMPLETE for rational polys (`ApproxCert.lean` `validateApproxCert_sound`); PARTIAL/ANALYTIC for rational/piecewise/NR | COMPLETE (exact IEEE-754 hex + Fraction) | COMPLETE (`bean_approx`) | PARTIAL | COMPLETE |
| **Exp 3 Generalised Computational Lifetimes** | PARTIAL (stage `.bean` programs composed in `LifetimeGraph`) | COMPLETE | PARTIAL | PARTIAL (maps onto `.cbean` `state_sig`/`mut_state`) | PARTIAL | PARTIAL | PARTIAL (`hoist_binding`) | COMPLETE (`LifetimeRuntime`) | COMPLETE (`analyze_lifetime_cost`) | COMPLETE (per-stage) | COMPLETE (per-stage) | EXP-UNVERIFIED | UNSUPPORTED | UNSUPPORTED | PARTIAL (`Lifetime.lean` concrete `checkHoistLegal` + generic invariance/amortisation) | COMPLETE | COMPLETE (`bean_lifetime`) | PARTIAL | COMPLETE |
| **Exp 4 Genome Introspection & Neutrality** | COMPLETE | COMPLETE | COMPLETE | COMPLETE | PARTIAL | COMPLETE | N/A | N/A | COMPLETE | COMPLETE | COMPLETE (incl. NVRTC CUBIN hash) | EXP-UNVERIFIED | UNSUPPORTED | N/A | N/A (explicitly never conflates hash with formal proof) | COMPLETE | COMPLETE (`bean_introspect`) | COMPLETE (`beanc introspect`) | COMPLETE |
| **Exp 5 Composable Algo & Schedule Interfaces** | COMPLETE | COMPLETE | PARTIAL | PARTIAL | PARTIAL | PARTIAL | COMPLETE (`mutate_schedule_deterministic`, `transplant_schedule`) | COMPLETE | COMPLETE | COMPLETE | COMPLETE | EXP-UNVERIFIED | UNSUPPORTED | N/A | N/A (delegates math proof to `bean_equiv`) | COMPLETE | COMPLETE (`bean_compose`) | PARTIAL (`beanc schema`) | COMPLETE |

---

## Key Gaps Closed During Part 6

1. **CLI Exposure (`src/beanc.py`)**: Added first-class `beanc introspect`, `beanc cost`, `beanc transforms`, and `beanc equiv` subcommands emitting deterministic JSON reports for `.bean`, `.gbean`, and `.cbean` inputs.
2. **Exact-Lossless Serialization & Cross-Layer Interop**: Verified `.bean` <-> `.gbean v2` <-> `.cbean` <-> `bean_introspect` <-> `bean_compose` <-> `bean_transform` <-> `bean_equiv` <-> `bean_cost` <-> `bean_nvrtc` composition without disconnected parallel IRs.

## Honest Remaining Boundaries (Documented, Not Hidden)

1. **ROCm Physical Execution (`EXP-UNVERIFIED`)**: ROCm HIP source emission (`emit_rocm`) is tested structurally, but no physical AMD GPU is present in this environment (NVIDIA RTX 3050 `sm_86` only).
2. **Surface `.bean` Keyword Syntax for Approximation Contracts & Lifetime Scopes (`PARTIAL`)**: Approximation contracts (`ApproxContract`/`ApproxSpec`) and computational lifetimes (`LifetimeGraph`/`LifetimeBinding`) operate on real, parsed, type-checked `.bean` stage programs via structured Python/JSON specifications rather than adding breaking keywords to the `.bean` grammar or bumping `.gbean` past v2.
3. **Concrete Kernel-Level Formal Proofs for Stochastic / Approx FP Rounding (`PARTIAL`)**:
   - `Stochastic.lean` certifies exact finite discrete expectation/unbiasedness; physical Philox/SplitMix PRNG equidistribution and IEEE-754 rounding are explicitly separated from the mathematical theorem.
   - `ApproxCert.lean` machine-checks exact rational polynomial bounds `|P_approx(x) - P_ref(x)| <= epsPoly` and `epsPoly + epsTrunc <= totalEps` over all `x in [lo, hi]`; finite-precision implementation rounding (`impl_rounding_ulp`) is explicitly tracked as a separate assumption and never conflated with real-arithmetic error.
4. **Alternative DSL Backends (Triton / CuTe / Pallas)**: Do not yet lower `rand_*` stochastic intrinsics, `bfe`/`bfi` custom packed bitfields, or `ApproxSpec` LUT/range-reduction metadata directly; CPU and CUDA backends are the primary complete lowering targets for v0.6.
