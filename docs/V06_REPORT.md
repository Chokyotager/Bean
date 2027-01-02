# Bean v0.6 — Final Verification, Capability, Benchmark & Acceptance Report

> **Repository:** `/data/a/Bean` (branch `main`, local reviewable commits — no PyPI release or external publish performed)  
> **Hardware Tested:** NVIDIA GeForce RTX 3050 (`sm_86`, 20 SMs, 8 GB VRAM), CUDA 12.4 Toolkit, GCC 13.3.0, Python 3.11 (`torch 2.6.0+cu124`), Lean 4 (`v4.36.0`).  
> **Untested Hardware (Explicitly Distinguished):** AMD ROCm/HIP GPUs, NVIDIA Hopper (`sm_90`) / Blackwell (`sm_100`/`sm_120`), and CUDA 12.5+ PTX 8.5 `.sp::ordered_metadata` hardware were **not** physically present; ROCm, Hopper/Blackwell FP4, and PTX 8.5 paths were validated via code-generation, structural, and architecture-guard tests only.

---

## 1. End-to-End Acceptance Demonstrations (7 / 7 Real Executable Bean Programs)

Reproducible command:
```bash
export PATH="$HOME/.elan/bin:/usr/local/cuda/bin:$PATH"
python tests/test_v06_p7_acceptance.py
```

| # | Requirement | Executable Program / Module | Verified Result | Execution Target |
|---|---|---|---|---|
| **1** | Dynamically sparse MatMul that physically skips computation | `bean_sparse.build_dynamic_block_sparse_gemm_bean` (block-indirect Pattern-2 TC-MMA) | **PASS** — 50% FLOPs & loads physically eliminated (`sparse_flops = dense_flops / 2`); skipped blocks poisoned with `1e6` remain 100% untouched | CPU interpreter (`max_err < 1e-3`) **and** physical RTX 3050 CUDA TC-MMA (`max_err = 0.00301`) |
| **2** | Sparse attention with block-indirect KV loads | `bean_sparse.build_sparse_block_attention_bean` (`OnlineSoftmax(D)` over active KV blocks) | **PASS** — unselected KV blocks poisoned with `1e6` remain 100% untouched | CPU interpreter (`max_err < 1e-4`) **and** physical RTX 3050 CUDA (`max_err = 0.00024`) |
| **3** | Formally certified unbiased stochastic matrix/gradient estimator | `bean_stochastic.build_importance_sparse_matmul_bean` + `_bwd_da` + `certify_sparse_estimator_lean` | **PASS** — Exact expectation matches dense matmul (`E[fwd_err] = 0.0`) & exact gradient `dA = dC @ W` (`E[bwd_err] = 0.0`); Lean 4 proves unbiasedness (`Bean.Verified.Stochastic.validateSparseEstimatorCert_sound`) | CPU interpreter + Lean 4 (`propext`, `Classical.choice`, `Quot.sound`) |
| **4** | Nonstandard packed numerical representation with direct arithmetic | `bean_numrepr.make_5bit_sign_log_spec` (direct add-exponent mul) + `build_packed_bitfield_direct_dot_bean(3)` (`u32` `bfe` + affine int-domain `Product(Sum,Sum,Sum)` dot) | **PASS** — 5-bit sign-log direct dot matches exact (`err = 0.0`); 3-bit packed `bfe` Bean kernel computes `-0.2500 == -0.2500`; Lean 4 verifies storage layout & packing soundness (`Bean.Verified.NumRepr`) | Python + Bean CPU interpreter + Lean 4 |
| **5** | Two mathematically equivalent computations with a certified reduction in work | `bean_cost.certify_cost_reduction_lean`: `A[i]*X[i] + A[i]*Z[i]` (`3*N` ops) vs `A[i]*(X[i] + Z[i])` (`2*N` ops) | **PASS** — Identical execution (`err < 1e-6`) **and** joint Lean 4 proof (`Bean.Verified.CostAlgebra.validateEquivCostReduction_sound`) of equivalence AND strict cost reduction `2*N < 3*N` for **all** `N >= 1` | Bean CPU interpreter + Lean 4 (`propext`, `Classical.choice`, `Quot.sound`) |
| **6** | Automatically extracted capsule reused by a different evolved program | `bean_vocab.LocalVocabulary.mine_from_programs` -> `transplant_vocabulary` -> `cap.inline(...)` | **PASS** — `(* $0 (sigmoid $0))` automatically mined across training tasks, transplanted, and executed inside a new target program `silu(P) * silu(Q)` (`err < 1e-6`) | Bean CPU interpreter + `.gbean v2` round-trip |
| **7** | Incremental verification with demonstrably correct reuse & invalidation | `bean_incremental.IncrementalEngine.incremental_verify_equivalence` | **PASS** — 1-stage mutation reuses `3/4` Lean 4 proofs and re-verifies only stage 2; switching arithmetic model to `BITWISE_IEEE` invalidates `4/4` proofs and rejects distributive factoring | Parallel Lean 4 + persistent disk cache |

---

## 2. Explicit Capability Matrix

Legend: **Complete** (implemented, tested end-to-end) · **Partial** (implemented for a documented subset) · **Unsupported** (explicitly rejected / out of scope) · **Exp. Unverified** (emitted/tested structurally, hardware not locally available).

| Capability / Feature | Parse | Typecheck | `.gbean v2` Genome | Mutation / Evo | Lowering (`KernelIR`) | CPU Exec | CUDA Exec (RTX 3050) | ROCm / Hopper / Blackwell | Differentiation | Lean 4 Verification |
|---|---|---|---|---|---|---|---|---|---|---|
| **P0 Packaging & Dynamic `LEAN_DIR`** | Complete | Complete | Complete | Complete | Complete | Complete | Complete | Exp. Unverified | Complete | Complete (isolated wheel+sdist verified) |
| **P0 Modern PyTorch C++17/C++20 Ext.** | N/A | N/A | N/A | N/A | Complete (`bean_bundle`) | Complete | Complete (`TORCH_LIBRARY` verified) | Exp. Unverified | N/A | N/A |
| **P1 High-Throughput `bean_nvrtc`** | N/A | N/A | N/A | Complete | Complete | N/A | Complete (benchmarked on RTX 3050) | Unsupported (CUDA-only) | N/A | N/A |
| **P2 Cross-Program Equivalence (`bean_equiv`)** | Complete | Complete | Complete | Independent | N/A | Complete | N/A | N/A | Partial (via VJP) | Complete (`EquivCert.lean`, 10 thms; unknown/unsupported fail closed) |
| **Part 0 Split-K Skinny GEMV / TC GEMM** | Complete | Complete | Complete | Complete | Complete (`grid.z <= 65535`, `u64` safe) | Complete | Complete (10/10 asymmetric/batch/odd) | Exp. Unverified (ROCm emitter guarded) | Partial | Complete (`MegaSound.lean` + atomic FP contract `relaxed_reassoc`) |
| **Part 0 Packed FP4 (`f4e2m1x2`)** | Complete | Complete | Complete | Complete | Complete (`pack/unpack_e2m1_stream`) | Complete | Partial (scalar/packed unpack; sm_100 MMA guarded) | Exp. Unverified (Blackwell `sm_100`/`sm_120` guards tested) | Unsupported | Partial (`NextGenHW.lean`) |
| **Part 1 Dynamic Block-Sparse GEMM & TC-MMA** | Complete | Complete | Complete | Complete | Complete (Pattern-2 sparse-K TC-MMA) | Complete | Complete (physically skips blocks) | Exp. Unverified | Complete (sparse bwd `scatter_add`) | Complete (`SparseComp.lean`, 13 thms) |
| **Part 1 Sparse Block-Indirect KV Attention** | Complete | Complete | Complete | Complete | Complete (`OnlineSoftmax(D)`) | Complete | Complete (unselected KV untouched) | Exp. Unverified | Partial (analytical/numeric sparse bwd) | Complete (`SparseComp.lean`) |
| **Part 1 Compaction, Gather/Scatter, Routing, Early-Exit, Adaptive Prec., Hier. Sparsity** | Complete | Complete | Complete | Complete | Partial (CUDA lowering on block/scatter/predicate kernels; hierarchical host/device split) | Complete | Partial (block-sparse GEMM, attn, scatter verified on GPU) | Exp. Unverified | Partial (`sparseBwd_skipped_grad_zero`) | Complete (`SparseComp.lean`) |
| **Part 2 Counter RNG, Streams, Sampling (IS, HT, Stratified, CV, Antithetic)** | Complete | Complete | Partial (kernel consumers encode losslessly) | Complete (`mutate_sampling_distribution`) | Complete (for importance sparse fwd/bwd kernels) | Complete | Complete (importance fwd & bwd w/ duplicate `scatter_add` executed on RTX 3050) | Exp. Unverified | Complete (unbiased randomized bwd `dA` kernel) | Complete (`Stochastic.lean`, 10 exact-rational thms; finite discrete distributions) |
| **Part 3 Composable Packed `NumRepr` (3b affine, 5b sign-log, residual+outlier, hier. mixed)** | Complete (`bfe`/`bfi`) | Complete | Complete (for Bean `bfe` kernels) | Complete (`evolve_numerical_representation`) | Partial (`bfe` 3b affine & 5b sign-log lower to CUDA; residual+outlier in Python/Lean) | Complete | Partial (5b sign-log & 3b affine executed on RTX 3050 `err=0.0`; residual+outlier CPU/Python) | Exp. Unverified | Unsupported (straight-through only) | Complete (`NumRepr.lean`, 7 thms: packing, tail, affine/sign-log/residual soundness) |
| **Part 4 Symbolic Cost Algebra (`bean_cost`)** | Complete | Complete | N/A | Compatible | Complete (`LOWERED_IR` layer) | Complete (GPU-free) | Complete (hardware layer separate) | Complete (backend-independent) | N/A | Complete (`CostAlgebra.lean`, 10 fuel-free thms: exact op-count correspondence + joint Equiv & strict cost reduction) |
| **Part 5 Automatic Vocabulary Expansion (`bean_vocab`)** | Complete | Complete | Complete (`.gbean v2` round-trip) | Complete (hierarchical mutate & crossover) | Complete (inlined to pure Bean AST) | Complete | Complete (inlined Bean compiles identically) | Exp. Unverified | Complete (inlined ops inherit VJP) | Complete (Lean semantic dedup via `bean_equiv`; pure functional capsules) |
| **Part 6 Incremental Compile & Verify (`bean_incremental`)** | Complete | Complete | Compatible | Complete | Complete (per-stage partial CUDA compile) | Complete | Partial (per-stage CUDA source; NVRTC L1/L2 caches cubins) | Exp. Unverified | N/A | Complete (batched parallel Lean verify, reuse, strict dependency invalidation) |

---

## 3. Formal Guarantees & Trusted Computing Base (TCB) Audit

Executed via `python scripts/ci_lean_axiom_audit.py`:
- **37 Lean 4 source files** under `lean/Bean/`
- **0 `sorry`**, **0 `native_decide`**, **0 custom `axiom` declarations**
- **201 / 201 core theorems** machine-checked by Lean 4 (`v4.36.0`), depending **strictly** on Lean's core axioms `{propext, Classical.choice, Quot.sound}`.
- See [`docs/V06_SOUNDNESS_AUDIT.md`](V06_SOUNDNESS_AUDIT.md) for the full adversarial soundness audit and [`docs/V06_CAPABILITY_MATRIX.md`](V06_CAPABILITY_MATRIX.md) for the full 19-layer end-to-end language integration capability matrix.

New v0.6 Lean 4 verification modules (on top of P2 `EquivCert.lean`):
1. [`lean/Bean/Verified/SparseComp.lean`](../lean/Bean/Verified/SparseComp.lean) — **13 theorems**: sparse-vs-dense masked equivalence, strict work elimination (`sparseWork_lt_denseWork_of_inactive`), empty selection, stream compaction bijection, explicit index bounds safety, unique-index scatter conservation, hierarchical work upper bound, fuel-bounded early termination, expert routing conservation, and skipped-entry zero backward gradient.
2. [`lean/Bean/Verified/Stochastic.lean`](../lean/Bean/Verified/Stochastic.lean) — **11 exact-rational (`RatVal`) theorems**: valid discrete distribution & support coverage checks, non-empty stream-independence check, unbiasedness of importance sampling, multi-sample average, Horvitz-Thompson, stratified sampling, control variates, antithetic variates, direct claimed-weight unbiasedness (`claimedWeighted_unbiased`), and end-to-end `validateSparseEstimatorCert_sound` (strictly separating exact mathematical unbiasedness from `fpImplErrorUlp`).
3. [`lean/Bean/Verified/NumRepr.lean`](../lean/Bean/Verified/NumRepr.lean) — **7 theorems**: tail-safe packed word count coverage, arbitrary-width (`1..16`-bit) bit-packing extraction & round-trip bijection, storage layout contract soundness, direct integer-domain affine dot equality, 5-bit sign-logarithmic direct exponent-addition multiplication soundness, and bilinear residual+outlier dot decomposition.
4. [`lean/Bean/Verified/CostAlgebra.lean`](../lean/Bean/Verified/CostAlgebra.lean) — **10 fuel-free theorems**: canonical multivariate polynomial expansion (`evalPoly_toPoly`), universally quantified symbolic dominance `≤` (`checkCostLe_sound`) and strict `<` for all `∀ v, env v ≥ 1` (`checkCostStrictLt_sound`), exact AST op-count correspondence (`evalSymCost_srcMLOpCost_eq_concrete`), offline preparation amortization monotonicity (`amortized_prep_mono`), and joint machine-checked Equivalence + Strict Cost Reduction (`validateEquivCostReduction_sound`).
5. [`lean/Bean/Verified/ApproxCert.lean`](../lean/Bean/Verified/ApproxCert.lean) — **8 exact-rational (`QNum`) interval theorems**: sound closed rational interval arithmetic (`ivAdd_sound`, `ivSub_sound`, `ivMul_sound`), Horner polynomial enclosure (`evalPolyIv_sound`), exact polynomial difference cancellation (`evalPolyQ_polySubCoeffs`), subdivided global error certification (`checkSubdividedPolyDiffBound_sound`, `validateApproxCert_sound`), and Lipschitz compositional error propagation (`compose_lipschitz_error_sound`).
6. [`lean/Bean/Verified/Lifetime.lean`](../lean/Bean/Verified/Lifetime.lean) — **8 lifetime & reuse theorems**: scope outliving preorder (`scopeOutlives_refl`, `scopeOutlives_trans`), graph acyclicity/uniqueness/alias-disjointness soundness (`checkLifetimeGraph_sound`), transitive hoisting legality soundness (`checkHoistLegal_sound`), pure hoisting invariance (`hoist_invariant_sound`), strict dependency-fingerprint cache invalidation (`cache_invalidation_sound`), incremental fold equivalence (`incremental_fold_equiv`), and amortised cost dominance (`lifetime_amortized_cost_lt`).

---

## 3.5 Pre-Freeze Functional Expansion & 10 Compositional Acceptance Tests

All 10 multi-feature compositional acceptance tests pass in [`tests/test_v06_e7_compositional_acceptance.py`](../tests/test_v06_e7_compositional_acceptance.py) (including Lean 4 machine checks and physical RTX 3050 CUDA execution):
1. Evolvable dynamic block-sparse matrix computation + 3-bit affine packed `NumRepr` at odd `K=29` (CPU + RTX 3050 CUDA).
2. Stochastic sparse importance-weighted estimator + Lean 4 unbiasedness proof + RTX 3050 CUDA vs CPU agreement (`< 1e-4`).
3. Prepared 5-bit sign-log representation hoisted into `STATIC_PREP` (`checkHoistLegal` Lean-verified) + symbolic amortisation.
4. Certified non-monotone algebraic transformation chain (`4*N -> 5*N peak -> 3*N final`) with transitive Lean 4 equivalence + fuel-free `CostAlgebra` strict reduction.
5. Automatically extracted reusable `bean_vocab` capsule transplanted and executed in a different program.
6. Lean-4-certified `exp(x)` bound on `[-0.5, 0.5]` composed via Lipschitz triangle inequality with `rsqrt` NR-3 into fused `1/sqrt(exp(x))` executed on CPU + RTX 3050 CUDA at odd `N=137`.
7. Incremental stateful EMA algorithm with explicit `SESSION` reset/invalidation matching full recomputation.
8. Transformed mathematical program inheriting & repairing a compatible CUDA execution schedule (`bean_compose.transplant_schedule`), executed on RTX 3050 CUDA.
9. Evolutionary `.gbean v2` / `.cbean` population demonstrating 5/6 executable CUBIN deduplication while preserving 6/6 neutral genotype diversity.
10. Incremental proof reuse (`bean_inc_cache_v2`) across composed transformations with adversarial Boolean/string forgery and assumption-change invalidation.

---

## 4. Real Benchmark Results

### 4.1 Part 5 — Fixed-Vocabulary vs Adaptive-Vocabulary Evolution (Equal Compute Budget)

Reproducible command: `python scripts/bench_v06_vocab_evolution.py`  
Protocol: Phase 1 mines repeated subgraphs from 3 training tasks (with Lean semantic dedup & utility pruning), discovering and transplanting `(* $0 (sigmoid $0))` (`arity=1, ops=2, freq=4`). Phase 2 evaluates **Fixed** vs **Adaptive** search on 4 held-out tasks across **10 independent RNG seeds × 800 evaluations/seed** (strictly equal evaluation budget, real Bean AST execution via `interpret_bean`).

| Held-Out Task | In-Dist? | Fixed Solve Rate | Adaptive Solve Rate | Fixed Median MSE | Adaptive Median MSE | Adaptive Mean Evals (Solved) | Honest Assessment |
|---|---|---|---|---|---|---|---|
| `heldout_bilin_silu` (`silu(X) * silu(Y)`) | Yes | 0/10 (0%) | **3/10 (30%)** | `0.04631` | **`0.00417`** (11.1× lower) | `309.0` | **Clear win** for adaptive vocabulary |
| `heldout_silu_of_sum_gated` (`silu(X + Y) * Z`) | Yes | 0/10 (0%) | **1/10 (10%)** | `0.10343` | **`0.03897`** (2.65× lower) | `187.0` | **Moderate win** for adaptive vocabulary |
| `heldout_swiglu_residual` (`silu(X) * Y + Z`) | Yes | 0/10 (0%) | 0/10 (0%) | **`0.13406`** | `0.33668` (2.51× worse) | — | **Negative result**: fixed `vocab_prob=0.45` over-applied nested SiLU mutations when a linear `+ Z` residual step was needed |
| `heldout_ood_gaussian_bump` (`exp(-(X*X)) + Y`) | **No (OOD)** | 0/10 (0%) | 0/10 (0%) | `0.14318` | `0.13695` | — | **Neutral / tied** on OOD task where SiLU motif is absent |

### 4.2 Part 6 — Incremental vs Full Compilation & Verification Scaling

Reproducible command: `python scripts/bench_v06_incremental.py`  
Protocol: 5 single-stage mutations on multi-stage Bean genomes of size `4, 8, 16, 32` stages (100% bit-for-bit identical CUDA output verified across all sizes), plus 1-stage mutation Lean 4 equivalence verification (`4, 8` stages, 4-worker parallel batching).

| Stages | Compile Full (ms) | Compile Inc (ms) | Compile Speedup | Hit Rate | Full Peak Mem | Inc Peak Mem | Lean Full (ms) | Lean Inc (ms) | Lean Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4** | `7,999.30` | `1,970.88` | **4.06×** | `75.0%` | `745.7 KiB` | `272.6 KiB` | `283.8` | `227.9` | **1.25×** |
| **8** | `15,937.11` | `2,014.76` | **7.91×** | `87.5%` | `807.1 KiB` | `285.0 KiB` | `479.2` | `224.2` | **2.14×** |
| **16** | `32,031.11` | `2,050.69` | **15.62×** | `93.8%` | `1,191.1 KiB` | `326.5 KiB` | — | — | — |
| **32** | `64,437.89` | `2,090.16` | **30.83×** | `96.9%` | `2,026.1 KiB` | `436.1 KiB` | — | — | — |

Incremental compilation latency stays essentially **$O(1)$** (`~2.0s` for 5 single-stage mutations regardless of total genome size `4..32`), achieving **30.83× speedup** and **4.65× lower peak traced memory** at 32 stages.

### 4.3 P1 — High-Throughput `bean_nvrtc` (RTX 3050, `sm_86`, CUDA 12.4)

Measured earlier in commit `9679078` (`python tests/test_p1_nvrtc_throughput.py`):
- **Single-kernel cold**: `~15–20 cands/s`
- **Fused multi-kernel batch cold (16/batch)**: **414 cands/s**
- **Warm L1 cache**: **13,921 cands/s**
- **Memory stability**: bounded LRU `CUmodule` unloading with `0` module leaks across sustained runs.

---

## 5. Remaining Limitations & Honest Caveats

1. **Hardware Coverage**: Physical GPU execution was performed on NVIDIA RTX 3050 (`sm_86`, CUDA 12.4). AMD ROCm/HIP, Hopper (`sm_90`), Blackwell (`sm_100`/`sm_120`) FP4 MMA, and CUDA 12.5+ PTX 8.5 `.sp::ordered_metadata` were **not** physically executed.
2. **Stochastic Formal Verification Scope**: `Bean.Verified.Stochastic` formally verifies **finite discrete distributions** using exact rational arithmetic (`RatVal`). Continuous distributions, asymptotic central-limit concentration bounds, and floating-point rounding propagation in randomized kernels remain outside the Lean proof and are tracked separately via explicit `fp_impl_error_ulp` contracts.
3. **Cost Algebra Formal Scope**: `Bean.Verified.CostAlgebra.validateEquivCostReduction_sound` proves strict symbolic operation-count reduction for `SrcMLProg` programs supported by `EquivCert`; symbolic lowered memory-traffic dominance and hardware cycle latency remain analytical (`bean_cost.py`) rather than Lean-proven.
4. **Vocabulary Expansion Adaptation**: As shown honestly in §4.1 (`heldout_swiglu_residual`), a static high `vocab_prob=0.45` can hinder convergence when linear/primitive edits are needed; adaptive per-capsule proposal weights (bandit/Thompson scheduling) are a natural next improvement.
5. **Incremental Cross-Stage Fusion**: `bean_incremental.py` decomposes top-level independent `par` stages cleanly; cross-stage fused `MegaGraph` shared-memory handoffs require invalidating the entire fused tile group whenever any producer or consumer inside the fused boundary mutates.
6. **Pre-existing Legacy Hardware-Specific Tests**: On RTX 3050 / CUDA 12.4, 4 pre-existing legacy tests remain host-bound (`test_hw_and_bundles_v03.py` expecting 82 SMs of RTX 3090, `test_v04_surgical_additions.py` 146-tensor VRAM test, `test_v04_m6_llama_e2e_bench.py` BF16 tolerance, and 3/18 PTX 8.5 tests in `test_v052_compiler_features.py`).

---

## 6. Reproducible Verification Commands

```bash
export PATH="$HOME/.elan/bin:/usr/local/cuda/bin:$PATH"
PY=/home/hilbert/miniconda3/envs/benchmarkfp/bin/python

# 1. Lean 4 build & Zero-Sorry / Zero-Native-Decide / Axiom Audit (178 theorems)
(cd lean && lake build Bean.Verified) && $PY scripts/ci_lean_axiom_audit.py

# 2. P0, P1, P2 Verification Suites (includes isolated wheel + sdist install & RTX 3050 CUDA)
$PY tests/test_p0_packaging_lean_torch_cpp.py
$PY tests/test_p1_nvrtc_throughput.py
$PY tests/test_p2_equiv_cert.py

# 3. All Bean v0.6 Milestone & Acceptance Suites (Parts 0–7)
$PY tests/test_v06_p0_splitk_fp4_hardening.py
$PY tests/test_v06_p1_sparse.py
$PY tests/test_v06_p2_stochastic.py
$PY tests/test_v06_p3_numrepr.py
$PY tests/test_v06_p4_cost_algebra.py
$PY tests/test_v06_p5_vocab_expansion.py
$PY tests/test_v06_p6_incremental.py
$PY tests/test_v06_p7_acceptance.py

# 4. Benchmarks (Part 5 Equal-Budget Evolution & Part 6 Incremental Scaling)
$PY scripts/bench_v06_vocab_evolution.py
$PY scripts/bench_v06_incremental.py
```
