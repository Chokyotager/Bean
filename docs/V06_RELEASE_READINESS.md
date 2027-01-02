# Bean v0.6 Final Release-Readiness Gate (`docs/V06_RELEASE_READINESS.md`)

> **Status:** FEATURE FROZEN — Final Release Hardening, Independent Falsification & CI Remediation Complete  
> **Verified Code Commit SHA:** `8c34fa9e00d69af17ae3ce27f16b5193464fc0b3` (docs-only follow-up adds this file; zero code changes after `8c34fa9`)  
> **Package Version:** `0.5.3` (kept frozen pending explicit approval to bump `0.6.0`, tag, or publish to PyPI)  
> **GitHub Actions CI Run:** [#33 — `53305284918`](https://github.com/Chokyotager/Bean/actions/runs/53305284918) — **10 / 10 JOBS PASSED**

---

## 1. Complete GitHub Actions CI Results (`8c34fa9`)

Prior run `#32` (`53302066871` on `d562ed2`) confirmed `Packaging and CLI smoke test` was resolved (`PASS`), and surfaced two real CI failures:
1. `Adversarial correctness (v06-soundness)`: `tests/test_v06_e2..e7` lacked `sys.path.insert(0, .../src)`, raising `ModuleNotFoundError: No module named 'bean_approx'` when invoked directly via `python3 tests/test_*.py` without `PYTHONPATH=src`.
2. `Adversarial correctness (mega-v04)`: `test_5_v050_packaging_and_manifest_invariants` checked a hardcoded v0.5.0 count (`len(mk_suites) == 60`) and 3-way parity (`Makefile == ci.yml == scripts/run_tests_parallel.py`), where `Makefile` had grown to 81 suites while `scripts/run_tests_parallel.py` and `ci.yml` were out of sync.

Both root causes were fixed in `068b803` and `9cdf742` (restoring exact **82 / 82** 3-way suite parity across `Makefile`, `.github/workflows/ci.yml`, and `scripts/run_tests_parallel.py`, with zero weakened assertions and zero skipped tests).

**Verified Run `53305284918` on `8c34fa9e00d69af17ae3ce27f16b5193464fc0b3` (all 10 required jobs):**

| CI Job | Job ID | Status | Duration |
|---|---|---|---|
| `Lean build and axiom audit` | `165080022462` | **PASS** | `51s` |
| `CUDA cross-compilation (sm_61..sm_90a)` | `165080022284` | **PASS** | `2m1s` |
| `Packaging and CLI smoke test` | `165080395974` | **PASS** | `3m20s` |
| `Pallas JAX CPU differential (600+ live programs)` | `165080396029` | **PASS** | `2m21s` |
| `Backward compatibility` | `165080396030` | **PASS** | `6m32s` |
| `Compiler and interpreter tests` | `165080395977` | **PASS** | `11m57s` |
| `Adversarial correctness (strict-core)` | `165080396128` | **PASS** | `5m58s` |
| `Adversarial correctness (strict-v03)` | `165080396047` | **PASS** | `11m21s` |
| `Adversarial correctness (mega-v04)` | `165080396086` | **PASS** | `13m6s` |
| `Adversarial correctness (v06-soundness)` | `165080396110` | **PASS** | `2m6s` |

---

## 2. All Discovered Counterexamples & Resolutions

Every counterexample below is permanently covered by regression tests in [`tests/test_v06_release_falsification.py`](../tests/test_v06_release_falsification.py) (registered in `Makefile`, `ci.yml`, and `scripts/run_tests_parallel.py`).

### 2.1 Numerical Approximation Contracts (`59827d7`)

| # | Counterexample Discovered | Root Cause | Resolution |
|---|---|---|---|
| **A1** | `make_rcp_newton_approx(iterations=1)` at `x=0.5`: `y0=1.6, y1=1.92, exact=2.0`, `abs_err=0.08 > decl 0.05` (and `iterations=0`: `abs_err=0.40 > 0.05`, `rel_err=0.25 > 0.05`). | Arbitrary hardcoded `5e-2` threshold and exact-target `output_range=(0.5, 2.0)` instead of approximation range. | Replaced with exact real residual recurrence `e_{k+1} = e_k^2` from `|e_0(x)| = |0.8x^2 - 2x + 1| <= 1/4` (`|e_k| <= (1/4)^(2^k)`, `abs <= 2*(1/4)^(2^k)`) plus independent conservative `f32` rounding margin `(4k+4)*2^-23*2` and sound `output_range`. Verified 0 violations for all `iterations=0..8`. |
| **A2** | `make_rsqrt_newton_approx(iterations=0)`: `abs_err=0.0992 > decl 0.05`, `rel_err=0.0965 > decl 0.05`; `iterations=0..4` approximation outputs fell outside exact-target `output_range=(0.7071, 1.4142)`. | Hardcoded `5e-2`/`1e-5` and unpadded exact range. | Replaced with exact real recurrence `|delta_{k+1}| <= delta_k^2 * (1.5 + 0.5*|delta_k|)` from `rho_0 = 0.10` (`abs <= sqrt(2)*rho_k`) plus independent conservative `f32` rounding margin `(6k+4)*2^-23*sqrt(2)` and padded `output_range`. Verified 0 violations for all `iterations=0..8`. |
| **A3** | `make_exp_poly_approx()`: actual derivative error `|P_5'(0.5) - exp(0.5)| = 2.823e-4 > decl 2e-4`; `P_5(-0.5) = 0.60651 < decl output_range[0] = 0.606531`. | Underestimated derivative remainder and unpadded exact `exp` range. | Derived conservative Lagrange remainder `exp(0.5) * 0.5^5 / 5! + 16*2^-23` (`~4.32e-4`), padded `output_range` by `abs_bound`, added `lean_proved_claim` & `external_premises` to `ApproxCertificate`, and rejected `eps_trunc=0` for transcendental targets. |
| **A4** | `make_exp_range_reduced_approx()`: `output_range` omitted approximation error margin; `exceptional_behavior="clamp_domain"` misrepresented `NaN` behavior. | Unpadded range and inaccurate exceptional-value tag. | Derived Lagrange bound on `[-ln(2)/2, ln(2)/2]` + `f32` margin (`rel_error=1e-5`, `abs_error=6e-4`), padded `output_range`, corrected `exceptional_behavior="propagate_nan_inf"`. |
| **A5** | `make_silu_piecewise_approx()`: least-squares cubic segments were labeled `ANALYTICALLY_ESTIMATED`. | Empirically fitted coefficients overclaimed analytic derivation. | Reclassified honestly as `GuaranteeLevel.EMPIRICALLY_OBSERVED` with conservative `output_range=(-0.35, 4.02)`. |
| **A6** | `compose_approx_contracts`: pure Python float composition could preserve `FORMALLY_CERTIFIED_APPROX` if both inputs were formally certified, without a Lean composition check. | Missing cap on unverified Python-float containment/Lipschitz arithmetic. | Capped `compose_approx_contracts` at `min(weaker_guarantee(inner, outer), ANALYTICALLY_ESTIMATED)` and added Lean-4-checked `certify_composed_approx_lean(...)` backed by `ApproxCert.compose_lipschitz_error_sound`. |

### 2.2 Authoritative Verification Cache & Provenance (`9cdf742`)

| # | Counterexample / Vulnerability Discovered | Resolution |
|---|---|---|
| **C1** | Under prior default `verify_evidence_mode="revalidate_binding"`, an attacker with disk write access (or supplying an untrusted external cache file) could craft a 100% self-consistent unkeyed SHA-256 JSON record with forged `EquivalenceCertificate` hashes (`reference_sha256`, `candidate_sha256`, `proof_witness_sha256`, `certificate_sha256`, `record_sha256`) for inequivalent programs (`B+C` vs `B-C`) and obtain `ok=True, status="PROVED"` without Lean 4 ever checking the proof witness. | Separated all three trust boundaries cleanly: (1) Default `verify_evidence_mode="authoritative"` reuses in-process Lean-proved keys in `O(1)` (`authoritative=True`) and **independently replays every disk-loaded certificate through Lean 4** (`lean_rechecked_from_cache`, `authoritative=True`), rejecting forged self-consistent disk records; (2) Opt-in `verify_evidence_mode="trusted_local_cache"` requires a **keyed HMAC-SHA256** (`0600` per-workspace secret key or explicit `cache_hmac_key`), rejects unkeyed/foreign caches, and explicitly marks hits `authoritative=False, trust_boundary="trusted_local_hmac_cache"`; (3) Added `verify_external_evidence(...)` which ALWAYS replays untrusted external evidence in Lean 4. |

### 2.3 Independent Lean 4 Soundness Tightening (`9cdf742`)

| # | Soundness Gap Discovered | Resolution |
|---|---|---|
| **L1** | `Lifetime.lean`: `checkLifetimeGraph` did not check duplicate binding IDs, cycles (`A -> B -> A`), or conflicting `readWrite` bindings sharing `aliasGroup > 0`; `checkHoistLegal` did not reject hoisting a binding whose `writeOnce` dependency **transitively** depended on a `readWrite` binding. | Added fuel-free structural checkers `checkUniqueIds`, `checkTopologicalAcyclic`, `checkNoAliasWriteConflict`, and reverse-topological `safeHoistIds`, proved `checkLifetimeGraph_sound` and strengthened `checkHoistLegal_sound`, and added Lean falsification theorems verifying all 4 bad cases return `false`. |
| **L2** | `Stochastic.lean`: `validateSparseEstimatorCert` allowed empty `streams = []`, and `validateSparseEstimatorCert_sound` discarded `checkClaimedWeights` instead of proving unbiasedness directly for `cert.claimedWeights`. | Required `!cert.streams.isEmpty`, proved `claimedWeighted_unbiased`, and strengthened `validateSparseEstimatorCert_sound` to directly prove `expectation cert.probs (claimedWeightedVals cert.values cert.claimedWeights) == sumRat cert.values`. |

### 2.4 Clean-Checkout Wheel Packaging Defect (`9ccf896`)

| # | Defect Discovered During Clean Wheel Validation | Resolution |
|---|---|---|
| **P1** | Inside an isolated wheel venv outside the source tree, `beanc equiv` failed with `unknown module prefix 'Bean'` because `bean_equiv.py` called `resolve_lean_dir()` first and passed the resolved `site-packages/bean_resources/lean` path explicitly into `run_lean(..., lean_dir=...)`, which caused `run_lean` to skip `_ensure_built_packaged_workspace(...)`. | Removed the redundant `if lean_dir is None` guard in `bean_lean_runner.run_lean` (`_ensure_built_packaged_workspace` already strictly checks `pkg_lean.resolve() == src_dir.resolve()`), enabling automatic cache materialization for ALL callers (`beanc equiv`, `bean_equiv`, `bean_verify_strict`, `bean_approx`, `bean_lifetime`, `bean_cost`, `bean_stochastic`). |

---

## 3. Formal Guarantees & Trusted Computing Base (TCB)

Audited via `python3 scripts/ci_lean_axiom_audit.py`:
- **37 Lean 4 source files** under `lean/Bean/`
- **0 `sorry`**, **0 `native_decide`**, **0 custom `axiom` declarations**
- **201 / 201 core theorems** machine-checked by Lean 4 (`v4.36.0`), depending strictly on Lean core axioms `{Classical.choice, Quot.sound, propext}`.

### Explicit TCB & Proof Boundaries (Never Conflated)
1. **Concrete Program Proofs** (per-program Lean 4 `by decide` check + soundness theorem):
   - `EquivCert.lean`: concrete `SrcMLProg` equivalence (`BITWISE_IEEE`, `IEEE_FINITE`, `REAL_ALGEBRAIC`, cancellation-safe `FP_REFINEMENT`), unconditional `validateMLHop_sound` / `validateMLEquivCert_sound`.
   - `CostAlgebra.lean`: fuel-free concrete AST op-count correspondence (`evalSymCost_srcMLOpCost_eq_concrete`) and joint equivalence + strict symbolic cost reduction (`validateEquivCostReduction_sound`) for all `∀ v, env v ≥ 1`.
   - `ApproxCert.lean`: concrete subdivided rational interval bound `∀ x ∈ [lo, hi], |P_approx(x) - P_ref(x)| ≤ epsPoly` and `epsPoly + epsTrunc ≤ totalEps` (`validateApproxCert_sound`); external analytic truncation premise `hTrunc` and finite-precision rounding (`impl_rounding_ulp`) are explicitly separated in `ApproxCertificate.external_premises`.
   - `Stochastic.lean`: concrete finite discrete distribution validation, non-empty stream independence, and exact rational unbiasedness directly for `claimedWeights` (`validateSparseEstimatorCert_sound`); physical PRNG equidistribution and IEEE-754 rounding remain outside the Lean TCB.
   - `Lifetime.lean`: concrete graph validity (`checkLifetimeGraph_sound`: unique IDs, acyclicity, alias disjointness, legal permissions) and transitive hoisting legality (`checkHoistLegal_sound`); runtime execution semantics of arbitrary `.bean` stage bodies remain separate.
   - `EndToEnd.lean` / `KernelExecSound.lean` / `CBean.lean` / `CertifiedOpt.lean` / `MegaOpt.lean`: existing `strict_v1` lowering, capsule safety, and optimality certification.
2. **Generic Mathematical Theorems** (proven once in Lean, not concrete generated-CUDA proofs):
   - `SparseComp.lean` (work elimination, compaction bijection, scatter uniqueness, hierarchical bounds, skipped backward zero gradient).
   - `NumRepr.lean` (bit-packing round-trip, integer-domain affine dot, sign-log exponent-addition multiplication, residual+outlier bilinearity).
   - `Lifetime.lean` (`hoist_invariant_sound`, `cache_invalidation_sound`, `incremental_fold_equiv`, `lifetime_amortized_cost_lt`).
3. **Trusted Cache Boundaries (`bean_incremental.py`)**:
   - `authoritative` (default) & `lean_recheck` & `verify_external_evidence`: **Lean 4 kernel is the sole verifier** for disk/external evidence (`authoritative=True`).
   - `trusted_local_cache`: local-development speedup only; protected by `0600` keyed HMAC-SHA256 (`authoritative=False`).

---

## 4. Clean Wheel & Sdist Installation Evidence

Built from a clean `git archive HEAD` checkout (zero `.lake` caches, zero untracked files) via `setuptools.build_meta`:
- **Wheel:** `bean_lang-0.5.3-py3-none-any.whl` (`2,036,957 B`, `113` entries — all **59/59** `py-modules`, all **37** Lean files + Lake/toolchain metadata, all runtime `.cu`/`.cpp`/`.py` resources, **0** `.lake`/`.olean` leaks).
- **Sdist:** `bean_lang-0.5.3.tar.gz` (`2,653,587 B`, `210` entries, **0** `.lake`/`.olean` leaks).
- **Isolated Venv Validation Outside `/data/a/Bean`** (with `PYTHONPATH` and `BEAN_LEAN_DIR` unset):
  - Both **wheel** and **sdist** installed cleanly with `--no-deps`.
  - All 16 v0.6 public modules imported strictly from `site-packages` (zero repo path leakage).
  - Packaged `bean_resources/lean` auto-materialized and built in user cache on first Lean invocation.
  - All 5 CLI commands (`beanc introspect`, `beanc cost`, `beanc transforms`, `beanc equiv` returning `verified: true`, `beanc compile --targets cpu`) and Python Lean verification APIs (`bean_approx.make_exp_poly_approx(lean_certify=True)`, `bean_incremental.IncrementalEngine().incremental_verify_equivalence(...)` with `authoritative=True`) **PASSED** for both wheel and sdist.

---

## 5. Hardware Execution Coverage & Backward Compatibility

Verified on physical **NVIDIA GeForce RTX 3050 (`sm_86`, CUDA 12.4, PyTorch `2.6.0+cu124`)** at `8c34fa9`:
- **Physical CUDA Execution Verified (`PASS`):**
  - Split-K skinny GEMV & TC GEMM (10/10 asymmetric/rectangular/batch/odd configs) & 256/256 packed FP4 patterns (`test_v06_p0_splitk_fp4_hardening.py`).
  - Dynamic block-sparse TC-MMA GEMM (`max_err=0.00301`), sparse block-indirect KV attention (`max_err=0.00024`), hierarchical 2-level sparse GEMM, stochastic fwd & bwd with duplicate `scatter_add`, 5-bit sign-log & 3-bit affine packed `bfe` kernels (`test_v06_p1_sparse.py`, `test_v06_p7_acceptance.py`, `test_v06_audit_p1_stochastic_numrepr_cuda.py`).
  - Numerical approximation kernels (`exp_poly`, `silu_pw`, `rsqrt_nr3`, fused `1/sqrt(exp(x))` at odd `N=137`) & schedule-transplanted transformed kernels (`test_v06_e2_approx_contracts.py`, `test_v06_e7_compositional_acceptance.py`).
  - High-throughput `bean_nvrtc` cold/warm/batch compilation & zero-leak module unloading (`test_p1_nvrtc_throughput.py`).
  - **Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`, `initcheck`):** **12/12 runs, 0 errors** (`test_release_gate_v03.py`).
- **Backward Compatibility & Fuzzing Verified (`PASS`):**
  - `test_release_gate_v03.py`: **1,017** historical `.gbean` v1 & v2 genomes replayed with 100% determinism; **10** historical v0.2 schedule vectors migrated cleanly.
  - `test_gbean_v2.py`: **440/440** random/edge/truncated v2 genomes decoded totally & deterministically; all 14 flagship examples round-tripped (`0.00e+00`) and 12/12 ML examples Lean `strict_v1` verified.
  - `test_gbean_v2_differential.py`: 600-program differential suite **PASS**.
  - `test_bean_fuzz.py`: **100% kill rate**, **0 false acceptances**, 4/4 historical defect rediscovery **PASS**.
  - `test_v05_p4_certified_opt_and_release.py`: **59/59** `py-modules`, **0** core dependencies, **82/82** 3-way CI suites, **0** tracked binary artifacts **PASS**.

---

## 6. Remaining Limitations & Known Issues

1. **Non-Present Physical Hardware (`EXP-UNVERIFIED`):** AMD ROCm/HIP GPUs, NVIDIA Hopper (`sm_90a`), Blackwell (`sm_100a`/`sm_120a`) FP4 MMA, and CUDA 12.5+ PTX 8.5 `.sp::ordered_metadata` were validated via cross-compilation, codegen, and architecture guards (not physically executed on this RTX 3050 / CUDA 12.4 host).
2. **Surface `.bean` Grammar Scope:** Approximation contracts (`bean_approx`) and lifetime graphs (`bean_lifetime`) compose parsed/type-checked `.bean` stage programs through structured Python/JSON objects without introducing new `.bean` grammar keywords or bumping `.gbean` past version 2.
3. **DSL Backend Coverage:** Triton, CuTe DSL, and JAX Pallas emitters do not lower `rand_*` stochastic intrinsics, custom `bfe`/`bfi` bitfield representations, or `ApproxSpec` LUT/range-reduction metadata directly (CPU and CUDA are the complete v0.6 backends).
4. **GitHub Actions Node.js 20 Deprecation Warning:** Standard informational annotations from `actions/checkout@v4` / `actions/cache@v4` / `actions/setup-python@v5` on GitHub-hosted runners (non-failing; can be upgraded to `@v5`/`@v6` post-release).
5. **Pre-Release Version Freeze:** `pyproject.toml` and `src/beanc.py` remain at `0.5.3` until explicit approval is given to bump to `0.6.0`, tag `v0.6.0`, and publish to PyPI.

---

## 7. Final Recommendation: **GO**

- **Decision:** **GO for Bean v0.6.0 release tagging and PyPI publication upon explicit user authorization.**
- All 10/10 GitHub Actions CI jobs are green (`53305284918`), all 82/82 test suites are in exact 3-way parity (`Makefile == ci.yml == scripts/run_tests_parallel.py`), all 201/201 Lean 4 core theorems pass zero-`sorry`/zero-`native_decide` axiom auditing, all discovered numerical/cache/formal/packaging counterexamples are resolved with permanent regression tests, and clean wheel & sdist installations outside the repository pass end-to-end including live packaged Lean 4 verification.
