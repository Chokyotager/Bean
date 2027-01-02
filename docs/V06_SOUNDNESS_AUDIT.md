# Bean v0.6 — Adversarial Verification, Soundness & Integration-Hardening Audit

> **Scope:** Independent audit, counterexample reproduction, root-cause remediation, and hardware/CI verification of Bean v0.6 (baseline `c8b9af2`) prior to release.  
> **Formal TCB:** 35 Lean 4 files, **0 `sorry`**, **0 `native_decide`**, **0 custom axioms**, **184 / 184 audited core theorems** depending strictly on `{propext, Classical.choice, Quot.sound}`.  
> **Physical Hardware:** NVIDIA GeForce RTX 3050 (`sm_86`, 20 SMs, 8 GB VRAM), CUDA 12.4, GCC 13.3.0, Lean 4 `v4.36.0`. Untested hardware (ROCm/HIP, Hopper `sm_90`, Blackwell `sm_100`/`sm_120`, PTX 8.5) remains explicitly marked as structurally validated only.

---

## 1. Executive Audit Findings Summary

| ID | Area | Finding Status | Root Cause | Fix & Verification |
|---|---|---|---|---|
| **P0-1** | Incremental verification cache (`src/bean_incremental.py`) | **CONFIRMED** | Stored verdicts trusted via `bool(cached["ok"])` (`bool("false") == True`); no serialized `EquivalenceCertificate` revalidation; no live Lean source fingerprint; non-atomic writes | Replaced with authenticated `bean_inc_cache_v2` schema, strict `type(v) is bool`, SHA-256 record envelope, persisted full `EquivalenceCertificate` with live binding revalidation (plus `lean_recheck` zero-trust mode), `compute_lean_env_fingerprint`, atomic `fsync`+`os.replace`, `fcntl.flock` ([test_v06_audit_p0_incremental_and_composition.py](../tests/test_v06_audit_p0_incremental_and_composition.py)) |
| **P0-2** | Whole-program proof composition (`src/bean_incremental.py`) | **CONFIRMED** | `all(ev.ok for ev in ordered)` accepted stage-wise matches without validating full I/O ordering, WAW overwrite clobbering, WAR uninitialized reads, stage omission/duplication, or mutable state | Added `validate_whole_program_composition` + `CompositionCertificate`; non-composable programs never receive a stage-wise `ok=True` and fall back to whole-program Lean verification or `UNKNOWN` (7 adversarial counterexamples verified rejected) |
| **P0-3** | Symbolic cost certification (`CostAlgebra.lean`, `bean_cost.py`) | **CONFIRMED** | `srcMLExprOpCostFuel 32` & `srcMLStmtsOpCostFuel 32` silently returned `.const 0` on exhaustion; `.load`/`.store` index ops omitted | Replaced with **100% fuel-free** kernel-reducible structural recursion covering every `SrcMLExpr`/`SrcMLStmt`/`MonoidKind` constructor + proven-sufficient `polyLeAux (p1.length + 1)` + correspondence theorem `evalSymCost_srcMLOpCost_eq_concrete`; verified depths `31, 32, 33, 64, 128` and 40-vs-35 adversarial counterexample ([test_v06_audit_p0_cost_depths.py](../tests/test_v06_audit_p0_cost_depths.py)) |
| **P0-4a** | Cross-program equivalence reduction soundness (`EquivCert.lean`) | **CONFIRMED** | `validateMLEquivCert_sound` gated semantic equality on `chainHasNoRedTransform`; `sumScalePullout`/`sumSplitFuse` only checked existence of a `Sum` fold over `kDim` | Added exact algebraic reduction validators (`checkContractSumFoldSide`, `checkSumScalePulloutDir`, `checkSumSplitFuseDir`), fuel-free `exprFreeOfCoord` loop-invariance check, and unconditional `validateMLHop_sound` / `ChainSemanticEquiv` (zero escape hatch; forged scale/split certs proven `false` in Lean) |
| **P0-4b** | Cross-program `FP_REFINEMENT` soundness (`EquivCert.lean`, `bean_equiv.py`) | **CONFIRMED** | `ruleErrorUlpCost` assigned synthetic constant ULP bounds (`2`/`4`) to cancellation-prone / overflow-divergent rules (`addAssoc`, `distrib`, `expAdd`, reductions) whose IEEE-754 error is unbounded | Introduced `ruleFPErrorUlp? : RewriteRule → Option Nat` returning `none` (rejected under `FP_REFINEMENT`) for all cancellation/overflow-divergent rules and reductions; `FP_REFINEMENT` now accepts only exact 0-ULP IEEE rules and explicitly conditional cancellation-free multiplicative/elementary rewrites ([test_v06_audit_p0_equiv_soundness.py](../tests/test_v06_audit_p0_equiv_soundness.py)) |
| **P0-4c** | Fuel-bounded Lean functions across `lean/Bean/Verified/` | **AUDITED** | `CostAlgebra` fixed above; `EquivCert.exprGuaranteedDefined` & `noDupParBoundsStmts` made fuel-free; `KernelValidator.kStmtsHasAnyGmemStoreD` (conservative `!true = false`), `CBean.popc32Aux 32` (exact 32b), `VJP.vjpNodeBudget` (conservative size guard) confirmed fail-closed | Eliminated all remaining unnecessary fuel in `EquivCert.lean` and `CostAlgebra.lean` |
| **P1-1** | Stochastic & NumRepr integration + real CUDA coverage | **CONFIRMED GAP** | `counter_idx` used float-multiply truncation; non-affine 5b sign-log, hierarchical sparsity, and stochastic fwd/bwd lacked physical CUDA execution tests | Added Lemire unbiased `counter_idx_unbiased`, `quantization_bias_bound`, `build_sign_log5_direct_dot_bean`, `build_hierarchical_sparse_gemm_gpu_bean`, and physical RTX 3050 CUDA execution tests ([test_v06_audit_p1_stochastic_numrepr_cuda.py](../tests/test_v06_audit_p1_stochastic_numrepr_cuda.py)) |
| **P1-2** | Vocabulary expansion negative transfer (`heldout_swiglu_residual` & OOD) | **CONFIRMED** | Static `vocab_prob=0.45` caused negative transfer on residual & OOD tasks | Added domain-agnostic `AdaptiveVocabController` (EXP3/multiplicative-weight credit assignment + online unhelpful-capsule pruning) and 3-way × 2-family equal-budget benchmark ([bench_v06_vocab_evolution.py](../scripts/bench_v06_vocab_evolution.py)) |
| **P1-3** | Live GitHub Actions CI & Packaging (`c8b9af2` run `53294596002`) | **CONFIRMED FAILURE** | `Packaging and CLI smoke test` failed: installed wheel resolved `site-packages/bean_resources/lean` which correctly omits `.olean` caches, causing `unknown module prefix 'Bean'`; `publish-pypi.yml` still asserted old pre-P0 failure; `ci.yml`/`Makefile` lacked v0.6 suites | Added `_ensure_built_packaged_workspace` (content-addressed user cache + `fcntl.flock`) in `src/bean_lean_runner.py`; fixed `ci.yml`, `publish-pypi.yml`, `nightly-fuzz.yml`, and `Makefile`; added `v06-soundness` CI shard |

---

## 2. Minimal Reproducible Counterexamples & Fixes

### P0-1 — Incremental Verification Cache Soundness
- **Counterexamples reproduced & blocked:**
  1. Setting `"ok": "false"` in JSON caused `bool("false") == True` in Python. Now rejected via `type(raw_ok) is not bool or raw_ok is not True`.
  2. Planting `"ok": true` + recomputed `record_sha256` + a replayed valid `EquivalenceCertificate` from stage 0 into buggy stage 1's cache slot. Now rejected via live recomputation of `reference_sha256` and `candidate_sha256` against the live stage ASTs (`certificate_reference_sha256_mismatch`).
  3. Modifying a comment in `lean/Bean/Verified/EquivCert.lean`. Now changes `compute_lean_env_fingerprint(lean_dir)` and invalidates 100% of cached verification records.
  4. Truncated JSON file (simulating interrupted write). Safely quarantined (`corrupted_cache_files_rejected == 1`) and atomically replaced via `mkstemp` + `fsync` + `os.replace` under `fcntl.flock`.
- **Trusted Cache Boundary (Explicitly Documented):**
  - `verify_evidence_mode="revalidate_binding"` (default fast mode): trusts only that the cryptographic record envelope + persisted `EquivalenceCertificate` was originally produced by Lean 4 for the exact live `(ref_stage, cand_stage, arithmetic_model, assumptions, lean_env_fingerprint)` (never trusts an unauthenticated `ok` boolean).
  - `verify_evidence_mode="lean_recheck"` (zero-cache-trust mode): skips proof discovery while independently machine-checking the persisted `EquivalenceCertificate` in Lean 4 via `verify_equivalence_certificate`.

### P0-2 — Whole-Program Proof Composition
- **7 adversarial counterexamples verified rejected** (where naive per-stage checks could falsely pass):
  1. Swapped output tuple ordering `-> (Z0, Z1)` vs `-> (Z1, Z0)` -> `output_signature_or_order_mismatch`.
  2. Swapped input signature ordering `(X0, Y0)` vs `(Y0, X0)` -> `input_signature_or_order_mismatch`.
  3. Write-after-write overwrite reordering (`Y := X+1; Y := X*2` vs reversed) -> `duplicate_write_WAW`.
  4. Producer-consumer reversal (`T := X+1; Y := T*2` vs `Y := T*2; T := X+1`) -> `reads_uninitialized_or_later_written_tensor`.
  5. Omitted stage (unwritten output `Z1`) -> `stage_count_mismatch` / `unwritten_declared_outputs`.
  6. Duplicated stage -> `duplicate_write_WAW`.
  7. Cross-stage mutable `state` -> `mutable_state_cross_stage_unsupported`.
- **Valid composition subset**: pure top-level `ParStmt` stages with identical ordered I/O signatures, zero mutable state/oracles, disjoint single-writer outputs, and identical acyclic producer-consumer DAG edges (`CompositionCertificate(composable=True, dag_edges=...)`).

### P0-3 — Fuel-Free Symbolic Cost Certification
- **Counterexample reproduced & blocked:** A 40-deep candidate (`(((...X[i]...)))` with 40 adds) vs a 35-op reference (`depth 20 + depth 14 + 1`). Under the old `fuel = 32`, the 40-deep candidate silently truncated to `32 < 35`, falsely certifying a more expensive program as strictly cheaper!
- **Fix:** `srcMLExprOpCost`, `srcMLStmtsOpCost`, and `monoidCombineCost` are now **100% fuel-free** kernel-reducible structural recursions in Lean 4, proven equal to an independent concrete operation counter (`evalSymCost_srcMLOpCost_eq_concrete`). Verified exact in Lean 4 at depths **31, 32, 33, 64, and 128** (both expressions and sequential statements), rejecting `40 < 35` (`adv_cand_40_not_cheaper`) and certifying deep `36*N -> 34*N` cost reduction.
- **Explicit Cost-Layer Separation:** Lean's `CostAlgebra` certifies abstract mathematical AST operation counts (`CostLayer.ABSTRACT_LOGICAL`); lowered IR instruction counts (`LOWERED_IR`), analytical traffic (`ESTIMATED_PHYSICAL`), and hardware measurements (`MEASURED_HARDWARE`) remain strictly separate in `bean_cost.py`.

### P0-4 — Cross-Program Equivalence Soundness & Proof Coverage Matrix
- **Reduction counterexamples reproduced & blocked in Lean:**
  - `2.0 * sum_k A[m, k]` vs `sum_k (999.0 * A[m, k])` -> `validateMLEquivCert forgedScaleCert = false := by decide`.
  - `sum_k (A[m, k] * B[m, k])` vs `(sum_k A[m, k]) + (sum_k B[m, k])` -> `validateMLEquivCert forgedSplitCert = false := by decide`.
- **IEEE-754 cancellation/overflow counterexamples reproduced & blocked under `FP_REFINEMENT`:**
  - `f32`: `(1e8 + (-1e8)) + 1.0 = 1.0` vs `1e8 + ((-1e8) + 1.0) = 0.0` (100% relative error -> unbounded ULP!). `addAssoc`, `leftDistrib`/`rightDistrib`, `exp(a+b)` vs `exp(a)*exp(b)`, and reduction transforms are ALL rejected under `FP_REFINEMENT` (`ruleFPErrorUlp? = none`).

| Transformation Family | `BITWISE_IEEE` | `IEEE_FINITE` (`noNaNOrInf ∧ noSignedZeroObs`) | `REAL_ALGEBRAIC` (`noNaNOrInf`) | `FP_REFINEMENT` (Conditional: `noNaNOrInf ∧ noOverflow/Subnormal`) |
|---|---|---|---|---|
| Canonical AST / `normCast` / `addrRewrite` | **Proved (0 ULP)** | **Proved (0 ULP)** | **Proved (Exact)** | **Proved (0 ULP)** |
| `addComm`, `mulComm`, `addZero`, `mulOne`, `negNeg`, `cmpFlip` | **Rejected** (signed-0 / NaN) | **Proved (0 ULP)** | **Proved (Exact)** | **Proved (0 ULP)** |
| `rsqrt ↔ 1/sqrt`, `a/b ↔ a*(1/b)`, `mulAssoc`, `sigmoid` | **Rejected** | **Rejected** | **Proved (Exact)** | **Conditional ULP (`2..4` ULP, no overflow/subnormal)** |
| `addAssoc`, `distrib`, `expAdd/Sub`, `logExp`, `subSelf`, `mulZero` | **Rejected** | **Rejected** | **Proved (Exact)** | **Rejected / Unsupported (unbounded cancellation/overflow)** |
| `contract ↔ SumFold`, `sumScalePullout` (loop-inv `c`), `sumSplitFuse` | **Rejected** | **Rejected** | **Proved (`ChainSemanticEquiv`)** | **Rejected / Unsupported (unbounded reduction cancellation)** |
| Stateful `SrcAlgProg` (`validateAlgEquivCert`) | **Proved (AlgOpt)** | **Proved (AlgOpt)** | **Proved (AlgOpt)** | **Unsupported** |
| Structural safety / empirical numerical agreement | **Never Accepted** | **Never Accepted** | **Never Accepted** | **Never Accepted** |

---

## 3. P1-1 Hardware Execution & Stochastic Boundary Evidence (RTX 3050, `sm_86`)

- **What Lean proves vs what hardware executes:** `Bean.Verified.Stochastic` proves exact mathematical unbiasedness over **exact rational (`RatVal`) finite discrete distributions**. Physical execution uses counter-based SplitMix64 (`counter_idx_unbiased` Lemire rejection sampling eliminates modulo bias on non-power-of-two bounds `3, 5, 7, 13`), IEEE-754 `f32` inverse-probability weights (quantified by `quantization_bias_bound`: `< 1e-4` abs bias on `(1/3, 1/3, 1/3)`), and non-deterministic GPU atomic `scatter_add` ordering (`relaxed_reassoc`).
- **Physical RTX 3050 CUDA Execution (`tests/test_v06_audit_p1_stochastic_numrepr_cuda.py`):**
  - Non-affine 5-bit sign-log packed `bfe` + `bit_xor` + add-exponent direct-dot kernel (`N=10`, partial tail word): **`max_err = 0.00e+00`**
  - 3-bit packed affine `bfe` direct-dot kernel: **`max_err = 0.00e+00`**
  - Hierarchical 2-level sparse GEMM (`build_hierarchical_sparse_gemm_gpu_bean`, poisoned skipped blocks untouched): **`max_err = 1.18e-07`** (note: nested `tile_fold`-inside-`tile_fold` remains CPU-only / `Partial` in `bean_lower.py`; the compacted 2-level slot kernel lowers & runs on CUDA)
  - Stochastic importance-weighted sparse matmul forward (`K=7` non-pow2): **`max_err = 5.04e-07`**
  - Stochastic importance-weighted sparse matmul backward (`scatter_add` with duplicate indices `[2, 2, 5, 0]`): **`max_err = 2.71e-07`**

---

## 4. P1-2 Vocabulary Expansion 3-Way × 2-Family Benchmark (Honest Results)

Reproducible command: `python scripts/bench_v06_vocab_evolution.py` (10 seeds × 800 evaluations/task, equal eval budget, tracked wall-clock ms, zero motif hardcoding):

| Family / Task | In-Dist? | Fixed (`solved / med_mse / wall`) | Static-Expanded (`solved / med_mse / wall`) | Adaptive-Expanded (`solved / med_mse / wall / prunes`) | Honest Assessment |
|---|---|---|---|---|---|
| **A** `heldout_bilin_silu` | Yes | `0/10` / `0.0463` / `153.6ms` | **`3/10`** / **`0.00418`** / `424.8ms` | `1/10` / `0.00423` (lowest mean `0.0107`) / `548.2ms` / `0` | Static wins solve count; Adaptive lowest mean MSE |
| **A** `heldout_silu_of_sum_gated` | Yes | `0/10` / `0.1034` / `187.0ms` | **`1/10`** / **`0.0390`** / `473.6ms` | `0/10` / `0.0623` / `471.1ms` / `1` | Static wins; Adaptive had 1 premature prune |
| **A** `heldout_swiglu_residual` | Yes | `0/10` / **`0.1341`** / `144.8ms` | `0/10` / `0.3367` / `583.1ms` | **`1/10`** (`39` evals) / `0.2994` / `462.9ms` / `0` | Adaptive improves over Static (solves 1/10, faster, lower MSE) but median MSE still trails Fixed |
| **A** `heldout_ood_gaussian_bump` | **OOD** | `0/10` / `0.1432` / `93.3ms` | `0/10` / `0.1370` / `367.8ms` | `0/10` / **`0.1179`** / `517.2ms` / `2` | Adaptive prunes unhelpful capsule in 2/10 seeds; lowest MSE |
| **B** `heldout_quad_mix` (`(X²+X)*Y+Z`) | Yes | `3/10` / `0.4041` / `148.7ms` | `4/10` / `0.4307` / `210.9ms` | **`4/10`** / **`0.2519`** / **`144.5ms`** / `6` | **Clear Adaptive win** on non-SiLU family (best MSE & fastest wall-clock) |
| **B** `heldout_quad_ood_tanh` (`tanh(X)-Y`) | **OOD** | **`7/10`** / **`0.0`** / `77.1ms` | `3/10` / `0.0936` / `306.9ms` | `6/10` / **`0.0`** (lowest mean `0.0190`) / `92.5ms` / `7` | **Strong negative-transfer recovery**: Static collapsed `7/10 -> 3/10` (`4×` slower); Adaptive pruned in `7/10` seeds and recovered `6/10` & `92.5ms`! |

---

## 5. Remaining Unsupported Features & Release-Readiness Assessment

- **Remaining Explicitly Unsupported / Partial Features:**
  1. Unconditional IEEE-754 ULP bounds for cancellation-prone rewrites (`addAssoc`, `distrib`, `expAdd/Sub`, reduction reassociation) without symbolic interval/condition-number proofs — explicitly fail closed under `FP_REFINEMENT`.
  2. Continuous probability distributions and asymptotic concentration bounds in Lean — `Stochastic.lean` proves exact-rational finite discrete distributions only.
  3. Cross-stage mutable `state` or `oracle` whole-program incremental composition — falls back cleanly to whole-program verification or `UNKNOWN`.
  4. Nested `tile_fold`-inside-`tile_fold` CUDA lowering — supported via CPU interpreter; GPU execution uses the flattened 2-level slot kernel `build_hierarchical_sparse_gemm_gpu_bean`.
  5. Physical hardware execution on AMD ROCm/HIP, NVIDIA Hopper (`sm_90`), Blackwell (`sm_100`/`sm_120`), and CUDA 12.5+ PTX 8.5 — validated structurally/via codegen only.
- **Release-Readiness Assessment:**
  - All P0 soundness vulnerabilities identified in this audit have been confirmed, reproduced, fixed at their root causes, and covered by adversarial Lean 4 and Python regression tests.
  - CI (`ci.yml`, `nightly-fuzz.yml`, `publish-pypi.yml`) and `Makefile` are now synchronized across all v0.6 modules, Lean theorems, and packaging checks, including the live GitHub Actions wheel `.olean` workspace root-cause fix (`_ensure_built_packaged_workspace`).
  - **Pre-Freeze Expansion & Final Release-Hardening Addendum:**
    - Added `ApproxCert.lean` (8 theorems), `Lifetime.lean` (8 theorems incl. topological acyclicity, unique IDs, alias write-disjointness, and transitive mutable dependency rejection), and strengthened `Stochastic.lean` (11 theorems incl. non-empty streams and direct `claimedWeighted_unbiased`), bringing the audited Lean 4 TCB to **37 files / 201 core theorems** (0 `sorry`, 0 `native_decide`, 0 custom axioms).
    - Upgraded `bean_incremental.py` to default to `verify_evidence_mode="authoritative"` (replaying all disk-loaded certificates in Lean 4; rejecting self-consistent unkeyed SHA-256 disk forgeries), added keyed HMAC-SHA256 authentication + `authoritative=False` tagging for opt-in `trusted_local_cache`, and added `verify_external_evidence(...)`.
    - Resolved all built-in approximation contract counterexamples (`rcp_nr(0..8)`, `rsqrt_nr(0..8)`, `exp_poly` derivative & output range, `exp_range_reduced`, honest `EMPIRICALLY_OBSERVED` on `silu_piecewise`, non-upgrading `compose_approx_contracts`, and Lean `certify_composed_approx_lean`).
    - Fixed packaged `bean_resources/lean` auto-materialization when callers forward resolved `lean_dir`, restored 82/82 3-way CI manifest parity, and passed clean wheel & sdist installations outside the repo.
  - **Status: SEE [`docs/V06_RELEASE_READINESS.md`](V06_RELEASE_READINESS.md) FOR FINAL RELEASE GATE** (do **not** publish `v0.6` to PyPI or tag until explicitly authorised).
