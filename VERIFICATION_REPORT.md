# Bean Formally Verified Compiler Correctness & Coverage Report

**Verifier Version:** `strict_v1` (opt-in via `beanc compile --verify-strict` / `verify_mode="strict_v1"`)  
**Proof Assistant:** Lean 4 (pure core Lean 4, zero Mathlib/external dependencies)  
**Axiom Hygiene:** **0 `sorry`**, **0 custom axioms** — every theorem and generated certificate is machine-checked via `#print axioms` against `{propext, Classical.choice, Quot.sound}` only.

---

## 1. Architecture: Verified Translation Validation (Untrusted Compiler)

Bean preserves its full existing compiler (`src/bean_ast.py`, `src/bean_alg_isa.py`, `src/bean_opt.py`, `src/bean_lower.py`, `src/bean_emit.py`) as an **untrusted generator** and introduces an independent, opt-in Lean 4 certifying translation validator (`lean/Bean/Verified/` + `src/bean_verify_strict.py`).

Every `strict_v1` certificate:
1. Serializes the authoritative original source program (`SrcMLProg` or `SrcAlgProg`) — and, when `--opt` is enabled, both `origSrc` and `optSrc` — together with verbatim executable intermediate representations (`List VMInstr`, 4×`uint32_t` device words, executable `KProgram.body`), **explicitly omitting** self-attesting metadata such as `KernelModule.output_ast_exprs` and Python-computed safety flags from `src/bean_analyze.py`.
2. Independently parses the **actual emitted CPU C++ / CUDA `.cu` / ROCm `.hip` source text** using a fail-closed recursive-descent expression parser into a `TargetModule` record containing ABI parameters, dimension args, PTX inline assembly presence, wavefront/warp shuffle mask literals, exact `__syncthreads()` count, `atomicAdd` / fast-math intrinsics, **ordered `TargetExpr` ASTs (with explicit type casts, never stripping `(int)`/`(float)`/precision casts) for both LHS store offsets and RHS store values**, **reduction / monoid-combine / dot-accum / accumulator updates (`TargetAccumFact`)**, and **float scalar declarations (`decls`)**.
3. Discharges the decidable validator (`validateEndToEndML` / `validateEndToEndMLWithOpt` / `validateEndToEndAlg` / `validateEndToEndAlgSrc`) purely inside the **Lean 4 kernel** via `by decide` (never `native_decide`), applies the machine-checked soundness theorem, and enforces a strict `#print axioms` audit rejecting `sorryAx` or any non-standard axiom.
4. **Fails closed** on every unsupported compilation path under `strict_v1` (e.g., `--targets pytorch --verify-strict`, `ast_only=True` under `verify_mode="strict_v1"`, unverified algorithmic `--opt --verify-strict`, and any uncertified algorithmic/ML campaign evaluation).

---

## 2. Formally Proven Properties (Lean 4 Machine-Checked)

All modules in `lean/Bean/Verified/` compile cleanly (`lake build Bean.Verified`, 31/31 jobs, 0 errors, 0 warnings, 0 `sorry`; 31+ core soundness theorems audited).

| Lean 4 Module | Key Soundness Theorems | Formally Established Guarantees | Audited Axioms |
|---|---|---|---|
| `lean/Bean/Verified/Val.lean` | `RatLit`, `ArithModel V`, `Budget`, `prngMantissa24`, `clampIdx`, `wrapIdx` | Parametric arithmetic semantics over any carrier `V` (exact reals, IEEE-754, rationals; including `BinOp.floorDiv`/`BinOp.mod`), unified step/oracle budget model, bit-exact PRNG and safe-indexing definitions. | Standard core only |
| `lean/Bean/Verified/FPRefinement.lean` | `FPContract.exact_forbids_non_exact`, `exact_monoid_chunk_refinement`, `expectedWaveMask` | Explicit `FPContract` (`exact`, `ieeeF32`, `mixedPrecision`, `fastMath`) and `HWContract` (`cpuDefault`, `cudaDefault`, `rocmCDNA` wave64, `rocmRDNA` wave32/64). Proves `FPMode.exact` forbids every non-exact precision tag, and monoid tile-chunking refines exact-real semantics (`ExpField`). | `[propext, Quot.sound]` |
| `lean/Bean/Verified/IntervalSkip.lean` | `extractPredInterval_sound`, `interval_complement_inactive`, `tile_range_covers_active`, `foldRange_eq_active_interval`, `tiled_fold_skip_empty_tiles`, `pred_masked_fold_skip_sound`, `symBoundLe_sound`, `checkIntervalSkipCert_sound` | Generic symbolic affine predicate-to-interval extraction, tile-aligned active range covering, universal monoid reduction-identity preservation over any `Bean.OnlineMonoid` (`Sum`, `Max`, `OnlineLSE`, `OnlineSoftmax`, `SumVec`, `Product`), and decidable fail-closed `IntervalSkipCert` validation rejecting non-identity neutrals and active-tile truncation. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/SrcAST.lean` | `evalAlgStmt_preserves_readonly`, `AlgExpr.beq_refl_and_eq` | Authoritative executable semantics for `SrcAlgProg` and `SrcMLProg`. Proves read-only input tensors and external oracles are never mutated by any algorithmic statement. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/Bytecode.lean` | `unpack_pack_jumpPC`, `validateVMWordStream`, `decodeAlgGenome`, `validateAlgGenomeDecode`, `parseVMBlocks` | Authoritative 16-opcode algorithmic VM semantics (`VMRegs`, lexical frame save/restore), 32-bit `jump_pc` round-trip fidelity (zero silent jump truncation), flat-word device packing audit, and total `.gbean` byte-to-bytecode decoder. | `[propext, Quot.sound]` |
| `lean/Bean/Verified/AlgValidator.lean` | `validateAlgBytecode_sound` | Full 16-opcode simulation theorem: for every `ArithModel V` and initial `AlgInitEnv V`, accepted `List VMInstr` produces **bit-identical** state tensors, output tensors, step/oracle budgets, and fault status as `evalSrcAlg`. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/OptSound.lean` | `optDeadLetF_sound`, `optUnreachIf_true_sound`, `optUnreachIf_false_sound`, `optMask_true_sound`, `optMask_false_sound`, `optLogic_*_sound`, `optCommute_binop_sound`, `optCanonicalize_gt_sound`, `optCanonicalize_ge_sound`, `optConstFold_*_sound` | Semantics preservation of dead-code elimination, constant folding, unreachable branch elimination, lazy mask folding, commutative/comparison canonicalisation. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/KernelIR.lean` | `checkKIRSafety_sound`, `checkPrecisionKIR_exact_no_nonexact`, `checkKSwizzleValid_aligned`, `evalRowMajor_lt_prod`, `evalRowMajor_injective`, `tiledPartition_bijective`, `stridedPartition_bijective`, `vecPartition_bijective` | In-Lean static safety analyzers derived directly from executable `KProgram.body` (removing `bean_analyze.py` from TCB): deadlock freedom, `FPContract` precision audit, SMEM/swizzle bounds & alignment, read-only input protection, wave-mask safety, launch geometry, positive loop steps & non-zero bounds, GPU `OutputOwnership` lane/tile-product coverage, row-major bounds & injectivity, and tiled/strided/vectorized partition bijections. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/KernelValidator.lean` | `validateAlgKIR_sound`, `checkAlgKExprMatch_preserves_cmp`, `checkAlgKExprMatch_preserves_binop`, `canonExprEquiv_sound`, `canonExprListEq_sound`, `canonExprOptEq_sound`, `canonExprOptListEq_sound`, `addrExprEq_sound`, `contractEntryEq_sound`, `validateMLKIR_sound`, `validateMLOptEquiv_sound` | Direct symbolic extraction from executable `KProgram.body` (ZERO `output_ast_exprs`!). Proves exact ABI match, output coverage, **symbolic row-major `AddrExpr` equivalence for output stores, input tensor loads, AND contraction operand rows**, **index-keyed intermediate tile-array tracking** (`arrEnv`/`arrCoordEnv`), **full `tile_fold` reduction-body & boolean-predicate equivalence (`evalCanonBool`)**, **ML optimization preservation (`origSrc ≡ optSrc`) over commutative `ArithModel`s** (keeping `-`, `/`, predicates, and addresses strictly preserved), and exact statement/comparison/arithmetic preservation for algorithmic KIR. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/TargetValidator.lean` | `targetExprEq_sound`, `validateTargetModule_sound` | Independent target-source validation for CPU C++, CUDA `.cu`, and ROCm `.hip`: architecture & launch geometry, PTX-free ROCm, wavefront/warp shuffle mask audit, exact `__syncthreads()` count, FP/atomic compliance, ABI match, **ordered `TargetExpr` semantic equality WITH explicit type casts (`TargetExpr.cast`) for both LHS store offsets and RHS store values**, **bidirectional reduction / monoid-combine / dot-accum / accumulator-update verification (`TargetAccumFact`)**, and **float scalar declaration verification (`decls`)**. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/EndToEnd.lean` | `end_to_end_alg_sound`, `end_to_end_alg_src_sound`, `end_to_end_ml_sound`, `end_to_end_ml_opt_sound`, `validateIntervalSkipCerts_sound`, `end_to_end_ml_skip_sound` | Master end-to-end soundness theorems covering (1) compositional `.gbean` algorithmic pipelines, (2) hand-authored algorithmic `.bean` programs (e.g. `meta_anneal_opt.bean`), (3) direct ML compilation pipelines, (4) optimization-preserving ML pipelines (`origSrc → optSrc → KernelIR → TargetModule`), and (5) symbolic interval tile-skipping certificates. | `[propext, Classical.choice, Quot.sound]` |

---

## 3. Adversarial Mutation & Soundness Test Matrix (`tests/test_verified_compiler.py`)

Every adversarial test mutates an intermediate or emitted artifact **independently of the source** (leaving `BeanProgram` and self-attesting metadata such as `km.output_ast_exprs` untouched) and asserts that Lean 4 `strict_v1` verification **rejects** the compilation (or genuinely certifies valid generalized programs and strict campaigns):

| ID | Adversarial Corruption / Soundness Probe | Source / Metadata Touched? | Expected & Observed Result |
|---|---|---|---|
| **M1** | FLCE subtraction-to-addition (`-` → `+`) inside executable `km.body` (`KStoreGmem('loss', ...)`) | Source AST & `km.output_ast_exprs` untouched | **REJECTED** by `validateMLKIR` |
| **M2a** | Reversed optimiser comparison (`<` ↔ `>`, `<=` ↔ `>=`) inside `CompiledBytecode` (`OP_CMP_B`) | Source AST untouched | **REJECTED** by `validateAlgBytecode` |
| **M2b** | Reversed optimiser comparison directly inside executable algorithmic `km.body` (`KBinOp`) | Source AST & bytecode untouched | **REJECTED** by `validateAlgKIR` |
| **M3** | 1-byte corruption in raw `.gbean` genome bytes vs decoded `CompiledBytecode` | Bytecode & AST untouched | **REJECTED** by `validateAlgGenomeDecode` |
| **M4** | Corrupted 4×`uint32_t` device VM word stream / `jump_pc` word | Bytecode & AST untouched | **REJECTED** by `validateVMWordStream` |
| **M5** | Injected CTA deadlock (`KCtaBarrier` inside `laneVarying` `KIf`) in executable `km.body` | Source AST untouched | **REJECTED** by `checkDeadlockFreeKIR` |
| **M6** | Hidden `cast_f16` precision tag in executable `km.body` under `FPContract.strictExact` | Source AST untouched | **REJECTED** by `checkPrecisionKIR` |
| **M7** | Corrupted `KSwizzle` (`S < B`) in executable `km.body` | Source AST untouched | **REJECTED** by `checkSmemSwizzleKIR` |
| **M8a** | 32-bit `0xFFFFFFFF` shuffle mask injected into ROCm `.hip` under `HWContract.rocmCDNA` (`wave64`) | Source AST & KIR untouched | **REJECTED** by `validateTargetModule` |
| **M8b** | PTX inline `asm volatile("mma.sync...")` injected into ROCm `.hip` | Source AST & KIR untouched | **REJECTED** by `validateTargetModule` |
| **M9** | Direct `-` → `+` corruption in emitted CPU C++ `loss` store text | **Both** Source AST & KIR untouched | **REJECTED** by `validateTargetModule` |
| **M10** | Dropped `__syncthreads();` in emitted CUDA `.cu` source text | **Both** Source AST & KIR untouched | **REJECTED** by `validateTargetModule` |
| **M11** | Non-commutative operand swap `lse_val - run_z_tgt[r]` → `run_z_tgt[r] - lse_val` in emitted CPU C++ | **Both** Source AST & KIR untouched | **REJECTED** by ordered `TargetExpr` (`validateTargetModule`) |
| **M12** | Skipped contraction loop (`k0.end = KLit(0, "i32")`) in executable `km.body` | Source AST & `km.output_ast_exprs` untouched | **REJECTED** by `analyzeKLoopDomain` / `checkBoundsOwnershipKIR` |
| **M13** | Overwritten output address (`loss.offset_u64 = KLit(0, "u64")`) in executable `km.body` | Source AST & `km.output_ast_exprs` untouched | **REJECTED** by row-major `AddrExpr` (`validateMLKIR`) |
| **M14** | Direct LHS store subscript corruption (`loss[0ULL] = ...`) in emitted CPU C++ | **Both** Source AST & KIR untouched | **REJECTED** by `TargetStoreFact.offsetExpr` (`validateTargetModule`) |
| **M15** | Corrupted GPU `OutputOwnership` tile-product mismatch (`tile_m * tile_n ≠ lanes * elems_per_lane`) | Source AST untouched | **REJECTED** by `checkOwnershipForLaunch` (`checkBoundsOwnershipKIR`) |
| **M16** | `MetaOptimizationCampaign(..., verify_mode="strict_v1")` on hand-authored `examples/meta_anneal_opt.bean` | Full campaign pipeline | **CERTIFIED** (`status=PASS, lean_verified=True` via `end_to_end_alg_src_sound`) |
| **M17** | Swapped-operand contractions (`contract(W[v,:], H[t,:]^T)` & Pattern-3 `contract(Wgate[n,:], X[m,:]^T)`) on CPU & CUDA | Valid generalized source | **COMPILED ACCURATELY & CERTIFIED** via `end_to_end_ml_sound` / `end_to_end_ml_opt_sound` |
| **M18** | Changed reduction predicate (`v == target` → `v != target`) between `origSrc` and `optSrc` | `optSrc` vs `origSrc` | **REJECTED** by fold-body equivalence in `validateMLOptEquiv` |
| **M19** | Corrupted contraction input address (`dot.lhs_offset_u64 = KLit(0, "u64")`) in executable `km.body` | Source AST & `km.output_ast_exprs` untouched | **REJECTED** by input `AddrExpr` semantics in `validateMLKIR` |
| **M20** | Mutated reduction predicate (`hit.init.cond.op = "!="`) inside executable `km.body` | Source AST & `km.output_ast_exprs` untouched | **REJECTED** by `tile_fold` reduction-body extraction in `validateMLKIR` |
| **M21** | Corrupted intermediate tile-array subscript (`run_z_tgt[r]` → `run_z_tgt[0]`) in executable `km.body` | Source AST & `km.output_ast_exprs` untouched | **REJECTED** by index-keyed `arrEnv` tracking in `validateMLKIR` |
| **M22** | Narrowing cast `(int)((lse_val) - (run_z_tgt[r]))` injected into emitted CPU C++ | **Both** Source AST & KIR untouched | **REJECTED** by explicit `TargetExpr.cast` in `validateTargetModule` |
| **M23** | Reduction accumulation corruption (`mc_z_tgt += hit;` → `mc_z_tgt -= hit;`) in emitted CPU C++ | **Both** Source AST & KIR untouched | **REJECTED** by `TargetAccumFact` in `validateTargetModule` |

---

## 4. Empirical & Differential Verification Coverage

- **Positive `strict_v1` Lean 4 proofs (`tests/test_verified_compiler.py`):**
  - **27/27** core Lean 4 soundness theorems audited with `0 sorry` and standard core axioms only.
  - **25/25** flagship ML kernel-target proofs covering all 11 flagship kernels across CPU, CUDA, ROCm `wave64` (CDNA), and ROCm `wave32` (RDNA), plus swapped-operand contractions on both Pattern-2 (`flce_fwd`) and Pattern-3 (`fused_swiglu_linear`) across CPU and CUDA.
  - **8/8** random 32-byte compositional `.gbean` algorithmic genomes proved end-to-end via `end_to_end_alg_sound`.
  - Hand-authored algorithmic `.bean` programs (`examples/meta_anneal_opt.bean`) proved end-to-end via `end_to_end_alg_src_sound` inside `MetaOptimizationCampaign(..., verify_mode="strict_v1")` and `beanc compile --verify-strict`.
  - Optimization-preserving ML compilation (`beanc compile --opt --verify-strict`) proved end-to-end from `origSrc → optSrc → KernelIR → TargetModule` via `end_to_end_ml_opt_sound`.
  - Fail-closed strict gates confirmed for `--targets pytorch --verify-strict`, `ast_only=True` under `verify_mode="strict_v1"`, and unsupported algorithmic `--opt --verify-strict`.
- **Semantics-preserving optimizer & canonicaliser (`tests/test_bean_opt.py`, 9/9 suites):**
  - Non-destructive DCE, constant folding, unreachable branch elimination, and canonicalisation verified across all 11 flagship kernels, 50 random `.gbean` fuzz genomes, and live GPU CUDA VM differential checks while preserving bit-exact original genomes.
- **Full regression suite (`tests/test_bean_suite.py`, 17/17 suites):**
  - Backwards compatibility confirmed across all existing `.bean`/`.gbean` programs, schedule schemas, PyTorch/CPU/CUDA/ROCm emitters, PRNG determinism, resource budgets, and evolutionary APIs.
- **Extensions differential, adversarial & bundle suite (`tests/test_bean_extensions.py`, 4/4 suites):**
  - Verifies higher-rank contractions (3D/4D/mixed-rank), dimension-safe `floordiv`/`mod`, indexed broadcasting, end-to-end `i32` scalar ABI (CPU, CUDA, ROCm emission, PyTorch), symbolic interval & segment tile-skipping with Lean 4 `IntervalSkipCert` proofs and adversarial rejections (active-tile truncation, non-identity neutrals), non-destructive compile-time dtype/mode specialisation, Pareto dominance pruning, `.so` / `.cuh` (nvcc-compiled & GPU-executed) / PyTorch bundle integration, fail-closed `strict_v1` bundle gating, and CLI `beanc bundle`.

---

## 5. Trusted Computing Base (TCB) & Remaining Obligations

To keep verification claims strictly honest, the following components remain inside the TCB or are outstanding obligations for future milestones:

1. **Trusted Proof Checker & Toolchain:** The Lean 4 kernel (`lean` / `lake`) and standard core axioms `{propext, Classical.choice, Quot.sound}`.
2. **Certificate Bridge & Target Parser (`src/bean_verify_strict.py`):** Translating Python AST/KIR/bytecode objects into Lean syntax and recursive-descent parsing of emitted C++/CUDA/ROCm text into `TargetModule` (`TargetExpr` / `TargetAccumFact` / `decls`) are trusted glue (mitigated by fail-closed `unknown` rejection and adversarial mutation tests M1–M23). Future work can parse emitted C++/CUDA/HIP directly inside Lean 4.
3. **Downstream Compilers & Hardware:** Host `g++` (OpenMP/AVX2), NVIDIA `nvrtc`/`nvcc` + PTXAS + GPU microarchitecture, and AMD `hiprtc`/`hipcc` + AMDGPU backend + CDNA/RDNA hardware execution (hardware ROCm execution requires a physical AMD GPU; static `.hip` generation, wave64/wave32 masks, LDS bounds, and PTX-freedom are formally verified on every run).
4. **Full Statement-Level Operational Semantics of Emitted Target C++/CUDA/HIP & IEEE-754 Rounding:**
   - `validateTargetModule` verifies ABI, launch geometry, barriers, wave masks, PTX-freedom, FP/atomic contracts, ordered store LHS offsets & RHS values (with explicit casts), reduction/monoid-combine/dot-accum/accumulator updates, and float scalar declarations; full C++/CUDA/HIP control-flow & loop-header parsing inside Lean 4 (beyond `KernelIR`) remains a future milestone.
   - Floating-point verification proves exact-real monoid chunk refinement (`exact_monoid_chunk_refinement`) and strict precision-tag auditing (`FPContract.exact_forbids_non_exact`); machine-checked worst-case IEEE-754 ULP error bounds for transcendental compositions (`exp`/`tanh`/`erf`/`rsqrt`) remain an empirical differential obligation (checked against the FP64 AST oracle in `bean_verify.py`).
   - Algorithmic `--opt --verify-strict` currently fails closed cleanly rather than certifying optimized algorithmic ASTs (individual algorithmic optimization rewrites are proved in `OptSound.lean`, and composing a full algorithmic optimization equivalence validator is left for a future milestone).
