# Bean Formally Verified Compiler Correctness & Coverage Report (`v0.3`)

**Release:** `v0.3` (compiler-correctness release)  
**Verifier Version:** `strict_v1` (backward-compatible opt-in via `beanc compile --verify-strict` / `verify_mode="strict_v1"`)  
**Proof Assistant:** Lean 4 (`leanprover/lean4:v4.36.0`, pinned in `lean/lean-toolchain`; pure core Lean 4, zero Mathlib/external dependencies)  
**Axiom Hygiene:** **0 `sorry`**, **0 custom axioms**, **0 `native_decide`** — all 44 audited core soundness theorems and every generated certificate are machine-checked inside the Lean 4 kernel via `by decide` and `#print axioms` against `{propext, Classical.choice, Quot.sound}` only.

---

## 1. Architecture: Verified Translation Validation (Untrusted Compiler)

Bean preserves its full existing compiler (`src/bean_ast.py`, `src/bean_alg_isa.py`, `src/bean_gbean_v2.py`, `src/bean_opt.py`, `src/bean_lower.py`, `src/bean_emit.py`, `src/bean_emit_pytorch.py`) as an **untrusted generator** with zero performance regression or change to default compilation, genome semantics, schedules, or evolutionary flexibility. Certification is strictly opt-in, independent, and fail-closed (`lean/Bean/Verified/` + `src/bean_verify_strict.py`).

Every `strict_v1` certificate:
1. Serialises the authoritative inputs:
   - For `.gbean` v2 inputs, the **raw 6-byte genome byte stream**, genome-local ISA dictionary (including active flags and permanent tombstones), bank widths, and float/integer constant pools (`V2Genome`), together with the decoded `SrcMLProg`/`SrcAlgProg`;
   - For legacy `.gbean` v1 algorithmic inputs, the raw 4-byte genome byte stream, `List VMInstr`, and packed 4×`uint32_t` device words;
   - When `--opt` is enabled, both `origSrc` and `optSrc` (for both ML and algorithmic programs);
   - The verbatim executable `KProgram.body`, **explicitly omitting** self-attesting metadata such as `KernelModule.output_ast_exprs` and Python-computed safety flags from `src/bean_analyze.py`.
2. Independently parses the **actual emitted CPU C++ / CUDA `.cu` / ROCm `.hip` source text** using a fail-closed recursive-descent statement and expression parser (`_TargetStmtParser` / `_TargetExprParser`) into a `TargetModule` record containing:
   - ABI parameters, dimension arguments, launch geometry, PTX inline assembly presence, wavefront/warp shuffle mask literals, exact `__syncthreads()` count, `atomicAdd` and fast-math intrinsics;
   - The **full structured target control-flow AST (`List TargetStmt`)**: `forLoop` (capturing exact loop variable, `start`, `end`, **`step`**, comparison operator `<`/`<=`, and nested `body`), `ifStmt` (`cond`, `thenBody`, `elseBody`), `earlyReturn`, `declScalar`, `declArray`, `declSmem`, `assign`, `storeGmem`, `storeSmem`, `vecLoad`, `vecStore`, `ctaBarrier`, `accum`, `warpReduce`, `blockReduce`, `tcMmaLoop`, and fail-closed `unknownStmt`;
   - Ordered `TargetExpr` ASTs (preserving explicit type casts, checked integer-division fault guards, and C++17/CUDA `KLetExpr` lambda expressions `([&]() -> <T> { ... }())`), `TargetAccumFact` updates, and float scalar declarations.
3. Discharges the decidable validator purely inside the **Lean 4 kernel** via `by decide` (never `native_decide`), applies the corresponding machine-checked soundness theorem, enforces `#print axioms` against `{propext, Classical.choice, Quot.sound}`, and records explicit certificate scope metadata (`scope`, `genome_decode_verified`, `exec_simulation_verified`) in the compilation manifest.
4. **Fails closed** on every unsupported compilation path under `strict_v1`.

### Certificate Scopes

| `scope` | Meaning | Theorems |
|---|---|---|
| `"v2_genome_to_target"` | Raw 6-byte `.gbean` v2 genome + ISA dictionary + tombstones + constant pools decoded inside Lean 4 (`decodeV2ToML` / `decodeV2ToAlg`) → optional verified `--opt` → `KernelIR` → full structured `TargetModule` | `end_to_end_v2_ml_sound`, `end_to_end_v2_alg_sound` |
| `"v1_genome_to_target"` | Raw 4-byte `.gbean` v1 algorithmic genome → 16-opcode `List VMInstr` + 4×`uint32_t` words → `SrcAlgProg` ↔ `VM` bit-exact simulation → `KernelIR` → `TargetModule` | `end_to_end_alg_sound` |
| `"src_to_target_exec"` | Direct big-step operational simulation (`evalMLProg → evalMLKIR → evalTargetProg` for ML; `evalAlgStmts → evalAlgKStmts` + lockstep `TargetStmt` body check for algorithmic) | `end_to_end_ml_exec_sound`, `end_to_end_alg_exec_sound` |
| `"src_to_target"` | Parsed `.bean` source → optional verified `--opt` → `KernelIR` (symbolic summary + safety + loop-domain/stride checks) → full structured `TargetModule` (lockstep `TargetStmt` body + ABI/sync/wave/cast checks) | `end_to_end_ml_sound`, `end_to_end_ml_opt_sound`, `end_to_end_alg_src_sound`, `end_to_end_alg_opt_sound` |

---

## 2. Formally Proven Properties (Lean 4 Machine-Checked)

All 14 modules in `lean/Bean/Verified/` compile cleanly (`lake build Bean.Verified`, 37/37 jobs, 0 errors, 0 warnings, 0 `sorry`; **44/44** core soundness theorems audited in Suite 1 of `tests/test_verified_compiler.py`).

| Lean 4 Module | Key Soundness Theorems | Formally Established Guarantees | Audited Axioms |
|---|---|---|---|
| `lean/Bean/Verified/Val.lean` | `RatLit`, `ArithModel V`, `Budget`, `prngMantissa24`, `clampIdx`, `wrapIdx` | Parametric arithmetic semantics over any carrier `V` (exact reals, IEEE-754, rationals; including `BinOp.floorDiv`/`BinOp.mod`), unified step/oracle budget model, bit-exact PRNG and safe-indexing definitions. | Standard core only |
| `lean/Bean/Verified/FPRefinement.lean` | `FPContract.exact_forbids_non_exact`, `exact_monoid_chunk_refinement`, `expectedWaveMask` | Explicit `FPContract` (`exact`, `ieeeF32`, `mixedPrecision`, `fastMath`) and `HWContract` (`cpuDefault`, `cudaDefault`, `rocmCDNA` wave64, `rocmRDNA` wave32/64). Proves `FPMode.exact` forbids every non-exact precision tag, and monoid tile-chunking refines exact-real semantics (`ExpField`). | `[propext, Quot.sound]` |
| `lean/Bean/Verified/IntervalSkip.lean` | `optionMonoid_lift_none`, `extractPredUnion_sound`, `union_complement_inactive`, `disjoint_union_fold_eq_full`, `tiled_disjoint_union_skip_sound`, `symBoundLe_sound`, `checkIntervalSkipCert_sound`, `checkDispatchImpliesSpec_sound` | Explicit `optionMonoid` (`absent` = exact `M.empty` identity), generic finite-union affine predicate extraction (`or` unions + `and` pairwise intersections for attention sinks and sliding windows), ordered disjoint-union tiled folding equivalence over any `Bean.OnlineMonoid`, fail-closed `IntervalSkipCert` checking, and dispatch-implies-specialisation soundness. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/SrcAST.lean` | `evalAlgStmt_preserves_readonly`, `evalMLProg`, `AlgExpr.beq_refl_and_eq` | Authoritative executable big-step semantics for `SrcAlgProg` (including `letSlice` and branch-local `AlgExpr.letExpr`) and `SrcMLProg` (including branch-local `SrcMLExpr.letExpr` and lazy short-circuiting for `mask`, `&&`, `||`). Proves read-only input tensors and external oracles are never mutated. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/Bytecode.lean` | `unpack_pack_jumpPC`, `validateVMWordStream`, `decodeAlgGenome`, `validateAlgGenomeDecode`, `parseVMBlocks` | Authoritative 16-opcode legacy algorithmic VM semantics (`VMRegs`, lexical frame save/restore), 32-bit `jump_pc` round-trip fidelity, flat-word device packing audit, and total v1 `.gbean` byte-to-bytecode decoder. | `[propext, Quot.sound]` |
| `lean/Bean/Verified/AlgValidator.lean` | `validateAlgBytecode_sound` | Full 16-opcode simulation theorem: for every `ArithModel V` and initial `AlgInitEnv V`, accepted `List VMInstr` produces bit-identical state tensors, output tensors, step/oracle budgets, and fault status as `evalSrcAlg`. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/OptSound.lean` | `optDeadLetF_sound`, `optUnreachIf_true_sound`, `optUnreachIf_false_sound`, `optMask_true_sound`, `optMask_false_sound`, `optLogic_*_sound`, `optCommute_binop_sound`, `optCanonicalize_gt_sound`, `optCanonicalize_ge_sound`, `optConstFold_*_sound`, `optLetExpr_*` | Semantics preservation of dead-code elimination, constant folding, unreachable branch elimination, lazy mask folding, branch-local `LetExpr` preservation, and commutative/comparison canonicalisation. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/AlgOptValidator.lean` *(new in v0.3)* | `validateAlgOptEquiv_sound`, `BudgetLe.tickStep`, `BudgetLe.tickOracle` | Whole-program algorithmic optimisation equivalence (`origSrc → optSrc`) under `AlgOptArithLaw M`: proves identical final `outputs`, `states`, and exact oracle evaluation count with monotone step usage (`BudgetLe`) across dead pure-total `letFloat` elimination (`algExprTotalFInScope`), unreachable empty-branch `if` elimination, intra-expression constant folding, guard-safe short-circuiting, and commutative/comparison canonicalisation; fails closed on potentially faulting DCE, unsafe `&&`/`||` commutation, and unmodelled inter-statement constant propagation. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/GBeanV2.lean` *(new in v0.3)* | `validateV2MLDecode_sound`, `validateV2AlgDecode_sound`, `v2Dict_add_preserves_existing`, `v2Dict_tombstone_no_reuse`, `v2Dict_inactive_nop` | Authoritative in-Lean raw `.gbean` v2 decoder mirroring `decode_gbean_v2` (6-byte words, genome-local ISA dictionary, permanent tombstones, bank widths `(128,32,8)` & `(256,64,16)`, constant pools, unsaturated lazy-depth scopes, branch-local `LetExpr` spilling, and exact lowering to `SrcMLProg` / `SrcAlgProg`). Proves dictionary invariants and exact equality `decodeV2ToML g = some src` / `decodeV2ToAlg g = some src`. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/KernelIR.lean` | `checkKIRSafety_sound`, `checkPrecisionKIR_exact_no_nonexact`, `checkKSwizzleValid_aligned`, `evalRowMajor_lt_prod`, `evalRowMajor_injective`, `tiledPartition_bijective`, `stridedPartition_bijective`, `vecPartition_bijective`, `evalMLKIR`, `evalAlgKIR` | In-Lean static safety analysers derived directly from executable `KProgram.body` (deadlock freedom, `FPContract` precision audit, SMEM/swizzle bounds & alignment, read-only input protection, wave-mask safety, launch geometry, positive loop steps & non-zero bounds, GPU `OutputOwnership` coverage, row-major bounds/injectivity, partition bijections), plus **authoritative big-step operational semantics** `evalMLKIR` and `evalAlgKIR` (including `KExpr.letExpr`, lazy `select`/`&&`/`||`, `KStmt.loop`, `KStmt.ifStmt`, `KStmt.earlyReturn`, `KStmt.storeGmem`). | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/KernelValidator.lean` | `validateAlgKIR_sound`, `checkAlgKExprMatch_preserves_cmp`, `checkAlgKExprMatch_preserves_binop`, `canonExprEquiv_sound`, `canonExprOptEq_sound`, `addrExprEq_sound`, `contractEntryEq_sound`, `validateMLKIR_sound`, `validateMLOptEquiv_sound` | Direct symbolic extraction from executable `KProgram.body` (zero self-attesting metadata). Extended in v0.3 with branch-local `CanonMLExpr.letExpr` / `KExpr.letExpr` validation (preserving lazy non-hoisting), exact `CoordInfo.warpId` stride validation (`threadsPerCta / warpSize`), and **fail-closed `badLoop` rejection** catching loop-stride or bound corruption anywhere in the kernel (including inside fallback `else` branches). | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/KernelExecSound.lean` *(new in v0.3)* | `validateMLDirectKIR_exec_sound`, `validateAlgDirectKIR_exec_sound` | Machine-checked forward operational simulation theorems establishing that for every `ArithModel V` and initial state, every non-faulting execution of `evalMLProg` (or `evalAlgStmts`) is matched by `evalMLKIR` (or `evalAlgKIR`) producing **identical final output/state tensors and budgets**, covering `par`/`for` loops, `let`, `if`/`else`, `store`, `mask`, `&&`/`||`, `LetExpr`→`KLetExpr`, `safeIdx`, `rand_*`, `gather`, `popOp`, and read-only `oracle`. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/TargetValidator.lean` | `targetExprEq_sound`, `validateTargetModule_sound`, `evalTargetProg`, `validateTargetDirectExec_sound` | Independent target-source validation for CPU C++, CUDA `.cu`, and ROCm `.hip`: architecture & launch geometry, PTX-free ROCm, wave64/wave32 shuffle masks, exact `__syncthreads()` count, FP/atomic compliance, ABI match, ordered `TargetExpr` equality (with explicit casts, checked division guards, and C++17/CUDA `LetExpr` lambdas), `TargetAccumFact` updates, scalar decls, **lockstep structured `TargetStmt` body matching (`checkTargetBodyMatch`) verifying every loop header (`var`, `start`, `end`, `step`, `<`), `if`/`else`, `earlyReturn`, decl, store, barrier, and reduction**, PLUS big-step target operational semantics `evalTargetProg` and machine-checked KIR-to-target simulation theorem `validateTargetDirectExec_sound`. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/EndToEnd.lean` | `end_to_end_alg_sound`, `end_to_end_alg_src_sound`, `end_to_end_alg_opt_sound`, `end_to_end_alg_exec_sound`, `end_to_end_v2_alg_sound`, `end_to_end_ml_sound`, `end_to_end_ml_opt_sound`, `end_to_end_ml_exec_sound`, `end_to_end_ml_skip_sound`, `end_to_end_v2_ml_sound` | Master end-to-end soundness theorems composing raw genome decoding, optimisation preservation, `KernelIR` semantic & safety validation (including operational simulation), and full structured `TargetModule` verification. | `[propext, Classical.choice, Quot.sound]` |

---

## 3. Adversarial Mutation & Soundness Test Matrix (`tests/test_verified_compiler.py`)

Every adversarial test mutates an intermediate or emitted artifact **independently of the source** (leaving `BeanProgram` and self-attesting metadata untouched) and asserts that Lean 4 `strict_v1` verification **rejects** the compilation:

| ID | Adversarial Corruption / Soundness Probe | Source / Metadata Touched? | Expected & Observed Result |
|---|---|---|---|
| **M1** | FLCE subtraction-to-addition (`-` → `+`) inside executable `km.body` | Untouched | **REJECTED** by `validateMLKIR` |
| **M2a–b** | Reversed optimiser comparison (`<` ↔ `>`) inside v1 `CompiledBytecode` and algorithmic `km.body` | Untouched | **REJECTED** by `validateAlgBytecode` / `validateAlgKIR` |
| **M3–M4** | 1-byte corruption in v1 `.gbean` bytes; corrupted 4×`uint32_t` device word / `jump_pc` | Untouched | **REJECTED** by `validateAlgGenomeDecode` / `validateVMWordStream` |
| **M5–M7** | Injected lane-varying CTA deadlock; hidden `cast_f16` under `FPContract.strictExact`; invalid `KSwizzle` (`S < B`) | Untouched | **REJECTED** by `checkKIRSafety` |
| **M8a–b** | 32-bit `0xFFFFFFFF` shuffle mask or PTX inline asm injected into ROCm `.hip` (wave64 CDNA) | Untouched | **REJECTED** by `validateTargetModule` |
| **M9–M11** | Emitted C++ `-` → `+`; dropped CUDA `__syncthreads()`; non-commutative operand swap `a - b` → `b - a` | Both Src & KIR untouched | **REJECTED** by `validateTargetModule` |
| **M12–M15** | Skipped dot loop (`k0.end = 0`); output overwrite (`loss.offset_u64 = 0`); C++ LHS `loss[0ULL]`; GPU `OutputOwnership` mismatch | Untouched | **REJECTED** by `validateMLKIR` / `validateTargetModule` |
| **M16–M17** | Strict `MetaOptimizationCampaign` on `meta_anneal_opt.bean`; swapped-operand contractions (CPU & CUDA) | Valid source | **CERTIFIED** (`lean_verified=True`) |
| **M18–M23** | Changed opt fold predicate; corrupted contraction input address; KIR fold predicate `!=`; corrupted tile-array index; C++ `(int)` narrowing cast; C++ `mc_z_tgt -= hit` | Untouched | **REJECTED** by `validateMLOptEquiv` / `validateMLKIR` / `validateTargetModule` |
| **M24a** *(v0.3)* | Emitted CPU C++ loop-stride counterexamples on `flce_fwd` (`t0 += 16 → 32`, `r += 1 → 2`, `v0 += 64 → 128`) | Both Src & KIR untouched | **REJECTED** by `checkTargetBodyMatch` |
| **M24b** *(v0.3)* | Loop-stride counterexamples across executable `KernelIR` AND emitted CPU/CUDA/ROCm/Alg (`flce_fwd` `t0.step=32`, `rope_fwd` `d.step=2`, `rmsnorm_swiglu` CUDA & ROCm fallback `d.step=512`, `flash_attn_fwd` CUDA warp-ID `j.step=8`, `meta_anneal_opt` `d.step=2`) | Source untouched | **ALL REJECTED** by fail-closed `badLoop` / `validateAlgKIR` / `checkTargetBodyMatch` |
| **M25** *(v0.3)* | Emitted target `<` → `<=`, bound `V` → `V - 1`, mutated CUDA `earlyReturn` guard `>=` → `>`, injected stray statement `volatile int __evil = 1;` + native execution confirming stride-2 bug leaves sentinel `-999.0` | Both Src & KIR untouched | **ALL REJECTED** by `checkTargetBodyMatch` (`unknownStmt` fail-closed) |
| **M26a–e** *(v0.3)* | Raw `.gbean` v2 corruptions: 1-bit gene flip, mutated `isa_dict` op (`sub_f` → `add_f`), tombstone reuse violation, mutated `const_pool`, unsupported `TopK(2)` monoid | Decoded AST, KIR & target untouched | **ALL REJECTED** by `validateV2MLDecodeExact` / `V2Dictionary.wellFormed` / fail-closed |
| **M27a–b** *(v0.3)* | 19-instruction lazy-overflow guarded-division `LetExpr` v2 genome: positive CPU & CUDA `v2_genome_to_target` proofs; adversarial `/` → `*` inside emitted C++17 lambda; adversarial hoisting of `LetExpr` bindings out of `mask` in KIR | Source untouched | Positive **CERTIFIED**; mutations **REJECTED** |
| **M28a–d** *(v0.3)* | Algorithmic `--opt --verify-strict`: positive proofs (`meta_anneal_opt.bean`, `meta_pop_opt.bean`, DCE/const-fold/unreachable-`if`); adversarial `<` → `>` in `optSrc`, dropping faulting `1.0 / X[i]`, unsafe `&&` commutation across faulting division, unmodelled inter-statement const-prop (`meta_anneal_opt.gbean --opt`) | Untouched | Valid **CERTIFIED**; M28a–d **ALL REJECTED** |

---

## 4. Empirical, Differential & Backward-Compatibility Verification Coverage

All test suites pass with zero failures and zero compiler/emitter/runtime changes compared to `v0.2` (bit-identical generated kernels and zero performance regression):

- **`tests/test_verified_compiler.py` (7/7 suites):**
  - 44/44 Lean 4 core soundness theorems audited (`0 sorry`, standard axioms only).
  - 25/25 flagship ML kernel-target proofs across CPU, CUDA, ROCm `wave64` (CDNA), and ROCm `wave32` (RDNA), plus all 16/16 repository `.gbean` examples (14 v2 under `v2_genome_to_target`, 2 legacy v1 under `src_to_target`) and both algorithmic `.bean` examples under `--opt --verify-strict`.
  - 8/8 random 32-byte legacy v1 `.gbean` algorithmic genomes proved end-to-end via `end_to_end_alg_sound`.
  - All adversarial mutations M1–M28 verified (including all loop-stride counterexamples across KIR and CPU/CUDA/ROCm/Alg).
  - Positive big-step operational simulation (`verify_ml_direct_exec_strict` on `letexpr_direct` / `scale_mask`; `verify_alg_direct_exec_strict` on `simple_alg` with `for`/`if`/`else`/`state`) verified and differentially checked against native `g++ -O2` execution, with fail-closed rejection on unsupported tiled/reduction paths.
- **`tests/test_bean_suite.py` (17/17 suites, live RTX 3090 CUDA + CPU + PyTorch):**
  - Frozen performance controls match `v0.2` (`rmsnorm_swiglu` CUDA `0.3011 ms` / `668.6 GB/s` / `0B spill`, `flce_fwd` CUDA `9.1474 ms` / `0B spill`, `flce_fwd` CPU `3.4204 ms` / `157.0 GFLOPS`).
- **`tests/test_bean_opt.py` (9/9 suites, live CUDA VM 32-genome differential check):** Pass.
- **`tests/test_bean_extensions.py` (5/5 suites, live RTX 3090 CUDA + `.so`/`.cuh` bundles + Lean `strict_v1`):** Pass.
- **`tests/test_gbean_v2.py` (6/6 suites, all 14 examples v2 round-trip + 440 fuzz genomes + 5-seed benchmarks):** Pass (updating algorithmic `.gbean` strict assertions to enforce the stronger v0.3 `v2_genome_to_target` / `genome_decode_verified=True` guarantee).
- **`tests/test_gbean_v2_differential.py` (600 type-directed programs + 192 compiled CPU kernels / 576 runs + 31 counterexamples + 15 adversarial branch-local lazy-binding tests + 100 overflow-heavy fuzz genomes + 11 PyTorch autograd tests):** Pass (upgraded `adv_lazy_overflow_guarded_div` to assert positive v0.3 `LetExpr` certification + adversarial C++17 lambda mutation rejection).
- **`make compile` (`--check-lean` on 5 flagship kernels):** Pass.

---

## 5. Honest Trusted Computing Base (TCB) & Explicit Fail-Closed Boundaries

To keep every verification claim strictly honest, the following components remain inside the TCB or explicitly fail closed under `strict_v1`:

### Remaining Trusted Computing Base (TCB)
1. **Proof Checker & Standard Axioms:** The Lean 4.36.0 kernel (`lean` / `lake`) and standard core axioms `{propext, Classical.choice, Quot.sound}`.
2. **Python Frontend, Certificate Serialisers & Target C++/CUDA/HIP Parser (`src/bean_ast.py`, `src/bean_verify_strict.py`):**
   - For `.bean` files, parsing surface text into Python ASTs and serialising AST/KIR/genome records into Lean definitions remains trusted Python glue (for `.gbean` v2 files, raw genome bytes, ISA dictionaries, tombstones, and constant pools are passed directly into Lean and decoded by Lean's own `decodeV2ToML` / `decodeV2ToAlg`, removing `src/bean_gbean_v2.py` from the decoding TCB for certified v2 kernels).
   - Parsing emitted C++/CUDA/ROCm source text into `TargetModule` (`_TargetStmtParser` / `_TargetExprParser`) remains trusted Python glue, hardened by fail-closed `TargetStmt.unknownStmt` / `TargetExpr.unknown` rejection and adversarial mutation tests M8–M11, M14, M22–M25, M27a.
   - Static C++/CUDA/ROCm preamble helper functions (such as `bean_prng_*`, `bean_argmin`, `bean_online_lse_combine`, `bean_floordiv`) outside the kernel function body are matched by canonical call name rather than re-parsed line-by-line (except `bean_floordiv`/`bean_mod`, whose checked fault-guard contract is independently verified).
3. **Downstream Compilers & Hardware:** Host `g++` (OpenMP/AVX2), NVIDIA `nvrtc`/`nvcc` + PTXAS + GPU microarchitecture, and AMD `hiprtc`/`hipcc` + AMDGPU backend + CDNA/RDNA hardware execution (no physical AMD GPU was present on this host; static `.hip` emission, wave64/wave32 masks, LDS bounds, loop strides, and PTX-freedom are formally verified on every run).
4. **Arithmetic & Hardware Rounding Contract:**
   - Proofs are parametric over an explicit `ArithModel V` (plus `CommArithLaw M` / `AlgOptArithLaw M` when `--opt` is enabled) and `FPContract` (`exact`, `ieeeF32`, `mixedPrecision`, `fastMath`). Exact-real monoid chunk refinement (`exact_monoid_chunk_refinement`) and strict precision-tag auditing (`FPContract.exact_forbids_non_exact`) are machine-checked, while worst-case IEEE-754 ULP error bounds for transcendental compositions (`exp`/`tanh`/`erf`/`rsqrt`) and non-associative floating-point reassociation remain empirical differential obligations verified against the FP64 AST oracle.

### Explicit Fail-Closed Unsupported Paths under `strict_v1`
The following constructs remain fully usable in default (unverified) compilation and evolutionary search, and **explicitly fail closed** under `--verify-strict` / `verify_mode="strict_v1"`:
1. **`--targets pytorch --verify-strict`** and **`ast_only=True` under `verify_mode="strict_v1"`** (no Lean 4 target validator for PyTorch Python code).
2. **Advanced `.gbean` v2 operators outside the verified subset:** `TopK`, `Welford`, `ArgMin`/`ArgMax` monoids, `Entropy`, `scan_fold`, `sort_vec`, `outer_prod`, `permute_view`, and `clamp`/quantisation/bitwise ops not yet modelled in `SrcMLProg`/`KernelValidator`.
3. **Direct big-step operational simulation (`verify_ml_direct_exec_strict` / `verify_alg_direct_exec_strict`):** Currently certifies direct elementwise/branch-local CPU kernels (without cache tiling, `tile_fold` reductions, contractions, or GPU warp/block reductions) and direct-style algorithmic kernels without row-slice aliases or user `let` renaming. Tiled contractions, `tile_fold` reductions, GPU kernels (CUDA/ROCm), and full MetaBean optimisers are certified via `verify_ml_strict` / `verify_alg_src_strict` (symbolic summary equivalence + `checkKIRSafety` + fail-closed `badLoop` + full lockstep `TargetStmt` control-flow matching), which does not yet constitute a single unified big-step operational simulation proof over tiled SIMD/Tensor-Core/warp-shuffle execution.
4. **Inter-statement constant propagation & legacy v1 `--opt`:** `AlgOptValidator` certifies dead pure-total `letFloat` elimination, unreachable empty-branch `if` elimination, intra-expression constant folding, guard-safe short-circuiting, and commutative/comparison canonicalisation; inter-statement constant propagation (such as `meta_anneal_opt.gbean --opt --verify-strict`) and legacy v1 algorithmic bytecode `--opt --verify-strict` explicitly fail closed.
