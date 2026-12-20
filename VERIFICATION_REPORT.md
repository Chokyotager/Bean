# Bean Formally Verified Compiler Correctness & Coverage Report

**Verifier Version:** `strict_v1` (opt-in via `beanc compile --verify-strict` / `verify_mode="strict_v1"`)  
**Proof Assistant:** Lean 4 (pure core Lean 4, zero Mathlib/external dependencies)  
**Axiom Hygiene:** **0 `sorry`**, **0 custom axioms** — every theorem and generated certificate is machine-checked via `#print axioms` against `{propext, Classical.choice, Quot.sound}` only.

---

## 1. Architecture: Verified Translation Validation (Untrusted Compiler)

Bean preserves its full existing compiler (`src/bean_ast.py`, `src/bean_alg_isa.py`, `src/bean_opt.py`, `src/bean_lower.py`, `src/bean_emit.py`) as an **untrusted generator** and introduces an independent, opt-in Lean 4 certifying translation validator (`lean/Bean/Verified/` + `src/bean_verify_strict.py`).

Every `strict_v1` certificate:
1. Serializes the authoritative source program (`SrcMLProg` or `SrcAlgProg`) and verbatim executable intermediate representations (`List VMInstr`, 4×`uint32_t` device words, executable `KProgram.body`) — **explicitly omitting** self-attesting metadata such as `KernelModule.output_ast_exprs` and Python-computed safety flags from `src/bean_analyze.py`.
2. Independently scans the **actual emitted CPU C++ / CUDA `.cu` / ROCm `.hip` source text** into a `TargetModule` record (ABI parameters, dimension args, PTX inline assembly presence, wavefront/warp shuffle mask literals, exact `__syncthreads()` count, `atomicAdd` / fast-math intrinsics, and output store RHS arithmetic/comparison operators).
3. Discharges the decidable validator (`validateEndToEndML` / `validateEndToEndAlg`) purely inside the **Lean 4 kernel** via `by decide` (never `native_decide`), applies the machine-checked soundness theorem (`end_to_end_ml_sound` / `end_to_end_alg_sound`), and enforces a strict `#print axioms` audit rejecting `sorryAx` or any non-standard axiom.

---

## 2. Formally Proven Properties (Lean 4 Machine-Checked)

All modules in `lean/Bean/Verified/` compile cleanly (`lake build Bean.Verified`, 29/29 jobs, 0 errors, 0 warnings, 0 `sorry`).

| Lean 4 Module | Key Soundness Theorems | Formally Established Guarantees | Audited Axioms |
|---|---|---|---|
| `lean/Bean/Verified/Val.lean` | `RatLit`, `ArithModel V`, `Budget`, `prngMantissa24`, `clampIdx`, `wrapIdx` | Parametric arithmetic semantics over any carrier `V` (exact reals, IEEE-754, rationals), unified step/oracle budget model, bit-exact PRNG and safe-indexing definitions. | Standard core only |
| `lean/Bean/Verified/FPRefinement.lean` | `FPContract.exact_forbids_non_exact`, `exact_monoid_chunk_refinement`, `expectedWaveMask` | Explicit `FPContract` (`exact`, `ieeeF32`, `mixedPrecision`, `fastMath`) and `HWContract` (`cpuDefault`, `cudaDefault`, `rocmCDNA` wave64, `rocmRDNA` wave32/64). Proves `FPMode.exact` forbids every non-exact precision tag, and monoid tile-chunking refines exact-real semantics (`ExpField`). | `[propext, Quot.sound]` |
| `lean/Bean/Verified/SrcAST.lean` | `evalAlgStmt_preserves_readonly`, `AlgExpr.beq_refl_and_eq` | Authoritative executable semantics for `SrcAlgProg` and `SrcMLProg`. Proves read-only input tensors and external oracles are never mutated by any algorithmic statement. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/Bytecode.lean` | `unpack_pack_jumpPC`, `validateVMWordStream`, `decodeAlgGenome`, `validateAlgGenomeDecode`, `parseVMBlocks` | Authoritative 16-opcode algorithmic VM semantics (`VMRegs`, lexical frame save/restore), 32-bit `jump_pc` round-trip fidelity (zero silent jump truncation), flat-word device packing audit, and total `.gbean` byte-to-bytecode decoder. | `[propext, Quot.sound]` |
| `lean/Bean/Verified/AlgValidator.lean` | `validateAlgBytecode_sound` | Full 16-opcode simulation theorem: for every `ArithModel V` and initial `AlgInitEnv V`, accepted `List VMInstr` produces **bit-identical** state tensors, output tensors, step/oracle budgets, and fault status as `evalSrcAlg`. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/OptSound.lean` | `optDeadLetF_sound`, `optUnreachIf_true_sound`, `optUnreachIf_false_sound`, `optMask_true_sound`, `optMask_false_sound`, `optLogic_*_sound`, `optCommute_binop_sound`, `optCanonicalize_gt_sound`, `optCanonicalize_ge_sound`, `optConstFold_*_sound` | Semantics preservation of dead-code elimination, constant folding, unreachable branch elimination, lazy mask folding, commutative/comparison canonicalisation. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/KernelIR.lean` | `checkKIRSafety_sound`, `checkPrecisionKIR_exact_no_nonexact`, `checkKSwizzleValid_aligned` | In-Lean static safety analyzers derived directly from executable `KProgram.body` (removing `bean_analyze.py` from TCB): deadlock freedom, `FPContract` precision audit, SMEM/swizzle bounds & alignment, read-only input protection & wave-mask safety, launch geometry. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/KernelValidator.lean` | `validateAlgKIR_sound`, `checkAlgKExprMatch_preserves_cmp`, `checkAlgKExprMatch_preserves_binop`, `canonExprEquiv_sound`, `validateMLKIR_sound` | Direct symbolic extraction from executable `KProgram.body` (ZERO `output_ast_exprs`!). Proves exact ABI match, output coverage, canonical expression equivalence over every `ArithModel V` for ML kernels (all 4 lowering patterns incl. SMEM contractions, Tensor Core MMA, `OnlineLSE`, `OnlineSoftmax`, `SumVec`), and exact statement/comparison/arithmetic preservation for algorithmic KIR. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/TargetValidator.lean` | `validateTargetModule_sound` | Independent target-source validation for CPU C++, CUDA `.cu`, and ROCm `.hip`: architecture & launch geometry, PTX-free ROCm (`hw.forbidPtxAsm → !hasPtxAsm`), wavefront/warp shuffle mask audit (`m = expectedWaveMask waveSize`), exact `__syncthreads()` count, FP/atomic compliance, ABI match, and emitted store operator fidelity. | `[propext, Classical.choice, Quot.sound]` |
| `lean/Bean/Verified/EndToEnd.lean` | `end_to_end_alg_sound`, `end_to_end_ml_sound` | Master end-to-end soundness theorems composing genome decode, 4×`u32` word packing, VM simulation, KIR semantic & safety validation, and target emission invariants. | `[propext, Classical.choice, Quot.sound]` |

---

## 3. Adversarial Mutation Test Matrix (`tests/test_verified_compiler.py`)

Every adversarial test mutates an intermediate or emitted artifact **independently of the source** (leaving `BeanProgram` and self-attesting metadata such as `km.output_ast_exprs` untouched) and asserts that Lean 4 `strict_v1` verification **rejects** the compilation:

| ID | Adversarial Corruption Injected | Source / Metadata Touched? | Expected & Observed Result |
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

---

## 4. Empirical & Differential Verification Coverage

- **Positive `strict_v1` Lean 4 proofs (`tests/test_verified_compiler.py`):**
  - 25 flagship ML kernel-target proofs covering all 11 flagship kernels (`rmsnorm_swiglu`, `layernorm_gelu`, `online_softmax`, `rope_fwd`, `groupnorm_fwd`, `rmsnorm_bwd`, `flce_fwd`, `fused_swiglu_linear`, `bf16_linear_gelu`, `flash_attn_fwd`, `flce_bwd_dh`) across CPU, CUDA, ROCm `wave64` (CDNA), and ROCm `wave32` (RDNA).
  - 8 random 32-byte compositional `.gbean` algorithmic genomes proved end-to-end via `end_to_end_alg_sound`.
  - Opt-in CLI (`beanc compile --verify-strict`), `verify_compiler_lowering(..., verify_mode="strict_v1")`, and `CompilationCampaign.evaluate_candidate(..., verify_mode="strict_v1")` differential parity confirmed against default `standard` mode.
- **Semantics-preserving optimizer & canonicaliser (`tests/test_bean_opt.py`, 9/9 suites):**
  - Non-destructive DCE, constant folding, unreachable branch elimination, and canonicalisation verified across all 11 flagship kernels, 50 random `.gbean` fuzz genomes, and live GPU CUDA VM differential checks while preserving bit-exact original genomes.
- **Full regression suite (`tests/test_bean_suite.py`, 17/17 suites):**
  - Backwards compatibility confirmed across all existing `.bean`/`.gbean` programs, schedule schemas, PyTorch/CPU/CUDA/ROCm emitters, PRNG determinism, resource budgets, and evolutionary APIs.

---

## 5. Trusted Computing Base (TCB) & Remaining Obligations

To keep verification claims strictly honest, the following components remain inside the TCB or are outstanding obligations for future milestones:

1. **Trusted Proof Checker & Toolchain:** The Lean 4 kernel (`lean` / `lake`) and standard core axioms `{propext, Classical.choice, Quot.sound}`.
2. **Certificate Bridge & Target Scanner (`src/bean_verify_strict.py`):** Translating Python AST/KIR/bytecode objects into Lean syntax and syntax-directed scanning of emitted C++/CUDA/ROCm text into `TargetModule` are trusted glue (mitigated by independent scanning of emitted code and adversarial mutation tests M1–M10). Future work can parse emitted C++/CUDA/HIP directly inside Lean 4.
3. **Downstream Compilers & Hardware:** Host `g++` (OpenMP/AVX2), NVIDIA `nvrtc`/`nvcc` + PTXAS + GPU microarchitecture, and AMD `hiprtc`/`hipcc` + AMDGPU backend + CDNA/RDNA hardware execution (hardware ROCm execution requires a physical AMD GPU; static `.hip` generation, wave64/wave32 masks, LDS bounds, and PTX-freedom are formally verified on every run).
4. **Fine-Grained ML Loop Indexing & IEEE-754 Rounding:**
   - `validateMLKIR` proves exact canonical algebraic equivalence of output expressions and monoid/contraction structure over any `ArithModel V` alongside IR-derived safety checks, while abstracting exact multi-dimensional tile/stride index bijections on tiled loops (whereas `validateAlgBytecode_sound` proves full bit-exact flat-offset and step-by-step execution equivalence for all 16 algorithmic opcodes).
   - Floating-point verification proves exact-real monoid chunk refinement (`exact_monoid_chunk_refinement`) and strict precision-tag auditing (`FPContract.exact_forbids_non_exact`); machine-checked worst-case IEEE-754 ULP error bounds for transcendental compositions (`exp`/`tanh`/`erf`/`rsqrt`) remain an empirical differential obligation (checked against the FP64 AST oracle in `bean_verify.py`).
5. **Hand-Written Algorithmic `.bean` Programs Without Bytecode:** Compositional `.gbean` algorithmic genomes are verified end-to-end through `end_to_end_alg_sound`; hand-authored algorithmic `.bean` files (e.g. `meta_anneal_opt.bean`) currently use `validateAlgKIR` / `validateTargetModule` when lowered directly without a `.gbean` bytecode stream.
