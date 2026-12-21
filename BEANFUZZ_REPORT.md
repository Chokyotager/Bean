# BeanFuzz Empirical Falsification Report (`v0.3`)

> **Mandatory Scientific Disclaimer:** Passing finite BeanFuzz campaigns demonstrates empirical falsification resistance and **NEVER** constitutes a formal proof of compiler correctness. Formal soundness guarantees come solely from machine-checked Lean 4 proofs (`lean/Bean/Verified/`, 0 `sorry`, standard axioms only).

---

## 1. Architecture Summary (`src/bean_fuzz.py`)

BeanFuzz is a permanent, co-evolutionary compiler and verifier falsification engine operating across **six independent co-evolving populations**:

| Population | Class | Coverage Scope |
|---|---|---|
| **A** | `SourceGenomePop` | Valid `.bean` programs and `.gbean` v2 genomes (`GBeanFile.from_program_v2` + `mutate_v2_genome`), typed AST mutations, subtree crossover, folds, masks, indirect indexing, atomics, BF16 contractions, dtype variations |
| **B** | `SchedulePop` | Legal and boundary-case schedule vectors (`derive_schedule_schema`): multi-warp TC tiles, 128-bit `vec_width`, grid-stride, `split_k`, `pipe_stages`, `unroll`, `swz_B`, corner schedules, crossover, and invalid-schedule probes |
| **C** | `KirMutationPop` | Single and interacting multi-mutation chains on executable `KernelModule.body` (arithmetic/predicate flips, loop stride/bound corruptions, vector lane swaps & lane-0 duplication, removed scalar tails, duplicated atomics, offset zeroing, dropped barriers, precision-tag corruptions, small-literal perturbations) + 5 held-out KIR mutation operators |
| **D** | `TargetMutationPop` | Emitted CPU C++ / CUDA `.cu` / ROCm `.hip` / Triton source mutations (arithmetic, casts, strides, indices, swizzles, literals, wait-depths, balanced operand swaps, barrier drops) + 5 held-out target mutation operators |
| **E** | `ContractDispatchPop` | Launch geometry (`grid_x=0`, `grid_z=-1`, block-dim mismatch), ABI dtype corruption, bundle dispatch mismatch, hardware-contract over-claiming, stale-certificate reuse |
| **F** | `InputShapePop` | Irregular/prime/tiny/misaligned/single-element shapes, NaN/Inf/subnormals/zero/extreme/small-eps inputs, repeated indirect indices, fully-masked rows, metamorphic transforms |

### Search, Isolation & Minimisation

- **Search**: UCB1 multi-armed bandit operator selection (`UCB1Bandit`), compiler-branch coverage tracker (`CoverageTracker`), k-NN behavioural novelty archive (`NoveltyArchive`), and MAP-Elites Quality-Diversity archive (`QDArchive`) indexed by `(mutation_family, defect_class)`.
- **Oracle & Equivalence**: Immutable independent FP64 AST oracle (`interpret_bean_safe`) with condition-number-aware tolerances, `EquivalenceFilter`, and metamorphic invariance probes.
- **Fitness Hierarchy**: `1000` (verifier false acceptance of a demonstrably miscompiled kernel) > `500` (runtime crash / OOB canary violation / sanitizer hazard) > `100` (differential numerical mismatch) > novelty & coverage bonus.
- **Sandboxed Execution (`IsolatedSandbox`)**: Static dangerous-API screen (`validate_safe_kernel_source`), isolated `subprocess` compilation & execution for CPU (`g++`) and GPU (`nvcc`), OS `resource.setrlimit` (`RLIMIT_CPU`, `RLIMIT_DATA`, `RLIMIT_FSIZE`, `RLIMIT_CORE`), strict timeouts, and 16-element pre/post magic canary guard zones detecting OOB writes.
- **Automatic Delta-Debugging (`minimize_counterexample`)**: Zeller `ddmin` shrinks multi-mutation chains, redundant statements, and tensor dimensions into structured JSON counterexample bundles with exact reproduction commands and generated regression snippets.

---

## 2. Verification & Rediscovery Results (`tests/test_bean_fuzz.py`)

Command: `python3 tests/test_bean_fuzz.py` — **8/8 suites PASSED (`52.26s`)**.

### 2.1 Production Hardened `strict_v1` CI Campaign

| Metric | Observed Result |
|---|---|
| Campaign duration | `13.77s` (18 full Lean 4 + native evaluations) |
| Non-equivalent mutation kill rate | **100.00%** |
| Surviving non-equivalent mutations | **0** |
| **Verifier false acceptances** | **0** |
| Compiler coverage states reached | `30` |
| QD archive cells populated | `10` |

### 2.2 Blind 4-Defect Historical Rediscovery (Isolated Sandbox Hooks)

To validate that BeanFuzz genuinely rediscovers non-trivial compiler/verifier defects without hardcoding or weakening production verification, four historical Bean verifier defects were re-introduced strictly inside isolated test hooks (`HistoricalDefectVerifier`, leaving production `bean_verify_strict.py` and `lean/` untouched) and fuzzed blindly with real Lean 4 checks + native CPU/CUDA execution:

| Historical Defect | Rediscovered? | Steps | Backend Executed | Measured Output Diff | Production `strict_v1` False Acceptances |
|---|---|---|---|---|---|
| **Defect 1**: Lossy `limit_denominator(10**7)` float rationalisation (`1e-8 → 2e-8`) | **Yes** | 6 | Native CPU (`g++`) | `15.0` | **0** |
| **Defect 2**: Dropped loop-stride verification (`r += 2`) | **Yes** | 10 | Native CPU (`g++`) | `3.387` | **0** |
| **Defect 3**: Dropped vector-lane identity (`[v1, v0, v2, v3]`) | **Yes** | 10 | Native GPU (`nvcc` RTX 3090) | `5.252` | **0** |
| **Defect 4**: Dropped subtraction operand order (`a - b` vs `b - a`) | **Yes** | 9 | Native CPU (`g++`) | `7.432` | **0** |

### 2.3 Delta-Debugging Minimiser & Evolutionary vs Uniform-Random Comparison

- **Delta-debugging (`ddmin`)**: Automatically shrank a 4-mutation chain down to the minimal single-fault cause `['kir_swap_sub_operands']` and pruned unused `let` bindings into a runnable JSON bundle + syntax-verified regression test snippet.
- **Matched-budget evolutionary vs uniform-random search**: Both achieved `0` false acceptances on hardened `strict_v1`; evolutionary search exercised **5/5** held-out mutation families vs **4/5** for uniform random under identical budgets.
- **Resumable checkpointing**: Verified lossless JSON checkpoint save/reload continuation across campaign restarts.
