# Bean v0.7 — Reflection and Self-Hosting: Implementation Architecture

> **Status:** Active Development (Base: Bean v0.6.0, commit `2c9b86154b0368f2eed5e41fe9f5b21d7e197b60`)  
> **Scope:** Architectural audit of v0.6.0, identified gaps, unified semantic IR design, module decomposition, compatibility guarantees, and milestone acceptance criteria for Bean v0.7.

---

## 1. Audit of Existing v0.6.0 Capabilities & Identified Gaps

### 1.1 Inventory (v0.6.0 Baseline)
- **Python modules:** 59 stdlib-only core modules (`src/bean_*.py`, `src/beanc.py`).
- **Lean 4 verification modules:** 38 `.lean` files (`lean/Bean/**/*.lean`), 201 audited core theorems, 0 `sorry`, 0 `native_decide`, standard axioms (`propext`, `Classical.choice`, `Quot.sound`) only.
- **Test suite:** 82 test suites synchronized 3-way across `Makefile`, `.github/workflows/ci.yml`, and `scripts/run_tests_parallel.py`.
- **Packaging:** Clean `bean-lang==0.6.0` wheel and sdist packaging `bean_resources/lean` and `bean_resources/runtime` with dynamic Lean workspace materialization.

### 1.2 Capability Audit & Downstream Usability Gaps

| Area | Existing v0.6.0 Capability | Identified Gap (Compiler vs API vs Integration) | v0.7 Target Milestone |
|---|---|---|---|
| **Module hashing (`bean_meta.py`)** | `_hash_value_recursive` inspects module attrs via `hasattr(v, an)` | **Bug:** Calling `hasattr(numpy, "str")` (and similar deprecated aliases) triggers NumPy 2.x `FutureWarning` via `numpy.__getattr__`. Fix via safe `vars(v)` inspection without global warning suppression. | **M0** |
| **Native CPU & unified execution** | `bean_nvrtc.py` provides lightweight CUDA compile/load/execute/release; CPU execution requires manual `g++` + `ctypes` or `build/bean_run_cpu` CLI | **Missing Public API:** No stdlib-only `bean_cpu_runner.py` mirroring `bean_nvrtc`, and no unified backend-independent `compile -> load -> execute -> release` interface. | **M7.1** |
| **Launch metadata** | `LaunchMeta.grid_expr: Tuple[str, str, str]` stores raw C expression strings | **Missing Public API:** Downstream consumers must manually parse C expression strings; no typed symbolic AST, overflow checking, or `resolve_grid`/`resolve_block`/`resolve_shared_memory`. | **M7.1** |
| **Abstraction & Polymorphism** | Monomorphic `BeanProgram` kernels, fixed `MonoidInfo` names, capsules (`VocabCapsule`, `CBeanCapsule`) | **Compiler Limitation:** No first-class functions/closures, ADTs (records/tagged unions/Option), parametric polymorphism/traits, user-defined algebraic structures with law provenance, or static monomorphisation/closure conversion. | **M1** |
| **Higher-rank tensor algebra & N-D indexing** | 2D/3D `contract(...)`, 1D/2D `gather(...)`, scalar/atomic `StoreStmt` | **Compiler Limitation:** No first-class arbitrary-rank `einsum(...)`, multi-contraction, broadcasting/diagonal/repeated-index semantics, N-D `scatter_add`/`scatter_set`/`scatter_reduce`, or unified forward+backward N-D lowering. | **M1.1** |
| **Stateful multi-stage loops & associative scans** | `MegaGraph`, `MegaLayerLoop`, `CBeanCapsule` (`WhileTileStmt`), `bean_scan.py` (fixed 6 ops) | **Compiler + Integration Limitation:** No unified multi-stage structured control-flow execution engine with persistent arenas, CUDA Graph capture/replay, arbitrary user-defined associative scans, or single-call native execution of multi-stage algorithms. | **M1.2** |
| **Higher-order AD** | `bean_grad.py` performs 1st-order source-to-source reverse-mode AD on core kernels | **Compiler Limitation:** No forward-mode JVP, no composable `vjp`/`jvp` closure for `bean_grad(bean_grad(p))` (rev-over-rev, fwd-over-rev, rev-over-fwd, HVP), no first-class `stop_grad`/`straight_through`/custom VJP provenance, and limited differentiation through loops/scans/einsum/gathers. | **M1.3** |
| **Reflection & Metaprogramming** | Python-side AST manipulation (`bean_transform.py`, `bean_vocab.py`) | **Compiler Limitation:** No Bean-level typed quotation/unquotation/splicing, hygienic macros, staging separation, bounded compile-time partial evaluation, or genomic representation of metaprograms. | **M2** |
| **Compiler Extensibility** | Hardcoded ops/passes/lowerings in Python compiler source | **Compiler + API Limitation:** No versioned plugin/extension registry for user-defined ops, types, AD rules, passes, and lowerings with explicit verification boundary isolation. | **M3** |
| **Self-Hosting & Bootstrapping** | Compiler implemented 100% in host Python | **Compiler Limitation:** No Bean-implemented compiler components (lexer, parser, typechecker, cost analyzer, opt pass, AD pass, code emitter, cert generator) and no multi-stage Stage 0 -> 1 -> 2 -> 3 bootstrap pipeline. | **M4, M5** |
| **Persistent Machines & Batched VM** | `CompiledBeanAlgorithm.run_native` is single-shot; `CudaAlgVM.run_batch` requires low-level signature & bytecode plumbing | **Missing Public API + Runtime Gap:** No resumable `instantiate`/`step`/`ask`/`tell`/`snapshot`/`restore` state handle; no ergonomic single-call batched GPU VM API with per-candidate isolation and CPU fallback. | **M7.2** |
| **Target Portability** | CUDA, ROCm, CPU, Triton, CuTe, Pallas, PyTorch emitters | **API + Architecture Gap:** No versioned target capability contract registry or extensible target descriptors for Metal, Vulkan/SPIR-V, WebGPU, LLVM with cross-backend conformance checks. | **M7** |
| **Formal Semantics (Lean 4)** | 38 Lean files covering v0.3–v0.6 (SrcAST, KernelIR, VJP, OptSound, EquivCert, CostAlgebra, ApproxCert, Lifetime, Stochastic, NumRepr, SparseComp) | **Verification Gap:** Need Lean 4 formalizations for polymorphic types/closures/ADTs, N-D einsum/gather/scatter, affine recurrence associativity & loop invariants, higher-order AD provenance, and hygienic staging/quotation. | **M6** |
| **Genomic Universality** | `.gbean` v1/v2 & `.cbean` encode fixed kernel/algorithmic ops | **Representation Gap:** Need versioned genomic representation (v3 extension, 100% backward-compatible with v1/v2) encoding higher-order abstractions, einsum/N-D indexing, recurrences/scans, AD transforms, metaprograms, and Bean-written compiler passes. | **M8** |

---

## 2. Unified Typed Semantic Architecture

To avoid parallel, disconnected subsystems, v0.7 extends Bean around a **layered, unified typed semantic pipeline** where every high-level feature lowers cleanly into existing verified cores:

```
  User / Evolved Source (.bean / .gbean v1..v3 / .cbean / Bean Metaprograms)
                                    │
                                    ▼
       ┌────────────────────────────────────────────────────────┐
       │  M2/M3: Hygienic Expansion, Staging & Extensions       │
       │  (bean_reflect.py, bean_ext.py — bounded, typed, pure) │
       └────────────────────────────┬───────────────────────────┘
                                    ▼
       ┌────────────────────────────────────────────────────────┐
       │  M1: Unified High-Level Typed Core (bean_abstract.py)  │
       │  Functions, Closures, ADTs, Traits, Monoids/Semirings, │
       │  Einsum/N-D Indexing (M1.1), Stateflow/Scans (M1.2),   │
       │  First-Class VJP/JVP & Provenance (M1.3)               │
       └────────────────────────────┬───────────────────────────┘
                                    │ Monomorphise, Specialise,
                                    │ Closure-Convert, Defunctionalise
                                    ▼
       ┌────────────────────────────────────────────────────────┐
       │  Canonical Monomorphic BeanProgram / KernelIR /        │
       │  MegaGraph / TileProgramIR (100% v0.6 compatible)      │
       └──────────────┬─────────────────────────┬───────────────┘
                      ▼                         ▼
       ┌──────────────────────────┐  ┌──────────────────────────┐
       │ M7/M7.1/M7.2 Execution   │  │ M6 Independent Lean 4    │
       │ bean_launch, bean_exec,  │  │ Verifier (Outside TCB of │
       │ bean_cpu_runner,         │  │ Bootstrap & Extensions!) │
       │ bean_nvrtc, CUDA Graphs, │  │ Zero sorry, 0 custom ax. │
       │ PersistentMachine, VM    │  │ Authoritative replay     │
       └──────────────────────────┘  └──────────────────────────┘
```

### Core Architectural Invariants
1. **Strict Backward Compatibility:** Existing `.bean`, `.gbean` (v1 & v2), `.cbean`, `MegaGraph`, `KernelIR`, `TileProgramIR`, `LaunchMeta`, and all v0.6 public Python APIs remain lossless and unchanged in semantics.
2. **Zero-Cost Lowering:** High-level abstractions (closures, generic monoids, traits, einsum, staged metaprograms) monomorphise and specialise statically into standard monomorphic `BeanProgram`/`KernelIR` or native execution plans.
3. **Independent Trust Boundary:** Neither user extensions (`bean_ext.py`), metaprograms (`bean_reflect.py`), nor self-hosted bootstrap stages (`bean_selfhost.py`/`bean_bootstrap.py`) can alter Lean verification rules, reference specifications, or authoritative cache validation.
4. **Stdlib-Only Core:** All new `src/bean_*.py` modules depend strictly on Python stdlib + existing Bean modules; NumPy/PyTorch/CUDA remain strictly optional runtime/validation backends.
5. **Total Bounded Decoding:** All v0.7 genomic extensions (`bean_genome_v3.py`) remain deterministic, total, bounded in depth/size, and round-trip lossless.

---

## 3. Planned v0.7 Module Map

| Module | Milestone | Role |
|---|---|---|
| `src/bean_meta.py` (hardened) | M0, M7.2 | Safe `vars(v)` module hashing (zero NumPy 2.x warnings); resumable `ComputationalMachine` |
| `src/bean_launch.py` + `src/bean_kir.py` | M7.1 | Typed symbolic `SymIntExpr`, structured `LaunchMeta` (`resolve_grid`, `resolve_block`, `resolve_shared_memory`, overflow & missing-dim checks) |
| `src/bean_cpu_runner.py` | M7.1 | Stdlib-only native C++/OpenMP compiler, content-addressed cache, concurrent locking, ABI checks, handle lifecycle |
| `src/bean_exec.py` | M7.1 | Unified backend-independent `compile -> load -> execute -> release` public API (CPU + CUDA/NVRTC) |
| `src/bean_abstract.py` | M1 | First-class functions/closures, ADTs, traits/generics, algebraic structures & law provenance, monomorphisation & closure conversion |
| `src/bean_tensor.py` | M1.1 | Generalised arbitrary-rank `einsum`, broadcasting/diagonal/repeated-index, N-D `gather`/`scatter_add`/`scatter_set`/`scatter_reduce`, CPU/CUDA lowering & AD |
| `src/bean_stateflow.py` | M1.2 | Multi-stage structured loops/while/stateful arenas, generic sequential recurrence & associative parallel scan (`LinearRec` + user combiners), CPU plans & CUDA Graph capture/replay |
| `src/bean_ad.py` + `src/bean_grad.py` | M1.3 | Closed composable `vjp`/`jvp`, `bean_grad(bean_grad(p))`, HVP, `stop_grad`/`straight_through`/custom VJP provenance, loop/scan/einsum/gather AD |
| `src/bean_reflect.py` | M2 | Typed quotation/unquotation/splicing, hygienic macros, alpha-equivalence, staging separation, bounded partial evaluation, first-class transforms |
| `src/bean_ext.py` | M3 | Versioned compiler extension registry (ops, types, AD rules, passes, lowerings), dependency ordering, Bean-written extensions, trust-boundary isolation |
| `src/bean_selfhost.py` | M4 | Genuine Bean-implemented compiler components (lexer, parser, typechecker, genome codec, cost analyzer, opt pass, AD pass, codegen, cert gen) |
| `src/bean_bootstrap.py` | M5 | Reproducible Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 bootstrap driver & byte-identical fixed-point verification |
| `src/bean_targets.py` | M7 | Target-neutral IR contracts, backend capability registry (CUDA/ROCm/CPU/Triton/CuTe/Pallas/Metal/Vulkan/WebGPU/LLVM), cross-backend conformance |
| `src/bean_cuda_vm.py` (extended) | M7.2 | Public `evaluate_candidate_batch(...)` single-launch GPU VM API + persistent buffers + deterministic CPU fallback |
| `src/bean_genome_v3.py` | M8 | Universal versioned genomic representation (v3) covering abstractions, tensors, scans, AD, metaprograms, and Bean-written passes |
| `lean/Bean/Verified/{AbstractCore,TensorND,StateScan,HigherOrderAD,ReflectHygiene}.lean` | M6 | Machine-checked Lean 4 theorems for v0.7 core semantics (0 `sorry`, 0 `native_decide`, standard axioms only) |

---

## 4. Verification & Release Discipline

- Every milestone adds dedicated unit, differential, and adversarial tests (`tests/test_v07_*.py`), wired identically into `Makefile`, `.github/workflows/ci.yml`, and `scripts/run_tests_parallel.py`.
- Every new Python module is registered in `pyproject.toml` (`py-modules`) and verified in clean wheel/sdist installations outside `/data/a/Bean`.
- Every new Lean module is imported in `lean/Bean/Verified.lean` and audited by `scripts/ci_lean_axiom_audit.py`.
- Physical RTX 3050 (`sm_86`) GPU execution is explicitly distinguished from CPU execution, cross-compilation, and structural validation.
- No release tag or PyPI publication occurs without explicit approval.
