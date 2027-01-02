# Bean v0.7 — Reflection and Self-Hosting: Completion Report

> **Target Architecture:** Bean v0.7 (built cleanly on Bean v0.6.0 `2c9b86154b0368f2eed5e41fe9f5b21d7e197b60`)  
> **Hardware Verified:** x86_64 Linux CPU (`g++` with OpenMP) + Physical NVIDIA GeForce RTX 3050 (`sm_86`, 8 GB, CUDA 12.4, NVRTC, CUDA Graphs, Single-Launch GPU VM) + Lean 4 (`v4.36.0`)

---

## 1. Executive Summary

Bean v0.7 establishes Reflection, Self-Hosting, Generalised Mathematical/Tensor/Stateful Abstraction, Composable Higher-Order AD, Extensible Compilation, Unified Native Execution, Persistent Resumable Machines, Batched GPU VM Evaluation, and Universal v3 Genomes while preserving 100% backward compatibility with the frozen v0.6 corpus and Lean 4 formal soundness guarantees.

### Defining Demonstration (Verified End-to-End)
Executed in `tests/test_v07_m9_acceptance_and_adversarial.py::test_defining_v07_demonstration`:
1. Generates a Bean program via typed quotation and splicing (`QuotedProgram` + `UnquoteHole` + `SpliceHole`).
2. Encodes a Bean-written compiler optimization pass inside a universal `GenomeV3` (`META_PASS`) and registers it via `ExtensionRegistry` **without modifying host compiler source**.
3. Runs the extension pass pipeline, executes both reference and transformed kernels natively via `bean_exec.compile(..., target="cpu")`, and verifies numerical agreement.
4. Independently certifies BOTH **semantic equivalence** (`bean_equiv.prove_equivalence(..., arithmetic_model="real_algebraic").verified == True`) AND **certified operation-count reduction** (`bean_cost.certify_cost_reduction_lean(...).ok == True`) in Lean 4.

---

## 2. Milestone Verification Summary

| Milestone | Key Modules Added / Extended | Test Suite | Verified Result |
|---|---|---|---|
| **M0** | `src/bean_meta.py` (safe `vars()` module lookup), `docs/V07_IMPLEMENTATION.md` | `tests/test_v07_m0_foundations.py` | **PASS** — 0 NumPy warnings, dynamic PEP 562 / subclass tamper detection, full v0.6 corpus |
| **M7.1** | `src/bean_launch.py`, `src/bean_kir.py`, `src/bean_cpu_runner.py`, `src/bean_exec.py` | `tests/test_v07_m71_exec_and_launch.py` | **PASS** — Zero-eval `LaunchMeta`, stdlib CPU runner, CPU + RTX 3050 CUDA (`diff=0.00e+00`) |
| **M1** | `src/bean_abstract.py` | `tests/test_v07_m1_abstraction.py` | **PASS** — Closures, ADTs, traits, Sum/Max/OnlineSoftmax/Welford monoids, tropical & standard semirings |
| **M1.1** | `src/bean_tensor.py` | `tests/test_v07_m11_tensor_nd.py` | **PASS** — 4D Attention `QK^T`/`PV` (CPU+CUDA), MoE `bd,bkde->bke`, multi-contraction, gather/scatter-add AD |
| **M1.2** | `src/bean_stateflow.py` | `tests/test_v07_m12_stateflow_scans.py` | **PASS** — 5-step Muon Newton-Schulz (1-call C++ & RTX 3050 CUDA Graph, `diff=5.96e-08`), PPO loop, `LinearRec` |
| **M1.3** | `src/bean_ad.py` | `tests/test_v07_m13_higher_order_ad.py` | **PASS** — JVP, VJP, HVP, `grad_of_grad`, rev-over-fwd, 3rd-order JVP, MAML vs PyTorch, provenance lattice |
| **M2 & M3** | `src/bean_reflect.py`, `src/bean_ext.py` | `tests/test_v07_m2_m3_reflect_ext.py` | **PASS** — Quotation/splicing, hygiene, partial eval, Bean passes, trust isolation, live Lean 4 proof |
| **M4 & M5** | `src/bean_selfhost.py`, `src/bean_bootstrap.py` | `tests/test_v07_m4_m5_selfhost_bootstrap.py` | **PASS** — 4 real `.bean` compiler kernels + 4-stage byte-identical bootstrap (`Stage2 == Stage3`) |
| **M6** | `lean/Bean/Verified/{AbstractCore,TensorND,StateScan,HigherOrderAD,ReflectHygiene}.lean` | `scripts/ci_lean_axiom_audit.py` | **PASS** — **42 Lean files, 231/231 theorems**, 0 `sorry`, 0 `native_decide`, standard axioms only |
| **M7, M7.2, M8** | `src/bean_targets.py`, `src/bean_machines.py`, `src/bean_cuda_vm.py`, `src/bean_genome_v3.py` | `tests/test_v07_m6_m7_m8.py` | **PASS** — Target contracts, WGSL/MSL emit, CPU+CUDA conformance, persistent machines, 1-launch GPU VM, GenomeV3 |
| **M9** | End-to-end acceptance (27 scenarios + 16 adversarial categories) | `tests/test_v07_m9_acceptance_and_adversarial.py` | **PASS** — Defining demo, evolutionary Bean pass discovery on held-out programs + Lean 4 proof, 16 adversarial gates |

---

## 3. Measured Live Benchmarks (CPU + RTX 3050 + Lean 4)

All measurements taken live on this host (`x86_64` CPU + NVIDIA GeForce RTX 3050 `sm_86`):

| Benchmark | Measured Result | Notes |
|---|---|---|
| `bean_cpu_runner` Cold vs Warm Cache Compile | `220.52 ms` cold → `0.668 ms` warm (**330x** faster) | Content-addressed disk+mem cache with `flock` |
| Native CPU Exec vs Python Interpreter (`N=1024`) | `9.132 ms` interp → `0.228 ms` native (**40.1x** faster) | Stdlib-only `ctypes` + C++17 OpenMP |
| Zero-Cost Monomorphisation Parity (`N=4096`) | Generic `0.494 ms` vs Handwritten `0.492 ms` (**1.00x**) | Closure conversion + static inlining |
| `GenomeV3` Mutate + Total Decode Throughput | **3,091.6** candidates/sec | Bounded, deterministic, lossless round-trip |
| Higher-Order AD Source-to-Source Latency | `jvp=0.41 ms`, `vjp=0.64 ms`, `hvp=1.03 ms`, `grad_of_grad=1.14 ms` | Produces full typechecked `BeanProgram`s |
| Persistent `ComputationalMachine` Throughput | **15,835.6** steps/sec (**126,685** evals/sec) | Exact equivalence across ask/tell/snapshot/restore |
| Batched GPU VM (`evaluate_candidate_batch`, RTX 3050) | `B=16`: **17,656** cands/s (`0.050 ms` GPU); `B=64`: **31,139** cands/s (`0.049 ms` GPU); `B=256`: **35,104** cands/s (`0.072 ms` GPU) | Single physical GPU launch; `B=1` includes `211.6 ms` cold CUDA init |
| Authoritative Incremental Lean 4 Verification | `264.9 ms` cold Lean → `1.28 ms` warm in-process (**207x** faster) | Disk-loaded entries always replay in Lean 4 |
| 4-Stage Reproducible Bootstrap (`Stage 0 → 3`) | `2,269 ms` (chained Stage 1→2→3 emitted-C++ `.so`) | `Stage2 == Stage3` byte-identical (`sha256=838be66013b7305f...`) |

---

## 4. Remaining Limitations (Honest Accounting)

1. **Self-Hosting Scope**: Four core compiler passes (`lexer`, `cost_analyzer`, `const_fold`, `ad_eval`) run natively as compiled `.bean` kernels; full standalone `.bean` parser/typechecker and native machine-code generation still rely on Stage-0 Python and `g++`/`nvcc`.
2. **ROCm / Metal / WebGPU Physical Hardware**: Only CPU (`x86_64`) and NVIDIA CUDA (`sm_86`) were physically executed on hardware; ROCm HIP, Metal MSL, and WebGPU WGSL are validated at the emission / legality-contract level only.
3. **General Decidability**: Formal equivalence and cost certification cover explicitly defined real-algebraic and bitwise-IEEE fragments; unsupported obligations fail closed cleanly (`UNKNOWN`/`UNSUPPORTED`).

---

## 5. Reproducible Verification Commands

```bash
# Lean 4 build + 231-theorem zero-sorry axiom audit
cd lean && lake build Bean Bean.Verified Bean.Verified.MegaSound Bean.Verified.NextGenHW Bean.Verified.MultiGPU && cd ..
python3 scripts/ci_lean_axiom_audit.py

# All v0.7 milestone & acceptance suites
python3 tests/test_v07_m0_foundations.py
python3 tests/test_v07_m71_exec_and_launch.py
python3 tests/test_v07_m1_abstraction.py
python3 tests/test_v07_m11_tensor_nd.py
python3 tests/test_v07_m12_stateflow_scans.py
python3 tests/test_v07_m13_higher_order_ad.py
python3 tests/test_v07_m2_m3_reflect_ext.py
python3 tests/test_v07_m4_m5_selfhost_bootstrap.py
python3 tests/test_v07_m6_m7_m8.py
python3 tests/test_v07_m9_acceptance_and_adversarial.py
```
