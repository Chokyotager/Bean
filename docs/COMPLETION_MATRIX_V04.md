# Bean v0.4 Completion Matrix — Formally Verified, Evolvable, Compositional Megakernels

> **Status**: Implementation and verification complete across Milestones 1–6 (P0, P1, and P2). **Not yet published or tagged as a release** pending independent audit.
> **Baseline**: Branched from `v0.3-rc1` (`27c1d82`), preserving 100% backward compatibility with v0.1–v0.3 `.bean`/`.gbean` formats, genome encodings, schedule vectors (`legacy_v02_dim`), standalone compilation, and public APIs.

---

## 1. Milestone Completion Matrix

| # | Requirement | Priority | Implemented | Formally Verified (Lean 4) | Differentially Tested | Physically Validated | Primary Modules & Tests |
|---|---|:---:|:---:|:---:|:---:|:---:|---|
| 1 | Compositional execution-domain analysis, transitive warp/CTA divergence analysis & schedule-pruning `KeyError` fix | P0 | ✅ | ✅ (`KernelIR.lean`, `KernelValidator.lean`, `TargetValidator.lean`) | ✅ | ✅ (RTX 3090 + CPU `g++`) | [test_v04_m1_foundations.py](../tests/test_v04_m1_foundations.py) (68 checks: 20 pos / 48 neg) |
| 2 | Composable CUDA `__device__` tiles (`emit_cuda_device_tile`) & machine-readable `TileContract` | P0 | ✅ | ✅ (per-tile `strict_v1` + `MegaSound` contract audit) | ✅ | ✅ (RTX 3090 + Sanitizer) | [bean_emit.py](../src/bean_emit.py), [test_v04_m2_device_tiles_and_envelope.py](../tests/test_v04_m2_device_tiles_and_envelope.py) (5/5) |
| 3 | Resource-constrained lowering (`MegaEnvelope`), pre-compile predictions & post-compile `nvcc --ptxas-options=-v` validation | P0 | ✅ | ✅ (`CertifiedOpt` envelope hooks + `MegaSound.checkEnvelope`) | ✅ | ✅ (RTX 3090 + GTX 1070 Ti) | [bean_sched.py](../src/bean_sched.py), [bean_lower.py](../src/bean_lower.py), [bean_cert_opt.py](../src/bean_cert_opt.py) |
| 4 | Megakernel DAG IR (`MegaGraph`, `MegaBuffer`, `MegaNode`, `MegaEdge`, `MegaLayerLoop`) | P0 | ✅ | ✅ (graph/version/lifetime checks + `MegaSound`) | ✅ | ✅ | [bean_mega_ir.py](../src/bean_mega_ir.py), [test_v04_m3_mega_ir_emit_verify.py](../tests/test_v04_m3_mega_ir_emit_verify.py) |
| 5 | Persistent CUDA megakernel emitter (`static`, `dynamic_ready`, `work_steal`, safe multi-kernel fallback, bounded native layer loops) | P0/P2 | ✅ | ✅ (`MegaSound` + source release/acquire audit) | ✅ | ✅ (RTX 3090 + Sanitizer) | [bean_mega_emit.py](../src/bean_mega_emit.py), [test_v04_m3_mega_ir_emit_verify.py](../tests/test_v04_m3_mega_ir_emit_verify.py) |
| 6 | Hierarchical evolvable megakernel genomes (`MegaGenome`, `MegaGenomeSchema`, canonicalisation, coordinate-mapped legality) | P1 | ✅ | — (pre-compile legality + canonical bijection) | ✅ | — | [bean_mega_genome.py](../src/bean_mega_genome.py), [test_v04_m4_genome_and_cache.py](../tests/test_v04_m4_genome_and_cache.py) (4/4) |
| 7 | Compositional Lean 4 megakernel verification (`Bean.Verified.MegaSound`) | P0 | ✅ | ✅ (0 `sorry`, 0 `native_decide`, standard axioms only) | ✅ | ✅ | [MegaSound.lean](../lean/Bean/Verified/MegaSound.lean), [bean_mega_verify.py](../src/bean_mega_verify.py) |
| 8 | Content-addressed incremental compilation & compositional proof cache (`MegaArtifactCache`) | P1 | ✅ | ✅ (tamper/compiler-hash invalidation + mandatory linked check) | ✅ | — | [bean_mega_cache.py](../src/bean_mega_cache.py), [test_v04_m4_genome_and_cache.py](../tests/test_v04_m4_genome_and_cache.py) |
| 9 | Lifetime-aware DAG-race-free scratch memory planner, megakernel cost model & GPU `clock64()` telemetry | P2 | ✅ | ✅ (exhaustive disjointness + DAG happens-before order + `MegaSound`) | ✅ | ✅ (RTX 3090 telemetry) | [bean_mega_plan.py](../src/bean_mega_plan.py), [bean_perf_model.py](../src/bean_perf_model.py) |
| 10 | Companion performance lowerings: Split-K decode GEMV (`FP32`/`BF16`/`FP16`/`FP8`/`NVFP4`/`MXFP4`), fused SwiGLU/QKV+RoPE/quant, Pattern-4 bwd `dQ` (`D=64, 128`), strided views | P1 | ✅ | ✅ (`skinny_gemv` & Pattern-4 `strict_v1` verified) | ✅ | ✅ (RTX 3090 + GTX 1070 Ti + Sanitizer) | [bean_lower.py](../src/bean_lower.py), [bean_fp4.py](../src/bean_fp4.py), [test_v04_m5_companion_lowerings.py](../tests/test_v04_m5_companion_lowerings.py) (6/6) |
| 11 | End-to-end pure-Bean Llama-style Transformer decode block & 32-layer native loop demo + RTX 3090 benchmark | P1 | ✅ | ✅ (per-tile + compositional IR/memory plan) | ✅ (vs PyTorch ref) | ✅ (RTX 3090, `B∈{1,3,4,16}`, 32 layers) | [mega_llama_decode.py](../examples/mega_llama_decode.py), [test_v04_m6_llama_e2e_bench.py](../tests/test_v04_m6_llama_e2e_bench.py) (3/3) |
| 12 | Adversarial megakernel fuzzing (`MegaFuzz`, 12 mutation families, delta-minimization, watchdogs) & full regression gate | P2 | ✅ | ✅ (12/12 families killed in Lean 4 `MegaSound`, 0 false acceptances) | ✅ | ✅ | [bean_fuzz.py](../src/bean_fuzz.py), [test_v04_m7_adversarial_fuzz_and_gates.py](../tests/test_v04_m7_adversarial_fuzz_and_gates.py) (8/8) |

---

## 2. Measured Hardware Results (Physical Validation)

### Hardware & Toolchain Used
- **Primary GPU**: NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 24 GiB)
- **Legacy Fallback GPU**: NVIDIA GeForce GTX 1070 Ti (`sm_61`, 19 SMs, 8 GiB)
- **CUDA Toolkit**: `nvcc` 12.5.82, `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`)
- **Lean 4**: Lean 4.36.0 (`lake build Bean.Verified Bean.Verified.MegaSound`)
- **Note**: AMD ROCm hardware was **not physically present** on this host; ROCm `.hip` wave32/wave64 emission and Lean target validation were statically verified (0 PTX instructions emitted). Hopper `sm_90a` and Blackwell `sm_100a`/`sm_120a` native paths were statically checked / profile-validated where toolchain permits.

### End-to-End 32-Layer Llama Decode Benchmark (RTX 3090, `physical_measurement`)
Workload: `B=1, D=256, NKV=64, HQ=4, HKV=1, HD=64, I=512, MAX_S=64, POS=15, SEQ_LEN=16, NUM_LAYERS=32` (14 graph nodes/layer = 448 tile stages across 32 native layers; compiled from **7 unique device tiles**, **76 registers/thread**, **0 B spills**, **1,536 B SMEM**, **45.1% peak scratch arena reduction** via DAG-ordered lifetime reuse):

| Execution Strategy | Measured Latency (ms) | Speedup vs PyTorch Eager | Notes |
|---|---:|---:|---|
| Bean Standalone + CUDA Graph (`skinny_gemv=1`) | **1.2574 ms** | **12.43x** | 448 kernels captured in CUDA Graph |
| Bean Standalone Multi-Kernel (`fallback_multikernel`, `skinny_gemv=1`) | **1.6204 ms** | **9.65x** | Sequential stage launches, same `<op>_tile`s |
| Bean Persistent Megakernel (`static`, `skinny_gemv=1`) | **1.7459 ms** | **8.95x** | Single kernel launch for all 32 layers |
| Bean Persistent Megakernel (`dynamic_ready`, `skinny_gemv=1`) | **1.8356 ms** | **8.52x** | Nonblocking work-cursor dispatch |
| Bean Persistent Megakernel (`dynamic_ready`, baseline FMA) | 5.6808 ms | 2.88x | Before `skinny_gemv=1` schedule flip |
| PyTorch `torch.compile` (`1L × 32` Inductor estimate) | 12.6419 ms | 1.24x | Single-layer Inductor compiled × 32 |
| PyTorch Eager Reference (`32` layers) | 15.6322 ms | 1.00x | Independent FP32 PyTorch eager |

*(Honest observation: at this small `D=256, I=512` size with `skinny_gemv=1`, cross-CTA `__threadfence` + `atomicAdd` barrier latency across 14 fine-grained stages per layer makes the persistent megakernel ~7.7% slower than standalone `fallback_multikernel` and ~1.39x slower than CUDA Graph capture, while beating PyTorch eager by 8.95x and `torch.compile` by 7.24x. Fusing adjacent stages via `tile_local` and larger hidden dims/multi-token batches further amortize per-stage sync.)*

### Real Bugs Caught & Fixed During Physical Hardware Validation
1. **NVCC 12.5 `__noinline__` + `__restrict__ smem_base` barrier misoptimization**: Under `-O3`, `cicc` hoisted `ld.shared.f32 %f172, [%r1]` across `if (tid == 0) { st.shared.f32 [%r1], ...; } bar.sync 0;` when a `__noinline__` device tile took `unsigned char* __restrict__ smem_base` and was called from multiple entry kernels. Fixed universally in [bean_emit.py](../src/bean_emit.py) by guarding CTA barriers inside device tiles with zero-cost `asm volatile("" ::: "memory");` (verified directly in PTX and on RTX 3090).
2. **Runtime-dynamic producer counts**: Replaced baked-in integer producer counts with symbolic runtime C++ expressions in [bean_mega_emit.py](../src/bean_mega_emit.py), enabling a single compiled megakernel binary to execute arbitrary runtime `(B, D, NKV, HQ, HKV, HD, I, MAX_S, POS, SEQ_LEN, NUM_LAYERS)` without hanging.
3. **Concurrent WAR safety in scratch-arena aliasing**: Upgraded [bean_mega_plan.py](../src/bean_mega_plan.py) from linear topological-step interval overlap to full transitive DAG reachability (`_buffers_ordered_in_dag`), preventing cross-branch write-after-read races under concurrent persistent multi-CTA execution.
4. **Canonicalization bijection for `skinny_gemv`**: Fixed `ScheduleSchema.canonicalize` in [bean_sched.py](../src/bean_sched.py) so inactive tile/TC knobs and symmetric `(warps_m, warps_n)` pairs canonicalize uniquely under `skinny_gemv=1`.

---

## 3. Formal Verification Scope, Proof Boundaries & Trusted Computing Base

### Machine-Checked Guarantees (Lean 4 — 25 `.lean` files, 0 `sorry`, 0 `native_decide`, 0 custom axioms)
All verified theorems (`Bean.Verified.end_to_end_ml_sound`, `Bean.Verified.validateMLKIR_sound`, `Bean.Verified.validateTargetModule_sound`, `Bean.Verified.MegaSound.validateMegaEndToEnd_sound`, `Bean.Verified.MegaSound.deadlock_free_of_strict_rank`, `Bean.Verified.ScanSort.*`, `Bean.Verified.VJP.*`, `Bean.Verified.CertifiedOpt.*`) depend **strictly** on Lean's standard kernel axioms `[propext, Classical.choice, Quot.sound]`.

- **Per-tile `strict_v1` (strengthened in M1)**:
  - Rejects nonzero batch/row/reduction loop starts (preserving only Pattern-4's guarded cold tail loop `if (D > bk)` with zero GMEM output stores).
  - Rejects doubled/quadrupled grid-stride loops lacking `k`-way body coverage.
  - Rejects enclosing non-standard guards around contractions, reductions, MMA tiles, and SMEM/async compute.
  - Performs 3-level transitive divergence dataflow analysis (`unif < cta < warp`) across aliases, arithmetic chains, memory loads, control-flow joins, and loop back-edges in BOTH `KernelIR.lean` and `TargetValidator.lean`.
- **Compositional Megakernel Verification (`Bean.Verified.MegaSound`)**:
  - Proves `validateMegaEndToEnd_sound`:
    1. Every unique tile passed `strict_v1`, matches uniform `blockThreads`, fits `maxSmemBytes` with `>= 16B` alignment, eliminates unsafe early returns, has uniform collectives, and drains `cp.async` before exit.
    2. Exact task & bounded layer-loop coverage (`0..expectedTaskCount-1`, unique `(layer, node, tx, ty, tz)` coordinates).
    3. Deadlock-free forward progress (`deadlock_free_of_strict_rank`: acyclic combined `(deps ∪ static_worker_order)` via strict topological rank witness, plus `numCtas <= maxResidentCtas` for static cross-CTA schedules).
    4. Release/acquire counter correspondence (exact producer count, `hasReleaseFence`, `hasAcquireWait`, monotonic non-stale epochs).
    5. Data-race freedom & scratch-arena lifetime separation over physical byte intervals `[byteStart, byteEnd)`.
    6. Post-compile `MegaEnvelope` compliance (`actualRegs <= maxRegs`, `actualSmemBytes <= maxSmemBytes`, `zeroSpill => actualSpillBytes == 0`) bound to exact graph & emitted CUDA SHA-256 hashes.

### Explicit Proof Boundaries & Remaining Trusted Computing Base (TCB)
1. **Lean 4 kernel & standard axioms** (`propext`, `Classical.choice`, `Quot.sound`).
2. **Python-to-Lean serializer & source auditor** (`bean_verify_strict.py`, `bean_mega_verify.py`): translates executable KernelIR, emitted C++/CUDA source, and `nvcc --ptxas-options=-v` output into Lean terms. Mitigated by independent source auditing (`audit_emitted_mega_cuda`), SHA-256 artefact binding, and adversarial `BeanFuzz`/`MegaFuzz` campaigns (0 false acceptances).
3. **Downstream native compilers & GPU hardware/drivers** (`nvcc`/`ptxas`, `g++`, CUDA driver/runtime): Bean certifies source-to-target C++/CUDA/PTX semantics, not `ptxas` SASS codegen (which is empirically validated via physical GPU differential testing and Compute Sanitizer).
4. **Operational GPU memory model**: `MegaSound.lean` verifies happens-before ordering, release/acquire counter presence, monotonic epochs, and deadlock freedom at the task/buffer-interval level; it does not formalize PTX weak-memory hardware microarchitecture beyond CUDA `__threadfence()` + `atomicAdd` release/acquire semantics.
5. **Untested hardware targets**: AMD ROCm GPUs, Hopper (`sm_90a`), and Blackwell (`sm_100a`/`sm_120a`) native instructions were not executed on physical hardware on this host.
6. **Multi-device communication**: `MegaBuffer.device_id`, `MegaBuffer.comm_hint`, and `MegaEdge.comm_op` are reserved extensible metadata fields; multi-GPU NVLink/NCCL execution is intentionally out of scope for v0.4.

---

## 4. Full Verification Suite Summary & Reproducible Commands

```bash
export PATH="/home/hilbert/miniconda3/envs/bioemu/bin:/home/hilbert/.elan/bin:/usr/local/cuda/bin:$PATH"
cd /data/b/Bean

# 1. Build all Lean 4 verified modules (including MegaSound)
(cd lean && lake build Bean.Verified Bean.Verified.MegaSound)

# 2. Run all 24 parallel Lean/CPU/GPU suites (including all 7 v0.4 suites)
python3 scripts/run_tests_parallel.py --build-lean --cpu-jobs 4 --inner-workers 4

# 3. Run the 600-program .gbean v2 differential suite + remaining 8 v0.1-v0.3 suites
python3 tests/test_gbean_v2_differential.py
python3 tests/test_bean_suite.py
python3 tests/test_bean_opt.py
python3 tests/test_bean_extensions.py
python3 tests/test_gbean_v2.py
python3 tests/test_audit_v03.py
python3 tests/test_numerical_unification.py
python3 tests/test_bean_scans.py
python3 tests/test_triton_emitter.py
```

- **Total test suites verified**: **33 / 33 PASS (0 failures, 0 skipped regressions)**
- **Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`)**: **0 errors** across device tiles, persistent megakernels, Split-K decode GEMV, FP4 GEMV, Pattern-4 backward `dQ` (`D=128`), and parallel scans.
- **Release blockers**: None identified in internal verification; **v0.4 remains unpublished/untagged pending independent external audit**.
