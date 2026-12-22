# Bean v0.4 Completion Matrix — Formally Verified, Evolvable, Compositional Megakernels

> **Status**: Released as **`v0.4-alpha.1`** (pre-release following full remediation of the `fc7f59c` independent audit — P0-1..4 and P1-5..7 — and 34/34 passing suites). Final `v0.4` GA awaits subsequent external audit.
> **Baseline**: Branched from `v0.3-rc1` (`27c1d82`), preserving 100% backward compatibility with v0.1–v0.3 `.bean`/`.gbean` formats, genome encodings, schedule vectors (`legacy_v02_dim`), standalone compilation, and public APIs.

---

## 1. Milestone Completion Matrix

| # | Requirement | Priority | Implemented | Formally Verified (Lean 4) | Differentially Tested | Physically Validated | Primary Modules & Tests |
|---|---|:---:|:---:|:---:|:---:|:---:|---|
| 1 | Compositional execution-domain analysis, transitive warp/CTA divergence analysis & schedule-pruning `KeyError` fix | P0 | ✅ | ✅ (`KernelIR.lean`, `KernelValidator.lean`, `TargetValidator.lean`) | ✅ | ✅ (RTX 3090 + CPU `g++`) | [test_v04_m1_foundations.py](../tests/test_v04_m1_foundations.py) (68 checks: 20 pos / 48 neg) |
| 2 | Composable CUDA `__device__` tiles (`emit_cuda_device_tile`) & machine-readable `TileContract` | P0 | ✅ | ✅ (extracted-body `strict_v1` + `MegaSound` contract audit) | ✅ | ✅ (RTX 3090 + Sanitizer) | [bean_emit.py](../src/bean_emit.py), [test_v04_m2_device_tiles_and_envelope.py](../tests/test_v04_m2_device_tiles_and_envelope.py) (5/5) |
| 3 | Resource-constrained lowering (`MegaEnvelope`), pre-compile predictions & post-compile `nvcc --ptxas-options=-v` validation | P0 | ✅ | ✅ (`CertifiedOpt` envelope hooks + `MegaSound.checkEnvelope`) | ✅ | ✅ (RTX 3090 + GTX 1070 Ti) | [bean_sched.py](../src/bean_sched.py), [bean_lower.py](../src/bean_lower.py), [bean_cert_opt.py](../src/bean_cert_opt.py) |
| 4 | Megakernel DAG IR (`MegaGraph`, `MegaBuffer`, `MegaNode`, `MegaEdge`, `MegaLayerLoop`) | P0 | ✅ | ✅ (graph/version/lifetime checks + `MegaSound`) | ✅ | ✅ | [bean_mega_ir.py](../src/bean_mega_ir.py), [test_v04_m3_mega_ir_emit_verify.py](../tests/test_v04_m3_mega_ir_emit_verify.py) |
| 5 | Persistent CUDA megakernel emitter (`static`, `dynamic_ready`, `work_steal`, safe multi-kernel fallback, bounded native layer loops, `sm_70+` `ld.acquire.gpu`/`red.release.gpu` + `sm_61` fallback, runtime dimension/alias/capacity bounds checks) | P0/P2 | ✅ | ✅ (`SymbolicMegaCert` + `MegaSound` executable CUDA parser/verifier) | ✅ | ✅ (RTX 3090 + GTX 1070 Ti + Sanitizer) | [bean_mega_emit.py](../src/bean_mega_emit.py), [bean_mega_footprint.py](../src/bean_mega_footprint.py), [test_v04_m3_mega_ir_emit_verify.py](../tests/test_v04_m3_mega_ir_emit_verify.py) |
| 6 | Hierarchical evolvable megakernel genomes (`MegaGenome`, `MegaGenomeSchema`, canonicalisation, coordinate-mapped legality) | P1 | ✅ | — (pre-compile legality + canonical bijection) | ✅ | — | [bean_mega_genome.py](../src/bean_mega_genome.py), [test_v04_m4_genome_and_cache.py](../tests/test_v04_m4_genome_and_cache.py) (4/4) |
| 7 | Compositional Lean 4 megakernel verification (`Bean.Verified.MegaSound`: both concrete `MegaCert` and O(\|V\|+\|E\|) `SymbolicMegaCert` bound directly to parsed executable CUDA & extracted-body `strict_v1`) | P0 | ✅ | ✅ (0 `sorry`, 0 `native_decide`, standard axioms only; scales to Llama-3 8B 32L) | ✅ | ✅ | [MegaSound.lean](../lean/Bean/Verified/MegaSound.lean), [bean_mega_verify.py](../src/bean_mega_verify.py), [test_v04_audit_remediation.py](../tests/test_v04_audit_remediation.py) |
| 8 | Content-addressed incremental compilation & compositional proof cache (`MegaArtifactCache`) | P1 | ✅ | ✅ (tamper/compiler-hash invalidation + mandatory linked check) | ✅ | — | [bean_mega_cache.py](../src/bean_mega_cache.py), [test_v04_m4_genome_and_cache.py](../tests/test_v04_m4_genome_and_cache.py) |
| 9 | Lifetime-aware DAG-race-free scratch memory planner, KIR-derived exact/strided/overapprox memory footprints, megakernel cost model & GPU `clock64()` telemetry | P0/P2 | ✅ | ✅ (KIR abstract-interpreted footprints + DAG happens-before + `MegaSound`) | ✅ | ✅ (RTX 3090 telemetry + Sanitizer) | [bean_mega_plan.py](../src/bean_mega_plan.py), [bean_mega_footprint.py](../src/bean_mega_footprint.py), [bean_perf_model.py](../src/bean_perf_model.py) |
| 10 | Companion performance lowerings: Split-K decode GEMV (`FP32`/`BF16`/`FP16`/`FP8`/`NVFP4`/`MXFP4`), fused SwiGLU/QKV+RoPE/quant, Pattern-4 bwd `dQ` (`D=64, 128`), strided views | P1 | ✅ | ✅ (`skinny_gemv` & Pattern-4 `strict_v1` verified) | ✅ | ✅ (RTX 3090 + GTX 1070 Ti + Sanitizer) | [bean_lower.py](../src/bean_lower.py), [bean_fp4.py](../src/bean_fp4.py), [test_v04_m5_companion_lowerings.py](../tests/test_v04_m5_companion_lowerings.py) (6/6) |
| 11 | End-to-end pure-Bean Llama-style Transformer decode block (standard per-head position-dependent RoPE using `HD`, FP32/BF16/FP16 across all 4 scheduling modes, 32-layer native loop, 7/7 `strict_v1` tiles + linked `verify_mega_end_to_end_strict`) | P0/P1 | ✅ | ✅ (7/7 extracted tiles `strict_v1` + linked 32L `validateSymbolicMegaEndToEnd`) | ✅ (vs independent standard Llama PyTorch ref) | ✅ (RTX 3090 FP32/BF16/FP16 + GTX 1070 Ti FP32) | [mega_llama_decode.py](../examples/mega_llama_decode.py), [test_v04_m6_llama_e2e_bench.py](../tests/test_v04_m6_llama_e2e_bench.py) (3/3) |
| 12 | Adversarial megakernel fuzzing (`MegaFuzz`: 12 mutation families + real-CUDA & joint cert adversarial suite, strict separation of semantic rejections vs timeouts vs infrastructure errors, delta-minimization) | P1/P2 | ✅ | ✅ (12/12 families + 8/8 real-CUDA/joint attacks killed in Lean 4, 0 false acceptances) | ✅ | ✅ | [bean_fuzz.py](../src/bean_fuzz.py), [test_v04_m7_adversarial_fuzz_and_gates.py](../tests/test_v04_m7_adversarial_fuzz_and_gates.py) (8/8) |

---

## 2. Independent Audit Remediation Summary (`fc7f59c`)

| Blocker | Severity | Original Defect | Root Cause | Fix & Permanent Regression |
|---|:---:|---|---|---|
| **1. Executable CUDA ↔ `MegaSound.lean` gap** | P0 | Accepted removal of all 17 waits, removal of 1 consumer wait + recomputed hash, zeroed tile arithmetic, tile coord `999999`, deleted memory accesses, and zeroed tile target hashes | `MegaSound.lean` validated caller-supplied booleans/tables/hashes without parsing the persistent kernel or verifying extracted `<op>_tile` bodies; empty `accesses` and `"0000..."` hashes were accepted | Added `SymbolicMegaCert` + `validateSymbolicMegaEndToEnd` + `isNonTrivialHash` + per-stage/per-task access coverage in [MegaSound.lean](../lean/Bean/Verified/MegaSound.lean); added independent executable CUDA parser (`parse_emitted_mega_cuda`), extracted-body `verify_ml_strict` (`reconstruct_standalone_from_extracted_tile`), and fail-closed `verify_mega_end_to_end_strict` in [bean_mega_verify.py](../src/bean_mega_verify.py). All 6 attacks rejected in [test_v04_audit_remediation.py](../tests/test_v04_audit_remediation.py) (`test_p0_1_and_p1_7_llama3_8b_strict_and_all_6_attacks`). |
| **2. `strict_v1` for all 7 Llama tiles** | P0 | Only 5/7 passed; `llama_kv_write` and `llama_rope` failed `checkMLOutputsMatch` | `classifyInjectiveAxis` rejected `par`-invariant bounded scalar input `clamp_idx(pos, MAX_S)` even when all enclosing `par` vars were covered; `AddrExpr` lacked `selectCmp` for conditional index `mask(d < half, d + half, d - half)` | Added `AddrExpr.selectCmp` (with `evalAddr`, `addrExprEq_sound`, `normOptAddr_sound`, `addrExprOptEqCore_sound`) and sound `par`-invariant bounded `i32` scalar-input slice classification (preserving `allParsCovered` and conservative overlap rejection) in [KernelValidator.lean](../lean/Bean/Verified/KernelValidator.lean). All 7/7 tiles pass across FP32/BF16/FP16; negative injectivity cases (`Y[clamp_idx(0,N)] := X[i]`, `Y[clamp_idx(pos,N)] := X[i]`, dual runtime slices) remain rejected. |
| **3. Fabricated tile memory intervals & runtime bounds** | P0 | KV writer tile 1 (`B=1, NKV=32, MAX_S=32, POS=0`) certified `[1024, 2048)` instead of `[32, 64)` | `bean_mega_emit.py` fabricated `tile_lin * slice_sz` slices instead of analyzing KIR addresses; host launcher lacked runtime dim/alias-slot/capacity bounds checks | Implemented KIR abstract interpreter [bean_mega_footprint.py](../src/bean_mega_footprint.py) with exact per-lane strided intervals, small-loop unrolling, sound `Top`/indirect conservative overapproximation, and unsafe aliasing rejection; added runtime dim, GQA geometry, null pointer, alias-slot overflow (`-5`), and `_checked` counter/cursor capacity checks (`-8`, `-9`) in [bean_mega_emit.py](../src/bean_mega_emit.py). |
| **4. Flattened-head RoPE** | P0 | Both `ROPE_APPLY_BEAN` and PyTorch ref rotated across flattened `[B, D]` with 1D `[D]` tables instead of per-head `[B, H, HD]` with position-dependent `[MAX_S, HD]` tables | Simplified 2D spec split at `D // 2` instead of `HD // 2` and lacked `pos` indexing | Replaced `ROPE_APPLY_BEAN` with `[B, H, HD]` per-head RoPE using `Cos/Sin: f32[MAX_S, HD]` and `pos: i32` in [mega_llama_decode.py](../examples/mega_llama_decode.py); validated against independent standard Llama `rotate_half` PyTorch reference across multi-head GQA (`4/1`, `8/2`), multiple positions, all layers, and both K/V caches. |
| **5. BF16/FP16 decoder compilation** | P1 | `nvcc` failed with `unsigned short*` vs `float*` mismatches | `dtype_map` was only propagated to RMSNorm/Linear, leaving RoPE/KV-write/GQA/SwiGLU as `f32`; `bean_mega_emit.py` did not check param-vs-buffer dtypes | Propagated consistent `dtype_map` across all 7 Llama ops in [mega_llama_decode.py](../examples/mega_llama_decode.py), added fail-fast compile-time dtype validation in [bean_mega_emit.py](../src/bean_mega_emit.py), and verified FP32, BF16, and FP16 physically on RTX 3090 across all 4 scheduling modes (0 B spill). |
| **6. `MegaFuzz` classification** | P1 | Lean subprocess timeouts and validator exceptions counted as `verified_rejected` | `_run_validator_with_watchdog` returned `(False, ..., False)` on exceptions and missed `"timed out"` substrings from `verify_mega_lean_cert` | Added explicit `timed_out`/`infra_error` flags to `MegaVerifyResult`, added `"infra_error"` outcome + `infra_errors` counter to `MegaFuzzEngine`/`MegaFuzzReport` (never inflating `kill_rate`), and added `run_real_cuda_mega_adversarial_suite` in [bean_fuzz.py](../src/bean_fuzz.py). |
| **7. Cartesian dependency blowup (Llama-3 8B)** | P1 | Llama-3 8B (`D=4096, I=14336, MAX_S=2048, 32L`) expanded 491,338,752 dependency dicts (~124 GiB) | `_build_concrete_task_schedule` unconditionally materialized Cartesian `prod_tiles × cons_tiles × layers` | Replaced with compact O(\|V\|+\|E\|) symbolic stage/edge/counter/footprint tables and parametric layer-loop theorem `sym_epoch_strict_mono` + `validateSymbolicMegaEndToEnd_sound` in [MegaSound.lean](../lean/Bean/Verified/MegaSound.lean). Llama-3 8B 32L BF16 emits in ~0.25 s, compiles with `nvcc sm_86` (90 regs, 0 B spill), and passes full 7-tile + Lean `MegaSound` verification in ~17 s. |

---

## 3. Measured Hardware Results (Physical Validation — Strictly Separated From Estimates)

### Hardware & Toolchain Used
- **Primary GPU**: NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 24 GiB)
- **Legacy Fallback GPU**: NVIDIA GeForce GTX 1070 Ti (`sm_61`, 19 SMs, 8 GiB; tested via standalone CUDA C++ driver on device 1 using the `sm_61` `atomicAdd` + `__threadfence()` fallback path)
- **CUDA Toolkit**: `nvcc` 12.5.82, `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`)
- **Lean 4**: Lean 4.36.0 (`lake build Bean.Verified Bean.Verified.MegaSound`, 47/47 jobs, 0 `sorry`, 0 `native_decide`, standard axioms only)
- **Untested Physical Targets**: AMD ROCm hardware, NVIDIA Hopper (`sm_90a`), and NVIDIA Blackwell (`sm_100a`/`sm_120a`) were **not physically present** on this host (statically verified / profile-checked only).

### End-to-End 32-Layer Corrected Llama Decode Benchmark (RTX 3090, `physical_measurement` — ZERO Estimates)
Workload: `B=1, D=256, NKV=64, HQ=4, HKV=1, HD=64, I=512, MAX_S=64, POS=15, SEQ_LEN=16, NUM_LAYERS=32` (corrected per-head position-dependent RoPE; 14 nodes/layer = 448 stages across 32 native layers; compiled from **7 unique device tiles**, **82 regs FP32 / 90 regs BF16**, **0 B spills**).

**Investigation of the previous 39% persistent megakernel gap vs CUDA Graphs:**
Profiling identified two root causes in `fc7f59c`: (1) `bean_mega_wait_counter` polled via `atomicAdd(&counters[cid], 0u)` (causing heavy L2 write-lock RMW contention across all spinning CTAs) plus unconditional `__nanosleep(32)` and `clock64()` reads even with telemetry off; (2) launching only `32` CTAs left 50 of the RTX 3090's 82 SMs idle on wide GEMV stages (`I=512` → 128 tiles). Upgrading `sm_70+` sync helpers to `ld.acquire.gpu.global.u32` + `red.release.gpu.global.add.u32` (retaining `atomicAdd` + `__threadfence()` fallback on `sm_61`), gating `clock64()` on `enable_telemetry`, and launching full SM residency (`82` CTAs) flipped the result so the **persistent megakernel now beats CUDA Graphs on BOTH FP32 and BF16**:

| Execution Strategy (All Measured Whole-Model 32-Layer Execution) | FP32 Latency (ms) | BF16 Latency (ms) | BF16 Speedup vs PyTorch Eager |
|---|---:|---:|---:|
| **Bean Persistent Megakernel (`static`, 82 CTAs, `ld.acquire.gpu`/`red.release.gpu`)** | **1.1745 ms** *(winner)* | **1.0743 ms** *(winner)* | **23.11×** |
| Bean Standalone Multi-Kernel + CUDA Graph (`skinny_gemv=1`) | 1.2445 ms | 1.1608 ms | 21.39× |
| Bean Persistent Megakernel (`static`, 32 CTAs) | 1.5324 ms | 1.3729 ms | 18.08× |
| Bean Persistent Megakernel (`dynamic_ready`, 32 CTAs) | 1.5778 ms | 1.4416 ms | 17.22× |
| Bean Standalone Multi-Kernel (`fallback_multikernel`) | 1.6044 ms | 1.5358 ms | 16.17× |
| Genuine Whole-Model `torch.compile` (full 32L compiled end-to-end) | 6.8588 ms | 7.5165 ms | 3.30× |
| PyTorch Eager Reference (32 layers) | 14.9313 ms | 24.8287 ms | 1.00× |

*Estimates section: **None** (all entries above are directly measured whole-model 32-layer GPU runs via `torch.cuda.Event` on RTX 3090).*

---

## 4. Formal Verification Scope, Trusted Assumptions & Remaining Limitations

### Formally Proved Properties (Lean 4 — 0 `sorry`, 0 `native_decide`, `[propext, Classical.choice, Quot.sound]` only)
- **Per-tile `strict_v1`**: Full source-to-KIR-to-target verification of all 7 unique Llama tiles (extracted directly from emitted megakernel `.cu`!) across FP32, BF16, and FP16, including `AddrExpr.selectCmp` and bounded `par`-invariant scalar-input slice injectivity while preserving fail-closed rejection of non-injective stores.
- **Compositional Symbolic Megakernel Soundness (`Bean.Verified.MegaSound.validateSymbolicMegaEndToEnd_sound`)**:
  1. Non-trivial (non-empty, non-all-zero) graph, emitted CUDA, and per-tile artefact hashes.
  2. Every tile passed `strict_v1` on its extracted executable body with uniform `blockThreads`, bounded aligned SMEM, eliminated early returns, uniform collectives, and drained async copies.
  3. Exact stage correspondence between graph nodes and parsed persistent kernel stages (grid coverage, exact `(__tx, __ty, __tz, __bean_mega_smem)` coordinates, graph-matching pointer/scalar/dim call arguments).
  4. Exact cross-CTA wait/signal placement in the parsed CUDA source for every `tile_dep` edge and layer-loop barrier, with parametric epoch monotonicity (`sym_epoch_strict_mono`: `∀ l1 l2 c, c > 0 → l1 < l2 → (l1 + 1) * c < (l2 + 1) * c`).
  5. Deadlock freedom (`sym_deadlock_free`) via strict topological rank over `(deps ∪ parsed_exec_order)` plus cooperative residency check (`numCtas <= maxResidentCtas`) for static cross-CTA schedules.
  6. Complete per-stage memory footprint coverage (rejecting deleted accesses) and cross-stage/intra-stage data-race freedom over KIR-derived byte footprints.

### Trusted Computing Base (TCB) & Remaining Limitations
1. **Lean 4.36.0 kernel & standard axioms** (`propext`, `Classical.choice`, `Quot.sound`).
2. **Python glue parsers & KIR footprint extractor** (`bean_verify_strict.py`, `bean_mega_verify.py`, `bean_mega_footprint.py`): parses emitted CUDA persistent kernels, unwraps mechanical `<op>_tile` wrappers before passing verbatim tile arithmetic to `verify_ml_strict`, runs `nvcc --ptxas-options=-v`, and extracts sound KIR byte intervals. Mitigated by fail-closed parsing, extracted-body `strict_v1`, and real-CUDA adversarial fuzzing (`run_real_cuda_mega_adversarial_suite`).
3. **Downstream compilers & GPU hardware/memory model**: `nvcc`/`ptxas`, `g++`, CUDA driver, and PTX `ld.acquire.gpu`/`red.release.gpu` / `__threadfence()` microarchitectural memory ordering (validated empirically with 12/12 RTX 3090 Compute Sanitizer `memcheck`/`racecheck`/`synccheck` runs + GTX 1070 Ti `sm_61` execution).
4. **Remaining fail-closed & unsupported constructs**: Non-atomic indirect scatter stores, non-linear Split-K, FP8 under `FPContract.strictExact`, unmodeled `.gbean` v2 ops (`TopK`, scan, sort, outer products), arbitrary multi-loop nested megakernels beyond single primary `MegaLayerLoop`, and multi-GPU collective megakernels.
5. **Untested physical hardware**: AMD ROCm GPUs, Hopper (`sm_90a`), and Blackwell (`sm_100a`/`sm_120a`).

---

## 5. Reproducible Validation Commands

```bash
export PATH="/home/hilbert/miniconda3/envs/bioemu/bin:/home/hilbert/.elan/bin:/usr/local/cuda/bin:$PATH"
cd /data/b/Bean

# 1. Build all Lean 4 verified modules (0 sorry, 0 native_decide, standard axioms only)
(cd lean && lake build Bean.Verified Bean.Verified.MegaSound)

# 2. Run all 25 parallel Lean/CPU/GPU suites (including all 8 v0.4 suites + audit remediation)
python3 scripts/run_tests_parallel.py --build-lean --cpu-jobs 4 --inner-workers 4

# 3. Run the 600-program .gbean v2 differential suite + remaining 8 legacy/v0.3 suites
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

- **Total test suites verified**: **34 / 34 PASS (0 failures)**
- **Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`) on corrected Llama megakernel (RTX 3090)**: **12 / 12 PASS (0 errors, 0 hazards)** across FP32 `static`, FP32 `work_steal`, BF16 `static`, and FP16 `static`.
- **Release status**: Tagged and published as pre-release **`v0.4-alpha.1`** (final `v0.4` GA awaits subsequent external audit).
