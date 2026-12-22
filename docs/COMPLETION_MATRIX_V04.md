# Bean v0.4 Completion Matrix — Formally Verified, Evolvable, Compositional Megakernels

> **Status**: **`v0.4-alpha.2` candidate (NOT yet tagged or published — awaiting independent review)**.
> **Baseline**: Built on `v0.4-alpha.1` (`08ec624`), preserving 100% backward compatibility with v0.1–v0.4-alpha.1 `.bean`/`.gbean` formats, genome encodings, schedule vectors (`legacy_v02_dim`), standalone compilation, and public APIs.

---

## 1. Milestone Completion Matrix (v0.4-alpha.1 + v0.4-alpha.2 P0 / P1 / P2)

| # | Requirement | Priority | Implemented | Formally Verified (Lean 4) | Differentially Tested | Physically Validated | Primary Modules & Tests |
|---|---|:---:|:---:|:---:|:---:|:---:|---|
| 1 | Compositional execution-domain analysis, transitive warp/CTA divergence analysis & schedule-pruning `KeyError` fix | P0 | ✅ | ✅ (`KernelIR.lean`, `KernelValidator.lean`, `TargetValidator.lean`) | ✅ | ✅ (RTX 3090 + CPU `g++`) | [test_v04_m1_foundations.py](../tests/test_v04_m1_foundations.py) |
| 2 | Composable CUDA `__device__` tiles (`emit_cuda_device_tile`) & machine-readable `TileContract` | P0 | ✅ | ✅ (extracted-body `strict_v1` + `MegaSound` contract audit) | ✅ | ✅ (RTX 3090 + Sanitizer) | [bean_emit.py](../src/bean_emit.py), [test_v04_m2_device_tiles_and_envelope.py](../tests/test_v04_m2_device_tiles_and_envelope.py) |
| 3 | Resource-constrained lowering (`MegaEnvelope`), pre-compile predictions & post-compile `nvcc --ptxas-options=-v` validation | P0 | ✅ | ✅ (`CertifiedOpt` envelope hooks + `MegaSound.checkEnvelope`) | ✅ | ✅ (RTX 3090 + GTX 1070 Ti) | [bean_sched.py](../src/bean_sched.py), [bean_lower.py](../src/bean_lower.py), [bean_cert_opt.py](../src/bean_cert_opt.py) |
| 4 | Megakernel DAG IR (`MegaGraph`, `MegaBuffer`, `MegaNode`, `MegaEdge`, `MegaLayerLoop`, `MegaParamTableLoop`, explicit `mutable`/`access_mode`, `raw`/`war`/`waw` edges) | P0/P2 | ✅ | ✅ (graph/version/lifetime/WAR/RAW/WAW checks + `MegaSound`) | ✅ | ✅ | [bean_mega_ir.py](../src/bean_mega_ir.py), [test_v04_m3_mega_ir_emit_verify.py](../tests/test_v04_m3_mega_ir_emit_verify.py), [test_v04_alpha2_p2_mutable.py](../tests/test_v04_alpha2_p2_mutable.py) |
| 5 | **P0-1 / P0-2 / P0-3 / P0-4 / Addendum A–C**: Execution-grid completeness & simultaneous dim substitution, universal `tile_local` locality prover (tri-state `proven_safe`/`proven_unsafe`/`inconclusive`), structured C++ AST & guard verification, fail-closed partial-scope reporting (`strict_complete`), cross-`MegaLayerLoop` producer-context counter epochs (`one`/`layer_plus_one`/`prev_loop_total`) + 32-bit overflow guard, and SSA Euclidean recombination in `bean_mega_footprint.py` | P0 | ✅ | ✅ (`sym_stages_grid_and_guards_sound`, `sym_all_edges_sync_and_locality_sound`, `sym_prev_loop_total_sound`, `sym_footprints_sound`) | ✅ | ✅ (RTX 3090 + GTX 1070 Ti + Sanitizer) | [bean_mega_emit.py](../src/bean_mega_emit.py), [bean_mega_footprint.py](../src/bean_mega_footprint.py), [bean_mega_verify.py](../src/bean_mega_verify.py), [MegaSound.lean](../lean/Bean/Verified/MegaSound.lean), [test_v04_alpha2_p0.py](../tests/test_v04_alpha2_p0.py) |
| 6 | **P0-5**: Generalized Pattern-4 BSHD (`[B, N, H, D]`) & BHSD (`[B, H, N, D]`) attention, generalized hoisted base pointers, arbitrary rank-4 strides & `KernelValidator.lean` `strict_v1` proofs | P0 | ✅ | ✅ (`KernelValidator.lean` `strict_v1` verified on BSHD & BHSD) | ✅ | ✅ (RTX 3090 + Sanitizer) | [bean_lower.py](../src/bean_lower.py), [KernelValidator.lean](../lean/Bean/Verified/KernelValidator.lean), [test_v04_alpha2_p0.py](../tests/test_v04_alpha2_p0.py) |
| 7 | **P0-7**: Complete packaging (`pyproject.toml` covering all 36 `src/*.py` modules), clean wheel install verified outside repo, and honest whole-model `torch.compile` benchmark parity | P0 | ✅ | — (packaging & CLI smoke check) | ✅ | ✅ (RTX 3090) | [pyproject.toml](../pyproject.toml), [test_v04_alpha2_p0.py](../tests/test_v04_alpha2_p0.py), [test_v04_m6_llama_e2e_bench.py](../tests/test_v04_m6_llama_e2e_bench.py) |
| 8 | **P1-8**: Fused FlashAttention-2 backward (`Product(SumVec(D), SumVec(D))`, 2-contract `q_resident="reg"` for `dQ` & fused `dK+dV`, zero-copy SMEM aliasing `sV → sK`, causal/window `IntervalSkip`, atomic-free in-kernel GQA head-group fold, portable 16-bit `atomicCAS` BF16/FP16 atomics) | P1 | ✅ | — (per-kernel differential + Compute Sanitizer; `strict_v1` fails closed on multi-output 2-contract `reg` backward) | ✅ (CPU + FP64 + PyTorch) | ✅ (RTX 3090 + GTX 1070 Ti + Sanitizer) | [bean_lower.py](../src/bean_lower.py), [bean_emit.py](../src/bean_emit.py), [test_v04_alpha2_p1_kernels.py](../tests/test_v04_alpha2_p1_kernels.py) |
| 9 | **P1-9**: Genuine CTA-local SMEM slice `tile_local` handoff inside `__bean_mega_smem` (base-shifted `<op>__smem_<P>_tile`, `nullptr` GMEM elision, runtime dim guard `-12`, automatic GMEM fallback on budget overflow or cross-CTA fan-out) | P1 | ✅ | ✅ (`sym_smem_handoff_sound` + extracted-body `strict_v1` on SMEM variants) | ✅ | ✅ (RTX 3090 + Sanitizer, 1.60×–1.85× speedup) | [bean_mega_emit.py](../src/bean_mega_emit.py), [bean_mega_verify.py](../src/bean_mega_verify.py), [MegaSound.lean](../lean/Bean/Verified/MegaSound.lean), [test_v04_alpha2_p1_mega.py](../tests/test_v04_alpha2_p1_mega.py) |
| 10 | **P1-10**: Unified DAG-wide `dynamic_ready` queue & genuinely distinct per-CTA local-deque + victim-steal `work_steal` scheduler (concurrent cross-branch execution, deadlock-free at `num_ctas = 1`) | P1 | ✅ | ✅ (`sym_ready_queue_deadlock_free_and_complete`, finite-step rank induction) | ✅ | ✅ (RTX 3090 telemetry + Sanitizer) | [bean_mega_emit.py](../src/bean_mega_emit.py), [bean_mega_verify.py](../src/bean_mega_verify.py), [MegaSound.lean](../lean/Bean/Verified/MegaSound.lean), [test_v04_alpha2_p1_mega.py](../tests/test_v04_alpha2_p1_mega.py) |
| 11 | **P1-11**: Register-fused GEMM epilogues (`reg_pack` 32-bit `bf16x2`/`f16x2` zero-SMEM multi-output/residual/SiLU/GELU/grad, batched `smem_vec`, unpredicated `cp.async`, `ldmatrix.x4` ping-pong) & Split-K TC-MMA `dW` training GEMMs (bit-deterministic FP32 `"workspace"` mode with arbitrary nonlinear epilogues + `"atomic"` mode) | P1 | ✅ | ✅ (legacy `v0.2` prefix compat + `split_k_mode` canonicalisation; `strict_v1` fails closed on `reg_pack`/`workspace` multi-kernel pair) | ✅ | ✅ (RTX 3090 + Sanitizer) | [bean_kir.py](../src/bean_kir.py), [bean_sched.py](../src/bean_sched.py), [bean_lower.py](../src/bean_lower.py), [bean_emit.py](../src/bean_emit.py), [test_v04_alpha2_p1_kernels.py](../tests/test_v04_alpha2_p1_kernels.py) |
| 12 | **P2-12**: Mutable weights (`mutable=True`/`access_mode="read_write"`, preserving immutable defaults), explicit WAR/RAW/WAW version-transition enforcement, same-node in-place tile-containment proof, and native bounded `MegaParamTableLoop` over heterogeneous `(T* const* ptrs, const int* lengths)` without flattening (in-place FP32/BF16 AdamW & fused L2 grad-norm + clip + AdamW) | P2 | ✅ | ✅ (`sym_mutable_buffers_sound`, `sym_param_table_loops_sound`, full `full_strict` across `static`/`dynamic_ready`/`work_steal`) | ✅ (vs `torch.optim.AdamW` + `clip_grad_norm_`) | ✅ (RTX 3090 + Sanitizer) | [bean_mega_ir.py](../src/bean_mega_ir.py), [bean_mega_emit.py](../src/bean_mega_emit.py), [bean_mega_verify.py](../src/bean_mega_verify.py), [MegaSound.lean](../lean/Bean/Verified/MegaSound.lean), [test_v04_alpha2_p2_mutable.py](../tests/test_v04_alpha2_p2_mutable.py) |
| 13 | Hierarchical evolvable megakernel genomes (`MegaGenome`), content-addressed proof cache (`MegaArtifactCache`), `MegaFuzz` adversarial testing & end-to-end 32-layer Llama decode | P1/P2 | ✅ | ✅ (7/7 tiles `strict_v1` + 32L `validateSymbolicMegaEndToEnd` + 0 false acceptances) | ✅ | ✅ (RTX 3090 + GTX 1070 Ti + Sanitizer) | [bean_mega_genome.py](../src/bean_mega_genome.py), [bean_mega_cache.py](../src/bean_mega_cache.py), [bean_fuzz.py](../src/bean_fuzz.py), [mega_llama_decode.py](../examples/mega_llama_decode.py) |

---

## 2. Independent Audit Remediation Summary (`08ec624` → `v0.4-alpha.2`)

| Finding | Priority | Defect in `v0.4-alpha.1` (`08ec624`) | Resolution & Permanent Regression |
|---|:---:|---|---|
| **P0-1: Grid completeness & dim capture** | P0 | Truncated `grid=(1,1,1)` produced 56/64 wrong outputs and sequential `{B→N, N→B}` substitution produced 48/64 wrong outputs; both passed `strict`. | Added simultaneous capture-free `_subst_dims_simultaneous`, required-vs-configured grid completeness validation in `emit_mega_cuda` & `MegaSound.lean` (`sym_stages_grid_and_guards_sound`), and runtime grid override guards (`-10`). Regressed in [test_v04_alpha2_p0.py](../tests/test_v04_alpha2_p0.py). |
| **P0-2: `tile_local` universal locality** | P0 | `Tmp[i]=X[i]+1; Y[i]=Tmp[N-1-i]+1` passed `strict` under `tile_local` while producing 32/64 wrong outputs. | Implemented universal symbolic affine periodic-set prover (`prove_tile_local_locality` + SSA Euclidean recombination in [bean_mega_footprint.py](../src/bean_mega_footprint.py)), tri-state soundness (`proven_safe`/`proven_unsafe`/`inconclusive`), optional safe demotion to `tile_dep`, and Lean `tileLocalLocalityProven` enforcement. |
| **P0-3: CUDA expression/guard gaps & partial reporting** | P0 | Multiplying a consumer wait target by `0` and wrapping a producer in `if (false)` passed `strict`; skipped tiles/PTXAS could report `passed=True` without flagging partial scope. | Replaced string checks with recursive-descent C++ expression AST parser (`_parse_cpp_expr`), structured control-flow guard auditor (`_has_spurious_control_guard_before`), fail-closed `validateSymbolicMegaEndToEnd` requiring `ptxasInspected=true` & genuine `strictV1Passed=true`, and explicit `strict_complete` / `verification_scope` reporting. |
| **P0-4: Cross-`MegaLayerLoop` counter epochs** | P0 | Pre-loop → loop and loop → post-loop edges used consumer loop multipliers instead of producer context, risking deadlock/premature wake. | Derived `wait_mult_kind` (`one`, `layer_plus_one`, `prev_loop_total`) strictly from producer context in emitter, concrete/symbolic tables, CUDA parser, and `MegaSound.lean` (`expectedWaitMultKind` + `sym_prev_loop_total_sound`), plus multi-loop support and 32-bit counter overflow checks (`-11`). |
| **P0-5 / P0-7: BSHD attention & wheel packaging** | P0 | Pattern-4 attention assumed BHSD layout; `pyproject.toml` omitted several `src/*.py` modules; `torch.compile` benchmark lacked whole-model parity check. | Generalized Pattern-4 layout & base-pointer hoisting to both BSHD and BHSD with `strict_v1` proofs; enumerated all 36 `py-modules` in [pyproject.toml](../pyproject.toml) verified via clean wheel install in isolated venv; added whole-model 32L `torch.compile` differential check in `test_v04_m6_llama_e2e_bench.py`. |

---

## 3. Measured Physical Hardware Results (RTX 3090 `sm_86` & GTX 1070 Ti `sm_61` — ZERO Estimates)

### Hardware & Toolchain Used
- **Primary GPU**: NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 24 GiB)
- **Legacy Fallback GPU**: NVIDIA GeForce GTX 1070 Ti (`sm_61`, 19 SMs, 8 GiB; tested via standalone CUDA C++ drivers on device 1)
- **CUDA Toolkit**: `nvcc` 12.5.82, `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`)
- **Lean 4**: Lean 4.36.0 (`lake build Bean.Verified Bean.Verified.MegaSound`, 47/47 jobs, 0 `sorry`, 0 `native_decide`, 33/33 audited core theorems using `{propext, Classical.choice, Quot.sound}` only)
- **Untested Physical Targets**: AMD ROCm hardware, NVIDIA Hopper (`sm_90a`), and NVIDIA Blackwell (`sm_100a`/`sm_120a`) were **not physically present** on this host (statically verified / profile-checked only).

### 3.1 Training & Megakernel Physical Measurements on RTX 3090 (`physical_measurement`)

| Workload (RTX 3090, `sm_86`, CUDA Events) | Bean `v0.4-alpha.2` | Matched PyTorch / Baseline | Notes |
|---|---:|---:|---|
| **32-Layer Corrected Llama Decode (BF16, `static`, 82 CTAs)** | **1.0655 ms** | CUDA Graph `1.1581 ms` / `torch.compile` 32L `10.2965 ms` / Eager `24.2037 ms` | **22.7×** vs Eager, **9.66×** vs whole-model `torch.compile`; 7/7 tiles `strict_v1` + Lean `MegaSound` |
| **32-Layer Corrected Llama Decode (FP32, `static`, 82 CTAs)** | **1.1749 ms** | CUDA Graph `1.2720 ms` / `torch.compile` 32L `7.8194 ms` / Eager `14.7153 ms` | **12.5×** vs Eager, **6.66×** vs whole-model `torch.compile` |
| **P1-8 Fused GQA FA2 Backward (`B=2, Hq=8, Hkv=2, N=2048, D=128`, BF16, `causal=0`)** | **4.014 ms** (`Delta 42µs + dQ 1043µs + dKV 2929µs`) | PyTorch `SDPBackend.FLASH_ATTENTION` `4.942 ms` | **1.23× faster** than PyTorch FA2 (`causal=0`), 0 atomics via GQA head-group fold; `causal=1`: `2.371 ms` vs FA2 `1.060 ms` |
| **P1-9 CTA-Local SMEM `tile_local` Handoff (3-stage chain, `N=8,388,608` FP32)** | **0.5774 ms** (64 MiB GMEM elided, `nullptr`) | Same megakernel with GMEM handoff `0.9240 ms` | **1.60×–1.85×** speedup; 0 Compute Sanitizer errors; Lean `sym_smem_handoff_sound` |
| **P1-10 Concurrent DAG Scheduling (3-branch Q/K/V, 32 CTAs, 768 tiles)** | `dynamic_ready`: **1,294** overlaps / `work_steal`: **1,546** overlaps | `static`: 0 cross-branch overlap (serialized stages) | Deadlock-free even at `num_ctas = 1`; Lean `sym_ready_queue_deadlock_free_and_complete` |
| **P1-11 `reg_pack` Fused GEMM+Bias+SiLU+Res (`4096×2816×1024`, BF16)** | **1,032.5 µs** (`22.9 TFLOPS`, 36 KiB SMEM) | TorchInductor fused `1,080.5 µs` (`21.9 TFLOPS`) / `smem_vec` `1,810 µs` | **1.05× faster** than TorchInductor, **1.75× faster** than `smem_vec` |
| **P1-11 Split-K `dW` Training GEMM (`256×256×4096`, BF16)** | **27.1 µs** (`split_k=8 workspace`, bit-deterministic) | `split_k=1` `109.1 µs` / `split_k=4 atomic` `81.6 µs` | **4.0× faster** than `split_k=1`, **3.0× faster** than atomic Split-K |
| **P2-12 Multi-Tensor Heterogeneous AdamW (`NUM_PARAMS=16`, 131,576 elems, FP32, 0 flattening)** | **29.1 µs** (single megakernel launch) | PyTorch `AdamW(foreach=True)` `216.3 µs` / `foreach=False` `939.0 µs` | **7.43× faster** than PyTorch `foreach`, **32.3× faster** than eager; Lean `full_strict` + Sanitizer clean |
| **P2-12 Multi-Tensor Heterogeneous AdamW (`NUM_PARAMS=64`, 526,304 elems, FP32, 0 flattening)** | **119.6 µs** (single megakernel launch) | PyTorch `AdamW(foreach=True)` `484.2 µs` / `foreach=False` `3,575.0 µs` | **4.05× faster** than PyTorch `foreach`, **29.9× faster** than eager |

*Estimates section: **None** (every entry above is a direct physical GPU measurement on RTX 3090 via `torch.cuda.Event`).*

---

## 4. Formal Verification Scope, Trusted Computing Base & Remaining Fail-Closed Boundaries

### Formally Proved Properties (Lean 4 — 0 `sorry`, 0 `native_decide`, `{propext, Classical.choice, Quot.sound}` only)
- **33/33 audited core soundness theorems** across `Bean.Verified` and `Bean.Verified.MegaSound`, including the new `v0.4-alpha.2` megakernel theorems:
  - `sym_stages_grid_and_guards_sound` (P0-1 & P0-3 execution-grid completeness and control-flow guard integrity),
  - `sym_all_edges_sync_and_locality_sound` (P0-2 universal `tile_local` locality, P0-4 producer-context counter epochs, P1-10 ready-queue release/publish),
  - `sym_prev_loop_total_sound` (P0-4 cross-loop final-epoch counter soundness),
  - `sym_smem_handoff_sound` (P1-9 CTA-local SMEM slice alignment, bounds, disjointness, barrier, and zero cross-CTA leakage),
  - `sym_ready_queue_deadlock_free_and_complete` (P1-10 bounded queue capacity, acyclicity, finite-step completeness by well-founded rank induction, and distinct `work_steal` structure),
  - `sym_mutable_buffers_sound` (P2-12 immutable weight protection, non-const ABI binding, same-node in-place tile containment, and cross-node RAW/WAR/WAW happens-before ordering),
  - `sym_param_table_loops_sound` (P2-12 bounded `0..NUM_PARAMS` iteration, emitted length/null/indexing/host guards, disjointness from `layerLoops`, and `lengths_buffer` immutability),
  - Composed inside `validateSymbolicMegaEndToEnd_sound`.

### Trusted Computing Base (TCB) & Remaining Fail-Closed Paths
1. **Lean 4.36.0 kernel & standard axioms** (`propext`, `Classical.choice`, `Quot.sound`).
2. **Python glue & abstract interpreters** (`bean_verify_strict.py`, `bean_mega_verify.py`, `bean_mega_footprint.py`): parses emitted CUDA persistent kernels, reconstructs extracted `<op>_tile` bodies for `verify_ml_strict`, runs `nvcc --ptxas-options=-v`, and proves symbolic affine periodic-set disjointness/locality. Mitigated by fail-closed parsing, tri-state footprint soundness (`inconclusive` fails closed), and real-CUDA adversarial suites.
3. **Downstream compilers & GPU microarchitectural memory model**: `nvcc`/`ptxas`, `g++`, CUDA driver, and PTX `ld.acquire.gpu`/`red.release.gpu`/`st.release.gpu` / `__threadfence()` memory ordering (empirically audited with Compute Sanitizer `memcheck`/`racecheck`/`synccheck` on RTX 3090 and standalone execution on GTX 1070 Ti `sm_61`).
4. **Remaining fail-closed & unsupported `strict_v1` paths**:
   - Pattern-4 multi-output 2-contract `q_resident="reg"` FlashAttention backward (`dQ` / fused `dK+dV`), Pattern-3 `reg_pack` epilogues, and two-kernel Split-K `"workspace"` pairs currently remain **fail-closed** under single-kernel `strict_v1` (verified via CPU/FP64/PyTorch differential suites + Compute Sanitizer `memcheck`/`racecheck`/`synccheck`).
   - Non-atomic indirect scatter stores, FP8 under `FPContract.strictExact`, unmodelled `.gbean` v2 ops (`TopK`, scan, sort, outer products), nested `MegaLayerLoop`/`MegaParamTableLoop`, and multi-GPU collective megakernels fail closed.
   - **Untested physical hardware**: AMD ROCm GPUs, Hopper (`sm_90a`), and Blackwell (`sm_100a`/`sm_120a`).

---

## 5. Reproducible Validation Commands

```bash
export PATH="/home/hilbert/miniconda3/envs/bioemu/bin:/home/hilbert/.elan/bin:/usr/local/cuda/bin:$PATH"
cd /data/b/Bean

# 1. Build all Lean 4 verified modules + run zero-sorry/axiom audit (33/33 theorems)
(cd lean && lake build Bean.Verified Bean.Verified.MegaSound)
python3 scripts/ci_lean_axiom_audit.py

# 2. Run all 29 parallel Lean/CPU/GPU/Sanitizer suites (including P0, P1-8/9/10/11, P2-12)
python3 scripts/run_tests_parallel.py --cpu-jobs 4 --inner-workers 4

# 3. Run the remaining 8 legacy, differential & scan suites
python3 tests/test_gbean_v2_differential.py
python3 tests/test_bean_suite.py
python3 tests/test_bean_opt.py
python3 tests/test_bean_extensions.py
python3 tests/test_gbean_v2.py
python3 tests/test_audit_v03.py
python3 tests/test_numerical_unification.py
python3 tests/test_bean_scans.py
```

- **Total test suites verified**: **37 / 37 PASS (0 failures)** across Lean 4, CPU, RTX 3090 (`sm_86`), GTX 1070 Ti (`sm_61`), Compute Sanitizer (`memcheck`/`racecheck`/`synccheck`), 115/115 `OptSound` specs, 600-program `.gbean` v2 differential suite, and isolated clean wheel install.
- **Release status**: Candidate **`v0.4-alpha.2`** (`pyproject.toml` version `0.4.0a2`); **NOT tagged or published** pending independent review.
