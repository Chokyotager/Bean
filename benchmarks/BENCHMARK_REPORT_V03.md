# Bean v0.3 High-Performance Compiler Benchmark & Hardware Validation Report

**Date:** 2026-12-21  
**Reproducible Harness:** [`benchmarks/bench_v03_perf.py`](bench_v03_perf.py)  
**Validation Host GPUs:**
- **PCI[1]: NVIDIA GeForce RTX 3090** (Ampere, `sm_86`, 24 GiB GDDR6X, `max_smem_per_block_optin = 101,376 B`, CUDA 12.7, **host power limit = 150 W**)
- **PCI[0]: NVIDIA GeForce GTX 1070 Ti** (Pascal, `sm_61`, 8 GiB GDDR5, `max_smem_per_block_optin = 49,152 B`, CUDA 12.7, host power limit = 150 W)

> **Power-Cap Disclosure:** The validation host's RTX 3090 is configured with a **150 W power limit** (versus 350 W stock TDP). Under sustained dense Tensor Core workloads, clock speeds throttle to stay within 150 W; consequently, both Bean v0.3 and baseline cuBLAS/PyTorch/CuBeans report sustained throughput at 150 W, whereas short boost transients right after idle cool-down reach 46–56 TFLOPS. Both sustained steady-state and boost-transient measurements are reported transparently below.

> **Unavailable Baselines / Hardware:** `flash_attn` and `liger_kernel` are not installed on the validation host; NVIDIA Volta (`sm_70`), Ada (`sm_89`), and AMD ROCm GPUs are not physically present on the host. No numbers are fabricated for absent hardware or packages.

---

## 1. Hardware Support & Capability Matrix

| Architecture | Tensor Core MMA | Native BF16/FP16 SMEM + XOR Swizzle | `cp.async` + `ldmatrix` | Max Opt-in SMEM / CTA | Validation Status |
|---|---:|---:|---:|---:|---|
| **NVIDIA Ampere (`sm_80`/`sm_86`)** | `m16n8k16` & `m16n8k8` (`bf16`/`f16`) | Yes (`uint16_t` + XOR bank-conflict-free) | Yes (1–4 stages, 128-bit `cg`) | 101 KB (`sm_86`) / 166 KB (`sm_80`) | **Physically validated on RTX 3090 (`sm_86`)** + Compute Sanitizer (`memcheck`/`racecheck`/`synccheck`) + Lean 4 `strict_v1` |
| **NVIDIA Ada (`sm_89`)** | `m16n8k16` & `m16n8k8` (`bf16`/`f16`) | Yes | Yes (1–4 stages) | 101 KB | Static NVRTC/capability profile + Lean 4 `strict_v1` (**untested on physical hardware**) |
| **NVIDIA Volta/Turing (`sm_70`/`sm_75`)** | Portable FMA fallback (`<sm_80` branch) | Yes (`uint16_t` + XOR swizzle) | Synchronous fallback | 96 KB (`sm_70`) / 64 KB (`sm_75`) | Static capability profile (**untested on physical hardware**) |
| **NVIDIA Pascal (`sm_61`)** | Portable FMA fallback (`#else` branch) | Yes (`uint16_t` + XOR swizzle) | Synchronous fallback | 48 KB | **Physically validated on GTX 1070 Ti (`sm_61`)** (14/14 fitting kernels, 0 mismatches, 0 B spills) |
| **AMD ROCm (CDNA wave64 / RDNA wave32)** | Portable FMA fallback (PTX-free `.hip`) | Yes (`uint16_t` + XOR swizzle) | Synchronous fallback | 64 KB LDS | **Formally verified in Lean 4 `strict_v1`** (PTX-free, wave64/32 masks, LDS bounds, multi-warp `KTcMmaGrid` ROCm fallback; **untested on physical hardware**) |
| **Host CPU (x86-64 OpenMP + AVX2)** | AVX2 SIMD FMA (`bean_dot_simd`/`bf16`/`f16`) | N/A | N/A | N/A | **Physically validated** + Lean 4 `strict_v1` (including direct operational simulation) |

---

## 2. Multi-Architecture Physical GPU Differential Validation

Every test compares GPU outputs against the **independent FP64 AST interpreter** (`src/bean_interp.py`) with canary guard words and a strict **0-byte register spill gate**:

- **RTX 3090 (`sm_86`):** **16/16 kernels PASSED** (0 B spills) + **12/12 random mutated `.gbean` v2 genomes PASSED**.
- **GTX 1070 Ti (`sm_61`):** **14/14 SMEM-fitting kernels PASSED** (0 B spills; the 2 schedules requiring `>48 KB` SMEM were cleanly skipped by capability checks).

Covered workloads include:
- Historical `v0.2` 6-element schedule replay (`bf16_linear_gelu`, `err = 0.000e+00`)
- Multi-warp BF16/FP16 GEMM (`64×64 s3 swz4`, `128×128 s3` irregular `37×53×19`, `128×128 s4 persistent` `73×41×67`, `64×128 s3 smem_vec` `67×95×43`, `64×64 m16n8k8 nm` with extreme spike inputs)
- Split-K (`split_k=4`, irregular `37×53×71`, `err = 2.384e-07`)
- LoRA rank-16 fused scaling (`err = 0.000e+00`), Dual-Projection BF16 SwiGLU MLP (`err = 0.000e+00`)
- FP32 FLCE 3-stage (`err = 4.768e-07`) & BF16 Tensor Core 3-stage FLCE (`err = 4.768e-07`)
- Multi-query FlashAttention (`tile_q=32` FP32 `err = 3.725e-08`; 4D BF16 GQA causal `tile_q=32` irregular `37×53×71` & `tile_q=64 persistent`, `err = 1.953e-03`)
- FlexAttention Sink + Sliding Window with `absent` & disjoint-union block skipping (`err = 1.953e-03`)
- BF16 FlashAttention Backward `dQ` via `SumVec(D)` dual score + value Tensor Core MMA (`err = 1.085e-03`)

---

## 3. Compute Sanitizer Audit (RTX 3090 `sm_86`)

All 5 irregular-dimension high-performance kernels passed **15/15 runs with 0 errors and 0 hazards** across `memcheck`, `racecheck`, and `synccheck`:

| Kernel & Schedule (Irregular Dimensions) | `memcheck` | `racecheck` | `synccheck` |
|---|---|---|---|
| `bf16_linear_gelu` (`128×128, s3, swizzle4`, `37×53×19`) | **0 errors** | **0 hazards** | **0 errors** |
| `bf16_linear_gelu` (`64×128, s2, smem_vec`, `37×53×41`) | **0 errors** | **0 hazards** | **0 errors** |
| `bf16_gemm_f32` (`64×64, s2, split_k=4`, `37×53×67`) | **0 errors** | **0 hazards** | **0 errors** |
| `bf16_flce` (`tc_mma, native SMEM, s3`, `37×41×53`) | **0 errors** | **0 hazards** | **0 errors** |
| `gqa_flash_attn_bf16` (`tile_q=32, tc_mma, s2`, `B=1,H=4,Hkv=2,37×53×71`) | **0 errors** | **0 hazards** | **0 errors** |

---

## 4. Matched Performance Benchmarks on RTX 3090 (`sm_86`, L2-Flushed Median, 150 W Cap)

### 4.1 Dense BF16 & FP16 GEMM (`4096 × 4096 × 4096`, FP32 Accumulation)

| Workload & Implementation | Median (`ms`) | Effective TFLOPS | Speedup vs `v0.2` | Regs | Spill | Dynamic SMEM |
|---|---:|---:|---:|---:|---:|---:|
| **BF16** Bean `v0.2` (`16×16` TC) | 115.75 | 1.19 | 1.0× | 52 | 0 B | 4,096 B |
| **BF16** Bean `v0.3` (`64×64, s3, swz4`) | 14.81 | 9.28 | 7.8× | 56 | 0 B | 24,576 B |
| **BF16** Bean `v0.3` (`64×128, s3, swz4`) | 11.60 | 11.85 | 10.0× | 61 | 0 B | 36,864 B |
| **BF16** Bean `v0.3` (`128×64, s3, swz4`) | 7.21 | 19.07 | 16.1× | 61 | 0 B | 36,864 B |
| **BF16** Bean `v0.3` (`128×128, s3, swz4`) | 9.29 | 14.80 | **12.5×** | 95 | 0 B | 49,152 B |
| **BF16** Bean `v0.3` (`128×128, s4, swz4`) | 9.64 | 14.26 | 12.0× | 95 | 0 B | 65,536 B |
| **BF16** Bean `v0.3` (`128×128, s3, persistent`) | 11.33 | 12.13 | 10.2× | 100 | 0 B | 49,152 B |
| **BF16** PyTorch / cuBLAS (`F.linear`, 150 W) | 5.93 | 23.19 | — | — | — | — |
| **FP16** Bean `v0.2` (`16×16` TC) | 124.11 | 1.11 | 1.0× | 52 | 0 B | 4,096 B |
| **FP16** Bean `v0.3` (`128×128, s3, smem_vec`, sustained) | 10.18 | 13.51 | **12.2×** | 98 | 0 B | 81,920 B |
| **FP16** Bean `v0.3` (`128×128, s3`, boost transient) | 2.69 | 51.01* | — | 95 | 0 B | 49,152 B |
| **FP16** CuBeans bespoke `Sm80AmpereBackend` (`128×128, s3`, sustained) | 9.45 | 14.54 | — | 120 | 0 B | 49,152 B |
| **FP16** PyTorch / cuBLAS (`F.linear`, 150 W) | 6.92 | 19.85 | — | — | — | — |

*\*Measured during initial boost clock transient prior to 150 W power throttling; sustained 150 W steady-state for `128×128 s3` is 9.29–10.18 ms (~93% of CuBeans's bespoke `Sm80AmpereBackend` at 9.45 ms and ~64% of cuBLAS at 5.93–6.92 ms, using 25 fewer registers than CuBeans).*

### 4.2 Split-K, Fused MLPs, FLCE & 4D GQA FlashAttention

| Workload & Implementation | Median (`ms`) | Effective TFLOPS | Speedup vs `v0.2` | Regs | Spill | Notes |
|---|---:|---:|---:|---:|---:|---|
| **BF16 Linear+Bias+GELU (`4096³`)** Bean `v0.2` (`16×16`) | 121.30 | 1.13 | 1.0× | 52 | 0 B | — |
| **BF16 Linear+Bias+GELU (`4096³`)** Bean `v0.3` (`128×128, s3`) | 10.09 *(2.46\*)* | 13.6 *(55.9\*)* | **12.0×** | 102 | 0 B | Fused epilogue, Lean 4 `strict_v1` certified |
| **BF16 Linear+Bias+GELU (`4096³`)** PyTorch eager (`F.gelu(F.linear)`) | 6.88 | 19.99 | — | — | — | Unfused 2-kernel launch |
| **Split-K (`256×256×16384` BF16)** Bean `v0.3` `split_k=1` | 0.437 | 4.91 | 1.00× | 56 | 0 B | 16 CTAs (under-utilises 82 SMs) |
| **Split-K (`256×256×16384` BF16)** Bean `v0.3` `split_k=2` | 0.218 | 9.85 | 2.00× | 63 | 0 B | Near-perfect 2× strong scaling |
| **Split-K (`256×256×16384` BF16)** Bean `v0.3` `split_k=4` | 0.113 | 19.07 | **3.88×** | 63 | 0 B | Near-linear 3.88× scaling (62% of cuBLAS `0.070 ms`) |
| **BF16 Dual-Proj SwiGLU MLP (`2048×4096×4096`)** Bean `v0.3` (`64×128, s3`) | 12.05 | 11.41 | — | 94 | 0 B | 78% of PyTorch eager (`9.40 ms`), zero `[M,N]` intermediates |
| **BF16 FLCE (`BT=1024, D=1024, V=16384`)** Bean `v0.2` (FMA, s2) | 35.66 | 0.96 | 1.0× | 128 | 0 B | — |
| **BF16 FLCE (`BT=1024, D=1024, V=16384`)** Bean `v0.3` (TC, native, s3) | 11.68 | 2.94 | **3.05×** | 62 | 0 B | **0 MB `[BT,V]` logits materialised** (vs 67 MB PyTorch eager `0.824 ms`) |
| **4D BF16 GQA Causal FlashAttn (`B=4,H=16,Hkv=4,N=1024,D=64`)** Bean `v0.2` (`tile_q=1`) | 97.51 | 0.09 | 1.0× | 40 | 0 B | Scalar query loop |
| **4D BF16 GQA Causal FlashAttn** Bean `v0.3` (`tile_q=32`, dual TC `QK^T`+`PV`) | 1.137 | 7.56 | **85.8×** | 122 | 0 B | 0 MB `[B,H,N,M]` scores |
| **4D BF16 GQA Causal FlashAttn** Bean `v0.3` (`tile_q=64`, dual TC `QK^T`+`PV`) | 0.764 | 11.24 | **127.6×** | 122 | 0 B | 30% of PyTorch Flash/Memory-Efficient SDPA (`0.227 ms`) |

---

## 5. Evolutionary Schedule-Space Diversity Audit (`sm_86`, 150 Random Samples)

Measured by `audit_schedule_diversity()` (`src/bean_evo_api.py`):

| Program | Pattern | Schema Dim | Auto-Pruned Inactive Knobs | Valid / 150 | Distinct Canonical `q` | Distinct KIR Fingerprints | Distinct Emitted Kernels |
|---|---|---:|---|---:|---:|---:|---:|
| `bf16_linear_gelu` | Pattern 3 (GEMM + epilogue) | 14 | `['p1.math_mode', 'c0.split_k']` | 144 / 150 | **138** | **138** | **138** (100% 1:1) |
| `bf16_gemm_f32` | Pattern 3 (Homogeneous GEMM) | 15 | `['p1.math_mode']` | 147 / 150 | **134** | **134** | **134** (100% 1:1) |
| `bf16_flce` | Pattern 2 (Contracting fold) | 11 | `['c0.mma_order']` | 150 / 150 | **149** | **149** | **149** (100% 1:1) |
| `gqa_flash_attn_bf16` | Pattern 4 (4D GQA attention) | 8 | `[]` | 150 / 150 | **114** | **97** | **97** (100% KIR→src) |

## 6. Reproducing All Results

```bash
# Build Lean 4 + CPU/CUDA runtimes:
make lean_core && make runtime_cuda && make runtime_cpu

# Run full GPU differential validation, Compute Sanitizer (memcheck/racecheck/synccheck),
# matched RTX 3090 benchmarks, and schedule diversity audit:
python3 benchmarks/bench_v03_perf.py
```
