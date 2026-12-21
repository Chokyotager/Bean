# Bean v0.3 High-Performance Compiler Benchmark & Hardware Validation Report

**Date:** 2026-12-21  
**Reproducible Harnesses:** [`benchmarks/bench_v03_full.py`](bench_v03_full.py) (`benchmarks/bench_v03_results.json`), [`benchmarks/bench_v03_perf.py`](bench_v03_perf.py), [`benchmarks/bench_v03_extensions.py`](bench_v03_extensions.py)  
**Validation Host GPUs & Software:**
- **PCI[1]: NVIDIA GeForce RTX 3090** (Ampere, `sm_86`, 24 GiB GDDR6X, `max_smem_per_block_optin = 101,376 B`, driver `565.57.01`, **host power limit = 150 W**)
- **PCI[0]: NVIDIA GeForce GTX 1070 Ti** (Pascal, `sm_61`, 8 GiB GDDR5, `max_smem_per_block_optin = 49,152 B`, driver `565.57.01`, host power limit = 150 W)
- **Toolchain:** `nvcc 12.5.82`, `g++ 13.3.0`, PyTorch `2.9.1+cu128`, Triton `3.5.1`, NumPy `2.2.6`.

> **Unavailable Baselines / Hardware (Explicitly Disclosed):** `liger_kernel`, `flash_attn`, `cut_cross_entropy`, `transformers`, and `hipcc` are **not installed** on the validation host. NVIDIA Volta (`sm_70`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_100`/`sm_120`, requires CUDA 12.9+ for native SASS), and AMD ROCm GPUs are **not physically present**. Cross-compiled SASS audits (`sm_70`, `sm_89`, `sm_90a`) and software emulations (`sm_100`/`sm_120` NVFP4/MXFP4) are strictly separated from physically executed results below.

---

## 0. Complete v0.3 Matched RTX 3090 Benchmark Summary (`benchmarks/bench_v03_full.py`)

Reproduce via:
```bash
python3 benchmarks/bench_v03_full.py
```

Measured on RTX 3090 (`sm_86`, 150 W host power cap, `nvcc 12.5.82`, PyTorch `2.9.1+cu128`, Triton `3.5.1`, 8 warmup + 30 timed CUDA-event iterations):

| Workload | Implementation | p10 (ms) | p50 (ms) | p90 (ms) | Throughput | Peak Extra Mem | Regs / Spill / Occ | Compile (ms) | Max Abs Err |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **BF16 GEMM 2048³** | PyTorch cuBLAS (`torch.matmul`) | 0.3410 | 0.3424 | 0.3461 | 50.17 TFLOPS | — | — | — | 3.11e-02 |
| **BF16 GEMM 2048³** | **Bean v0.3 TC (128×128 8w async+swz)** | 0.4649 | **0.4654** | 3.4755 | **36.91 TFLOPS** (4.87× v0.2) | — | 96 / **0 B** / 16.7% | 855.3 | 3.11e-02 |
| **BF16 GEMM 2048³** | Bean v0.2 compat (16×16 TC) | 2.2608 | 2.2676 | 15.4292 | 7.58 TFLOPS | — | 48 / 0 B / 66.7% | 719.7 | 3.11e-02 |
| **BF16 GEMM 2048³** | **Bean Experimental Triton** | 0.2918 | **0.2939** | 0.2971 | **58.45 TFLOPS** (1.17× cuBLAS) | — | — | 245.4 | 3.11e-02 |
| **BF16 Linear+GELU 2048³** | PyTorch eager | 0.4680 | 2.8201 | 2.8221 | 6.09 TFLOPS | — | — | — | 0.00e+00 |
| **BF16 Linear+GELU 2048³** | `torch.compile` | 0.4106 | 0.4116 | 0.4157 | 41.74 TFLOPS | — | — | — | 2.44e-04 |
| **BF16 Linear+GELU 2048³** | **Bean v0.3 TC fused (128×128 8w)** | 0.4116 | **0.4127** | 3.0599 | **41.63 TFLOPS** (99.7% `torch.compile`) | — | 95 / **0 B** / 33.3% | 985.6 | 6.25e-02 |
| **Causal Attn B=4 H=8 N=1024 D=64** | PyTorch SDPA | 0.3460 | 0.6267 | 0.6825 | 6.85 TFLOPS | — | — | — | 0.00e+00 |
| **Causal Attn B=4 H=8 N=1024 D=64** | **Bean v0.3 Pattern-4 TC (`reg_frag`+`sQ`)** | 0.2376 | **0.2509** | 0.2530 | **17.12 TFLOPS** (**2.50× SDPA**) | — | 162 / **0 B** / 25.0% | 1147.1 | 4.88e-04 |
| **BF16 FLCE 1024×1024×8192** | PyTorch eager (materialised `[BT,V]`) | 0.6195 | 0.6205 | 0.6217 | 27.69 TFLOPS | **64.01 MB** | — | — | 0.00e+00 |
| **BF16 FLCE 1024×1024×8192** | **Bean v0.3 Pattern-2 128×64 TC** | 4.8548 | 4.8568 | 4.8589 | 3.54 TFLOPS | **0.00 MB** | 72 / **0 B** / 50.0% | 875.5 | 7.74e-03 |
| **RMSNorm+SwiGLU 4096×4096** | PyTorch eager | 1.1930 | 2.4914 | 2.5056 | 107.7 GB/s | — | — | — | 0.00e+00 |
| **RMSNorm+SwiGLU 4096×4096** | `torch.compile` | 0.2948 | 0.2970 | 0.3011 | 903.8 GB/s | — | — | — | 4.00e-06 |
| **RMSNorm+SwiGLU 4096×4096** | **Bean v0.3 CUDA** | 0.3021 | **0.3031** | 0.3054 | **885.6 GB/s** (98.0% `torch.compile`) | — | 38 / **0 B** / 100.0% | 733.6 | 6.00e-06 |
| **RMSNorm+SwiGLU 4096×4096** | Bean Experimental Triton | 0.3318 | 0.3338 | 0.3426 | 804.2 GB/s | — | — | — | 4.00e-06 |
| **Fused AdamW N=4,194,304** | PyTorch eager | 1.3290 | 1.3337 | 1.3395 | 88.1 GB/s | — | — | — | 0.00e+00 |
| **Fused AdamW N=4,194,304** | `torch.compile` | 0.1986 | 0.2007 | 0.2031 | 585.2 GB/s | — | — | — | 0.00e+00 |
| **Fused AdamW N=4,194,304** | **Bean v0.3 128-bit `vec4` grid-stride** | 0.1463 | **0.1475** | 0.1486 | **796.2 GB/s** (**1.36× `torch.compile`**) | — | 34 / **0 B** / 100.0% | 712.6 | **0.00e+00** |

*Honest note on BF16 FLCE latency vs memory:* Bean v0.3 Pattern-2 `128×64` TC achieves **0.00 MB extra memory** (complete streaming elimination of the `[BT, V]` logits tensor, saving `64.01 MB` at `BT=1024, V=8192` and scaling linearly to gigabytes at `V=128k`), with `0 B` register spills and `err=7.74e-03`, while single-CTA-per-M-tile streaming currently trails cuBLAS+CE in raw wall time (`4.86 ms` vs `0.62 ms`) when logits still fit in VRAM.

### 0.1 Cross-Compilation & SASS Disassembly Audit (Unavailable Future/Legacy GPUs)

Verified via `nvcc 12.5.82 -cubin -Xptxas -v` + `cuobjdump --dump-sass` (`tests/test_nextgen_legacy_hw.py` & `scripts/validate_future_hardware.py`):
- **Volta `sm_70` WMMA (`emit_volta_wmma_gemm_cuda`)**: `HMMA.884.F32.F32` confirmed in SASS (`48` regs, `0 B` spill).
- **Ada `sm_89` FP8 MMA (`emit_ada_fp8_mma_cuda`)**: `QMMA.16832.F32.E4M3.E4M3` confirmed in SASS (`16` regs, `0 B` spill).
- **Hopper `sm_90a` TMA (`emit_hopper_tma_gemm_cuda`)**: `UTMALDG.2D`, `SYNCS.ARRIVE.TRANS64`, and `SYNCS.PHASECHK.TRANS64.TRYWAIT` confirmed in SASS (`26` regs, `0 B` spill).
- **Blackwell `sm_100`/`sm_120` NVFP4/MXFP4 (`emit_fp4_gemm_cuda`)**: `toolchain_unavailable` on CUDA 12.5 host (requires CUDA 12.9+); verified via bit-accurate CPU + GTX 1070 Ti + RTX 3090 emulation (`err = 0.00e+00`, `0 B` spill) and Lean 4 `NextGenHW.lean`.
- **AMD CDNA `gfx90a`/`gfx942` MFMA (`emit_cdna_mfma_gemm_hip`)**: `hipcc` unavailable; statically audited PTX-free, wave64, 64 KiB LDS guarded, native `__builtin_amdgcn_mfma_*` intrinsics.

### 0.2 Pattern-4 6-Lever High-Performance Attention (`q_resident="reg"`, `tests/test_p4_attention_fast.py`)

Measured on **RTX 3090 (`sm_86`, 150 W host power cap)**, `nvcc 12.5.82`, PyTorch `2.9.1+cu128`, Triton `3.5.1`, 40 warmup + 80 timed CUDA-event iterations on `examples/gqa_flash_attn_absent.bean` (`B=4, H=16, H_kv=4, N=M=2048, causal=1, BF16`):

| Workload | Implementation | Latency (ms) | Throughput (TFLOPS) | Speedup vs Old Bean | Speedup vs PyTorch FA2 | SMEM | Regs / Spill (`sm_86`) | Max Abs Err |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **D=64 Causal GQA** | PyTorch SDPA (FlashAttention-2) | 2.280 | 15.07 | — | 1.00× | — | — | 0.0000 |
| **D=64 Causal GQA** | Bean Experimental Triton (`absent`) | 3.480 | 9.87 | — | 0.65× | — | — | 0.0081 |
| **D=64 Causal GQA** | Bean Old Pattern-4 (`q_resident="smem"`) | 2.880 | 11.93 | 1.00× | 0.79× | 24 KiB | 125 / 0 B | 0.0081 |
| **D=64 Causal GQA** | **Bean New 6-Lever (`q_resident="reg"`, `BR64 BC64`, `lb(128,4)`)** | **2.240** | **15.34** | **1.29×** | **1.02×** | **24 KiB** | **128 / 0 B** | 0.0081 |
| **D=128 Causal GQA** | PyTorch SDPA (FlashAttention-2) | 4.500 | 15.27 | — | 1.00× | — | — | 0.0000 |
| **D=128 Causal GQA** | Bean Experimental Triton (`absent`) | 7.504 | 9.16 | — | 0.60× | — | — | 0.0088 |
| **D=128 Causal GQA** | Bean Old Pattern-4 (`q_resident="smem"`) | 8.218 | 8.36 | 1.00× | 0.55× | 24 KiB | 125 / 0 B | 0.0088 |
| **D=128 Causal GQA** | **Bean New 6-Lever (`q_resident="reg"`, `BR128 BC64`, `lb(256,1)`)** | **4.261** | **16.13** | **1.93×** | **1.06×** | **48 KiB** | **215 / 0 B** | 0.0088 |

- **Implemented generic levers:** (1) Register-resident `Q` (`_q_frag[D/16][4]`, zero `sQ` SMEM), (2) 3-slab cross-KV `cp.async` pipeline (`sK[2] + sV[1]`, 24 KiB for `D=64`, 48 KiB for `D=128`, 2 `__syncthreads()` per KV tile), (3) `BK = BD = head_dim_tile ∈ {64, 128}` specialisation with exact runtime `D > head_dim_tile` tail fallback, (4) `ldmatrix.x4` / `ldmatrix.x4.trans` + 2-slot ping-pong `u32 __kv[2][4]` register buffer, (5) tight in-place `S_acc` online-softmax + in-place `P` packing + hoisted uniform `_need_mask` + `LAZY_RESC` (`if (_m_new > _m_old)`) + `ex2.approx.ftz.f32(fmaf(s, s_mult, -m * s_mult))`, (6) `rev_causal` / `gqa_swizzle` CTA scheduling, warp-level active guard, `__launch_bounds__(threads, min_ctas)`, split unpredicated/predicated `cp.async`, and direct packed 32-bit `bf16x2`/`f16x2` output stores.
- **Verification & Sanitizer Status:** Physically validated on both **RTX 3090 (`sm_86`)** and **GTX 1070 Ti (`sm_61` shuffle-FMA fallback)** across `D=64`, `D=128`, irregular `73×109×37`, runtime `D > head_dim_tile`, negative/zero scales, fully masked rows, and FlexAttention `tanh`-softcap + sinks + sliding window; **12/12 Compute Sanitizer runs (`memcheck`, `racecheck`, `synccheck`, `initcheck`) passed with 0 errors and 0 hazards**; cross-compiled cleanly for **Ada `sm_89`** (`D=64`: 128 regs / 0 B spill; `D=128`: 0 B spill; physically untested on Ada/Blackwell). Under Lean 4 `strict_v1`, the new `q_resident="reg"` PTX primitives **fail closed** (`ok=False`) while legacy `per_kv`/`smem` verification remains intact.

---

**Legacy v0.3 Detail Reports Below:**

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

### 2.1 Large-Shape Numerical Validation vs PyTorch & Physical `>48 KiB` `.cuh` Bundle Launchers

Every large benchmark workload is audited element-by-element against PyTorch FP32 reference tensors via `build/bean_run_cuda` (16 KiB canary guard bands, NaN/unwritten check, 0 B spill gate):

| Large Workload (RTX 3090 `sm_86`) | Shape | Max Abs Error vs PyTorch | Tolerance | Regs / Spill |
|---|---|---:|---:|---:|
| `bf16_gemm_bf16` (`128×128, s3, swz4`) | `1024 × 1024 × 1024` | `3.906e-03` | `3.0e-02` | `95 / 0 B` |
| `f16_gemm_f16` (`128×128, s3, smem_vec`) | `1024 × 1024 × 1024` | `4.888e-04` | `5.0e-03` | `98 / 0 B` |
| `bf16_linear_gelu` (`128×128, s3`, exact `erf` GELU) | `1024 × 1024 × 1024` | `3.898e-03` | `3.0e-02` | `102 / 0 B` |
| `bf16_gemm_f32` Split-K (`split_k=4`, post-timing reset audit) | `256 × 256 × 16384` | `8.225e-06` | `5.0e-03` | `63 / 0 B` |
| `bf16_swiglu_mlp` (`64×128, s3`) | `1024 × 2048 × 2048` | `4.758e-04` | `5.0e-02` | `94 / 0 B` |
| `bf16_flce` (`tc_mma, native, s3`, `loss` & `lse`) | `BT=256, D=512, V=4096` | `9.537e-07` | `5.0e-03` | `62 / 0 B` |
| `gqa_flash_attn_bf16` (`tq64, dual TC`, `head_scale=1/sqrt(64)`, `causal=1`) | `B=2, H=16, Hkv=4, N=512, D=64` | `1.562e-02` | `3.0e-02` | `122 / 0 B` |

**Physical `>48 KiB` Exported `.cuh` Bundle Launchers (`export_cuh_bundle`):**
- **RTX 3090 (`sm_86`, `101,376 B` opt-in SMEM):** both **64 KiB (`65,536 B`)** and **96 KiB (`98,304 B`)** variants launch via `bean_dispatch_*` (`cudaFuncSetAttribute`) with `rc = 0` and `max_err = 0.0`.
- **GTX 1070 Ti (`sm_61`, `49,152 B` max SMEM):** both **64 KiB** and **96 KiB** variants are cleanly rejected before launch with `rc = 1` (hardware limit validated and error propagated).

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

## 4. Matched Steady-State Benchmarks on RTX 3090 (`sm_86`, L2-Flushed Median, 150 W Cap, `765 MHz`)

### 4.1 Dense BF16 & FP16 GEMM (`4096 × 4096 × 4096`, FP32 Accumulation)

| Workload & Implementation | Median (`ms`) | Effective TFLOPS | Speedup vs `v0.2` | Regs | Spill | Dynamic SMEM |
|---|---:|---:|---:|---:|---:|---:|
| **BF16** Bean `v0.2` (`16×16` TC) | 146.18 | 0.94 | 1.0× | 52 | 0 B | 4,096 B |
| **BF16** Bean `v0.3` (`64×64, s3, swz4`) | 15.63 | 8.79 | 9.4× | 56 | 0 B | 24,576 B |
| **BF16** Bean `v0.3` (`64×128, s3, swz4`) | 12.57 | 10.94 | 11.6× | 61 | 0 B | 36,864 B |
| **BF16** Bean `v0.3` (`128×64, s3, swz4`) | 14.39 | 9.55 | 10.2× | 61 | 0 B | 36,864 B |
| **BF16** Bean `v0.3` (`128×128, s3, swz4`) | 11.05 | 12.44 | 13.2× | 95 | 0 B | 49,152 B |
| **BF16** Bean `v0.3` (`128×128, s4, swz4`) | 10.49 | 13.11 | **13.9×** | 95 | 0 B | 65,536 B |
| **BF16** Bean `v0.3` (`128×128, s3, persistent`) | 12.28 | 11.20 | 11.9× | 100 | 0 B | 49,152 B |
| **BF16** PyTorch / cuBLAS (`F.linear`, 150 W steady state) | 6.55 | 20.99 | — | — | — | — |
| **FP16** Bean `v0.2` (`16×16` TC) | 145.69 | 0.94 | 1.0× | 52 | 0 B | 4,096 B |
| **FP16** Bean `v0.3` (`128×128, s3, swz4`) | 10.61 | 12.95 | 13.7× | 95 | 0 B | 49,152 B |
| **FP16** Bean `v0.3` (`128×128, s3, smem_vec`) | 10.49 | 13.11 | **13.9×** | 98 | 0 B | 81,920 B |
| **FP16** CuBeans bespoke `Sm80AmpereBackend` (`128×128, s3`) | 9.76 | 14.08 | — | 120 | 0 B | 49,152 B |
| **FP16** PyTorch / cuBLAS (`F.linear`, 150 W steady state) | 7.13 | 19.27 | — | — | — | — |

*All timings measured at matched 150 W steady-state clocks (`765 MHz`). Bean `v0.3` `128×128 s3 smem_vec` reaches **93.1%** of CuBeans's bespoke `Sm80AmpereBackend` (using 22 fewer registers) and **68.0%** of cuBLAS FP16.*

### 4.2 Split-K, Fused MLPs, FLCE & 4D GQA FlashAttention

| Workload & Implementation | Median (`ms`) | Effective TFLOPS | Speedup vs `v0.2` | Regs | Spill | Notes |
|---|---:|---:|---:|---:|---:|---|
| **BF16 Linear+Bias+Exact ERF-GELU (`4096³`)** Bean `v0.2` (`16×16`) | 146.60 | 0.94 | 1.0× | 52 | 0 B | — |
| **BF16 Linear+Bias+Exact ERF-GELU (`4096³`)** Bean `v0.3` (`128×128, s3`) | 10.93 | 12.58 | **13.4×** | 102 | 0 B | Fused epilogue, Lean 4 `strict_v1` certified |
| **BF16 Linear+Bias+Exact ERF-GELU (`4096³`)** PyTorch (`F.gelu(..., approximate="none")`) | 7.29 | 18.86 | — | — | — | Exact ERF semantics matched |
| **Split-K (`256×256×16384` BF16)** Bean `v0.3` `split_k=1` | 0.438 | 4.90 | 1.00× | 56 | 0 B | 16 CTAs |
| **Split-K (`256×256×16384` BF16)** Bean `v0.3` `split_k=2` | 0.218 | 9.85 | 2.01× | 63 | 0 B | Per-launch atomic reset + post-timing audit |
| **Split-K (`256×256×16384` BF16)** Bean `v0.3` `split_k=4` | 0.113 | 19.07 | **3.88×** | 63 | 0 B | 62.8% of cuBLAS (`0.071 ms`) |
| **BF16 Dual-Proj SwiGLU MLP (`2048×4096×4096`)** Bean `v0.3` (`64×128, s3`) | 13.10 | 10.49 | — | 94 | 0 B | **97.1% of PyTorch eager (`12.72 ms`)**, zero `[M,N]` intermediates |
| **BF16 FLCE (`BT=1024, D=1024, V=16384`)** Bean `v0.2` (FMA, s2) | 36.32 | 0.95 | 1.0× | 128 | 0 B | — |
| **BF16 FLCE (`BT=1024, D=1024, V=16384`)** Bean `v0.3` (TC, native, s3) | 11.13 | 3.09 | **3.26×** | 62 | 0 B | **0 MB `[BT,V]` logits materialised** (vs 67 MB PyTorch eager `5.28 ms`) |
| **4D BF16 GQA Causal FlashAttn (`B=4,H=16,Hkv=4,N=1024,D=64`, `scale=1/sqrt(64)`)** Bean `v0.2` (`tile_q=1`) | 78.55 | 0.11 | 1.0× | 40 | 0 B | Scalar query loop |
| **4D BF16 GQA Causal FlashAttn** Bean `v0.3` (`tile_q=32`, dual TC `QK^T`+`PV`) | 1.570 | 5.47 | **50.0×** | 122 | 0 B | 0 MB `[B,H,N,M]` scores |
| **4D BF16 GQA Causal FlashAttn** Bean `v0.3` (`tile_q=64`, dual TC `QK^T`+`PV`, `sP` SMEM) | 0.766 | 11.21 | **102.5×** | 122 | 0 B | Prior `sP` SMEM round-trip path |
| **4D BF16 GQA Causal FlashAttn (`absent`)** Bean `v0.3` (`tile_q=64, dual_tc, q_resident=smem, p_reuse=reg_frag, pipe_stages=2`) | **0.325** | **26.46** | **241.7×** | 120 | 0 B | **2.36× faster than `sP`-SMEM path**, 61.8% of PyTorch SDPA (`0.201 ms`, `42.80 TFLOPS`), Lean 4 `strict_v1` certified |
| **INT8 W8A8 GEMM (`4096³`, `m16n8k32.s32.s8.s8.s32`)** Bean `v0.3` (`128×128, BK=64, s3, swz4`) | **0.849** | **161.90 TOPS** | — | 95 | 0 B | 49,152 B dynamic SMEM, bit-exact (`0.0` error vs FP64 oracle), Lean 4 `strict_v1` certified |

### 4.3 Vectorised 1D Elementwise Kernels vs PyTorch Eager & `torch.compile` (`N = 8,388,608`, L2-Flushed, RTX 3090 `sm_86`)

Measured via `benchmarks/bench_v03_extensions.py` with matched out-of-place tensor signatures, steady-state GPU warmup, and L2-flushed CUDA event medians (`vec_width=4, elems_per_thread=2, grid_mode="grid_stride_sm"`). All 10 kernels achieve **0 B register spill**, **≤ 4.8e-7 max abs error** against PyTorch FP32 references, and **812.5–871.5 GB/s** (87–93% of RTX 3090's 936 GB/s physical GDDR6X peak), matching `torch.compile` at **0.97×–1.00×**:

| Kernel | Bean `v0.3` (`ms`) | Bean BW (`GB/s`) | Regs / Spill | PyTorch Eager (`ms`) | `torch.compile` (`ms`) | `torch.compile` BW (`GB/s`) | Bean vs `torch.compile` | Max Abs Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AdEMAMix** (5 in, 4 out) | 0.356 | 847.3 | 54 / 0 B | 4.890 | 0.356 | 847.4 | **1.00×** | `1.19e-07` |
| **AdamW** (4 in, 3 out) | 0.278 | 846.4 | 48 / 0 B | 3.517 | 0.275 | 852.7 | **0.99×** | `1.19e-07` |
| **Lion** (3 in, 2 out) | 0.200 | 840.1 | 34 / 0 B | 1.695 | 0.198 | 848.9 | **0.99×** | `5.96e-08` |
| **SGD** (3 in, 2 out) | 0.200 | 840.1 | 40 / 0 B | 0.990 | 0.198 | 848.9 | **0.99×** | `1.19e-07` |
| **Adagrad** (3 in, 2 out) | 0.201 | 835.9 | 40 / 0 B | 0.871 | 0.198 | 848.9 | **0.98×** | `1.19e-07` |
| **RMSProp** (3 in, 2 out) | 0.201 | 835.9 | 40 / 0 B | 2.348 | 0.198 | 848.9 | **0.98×** | `5.96e-08` |
| **DPO** (4 in, 1 out) | 0.195 | 862.1 | 36 / 0 B | 0.594 | 0.194 | 866.9 | **0.99×** | `0.00e+00` |
| **GRPO** (4 in, 1 out) | 0.193 | 871.5 | 38 / 0 B | 3.593 | 0.193 | 871.5 | **1.00×** | `4.77e-07` |
| **PPO** (3 in, 1 out) | 0.156 | 862.6 | 31 / 0 B | 1.070 | 0.155 | 868.0 | **0.99×** | `0.00e+00` |
| **FocalLoss** (2 in, 1 out) | 0.124 | 812.5 | 32 / 0 B | 2.254 | 0.120 | 840.2 | **0.97×** | `1.79e-07` |

### 4.4 Extended Compute Sanitizer & GTX 1070 Ti (`sm_61`) Physical Audit

All 5 extended v0.3 irregular-dimension kernels passed **15/15 Compute Sanitizer runs** (`memcheck`, `racecheck`, `synccheck` — 0 errors, 0 hazards, 0 warnings) on RTX 3090 (`sm_86`):
- `P1_gqa_absent_reg_frag` (`B=1,H=4,Hkv=2,N=37,M=53,D=64`, `dual_tc` + `reg_frag` + `ldmatrix.x2.trans`)
- `P2_embed_bwd_atomic` (`N=64,D=32,V=17`, indirect `clamp_idx` + `scatter_add`)
- `P3_w8a8_int8_tc` (`37×53×96`, INT8 `m16n8k32` TC MMA)
- `R2_flce_full_tc` (`BT=35,D=64,V=97`, BF16 TC FLCE with softcap, Z-loss, `ignore_index`, aux outputs)
- `R3_adamw_1d_vec4` (`N=1029`, `float4` + scalar tail + `grid_stride_sm`)

Physical GTX 1070 Ti (`sm_61`) portable-fallback differential verification (all 0 B register spill):
- `w8a8_gemm` (`37×53×64` portable FMA): `max_err = 0.0`, `57 regs / 0 B spill`
- `adamw_1d` (`N=1029`, `vec_width=4`): `max_err = 1.19e-07`, `47 regs / 0 B spill`
- `embed_bwd` (`N=32,D=16,V=10`, atomic `scatter_add`): `max_err = 4.77e-07`, `20 regs / 0 B spill`
- `gqa_flex_bf16` (`B=1,H=4,Hkv=2,N=19,M=23,D=32`, `reg_frag` shuffle-FMA fallback): `max_err = 1.95e-03`, `121 regs / 0 B spill`

---

## 5. Evolutionary Schedule-Space Diversity Audit (`sm_86`, 150 Random Samples)

Measured by `audit_schedule_diversity()` (`src/bean_evo_api.py`):

| Program | Pattern | Schema Dim | Auto-Pruned Inactive Knobs | Valid / 150 | Distinct Canonical `q` | Distinct KIR Fingerprints | Distinct Emitted Kernels |
|---|---|---:|---|---:|---:|---:|---:|
| `bf16_linear_gelu` | Pattern 3 (GEMM + epilogue) | 14 | `['p1.math_mode', 'c0.split_k']` | 144 / 150 | **138** | **138** | **138** (100% 1:1) |
| `bf16_gemm_f32` | Pattern 3 (Homogeneous GEMM) | 15 | `['p1.math_mode']` | 147 / 150 | **134** | **134** | **134** (100% 1:1) |
| `bf16_flce` | Pattern 2 (Contracting fold) | 12 | `[]` *(v0.2 `c0.mma_order` preserved)* | 150 / 150 | **149** | **147** | **147** (100% KIR→src) |
| `gqa_flash_attn_bf16` | Pattern 4 (4D GQA attention) | 8 | `[]` | 150 / 150 | **114** | **97** | **97** (100% KIR→src) |

## 6. Reproducing All Results

```bash
# Build Lean 4 core + verified libraries and CPU/CUDA runtimes:
make lean_core && make runtime

# Run all 7 formal verification, differential, extension, and regression test suites:
make test

# Run full GPU differential validation, large-shape PyTorch audit, >48 KiB .cuh bundle test,
# Compute Sanitizer (memcheck/racecheck/synccheck), matched RTX 3090 benchmarks, and diversity audit:
python3 benchmarks/bench_v03_perf.py
python3 benchmarks/bench_v03_extensions.py
```
