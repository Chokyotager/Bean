# Bean v0.7 — Capability Matrix

Classification legend:
- **COMPLETE**: Implemented, integrated, tested end-to-end (including negative/adversarial tests).
- **PARTIAL**: Sound, useful subset implemented with explicit unsupported fail-closed boundaries.
- **UNSUPPORTED**: Not implemented; fails closed cleanly.
- **N/A**: Not applicable to this layer.
- **EXP-UNVERIFIED**: Code emission or contract exists, but physical hardware execution is not tested on this host/CI.

| Feature / Milestone | Source / AST | Parse & Typecheck | Genome (v1/v2/v3) | Mutate & Crossover | Reflection / Meta | Interpreter | CPU Lower & Exec | GPU Lower & Exec | Auto-Diff | Lean 4 Verification | Serialization | Public API & CLI | Physical HW Validated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **v0.6 Frozen Corpus (M0)** | COMPLETE | COMPLETE | COMPLETE (v1/v2) | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE (CUDA) | COMPLETE (1st) | COMPLETE (201 thm) | COMPLETE | COMPLETE | COMPLETE (RTX 3050) |
| **Safe Module Hashing (`bean_meta`, M0)** | N/A | N/A | N/A | N/A | PARTIAL | N/A | COMPLETE | N/A | N/A | N/A | COMPLETE | COMPLETE | COMPLETE (CPU) |
| **Structured `LaunchMeta` (`bean_launch`, M7.1)** | COMPLETE | COMPLETE | N/A | N/A | COMPLETE | COMPLETE | COMPLETE | COMPLETE (CUDA) | N/A | PARTIAL | COMPLETE | COMPLETE | COMPLETE (RTX 3050) |
| **Native CPU Runner (`bean_cpu_runner`, M7.1)** | COMPLETE | COMPLETE | COMPLETE | N/A | N/A | COMPLETE | COMPLETE | N/A | N/A | N/A | COMPLETE (cache) | COMPLETE | COMPLETE (x86_64) |
| **Unified Execution (`bean_exec`, M7.1)** | COMPLETE | COMPLETE | COMPLETE | N/A | N/A | COMPLETE | COMPLETE | COMPLETE (CUDA) | N/A | N/A | COMPLETE | COMPLETE | COMPLETE (CPU+RTX 3050) |
| **Functional / Type / Algebraic Abstraction (`bean_abstract`, M1)** | PARTIAL (Python AST + monomorph) | COMPLETE | COMPLETE (v3) | COMPLETE (v3) | COMPLETE | COMPLETE | COMPLETE (monomorph) | COMPLETE (monomorph) | PARTIAL | COMPLETE (`AbstractCore`) | COMPLETE (v3 JSON) | COMPLETE | COMPLETE (CPU) |
| **N-D Einsum & Indexing (`bean_tensor`, M1.1)** | COMPLETE (lowered) | COMPLETE | COMPLETE (v3) | COMPLETE (v3) | COMPLETE | COMPLETE | COMPLETE | COMPLETE (4D CUDA) | COMPLETE (VJP+FD) | COMPLETE (`TensorND`) | COMPLETE (v3 JSON) | COMPLETE | COMPLETE (CPU+RTX 3050) |
| **Stateful Loops & CUDA Graphs (`bean_stateflow`, M1.2)** | COMPLETE (graph IR) | COMPLETE | COMPLETE (v3) | PARTIAL | PARTIAL | COMPLETE | COMPLETE (1-call `.so`) | COMPLETE (CUDA Graph) | PARTIAL (BPTT) | COMPLETE (`StateScan`) | COMPLETE (snapshots) | COMPLETE | COMPLETE (CPU+RTX 3050) |
| **Associative `LinearRec` Scans (`bean_stateflow`, M1.2)** | COMPLETE (`scan_fold`) | COMPLETE | COMPLETE (v3) | COMPLETE | PARTIAL | COMPLETE | COMPLETE | COMPLETE | COMPLETE (BPTT/trunc) | COMPLETE (`StateScan`) | COMPLETE | COMPLETE | COMPLETE (CPU+CUDA) |
| **Composable Higher-Order AD (`bean_ad`, M1.3)** | COMPLETE (`BeanProgram`) | COMPLETE | COMPLETE (v3) | COMPLETE (v3) | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE (JVP/VJP/HVP/3rd) | COMPLETE (`HigherOrderAD`) | COMPLETE | COMPLETE | COMPLETE (CPU+PyTorch) |
| **Typed Reflection & Hygienic Macros (`bean_reflect`, M2)** | COMPLETE | COMPLETE | COMPLETE (v3) | COMPLETE | COMPLETE | COMPLETE | COMPLETE (post-splice) | COMPLETE (post-splice) | PARTIAL | COMPLETE (`ReflectHygiene`) | COMPLETE (JSON) | COMPLETE | COMPLETE (CPU+Lean) |
| **Compiler Extensibility (`bean_ext`, M3)** | COMPLETE | COMPLETE | COMPLETE (v3) | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE (`CustomDiffRule`) | COMPLETE (via `bean_equiv`) | COMPLETE (bundle SHA) | COMPLETE | COMPLETE (CPU+Lean) |
| **Self-Hosted Bean Compiler Kernels (`bean_selfhost`, M4)** | COMPLETE (4 `.bean` kernels) | COMPLETE | COMPLETE | PARTIAL | COMPLETE | COMPLETE | COMPLETE (native `.so`) | PARTIAL | COMPLETE (dual kernel) | PARTIAL (outside TCB) | COMPLETE | COMPLETE | COMPLETE (CPU) |
| **4-Stage Reproducible Bootstrap (`bean_bootstrap`, M5)** | COMPLETE | COMPLETE | N/A | N/A | COMPLETE | N/A | COMPLETE (Stage 0-3) | N/A | N/A | OUTSIDE TCB | COMPLETE (SHA-256) | COMPLETE | COMPLETE (byte-identical) |
| **Target Contracts & Future Backends (`bean_targets`, M7)** | COMPLETE | COMPLETE | N/A | N/A | COMPLETE | COMPLETE | COMPLETE | COMPLETE (CUDA), EXP-UNVERIFIED (ROCm/Metal/WebGPU) | N/A | N/A | COMPLETE | COMPLETE | CPU+CUDA; Metal/WebGPU emit only |
| **Persistent Machines (`bean_machines`, M7.2)** | COMPLETE | COMPLETE | N/A | N/A | N/A | COMPLETE | COMPLETE | N/A | N/A | N/A | COMPLETE (SHA-256 ckpt) | COMPLETE | COMPLETE (CPU) |
| **Batched GPU VM (`bean_cuda_vm`, M7.2)** | COMPLETE | COMPLETE | COMPLETE (v1 alg) | COMPLETE | N/A | COMPLETE (CPU fallback) | COMPLETE (fallback) | COMPLETE (1-launch CUDA) | N/A | COMPLETE (v0.3-v0.6) | COMPLETE | COMPLETE | COMPLETE (RTX 3050, 35k cands/s) |
| **Universal Genome v3 (`bean_genome_v3`, M8)** | COMPLETE | COMPLETE | COMPLETE (v3) | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE (decoded) | COMPLETE (lossless JSON) | COMPLETE | COMPLETE (CPU) |
