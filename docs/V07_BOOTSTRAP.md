# Bean v0.7 — Self-Hosting & Reproducible Bootstrap Guide

## 1. Self-Hosted Compiler Kernels (`src/bean_selfhost.py`)

Four core compiler components are implemented directly as real, executable `.bean` programs compiled and run natively by Bean itself:

1. **`selfhost_lexer` (`SELFHOST_LEXER_BEAN`)** — Parallel ASCII byte-stream classifier emitting token class (`TokKind: i32[L]`) and token-start boundary flags (`TokStart: i32[L]`) for identifiers, digits, operators, delimiters, and whitespace.
2. **`selfhost_cost_analyzer` (`SELFHOST_COST_BEAN`)** — Native `tile_fold ... using Sum` pass over flat-arena AST opcode tables computing exact arithmetic and memory operation counts.
3. **`selfhost_const_fold` (`SELFHOST_CONST_FOLD_BEAN`)** — Iterative flat-arena AST constant folding and algebraic identity elimination (`c1+c2`, `c1-c2`, `c1*c2`, `-c`, `x*0`, `x+0`, `x*1`) preserving source-symbol provenance (`OutSrc`).
4. **`selfhost_ad_eval` (`SELFHOST_AD_EVAL_BEAN`)** — Topological forward-mode dual-number AD propagator computing exact `(OutPrimal, OutTangent)` pairs over flat-arena ASTs (`+`, `-`, `*`, `-x`, `exp`).

All four `.bean` kernels are compiled to native C++ shared libraries via `bean_exec.compile(..., target="cpu")` and differentially verified against host compiler outputs, diagnostics, and invalid-program rejections.

---

## 2. Four-Stage Reproducible Bootstrap (`src/bean_bootstrap.py`)

```
Stage 0 (Trusted Host Python Compiler)
   │  compiles 4 selfhost_*.bean kernels
   ▼
Stage 1 (SelfHostedCompiler boot_s1)
   │  tokenizes (via compiled selfhost_lexer) & compiles all 4 selfhost_*.bean kernels
   ▼
Stage 2 (SelfHostedCompiler boot_s2)
   │  independently tokenizes & rebuilds all 4 selfhost_*.bean kernels
   ▼
Stage 3 (SelfHostedCompiler boot_s3)
   │
   └──► FIXED-POINT CHECK: Byte-identical C++ emission, token counts, canonical ASTs,
        and bundle SHA-256 between Stage 2 and Stage 3!
```

### Verified Fixed-Point Evidence
- **Command:** `python3 tests/test_v07_m4_m5_selfhost_bootstrap.py`
- **Result:** `stage1_eq_stage2_byte_identical = True`, `stage2_eq_stage3_byte_identical = True`
- **Deterministic Bundle SHA-256:** `838be66013b7305f...`
- **Measured Bootstrap Wall Time:** `2,269 ms` (chained Stage 1→2→3 emitted-C++ `.so` compilation & execution)

---

## 3. Explicit Remaining Host Dependencies & Trust Boundary

1. **Remaining Host Dependencies (Honest Accounting):**
   - Python 3.9+ host driver & recursive-descent `.bean` parser/typechecker seed (Stage 0).
   - System C++17 native compiler (`g++` / `clang++`) for final machine-code `.so` emission (and `nvcc`/NVRTC for GPU PTX/CUBIN).
2. **Independent Verification Trust Boundary:**
   - The Lean 4 kernel (`lean/Bean/**/*.lean`) and axiom audit (`scripts/ci_lean_axiom_audit.py`) remain **strictly outside** the evolvable self-hosting and bootstrap trust boundary. No self-hosted stage or user extension can alter Lean proof rules or authoritative verification replay.
