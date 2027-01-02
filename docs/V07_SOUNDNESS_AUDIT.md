# Bean v0.7 — Formal Soundness & Adversarial Audit

## 1. Independent Lean 4 Axiom & Source Hygiene Audit

- **Command:** `python3 scripts/ci_lean_axiom_audit.py`
- **Result:**
  - **42 Lean source files** under `lean/Bean/` (43 total `.lean` files including `Bean.lean`) — **0 `sorry`**, **0 `native_decide`**, **0 custom `axiom` declarations**.
  - **231/231 core theorems** verified via `#print axioms` to depend strictly on standard Lean 4 foundations: `['Classical.choice', 'Quot.sound', 'propext']`.
- **30 New v0.7 Machine-Checked Theorems:**
  - `Bean.Verified.AbstractCore` (6): `foldl_combine_shift`, `foldl_append_eq_combine`, `closure_specialize_sound`, `compose_assoc`, `option_match_some`, `option_match_none`.
  - `Bean.Verified.TensorND` (5): `linearIdx2D_lt_numel`, `linearIdx4D_lt_numel`, `transpose2D_involutive`, `gather_scatterAdd_adjoint`, `hasNoDuplicates_cons_not_mem`.
  - `Bean.Verified.StateScan` (7): `linearRec_id_left`, `linearRec_id_right`, `linearRec_assoc`, `linearRec_apply_compose`, `linearRec_parallel_eq_sequential`, `segCompose_assoc`, `forLoop_preserves_inv`.
  - `Bean.Verified.HigherOrderAD` (9): `dual_add_comm`, `dual_mul_comm`, `dual_mul_assoc`, `dual_cube_tangent`, `hd_sq_hessian`, `joinProv_exact_iff`, `surrogate_never_exact_left`, `ste_never_exact_left`, `surrogate_never_exact_right`.
  - `Bean.Verified.ReflectHygiene` (3): `wellStaged_ct_no_rt_var`, `hygienic_let_no_capture`, `boundedRewrite_idempotent_fixed`.

---

## 2. Adversarial Falsification Coverage (16/16 Categories Verified Fail-Closed)

Tested permanently in `tests/test_v07_m9_acceptance_and_adversarial.py` and milestone suites:

1. **Malformed genomes**: Invalid JSON, unsupported version, unknown gene kind rejected with `BeanCompileError`.
2. **Variable capture & staging violations**: Classic macro `let v = 99 in v + x` invoked with `x = v` hygienically renames macro binder; Stage-1 runtime `StagedValue` in Stage-0 unquote raises `StagingViolationError`.
3. **Invalid type substitutions & symbolic dims**: Type mismatch rejected by `unify_types`; missing/negative dims rejected by `eval_sym_expr` & `CpuKernelHandle`.
4. **Unsound algebraic laws**: Empirical law test rejects non-associative division monoid; `AlgebraicLaw(..., FORMALLY_PROVEN, proof_ref=None)` rejected fail-closed.
5. **Nontermination & resource exhaustion**: `bounded_recurse` rejects non-decreasing structural measures and depth overflow; `BeanMetaprogram` enforces `max_rounds` & `max_ast_nodes`.
6. **Incorrect transformations & stale certificates**: `bean_equiv.prove_equivalence` rejects inequivalent candidates (`x+1` vs `x+2`); tampered extension bundles & checkpoints rejected via SHA-256 verification.
7. **Invalid higher-order derivative construction**: Unsupported ops and out-of-range orders fail cleanly with `BeanCompileError`.
8. **Surrogate / STE / truncated BPTT provenance**: `assert_exact_certifiable()` raises `DerivativeProvenanceError` for STE, `stop_grad`, custom surrogates, and truncated BPTT; matches Lean theorem `surrogate_never_exact_left`.
9. **Repeated scatter indices & conflicting writes**: `nd_scatter_set(..., conflict_mode="reject_ambiguous")` rejects duplicates; deterministic mode tracks exact `winner_map` for backward routing.
10. **Loop-carried state corruption**: Persistent arena snapshots enforce SHA-256 checksum & dimension match before restoration.
11. **Cross-instance state leakage**: `ComputationalMachine.clone()` verified completely isolated across `step()` mutations.
12. **Invalid checkpoint restoration**: Tampering with `evals_used` or `step_index` in JSON checkpoint raises `MachineStateError`.
13. **CUDA Graph capture on dynamic control**: Static StateFlow compiler and CUDA Graph handle reject host-evaluated `WhileLoopNode`/`CondNode` fail-closed.
14. **Batched VM interference**: Multi-candidate batched evaluations verified identical to solo single-candidate runs.
15. **Backend semantic divergence**: `TargetRegistry.check_lowering_legality` rejects atomic `f32` scatter-add on WebGPU/Metal rather than silently dropping atomicity.
16. **ABI mismatch & launch overflow**: Buffer length mismatches raise `CpuExecutionError`; 64-bit arithmetic overflows, divide-by-zero, CUDA `grid.z > 65535`, and Python code injection attempts in launch expressions raise `LaunchResolutionError` (zero `eval()`).

---

## 3. Trusted Computing Base (TCB) & Remaining Limitations

- **Trusted Computing Base**: Lean 4 kernel (`v4.36.0`), `lean/Bean/Verified/*.lean` specification files, Python AST-to-Lean serializer (`bean_equiv.py`, `bean_cost.py`), and authoritative Lean replay mode (`bean_incremental.py`).
- **Explicitly Outside TCB**: User extensions (`bean_ext.py`), metaprograms (`bean_reflect.py`), self-hosted compiler kernels (`bean_selfhost.py`), and bootstrap stages (`bean_bootstrap.py`) — NONE of these can grant formal verification status without independent Lean 4 checking.
- **Documented Limitations**:
  - Floating-point reassociation for parallel `LinearRec` scans and algebraic factoring (`a*c + b*c -> (a+b)*c`) is certified under `real_algebraic` / `FP_REASSOC_BOUNDED` semantics, NOT bitwise IEEE-754 identity.
  - Self-hosting currently covers 4 core compiler kernels (`lexer`, `cost_analyzer`, `const_fold`, `ad_eval`) plus pure `BeanMetaprogram` passes; full standalone self-hosted parsing and native machine-code emission still depend on the Stage-0 Python driver and `g++`/`nvcc`.
  - Metal MSL and WebGPU WGSL emitters are emission foundations for 1D elementwise kernels; physical Apple Silicon / browser WebGPU execution is not validated in Linux CI.
