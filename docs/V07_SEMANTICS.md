# Bean v0.7 — Formal Semantics Specification

> **Version:** `bean_semantics_v0.7`  
> **Lean 4 Audit Baseline:** 42 Lean source files under `lean/Bean/` (43 total `.lean` files), **231/231** core theorems audited — **0 `sorry`**, **0 `native_decide`**, standard axioms (`propext`, `Classical.choice`, `Quot.sound`) only.

---

## 1. Layered Semantic Architecture

Bean v0.7 defines explicit operational and mathematical semantics across five orthogonal layers:

1. **Functional & Algebraic Core (`bean_abstract.py`, `Bean.Verified.AbstractCore`)**
   - Closures carry an explicit immutable capture environment `Closure Env Arg Ret`. Static specialization & closure conversion preserve exact extensional semantics (`closure_specialize_sound`).
   - Algebraic structures (`SemigroupSpec`, `MonoidSpec`, `GroupSpec`, `SemiringSpec`, `RingSpec`, `VectorSpaceSpec`) attach an explicit `LawStatus` (`DECLARED`, `ASSUMED`, `EMPIRICALLY_TESTED`, `FORMALLY_PROVEN`) to every law. `FORMALLY_PROVEN` fails closed without a Lean theorem reference.
   - Divide-and-conquer parallel reductions equal sequential left-folds for any `LawfulMonoid` (`foldl_append_eq_combine`).

2. **Generalised N-D Tensor Algebra (`bean_tensor.py`, `Bean.Verified.TensorND`)**
   - Row-major `LayoutContract` coordinates strictly satisfy `linear_index < numel` (`linearIdx2D_lt_numel`, `linearIdx4D_lt_numel`), and transpose is involutive (`transpose2D_involutive`).
   - Arbitrary-rank `einsum` semantics support free, batch, multiple contracted axes, singleton broadcasting, diagonals, traces, and empty tensors (`0.0` over empty contracted axes).
   - N-D `gather` and `scatter_add` are exact linear adjoints over arbitrary repeated indices (`gather_scatterAdd_adjoint`: $\langle \mathrm{gather}(T, I), dY \rangle = \langle T, \mathrm{scatter\_add}(I, dY) \rangle$).
   - `scatter_set` defaults to `conflict_mode="reject_ambiguous"` (checked via `hasNoDuplicates`) and otherwise requires explicit deterministic last-write-wins ordering with `winner_map` backward routing.

3. **Stateful Loops, Recurrences & Associative Scans (`bean_stateflow.py`, `Bean.Verified.StateScan`)**
   - Arbitrary `SequentialRecurrenceSpec` is NEVER inferred to be associative.
   - First-class affine `LinearRec` (`(a1, b1) ∘ (a2, b2) = (a2*a1, a2*b1 + b2)`) is proven associative (`linearRec_assoc`), unital (`linearRec_id_left`, `linearRec_id_right`), and equivalent to sequential recurrence (`linearRec_parallel_eq_sequential`) over exact rings, with explicit `fp_contract` (`FP_REASSOC_BOUNDED`) for floating-point execution.
   - Segmented scan lifting preserves associativity for ANY associative base operator (`segCompose_assoc`).
   - Bounded `for` loops preserve inductive invariants (`forLoop_preserves_inv`).

4. **Composable Higher-Order AD & Provenance (`bean_ad.py`, `Bean.Verified.HigherOrderAD`)**
   - Forward-mode `jvp`, reverse-mode `vjp`, forward-over-reverse `hvp`, reverse-over-reverse `grad_of_grad`, reverse-over-forward, and `nth_order_jvp` are closed over `BeanProgram`.
   - Dual-number ring laws (`dual_mul_assoc`, `dual_cube_tangent`) and 2nd-order Hyper-Dual HVP symmetry (`hd_sq_hessian`) are machine-checked in Lean 4.
   - Derivative provenance forms a strict lattice (`EXACT`, `SUBGRADIENT`, `STRAIGHT_THROUGH`, `SURROGATE`, `STOCHASTIC_ESTIMATOR`) proven non-upgradable (`joinProv_exact_iff`, `surrogate_never_exact_left`, `ste_never_exact_left`).

5. **Two-Stage Reflection, Hygiene & Extensions (`bean_reflect.py`, `bean_ext.py`, `Bean.Verified.ReflectHygiene`)**
   - Explicit phase separation (`StageLevel.COMPILE_TIME` vs `StageLevel.RUNTIME`): well-staged Stage-0 terms cannot reference runtime variables (`wellStaged_ct_no_rt_var`).
   - Hygienic macros alpha-rename macro-introduced binders prior to argument substitution, preventing variable capture (`hygienic_let_no_capture`).
   - Bounded rewrite passes terminate in $\le \text{fuel}$ steps (`boundedRewrite_idempotent_fixed`).

---

## 2. Explicit Coverage & Trust Boundary Matrix

| Semantic Fragment | Machine-Checked (Lean 4) | Conditional / Numeric Assumptions | Unsupported / Fail-Closed |
|---|---|---|---|
| Lawful monoid split/fold & closure specialization | `AbstractCore.lean` (6 theorems) | FP reassociation declared via `fp_contract` | Unproven `FORMALLY_PROVEN` claims rejected |
| N-D layout bounds, transpose, gather/scatter-add adjoint | `TensorND.lean` (5 theorems) | Atomic f32 GPU reduction nondeterminism | Ambiguous duplicate `scatter_set` rejected |
| Affine `LinearRec` associativity, segmented scan, loop invariants | `StateScan.lean` (7 theorems) | Exact ring vs `f32` rounding bound | Arbitrary nonlinear recurrences never auto-scanned |
| Dual/Hyper-Dual AD & provenance non-upgradability | `HigherOrderAD.lean` (9 theorems) | Transcendental `f32` ULP rounding | Surrogate/STE/truncated BPTT rejected as `EXACT` |
| Staging phase separation & hygienic non-capture | `ReflectHygiene.lean` (3 theorems) | Fuel-bounded rewrite expansion | Runtime values in Stage-0 holes rejected |
| Cross-program equivalence, cost, approx, lifetimes, stochastic | v0.6 Lean modules (201 theorems) | Authoritative Lean replay on disk cache | Unverified extensions never gain proof via registration |

> **Important Distinction:** Generic Lean theorems (`AbstractCore`, `TensorND`, `StateScan`, `HigherOrderAD`, `ReflectHygiene`) establish mathematical soundness of the language core and combinators; per-program concrete equivalence and cost reductions are independently certified per program instance via `bean_equiv.prove_equivalence` and `bean_cost.certify_cost_reduction_lean`.
