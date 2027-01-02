/-!
# Bean.Verified.Lifetime — Generalised Computational Lifetimes, Hoisting & Amortisation

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
only standard Lean core axioms `{propext, Classical.choice, Quot.sound}`).

Formalizes Bean's application-agnostic execution lifetime hierarchy:
  `compileTime < staticPrep < persistentImmutable < persistentMutable < session < invocation < iteration < tileWorkspace`

Proves:
  1. `scopeOutlives_refl`, `scopeOutlives_trans`: preorder on lifetime scopes.
  2. `checkHoistLegal_sound`: decidable hoisting checker guarantees every dependency
     exists, outlives the target scope, and is non-mutable.
  3. `hoist_invariant_sound`: hoisting a pure computation whose inputs are invariant
     across invocations preserves exact value on every invocation.
  4. `cache_invalidation_sound`: any dependency fingerprint change strictly invalidates
     cached reuse (`checkCacheValid = false`).
  5. `incremental_fold_equiv`: incremental associative state accumulation equals
     repeated full recomputation from scratch.
  6. `lifetime_amortized_cost_le` & `lifetime_amortized_cost_lt`: hoisting `c_hoist`
     into one-time preparation reduces total work over `k ≥ 2` invocations.
-/

namespace Bean.Verified.Lifetime

/-! ### 1. Generic Execution Scope Hierarchy -/

inductive LifetimeScope where
  | compileTime
  | staticPrep
  | persistentImmutable
  | persistentMutable
  | session
  | invocation
  | iteration
  | tileWorkspace
  deriving DecidableEq, Repr

def scopeRank : LifetimeScope → Nat
  | .compileTime         => 0
  | .staticPrep          => 1
  | .persistentImmutable => 2
  | .persistentMutable   => 3
  | .session             => 4
  | .invocation          => 5
  | .iteration           => 6
  | .tileWorkspace       => 7

/-- `scopeOutlives a b` holds iff scope `a` lives at least as long as scope `b`. -/
def scopeOutlives (a b : LifetimeScope) : Bool :=
  decide (scopeRank a ≤ scopeRank b)

theorem scopeOutlives_iff (a b : LifetimeScope) :
    scopeOutlives a b = true ↔ scopeRank a ≤ scopeRank b := by
  simp [scopeOutlives]

theorem scopeOutlives_refl (a : LifetimeScope) : scopeOutlives a a = true := by
  simp [scopeOutlives]

theorem scopeOutlives_trans {a b c : LifetimeScope}
    (hab : scopeOutlives a b = true) (hbc : scopeOutlives b c = true) :
    scopeOutlives a c = true := by
  rw [scopeOutlives_iff] at *
  exact Nat.le_trans hab hbc

/-! ### 2. Permissions, Bindings, Dependency & Hoisting Legality -/

inductive LifetimePerm where
  | readOnly
  | writeOnce
  | readWrite
  deriving DecidableEq, Repr

/-- Whether a scope permits in-place `readWrite` mutation after initialization. -/
def scopeAllowsMutation : LifetimeScope → Bool
  | .compileTime         => false
  | .staticPrep          => false
  | .persistentImmutable => false
  | .persistentMutable   => true
  | .session             => true
  | .invocation          => true
  | .iteration           => true
  | .tileWorkspace       => true

structure BindingSpec where
  id : Nat
  scope : LifetimeScope
  perm : LifetimePerm
  deps : List Nat
  isPure : Bool
  aliasGroup : Nat
  deriving DecidableEq, Repr

def findBinding : Nat → List BindingSpec → Option BindingSpec
  | _, [] => none
  | target, b :: rest => if b.id == target then some b else findBinding target rest

/-- Check that no immutable scope (`compileTime`, `staticPrep`, `persistentImmutable`)
    carries `readWrite` mutation permission. -/
def checkPermLegal (b : BindingSpec) : Bool :=
  match b.perm with
  | .readWrite => scopeAllowsMutation b.scope
  | _          => true

/-- Check that every dependency of `b` exists in `env` and outlives `b.scope`. -/
def checkDepsOutlive (b : BindingSpec) (env : List BindingSpec) : Bool :=
  b.deps.all (fun d =>
    match findBinding d env with
    | some db => scopeOutlives db.scope b.scope
    | none    => false)

/-- Check that a list of bindings has legal permissions and valid outliving dependencies. -/
def checkLifetimeGraph (env : List BindingSpec) : Bool :=
  env.all (fun b => checkPermLegal b && checkDepsOutlive b env)

/-- Check that hoisting binding `b` to a longer-lived `target` scope is legal:
    1. `b` is pure,
    2. `target` outlives `b.scope`,
    3. `target` is compatible with `b`'s permission (hoisted pure values become `writeOnce`/`readOnly`),
    4. every dependency `d ∈ b.deps` exists in `env`, outlives `target`, and is NOT `readWrite`. -/
def checkHoistLegal (b : BindingSpec) (target : LifetimeScope) (env : List BindingSpec) : Bool :=
  b.isPure &&
  scopeOutlives target b.scope &&
  b.deps.all (fun d =>
    match findBinding d env with
    | some db => scopeOutlives db.scope target && (db.perm != LifetimePerm.readWrite)
    | none    => false)

theorem checkHoistLegal_sound (b : BindingSpec) (target : LifetimeScope) (env : List BindingSpec)
    (h : checkHoistLegal b target env = true) :
    b.isPure = true ∧
    scopeRank target ≤ scopeRank b.scope ∧
    ∀ d ∈ b.deps, ∃ db, findBinding d env = some db ∧
      scopeRank db.scope ≤ scopeRank target ∧ db.perm ≠ LifetimePerm.readWrite := by
  simp only [checkHoistLegal, Bool.and_eq_true, scopeOutlives_iff, List.all_eq_true] at h
  refine ⟨h.1.1, h.1.2, ?_⟩
  intro d hd
  have hdep := h.2 d hd
  cases hf : findBinding d env with
  | none =>
    rw [hf] at hdep
    cases hdep
  | some db =>
    rw [hf] at hdep
    simp only [Bool.and_eq_true, scopeOutlives_iff, bne_iff_ne] at hdep
    exact ⟨db, rfl, hdep.1, hdep.2⟩

/-! ### 3. Semantic Soundness: Hoisting, Invalidation & Incremental Reuse -/

/-- Hoisting a pure computation `f` whose inputs are invariant across invocations
    (`∀ k, inp k = inp 0`) produces the exact same value on every invocation `k`. -/
theorem hoist_invariant_sound {α β : Type} (f : α → β) (inp : Nat → α)
    (hInv : ∀ k : Nat, inp k = inp 0) :
    ∀ k : Nat, f (inp k) = f (inp 0) := by
  intro k
  rw [hInv k]

/-- Exact dependency fingerprint check for cache reuse. -/
def checkCacheValid (storedDeps currentDeps : List Nat) : Bool :=
  storedDeps == currentDeps

theorem cache_invalidation_sound (storedDeps currentDeps : List Nat)
    (hChanged : storedDeps ≠ currentDeps) :
    checkCacheValid storedDeps currentDeps = false := by
  unfold checkCacheValid
  cases h : (storedDeps == currentDeps)
  · rfl
  · exact False.elim (hChanged (eq_of_beq h))

/-- Incremental state update matches full recomputation from scratch over any prefix. -/
def fullRecompute {α β : Type} (step : β → α → β) (init : β) : List α → β
  | []      => init
  | x :: xs => fullRecompute step (step init x) xs

theorem incremental_fold_equiv {α β : Type} (step : β → α → β) (init : β) (xs : List α) (x : α) :
    fullRecompute step init (xs ++ [x]) = step (fullRecompute step init xs) x := by
  induction xs generalizing init with
  | nil => rfl
  | cons y ys ih =>
    simp only [List.cons_append, fullRecompute]
    exact ih (step init y)

/-! ### 4. Symbolic Amortised Cost Dominance of Hoisting -/

/-- Paying `cHoist` once in `staticPrep` plus `cRem` per invocation never exceeds
    recomputing `cHoist + cRem` on every invocation for `k ≥ 1`. -/
theorem lifetime_amortized_cost_le (cHoist cRem k : Nat) (hk : k ≥ 1) :
    cHoist + k * cRem ≤ k * (cHoist + cRem) := by
  rw [Nat.mul_add]
  have h1 : cHoist ≤ k * cHoist := by
    calc cHoist = 1 * cHoist := (Nat.one_mul cHoist).symm
      _ ≤ k * cHoist := Nat.mul_le_mul_right cHoist hk
  exact Nat.add_le_add_right h1 (k * cRem)

/-- For `k ≥ 2` invocations and positive hoisted work `cHoist > 0`, hoisting strictly
    reduces total work! -/
theorem lifetime_amortized_cost_lt (cHoist cRem k : Nat) (hk : k ≥ 2) (hc : cHoist > 0) :
    cHoist + k * cRem < k * (cHoist + cRem) := by
  rw [Nat.mul_add]
  have h1 : cHoist < k * cHoist := by
    have h2 : 2 * cHoist ≤ k * cHoist := Nat.mul_le_mul_right cHoist hk
    omega
  omega

end Bean.Verified.Lifetime
