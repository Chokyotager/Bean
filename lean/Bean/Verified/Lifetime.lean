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

/-- Check that every binding ID in `env` is unique (prevents `findBinding` shadowing). -/
def checkUniqueIds : List BindingSpec → Bool
  | [] => true
  | b :: rest => !(rest.any (fun r => r.id == b.id)) && checkUniqueIds rest

/-- Check topological acyclicity: every dependency of `b` must appear strictly earlier in `prefixEnv`. -/
def checkTopoPrefix : List BindingSpec → List BindingSpec → Bool
  | _, [] => true
  | pref, b :: rest =>
      b.deps.all (fun d => (findBinding d pref).isSome) &&
      checkTopoPrefix (b :: pref) rest

def checkTopologicalAcyclic (env : List BindingSpec) : Bool :=
  checkTopoPrefix [] env

/-- Check that no two `readWrite` bindings share the same positive `aliasGroup > 0`. -/
def checkNoAliasWriteConflict : List BindingSpec → Bool
  | [] => true
  | b :: rest =>
      let okHead :=
        if b.perm == LifetimePerm.readWrite && b.aliasGroup > 0 then
          !(rest.any (fun r => r.perm == LifetimePerm.readWrite && r.aliasGroup == b.aliasGroup))
        else
          true
      okHead && checkNoAliasWriteConflict rest

/-- Check that every dependency of `b` exists in `env` and outlives `b.scope`. -/
def checkDepsOutlive (b : BindingSpec) (env : List BindingSpec) : Bool :=
  b.deps.all (fun d =>
    match findBinding d env with
    | some db => scopeOutlives db.scope b.scope
    | none    => false)

/-- Check that a list of bindings has unique IDs, topological acyclicity, no conflicting
    mutable alias groups, legal permissions, and valid outliving dependencies. -/
def checkLifetimeGraph (env : List BindingSpec) : Bool :=
  checkUniqueIds env &&
  checkTopologicalAcyclic env &&
  checkNoAliasWriteConflict env &&
  env.all (fun b => checkPermLegal b && checkDepsOutlive b env)

/-- Reverse-topological reachability check: given a topologically ordered `env`, collect
    all binding IDs that are safe to depend on when hoisting to `target` (outlives `target`,
    non-mutable, and all of its own dependencies are also in the safe set!).
    Pure structural recursion on `env` (kernel-reducible under `by decide`, zero fuel). -/
def safeHoistIds (target : LifetimeScope) : List BindingSpec → List Nat → List Nat
  | [], safe => safe
  | b :: rest, safe =>
      let bSafe :=
        scopeOutlives b.scope target &&
        (b.perm != LifetimePerm.readWrite) &&
        b.deps.all (fun d => safe.contains d)
      let safe' := if bSafe then b.id :: safe else safe
      safeHoistIds target rest safe'

/-- Check that hoisting binding `b` to a longer-lived `target` scope is legal:
    1. `env` passes `checkLifetimeGraph` (unique IDs, acyclic, no alias write conflict, legal perms),
    2. `b` exists in `env` with matching spec,
    3. `b` is pure and `target` outlives `b.scope`,
    4. every direct AND transitive dependency of `b` outlives `target` and is non-mutable! -/
def checkHoistLegal (b : BindingSpec) (target : LifetimeScope) (env : List BindingSpec) : Bool :=
  checkLifetimeGraph env &&
  (findBinding b.id env == some b) &&
  b.isPure &&
  scopeOutlives target b.scope &&
  let safe := safeHoistIds target env []
  b.deps.all (fun d =>
    safe.contains d &&
    match findBinding d env with
    | some db => scopeOutlives db.scope target && (db.perm != LifetimePerm.readWrite)
    | none    => false)

theorem checkLifetimeGraph_sound (env : List BindingSpec)
    (h : checkLifetimeGraph env = true) :
    checkUniqueIds env = true ∧
    checkTopologicalAcyclic env = true ∧
    checkNoAliasWriteConflict env = true ∧
    ∀ b ∈ env, checkPermLegal b = true ∧ checkDepsOutlive b env = true := by
  simp only [checkLifetimeGraph, Bool.and_eq_true, List.all_eq_true] at h
  refine ⟨h.1.1.1, h.1.1.2, h.1.2, ?_⟩
  intro b hb
  exact h.2 b hb

theorem checkHoistLegal_sound (b : BindingSpec) (target : LifetimeScope) (env : List BindingSpec)
    (h : checkHoistLegal b target env = true) :
    checkLifetimeGraph env = true ∧
    findBinding b.id env = some b ∧
    b.isPure = true ∧
    scopeRank target ≤ scopeRank b.scope ∧
    ∀ d ∈ b.deps, ∃ db, findBinding d env = some db ∧
      scopeRank db.scope ≤ scopeRank target ∧ db.perm ≠ LifetimePerm.readWrite := by
  simp only [checkHoistLegal, Bool.and_eq_true, scopeOutlives_iff, List.all_eq_true, beq_iff_eq] at h
  refine ⟨h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, ?_⟩
  intro d hd
  have hdep := (h.2 d hd).2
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
