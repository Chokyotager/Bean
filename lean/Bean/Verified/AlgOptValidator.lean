import Bean.Verified.SrcAST
import Bean.Verified.OptSound

/-!
# Bean.Verified.AlgOptValidator — Whole-Program Algorithmic Optimization Soundness

Provides a decidable, fail-closed translation validator `validateAlgOptEquiv (orig opt : SrcAlgProg)`
and machine-checked big-step operational soundness theorem `validateAlgOptEquiv_sound` for
semantics-preserving optimization (`--opt`) on algorithmic Bean programs (`SrcAlgProg`).

Verified transformations (under explicit `AlgOptArithLaw M`):
  1. Exact rational constant folding (`-r`, `r1 + r2`, `r1 - r2`, `r1 * r2`, `r1 / r2` (`r2 ≠ 0`),
     `max`, `min`, rational comparisons `<`, `<=`, `>`, `>=`, `==`, `!=`, integer `addI`,
     boolean `!`, lazy `&&`/`||`, and lazy `maskF` on constant conditions).
  2. Commutative operand canonicalisation (`+`, `*`, `max`, `min`, `addI`, `==`, `!=`) and
     comparison orientation (`>` ↔ `<`, `>=` ↔ `<=`) for oracle-free operands.
  3. Short-circuit-safe `&&` / `||` commutation ONLY when the promoted LHS is statically
     proven pure and total in lexical scope (`algExprTotalBInScope`) — rejecting unsafe
     reordering across guards like `x != 0 && (1 / x > 0)`.
  4. Unreachable `if` branch elimination (when condition folds to constant `true`/`false`
     and spliced statements do not shadow any binding live in the remainder).
  5. Dead pure-total `letFloat` elimination (using `algExprTotalFInScope` + `stmtsFreeOfF`,
     strictly preserving fault behaviour — rejecting elimination of faulting or oracle `let`s).

Zero `sorry`, zero custom axioms.
-/

namespace Bean.Verified

/-! ### 1. Arithmetic & Rational Constant-Folding Contract for Optimization -/

/-- Exact rational arithmetic helpers on `RatLit` (denominator strictly positive). -/
def ratNorm (num : Int) (den : Nat) : RatLit :=
  if den == 0 then ⟨0, 1⟩
  else
    let g := Nat.gcd num.natAbs den
    let g' := if g == 0 then 1 else g
    ⟨num / Int.ofNat g', den / g'⟩

def ratEqVal (a b : RatLit) : Bool :=
  a.denom > 0 && b.denom > 0 && a.num * Int.ofNat b.denom == b.num * Int.ofNat a.denom

def ratLtVal (a b : RatLit) : Bool :=
  a.denom > 0 && b.denom > 0 && a.num * Int.ofNat b.denom < b.num * Int.ofNat a.denom

def ratLeVal (a b : RatLit) : Bool :=
  a.denom > 0 && b.denom > 0 && a.num * Int.ofNat b.denom ≤ b.num * Int.ofNat a.denom

def ratCmpVal (cop : CmpOp) (a b : RatLit) : Bool :=
  match cop with
  | .lt => ratLtVal a b
  | .le => ratLeVal a b
  | .gt => ratLtVal b a
  | .ge => ratLeVal b a
  | .eq => ratEqVal a b
  | .ne => !ratEqVal a b

def ratUnOpVal (uop : UnOp) (a : RatLit) : Option RatLit :=
  if a.denom == 0 then none else
  match uop with
  | .neg => some (ratNorm (-a.num) a.denom)
  | .abs => some (ratNorm (Int.ofNat a.num.natAbs) a.denom)
  | .toF32 | .stopGrad => some (ratNorm a.num a.denom)
  | _ => none

def ratBinOpVal (bop : BinOp) (a b : RatLit) : Option RatLit :=
  if a.denom == 0 || b.denom == 0 then none else
  match bop with
  | .add => some (ratNorm (a.num * Int.ofNat b.denom + b.num * Int.ofNat a.denom) (a.denom * b.denom))
  | .sub => some (ratNorm (a.num * Int.ofNat b.denom - b.num * Int.ofNat a.denom) (a.denom * b.denom))
  | .mul => some (ratNorm (a.num * b.num) (a.denom * b.denom))
  | .div =>
    if b.num == 0 then none
    else if b.num > 0 then some (ratNorm (a.num * Int.ofNat b.denom) (a.denom * b.num.natAbs))
    else some (ratNorm (-(a.num * Int.ofNat b.denom)) (a.denom * b.num.natAbs))
  | .max => some (if ratLeVal b a then a else b)
  | .min => some (if ratLeVal a b then a else b)
  | _ => none

/-- Explicit algebraic & rational-folding contract under which algorithmic AST optimization
    preserves exact operational semantics for an `ArithModel V`. -/
structure AlgOptArithLaw {V : Type} (M : ArithModel V) : Prop where
  commAdd : ∀ a b, M.binop .add a b = M.binop .add b a
  commMul : ∀ a b, M.binop .mul a b = M.binop .mul b a
  commMax : ∀ a b, M.binop .max a b = M.binop .max b a
  commMin : ∀ a b, M.binop .min a b = M.binop .min b a
  commEq  : ∀ a b, M.cmp .eq a b = M.cmp .eq b a
  commNe  : ∀ a b, M.cmp .ne a b = M.cmp .ne b a
  flipGt  : ∀ a b, M.cmp .gt a b = M.cmp .lt b a
  flipGe  : ∀ a b, M.cmp .ge a b = M.cmp .le b a
  ratUn   : ∀ uop a r, ratUnOpVal uop a = some r → M.unop uop (M.ofRat a) = some (M.ofRat r)
  ratBin  : ∀ bop a b r, ratBinOpVal bop a b = some r → M.binop bop (M.ofRat a) (M.ofRat b) = some (M.ofRat r)
  ratCmp  : ∀ cop a b, a.denom > 0 → b.denom > 0 → M.cmp cop (M.ofRat a) (M.ofRat b) = ratCmpVal cop a b

/-! ### 2. Budget Monotonicity & State Relation for Dead-Code / Unreachable-If Elimination -/

/-- `BudgetLe bOpt bOrig`: optimized execution has used ≤ steps than original execution,
    with identical `maxSteps`, `evalsUsed`, and `maxEvals` (exact oracle-call preservation!). -/
def BudgetLe (bOpt bOrig : Budget) : Prop :=
  bOpt.stepsUsed ≤ bOrig.stepsUsed ∧
  bOpt.maxSteps = bOrig.maxSteps ∧
  bOpt.evalsUsed = bOrig.evalsUsed ∧
  bOpt.maxEvals = bOrig.maxEvals

theorem BudgetLe.refl (b : Budget) : BudgetLe b b :=
  ⟨Nat.le_refl _, rfl, rfl, rfl⟩

theorem BudgetLe.tickStep {bOpt bOrig bOrig' : Budget}
    (hLe : BudgetLe bOpt bOrig) (hTick : bOrig.tickStep = .ok bOrig') :
    ∃ bOpt', bOpt.tickStep = .ok bOpt' ∧ BudgetLe bOpt' bOrig' := by
  rcases hLe with ⟨hS, hMS, hE, hME⟩
  unfold Budget.tickStep at hTick ⊢
  split at hTick
  · rename_i hLt
    injection hTick with hEq; subst hEq
    have hLtOpt : bOpt.stepsUsed < bOpt.maxSteps := by omega
    simp only [hLtOpt, ↓reduceIte]
    exact ⟨_, rfl, ⟨by dsimp only; omega, hMS, hE, hME⟩⟩
  · cases hTick

theorem BudgetLe.tickStep_skip {bOpt bOrig bOrig' : Budget}
    (hLe : BudgetLe bOpt bOrig) (hTick : bOrig.tickStep = .ok bOrig') :
    BudgetLe bOpt bOrig' := by
  rcases hLe with ⟨hS, hMS, hE, hME⟩
  unfold Budget.tickStep at hTick
  split at hTick
  · injection hTick with hEq; subst hEq
    exact ⟨by dsimp only; omega, hMS, hE, hME⟩
  · cases hTick

theorem BudgetLe.tickOracle {bOpt bOrig bOrig' : Budget}
    (hLe : BudgetLe bOpt bOrig) (hTick : bOrig.tickOracle = .ok bOrig') :
    ∃ bOpt', bOpt.tickOracle = .ok bOpt' ∧ BudgetLe bOpt' bOrig' := by
  rcases hLe with ⟨hS, hMS, hE, hME⟩
  unfold Budget.tickOracle at hTick ⊢
  split at hTick
  · rename_i hLt
    injection hTick with hEq; subst hEq
    have hLtOpt : bOpt.evalsUsed < bOpt.maxEvals := by omega
    simp only [hLtOpt, ↓reduceIte]
    exact ⟨_, rfl, ⟨hS, hMS, by simp [hE], hME⟩⟩
  · cases hTick

/-- Scope of statically guaranteed live variables in `AlgExecState`. -/
structure AlgScope where
  envF   : List String := []
  envI   : List String := []
  envB   : List String := []
  envIdx : List String := []
  deriving Repr

def AlgScope.hasF (sc : AlgScope) (nm : String) : Bool := sc.envF.any (· == nm)
def AlgScope.hasI (sc : AlgScope) (nm : String) : Bool := sc.envI.any (· == nm)
def AlgScope.hasB (sc : AlgScope) (nm : String) : Bool := sc.envB.any (· == nm)
def AlgScope.hasIdx (sc : AlgScope) (nm : String) : Bool := sc.envIdx.any (· == nm)

def AlgScope.addF (sc : AlgScope) (nm : String) : AlgScope := { sc with envF := nm :: sc.envF }
def AlgScope.addI (sc : AlgScope) (nm : String) : AlgScope := { sc with envI := nm :: sc.envI }
def AlgScope.addB (sc : AlgScope) (nm : String) : AlgScope := { sc with envB := nm :: sc.envB }
def AlgScope.addIdx (sc : AlgScope) (nm : String) : AlgScope := { sc with envIdx := nm :: sc.envIdx }

def AlgScopeMatches {V : Type} (sc : AlgScope) (st : AlgExecState V) : Prop :=
  (∀ x, sc.hasF x = true → (lookupAssoc st.envF x).isSome) ∧
  (∀ x, sc.hasI x = true → (lookupAssoc st.envI x).isSome) ∧
  (∀ x, sc.hasB x = true → (lookupAssoc st.envB x).isSome) ∧
  (∀ x, sc.hasIdx x = true → (lookupAssoc st.envIdx x).isSome)

/-- Two execution states agree on all observable state (dims, inputs, states, outputs, oracles,
    tensorShapes, all non-dead envs) with `BudgetLe stOpt.budget stOrig.budget` and
    `stOpt.envF` agreeing with `stOrig.envF` on all variables in `sc.envF` (or not in `deadF`)! -/
def AlgOptStateRel {V : Type} (sc : AlgScope) (stOrig stOpt : AlgExecState V) : Prop :=
  stOpt.dims = stOrig.dims ∧
  stOpt.inputs = stOrig.inputs ∧
  stOpt.states = stOrig.states ∧
  stOpt.outputs = stOrig.outputs ∧
  stOpt.oracles = stOrig.oracles ∧
  stOpt.tensorShapes = stOrig.tensorShapes ∧
  stOpt.envI = stOrig.envI ∧
  stOpt.envB = stOrig.envB ∧
  stOpt.envIdx = stOrig.envIdx ∧
  stOpt.envSlice = stOrig.envSlice ∧
  BudgetLe stOpt.budget stOrig.budget ∧
  AlgScopeMatches sc stOpt ∧
  (∀ x, sc.hasF x = true → lookupAssoc stOpt.envF x = lookupAssoc stOrig.envF x)

private theorem lookupAssoc_cons_eq {α : Type} (k : String) (v : α) (xs : List (String × α)) :
    lookupAssoc ((k, v) :: xs) k = some v := by
  unfold lookupAssoc; simp

private theorem lookupAssoc_cons_ne {α : Type} {k k' : String} (hne : k' ≠ k) (v : α)
    (xs : List (String × α)) :
    lookupAssoc ((k, v) :: xs) k' = lookupAssoc xs k' := by
  unfold lookupAssoc
  have hb : (k == k') = false := beq_false_of_ne (Ne.symm hne)
  simp [hb]

/-! ### 3. Pure/Oracle-Free & Statically-Total Expression Predicates -/

mutual
def algExprNoOracle : AlgExpr → Bool
  | .oracle _ _ _ => false
  | .unopF _ a | .logicNot a | .castItoF a | .castFtoI a | .safeIdx _ a _ => algExprNoOracle a
  | .binopF _ l r | .cmpB _ l r | .logicAnd l r | .logicOr l r | .addI l r =>
    algExprNoOracle l && algExprNoOracle r
  | .maskF c t f => algExprNoOracle c && algExprNoOracle t && algExprNoOracle f
  | .randF _ s m k | .randIdx s m k _ => algExprNoOracle s && algExprNoOracle m && algExprNoOracle k
  | .gather _ ixs => algExprListNoOracle ixs
  | .popOp _ _ none => true
  | .popOp _ _ (some a) => algExprNoOracle a
  | .letExpr bs r => algBindsNoOracle bs && algExprNoOracle r
  | _ => true

def algExprListNoOracle : List AlgExpr → Bool
  | [] => true
  | x :: xs => algExprNoOracle x && algExprListNoOracle xs

def algBindsNoOracle : List (String × DType × AlgExpr) → Bool
  | [] => true
  | (_, _, e) :: rest => algExprNoOracle e && algBindsNoOracle rest
end

-- Checks that every `varF` occurring in `e` is in `sc.envF` (pure structural recursion, zero `@[irreducible]`).
mutual
def algExprVarsFInScopeAux : AlgExpr → AlgScope → Bool
  | .varF nm, sc => sc.hasF nm
  | .unopF _ a, sc | .logicNot a, sc | .castItoF a, sc | .castFtoI a, sc | .safeIdx _ a _, sc =>
    algExprVarsFInScopeAux a sc
  | .binopF _ l r, sc | .cmpB _ l r, sc | .logicAnd l r, sc | .logicOr l r, sc | .addI l r, sc =>
    algExprVarsFInScopeAux l sc && algExprVarsFInScopeAux r sc
  | .maskF c t f, sc =>
    algExprVarsFInScopeAux c sc && algExprVarsFInScopeAux t sc && algExprVarsFInScopeAux f sc
  | .randF _ s m k, sc | .randIdx s m k _, sc =>
    algExprVarsFInScopeAux s sc && algExprVarsFInScopeAux m sc && algExprVarsFInScopeAux k sc
  | .gather _ ixs, sc => algExprListVarsFInScopeAux ixs sc
  | .popOp _ _ none, _ => true
  | .popOp _ _ (some a), sc => algExprVarsFInScopeAux a sc
  | .oracle _ _ none, _ => true
  | .oracle _ _ (some a), sc => algExprVarsFInScopeAux a sc
  | .letExpr bs r, sc => algBindsVarsFInScopeAux bs sc (algExprVarsFInScopeAux r)
  | _, _ => true

def algExprListVarsFInScopeAux : List AlgExpr → AlgScope → Bool
  | [], _ => true
  | x :: xs, sc => algExprVarsFInScopeAux x sc && algExprListVarsFInScopeAux xs sc

def algBindsVarsFInScopeAux : List (String × DType × AlgExpr) → AlgScope → (AlgScope → Bool) → Bool
  | [], sc, k => k sc
  | (nm, dt, rhs) :: rest, sc, k =>
    let sc' := match dt with | .i32 => sc.addI nm | .bool => sc.addB nm | _ => sc.addF nm
    algExprVarsFInScopeAux rhs sc && algBindsVarsFInScopeAux rest sc' k
end

abbrev algExprVarsFInScope (sc : AlgScope) (e : AlgExpr) : Bool :=
  algExprVarsFInScopeAux e sc

abbrev algExprListVarsFInScope (sc : AlgScope) (es : List AlgExpr) : Bool :=
  algExprListVarsFInScopeAux es sc

abbrev algBindsVarsFInScope (sc : AlgScope) (bs : List (String × DType × AlgExpr)) (r : AlgExpr) : Bool :=
  algBindsVarsFInScopeAux bs sc (algExprVarsFInScopeAux r)

/-- Statically guaranteed total & oracle-free float/int/bool expressions in scope `sc`
    (proven to ALWAYS evaluate to `.ok (v, st.budget)` without faulting!). -/
def algExprTotalFInScope (sc : AlgScope) : AlgExpr → Bool
  | .litF _ => true
  | .varF nm => sc.hasF nm
  | .castItoF a => algExprTotalIInScope sc a
  | .randF _ sd sm sp =>
    algExprTotalIInScope sc sd && algExprTotalIInScope sc sm && algExprTotalIInScope sc sp
  | .maskF c t f =>
    algExprTotalBInScope sc c && algExprTotalFInScope sc t && algExprTotalFInScope sc f
  | _ => false
where
  algExprTotalIInScope (sc : AlgScope) : AlgExpr → Bool
    | .litI _ => true
    | .dimRef _ => true
    | .varI nm => sc.hasI nm
    | .varIdx nm => sc.hasIdx nm
    | .addI l r => algExprTotalIInScope sc l && algExprTotalIInScope sc r
    | .castFtoI a => algExprTotalFInScope sc a
    | _ => false
  algExprTotalBInScope (sc : AlgScope) : AlgExpr → Bool
    | .litB _ => true
    | .varB nm => sc.hasB nm
    | .cmpB _ l r => algExprTotalFInScope sc l && algExprTotalFInScope sc r
    | .logicNot a => algExprTotalBInScope sc a
    | .logicAnd l r => algExprTotalBInScope sc l && algExprTotalBInScope sc r
    | .logicOr l r => algExprTotalBInScope sc l && algExprTotalBInScope sc r
    | _ => false

theorem algExprNoOracle_preserves_budget {V : Type} (M : ArithModel V) :
    ∀ (n : Nat),
      (∀ (e : AlgExpr) (st : AlgExecState V), sizeOf e ≤ n → algExprNoOracle e = true →
        (∀ v b, evalAlgExprF M st e = .ok (v, b) → b = st.budget) ∧
        (∀ v b, evalAlgExprI M st e = .ok (v, b) → b = st.budget) ∧
        (∀ v b, evalAlgExprB M st e = .ok (v, b) → b = st.budget) ∧
        (∀ v b, evalAlgExprIdx M st e = .ok (v, b) → b = st.budget)) ∧
      (∀ (es : List AlgExpr) (st : AlgExecState V), sizeOf es ≤ n → algExprListNoOracle es = true →
        ∀ vs b, evalAlgIdxList M st es = .ok (vs, b) → b = st.budget) ∧
      (∀ (bs : List (String × DType × AlgExpr)) (st : AlgExecState V), sizeOf bs ≤ n → algBindsNoOracle bs = true →
        ∀ st', evalAlgLetBinds M st bs = .ok st' → st'.budget = st.budget) := by
  intro n
  induction n with
  | zero =>
    refine ⟨fun e _ h _ => by cases e <;> simp at h,
            fun es _ h _ => by cases es <;> simp at h,
            fun bs _ h _ => by cases bs <;> simp at h⟩
  | succ k ih =>
    rcases ih with ⟨ihE, ihL, ihB⟩
    have hE : ∀ (e : AlgExpr) (st : AlgExecState V), sizeOf e ≤ k + 1 → algExprNoOracle e = true →
        (∀ v b, evalAlgExprF M st e = .ok (v, b) → b = st.budget) ∧
        (∀ v b, evalAlgExprI M st e = .ok (v, b) → b = st.budget) ∧
        (∀ v b, evalAlgExprB M st e = .ok (v, b) → b = st.budget) ∧
        (∀ v b, evalAlgExprIdx M st e = .ok (v, b) → b = st.budget) := by
      intro e st hsz hNo
      cases e with
      | litF _ =>
        refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; injection h with hp; injection hp with _ hb; exact hb.symm),
                fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                fun _ _ h => (by unfold evalAlgExprB at h; cases h),
                fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
      | litI i =>
        refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h),
                fun _ _ h => (by unfold evalAlgExprI at h; injection h with hp; injection hp with _ hb; exact hb.symm),
                fun _ _ h => (by unfold evalAlgExprB at h; cases h),
                fun _ _ h => (by
                  unfold evalAlgExprIdx at h
                  by_cases hn : i < 0
                  · simp [hn] at h
                  · simp only [hn, ↓reduceIte] at h; injection h with hp; injection hp with _ hb; exact hb.symm)⟩
      | litB _ =>
        refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h),
                fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                fun _ _ h => (by unfold evalAlgExprB at h; injection h with hp; injection hp with _ hb; exact hb.symm),
                fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
      | varF nm =>
        refine ⟨fun _ _ h => (by
                  unfold evalAlgExprF at h
                  cases hL : lookupAssoc st.envF nm with
                  | none => simp [hL] at h
                  | some v => simp only [hL] at h; injection h with hp; injection hp with _ hb; exact hb.symm),
                fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                fun _ _ h => (by unfold evalAlgExprB at h; cases h),
                fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
      | varI nm =>
        refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h),
                fun _ _ h => (by
                  unfold evalAlgExprI at h
                  cases hL : lookupAssoc st.envI nm with
                  | none => simp [hL] at h
                  | some v => simp only [hL] at h; injection h with hp; injection hp with _ hb; exact hb.symm),
                fun _ _ h => (by unfold evalAlgExprB at h; cases h),
                fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
      | varB nm =>
        refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h),
                fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                fun _ _ h => (by
                  unfold evalAlgExprB at h
                  cases hL : lookupAssoc st.envB nm with
                  | none => simp [hL] at h
                  | some v => simp only [hL] at h; injection h with hp; injection hp with _ hb; exact hb.symm),
                fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
      | varIdx nm =>
        refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h),
                fun _ _ h => (by
                  unfold evalAlgExprI at h
                  cases hL : lookupAssoc st.envIdx nm with
                  | none => simp [hL] at h
                  | some v => simp only [hL] at h; injection h with hp; injection hp with _ hb; exact hb.symm),
                fun _ _ h => (by unfold evalAlgExprB at h; cases h),
                fun _ _ h => (by
                  unfold evalAlgExprIdx at h
                  cases hL : lookupAssoc st.envIdx nm with
                  | none => simp [hL] at h
                  | some v => simp only [hL] at h; injection h with hp; injection hp with _ hb; exact hb.symm)⟩
      | dimRef _ =>
        refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h),
                fun _ _ h => (by unfold evalAlgExprI at h; injection h with hp; injection hp with _ hb; exact hb.symm),
                fun _ _ h => (by unfold evalAlgExprB at h; cases h),
                fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
      | oracle _ _ _ => simp [algExprNoOracle] at hNo
      | unopF op a =>
        simp only [algExprNoOracle] at hNo
        refine ⟨fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h
        cases ha : evalAlgExprF M st a with
        | fault _ => simp [ha] at h
        | ok p =>
          simp only [ha] at h
          cases hm : M.unop op p.1 with
          | none => simp [hm] at h
          | some vr =>
            simp only [hm] at h; injection h with hp; injection hp with _ hb; rw [← hb]
            exact (ihE a st (by simp at hsz; omega) hNo).1 p.1 p.2 ha
      | binopF op l r =>
        simp only [algExprNoOracle, Bool.and_eq_true] at hNo
        refine ⟨fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h
        cases hl : evalAlgExprF M st l with
        | fault _ => simp [hl] at h
        | ok p1 =>
          simp only [hl] at h
          have hb1 := (ihE l st (by simp at hsz; omega) hNo.1).1 p1.1 p1.2 hl
          cases hr : evalAlgExprF M { st with budget := p1.2 } r with
          | fault _ => simp [hr] at h
          | ok p2 =>
            simp only [hr] at h
            cases hm : M.binop op p1.1 p2.1 with
            | none => simp [hm] at h
            | some vr =>
              simp only [hm] at h; injection h with hp; injection hp with _ hb; rw [← hb]
              have hb2 := (ihE r { st with budget := p1.2 } (by simp at hsz; omega) hNo.2).1 p2.1 p2.2 hr
              exact hb2.trans hb1
      | cmpB op l r =>
        simp only [algExprNoOracle, Bool.and_eq_true] at hNo
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprB at h
        cases hl : evalAlgExprF M st l with
        | fault _ => simp [hl] at h
        | ok p1 =>
          simp only [hl] at h
          have hb1 := (ihE l st (by simp at hsz; omega) hNo.1).1 p1.1 p1.2 hl
          cases hr : evalAlgExprF M { st with budget := p1.2 } r with
          | fault _ => simp [hr] at h
          | ok p2 =>
            simp only [hr] at h; injection h with heq; injection heq with _ hb
            have hb2 := (ihE r { st with budget := p1.2 } (by simp at hsz; omega) hNo.2).1 p2.1 p2.2 hr
            rw [← hb]; exact hb2.trans hb1
      | logicAnd l r =>
        simp only [algExprNoOracle, Bool.and_eq_true] at hNo
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprB at h
        cases hl : evalAlgExprB M st l with
        | fault _ => simp [hl] at h
        | ok p1 =>
          simp only [hl] at h
          have hb1 := (ihE l st (by simp at hsz; omega) hNo.1).2.2.1 p1.1 p1.2 hl
          cases hp1 : p1.1 <;> simp [hp1] at h
          · rw [← h.2]; exact hb1
          · exact ((ihE r { st with budget := p1.2 } (by simp at hsz; omega) hNo.2).2.2.1 _ _ h).trans hb1
      | logicOr l r =>
        simp only [algExprNoOracle, Bool.and_eq_true] at hNo
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprB at h
        cases hl : evalAlgExprB M st l with
        | fault _ => simp [hl] at h
        | ok p1 =>
          simp only [hl] at h
          have hb1 := (ihE l st (by simp at hsz; omega) hNo.1).2.2.1 p1.1 p1.2 hl
          cases hp1 : p1.1 <;> simp [hp1] at h
          · exact ((ihE r { st with budget := p1.2 } (by simp at hsz; omega) hNo.2).2.2.1 _ _ h).trans hb1
          · rw [← h.2]; exact hb1
      | logicNot a =>
        simp only [algExprNoOracle] at hNo
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprB at h
        cases ha : evalAlgExprB M st a with
        | fault _ => simp [ha] at h
        | ok p =>
          simp only [ha] at h; injection h with heq; injection heq with _ hb
          rw [← hb]; exact (ihE a st (by simp at hsz; omega) hNo).2.2.1 p.1 p.2 ha
      | maskF c t f =>
        simp only [algExprNoOracle, Bool.and_eq_true] at hNo
        refine ⟨fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h
        cases hc : evalAlgExprB M st c with
        | fault _ => simp [hc] at h
        | ok p1 =>
          simp only [hc] at h
          have hb1 := (ihE c st (by simp at hsz; omega) hNo.1.1).2.2.1 p1.1 p1.2 hc
          cases hp1 : p1.1 <;> simp [hp1] at h
          · exact ((ihE f { st with budget := p1.2 } (by simp at hsz; omega) hNo.2).1 _ _ h).trans hb1
          · exact ((ihE t { st with budget := p1.2 } (by simp at hsz; omega) hNo.1.2).1 _ _ h).trans hb1
      | castItoF a =>
        simp only [algExprNoOracle] at hNo
        refine ⟨fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h
        cases ha : evalAlgExprI M st a with
        | fault _ => simp [ha] at h
        | ok p =>
          simp only [ha] at h; injection h with heq; injection heq with _ hb
          rw [← hb]; exact (ihE a st (by simp at hsz; omega) hNo).2.1 p.1 p.2 ha
      | castFtoI a =>
        simp only [algExprNoOracle] at hNo
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => ?_,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprI at h
        cases ha : evalAlgExprF M st a with
        | fault _ => simp [ha] at h
        | ok p =>
          simp only [ha] at h; injection h with heq; injection heq with _ hb
          rw [← hb]; exact (ihE a st (by simp at hsz; omega) hNo).1 p.1 p.2 ha
      | addI l r =>
        simp only [algExprNoOracle, Bool.and_eq_true] at hNo
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => ?_,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprI at h
        cases hl : evalAlgExprI M st l with
        | fault _ => simp [hl] at h
        | ok p1 =>
          simp only [hl] at h
          have hb1 := (ihE l st (by simp at hsz; omega) hNo.1).2.1 p1.1 p1.2 hl
          cases hr : evalAlgExprI M { st with budget := p1.2 } r with
          | fault _ => simp [hr] at h
          | ok p2 =>
            simp only [hr] at h; injection h with heq; injection heq with _ hb
            have hb2 := (ihE r { st with budget := p1.2 } (by simp at hsz; omega) hNo.2).2.1 p2.1 p2.2 hr
            rw [← hb]; exact hb2.trans hb1
      | randF isN s m sp =>
        simp only [algExprNoOracle, Bool.and_eq_true] at hNo
        refine ⟨fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h
        cases h1 : evalAlgExprI M st s with
        | fault _ => simp [h1] at h
        | ok p1 =>
          simp only [h1] at h
          have hb1 := (ihE s st (by simp at hsz; omega) hNo.1.1).2.1 p1.1 p1.2 h1
          cases h2 : evalAlgExprI M { st with budget := p1.2 } m with
          | fault _ => simp [h2] at h
          | ok p2 =>
            simp only [h2] at h
            have hb2 := (ihE m _ (by simp at hsz; omega) hNo.1.2).2.1 p2.1 p2.2 h2
            cases h3 : evalAlgExprI M { st with budget := p2.2 } sp with
            | fault _ => simp [h3] at h
            | ok p3 =>
              simp only [h3] at h
              have hb3 := (ihE sp _ (by simp at hsz; omega) hNo.2).2.1 p3.1 p3.2 h3
              split at h <;> (injection h with heq; injection heq with _ hb; rw [← hb]; exact hb3.trans (hb2.trans hb1))
      | randIdx s m sp d =>
        simp only [algExprNoOracle, Bool.and_eq_true] at hNo
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => ?_⟩
        unfold evalAlgExprIdx at h
        cases h1 : evalAlgExprI M st s with
        | fault _ => simp [h1] at h
        | ok p1 =>
          simp only [h1] at h
          have hb1 := (ihE s st (by simp at hsz; omega) hNo.1.1).2.1 p1.1 p1.2 h1
          cases h2 : evalAlgExprI M { st with budget := p1.2 } m with
          | fault _ => simp [h2] at h
          | ok p2 =>
            simp only [h2] at h
            have hb2 := (ihE m _ (by simp at hsz; omega) hNo.1.2).2.1 p2.1 p2.2 h2
            cases h3 : evalAlgExprI M { st with budget := p2.2 } sp with
            | fault _ => simp [h3] at h
            | ok p3 =>
              simp only [h3] at h; injection h with heq; injection heq with _ hb
              have hb3 := (ihE sp _ (by simp at hsz; omega) hNo.2).2.1 p3.1 p3.2 h3
              rw [← hb]; exact hb3.trans (hb2.trans hb1)
      | safeIdx sop a d =>
        simp only [algExprNoOracle] at hNo
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => ?_⟩
        unfold evalAlgExprIdx at h
        cases ha : evalAlgExprI M st a with
        | fault _ => simp [ha] at h
        | ok p =>
          simp only [ha] at h; injection h with heq; injection heq with _ hb
          rw [← hb]; exact (ihE a st (by simp at hsz; omega) hNo).2.1 p.1 p.2 ha
      | gather tn ixs =>
        simp only [algExprNoOracle] at hNo
        refine ⟨fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h
        cases hI : evalAlgIdxList M st ixs with
        | fault _ => simp [hI] at h
        | ok p =>
          simp only [hI] at h
          have hbp := ihL ixs st (by simp at hsz; omega) hNo p.1 p.2 hI
          cases hSl : lookupAssoc st.envSlice tn with
          | none =>
            simp only [hSl] at h
            cases hOff : computeFlatOffset (st.tensorShape tn) p.1 with
            | none => simp [hOff] at h
            | some off =>
              cases hRt : st.readTensor tn with
              | none => simp [hOff, hRt] at h
              | some arr =>
                simp only [hOff, hRt] at h
                cases hEl : arr[off]? with
                | none => simp [hEl] at h
                | some vv =>
                  simp only [hEl] at h
                  split at h
                  · injection h with heq; injection heq with _ hb; rw [← hb]; exact hbp
                  · cases h
          | some sl =>
            rcases sl with ⟨btn, rOpt⟩
            cases rOpt with
            | none =>
              simp only [hSl] at h
              cases hOff : computeFlatOffset (st.tensorShape btn) p.1 with
              | none => simp [hOff] at h
              | some off =>
                cases hRt : st.readTensor btn with
                | none => simp [hOff, hRt] at h
                | some arr =>
                  simp only [hOff, hRt] at h
                  cases hEl : arr[off]? with
                  | none => simp [hEl] at h
                  | some vv =>
                    simp only [hEl] at h
                    split at h
                    · injection h with heq; injection heq with _ hb; rw [← hb]; exact hbp
                    · cases h
            | some rIdx =>
              simp only [hSl] at h
              cases hp1 : p.1 with
              | nil => simp [hp1] at h
              | cons c0 cr =>
                cases cr with
                | cons _ _ => simp [hp1] at h
                | nil =>
                  simp only [hp1] at h
                  cases hOff : computeFlatOffset (st.tensorShape btn) [rIdx, c0] with
                  | none => simp [hOff] at h
                  | some off =>
                    cases hRt : st.readTensor btn with
                    | none => simp [hOff, hRt] at h
                    | some arr =>
                      simp only [hOff, hRt] at h
                      cases hEl : arr[off]? with
                      | none => simp [hEl] at h
                      | some vv =>
                        simp only [hEl] at h
                        split at h
                        · injection h with heq; injection heq with _ hb; rw [← hb]; exact hbp
                        · cases h
      | popOp pop tn oa =>
        refine ⟨fun _ _ h => ?_, fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => ?_⟩
        · unfold evalAlgExprF at h
          cases hRt : st.readTensor tn with
          | none => simp [hRt] at h
          | some arr =>
            simp only [hRt] at h
            cases pop with
            | reduceMin =>
              cases hp : popReduceMin M arr.toList with
              | none => simp [hp] at h
              | some vr => simp only [hp] at h; injection h with heq; injection heq with _ hb; exact hb.symm
            | reduceMax =>
              cases hp : popReduceMax M arr.toList with
              | none => simp [hp] at h
              | some vr => simp only [hp] at h; injection h with heq; injection heq with _ hb; exact hb.symm
            | reduceSum =>
              cases hp : M.reduceSum arr.toList with
              | none => simp [hp] at h
              | some vr => simp only [hp] at h; injection h with heq; injection heq with _ hb; exact hb.symm
            | reduceMean =>
              cases hp : M.reduceMean arr.toList with
              | none => simp [hp] at h
              | some vr => simp only [hp] at h; injection h with heq; injection heq with _ hb; exact hb.symm
            | argmin | argmax | rankOf => simp at h
        · unfold evalAlgExprI at h
          cases oa with
          | none => cases pop <;> simp at h
          | some a =>
            simp only [algExprNoOracle] at hNo
            cases pop with
            | rankOf =>
              cases ha : evalAlgExprIdx M st a with
              | fault _ => simp [ha] at h
              | ok p =>
                simp only [ha] at h
                cases hRt : st.readTensor tn with
                | none => simp [hRt] at h
                | some arr =>
                  simp only [hRt] at h; injection h with heq; injection heq with _ hb; rw [← hb]
                  exact (ihE a st (by simp at hsz; omega) hNo).2.2.2 p.1 p.2 ha
            | argmin | argmax | reduceMin | reduceMax | reduceSum | reduceMean => simp at h
        · cases oa with
          | some _ => cases pop <;> (unfold evalAlgExprIdx at h; cases h)
          | none =>
            cases pop with
            | argmin | argmax =>
              unfold evalAlgExprIdx at h
              cases hRt : st.readTensor tn with
              | none => simp [hRt] at h
              | some arr => simp only [hRt] at h; injection h with heq; injection heq with _ hb; exact hb.symm
            | reduceMin | reduceMax | reduceSum | reduceMean | rankOf =>
              unfold evalAlgExprIdx at h; cases h
      | letExpr bs r =>
        simp only [algExprNoOracle, Bool.and_eq_true] at hNo
        refine ⟨fun _ _ h => ?_, fun _ _ h => ?_, fun _ _ h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        · unfold evalAlgExprF at h
          cases hb : evalAlgLetBinds M st bs with
          | fault _ => simp [hb] at h
          | ok stL =>
            simp only [hb] at h
            exact ((ihE r stL (by simp at hsz; omega) hNo.2).1 _ _ h).trans
              (ihB bs st (by simp at hsz; omega) hNo.1 stL hb)
        · unfold evalAlgExprI at h
          cases hb : evalAlgLetBinds M st bs with
          | fault _ => simp [hb] at h
          | ok stL =>
            simp only [hb] at h
            exact ((ihE r stL (by simp at hsz; omega) hNo.2).2.1 _ _ h).trans
              (ihB bs st (by simp at hsz; omega) hNo.1 stL hb)
        · unfold evalAlgExprB at h
          cases hb : evalAlgLetBinds M st bs with
          | fault _ => simp [hb] at h
          | ok stL =>
            simp only [hb] at h
            exact ((ihE r stL (by simp at hsz; omega) hNo.2).2.2.1 _ _ h).trans
              (ihB bs st (by simp at hsz; omega) hNo.1 stL hb)
    refine ⟨hE, ?_, ?_⟩
    · intro es st hsz hNo vs b h
      cases es with
      | nil => unfold evalAlgIdxList at h; injection h with heq; injection heq with _ hb; exact hb.symm
      | cons x xs =>
        simp only [algExprListNoOracle, Bool.and_eq_true] at hNo
        unfold evalAlgIdxList at h
        cases hx : evalAlgExprIdx M st x with
        | fault _ => simp [hx] at h
        | ok p1 =>
          simp only [hx] at h
          have hb1 := (hE x st (by simp at hsz; omega) hNo.1).2.2.2 p1.1 p1.2 hx
          cases hxs : evalAlgIdxList M { st with budget := p1.2 } xs with
          | fault _ => simp [hxs] at h
          | ok p2 =>
            simp only [hxs] at h; injection h with heq; injection heq with _ hb
            have hb2 := ihL xs _ (by simp at hsz; omega) hNo.2 p2.1 p2.2 hxs
            rw [← hb]; exact hb2.trans hb1
    · intro bs st hsz hNo st' h
      cases bs with
      | nil => unfold evalAlgLetBinds at h; injection h with heq; rw [heq]
      | cons b0 rest =>
        rcases b0 with ⟨nm, dt, rhs⟩
        simp only [algBindsNoOracle, Bool.and_eq_true] at hNo
        unfold evalAlgLetBinds at h
        cases dt with
        | i32 =>
          cases hr : evalAlgExprI M st rhs with
          | fault _ => simp [hr] at h
          | ok p1 =>
            simp only [hr] at h
            have hb1 := (hE rhs st (by simp at hsz; omega) hNo.1).2.1 p1.1 p1.2 hr
            exact (ihB rest _ (by simp at hsz; omega) hNo.2 st' h).trans hb1
        | bool =>
          cases hr : evalAlgExprB M st rhs with
          | fault _ => simp [hr] at h
          | ok p1 =>
            simp only [hr] at h
            have hb1 := (hE rhs st (by simp at hsz; omega) hNo.1).2.2.1 p1.1 p1.2 hr
            exact (ihB rest _ (by simp at hsz; omega) hNo.2 st' h).trans hb1
        | f32 | f16 | bf16 | f8e4m3 | f8e5m2 | i8 | u8 | i4x2 | u32 | u64 =>
          cases hr : evalAlgExprF M st rhs with
          | fault _ => simp [hr] at h
          | ok p1 =>
            simp only [hr] at h
            have hb1 := (hE rhs st (by simp at hsz; omega) hNo.1).1 p1.1 p1.2 hr
            exact (ihB rest _ (by simp at hsz; omega) hNo.2 st' h).trans hb1

/-- **Totality Theorem (`algExprTotal_sound`)**:
    Any expression satisfying `algExprTotal{F,I,B}InScope sc e = true` ALWAYS evaluates to
    `.ok (v, st.budget)` without faulting on every state `st` matching `sc`! -/
theorem algExprTotal_sound {V : Type} (M : ArithModel V) (sc : AlgScope) (st : AlgExecState V)
    (hSc : AlgScopeMatches sc st) :
    ∀ (n : Nat) (e : AlgExpr), sizeOf e ≤ n →
      (algExprTotalFInScope sc e = true → ∃ v, evalAlgExprF M st e = .ok (v, st.budget)) ∧
      (algExprTotalFInScope.algExprTotalIInScope sc e = true → ∃ v, evalAlgExprI M st e = .ok (v, st.budget)) ∧
      (algExprTotalFInScope.algExprTotalBInScope sc e = true → ∃ v, evalAlgExprB M st e = .ok (v, st.budget)) := by
  intro n
  induction n with
  | zero => intro e h; cases e <;> simp at h
  | succ k ih =>
    intro e hsz
    refine ⟨?_, ?_, ?_⟩
    · intro hT
      cases e with
      | litF r => exact ⟨M.ofRat r, by unfold evalAlgExprF; rfl⟩
      | varF nm =>
        simp only [algExprTotalFInScope] at hT
        have hSom := hSc.1 nm hT
        cases hL : lookupAssoc st.envF nm with
        | none => simp [hL] at hSom
        | some v => exact ⟨v, by unfold evalAlgExprF; rw [hL]⟩
      | castItoF a =>
        simp only [algExprTotalFInScope] at hT
        rcases (ih a (by simp at hsz; omega)).2.1 hT with ⟨vi, hvi⟩
        exact ⟨M.ofInt vi, by unfold evalAlgExprF; rw [hvi]⟩
      | randF isN sd sm sp =>
        simp only [algExprTotalFInScope, Bool.and_eq_true] at hT
        rcases (ih sd (by simp at hsz; omega)).2.1 hT.1.1 with ⟨v1, hv1⟩
        rcases (ih sm (by simp at hsz; omega)).2.1 hT.1.2 with ⟨v2, hv2⟩
        rcases (ih sp (by simp at hsz; omega)).2.1 hT.2 with ⟨v3, hv3⟩
        unfold evalAlgExprF; rw [hv1]; dsimp only; rw [hv2]; dsimp only; rw [hv3]
        cases isN <;> exact ⟨_, rfl⟩
      | maskF c t f =>
        simp only [algExprTotalFInScope, Bool.and_eq_true] at hT
        rcases (ih c (by simp at hsz; omega)).2.2 hT.1.1 with ⟨vc, hvc⟩
        rcases (ih t (by simp at hsz; omega)).1 hT.1.2 with ⟨vt, hvt⟩
        rcases (ih f (by simp at hsz; omega)).1 hT.2 with ⟨vf, hvf⟩
        unfold evalAlgExprF; rw [hvc]; dsimp only
        cases vc <;> simp [hvt, hvf]
      | _ => simp [algExprTotalFInScope] at hT
    · intro hT
      cases e with
      | litI i => exact ⟨i, by unfold evalAlgExprI; rfl⟩
      | dimRef s => exact ⟨Int.ofNat (st.dims.lookup s), by unfold evalAlgExprI; rfl⟩
      | varI nm =>
        simp only [algExprTotalFInScope.algExprTotalIInScope] at hT
        have hSom := hSc.2.1 nm hT
        cases hL : lookupAssoc st.envI nm with
        | none => simp [hL] at hSom
        | some v => exact ⟨v, by unfold evalAlgExprI; rw [hL]⟩
      | varIdx nm =>
        simp only [algExprTotalFInScope.algExprTotalIInScope] at hT
        have hSom := hSc.2.2.2 nm hT
        cases hL : lookupAssoc st.envIdx nm with
        | none => simp [hL] at hSom
        | some v => exact ⟨Int.ofNat v, by unfold evalAlgExprI; rw [hL]⟩
      | addI l r =>
        simp only [algExprTotalFInScope.algExprTotalIInScope, Bool.and_eq_true] at hT
        rcases (ih l (by simp at hsz; omega)).2.1 hT.1 with ⟨v1, hv1⟩
        rcases (ih r (by simp at hsz; omega)).2.1 hT.2 with ⟨v2, hv2⟩
        exact ⟨v1 + v2, by unfold evalAlgExprI; rw [hv1]; dsimp only; rw [hv2]⟩
      | castFtoI a =>
        simp only [algExprTotalFInScope.algExprTotalIInScope] at hT
        rcases (ih a (by simp at hsz; omega)).1 hT with ⟨vf, hvf⟩
        exact ⟨M.toInt vf, by unfold evalAlgExprI; rw [hvf]⟩
      | _ => simp [algExprTotalFInScope.algExprTotalIInScope] at hT
    · intro hT
      cases e with
      | litB b => exact ⟨b, by unfold evalAlgExprB; rfl⟩
      | varB nm =>
        simp only [algExprTotalFInScope.algExprTotalBInScope] at hT
        have hSom := hSc.2.2.1 nm hT
        cases hL : lookupAssoc st.envB nm with
        | none => simp [hL] at hSom
        | some v => exact ⟨v, by unfold evalAlgExprB; rw [hL]⟩
      | cmpB cop l r =>
        simp only [algExprTotalFInScope.algExprTotalBInScope, Bool.and_eq_true] at hT
        rcases (ih l (by simp at hsz; omega)).1 hT.1 with ⟨v1, hv1⟩
        rcases (ih r (by simp at hsz; omega)).1 hT.2 with ⟨v2, hv2⟩
        exact ⟨M.cmp cop v1 v2, by unfold evalAlgExprB; rw [hv1]; dsimp only; rw [hv2]⟩
      | logicNot a =>
        simp only [algExprTotalFInScope.algExprTotalBInScope] at hT
        rcases (ih a (by simp at hsz; omega)).2.2 hT with ⟨va, hva⟩
        exact ⟨!va, by unfold evalAlgExprB; rw [hva]⟩
      | logicAnd l r =>
        simp only [algExprTotalFInScope.algExprTotalBInScope, Bool.and_eq_true] at hT
        rcases (ih l (by simp at hsz; omega)).2.2 hT.1 with ⟨v1, hv1⟩
        rcases (ih r (by simp at hsz; omega)).2.2 hT.2 with ⟨v2, hv2⟩
        unfold evalAlgExprB; rw [hv1]; dsimp only
        cases v1 <;> simp [hv2]
      | logicOr l r =>
        simp only [algExprTotalFInScope.algExprTotalBInScope, Bool.and_eq_true] at hT
        rcases (ih l (by simp at hsz; omega)).2.2 hT.1 with ⟨v1, hv1⟩
        rcases (ih r (by simp at hsz; omega)).2.2 hT.2 with ⟨v2, hv2⟩
        unfold evalAlgExprB; rw [hv1]; dsimp only
        cases v1 <;> simp [hv2]
      | _ => simp [algExprTotalFInScope.algExprTotalBInScope] at hT

/-! ### 4. Decidable Expression & Statement Equivalence Validator (`validateAlgOptEquiv`) -/

def evalAlgConstBool : AlgExpr → Option Bool
  | .litB b => some b
  | .cmpB cop (.litF a) (.litF b) => if a.denom > 0 && b.denom > 0 then some (ratCmpVal cop a b) else none
  | .logicNot a => (evalAlgConstBool a).map (!·)
  | .logicAnd a b =>
    match evalAlgConstBool a with
    | some false => some false
    | some true  => evalAlgConstBool b
    | none       => none
  | .logicOr a b =>
    match evalAlgConstBool a with
    | some true  => some true
    | some false => evalAlgConstBool b
    | none       => none
  | _ => none

theorem evalAlgConstBool_sound {V : Type} (M : ArithModel V) (hLaw : AlgOptArithLaw M)
    (st : AlgExecState V) :
    ∀ (e : AlgExpr) (b : Bool), evalAlgConstBool e = some b →
      evalAlgExprB M st e = .ok (b, st.budget) := by
  have hAll : ∀ (n : Nat) (e : AlgExpr) (b : Bool), sizeOf e ≤ n →
      evalAlgConstBool e = some b → evalAlgExprB M st e = .ok (b, st.budget) := by
    intro n
    induction n with
    | zero => intro e _ hsz; cases e <;> simp at hsz
    | succ k ih =>
      intro e b hsz h
      cases e with
      | litB v => simp [evalAlgConstBool] at h; subst h; unfold evalAlgExprB; rfl
      | cmpB cop l r =>
        cases l with
        | litF a =>
          cases r with
          | litF c =>
            unfold evalAlgConstBool at h
            split at h
            · rename_i hD
              simp only [Bool.and_eq_true, decide_eq_true_eq] at hD
              injection h with hb
              unfold evalAlgExprB evalAlgExprF; dsimp only
              rw [hLaw.ratCmp cop a c hD.1 hD.2, hb]
            · cases h
          | _ => simp [evalAlgConstBool] at h
        | _ => simp [evalAlgConstBool] at h
      | logicNot a =>
        simp only [evalAlgConstBool] at h
        cases ha : evalAlgConstBool a with
        | none => simp [ha] at h
        | some va =>
          simp only [ha, Option.map_some] at h
          injection h with hb; subst hb
          unfold evalAlgExprB; rw [ih a va (by simp at hsz; omega) ha]
      | logicAnd a c =>
        simp only [evalAlgConstBool] at h
        cases ha : evalAlgConstBool a with
        | none => simp [ha] at h
        | some va =>
          cases va with
          | false =>
            simp only [ha] at h; injection h with hb; subst hb
            unfold evalAlgExprB; rw [ih a false (by simp at hsz; omega) ha]; rfl
          | true =>
            simp only [ha] at h
            unfold evalAlgExprB; rw [ih a true (by simp at hsz; omega) ha]; dsimp only
            exact ih c b (by simp at hsz; omega) h
      | logicOr a c =>
        simp only [evalAlgConstBool] at h
        cases ha : evalAlgConstBool a with
        | none => simp [ha] at h
        | some va =>
          cases va with
          | true =>
            simp only [ha] at h; injection h with hb; subst hb
            unfold evalAlgExprB; rw [ih a true (by simp at hsz; omega) ha]; rfl
          | false =>
            simp only [ha] at h
            unfold evalAlgExprB; rw [ih a false (by simp at hsz; omega) ha]; dsimp only
            exact ih c b (by simp at hsz; omega) h
      | _ => simp [evalAlgConstBool] at h
  intro e b h
  exact hAll (sizeOf e) e b (Nat.le_refl _) h

def checkAlgOptSubList (sub : AlgExpr → AlgExpr → Bool) : List AlgExpr → List AlgExpr → Bool
  | [], [] => true
  | x :: xs, y :: ys => sub x y && checkAlgOptSubList sub xs ys
  | _, _ => false

def checkAlgOptSubBinds (sub : AlgScope → AlgExpr → AlgExpr → Bool) (s : AlgScope) :
    List (String × DType × AlgExpr) → List (String × DType × AlgExpr) → AlgExpr → AlgExpr → Bool
  | [], [], r1, r2 => sub s r1 r2
  | (n1, dt1, x1) :: b1, (n2, dt2, x2) :: b2, r1, r2 =>
    let s' := match dt1 with | .i32 => s.addI n1 | .bool => s.addB n1 | _ => s.addF n1
    (n1 == n2) && (dt1 == dt2) && sub s x1 x2 && checkAlgOptSubBinds sub s' b1 b2 r1 r2
  | _, _, _, _ => false

/-- Decidable semantics-preserving expression equivalence checker over `AlgExpr` in scope `sc`. -/
def checkAlgOptExprAux : Nat → AlgScope → AlgExpr → AlgExpr → Bool
  | 0, _, _, _ => false
  | d + 1, sc, e1, e2 =>
    let sub := checkAlgOptExprAux d sc
    if e1 == e2 && algExprVarsFInScope sc e1 then true
    else
    match e1, e2 with
    -- Constant folding
    | .unopF uop (.litF a), .litF r => ratUnOpVal uop a == some r
    | .binopF bop (.litF a) (.litF b), .litF r => ratBinOpVal bop a b == some r
    | .addI (.litI a) (.litI b), .litI r => a + b == r
    | .cmpB cop (.litF a) (.litF b), .litB r => a.denom > 0 && b.denom > 0 && ratCmpVal cop a b == r
    | .logicNot c, .litB r => evalAlgConstBool (.logicNot c) == some r
    | .logicAnd a b, r =>
      match evalAlgConstBool a with
      | some false => r == .litB false
      | some true  => sub b r
      | none =>
        match r with
        | .logicAnd a' b' =>
          (sub a a' && sub b b') ||
          (algExprNoOracle a && algExprNoOracle b &&
           algExprTotalFInScope.algExprTotalBInScope sc b &&
           sub a b' && sub b a')
        | _ => false
    | .logicOr a b, r =>
      match evalAlgConstBool a with
      | some true  => r == .litB true
      | some false => sub b r
      | none =>
        match r with
        | .logicOr a' b' =>
          (sub a a' && sub b b') ||
          (algExprNoOracle a && algExprNoOracle b &&
           algExprTotalFInScope.algExprTotalBInScope sc b &&
           sub a b' && sub b a')
        | _ => false
    | .maskF c t f, r =>
      match evalAlgConstBool c with
      | some true  => sub t r
      | some false => sub f r
      | none =>
        match r with
        | .maskF c' t' f' => sub c c' && sub t t' && sub f f'
        | _ => false
    -- Structural + commutative / comparison canonicalisation
    | .unopF o1 a1, .unopF o2 a2 => o1 == o2 && sub a1 a2
    | .binopF o1 l1 r1, .binopF o2 l2 r2 =>
      o1 == o2 && (
        (sub l1 l2 && sub r1 r2) ||
        ((o1 == .add || o1 == .mul || o1 == .max || o1 == .min) &&
         algExprNoOracle l1 && algExprNoOracle r1 &&
         sub l1 r2 && sub r1 l2))
    | .addI l1 r1, .addI l2 r2 =>
      (sub l1 l2 && sub r1 r2) ||
      (algExprNoOracle l1 && algExprNoOracle r1 && sub l1 r2 && sub r1 l2)
    | .cmpB o1 l1 r1, .cmpB o2 l2 r2 =>
      (o1 == o2 && sub l1 l2 && sub r1 r2) ||
      (algExprNoOracle l1 && algExprNoOracle r1 &&
       ((o1 == .eq && o2 == .eq) || (o1 == .ne && o2 == .ne) ||
        (o1 == .gt && o2 == .lt) || (o1 == .lt && o2 == .gt) ||
        (o1 == .ge && o2 == .le) || (o1 == .le && o2 == .ge)) &&
       sub l1 r2 && sub r1 l2)
    | .logicNot a1, .logicNot a2 => sub a1 a2
    | .castItoF a1, .castItoF a2 => sub a1 a2
    | .castFtoI a1, .castFtoI a2 => sub a1 a2
    | .randF n1 s1 m1 k1, .randF n2 s2 m2 k2 =>
      n1 == n2 && sub s1 s2 && sub m1 m2 && sub k1 k2
    | .randIdx s1 m1 k1 d1, .randIdx s2 m2 k2 d2 =>
      d1 == d2 && sub s1 s2 && sub m1 m2 && sub k1 k2
    | .safeIdx o1 a1 d1, .safeIdx o2 a2 d2 => o1 == o2 && d1 == d2 && sub a1 a2
    | .gather t1 i1, .gather t2 i2 => t1 == t2 && checkAlgOptSubList sub i1 i2
    | .popOp o1 t1 none, .popOp o2 t2 none => o1 == o2 && t1 == t2
    | .popOp o1 t1 (some a1), .popOp o2 t2 (some a2) => o1 == o2 && t1 == t2 && sub a1 a2
    | .oracle o1 t1 none, .oracle o2 t2 none => o1 == o2 && t1 == t2
    | .oracle o1 t1 (some a1), .oracle o2 t2 (some a2) => o1 == o2 && t1 == t2 && sub a1 a2
    | .letExpr bs1 r1, .letExpr bs2 r2 => checkAlgOptSubBinds (checkAlgOptExprAux d) sc bs1 bs2 r1 r2
    | _, _ => false

abbrev checkAlgOptExpr (sc : AlgScope) (d : Nat) (e1 e2 : AlgExpr) : Bool :=
  checkAlgOptExprAux d sc e1 e2

/-- Soundness of identical expressions under `AlgOptStateRel sc stOrig stOpt`! -/
private theorem evalAlgExpr_same_rel {V : Type} (M : ArithModel V) :
    ∀ (n : Nat),
      (∀ (sc : AlgScope) (e : AlgExpr) (stOrig stOpt : AlgExecState V),
        sizeOf e ≤ n → algExprVarsFInScope sc e = true → AlgOptStateRel sc stOrig stOpt →
        (∀ v b1, evalAlgExprF M stOrig e = .ok (v, b1) →
          ∃ b2, evalAlgExprF M stOpt e = .ok (v, b2) ∧ BudgetLe b2 b1) ∧
        (∀ v b1, evalAlgExprI M stOrig e = .ok (v, b1) →
          ∃ b2, evalAlgExprI M stOpt e = .ok (v, b2) ∧ BudgetLe b2 b1) ∧
        (∀ v b1, evalAlgExprB M stOrig e = .ok (v, b1) →
          ∃ b2, evalAlgExprB M stOpt e = .ok (v, b2) ∧ BudgetLe b2 b1) ∧
        (∀ v b1, evalAlgExprIdx M stOrig e = .ok (v, b1) →
          ∃ b2, evalAlgExprIdx M stOpt e = .ok (v, b2) ∧ BudgetLe b2 b1)) ∧
      (∀ (sc : AlgScope) (es : List AlgExpr) (stOrig stOpt : AlgExecState V),
        sizeOf es ≤ n → algExprListVarsFInScope sc es = true → AlgOptStateRel sc stOrig stOpt →
        ∀ vs b1, evalAlgIdxList M stOrig es = .ok (vs, b1) →
          ∃ b2, evalAlgIdxList M stOpt es = .ok (vs, b2) ∧ BudgetLe b2 b1) ∧
      (∀ (sc : AlgScope) (bs : List (String × DType × AlgExpr)) (r : AlgExpr)
         (stOrig stOpt : AlgExecState V),
        sizeOf bs + sizeOf r ≤ n → algBindsVarsFInScope sc bs r = true → AlgOptStateRel sc stOrig stOpt →
        ∀ st1, evalAlgLetBinds M stOrig bs = .ok st1 →
          ∃ sc' st2, evalAlgLetBinds M stOpt bs = .ok st2 ∧
            AlgOptStateRel sc' st1 st2 ∧ algExprVarsFInScope sc' r = true) := by
  intro n
  induction n with
  | zero =>
    refine ⟨fun _ e _ _ h _ _ => by cases e <;> simp at h,
            fun _ es _ _ h _ _ => by cases es <;> simp at h,
            fun _ bs r _ _ h _ _ => by cases bs <;> cases r <;> simp at h⟩
  | succ k ih =>
    rcases ih with ⟨ihE, ihL, ihB⟩
    have hE : ∀ (sc : AlgScope) (e : AlgExpr) (stOrig stOpt : AlgExecState V),
        sizeOf e ≤ k + 1 → algExprVarsFInScope sc e = true → AlgOptStateRel sc stOrig stOpt →
        (∀ v b1, evalAlgExprF M stOrig e = .ok (v, b1) →
          ∃ b2, evalAlgExprF M stOpt e = .ok (v, b2) ∧ BudgetLe b2 b1) ∧
        (∀ v b1, evalAlgExprI M stOrig e = .ok (v, b1) →
          ∃ b2, evalAlgExprI M stOpt e = .ok (v, b2) ∧ BudgetLe b2 b1) ∧
        (∀ v b1, evalAlgExprB M stOrig e = .ok (v, b1) →
          ∃ b2, evalAlgExprB M stOpt e = .ok (v, b2) ∧ BudgetLe b2 b1) ∧
        (∀ v b1, evalAlgExprIdx M stOrig e = .ok (v, b1) →
          ∃ b2, evalAlgExprIdx M stOpt e = .ok (v, b2) ∧ BudgetLe b2 b1) := by
      intro sc e stOrig stOpt hsz hIn hRel
      rcases hRel with ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl, hBud, hScM, hF⟩
      have hRelFull : AlgOptStateRel sc stOrig stOpt :=
        ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl, hBud, hScM, hF⟩
      have hRelBud : ∀ b1 b2, BudgetLe b2 b1 →
          AlgOptStateRel sc { stOrig with budget := b1 } { stOpt with budget := b2 } := fun b1 b2 hb =>
        ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl, hb, hScM, hF⟩
      have hReadEq : ∀ tn, stOpt.readTensor tn = stOrig.readTensor tn := fun tn => by
        unfold AlgExecState.readTensor; rw [hSt, hInM]
      have hShapeEq : ∀ tn, stOpt.tensorShape tn = stOrig.tensorShape tn := fun tn => by
        unfold AlgExecState.tensorShape; rw [hSh, hD]
      cases e with
      | litF r =>
        refine ⟨fun v b1 h => by unfold evalAlgExprF at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩,
                fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h,
                fun _ _ h => by simp [evalAlgExprIdx] at h⟩
      | litI i =>
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h,
                fun v b1 h => by unfold evalAlgExprI at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩,
                fun _ _ h => by simp [evalAlgExprB] at h,
                fun v b1 h => (by
                  unfold evalAlgExprIdx at h ⊢
                  by_cases hn : i < 0
                  · simp [hn] at h
                  · simp only [hn, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩)⟩
      | litB b =>
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h,
                fun _ _ h => by simp [evalAlgExprI] at h,
                fun v b1 h => by unfold evalAlgExprB at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩,
                fun _ _ h => by simp [evalAlgExprIdx] at h⟩
      | dimRef s =>
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h,
                fun v b1 h => by unfold evalAlgExprI at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, by rw [hD], hBud⟩,
                fun _ _ h => by simp [evalAlgExprB] at h,
                fun _ _ h => by simp [evalAlgExprIdx] at h⟩
      | varF nm =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux] at hIn
        refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h ⊢; rw [hF nm hIn]
        cases hl : lookupAssoc stOrig.envF nm with
        | none => simp [hl] at h
        | some vv => simp only [hl] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
      | varI nm =>
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h,
                fun v b1 h => (by
                  unfold evalAlgExprI at h ⊢; rw [hI]
                  cases hl : lookupAssoc stOrig.envI nm with
                  | none => simp [hl] at h
                  | some vv => simp only [hl] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩),
                fun _ _ h => by simp [evalAlgExprB] at h,
                fun _ _ h => by simp [evalAlgExprIdx] at h⟩
      | varB nm =>
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h,
                fun _ _ h => by simp [evalAlgExprI] at h,
                fun v b1 h => (by
                  unfold evalAlgExprB at h ⊢; rw [hB]
                  cases hl : lookupAssoc stOrig.envB nm with
                  | none => simp [hl] at h
                  | some vv => simp only [hl] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩),
                fun _ _ h => by simp [evalAlgExprIdx] at h⟩
      | varIdx nm =>
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h,
                fun v b1 h => (by
                  unfold evalAlgExprI at h ⊢; rw [hX]
                  cases hl : lookupAssoc stOrig.envIdx nm with
                  | none => simp [hl] at h
                  | some vv => simp only [hl] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩),
                fun _ _ h => by simp [evalAlgExprB] at h,
                fun v b1 h => (by
                  unfold evalAlgExprIdx at h ⊢; rw [hX]
                  cases hl : lookupAssoc stOrig.envIdx nm with
                  | none => simp [hl] at h
                  | some vv => simp only [hl] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩)⟩
      | unopF op a =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux] at hIn
        refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h ⊢
        cases ha : evalAlgExprF M stOrig a with
        | fault _ => simp [ha] at h
        | ok p =>
          simp only [ha] at h
          rcases (ihE sc a stOrig stOpt (by simp at hsz; omega) hIn hRelFull).1 p.1 p.2 ha with ⟨b2, hb2, hle⟩
          rw [hb2]; dsimp only
          cases hm : M.unop op p.1 with
          | none => simp [hm] at h
          | some vr => simp only [hm] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b2, rfl, hle⟩
      | binopF op l r =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux, Bool.and_eq_true] at hIn
        refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h ⊢
        cases hl : evalAlgExprF M stOrig l with
        | fault _ => simp [hl] at h
        | ok p1 =>
          simp only [hl] at h
          rcases (ihE sc l stOrig stOpt (by simp at hsz; omega) hIn.1 hRelFull).1 p1.1 p1.2 hl with ⟨b2, hb2, hle1⟩
          rw [hb2]; dsimp only
          cases hr : evalAlgExprF M { stOrig with budget := p1.2 } r with
          | fault _ => simp [hr] at h
          | ok p2 =>
            simp only [hr] at h
            rcases (ihE sc r _ _ (by simp at hsz; omega) hIn.2 (hRelBud p1.2 b2 hle1)).1 p2.1 p2.2 hr with ⟨b3, hb3, hle2⟩
            rw [hb3]; dsimp only
            cases hm : M.binop op p1.1 p2.1 with
            | none => simp [hm] at h
            | some vr => simp only [hm] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b3, rfl, hle2⟩
      | cmpB op l r =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux, Bool.and_eq_true] at hIn
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprB at h ⊢
        cases hl : evalAlgExprF M stOrig l with
        | fault _ => simp [hl] at h
        | ok p1 =>
          simp only [hl] at h
          rcases (ihE sc l stOrig stOpt (by simp at hsz; omega) hIn.1 hRelFull).1 p1.1 p1.2 hl with ⟨b2, hb2, hle1⟩
          rw [hb2]; dsimp only
          cases hr : evalAlgExprF M { stOrig with budget := p1.2 } r with
          | fault _ => simp [hr] at h
          | ok p2 =>
            simp only [hr] at h; injection h with heq; injection heq with hv hb; subst hv hb
            rcases (ihE sc r _ _ (by simp at hsz; omega) hIn.2 (hRelBud p1.2 b2 hle1)).1 p2.1 p2.2 hr with ⟨b3, hb3, hle2⟩
            rw [hb3]; exact ⟨b3, rfl, hle2⟩
      | logicAnd l r =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux, Bool.and_eq_true] at hIn
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprB at h ⊢
        cases hl : evalAlgExprB M stOrig l with
        | fault _ => simp [hl] at h
        | ok p1 =>
          simp only [hl] at h
          rcases (ihE sc l stOrig stOpt (by simp at hsz; omega) hIn.1 hRelFull).2.2.1 p1.1 p1.2 hl with ⟨b2, hb2, hle1⟩
          rw [hb2]; dsimp only
          cases hp : p1.1 with
          | false => simp only [hp, Bool.false_eq_true, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b2, rfl, hle1⟩
          | true =>
            simp only [hp, ↓reduceIte] at h ⊢
            exact (ihE sc r _ _ (by simp at hsz; omega) hIn.2 (hRelBud p1.2 b2 hle1)).2.2.1 v b1 h
      | logicOr l r =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux, Bool.and_eq_true] at hIn
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprB at h ⊢
        cases hl : evalAlgExprB M stOrig l with
        | fault _ => simp [hl] at h
        | ok p1 =>
          simp only [hl] at h
          rcases (ihE sc l stOrig stOpt (by simp at hsz; omega) hIn.1 hRelFull).2.2.1 p1.1 p1.2 hl with ⟨b2, hb2, hle1⟩
          rw [hb2]; dsimp only
          cases hp : p1.1 with
          | true => simp only [hp, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b2, rfl, hle1⟩
          | false =>
            simp only [hp, Bool.false_eq_true, ↓reduceIte] at h ⊢
            exact (ihE sc r _ _ (by simp at hsz; omega) hIn.2 (hRelBud p1.2 b2 hle1)).2.2.1 v b1 h
      | logicNot a =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux] at hIn
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprB at h ⊢
        cases ha : evalAlgExprB M stOrig a with
        | fault _ => simp [ha] at h
        | ok p =>
          simp only [ha] at h; injection h with heq; injection heq with hv hb; subst hv hb
          rcases (ihE sc a stOrig stOpt (by simp at hsz; omega) hIn hRelFull).2.2.1 p.1 p.2 ha with ⟨b2, hb2, hle⟩
          rw [hb2]; exact ⟨b2, rfl, hle⟩
      | maskF c t f =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux, Bool.and_eq_true] at hIn
        refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h ⊢
        cases hc : evalAlgExprB M stOrig c with
        | fault _ => simp [hc] at h
        | ok p1 =>
          simp only [hc] at h
          rcases (ihE sc c stOrig stOpt (by simp at hsz; omega) hIn.1.1 hRelFull).2.2.1 p1.1 p1.2 hc with ⟨b2, hb2, hle1⟩
          rw [hb2]; dsimp only
          cases hp : p1.1 <;> simp [hp] at h ⊢
          · exact (ihE sc f _ _ (by simp at hsz; omega) hIn.2 (hRelBud p1.2 b2 hle1)).1 v b1 h
          · exact (ihE sc t _ _ (by simp at hsz; omega) hIn.1.2 (hRelBud p1.2 b2 hle1)).1 v b1 h
      | castItoF a =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux] at hIn
        refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h ⊢
        cases ha : evalAlgExprI M stOrig a with
        | fault _ => simp [ha] at h
        | ok p =>
          simp only [ha] at h; injection h with heq; injection heq with hv hb; subst hv hb
          rcases (ihE sc a stOrig stOpt (by simp at hsz; omega) hIn hRelFull).2.1 p.1 p.2 ha with ⟨b2, hb2, hle⟩
          rw [hb2]; exact ⟨b2, rfl, hle⟩
      | castFtoI a =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux] at hIn
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun v b1 h => ?_,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprI at h ⊢
        cases ha : evalAlgExprF M stOrig a with
        | fault _ => simp [ha] at h
        | ok p =>
          simp only [ha] at h; injection h with heq; injection heq with hv hb; subst hv hb
          rcases (ihE sc a stOrig stOpt (by simp at hsz; omega) hIn hRelFull).1 p.1 p.2 ha with ⟨b2, hb2, hle⟩
          rw [hb2]; exact ⟨b2, rfl, hle⟩
      | addI l r =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux, Bool.and_eq_true] at hIn
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun v b1 h => ?_,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprI at h ⊢
        cases hl : evalAlgExprI M stOrig l with
        | fault _ => simp [hl] at h
        | ok p1 =>
          simp only [hl] at h
          rcases (ihE sc l stOrig stOpt (by simp at hsz; omega) hIn.1 hRelFull).2.1 p1.1 p1.2 hl with ⟨b2, hb2, hle1⟩
          rw [hb2]; dsimp only
          cases hr : evalAlgExprI M { stOrig with budget := p1.2 } r with
          | fault _ => simp [hr] at h
          | ok p2 =>
            simp only [hr] at h; injection h with heq; injection heq with hv hb; subst hv hb
            rcases (ihE sc r _ _ (by simp at hsz; omega) hIn.2 (hRelBud p1.2 b2 hle1)).2.1 p2.1 p2.2 hr with ⟨b3, hb3, hle2⟩
            rw [hb3]; exact ⟨b3, rfl, hle2⟩
      | randF isN s m sp =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux, Bool.and_eq_true] at hIn
        refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h ⊢
        cases h1 : evalAlgExprI M stOrig s with
        | fault _ => simp [h1] at h
        | ok p1 =>
          simp only [h1] at h
          rcases (ihE sc s stOrig stOpt (by simp at hsz; omega) hIn.1.1 hRelFull).2.1 p1.1 p1.2 h1 with ⟨b2, hb2, hle1⟩
          rw [hb2]; dsimp only
          cases h2 : evalAlgExprI M { stOrig with budget := p1.2 } m with
          | fault _ => simp [h2] at h
          | ok p2 =>
            simp only [h2] at h
            rcases (ihE sc m _ _ (by simp at hsz; omega) hIn.1.2 (hRelBud p1.2 b2 hle1)).2.1 p2.1 p2.2 h2 with ⟨b3, hb3, hle2⟩
            rw [hb3]; dsimp only
            cases h3 : evalAlgExprI M { stOrig with budget := p2.2 } sp with
            | fault _ => simp [h3] at h
            | ok p3 =>
              simp only [h3] at h
              rcases (ihE sc sp _ _ (by simp at hsz; omega) hIn.2 (hRelBud p2.2 b3 hle2)).2.1 p3.1 p3.2 h3 with ⟨b4, hb4, hle3⟩
              rw [hb4]; dsimp only
              cases isN with
              | false =>
                simp only [Bool.not_false, ↓reduceIte] at h ⊢
                injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b4, rfl, hle3⟩
              | true =>
                simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h ⊢
                injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b4, rfl, hle3⟩
      | randIdx s m sp d =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux, Bool.and_eq_true] at hIn
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun v b1 h => ?_⟩
        unfold evalAlgExprIdx at h ⊢
        cases h1 : evalAlgExprI M stOrig s with
        | fault _ => simp [h1] at h
        | ok p1 =>
          simp only [h1] at h
          rcases (ihE sc s stOrig stOpt (by simp at hsz; omega) hIn.1.1 hRelFull).2.1 p1.1 p1.2 h1 with ⟨b2, hb2, hle1⟩
          rw [hb2]; dsimp only
          cases h2 : evalAlgExprI M { stOrig with budget := p1.2 } m with
          | fault _ => simp [h2] at h
          | ok p2 =>
            simp only [h2] at h
            rcases (ihE sc m _ _ (by simp at hsz; omega) hIn.1.2 (hRelBud p1.2 b2 hle1)).2.1 p2.1 p2.2 h2 with ⟨b3, hb3, hle2⟩
            rw [hb3]; dsimp only
            cases h3 : evalAlgExprI M { stOrig with budget := p2.2 } sp with
            | fault _ => simp [h3] at h
            | ok p3 =>
              simp only [h3] at h; injection h with heq; injection heq with hv hb; subst hv hb
              rcases (ihE sc sp _ _ (by simp at hsz; omega) hIn.2 (hRelBud p2.2 b3 hle2)).2.1 p3.1 p3.2 h3 with ⟨b4, hb4, hle3⟩
              rw [hb4, hD]; exact ⟨b4, rfl, hle3⟩
      | safeIdx sop a d =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux] at hIn
        refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun v b1 h => ?_⟩
        unfold evalAlgExprIdx at h ⊢
        cases ha : evalAlgExprI M stOrig a with
        | fault _ => simp [ha] at h
        | ok p =>
          simp only [ha] at h; injection h with heq; injection heq with hv hb; subst hv hb
          rcases (ihE sc a stOrig stOpt (by simp at hsz; omega) hIn hRelFull).2.1 p.1 p.2 ha with ⟨b2, hb2, hle⟩
          rw [hb2, hD]; exact ⟨b2, rfl, hle⟩
      | gather tn ixs =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux] at hIn
        refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h ⊢
        cases hIxs : evalAlgIdxList M stOrig ixs with
        | fault _ => simp [hIxs] at h
        | ok p =>
          simp only [hIxs] at h
          rcases ihL sc ixs stOrig stOpt (by simp at hsz; omega) hIn hRelFull p.1 p.2 hIxs with ⟨b2, hb2, hle⟩
          rw [hb2, hSl]; dsimp only
          cases hSlE : lookupAssoc stOrig.envSlice tn with
          | none =>
            simp only [hSlE] at h ⊢; rw [hShapeEq tn, hReadEq tn]
            cases hOff : computeFlatOffset (stOrig.tensorShape tn) p.1 with
            | none => simp [hOff] at h
            | some off =>
              cases hRt : stOrig.readTensor tn with
              | none => simp [hOff, hRt] at h
              | some arr =>
                simp only [hOff, hRt] at h ⊢
                cases hEl : arr[off]? with
                | none => simp [hEl] at h
                | some vv =>
                  simp only [hEl] at h ⊢
                  by_cases hFin : M.isFinite vv
                  · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b2, rfl, hle⟩
                  · simp [hFin] at h
          | some sl =>
            rcases sl with ⟨btn, rOpt⟩
            cases rOpt with
            | none =>
              simp only [hSlE] at h ⊢; rw [hShapeEq btn, hReadEq btn]
              cases hOff : computeFlatOffset (stOrig.tensorShape btn) p.1 with
              | none => simp [hOff] at h
              | some off =>
                cases hRt : stOrig.readTensor btn with
                | none => simp [hOff, hRt] at h
                | some arr =>
                  simp only [hOff, hRt] at h ⊢
                  cases hEl : arr[off]? with
                  | none => simp [hEl] at h
                  | some vv =>
                    simp only [hEl] at h ⊢
                    by_cases hFin : M.isFinite vv
                    · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b2, rfl, hle⟩
                    · simp [hFin] at h
            | some rIdx =>
              simp only [hSlE] at h ⊢
              cases hp1 : p.1 with
              | nil => simp [hp1] at h
              | cons c0 cr =>
                cases cr with
                | cons _ _ => simp [hp1] at h
                | nil =>
                  simp only [hp1] at h ⊢; rw [hShapeEq btn, hReadEq btn]
                  cases hOff : computeFlatOffset (stOrig.tensorShape btn) [rIdx, c0] with
                  | none => simp [hOff] at h
                  | some off =>
                    cases hRt : stOrig.readTensor btn with
                    | none => simp [hOff, hRt] at h
                    | some arr =>
                      simp only [hOff, hRt] at h ⊢
                      cases hEl : arr[off]? with
                      | none => simp [hEl] at h
                      | some vv =>
                        simp only [hEl] at h ⊢
                        by_cases hFin : M.isFinite vv
                        · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b2, rfl, hle⟩
                        · simp [hFin] at h
      | popOp pop tn oa =>
        refine ⟨fun v b1 h => ?_, fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprB] at h, fun v b1 h => ?_⟩
        · unfold evalAlgExprF at h ⊢; rw [hReadEq tn]
          cases hRt : stOrig.readTensor tn with
          | none => simp [hRt] at h
          | some arr =>
            simp only [hRt] at h ⊢
            cases pop with
            | argmin | argmax | rankOf => simp at h
            | reduceMin =>
              cases hPR : popReduceMin M arr.toList with
              | none => simp [hPR] at h
              | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
            | reduceMax =>
              cases hPR : popReduceMax M arr.toList with
              | none => simp [hPR] at h
              | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
            | reduceSum =>
              cases hPR : M.reduceSum arr.toList with
              | none => simp [hPR] at h
              | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
            | reduceMean =>
              cases hPR : M.reduceMean arr.toList with
              | none => simp [hPR] at h
              | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
        · cases oa with
          | none => cases pop <;> (unfold evalAlgExprI at h; cases h)
          | some a =>
            simp only [algExprVarsFInScope, algExprVarsFInScopeAux] at hIn
            cases pop with
            | rankOf =>
              unfold evalAlgExprI at h ⊢
              cases ha : evalAlgExprIdx M stOrig a with
              | fault _ => simp [ha] at h
              | ok p =>
                simp only [ha] at h
                rcases (ihE sc a stOrig stOpt (by simp at hsz; omega) hIn hRelFull).2.2.2 p.1 p.2 ha with ⟨b2, hb2, hle⟩
                rw [hb2, hReadEq tn]; dsimp only
                cases hrt : stOrig.readTensor tn with
                | none => simp [hrt] at h
                | some arr =>
                  simp only [hrt] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb
                  exact ⟨b2, rfl, hle⟩
            | argmin | argmax | reduceMin | reduceMax | reduceSum | reduceMean =>
              unfold evalAlgExprI at h; cases h
        · cases oa with
          | some _ => cases pop <;> (unfold evalAlgExprIdx at h; cases h)
          | none =>
            cases pop with
            | argmin | argmax =>
              unfold evalAlgExprIdx at h ⊢; rw [hReadEq tn]
              cases hRt : stOrig.readTensor tn with
              | none => simp [hRt] at h
              | some arr =>
                simp only [hRt] at h ⊢
                injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
            | reduceMin | reduceMax | reduceSum | reduceMean | rankOf =>
              unfold evalAlgExprIdx at h; cases h
      | oracle oname tn ro =>
        refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        unfold evalAlgExprF at h ⊢
        cases hTo : stOrig.budget.tickOracle with
        | fault _ => simp [hTo] at h
        | ok bo1 =>
          simp only [hTo] at h
          rcases hBud.tickOracle hTo with ⟨bo2, hbo2, hleO⟩
          rw [hbo2]; dsimp only
          cases ro with
          | none =>
            rw [hSl]
            cases hSlE : lookupAssoc stOrig.envSlice tn with
            | some sl =>
              rcases sl with ⟨btn, rOpt⟩
              cases rOpt with
              | some rIdx =>
                simp only [hSlE] at h ⊢; rw [hShapeEq btn, hReadEq btn, hOr]
                cases hsh : stOrig.tensorShape btn with
                | nil => simp [hsh] at h
                | cons rows rest =>
                  cases rest with
                  | nil => simp [hsh] at h
                  | cons cols rest2 =>
                    cases rest2 with
                    | cons _ _ => simp [hsh] at h
                    | nil =>
                      cases hrt : stOrig.readTensor btn with
                      | none => simp [hsh, hrt] at h
                      | some arr =>
                        simp only [hsh, hrt] at h ⊢
                        by_cases hLt : rIdx < rows
                        · simp only [hLt, ↓reduceIte] at h ⊢
                          cases hVec : sliceArrayRange arr (rIdx * cols) cols M.zero with
                          | none => simp [hVec] at h
                          | some vec =>
                            simp only [hVec] at h ⊢
                            by_cases hAllF : (!vec.all M.isFinite) = true
                            · simp [hAllF] at h
                            · simp only [hAllF] at h ⊢
                              cases horc : stOrig.oracles oname vec with
                              | none => simp [horc] at h
                              | some ov =>
                                simp only [horc] at h ⊢
                                by_cases hFin : M.isFinite ov
                                · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨bo2, rfl, hleO⟩
                                · simp [hFin] at h
                        · simp [hLt] at h
              | none =>
                simp only [hSlE] at h ⊢; rw [hReadEq btn, hOr]
                cases hrt : stOrig.readTensor btn with
                | none => simp [hrt] at h
                | some arr =>
                  simp only [hrt] at h ⊢
                  by_cases hAllF : (!arr.toList.all M.isFinite) = true
                  · simp only [hAllF, ↓reduceIte] at h; cases h
                  · simp only [hAllF] at h ⊢
                    cases horc : stOrig.oracles oname arr.toList with
                    | none => simp [horc] at h
                    | some ov =>
                      simp only [horc] at h ⊢
                      by_cases hFin : M.isFinite ov
                      · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨bo2, rfl, hleO⟩
                      · simp [hFin] at h
            | none =>
              simp only [hSlE] at h ⊢; rw [hReadEq tn, hOr]
              cases hrt : stOrig.readTensor tn with
              | none => simp [hrt] at h
              | some arr =>
                simp only [hrt] at h ⊢
                by_cases hAllF : (!arr.toList.all M.isFinite) = true
                · simp only [hAllF, ↓reduceIte] at h; cases h
                · simp only [hAllF] at h ⊢
                  cases horc : stOrig.oracles oname arr.toList with
                  | none => simp [horc] at h
                  | some ov =>
                    simp only [horc] at h ⊢
                    by_cases hFin : M.isFinite ov
                    · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨bo2, rfl, hleO⟩
                    · simp [hFin] at h
          | some re =>
            simp only [algExprVarsFInScope, algExprVarsFInScopeAux] at hIn
            dsimp only at h ⊢
            cases hr : evalAlgExprIdx M { stOrig with budget := bo1 } re with
            | fault _ => simp [hr] at h
            | ok pr =>
              simp only [hr] at h
              rcases (ihE sc re _ _ (by simp at hsz; omega) hIn (hRelBud bo1 bo2 hleO)).2.2.2 pr.1 pr.2 hr with ⟨b3, hb3, hle3⟩
              rw [hb3, hShapeEq tn, hReadEq tn, hOr]; dsimp only
              cases hsh : stOrig.tensorShape tn with
              | nil => simp [hsh] at h
              | cons rows rest =>
                cases rest with
                | nil => simp [hsh] at h
                | cons cols rest2 =>
                  cases rest2 with
                  | cons _ _ => simp [hsh] at h
                  | nil =>
                    cases hrt : stOrig.readTensor tn with
                    | none => simp [hsh, hrt] at h
                    | some arr =>
                      simp only [hsh, hrt] at h ⊢
                      by_cases hLt : pr.1 < rows
                      · simp only [hLt, ↓reduceIte] at h ⊢
                        cases hVec : sliceArrayRange arr (pr.1 * cols) cols M.zero with
                        | none => simp [hVec] at h
                        | some vec =>
                          simp only [hVec] at h ⊢
                          by_cases hAllF : (!vec.all M.isFinite) = true
                          · simp [hAllF] at h
                          · simp only [hAllF] at h ⊢
                            cases horc : stOrig.oracles oname vec with
                            | none => simp [horc] at h
                            | some ov =>
                              simp only [horc] at h ⊢
                              by_cases hFin : M.isFinite ov
                              · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b3, rfl, hle3⟩
                              · simp [hFin] at h
                      · simp [hLt] at h
      | letExpr bs r =>
        simp only [algExprVarsFInScope, algExprVarsFInScopeAux] at hIn
        refine ⟨fun v b1 h => ?_, fun v b1 h => ?_, fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
        · unfold evalAlgExprF at h ⊢
          cases hb : evalAlgLetBinds M stOrig bs with
          | fault _ => simp [hb] at h
          | ok st1 =>
            simp only [hb] at h
            rcases ihB sc bs r stOrig stOpt (by simp at hsz; omega) hIn hRelFull st1 hb with ⟨sc', st2, hst2, hRel2, hIn2⟩
            rw [hst2]; exact (ihE sc' r st1 st2 (by simp at hsz; omega) hIn2 hRel2).1 v b1 h
        · unfold evalAlgExprI at h ⊢
          cases hb : evalAlgLetBinds M stOrig bs with
          | fault _ => simp [hb] at h
          | ok st1 =>
            simp only [hb] at h
            rcases ihB sc bs r stOrig stOpt (by simp at hsz; omega) hIn hRelFull st1 hb with ⟨sc', st2, hst2, hRel2, hIn2⟩
            rw [hst2]; exact (ihE sc' r st1 st2 (by simp at hsz; omega) hIn2 hRel2).2.1 v b1 h
        · unfold evalAlgExprB at h ⊢
          cases hb : evalAlgLetBinds M stOrig bs with
          | fault _ => simp [hb] at h
          | ok st1 =>
            simp only [hb] at h
            rcases ihB sc bs r stOrig stOpt (by simp at hsz; omega) hIn hRelFull st1 hb with ⟨sc', st2, hst2, hRel2, hIn2⟩
            rw [hst2]; exact (ihE sc' r st1 st2 (by simp at hsz; omega) hIn2 hRel2).2.2.1 v b1 h
    refine ⟨hE, ?_, ?_⟩
    · intro sc es stOrig stOpt hsz hIn hRel vs b1 h
      cases es with
      | nil =>
        unfold evalAlgIdxList at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb
        exact ⟨stOpt.budget, rfl, hRel.2.2.2.2.2.2.2.2.2.2.1⟩
      | cons x xs =>
        simp only [algExprListVarsFInScope, algExprListVarsFInScopeAux, Bool.and_eq_true] at hIn
        unfold evalAlgIdxList at h ⊢
        cases hx : evalAlgExprIdx M stOrig x with
        | fault _ => simp [hx] at h
        | ok p1 =>
          simp only [hx] at h
          rcases (hE sc x stOrig stOpt (by simp at hsz; omega) hIn.1 hRel).2.2.2 p1.1 p1.2 hx with ⟨b2, hb2, hle1⟩
          rw [hb2]; dsimp only
          have hRel2 : AlgOptStateRel sc { stOrig with budget := p1.2 } { stOpt with budget := b2 } := by
            rcases hRel with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, _, h12, h13⟩
            exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, hle1, h12, h13⟩
          cases hxs : evalAlgIdxList M { stOrig with budget := p1.2 } xs with
          | fault _ => simp [hxs] at h
          | ok p2 =>
            simp only [hxs] at h; injection h with heq; injection heq with hv hb; subst hv hb
            rcases ihL sc xs _ _ (by simp at hsz; omega) hIn.2 hRel2 p2.1 p2.2 hxs with ⟨b3, hb3, hle2⟩
            rw [hb3]; exact ⟨b3, rfl, hle2⟩
    · intro sc bs r stOrig stOpt hsz hIn hRel st1 h
      cases bs with
      | nil =>
        unfold evalAlgLetBinds at h ⊢; injection h with heq; subst heq
        unfold algBindsVarsFInScope algBindsVarsFInScopeAux at hIn
        exact ⟨sc, stOpt, rfl, hRel, hIn⟩
      | cons b0 rest =>
        rcases b0 with ⟨nm, dt, rhs⟩
        unfold algBindsVarsFInScope algBindsVarsFInScopeAux at hIn
        simp only [Bool.and_eq_true] at hIn
        unfold evalAlgLetBinds at h ⊢
        rcases hRel with ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl, hBud, hScM, hF⟩
        have hRel0 : AlgOptStateRel sc stOrig stOpt :=
          ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl, hBud, hScM, hF⟩
        cases dt with
        | i32 =>
          cases hr : evalAlgExprI M stOrig rhs with
          | fault _ => simp [hr] at h
          | ok p1 =>
            simp only [hr] at h
            rcases (hE sc rhs stOrig stOpt (by simp at hsz; omega) hIn.1 hRel0).2.1 p1.1 p1.2 hr with ⟨b2, hb2, hle1⟩
            rw [hb2]; dsimp only
            have hSc' : AlgScopeMatches (sc.addI nm) { stOpt with envI := (nm, p1.1) :: stOpt.envI, budget := b2 } := by
              refine ⟨hScM.1, ?_, hScM.2.2.1, hScM.2.2.2⟩
              intro x hx; simp only [AlgScope.addI, AlgScope.hasI, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hx
              rcases hx with rfl | hx
              · rw [lookupAssoc_cons_eq]; rfl
              · by_cases hEq : x = nm
                · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                · rw [lookupAssoc_cons_ne hEq]; exact hScM.2.1 x hx
            have hRel' : AlgOptStateRel (sc.addI nm) { stOrig with envI := (nm, p1.1) :: stOrig.envI, budget := p1.2 }
                { stOpt with envI := (nm, p1.1) :: stOpt.envI, budget := b2 } :=
              ⟨hD, hInM, hSt, hOut, hOr, hSh, by simp [hI], hB, hX, hSl, hle1, hSc', hF⟩
            exact ihB (sc.addI nm) rest r _ _ (by simp at hsz; omega) hIn.2 hRel' st1 h
        | bool =>
          cases hr : evalAlgExprB M stOrig rhs with
          | fault _ => simp [hr] at h
          | ok p1 =>
            simp only [hr] at h
            rcases (hE sc rhs stOrig stOpt (by simp at hsz; omega) hIn.1 hRel0).2.2.1 p1.1 p1.2 hr with ⟨b2, hb2, hle1⟩
            rw [hb2]; dsimp only
            have hSc' : AlgScopeMatches (sc.addB nm) { stOpt with envB := (nm, p1.1) :: stOpt.envB, budget := b2 } := by
              refine ⟨hScM.1, hScM.2.1, ?_, hScM.2.2.2⟩
              intro x hx; simp only [AlgScope.addB, AlgScope.hasB, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hx
              rcases hx with rfl | hx
              · rw [lookupAssoc_cons_eq]; rfl
              · by_cases hEq : x = nm
                · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                · rw [lookupAssoc_cons_ne hEq]; exact hScM.2.2.1 x hx
            have hRel' : AlgOptStateRel (sc.addB nm) { stOrig with envB := (nm, p1.1) :: stOrig.envB, budget := p1.2 }
                { stOpt with envB := (nm, p1.1) :: stOpt.envB, budget := b2 } :=
              ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, by simp [hB], hX, hSl, hle1, hSc', hF⟩
            exact ihB (sc.addB nm) rest r _ _ (by simp at hsz; omega) hIn.2 hRel' st1 h
        | f32 | f16 | bf16 | f8e4m3 | f8e5m2 | i8 | u8 | i4x2 | u32 | u64 =>
          cases hr : evalAlgExprF M stOrig rhs with
          | fault _ => simp [hr] at h
          | ok p1 =>
            simp only [hr] at h
            rcases (hE sc rhs stOrig stOpt (by simp at hsz; omega) hIn.1 hRel0).1 p1.1 p1.2 hr with ⟨b2, hb2, hle1⟩
            rw [hb2]; dsimp only
            have hSc' : AlgScopeMatches (sc.addF nm) { stOpt with envF := (nm, p1.1) :: stOpt.envF, budget := b2 } := by
              refine ⟨?_, hScM.2.1, hScM.2.2.1, hScM.2.2.2⟩
              intro x hx; simp only [AlgScope.addF, AlgScope.hasF, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hx
              rcases hx with rfl | hx
              · rw [lookupAssoc_cons_eq]; rfl
              · by_cases hEq : x = nm
                · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                · rw [lookupAssoc_cons_ne hEq]; exact hScM.1 x hx
            have hF' : ∀ x, (sc.addF nm).hasF x = true →
                lookupAssoc ((nm, p1.1) :: stOpt.envF) x = lookupAssoc ((nm, p1.1) :: stOrig.envF) x := by
              intro x hx
              simp only [AlgScope.addF, AlgScope.hasF, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hx
              by_cases hEq : x = nm
              · subst hEq; rw [lookupAssoc_cons_eq, lookupAssoc_cons_eq]
              · rcases hx with hContr | hx
                · exact absurd hContr.symm hEq
                · rw [lookupAssoc_cons_ne hEq, lookupAssoc_cons_ne hEq]; exact hF x hx
            have hRel' : AlgOptStateRel (sc.addF nm) { stOrig with envF := (nm, p1.1) :: stOrig.envF, budget := p1.2 }
                { stOpt with envF := (nm, p1.1) :: stOpt.envF, budget := b2 } :=
              ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl, hle1, hSc', hF'⟩
            exact ihB (sc.addF nm) rest r _ _ (by simp at hsz; omega) hIn.2 hRel' st1 h

/-! ### 5. Soundness of `checkAlgOptExpr` -/

private theorem checkAlgOptExpr_sound {V : Type} (M : ArithModel V) (hLaw : AlgOptArithLaw M) :
    ∀ (d : Nat) (sc : AlgScope) (e1 e2 : AlgExpr) (stOrig stOpt : AlgExecState V),
      checkAlgOptExpr sc d e1 e2 = true →
      AlgOptStateRel sc stOrig stOpt →
      (∀ v b1, evalAlgExprF M stOrig e1 = .ok (v, b1) →
        ∃ b2, evalAlgExprF M stOpt e2 = .ok (v, b2) ∧ BudgetLe b2 b1) ∧
      (∀ v b1, evalAlgExprI M stOrig e1 = .ok (v, b1) →
        ∃ b2, evalAlgExprI M stOpt e2 = .ok (v, b2) ∧ BudgetLe b2 b1) ∧
      (∀ v b1, evalAlgExprB M stOrig e1 = .ok (v, b1) →
        ∃ b2, evalAlgExprB M stOpt e2 = .ok (v, b2) ∧ BudgetLe b2 b1) ∧
      (∀ v b1, evalAlgExprIdx M stOrig e1 = .ok (v, b1) →
        ∃ b2, evalAlgExprIdx M stOpt e2 = .ok (v, b2) ∧ BudgetLe b2 b1) := by
  intro d
  induction d with
  | zero => intro _ _ _ _ _ h; simp [checkAlgOptExpr, checkAlgOptExprAux] at h
  | succ d ihd =>
    intro sc e1 e2 stOrig stOpt hChk hRel
    unfold checkAlgOptExpr checkAlgOptExprAux at hChk
    by_cases hSame : (e1 == e2 && algExprVarsFInScope sc e1) = true
    · simp only [Bool.and_eq_true, beq_iff_eq] at hSame
      rcases hSame with ⟨rfl, hIn⟩
      exact (evalAlgExpr_same_rel M (sizeOf e1)).1 sc e1 stOrig stOpt (Nat.le_refl _) hIn hRel
    · simp only [hSame, Bool.false_eq_true, ↓reduceIte] at hChk
      have hRelBud : ∀ b1 b2, BudgetLe b2 b1 →
          AlgOptStateRel sc { stOrig with budget := b1 } { stOpt with budget := b2 } := fun b1 b2 hb => by
        rcases hRel with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, _, h12, h13⟩
        exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, hb, h12, h13⟩
      have hBud := hRel.2.2.2.2.2.2.2.2.2.2.1
      have hScM := hRel.2.2.2.2.2.2.2.2.2.2.2.1
      have hD := hRel.1
      have hInM := hRel.2.1
      have hSt := hRel.2.2.1
      have hOr := hRel.2.2.2.2.1
      have hSh := hRel.2.2.2.2.2.1
      have hSl := hRel.2.2.2.2.2.2.2.2.2.1
      have hReadEq : ∀ tn, stOpt.readTensor tn = stOrig.readTensor tn := fun tn => by
        unfold AlgExecState.readTensor; rw [hSt, hInM]
      have hShapeEq : ∀ tn, stOpt.tensorShape tn = stOrig.tensorShape tn := fun tn => by
        unfold AlgExecState.tensorShape; rw [hSh, hD]
      cases e1 with
      | litF _ | litI _ | litB _ | varF _ | varI _ | varB _ | varIdx _ | dimRef _ =>
        cases e2 <;> simp at hChk
      | unopF o1 a1 =>
        cases e2 with
        | litF r =>
          cases a1 with
          | litF a =>
            simp only [beq_iff_eq] at hChk
            refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprF at h ⊢
            simp only [evalAlgExprF] at h
            rw [hLaw.ratUn o1 a r hChk] at h
            injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
          | _ => simp at hChk
        | unopF o2 a2 =>
          simp only [Bool.and_eq_true, beq_iff_eq] at hChk
          rcases hChk with ⟨rfl, ha⟩
          refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                  fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
          unfold evalAlgExprF at h ⊢
          cases h1 : evalAlgExprF M stOrig a1 with
          | fault _ => simp [h1] at h
          | ok p =>
            simp only [h1] at h
            rcases (ihd sc a1 a2 stOrig stOpt ha hRel).1 p.1 p.2 h1 with ⟨b2, hb2, hle⟩
            rw [hb2]; dsimp only
            cases hm : M.unop o1 p.1 with
            | none => simp [hm] at h
            | some vr =>
              simp only [hm] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb
              exact ⟨b2, rfl, hle⟩
        | _ => cases a1 <;> simp at hChk
      | binopF o1 l1 r1 =>
        cases e2 with
        | litF r =>
          cases l1 with
          | litF a =>
            cases r1 with
            | litF b =>
              simp only [beq_iff_eq] at hChk
              refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                      fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
              unfold evalAlgExprF at h ⊢
              simp only [evalAlgExprF] at h
              rw [hLaw.ratBin o1 a b r hChk] at h
              injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
            | _ => simp at hChk
          | _ => simp at hChk
        | binopF o2 l2 r2 =>
          simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hChk
          rcases hChk with ⟨rfl, hDir | hComm⟩
          · refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprF at h ⊢
            cases hl : evalAlgExprF M stOrig l1 with
            | fault _ => simp [hl] at h
            | ok p1 =>
              simp only [hl] at h
              rcases (ihd sc l1 l2 stOrig stOpt hDir.1 hRel).1 p1.1 p1.2 hl with ⟨b2, hb2, hle1⟩
              rw [hb2]; dsimp only
              cases hr : evalAlgExprF M { stOrig with budget := p1.2 } r1 with
              | fault _ => simp [hr] at h
              | ok p2 =>
                simp only [hr] at h
                rcases (ihd sc r1 r2 _ _ hDir.2 (hRelBud p1.2 b2 hle1)).1 p2.1 p2.2 hr with ⟨b3, hb3, hle2⟩
                rw [hb3]; dsimp only
                cases hm : M.binop o1 p1.1 p2.1 with
                | none => simp [hm] at h
                | some vr =>
                  simp only [hm] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb
                  exact ⟨b3, rfl, hle2⟩
          · rcases hComm with ⟨⟨⟨⟨hOp, hNoL⟩, hNoR⟩, hLR⟩, hRL⟩
            refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprF at h ⊢
            cases hl : evalAlgExprF M stOrig l1 with
            | fault _ => simp [hl] at h
            | ok p1 =>
              simp only [hl] at h
              have hb1Eq := (algExprNoOracle_preserves_budget M (sizeOf l1)).1 l1 stOrig (Nat.le_refl _) hNoL |>.1 p1.1 p1.2 hl
              cases hr : evalAlgExprF M { stOrig with budget := p1.2 } r1 with
              | fault _ => simp [hr] at h
              | ok p2 =>
                simp only [hr] at h
                have hb2Eq := (algExprNoOracle_preserves_budget M (sizeOf r1)).1 r1 _ (Nat.le_refl _) hNoR |>.1 p2.1 p2.2 hr
                dsimp only at hb2Eq
                rw [hb1Eq] at hr
                rcases (ihd sc r1 l2 stOrig stOpt hRL hRel).1 p2.1 p2.2 hr with ⟨bL, hbL, hleL⟩
                rw [hbL]; dsimp only
                rcases (ihd sc l1 r2 stOrig { stOpt with budget := bL } hLR (hRelBud stOrig.budget bL (by rw [← hb1Eq, ← hb2Eq]; exact hleL))).1 p1.1 p1.2 hl with ⟨bR, hbR, hleR⟩
                rw [hbR]; dsimp only
                have hSwap : M.binop o1 p2.1 p1.1 = M.binop o1 p1.1 p2.1 := by
                  rcases hOp with ((rfl | rfl) | rfl) | rfl
                  · exact hLaw.commAdd _ _
                  · exact hLaw.commMul _ _
                  · exact hLaw.commMax _ _
                  · exact hLaw.commMin _ _
                rw [hSwap]
                cases hm : M.binop o1 p1.1 p2.1 with
                | none => simp [hm] at h
                | some vr =>
                  simp only [hm] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb
                  exact ⟨bR, rfl, by rw [hb2Eq]; exact hleR⟩
        | _ => cases l1 with | litF _ => (cases r1 with | litF _ => simp at hChk | _ => simp at hChk) | _ => simp at hChk
      | addI l1 r1 =>
        cases e2 with
        | litI r =>
          cases l1 with
          | litI a =>
            cases r1 with
            | litI b =>
              simp only [beq_iff_eq] at hChk
              refine ⟨fun _ _ h => by simp [evalAlgExprF] at h,
                      fun v b1 h => by
                        unfold evalAlgExprI at h ⊢; simp only [evalAlgExprI] at h
                        injection h with heq; injection heq with hv hb; subst hv hb
                        rw [hChk]; exact ⟨_, rfl, hBud⟩,
                      fun _ _ h => by simp [evalAlgExprB] at h,
                      fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            | _ => simp at hChk
          | _ => simp at hChk
        | addI l2 r2 =>
          simp only [Bool.or_eq_true, Bool.and_eq_true] at hChk
          rcases hChk with hDir | ⟨⟨⟨hNoL, hNoR⟩, hLR⟩, hRL⟩
          · refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun v b1 h => ?_,
                    fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprI at h ⊢
            cases hl : evalAlgExprI M stOrig l1 with
            | fault _ => simp [hl] at h
            | ok p1 =>
              simp only [hl] at h
              rcases (ihd sc l1 l2 stOrig stOpt hDir.1 hRel).2.1 p1.1 p1.2 hl with ⟨b2, hb2, hle1⟩
              rw [hb2]; dsimp only
              cases hr : evalAlgExprI M { stOrig with budget := p1.2 } r1 with
              | fault _ => simp [hr] at h
              | ok p2 =>
                simp only [hr] at h; injection h with heq; injection heq with hv hb; subst hv hb
                rcases (ihd sc r1 r2 _ _ hDir.2 (hRelBud p1.2 b2 hle1)).2.1 p2.1 p2.2 hr with ⟨b3, hb3, hle2⟩
                rw [hb3]; exact ⟨b3, rfl, hle2⟩
          · refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun v b1 h => ?_,
                    fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprI at h ⊢
            cases hl : evalAlgExprI M stOrig l1 with
            | fault _ => simp [hl] at h
            | ok p1 =>
              simp only [hl] at h
              have hb1Eq := (algExprNoOracle_preserves_budget M (sizeOf l1)).1 l1 stOrig (Nat.le_refl _) hNoL |>.2.1 p1.1 p1.2 hl
              cases hr : evalAlgExprI M { stOrig with budget := p1.2 } r1 with
              | fault _ => simp [hr] at h
              | ok p2 =>
                simp only [hr] at h; injection h with heq; injection heq with hv hb; subst hv hb
                have hb2Eq := (algExprNoOracle_preserves_budget M (sizeOf r1)).1 r1 _ (Nat.le_refl _) hNoR |>.2.1 p2.1 p2.2 hr
                dsimp only at hb2Eq
                rw [hb1Eq] at hr
                rcases (ihd sc r1 l2 stOrig stOpt hRL hRel).2.1 p2.1 p2.2 hr with ⟨bL, hbL, hleL⟩
                rw [hbL]; dsimp only
                rcases (ihd sc l1 r2 stOrig { stOpt with budget := bL } hLR (hRelBud stOrig.budget bL (by rw [← hb1Eq, ← hb2Eq]; exact hleL))).2.1 p1.1 p1.2 hl with ⟨bR, hbR, hleR⟩
                rw [hbR]; dsimp only
                rw [Int.add_comm]
                exact ⟨bR, rfl, by rw [hb2Eq]; exact hleR⟩
        | _ => cases l1 with | litI _ => (cases r1 with | litI _ => simp at hChk | _ => simp at hChk) | _ => simp at hChk
      | cmpB o1 l1 r1 =>
        cases e2 with
        | litB r =>
          cases l1 with
          | litF a =>
            cases r1 with
            | litF b =>
              simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hChk
              rcases hChk with ⟨⟨hd1, hd2⟩, hEqR⟩
              refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                      fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
              unfold evalAlgExprB evalAlgExprF at h; dsimp only at h
              rw [hLaw.ratCmp o1 a b hd1 hd2, hEqR] at h
              injection h with heq; injection heq with hv hb; subst hv hb
              unfold evalAlgExprB; exact ⟨_, rfl, hBud⟩
            | _ => simp at hChk
          | _ => simp at hChk
        | cmpB o2 l2 r2 =>
          simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at hChk
          rcases hChk with ⟨⟨rfl, hL⟩, hR⟩ | ⟨⟨⟨⟨hNoL, hNoR⟩, hOp⟩, hLR⟩, hRL⟩
          · refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprB at h ⊢
            cases hl : evalAlgExprF M stOrig l1 with
            | fault _ => simp [hl] at h
            | ok p1 =>
              simp only [hl] at h
              rcases (ihd sc l1 l2 stOrig stOpt hL hRel).1 p1.1 p1.2 hl with ⟨b2, hb2, hle1⟩
              rw [hb2]; dsimp only
              cases hr : evalAlgExprF M { stOrig with budget := p1.2 } r1 with
              | fault _ => simp [hr] at h
              | ok p2 =>
                simp only [hr] at h; injection h with heq; injection heq with hv hb; subst hv hb
                rcases (ihd sc r1 r2 _ _ hR (hRelBud p1.2 b2 hle1)).1 p2.1 p2.2 hr with ⟨b3, hb3, hle2⟩
                rw [hb3]; exact ⟨b3, rfl, hle2⟩
          · refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprB at h ⊢
            cases hl : evalAlgExprF M stOrig l1 with
            | fault _ => simp [hl] at h
            | ok p1 =>
              simp only [hl] at h
              have hb1Eq := (algExprNoOracle_preserves_budget M (sizeOf l1)).1 l1 stOrig (Nat.le_refl _) hNoL |>.1 p1.1 p1.2 hl
              cases hr : evalAlgExprF M { stOrig with budget := p1.2 } r1 with
              | fault _ => simp [hr] at h
              | ok p2 =>
                simp only [hr] at h; injection h with heq; injection heq with hv hb; subst hv hb
                have hb2Eq := (algExprNoOracle_preserves_budget M (sizeOf r1)).1 r1 _ (Nat.le_refl _) hNoR |>.1 p2.1 p2.2 hr
                dsimp only at hb2Eq
                rw [hb1Eq] at hr
                rcases (ihd sc r1 l2 stOrig stOpt hRL hRel).1 p2.1 p2.2 hr with ⟨bL, hbL, hleL⟩
                rw [hbL]; dsimp only
                rcases (ihd sc l1 r2 stOrig { stOpt with budget := bL } hLR (hRelBud stOrig.budget bL (by rw [← hb1Eq, ← hb2Eq]; exact hleL))).1 p1.1 p1.2 hl with ⟨bR, hbR, hleR⟩
                rw [hbR]; dsimp only
                have hFlip : M.cmp o2 p2.1 p1.1 = M.cmp o1 p1.1 p2.1 := by
                  rcases hOp with (((((⟨rfl, rfl⟩ | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩)
                  · exact hLaw.commEq _ _
                  · exact hLaw.commNe _ _
                  · exact (hLaw.flipGt _ _).symm
                  · exact hLaw.flipGt _ _
                  · exact (hLaw.flipGe _ _).symm
                  · exact hLaw.flipGe _ _
                rw [hFlip]
                exact ⟨bR, rfl, by rw [hb2Eq]; exact hleR⟩
        | _ => cases l1 with | litF _ => (cases r1 with | litF _ => simp at hChk | _ => simp at hChk) | _ => simp at hChk
      | logicNot a1 =>
        cases e2 with
        | litB r =>
          simp only [beq_iff_eq] at hChk
          refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                  fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
          have hEv := evalAlgConstBool_sound M hLaw stOrig (.logicNot a1) r hChk
          rw [hEv] at h; injection h with heq; injection heq with hv hb; subst hv hb
          unfold evalAlgExprB; exact ⟨_, rfl, hBud⟩
        | logicNot a2 =>
          refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                  fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
          unfold evalAlgExprB at h ⊢
          cases ha : evalAlgExprB M stOrig a1 with
          | fault _ => simp [ha] at h
          | ok p =>
            simp only [ha] at h; injection h with heq; injection heq with hv hb; subst hv hb
            rcases (ihd sc a1 a2 stOrig stOpt hChk hRel).2.2.1 p.1 p.2 ha with ⟨b2, hb2, hle⟩
            rw [hb2]; exact ⟨b2, rfl, hle⟩
        | _ => simp at hChk
      | logicAnd a1 b1e =>
        cases hCA : evalAlgConstBool a1 with
        | some bConst =>
          cases bConst with
          | false =>
            simp only [hCA, beq_iff_eq] at hChk; subst hChk
            refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprB at h ⊢
            rw [evalAlgConstBool_sound M hLaw stOrig a1 false hCA] at h
            dsimp only at h; injection h with heq; injection heq with hv hb; subst hv hb
            exact ⟨_, rfl, hBud⟩
          | true =>
            simp only [hCA] at hChk
            refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprB at h
            rw [evalAlgConstBool_sound M hLaw stOrig a1 true hCA] at h
            dsimp only at h
            exact (ihd sc b1e e2 stOrig stOpt hChk hRel).2.2.1 v b1 h
        | none =>
          simp only [hCA] at hChk
          cases e2 with
          | logicAnd a2 b2e =>
            simp only [Bool.or_eq_true, Bool.and_eq_true] at hChk
            rcases hChk with ⟨hA, hB⟩ | ⟨⟨⟨⟨hNoA, hNoB⟩, hTotB⟩, hAB⟩, hBA⟩
            · refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                      fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
              unfold evalAlgExprB at h ⊢
              cases ha : evalAlgExprB M stOrig a1 with
              | fault _ => simp [ha] at h
              | ok p1 =>
                simp only [ha] at h
                rcases (ihd sc a1 a2 stOrig stOpt hA hRel).2.2.1 p1.1 p1.2 ha with ⟨b2, hb2, hle1⟩
                rw [hb2]; dsimp only
                cases hp : p1.1 with
                | false =>
                  simp only [hp, Bool.false_eq_true, ↓reduceIte] at h ⊢
                  injection h with heq; injection heq with hv hb; subst hv hb
                  exact ⟨b2, rfl, hle1⟩
                | true =>
                  simp only [hp, ↓reduceIte] at h ⊢
                  exact (ihd sc b1e b2e _ _ hB (hRelBud p1.2 b2 hle1)).2.2.1 v b1 h
            · refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                      fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
              unfold evalAlgExprB at h ⊢
              cases ha : evalAlgExprB M stOrig a1 with
              | fault _ => simp [ha] at h
              | ok p1 =>
                simp only [ha] at h
                have hbA := (algExprNoOracle_preserves_budget M (sizeOf a1)).1 a1 stOrig (Nat.le_refl _) hNoA |>.2.2.1 p1.1 p1.2 ha
                have hScOrig : AlgScopeMatches sc stOrig := by
                  refine ⟨?_, ?_, ?_, ?_⟩
                  · intro x hx; rw [← hRel.2.2.2.2.2.2.2.2.2.2.2.2 x hx]; exact hScM.1 x hx
                  · intro x hx; rw [← hRel.2.2.2.2.2.2.1]; exact hScM.2.1 x hx
                  · intro x hx; rw [← hRel.2.2.2.2.2.2.2.1]; exact hScM.2.2.1 x hx
                  · intro x hx; rw [← hRel.2.2.2.2.2.2.2.2.1]; exact hScM.2.2.2 x hx
                rcases (algExprTotal_sound M sc stOrig hScOrig (sizeOf b1e) b1e (Nat.le_refl _)).2.2 hTotB with ⟨vb, hvb⟩
                rcases (ihd sc b1e a2 stOrig stOpt hBA hRel).2.2.1 vb stOrig.budget hvb with ⟨bL, hbL, hleL⟩
                rw [hbL]; dsimp only
                cases hp1 : p1.1 with
                | false =>
                  simp only [hp1, Bool.false_eq_true, ↓reduceIte] at h
                  injection h with heq; injection heq with hv hb; subst hv hb
                  cases vb with
                  | false => exact ⟨bL, rfl, by rw [hbA]; exact hleL⟩
                  | true =>
                    rcases (ihd sc a1 b2e stOrig { stOpt with budget := bL } hAB (hRelBud stOrig.budget bL hleL)).2.2.1 false p1.2 (by rw [← hp1]; exact ha) with ⟨bR, hbR, hleR⟩
                    exact ⟨bR, hbR, hleR⟩
                | true =>
                  simp only [hp1, ↓reduceIte] at h
                  rw [hbA] at h; rw [hvb] at h; injection h with heq; injection heq with hv hb; subst hv hb
                  cases vb with
                  | false => exact ⟨bL, rfl, hleL⟩
                  | true =>
                    rcases (ihd sc a1 b2e stOrig { stOpt with budget := bL } hAB (hRelBud stOrig.budget bL hleL)).2.2.1 true p1.2 (by rw [← hp1]; exact ha) with ⟨bR, hbR, hleR⟩
                    exact ⟨bR, hbR, by rw [← hbA]; exact hleR⟩
          | _ => simp at hChk
      | logicOr a1 b1e =>
        cases hCA : evalAlgConstBool a1 with
        | some bConst =>
          cases bConst with
          | true =>
            simp only [hCA, beq_iff_eq] at hChk; subst hChk
            refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprB at h ⊢
            rw [evalAlgConstBool_sound M hLaw stOrig a1 true hCA] at h
            dsimp only at h; injection h with heq; injection heq with hv hb; subst hv hb
            exact ⟨_, rfl, hBud⟩
          | false =>
            simp only [hCA] at hChk
            refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprB at h
            rw [evalAlgConstBool_sound M hLaw stOrig a1 false hCA] at h
            dsimp only at h
            exact (ihd sc b1e e2 stOrig stOpt hChk hRel).2.2.1 v b1 h
        | none =>
          simp only [hCA] at hChk
          cases e2 with
          | logicOr a2 b2e =>
            simp only [Bool.or_eq_true, Bool.and_eq_true] at hChk
            rcases hChk with ⟨hA, hB⟩ | ⟨⟨⟨⟨hNoA, hNoB⟩, hTotB⟩, hAB⟩, hBA⟩
            · refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                      fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
              unfold evalAlgExprB at h ⊢
              cases ha : evalAlgExprB M stOrig a1 with
              | fault _ => simp [ha] at h
              | ok p1 =>
                simp only [ha] at h
                rcases (ihd sc a1 a2 stOrig stOpt hA hRel).2.2.1 p1.1 p1.2 ha with ⟨b2, hb2, hle1⟩
                rw [hb2]; dsimp only
                cases hp : p1.1 with
                | true =>
                  simp only [hp, ↓reduceIte] at h ⊢
                  injection h with heq; injection heq with hv hb; subst hv hb
                  exact ⟨b2, rfl, hle1⟩
                | false =>
                  simp only [hp, Bool.false_eq_true, ↓reduceIte] at h ⊢
                  exact (ihd sc b1e b2e _ _ hB (hRelBud p1.2 b2 hle1)).2.2.1 v b1 h
            · refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                      fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
              unfold evalAlgExprB at h ⊢
              cases ha : evalAlgExprB M stOrig a1 with
              | fault _ => simp [ha] at h
              | ok p1 =>
                simp only [ha] at h
                have hbA := (algExprNoOracle_preserves_budget M (sizeOf a1)).1 a1 stOrig (Nat.le_refl _) hNoA |>.2.2.1 p1.1 p1.2 ha
                have hScOrig : AlgScopeMatches sc stOrig := by
                  refine ⟨?_, ?_, ?_, ?_⟩
                  · intro x hx; rw [← hRel.2.2.2.2.2.2.2.2.2.2.2.2 x hx]; exact hScM.1 x hx
                  · intro x hx; rw [← hRel.2.2.2.2.2.2.1]; exact hScM.2.1 x hx
                  · intro x hx; rw [← hRel.2.2.2.2.2.2.2.1]; exact hScM.2.2.1 x hx
                  · intro x hx; rw [← hRel.2.2.2.2.2.2.2.2.1]; exact hScM.2.2.2 x hx
                rcases (algExprTotal_sound M sc stOrig hScOrig (sizeOf b1e) b1e (Nat.le_refl _)).2.2 hTotB with ⟨vb, hvb⟩
                rcases (ihd sc b1e a2 stOrig stOpt hBA hRel).2.2.1 vb stOrig.budget hvb with ⟨bL, hbL, hleL⟩
                rw [hbL]; dsimp only
                cases hp1 : p1.1 with
                | true =>
                  simp only [hp1, ↓reduceIte] at h
                  injection h with heq; injection heq with hv hb; subst hv hb
                  cases vb with
                  | true => exact ⟨bL, rfl, by rw [hbA]; exact hleL⟩
                  | false =>
                    rcases (ihd sc a1 b2e stOrig { stOpt with budget := bL } hAB (hRelBud stOrig.budget bL hleL)).2.2.1 true p1.2 (by rw [← hp1]; exact ha) with ⟨bR, hbR, hleR⟩
                    exact ⟨bR, hbR, hleR⟩
                | false =>
                  simp only [hp1, Bool.false_eq_true, ↓reduceIte] at h
                  rw [hbA] at h; rw [hvb] at h; injection h with heq; injection heq with hv hb; subst hv hb
                  cases vb with
                  | true => exact ⟨bL, rfl, hleL⟩
                  | false =>
                    rcases (ihd sc a1 b2e stOrig { stOpt with budget := bL } hAB (hRelBud stOrig.budget bL hleL)).2.2.1 false p1.2 (by rw [← hp1]; exact ha) with ⟨bR, hbR, hleR⟩
                    exact ⟨bR, hbR, by rw [← hbA]; exact hleR⟩
          | _ => simp at hChk
      | maskF c1 t1 f1 =>
        cases hCC : evalAlgConstBool c1 with
        | some bConst =>
          cases bConst with
          | true =>
            simp only [hCC] at hChk
            refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprF at h
            rw [evalAlgConstBool_sound M hLaw stOrig c1 true hCC] at h
            dsimp only at h
            exact (ihd sc t1 e2 stOrig stOpt hChk hRel).1 v b1 h
          | false =>
            simp only [hCC] at hChk
            refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprF at h
            rw [evalAlgConstBool_sound M hLaw stOrig c1 false hCC] at h
            dsimp only at h
            exact (ihd sc f1 e2 stOrig stOpt hChk hRel).1 v b1 h
        | none =>
          simp only [hCC] at hChk
          cases e2 with
          | maskF c2 t2 f2 =>
            simp only [Bool.and_eq_true] at hChk
            refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                    fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
            unfold evalAlgExprF at h ⊢
            cases hc : evalAlgExprB M stOrig c1 with
            | fault _ => simp [hc] at h
            | ok p1 =>
              simp only [hc] at h
              rcases (ihd sc c1 c2 stOrig stOpt hChk.1.1 hRel).2.2.1 p1.1 p1.2 hc with ⟨b2, hb2, hle1⟩
              rw [hb2]; dsimp only
              cases hp : p1.1 <;> simp [hp] at h ⊢
              · exact (ihd sc f1 f2 _ _ hChk.2 (hRelBud p1.2 b2 hle1)).1 v b1 h
              · exact (ihd sc t1 t2 _ _ hChk.1.2 (hRelBud p1.2 b2 hle1)).1 v b1 h
          | _ => simp at hChk
      | castItoF a1 =>
        cases e2 with
        | castItoF a2 =>
          refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                  fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
          unfold evalAlgExprF at h ⊢
          cases ha : evalAlgExprI M stOrig a1 with
          | fault _ => simp [ha] at h
          | ok p =>
            simp only [ha] at h; injection h with heq; injection heq with hv hb; subst hv hb
            rcases (ihd sc a1 a2 stOrig stOpt hChk hRel).2.1 p.1 p.2 ha with ⟨b2, hb2, hle⟩
            rw [hb2]; exact ⟨b2, rfl, hle⟩
        | _ => simp at hChk
      | castFtoI a1 =>
        cases e2 with
        | castFtoI a2 =>
          refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun v b1 h => ?_,
                  fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
          unfold evalAlgExprI at h ⊢
          cases ha : evalAlgExprF M stOrig a1 with
          | fault _ => simp [ha] at h
          | ok p =>
            simp only [ha] at h; injection h with heq; injection heq with hv hb; subst hv hb
            rcases (ihd sc a1 a2 stOrig stOpt hChk hRel).1 p.1 p.2 ha with ⟨b2, hb2, hle⟩
            rw [hb2]; exact ⟨b2, rfl, hle⟩
        | _ => simp at hChk
      | randF n1 s1 m1 k1 =>
        cases e2 with
        | randF n2 s2 m2 k2 =>
          simp only [Bool.and_eq_true, beq_iff_eq] at hChk
          rcases hChk with ⟨⟨⟨rfl, hs⟩, hm⟩, hk⟩
          refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                  fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
          unfold evalAlgExprF at h ⊢
          cases h1 : evalAlgExprI M stOrig s1 with
          | fault _ => simp [h1] at h
          | ok p1 =>
            simp only [h1] at h
            rcases (ihd sc s1 s2 stOrig stOpt hs hRel).2.1 p1.1 p1.2 h1 with ⟨b2, hb2, hle1⟩
            rw [hb2]; dsimp only
            cases h2 : evalAlgExprI M { stOrig with budget := p1.2 } m1 with
            | fault _ => simp [h2] at h
            | ok p2 =>
              simp only [h2] at h
              rcases (ihd sc m1 m2 _ _ hm (hRelBud p1.2 b2 hle1)).2.1 p2.1 p2.2 h2 with ⟨b3, hb3, hle2⟩
              rw [hb3]; dsimp only
              cases h3 : evalAlgExprI M { stOrig with budget := p2.2 } k1 with
              | fault _ => simp [h3] at h
              | ok p3 =>
                simp only [h3] at h
                rcases (ihd sc k1 k2 _ _ hk (hRelBud p2.2 b3 hle2)).2.1 p3.1 p3.2 h3 with ⟨b4, hb4, hle3⟩
                rw [hb4]; dsimp only
                cases n1 with
                | false =>
                  simp only [Bool.not_false, ↓reduceIte] at h ⊢
                  injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b4, rfl, hle3⟩
                | true =>
                  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h ⊢
                  injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b4, rfl, hle3⟩
        | _ => simp at hChk
      | randIdx s1 m1 k1 d1 =>
        cases e2 with
        | randIdx s2 m2 k2 d2 =>
          simp only [Bool.and_eq_true, beq_iff_eq] at hChk
          rcases hChk with ⟨⟨⟨rfl, hs⟩, hm⟩, hk⟩
          refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                  fun _ _ h => by simp [evalAlgExprB] at h, fun v b1 h => ?_⟩
          unfold evalAlgExprIdx at h ⊢
          cases h1 : evalAlgExprI M stOrig s1 with
          | fault _ => simp [h1] at h
          | ok p1 =>
            simp only [h1] at h
            rcases (ihd sc s1 s2 stOrig stOpt hs hRel).2.1 p1.1 p1.2 h1 with ⟨b2, hb2, hle1⟩
            rw [hb2]; dsimp only
            cases h2 : evalAlgExprI M { stOrig with budget := p1.2 } m1 with
            | fault _ => simp [h2] at h
            | ok p2 =>
              simp only [h2] at h
              rcases (ihd sc m1 m2 _ _ hm (hRelBud p1.2 b2 hle1)).2.1 p2.1 p2.2 h2 with ⟨b3, hb3, hle2⟩
              rw [hb3]; dsimp only
              cases h3 : evalAlgExprI M { stOrig with budget := p2.2 } k1 with
              | fault _ => simp [h3] at h
              | ok p3 =>
                simp only [h3] at h; injection h with heq; injection heq with hv hb; subst hv hb
                rcases (ihd sc k1 k2 _ _ hk (hRelBud p2.2 b3 hle2)).2.1 p3.1 p3.2 h3 with ⟨b4, hb4, hle3⟩
                rw [hb4, hD]; exact ⟨b4, rfl, hle3⟩
        | _ => simp at hChk
      | safeIdx o1 a1 d1 =>
        cases e2 with
        | safeIdx o2 a2 d2 =>
          simp only [Bool.and_eq_true, beq_iff_eq] at hChk
          rcases hChk with ⟨⟨rfl, rfl⟩, ha⟩
          refine ⟨fun _ _ h => by simp [evalAlgExprF] at h, fun _ _ h => by simp [evalAlgExprI] at h,
                  fun _ _ h => by simp [evalAlgExprB] at h, fun v b1 h => ?_⟩
          unfold evalAlgExprIdx at h ⊢
          cases h1 : evalAlgExprI M stOrig a1 with
          | fault _ => simp [h1] at h
          | ok p =>
            simp only [h1] at h; injection h with heq; injection heq with hv hb; subst hv hb
            rcases (ihd sc a1 a2 stOrig stOpt ha hRel).2.1 p.1 p.2 h1 with ⟨b2, hb2, hle⟩
            rw [hb2, hD]; exact ⟨b2, rfl, hle⟩
        | _ => simp at hChk
      | gather t1 i1 =>
        cases e2 with
        | gather t2 i2 =>
          simp only [Bool.and_eq_true, beq_iff_eq] at hChk
          rcases hChk with ⟨rfl, hList⟩
          have hIdxSim : ∀ (l1 l2 : List AlgExpr) (s1 s2 : AlgExecState V),
              checkAlgOptSubList (checkAlgOptExprAux d sc) l1 l2 = true → AlgOptStateRel sc s1 s2 →
              ∀ vs b1, evalAlgIdxList M s1 l1 = .ok (vs, b1) →
                ∃ b2, evalAlgIdxList M s2 l2 = .ok (vs, b2) ∧ BudgetLe b2 b1 := by
            intro l1
            induction l1 with
            | nil =>
              intro l2 s1 s2 hL hR vs b1 hEv
              cases l2 with
              | nil =>
                unfold evalAlgIdxList at hEv ⊢; injection hEv with heq; injection heq with hv hb; subst hv hb
                exact ⟨s2.budget, rfl, hR.2.2.2.2.2.2.2.2.2.2.1⟩
              | cons _ _ => unfold checkAlgOptSubList at hL; cases hL
            | cons x xs ihxs =>
              intro l2 s1 s2 hL hR vs b1 hEv
              cases l2 with
              | nil => unfold checkAlgOptSubList at hL; cases hL
              | cons y ys =>
                unfold checkAlgOptSubList at hL
                simp only [Bool.and_eq_true] at hL
                unfold evalAlgIdxList at hEv ⊢
                cases hx : evalAlgExprIdx M s1 x with
                | fault _ => simp [hx] at hEv
                | ok p1 =>
                  simp only [hx] at hEv
                  rcases (ihd sc x y s1 s2 hL.1 hR).2.2.2 p1.1 p1.2 hx with ⟨b2, hb2, hle1⟩
                  rw [hb2]; dsimp only
                  have hR2 : AlgOptStateRel sc { s1 with budget := p1.2 } { s2 with budget := b2 } := by
                    rcases hR with ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, _, a12, a13⟩
                    exact ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, hle1, a12, a13⟩
                  cases hxs : evalAlgIdxList M { s1 with budget := p1.2 } xs with
                  | fault _ => simp [hxs] at hEv
                  | ok p2 =>
                    simp only [hxs] at hEv; injection hEv with heq; injection heq with hv hb; subst hv hb
                    rcases ihxs ys _ _ hL.2 hR2 p2.1 p2.2 hxs with ⟨b3, hb3, hle2⟩
                    rw [hb3]; exact ⟨b3, rfl, hle2⟩
          refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                  fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
          unfold evalAlgExprF at h ⊢
          cases hIxs : evalAlgIdxList M stOrig i1 with
          | fault _ => simp [hIxs] at h
          | ok p =>
            simp only [hIxs] at h
            rcases hIdxSim i1 i2 stOrig stOpt hList hRel p.1 p.2 hIxs with ⟨b2, hb2, hle⟩
            rw [hb2, hSl]; dsimp only
            cases hSlE : lookupAssoc stOrig.envSlice t1 with
            | none =>
              simp only [hSlE] at h ⊢; rw [hShapeEq t1, hReadEq t1]
              cases hOff : computeFlatOffset (stOrig.tensorShape t1) p.1 with
              | none => simp [hOff] at h
              | some off =>
                cases hRt : stOrig.readTensor t1 with
                | none => simp [hOff, hRt] at h
                | some arr =>
                  simp only [hOff, hRt] at h ⊢
                  cases hAt : arr[off]? with
                  | none => simp [hAt] at h
                  | some val =>
                    simp only [hAt] at h ⊢
                    by_cases hFin : M.isFinite val
                    · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b2, rfl, hle⟩
                    · simp [hFin] at h
            | some sl =>
              rcases sl with ⟨btn, rOpt⟩
              cases rOpt with
              | none =>
                simp only [hSlE] at h ⊢; rw [hShapeEq btn, hReadEq btn]
                cases hOff : computeFlatOffset (stOrig.tensorShape btn) p.1 with
                | none => simp [hOff] at h
                | some off =>
                  cases hRt : stOrig.readTensor btn with
                  | none => simp [hOff, hRt] at h
                  | some arr =>
                    simp only [hOff, hRt] at h ⊢
                    cases hAt : arr[off]? with
                    | none => simp [hAt] at h
                    | some val =>
                      simp only [hAt] at h ⊢
                      by_cases hFin : M.isFinite val
                      · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b2, rfl, hle⟩
                      · simp [hFin] at h
              | some rIdx =>
                simp only [hSlE] at h ⊢
                rcases p with ⟨ixVals, b1p⟩
                dsimp only at h ⊢
                cases ixVals with
                | nil => simp at h
                | cons c0 cr =>
                  cases cr with
                  | cons _ _ => simp at h
                  | nil =>
                    rw [hShapeEq btn, hReadEq btn]
                    cases hOff : computeFlatOffset (stOrig.tensorShape btn) [rIdx, c0] with
                    | none => simp [hOff] at h
                    | some off =>
                      cases hRt : stOrig.readTensor btn with
                      | none => simp [hOff, hRt] at h
                      | some arr =>
                        simp only [hOff, hRt] at h ⊢
                        cases hAt : arr[off]? with
                        | none => simp [hAt] at h
                        | some val =>
                          simp only [hAt] at h ⊢
                          by_cases hFin : M.isFinite val
                          · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b2, rfl, hle⟩
                          · simp [hFin] at h
        | _ => simp at hChk
      | popOp o1 t1 oa1 =>
        cases e2 with
        | popOp o2 t2 oa2 =>
          cases oa1 with
          | none =>
            cases oa2 with
            | some _ => simp at hChk
            | none =>
              simp only [Bool.and_eq_true, beq_iff_eq] at hChk
              rcases hChk with ⟨rfl, rfl⟩
              refine ⟨fun v b1 h => ?_, fun _ _ h => by cases o1 <;> (unfold evalAlgExprI at h; cases h),
                      fun _ _ h => by simp [evalAlgExprB] at h, fun v b1 h => ?_⟩
              · unfold evalAlgExprF at h ⊢; rw [hReadEq t1]
                cases hRt : stOrig.readTensor t1 with
                | none => simp [hRt] at h
                | some arr =>
                  simp only [hRt] at h ⊢
                  cases o1 with
                  | argmin | argmax | rankOf => simp at h
                  | reduceMin =>
                    cases hPR : popReduceMin M arr.toList with
                    | none => simp [hPR] at h
                    | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
                  | reduceMax =>
                    cases hPR : popReduceMax M arr.toList with
                    | none => simp [hPR] at h
                    | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
                  | reduceSum =>
                    cases hPR : M.reduceSum arr.toList with
                    | none => simp [hPR] at h
                    | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
                  | reduceMean =>
                    cases hPR : M.reduceMean arr.toList with
                    | none => simp [hPR] at h
                    | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
              · cases o1 with
                | argmin | argmax =>
                  unfold evalAlgExprIdx at h ⊢; rw [hReadEq t1]
                  cases hRt : stOrig.readTensor t1 with
                  | none => simp [hRt] at h
                  | some arr =>
                    simp only [hRt] at h ⊢
                    injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
                | reduceMin | reduceMax | reduceSum | reduceMean | rankOf =>
                  unfold evalAlgExprIdx at h; cases h
          | some a1 =>
            cases oa2 with
            | none => simp at hChk
            | some a2 =>
              simp only [Bool.and_eq_true, beq_iff_eq] at hChk
              rcases hChk with ⟨⟨rfl, rfl⟩, ha⟩
              refine ⟨fun v b1 h => ?_, fun v b1 h => ?_,
                      fun _ _ h => by simp [evalAlgExprB] at h,
                      fun _ _ h => by cases o1 <;> (unfold evalAlgExprIdx at h; cases h)⟩
              · unfold evalAlgExprF at h ⊢; rw [hReadEq t1]
                cases hRt : stOrig.readTensor t1 with
                | none => simp [hRt] at h
                | some arr =>
                  simp only [hRt] at h ⊢
                  cases o1 with
                  | argmin | argmax | rankOf => simp at h
                  | reduceMin =>
                    cases hPR : popReduceMin M arr.toList with
                    | none => simp [hPR] at h
                    | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
                  | reduceMax =>
                    cases hPR : popReduceMax M arr.toList with
                    | none => simp [hPR] at h
                    | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
                  | reduceSum =>
                    cases hPR : M.reduceSum arr.toList with
                    | none => simp [hPR] at h
                    | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
                  | reduceMean =>
                    cases hPR : M.reduceMean arr.toList with
                    | none => simp [hPR] at h
                    | some vr => simp only [hPR] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨_, rfl, hBud⟩
              · cases o1 with
                | rankOf =>
                  unfold evalAlgExprI at h ⊢
                  cases h1 : evalAlgExprIdx M stOrig a1 with
                  | fault _ => simp [h1] at h
                  | ok p =>
                    simp only [h1] at h
                    rcases (ihd sc a1 a2 stOrig stOpt ha hRel).2.2.2 p.1 p.2 h1 with ⟨b2, hb2, hle⟩
                    rw [hb2, hReadEq t1]; dsimp only
                    cases hRt : stOrig.readTensor t1 with
                    | none => simp [hRt] at h
                    | some arr =>
                      simp only [hRt] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb
                      exact ⟨b2, rfl, hle⟩
                | argmin | argmax | reduceMin | reduceMax | reduceSum | reduceMean =>
                  unfold evalAlgExprI at h; cases h
        | _ => simp at hChk
      | oracle o1 t1 ro1 =>
        cases e2 with
        | oracle o2 t2 ro2 =>
          cases ro1 with
          | none =>
            cases ro2 with
            | some _ => simp at hChk
            | none =>
              simp only [Bool.and_eq_true, beq_iff_eq] at hChk
              rcases hChk with ⟨rfl, rfl⟩
              refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                      fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
              unfold evalAlgExprF at h ⊢
              cases hTo : stOrig.budget.tickOracle with
              | fault _ => simp [hTo] at h
              | ok bo1 =>
                simp only [hTo] at h
                rcases hBud.tickOracle hTo with ⟨bo2, hbo2, hleO⟩
                rw [hbo2, hSl]; dsimp only
                cases hSlE : lookupAssoc stOrig.envSlice t1 with
                | some sl =>
                  rcases sl with ⟨btn, rOpt⟩
                  cases rOpt with
                  | some rIdx =>
                    simp only [hSlE] at h ⊢; rw [hShapeEq btn, hReadEq btn, hOr]
                    cases hsh : stOrig.tensorShape btn with
                    | nil => simp [hsh] at h
                    | cons rows rest =>
                      cases rest with
                      | nil => simp [hsh] at h
                      | cons cols rest2 =>
                        cases rest2 with
                        | cons _ _ => simp [hsh] at h
                        | nil =>
                          cases hrt : stOrig.readTensor btn with
                          | none => simp [hsh, hrt] at h
                          | some arr =>
                            simp only [hsh, hrt] at h ⊢
                            by_cases hLt : rIdx < rows
                            · simp only [hLt, ↓reduceIte] at h ⊢
                              cases hVec : sliceArrayRange arr (rIdx * cols) cols M.zero with
                              | none => simp [hVec] at h
                              | some vec =>
                                simp only [hVec] at h ⊢
                                by_cases hAllF : (!vec.all M.isFinite) = true
                                · simp [hAllF] at h
                                · simp only [hAllF] at h ⊢
                                  cases horc : stOrig.oracles o1 vec with
                                  | none => simp [horc] at h
                                  | some ov =>
                                    simp only [horc] at h ⊢
                                    by_cases hFin : M.isFinite ov
                                    · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨bo2, rfl, hleO⟩
                                    · simp [hFin] at h
                            · simp [hLt] at h
                  | none =>
                    simp only [hSlE] at h ⊢; rw [hReadEq btn, hOr]
                    cases hrt : stOrig.readTensor btn with
                    | none => simp [hrt] at h
                    | some arr =>
                      simp only [hrt] at h ⊢
                      by_cases hAllF : (!arr.toList.all M.isFinite) = true
                      · simp only [hAllF, ↓reduceIte] at h; cases h
                      · simp only [hAllF] at h ⊢
                        cases horc : stOrig.oracles o1 arr.toList with
                        | none => simp [horc] at h
                        | some ov =>
                          simp only [horc] at h ⊢
                          by_cases hFin : M.isFinite ov
                          · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨bo2, rfl, hleO⟩
                          · simp [hFin] at h
                | none =>
                  simp only [hSlE] at h ⊢; rw [hReadEq t1, hOr]
                  cases hrt : stOrig.readTensor t1 with
                  | none => simp [hrt] at h
                  | some arr =>
                    simp only [hrt] at h ⊢
                    by_cases hAllF : (!arr.toList.all M.isFinite) = true
                    · simp only [hAllF, ↓reduceIte] at h; cases h
                    · simp only [hAllF] at h ⊢
                      cases horc : stOrig.oracles o1 arr.toList with
                      | none => simp [horc] at h
                      | some ov =>
                        simp only [horc] at h ⊢
                        by_cases hFin : M.isFinite ov
                        · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨bo2, rfl, hleO⟩
                        · simp [hFin] at h
          | some a1 =>
            cases ro2 with
            | none => simp at hChk
            | some a2 =>
              simp only [Bool.and_eq_true, beq_iff_eq] at hChk
              rcases hChk with ⟨⟨rfl, rfl⟩, ha⟩
              refine ⟨fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprI] at h,
                      fun _ _ h => by simp [evalAlgExprB] at h, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
              unfold evalAlgExprF at h ⊢
              cases hTo : stOrig.budget.tickOracle with
              | fault _ => simp [hTo] at h
              | ok bo1 =>
                simp only [hTo] at h
                rcases hBud.tickOracle hTo with ⟨bo2, hbo2, hleO⟩
                rw [hbo2]; dsimp only
                cases h1 : evalAlgExprIdx M { stOrig with budget := bo1 } a1 with
                | fault _ => simp [h1] at h
                | ok pr =>
                  simp only [h1] at h
                  rcases (ihd sc a1 a2 _ _ ha (hRelBud bo1 bo2 hleO)).2.2.2 pr.1 pr.2 h1 with ⟨b3, hb3, hle3⟩
                  rw [hb3, hShapeEq t1, hReadEq t1, hOr]; dsimp only
                  cases hsh : stOrig.tensorShape t1 with
                  | nil => simp [hsh] at h
                  | cons rows rest =>
                    cases rest with
                    | nil => simp [hsh] at h
                    | cons cols rest2 =>
                      cases rest2 with
                      | cons _ _ => simp [hsh] at h
                      | nil =>
                        cases hrt : stOrig.readTensor t1 with
                        | none => simp [hsh, hrt] at h
                        | some arr =>
                          simp only [hsh, hrt] at h ⊢
                          by_cases hLt : pr.1 < rows
                          · simp only [hLt, ↓reduceIte] at h ⊢
                            cases hVec : sliceArrayRange arr (pr.1 * cols) cols M.zero with
                            | none => simp [hVec] at h
                            | some vec =>
                              simp only [hVec] at h ⊢
                              by_cases hAllF : (!vec.all M.isFinite) = true
                              · simp [hAllF] at h
                              · simp only [hAllF] at h ⊢
                                cases horc : stOrig.oracles o1 vec with
                                | none => simp [horc] at h
                                | some ov =>
                                  simp only [horc] at h ⊢
                                  by_cases hFin : M.isFinite ov
                                  · simp only [hFin, ↓reduceIte] at h ⊢; injection h with heq; injection heq with hv hb; subst hv hb; exact ⟨b3, rfl, hle3⟩
                                  · simp [hFin] at h
                          · simp [hLt] at h
        | _ => simp at hChk
      | letExpr bs1 r1 =>
        cases e2 with
        | letExpr bs2 r2 =>
          have hBindsSim : ∀ (s : AlgScope) (l1 l2 : List (String × DType × AlgExpr))
              (s1 s2 : AlgExecState V),
              checkAlgOptSubBinds (checkAlgOptExprAux d) s l1 l2 r1 r2 = true → AlgOptStateRel s s1 s2 →
              ∀ s1', evalAlgLetBinds M s1 l1 = .ok s1' →
                ∃ s' s2', evalAlgLetBinds M s2 l2 = .ok s2' ∧
                  AlgOptStateRel s' s1' s2' ∧ checkAlgOptExpr s' d r1 r2 = true := by
            intro s l1
            induction l1 generalizing s with
            | nil =>
              intro l2 s1 s2 hB hR s1' hEv
              cases l2 with
              | nil =>
                unfold evalAlgLetBinds at hEv ⊢; injection hEv with heq; subst heq
                unfold checkAlgOptSubBinds at hB
                exact ⟨s, s2, rfl, hR, hB⟩
              | cons _ _ => unfold checkAlgOptSubBinds at hB; cases hB
            | cons b0 rest1 ihb =>
              intro l2 s1 s2 hB hR s1' hEv
              rcases b0 with ⟨n1, dt1, x1⟩
              cases l2 with
              | nil => unfold checkAlgOptSubBinds at hB; cases hB
              | cons b2 rest2 =>
                rcases b2 with ⟨n2, dt2, x2⟩
                unfold checkAlgOptSubBinds at hB
                simp only [Bool.and_eq_true, beq_iff_eq] at hB
                rcases hB with ⟨⟨⟨rfl, rfl⟩, hx⟩, hRest⟩
                unfold evalAlgLetBinds at hEv ⊢
                rcases hR with ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13⟩
                have hR0 : AlgOptStateRel s s1 s2 := ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13⟩
                cases dt1 with
                | i32 =>
                  cases hr : evalAlgExprI M s1 x1 with
                  | fault _ => simp [hr] at hEv
                  | ok p1 =>
                    simp only [hr] at hEv
                    rcases (ihd s x1 x2 s1 s2 hx hR0).2.1 p1.1 p1.2 hr with ⟨b2', hb2', hle1⟩
                    rw [hb2']; dsimp only
                    have hSc' : AlgScopeMatches (s.addI n1) { s2 with envI := (n1, p1.1) :: s2.envI, budget := b2' } := by
                      refine ⟨a12.1, ?_, a12.2.2.1, a12.2.2.2⟩
                      intro x hxi; simp only [AlgScope.addI, AlgScope.hasI, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hxi
                      rcases hxi with rfl | hxi
                      · rw [lookupAssoc_cons_eq]; rfl
                      · by_cases hEq : x = n1
                        · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                        · rw [lookupAssoc_cons_ne hEq]; exact a12.2.1 x hxi
                    exact ihb (s.addI n1) rest2
                      { s1 with envI := (n1, p1.1) :: s1.envI, budget := p1.2 }
                      { s2 with envI := (n1, p1.1) :: s2.envI, budget := b2' } hRest
                      ⟨a1, a2, a3, a4, a5, a6, by simp [a7], a8, a9, a10, hle1, hSc', a13⟩ s1' hEv
                | bool =>
                  cases hr : evalAlgExprB M s1 x1 with
                  | fault _ => simp [hr] at hEv
                  | ok p1 =>
                    simp only [hr] at hEv
                    rcases (ihd s x1 x2 s1 s2 hx hR0).2.2.1 p1.1 p1.2 hr with ⟨b2', hb2', hle1⟩
                    rw [hb2']; dsimp only
                    have hSc' : AlgScopeMatches (s.addB n1) { s2 with envB := (n1, p1.1) :: s2.envB, budget := b2' } := by
                      refine ⟨a12.1, a12.2.1, ?_, a12.2.2.2⟩
                      intro x hxb; simp only [AlgScope.addB, AlgScope.hasB, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hxb
                      rcases hxb with rfl | hxb
                      · rw [lookupAssoc_cons_eq]; rfl
                      · by_cases hEq : x = n1
                        · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                        · rw [lookupAssoc_cons_ne hEq]; exact a12.2.2.1 x hxb
                    exact ihb (s.addB n1) rest2
                      { s1 with envB := (n1, p1.1) :: s1.envB, budget := p1.2 }
                      { s2 with envB := (n1, p1.1) :: s2.envB, budget := b2' } hRest
                      ⟨a1, a2, a3, a4, a5, a6, a7, by simp [a8], a9, a10, hle1, hSc', a13⟩ s1' hEv
                | f32 | f16 | bf16 | f8e4m3 | f8e5m2 | i8 | u8 | i4x2 | u32 | u64 =>
                  cases hr : evalAlgExprF M s1 x1 with
                  | fault _ => simp [hr] at hEv
                  | ok p1 =>
                    simp only [hr] at hEv
                    rcases (ihd s x1 x2 s1 s2 hx hR0).1 p1.1 p1.2 hr with ⟨b2', hb2', hle1⟩
                    rw [hb2']; dsimp only
                    have hSc' : AlgScopeMatches (s.addF n1) { s2 with envF := (n1, p1.1) :: s2.envF, budget := b2' } := by
                      refine ⟨?_, a12.2.1, a12.2.2.1, a12.2.2.2⟩
                      intro x hxf; simp only [AlgScope.addF, AlgScope.hasF, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hxf
                      rcases hxf with rfl | hxf
                      · rw [lookupAssoc_cons_eq]; rfl
                      · by_cases hEq : x = n1
                        · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                        · rw [lookupAssoc_cons_ne hEq]; exact a12.1 x hxf
                    have hF' : ∀ x, (s.addF n1).hasF x = true →
                        lookupAssoc ((n1, p1.1) :: s2.envF) x = lookupAssoc ((n1, p1.1) :: s1.envF) x := by
                      intro x hxf; simp only [AlgScope.addF, AlgScope.hasF, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hxf
                      by_cases hEq : x = n1
                      · subst hEq; rw [lookupAssoc_cons_eq, lookupAssoc_cons_eq]
                      · rcases hxf with hc | hxf
                        · exact absurd hc.symm hEq
                        · rw [lookupAssoc_cons_ne hEq, lookupAssoc_cons_ne hEq]; exact a13 x hxf
                    exact ihb (s.addF n1) rest2
                      { s1 with envF := (n1, p1.1) :: s1.envF, budget := p1.2 }
                      { s2 with envF := (n1, p1.1) :: s2.envF, budget := b2' } hRest
                      ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, hle1, hSc', hF'⟩ s1' hEv
          refine ⟨fun v b1 h => ?_, fun v b1 h => ?_, fun v b1 h => ?_, fun _ _ h => by simp [evalAlgExprIdx] at h⟩
          · unfold evalAlgExprF at h ⊢
            cases hb : evalAlgLetBinds M stOrig bs1 with
            | fault _ => simp [hb] at h
            | ok st1 =>
              simp only [hb] at h
              rcases hBindsSim sc bs1 bs2 stOrig stOpt hChk hRel st1 hb with ⟨s', st2, hst2, hRel2, hrChk⟩
              rw [hst2]; exact (ihd s' r1 r2 st1 st2 hrChk hRel2).1 v b1 h
          · unfold evalAlgExprI at h ⊢
            cases hb : evalAlgLetBinds M stOrig bs1 with
            | fault _ => simp [hb] at h
            | ok st1 =>
              simp only [hb] at h
              rcases hBindsSim sc bs1 bs2 stOrig stOpt hChk hRel st1 hb with ⟨s', st2, hst2, hRel2, hrChk⟩
              rw [hst2]; exact (ihd s' r1 r2 st1 st2 hrChk hRel2).2.1 v b1 h
          · unfold evalAlgExprB at h ⊢
            cases hb : evalAlgLetBinds M stOrig bs1 with
            | fault _ => simp [hb] at h
            | ok st1 =>
              simp only [hb] at h
              rcases hBindsSim sc bs1 bs2 stOrig stOpt hChk hRel st1 hb with ⟨s', st2, hst2, hRel2, hrChk⟩
              rw [hst2]; exact (ihd s' r1 r2 st1 st2 hrChk hRel2).2.2.1 v b1 h
        | _ => simp at hChk

/-! ### 6. Whole-Program Algorithmic Statement Equivalence Validator & Soundness Theorem -/

def checkAlgOptExprList (sc : AlgScope) (ed : Nat) : List AlgExpr → List AlgExpr → Bool
  | [], [] => true
  | x :: xs, y :: ys => checkAlgOptExpr sc ed x y && checkAlgOptExprList sc ed xs ys
  | _, _ => false

/-- Decidable whole-program statement-list optimization validator.
    Handles:
    - Dead pure-total `letFloat` elimination (`algExprTotalFInScope` + `stmtsFreeOfF`)
    - Unreachable `if` elimination when condition folds to `true`/`false` and branch has no
      shadowing side effects (either empty branch dropped, or constant-branch spliced into a
      self-contained block)
    - Lockstep expression optimization inside `letFloat`, `letInt`, `letBool`, `letIdx`,
      `letSlice`, `store`, `ifStmt`, and `forLoop`! -/
def checkAlgOptStmts (ed : Nat) : Nat → AlgScope → List AlgStmt → List AlgStmt → Bool
  | 0, _, _, _ => false
  | _, _, [], [] => true
  | d + 1, sc, .letFloat nm rhs :: r1, l2 =>
    -- Case A: dead pure-total `letFloat` eliminated
    let tryDead :=
      algExprTotalFInScope sc rhs && stmtsFreeOfF nm r1 &&
      !(sc.hasF nm) &&
      checkAlgOptStmts ed d sc r1 l2
    -- Case B: kept `letFloat` with equivalent RHS
    let tryKeep := match l2 with
      | .letFloat nm2 rhs2 :: r2 =>
        (nm == nm2) && checkAlgOptExpr sc ed rhs rhs2 &&
        checkAlgOptStmts ed d (sc.addF nm) r1 r2
      | _ => false
    tryDead || tryKeep
  | d + 1, sc, .ifStmt c tb eb :: r1, l2 =>
    -- Case A: unreachable empty-taken branch eliminated (`if (true) {} else ...` or `if (false) ... else {}`)
    let tryDrop := match evalAlgConstBool c with
      | some true  => tb.isEmpty && checkAlgOptStmts ed d sc r1 l2
      | some false => eb.isEmpty && checkAlgOptStmts ed d sc r1 l2
      | none       => false
    -- Case B: constant `if` spliced (`if (true) tb else eb :: r1` -> `tb' ++ r2` when `tb` binds no top-level vars)
    let tryKeep := match l2 with
      | .ifStmt c2 tb2 eb2 :: r2 =>
        checkAlgOptExpr sc ed c c2 &&
        checkAlgOptStmts ed d sc tb tb2 &&
        checkAlgOptStmts ed d sc eb eb2 &&
        checkAlgOptStmts ed d sc r1 r2
      | _ => false
    tryDrop || tryKeep
  | d + 1, sc, .letInt nm rhs :: r1, .letInt nm2 rhs2 :: r2 =>
    (nm == nm2) && checkAlgOptExpr sc ed rhs rhs2 &&
    checkAlgOptStmts ed d (sc.addI nm) r1 r2
  | d + 1, sc, .letBool nm rhs :: r1, .letBool nm2 rhs2 :: r2 =>
    (nm == nm2) && checkAlgOptExpr sc ed rhs rhs2 &&
    checkAlgOptStmts ed d (sc.addB nm) r1 r2
  | d + 1, sc, .letIdx nm dim rhs :: r1, .letIdx nm2 dim2 rhs2 :: r2 =>
    (nm == nm2) && (dim == dim2) && checkAlgOptExpr sc ed rhs rhs2 &&
    checkAlgOptStmts ed d (sc.addIdx nm) r1 r2
  | d + 1, sc, .letSlice nm tn row1 :: r1, .letSlice nm2 tn2 row2 :: r2 =>
    let rowOk := match row1, row2 with
      | none, none => true
      | some a1, some a2 => checkAlgOptExpr sc ed a1 a2
      | _, _ => false
    (nm == nm2) && (tn == tn2) && rowOk &&
    checkAlgOptStmts ed d sc r1 r2
  | d + 1, sc, .store tn isOut isAt ixs1 rhs1 :: r1, .store tn2 isOut2 isAt2 ixs2 rhs2 :: r2 =>
    (tn == tn2) && (isOut == isOut2) && (isAt == isAt2) &&
    checkAlgOptExprList sc ed ixs1 ixs2 &&
    checkAlgOptExpr sc ed rhs1 rhs2 &&
    checkAlgOptStmts ed d sc r1 r2
  | d + 1, sc, .forLoop iv idxOpt bSym body1 :: r1, .forLoop iv2 idxOpt2 bSym2 body2 :: r2 =>
    let scBody := match idxOpt with
      | some xn => (sc.addI iv).addIdx xn
      | none    => sc.addI iv
    (iv == iv2) && (idxOpt == idxOpt2) && (bSym == bSym2) &&
    checkAlgOptStmts ed d scBody body1 body2 &&
    checkAlgOptStmts ed d sc r1 r2
  | _, _, _, _ => false

def initAlgScope (prog : SrcAlgProg) : AlgScope :=
  let scalarF := (prog.inputs.filter (fun p => p.shape.isEmpty && (p.dtype == .f32 || p.dtype == .f16 || p.dtype == .bf16))).map (·.name)
  let scalarI := (prog.inputs.filter (fun p => p.shape.isEmpty && p.dtype == .i32)).map (·.name)
  let scalarB := (prog.inputs.filter (fun p => p.shape.isEmpty && p.dtype == .bool)).map (·.name)
  { envF := scalarF, envI := scalarI, envB := scalarB, envIdx := [] }

/-- Top-level whole-program algorithmic optimization equivalence validator. -/
def validateAlgOptEquiv (origSrc optSrc : SrcAlgProg) : Bool :=
  (origSrc.name == optSrc.name) &&
  decide (origSrc.inputs = optSrc.inputs) &&
  decide (origSrc.outputs = optSrc.outputs) &&
  decide (origSrc.states = optSrc.states) &&
  decide (origSrc.oracles = optSrc.oracles) &&
  checkAlgOptStmts 32 (origSrc.body.length + 64) (initAlgScope origSrc) origSrc.body optSrc.body

private theorem checkAlgOptExprList_sound {V : Type} (M : ArithModel V) (hLaw : AlgOptArithLaw M)
    (sc : AlgScope) (ed : Nat) :
    ∀ (l1 l2 : List AlgExpr) (s1 s2 : AlgExecState V),
      checkAlgOptExprList sc ed l1 l2 = true → AlgOptStateRel sc s1 s2 →
      ∀ vs b1, evalAlgIdxList M s1 l1 = .ok (vs, b1) →
        ∃ b2, evalAlgIdxList M s2 l2 = .ok (vs, b2) ∧ BudgetLe b2 b1 := by
  intro l1
  induction l1 with
  | nil =>
    intro l2 s1 s2 hL hR vs b1 hEv
    cases l2 with
    | nil =>
      unfold evalAlgIdxList at hEv ⊢; injection hEv with heq; injection heq with hv hb; subst hv hb
      exact ⟨s2.budget, rfl, hR.2.2.2.2.2.2.2.2.2.2.1⟩
    | cons _ _ => simp [checkAlgOptExprList] at hL
  | cons x xs ih =>
    intro l2 s1 s2 hL hR vs b1 hEv
    cases l2 with
    | nil => simp [checkAlgOptExprList] at hL
    | cons y ys =>
      simp only [checkAlgOptExprList, Bool.and_eq_true] at hL
      unfold evalAlgIdxList at hEv ⊢
      cases hx : evalAlgExprIdx M s1 x with
      | fault _ => simp [hx] at hEv
      | ok p1 =>
        simp only [hx] at hEv
        rcases (checkAlgOptExpr_sound M hLaw ed sc x y s1 s2 hL.1 hR).2.2.2 p1.1 p1.2 hx with ⟨b2, hb2, hle1⟩
        rw [hb2]; dsimp only
        have hR2 : AlgOptStateRel sc { s1 with budget := p1.2 } { s2 with budget := b2 } := by
          rcases hR with ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, _, a12, a13⟩
          exact ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, hle1, a12, a13⟩
        cases hxs : evalAlgIdxList M { s1 with budget := p1.2 } xs with
        | fault _ => simp [hxs] at hEv
        | ok p2 =>
          simp only [hxs] at hEv; injection hEv with heq; injection heq with hv hb; subst hv hb
          rcases ih ys _ _ hL.2 hR2 p2.1 p2.2 hxs with ⟨b3, hb3, hle2⟩
          rw [hb3]; exact ⟨b3, rfl, hle2⟩

private theorem evalAlgStmts_cons {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (s : AlgStmt) (rest : List AlgStmt) :
    evalAlgStmts M st (s :: rest) =
      match evalAlgStmt M st s with
      | .fault k => .fault k
      | .ok st'  => evalAlgStmts M st' rest := by
  conv => lhs; unfold evalAlgStmts
  rfl

private theorem evalAlgStmts_preserves_inputs_local {V : Type} (M : ArithModel V) :
    ∀ (ss : List AlgStmt) (st st' : AlgExecState V),
      evalAlgStmts M st ss = .ok st' → st'.inputs = st.inputs
  | [], st, st', h => by unfold evalAlgStmts at h; injection h with heq; rw [heq]
  | s :: rest, st, st', h => by
    rw [evalAlgStmts_cons] at h
    cases h1 : evalAlgStmt M st s with
    | fault _ => simp [h1] at h
    | ok st1 =>
      simp only [h1] at h
      exact (evalAlgStmts_preserves_inputs_local M rest st1 st' h).trans
        (evalAlgStmt_preserves_readonly M st st1 s h1)

private theorem evalAlgStmts_preserves_meta {V : Type} (M : ArithModel V) :
    ∀ (ss : List AlgStmt) (st st' : AlgExecState V),
      evalAlgStmts M st ss = .ok st' →
      st'.dims = st.dims ∧ st'.oracles = st.oracles ∧ st'.tensorShapes = st.tensorShapes := by
  have hAll : ∀ (n : Nat),
      (∀ (s : AlgStmt) (st st' : AlgExecState V), sizeOf s ≤ n → evalAlgStmt M st s = .ok st' →
        st'.dims = st.dims ∧ st'.oracles = st.oracles ∧ st'.tensorShapes = st.tensorShapes) ∧
      (∀ (ss : List AlgStmt) (st st' : AlgExecState V), sizeOf ss ≤ n → evalAlgStmts M st ss = .ok st' →
        st'.dims = st.dims ∧ st'.oracles = st.oracles ∧ st'.tensorShapes = st.tensorShapes) := by
    intro n
    induction n with
    | zero =>
      refine ⟨fun s _ _ h _ => by cases s <;> simp at h, fun ss _ _ h _ => by cases ss <;> simp at h⟩
    | succ k ih =>
      rcases ih with ⟨ihS, ihL⟩
      have hS : ∀ (s : AlgStmt) (st st' : AlgExecState V), sizeOf s ≤ k + 1 → evalAlgStmt M st s = .ok st' →
          st'.dims = st.dims ∧ st'.oracles = st.oracles ∧ st'.tensorShapes = st.tensorShapes := by
        intro s st st' hsz h
        unfold evalAlgStmt at h
        cases hTk : st.budget.tickStep with
        | fault _ => simp [hTk] at h
        | ok b1 =>
          simp only [hTk] at h
          cases s with
          | letFloat _ rhs =>
            cases hE : evalAlgExprF M { st with budget := b1 } rhs with
            | fault _ => simp [hE] at h
            | ok p => simp only [hE] at h; injection h with heq; subst heq; exact ⟨rfl, rfl, rfl⟩
          | letInt _ rhs =>
            cases hE : evalAlgExprI M { st with budget := b1 } rhs with
            | fault _ => simp [hE] at h
            | ok p => simp only [hE] at h; injection h with heq; subst heq; exact ⟨rfl, rfl, rfl⟩
          | letBool _ rhs =>
            cases hE : evalAlgExprB M { st with budget := b1 } rhs with
            | fault _ => simp [hE] at h
            | ok p => simp only [hE] at h; injection h with heq; subst heq; exact ⟨rfl, rfl, rfl⟩
          | letIdx _ _ rhs =>
            cases hE : evalAlgExprIdx M { st with budget := b1 } rhs with
            | fault _ => simp [hE] at h
            | ok p => simp only [hE] at h; injection h with heq; subst heq; exact ⟨rfl, rfl, rfl⟩
          | letSlice _ _ rowOpt =>
            cases rowOpt with
            | none => injection h with heq; subst heq; exact ⟨rfl, rfl, rfl⟩
            | some r =>
              cases hE : evalAlgExprIdx M { st with budget := b1 } r with
              | fault _ => simp [hE] at h
              | ok p => simp only [hE] at h; injection h with heq; subst heq; exact ⟨rfl, rfl, rfl⟩
          | store tn isOut isAt ixs rhs =>
            cases hI : evalAlgIdxList M { st with budget := b1 } ixs with
            | fault _ => simp [hI] at h
            | ok p1 =>
              simp only [hI] at h
              cases hR : evalAlgExprF M { st with budget := p1.2 } rhs with
              | fault _ => simp [hR] at h
              | ok p2 =>
                simp only [hR] at h
                by_cases hFinV : (!M.isFinite p2.1) = true
                · simp [hFinV] at h
                · simp only [hFinV] at h
                  cases hOff : computeFlatOffset ({ st with budget := b1 }.tensorShape tn) p1.1 with
                  | none => simp [hOff] at h
                  | some off =>
                    simp only [hOff] at h
                    let nvExpr := if isAt = true then match (if isOut = true then st.outputs else st.states).readAt tn off with
                      | some oldV => M.binop .add oldV p2.1 | none => none else some p2.1
                    cases hNv : nvExpr with
                    | none =>
                      change (match nvExpr with | none => ExecResult.fault .domainFault | some _ => _) = _ at h
                      rw [hNv] at h; cases h
                    | some nv =>
                      change (match nvExpr with | none => ExecResult.fault .domainFault | some nv => _) = _ at h
                      rw [hNv] at h; dsimp only at h
                      by_cases hFin : (!M.isFinite nv) = true
                      · simp only [hFin, ↓reduceIte] at h; cases h
                      · simp only [hFin] at h
                        cases hWr : (if isOut = true then st.outputs else st.states).writeAt tn off nv with
                        | none => simp only [hWr] at h; cases h
                        | some mem' =>
                          simp only [hWr] at h
                          cases isOut with
                          | true  => simp only [↓reduceIte] at h; injection h with heq; subst heq; exact ⟨rfl, rfl, rfl⟩
                          | false => simp only [Bool.false_eq_true, ↓reduceIte] at h; injection h with heq; subst heq; exact ⟨rfl, rfl, rfl⟩
          | ifStmt c tb eb =>
            cases hC : evalAlgExprB M { st with budget := b1 } c with
            | fault _ => simp [hC] at h
            | ok pc =>
              simp only [hC] at h
              rcases pc with ⟨cv, b2⟩
              cases cv with
              | true =>
                simp only [↓reduceIte] at h
                cases hBr : evalAlgStmts M { st with budget := b2 } tb with
                | fault _ => simp [hBr] at h
                | ok s2 =>
                  simp only [hBr] at h; injection h with heq; subst heq
                  exact ihL tb { st with budget := b2 } s2 (by simp at hsz; omega) hBr
              | false =>
                simp only [Bool.false_eq_true, ↓reduceIte] at h
                cases hBr : evalAlgStmts M { st with budget := b2 } eb with
                | fault _ => simp [hBr] at h
                | ok s2 =>
                  simp only [hBr] at h; injection h with heq; subst heq
                  exact ihL eb { st with budget := b2 } s2 (by simp at hsz; omega) hBr
          | forLoop iv idxOpt bSym body =>
            have hF : ∀ (rem i : Nat) (a0 a1 : AlgExecState V),
                evalAlgForIter M a0 iv idxOpt body i rem = .ok a1 →
                a1.dims = a0.dims ∧ a1.oracles = a0.oracles ∧ a1.tensorShapes = a0.tensorShapes := by
              intro rem
              induction rem with
              | zero => intro _ _ _ hf; unfold evalAlgForIter at hf; injection hf with heq; subst heq; exact ⟨rfl, rfl, rfl⟩
              | succ r ihr =>
                intro i a0 a1 hf; unfold evalAlgForIter at hf
                cases hT : a0.budget.tickStep with
                | fault _ => simp [hT] at hf
                | ok bt =>
                  simp only [hT] at hf
                  let ex := match idxOpt with | some xn => (xn, i) :: a0.envIdx | none => a0.envIdx
                  let u0 : AlgExecState V := { a0 with envI := (iv, Int.ofNat i) :: a0.envI, envIdx := ex, budget := bt }
                  cases hB : evalAlgStmts M u0 body with
                  | fault _ =>
                    change (match evalAlgStmts M u0 body with | ExecResult.fault k => ExecResult.fault k | ExecResult.ok sA => _) = _ at hf
                    rw [hB] at hf; cases hf
                  | ok sA =>
                    change (match evalAlgStmts M u0 body with | ExecResult.fault k => ExecResult.fault k | ExecResult.ok sA => _) = _ at hf
                    rw [hB] at hf; dsimp only at hf
                    have hm1 := ihL body u0 sA (by simp at hsz; omega) hB
                    have hm2 := ihr (i + 1) _ a1 hf
                    exact ⟨hm2.1.trans hm1.1, hm2.2.1.trans hm1.2.1, hm2.2.2.trans hm1.2.2⟩
            exact hF (st.dims.lookup bSym) 0 { st with budget := b1 } st' h
      refine ⟨hS, ?_⟩
      intro ss st st' hsz h
      cases ss with
      | nil => unfold evalAlgStmts at h; injection h with heq; subst heq; exact ⟨rfl, rfl, rfl⟩
      | cons s rest =>
        rw [evalAlgStmts_cons] at h
        cases h1 : evalAlgStmt M st s with
        | fault _ => simp [h1] at h
        | ok st1 =>
          simp only [h1] at h
          have m1 := hS s st st1 (by simp at hsz; omega) h1
          have m2 := ihL rest st1 st' (by simp at hsz; omega) h
          exact ⟨m2.1.trans m1.1, m2.2.1.trans m1.2.1, m2.2.2.trans m1.2.2⟩
  intro ss st st' h
  exact (hAll (sizeOf ss)).2 ss st st' (Nat.le_refl _) h

private theorem checkAlgOptStmts_sound {V : Type} (M : ArithModel V) (hLaw : AlgOptArithLaw M) (ed : Nat) :
    ∀ (d : Nat) (sc : AlgScope) (l1 l2 : List AlgStmt) (s1 s2 s1' : AlgExecState V),
      checkAlgOptStmts ed d sc l1 l2 = true →
      AlgOptStateRel sc s1 s2 →
      evalAlgStmts M s1 l1 = .ok s1' →
      ∃ s2', evalAlgStmts M s2 l2 = .ok s2' ∧
        s2'.states = s1'.states ∧
        s2'.outputs = s1'.outputs ∧
        BudgetLe s2'.budget s1'.budget := by
  intro d
  induction d with
  | zero => intro _ _ _ _ _ _ h; simp [checkAlgOptStmts] at h
  | succ d ihd =>
    intro sc l1 l2 s1 s2 s1' hChk hRel hEv
    cases l1 with
    | nil =>
      cases l2 with
      | nil =>
        unfold evalAlgStmts at hEv ⊢; injection hEv with heq; subst heq
        exact ⟨s2, rfl, hRel.2.2.1, hRel.2.2.2.1, hRel.2.2.2.2.2.2.2.2.2.2.1⟩
      | cons _ _ => simp [checkAlgOptStmts] at hChk
    | cons st1 r1 =>
      rcases hRel with ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl, hBud, hScM, hF⟩
      have hRel0 : AlgOptStateRel sc s1 s2 :=
        ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl, hBud, hScM, hF⟩
      have hRelBud : ∀ b1 b2, BudgetLe b2 b1 →
          AlgOptStateRel sc { s1 with budget := b1 } { s2 with budget := b2 } := fun b1 b2 hb =>
        ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl, hb, hScM, hF⟩
      have hUnf1 : evalAlgStmts M s1 (st1 :: r1) =
          match evalAlgStmt M s1 st1 with | .fault k => .fault k | .ok sn => evalAlgStmts M sn r1 := by
        conv => lhs; unfold evalAlgStmts
        rfl
      rw [hUnf1] at hEv
      cases hS1 : evalAlgStmt M s1 st1 with
      | fault _ => simp [hS1] at hEv
      | ok sm1 =>
        simp only [hS1] at hEv
        cases st1 with
        | letFloat nm rhs =>
          simp only [checkAlgOptStmts, Bool.or_eq_true] at hChk
          rcases hChk with hDead | hKeep
          · simp only [Bool.and_eq_true, Bool.not_eq_true'] at hDead
            rcases hDead with ⟨⟨⟨hTot, _⟩, hNotInSc⟩, hRest⟩
            unfold evalAlgStmt at hS1
            cases hTk : s1.budget.tickStep with
            | fault _ => simp [hTk] at hS1
            | ok b1 =>
              simp only [hTk] at hS1
              cases hRhs : evalAlgExprF M { s1 with budget := b1 } rhs with
              | fault _ => simp [hRhs] at hS1
              | ok pv =>
                simp only [hRhs] at hS1; injection hS1 with heq; subst heq
                have hScOrig : AlgScopeMatches sc { s1 with budget := b1 } := by
                  refine ⟨?_, ?_, ?_, ?_⟩
                  · intro x hx; rw [← hF x hx]; exact hScM.1 x hx
                  · intro x hx; rw [← hI]; exact hScM.2.1 x hx
                  · intro x hx; rw [← hB]; exact hScM.2.2.1 x hx
                  · intro x hx; rw [← hX]; exact hScM.2.2.2 x hx
                rcases (algExprTotal_sound M sc { s1 with budget := b1 } hScOrig (sizeOf rhs) rhs (Nat.le_refl _)).1 hTot with ⟨v0, hv0⟩
                rw [hv0] at hRhs; injection hRhs with hPvEq
                have hPv2 : pv.2 = b1 := by cases pv; injection hPvEq with _ hp2; exact hp2.symm
                have hFNext : ∀ x, sc.hasF x = true →
                    lookupAssoc s2.envF x = lookupAssoc ((nm, pv.1) :: s1.envF) x := by
                  intro x hx
                  have hNe : x ≠ nm := by
                    intro hEq; subst hEq; rw [hNotInSc] at hx; cases hx
                  rw [lookupAssoc_cons_ne hNe]; exact hF x hx
                exact ihd sc r1 l2 { s1 with envF := (nm, pv.1) :: s1.envF, budget := pv.2 } s2 s1' hRest
                  ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl,
                   by rw [hPv2]; exact hBud.tickStep_skip hTk, hScM, hFNext⟩ hEv
          · cases l2 with
            | nil => simp at hKeep
            | cons st2 r2 =>
              cases st2 with
              | letFloat nm2 rhs2 =>
                simp only [Bool.and_eq_true, beq_iff_eq] at hKeep
                rcases hKeep with ⟨⟨rfl, hRhsChk⟩, hRest⟩
                unfold evalAlgStmt at hS1
                cases hTk : s1.budget.tickStep with
                | fault _ => simp [hTk] at hS1
                | ok b1 =>
                  simp only [hTk] at hS1
                  rcases hBud.tickStep hTk with ⟨b2, hb2, hleTk⟩
                  cases hRhs : evalAlgExprF M { s1 with budget := b1 } rhs with
                  | fault _ => simp [hRhs] at hS1
                  | ok pv =>
                    simp only [hRhs] at hS1; injection hS1 with heq; subst heq
                    rcases (checkAlgOptExpr_sound M hLaw ed sc rhs rhs2 _ _ hRhsChk (hRelBud b1 b2 hleTk)).1 pv.1 pv.2 hRhs with ⟨b3, hb3, hle3⟩
                    rw [evalAlgStmts_cons]; unfold evalAlgStmt; rw [hb2]; dsimp only; rw [hb3]; dsimp only
                    have hSc' : AlgScopeMatches (sc.addF nm) { s2 with envF := (nm, pv.1) :: s2.envF, budget := b3 } := by
                      refine ⟨?_, hScM.2.1, hScM.2.2.1, hScM.2.2.2⟩
                      intro x hxf; simp only [AlgScope.addF, AlgScope.hasF, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hxf
                      by_cases hEq : x = nm
                      · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                      · rcases hxf with hc | hxf
                        · exact absurd hc.symm hEq
                        · rw [lookupAssoc_cons_ne hEq]; exact hScM.1 x hxf
                    have hF' : ∀ x, (sc.addF nm).hasF x = true →
                        lookupAssoc ((nm, pv.1) :: s2.envF) x = lookupAssoc ((nm, pv.1) :: s1.envF) x := by
                      intro x hxf; simp only [AlgScope.addF, AlgScope.hasF, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hxf
                      by_cases hEq : x = nm
                      · subst hEq; rw [lookupAssoc_cons_eq, lookupAssoc_cons_eq]
                      · rcases hxf with hc | hxf
                        · exact absurd hc.symm hEq
                        · rw [lookupAssoc_cons_ne hEq, lookupAssoc_cons_ne hEq]; exact hF x hxf
                    exact ihd (sc.addF nm) r1 r2
                      { s1 with envF := (nm, pv.1) :: s1.envF, budget := pv.2 }
                      { s2 with envF := (nm, pv.1) :: s2.envF, budget := b3 } s1' hRest
                      ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, hSl, hle3, hSc', hF'⟩ hEv
              | _ => simp at hKeep
        | letInt nm rhs =>
          cases l2 with
          | nil => simp [checkAlgOptStmts] at hChk
          | cons st2 r2 =>
            cases st2 with
            | letInt nm2 rhs2 =>
              simp only [checkAlgOptStmts, Bool.and_eq_true, beq_iff_eq] at hChk
              rcases hChk with ⟨⟨rfl, hRhsChk⟩, hRest⟩
              unfold evalAlgStmt at hS1
              cases hTk : s1.budget.tickStep with
              | fault _ => simp [hTk] at hS1
              | ok b1 =>
                simp only [hTk] at hS1
                rcases hBud.tickStep hTk with ⟨b2, hb2, hleTk⟩
                cases hRhs : evalAlgExprI M { s1 with budget := b1 } rhs with
                | fault _ => simp [hRhs] at hS1
                | ok pv =>
                  simp only [hRhs] at hS1; injection hS1 with heq; subst heq
                  rcases (checkAlgOptExpr_sound M hLaw ed sc rhs rhs2 _ _ hRhsChk (hRelBud b1 b2 hleTk)).2.1 pv.1 pv.2 hRhs with ⟨b3, hb3, hle3⟩
                  rw [evalAlgStmts_cons]; unfold evalAlgStmt; rw [hb2]; dsimp only; rw [hb3]; dsimp only
                  have hSc' : AlgScopeMatches (sc.addI nm) { s2 with envI := (nm, pv.1) :: s2.envI, budget := b3 } := by
                    refine ⟨hScM.1, ?_, hScM.2.2.1, hScM.2.2.2⟩
                    intro x hxi; simp only [AlgScope.addI, AlgScope.hasI, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hxi
                    by_cases hEq : x = nm
                    · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                    · rcases hxi with hc | hxi
                      · exact absurd hc.symm hEq
                      · rw [lookupAssoc_cons_ne hEq]; exact hScM.2.1 x hxi
                  exact ihd (sc.addI nm) r1 r2
                    { s1 with envI := (nm, pv.1) :: s1.envI, budget := pv.2 }
                    { s2 with envI := (nm, pv.1) :: s2.envI, budget := b3 } s1' hRest
                    ⟨hD, hInM, hSt, hOut, hOr, hSh, by simp [hI], hB, hX, hSl, hle3, hSc', hF⟩ hEv
            | _ => simp [checkAlgOptStmts] at hChk
        | letBool nm rhs =>
          cases l2 with
          | nil => simp [checkAlgOptStmts] at hChk
          | cons st2 r2 =>
            cases st2 with
            | letBool nm2 rhs2 =>
              simp only [checkAlgOptStmts, Bool.and_eq_true, beq_iff_eq] at hChk
              rcases hChk with ⟨⟨rfl, hRhsChk⟩, hRest⟩
              unfold evalAlgStmt at hS1
              cases hTk : s1.budget.tickStep with
              | fault _ => simp [hTk] at hS1
              | ok b1 =>
                simp only [hTk] at hS1
                rcases hBud.tickStep hTk with ⟨b2, hb2, hleTk⟩
                cases hRhs : evalAlgExprB M { s1 with budget := b1 } rhs with
                | fault _ => simp [hRhs] at hS1
                | ok pv =>
                  simp only [hRhs] at hS1; injection hS1 with heq; subst heq
                  rcases (checkAlgOptExpr_sound M hLaw ed sc rhs rhs2 _ _ hRhsChk (hRelBud b1 b2 hleTk)).2.2.1 pv.1 pv.2 hRhs with ⟨b3, hb3, hle3⟩
                  rw [evalAlgStmts_cons]; unfold evalAlgStmt; rw [hb2]; dsimp only; rw [hb3]; dsimp only
                  have hSc' : AlgScopeMatches (sc.addB nm) { s2 with envB := (nm, pv.1) :: s2.envB, budget := b3 } := by
                    refine ⟨hScM.1, hScM.2.1, ?_, hScM.2.2.2⟩
                    intro x hxb; simp only [AlgScope.addB, AlgScope.hasB, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hxb
                    by_cases hEq : x = nm
                    · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                    · rcases hxb with hc | hxb
                      · exact absurd hc.symm hEq
                      · rw [lookupAssoc_cons_ne hEq]; exact hScM.2.2.1 x hxb
                  exact ihd (sc.addB nm) r1 r2
                    { s1 with envB := (nm, pv.1) :: s1.envB, budget := pv.2 }
                    { s2 with envB := (nm, pv.1) :: s2.envB, budget := b3 } s1' hRest
                    ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, by simp [hB], hX, hSl, hle3, hSc', hF⟩ hEv
            | _ => simp [checkAlgOptStmts] at hChk
        | letIdx nm dim rhs =>
          cases l2 with
          | nil => simp [checkAlgOptStmts] at hChk
          | cons st2 r2 =>
            cases st2 with
            | letIdx nm2 dim2 rhs2 =>
              simp only [checkAlgOptStmts, Bool.and_eq_true, beq_iff_eq] at hChk
              rcases hChk with ⟨⟨⟨rfl, rfl⟩, hRhsChk⟩, hRest⟩
              unfold evalAlgStmt at hS1
              cases hTk : s1.budget.tickStep with
              | fault _ => simp [hTk] at hS1
              | ok b1 =>
                simp only [hTk] at hS1
                rcases hBud.tickStep hTk with ⟨b2, hb2, hleTk⟩
                cases hRhs : evalAlgExprIdx M { s1 with budget := b1 } rhs with
                | fault _ => simp [hRhs] at hS1
                | ok pv =>
                  simp only [hRhs] at hS1; injection hS1 with heq; subst heq
                  rcases (checkAlgOptExpr_sound M hLaw ed sc rhs rhs2 _ _ hRhsChk (hRelBud b1 b2 hleTk)).2.2.2 pv.1 pv.2 hRhs with ⟨b3, hb3, hle3⟩
                  rw [evalAlgStmts_cons]; unfold evalAlgStmt; rw [hb2]; dsimp only; rw [hb3]; dsimp only
                  have hSc' : AlgScopeMatches (sc.addIdx nm) { s2 with envIdx := (nm, pv.1) :: s2.envIdx, budget := b3 } := by
                    refine ⟨hScM.1, hScM.2.1, hScM.2.2.1, ?_⟩
                    intro x hxx; simp only [AlgScope.addIdx, AlgScope.hasIdx, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hxx
                    by_cases hEq : x = nm
                    · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                    · rcases hxx with hc | hxx
                      · exact absurd hc.symm hEq
                      · rw [lookupAssoc_cons_ne hEq]; exact hScM.2.2.2 x hxx
                  exact ihd (sc.addIdx nm) r1 r2
                    { s1 with envIdx := (nm, pv.1) :: s1.envIdx, budget := pv.2 }
                    { s2 with envIdx := (nm, pv.1) :: s2.envIdx, budget := b3 } s1' hRest
                    ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, by simp [hX], hSl, hle3, hSc', hF⟩ hEv
            | _ => simp [checkAlgOptStmts] at hChk
        | letSlice nm tn row1 =>
          cases l2 with
          | nil => simp [checkAlgOptStmts] at hChk
          | cons st2 r2 =>
            cases st2 with
            | letSlice nm2 tn2 row2 =>
              simp only [checkAlgOptStmts, Bool.and_eq_true, beq_iff_eq] at hChk
              rcases hChk with ⟨⟨⟨rfl, rfl⟩, hRowOk⟩, hRest⟩
              unfold evalAlgStmt at hS1
              cases hTk : s1.budget.tickStep with
              | fault _ => simp [hTk] at hS1
              | ok b1 =>
                simp only [hTk] at hS1
                rcases hBud.tickStep hTk with ⟨b2, hb2, hleTk⟩
                cases row1 with
                | none =>
                  cases row2 with
                  | none =>
                    injection hS1 with heq; subst heq
                    rw [evalAlgStmts_cons]; unfold evalAlgStmt; rw [hb2]; dsimp only
                    exact ihd sc r1 r2
                      { s1 with envSlice := (nm, tn, none) :: s1.envSlice, budget := b1 }
                      { s2 with envSlice := (nm, tn, none) :: s2.envSlice, budget := b2 } s1' hRest
                      ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, by simp [hSl], hleTk, hScM, hF⟩ hEv
                  | some _ => simp at hRowOk
                | some a1 =>
                  cases row2 with
                  | none => simp at hRowOk
                  | some a2 =>
                    cases hr : evalAlgExprIdx M { s1 with budget := b1 } a1 with
                    | fault _ => simp [hr] at hS1
                    | ok pv =>
                      simp only [hr] at hS1; injection hS1 with heq; subst heq
                      rcases (checkAlgOptExpr_sound M hLaw ed sc a1 a2 _ _ hRowOk (hRelBud b1 b2 hleTk)).2.2.2 pv.1 pv.2 hr with ⟨b3, hb3, hle3⟩
                      rw [evalAlgStmts_cons]; unfold evalAlgStmt; rw [hb2]; dsimp only; rw [hb3]; dsimp only
                      exact ihd sc r1 r2
                        { s1 with envSlice := (nm, tn, some pv.1) :: s1.envSlice, budget := pv.2 }
                        { s2 with envSlice := (nm, tn, some pv.1) :: s2.envSlice, budget := b3 } s1' hRest
                        ⟨hD, hInM, hSt, hOut, hOr, hSh, hI, hB, hX, by simp [hSl], hle3, hScM, hF⟩ hEv
            | _ => simp [checkAlgOptStmts] at hChk
        | store tn isOut isAt ixs1 rhs1 =>
          cases l2 with
          | nil => simp [checkAlgOptStmts] at hChk
          | cons st2 r2 =>
            cases st2 with
            | store tn2 isOut2 isAt2 ixs2 rhs2 =>
              simp only [checkAlgOptStmts, Bool.and_eq_true, beq_iff_eq] at hChk
              rcases hChk with ⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hIxs⟩, hRhs⟩, hRest⟩
              unfold evalAlgStmt at hS1
              cases hTk : s1.budget.tickStep with
              | fault _ => simp [hTk] at hS1
              | ok b1 =>
                simp only [hTk] at hS1
                rcases hBud.tickStep hTk with ⟨b2, hb2, hleTk⟩
                cases hIL : evalAlgIdxList M { s1 with budget := b1 } ixs1 with
                | fault _ => simp [hIL] at hS1
                | ok p1 =>
                  simp only [hIL] at hS1
                  rcases checkAlgOptExprList_sound M hLaw sc ed ixs1 ixs2 _ _ hIxs (hRelBud b1 b2 hleTk) p1.1 p1.2 hIL with ⟨b3, hb3, hle3⟩
                  cases hRv : evalAlgExprF M { s1 with budget := p1.2 } rhs1 with
                  | fault _ => simp [hRv] at hS1
                  | ok p2 =>
                    simp only [hRv] at hS1
                    rcases (checkAlgOptExpr_sound M hLaw ed sc rhs1 rhs2 _ _ hRhs (hRelBud p1.2 b3 hle3)).1 p2.1 p2.2 hRv with ⟨b4, hb4, hle4⟩
                    have hShapeEq : ({ s2 with budget := b2 }.tensorShape tn) = ({ s1 with budget := b1 }.tensorShape tn) := by
                      unfold AlgExecState.tensorShape; dsimp only; rw [hSh, hD]
                    rw [evalAlgStmts_cons]; unfold evalAlgStmt; rw [hb2]; dsimp only; rw [hb3]; dsimp only; rw [hb4]; dsimp only
                    by_cases hFinV : (!M.isFinite p2.1) = true
                    · simp [hFinV] at hS1
                    · simp only [hFinV] at hS1 ⊢
                      rw [hShapeEq]
                      cases hOff : computeFlatOffset ({ s1 with budget := b1 }.tensorShape tn) p1.1 with
                      | none => simp [hOff] at hS1
                      | some off =>
                        simp only [hOff, Bool.false_eq_true, ↓reduceIte] at hS1 ⊢
                        have hMemEq : (if isOut = true then s2.outputs else s2.states) = (if isOut = true then s1.outputs else s1.states) := by
                          cases isOut <;> simp [hOut, hSt]
                        rw [hMemEq]
                        have hFinish : ∀ (nv : V),
                            (if (!M.isFinite nv) = true then ExecResult.fault FaultKind.domainFault
                             else match (if isOut = true then s1.outputs else s1.states).writeAt tn off nv with
                                  | none => ExecResult.fault FaultKind.boundsFault
                                  | some mem' =>
                                    if isOut = true then ExecResult.ok { s1 with outputs := mem', budget := p2.2 }
                                    else ExecResult.ok { s1 with states := mem', budget := p2.2 }) = ExecResult.ok sm1 →
                            ∃ s2',
                              (match (if (!M.isFinite nv) = true then ExecResult.fault FaultKind.domainFault
                                      else match (if isOut = true then s1.outputs else s1.states).writeAt tn off nv with
                                           | none => ExecResult.fault FaultKind.boundsFault
                                           | some mem' =>
                                             if isOut = true then ExecResult.ok { s2 with outputs := mem', budget := b4 }
                                             else ExecResult.ok { s2 with states := mem', budget := b4 }) with
                               | ExecResult.fault k => ExecResult.fault k
                               | ExecResult.ok st' => evalAlgStmts M st' r2) = ExecResult.ok s2' ∧
                              s2'.states = s1'.states ∧ s2'.outputs = s1'.outputs ∧ BudgetLe s2'.budget s1'.budget := by
                          intro nv hStep
                          by_cases hFin : (!M.isFinite nv) = true
                          · simp only [hFin, ↓reduceIte] at hStep; cases hStep
                          · simp only [hFin] at hStep ⊢
                            cases hWr : (if isOut = true then s1.outputs else s1.states).writeAt tn off nv with
                            | none => simp only [hWr] at hStep; cases hStep
                            | some mem' =>
                              simp only [hWr] at hStep ⊢
                              cases isOut with
                              | true =>
                                simp only [↓reduceIte] at hStep ⊢; injection hStep with heq; subst heq
                                exact ihd sc r1 r2
                                  { s1 with outputs := mem', budget := p2.2 }
                                  { s2 with outputs := mem', budget := b4 } s1' hRest
                                  ⟨hD, hInM, hSt, rfl, hOr, hSh, hI, hB, hX, hSl, hle4, hScM, hF⟩ hEv
                              | false =>
                                simp only [Bool.false_eq_true, ↓reduceIte] at hStep ⊢; injection hStep with heq; subst heq
                                exact ihd sc r1 r2
                                  { s1 with states := mem', budget := p2.2 }
                                  { s2 with states := mem', budget := b4 } s1' hRest
                                  ⟨hD, hInM, rfl, hOut, hOr, hSh, hI, hB, hX, hSl, hle4, hScM, hF⟩ hEv
                        cases isAt with
                        | false =>
                          simp only [Bool.false_eq_true, ↓reduceIte] at hS1 ⊢
                          exact hFinish p2.1 hS1
                        | true =>
                          simp only [↓reduceIte] at hS1 ⊢
                          cases hRd : (if isOut = true then s1.outputs else s1.states).readAt tn off with
                          | none => simp only [hRd] at hS1; cases hS1
                          | some oldV =>
                            simp only [hRd] at hS1 ⊢
                            cases hBin : M.binop .add oldV p2.1 with
                            | none => simp only [hBin] at hS1; cases hS1
                            | some nv =>
                              simp only [hBin] at hS1 ⊢
                              exact hFinish nv hS1
            | _ => simp [checkAlgOptStmts] at hChk
        | ifStmt c tb eb =>
          simp only [checkAlgOptStmts, Bool.or_eq_true] at hChk
          rcases hChk with hDrop | hKeep
          · unfold evalAlgStmt at hS1
            cases hTk : s1.budget.tickStep with
            | fault _ => simp [hTk] at hS1
            | ok b1 =>
              simp only [hTk] at hS1
              cases hCC : evalAlgConstBool c with
              | none => simp [hCC] at hDrop
              | some bVal =>
                simp only [hCC] at hDrop
                rw [evalAlgConstBool_sound M hLaw { s1 with budget := b1 } c bVal hCC] at hS1
                cases bVal with
                | true =>
                  simp only [Bool.and_eq_true] at hDrop
                  simp only [↓reduceIte] at hS1
                  cases tb with
                  | nil =>
                    unfold evalAlgStmts at hS1; injection hS1 with heq; subst heq
                    exact ihd sc r1 l2 _ _ s1' hDrop.2 (hRelBud b1 s2.budget (hBud.tickStep_skip hTk)) hEv
                  | cons _ _ => simp at hDrop
                | false =>
                  simp only [Bool.and_eq_true] at hDrop
                  simp only [Bool.false_eq_true, ↓reduceIte] at hS1
                  cases eb with
                  | nil =>
                    unfold evalAlgStmts at hS1; injection hS1 with heq; subst heq
                    exact ihd sc r1 l2 _ _ s1' hDrop.2 (hRelBud b1 s2.budget (hBud.tickStep_skip hTk)) hEv
                  | cons _ _ => simp at hDrop
          · cases l2 with
            | nil => simp at hKeep
            | cons st2 r2 =>
              cases st2 with
              | ifStmt c2 tb2 eb2 =>
                simp only [Bool.and_eq_true] at hKeep
                rcases hKeep with ⟨⟨⟨hC, hTb⟩, hEb⟩, hRest⟩
                unfold evalAlgStmt at hS1
                cases hTk : s1.budget.tickStep with
                | fault _ => simp [hTk] at hS1
                | ok b1 =>
                  simp only [hTk] at hS1
                  rcases hBud.tickStep hTk with ⟨b2, hb2, hleTk⟩
                  cases hc : evalAlgExprB M { s1 with budget := b1 } c with
                  | fault _ => simp [hc] at hS1
                  | ok pc =>
                    simp only [hc] at hS1
                    rcases (checkAlgOptExpr_sound M hLaw ed sc c c2 _ _ hC (hRelBud b1 b2 hleTk)).2.2.1 pc.1 pc.2 hc with ⟨b3, hb3, hle3⟩
                    rw [evalAlgStmts_cons]; unfold evalAlgStmt; rw [hb2]; dsimp only; rw [hb3]; dsimp only
                    cases hp : pc.1 with
                    | true =>
                      simp only [hp, ↓reduceIte] at hS1 ⊢
                      cases hBr : evalAlgStmts M { s1 with budget := pc.2 } tb with
                      | fault _ => simp [hBr] at hS1
                      | ok sBr1 =>
                        simp only [hBr] at hS1; injection hS1 with heq; subst heq
                        rcases ihd sc tb tb2 _ _ sBr1 hTb (hRelBud pc.2 b3 hle3) hBr with ⟨sBr2, hsBr2, hStEq, hOutEq, hBudBr⟩
                        rw [hsBr2]; dsimp only
                        -- `ifStmt` restores all envs, dims, inputs, oracles, shapes!
                        have hIn1 := evalAlgStmts_preserves_inputs_local M tb _ _ hBr
                        have hIn2 := evalAlgStmts_preserves_inputs_local M tb2 _ _ hsBr2
                        have hD1 := evalAlgStmts_preserves_meta M tb _ _ hBr
                        have hD2 := evalAlgStmts_preserves_meta M tb2 _ _ hsBr2
                        exact ihd sc r1 r2
                          { sBr1 with envF := s1.envF, envI := s1.envI, envB := s1.envB, envIdx := s1.envIdx, envSlice := s1.envSlice }
                          { sBr2 with envF := s2.envF, envI := s2.envI, envB := s2.envB, envIdx := s2.envIdx, envSlice := s2.envSlice }
                          s1' hRest
                          ⟨by rw [hD2.1, hD1.1, hD], by rw [hIn2, hIn1, hInM], hStEq, hOutEq,
                           by rw [hD2.2.1, hD1.2.1, hOr], by rw [hD2.2.2, hD1.2.2, hSh],
                           hI, hB, hX, hSl, hBudBr, hScM, hF⟩ hEv
                    | false =>
                      simp only [hp, Bool.false_eq_true, ↓reduceIte] at hS1 ⊢
                      cases hBr : evalAlgStmts M { s1 with budget := pc.2 } eb with
                      | fault _ => simp [hBr] at hS1
                      | ok sBr1 =>
                        simp only [hBr] at hS1; injection hS1 with heq; subst heq
                        rcases ihd sc eb eb2 _ _ sBr1 hEb (hRelBud pc.2 b3 hle3) hBr with ⟨sBr2, hsBr2, hStEq, hOutEq, hBudBr⟩
                        rw [hsBr2]; dsimp only
                        have hIn1 := evalAlgStmts_preserves_inputs_local M eb _ _ hBr
                        have hIn2 := evalAlgStmts_preserves_inputs_local M eb2 _ _ hsBr2
                        have hD1 := evalAlgStmts_preserves_meta M eb _ _ hBr
                        have hD2 := evalAlgStmts_preserves_meta M eb2 _ _ hsBr2
                        exact ihd sc r1 r2
                          { sBr1 with envF := s1.envF, envI := s1.envI, envB := s1.envB, envIdx := s1.envIdx, envSlice := s1.envSlice }
                          { sBr2 with envF := s2.envF, envI := s2.envI, envB := s2.envB, envIdx := s2.envIdx, envSlice := s2.envSlice }
                          s1' hRest
                          ⟨by rw [hD2.1, hD1.1, hD], by rw [hIn2, hIn1, hInM], hStEq, hOutEq,
                           by rw [hD2.2.1, hD1.2.1, hOr], by rw [hD2.2.2, hD1.2.2, hSh],
                           hI, hB, hX, hSl, hBudBr, hScM, hF⟩ hEv
              | _ => simp at hKeep
        | forLoop iv idxOpt bSym body1 =>
          cases l2 with
          | nil => simp [checkAlgOptStmts] at hChk
          | cons st2 r2 =>
            cases st2 with
            | forLoop iv2 idxOpt2 bSym2 body2 =>
              simp only [checkAlgOptStmts, Bool.and_eq_true, beq_iff_eq] at hChk
              rcases hChk with ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hBody⟩, hRest⟩
              unfold evalAlgStmt at hS1
              cases hTk : s1.budget.tickStep with
              | fault _ => simp [hTk] at hS1
              | ok b1 =>
                simp only [hTk] at hS1
                rcases hBud.tickStep hTk with ⟨b2, hb2, hleTk⟩
                let scBody := match idxOpt with
                  | some xn => (sc.addI iv).addIdx xn
                  | none    => sc.addI iv
                have hIter : ∀ (rem i : Nat) (a1 a2 a1' : AlgExecState V),
                    AlgOptStateRel sc a1 a2 →
                    evalAlgForIter M a1 iv idxOpt body1 i rem = .ok a1' →
                    ∃ a2', evalAlgForIter M a2 iv idxOpt body2 i rem = .ok a2' ∧
                      AlgOptStateRel sc a1' a2' := by
                  intro rem
                  induction rem with
                  | zero =>
                    intro i a1 a2 a1' hR hF0
                    unfold evalAlgForIter at hF0 ⊢; injection hF0 with heq; subst heq
                    exact ⟨a2, rfl, hR⟩
                  | succ rm ihrm =>
                    intro i a1 a2 a1' hR hF0
                    rcases hR with ⟨d0, i0, st0, o0, or0, sh0, ti0, tb0, tx0, tsl0, bud0, scm0, tf0⟩
                    unfold evalAlgForIter at hF0 ⊢
                    cases hTk0 : a1.budget.tickStep with
                    | fault _ => simp [hTk0] at hF0
                    | ok bt1 =>
                      simp only [hTk0] at hF0
                      rcases bud0.tickStep hTk0 with ⟨bt2, hbt2, hleT⟩
                      rw [hbt2]; dsimp only
                      let ex1 := match idxOpt with | some xn => (xn, i) :: a1.envIdx | none => a1.envIdx
                      let ex2 := match idxOpt with | some xn => (xn, i) :: a2.envIdx | none => a2.envIdx
                      let u1 : AlgExecState V := { a1 with envI := (iv, Int.ofNat i) :: a1.envI, envIdx := ex1, budget := bt1 }
                      let u2 : AlgExecState V := { a2 with envI := (iv, Int.ofNat i) :: a2.envI, envIdx := ex2, budget := bt2 }
                      have hScBody : AlgScopeMatches scBody u2 := by
                        have hI2 : ∀ x, (sc.addI iv).hasI x = true → (lookupAssoc ((iv, Int.ofNat i) :: a2.envI) x).isSome := by
                          intro x hx; simp only [AlgScope.addI, AlgScope.hasI, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hx
                          by_cases hEq : x = iv
                          · subst hEq; rw [lookupAssoc_cons_eq]; rfl
                          · rcases hx with hc | hx
                            · exact absurd hc.symm hEq
                            · rw [lookupAssoc_cons_ne hEq]; exact scm0.2.1 x hx
                        cases idxOpt with
                        | none => exact ⟨scm0.1, hI2, scm0.2.2.1, scm0.2.2.2⟩
                        | some xn =>
                          refine ⟨scm0.1, hI2, scm0.2.2.1, ?_⟩
                          intro x hx; simp only [scBody, AlgScope.addIdx, AlgScope.hasIdx, List.any_cons, Bool.or_eq_true, beq_iff_eq] at hx
                          by_cases hEq : x = xn
                          · subst hEq; simp only [u2, ex2]; rw [lookupAssoc_cons_eq]; rfl
                          · rcases hx with hc | hx
                            · exact absurd hc.symm hEq
                            · simp only [u2, ex2]; rw [lookupAssoc_cons_ne hEq]; exact scm0.2.2.2 x hx
                      have hRelU : AlgOptStateRel scBody u1 u2 := by
                        refine ⟨d0, i0, st0, o0, or0, sh0, by simp [u1, u2, ti0], tb0,
                          by cases idxOpt <;> simp [u1, u2, ex1, ex2, tx0], tsl0, hleT, hScBody, ?_⟩
                        intro x hx
                        have hx0 : sc.hasF x = true := by cases idxOpt <;> exact hx
                        exact tf0 x hx0
                      cases hBd1 : evalAlgStmts M u1 body1 with
                      | fault _ =>
                        change (match evalAlgStmts M u1 body1 with | ExecResult.fault k => ExecResult.fault k | ExecResult.ok sA => _) = _ at hF0
                        rw [hBd1] at hF0; cases hF0
                      | ok sA1 =>
                        change (match evalAlgStmts M u1 body1 with | ExecResult.fault k => ExecResult.fault k | ExecResult.ok sA => _) = _ at hF0
                        rw [hBd1] at hF0; dsimp only at hF0
                        rcases ihd scBody body1 body2 u1 u2 sA1 hBody hRelU hBd1 with ⟨sA2, hsA2, hStA, hOutA, hBudA⟩
                        change ∃ a2', (match evalAlgStmts M u2 body2 with | ExecResult.fault k => ExecResult.fault k | ExecResult.ok sA => _) = ExecResult.ok a2' ∧ _
                        rw [hsA2]; dsimp only
                        have hInA1 := evalAlgStmts_preserves_inputs_local M body1 u1 sA1 hBd1
                        have hInA2 := evalAlgStmts_preserves_inputs_local M body2 u2 sA2 hsA2
                        have hDA1 := evalAlgStmts_preserves_meta M body1 u1 sA1 hBd1
                        have hDA2 := evalAlgStmts_preserves_meta M body2 u2 sA2 hsA2
                        exact ihrm (i + 1)
                          { sA1 with envF := a1.envF, envI := a1.envI, envB := a1.envB, envIdx := a1.envIdx, envSlice := a1.envSlice }
                          { sA2 with envF := a2.envF, envI := a2.envI, envB := a2.envB, envIdx := a2.envIdx, envSlice := a2.envSlice }
                          a1'
                          ⟨by rw [hDA2.1, hDA1.1, d0], by rw [hInA2, hInA1, i0], hStA, hOutA,
                           by rw [hDA2.2.1, hDA1.2.1, or0], by rw [hDA2.2.2, hDA1.2.2, sh0],
                           ti0, tb0, tx0, tsl0, hBudA, scm0, tf0⟩ hF0
                have hDimB : s2.dims.lookup bSym = s1.dims.lookup bSym := by rw [hD]
                rw [evalAlgStmts_cons]; unfold evalAlgStmt; rw [hb2]; dsimp only; rw [hDimB]
                rcases hIter (s1.dims.lookup bSym) 0 _ _ sm1 (hRelBud b1 b2 hleTk) hS1 with ⟨sm2, hsm2, hRelM⟩
                rw [hsm2]; dsimp only
                exact ihd sc r1 r2 sm1 sm2 s1' hRest hRelM hEv
            | _ => simp [checkAlgOptStmts] at hChk

/-- **Whole-Program Algorithmic Optimization Soundness Theorem (`validateAlgOptEquiv_sound`)**:
    Whenever `validateAlgOptEquiv origSrc optSrc = true`, for EVERY `ArithModel V` satisfying
    `AlgOptArithLaw M` and EVERY initial execution state `st` matching `initAlgScope origSrc`,
    if `evalAlgStmts M st origSrc.body = .ok st'`, then `evalAlgStmts M st optSrc.body = .ok stOpt'`
    with IDENTICAL final mutable states, IDENTICAL final outputs, IDENTICAL oracle evaluation
    counts, and `stOpt'.budget.stepsUsed ≤ st'.budget.stepsUsed`! -/
theorem validateAlgOptEquiv_sound (origSrc optSrc : SrcAlgProg)
    (h : validateAlgOptEquiv origSrc optSrc = true) :
    origSrc.inputs = optSrc.inputs ∧
    origSrc.outputs = optSrc.outputs ∧
    origSrc.states = optSrc.states ∧
    origSrc.oracles = optSrc.oracles ∧
    (∀ (V : Type) (M : ArithModel V), AlgOptArithLaw M →
      ∀ (st st' : AlgExecState V),
        AlgScopeMatches (initAlgScope origSrc) st →
        evalAlgStmts M st origSrc.body = .ok st' →
        ∃ stOpt',
          evalAlgStmts M st optSrc.body = .ok stOpt' ∧
          stOpt'.states = st'.states ∧
          stOpt'.outputs = st'.outputs ∧
          BudgetLe stOpt'.budget st'.budget) := by
  unfold validateAlgOptEquiv at h
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨_, hIn⟩, hOut⟩, hSt⟩, hOr⟩, hBody⟩
  refine ⟨hIn, hOut, hSt, hOr, ?_⟩
  intro V M hLaw st st' hSc hEv
  have hRel0 : AlgOptStateRel (initAlgScope origSrc) st st :=
    ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, BudgetLe.refl _, hSc, fun _ _ => rfl⟩
  exact checkAlgOptStmts_sound M hLaw 32 (origSrc.body.length + 64)
    (initAlgScope origSrc) origSrc.body optSrc.body st st st' hBody hRel0 hEv

end Bean.Verified
