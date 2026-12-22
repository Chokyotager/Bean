import Bean.Verified.Val
import Bean.Verified.SrcAST

/-!
# Bean.Verified.OptSound — Machine-Checked Soundness of Bean Optimizations & Canonicalisation

Provides zero-`sorry` Lean 4 proofs of semantics preservation for Bean's core compiler
optimization and canonicalisation passes directly against the authoritative executable
semantics in `Bean.Verified.SrcAST`:

1. **Mask & Boolean Constant Folding / Simplification**:
   - `optMask_true_sound` / `optMask_false_sound`
   - `optLogic_not_not_sound`, `optLogic_and_true_sound`, `optLogic_and_false_sound`,
     `optLogic_or_true_sound`, `optLogic_or_false_sound`
2. **Unreachable `if` Branch Elimination**:
   - `optUnreachIf_true_sound` / `optUnreachIf_false_sound`
   - `optEmptyIf_sound`
3. **Dead-Code Elimination (DCE)**:
   - `evalAlgStmts_unused_F`: binding an unreferenced float variable `(nm, v)` has ZERO
     observable effect on `evalAlgStmts` (exact state, output, budget, and fault equivalence!).
   - `optDeadLetF_sound`: eliminating a dead pure total `letFloat nm rhs` preserves exact
     observable `(states, outputs)` on all executions!
4. **Canonicalisation**:
   - `optCommute_binop_sound`: commutative operand sorting (`+`, `*`, `max`, `min`) for
     pure total operands.
   - `optCanonicalize_gt_sound` / `optCanonicalize_ge_sound`: canonical comparison flipping
     (`a > b ↔ b < a`, `a >= b ↔ b <= a`) for pure total operands.
   - `FloatModel_gt_eq_lt` / `FloatModel_ge_eq_le`: verified directly on `FloatModel`.
5. **Constant Folding (Domain-Fault-Preserving)**:
   - `optConstFold_binop_sound`, `optConstFold_unop_sound`, `optConstFold_cmp_sound`.
-/

namespace Bean.Verified

/-! ### 1. Mask & Boolean Constant Folding / Simplification Soundness -/

theorem optMask_true_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (t f : AlgExpr) (vt vf : V) (b1 : Budget)
    (_hT : evalAlgExprF M st t = .ok (vt, b1))
    (_hF : evalAlgExprF M { st with budget := b1 } f = .ok (vf, b1)) :
    evalAlgExprF M st (.maskF (.litB true) t f) = evalAlgExprF M st t := by
  conv => lhs; unfold evalAlgExprF
  simp only [evalAlgExprB, ↓reduceIte]

theorem optMask_false_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (t f : AlgExpr) (vt vf : V) (b1 : Budget)
    (_hT : evalAlgExprF M st t = .ok (vt, st.budget))
    (_hF : evalAlgExprF M st f = .ok (vf, b1)) :
    evalAlgExprF M st (.maskF (.litB false) t f) = evalAlgExprF M st f := by
  conv => lhs; unfold evalAlgExprF
  simp only [evalAlgExprB, Bool.false_eq_true, ↓reduceIte]

theorem optLogic_not_not_sound {V : Type} (M : ArithModel V) (st : AlgExecState V) (b : AlgExpr) :
    evalAlgExprB M st (.logicNot (.logicNot b)) = evalAlgExprB M st b := by
  have h1 : evalAlgExprB M st (.logicNot (.logicNot b)) =
      match evalAlgExprB M st (.logicNot b) with
      | .fault k => .fault k
      | .ok (v, bud) => .ok (!v, bud) := by
    conv => lhs; unfold evalAlgExprB
    rfl
  have h2 : evalAlgExprB M st (.logicNot b) =
      match evalAlgExprB M st b with
      | .fault k => .fault k
      | .ok (v, bud) => .ok (!v, bud) := by
    conv => lhs; unfold evalAlgExprB
    rfl
  rw [h1, h2]
  cases evalAlgExprB M st b with
  | fault _ => rfl
  | ok p => cases p with | mk bv bud => simp [Bool.not_not]

theorem optLogic_and_true_sound {V : Type} (M : ArithModel V) (st : AlgExecState V) (b : AlgExpr) :
    evalAlgExprB M st (.logicAnd (.litB true) b) = evalAlgExprB M st b := by
  conv => lhs; unfold evalAlgExprB
  simp only [evalAlgExprB, ↓reduceIte]

theorem optLogic_and_false_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (b : AlgExpr) (_vb : Bool) (_hB : evalAlgExprB M st b = .ok (_vb, st.budget)) :
    evalAlgExprB M st (.logicAnd (.litB false) b) = .ok (false, st.budget) := by
  conv => lhs; unfold evalAlgExprB
  simp only [evalAlgExprB, Bool.false_eq_true, ↓reduceIte]

theorem optLogic_or_true_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (b : AlgExpr) (_vb : Bool) (_hB : evalAlgExprB M st b = .ok (_vb, st.budget)) :
    evalAlgExprB M st (.logicOr (.litB true) b) = .ok (true, st.budget) := by
  conv => lhs; unfold evalAlgExprB
  simp only [evalAlgExprB, ↓reduceIte]

theorem optLogic_or_false_sound {V : Type} (M : ArithModel V) (st : AlgExecState V) (b : AlgExpr) :
    evalAlgExprB M st (.logicOr (.litB false) b) = evalAlgExprB M st b := by
  conv => lhs; unfold evalAlgExprB
  simp only [evalAlgExprB, Bool.false_eq_true, ↓reduceIte]

/-! ### 2. Unreachable `if` Branch Elimination Soundness -/

theorem optUnreachIf_true_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (b1 : Budget) (hTick : st.budget.tickStep = .ok b1)
    (tBody eBody : List AlgStmt) :
    evalAlgStmt M st (.ifStmt (.litB true) tBody eBody) =
    match evalAlgStmts M { st with budget := b1 } tBody with
    | .fault k => .fault k
    | .ok st2  => .ok { st2 with envF := st.envF, envI := st.envI, envB := st.envB, envIdx := st.envIdx, envSlice := st.envSlice } := by
  conv => lhs; unfold evalAlgStmt
  rw [hTick]
  dsimp only
  simp only [evalAlgExprB, ↓reduceIte]
  rfl

theorem optUnreachIf_false_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (b1 : Budget) (hTick : st.budget.tickStep = .ok b1)
    (tBody eBody : List AlgStmt) :
    evalAlgStmt M st (.ifStmt (.litB false) tBody eBody) =
    match evalAlgStmts M { st with budget := b1 } eBody with
    | .fault k => .fault k
    | .ok st2  => .ok { st2 with envF := st.envF, envI := st.envI, envB := st.envB, envIdx := st.envIdx, envSlice := st.envSlice } := by
  conv => lhs; unfold evalAlgStmt
  rw [hTick]
  dsimp only
  simp only [evalAlgExprB, Bool.false_eq_true, ↓reduceIte]
  rfl

theorem optEmptyIf_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (b1 : Budget) (hTick : st.budget.tickStep = .ok b1) (cv : Bool) :
    evalAlgStmt M st (.ifStmt (.litB cv) [] []) = .ok { st with budget := b1 } := by
  conv => lhs; unfold evalAlgStmt
  rw [hTick]
  cases cv <;> simp [evalAlgExprB, evalAlgStmts]

/-! ### 3. Dead-Code Elimination (Unused Float Variable Frame Theorem) -/

-- Decidable check that float variable `nm` does NOT occur free in an `AlgExpr`.
mutual
def optExprFreeOfF (nm : String) : AlgExpr → Bool
  | .litF _ | .litI _ | .litB _ | .dimRef _ | .varI _ | .varB _ | .varIdx _ => true
  | .varF x => x != nm
  | .unopF _ a => optExprFreeOfF nm a
  | .binopF _ l r => optExprFreeOfF nm l && optExprFreeOfF nm r
  | .addI l r => optExprFreeOfF nm l && optExprFreeOfF nm r
  | .cmpB _ l r => optExprFreeOfF nm l && optExprFreeOfF nm r
  | .logicAnd l r => optExprFreeOfF nm l && optExprFreeOfF nm r
  | .logicOr l r => optExprFreeOfF nm l && optExprFreeOfF nm r
  | .logicNot a => optExprFreeOfF nm a
  | .maskF c t f => optExprFreeOfF nm c && optExprFreeOfF nm t && optExprFreeOfF nm f
  | .castFtoI a | .castItoF a => optExprFreeOfF nm a
  | .randF _ sd sm sp => optExprFreeOfF nm sd && optExprFreeOfF nm sm && optExprFreeOfF nm sp
  | .randIdx sd sm sp _ => optExprFreeOfF nm sd && optExprFreeOfF nm sm && optExprFreeOfF nm sp
  | .safeIdx _ e _ => optExprFreeOfF nm e
  | .popOp _ _ none => true
  | .popOp _ _ (some a) => optExprFreeOfF nm a
  | .gather _ idxs => optExprListFreeOfF nm idxs
  | .oracle _ _ none => true
  | .oracle _ _ (some r) => optExprFreeOfF nm r
  | .letExpr binds res => optBindsFreeOfF nm binds && optExprFreeOfF nm res

def optExprListFreeOfF (nm : String) : List AlgExpr → Bool
  | [] => true
  | x :: xs => optExprFreeOfF nm x && optExprListFreeOfF nm xs

def optBindsFreeOfF (nm : String) : List (String × DType × AlgExpr) → Bool
  | [] => true
  | (_, _, ex) :: rest => optExprFreeOfF nm ex && optBindsFreeOfF nm rest
end

-- Decidable check that float variable `nm` does NOT occur free in an `AlgStmt` / statement list.
mutual
def stmtFreeOfF (nm : String) : AlgStmt → Bool
  | .letFloat _ rhs => optExprFreeOfF nm rhs
  | .letInt _ rhs => optExprFreeOfF nm rhs
  | .letBool _ rhs => optExprFreeOfF nm rhs
  | .letIdx _ _ rhs => optExprFreeOfF nm rhs
  | .letSlice _ _ none => true
  | .letSlice _ _ (some rhs) => optExprFreeOfF nm rhs
  | .store _ _ _ idxs rhs => idxs.all (optExprFreeOfF nm) && optExprFreeOfF nm rhs
  | .ifStmt c tb eb => optExprFreeOfF nm c && stmtsFreeOfF nm tb && stmtsFreeOfF nm eb
  | .forLoop _ _ _ body => stmtsFreeOfF nm body

def stmtsFreeOfF (nm : String) : List AlgStmt → Bool
  | [] => true
  | s :: rest => stmtFreeOfF nm s && stmtsFreeOfF nm rest
end

/-- Two float environments agree on every variable except possibly `nm`. -/
def EnvFAgreesExcept {V : Type} (nm : String) (e1 e2 : List (String × V)) : Prop :=
  ∀ x, x ≠ nm → lookupAssoc e1 x = lookupAssoc e2 x

private theorem envFAgreesExcept_cons_unused {V : Type} (nm : String) (v : V) (e : List (String × V)) :
    EnvFAgreesExcept nm ((nm, v) :: e) e := by
  intro x hne
  unfold lookupAssoc
  have hbeq : (nm == x) = false := by
    cases h : (nm == x)
    · rfl
    · rw [beq_iff_eq] at h; exact absurd h.symm hne
  simp [hbeq]

private theorem envFAgreesExcept_cons_same {V : Type} (nm y : String) (v : V)
    (e1 e2 : List (String × V)) (h : EnvFAgreesExcept nm e1 e2) :
    EnvFAgreesExcept nm ((y, v) :: e1) ((y, v) :: e2) := by
  intro x hne
  have h1 := h x hne
  unfold lookupAssoc at h1 ⊢
  simp only [List.find?]
  cases hy : (y == x) <;> simp [h1]

/-- Mutual expression-evaluation invariance under modifying an unreferenced float variable `nm`. -/
theorem evalAlgExpr_unused_F {V : Type} (M : ArithModel V) (nm : String) :
    ∀ (n : Nat),
      (∀ (e : AlgExpr) (st1 st2 : AlgExecState V),
        sizeOf e ≤ n →
        optExprFreeOfF nm e = true →
        st1.dims = st2.dims → st1.inputs = st2.inputs → st1.states = st2.states →
        st1.outputs = st2.outputs → st1.oracles = st2.oracles → st1.budget = st2.budget →
        st1.tensorShapes = st2.tensorShapes →
        st1.envI = st2.envI → st1.envB = st2.envB → st1.envIdx = st2.envIdx →
        st1.envSlice = st2.envSlice →
        EnvFAgreesExcept nm st1.envF st2.envF →
        evalAlgExprF M st1 e = evalAlgExprF M st2 e ∧
        evalAlgExprI M st1 e = evalAlgExprI M st2 e ∧
        evalAlgExprB M st1 e = evalAlgExprB M st2 e ∧
        evalAlgExprIdx M st1 e = evalAlgExprIdx M st2 e) := by
  intro n
  induction n with
  | zero =>
    intro e _ _ hsz; cases e <;> simp at hsz
  | succ k ih =>
    intro e st1 st2 hsz hfree hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF
    have hRead : ∀ tn, st1.readTensor tn = st2.readTensor tn := by
      intro tn; unfold AlgExecState.readTensor; rw [hSt, hIn]
    have hIdxL : ∀ (idxs : List AlgExpr) (s1 s2 : AlgExecState V),
        sizeOf idxs ≤ k →
        optExprListFreeOfF nm idxs = true →
        s1.dims = s2.dims → s1.inputs = s2.inputs → s1.states = s2.states →
        s1.outputs = s2.outputs → s1.oracles = s2.oracles → s1.budget = s2.budget →
        s1.tensorShapes = s2.tensorShapes →
        s1.envI = s2.envI → s1.envB = s2.envB → s1.envIdx = s2.envIdx →
        s1.envSlice = s2.envSlice →
        EnvFAgreesExcept nm s1.envF s2.envF →
        evalAlgIdxList M s1 idxs = evalAlgIdxList M s2 idxs := by
      intro idxs
      induction idxs with
      | nil =>
        intro s1 s2 _ _ _ _ _ _ _ hb _ _ _ _ _ _; unfold evalAlgIdxList; rw [hb]
      | cons a ar iha =>
        intro s1 s2 hszL hfrL hd hi hs ho hor hb hsh hti htb htx htsl htf
        simp only [optExprListFreeOfF, Bool.and_eq_true] at hfrL
        unfold evalAlgIdxList
        have h1 := (ih a s1 s2 (by simp at hszL; omega) hfrL.1 hd hi hs ho hor hb hsh hti htb htx htsl htf).2.2.2
        rw [h1]
        cases evalAlgExprIdx M s2 a with
        | fault fk => rfl
        | ok p =>
          have h2 := iha { s1 with budget := p.2 } { s2 with budget := p.2 }
            (by simp at hszL; omega) hfrL.2 hd hi hs ho hor rfl hsh hti htb htx htsl htf
          simp only [h2]
    cases e with
    | litF r =>
      refine ⟨by unfold evalAlgExprF; rw [hBud], by unfold evalAlgExprI; rfl,
              by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
    | litI v =>
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rw [hBud],
              by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rw [hBud]⟩
    | litB v =>
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rfl,
              by unfold evalAlgExprB; rw [hBud], by unfold evalAlgExprIdx; rfl⟩
    | dimRef s =>
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rw [hD, hBud],
              by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
    | varF x =>
      unfold optExprFreeOfF at hfree
      have hne : x ≠ nm := by
        intro heq; subst heq; simp at hfree
      refine ⟨by unfold evalAlgExprF; rw [hF x hne, hBud],
              by unfold evalAlgExprI; rfl, by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
    | varI x =>
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rw [hI, hBud],
              by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
    | varB x =>
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rfl,
              by unfold evalAlgExprB; rw [hB, hBud], by unfold evalAlgExprIdx; rfl⟩
    | varIdx x =>
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rw [hX, hBud],
              by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rw [hX, hBud]⟩
    | unopF uop a =>
      unfold optExprFreeOfF at hfree
      have ha := (ih a st1 st2 (by simp at hsz; omega) hfree hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).1
      refine ⟨by unfold evalAlgExprF; rw [ha], by unfold evalAlgExprI; rfl,
              by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
    | binopF bop l r =>
      unfold optExprFreeOfF at hfree; simp only [Bool.and_eq_true] at hfree
      have hl := (ih l st1 st2 (by simp at hsz; omega) hfree.1 hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).1
      refine ⟨?_, by unfold evalAlgExprI; rfl, by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
      unfold evalAlgExprF; rw [hl]
      cases evalAlgExprF M st2 l with
      | fault _ => rfl
      | ok p =>
        have hr := (ih r { st1 with budget := p.2 } { st2 with budget := p.2 }
          (by simp at hsz; omega) hfree.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).1
        simp only [hr]
    | addI l r =>
      unfold optExprFreeOfF at hfree; simp only [Bool.and_eq_true] at hfree
      have hl := (ih l st1 st2 (by simp at hsz; omega) hfree.1 hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).2.1
      refine ⟨by unfold evalAlgExprF; rfl, ?_, by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
      unfold evalAlgExprI; rw [hl]
      cases evalAlgExprI M st2 l with
      | fault _ => rfl
      | ok p =>
        have hr := (ih r { st1 with budget := p.2 } { st2 with budget := p.2 }
          (by simp at hsz; omega) hfree.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.1
        simp only [hr]
    | cmpB cop l r =>
      unfold optExprFreeOfF at hfree; simp only [Bool.and_eq_true] at hfree
      have hl := (ih l st1 st2 (by simp at hsz; omega) hfree.1 hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).1
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rfl, ?_, by unfold evalAlgExprIdx; rfl⟩
      unfold evalAlgExprB; rw [hl]
      cases evalAlgExprF M st2 l with
      | fault _ => rfl
      | ok p =>
        have hr := (ih r { st1 with budget := p.2 } { st2 with budget := p.2 }
          (by simp at hsz; omega) hfree.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).1
        simp only [hr]
    | logicAnd l r =>
      unfold optExprFreeOfF at hfree; simp only [Bool.and_eq_true] at hfree
      have hl := (ih l st1 st2 (by simp at hsz; omega) hfree.1 hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).2.2.1
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rfl, ?_, by unfold evalAlgExprIdx; rfl⟩
      unfold evalAlgExprB; rw [hl]
      cases evalAlgExprB M st2 l with
      | fault _ => rfl
      | ok p =>
        have hr := (ih r { st1 with budget := p.2 } { st2 with budget := p.2 }
          (by simp at hsz; omega) hfree.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.2.1
        simp only [hr]
    | logicOr l r =>
      unfold optExprFreeOfF at hfree; simp only [Bool.and_eq_true] at hfree
      have hl := (ih l st1 st2 (by simp at hsz; omega) hfree.1 hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).2.2.1
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rfl, ?_, by unfold evalAlgExprIdx; rfl⟩
      unfold evalAlgExprB; rw [hl]
      cases evalAlgExprB M st2 l with
      | fault _ => rfl
      | ok p =>
        have hr := (ih r { st1 with budget := p.2 } { st2 with budget := p.2 }
          (by simp at hsz; omega) hfree.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.2.1
        simp only [hr]
    | logicNot a =>
      unfold optExprFreeOfF at hfree
      have ha := (ih a st1 st2 (by simp at hsz; omega) hfree hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).2.2.1
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rfl,
              by unfold evalAlgExprB; rw [ha], by unfold evalAlgExprIdx; rfl⟩
    | maskF c t f =>
      unfold optExprFreeOfF at hfree; simp only [Bool.and_eq_true] at hfree
      have hc := (ih c st1 st2 (by simp at hsz; omega) hfree.1.1 hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).2.2.1
      refine ⟨?_, by unfold evalAlgExprI; rfl, by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
      unfold evalAlgExprF; rw [hc]
      cases evalAlgExprB M st2 c with
      | fault _ => rfl
      | ok p1 =>
        have ht := (ih t { st1 with budget := p1.2 } { st2 with budget := p1.2 }
          (by simp at hsz; omega) hfree.1.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).1
        have hf := (ih f { st1 with budget := p1.2 } { st2 with budget := p1.2 }
          (by simp at hsz; omega) hfree.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).1
        simp only [ht, hf]
    | castFtoI a =>
      unfold optExprFreeOfF at hfree
      have ha := (ih a st1 st2 (by simp at hsz; omega) hfree hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).1
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rw [ha],
              by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
    | castItoF a =>
      unfold optExprFreeOfF at hfree
      have ha := (ih a st1 st2 (by simp at hsz; omega) hfree hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).2.1
      refine ⟨by unfold evalAlgExprF; rw [ha], by unfold evalAlgExprI; rfl,
              by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
    | randF isN sd sm sp =>
      unfold optExprFreeOfF at hfree; simp only [Bool.and_eq_true] at hfree
      have h1 := (ih sd st1 st2 (by simp at hsz; omega) hfree.1.1 hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).2.1
      refine ⟨?_, by unfold evalAlgExprI; rfl, by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
      unfold evalAlgExprF; rw [h1]
      cases evalAlgExprI M st2 sd with
      | fault _ => rfl
      | ok p1 =>
        have h2 := (ih sm { st1 with budget := p1.2 } { st2 with budget := p1.2 }
          (by simp at hsz; omega) hfree.1.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.1
        simp only [h2]
        cases evalAlgExprI M { st2 with budget := p1.2 } sm with
        | fault _ => rfl
        | ok p2 =>
          have h3 := (ih sp { st1 with budget := p2.2 } { st2 with budget := p2.2 }
            (by simp at hsz; omega) hfree.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.1
          simp only [h3]
    | randIdx sd sm sp dsym =>
      unfold optExprFreeOfF at hfree; simp only [Bool.and_eq_true] at hfree
      have h1 := (ih sd st1 st2 (by simp at hsz; omega) hfree.1.1 hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).2.1
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rfl, by unfold evalAlgExprB; rfl, ?_⟩
      unfold evalAlgExprIdx; rw [h1]
      cases evalAlgExprI M st2 sd with
      | fault _ => rfl
      | ok p1 =>
        have h2 := (ih sm { st1 with budget := p1.2 } { st2 with budget := p1.2 }
          (by simp at hsz; omega) hfree.1.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.1
        simp only [h2]
        cases evalAlgExprI M { st2 with budget := p1.2 } sm with
        | fault _ => rfl
        | ok p2 =>
          have h3 := (ih sp { st1 with budget := p2.2 } { st2 with budget := p2.2 }
            (by simp at hsz; omega) hfree.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.1
          dsimp only; simp only [h3]
          cases evalAlgExprI M { st2 with budget := p2.2 } sp with
          | fault _ => rfl
          | ok p3 => dsimp only; rw [hD]
    | safeIdx sop a dsym =>
      unfold optExprFreeOfF at hfree
      have ha := (ih a st1 st2 (by simp at hsz; omega) hfree hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).2.1
      refine ⟨by unfold evalAlgExprF; rfl, by unfold evalAlgExprI; rfl, by unfold evalAlgExprB; rfl,
              by unfold evalAlgExprIdx; rw [ha, hD]⟩
    | popOp pop tn argOpt =>
      cases argOpt with
      | none =>
        refine ⟨by unfold evalAlgExprF; rw [hRead tn, hBud],
                by unfold evalAlgExprI; cases pop <;> rfl,
                by unfold evalAlgExprB; rfl,
                by unfold evalAlgExprIdx; cases pop <;> simp [hRead tn, hBud]⟩
      | some ae =>
        unfold optExprFreeOfF at hfree
        have ha := (ih ae st1 st2 (by simp at hsz; omega) hfree hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF).2.2.2
        refine ⟨by unfold evalAlgExprF; rw [hRead tn, hBud],
                by unfold evalAlgExprI; cases pop <;> simp [ha, hRead tn],
                by unfold evalAlgExprB; rfl,
                by unfold evalAlgExprIdx; cases pop <;> rfl⟩
    | gather tn idxs =>
      unfold optExprFreeOfF at hfree
      have hIL := hIdxL idxs st1 st2 (by simp at hsz; omega) hfree hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF
      refine ⟨?_, by unfold evalAlgExprI; rfl, by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
      unfold evalAlgExprF; rw [hIL]
      cases evalAlgIdxList M st2 idxs with
      | fault _ => rfl
      | ok p => simp only [AlgExecState.tensorShape, AlgExecState.readTensor, hSh, hD, hSt, hIn, hSl]
    | oracle oname tn rowOpt =>
      refine ⟨?_, by unfold evalAlgExprI; rfl, by unfold evalAlgExprB; rfl, by unfold evalAlgExprIdx; rfl⟩
      unfold evalAlgExprF; rw [hBud]
      cases st2.budget.tickOracle with
      | fault _ => rfl
      | ok b1 =>
        cases rowOpt with
        | none =>
          simp only [AlgExecState.tensorShape, AlgExecState.readTensor, hSh, hD, hSt, hIn, hOr, hSl]
        | some re =>
          unfold optExprFreeOfF at hfree
          have hr := (ih re { st1 with budget := b1 } { st2 with budget := b1 }
            (by simp at hsz; omega) hfree hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.2.2
          simp only [hr]
          cases evalAlgExprIdx M { st2 with budget := b1 } re with
          | fault _ => rfl
          | ok p => simp only [AlgExecState.tensorShape, AlgExecState.readTensor, hSh, hD, hSt, hIn, hOr]
    | letExpr binds res =>
      unfold optExprFreeOfF at hfree; simp only [Bool.and_eq_true] at hfree
      have hBinds : ∀ (bs : List (String × DType × AlgExpr)) (s1 s2 : AlgExecState V),
          sizeOf bs ≤ k →
          optBindsFreeOfF nm bs = true →
          s1.dims = s2.dims → s1.inputs = s2.inputs → s1.states = s2.states →
          s1.outputs = s2.outputs → s1.oracles = s2.oracles → s1.budget = s2.budget →
          s1.tensorShapes = s2.tensorShapes →
          s1.envI = s2.envI → s1.envB = s2.envB → s1.envIdx = s2.envIdx →
          s1.envSlice = s2.envSlice →
          EnvFAgreesExcept nm s1.envF s2.envF →
          match evalAlgLetBinds M s1 bs, evalAlgLetBinds M s2 bs with
          | .fault k1, .fault k2 => k1 = k2
          | .ok r1, .ok r2 =>
            r1.dims = r2.dims ∧ r1.inputs = r2.inputs ∧ r1.states = r2.states ∧
            r1.outputs = r2.outputs ∧ r1.oracles = r2.oracles ∧ r1.budget = r2.budget ∧
            r1.tensorShapes = r2.tensorShapes ∧
            r1.envI = r2.envI ∧ r1.envB = r2.envB ∧ r1.envIdx = r2.envIdx ∧
            r1.envSlice = r2.envSlice ∧ EnvFAgreesExcept nm r1.envF r2.envF
          | _, _ => False := by
        intro bs
        induction bs with
        | nil =>
          intro s1 s2 _ _ hd hi hs ho hor hb hsh hti htb htx htsl htf
          unfold evalAlgLetBinds
          exact ⟨hd, hi, hs, ho, hor, hb, hsh, hti, htb, htx, htsl, htf⟩
        | cons b0 br ihb =>
          intro s1 s2 hszB hfrB hd hi hs ho hor hb hsh hti htb htx htsl htf
          rcases b0 with ⟨bnm, bdt, bex⟩
          simp only [optBindsFreeOfF, Bool.and_eq_true] at hfrB
          have hexEq := ih bex s1 s2 (by simp at hszB; omega) hfrB.1 hd hi hs ho hor hb hsh hti htb htx htsl htf
          unfold evalAlgLetBinds
          cases bdt with
          | i32 =>
            rw [hexEq.2.1]
            cases evalAlgExprI M s2 bex with
            | fault _ => rfl
            | ok p =>
              exact ihb _ _ (by simp at hszB; omega) hfrB.2 hd hi hs ho hor rfl hsh (by rw [hti]) htb htx htsl htf
          | bool =>
            rw [hexEq.2.2.1]
            cases evalAlgExprB M s2 bex with
            | fault _ => rfl
            | ok p =>
              exact ihb _ _ (by simp at hszB; omega) hfrB.2 hd hi hs ho hor rfl hsh hti (by rw [htb]) htx htsl htf
          | f32 | f16 | bf16 | f8e4m3 | f8e5m2 | i8 | u8 | i4x2 | u32 | u64 =>
            rw [hexEq.1]
            cases evalAlgExprF M s2 bex with
            | fault _ => rfl
            | ok p =>
              exact ihb _ _ (by simp at hszB; omega) hfrB.2 hd hi hs ho hor rfl hsh hti htb htx htsl
                (envFAgreesExcept_cons_same nm bnm p.1 s1.envF s2.envF htf)
      have hB := hBinds binds st1 st2 (by simp at hsz; omega) hfree.1 hD hIn hSt hOut hOr hBud hSh hI hB hX hSl hF
      cases hL1 : evalAlgLetBinds M st1 binds with
      | fault k1 =>
        cases hL2 : evalAlgLetBinds M st2 binds with
        | fault k2 =>
          simp only [hL1, hL2] at hB
          subst hB
          refine ⟨by unfold evalAlgExprF; rw [hL1, hL2], by unfold evalAlgExprI; rw [hL1, hL2],
                  by unfold evalAlgExprB; rw [hL1, hL2], by unfold evalAlgExprIdx; rfl⟩
        | ok _ => simp only [hL1, hL2] at hB
      | ok r1 =>
        cases hL2 : evalAlgLetBinds M st2 binds with
        | fault _ => simp only [hL1, hL2] at hB
        | ok r2 =>
          simp only [hL1, hL2] at hB
          rcases hB with ⟨hd, hi, hs, ho, hor, hb, hsh, hti, htb, htx, htsl, htf⟩
          have hRes := ih res r1 r2 (by simp at hsz; omega) hfree.2 hd hi hs ho hor hb hsh hti htb htx htsl htf
          refine ⟨by unfold evalAlgExprF; rw [hL1, hL2]; exact hRes.1,
                  by unfold evalAlgExprI; rw [hL1, hL2]; exact hRes.2.1,
                  by unfold evalAlgExprB; rw [hL1, hL2]; exact hRes.2.2.1,
                  by unfold evalAlgExprIdx; rfl⟩

/-- Exact observable state equivalence (all fields equal except `envF` agrees away from `nm`). -/
def StatesAgreeExceptF {V : Type} (nm : String) (s1 s2 : AlgExecState V) : Prop :=
  s1.dims = s2.dims ∧ s1.inputs = s2.inputs ∧ s1.states = s2.states ∧
  s1.outputs = s2.outputs ∧ s1.oracles = s2.oracles ∧ s1.budget = s2.budget ∧
  s1.tensorShapes = s2.tensorShapes ∧
  s1.envI = s2.envI ∧ s1.envB = s2.envB ∧ s1.envIdx = s2.envIdx ∧
  s1.envSlice = s2.envSlice ∧
  EnvFAgreesExcept nm s1.envF s2.envF

/-- Exact observable equivalence for `evalAlgStmts` when float variable `nm` is unused:
    identical fault behavior, identical states, identical outputs, identical budget! -/
theorem evalAlgStmts_unused_F {V : Type} (M : ArithModel V) (nm : String) :
    ∀ (n : Nat),
      (∀ (s : AlgStmt) (s1 s2 : AlgExecState V),
        sizeOf s ≤ n → stmtFreeOfF nm s = true → StatesAgreeExceptF nm s1 s2 →
        match evalAlgStmt M s1 s, evalAlgStmt M s2 s with
        | .fault k1, .fault k2 => k1 = k2
        | .ok r1, .ok r2       => StatesAgreeExceptF nm r1 r2
        | _, _                 => False) ∧
      (∀ (ss : List AlgStmt) (s1 s2 : AlgExecState V),
        sizeOf ss ≤ n → stmtsFreeOfF nm ss = true → StatesAgreeExceptF nm s1 s2 →
        match evalAlgStmts M s1 ss, evalAlgStmts M s2 ss with
        | .fault k1, .fault k2 => k1 = k2
        | .ok r1, .ok r2       => StatesAgreeExceptF nm r1 r2
        | _, _                 => False) := by
  intro n
  induction n with
  | zero =>
    refine ⟨fun s _ _ hsz => by cases s <;> simp at hsz,
            fun ss _ _ hsz => by cases ss <;> simp at hsz⟩
  | succ k ih =>
    rcases ih with ⟨ihS, ihL⟩
    have hStmt : ∀ (s : AlgStmt) (s1 s2 : AlgExecState V),
        sizeOf s ≤ k + 1 → stmtFreeOfF nm s = true → StatesAgreeExceptF nm s1 s2 →
        match evalAlgStmt M s1 s, evalAlgStmt M s2 s with
        | .fault k1, .fault k2 => k1 = k2
        | .ok r1, .ok r2       => StatesAgreeExceptF nm r1 r2
        | _, _                 => False := by
      intro s s1 s2 hsz hfr hAg
      rcases hAg with ⟨hD, hIn, hSt, hOut, hOr, hBud, hSh, hI, hB, hX, hSl, hF⟩
      unfold evalAlgStmt; rw [hBud]
      cases hTk : s2.budget.tickStep with
      | fault _ => rfl
      | ok b1 =>
        cases s with
        | letFloat x rhs =>
          unfold stmtFreeOfF at hfr
          have he := (evalAlgExpr_unused_F M nm (sizeOf rhs) rhs { s1 with budget := b1 } { s2 with budget := b1 }
            (Nat.le_refl _) hfr hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).1
          dsimp only; simp only [he]
          cases evalAlgExprF M { s2 with budget := b1 } rhs with
          | fault _ => rfl
          | ok p => exact ⟨hD, hIn, hSt, hOut, hOr, rfl, hSh, hI, hB, hX, hSl, envFAgreesExcept_cons_same nm x p.1 s1.envF s2.envF hF⟩
        | letInt x rhs =>
          unfold stmtFreeOfF at hfr
          have he := (evalAlgExpr_unused_F M nm (sizeOf rhs) rhs { s1 with budget := b1 } { s2 with budget := b1 }
            (Nat.le_refl _) hfr hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.1
          dsimp only; simp only [he]
          cases evalAlgExprI M { s2 with budget := b1 } rhs with
          | fault _ => rfl
          | ok p => exact ⟨hD, hIn, hSt, hOut, hOr, rfl, hSh, by simp [hI], hB, hX, hSl, hF⟩
        | letBool x rhs =>
          unfold stmtFreeOfF at hfr
          have he := (evalAlgExpr_unused_F M nm (sizeOf rhs) rhs { s1 with budget := b1 } { s2 with budget := b1 }
            (Nat.le_refl _) hfr hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.2.1
          dsimp only; simp only [he]
          cases evalAlgExprB M { s2 with budget := b1 } rhs with
          | fault _ => rfl
          | ok p => exact ⟨hD, hIn, hSt, hOut, hOr, rfl, hSh, hI, by simp [hB], hX, hSl, hF⟩
        | letIdx x ds rhs =>
          unfold stmtFreeOfF at hfr
          have he := (evalAlgExpr_unused_F M nm (sizeOf rhs) rhs { s1 with budget := b1 } { s2 with budget := b1 }
            (Nat.le_refl _) hfr hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.2.2
          dsimp only; simp only [he]
          cases evalAlgExprIdx M { s2 with budget := b1 } rhs with
          | fault _ => rfl
          | ok p => exact ⟨hD, hIn, hSt, hOut, hOr, rfl, hSh, hI, hB, by simp [hX], hSl, hF⟩
        | letSlice x tn rowOpt =>
          cases rowOpt with
          | none => exact ⟨hD, hIn, hSt, hOut, hOr, rfl, hSh, hI, hB, hX, by simp [hSl], hF⟩
          | some rE =>
            unfold stmtFreeOfF at hfr
            have he := (evalAlgExpr_unused_F M nm (sizeOf rE) rE { s1 with budget := b1 } { s2 with budget := b1 }
              (Nat.le_refl _) hfr hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.2.2
            dsimp only; simp only [he]
            cases evalAlgExprIdx M { s2 with budget := b1 } rE with
            | fault _ => rfl
            | ok p => exact ⟨hD, hIn, hSt, hOut, hOr, rfl, hSh, hI, hB, hX, by simp [hSl], hF⟩
        | store tn isOut isAdd idxs rhs =>
          unfold stmtFreeOfF at hfr; simp only [Bool.and_eq_true] at hfr
          have hIL : evalAlgIdxList M { s1 with budget := b1 } idxs = evalAlgIdxList M { s2 with budget := b1 } idxs := by
            have hAux : ∀ (is : List AlgExpr) (b0 : Budget), is.all (optExprFreeOfF nm) = true →
                evalAlgIdxList M { s1 with budget := b0 } is = evalAlgIdxList M { s2 with budget := b0 } is := by
              intro is
              induction is with
              | nil => intro b0 _; unfold evalAlgIdxList; rfl
              | cons a ar iha =>
                intro b0 hfi
                simp only [List.all_cons, Bool.and_eq_true] at hfi
                unfold evalAlgIdxList
                have ha := (evalAlgExpr_unused_F M nm (sizeOf a) a { s1 with budget := b0 } { s2 with budget := b0 }
                  (Nat.le_refl _) hfi.1 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.2.2
                rw [ha]
                cases evalAlgExprIdx M { s2 with budget := b0 } a with
                | fault _ => rfl
                | ok p =>
                  have hrest := iha p.2 hfi.2
                  simp only [hrest]
            exact hAux idxs b1 hfr.1
          dsimp only; simp only [hIL]
          cases evalAlgIdxList M { s2 with budget := b1 } idxs with
          | fault _ => rfl
          | ok p1 =>
            have hr := (evalAlgExpr_unused_F M nm (sizeOf rhs) rhs { s1 with budget := p1.2 } { s2 with budget := p1.2 }
              (Nat.le_refl _) hfr.2 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).1
            dsimp only; simp only [hr]
            cases evalAlgExprF M { s2 with budget := p1.2 } rhs with
            | fault _ => rfl
            | ok p2 =>
              dsimp only
              by_cases hf : (!M.isFinite p2.1) = true
              · simp [hf]
              · simp only [hf, Bool.false_eq_true, ↓reduceIte, AlgExecState.tensorShape, hSh, hD, hSt, hOut]
                generalize hco : computeFlatOffset (match lookupAssoc s2.tensorShapes tn with | some syms => List.map s2.dims.lookup syms | none => []) p1.1 = offOpt
                cases offOpt with
                | none => rfl
                | some off =>
                  dsimp only
                  generalize hnv : (if isAdd = true then match (if isOut = true then s2.outputs else s2.states).readAt tn off with | some oldV => M.binop .add oldV p2.1 | none => none else some p2.1) = nvOpt
                  cases nvOpt with
                  | none => rfl
                  | some nv =>
                    dsimp only
                    by_cases hf2 : (!M.isFinite nv) = true
                    · simp [hf2]
                    · simp only [hf2, Bool.false_eq_true, ↓reduceIte]
                      generalize hw : (if isOut = true then s2.outputs else s2.states).writeAt tn off nv = memOpt
                      cases memOpt with
                      | none => rfl
                      | some mem' =>
                        dsimp only
                        cases isOut <;> exact ⟨rfl, hIn, rfl, rfl, hOr, rfl, rfl, hI, hB, hX, hSl, hF⟩
        | ifStmt c tb eb =>
          unfold stmtFreeOfF at hfr; simp only [Bool.and_eq_true] at hfr
          have hc := (evalAlgExpr_unused_F M nm (sizeOf c) c { s1 with budget := b1 } { s2 with budget := b1 }
            (Nat.le_refl _) hfr.1.1 hD hIn hSt hOut hOr rfl hSh hI hB hX hSl hF).2.2.1
          dsimp only; simp only [hc]
          cases evalAlgExprB M { s2 with budget := b1 } c with
          | fault _ => rfl
          | ok p =>
            cases p with
            | mk cv bp =>
              have hRelP : StatesAgreeExceptF nm { s1 with budget := bp } { s2 with budget := bp } :=
                ⟨hD, hIn, hSt, hOut, hOr, rfl, hSh, hI, hB, hX, hSl, hF⟩
              cases cv with
              | true =>
                have hStep := ihL tb { s1 with budget := bp } { s2 with budget := bp } (by simp at hsz; omega) hfr.1.2 hRelP
                dsimp only
                cases h1 : evalAlgStmts M { s1 with budget := bp } tb with
                | fault k1 =>
                  cases h2 : evalAlgStmts M { s2 with budget := bp } tb with
                  | fault k2 => simp only [↓reduceIte, h1, h2] at hStep ⊢; exact hStep
                  | ok _     => simp only [h1, h2] at hStep
                | ok r1 =>
                  cases h2 : evalAlgStmts M { s2 with budget := bp } tb with
                  | fault _  => simp only [h1, h2] at hStep
                  | ok r2    =>
                    simp only [↓reduceIte, h1, h2] at hStep ⊢
                    exact ⟨hStep.1, hStep.2.1, hStep.2.2.1, hStep.2.2.2.1, hStep.2.2.2.2.1, hStep.2.2.2.2.2.1,
                           hStep.2.2.2.2.2.2.1, hI, hB, hX, hSl, hF⟩
              | false =>
                have hStep := ihL eb { s1 with budget := bp } { s2 with budget := bp } (by simp at hsz; omega) hfr.2 hRelP
                dsimp only
                cases h1 : evalAlgStmts M { s1 with budget := bp } eb with
                | fault k1 =>
                  cases h2 : evalAlgStmts M { s2 with budget := bp } eb with
                  | fault k2 => simp only [Bool.false_eq_true, ↓reduceIte, h1, h2] at hStep ⊢; exact hStep
                  | ok _     => simp only [h1, h2] at hStep
                | ok r1 =>
                  cases h2 : evalAlgStmts M { s2 with budget := bp } eb with
                  | fault _  => simp only [h1, h2] at hStep
                  | ok r2    =>
                    simp only [Bool.false_eq_true, ↓reduceIte, h1, h2] at hStep ⊢
                    exact ⟨hStep.1, hStep.2.1, hStep.2.2.1, hStep.2.2.2.1, hStep.2.2.2.2.1, hStep.2.2.2.2.2.1,
                           hStep.2.2.2.2.2.2.1, hI, hB, hX, hSl, hF⟩
        | forLoop iv idxOpt bSym body =>
          unfold stmtFreeOfF at hfr
          have hIter : ∀ (rem i : Nat) (a1 a2 : AlgExecState V),
              StatesAgreeExceptF nm a1 a2 →
              match evalAlgForIter M a1 iv idxOpt body i rem,
                    evalAlgForIter M a2 iv idxOpt body i rem with
              | .fault k1, .fault k2 => k1 = k2
              | .ok r1, .ok r2       => StatesAgreeExceptF nm r1 r2
              | _, _                 => False := by
            intro rem
            induction rem with
            | zero => intro i a1 a2 hr; unfold evalAlgForIter; exact hr
            | succ r ihr =>
              intro i a1 a2 hr
              rcases hr with ⟨d0, i0, st0, o0, or0, b0, sh0, ti0, tb0, tx0, tsl0, tf0⟩
              unfold evalAlgForIter; rw [b0]
              cases hTk0 : a2.budget.tickStep with
              | fault _ => rfl
              | ok bt =>
                let ex1 := match idxOpt with | some xn => (xn, i) :: a1.envIdx | none => a1.envIdx
                let ex2 := match idxOpt with | some xn => (xn, i) :: a2.envIdx | none => a2.envIdx
                let u1 : AlgExecState V := { a1 with envI := (iv, Int.ofNat i) :: a1.envI, envIdx := ex1, budget := bt }
                let u2 : AlgExecState V := { a2 with envI := (iv, Int.ofNat i) :: a2.envI, envIdx := ex2, budget := bt }
                have hRelU : StatesAgreeExceptF nm u1 u2 :=
                  ⟨d0, i0, st0, o0, or0, rfl, sh0, by simp [u1, u2, ti0], tb0,
                   by cases idxOpt <;> simp [u1, u2, ex1, ex2, tx0], tsl0, tf0⟩
                have hBody := ihL body u1 u2 (by simp at hsz; omega) hfr hRelU
                dsimp only
                cases h1 : evalAlgStmts M u1 body with
                | fault k1 =>
                  cases h2 : evalAlgStmts M u2 body with
                  | fault k2 => simp only [u1, u2, ex1, ex2, h1, h2] at hBody ⊢; exact hBody
                  | ok _     => simp only [h1, h2] at hBody
                | ok r1 =>
                  cases h2 : evalAlgStmts M u2 body with
                  | fault _  => simp only [h1, h2] at hBody
                  | ok r2    =>
                    simp only [u1, u2, ex1, ex2, h1, h2] at hBody ⊢
                    exact ihr (i + 1) _ _ ⟨hBody.1, hBody.2.1, hBody.2.2.1, hBody.2.2.2.1, hBody.2.2.2.2.1,
                      hBody.2.2.2.2.2.1, hBody.2.2.2.2.2.2.1, ti0, tb0, tx0, tsl0, tf0⟩
          have hBndEq : s1.dims.lookup bSym = s2.dims.lookup bSym := by rw [hD]
          dsimp only; rw [hBndEq]
          exact hIter (s2.dims.lookup bSym) 0 { s1 with budget := b1 } { s2 with budget := b1 }
            ⟨hD, hIn, hSt, hOut, hOr, rfl, hSh, hI, hB, hX, hSl, hF⟩
    refine ⟨hStmt, ?_⟩
    intro ss s1 s2 hsz hfr hAg
    cases ss with
    | nil => unfold evalAlgStmts; exact hAg
    | cons s sr =>
      unfold stmtsFreeOfF at hfr
      simp only [Bool.and_eq_true] at hfr
      have hStep := hStmt s s1 s2 (by simp at hsz; omega) hfr.1 hAg
      unfold evalAlgStmts
      cases h1 : evalAlgStmt M s1 s with
      | fault k1 =>
        cases h2 : evalAlgStmt M s2 s with
        | fault k2 => simp only [h1, h2] at hStep ⊢; exact hStep
        | ok _     => simp only [h1, h2] at hStep
      | ok r1 =>
        cases h2 : evalAlgStmt M s2 s with
        | fault _  => simp only [h1, h2] at hStep
        | ok r2    =>
          simp only [h1, h2] at hStep ⊢
          exact ihL sr r1 r2 (by simp at hsz; omega) hfr.2 hStep

/-- **Dead-Code Elimination Soundness Theorem (`optDeadLetF_sound`)**:
    Eliminating a dead `letFloat nm rhs` whose RHS is pure & total (`evalAlgExprF M {st with budget := b1} rhs = .ok (v, b1)`)
    and whose binding `nm` does not occur free in `rest` preserves exact fault behavior,
    final mutable states, and final outputs (with `rest` starting from the post-tick budget `b1`)! -/
theorem optDeadLetF_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (b1 : Budget) (hTick : st.budget.tickStep = .ok b1)
    (nm : String) (rhs : AlgExpr) (v : V) (rest : List AlgStmt)
    (hPureTotal : evalAlgExprF M { st with budget := b1 } rhs = .ok (v, b1))
    (hDead : stmtsFreeOfF nm rest = true) :
    match evalAlgStmts M st (.letFloat nm rhs :: rest),
          evalAlgStmts M { st with budget := b1 } rest with
    | .fault k1, .fault k2 => k1 = k2
    | .ok r1, .ok r2       => r1.states = r2.states ∧ r1.outputs = r2.outputs ∧ r1.budget = r2.budget
    | _, _                 => False := by
  have hUnf : evalAlgStmts M st (.letFloat nm rhs :: rest) =
      match evalAlgStmt M st (.letFloat nm rhs) with
      | .fault k => .fault k
      | .ok s1 => evalAlgStmts M s1 rest := by
    conv => lhs; unfold evalAlgStmts
    rfl
  have hLet : evalAlgStmt M st (.letFloat nm rhs) = .ok { st with envF := (nm, v) :: st.envF, budget := b1 } := by
    unfold evalAlgStmt; rw [hTick]; dsimp only; rw [hPureTotal]
  rw [hUnf, hLet]
  have hAg0 : StatesAgreeExceptF nm { st with envF := (nm, v) :: st.envF, budget := b1 } { st with budget := b1 } :=
    ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, envFAgreesExcept_cons_unused nm v st.envF⟩
  have hSim := (evalAlgStmts_unused_F M nm (sizeOf rest)).2 rest _ _ (Nat.le_refl _) hDead hAg0
  dsimp only
  cases h1 : evalAlgStmts M { st with envF := (nm, v) :: st.envF, budget := b1 } rest with
  | fault k1 =>
    cases h2 : evalAlgStmts M { st with budget := b1 } rest with
    | fault k2 => simp only [h1, h2] at hSim ⊢; exact hSim
    | ok _     => simp only [h1, h2] at hSim
  | ok r1 =>
    cases h2 : evalAlgStmts M { st with budget := b1 } rest with
    | fault _  => simp only [h1, h2] at hSim
    | ok r2    =>
      simp only [h1, h2] at hSim ⊢
      exact ⟨hSim.2.2.1, hSim.2.2.2.1, hSim.2.2.2.2.2.1⟩

/-! ### 4. Commutative & Comparison Canonicalisation Soundness -/

/-- **Commutative Canonicalisation Soundness**:
    Swapping operands of any commutative binary operator (`+`, `*`, `max`, `min`) on
    pure total operands preserves exact `evalAlgExprF` semantics! -/
theorem optCommute_binop_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (bop : BinOp) (lhs rhs : AlgExpr) (vl vr : V)
    (hComm : M.binop bop vl vr = M.binop bop vr vl)
    (hL : evalAlgExprF M st lhs = .ok (vl, st.budget))
    (hR : evalAlgExprF M st rhs = .ok (vr, st.budget)) :
    evalAlgExprF M st (.binopF bop lhs rhs) = evalAlgExprF M st (.binopF bop rhs lhs) := by
  unfold evalAlgExprF
  simp only [hL, hR, hComm]

/-- **Canonical Comparison Orientation Soundness (`a > b ↔ b < a`)** for pure total operands! -/
theorem optCanonicalize_gt_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (lhs rhs : AlgExpr) (vl vr : V)
    (hFlip : M.cmp .gt vl vr = M.cmp .lt vr vl)
    (hL : evalAlgExprF M st lhs = .ok (vl, st.budget))
    (hR : evalAlgExprF M st rhs = .ok (vr, st.budget)) :
    evalAlgExprB M st (.cmpB .gt lhs rhs) = evalAlgExprB M st (.cmpB .lt rhs lhs) := by
  unfold evalAlgExprB
  simp only [hL, hR, hFlip]

/-- **Canonical Comparison Orientation Soundness (`a >= b ↔ b <= a`)** for pure total operands! -/
theorem optCanonicalize_ge_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (lhs rhs : AlgExpr) (vl vr : V)
    (hFlip : M.cmp .ge vl vr = M.cmp .le vr vl)
    (hL : evalAlgExprF M st lhs = .ok (vl, st.budget))
    (hR : evalAlgExprF M st rhs = .ok (vr, st.budget)) :
    evalAlgExprB M st (.cmpB .ge lhs rhs) = evalAlgExprB M st (.cmpB .le rhs lhs) := by
  unfold evalAlgExprB
  simp only [hL, hR, hFlip]

/-- Concrete verification on `FloatModel`: `>` equals flipped `<` and `>=` equals flipped `<=`! -/
theorem FloatModel_gt_eq_lt (a b : Float) :
    FloatModel.cmp .gt a b = FloatModel.cmp .lt b a := by
  unfold FloatModel; simp

theorem FloatModel_ge_eq_le (a b : Float) :
    FloatModel.cmp .ge a b = FloatModel.cmp .le b a := by
  unfold FloatModel; simp

/-! ### 5. Constant Folding Soundness (Domain-Fault-Preserving!) -/

/-- **Binary Constant Folding Soundness**:
    Whenever `M.binop bop (M.ofRat a) (M.ofRat b) = some (M.ofRat r)`, folding
    `.binopF bop (.litF a) (.litF b)` to `.litF r` is 100% semantically identical! -/
theorem optConstFold_binop_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (bop : BinOp) (a b r : RatLit)
    (hFold : M.binop bop (M.ofRat a) (M.ofRat b) = some (M.ofRat r)) :
    evalAlgExprF M st (.binopF bop (.litF a) (.litF b)) = evalAlgExprF M st (.litF r) := by
  simp [evalAlgExprF, hFold]

/-- **Unary Constant Folding Soundness**:
    Whenever `M.unop uop (M.ofRat a) = some (M.ofRat r)`, folding `.unopF uop (.litF a)` to
    `.litF r` is 100% semantically identical! -/
theorem optConstFold_unop_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (uop : UnOp) (a r : RatLit)
    (hFold : M.unop uop (M.ofRat a) = some (M.ofRat r)) :
    evalAlgExprF M st (.unopF uop (.litF a)) = evalAlgExprF M st (.litF r) := by
  simp [evalAlgExprF, hFold]

/-- **Boolean Comparison Constant Folding Soundness**:
    Folding `.cmpB cop (.litF a) (.litF b)` to `.litB (M.cmp cop (M.ofRat a) (M.ofRat b))`
    is 100% semantically identical! -/
theorem optConstFold_cmp_sound {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (cop : CmpOp) (a b : RatLit) :
    evalAlgExprB M st (.cmpB cop (.litF a) (.litF b)) =
    evalAlgExprB M st (.litB (M.cmp cop (M.ofRat a) (M.ofRat b))) := by
  simp [evalAlgExprB, evalAlgExprF]

/-! ### 6. Generalised Contraction Coalesced SMEM Transpose & XOR-Swizzle Soundness (v0.4 P2-13) -/

/-- Coalesced SMEM transpose linear index: writing `(kLocal, freeLocal)` from a column-major /
    non-trailing-K global tile `[BK, BN]` into transposed SMEM `[BN, BK]` at
    `freeLocal * BK + kLocal` is strictly in-bounds `< BN * BK` and bijective on `[0, BK) × [0, BN)`! -/
def smemTransposeIdx (BK : Nat) (kLocal freeLocal : Nat) : Nat :=
  freeLocal * BK + kLocal

def smemTransposeInv (BK : Nat) (lin : Nat) : Nat × Nat :=
  (lin % BK, lin / BK)

theorem smemTranspose_bijective (BK BN : Nat) (hBK : BK > 0) (_hBN : BN > 0) :
    (∀ k f, k < BK → f < BN →
      smemTransposeIdx BK k f < BN * BK ∧
      smemTransposeInv BK (smemTransposeIdx BK k f) = (k, f)) ∧
    (∀ lin, lin < BN * BK →
      let p := smemTransposeInv BK lin
      p.1 < BK ∧ p.2 < BN ∧ smemTransposeIdx BK p.1 p.2 = lin) ∧
    (∀ k1 f1 k2 f2, k1 < BK → k2 < BK →
      smemTransposeIdx BK k1 f1 = smemTransposeIdx BK k2 f2 → k1 = k2 ∧ f1 = f2) := by
  refine ⟨?_, ?_, ?_⟩
  · intro k f hk hf
    unfold smemTransposeIdx smemTransposeInv
    have hBound : f * BK + k < BN * BK := by
      have h1 : (f + 1) * BK ≤ BN * BK := Nat.mul_le_mul_right BK (by omega)
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    have hMod : (f * BK + k) % BK = k := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hk]
    have hDiv : (f * BK + k) / BK = f := by
      rw [Nat.mul_comm, Nat.mul_add_div hBK, Nat.div_eq_of_lt hk, Nat.add_zero]
    exact ⟨hBound, Prod.ext hMod hDiv⟩
  · intro lin hlin
    dsimp only [smemTransposeInv, smemTransposeIdx]
    have h1 : lin % BK < BK := Nat.mod_lt lin hBK
    have h2 : lin / BK < BN := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlin)
    have h3 : (lin / BK) * BK + lin % BK = lin := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod lin BK
    exact ⟨h1, h2, h3⟩
  · intro k1 f1 k2 f2 hk1 hk2 heq
    unfold smemTransposeIdx at heq
    have hMod1 : (f1 * BK + k1) % BK = k1 := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hk1]
    have hMod2 : (f2 * BK + k2) % BK = k2 := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hk2]
    have hk : k1 = k2 := by rw [← hMod1, heq, hMod2]
    have hDiv1 : (f1 * BK + k1) / BK = f1 := by
      rw [Nat.mul_comm, Nat.mul_add_div hBK, Nat.div_eq_of_lt hk1, Nat.add_zero]
    have hDiv2 : (f2 * BK + k2) / BK = f2 := by
      rw [Nat.mul_comm, Nat.mul_add_div hBK, Nat.div_eq_of_lt hk2, Nat.add_zero]
    have hf : f1 = f2 := by rw [← hDiv1, heq, hDiv2]
    exact ⟨hk, hf⟩

/-- XOR SMEM bank-conflict swizzle on 16B chunk index `c` for row `r` with mask `m`. -/
def xorSwizzleChunk (r mask c : Nat) : Nat :=
  c ^^^ (r &&& mask)

/-- **XOR Swizzle Involution Theorem**: applying `xorSwizzleChunk r mask` twice recovers
    the exact original chunk index `c` for EVERY row `r`, mask `mask`, and chunk `c`! -/
theorem xorSwizzle_involutive (r mask c : Nat) :
    xorSwizzleChunk r mask (xorSwizzleChunk r mask c) = c := by
  unfold xorSwizzleChunk
  apply Nat.eq_of_testBit_eq
  intro i
  simp [Nat.testBit_xor]

/-- **XOR Swizzle Power-of-Two Bijection Theorem**: for any power-of-two chunk width `2^p`
    and any `mask < 2^p`, `xorSwizzleChunk r mask` maps `[0, 2^p)` bijectively onto `[0, 2^p)`
    (preserving chunk bounds and eliminating any possibility of SMEM aliasing!). -/
theorem xorSwizzle_bijective_on_pow2 (p r mask : Nat) (hMask : mask < 2 ^ p) :
    (∀ c, c < 2 ^ p → xorSwizzleChunk r mask c < 2 ^ p) ∧
    (∀ c1 c2, xorSwizzleChunk r mask c1 = xorSwizzleChunk r mask c2 → c1 = c2) := by
  have hAndLt : (r &&& mask) < 2 ^ p :=
    Nat.lt_of_le_of_lt (Nat.and_le_right) hMask
  constructor
  · intro c hc
    unfold xorSwizzleChunk
    exact Nat.xor_lt_two_pow hc hAndLt
  · intro c1 c2 heq
    have h := congrArg (xorSwizzleChunk r mask) heq
    rw [xorSwizzle_involutive, xorSwizzle_involutive] at h
    exact h

/-- **Transposed-Axis Swap Distinctness Theorem**:
    Swapping a non-trailing contraction layout `A[k, m]` (flat offset `k * M + m`) with
    a trailing layout `A[m, k]` (flat offset `m * K + k`) produces strictly distinct flat
    addresses on any non-square shape (`M ≠ K`, witness `m = 1, k = 0` when `K > 1 ∧ M > 1`,
    or `m = 0, k = 1`), formally justifying why `strict_v1` rejects transposed-axis swaps! -/
theorem generalContract_axis_swap_distinct (M K : Nat) (hM : M > 1) (hK : K > 1) (hNe : M ≠ K) :
    ∃ m k, m < M ∧ k < K ∧ m * K + k ≠ k * M + m := by
  refine ⟨1, 1, hM, hK, ?_⟩
  omega

end Bean.Verified
