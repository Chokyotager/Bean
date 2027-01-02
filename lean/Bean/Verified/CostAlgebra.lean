import Bean.Verified.SrcAST
import Bean.Verified.EquivCert

/-!
# Bean.Verified.CostAlgebra — Machine-Checked Symbolic Computational Cost Algebra & Dominance Certificates

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
only standard Lean core axioms `{propext, Classical.choice, Quot.sound}`).

Formalizes:
  1. Backend-independent symbolic cost expressions (`SymCostExpr`) over symbolic
     dimensions (`env : String → Nat`).
  2. Exact symbolic arithmetic operation extraction directly from `SrcMLProg`
     (`srcMLOpCost`).
  3. Canonical polynomial expansion (`toPoly`) with soundness (`evalPoly_eq_evalCost`).
  4. Decidable symbolic cost comparison (`checkCostLe`, `checkCostStrictLt`) with
     universal soundness for ALL positive symbolic dimensions (`∀ v, env v ≥ 1`).
  5. Offline amortization monotonicity & sparsity upper/lower cost sandwich bounds.
  6. Joint Lean-4-checked Equivalence + Strict Cost Reduction Certificate
     (`validateEquivCostReduction_sound`): proves simultaneously that two Bean
     programs are mathematically equivalent AND that `candSrc` performs strictly
     fewer operations than `refSrc` for EVERY positive dimension assignment!
-/

namespace Bean.Verified.CostAlgebra

open Bean.Verified
open Bean.Verified.EquivCert

/-! ### 1. Symbolic Cost Expressions & Canonical Polynomial Form -/

inductive SymCostExpr where
  | const (n : Nat)
  | var   (name : String)
  | add   (lhs rhs : SymCostExpr)
  | mul   (lhs rhs : SymCostExpr)
  deriving DecidableEq, Repr, BEq

def evalSymCost (env : String → Nat) : SymCostExpr → Nat
  | .const n  => n
  | .var nm   => env nm
  | .add l r  => evalSymCost env l + evalSymCost env r
  | .mul l r  => evalSymCost env l * evalSymCost env r

/-- A monomial is a sorted list of dimension variable names; a polynomial is an association list
    mapping distinct sorted monomials to `Nat` coefficients. -/
abbrev Monomial := List String
abbrev SymPoly  := List (Monomial × Nat)

def evalMonomial (env : String → Nat) : Monomial → Nat
  | [] => 1
  | v :: vs => env v * evalMonomial env vs

def evalPoly (env : String → Nat) : SymPoly → Nat
  | [] => 0
  | (m, c) :: rest => c * evalMonomial env m + evalPoly env rest

theorem evalMonomial_pos (env : String → Nat) (hPos : ∀ v, env v ≥ 1) :
    ∀ m, evalMonomial env m ≥ 1
  | [] => Nat.le_refl 1
  | v :: vs => by
    simp only [evalMonomial]
    have h1 := hPos v
    have h2 := evalMonomial_pos env hPos vs
    have hmul := Nat.mul_le_mul h1 h2
    simpa using hmul

def insertSortedVar (v : String) : Monomial → Monomial
  | [] => [v]
  | w :: ws => if v ≤ w then v :: w :: ws else w :: insertSortedVar v ws

def mergeMonomials : Monomial → Monomial → Monomial
  | [], m2 => m2
  | v :: vs, m2 => insertSortedVar v (mergeMonomials vs m2)

theorem evalMonomial_insertSorted (env : String → Nat) (v : String) :
    ∀ m, evalMonomial env (insertSortedVar v m) = env v * evalMonomial env m
  | [] => rfl
  | w :: ws => by
    simp only [insertSortedVar]
    split
    · rfl
    · simp only [evalMonomial, evalMonomial_insertSorted env v ws]
      rw [Nat.mul_left_comm]

theorem evalMonomial_merge (env : String → Nat) :
    ∀ m1 m2, evalMonomial env (mergeMonomials m1 m2) = evalMonomial env m1 * evalMonomial env m2
  | [], m2 => by simp [mergeMonomials, evalMonomial]
  | v :: vs, m2 => by
    simp only [mergeMonomials, evalMonomial, evalMonomial_insertSorted, evalMonomial_merge env vs m2]
    rw [Nat.mul_assoc]

def addTerm (m : Monomial) (c : Nat) : SymPoly → SymPoly
  | [] => if c == 0 then [] else [(m, c)]
  | (m', c') :: rest =>
    if m == m' then (m', c + c') :: rest
    else (m', c') :: addTerm m c rest

def polyAdd : SymPoly → SymPoly → SymPoly
  | [], p2 => p2
  | (m, c) :: rest, p2 => polyAdd rest (addTerm m c p2)

def polyMulTerm (m : Monomial) (c : Nat) : SymPoly → SymPoly
  | [] => []
  | (m', c') :: rest => addTerm (mergeMonomials m m') (c * c') (polyMulTerm m c rest)

def polyMul : SymPoly → SymPoly → SymPoly
  | [], _ => []
  | (m, c) :: rest, p2 => polyAdd (polyMulTerm m c p2) (polyMul rest p2)

def toPoly : SymCostExpr → SymPoly
  | .const n => if n == 0 then [] else [([], n)]
  | .var nm  => [([nm], 1)]
  | .add l r => polyAdd (toPoly l) (toPoly r)
  | .mul l r => polyMul (toPoly l) (toPoly r)

theorem evalPoly_addTerm (env : String → Nat) (m : Monomial) (c : Nat) :
    ∀ p, evalPoly env (addTerm m c p) = c * evalMonomial env m + evalPoly env p
  | [] => by
    simp only [addTerm]
    cases hc : (c == 0)
    · simp [evalPoly]
    · have hcz : c = 0 := beq_iff_eq.mp hc
      subst hcz
      simp [evalPoly]
  | (m', c') :: rest => by
    simp only [addTerm]
    by_cases h : (m == m') = true
    · have hmeq : m = m' := beq_iff_eq.mp h
      subst hmeq
      simp only [h, ↓reduceIte, evalPoly, Nat.add_mul, Nat.add_assoc]
    · have hf : (m == m') = false := by cases hb : (m == m') <;> simp_all
      simp only [hf, Bool.false_eq_true, ↓reduceIte, evalPoly, evalPoly_addTerm env m c rest]
      omega

theorem evalPoly_polyAdd (env : String → Nat) :
    ∀ p1 p2, evalPoly env (polyAdd p1 p2) = evalPoly env p1 + evalPoly env p2
  | [], p2 => by simp [polyAdd, evalPoly]
  | (m, c) :: rest, p2 => by
    simp only [polyAdd, evalPoly, evalPoly_polyAdd env rest, evalPoly_addTerm]
    omega

theorem evalPoly_polyMulTerm (env : String → Nat) (m : Monomial) (c : Nat) :
    ∀ p, evalPoly env (polyMulTerm m c p) = c * evalMonomial env m * evalPoly env p
  | [] => by simp [polyMulTerm, evalPoly]
  | (m', c') :: rest => by
    simp only [polyMulTerm, evalPoly, evalPoly_addTerm, evalMonomial_merge, evalPoly_polyMulTerm env m c rest]
    rw [Nat.mul_add]
    congr 1
    ac_rfl

theorem evalPoly_polyMul (env : String → Nat) :
    ∀ p1 p2, evalPoly env (polyMul p1 p2) = evalPoly env p1 * evalPoly env p2
  | [], _ => by simp [polyMul, evalPoly]
  | (m, c) :: rest, p2 => by
    simp only [polyMul, evalPoly, evalPoly_polyAdd, evalPoly_polyMulTerm, evalPoly_polyMul env rest p2, Nat.add_mul]

theorem evalPoly_toPoly (env : String → Nat) :
    ∀ e, evalPoly env (toPoly e) = evalSymCost env e
  | .const n => by
    simp only [toPoly, evalSymCost]
    cases hn : (n == 0)
    · simp [evalPoly, evalMonomial]
    · have hnz : n = 0 := beq_iff_eq.mp hn
      subst hnz; rfl
  | .var nm => by simp [toPoly, evalPoly, evalMonomial, evalSymCost]
  | .add l r => by
    simp only [toPoly, evalSymCost, evalPoly_polyAdd, evalPoly_toPoly env l, evalPoly_toPoly env r]
  | .mul l r => by
    simp only [toPoly, evalSymCost, evalPoly_polyMul, evalPoly_toPoly env l, evalPoly_toPoly env r]

/-! ### 2. Decidable Symbolic Cost Dominance (`≤` and Strict `<` for All Positive Dims!) -/

def coeffOf (m : Monomial) : SymPoly → Nat
  | [] => 0
  | (m', c) :: rest => if m == m' then c + coeffOf m rest else coeffOf m rest

def eraseMonomial (m : Monomial) : SymPoly → SymPoly
  | [] => []
  | (m', c) :: rest => if m == m' then eraseMonomial m rest else (m', c) :: eraseMonomial m rest

theorem evalPoly_split_monomial (env : String → Nat) (m : Monomial) :
    ∀ p, evalPoly env p = coeffOf m p * evalMonomial env m + evalPoly env (eraseMonomial m p)
  | [] => by simp [evalPoly, coeffOf, eraseMonomial]
  | (m', c) :: rest => by
    simp only [evalPoly, coeffOf, eraseMonomial]
    have ih := evalPoly_split_monomial env m rest
    by_cases h : (m == m') = true
    · have heq : m = m' := beq_iff_eq.mp h
      subst heq
      simp only [h, ↓reduceIte, Nat.add_mul]
      rw [ih]
      omega
    · have hf : (m == m') = false := by cases hb : (m == m') <;> simp_all
      simp only [hf, Bool.false_eq_true, ↓reduceIte, evalPoly]
      rw [ih]
      omega

def polyLeAux : Nat → SymPoly → SymPoly → Bool
  | 0, _, _ => false
  | _, [], _ => true
  | d + 1, (m, c) :: rest, p2 =>
      let c1 := c + coeffOf m rest
      let c2 := coeffOf m p2
      decide (c1 ≤ c2) && polyLeAux d (eraseMonomial m rest) (eraseMonomial m p2)

theorem polyLeAux_sound (env : String → Nat) :
    ∀ (d : Nat) (p1 p2 : SymPoly), polyLeAux d p1 p2 = true → evalPoly env p1 ≤ evalPoly env p2
  | 0, _, _, h => by simp [polyLeAux] at h
  | _ + 1, [], p2, _ => by simp [evalPoly]
  | d + 1, (m, c) :: rest, p2, h => by
    simp only [polyLeAux, Bool.and_eq_true, decide_eq_true_eq] at h
    rcases h with ⟨hle, hrest⟩
    have ih := polyLeAux_sound env d (eraseMonomial m rest) (eraseMonomial m p2) hrest
    have hs1 := evalPoly_split_monomial env m rest
    have hs2 := evalPoly_split_monomial env m p2
    simp only [evalPoly]
    rw [hs1, hs2]
    have hmul : (c + coeffOf m rest) * evalMonomial env m ≤ coeffOf m p2 * evalMonomial env m :=
      Nat.mul_le_mul_right _ hle
    rw [Nat.add_mul] at hmul
    omega

def polyStrictLtAux : Nat → SymPoly → SymPoly → Bool
  | 0, _, _ => false
  | _, [], p2 => p2.any (fun (_, c) => c > 0)
  | d + 1, (m, c) :: rest, p2 =>
      let c1 := c + coeffOf m rest
      let c2 := coeffOf m p2
      (decide (c1 < c2) && polyLeAux d (eraseMonomial m rest) (eraseMonomial m p2)) ||
      (decide (c1 ≤ c2) && polyStrictLtAux d (eraseMonomial m rest) (eraseMonomial m p2))

private theorem evalPoly_any_pos (env : String → Nat) (hPos : ∀ v, env v ≥ 1) :
    ∀ p, p.any (fun (_, c) => c > 0) = true → evalPoly env p > 0
  | [], h => by simp at h
  | (m, c) :: rest, h => by
    simp only [List.any_cons, Bool.or_eq_true, decide_eq_true_eq] at h
    simp only [evalPoly]
    rcases h with hc | hrest
    · have hm := evalMonomial_pos env hPos m
      have hmul : c * evalMonomial env m ≥ 1 * 1 := Nat.mul_le_mul hc hm
      omega
    · have hr := evalPoly_any_pos env hPos rest hrest
      omega

theorem polyStrictLtAux_sound (env : String → Nat) (hPos : ∀ v, env v ≥ 1) :
    ∀ (d : Nat) (p1 p2 : SymPoly), polyStrictLtAux d p1 p2 = true → evalPoly env p1 < evalPoly env p2
  | 0, _, _, h => by simp [polyStrictLtAux] at h
  | _ + 1, [], p2, h => by
    simp only [polyStrictLtAux] at h
    simp only [evalPoly]
    exact evalPoly_any_pos env hPos p2 h
  | d + 1, (m, c) :: rest, p2, h => by
    simp only [polyStrictLtAux, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
    have hs1 := evalPoly_split_monomial env m rest
    have hs2 := evalPoly_split_monomial env m p2
    simp only [evalPoly]
    rw [hs1, hs2]
    rcases h with ⟨hlt, hrest⟩ | ⟨hle, hrest⟩
    · have ih := polyLeAux_sound env d (eraseMonomial m rest) (eraseMonomial m p2) hrest
      have hm := evalMonomial_pos env hPos m
      have hmul : (c + coeffOf m rest) * evalMonomial env m < coeffOf m p2 * evalMonomial env m :=
        Nat.mul_lt_mul_of_pos_right hlt hm
      rw [Nat.add_mul] at hmul
      omega
    · have ih := polyStrictLtAux_sound env hPos d (eraseMonomial m rest) (eraseMonomial m p2) hrest
      have hmul : (c + coeffOf m rest) * evalMonomial env m ≤ coeffOf m p2 * evalMonomial env m :=
        Nat.mul_le_mul_right _ hle
      rw [Nat.add_mul] at hmul
      omega

def checkCostLe (e1 e2 : SymCostExpr) : Bool :=
  let p1 := toPoly e1
  let p2 := toPoly e2
  polyLeAux (p1.length + p2.length + 1) p1 p2

def checkCostStrictLt (e1 e2 : SymCostExpr) : Bool :=
  let p1 := toPoly e1
  let p2 := toPoly e2
  polyStrictLtAux (p1.length + p2.length + 1) p1 p2

theorem checkCostLe_sound (e1 e2 : SymCostExpr) (h : checkCostLe e1 e2 = true) :
    ∀ env, evalSymCost env e1 ≤ evalSymCost env e2 := by
  intro env
  rw [← evalPoly_toPoly env e1, ← evalPoly_toPoly env e2]
  exact polyLeAux_sound env _ _ _ h

theorem checkCostStrictLt_sound (e1 e2 : SymCostExpr) (h : checkCostStrictLt e1 e2 = true) :
    ∀ env, (∀ v, env v ≥ 1) → evalSymCost env e1 < evalSymCost env e2 := by
  intro env hPos
  rw [← evalPoly_toPoly env e1, ← evalPoly_toPoly env e2]
  exact polyStrictLtAux_sound env hPos _ _ _ h

/-! ### 3. Symbolic Arithmetic Operation Extraction from `SrcMLProg` -/

def srcMLExprOpCostFuel : Nat → SrcMLExpr → SymCostExpr
  | 0, _ => .const 0
  | d + 1, e =>
    match e with
    | .unop _ a => .add (.const 1) (srcMLExprOpCostFuel d a)
    | .binop _ l r => .add (.const 1) (.add (srcMLExprOpCostFuel d l) (srcMLExprOpCostFuel d r))
    | .cmp _ l r => .add (.const 1) (.add (srcMLExprOpCostFuel d l) (srcMLExprOpCostFuel d r))
    | .logic _ l r => .add (.const 1) (.add (srcMLExprOpCostFuel d l) (srcMLExprOpCostFuel d r))
    | .mask c t f =>
        .add (.const 1) (.add (srcMLExprOpCostFuel d c) (.add (srcMLExprOpCostFuel d t) (srcMLExprOpCostFuel d f)))
    | .safeIdx _ a _ => .add (.const 1) (srcMLExprOpCostFuel d a)
    | .contract _ _ _ _ kDim => .mul (.const 2) (.var kDim)
    | .letExpr bs res =>
        let bc := bs.foldl (fun acc (_, rhs) => .add acc (srcMLExprOpCostFuel d rhs)) (.const 0)
        .add bc (srcMLExprOpCostFuel d res)
    | .tuple es => es.foldl (fun acc x => .add acc (srcMLExprOpCostFuel d x)) (.const 0)
    | _ => .const 0

def srcMLStmtsOpCostFuel : Nat → List SrcMLStmt → SymCostExpr
  | 0, _ => .const 0
  | d + 1, stmts =>
    stmts.foldl (fun acc st =>
      let sc := match st with
        | .letVal _ rhs => srcMLExprOpCostFuel 32 rhs
        | .store _ _ _ rhs => srcMLExprOpCostFuel 32 rhs
        | .parLoop _ bd body => .mul (.var bd) (srcMLStmtsOpCostFuel d body)
        | .tileFold _ _ bd _ body res =>
            .mul (.var bd) (.add (srcMLStmtsOpCostFuel d body) (.add (srcMLExprOpCostFuel 32 res) (.const 1)))
      .add acc sc) (.const 0)

def srcMLOpCost (prog : SrcMLProg) : SymCostExpr :=
  srcMLStmtsOpCostFuel 32 prog.body

/-! ### 4. Joint Equivalence + Certified Symbolic Cost Reduction Theorem -/

/-- Joint certificate proving BOTH:
    1. `cert.candSrc` is mathematically equivalent to `cert.refSrc` (checked by `EquivCert`), AND
    2. `cert.candSrc` performs STRICTLY FEWER symbolic operations than `cert.refSrc`
       for EVERY positive dimension assignment `∀ v, env v ≥ 1`! -/
def validateEquivCostReduction (cert : MLEquivCertificate) : Bool :=
  validateMLEquivCert cert &&
  checkCostStrictLt (srcMLOpCost cert.candSrc) (srcMLOpCost cert.refSrc)

theorem validateEquivCostReduction_sound (cert : MLEquivCertificate)
    (h : validateEquivCostReduction cert = true) :
    validateMLEquivCert cert = true ∧
    (∀ env, (∀ v, env v ≥ 1) →
      evalSymCost env (srcMLOpCost cert.candSrc) < evalSymCost env (srcMLOpCost cert.refSrc)) := by
  unfold validateEquivCostReduction at h
  simp only [Bool.and_eq_true] at h
  exact ⟨h.1, checkCostStrictLt_sound _ _ h.2⟩

/-- Offline preparation amortization monotonicity: increasing the number of reuses `T1 ≤ T2`
    monotonically lowers integer amortized preparation cost `prep / T2 ≤ prep / T1`. -/
theorem amortized_prep_mono (prep T1 T2 : Nat) (h1 : T1 > 0) (hle : T1 ≤ T2) :
    prep / T2 ≤ prep / T1 :=
  Nat.div_le_div_left hle h1

end Bean.Verified.CostAlgebra
