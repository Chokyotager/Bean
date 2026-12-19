/-!
# Bean.Expr — Executable Expression AST & Cooperative G2S Injectivity Checker

Provides:
  1. `BeanExpr`: first-class Lean representation of lowered output/fold algebraic expressions
     so any mutation to the mathematical expression (e.g. `-` -> `+`) directly changes the
     certified Lean definition and fails equivalence against an unmutated reference spec!
  2. `checkG2SInjective`: kernel-decidable check verifying that cooperative CTA threads
     `for idx = tid; idx < elems; idx += thr` write strictly disjoint SMEM indices (zero WAW race).
-/

namespace Bean

inductive BeanExpr where
  | lit    (label : String)
  | var    (name : String)
  | load1  (tensor : String) (i0 : BeanExpr)
  | load2  (tensor : String) (i0 i1 : BeanExpr)
  | unop   (op : String) (arg : BeanExpr)
  | binop  (op : String) (lhs rhs : BeanExpr)
  | mask   (cond t f : BeanExpr)
  | fold   (monoid : String) (bound : String) (body : BeanExpr)
  | dot    (lhs rhs : String) (kdim : String)
  | pair   (a b : BeanExpr)
  deriving DecidableEq, Repr

/-- Checks that strided cooperative loads `idx = tid + k * thr < elems` map distinct
    `(tid, k)` pairs to distinct SMEM slots (exact 1-to-1 coverage of `[0, elems)`, zero WAW race). -/
def checkG2SInjective (thr elems : Nat) : Bool :=
  if thr == 0 then false else
  let steps := (elems + thr - 1) / thr
  let counts := (List.range thr).foldl (fun acc tid =>
    (List.range steps).foldl (fun a k =>
      let idx := tid + k * thr
      if idx < elems then a.set! idx (a[idx]! + 1) else a) acc) (Array.replicate elems 0)
  counts.toList.all (· == 1)

/-- Symbolic proof: for ANY `thr > 0` and ANY `elems`, strided cooperative indexing
    `idx = tid + k * thr` with `tid < thr` is injective: equal indices imply identical
    `(tid, k)` — proving zero write-write races across all threads and iterations! -/
theorem g2s_strided_injective (thr tid1 tid2 k1 k2 : Nat)
    (h1 : tid1 < thr) (h2 : tid2 < thr)
    (heq : tid1 + k1 * thr = tid2 + k2 * thr) :
    tid1 = tid2 ∧ k1 = k2 := by
  have hmod1 : (tid1 + k1 * thr) % thr = tid1 := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h1]
  have hmod2 : (tid2 + k2 * thr) % thr = tid2 := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h2]
  have htid : tid1 = tid2 := by rw [← hmod1, heq, hmod2]
  have hdiv1 : (tid1 + k1 * thr) / thr = k1 := by
    rw [Nat.add_mul_div_right _ _ (by omega : thr > 0), Nat.div_eq_of_lt h1, Nat.zero_add]
  have hdiv2 : (tid2 + k2 * thr) / thr = k2 := by
    rw [Nat.add_mul_div_right _ _ (by omega : thr > 0), Nat.div_eq_of_lt h2, Nat.zero_add]
  have hk : k1 = k2 := by rw [← hdiv1, heq, hdiv2]
  exact ⟨htid, hk⟩

end Bean
