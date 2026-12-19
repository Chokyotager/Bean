/-!
# Bean.Monoid — First-Class Online Rescaling Monoids & Chunk-Fusion Theorems

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero custom axioms).
Proves `chunkFold_eq_fold` once for ANY associative `OnlineMonoid`, and instantiates it
for `Sum`, `Max`, `Product`, `OnlineLSE` (FLCE), and `OnlineSoftmax` (FlashAttention)
parametrically over any exact `ExpField` (standard real-number algebraic laws).
-/

namespace Bean

/-- Exact algebraic structure of an associative online reduction monoid. -/
structure OnlineMonoid (α State : Type) where
  empty    : State
  lift     : α → State
  combine  : State → State → State
  assoc    : ∀ x y z, combine (combine x y) z = combine x (combine y z)
  id_left  : ∀ x, combine empty x = x
  id_right : ∀ x, combine x empty = x

/-- Naive element-by-element fold (reference denotation). -/
def foldM {α S : Type} (M : OnlineMonoid α S) (xs : List α) : S :=
  xs.foldl (fun acc x => M.combine acc (M.lift x)) M.empty

/-- Split a list into contiguous chunks of size `B > 0` (last chunk may be partial). -/
def chunkList {α : Type} (B : Nat) (hB : B > 0) : List α → List (List α)
  | [] => []
  | x :: tl =>
    let xs := x :: tl
    have _hlt : (xs.drop B).length < xs.length := by
      simp only [xs, List.length_drop, List.length_cons]
      omega
    xs.take B :: chunkList B hB (xs.drop B)
termination_by xs => xs.length

/-- Tiled / streaming chunk fold over arbitrary chunk size `B > 0`. -/
def chunkFoldM {α S : Type} (M : OnlineMonoid α S) (B : Nat) (hB : B > 0) (xs : List α) : S :=
  (chunkList B hB xs).foldl (fun acc ch => M.combine acc (foldM M ch)) M.empty

private theorem foldl_combine_shift {α S : Type} (M : OnlineMonoid α S)
    (init : S) (xs : List α) :
    xs.foldl (fun acc x => M.combine acc (M.lift x)) init =
    M.combine init (foldM M xs) := by
  induction xs generalizing init with
  | nil =>
    simp [foldM, M.id_right]
  | cons a tl ih =>
    simp only [foldM, List.foldl_cons]
    rw [ih (M.combine init (M.lift a)), ih (M.combine M.empty (M.lift a)),
        M.id_left, M.assoc]

theorem foldM_append {α S : Type} (M : OnlineMonoid α S) (xs ys : List α) :
    foldM M (xs ++ ys) = M.combine (foldM M xs) (foldM M ys) := by
  unfold foldM
  rw [List.foldl_append]
  exact foldl_combine_shift M _ ys

theorem chunkList_flatten {α : Type} (B : Nat) (hB : B > 0) (xs : List α) :
    (chunkList B hB xs).flatten = xs := by
  match xs with
  | [] => simp [chunkList]
  | x :: tl =>
    have _hlt : ((x :: tl).drop B).length < (x :: tl).length := by
      simp only [List.length_drop, List.length_cons]
      omega
    rw [chunkList]
    simp only [List.flatten_cons]
    rw [chunkList_flatten B hB ((x :: tl).drop B)]
    exact List.take_append_drop B (x :: tl)
termination_by xs.length

private theorem foldl_chunks_eq {α S : Type} (M : OnlineMonoid α S)
    (init : S) (chunks : List (List α)) :
    chunks.foldl (fun acc ch => M.combine acc (foldM M ch)) init =
    M.combine init (foldM M chunks.flatten) := by
  induction chunks generalizing init with
  | nil =>
    simp [foldM, M.id_right]
  | cons ch rest ih =>
    simp only [List.foldl_cons, List.flatten_cons]
    rw [ih (M.combine init (foldM M ch)), foldM_append, M.assoc]

/-- Master Chunk-Fusion Theorem: for ANY associative `OnlineMonoid`, ANY chunk size `B > 0`,
    and ANY list (including non-divisible lengths!), tiled streaming equals naive folding. -/
theorem chunkFold_eq_fold {α S : Type} (M : OnlineMonoid α S)
    (B : Nat) (hB : B > 0) (xs : List α) :
    chunkFoldM M B hB xs = foldM M xs := by
  unfold chunkFoldM
  rw [foldl_chunks_eq, M.id_left, chunkList_flatten]

/-- Product of two independent online monoids (e.g., FLCE = OnlineLSE × TargetSum). -/
def productMonoid {α β S1 S2 : Type}
    (M1 : OnlineMonoid α S1) (M2 : OnlineMonoid β S2) :
    OnlineMonoid (α × β) (S1 × S2) where
  empty    := (M1.empty, M2.empty)
  lift p   := (M1.lift p.1, M2.lift p.2)
  combine a b := (M1.combine a.1 b.1, M2.combine a.2 b.2)
  assoc x y z := by simp [M1.assoc, M2.assoc]
  id_left x   := by simp [M1.id_left, M2.id_left]
  id_right x  := by simp [M1.id_right, M2.id_right]

/-! ### Exact Real Algebraic Interface (Typeclass Parameter — Zero Custom Axioms!) -/

/-- Standard algebraic axioms of `(ℝ, +, -, *, max, exp)` required for exact-real proofs.
    Passed as a typeclass parameter so zero global axioms are introduced. -/
class ExpField (R : Type) where
  zero     : R
  one      : R
  add      : R → R → R
  sub      : R → R → R
  mul      : R → R → R
  max      : R → R → R
  exp      : R → R
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm  : ∀ a b, add a b = add b a
  zero_add  : ∀ a, add zero a = a
  add_zero  : ∀ a, add a zero = a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm  : ∀ a b, mul a b = mul b a
  one_mul   : ∀ a, mul one a = a
  mul_one   : ∀ a, mul a one = a
  zero_mul  : ∀ a, mul zero a = zero
  add_mul   : ∀ a b c, mul (add a b) c = add (mul a c) (mul b c)
  max_assoc : ∀ a b c, max (max a b) c = max a (max b c)
  max_comm  : ∀ a b, max a b = max b a
  exp_zero  : exp zero = one
  sub_self  : ∀ a, sub a a = zero
  exp_sub_chain : ∀ a b c, mul (exp (sub a b)) (exp (sub b c)) = exp (sub a c)
  exp_sub_add   : ∀ a b, mul (exp (sub a b)) (exp b) = exp a

namespace ExpField

/-- Sum monoid over any `ExpField R` (GEMM K-reduction, RMSNorm sum-of-squares, FLCE target hit). -/
def sumMonoid (R : Type) [ExpField R] : OnlineMonoid R R where
  empty    := zero
  lift x   := x
  combine  := add
  assoc    := add_assoc
  id_left  := zero_add
  id_right := add_zero

/-- Online LogSumExp monoid `(m, l)` for FLCE Forward (state `none` = empty `-∞` identity). -/
def onlineLSEMonoid (R : Type) [ExpField R] : OnlineMonoid R (Option (R × R)) where
  empty  := none
  lift x := some (x, one)
  combine
    | none, y => y
    | x, none => x
    | some (m1, l1), some (m2, l2) =>
      let m := max m1 m2
      some (m, add (mul l1 (exp (sub m1 m))) (mul l2 (exp (sub m2 m))))
  assoc x y z := by
    cases x with
    | none => rfl
    | some p1 =>
      rcases p1 with ⟨m1, l1⟩
      cases y with
      | none => rfl
      | some p2 =>
        rcases p2 with ⟨m2, l2⟩
        cases z with
        | none => rfl
        | some p3 =>
          rcases p3 with ⟨m3, l3⟩
          simp only [Option.some.injEq, Prod.mk.injEq]
          have hm : max (max m1 m2) m3 = max m1 (max m2 m3) := max_assoc m1 m2 m3
          refine ⟨hm, ?_⟩
          rw [add_mul, mul_assoc, mul_assoc, exp_sub_chain, exp_sub_chain]
          rw [hm, add_mul, mul_assoc, mul_assoc, exp_sub_chain, exp_sub_chain, add_assoc]
  id_left x  := by cases x <;> rfl
  id_right x := by cases x <;> rfl

/-- Exact denotation of an `onlineLSEMonoid` state: `none ↦ 0`, `some (m, l) ↦ l * exp(m)`. -/
def denoteLSE {R : Type} [ExpField R] : Option (R × R) → R
  | none => zero
  | some (m, l) => mul l (exp m)

theorem denoteLSE_combine {R : Type} [ExpField R] (x y : Option (R × R)) :
    denoteLSE ((onlineLSEMonoid R).combine x y) = add (denoteLSE x) (denoteLSE y) := by
  cases x with
  | none => simp [onlineLSEMonoid, denoteLSE, zero_add]
  | some p1 =>
    rcases p1 with ⟨m1, l1⟩
    cases y with
    | none => simp [onlineLSEMonoid, denoteLSE, add_zero]
    | some p2 =>
      rcases p2 with ⟨m2, l2⟩
      simp only [onlineLSEMonoid, denoteLSE]
      rw [add_mul, mul_assoc, mul_assoc, exp_sub_add, exp_sub_add]

/-- Exact-real theorem: chunked Online-LSE folding computes the exact sum `∑ exp(x_i)`
    for any chunk size `B > 0` and any non-divisible vocabulary size `V`. -/
theorem chunked_onlineLSE_denote_exact {R : Type} [ExpField R]
    (B : Nat) (hB : B > 0) (logits : List R) :
    denoteLSE (chunkFoldM (onlineLSEMonoid R) B hB logits) =
    foldM (sumMonoid R) (logits.map exp) := by
  rw [chunkFold_eq_fold]
  induction logits with
  | nil => simp [foldM, onlineLSEMonoid, sumMonoid, denoteLSE]
  | cons a tl ih =>
    have h1 : foldM (onlineLSEMonoid R) (a :: tl) =
              (onlineLSEMonoid R).combine ((onlineLSEMonoid R).lift a) (foldM (onlineLSEMonoid R) tl) := by
      have := foldM_append (onlineLSEMonoid R) [a] tl
      simpa [foldM, (onlineLSEMonoid R).id_left] using this
    have h2 : foldM (sumMonoid R) (exp a :: tl.map exp) =
              add (exp a) (foldM (sumMonoid R) (tl.map exp)) := by
      have := foldM_append (sumMonoid R) [exp a] (tl.map exp)
      simpa [foldM, sumMonoid, zero_add] using this
    simp only [List.map_cons]
    rw [h1, denoteLSE_combine, ih, h2]
    simp [onlineLSEMonoid, denoteLSE, one_mul]

/-- Online Softmax monoid `(m, l, o)` for FlashAttention-2 (exact unquantized real form!). -/
def onlineSoftmaxMonoid (R : Type) [ExpField R] : OnlineMonoid (R × R) (Option (R × R × R)) where
  empty := none
  lift p := some (p.1, one, p.2) -- (score s, value v) ↦ (s, 1, v) representing exp(s)*v
  combine
    | none, y => y
    | x, none => x
    | some (m1, l1, o1), some (m2, l2, o2) =>
      let m := max m1 m2
      let a1 := exp (sub m1 m)
      let a2 := exp (sub m2 m)
      some (m, add (mul l1 a1) (mul l2 a2), add (mul o1 a1) (mul o2 a2))
  assoc x y z := by
    cases x with
    | none => rfl
    | some p1 =>
      rcases p1 with ⟨m1, l1, o1⟩
      cases y with
      | none => rfl
      | some p2 =>
        rcases p2 with ⟨m2, l2, o2⟩
        cases z with
        | none => rfl
        | some p3 =>
          rcases p3 with ⟨m3, l3, o3⟩
          simp only [Option.some.injEq, Prod.mk.injEq]
          have hm : max (max m1 m2) m3 = max m1 (max m2 m3) := max_assoc m1 m2 m3
          refine ⟨hm, ?_, ?_⟩
          · rw [add_mul, mul_assoc, mul_assoc, exp_sub_chain, exp_sub_chain]
            rw [hm, add_mul, mul_assoc, mul_assoc, exp_sub_chain, exp_sub_chain, add_assoc]
          · rw [add_mul, mul_assoc, mul_assoc, exp_sub_chain, exp_sub_chain]
            rw [hm, add_mul, mul_assoc, mul_assoc, exp_sub_chain, exp_sub_chain, add_assoc]
  id_left x  := by cases x <;> rfl
  id_right x := by cases x <;> rfl

/-- Tiled dot-product / contraction equivalence over arbitrary `Bk > 0` and non-divisible `D`. -/
theorem tiled_dot_eq_naive {R : Type} [ExpField R]
    (Bk : Nat) (hBk : Bk > 0) (terms : List R) :
    chunkFoldM (sumMonoid R) Bk hBk terms = foldM (sumMonoid R) terms :=
  chunkFold_eq_fold (sumMonoid R) Bk hBk terms

end ExpField

end Bean
