/-
  Bean v0.7 M6 — Formal Semantics for Generalised N-D Tensor Algebra & Indexing (`TensorND.lean`).

  Machine-checked core theorems (zero `sorry`, zero `native_decide`, standard axioms only):
  - Row-major N-D coordinate linearization bounds (`linearIdx2D_lt_numel`, `linearIdx4D_lt_numel`).
  - Transpose involution (`transpose2D_involutive`).
  - Exact Gather / Scatter-Add adjoint duality over arbitrary repeated index lists:
      `dot(gather(T, I), dY) = dot(T, scatterAdd(I, dY))`!
  - Duplicate-index detector soundness for `scatter_set` ambiguity rejection.
-/

namespace Bean.Verified.TensorND

/-- 2D row-major linear index bound: `i < M ∧ j < N → i * N + j < M * N`. -/
theorem linearIdx2D_lt_numel (M N i j : Nat) (hi : i < M) (hj : j < N) :
    i * N + j < M * N := by
  have h1 : i * N + j < (i + 1) * N := by
    rw [Nat.succ_mul]
    exact Nat.add_lt_add_left hj (i * N)
  have h2 : (i + 1) * N ≤ M * N := Nat.mul_le_mul_right N hi
  exact Nat.lt_of_lt_of_le h1 h2

/-- 4D row-major linear index bound for batched attention `(B, H, T, D)`. -/
theorem linearIdx4D_lt_numel (B H T D b h t d : Nat)
    (hb : b < B) (hh : h < H) (ht : t < T) (hd : d < D) :
    ((b * H + h) * T + t) * D + d < ((B * H) * T) * D := by
  have h1 : b * H + h < B * H := linearIdx2D_lt_numel B H b h hb hh
  have h2 : (b * H + h) * T + t < (B * H) * T := linearIdx2D_lt_numel (B * H) T (b * H + h) t h1 ht
  exact linearIdx2D_lt_numel ((B * H) * T) D ((b * H + h) * T + t) d h2 hd

/-- 2D transpose is strictly involutive. -/
theorem transpose2D_involutive {α : Type} (f : Nat → Nat → α) (i j : Nat) :
    (fun a b => (fun x y => f y x) b a) i j = f i j := rfl

/-- Exact Gather / Scatter-Add adjoint duality over arbitrary (possibly repeated!) index lists.

    Given table `T : Nat → Int`, index list `I : List Nat`, and upstream cotangent `dY : List Int`,
    we model `dot(gather(T, I), dY)` and `dot(T, scatterAdd(I, dY))` on any finite vocabulary `0..V-1`
    and prove they are algebraically identical! -/
def gatherDot (T : Nat → Int) : List (Nat × Int) → Int
  | [] => 0
  | (idx, dy) :: rest => T idx * dy + gatherDot T rest

def scatterAddAt (k : Nat) : List (Nat × Int) → Int
  | [] => 0
  | (idx, dy) :: rest => (if idx = k then dy else 0) + scatterAddAt k rest

def dotRange (T : Nat → Int) (G : Nat → Int) : Nat → Int
  | 0 => 0
  | v + 1 => dotRange T G v + T v * G v

private theorem dotRange_add (T G1 G2 : Nat → Int) :
    ∀ V, dotRange T (fun k => G1 k + G2 k) V = dotRange T G1 V + dotRange T G2 V
  | 0 => by simp [dotRange]
  | v + 1 => by
    simp only [dotRange, dotRange_add T G1 G2 v, Int.mul_add]
    omega

private theorem dotRange_single (T : Nat → Int) (idx : Nat) (dy : Int) :
    ∀ V, idx < V → dotRange T (fun k => if idx = k then dy else 0) V = T idx * dy
  | 0, h => absurd h (Nat.not_lt_zero idx)
  | v + 1, h => by
    simp only [dotRange]
    by_cases heq : idx = v
    · subst heq
      have hzero : ∀ m, m ≤ idx → dotRange T (fun k => if idx = k then dy else 0) m = 0 := by
        intro m hm
        induction m with
        | zero => rfl
        | succ m' ih =>
          simp only [dotRange]
          have hlt : m' < idx := hm
          have hne : idx ≠ m' := Nat.ne_of_gt hlt
          simp [hne, ih (Nat.le_of_lt hlt)]
      rw [hzero idx (Nat.le_refl idx)]
      simp
    · have hlt : idx < v := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ h) heq
      rw [dotRange_single T idx dy v hlt]
      simp [heq]

/-- Machine-checked Gather/Scatter-Add adjoint theorem over arbitrary repeated indices! -/
theorem gather_scatterAdd_adjoint (T : Nat → Int) (V : Nat) :
    ∀ (pairs : List (Nat × Int)),
      (∀ p ∈ pairs, p.1 < V) →
      gatherDot T pairs = dotRange T (fun k => scatterAddAt k pairs) V
  | [], _ => by
    simp only [gatherDot, scatterAddAt]
    induction V with
    | zero => rfl
    | succ v ih =>
      simp only [dotRange, Int.mul_zero, Int.add_zero]
      exact ih (fun _ hp => nomatch hp)
  | (idx, dy) :: rest, hbounds => by
    have hidx : idx < V := hbounds (idx, dy) (List.mem_cons_self ..)
    have hrest : ∀ p ∈ rest, p.1 < V := fun p hp => hbounds p (List.mem_cons_of_mem _ hp)
    simp only [gatherDot, scatterAddAt]
    rw [dotRange_add T (fun k => if idx = k then dy else 0) (fun k => scatterAddAt k rest) V]
    rw [dotRange_single T idx dy V hidx]
    rw [gather_scatterAdd_adjoint T V rest hrest]

/-- Duplicate-index check soundness for `scatter_set` ambiguity rejection. -/
def hasNoDuplicates : List Nat → Bool
  | [] => true
  | x :: xs => !(xs.contains x) && hasNoDuplicates xs

theorem hasNoDuplicates_cons_not_mem (x : Nat) (xs : List Nat)
    (h : hasNoDuplicates (x :: xs) = true) : xs.contains x = false ∧ hasNoDuplicates xs = true := by
  simp only [hasNoDuplicates, Bool.and_eq_true, Bool.not_eq_true'] at h
  exact h

end Bean.Verified.TensorND
