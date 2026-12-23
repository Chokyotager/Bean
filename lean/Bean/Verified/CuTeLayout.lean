/-
  Bean/Verified/CuTeLayout.lean
  -----------------------------
  Formal CuTe layout algebra for 1D and hierarchical multi-mode tensor layouts:
    - Layout validity, size, and cosize (memory span)
    - Colexicographic mixed-radix coordinate decomposition (`idx2crd`) and linear offset (`crd2idx`)
    - Bounds preservation (`idx2crd_in_bounds`, `crd2idx_lt_cosize`, `evalLinearIdx_lt_cosize`)
    - Contiguous / row-major identity & injectivity (`rowMajor_eval_id`, `rowMajor_injective`)
    - Padded 2D column-major & row-major injectivity (`colMajor2D_injective`, `rowMajor2D_injective`)
    - Adjacent mode coalescing equivalence (`coalesceAdj_equiv`)
    - 2D CTA tile non-overlapping partition soundness (`tiled2D_non_overlapping`)
    - Executable safety checkers (`checkLayoutSafe`, `checkLayoutSafe2DInjective`) and soundness proofs

  Zero `sorry`, zero `native_decide`, zero custom axioms.
-/

namespace Bean.Verified.CuTeLayout

/-- A hierarchical multi-mode CuTe layout represented as a list of `(shape, stride)` pairs,
    ordered colexicographically (mode 0 is the fastest-varying mode). -/
structure Layout where
  modes : List (Nat × Nat)
  deriving Repr, DecidableEq

/-- Every mode in a valid layout has strictly positive extent (`shape_i > 0`). -/
def LayoutValid (L : Layout) : Prop :=
  ∀ p ∈ L.modes, p.1 > 0

/-- Executable boolean validator for `LayoutValid`. -/
def layoutValidBool (L : Layout) : Bool :=
  L.modes.all (fun p => decide (p.1 > 0))

theorem layoutValidBool_iff (L : Layout) : layoutValidBool L = true ↔ LayoutValid L := by
  unfold layoutValidBool LayoutValid
  simp [List.all_eq_true]

/-- Recursive product of mode shapes (`layoutSize`). -/
def layoutSizeModes : List (Nat × Nat) → Nat
  | [] => 1
  | (s, _) :: rest => s * layoutSizeModes rest

def layoutSize (L : Layout) : Nat :=
  layoutSizeModes L.modes

/-- Maximum linear offset attainable by in-bounds coordinates across all modes. -/
def maxOffsetModes : List (Nat × Nat) → Nat
  | [] => 0
  | (s, d) :: rest => (s - 1) * d + maxOffsetModes rest

def maxOffset (L : Layout) : Nat :=
  maxOffsetModes L.modes

/-- Memory span (cosize) of a layout: `0` if empty, otherwise `1 + maxOffset L`. -/
def layoutCosize (L : Layout) : Nat :=
  if layoutSize L = 0 then 0 else 1 + maxOffset L

/-- Colexicographic mixed-radix coordinate decomposition: mode 0 is fastest-varying. -/
def idx2crd : List (Nat × Nat) → Nat → List Nat
  | [], _ => []
  | (s, _) :: rest, idx => (idx % s) :: idx2crd rest (idx / s)

/-- Inner product of coordinate tuple with mode strides. -/
def crd2idx : List (Nat × Nat) → List Nat → Nat
  | (_, d) :: ms, c :: cs => c * d + crd2idx ms cs
  | _, _ => 0

/-- Linear index evaluation `L(idx) = crd2idx L.modes (idx2crd L.modes idx)`. -/
def evalLinearIdx (L : Layout) (idx : Nat) : Nat :=
  crd2idx L.modes (idx2crd L.modes idx)

/-- Coordinate tuple `c` has matching rank and every entry `c_i < shape_i`. -/
def crdInBounds : List (Nat × Nat) → List Nat → Prop
  | [], [] => True
  | (s, _) :: ms, c :: cs => c < s ∧ crdInBounds ms cs
  | _, _ => False

/-- A layout is injective if distinct logical indices `< layoutSize L` map to distinct offsets. -/
def LayoutInjective (L : Layout) : Prop :=
  ∀ i j, i < layoutSize L → j < layoutSize L → evalLinearIdx L i = evalLinearIdx L j → i = j

theorem crdInBounds_length (ms : List (Nat × Nat)) (cs : List Nat)
    (h : crdInBounds ms cs) : cs.length = ms.length := by
  induction ms generalizing cs with
  | nil =>
    cases cs with
    | nil => rfl
    | cons _ _ => simp [crdInBounds] at h
  | cons p rest ih =>
    rcases p with ⟨s, d⟩
    cases cs with
    | nil => simp [crdInBounds] at h
    | cons c cs' =>
      rcases h with ⟨_, hrest⟩
      simp [ih cs' hrest]

/-! ### 1. Bounds Preservation (`idx2crd_in_bounds`, `crd2idx_lt_cosize`) -/

private theorem idx2crd_in_bounds_modes (ms : List (Nat × Nat)) (idx : Nat)
    (hvalid : ∀ p ∈ ms, p.1 > 0) (hidx : idx < layoutSizeModes ms) :
    crdInBounds ms (idx2crd ms idx) := by
  induction ms generalizing idx with
  | nil =>
    simp [idx2crd, crdInBounds]
  | cons p rest ih =>
    rcases p with ⟨s, d⟩
    have hs : s > 0 := hvalid (s, d) (by simp)
    have hrestValid : ∀ q ∈ rest, q.1 > 0 := fun q hq => hvalid q (by simp [hq])
    simp only [layoutSizeModes] at hidx
    have hdiv : idx / s < layoutSizeModes rest := Nat.div_lt_of_lt_mul hidx
    simp only [idx2crd, crdInBounds]
    exact ⟨Nat.mod_lt idx hs, ih (idx / s) hrestValid hdiv⟩

/-- For any valid layout `L` and logical index `idx < layoutSize L`, `idx2crd` produces an
    in-bounds coordinate tuple of matching rank. -/
theorem idx2crd_in_bounds (L : Layout) (idx : Nat)
    (hvalid : LayoutValid L) (hidx : idx < layoutSize L) :
    crdInBounds L.modes (idx2crd L.modes idx) :=
  idx2crd_in_bounds_modes L.modes idx hvalid hidx

private theorem layoutSizeModes_pos (ms : List (Nat × Nat)) (hvalid : ∀ p ∈ ms, p.1 > 0) :
    layoutSizeModes ms > 0 := by
  induction ms with
  | nil => simp [layoutSizeModes]
  | cons p rest ih =>
    rcases p with ⟨s, d⟩
    have hs : s > 0 := hvalid (s, d) (by simp)
    have hr : layoutSizeModes rest > 0 := ih (fun q hq => hvalid q (by simp [hq]))
    simp only [layoutSizeModes]
    exact Nat.mul_pos hs hr

private theorem crd2idx_le_maxOffsetModes (ms : List (Nat × Nat)) (cs : List Nat)
    (hb : crdInBounds ms cs) : crd2idx ms cs ≤ maxOffsetModes ms := by
  induction ms generalizing cs with
  | nil =>
    cases cs with
    | nil => simp [crd2idx, maxOffsetModes]
    | cons _ _ => simp [crdInBounds] at hb
  | cons p rest ih =>
    rcases p with ⟨s, d⟩
    cases cs with
    | nil => simp [crdInBounds] at hb
    | cons c cs' =>
      rcases hb with ⟨hc, hrest⟩
      have hc_le : c ≤ s - 1 := Nat.le_sub_one_of_lt hc
      have hmul : c * d ≤ (s - 1) * d := Nat.mul_le_mul_right d hc_le
      have hrec : crd2idx rest cs' ≤ maxOffsetModes rest := ih cs' hrest
      simp only [crd2idx, maxOffsetModes]
      exact Nat.add_le_add hmul hrec

/-- Every in-bounds coordinate tuple maps strictly below `layoutCosize L`. -/
theorem crd2idx_lt_cosize (L : Layout) (c : List Nat)
    (hvalid : LayoutValid L) (hb : crdInBounds L.modes c) :
    crd2idx L.modes c < layoutCosize L := by
  have hpos : layoutSize L > 0 := layoutSizeModes_pos L.modes hvalid
  have hne : layoutSize L ≠ 0 := Nat.ne_of_gt hpos
  unfold layoutCosize maxOffset
  simp only [hne, ↓reduceIte]
  have hle : crd2idx L.modes c ≤ maxOffsetModes L.modes := crd2idx_le_maxOffsetModes L.modes c hb
  omega

/-- Corollary: `evalLinearIdx L idx < layoutCosize L` for every `idx < layoutSize L`. -/
theorem evalLinearIdx_lt_cosize (L : Layout) (idx : Nat)
    (hvalid : LayoutValid L) (hidx : idx < layoutSize L) :
    evalLinearIdx L idx < layoutCosize L :=
  crd2idx_lt_cosize L (idx2crd L.modes idx) hvalid (idx2crd_in_bounds L idx hvalid hidx)

/-! ### 2. Canonical Contiguous / Row-Major Layout (`rowMajor_eval_id`) -/

/-- Build contiguous colexicographic `(shape, stride)` modes starting from `stride`. -/
def contiguousModesFrom (stride : Nat) : List Nat → List (Nat × Nat)
  | [] => []
  | s :: rest => (s, stride) :: contiguousModesFrom (s * stride) rest

/-- Canonical contiguous colexicographic modes (`d_0 = 1, d_{k+1} = s_k * d_k`). -/
def rowMajorModes (shapes : List Nat) : List (Nat × Nat) :=
  contiguousModesFrom 1 shapes

/-- Canonical contiguous layout for a list of mode extents. -/
def mkContiguousLayout (shapes : List Nat) : Layout :=
  ⟨rowMajorModes shapes⟩

private theorem contiguousModesFrom_size_eq (d1 d2 : Nat) (shapes : List Nat) :
    layoutSizeModes (contiguousModesFrom d1 shapes) =
    layoutSizeModes (contiguousModesFrom d2 shapes) := by
  induction shapes generalizing d1 d2 with
  | nil => rfl
  | cons s rest ih =>
    simp only [contiguousModesFrom, layoutSizeModes]
    rw [ih (s * d1) (s * d2)]

private theorem contiguousModesFrom_eval (shapes : List Nat) (d idx : Nat)
    (hpos : ∀ s ∈ shapes, s > 0)
    (hidx : idx < layoutSizeModes (contiguousModesFrom d shapes)) :
    crd2idx (contiguousModesFrom d shapes) (idx2crd (contiguousModesFrom d shapes) idx) = idx * d := by
  induction shapes generalizing d idx with
  | nil =>
    simp only [contiguousModesFrom, layoutSizeModes] at hidx
    have h0 : idx = 0 := by omega
    subst h0
    simp [contiguousModesFrom, idx2crd, crd2idx]
  | cons s rest ih =>
    have hs : s > 0 := hpos s (by simp)
    have hrestPos : ∀ q ∈ rest, q > 0 := fun q hq => hpos q (by simp [hq])
    simp only [contiguousModesFrom, layoutSizeModes] at hidx
    have hdiv : idx / s < layoutSizeModes (contiguousModesFrom (s * d) rest) :=
      Nat.div_lt_of_lt_mul hidx
    simp only [contiguousModesFrom, idx2crd, crd2idx]
    rw [ih (s * d) (idx / s) hrestPos hdiv]
    have hdm : s * (idx / s) + idx % s = idx := Nat.div_add_mod idx s
    have hmul_assoc : (idx / s) * (s * d) = (s * (idx / s)) * d := by
      rw [← Nat.mul_assoc, Nat.mul_comm (idx / s) s]
    rw [hmul_assoc, ← Nat.add_mul, Nat.add_comm (idx % s) (s * (idx / s)), hdm]

/-- On any canonical contiguous layout with positive extents, `evalLinearIdx` is the identity. -/
theorem rowMajor_eval_id (shapes : List Nat) (idx : Nat)
    (hpos : ∀ s ∈ shapes, s > 0)
    (hidx : idx < layoutSize (mkContiguousLayout shapes)) :
    evalLinearIdx (mkContiguousLayout shapes) idx = idx := by
  unfold evalLinearIdx mkContiguousLayout rowMajorModes at *
  have h := contiguousModesFrom_eval shapes 1 idx hpos hidx
  simpa using h

/-- Corollary: every canonical contiguous layout with positive extents is injective. -/
theorem rowMajor_injective (shapes : List Nat) (hpos : ∀ s ∈ shapes, s > 0) :
    LayoutInjective (mkContiguousLayout shapes) := by
  intro i j hi hj heq
  rw [rowMajor_eval_id shapes i hpos hi, rowMajor_eval_id shapes j hpos hj] at heq
  exact heq

/-! ### 3. Padded 2D Column-Major & Row-Major Injectivity (`colMajor2D_injective`) -/

private theorem div_mod_unique_linear {a1 b1 a2 b2 stride : Nat}
    (hb1 : b1 < stride) (hb2 : b2 < stride)
    (heq : a1 * stride + b1 = a2 * stride + b2) : a1 = a2 ∧ b1 = b2 := by
  have h1 : a1 = a2 := by
    by_cases hlt : a1 < a2
    · have hstep : (a1 + 1) * stride ≤ a2 * stride := Nat.mul_le_mul_right stride hlt
      have : a1 * stride + b1 < (a1 + 1) * stride := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      omega
    · by_cases hgt : a2 < a1
      · have hstep : (a2 + 1) * stride ≤ a1 * stride := Nat.mul_le_mul_right stride hgt
        have : a2 * stride + b2 < (a2 + 1) * stride := by
          rw [Nat.add_mul, Nat.one_mul]; omega
        omega
      · omega
  subst h1
  exact ⟨rfl, by omega⟩

/-- Any 2D column-major / padded SMEM layout `[(m, 1), (n, ld)]` with `m > 0, n > 0, ld ≥ m`
    is injective. -/
theorem colMajor2D_injective (m n ld : Nat) (hm : m > 0) (_hn : n > 0) (hld : ld ≥ m) :
    LayoutInjective ⟨[(m, 1), (n, ld)]⟩ := by
  intro i j hi hj heq
  simp only [layoutSize, layoutSizeModes, Nat.mul_one] at hi hj
  have hdiv_i : i / m < n := Nat.div_lt_of_lt_mul hi
  have hdiv_j : j / m < n := Nat.div_lt_of_lt_mul hj
  simp only [evalLinearIdx, idx2crd, crd2idx, Nat.mul_one, Nat.add_zero] at heq
  rw [Nat.mod_eq_of_lt hdiv_i, Nat.mod_eq_of_lt hdiv_j] at heq
  have hmod_i : i % m < ld := Nat.lt_of_lt_of_le (Nat.mod_lt i hm) hld
  have hmod_j : j % m < ld := Nat.lt_of_lt_of_le (Nat.mod_lt j hm) hld
  have heq' : (i / m) * ld + i % m = (j / m) * ld + j % m := by omega
  rcases div_mod_unique_linear hmod_i hmod_j heq' with ⟨hd, hr⟩
  have hi_rec : m * (i / m) + i % m = i := Nat.div_add_mod i m
  have hj_rec : m * (j / m) + j % m = j := Nat.div_add_mod j m
  rw [← hi_rec, ← hj_rec, hd, hr]

/-- Direct instantiation: any 2D row-major padded layout `[(n, 1), (m, ld)]` with `ld ≥ n`
    is injective. -/
theorem rowMajor2D_injective (m n ld : Nat) (hm : m > 0) (hn : n > 0) (hld : ld ≥ n) :
    LayoutInjective ⟨[(n, 1), (m, ld)]⟩ :=
  colMajor2D_injective n m ld hn hm hld

/-! ### 4. Adjacent Mode Coalescing Equivalence (`coalesceAdj_equiv`) -/

private theorem mod_mul_decomp (idx s0 s1 : Nat) (hs0 : s0 > 0) (hs1 : s1 > 0) :
    idx % (s0 * s1) = idx % s0 + ((idx / s0) % s1) * s0 := by
  have h1 : s0 * (idx / s0) + idx % s0 = idx := Nat.div_add_mod idx s0
  have h2 : s1 * ((idx / s0) / s1) + (idx / s0) % s1 = idx / s0 := Nat.div_add_mod (idx / s0) s1
  have hq : (idx / s0) / s1 = idx / (s0 * s1) := Nat.div_div_eq_div_mul idx s0 s1
  have hmod0 : idx % s0 < s0 := Nat.mod_lt idx hs0
  have hmod1 : (idx / s0) % s1 < s1 := Nat.mod_lt (idx / s0) hs1
  have hrem_lt : idx % s0 + ((idx / s0) % s1) * s0 < s0 * s1 := by
    have hle : ((idx / s0) % s1 + 1) * s0 ≤ s1 * s0 := Nat.mul_le_mul_right s0 hmod1
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm s1 s0] at hle
    omega
  have hdecomp : (idx / (s0 * s1)) * (s0 * s1) + (idx % s0 + ((idx / s0) % s1) * s0) = idx := by
    have hstep : s0 * (s1 * ((idx / s0) / s1) + (idx / s0) % s1) + idx % s0 = idx := by
      rw [h2]; exact h1
    rw [hq] at hstep
    rw [Nat.mul_add] at hstep
    have ha : (idx / (s0 * s1)) * (s0 * s1) = s0 * (s1 * (idx / (s0 * s1))) := by
      rw [Nat.mul_comm (idx / (s0 * s1)) (s0 * s1), Nat.mul_assoc]
    have hb : ((idx / s0) % s1) * s0 = s0 * ((idx / s0) % s1) := Nat.mul_comm _ _
    omega
  have hdm : (idx / (s0 * s1)) * (s0 * s1) + idx % (s0 * s1) = idx := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod idx (s0 * s1)
  have hmod_lt : idx % (s0 * s1) < s0 * s1 := Nat.mod_lt idx (Nat.mul_pos hs0 hs1)
  omega

/-- Coalescing two adjacent contiguous modes `(s0, d0) :: (s1, s0 * d0) :: rest` into
    `(s0 * s1, d0) :: rest` preserves `layoutSize` and evaluates identically at every index. -/
theorem coalesceAdj_equiv (s0 s1 d0 : Nat) (rest : List (Nat × Nat))
    (hs0 : s0 > 0) (hs1 : s1 > 0) :
    layoutSize ⟨(s0, d0) :: (s1, s0 * d0) :: rest⟩ = layoutSize ⟨(s0 * s1, d0) :: rest⟩ ∧
    ∀ idx, evalLinearIdx ⟨(s0, d0) :: (s1, s0 * d0) :: rest⟩ idx =
           evalLinearIdx ⟨(s0 * s1, d0) :: rest⟩ idx := by
  constructor
  · simp only [layoutSize, layoutSizeModes, Nat.mul_assoc]
  · intro idx
    simp only [evalLinearIdx, idx2crd, crd2idx]
    rw [Nat.div_div_eq_div_mul, mod_mul_decomp idx s0 s1 hs0 hs1]
    rw [Nat.add_mul, Nat.mul_assoc ((idx / s0) % s1) s0 d0, Nat.add_assoc]

/-! ### 5. 2D CTA Tile Partition Non-Overlapping Soundness (`tiled2D_non_overlapping`) -/

/-- Partitioning an `(M, N)` matrix with leading stride `ld ≥ N` into `(BM, BN)` CTA tiles
    guarantees that any two distinct tiles write to strictly disjoint linear memory offsets. -/
theorem tiled2D_non_overlapping
    (M N ld BM BN tm1 tn1 tm2 tn2 lm1 ln1 lm2 ln2 : Nat)
    (_hBM : BM > 0) (_hBN : BN > 0) (hld : ld ≥ N)
    (hne : (tm1, tn1) ≠ (tm2, tn2))
    (hlm1 : lm1 < BM) (hln1 : ln1 < BN)
    (hlm2 : lm2 < BM) (hln2 : ln2 < BN)
    (_hr1 : tm1 * BM + lm1 < M) (hc1 : tn1 * BN + ln1 < N)
    (_hr2 : tm2 * BM + lm2 < M) (hc2 : tn2 * BN + ln2 < N) :
    (tm1 * BM + lm1) * ld + (tn1 * BN + ln1) ≠
    (tm2 * BM + lm2) * ld + (tn2 * BN + ln2) := by
  intro heq
  have hc1' : tn1 * BN + ln1 < ld := Nat.lt_of_lt_of_le hc1 hld
  have hc2' : tn2 * BN + ln2 < ld := Nat.lt_of_lt_of_le hc2 hld
  rcases div_mod_unique_linear hc1' hc2' heq with ⟨hrow, hcol⟩
  rcases div_mod_unique_linear hlm1 hlm2 hrow with ⟨htm, _⟩
  rcases div_mod_unique_linear hln1 hln2 hcol with ⟨htn, _⟩
  exact hne (by rw [htm, htn])

/-! ### 6. Executable Safety Checkers & Soundness Theorems -/

/-- Executable checker ensuring layout validity and that every mapped offset lies in `[0, bufLen)`. -/
def checkLayoutSafe (L : Layout) (bufLen : Nat) : Bool :=
  layoutValidBool L && decide (layoutCosize L ≤ bufLen)

/-- Soundness of `checkLayoutSafe`: all in-bounds logical indices stay strictly inside `bufLen`. -/
theorem checkLayoutSafe_sound (L : Layout) (bufLen : Nat)
    (h : checkLayoutSafe L bufLen = true) :
    ∀ idx, idx < layoutSize L → evalLinearIdx L idx < bufLen := by
  unfold checkLayoutSafe at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨hvb, hle⟩
  have hvalid : LayoutValid L := (layoutValidBool_iff L).mp hvb
  intro idx hidx
  exact Nat.lt_of_lt_of_le (evalLinearIdx_lt_cosize L idx hvalid hidx) hle

/-- Executable checker for 2D padded column-major layouts certifying both injectivity and bounds. -/
def checkLayoutSafe2DInjective (m n ld bufLen : Nat) : Bool :=
  decide (m > 0 ∧ n > 0 ∧ ld ≥ m) && checkLayoutSafe ⟨[(m, 1), (n, ld)]⟩ bufLen

/-- Soundness of `checkLayoutSafe2DInjective`: certifies both injectivity and buffer bounds. -/
theorem checkLayoutSafe2DInjective_sound (m n ld bufLen : Nat)
    (h : checkLayoutSafe2DInjective m n ld bufLen = true) :
    LayoutInjective ⟨[(m, 1), (n, ld)]⟩ ∧
    ∀ idx, idx < layoutSize ⟨[(m, 1), (n, ld)]⟩ → evalLinearIdx ⟨[(m, 1), (n, ld)]⟩ idx < bufLen := by
  unfold checkLayoutSafe2DInjective at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨hm, hn, hld⟩, hsafe⟩
  exact ⟨colMajor2D_injective m n ld hm hn hld, checkLayoutSafe_sound _ bufLen hsafe⟩

end Bean.Verified.CuTeLayout
