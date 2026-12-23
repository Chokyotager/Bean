/-!
# Bean.Verified.Sparse24 — Formal Soundness of 2:4 Structured-Sparse Contractions

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
standard Lean kernel axioms only: `{propext, Classical.choice, Quot.sound}`).

Formalizes the exact 2:4 structured-sparse contraction representation used in Bean v0.5.2:
  - 2-bit index decoding (`sp24DecodeIdx0`, `sp24DecodeIdx1`) from 32-bit metadata words
    packing 8 groups of 4 bits (`2 + 2` bits per 4-element group).
  - Dense index reconstruction (`sp24DenseIdx0`, `sp24DenseIdx1`), metadata word addressing
    (`sp24WordIdx`), packed nonzero addressing (`sp24NzIdx0`, `sp24NzIdx1`), and strict
    ordering validity (`sp24MetaPairValid`).
  - Complete in-bounds memory-safety theorems (`sp24DecodeIdx0_lt_4`, `sp24DecodeIdx1_lt_4`,
    `sp24DenseIdx0_lt_K`, `sp24DenseIdx1_lt_K`, `sp24WordIdx_lt_metaWords`,
    `sp24NzIdx0_lt_halfK`, `sp24NzIdx1_lt_halfK`, `sp24NzIdx_lt_halfK`,
    `sp24MetaPairValid_strict_lt`).
  - Exact semantic correspondence between 2:4 compressed dot products and dense contractions
    of the reconstructed 2:4-sparse vector (`sp24_group_dot_eq_dense_masked`,
    `sp24_dot_eq_dense_masked`).
-/

namespace Bean.Verified.Sparse24

/-! ### 1. 2:4 Metadata Decoding & Index Calculations -/

/-- Decode the first 2-bit lane index `[0..3]` for group `g` from a packed 32-bit metadata word. -/
def sp24DecodeIdx0 (word : Nat) (g : Nat) : Nat :=
  (word >>> (4 * (g % 8))) % 4

/-- Decode the second 2-bit lane index `[0..3]` for group `g` from a packed 32-bit metadata word. -/
def sp24DecodeIdx1 (word : Nat) (g : Nat) : Nat :=
  (word >>> (4 * (g % 8) + 2)) % 4

/-- Dense K-coordinate of the first nonzero element in group `g`. -/
def sp24DenseIdx0 (g word : Nat) : Nat :=
  4 * g + sp24DecodeIdx0 word g

/-- Dense K-coordinate of the second nonzero element in group `g`. -/
def sp24DenseIdx1 (g word : Nat) : Nat :=
  4 * g + sp24DecodeIdx1 word g

/-- Packed 32-bit metadata word index holding group `g` (8 groups per 32-bit word). -/
def sp24WordIdx (g : Nat) : Nat :=
  g / 8

/-- Compressed nonzero buffer index for the first nonzero element of group `g`. -/
def sp24NzIdx0 (g : Nat) : Nat :=
  2 * g

/-- Compressed nonzero buffer index for the second nonzero element of group `g`. -/
def sp24NzIdx1 (g : Nat) : Nat :=
  2 * g + 1

/-- Decidable check that the two decoded lane indices in group `g` are strictly ordered. -/
def sp24MetaPairValid (word g : Nat) : Bool :=
  decide (sp24DecodeIdx0 word g < sp24DecodeIdx1 word g)

/-! ### 2. Index Bounds & Strict-Ordering Theorems -/

theorem sp24DecodeIdx0_lt_4 (word g : Nat) : sp24DecodeIdx0 word g < 4 := by
  unfold sp24DecodeIdx0
  exact Nat.mod_lt _ (by omega)

theorem sp24DecodeIdx1_lt_4 (word g : Nat) : sp24DecodeIdx1 word g < 4 := by
  unfold sp24DecodeIdx1
  exact Nat.mod_lt _ (by omega)

theorem sp24DenseIdx0_lt_K (g word K : Nat) (hg : g < K / 4) :
    sp24DenseIdx0 g word < K := by
  unfold sp24DenseIdx0
  have hIdx := sp24DecodeIdx0_lt_4 word g
  omega

theorem sp24DenseIdx1_lt_K (g word K : Nat) (hg : g < K / 4) :
    sp24DenseIdx1 g word < K := by
  unfold sp24DenseIdx1
  have hIdx := sp24DecodeIdx1_lt_4 word g
  omega

theorem sp24WordIdx_lt_metaWords (g K : Nat) (hg : g < K / 4) :
    sp24WordIdx g < (K / 4 + 7) / 8 := by
  unfold sp24WordIdx
  omega

theorem sp24NzIdx0_lt_halfK (g K : Nat) (hg : g < K / 4) :
    sp24NzIdx0 g < K / 2 := by
  unfold sp24NzIdx0
  omega

theorem sp24NzIdx1_lt_halfK (g K : Nat) (hg : g < K / 4) :
    sp24NzIdx1 g < K / 2 := by
  unfold sp24NzIdx1
  omega

theorem sp24NzIdx_lt_halfK (g K : Nat) (hg : g < K / 4) :
    sp24NzIdx0 g < K / 2 ∧ sp24NzIdx1 g < K / 2 :=
  ⟨sp24NzIdx0_lt_halfK g K hg, sp24NzIdx1_lt_halfK g K hg⟩

theorem sp24MetaPairValid_strict_lt (word g : Nat)
    (hValid : sp24MetaPairValid word g = true) :
    sp24DenseIdx0 g word < sp24DenseIdx1 g word := by
  unfold sp24MetaPairValid at hValid
  simp only [decide_eq_true_eq] at hValid
  unfold sp24DenseIdx0 sp24DenseIdx1
  omega

/-! ### 3. Exact Semantic Correspondence: 2:4 Sparse Contraction = Dense Masked Contraction -/

/-- Exact integer summation over `[0, n)`. -/
def intSumRange (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => intSumRange f n + f n

private theorem intSumRange_add (f : Nat → Int) (m k : Nat) :
    intSumRange f (m + k) = intSumRange f m + intSumRange (fun r => f (m + r)) k := by
  induction k with
  | zero =>
    simp [intSumRange]
  | succ k ih =>
    have hAssoc : m + (k + 1) = (m + k) + 1 := by omega
    rw [hAssoc]
    simp only [intSumRange, ih, Int.add_assoc]

private theorem intSumRange_congr (f g : Nat → Int) (n : Nat)
    (h : ∀ i, i < n → f i = g i) :
    intSumRange f n = intSumRange g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [intSumRange]
    rw [ih (fun i hi => h i (by omega)), h n (Nat.lt_succ_self n)]

/-- Reconstructed 4-element dense group for ordered active lanes `(i0, i1)` and values `(v0, v1)`. -/
def sp24ReconstructGroup (i0 i1 : Nat) (v0 v1 : Int) (r : Nat) : Int :=
  if r == i0 then v0 else if r == i1 then v1 else 0

/-- **Single-Group 2:4 Dot-Product Equivalence Theorem**:
    For any group `g`, strictly ordered lane pair `i0 < i1 < 4`, nonzero values `(v0, v1)`,
    and dense RHS vector `b : Nat → Int`, the 2-element sparse dot product equals the
    4-element dense masked sum over `r ∈ {0, 1, 2, 3}`. -/
theorem sp24_group_dot_eq_dense_masked (g i0 i1 : Nat) (v0 v1 : Int) (b : Nat → Int)
    (hOrd : i0 < i1) (hBound : i1 < 4) :
    v0 * b (4 * g + i0) + v1 * b (4 * g + i1) =
    intSumRange (fun r => sp24ReconstructGroup i0 i1 v0 v1 r * b (4 * g + r)) 4 := by
  have hCases :
      (i0 = 0 ∧ i1 = 1) ∨ (i0 = 0 ∧ i1 = 2) ∨ (i0 = 0 ∧ i1 = 3) ∨
      (i0 = 1 ∧ i1 = 2) ∨ (i0 = 1 ∧ i1 = 3) ∨ (i0 = 2 ∧ i1 = 3) := by omega
  rcases hCases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  all_goals
    simp [intSumRange, sp24ReconstructGroup]

/-- Reconstructed dense vector of length `4 * numGroups` from 2:4 metadata words and nonzero values. -/
def sp24ReconstructDense (metaWord : Nat → Nat) (nzVals : Nat → Int) (k : Nat) : Int :=
  let g := k / 4
  let r := k % 4
  let w := metaWord (sp24WordIdx g)
  sp24ReconstructGroup (sp24DecodeIdx0 w g) (sp24DecodeIdx1 w g)
    (nzVals (sp24NzIdx0 g)) (nzVals (sp24NzIdx1 g)) r

/-- Full 2:4 structured-sparse contraction over `numGroups` groups (`2 * numGroups` multiply-adds). -/
def sp24Dot (metaWord : Nat → Nat) (nzVals b : Nat → Int) (numGroups : Nat) : Int :=
  intSumRange (fun g =>
    let w := metaWord (sp24WordIdx g)
    nzVals (sp24NzIdx0 g) * b (sp24DenseIdx0 g w) +
    nzVals (sp24NzIdx1 g) * b (sp24DenseIdx1 g w)) numGroups

/-- Reference dense contraction over `K` elements. -/
def denseDot (a b : Nat → Int) (K : Nat) : Int :=
  intSumRange (fun k => a k * b k) K

/-- **Full 2:4 Structured-Sparse Contraction Soundness Theorem**:
    When every group `g < numGroups` has a strictly ordered 2:4 metadata pair, the compressed
    2:4 sparse contraction over `0..numGroups` equals the exact dense contraction over
    `0..4*numGroups` of the reconstructed 2:4-sparse vector! -/
theorem sp24_dot_eq_dense_masked (metaWord : Nat → Nat) (nzVals b : Nat → Int)
    (numGroups : Nat)
    (hValid : ∀ g, g < numGroups → sp24MetaPairValid (metaWord (sp24WordIdx g)) g = true) :
    sp24Dot metaWord nzVals b numGroups =
    denseDot (sp24ReconstructDense metaWord nzVals) b (4 * numGroups) := by
  induction numGroups with
  | zero =>
    rfl
  | succ n ih =>
    have hPrev : ∀ g, g < n → sp24MetaPairValid (metaWord (sp24WordIdx g)) g = true :=
      fun g hg => hValid g (by omega)
    have hCur := hValid n (Nat.lt_succ_self n)
    have hOrd : sp24DecodeIdx0 (metaWord (sp24WordIdx n)) n <
                sp24DecodeIdx1 (metaWord (sp24WordIdx n)) n := by
      unfold sp24MetaPairValid at hCur
      simpa using hCur
    have hBound : sp24DecodeIdx1 (metaWord (sp24WordIdx n)) n < 4 :=
      sp24DecodeIdx1_lt_4 _ _
    have h4 : 4 * (n + 1) = 4 * n + 4 := by omega
    unfold sp24Dot denseDot at *
    rw [h4, intSumRange_add _ (4 * n) 4]
    change intSumRange (fun g =>
        let w := metaWord (sp24WordIdx g)
        nzVals (sp24NzIdx0 g) * b (sp24DenseIdx0 g w) +
        nzVals (sp24NzIdx1 g) * b (sp24DenseIdx1 g w)) n +
      (nzVals (sp24NzIdx0 n) * b (sp24DenseIdx0 n (metaWord (sp24WordIdx n))) +
       nzVals (sp24NzIdx1 n) * b (sp24DenseIdx1 n (metaWord (sp24WordIdx n)))) =
      intSumRange (fun k => sp24ReconstructDense metaWord nzVals k * b k) (4 * n) +
      intSumRange (fun r => sp24ReconstructDense metaWord nzVals (4 * n + r) * b (4 * n + r)) 4
    rw [ih hPrev]
    congr 1
    have hGrp := sp24_group_dot_eq_dense_masked n
      (sp24DecodeIdx0 (metaWord (sp24WordIdx n)) n)
      (sp24DecodeIdx1 (metaWord (sp24WordIdx n)) n)
      (nzVals (sp24NzIdx0 n)) (nzVals (sp24NzIdx1 n)) b hOrd hBound
    unfold sp24DenseIdx0 sp24DenseIdx1
    rw [hGrp]
    apply intSumRange_congr
    intro r hr
    have hDiv : (4 * n + r) / 4 = n := by omega
    have hMod : (4 * n + r) % 4 = r := by omega
    simp [sp24ReconstructDense, hDiv, hMod]

end Bean.Verified.Sparse24
