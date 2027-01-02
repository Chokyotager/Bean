/-!
# Bean.Verified.ApproxCert — Machine-Checked Rational Interval & Numerical Approximation Certificates

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
only standard Lean core axioms `{propext, Classical.choice, Quot.sound}`).

Formalizes:
  1. Exact rational numbers (`QNum := num : Int, den : Nat, den > 0`) with exact order `qLe`
     and exact arithmetic (`qAdd`, `qSub`, `qMul`, `qNeg`, `qAbs`, `qMin`, `qMax`).
  2. Sound closed rational interval arithmetic (`QInterval := lo ≤ hi`, `qInIv`), proving:
     - `ivAdd_sound`, `ivSub_sound`, `ivNeg_sound`, `ivMul_sound`
     - `evalPolyIv_sound`: exact interval enclosure of arbitrary-degree Horner polynomials
       `evalPolyQ coeffs x` for ALL `x ∈ iv`!
  3. Subdivided global polynomial-error certification (`checkSubdividedPolyBound`):
     proves that for ALL `x ∈ [lo, hi]`, `|evalPolyQ p1 x - evalPolyQ p2 x| ≤ eps`.
  4. Genuine nontrivial global approximation bound certification (`validateApproxCert_sound`):
     combines a machine-checked subdivided polynomial difference bound `eps_poly` with
     an explicit analytic truncation remainder `eps_trunc` (e.g., Taylor Lagrange remainder
     of `exp(x)` on `[-1/2, 1/2]`) via triangle inequality, while explicitly separating
     real-arithmetic approximation error from implementation rounding assumptions (`implRoundingUlp`).
  5. Compositional error propagation theorem (`compose_lipschitz_error_sound`):
     `|g_hat(f_hat(x)) - g(f(x))| ≤ L_g * eps_f + eps_g`.
-/

namespace Bean.Verified.ApproxCert

/-! ### 1. Exact Rationals (`QNum`) with Positive Denominators -/

structure QNum where
  num : Int
  den : Nat
  hPos : den > 0 := by decide
  deriving Repr

def qZero : QNum := ⟨0, 1, by decide⟩
def qOne  : QNum := ⟨1, 1, by decide⟩

def qLe (a b : QNum) : Prop :=
  a.num * Int.ofNat b.den ≤ b.num * Int.ofNat a.den

def qLeBool (a b : QNum) : Bool :=
  decide (a.num * Int.ofNat b.den ≤ b.num * Int.ofNat a.den)

theorem qLeBool_iff (a b : QNum) : qLeBool a b = true ↔ qLe a b := by
  simp [qLeBool, qLe]

def qEq (a b : QNum) : Prop :=
  a.num * Int.ofNat b.den = b.num * Int.ofNat a.den

def qAdd (a b : QNum) : QNum :=
  ⟨a.num * Int.ofNat b.den + b.num * Int.ofNat a.den, a.den * b.den, Nat.mul_pos a.hPos b.hPos⟩

def qNeg (a : QNum) : QNum :=
  ⟨-a.num, a.den, a.hPos⟩

def qSub (a b : QNum) : QNum :=
  qAdd a (qNeg b)

def qMul (a b : QNum) : QNum :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.hPos b.hPos⟩

def qAbs (a : QNum) : QNum :=
  ⟨Int.ofNat a.num.natAbs, a.den, a.hPos⟩

def qMin (a b : QNum) : QNum := if qLeBool a b then a else b
def qMax (a b : QNum) : QNum := if qLeBool a b then b else a

def qMin4 (a b c d : QNum) : QNum := qMin (qMin a b) (qMin c d)
def qMax4 (a b c d : QNum) : QNum := qMax (qMax a b) (qMax c d)

private theorem int_den_pos (a : QNum) : (0 : Int) < Int.ofNat a.den := by
  change (0 : Int) < (a.den : Int)
  have := a.hPos
  omega

private theorem ofNat_mul (m n : Nat) : Int.ofNat (m * n) = Int.ofNat m * Int.ofNat n :=
  Int.natCast_mul m n

theorem qLe_refl (a : QNum) : qLe a a := Int.le_refl _

theorem qLe_trans {a b c : QNum} (h1 : qLe a b) (h2 : qLe b c) : qLe a c := by
  unfold qLe at *
  have ha := int_den_pos a
  have hb := int_den_pos b
  have hc := int_den_pos c
  have m1 : a.num * Int.ofNat b.den * Int.ofNat c.den ≤ b.num * Int.ofNat a.den * Int.ofNat c.den :=
    Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt hc)
  have m2 : b.num * Int.ofNat c.den * Int.ofNat a.den ≤ c.num * Int.ofNat b.den * Int.ofNat a.den :=
    Int.mul_le_mul_of_nonneg_right h2 (Int.le_of_lt ha)
  have hcomb : (a.num * Int.ofNat c.den) * Int.ofNat b.den ≤ (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
    have t1 : a.num * Int.ofNat b.den * Int.ofNat c.den = (a.num * Int.ofNat c.den) * Int.ofNat b.den := by ac_rfl
    have t2 : b.num * Int.ofNat a.den * Int.ofNat c.den = b.num * Int.ofNat c.den * Int.ofNat a.den := by ac_rfl
    have t3 : c.num * Int.ofNat b.den * Int.ofNat a.den = (c.num * Int.ofNat a.den) * Int.ofNat b.den := by ac_rfl
    rw [← t1, ← t3]
    rw [t2] at m1
    exact Int.le_trans m1 m2
  exact Int.le_of_mul_le_mul_right hcomb hb

theorem qLe_total (a b : QNum) : qLe a b ∨ qLe b a := Int.le_total _ _

theorem qMin_le_left (a b : QNum) : qLe (qMin a b) a := by
  unfold qMin
  cases h : qLeBool a b
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hlt : ¬ (a.num * Int.ofNat b.den ≤ b.num * Int.ofNat a.den) := by
      intro hle; have := (qLeBool_iff a b).mpr hle; rw [h] at this; cases this
    unfold qLe; omega
  · simp only [↓reduceIte]; exact qLe_refl a

theorem qMin_le_right (a b : QNum) : qLe (qMin a b) b := by
  unfold qMin
  cases h : qLeBool a b
  · simp only [Bool.false_eq_true, ↓reduceIte]; exact qLe_refl b
  · simp only [↓reduceIte]; exact (qLeBool_iff a b).mp h

theorem qLe_qMax_left (a b : QNum) : qLe a (qMax a b) := by
  unfold qMax
  cases h : qLeBool a b
  · simp only [Bool.false_eq_true, ↓reduceIte]; exact qLe_refl a
  · simp only [↓reduceIte]; exact (qLeBool_iff a b).mp h

theorem qLe_qMax_right (a b : QNum) : qLe b (qMax a b) := by
  unfold qMax
  cases h : qLeBool a b
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hlt : ¬ (a.num * Int.ofNat b.den ≤ b.num * Int.ofNat a.den) := by
      intro hle; have := (qLeBool_iff a b).mpr hle; rw [h] at this; cases this
    unfold qLe; omega
  · simp only [↓reduceIte]; exact qLe_refl b

theorem qAdd_le_qAdd {a1 a2 b1 b2 : QNum} (ha : qLe a1 a2) (hb : qLe b1 b2) :
    qLe (qAdd a1 b1) (qAdd a2 b2) := by
  unfold qLe qAdd at *
  have ha1 := int_den_pos a1; have ha2 := int_den_pos a2
  have hb1 := int_den_pos b1; have hb2 := int_den_pos b2
  simp only [ofNat_mul]
  have m1 : (a1.num * Int.ofNat a2.den) * (Int.ofNat b1.den * Int.ofNat b2.den) ≤
            (a2.num * Int.ofNat a1.den) * (Int.ofNat b1.den * Int.ofNat b2.den) :=
    Int.mul_le_mul_of_nonneg_right ha (Int.mul_nonneg (Int.le_of_lt hb1) (Int.le_of_lt hb2))
  have m2 : (b1.num * Int.ofNat b2.den) * (Int.ofNat a1.den * Int.ofNat a2.den) ≤
            (b2.num * Int.ofNat b1.den) * (Int.ofNat a1.den * Int.ofNat a2.den) :=
    Int.mul_le_mul_of_nonneg_right hb (Int.mul_nonneg (Int.le_of_lt ha1) (Int.le_of_lt ha2))
  have hsum := Int.add_le_add m1 m2
  have eL : (a1.num * Int.ofNat b1.den + b1.num * Int.ofNat a1.den) * (Int.ofNat a2.den * Int.ofNat b2.den) =
      (a1.num * Int.ofNat a2.den) * (Int.ofNat b1.den * Int.ofNat b2.den) +
      (b1.num * Int.ofNat b2.den) * (Int.ofNat a1.den * Int.ofNat a2.den) := by
    rw [Int.add_mul]; congr 1 <;> ac_rfl
  have eR : (a2.num * Int.ofNat b2.den + b2.num * Int.ofNat a2.den) * (Int.ofNat a1.den * Int.ofNat b1.den) =
      (a2.num * Int.ofNat a1.den) * (Int.ofNat b1.den * Int.ofNat b2.den) +
      (b2.num * Int.ofNat b1.den) * (Int.ofNat a1.den * Int.ofNat a2.den) := by
    rw [Int.add_mul]; congr 1 <;> ac_rfl
  rw [eL, eR]
  exact hsum

theorem qNeg_le_qNeg {a b : QNum} (h : qLe a b) : qLe (qNeg b) (qNeg a) := by
  unfold qLe qNeg at *
  simp only [Int.neg_mul]
  omega

theorem qMul_le_of_nonneg_right {a b c : QNum} (hab : qLe a b) (hc : qLe qZero c) :
    qLe (qMul a c) (qMul b c) := by
  unfold qLe qMul qZero at *
  have hc0 : 0 ≤ c.num := by simp at hc; omega
  have hcd : 0 ≤ Int.ofNat c.den := Int.le_of_lt (int_den_pos c)
  simp only [ofNat_mul]
  have m := Int.mul_le_mul_of_nonneg_right hab (Int.mul_nonneg hc0 hcd)
  have eL : a.num * c.num * (Int.ofNat b.den * Int.ofNat c.den) = (a.num * Int.ofNat b.den) * (c.num * Int.ofNat c.den) := by ac_rfl
  have eR : b.num * c.num * (Int.ofNat a.den * Int.ofNat c.den) = (b.num * Int.ofNat a.den) * (c.num * Int.ofNat c.den) := by ac_rfl
  rw [eL, eR]; exact m

theorem qMul_le_of_nonpos_right {a b c : QNum} (hab : qLe a b) (hc : qLe c qZero) :
    qLe (qMul b c) (qMul a c) := by
  unfold qLe qMul qZero at *
  have hc0 : 0 ≤ -c.num := by simp at hc; omega
  have hcd : 0 ≤ Int.ofNat c.den := Int.le_of_lt (int_den_pos c)
  simp only [ofNat_mul]
  have m := Int.mul_le_mul_of_nonneg_right hab (Int.mul_nonneg hc0 hcd)
  have eL : (a.num * Int.ofNat b.den) * (-c.num * Int.ofNat c.den) = -(a.num * c.num * (Int.ofNat b.den * Int.ofNat c.den)) := by
    rw [Int.neg_mul, Int.mul_neg]; congr 1; ac_rfl
  have eR : (b.num * Int.ofNat a.den) * (-c.num * Int.ofNat c.den) = -(b.num * c.num * (Int.ofNat a.den * Int.ofNat c.den)) := by
    rw [Int.neg_mul, Int.mul_neg]; congr 1; ac_rfl
  rw [eL, eR] at m
  omega

theorem qMul_comm_le (a b : QNum) : qLe (qMul a b) (qMul b a) := by
  unfold qLe qMul
  have h : a.num * b.num * Int.ofNat (b.den * a.den) = b.num * a.num * Int.ofNat (a.den * b.den) := by
    simp only [ofNat_mul]; ac_rfl
  rw [h]; exact Int.le_refl _

/-! ### 2. Sound Closed Rational Interval Arithmetic -/

structure QInterval where
  lo : QNum
  hi : QNum
  deriving Repr

def qInIv (x : QNum) (iv : QInterval) : Prop :=
  qLe iv.lo x ∧ qLe x iv.hi

def ivPoint (c : QNum) : QInterval := ⟨c, c⟩

def ivAdd (a b : QInterval) : QInterval := ⟨qAdd a.lo b.lo, qAdd a.hi b.hi⟩

def ivNeg (a : QInterval) : QInterval := ⟨qNeg a.hi, qNeg a.lo⟩

def ivSub (a b : QInterval) : QInterval := ivAdd a (ivNeg b)

def ivMul (a b : QInterval) : QInterval :=
  let p1 := qMul a.lo b.lo
  let p2 := qMul a.lo b.hi
  let p3 := qMul a.hi b.lo
  let p4 := qMul a.hi b.hi
  ⟨qMin4 p1 p2 p3 p4, qMax4 p1 p2 p3 p4⟩

theorem ivPoint_sound (c : QNum) : qInIv c (ivPoint c) :=
  ⟨qLe_refl c, qLe_refl c⟩

theorem ivAdd_sound {x y : QNum} {a b : QInterval} (hx : qInIv x a) (hy : qInIv y b) :
    qInIv (qAdd x y) (ivAdd a b) :=
  ⟨qAdd_le_qAdd hx.1 hy.1, qAdd_le_qAdd hx.2 hy.2⟩

theorem ivNeg_sound {x : QNum} {a : QInterval} (hx : qInIv x a) :
    qInIv (qNeg x) (ivNeg a) :=
  ⟨qNeg_le_qNeg hx.2, qNeg_le_qNeg hx.1⟩

theorem ivSub_sound {x y : QNum} {a b : QInterval} (hx : qInIv x a) (hy : qInIv y b) :
    qInIv (qSub x y) (ivSub a b) :=
  ivAdd_sound hx (ivNeg_sound hy)

private theorem qMin4_le_1 (a b c d : QNum) : qLe (qMin4 a b c d) a :=
  qLe_trans (qMin_le_left _ _) (qMin_le_left _ _)
private theorem qMin4_le_2 (a b c d : QNum) : qLe (qMin4 a b c d) b :=
  qLe_trans (qMin_le_left _ _) (qMin_le_right _ _)
private theorem qMin4_le_3 (a b c d : QNum) : qLe (qMin4 a b c d) c :=
  qLe_trans (qMin_le_right _ _) (qMin_le_left _ _)
private theorem qMin4_le_4 (a b c d : QNum) : qLe (qMin4 a b c d) d :=
  qLe_trans (qMin_le_right _ _) (qMin_le_right _ _)

private theorem qLe_qMax4_1 (a b c d : QNum) : qLe a (qMax4 a b c d) :=
  qLe_trans (qLe_qMax_left _ _) (qLe_qMax_left _ _)
private theorem qLe_qMax4_2 (a b c d : QNum) : qLe b (qMax4 a b c d) :=
  qLe_trans (qLe_qMax_right _ _) (qLe_qMax_left _ _)
private theorem qLe_qMax4_3 (a b c d : QNum) : qLe c (qMax4 a b c d) :=
  qLe_trans (qLe_qMax_left _ _) (qLe_qMax_right _ _)
private theorem qLe_qMax4_4 (a b c d : QNum) : qLe d (qMax4 a b c d) :=
  qLe_trans (qLe_qMax_right _ _) (qLe_qMax_right _ _)

private theorem qMul_between_ends {x y lo hi : QNum} (hx1 : qLe lo x) (hx2 : qLe x hi) :
    (qLe (qMul lo y) (qMul x y) ∧ qLe (qMul x y) (qMul hi y)) ∨
    (qLe (qMul hi y) (qMul x y) ∧ qLe (qMul x y) (qMul lo y)) := by
  rcases qLe_total qZero y with hy | hy
  · exact Or.inl ⟨qMul_le_of_nonneg_right hx1 hy, qMul_le_of_nonneg_right hx2 hy⟩
  · exact Or.inr ⟨qMul_le_of_nonpos_right hx2 hy, qMul_le_of_nonpos_right hx1 hy⟩

private theorem qMul_between_ends_right {x y lo hi : QNum} (hy1 : qLe lo y) (hy2 : qLe y hi) :
    (qLe (qMul x lo) (qMul x y) ∧ qLe (qMul x y) (qMul x hi)) ∨
    (qLe (qMul x hi) (qMul x y) ∧ qLe (qMul x y) (qMul x lo)) := by
  rcases qMul_between_ends (y := x) hy1 hy2 with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · exact Or.inl ⟨qLe_trans (qMul_comm_le _ _) (qLe_trans h1 (qMul_comm_le _ _)),
                  qLe_trans (qMul_comm_le _ _) (qLe_trans h2 (qMul_comm_le _ _))⟩
  · exact Or.inr ⟨qLe_trans (qMul_comm_le _ _) (qLe_trans h1 (qMul_comm_le _ _)),
                  qLe_trans (qMul_comm_le _ _) (qLe_trans h2 (qMul_comm_le _ _))⟩

theorem ivMul_sound {x y : QNum} {a b : QInterval} (hx : qInIv x a) (hy : qInIv y b) :
    qInIv (qMul x y) (ivMul a b) := by
  unfold qInIv ivMul
  rcases qMul_between_ends (y := y) hx.1 hx.2 with ⟨hLo, hHi⟩ | ⟨hLo, hHi⟩
  · rcases qMul_between_ends_right (x := a.lo) hy.1 hy.2 with ⟨h1, _⟩ | ⟨h1, _⟩
    · rcases qMul_between_ends_right (x := a.hi) hy.1 hy.2 with ⟨_, h2⟩ | ⟨_, h2⟩
      · exact ⟨qLe_trans (qMin4_le_1 _ _ _ _) (qLe_trans h1 hLo), qLe_trans hHi (qLe_trans h2 (qLe_qMax4_4 _ _ _ _))⟩
      · exact ⟨qLe_trans (qMin4_le_1 _ _ _ _) (qLe_trans h1 hLo), qLe_trans hHi (qLe_trans h2 (qLe_qMax4_3 _ _ _ _))⟩
    · rcases qMul_between_ends_right (x := a.hi) hy.1 hy.2 with ⟨_, h2⟩ | ⟨_, h2⟩
      · exact ⟨qLe_trans (qMin4_le_2 _ _ _ _) (qLe_trans h1 hLo), qLe_trans hHi (qLe_trans h2 (qLe_qMax4_4 _ _ _ _))⟩
      · exact ⟨qLe_trans (qMin4_le_2 _ _ _ _) (qLe_trans h1 hLo), qLe_trans hHi (qLe_trans h2 (qLe_qMax4_3 _ _ _ _))⟩
  · rcases qMul_between_ends_right (x := a.hi) hy.1 hy.2 with ⟨h1, _⟩ | ⟨h1, _⟩
    · rcases qMul_between_ends_right (x := a.lo) hy.1 hy.2 with ⟨_, h2⟩ | ⟨_, h2⟩
      · exact ⟨qLe_trans (qMin4_le_3 _ _ _ _) (qLe_trans h1 hLo), qLe_trans hHi (qLe_trans h2 (qLe_qMax4_2 _ _ _ _))⟩
      · exact ⟨qLe_trans (qMin4_le_3 _ _ _ _) (qLe_trans h1 hLo), qLe_trans hHi (qLe_trans h2 (qLe_qMax4_1 _ _ _ _))⟩
    · rcases qMul_between_ends_right (x := a.lo) hy.1 hy.2 with ⟨_, h2⟩ | ⟨_, h2⟩
      · exact ⟨qLe_trans (qMin4_le_4 _ _ _ _) (qLe_trans h1 hLo), qLe_trans hHi (qLe_trans h2 (qLe_qMax4_2 _ _ _ _))⟩
      · exact ⟨qLe_trans (qMin4_le_4 _ _ _ _) (qLe_trans h1 hLo), qLe_trans hHi (qLe_trans h2 (qLe_qMax4_1 _ _ _ _))⟩

/-! ### 3. Arbitrary-Degree Polynomial Evaluation & Sound Interval Enclosure -/

/-- Exact Horner evaluation: `coeffs = [c_0, c_1, ..., c_d]` evaluates `c_0 + x*(c_1 + x*(...))`. -/
def evalPolyQ : List QNum → QNum → QNum
  | [], _ => qZero
  | c :: cs, x => qAdd c (qMul x (evalPolyQ cs x))

/-- Sound interval enclosure for `evalPolyQ coeffs x` over `x ∈ iv`. -/
def evalPolyIv : List QNum → QInterval → QInterval
  | [], _ => ivPoint qZero
  | c :: cs, iv => ivAdd (ivPoint c) (ivMul iv (evalPolyIv cs iv))

theorem evalPolyIv_sound (coeffs : List QNum) {x : QNum} {iv : QInterval} (hx : qInIv x iv) :
    qInIv (evalPolyQ coeffs x) (evalPolyIv coeffs iv) := by
  induction coeffs with
  | nil => exact ivPoint_sound qZero
  | cons c cs ih => exact ivAdd_sound (ivPoint_sound c) (ivMul_sound hx ih)

/-! ### 4. Rational Equality Compatibility & Polynomial Difference Cancellation -/

theorem qEq_refl (a : QNum) : qEq a a := rfl

theorem qEq_symm {a b : QNum} (h : qEq a b) : qEq b a := h.symm

theorem qEq_trans {a b c : QNum} (h1 : qEq a b) (h2 : qEq b c) : qEq a c := by
  unfold qEq at *
  have ha := int_den_pos a; have hb := int_den_pos b
  have m1 : a.num * Int.ofNat b.den * Int.ofNat c.den = b.num * Int.ofNat a.den * Int.ofNat c.den :=
    congrArg (· * Int.ofNat c.den) h1
  have m2 : b.num * Int.ofNat c.den * Int.ofNat a.den = c.num * Int.ofNat b.den * Int.ofNat a.den :=
    congrArg (· * Int.ofNat a.den) h2
  have hcomb : (a.num * Int.ofNat c.den) * Int.ofNat b.den = (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
    have t1 : a.num * Int.ofNat b.den * Int.ofNat c.den = (a.num * Int.ofNat c.den) * Int.ofNat b.den := by ac_rfl
    have t2 : b.num * Int.ofNat a.den * Int.ofNat c.den = b.num * Int.ofNat c.den * Int.ofNat a.den := by ac_rfl
    have t3 : c.num * Int.ofNat b.den * Int.ofNat a.den = (c.num * Int.ofNat a.den) * Int.ofNat b.den := by ac_rfl
    rw [← t1, ← t3]; rw [t2] at m1; exact m1.trans m2
  have hbne : Int.ofNat b.den ≠ 0 := Int.ne_of_gt hb
  exact Int.eq_of_mul_eq_mul_right hbne hcomb

theorem qLe_of_qEq_left {a b c : QNum} (hab : qEq a b) (hbc : qLe b c) : qLe a c := by
  unfold qEq qLe at *
  have ha := int_den_pos a; have hb := int_den_pos b
  have m2 : b.num * Int.ofNat c.den * Int.ofNat a.den ≤ c.num * Int.ofNat b.den * Int.ofNat a.den :=
    Int.mul_le_mul_of_nonneg_right hbc (Int.le_of_lt ha)
  have hcomb : (a.num * Int.ofNat c.den) * Int.ofNat b.den ≤ (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
    have t1 : (a.num * Int.ofNat c.den) * Int.ofNat b.den = (a.num * Int.ofNat b.den) * Int.ofNat c.den := by ac_rfl
    have t2 : b.num * Int.ofNat c.den * Int.ofNat a.den = (b.num * Int.ofNat a.den) * Int.ofNat c.den := by ac_rfl
    have t3 : c.num * Int.ofNat b.den * Int.ofNat a.den = (c.num * Int.ofNat a.den) * Int.ofNat b.den := by ac_rfl
    rw [t1, hab, ← t2, ← t3]; exact m2
  exact Int.le_of_mul_le_mul_right hcomb hb

theorem qLe_of_qEq_right {a b c : QNum} (hbc : qEq b c) (hab : qLe a b) : qLe a c := by
  have h1 : qLe b c := by unfold qEq qLe at *; omega
  exact qLe_trans hab h1

theorem qInIv_of_qEq {x y : QNum} {iv : QInterval} (hxy : qEq x y) (hy : qInIv y iv) : qInIv x iv :=
  ⟨qLe_of_qEq_right (qEq_symm hxy) hy.1, qLe_of_qEq_left hxy hy.2⟩

theorem qAdd_congr {a1 a2 b1 b2 : QNum} (ha : qEq a1 a2) (hb : qEq b1 b2) :
    qEq (qAdd a1 b1) (qAdd a2 b2) := by
  unfold qEq qAdd at *
  simp only [ofNat_mul]
  have eL : (a1.num * Int.ofNat b1.den + b1.num * Int.ofNat a1.den) * (Int.ofNat a2.den * Int.ofNat b2.den) =
      (a1.num * Int.ofNat a2.den) * (Int.ofNat b1.den * Int.ofNat b2.den) +
      (b1.num * Int.ofNat b2.den) * (Int.ofNat a1.den * Int.ofNat a2.den) := by
    rw [Int.add_mul]; congr 1 <;> ac_rfl
  have eR : (a2.num * Int.ofNat b2.den + b2.num * Int.ofNat a2.den) * (Int.ofNat a1.den * Int.ofNat b1.den) =
      (a2.num * Int.ofNat a1.den) * (Int.ofNat b1.den * Int.ofNat b2.den) +
      (b2.num * Int.ofNat b1.den) * (Int.ofNat a1.den * Int.ofNat a2.den) := by
    rw [Int.add_mul]; congr 1 <;> ac_rfl
  rw [eL, eR, ha, hb]

theorem qMul_congr {a1 a2 b1 b2 : QNum} (ha : qEq a1 a2) (hb : qEq b1 b2) :
    qEq (qMul a1 b1) (qMul a2 b2) := by
  unfold qEq qMul at *
  simp only [ofNat_mul]
  have eL : a1.num * b1.num * (Int.ofNat a2.den * Int.ofNat b2.den) =
      (a1.num * Int.ofNat a2.den) * (b1.num * Int.ofNat b2.den) := by ac_rfl
  have eR : a2.num * b2.num * (Int.ofNat a1.den * Int.ofNat b1.den) =
      (a2.num * Int.ofNat a1.den) * (b2.num * Int.ofNat b1.den) := by ac_rfl
  rw [eL, eR, ha, hb]

theorem qNeg_congr {a b : QNum} (h : qEq a b) : qEq (qNeg a) (qNeg b) := by
  unfold qEq qNeg at *
  simp only [Int.neg_mul]; exact congrArg (- ·) h

theorem qSub_congr {a1 a2 b1 b2 : QNum} (ha : qEq a1 a2) (hb : qEq b1 b2) :
    qEq (qSub a1 b1) (qSub a2 b2) :=
  qAdd_congr ha (qNeg_congr hb)

private theorem qSub_zero_right (a : QNum) : qEq a (qSub a qZero) := by
  unfold qEq qSub qAdd qNeg qZero
  simp

private theorem qSub_zero_left (b : QNum) : qEq (qNeg b) (qSub qZero b) := by
  unfold qEq qSub qAdd qNeg qZero
  simp

private theorem qHorner_sub_step (a b x u v : QNum) :
    qEq (qAdd (qSub a b) (qMul x (qSub u v)))
        (qSub (qAdd a (qMul x u)) (qAdd b (qMul x v))) := by
  unfold qEq qSub qAdd qNeg qMul
  simp only [ofNat_mul, Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg, Int.neg_add]
  have t1 : a.num * Int.ofNat b.den * (Int.ofNat x.den * (Int.ofNat u.den * Int.ofNat v.den)) *
            (Int.ofNat a.den * (Int.ofNat x.den * Int.ofNat u.den) * (Int.ofNat b.den * (Int.ofNat x.den * Int.ofNat v.den))) =
            a.num * (Int.ofNat x.den * Int.ofNat u.den) * (Int.ofNat b.den * (Int.ofNat x.den * Int.ofNat v.den)) *
            (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat x.den * (Int.ofNat u.den * Int.ofNat v.den))) := by ac_rfl
  have t2 : b.num * Int.ofNat a.den * (Int.ofNat x.den * (Int.ofNat u.den * Int.ofNat v.den)) *
            (Int.ofNat a.den * (Int.ofNat x.den * Int.ofNat u.den) * (Int.ofNat b.den * (Int.ofNat x.den * Int.ofNat v.den))) =
            b.num * (Int.ofNat x.den * Int.ofNat v.den) * (Int.ofNat a.den * (Int.ofNat x.den * Int.ofNat u.den)) *
            (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat x.den * (Int.ofNat u.den * Int.ofNat v.den))) := by ac_rfl
  have t3 : x.num * (u.num * Int.ofNat v.den) * (Int.ofNat a.den * Int.ofNat b.den) *
            (Int.ofNat a.den * (Int.ofNat x.den * Int.ofNat u.den) * (Int.ofNat b.den * (Int.ofNat x.den * Int.ofNat v.den))) =
            x.num * u.num * Int.ofNat a.den * (Int.ofNat b.den * (Int.ofNat x.den * Int.ofNat v.den)) *
            (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat x.den * (Int.ofNat u.den * Int.ofNat v.den))) := by ac_rfl
  have t4 : x.num * (v.num * Int.ofNat u.den) * (Int.ofNat a.den * Int.ofNat b.den) *
            (Int.ofNat a.den * (Int.ofNat x.den * Int.ofNat u.den) * (Int.ofNat b.den * (Int.ofNat x.den * Int.ofNat v.den))) =
            x.num * v.num * Int.ofNat b.den * (Int.ofNat a.den * (Int.ofNat x.den * Int.ofNat u.den)) *
            (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat x.den * (Int.ofNat u.den * Int.ofNat v.den))) := by ac_rfl
  rw [t1, t2, t3, t4]
  ac_rfl

/-- Coefficient-wise polynomial subtraction (eliminates interval dependency blow-up).
    Pure structural recursion on the first list so `by decide` reduces in the kernel. -/
def polySubCoeffs : List QNum → List QNum → List QNum
  | [], p2 => p2.map qNeg
  | a :: as, [] => a :: as
  | a :: as, b :: bs => qSub a b :: polySubCoeffs as bs

private theorem evalPolyQ_map_qNeg (p : List QNum) (x : QNum) :
    qEq (evalPolyQ (p.map qNeg) x) (qSub qZero (evalPolyQ p x)) := by
  induction p with
  | nil =>
    simp only [List.map, evalPolyQ]
    exact qSub_zero_right qZero
  | cons b bs ih =>
    simp only [List.map, evalPolyQ]
    have h1 : qEq (qAdd (qNeg b) (qMul x (evalPolyQ (bs.map qNeg) x)))
                  (qAdd (qSub qZero b) (qMul x (qSub qZero (evalPolyQ bs x)))) :=
      qAdd_congr (qSub_zero_left b) (qMul_congr (qEq_refl x) ih)
    have h2 := qHorner_sub_step qZero b x qZero (evalPolyQ bs x)
    have h0 : qEq (qAdd qZero (qMul x qZero)) qZero := by
      unfold qEq qAdd qMul qZero; simp
    exact qEq_trans h1 (qEq_trans h2 (qSub_congr h0 (qEq_refl _)))

theorem evalPolyQ_polySubCoeffs (p1 p2 : List QNum) (x : QNum) :
    qEq (evalPolyQ (polySubCoeffs p1 p2) x) (qSub (evalPolyQ p1 x) (evalPolyQ p2 x)) := by
  induction p1 generalizing p2 with
  | nil =>
    simp only [polySubCoeffs, evalPolyQ]
    exact evalPolyQ_map_qNeg p2 x
  | cons a as ih1 =>
    cases p2 with
    | nil =>
      simp only [polySubCoeffs, evalPolyQ]
      exact qSub_zero_right (qAdd a (qMul x (evalPolyQ as x)))
    | cons b bs =>
      simp only [polySubCoeffs, evalPolyQ]
      have h1 : qEq (qAdd (qSub a b) (qMul x (evalPolyQ (polySubCoeffs as bs) x)))
                    (qAdd (qSub a b) (qMul x (qSub (evalPolyQ as x) (evalPolyQ bs x)))) :=
        qAdd_congr (qEq_refl _) (qMul_congr (qEq_refl x) (ih1 bs))
      exact qEq_trans h1 (qHorner_sub_step a b x (evalPolyQ as x) (evalPolyQ bs x))

/-! ### 5. Subdivided Global Domain Partition & Polynomial Error Certification -/

/-- Exact rational absolute-value bound: `|v| ≤ eps` expressed as `-eps ≤ v ∧ v ≤ eps`. -/
def qAbsLe (v eps : QNum) : Prop :=
  qLe (qNeg eps) v ∧ qLe v eps

/-- Boolean check that every point in `iv` satisfies `|v| ≤ eps`. -/
def ivAbsLeBool (iv : QInterval) (eps : QNum) : Bool :=
  qLeBool (qNeg eps) iv.lo && qLeBool iv.hi eps

theorem ivAbsLeBool_sound {v : QNum} {iv : QInterval} {eps : QNum}
    (hv : qInIv v iv) (h : ivAbsLeBool iv eps = true) : qAbsLe v eps := by
  simp only [ivAbsLeBool, Bool.and_eq_true, qLeBool_iff] at h
  exact ⟨qLe_trans h.1 hv.1, qLe_trans hv.2 h.2⟩

/-- Check that a non-empty list of subintervals `subs` forms a contiguous covering of `[cur, target]`
    with `iv.lo ≤ cur`, `iv.lo ≤ iv.hi`, and `target ≤ last.hi`. Pure structural recursion (`decide`-friendly). -/
def checkCoverNonEmpty : QNum → List QInterval → QNum → Bool
  | _, [], _ => false
  | cur, [iv], target =>
      qLeBool iv.lo cur && qLeBool iv.lo iv.hi && qLeBool target iv.hi
  | cur, iv :: rest, target =>
      qLeBool iv.lo cur && qLeBool iv.lo iv.hi && checkCoverNonEmpty iv.hi rest target

theorem checkCoverNonEmpty_mem (x : QNum) :
    ∀ (subs : List QInterval) (cur target : QNum),
      checkCoverNonEmpty cur subs target = true →
      qLe cur x → qLe x target →
      ∃ iv ∈ subs, qInIv x iv
  | [], _, _, h, _, _ => by simp [checkCoverNonEmpty] at h
  | [iv], cur, target, h, hcx, hxt => by
    simp only [checkCoverNonEmpty, Bool.and_eq_true, qLeBool_iff] at h
    exact ⟨iv, List.mem_cons_self, ⟨qLe_trans h.1.1 hcx, qLe_trans hxt h.2⟩⟩
  | iv :: iv2 :: rest, cur, target, h, hcx, hxt => by
    simp only [checkCoverNonEmpty, Bool.and_eq_true, qLeBool_iff] at h
    rcases qLe_total x iv.hi with hle | hge
    · exact ⟨iv, List.mem_cons_self, ⟨qLe_trans h.1.1 hcx, hle⟩⟩
    · have ⟨iv', hmem, hin⟩ :=
        checkCoverNonEmpty_mem x (iv2 :: rest) iv.hi target h.2 hge hxt
      exact ⟨iv', List.mem_cons_of_mem iv hmem, hin⟩

/-- Check that `evalPolyIv pDiff iv` is bounded by `[-eps, eps]` on every subinterval in `subs`. -/
def checkAllSubsPolyBound (pDiff : List QNum) (subs : List QInterval) (eps : QNum) : Bool :=
  subs.all (fun iv => ivAbsLeBool (evalPolyIv pDiff iv) eps)

/-- Master decidable checker for global polynomial-difference error bound over `[lo, hi]`. -/
def checkSubdividedPolyDiffBound (pApprox pRef : List QNum) (subs : List QInterval)
    (lo hi eps : QNum) : Bool :=
  checkCoverNonEmpty lo subs hi &&
  checkAllSubsPolyBound (polySubCoeffs pApprox pRef) subs eps

theorem checkSubdividedPolyDiffBound_sound (pApprox pRef : List QNum) (subs : List QInterval)
    (lo hi eps : QNum)
    (h : checkSubdividedPolyDiffBound pApprox pRef subs lo hi eps = true) :
    ∀ x : QNum, qLe lo x → qLe x hi →
      qAbsLe (qSub (evalPolyQ pApprox x) (evalPolyQ pRef x)) eps := by
  intro x hlo hhi
  simp only [checkSubdividedPolyDiffBound, Bool.and_eq_true] at h
  have ⟨iv, hmem, hxIv⟩ := checkCoverNonEmpty_mem x subs lo hi h.1 hlo hhi
  have hAll : ∀ s ∈ subs, ivAbsLeBool (evalPolyIv (polySubCoeffs pApprox pRef) s) eps = true := by
    simpa [checkAllSubsPolyBound, List.all_eq_true] using h.2
  have hIvB := hAll iv hmem
  have hDiffIn : qInIv (evalPolyQ (polySubCoeffs pApprox pRef) x) (evalPolyIv (polySubCoeffs pApprox pRef) iv) :=
    evalPolyIv_sound (polySubCoeffs pApprox pRef) hxIv
  have hSubIn : qInIv (qSub (evalPolyQ pApprox x) (evalPolyQ pRef x)) (evalPolyIv (polySubCoeffs pApprox pRef) iv) :=
    qInIv_of_qEq (qEq_symm (evalPolyQ_polySubCoeffs pApprox pRef x)) hDiffIn
  exact ivAbsLeBool_sound hSubIn hIvB

/-! ### 6. First-Class Numerical Approximation Certificate & Soundness -/

/-- Explicit certificate structure separating real-arithmetic polynomial approximation error
    from analytic truncation remainder and finite-precision implementation rounding assumptions. -/
structure ApproxCertSpec where
  domainLo : QNum
  domainHi : QNum
  pApprox : List QNum
  pRefTaylor : List QNum
  subintervals : List QInterval
  epsPoly : QNum
  epsTrunc : QNum
  totalEps : QNum
  implRoundingUlp : Nat
  deriving Repr

/-- Decidable certificate validator: checks domain validity, non-negative tolerances,
    machine-checked subdivided polynomial difference bound `epsPoly`, and total bound
    `epsPoly + epsTrunc ≤ totalEps`. -/
def validateApproxCert (cert : ApproxCertSpec) : Bool :=
  qLeBool cert.domainLo cert.domainHi &&
  qLeBool qZero cert.epsPoly &&
  qLeBool qZero cert.epsTrunc &&
  qLeBool (qAdd cert.epsPoly cert.epsTrunc) cert.totalEps &&
  checkSubdividedPolyDiffBound cert.pApprox cert.pRefTaylor cert.subintervals
    cert.domainLo cert.domainHi cert.epsPoly

/-- Triangle inequality for exact rational `qAbsLe`. -/
theorem qAbsLe_triangle {a b c eps1 eps2 : QNum}
    (h1 : qAbsLe (qSub a b) eps1) (h2 : qAbsLe (qSub b c) eps2) :
    qAbsLe (qSub a c) (qAdd eps1 eps2) := by
  have hsumEq : qEq (qSub a c) (qAdd (qSub a b) (qSub b c)) := by
    unfold qEq qSub qAdd qNeg
    simp only [ofNat_mul, Int.add_mul, Int.neg_mul]
    have c1 : a.num * Int.ofNat c.den * (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat b.den * Int.ofNat c.den)) =
              a.num * Int.ofNat b.den * (Int.ofNat b.den * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat c.den) := by ac_rfl
    have c2 : c.num * Int.ofNat a.den * (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat b.den * Int.ofNat c.den)) =
              c.num * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat c.den) := by ac_rfl
    have c3 : b.num * Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat c.den) =
              b.num * Int.ofNat c.den * (Int.ofNat a.den * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat c.den) := by ac_rfl
    rw [c1, c2, c3]
    omega
  have hNegAdd : qEq (qNeg (qAdd eps1 eps2)) (qAdd (qNeg eps1) (qNeg eps2)) := by
    unfold qEq qNeg qAdd
    simp only [Int.neg_add, Int.neg_mul]
  have hLo : qLe (qAdd (qNeg eps1) (qNeg eps2)) (qAdd (qSub a b) (qSub b c)) :=
    qAdd_le_qAdd h1.1 h2.1
  have hHi : qLe (qAdd (qSub a b) (qSub b c)) (qAdd eps1 eps2) :=
    qAdd_le_qAdd h1.2 h2.2
  exact ⟨qLe_of_qEq_left hNegAdd (qLe_of_qEq_right (qEq_symm hsumEq) hLo),
         qLe_of_qEq_left hsumEq hHi⟩

/-- Master soundness theorem for `validateApproxCert`:
    Given any true mathematical target function `fTrue : QNum → QNum` whose Taylor polynomial
    `pRefTaylor` has truncation remainder bounded by `epsTrunc` on `[domainLo, domainHi]`,
    a passing `validateApproxCert` proves `|evalPolyQ pApprox x - fTrue x| ≤ totalEps`
    for EVERY `x ∈ [domainLo, domainHi]` in exact arithmetic.
    Implementation rounding (`implRoundingUlp`) is carried explicitly and NEVER conflated
    with real-arithmetic error. -/
theorem validateApproxCert_sound (cert : ApproxCertSpec) (fTrue : QNum → QNum)
    (hCert : validateApproxCert cert = true)
    (hTrunc : ∀ x : QNum, qLe cert.domainLo x → qLe x cert.domainHi →
      qAbsLe (qSub (evalPolyQ cert.pRefTaylor x) (fTrue x)) cert.epsTrunc) :
    ∀ x : QNum, qLe cert.domainLo x → qLe x cert.domainHi →
      qAbsLe (qSub (evalPolyQ cert.pApprox x) (fTrue x)) cert.totalEps := by
  simp only [validateApproxCert, Bool.and_eq_true, qLeBool_iff] at hCert
  intro x hlo hhi
  have hPoly := checkSubdividedPolyDiffBound_sound
    cert.pApprox cert.pRefTaylor cert.subintervals cert.domainLo cert.domainHi cert.epsPoly
    hCert.2 x hlo hhi
  have hTr := hTrunc x hlo hhi
  have hTri := qAbsLe_triangle hPoly hTr
  exact ⟨qLe_trans (qNeg_le_qNeg hCert.1.2) hTri.1, qLe_trans hTri.2 hCert.1.2⟩

/-! ### 7. Compositional Error Propagation Theorem -/

/-- Soundness of Lipschitz error composition:
    If `|fHat(x) - f(x)| ≤ eps_f`, `g` is `L`-Lipschitz (`|g(y) - g(z)| ≤ L * |y - z|` instantiated
    at `y = fHat(x), z = f(x)`), and `|gHat(fHat(x)) - g(fHat(x))| ≤ eps_g`,
    then `|gHat(fHat(x)) - g(f(x))| ≤ L * eps_f + eps_g`. -/
theorem compose_lipschitz_error_sound
    {gHat_y g_y g_fx L eps_f eps_g : QNum}
    (hOuter : qAbsLe (qSub gHat_y g_y) eps_g)
    (hLip : qAbsLe (qSub g_y g_fx) (qMul L eps_f)) :
    qAbsLe (qSub gHat_y g_fx) (qAdd (qMul L eps_f) eps_g) := by
  have hTri := qAbsLe_triangle hOuter hLip
  have hComm : qEq (qAdd eps_g (qMul L eps_f)) (qAdd (qMul L eps_f) eps_g) := by
    unfold qEq qAdd
    simp only [ofNat_mul]
    rw [Int.add_mul, Int.add_mul]
    have c1 : eps_g.num * Int.ofNat (qMul L eps_f).den * (Int.ofNat (qMul L eps_f).den * Int.ofNat eps_g.den) =
              eps_g.num * Int.ofNat (qMul L eps_f).den * (Int.ofNat eps_g.den * Int.ofNat (qMul L eps_f).den) := by ac_rfl
    have c2 : (qMul L eps_f).num * Int.ofNat eps_g.den * (Int.ofNat (qMul L eps_f).den * Int.ofNat eps_g.den) =
              (qMul L eps_f).num * Int.ofNat eps_g.den * (Int.ofNat eps_g.den * Int.ofNat (qMul L eps_f).den) := by ac_rfl
    rw [c1, c2, Int.add_comm]
  exact ⟨qLe_of_qEq_left (qNeg_congr (qEq_symm hComm)) hTri.1,
         qLe_of_qEq_right hComm hTri.2⟩

end Bean.Verified.ApproxCert
