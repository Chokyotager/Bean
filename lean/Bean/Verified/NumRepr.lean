import Bean.Verified.Val

/-!
# Bean.Verified.NumRepr — Machine-Checked Composable Numerical Representation & Packing Contracts

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
only standard Lean core axioms `{propext, Classical.choice, Quot.sound}`).

Formalizes:
  1. Arbitrary bit-width packed field extraction/insertion round-trip & storage layout
     validity (`packSlot_unpackSlot_roundtrip`, `packedWordCount_ge`,
     `checkStorageLayout_sound`).
  2. Direct arithmetic on encoded groupwise-affine integer codes (`affineDirectDot_eq_decoded`).
  3. Direct arithmetic on sign-logarithmic encoded codes (`logMul_sound`).
  4. Exact additive decomposition for residual + sparse outlier representations
     (`residualOutlierDot_eq_sum`).
-/

namespace Bean.Verified.NumRepr

/-! ### 1. Arbitrary Bit-Width Packed Storage & Tail-Safe Layout Contracts -/

/-- Exact number of packed words needed to hold `n` elements when each word packs `epw` slots. -/
def packedWordCount (n epw : Nat) : Nat :=
  if epw == 0 then 0 else (n + epw - 1) / epw

theorem packedWordCount_covers (n epw : Nat) (h : epw > 0) :
    packedWordCount n epw * epw ≥ n := by
  unfold packedWordCount
  have hne : (epw == 0) = false := by
    cases epw with
    | zero => exact absurd h (Nat.lt_irrefl 0)
    | succ _ => rfl
  simp only [hne, Bool.false_eq_true, ↓reduceIte]
  have hdiv := Nat.div_add_mod (n + epw - 1) epw
  have hmod := Nat.mod_lt (n + epw - 1) h
  rw [Nat.mul_comm] at hdiv
  omega

/-- Extract `w`-bit unsigned code starting at bit offset `pos` from a non-negative integer word. -/
def extractBits (word pos w : Nat) : Nat :=
  (word / (2 ^ pos)) % (2 ^ w)

/-- Pack a list of `w`-bit codes into a single integer word LSB-first:
    slot `k` occupies bits `[k * w, (k + 1) * w)`. -/
def packSlots (w : Nat) : List Nat → Nat
  | [] => 0
  | c :: rest => (c % (2 ^ w)) + (2 ^ w) * packSlots w rest

theorem extractBits_packSlots (w : Nat) (hw : w > 0) :
    ∀ (cs : List Nat) (k : Nat),
      k < cs.length →
      extractBits (packSlots w cs) (k * w) w = cs.getD k 0 % (2 ^ w)
  | [], _, hk => absurd hk (Nat.not_lt_zero _)
  | c :: rest, 0, _ => by
    unfold extractBits packSlots
    simp only [Nat.zero_mul, Nat.pow_zero, Nat.div_one, List.getD_cons_zero]
    rw [Nat.add_mul_mod_self_left, Nat.mod_mod]
  | c :: rest, k + 1, hk => by
    unfold extractBits packSlots
    have hpow : 2 ^ ((k + 1) * w) = 2 ^ w * 2 ^ (k * w) := by
      rw [Nat.add_mul, Nat.one_mul, Nat.pow_add, Nat.mul_comm]
    rw [hpow, ← Nat.div_div_eq_div_mul]
    have hpos : 2 ^ w > 0 := Nat.pow_pos (by decide)
    have hlt : c % 2 ^ w < 2 ^ w := Nat.mod_lt c hpos
    have hdiv : (c % 2 ^ w + 2 ^ w * packSlots w rest) / 2 ^ w = packSlots w rest := by
      rw [Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt hlt, Nat.zero_add]
    rw [hdiv]
    have ih := extractBits_packSlots w hw rest k (Nat.lt_of_succ_lt_succ hk)
    simpa [extractBits, List.getD_cons_succ] using ih

/-- Exact round-trip: if every code in `cs` fits in `w` bits (`c < 2^w`), packing and
    extracting slot `k` recovers `cs[k]` identically. -/
theorem packSlots_unpack_roundtrip (w : Nat) (hw : w > 0) (cs : List Nat) (k : Nat)
    (hk : k < cs.length) (hfit : cs.getD k 0 < 2 ^ w) :
    extractBits (packSlots w cs) (k * w) w = cs.getD k 0 := by
  rw [extractBits_packSlots w hw cs k hk, Nat.mod_eq_of_lt hfit]

structure StorageLayoutContract where
  bitWidth     : Nat
  wordBits     : Nat
  elemsPerWord : Nat
  numElems     : Nat
  allocWords   : Nat
  alignBytes   : Nat
  deriving DecidableEq, Repr, BEq

def checkStorageLayout (c : StorageLayoutContract) : Bool :=
  (c.bitWidth > 0) &&
  (c.bitWidth ≤ 16) &&
  (c.wordBits > 0) &&
  (c.elemsPerWord > 0) &&
  (c.elemsPerWord * c.bitWidth ≤ c.wordBits) &&
  (c.allocWords ≥ packedWordCount c.numElems c.elemsPerWord) &&
  (c.alignBytes > 0) &&
  (c.alignBytes % 4 == 0)

theorem checkStorageLayout_sound (c : StorageLayoutContract)
    (h : checkStorageLayout c = true) :
    c.bitWidth > 0 ∧
    c.elemsPerWord > 0 ∧
    c.elemsPerWord * c.bitWidth ≤ c.wordBits ∧
    c.allocWords * c.elemsPerWord ≥ c.numElems := by
  unfold checkStorageLayout at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨hbw, _⟩, _⟩, hepw⟩, hpack⟩, halloc⟩, _⟩, _⟩
  refine ⟨hbw, hepw, hpack, ?_⟩
  have hcov := packedWordCount_covers c.numElems c.elemsPerWord hepw
  have hmul := Nat.mul_le_mul_right c.elemsPerWord halloc
  exact Nat.le_trans hcov hmul

/-! ### 2. Direct Encoded Arithmetic — Groupwise Affine Codes (Zero Dequant Inside Inner Loop!) -/

/-- Decoded dot product of groupwise-affine encoded vectors `a_i = sA * (cA_i - zpA)` and
    `b_i = sB * (cB_i - zpB)`. -/
def affineDecodedDot (sA zpA sB zpB : Int) : List (Int × Int) → Int
  | [] => 0
  | (cA, cB) :: rest =>
      (sA * (cA - zpA)) * (sB * (cB - zpB)) + affineDecodedDot sA zpA sB zpB rest

/-- Direct integer-domain sufficient statistics computed directly on packed codes `(cA, cB)`:
    `(sum_cAcB, sum_cA, sum_cB, count)`. -/
def affineCodeStats : List (Int × Int) → Int × Int × Int × Int
  | [] => (0, 0, 0, 0)
  | (cA, cB) :: rest =>
      let (sAB, sA, sB, n) := affineCodeStats rest
      (cA * cB + sAB, cA + sA, cB + sB, 1 + n)

/-- Direct encoded dot product reconstructed ONCE per group from integer-code sufficient statistics! -/
def affineDirectDot (sA zpA sB zpB : Int) (pairs : List (Int × Int)) : Int :=
  let (sAB, sumA, sumB, n) := affineCodeStats pairs
  (sA * sB) * (sAB - zpB * sumA - zpA * sumB + n * (zpA * zpB))

/-- Machine-checked soundness of direct arithmetic on affine-encoded packed integer codes! -/
theorem affineDirectDot_eq_decoded (sA zpA sB zpB : Int) :
    ∀ (pairs : List (Int × Int)),
      affineDirectDot sA zpA sB zpB pairs = affineDecodedDot sA zpA sB zpB pairs
  | [] => by simp [affineDirectDot, affineCodeStats, affineDecodedDot]
  | (cA, cB) :: rest => by
    have ih := affineDirectDot_eq_decoded sA zpA sB zpB rest
    simp only [affineDecodedDot]
    rw [← ih]
    unfold affineDirectDot
    simp only [affineCodeStats]
    rcases affineCodeStats rest with ⟨sAB, sumA, sumB, n⟩
    dsimp only
    -- Pure integer polynomial identity:
    -- (sA * sB) * ((cA*cB + sAB) - zpB*(cA + sumA) - zpA*(cB + sumB) + (1 + n)*(zpA*zpB))
    -- = (sA*(cA - zpA))*(sB*(cB - zpB)) + (sA*sB)*(sAB - zpB*sumA - zpA*sumB + n*(zpA*zpB))
    have hHead : (sA * (cA - zpA)) * (sB * (cB - zpB)) =
        (sA * sB) * (cA * cB - zpB * cA - zpA * cB + zpA * zpB) := by
      have h1 : (cA - zpA) * (cB - zpB) = cA * cB - zpB * cA - zpA * cB + zpA * zpB := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
        have hc : zpA * cB = zpA * cB := rfl
        have hb : cA * zpB = zpB * cA := Int.mul_comm cA zpB
        rw [hb]
        omega
      calc (sA * (cA - zpA)) * (sB * (cB - zpB))
        _ = (sA * sB) * ((cA - zpA) * (cB - zpB)) := by ac_rfl
        _ = (sA * sB) * (cA * cB - zpB * cA - zpA * cB + zpA * zpB) := by rw [h1]
    rw [hHead, ← Int.mul_add]
    congr 1
    have h1 : zpB * (cA + sumA) = zpB * cA + zpB * sumA := Int.mul_add ..
    have h2 : zpA * (cB + sumB) = zpA * cB + zpA * sumB := Int.mul_add ..
    have h3 : (1 + n) * (zpA * zpB) = zpA * zpB + n * (zpA * zpB) := by
      rw [Int.add_mul, Int.one_mul]
    rw [h1, h2, h3]
    omega

/-! ### 3. Direct Encoded Arithmetic — Sign-Logarithmic Representation (Non-Uniform) -/

/-- Decode a sign-logarithmic code `(neg, exp)` to exact integer `(-1)^neg * 2^exp`. -/
def decodeSignLog (neg : Bool) (exp : Nat) : Int :=
  if neg then -((2 ^ exp : Nat) : Int) else ((2 ^ exp : Nat) : Int)

/-- Direct multiplication directly on encoded sign-logarithmic representations:
    XOR signs and ADD exponents (zero floating-point multipliers!). -/
def mulSignLog (n1 : Bool) (e1 : Nat) (n2 : Bool) (e2 : Nat) : Bool × Nat :=
  (xor n1 n2, e1 + e2)

theorem mulSignLog_sound (n1 n2 : Bool) (e1 e2 : Nat) :
    let (nr, er) := mulSignLog n1 e1 n2 e2
    decodeSignLog nr er = decodeSignLog n1 e1 * decodeSignLog n2 e2 := by
  simp only [mulSignLog, decodeSignLog]
  have hpow : ((2 ^ (e1 + e2) : Nat) : Int) = ((2 ^ e1 : Nat) : Int) * ((2 ^ e2 : Nat) : Int) := by
    rw [Nat.pow_add, Int.natCast_mul]
  cases n1 <;> cases n2 <;> simp [hpow, Int.mul_neg, Int.neg_mul, Int.neg_neg]

/-! ### 4. Residual + Sparse Outlier Additive Decomposition -/

def dotInt : List (Int × Int) → Int
  | [] => 0
  | (a, b) :: rest => a * b + dotInt rest

/-- Exact bilinearity of 3-channel `(base + residual + outlier)` decomposition:
    computing base, residual, and sparse outlier dot products separately and summing
    equals the exact dot product of reconstructed elements. -/
theorem residualOutlierDot_sound :
    ∀ (xs : List (Int × Int × Int × Int)),
      dotInt (xs.map fun x => (x.1 + x.2.1 + x.2.2.1, x.2.2.2)) =
      dotInt (xs.map fun x => (x.1, x.2.2.2)) +
      dotInt (xs.map fun x => (x.2.1, x.2.2.2)) +
      dotInt (xs.map fun x => (x.2.2.1, x.2.2.2))
  | [] => rfl
  | (base, res, out, b) :: rest => by
    simp only [List.map_cons, dotInt]
    rw [residualOutlierDot_sound rest]
    have hmul : (base + res + out) * b = base * b + res * b + out * b := by
      rw [Int.add_mul, Int.add_mul]
    rw [hmul]
    omega

end Bean.Verified.NumRepr
