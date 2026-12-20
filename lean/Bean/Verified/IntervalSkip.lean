import Bean.Monoid
import Bean.Verified.Val

/-!
# Bean.Verified.IntervalSkip — Symbolic Interval Extraction & Reduction-Identity Tile Skipping

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero custom axioms).
Formalizes and proves:
  1. **Symbolic Affine Expressions, Bounds, Intervals & Predicates** (`SymAff`, `SymBound`,
     `SymInterval`, `SymPred`) with exact integer denotations.
  2. **Generic Predicate-to-Interval Extractor** (`extractPredInterval`) with machine-checked
     soundness (`extractPredInterval_sound` & `interval_complement_inactive`), supporting
     arbitrary conjunctions (`&&`), disjunctions (`||`), affine inequalities (`<=`, `<`, `>=`, `>`),
     and conservative fallback for opaque predicates.
  3. **Tile-Aligned Range Covering** (`tileStart`, `tileEnd`, `tile_range_covers_active`).
  4. **Universal Monoid Reduction-Identity Preservation** over ANY `Bean.OnlineMonoid α S`:
     - `foldM_all_id`: folding elements whose lifted value is `M.empty` produces `M.empty`.
     - `foldRange_eq_active_interval`: folding `[0, n)` equals folding `[lo, hi)` whenever
       every element outside `[lo, hi)` lifts to `M.empty`.
     - `tiled_fold_skip_empty_tiles`: chunked tiled folding over the tightened tile-aligned
       window `[tileStart lo tileSize, min hi n)` produces the EXACT same result as full
       unskipped folding `foldRange M f 0 n` for every `tileSize > 0`.
     - `pred_masked_fold_skip_sound`: end-to-end soundness combining predicate interval
       extraction with tiled reduction-identity skipping.
  5. **Decidable Skip-Certificate Validator** (`IntervalSkipCert`, `checkIntervalSkipCert`,
     `checkIntervalSkipCert_sound`) used by `strict_v1` to verify tile-skipped loops and
     fail closed on unsound neutral values or active-tile truncation.
-/

namespace Bean.Verified

/-! ### 1. Symbolic Affine Expressions, Bounds & Predicates -/

/-- Symbolic affine integer expression over loop variables, dimensions, and `i32` scalars. -/
inductive SymAff where
  | const (n : Int)
  | var   (name : String)
  | add   (lhs rhs : SymAff)
  | sub   (lhs rhs : SymAff)
  | neg   (arg : SymAff)
  deriving DecidableEq, Repr

def evalSymAff (env : String → Int) : SymAff → Int
  | .const n  => n
  | .var s    => env s
  | .add a b  => evalSymAff env a + evalSymAff env b
  | .sub a b  => evalSymAff env a - evalSymAff env b
  | .neg a    => -(evalSymAff env a)

/-- Symbolic integer bound built from constants, affine expressions, `min`, and `max`. -/
inductive SymBound where
  | const (n : Int)
  | aff   (e : SymAff)
  | minB  (a b : SymBound)
  | maxB  (a b : SymBound)
  deriving DecidableEq, Repr

def evalSymBound (env : String → Int) : SymBound → Int
  | .const n  => n
  | .aff e    => evalSymAff env e
  | .minB a b => min (evalSymBound env a) (evalSymBound env b)
  | .maxB a b => max (evalSymBound env a) (evalSymBound env b)

/-- Half-open integer interval `[lo, hi)`. -/
structure SymInterval where
  lo : SymBound
  hi : SymBound
  deriving DecidableEq, Repr

def inInterval (env : String → Int) (x : Int) (iv : SymInterval) : Prop :=
  evalSymBound env iv.lo ≤ x ∧ x < evalSymBound env iv.hi

/-- Symbolic predicate on a fold induction variable `x` (over `0 .. bound`). -/
inductive SymPred where
  | trueP
  | falseP
  | varLe   (e : SymAff)         -- `x ≤ e`
  | varLt   (e : SymAff)         -- `x < e`
  | varGe   (e : SymAff)         -- `x ≥ e`
  | varGt   (e : SymAff)         -- `x > e`
  | varEq   (e : SymAff)         -- `x == e`
  | andP    (a b : SymPred)      -- `a && b`
  | orP     (a b : SymPred)      -- `a || b`
  | opaqueP                      -- arbitrary non-affine / runtime-guarded predicate
  deriving DecidableEq, Repr

def evalSymPred (env : String → Int) (x : Int) (opaqueVal : Bool) : SymPred → Bool
  | .trueP     => true
  | .falseP    => false
  | .varLe e   => decide (x ≤ evalSymAff env e)
  | .varLt e   => decide (x < evalSymAff env e)
  | .varGe e   => decide (evalSymAff env e ≤ x)
  | .varGt e   => decide (evalSymAff env e < x)
  | .varEq e   => decide (x = evalSymAff env e)
  | .andP a b  => evalSymPred env x opaqueVal a && evalSymPred env x opaqueVal b
  | .orP a b   => evalSymPred env x opaqueVal a || evalSymPred env x opaqueVal b
  | .opaqueP   => opaqueVal

/-! ### 2. Generic Symbolic Predicate-to-Interval Extractor & Soundness -/

/-- Extract a sound half-open active interval `[lo, hi) ⊆ [0, boundSym)` covering EVERY
    integer `x ∈ [0, boundSym)` for which `p` can evaluate to `true`. -/
def extractPredInterval (boundSym : String) : SymPred → SymInterval
  | .trueP   => ⟨.const 0, .aff (.var boundSym)⟩
  | .falseP  => ⟨.const 0, .const 0⟩
  | .varLe e => ⟨.const 0, .minB (.aff (.var boundSym)) (.aff (.add e (.const 1)))⟩
  | .varLt e => ⟨.const 0, .minB (.aff (.var boundSym)) (.aff e)⟩
  | .varGe e => ⟨.maxB (.const 0) (.aff e), .aff (.var boundSym)⟩
  | .varGt e => ⟨.maxB (.const 0) (.aff (.add e (.const 1))), .aff (.var boundSym)⟩
  | .varEq e => ⟨.maxB (.const 0) (.aff e), .minB (.aff (.var boundSym)) (.aff (.add e (.const 1)))⟩
  | .andP a b =>
    let ia := extractPredInterval boundSym a
    let ib := extractPredInterval boundSym b
    ⟨.maxB ia.lo ib.lo, .minB ia.hi ib.hi⟩
  | .orP a b =>
    let ia := extractPredInterval boundSym a
    let ib := extractPredInterval boundSym b
    ⟨.minB ia.lo ib.lo, .maxB ia.hi ib.hi⟩
  | .opaqueP => ⟨.const 0, .aff (.var boundSym)⟩

/-- **Predicate-to-Interval Soundness Theorem**:
    Every `x ∈ [0, env boundSym)` satisfying `p` lies strictly inside `extractPredInterval boundSym p`. -/
theorem extractPredInterval_sound (env : String → Int) (boundSym : String)
    (x : Int) (ov : Bool) (hLo : 0 ≤ x) (hHi : x < env boundSym) :
    ∀ p : SymPred, evalSymPred env x ov p = true →
      inInterval env x (extractPredInterval boundSym p) := by
  intro p hp
  induction p with
  | trueP =>
    exact ⟨hLo, hHi⟩
  | falseP =>
    simp [evalSymPred] at hp
  | varLe e =>
    simp only [evalSymPred, decide_eq_true_eq] at hp
    simp only [extractPredInterval, inInterval, evalSymBound, evalSymAff]
    exact ⟨hLo, Int.lt_min.mpr ⟨hHi, by omega⟩⟩
  | varLt e =>
    simp only [evalSymPred, decide_eq_true_eq] at hp
    simp only [extractPredInterval, inInterval, evalSymBound, evalSymAff]
    exact ⟨hLo, Int.lt_min.mpr ⟨hHi, hp⟩⟩
  | varGe e =>
    simp only [evalSymPred, decide_eq_true_eq] at hp
    simp only [extractPredInterval, inInterval, evalSymBound, evalSymAff]
    exact ⟨Int.max_le.mpr ⟨hLo, hp⟩, hHi⟩
  | varGt e =>
    simp only [evalSymPred, decide_eq_true_eq] at hp
    simp only [extractPredInterval, inInterval, evalSymBound, evalSymAff]
    exact ⟨Int.max_le.mpr ⟨hLo, by omega⟩, hHi⟩
  | varEq e =>
    simp only [evalSymPred, decide_eq_true_eq] at hp
    simp only [extractPredInterval, inInterval, evalSymBound, evalSymAff]
    exact ⟨Int.max_le.mpr ⟨hLo, by omega⟩, Int.lt_min.mpr ⟨hHi, by omega⟩⟩
  | andP a b iha ihb =>
    simp only [evalSymPred, Bool.and_eq_true] at hp
    obtain ⟨hla, hha⟩ := iha hp.1
    obtain ⟨hlb, hhb⟩ := ihb hp.2
    simp only [extractPredInterval, inInterval, evalSymBound]
    exact ⟨Int.max_le.mpr ⟨hla, hlb⟩, Int.lt_min.mpr ⟨hha, hhb⟩⟩
  | orP a b iha ihb =>
    simp only [evalSymPred, Bool.or_eq_true] at hp
    simp only [extractPredInterval, inInterval, evalSymBound]
    rcases hp with ha | hb
    · obtain ⟨hla, hha⟩ := iha ha
      exact ⟨Int.le_trans (Int.min_le_left _ _) hla, Int.lt_of_lt_of_le hha (Int.le_max_left _ _)⟩
    · obtain ⟨hlb, hhb⟩ := ihb hb
      exact ⟨Int.le_trans (Int.min_le_right _ _) hlb, Int.lt_of_lt_of_le hhb (Int.le_max_right _ _)⟩
  | opaqueP =>
    exact ⟨hLo, hHi⟩

/-- Contrapositive: every index `x ∈ [0, env boundSym)` OUTSIDE the extracted interval
    provably makes `evalSymPred env x ov p = false` (inactive!). -/
theorem interval_complement_inactive (env : String → Int) (boundSym : String)
    (x : Int) (ov : Bool) (hLo : 0 ≤ x) (hHi : x < env boundSym) (p : SymPred)
    (hOut : ¬ inInterval env x (extractPredInterval boundSym p)) :
    evalSymPred env x ov p = false := by
  cases h : evalSymPred env x ov p with
  | false => rfl
  | true => exact False.elim (hOut (extractPredInterval_sound env boundSym x ov hLo hHi p h))

/-! ### 3. Tile-Aligned Range Covering -/

/-- Floor-align `lo` down to a multiple of `tileSize` so tiled loops remain tile-aligned. -/
def tileStart (lo tileSize : Nat) : Nat :=
  (lo / tileSize) * tileSize

/-- Clamp upper bound `hi` to the fold bound `n`. -/
def tileEnd (hi n : Nat) : Nat :=
  min hi n

theorem tileStart_le (lo tileSize : Nat) : tileStart lo tileSize ≤ lo := by
  unfold tileStart
  exact Nat.div_mul_le_self lo tileSize

theorem tileEnd_le_bound (hi n : Nat) : tileEnd hi n ≤ n :=
  Nat.min_le_right hi n

theorem tile_range_covers_active (lo hi n tileSize x : Nat)
    (hHi : hi ≤ n) (hxLo : lo ≤ x) (hxHi : x < hi) :
    tileStart lo tileSize ≤ x ∧ x < tileEnd hi n := by
  constructor
  · exact Nat.le_trans (tileStart_le lo tileSize) hxLo
  · unfold tileEnd
    omega

/-! ### 4. Universal Monoid Reduction-Identity Preservation (`Bean.OnlineMonoid`) -/

/-- List of indices `[start, start + 1, ..., start + len - 1]`. -/
def natRangeFrom (start len : Nat) : List Nat :=
  (List.range len).map (fun i => start + i)

/-- Folding function `f : Nat → α` over `[start, start + len)` with any `Bean.OnlineMonoid`. -/
def foldRange {α S : Type} (M : Bean.OnlineMonoid α S) (f : Nat → α) (start len : Nat) : S :=
  Bean.foldM M ((natRangeFrom start len).map f)

theorem natRangeFrom_split (start a b : Nat) :
    natRangeFrom start (a + b) = natRangeFrom start a ++ natRangeFrom (start + a) b := by
  unfold natRangeFrom
  rw [List.range_add, List.map_append, List.map_map]
  congr 1
  apply List.map_congr_left
  intro i _
  simp [Nat.add_assoc]

theorem foldM_all_id {α S : Type} (M : Bean.OnlineMonoid α S) (xs : List α)
    (hId : ∀ x ∈ xs, M.lift x = M.empty) :
    Bean.foldM M xs = M.empty := by
  induction xs with
  | nil => rfl
  | cons a tl ih =>
    have hCons : a :: tl = [a] ++ tl := rfl
    rw [hCons, Bean.foldM_append]
    have ha : M.lift a = M.empty := hId a (List.mem_cons_self ..)
    have htl : Bean.foldM M tl = M.empty := ih (fun x hx => hId x (List.mem_cons_of_mem a hx))
    simp only [Bean.foldM, List.foldl_cons, List.foldl_nil, ha, M.id_left] at *
    rw [htl]

theorem foldRange_split {α S : Type} (M : Bean.OnlineMonoid α S) (f : Nat → α) (start a b : Nat) :
    foldRange M f start (a + b) = M.combine (foldRange M f start a) (foldRange M f (start + a) b) := by
  unfold foldRange
  rw [natRangeFrom_split, List.map_append, Bean.foldM_append]

theorem foldRange_all_id {α S : Type} (M : Bean.OnlineMonoid α S) (f : Nat → α) (start len : Nat)
    (hId : ∀ i, start ≤ i → i < start + len → M.lift (f i) = M.empty) :
    foldRange M f start len = M.empty := by
  unfold foldRange
  apply foldM_all_id
  intro x hx
  simp only [natRangeFrom, List.mem_map, List.mem_range] at hx
  rcases hx with ⟨idx, ⟨j, hj, rfl⟩, rfl⟩
  exact hId (start + j) (Nat.le_add_right start j) (Nat.add_lt_add_left hj start)

/-- **Active-Interval Reduction-Identity Theorem**:
    For ANY associative `Bean.OnlineMonoid α S` and ANY active interval `[lo, hi) ⊆ [0, n)`,
    if every element outside `[lo, hi)` lifts to `M.empty`, then folding `[0, n)` produces the
    EXACT same monoid state as folding ONLY `[lo, hi)`! -/
theorem foldRange_eq_active_interval {α S : Type} (M : Bean.OnlineMonoid α S)
    (f : Nat → α) (lo hi n : Nat) (hLoHi : lo ≤ hi) (hHiN : hi ≤ n)
    (hInactive : ∀ i, i < n → (i < lo ∨ hi ≤ i) → M.lift (f i) = M.empty) :
    foldRange M f 0 n = foldRange M f lo (hi - lo) := by
  have hDecomp1 : n = hi + (n - hi) := by omega
  have hDecomp2 : hi = lo + (hi - lo) := by omega
  rw [hDecomp1, foldRange_split]
  have hSuffix : foldRange M f (0 + hi) (n - hi) = M.empty := by
    apply foldRange_all_id
    intro i h1 h2
    exact hInactive i (by omega) (Or.inr (by omega))
  rw [hSuffix, M.id_right]
  have hSplit2 := foldRange_split M f 0 lo (hi - lo)
  rw [← hDecomp2] at hSplit2
  rw [hSplit2]
  have hPrefix : foldRange M f 0 lo = M.empty := by
    apply foldRange_all_id
    intro i h1 h2
    exact hInactive i (by omega) (Or.inl (by omega))
  rw [hPrefix, M.id_left, Nat.zero_add]

/-- **Master Tiled Empty-Tile Skipping Theorem**:
    For ANY associative `Bean.OnlineMonoid α S`, ANY tile size `B > 0`, and ANY `[lo, hi) ⊆ [0, n)`
    such that every element outside `[lo, hi)` lifts to `M.empty`:
    chunked tiled folding over the tile-aligned active window `[tileStart lo B, tileEnd hi n)`
    equals the EXACT unskipped full fold `foldRange M f 0 n`! -/
theorem tiled_fold_skip_empty_tiles {α S : Type} (M : Bean.OnlineMonoid α S)
    (f : Nat → α) (lo hi n B : Nat) (hB : B > 0) (hLoHi : lo ≤ hi) (hHiN : hi ≤ n)
    (hInactive : ∀ i, i < n → (i < lo ∨ hi ≤ i) → M.lift (f i) = M.empty) :
    Bean.chunkFoldM M B hB ((natRangeFrom (tileStart lo B) (tileEnd hi n - tileStart lo B)).map f) =
    foldRange M f 0 n := by
  rw [Bean.chunkFold_eq_fold]
  have hTS : tileStart lo B ≤ lo := tileStart_le lo B
  have hTE : tileEnd hi n = hi := Nat.min_eq_left hHiN
  rw [hTE]
  have hActive := foldRange_eq_active_interval M f (tileStart lo B) hi n (Nat.le_trans hTS hLoHi) hHiN
    (fun i hiLt hOut => by
      apply hInactive i hiLt
      rcases hOut with hL | hR
      · exact Or.inl (Nat.lt_of_lt_of_le hL hTS)
      · exact Or.inr hR)
  exact hActive.symm

/-- **End-to-End Predicate-Masked Tile-Skipping Soundness Theorem**:
    Combines `extractPredInterval_sound` with `tiled_fold_skip_empty_tiles`:
    if a fold masks its body with `p` and uses `neutral` (where `M.lift neutral = M.empty`)
    on the false branch, then restricting tiled execution to `[tileStart lo B, min hi n)`
    extracted from `p` preserves the EXACT monoid result! -/
theorem pred_masked_fold_skip_sound {α S : Type} (M : Bean.OnlineMonoid α S)
    (env : String → Int) (boundSym : String) (n B : Nat) (hB : B > 0)
    (hEnvBound : env boundSym = Int.ofNat n)
    (p : SymPred) (ov : Bool) (activeFn : Nat → α) (neutral : α)
    (hNeutral : M.lift neutral = M.empty) :
    let iv := extractPredInterval boundSym p
    let lo := (max 0 (evalSymBound env iv.lo)).toNat
    let hi := min n (max 0 (evalSymBound env iv.hi)).toNat
    let f : Nat → α := fun i => if evalSymPred env (Int.ofNat i) ov p then activeFn i else neutral
    (lo ≤ hi) →
    Bean.chunkFoldM M B hB ((natRangeFrom (tileStart lo B) (tileEnd hi n - tileStart lo B)).map f) =
    foldRange M f 0 n := by
  intro iv lo hi f hLoHi
  apply tiled_fold_skip_empty_tiles M f lo hi n B hB hLoHi (Nat.min_le_left _ _)
  intro i hiLt hOut
  have hPredFalse : evalSymPred env (Int.ofNat i) ov p = false := by
    apply interval_complement_inactive env boundSym (Int.ofNat i) ov (Int.natCast_nonneg i)
    · rw [hEnvBound]; exact Int.ofNat_lt.mpr hiLt
    · intro hIn
      obtain ⟨hL, hR⟩ := hIn
      rcases hOut with hLtLo | hGeHi
      · dsimp only [lo, iv] at hLtLo
        simp only [Int.ofNat_eq_natCast] at hL
        omega
      · dsimp only [hi, iv] at hGeHi
        simp only [Int.ofNat_eq_natCast] at hR
        omega
  simp only [f, hPredFalse, Bool.false_eq_true, ↓reduceIte, hNeutral]

/-! ### 5. Decidable Neutral-Value & Tile-Skip Certificate Checker (for `strict_v1`) -/

/-- Decidable check that a rational literal is an exact/sentinel identity element for `MonoidKind`.
    Strictly rejects non-identity neutral values (e.g. `1.0` for `Sum`, `0.0` for `Max`/`OnlineSoftmax`)! -/
def isMonoidNeutralRat (mk : MonoidKind) (r : RatLit) : Bool :=
  match mk with
  | .sum | .sumVec _ =>
    r.num == 0 && r.denom > 0
  | .max | .onlineLSE | .onlineSoftmax _ =>
    -- Negative infinity sentinel: ≤ -1e29 (matches Bean's `-1e30` mask sentinel)
    r.denom > 0 && r.num ≤ -(100000000000000000000000000000 * Int.ofNat r.denom)
  | .productLSESum =>
    false  -- Product monoids require checking BOTH components separately!

/-- Decidable check for a list of false-branch neutral values matching a `MonoidKind`. -/
def checkMonoidNeutrals (mk : MonoidKind) (neutrals : List RatLit) : Bool :=
  match mk, neutrals with
  | .sum, [r]             => isMonoidNeutralRat .sum r
  | .sumVec _, [r]        => isMonoidNeutralRat (.sumVec "") r
  | .max, [r]             => isMonoidNeutralRat .max r
  | .onlineLSE, [r]       => isMonoidNeutralRat .onlineLSE r
  | .onlineSoftmax _, [r] => isMonoidNeutralRat (.onlineSoftmax "") r
  | .productLSESum, [rLse, rSum] =>
    isMonoidNeutralRat .onlineLSE rLse && isMonoidNeutralRat .sum rSum
  | _, _ => false

def SymBound.size : SymBound → Nat
  | .const _ => 1
  | .aff _ => 1
  | .minB a b => 1 + a.size + b.size
  | .maxB a b => 1 + a.size + b.size

/-- Structurally recursive decidable `≤` check on `SymBound` (returns `true` ONLY when `a ≤ b`
    holds unconditionally under EVERY environment `env : String → Int`). -/
def symBoundLeAux : Nat → SymBound → SymBound → Bool
  | 0, _, _ => false
  | n + 1, a, b =>
    if a == b then true
    else match a, b with
    | .const x, .const y => decide (x ≤ y)
    | .minB x y, z => symBoundLeAux n x z || symBoundLeAux n y z
    | x, .maxB y z => symBoundLeAux n x y || symBoundLeAux n x z
    | .maxB x y, z => symBoundLeAux n x z && symBoundLeAux n y z
    | x, .minB y z => symBoundLeAux n x y && symBoundLeAux n x z
    | .aff (.add e (.const k1)), .aff (.add e' (.const k2)) =>
      (e == e') && decide (k1 ≤ k2)
    | .aff e, .aff (.add e' (.const k)) =>
      (e == e') && decide (0 ≤ k)
    | .aff (.add e (.const k)), .aff e' =>
      (e == e') && decide (k ≤ 0)
    | _, _ => false

def symBoundLe (a b : SymBound) : Bool :=
  symBoundLeAux (a.size + b.size + 2) a b

theorem symBoundLeAux_sound (env : String → Int) :
    ∀ (n : Nat) (a b : SymBound), symBoundLeAux n a b = true → evalSymBound env a ≤ evalSymBound env b := by
  intro n
  induction n with
  | zero => intro a b h; simp [symBoundLeAux] at h
  | succ k ih =>
    intro a b hb
    unfold symBoundLeAux at hb
    split at hb
    · rename_i heq
      simp only [beq_iff_eq] at heq
      rw [heq]; exact Int.le_refl _
    · cases a with
      | const x =>
        cases b with
        | const y => simp only [decide_eq_true_eq] at hb; exact hb
        | aff _ => cases hb
        | minB y z =>
          simp only [Bool.and_eq_true] at hb
          exact Int.le_min.mpr ⟨ih _ _ hb.1, ih _ _ hb.2⟩
        | maxB y z =>
          simp only [Bool.or_eq_true] at hb
          rcases hb with h1 | h2
          · exact Int.le_trans (ih _ _ h1) (Int.le_max_left _ _)
          · exact Int.le_trans (ih _ _ h2) (Int.le_max_right _ _)
      | minB x y =>
        simp only [Bool.or_eq_true] at hb
        rcases hb with h1 | h2
        · exact Int.le_trans (Int.min_le_left _ _) (ih _ _ h1)
        · exact Int.le_trans (Int.min_le_right _ _) (ih _ _ h2)
      | maxB x y =>
        cases b with
        | maxB u v =>
          simp only [Bool.or_eq_true] at hb
          rcases hb with h1 | h2
          · exact Int.le_trans (ih _ _ h1) (Int.le_max_left _ _)
          · exact Int.le_trans (ih _ _ h2) (Int.le_max_right _ _)
        | _ =>
          simp only [Bool.and_eq_true] at hb
          exact Int.max_le.mpr ⟨ih _ _ hb.1, ih _ _ hb.2⟩
      | aff e =>
        cases b with
        | const _ => cases hb
        | minB y z =>
          simp only [Bool.and_eq_true] at hb
          exact Int.le_min.mpr ⟨ih _ _ hb.1, ih _ _ hb.2⟩
        | maxB y z =>
          simp only [Bool.or_eq_true] at hb
          rcases hb with h1 | h2
          · exact Int.le_trans (ih _ _ h1) (Int.le_max_left _ _)
          · exact Int.le_trans (ih _ _ h2) (Int.le_max_right _ _)
        | aff e' =>
          cases e with
          | add ea eb =>
            cases eb with
            | const k1 =>
              cases e' with
              | add ea' eb' =>
                cases eb' with
                | const k2 =>
                  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hb
                  rcases hb with ⟨rfl, hle⟩; simp only [evalSymBound, evalSymAff]; omega
                | _ =>
                  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hb
                  rcases hb with ⟨heq, hle⟩; rw [← heq]; simp only [evalSymBound, evalSymAff]; omega
              | _ =>
                simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hb
                rcases hb with ⟨heq, hle⟩; rw [← heq]; simp only [evalSymBound, evalSymAff]; omega
            | _ =>
              cases e' with
              | add ea' eb' =>
                cases eb' with
                | const k2 =>
                  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hb
                  rcases hb with ⟨heq, hle⟩; rw [heq]; simp only [evalSymBound, evalSymAff]; omega
                | _ => cases hb
              | _ => cases hb
          | _ =>
            cases e' with
            | add ea' eb' =>
              cases eb' with
              | const k2 =>
                simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hb
                rcases hb with ⟨heq, hle⟩; rw [heq]; simp only [evalSymBound, evalSymAff]; omega
              | _ => cases hb
            | _ => cases hb

theorem symBoundLe_sound (env : String → Int) (a b : SymBound)
    (h : symBoundLe a b = true) : evalSymBound env a ≤ evalSymBound env b :=
  symBoundLeAux_sound env (a.size + b.size + 2) a b h

/-- Certificate attesting that a tile-skipped `tile_fold` loop covers the entire active interval
    of its mask predicate and uses exact monoid-identity neutral values outside that interval. -/
structure IntervalSkipCert where
  boundSym : String
  monoid   : MonoidKind
  pred     : SymPred
  neutrals : List RatLit
  kirLo    : SymBound
  kirHi    : SymBound
  tileSize : Nat
  deriving DecidableEq, Repr

/-- Decidable strict validator for tile-skipping certificates: fails closed unless:
    1. `tileSize > 0`,
    2. every monoid component's false-branch neutral value is a valid identity,
    3. `[kirLo, kirHi)` is a provable superset of `extractPredInterval boundSym pred`! -/
def checkIntervalSkipCert (cert : IntervalSkipCert) : Bool :=
  let iv := extractPredInterval cert.boundSym cert.pred
  (cert.tileSize > 0) &&
  checkMonoidNeutrals cert.monoid cert.neutrals &&
  symBoundLe cert.kirLo iv.lo &&
  symBoundLe iv.hi cert.kirHi

/-- **Interval-Skip Certificate Soundness Theorem**:
    Whenever `checkIntervalSkipCert cert = true`, EVERY active index `x ∈ [0, env boundSym)`
    satisfying `cert.pred` is guaranteed to fall inside the executed loop window `[kirLo, kirHi)`! -/
theorem checkIntervalSkipCert_sound (cert : IntervalSkipCert) (env : String → Int)
    (x : Int) (ov : Bool) (hLo : 0 ≤ x) (hHi : x < env cert.boundSym)
    (hCert : checkIntervalSkipCert cert = true)
    (hPred : evalSymPred env x ov cert.pred = true) :
    cert.tileSize > 0 ∧
    checkMonoidNeutrals cert.monoid cert.neutrals = true ∧
    evalSymBound env cert.kirLo ≤ x ∧
    x < evalSymBound env cert.kirHi := by
  unfold checkIntervalSkipCert at hCert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hCert
  obtain ⟨⟨⟨hTile, hNeut⟩, hLeLo⟩, hLeHi⟩ := hCert
  have hIn := extractPredInterval_sound env cert.boundSym x ov hLo hHi cert.pred hPred
  have hLoLe := symBoundLe_sound env cert.kirLo (extractPredInterval cert.boundSym cert.pred).lo hLeLo
  have hHiLe := symBoundLe_sound env (extractPredInterval cert.boundSym cert.pred).hi cert.kirHi hLeHi
  exact ⟨hTile, hNeut, Int.le_trans hLoLe hIn.1, Int.lt_of_lt_of_le hIn.2 hHiLe⟩

end Bean.Verified
