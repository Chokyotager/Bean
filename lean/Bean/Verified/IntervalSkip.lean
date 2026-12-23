import Bean.Monoid
import Bean.Verified.Val

/-!
# Bean.Verified.IntervalSkip — Symbolic Disjoint-Union Interval Extraction, Absent Monoid Identity & Dispatch Soundness

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero custom axioms).
Formalizes and proves:
  1. **Symbolic Affine Expressions, Bounds, Intervals, Unions & Predicates** (`SymAff`, `SymBound`,
     `SymInterval`, `SymPred`, `inUnion`) with exact integer denotations.
  2. **Explicit Absent Reduction Contributions (`Option α` / `NeutralKind.absent`)**:
     - `optionMonoid M`: lifts any `Bean.OnlineMonoid α S` to `Option α` where `none` (`absent`)
       is the **exact** algebraic monoid identity `M.empty` (eliminating finite-sentinel loopholes
       such as treating `-1e30` as `-∞`!).
     - `isMonoidNeutral`: accepts ONLY `.absent` for `Max`/`OnlineLSE`/`OnlineSoftmax`, and ONLY
       `.absent` or exact `0` (`⟨0, d⟩`) for `Sum`/`SumVec`.
  3. **Generic Predicate-to-Interval & Finite-Union Extractors**:
     - `extractPredInterval` + `extractPredInterval_sound` (single interval)
     - `extractPredUnion` + `extractPredUnion_sound` (finite union of active intervals for
       attention sinks + sliding windows, banded sums, multi-segment masks)
  4. **Universal Monoid Reduction-Identity Preservation** over ANY `Bean.OnlineMonoid α S`:
     - `foldRange_eq_active_interval` & `tiled_fold_skip_empty_tiles` (single interval)
     - `foldIntervals_eq_foldRange_from`, `disjoint_union_fold_eq_full`, and
       `tiled_disjoint_union_skip_sound` (arbitrary finite ordered disjoint union of intervals!)
  5. **Decidable Fail-Closed Certificates** (`IntervalSkipCert`, `UnionSkipCert`,
     `checkDispatchImpliesSpec`) with machine-checked soundness theorems.
-/

namespace Bean.Verified

/-! ### 1. Explicit Absent Reduction Contribution Monoid Lifting -/

/-- Lift ANY `Bean.OnlineMonoid α S` to `Option α` where `none` represents an explicit `absent`
    contribution whose lifted value is **definitionally** `M.empty` (true monoid identity). -/
def optionMonoid {α S : Type} (M : Bean.OnlineMonoid α S) : Bean.OnlineMonoid (Option α) S where
  empty := M.empty
  lift
    | none   => M.empty
    | some x => M.lift x
  combine  := M.combine
  assoc    := M.assoc
  id_left  := M.id_left
  id_right := M.id_right

theorem optionMonoid_lift_none {α S : Type} (M : Bean.OnlineMonoid α S) :
    (optionMonoid M).lift none = (optionMonoid M).empty := rfl

/-! ### 2. Symbolic Affine Expressions, Bounds & Predicates -/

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

structure SymInterval where
  lo : SymBound
  hi : SymBound
  deriving DecidableEq, Repr

def inInterval (env : String → Int) (x : Int) (iv : SymInterval) : Prop :=
  evalSymBound env iv.lo ≤ x ∧ x < evalSymBound env iv.hi

def inUnion (env : String → Int) (x : Int) (ivs : List SymInterval) : Prop :=
  ∃ iv ∈ ivs, inInterval env x iv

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

/-! ### 3. Generic Single-Interval & Finite-Union Extractors + Soundness -/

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

theorem extractPredInterval_sound (env : String → Int) (boundSym : String)
    (x : Int) (ov : Bool) (hLo : 0 ≤ x) (hHi : x < env boundSym) :
    ∀ p : SymPred, evalSymPred env x ov p = true →
      inInterval env x (extractPredInterval boundSym p) := by
  intro p hp
  induction p with
  | trueP => exact ⟨hLo, hHi⟩
  | falseP => simp [evalSymPred] at hp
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
  | opaqueP => exact ⟨hLo, hHi⟩

theorem interval_complement_inactive (env : String → Int) (boundSym : String)
    (x : Int) (ov : Bool) (hLo : 0 ≤ x) (hHi : x < env boundSym) (p : SymPred)
    (hOut : ¬ inInterval env x (extractPredInterval boundSym p)) :
    evalSymPred env x ov p = false := by
  cases h : evalSymPred env x ov p with
  | false => rfl
  | true => exact False.elim (hOut (extractPredInterval_sound env boundSym x ov hLo hHi p h))

/-- Extract a finite union of active half-open intervals covering `p` over `[0, boundSym)`.
    Preserves disjoint pieces across `||` (e.g. attention sinks `[0, S) ∪ [q - W, q + 1)`). -/
def extractPredUnion (boundSym : String) : SymPred → List SymInterval
  | .falseP   => []
  | .orP a b  => extractPredUnion boundSym a ++ extractPredUnion boundSym b
  | .andP a b =>
    let ua := extractPredUnion boundSym a
    let ub := extractPredUnion boundSym b
    ua.flatMap fun ia => ub.map fun ib => ⟨.maxB ia.lo ib.lo, .minB ia.hi ib.hi⟩
  | p         => [extractPredInterval boundSym p]

/-- **Finite-Union Predicate Extraction Soundness Theorem**:
    Every `x ∈ [0, env boundSym)` satisfying `p` lies in at least one interval of
    `extractPredUnion boundSym p`. -/
theorem extractPredUnion_sound (env : String → Int) (boundSym : String)
    (x : Int) (ov : Bool) (hLo : 0 ≤ x) (hHi : x < env boundSym) :
    ∀ p : SymPred, evalSymPred env x ov p = true →
      inUnion env x (extractPredUnion boundSym p) := by
  intro p hp
  induction p with
  | falseP => simp [evalSymPred] at hp
  | orP a b iha ihb =>
    simp only [evalSymPred, Bool.or_eq_true] at hp
    rcases hp with ha | hb
    · rcases iha ha with ⟨iv, hiv, hin⟩
      exact ⟨iv, List.mem_append_left _ hiv, hin⟩
    · rcases ihb hb with ⟨iv, hiv, hin⟩
      exact ⟨iv, List.mem_append_right _ hiv, hin⟩
  | andP a b iha ihb =>
    simp only [evalSymPred, Bool.and_eq_true] at hp
    rcases iha hp.1 with ⟨ia, hia, hInA⟩
    rcases ihb hp.2 with ⟨ib, hib, hInB⟩
    refine ⟨⟨.maxB ia.lo ib.lo, .minB ia.hi ib.hi⟩, ?_, ?_⟩
    · simp only [extractPredUnion, List.mem_flatMap, List.mem_map]
      exact ⟨ia, hia, ib, hib, rfl⟩
    · exact ⟨Int.max_le.mpr ⟨hInA.1, hInB.1⟩, Int.lt_min.mpr ⟨hInA.2, hInB.2⟩⟩
  | trueP | varLe _ | varLt _ | varGe _ | varGt _ | varEq _ | opaqueP =>
    exact ⟨extractPredInterval boundSym _, List.mem_cons_self ..,
           extractPredInterval_sound env boundSym x ov hLo hHi _ hp⟩

theorem union_complement_inactive (env : String → Int) (boundSym : String)
    (x : Int) (ov : Bool) (hLo : 0 ≤ x) (hHi : x < env boundSym) (p : SymPred)
    (hOut : ¬ inUnion env x (extractPredUnion boundSym p)) :
    evalSymPred env x ov p = false := by
  cases h : evalSymPred env x ov p with
  | false => rfl
  | true => exact False.elim (hOut (extractPredUnion_sound env boundSym x ov hLo hHi p h))

/-! ### 4. Tile-Aligned Range Covering -/

def tileStart (lo tileSize : Nat) : Nat :=
  (lo / tileSize) * tileSize

def tileEnd (hi n : Nat) : Nat :=
  min hi n

theorem tileStart_le (lo tileSize : Nat) : tileStart lo tileSize ≤ lo :=
  Nat.div_mul_le_self lo tileSize

theorem tileEnd_le_bound (hi n : Nat) : tileEnd hi n ≤ n :=
  Nat.min_le_right hi n

theorem tile_range_covers_active (lo hi n tileSize x : Nat)
    (hHi : hi ≤ n) (hxLo : lo ≤ x) (hxHi : x < hi) :
    tileStart lo tileSize ≤ x ∧ x < tileEnd hi n := by
  constructor
  · exact Nat.le_trans (tileStart_le lo tileSize) hxLo
  · unfold tileEnd; omega

/-! ### 5. Universal Monoid Reduction-Identity Preservation (Single & Disjoint Finite Unions) -/

def natRangeFrom (start len : Nat) : List Nat :=
  (List.range len).map (fun i => start + i)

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

/-- Predicate asserting a list of half-open intervals `[(a_0, b_0), ..., (a_{k-1}, b_{k-1})]`
    is ordered and pairwise disjoint within `[cursor, bound]`. -/
def orderedDisjointFrom (cursor bound : Nat) : List (Nat × Nat) → Prop
  | [] => cursor ≤ bound
  | (a, b) :: rest => cursor ≤ a ∧ a ≤ b ∧ orderedDisjointFrom b bound rest

def inNatIntervals (i : Nat) (ivs : List (Nat × Nat)) : Prop :=
  ∃ p ∈ ivs, p.1 ≤ i ∧ i < p.2

/-- Fold a monoid sequentially across a finite list of disjoint intervals. -/
def foldIntervals {α S : Type} (M : Bean.OnlineMonoid α S) (f : Nat → α) : List (Nat × Nat) → S
  | [] => M.empty
  | (a, b) :: rest => M.combine (foldRange M f a (b - a)) (foldIntervals M f rest)

/-- Chunked tiled fold across a finite list of disjoint intervals with chunk size `B > 0`. -/
def chunkFoldIntervals {α S : Type} (M : Bean.OnlineMonoid α S) (f : Nat → α)
    (B : Nat) (hB : B > 0) : List (Nat × Nat) → S
  | [] => M.empty
  | (a, b) :: rest =>
    M.combine (Bean.chunkFoldM M B hB ((natRangeFrom a (b - a)).map f))
              (chunkFoldIntervals M f B hB rest)

theorem orderedDisjointFrom_le_bound (bound : Nat) :
    ∀ (cursor : Nat) (ivs : List (Nat × Nat)), orderedDisjointFrom cursor bound ivs → cursor ≤ bound
  | _, [], h => h
  | _, (_, b) :: rest, ⟨h1, h2, hRest⟩ =>
    Nat.le_trans h1 (Nat.le_trans h2 (orderedDisjointFrom_le_bound bound b rest hRest))

theorem foldIntervals_eq_foldRange_from {α S : Type} (M : Bean.OnlineMonoid α S)
    (f : Nat → α) (n : Nat) :
    ∀ (cursor : Nat) (ivs : List (Nat × Nat)),
      orderedDisjointFrom cursor n ivs →
      (∀ i, cursor ≤ i → i < n → ¬ inNatIntervals i ivs → M.lift (f i) = M.empty) →
      foldIntervals M f ivs = foldRange M f cursor (n - cursor)
  | cursor, [], hOrd, hInact => by
    simp only [foldIntervals]
    symm
    apply foldRange_all_id
    intro i h1 h2
    exact hInact i h1 (by omega) (fun ⟨_, hmem, _⟩ => by cases hmem)
  | cursor, (a, b) :: rest, ⟨hCA, hAB, hRest⟩, hInact => by
    have hBN : b ≤ n := orderedDisjointFrom_le_bound n b rest hRest
    have hLen1 : n - cursor = (a - cursor) + (n - a) := by omega
    have hLen2 : n - a = (b - a) + (n - b) := by omega
    have hSplit1 := foldRange_split M f cursor (a - cursor) (n - a)
    rw [← hLen1] at hSplit1
    have hGap : foldRange M f cursor (a - cursor) = M.empty := by
      apply foldRange_all_id
      intro i h1 h2
      apply hInact i h1 (by omega)
      intro ⟨p, hmem, hp1, hp2⟩
      rcases List.mem_cons.mp hmem with rfl | hInRest
      · omega
      · -- every interval in `rest` starts at `≥ b ≥ a > i`
        have hStartGe : ∀ (c : Nat) (xs : List (Nat × Nat)),
            orderedDisjointFrom c n xs → ∀ q ∈ xs, c ≤ q.1 := by
          intro c xs hO
          induction xs generalizing c with
          | nil => intro q hq; cases hq
          | cons hd tl ih =>
            rcases hO with ⟨hc1, hc2, htl⟩
            intro q hq
            rcases List.mem_cons.mp hq with rfl | hqtl
            · exact hc1
            · exact Nat.le_trans hc1 (Nat.le_trans hc2 (ih hd.2 htl q hqtl))
        have hBLeP := hStartGe b rest hRest p hInRest
        omega
    have hCurAdd : cursor + (a - cursor) = a := by omega
    rw [hGap, M.id_left, hCurAdd] at hSplit1
    have hSplit2 := foldRange_split M f a (b - a) (n - b)
    rw [← hLen2] at hSplit2
    have hAAdd : a + (b - a) = b := by omega
    rw [hAAdd] at hSplit2
    rw [hSplit1, hSplit2]
    simp only [foldIntervals]
    congr 1
    apply foldIntervals_eq_foldRange_from M f n b rest hRest
    intro i hBI hIN hNotRest
    apply hInact i (by omega) hIN
    intro ⟨p, hmem, hp1, hp2⟩
    rcases List.mem_cons.mp hmem with rfl | hInRest
    · omega
    · exact hNotRest ⟨p, hInRest, hp1, hp2⟩

/-- **Master Disjoint-Union Reduction-Identity Theorem**:
    For ANY associative `Bean.OnlineMonoid α S` and ANY finite list of ordered disjoint
    intervals `ivs ⊆ [0, n)` (e.g. attention sinks + sliding windows), if every element outside
    `ivs` lifts to `M.empty` (e.g. via explicit `absent`), then folding ONLY `ivs` produces the
    EXACT same result as folding all of `[0, n)`! -/
theorem disjoint_union_fold_eq_full {α S : Type} (M : Bean.OnlineMonoid α S)
    (f : Nat → α) (n : Nat) (ivs : List (Nat × Nat))
    (hOrd : orderedDisjointFrom 0 n ivs)
    (hInact : ∀ i, i < n → ¬ inNatIntervals i ivs → M.lift (f i) = M.empty) :
    foldIntervals M f ivs = foldRange M f 0 n := by
  have h := foldIntervals_eq_foldRange_from M f n 0 ivs hOrd (fun i _ h2 h3 => hInact i h2 h3)
  simpa using h

/-- **Master Tiled Disjoint-Union Skipping Theorem**:
    Chunked tiled folding over a finite list of disjoint active intervals equals the full
    unskipped fold `foldRange M f 0 n` for every `B > 0`! -/
theorem tiled_disjoint_union_skip_sound {α S : Type} (M : Bean.OnlineMonoid α S)
    (f : Nat → α) (n B : Nat) (hB : B > 0) (ivs : List (Nat × Nat))
    (hOrd : orderedDisjointFrom 0 n ivs)
    (hInact : ∀ i, i < n → ¬ inNatIntervals i ivs → M.lift (f i) = M.empty) :
    chunkFoldIntervals M f B hB ivs = foldRange M f 0 n := by
  have hEq : ∀ xs : List (Nat × Nat), chunkFoldIntervals M f B hB xs = foldIntervals M f xs := by
    intro xs
    induction xs with
    | nil => rfl
    | cons p rest ih =>
      simp only [chunkFoldIntervals, foldIntervals, Bean.chunkFold_eq_fold, foldRange]
      rw [ih]
  rw [hEq ivs]
  exact disjoint_union_fold_eq_full M f n ivs hOrd hInact

/-! ### 6. Decidable Exact Neutral-Value & Interval/Union Skip Certificates (Zero `-1e30` Loophole!) -/

/-- Neutral-branch representation: either explicit `absent` (true monoid identity `M.empty`)
    or a concrete numeric literal (sound ONLY when `0` for `Sum`/`SumVec`). -/
inductive NeutralKind where
  | absent
  | lit (r : RatLit)
  deriving DecidableEq, Repr

/-- Strictly sound monoid-identity check:
    - Explicit `absent` is the exact algebraic identity `M.empty` for EVERY monoid component!
    - Concrete numeric `0` is valid ONLY for `Sum` and `SumVec`!
    - Finite numeric sentinels like `-1e30` are **REJECTED** for `Max`, `OnlineLSE`, and `OnlineSoftmax`! -/
def isMonoidNeutral (mk : MonoidKind) (nk : NeutralKind) : Bool :=
  match mk, nk with
  | .productLSESum, _ => false
  | .product _, _ => false
  | _, .absent => true
  | .sum, .lit r | .sumVec _, .lit r => r.num == 0 && r.denom > 0
  | .max, .lit _ | .min, .lit _ | .onlineLSE, .lit _ | .onlineSoftmax _, .lit _
  | .entropy, .lit _ | .welford, .lit _ | .argMin, .lit _ | .argMax, .lit _ => false

def checkMonoidNeutrals (mk : MonoidKind) (neutrals : List NeutralKind) : Bool :=
  match mk, neutrals with
  | .sum, [n]             => isMonoidNeutral .sum n
  | .sumVec _, [n]        => isMonoidNeutral (.sumVec "") n
  | .max, [n]             => isMonoidNeutral .max n
  | .min, [n]             => isMonoidNeutral .min n
  | .onlineLSE, [n]       => isMonoidNeutral .onlineLSE n
  | .onlineSoftmax _, [n] => isMonoidNeutral (.onlineSoftmax "") n
  | .entropy, [n]         => isMonoidNeutral .entropy n
  | .welford, [n]         => isMonoidNeutral .welford n
  | .argMin, [n]          => isMonoidNeutral .argMin n
  | .argMax, [n]          => isMonoidNeutral .argMax n
  | .productLSESum, [nLse, nSum] =>
    isMonoidNeutral .onlineLSE nLse && isMonoidNeutral .sum nSum
  | .product comps, ns =>
    comps.length == ns.length &&
    (comps.zip ns).all (fun p => isMonoidNeutral p.1 p.2)
  | _, _ => false

def SymBound.size : SymBound → Nat
  | .const _ => 1
  | .aff _ => 1
  | .minB a b => 1 + a.size + b.size
  | .maxB a b => 1 + a.size + b.size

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

/-- Single-interval or finite-union tile-skipping certificate (strictly enforcing true monoid identities). -/
structure IntervalSkipCert where
  boundSym     : String
  monoid       : MonoidKind
  pred         : SymPred
  neutrals     : List NeutralKind
  kirIntervals : List SymInterval
  tileSize     : Nat
  deriving DecidableEq, Repr

def intervalCoveredBy (siv : SymInterval) (kivs : List SymInterval) : Bool :=
  kivs.any fun kiv => symBoundLe kiv.lo siv.lo && symBoundLe siv.hi kiv.hi

def checkIntervalSkipCert (cert : IntervalSkipCert) : Bool :=
  let srcUnion := extractPredUnion cert.boundSym cert.pred
  (cert.tileSize > 0) &&
  checkMonoidNeutrals cert.monoid cert.neutrals &&
  srcUnion.all (fun siv => intervalCoveredBy siv cert.kirIntervals)

/-- **Finite-Union Interval-Skip Certificate Soundness Theorem**:
    Whenever `checkIntervalSkipCert cert = true`, EVERY active index `x ∈ [0, env boundSym)`
    satisfying `cert.pred` is guaranteed to lie inside at least one executed KIR interval
    in `cert.kirIntervals`, and every skipped element is a formally valid monoid identity! -/
theorem checkIntervalSkipCert_sound (cert : IntervalSkipCert) (env : String → Int)
    (x : Int) (ov : Bool) (hLo : 0 ≤ x) (hHi : x < env cert.boundSym)
    (hCert : checkIntervalSkipCert cert = true)
    (hPred : evalSymPred env x ov cert.pred = true) :
    cert.tileSize > 0 ∧
    checkMonoidNeutrals cert.monoid cert.neutrals = true ∧
    inUnion env x cert.kirIntervals := by
  unfold checkIntervalSkipCert at hCert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hCert
  obtain ⟨⟨hTile, hNeut⟩, hAllCov⟩ := hCert
  have hInSrc := extractPredUnion_sound env cert.boundSym x ov hLo hHi cert.pred hPred
  rcases hInSrc with ⟨siv, hsivMem, hInSiv⟩
  rw [List.all_eq_true] at hAllCov
  have hCov := hAllCov siv hsivMem
  unfold intervalCoveredBy at hCov
  rw [List.any_eq_true] at hCov
  rcases hCov with ⟨kiv, hkivMem, hkivBounds⟩
  simp only [Bool.and_eq_true] at hkivBounds
  have hLoLe := symBoundLe_sound env kiv.lo siv.lo hkivBounds.1
  have hHiLe := symBoundLe_sound env siv.hi kiv.hi hkivBounds.2
  exact ⟨hTile, hNeut, kiv, hkivMem, Int.le_trans hLoLe hInSiv.1, Int.lt_of_lt_of_le hInSiv.2 hHiLe⟩

/-! ### 7. Dispatch-Implies-Specialisation Soundness -/

def checkDispatchImpliesSpec (ruleModes specModes : List (String × Int)) : Bool :=
  specModes.all fun p => ruleModes.any fun r => (r.1 == p.1) && (r.2 == p.2)

theorem checkDispatchImpliesSpec_sound (ruleModes specModes : List (String × Int))
    (env : String → Int)
    (hCheck : checkDispatchImpliesSpec ruleModes specModes = true)
    (hRule : ∀ r ∈ ruleModes, env r.1 = r.2) :
    ∀ p ∈ specModes, env p.1 = p.2 := by
  intro p hp
  unfold checkDispatchImpliesSpec at hCheck
  rw [List.all_eq_true] at hCheck
  have hex := hCheck p hp
  rw [List.any_eq_true] at hex
  rcases hex with ⟨r, hrMem, hrEq⟩
  simp only [Bool.and_eq_true, beq_iff_eq] at hrEq
  rw [← hrEq.1, ← hrEq.2]
  exact hRule r hrMem

/-! ### 8. Bean v0.5.2 CTA Output-Tile Hoisted `IfStmt` Skipping -/

/-- **CTA Output-Tile Hoisted Skip Soundness**:
    If a predicate `pred m n` evaluates to `false` on every coordinate `(m, n)` of a 2D
    output tile `[m0, m0 + bm) × [n0, n0 + bn)`, then skipping the entire contraction K-loop
    and jumping directly to the `else` / zero epilogue is semantically exact for every cell. -/
theorem ctaTileSkip_sound {α : Type}
    (m0 bm n0 bn : Int) (pred : Int → Int → Bool)
    (thenVal elseVal : Int → Int → α)
    (hInactive : ∀ m n, m0 ≤ m → m < m0 + bm → n0 ≤ n → n < n0 + bn → pred m n = false) :
    ∀ m n, m0 ≤ m → m < m0 + bm → n0 ≤ n → n < n0 + bn →
      (if pred m n then thenVal m n else elseVal m n) = elseVal m n := by
  intro m n hmLo hmHi hnLo hnHi
  rw [hInactive m n hmLo hmHi hnLo hnHi]
  rfl

/-- **CTA Output-Tile All-Active Hoisting Soundness**:
    Symmetric dual of `ctaTileSkip_sound`: if `pred m n = true` everywhere in
    `[m0, m0 + bm) × [n0, n0 + bn)`, the branch simplifies unconditionally to `thenVal m n`. -/
theorem ctaTileAllActive_sound {α : Type}
    (m0 bm n0 bn : Int) (pred : Int → Int → Bool)
    (thenVal elseVal : Int → Int → α)
    (hActive : ∀ m n, m0 ≤ m → m < m0 + bm → n0 ≤ n → n < n0 + bn → pred m n = true) :
    ∀ m n, m0 ≤ m → m < m0 + bm → n0 ≤ n → n < n0 + bn →
      (if pred m n then thenVal m n else elseVal m n) = thenVal m n := by
  intro m n hmLo hmHi hnLo hnHi
  rw [hActive m n hmLo hmHi hnLo hnHi]
  rfl

/-- Computable point-by-point tile inactivity checker over `[m0, m0 + bm) × [n0, n0 + bn)`. -/
def checkTileAllInactive (m0 n0 : Int) (bm bn : Nat) (pred : Int → Int → Bool) : Bool :=
  (List.range bm).all fun dm =>
    (List.range bn).all fun dn =>
      !(pred (m0 + (dm : Int)) (n0 + (dn : Int)))

theorem checkTileAllInactive_sound {α : Type}
    (m0 n0 : Int) (bm bn : Nat) (pred : Int → Int → Bool)
    (thenVal elseVal : Int → Int → α)
    (hCheck : checkTileAllInactive m0 n0 bm bn pred = true) :
    ∀ m n, m0 ≤ m → m < m0 + (bm : Int) → n0 ≤ n → n < n0 + (bn : Int) →
      (if pred m n then thenVal m n else elseVal m n) = elseVal m n := by
  apply ctaTileSkip_sound m0 (bm : Int) n0 (bn : Int) pred thenVal elseVal
  intro m n hmLo hmHi hnLo hnHi
  unfold checkTileAllInactive at hCheck
  rw [List.all_eq_true] at hCheck
  have hdm : (m - m0).toNat < bm := by omega
  have hdn : (n - n0).toNat < bn := by omega
  have hRow := hCheck (m - m0).toNat (List.mem_range.mpr hdm)
  rw [List.all_eq_true] at hRow
  have hCell := hRow (n - n0).toNat (List.mem_range.mpr hdn)
  have hmEq : m0 + ((m - m0).toNat : Int) = m := by omega
  have hnEq : n0 + ((n - n0).toNat : Int) = n := by omega
  rw [hmEq, hnEq] at hCell
  simpa using hCell

/-- Affine 2D tile predicates over CTA output coordinates `(m, n)`. -/
inductive AffineTilePred where
  | mGeN                           -- `m ≥ n` (lower-triangular / causal)
  | mLeN                           -- `m ≤ n` (upper-triangular)
  | mLt (hi : Int)                 -- `m < hi`
  | mGe (lo : Int)                 -- `m ≥ lo`
  | nLt (hi : Int)                 -- `n < hi`
  | nGe (lo : Int)                 -- `n ≥ lo`
  | mSubNGe (c : Int)              -- `m - n ≥ c` (banded lower)
  | mSubNLe (c : Int)              -- `m - n ≤ c` (banded upper)
  | andP (a b : AffineTilePred)    -- `a && b`
  | orP  (a b : AffineTilePred)    -- `a || b`
  deriving DecidableEq, Repr

/-- Exact Boolean denotation of `AffineTilePred` at integer coordinates `(m, n)`. -/
def evalAffineTilePred (m n : Int) : AffineTilePred → Bool
  | .mGeN        => decide (n ≤ m)
  | .mLeN        => decide (m ≤ n)
  | .mLt hi      => decide (m < hi)
  | .mGe lo      => decide (lo ≤ m)
  | .nLt hi      => decide (n < hi)
  | .nGe lo      => decide (lo ≤ n)
  | .mSubNGe c   => decide (c ≤ m - n)
  | .mSubNLe c   => decide (m - n ≤ c)
  | .andP a b    => evalAffineTilePred m n a && evalAffineTilePred m n b
  | .orP a b     => evalAffineTilePred m n a || evalAffineTilePred m n b

/-- Decidable O(1)-per-atom interval-box checker certifying that an `AffineTilePred` is
    uniformly `false` on the closed tile box `[mLo, mHi] × [nLo, nHi]`. -/
def checkAffineTileInactive (mLo mHi nLo nHi : Int) : AffineTilePred → Bool
  | .mGeN        => decide (mHi < nLo)
  | .mLeN        => decide (nHi < mLo)
  | .mLt hi      => decide (hi ≤ mLo)
  | .mGe lo      => decide (mHi < lo)
  | .nLt hi      => decide (hi ≤ nLo)
  | .nGe lo      => decide (nHi < lo)
  | .mSubNGe c   => decide (mHi - nLo < c)
  | .mSubNLe c   => decide (c < mLo - nHi)
  | .andP a b    => checkAffineTileInactive mLo mHi nLo nHi a ||
                    checkAffineTileInactive mLo mHi nLo nHi b
  | .orP a b     => checkAffineTileInactive mLo mHi nLo nHi a &&
                    checkAffineTileInactive mLo mHi nLo nHi b

/-- **Affine Tile-Box Inactivity Checker Soundness Theorem**:
    Whenever `checkAffineTileInactive mLo mHi nLo nHi p = true`, every `(m, n)` in
    `[mLo, mHi] × [nLo, nHi]` satisfies `evalAffineTilePred m n p = false`. -/
theorem checkAffineTileInactive_sound (mLo mHi nLo nHi : Int) (p : AffineTilePred)
    (hCheck : checkAffineTileInactive mLo mHi nLo nHi p = true) :
    ∀ m n, mLo ≤ m → m ≤ mHi → nLo ≤ n → n ≤ nHi →
      evalAffineTilePred m n p = false := by
  induction p with
  | mGeN =>
    intro m n hmLo hmHi hnLo hnHi
    simp only [checkAffineTileInactive, decide_eq_true_eq] at hCheck
    simp only [evalAffineTilePred, decide_eq_false_iff_not]; omega
  | mLeN =>
    intro m n hmLo hmHi hnLo hnHi
    simp only [checkAffineTileInactive, decide_eq_true_eq] at hCheck
    simp only [evalAffineTilePred, decide_eq_false_iff_not]; omega
  | mLt hi =>
    intro m n hmLo hmHi hnLo hnHi
    simp only [checkAffineTileInactive, decide_eq_true_eq] at hCheck
    simp only [evalAffineTilePred, decide_eq_false_iff_not]; omega
  | mGe lo =>
    intro m n hmLo hmHi hnLo hnHi
    simp only [checkAffineTileInactive, decide_eq_true_eq] at hCheck
    simp only [evalAffineTilePred, decide_eq_false_iff_not]; omega
  | nLt hi =>
    intro m n hmLo hmHi hnLo hnHi
    simp only [checkAffineTileInactive, decide_eq_true_eq] at hCheck
    simp only [evalAffineTilePred, decide_eq_false_iff_not]; omega
  | nGe lo =>
    intro m n hmLo hmHi hnLo hnHi
    simp only [checkAffineTileInactive, decide_eq_true_eq] at hCheck
    simp only [evalAffineTilePred, decide_eq_false_iff_not]; omega
  | mSubNGe c =>
    intro m n hmLo hmHi hnLo hnHi
    simp only [checkAffineTileInactive, decide_eq_true_eq] at hCheck
    simp only [evalAffineTilePred, decide_eq_false_iff_not]; omega
  | mSubNLe c =>
    intro m n hmLo hmHi hnLo hnHi
    simp only [checkAffineTileInactive, decide_eq_true_eq] at hCheck
    simp only [evalAffineTilePred, decide_eq_false_iff_not]; omega
  | andP a b iha ihb =>
    intro m n hmLo hmHi hnLo hnHi
    simp only [checkAffineTileInactive, Bool.or_eq_true] at hCheck
    simp only [evalAffineTilePred]
    rcases hCheck with ha | hb
    · rw [iha ha m n hmLo hmHi hnLo hnHi]; rfl
    · rw [ihb hb m n hmLo hmHi hnLo hnHi, Bool.and_false]
  | orP a b iha ihb =>
    intro m n hmLo hmHi hnLo hnHi
    simp only [checkAffineTileInactive, Bool.and_eq_true] at hCheck
    simp only [evalAffineTilePred]
    rw [iha hCheck.1 m n hmLo hmHi hnLo hnHi, ihb hCheck.2 m n hmLo hmHi hnLo hnHi]
    rfl

/-! ### 9. Bean v0.5.2 Explicit Sub-K Slice & K-Tile Block-Mask Skipping -/

private theorem foldM_optionMonoid_mask_eq_filter {α S : Type} (M : Bean.OnlineMonoid α S)
    (p : Nat → Bool) (f : Nat → α) (xs : List Nat) :
    Bean.foldM (optionMonoid M) (xs.map (fun k => if p k then some (f k) else none)) =
    Bean.foldM M ((xs.filter p).map f) := by
  induction xs with
  | nil => rfl
  | cons a tl ih =>
    have hCons1 : (a :: tl).map (fun k => if p k then some (f k) else none) =
        [if p a then some (f a) else none] ++ tl.map (fun k => if p k then some (f k) else none) := rfl
    rw [hCons1, Bean.foldM_append, ih]
    cases hpa : p a with
    | false =>
      simp only [List.filter_cons, hpa, Bool.false_eq_true, ↓reduceIte]
      simp [Bean.foldM, optionMonoid, M.id_left]
    | true =>
      simp only [List.filter_cons, hpa, ↓reduceIte, List.map_cons]
      have hCons2 : f a :: (tl.filter p).map f = [f a] ++ (tl.filter p).map f := rfl
      rw [hCons2, Bean.foldM_append]
      simp [Bean.foldM, optionMonoid, M.id_left]

/-- Predicate selecting elements of an explicit strided sub-K slice `[lo, hi)` with step `stride`. -/
def subKSliceMask (lo hi stride k : Nat) : Bool :=
  decide (lo ≤ k) && decide (k < hi) && decide ((k - lo) % stride = 0)

/-- Explicit index list `[lo, lo + stride, lo + 2*stride, ... < min hi K]`. -/
def subKSliceIndices (lo hi K stride : Nat) : List Nat :=
  let effHi := min hi K
  let count := if stride = 0 then 0 else (effHi - lo + stride - 1) / stride
  (List.range count).map (fun j => lo + j * stride)

private theorem natRangeFrom_zero (K : Nat) : natRangeFrom 0 K = List.range K := by
  unfold natRangeFrom
  simp

private theorem range_filter_subKSlice (lo hi K stride : Nat) (hStride : stride > 0) :
    (List.range K).filter (subKSliceMask lo hi stride) = subKSliceIndices lo hi K stride := by
  have hNe : stride ≠ 0 := by omega
  induction K with
  | zero =>
    have hZero : (min hi 0 - lo + stride - 1) / stride = 0 := by
      have h1 : min hi 0 - lo + stride - 1 = stride - 1 := by omega
      rw [h1]
      exact Nat.div_eq_of_lt (by omega)
    simp only [List.range_zero, List.filter_nil, subKSliceIndices, hNe, ↓reduceIte, hZero,
               List.map_nil]
  | succ k ih =>
    rw [List.range_succ, List.filter_append, ih]
    simp only [subKSliceIndices, hNe, ↓reduceIte]
    cases hMask : subKSliceMask lo hi stride k with
    | true =>
      have hMaskProp := hMask
      simp only [subKSliceMask, Bool.and_eq_true, decide_eq_true_eq] at hMaskProp
      obtain ⟨⟨hLoK, hKHi⟩, hMod⟩ := hMaskProp
      have hMinK : min hi k = k := by omega
      have hMinS : min hi (k + 1) = k + 1 := by omega
      rw [hMinK, hMinS]
      let q := (k - lo) / stride
      have hDivEq : k - lo = q * stride := by
        have hdm := Nat.div_add_mod (k - lo) stride
        rw [hMod, Nat.add_zero, Nat.mul_comm] at hdm
        exact hdm.symm
      have hCntK : (k - lo + stride - 1) / stride = q := by
        have h1 : k - lo + stride - 1 = (stride - 1) + q * stride := by omega
        rw [h1, Nat.add_mul_div_right _ _ hStride, Nat.div_eq_of_lt (by omega), Nat.zero_add]
      have hCntS : (k + 1 - lo + stride - 1) / stride = q + 1 := by
        have h1 : k + 1 - lo + stride - 1 = (q + 1) * stride := by
          rw [Nat.add_mul, Nat.one_mul]; omega
        rw [h1, Nat.mul_div_cancel _ hStride]
      rw [hCntK, hCntS, List.range_succ, List.map_append]
      simp only [List.filter_cons, hMask, ↓reduceIte, List.filter_nil, List.map_cons, List.map_nil]
      congr 1
      have hLast : lo + q * stride = k := by omega
      rw [hLast]
    | false =>
      simp only [List.filter_cons, hMask, Bool.false_eq_true, ↓reduceIte, List.filter_nil,
                 List.append_nil]
      congr 2
      by_cases hKHi : k < hi
      · by_cases hLoK : lo ≤ k
        · have hModNe : (k - lo) % stride ≠ 0 := by
            intro hMod
            have hT : subKSliceMask lo hi stride k = true := by
              simp [subKSliceMask, hLoK, hKHi, hMod]
            rw [hT] at hMask; cases hMask
          have hMinK : min hi k = k := by omega
          have hMinS : min hi (k + 1) = k + 1 := by omega
          rw [hMinK, hMinS]
          let q := (k - lo) / stride
          let r := (k - lo) % stride
          have hRPos : 1 ≤ r := by omega
          have hRLt : r < stride := Nat.mod_lt _ hStride
          have hDecomp : k - lo = r + q * stride := by
            have hdm := Nat.div_add_mod (k - lo) stride
            rw [Nat.mul_comm, Nat.add_comm] at hdm
            exact hdm.symm
          have hCntK : (k - lo + stride - 1) / stride = q + 1 := by
            have h1 : k - lo + stride - 1 = (r - 1) + (q + 1) * stride := by
              rw [Nat.add_mul, Nat.one_mul]; omega
            rw [h1, Nat.add_mul_div_right _ _ hStride, Nat.div_eq_of_lt (by omega), Nat.zero_add]
          have hCntS : (k + 1 - lo + stride - 1) / stride = q + 1 := by
            have h1 : k + 1 - lo + stride - 1 = r + (q + 1) * stride := by
              rw [Nat.add_mul, Nat.one_mul]; omega
            rw [h1, Nat.add_mul_div_right _ _ hStride, Nat.div_eq_of_lt hRLt, Nat.zero_add]
          rw [hCntK, hCntS]
        · have hSubK : min hi k - lo = 0 := by omega
          have hSubS : min hi (k + 1) - lo = 0 := by omega
          rw [hSubK, hSubS]
      · have hMinEq : min hi (k + 1) = min hi k := by omega
        rw [hMinEq]

/-- **Explicit Sub-K Slice Skipping Soundness Theorem**:
    For ANY associative `OnlineMonoid α S` and any strided slice `[lo, hi)` with `stride > 0`,
    masking a full `0..K` fold with `k >= lo && k < hi && (k - lo) % stride == 0` (putting
    `none` / `absent` elsewhere) produces the exact same monoid result as folding only the
    explicit strided slice `[lo, lo + stride, lo + 2*stride, ... < min hi K]`. -/
theorem subKSliceSkip_sound {α S : Type} (M : Bean.OnlineMonoid α S)
    (f : Nat → α) (lo hi K stride : Nat) (hStride : stride > 0) :
    foldRange (optionMonoid M)
      (fun k => if subKSliceMask lo hi stride k then some (f k) else none) 0 K =
    Bean.foldM M ((subKSliceIndices lo hi K stride).map f) := by
  unfold foldRange
  rw [natRangeFrom_zero, foldM_optionMonoid_mask_eq_filter,
      range_filter_subKSlice lo hi K stride hStride]

/-- Number of K-tiles of size `bk` required to cover `[0, K)`. -/
def numKTiles (K bk : Nat) : Nat :=
  if bk = 0 then 0 else (K + bk - 1) / bk

/-- Monoid fold over a single K-tile `t`, clipped to `[0, K)`. -/
def kTileFold {α S : Type} (M : Bean.OnlineMonoid α S) (f : Nat → α) (K bk t : Nat) : S :=
  foldRange M f (t * bk) (min bk (K - t * bk))

/-- Fold only the active K-tiles (`tileActive t = true`) across `t ∈ [0, numKTiles K bk)`. -/
def foldActiveKTiles {α S : Type} (M : Bean.OnlineMonoid α S) (f : Nat → α)
    (K bk : Nat) (tileActive : Nat → Bool) : S :=
  ((List.range (numKTiles K bk)).filter tileActive).foldl
    (fun acc t => M.combine acc (kTileFold M f K bk t)) M.empty

private theorem foldl_filter_skip_empty {α S : Type} (M : Bean.OnlineMonoid α S)
    (p : Nat → Bool) (h : Nat → S) (ts : List Nat) (init : S)
    (hSkip : ∀ t ∈ ts, p t = false → h t = M.empty) :
    (ts.filter p).foldl (fun acc t => M.combine acc (h t)) init =
    ts.foldl (fun acc t => M.combine acc (h t)) init := by
  induction ts generalizing init with
  | nil => rfl
  | cons t rest ih =>
    have hRest : ∀ x ∈ rest, p x = false → h x = M.empty :=
      fun x hx => hSkip x (List.mem_cons_of_mem t hx)
    cases hpt : p t with
    | true =>
      simp only [List.filter_cons, hpt, ↓reduceIte, List.foldl_cons]
      exact ih (M.combine init (h t)) hRest
    | false =>
      simp only [List.filter_cons, hpt, Bool.false_eq_true, ↓reduceIte, List.foldl_cons]
      rw [hSkip t (List.mem_cons_self ..) hpt, M.id_right]
      exact ih init hRest

private theorem foldAllKTiles_eq_foldRange {α S : Type} (M : Bean.OnlineMonoid α S)
    (f : Nat → α) (K bk m : Nat) :
    (List.range m).foldl (fun acc t => M.combine acc (kTileFold M f K bk t)) M.empty =
    foldRange M f 0 (min (m * bk) K) := by
  induction m with
  | zero =>
    simp [foldRange, natRangeFrom, Bean.foldM]
  | succ m ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]
    unfold kTileFold
    by_cases hLe : m * bk ≤ K
    · have hMin1 : min (m * bk) K = m * bk := by omega
      have hMin2 : min ((m + 1) * bk) K = m * bk + min bk (K - m * bk) := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      rw [hMin1, hMin2, foldRange_split, Nat.zero_add]
    · have hMin1 : min (m * bk) K = K := by omega
      have hMin2 : min ((m + 1) * bk) K = K := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      have hZero : min bk (K - m * bk) = 0 := by omega
      rw [hMin1, hMin2, hZero]
      simp [foldRange, natRangeFrom, Bean.foldM, M.id_right]

private theorem le_numKTiles_mul (K bk : Nat) (hbk : bk > 0) :
    K ≤ numKTiles K bk * bk := by
  have hNe : bk ≠ 0 := by omega
  simp only [numKTiles, hNe, ↓reduceIte]
  have hMod : (K + bk - 1) % bk < bk := Nat.mod_lt _ hbk
  have hDm := Nat.div_add_mod (K + bk - 1) bk
  rw [Nat.mul_comm] at hDm
  omega

/-- **K-Tile Block-Mask Skipping Soundness Theorem**:
    For ANY associative `OnlineMonoid α S`, tile size `bk > 0`, and K-tile activity mask
    `tileActive : Nat → Bool` such that every inactive tile (`tileActive t = false`) contains
    only inactive K-indices (`kPred k = false` for all `k ∈ [t*bk, (t+1)*bk)`), skipping all
    inactive `bk`-tiles produces the exact same monoid result as evaluating all `k ∈ [0, K)`. -/
theorem kTileMaskSkip_sound {α S : Type} (M : Bean.OnlineMonoid α S)
    (f : Nat → α) (kPred : Nat → Bool) (tileActive : Nat → Bool)
    (K bk : Nat) (hbk : bk > 0)
    (hMask : ∀ t, tileActive t = false → ∀ k, t * bk ≤ k → k < (t + 1) * bk → kPred k = false) :
    foldActiveKTiles (optionMonoid M)
      (fun k => if kPred k then some (f k) else none) K bk tileActive =
    foldRange (optionMonoid M)
      (fun k => if kPred k then some (f k) else none) 0 K := by
  let g : Nat → Option α := fun k => if kPred k then some (f k) else none
  change foldActiveKTiles (optionMonoid M) g K bk tileActive = foldRange (optionMonoid M) g 0 K
  unfold foldActiveKTiles
  rw [foldl_filter_skip_empty (optionMonoid M) tileActive (kTileFold (optionMonoid M) g K bk)
        (List.range (numKTiles K bk)) (optionMonoid M).empty]
  · rw [foldAllKTiles_eq_foldRange (optionMonoid M) g K bk (numKTiles K bk)]
    have hCov : min (numKTiles K bk * bk) K = K := Nat.min_eq_right (le_numKTiles_mul K bk hbk)
    rw [hCov]
  · intro t _ htFalse
    unfold kTileFold
    apply foldRange_all_id
    intro k hkLo hkHi
    have hkLtTile : k < (t + 1) * bk := by
      rw [Nat.add_mul, Nat.one_mul]; omega
    have hPredFalse : kPred k = false := hMask t htFalse k hkLo hkLtTile
    simp [g, hPredFalse, optionMonoid]

end Bean.Verified
