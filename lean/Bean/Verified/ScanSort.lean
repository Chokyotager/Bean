import Bean.Monoid

/-!
# Bean.Verified.ScanSort — Formal Proofs for Parallel Scans, Compaction, Radix Sort & TopK

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`, zero custom axioms).

Formalizes and proves:
  1. `AssocMonoid α` and bridge to `Bean.OnlineMonoid`.
  2. `linearRecurrenceOp` `(a, b) ∘ (c, d) = (c * a, c * b + d)` associativity & identity `(1, 0)`
     over any abstract `CommRing R` (Mamba-2 / Gated DeltaNet / parallel SSM recurrence), plus
     exact equivalence to sequential SSM recurrence `h_t = a_t * h_{t-1} + b_t`.
  3. `segmentedOp` `(f1, v1) ∘ (f2, v2) = (f1 || f2, if f2 then v2 else op v1 v2)` associativity
     and identity `(false, e)` for ANY `AssocMonoid α`.
  4. Exact equivalence of:
       - Kogge-Stone parallel prefix (`koggeStone_eq_seqScan`)
       - Blelloch up-sweep / down-sweep (`blelloch_eq_seqScan`, `blellochIncl_eq_seqScan`)
       - Hierarchical two-level block scan (`hierarchicalScan_eq_seqScan`, `hierarchicalScanExcl_eq_seqScan`)
     against sequential left-fold specifications for arbitrary list lengths.
  5. Indexed exclusive-prefix-sum stream compaction order & membership preservation
     (`streamCompact_eq_filter`).
  6. Deterministic tie-breaking total order (`KeyIdx` ascending & descending with index ascending),
     LSD counting-pass stability (`countingPass_stable`), multi-pass radix sort sortedness,
     permutation & stability (`radixSort_sorted_and_stable`), and parallel TopK determinism &
     correctness (`topk_eq_take_sort`).
-/

namespace Bean.Verified

/-! ### 1. Associative Monoids -/

/-- Associative monoid `(α, op, id)`. -/
structure AssocMonoid (α : Type) where
  op       : α → α → α
  id       : α
  assoc    : ∀ a b c, op (op a b) c = op a (op b c)
  id_left  : ∀ a, op id a = a
  id_right : ∀ a, op a id = a

/-- Bridge to `Bean.OnlineMonoid`. -/
def AssocMonoid.toOnlineMonoid {α : Type} (M : AssocMonoid α) : Bean.OnlineMonoid α α where
  empty    := M.id
  lift x   := x
  combine  := M.op
  assoc    := M.assoc
  id_left  := M.id_left
  id_right := M.id_right

/-- Natural-number addition monoid (used for prefix-sum compaction & histograms). -/
def natAddMonoid : AssocMonoid Nat where
  op       := Nat.add
  id       := 0
  assoc    := Nat.add_assoc
  id_left  := Nat.zero_add
  id_right := Nat.add_zero

/-- Sequential left-fold over a list using `M.op` and `M.id`. -/
def foldOp {α : Type} (M : AssocMonoid α) (xs : List α) : α :=
  xs.foldl M.op M.id

private theorem foldl_op_shift {α : Type} (M : AssocMonoid α) (init : α) (xs : List α) :
    xs.foldl M.op init = M.op init (foldOp M xs) := by
  induction xs generalizing init with
  | nil => simp [foldOp, M.id_right]
  | cons a tl ih =>
    simp only [foldOp, List.foldl_cons]
    rw [ih (M.op init a), ih (M.op M.id a), M.id_left, M.assoc]

theorem foldOp_nil {α : Type} (M : AssocMonoid α) : foldOp M [] = M.id := rfl

theorem foldOp_singleton {α : Type} (M : AssocMonoid α) (a : α) :
    foldOp M [a] = a := by
  simp [foldOp, M.id_left]

theorem foldOp_cons {α : Type} (M : AssocMonoid α) (a : α) (tl : List α) :
    foldOp M (a :: tl) = M.op a (foldOp M tl) := by
  simp only [foldOp, List.foldl_cons, M.id_left]
  exact foldl_op_shift M a tl

theorem foldOp_append {α : Type} (M : AssocMonoid α) (xs ys : List α) :
    foldOp M (xs ++ ys) = M.op (foldOp M xs) (foldOp M ys) := by
  unfold foldOp
  rw [List.foldl_append]
  exact foldl_op_shift M _ ys

/-! ### 2. Abstract Commutative Ring & Linear Recurrence Operator (Mamba-2 / SSM) -/

/-- Abstract commutative ring interface (typeclass parameter — zero global axioms). -/
class CommRing (R : Type) where
  zero      : R
  one       : R
  add       : R → R → R
  mul       : R → R → R
  neg       : R → R
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm  : ∀ a b, add a b = add b a
  zero_add  : ∀ a, add zero a = a
  add_zero  : ∀ a, add a zero = a
  add_neg   : ∀ a, add a (neg a) = zero
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm  : ∀ a b, mul a b = mul b a
  one_mul   : ∀ a, mul one a = a
  mul_one   : ∀ a, mul a one = a
  zero_mul  : ∀ a, mul zero a = zero
  mul_zero  : ∀ a, mul a zero = zero
  left_distrib  : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  right_distrib : ∀ a b c, mul (add a b) c = add (mul a c) (mul b c)

/-- Affine linear recurrence composition `(a, b) ∘ (c, d) = (c * a, c * b + d)`
    for parallel Mamba-2 / Gated DeltaNet / SSM prefix scans (`h_t = a_t * h_{t-1} + b_t`). -/
def linearRecurrenceOp {R : Type} [CommRing R] (p q : R × R) : R × R :=
  (CommRing.mul q.1 p.1, CommRing.add (CommRing.mul q.1 p.2) q.2)

/-- Identity element `(1, 0)` for `linearRecurrenceOp`. -/
def linearRecurrenceId {R : Type} [CommRing R] : R × R :=
  (CommRing.one, CommRing.zero)

theorem linearRecurrence_assoc {R : Type} [CommRing R] (p q r : R × R) :
    linearRecurrenceOp (linearRecurrenceOp p q) r =
    linearRecurrenceOp p (linearRecurrenceOp q r) := by
  rcases p with ⟨a, b⟩
  rcases q with ⟨c, d⟩
  rcases r with ⟨e, f⟩
  simp only [linearRecurrenceOp, Prod.mk.injEq]
  constructor
  · rw [CommRing.mul_assoc]
  · rw [CommRing.left_distrib, CommRing.mul_assoc, CommRing.add_assoc]

theorem linearRecurrence_id_left {R : Type} [CommRing R] (p : R × R) :
    linearRecurrenceOp linearRecurrenceId p = p := by
  rcases p with ⟨c, d⟩
  simp only [linearRecurrenceOp, linearRecurrenceId, Prod.mk.injEq]
  exact ⟨CommRing.mul_one c, by rw [CommRing.mul_zero, CommRing.zero_add]⟩

theorem linearRecurrence_id_right {R : Type} [CommRing R] (p : R × R) :
    linearRecurrenceOp p linearRecurrenceId = p := by
  rcases p with ⟨a, b⟩
  simp only [linearRecurrenceOp, linearRecurrenceId, Prod.mk.injEq]
  exact ⟨CommRing.one_mul a, by rw [CommRing.one_mul, CommRing.add_zero]⟩

/-- Associative monoid instance for linear recurrences over any `CommRing R`. -/
def linearRecurrenceMonoid (R : Type) [CommRing R] : AssocMonoid (R × R) where
  op       := linearRecurrenceOp
  id       := linearRecurrenceId
  assoc    := linearRecurrence_assoc
  id_left  := linearRecurrence_id_left
  id_right := linearRecurrence_id_right

/-- Sequential SSM state evolution `h_t = a_t * h_{t-1} + b_t` starting from `h_init`. -/
def seqSSM {R : Type} [CommRing R] (h_init : R) (steps : List (R × R)) : R :=
  steps.foldl (fun h p => CommRing.add (CommRing.mul p.1 h) p.2) h_init

/-- Folding `linearRecurrenceOp` computes the exact sequential SSM recurrence from `h_0 = 0`. -/
theorem foldOp_linearRecurrence_eq_seqSSM {R : Type} [CommRing R] (steps : List (R × R)) :
    (foldOp (linearRecurrenceMonoid R) steps).2 = seqSSM CommRing.zero steps := by
  have hgen : ∀ (st : R × R) (xs : List (R × R)),
      (xs.foldl linearRecurrenceOp st).2 = seqSSM st.2 xs := by
    intro st xs
    induction xs generalizing st with
    | nil => rfl
    | cons p tl ih =>
      simp only [List.foldl_cons, seqSSM]
      exact ih (linearRecurrenceOp st p)
  exact hgen linearRecurrenceId steps

/-! ### 3. Segmented Associative Operator -/

/-- Segmented lift of ANY associative operator `M`:
    `(f1, v1) ∘ (f2, v2) = (f1 || f2, if f2 then v2 else M.op v1 v2)`. -/
def segmentedOp {α : Type} (M : AssocMonoid α) (x y : Bool × α) : Bool × α :=
  (x.1 || y.1, if y.1 then y.2 else M.op x.2 y.2)

/-- Identity element `(false, M.id)` for `segmentedOp`. -/
def segmentedId {α : Type} (M : AssocMonoid α) : Bool × α :=
  (false, M.id)

theorem segmentedOp_assoc {α : Type} (M : AssocMonoid α) (x y z : Bool × α) :
    segmentedOp M (segmentedOp M x y) z = segmentedOp M x (segmentedOp M y z) := by
  rcases x with ⟨f1, v1⟩
  rcases y with ⟨f2, v2⟩
  rcases z with ⟨f3, v3⟩
  cases f2 <;> cases f3 <;> simp [segmentedOp, M.assoc]

theorem segmentedOp_id_left {α : Type} (M : AssocMonoid α) (x : Bool × α) :
    segmentedOp M (segmentedId M) x = x := by
  rcases x with ⟨f, v⟩
  cases f <;> simp [segmentedOp, segmentedId, M.id_left]

theorem segmentedOp_id_right {α : Type} (M : AssocMonoid α) (x : Bool × α) :
    segmentedOp M x (segmentedId M) = x := by
  rcases x with ⟨f, v⟩
  simp [segmentedOp, segmentedId, M.id_right]

/-- Associative monoid instance for segmented operations over ANY `AssocMonoid α`. -/
def segmentedMonoid {α : Type} (M : AssocMonoid α) : AssocMonoid (Bool × α) where
  op       := segmentedOp M
  id       := segmentedId M
  assoc    := segmentedOp_assoc M
  id_left  := segmentedOp_id_left M
  id_right := segmentedOp_id_right M

/-! ### 4. Sequential Scan Specifications & Parallel Prefix Equivalences -/

/-- Sequential inclusive scan helper accumulating running prefix `acc`. -/
def seqScanInclAux {α : Type} (M : AssocMonoid α) (acc : α) : List α → List α
  | [] => []
  | a :: tl =>
    let acc' := M.op acc a
    acc' :: seqScanInclAux M acc' tl

/-- Sequential inclusive left-fold scan: `out[i] = x_0 ⊕ ... ⊕ x_i`. -/
def seqScanIncl {α : Type} (M : AssocMonoid α) (xs : List α) : List α :=
  seqScanInclAux M M.id xs

/-- Sequential exclusive scan helper accumulating running prefix `acc`. -/
def seqScanExclAux {α : Type} (M : AssocMonoid α) (acc : α) : List α → List α
  | [] => []
  | a :: tl => acc :: seqScanExclAux M (M.op acc a) tl

/-- Sequential exclusive left-fold scan: `out[i] = x_0 ⊕ ... ⊕ x_{i-1}` (with `out[0] = M.id`). -/
def seqScanExcl {α : Type} (M : AssocMonoid α) (xs : List α) : List α :=
  seqScanExclAux M M.id xs

theorem seqScanInclAux_length {α : Type} (M : AssocMonoid α) (acc : α) (xs : List α) :
    (seqScanInclAux M acc xs).length = xs.length := by
  induction xs generalizing acc with
  | nil => rfl
  | cons a tl ih => simp [seqScanInclAux, ih]

theorem seqScanIncl_length {α : Type} (M : AssocMonoid α) (xs : List α) :
    (seqScanIncl M xs).length = xs.length :=
  seqScanInclAux_length M M.id xs

theorem seqScanExclAux_length {α : Type} (M : AssocMonoid α) (acc : α) (xs : List α) :
    (seqScanExclAux M acc xs).length = xs.length := by
  induction xs generalizing acc with
  | nil => rfl
  | cons a tl ih => simp [seqScanExclAux, ih]

theorem seqScanExcl_length {α : Type} (M : AssocMonoid α) (xs : List α) :
    (seqScanExcl M xs).length = xs.length :=
  seqScanExclAux_length M M.id xs

theorem seqScanInclAux_shift {α : Type} (M : AssocMonoid α) (p acc : α) (xs : List α) :
    seqScanInclAux M (M.op p acc) xs = (seqScanInclAux M acc xs).map (M.op p) := by
  induction xs generalizing acc with
  | nil => rfl
  | cons a tl ih =>
    simp only [seqScanInclAux, List.map_cons, M.assoc]
    rw [ih (M.op acc a)]

theorem seqScanExclAux_shift {α : Type} (M : AssocMonoid α) (p acc : α) (xs : List α) :
    seqScanExclAux M (M.op p acc) xs = (seqScanExclAux M acc xs).map (M.op p) := by
  induction xs generalizing acc with
  | nil => rfl
  | cons a tl ih =>
    simp only [seqScanExclAux, List.map_cons, M.assoc]
    rw [ih (M.op acc a)]

theorem seqScanInclAux_append {α : Type} (M : AssocMonoid α) (acc : α) (xs ys : List α) :
    seqScanInclAux M acc (xs ++ ys) =
    seqScanInclAux M acc xs ++ seqScanInclAux M (M.op acc (foldOp M xs)) ys := by
  induction xs generalizing acc with
  | nil => simp [seqScanInclAux, foldOp, M.id_right]
  | cons a tl ih =>
    simp only [List.cons_append, seqScanInclAux, foldOp_cons]
    rw [ih (M.op acc a), M.assoc]

theorem seqScanExclAux_append {α : Type} (M : AssocMonoid α) (acc : α) (xs ys : List α) :
    seqScanExclAux M acc (xs ++ ys) =
    seqScanExclAux M acc xs ++ seqScanExclAux M (M.op acc (foldOp M xs)) ys := by
  induction xs generalizing acc with
  | nil => simp [seqScanExclAux, foldOp, M.id_right]
  | cons a tl ih =>
    simp only [List.cons_append, seqScanExclAux, foldOp_cons]
    rw [ih (M.op acc a), M.assoc]

theorem seqScanIncl_append {α : Type} (M : AssocMonoid α) (xs ys : List α) :
    seqScanIncl M (xs ++ ys) =
    seqScanIncl M xs ++ (seqScanIncl M ys).map (M.op (foldOp M xs)) := by
  unfold seqScanIncl
  rw [seqScanInclAux_append, M.id_left]
  have h := seqScanInclAux_shift M (foldOp M xs) M.id ys
  rw [M.id_right] at h
  rw [h]

theorem seqScanExcl_append {α : Type} (M : AssocMonoid α) (xs ys : List α) :
    seqScanExcl M (xs ++ ys) =
    seqScanExcl M xs ++ (seqScanExcl M ys).map (M.op (foldOp M xs)) := by
  unfold seqScanExcl
  rw [seqScanExclAux_append, M.id_left]
  have h := seqScanExclAux_shift M (foldOp M xs) M.id ys
  rw [M.id_right] at h
  rw [h]

theorem seqScanIncl_getElem {α : Type} (M : AssocMonoid α) (xs : List α)
    (i : Nat) (hi : i < (seqScanIncl M xs).length) :
    (seqScanIncl M xs)[i] = foldOp M (xs.take (i + 1)) := by
  have haux : ∀ (acc : α) (ys : List α) (k : Nat) (hk : k < (seqScanInclAux M acc ys).length),
      (seqScanInclAux M acc ys)[k] = M.op acc (foldOp M (ys.take (k + 1))) := by
    intro acc ys
    induction ys generalizing acc with
    | nil => intro k hk; simp [seqScanInclAux] at hk
    | cons a tl ih =>
      intro k hk
      cases k with
      | zero =>
        simp [seqScanInclAux, foldOp_singleton]
      | succ k' =>
        simp only [seqScanInclAux, List.getElem_cons_succ, List.take_succ_cons, foldOp_cons]
        have hk' : k' < (seqScanInclAux M (M.op acc a) tl).length := by
          simp [seqScanInclAux] at hk; omega
        rw [ih (M.op acc a) k' hk', M.assoc]
  have h := haux M.id xs i hi
  rw [M.id_left] at h
  exact h

theorem seqScanExcl_getElem {α : Type} (M : AssocMonoid α) (xs : List α)
    (i : Nat) (hi : i < (seqScanExcl M xs).length) :
    (seqScanExcl M xs)[i] = foldOp M (xs.take i) := by
  have haux : ∀ (acc : α) (ys : List α) (k : Nat) (hk : k < (seqScanExclAux M acc ys).length),
      (seqScanExclAux M acc ys)[k] = M.op acc (foldOp M (ys.take k)) := by
    intro acc ys
    induction ys generalizing acc with
    | nil => intro k hk; simp [seqScanExclAux] at hk
    | cons a tl ih =>
      intro k hk
      cases k with
      | zero =>
        simp [seqScanExclAux, foldOp_nil, M.id_right]
      | succ k' =>
        simp only [seqScanExclAux, List.getElem_cons_succ, List.take_succ_cons, foldOp_cons]
        have hk' : k' < (seqScanExclAux M (M.op acc a) tl).length := by
          simp [seqScanExclAux] at hk; omega
        rw [ih (M.op acc a) k' hk', M.assoc]
  have h := haux M.id xs i hi
  rw [M.id_left] at h
  exact h

theorem zipWith_seqScanExcl_eq_seqScanIncl {α : Type} (M : AssocMonoid α) (xs : List α) :
    List.zipWith M.op (seqScanExcl M xs) xs = seqScanIncl M xs := by
  have hgen : ∀ (acc : α) (ys : List α),
      List.zipWith M.op (seqScanExclAux M acc ys) ys = seqScanInclAux M acc ys := by
    intro acc ys
    induction ys generalizing acc with
    | nil => rfl
    | cons a tl ih =>
      simp only [seqScanExclAux, seqScanInclAux, List.zipWith_cons_cons]
      rw [ih (M.op acc a)]
  exact hgen M.id xs

/-! #### 4a. Kogge-Stone Parallel Prefix Scan -/

/-- One parallel Kogge-Stone doubling step with stride `d`. -/
def ksStep {α : Type} (M : AssocMonoid α) (d : Nat) (xs : List α) : List α :=
  List.ofFn (fun i : Fin xs.length =>
    if h : i.val < d then
      xs[i.val]
    else
      have hsub : i.val - d < xs.length := by omega
      M.op xs[i.val - d] xs[i.val])

/-- `s` iterative Kogge-Stone steps (`d = 2^0, 2^1, ..., 2^{s-1}`). -/
def koggeStoneSteps {α : Type} (M : AssocMonoid α) : Nat → List α → List α
  | 0, xs     => xs
  | s + 1, xs => ksStep M (2 ^ s) (koggeStoneSteps M s xs)

/-- Ceiling log2 helper returning `s` such that `2^s ≥ n`. -/
def ceilLog2 : Nat → Nat
  | 0 => 0
  | 1 => 0
  | n + 2 => 1 + ceilLog2 ((n + 3) / 2)
termination_by n => n

theorem le_pow_ceilLog2 (n : Nat) : n ≤ 2 ^ ceilLog2 n := by
  match n with
  | 0 => simp [ceilLog2]
  | 1 => simp [ceilLog2]
  | m + 2 =>
    rw [ceilLog2, Nat.add_comm 1, Nat.pow_succ]
    have ih := le_pow_ceilLog2 ((m + 3) / 2)
    omega

/-- Full Kogge-Stone parallel inclusive scan over arbitrary list length `xs.length`. -/
def koggeStone {α : Type} (M : AssocMonoid α) (xs : List α) : List α :=
  koggeStoneSteps M (ceilLog2 xs.length) xs

private theorem ksStep_length {α : Type} (M : AssocMonoid α) (d : Nat) (xs : List α) :
    (ksStep M d xs).length = xs.length := by
  simp [ksStep]

private theorem koggeStoneSteps_length {α : Type} (M : AssocMonoid α) (s : Nat) (xs : List α) :
    (koggeStoneSteps M s xs).length = xs.length := by
  induction s with
  | zero => rfl
  | succ s ih => simp [koggeStoneSteps, ksStep_length, ih]

private theorem list_slice_split {α : Type} (xs : List α) (lo mid hi : Nat)
    (h1 : lo ≤ mid) (h2 : mid ≤ hi) (h3 : hi ≤ xs.length) :
    (xs.take hi).drop lo = (xs.take mid).drop lo ++ (xs.take hi).drop mid := by
  have htake : (xs.take hi).take mid = xs.take mid := by
    rw [List.take_take, Nat.min_eq_left h2]
  have hsplit : xs.take hi = xs.take mid ++ (xs.take hi).drop mid := by
    rw [← htake, List.take_append_drop]
  have hlen : (xs.take mid).length = mid := by
    rw [List.length_take]; omega
  calc (xs.take hi).drop lo
      = (xs.take mid ++ (xs.take hi).drop mid).drop lo := by rw [← hsplit]
    _ = (xs.take mid).drop lo ++ ((xs.take hi).drop mid).drop (lo - (xs.take mid).length) :=
        List.drop_append
    _ = (xs.take mid).drop lo ++ (xs.take hi).drop mid := by
        have hzero : lo - (xs.take mid).length = 0 := by omega
        rw [hzero, List.drop_zero]

private theorem list_take_drop_singleton {α : Type} (xs : List α) (i : Nat) (hi : i < xs.length) :
    (xs.take (i + 1)).drop i = [xs[i]] := by
  have hlen : ((xs.take (i + 1)).drop i).length = 1 := by
    rw [List.length_drop, List.length_take]; omega
  cases h : (xs.take (i + 1)).drop i with
  | nil => simp [h] at hlen
  | cons a tl =>
    cases tl with
    | cons b tl' => simp [h] at hlen
    | nil =>
      have ha : a = ((xs.take (i + 1)).drop i)[0]'(by rw [h]; simp) := by simp [h]
      rw [ha, List.getElem_drop, List.getElem_take]
      simp

private theorem koggeStoneSteps_inv {α : Type} (M : AssocMonoid α) (s : Nat) (xs : List α) :
    ∀ (i : Nat) (hi : i < (koggeStoneSteps M s xs).length),
      (koggeStoneSteps M s xs)[i] =
      foldOp M ((xs.take (i + 1)).drop (i + 1 - 2 ^ s)) := by
  induction s with
  | zero =>
    intro i hi
    simp only [koggeStoneSteps, Nat.pow_zero] at hi ⊢
    rw [Nat.add_sub_cancel, list_take_drop_singleton xs i hi, foldOp_singleton]
  | succ s ih =>
    intro i hi
    have hlen : (koggeStoneSteps M s xs).length = xs.length := koggeStoneSteps_length M s xs
    have hi_xs : i < xs.length := by
      rw [koggeStoneSteps_length] at hi; exact hi
    have hi_prev : i < (koggeStoneSteps M s xs).length := by omega
    simp only [koggeStoneSteps, ksStep, List.getElem_ofFn]
    split
    · rename_i hlt
      rw [ih i hi_prev]
      have hpow : 2 ^ (s + 1) = 2 ^ s + 2 ^ s := by rw [Nat.pow_succ]; omega
      have hz1 : i + 1 - 2 ^ s = 0 := by omega
      have hz2 : i + 1 - 2 ^ (s + 1) = 0 := by omega
      rw [hz1, hz2]
    · rename_i hge
      have hge' : 2 ^ s ≤ i := Nat.le_of_not_lt hge
      have hsub_prev : i - 2 ^ s < (koggeStoneSteps M s xs).length :=
        Nat.lt_of_le_of_lt (Nat.sub_le i (2 ^ s)) hi_prev
      rw [ih (i - 2 ^ s) hsub_prev, ih i hi_prev, ← foldOp_append]
      have hpow : 2 ^ (s + 1) = 2 ^ s + 2 ^ s := by rw [Nat.pow_succ]; omega
      have hmid : i - 2 ^ s + 1 = i + 1 - 2 ^ s := by omega
      have hlo : i - 2 ^ s + 1 - 2 ^ s = i + 1 - 2 ^ (s + 1) := by omega
      rw [hlo, hmid]
      have hpow_le : 2 ^ s ≤ 2 ^ (s + 1) := by rw [hpow]; exact Nat.le_add_right _ _
      have hle1 : i + 1 - 2 ^ (s + 1) ≤ i + 1 - 2 ^ s :=
        Nat.sub_le_sub_left hpow_le (i + 1)
      have hle2 : i + 1 - 2 ^ s ≤ i + 1 := Nat.sub_le (i + 1) (2 ^ s)
      have hsplit := list_slice_split xs (i + 1 - 2 ^ (s + 1)) (i + 1 - 2 ^ s) (i + 1)
        hle1 hle2 (by omega)
      rw [← hsplit]

/-- Kogge-Stone parallel prefix scan equals sequential inclusive scan for ANY `AssocMonoid`
    and ANY list length (power-of-2 or arbitrary/prime). -/
theorem koggeStone_eq_seqScan {α : Type} (M : AssocMonoid α) (xs : List α) :
    koggeStone M xs = seqScanIncl M xs := by
  apply List.ext_getElem
  · rw [koggeStone, koggeStoneSteps_length, seqScanIncl_length]
  · intro i h1 h2
    have hi_xs : i < xs.length := by rw [seqScanIncl_length] at h2; exact h2
    unfold koggeStone at h1 ⊢
    rw [koggeStoneSteps_inv M (ceilLog2 xs.length) xs i h1,
        seqScanIncl_getElem M xs i h2]
    have hpow := le_pow_ceilLog2 xs.length
    have hz : i + 1 - 2 ^ ceilLog2 xs.length = 0 := by omega
    rw [hz, List.drop_zero]

/-! #### 4b. Blelloch Up-Sweep / Down-Sweep Work-Efficient Parallel Scan -/

/-- Binary reduction tree produced by the Blelloch up-sweep phase. -/
inductive BlellochTree (α : Type) where
  | leaf (v : α)
  | node (leftSum rightSum : α) (l r : BlellochTree α)

/-- Blelloch up-sweep phase over a power-of-2 list (`length = 2^k`):
    returns `(tree, total_aggregate)`. -/
def blellochUpSweep {α : Type} (M : AssocMonoid α) : Nat → List α → BlellochTree α × α
  | 0, xs =>
    let v := xs.headD M.id
    (BlellochTree.leaf v, v)
  | k + 1, xs =>
    let half := 2 ^ k
    let (tl, sl) := blellochUpSweep M k (xs.take half)
    let (tr, sr) := blellochUpSweep M k (xs.drop half)
    (BlellochTree.node sl sr tl tr, M.op sl sr)

/-- Blelloch down-sweep phase: propagates exclusive prefix `pref` top-down
    (left child receives `pref`, right child receives `M.op pref leftSum`). -/
def blellochDownSweep {α : Type} (M : AssocMonoid α) (pref : α) : BlellochTree α → List α
  | BlellochTree.leaf _       => [pref]
  | BlellochTree.node sl _ tl tr =>
    blellochDownSweep M pref tl ++ blellochDownSweep M (M.op pref sl) tr

/-- Full Blelloch exclusive scan for arbitrary list length (pads to `2^(ceilLog2 n)` with `M.id`
    and truncates back to `n`). -/
def blelloch {α : Type} (M : AssocMonoid α) (xs : List α) : List α :=
  let k := ceilLog2 xs.length
  let padded := xs ++ List.replicate (2 ^ k - xs.length) M.id
  let (tree, _) := blellochUpSweep M k padded
  (blellochDownSweep M M.id tree).take xs.length

/-- Blelloch inclusive scan derived by combining exclusive prefix with each input element. -/
def blellochIncl {α : Type} (M : AssocMonoid α) (xs : List α) : List α :=
  List.zipWith M.op (blelloch M xs) xs

private theorem blellochUpSweep_total {α : Type} (M : AssocMonoid α) :
    ∀ (k : Nat) (xs : List α), xs.length = 2 ^ k →
      (blellochUpSweep M k xs).2 = foldOp M xs
  | 0, xs, hlen => by
    cases xs with
    | nil => simp at hlen
    | cons a tl =>
      cases tl with
      | cons _ _ => simp at hlen
      | nil => simp [blellochUpSweep, foldOp_singleton]
  | k + 1, xs, hlen => by
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    have hL : (xs.take (2 ^ k)).length = 2 ^ k := by rw [List.length_take]; omega
    have hR : (xs.drop (2 ^ k)).length = 2 ^ k := by rw [List.length_drop]; omega
    have ihL := blellochUpSweep_total M k (xs.take (2 ^ k)) hL
    have ihR := blellochUpSweep_total M k (xs.drop (2 ^ k)) hR
    simp only [blellochUpSweep]
    rw [ihL, ihR, ← foldOp_append, List.take_append_drop]

private theorem blellochDownSweep_eq {α : Type} (M : AssocMonoid α) :
    ∀ (k : Nat) (xs : List α), xs.length = 2 ^ k →
      ∀ (pref : α),
        blellochDownSweep M pref (blellochUpSweep M k xs).1 =
        (seqScanExcl M xs).map (M.op pref)
  | 0, xs, hlen, pref => by
    cases xs with
    | nil => simp at hlen
    | cons a tl =>
      cases tl with
      | cons _ _ => simp at hlen
      | nil =>
        simp [blellochUpSweep, blellochDownSweep, seqScanExcl, seqScanExclAux, M.id_right]
  | k + 1, xs, hlen, pref => by
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    have hL : (xs.take (2 ^ k)).length = 2 ^ k := by rw [List.length_take]; omega
    have hR : (xs.drop (2 ^ k)).length = 2 ^ k := by rw [List.length_drop]; omega
    have ihL := blellochDownSweep_eq M k (xs.take (2 ^ k)) hL pref
    have htotL := blellochUpSweep_total M k (xs.take (2 ^ k)) hL
    have ihR := blellochDownSweep_eq M k (xs.drop (2 ^ k)) hR (M.op pref (foldOp M (xs.take (2 ^ k))))
    simp only [blellochUpSweep, blellochDownSweep]
    rw [htotL, ihL, ihR]
    have hrhs : seqScanExcl M xs =
        seqScanExcl M (xs.take (2 ^ k)) ++
        (seqScanExcl M (xs.drop (2 ^ k))).map (M.op (foldOp M (xs.take (2 ^ k)))) := by
      rw [← seqScanExcl_append, List.take_append_drop]
    rw [hrhs, List.map_append, List.map_map]
    congr 1
    apply List.map_congr_left
    intro y _
    simp only [Function.comp_apply, M.assoc]

private theorem map_op_id {α : Type} (M : AssocMonoid α) (ys : List α) :
    ys.map (M.op M.id) = ys := by
  induction ys with
  | nil => rfl
  | cons y tl ih => simp [M.id_left, ih]

/-- Blelloch up-sweep / down-sweep parallel exclusive scan equals sequential exclusive scan
    for ANY `AssocMonoid` and ANY list length (including non-power-of-2 / empty / prime). -/
theorem blelloch_eq_seqScan {α : Type} (M : AssocMonoid α) (xs : List α) :
    blelloch M xs = seqScanExcl M xs := by
  unfold blelloch
  dsimp only
  have hpow : xs.length ≤ 2 ^ ceilLog2 xs.length := le_pow_ceilLog2 xs.length
  have hlen : (xs ++ List.replicate (2 ^ ceilLog2 xs.length - xs.length) M.id).length =
      2 ^ ceilLog2 xs.length := by
    simp; omega
  rw [blellochDownSweep_eq M (ceilLog2 xs.length)
        (xs ++ List.replicate (2 ^ ceilLog2 xs.length - xs.length) M.id) hlen M.id]
  rw [map_op_id, seqScanExcl_append,
      List.take_append_of_le_length (by rw [seqScanExcl_length]; exact Nat.le_refl _)]
  rw [List.take_of_length_le (by rw [seqScanExcl_length]; exact Nat.le_refl _)]

/-- Blelloch inclusive scan equals sequential inclusive scan for ANY `AssocMonoid` and ANY list. -/
theorem blellochIncl_eq_seqScan {α : Type} (M : AssocMonoid α) (xs : List α) :
    blellochIncl M xs = seqScanIncl M xs := by
  unfold blellochIncl
  rw [blelloch_eq_seqScan, zipWith_seqScanExcl_eq_seqScanIncl]

/-! #### 4c. Hierarchical Two-Level Multi-CTA Block Scan -/

/-- Two-level hierarchical inclusive scan (block scan -> exclusive scan of block aggregates ->
    uniform left-combine) for arbitrary block size `B > 0` and arbitrary list length. -/
def hierarchicalScan {α : Type} (M : AssocMonoid α) (B : Nat) (hB : B > 0) (xs : List α) : List α :=
  let chunks := Bean.chunkList B hB xs
  let blockTotals := chunks.map (foldOp M)
  let blockPrefixes := seqScanExcl M blockTotals
  let blockScans := chunks.map (seqScanIncl M)
  (blockPrefixes.zip blockScans).flatMap (fun p => p.2.map (M.op p.1))

/-- Two-level hierarchical exclusive scan for arbitrary block size `B > 0`. -/
def hierarchicalScanExcl {α : Type} (M : AssocMonoid α) (B : Nat) (hB : B > 0) (xs : List α) : List α :=
  let chunks := Bean.chunkList B hB xs
  let blockTotals := chunks.map (foldOp M)
  let blockPrefixes := seqScanExcl M blockTotals
  let blockScans := chunks.map (seqScanExcl M)
  (blockPrefixes.zip blockScans).flatMap (fun p => p.2.map (M.op p.1))

private theorem hierarchicalIncl_chunks {α : Type} (M : AssocMonoid α)
    (acc : α) (chunks : List (List α)) :
    ((seqScanExclAux M acc (chunks.map (foldOp M))).zip (chunks.map (seqScanIncl M))).flatMap
      (fun p => p.2.map (M.op p.1)) =
    (seqScanIncl M chunks.flatten).map (M.op acc) := by
  induction chunks generalizing acc with
  | nil => simp [seqScanExclAux, seqScanIncl, seqScanInclAux]
  | cons ch rest ih =>
    simp only [List.map_cons, seqScanExclAux, List.zip_cons_cons, List.flatMap_cons,
      List.flatten_cons, seqScanIncl_append, List.map_append]
    rw [ih (M.op acc (foldOp M ch))]
    congr 1
    rw [List.map_map]
    apply List.map_congr_left
    intro y _
    simp only [Function.comp_apply, M.assoc]

private theorem hierarchicalExcl_chunks {α : Type} (M : AssocMonoid α)
    (acc : α) (chunks : List (List α)) :
    ((seqScanExclAux M acc (chunks.map (foldOp M))).zip (chunks.map (seqScanExcl M))).flatMap
      (fun p => p.2.map (M.op p.1)) =
    (seqScanExcl M chunks.flatten).map (M.op acc) := by
  induction chunks generalizing acc with
  | nil => simp [seqScanExclAux, seqScanExcl]
  | cons ch rest ih =>
    simp only [List.map_cons, seqScanExclAux, List.zip_cons_cons, List.flatMap_cons,
      List.flatten_cons, seqScanExcl_append, List.map_append]
    rw [ih (M.op acc (foldOp M ch))]
    congr 1
    rw [List.map_map]
    apply List.map_congr_left
    intro y _
    simp only [Function.comp_apply, M.assoc]

/-- Hierarchical multi-CTA block inclusive scan equals sequential inclusive scan for ANY
    `AssocMonoid`, ANY block size `B > 0`, and ANY list length. -/
theorem hierarchicalScan_eq_seqScan {α : Type} (M : AssocMonoid α)
    (B : Nat) (hB : B > 0) (xs : List α) :
    hierarchicalScan M B hB xs = seqScanIncl M xs := by
  unfold hierarchicalScan seqScanExcl
  dsimp only
  rw [hierarchicalIncl_chunks, Bean.chunkList_flatten, map_op_id]

/-- Hierarchical multi-CTA block exclusive scan equals sequential exclusive scan for ANY
    `AssocMonoid`, ANY block size `B > 0`, and ANY list length. -/
theorem hierarchicalScanExcl_eq_seqScan {α : Type} (M : AssocMonoid α)
    (B : Nat) (hB : B > 0) (xs : List α) :
    hierarchicalScanExcl M B hB xs = seqScanExcl M xs := by
  unfold hierarchicalScanExcl
  dsimp only
  change ((seqScanExclAux M M.id ((Bean.chunkList B hB xs).map (foldOp M))).zip
          ((Bean.chunkList B hB xs).map (seqScanExcl M))).flatMap (fun p => p.2.map (M.op p.1)) = _
  rw [hierarchicalExcl_chunks, Bean.chunkList_flatten, map_op_id]

/-! ### 5. Stream Compaction (Exclusive Prefix Sum + Indexed Scatter) -/

/-- Scatter kept `(pos, val)` writes into an output buffer using `List.set`. -/
def scatterWrites {α : Type} (buf : List α) : List (Nat × α) → List α
  | [] => buf
  | (pos, v) :: rest => scatterWrites (buf.set pos v) rest

/-- Predicate-driven stream compaction:
    1. Map predicate `p` to 0/1 flags,
    2. Compute exclusive prefix sum `positions = seqScanExcl natAddMonoid flags`,
    3. Scatter each kept element `x` (where `p x = true`) to `buf[positions[i]]`. -/
def streamCompact {α : Type} (default : α) (p : α → Bool) (xs : List α) : List α :=
  let flags := xs.map (fun x => if p x then 1 else 0)
  let count := foldOp natAddMonoid flags
  let positions := seqScanExcl natAddMonoid flags
  let writes := (positions.zip xs).filterMap (fun (pos, x) => if p x then some (pos, x) else none)
  scatterWrites (List.replicate count default) writes

private theorem count_flags_eq_filter_length {α : Type} (p : α → Bool) (xs : List α) :
    foldOp natAddMonoid (xs.map (fun x => if p x then 1 else 0)) = (xs.filter p).length := by
  induction xs with
  | nil => rfl
  | cons a tl ih =>
    simp only [List.map_cons, foldOp_cons, List.filter_cons]
    change (if p a then 1 else 0) + foldOp natAddMonoid (tl.map (fun x => if p x then 1 else 0)) = _
    cases h : p a
    · simp [ih]
    · simp [ih, Nat.add_comm]

private theorem keptWrites_eq_zip_range {α : Type} (p : α → Bool) (acc : Nat) (xs : List α) :
    ((seqScanExclAux natAddMonoid acc (xs.map (fun x => if p x then 1 else 0))).zip xs).filterMap
      (fun (pos, x) => if p x then some (pos, x) else none) =
    (List.range' acc (xs.filter p).length).zip (xs.filter p) := by
  induction xs generalizing acc with
  | nil => simp [seqScanExclAux]
  | cons a tl ih =>
    simp only [List.map_cons, seqScanExclAux, List.zip_cons_cons, List.filterMap_cons,
      List.filter_cons]
    cases h : p a
    · simp only [Bool.false_eq_true, ↓reduceIte]
      change ((seqScanExclAux natAddMonoid (acc + 0) _).zip tl).filterMap _ = _
      rw [Nat.add_zero]
      exact ih acc
    · simp only [↓reduceIte, List.length_cons, List.range'_succ, List.zip_cons_cons]
      congr 1
      exact ih (acc + 1)

private theorem list_set_append_head {α : Type} (pre : List α) (s y : α) (suf' : List α) :
    (pre ++ s :: suf').set pre.length y = (pre ++ [y]) ++ suf' := by
  induction pre with
  | nil => rfl
  | cons a tl ih =>
    simp only [List.cons_append, List.length_cons, List.set_cons_succ]
    rw [ih]

private theorem scatterWrites_range_prefix {α : Type} (pre suf : List α) (ys : List α)
    (hlen : suf.length = ys.length) :
    scatterWrites (pre ++ suf) ((List.range' pre.length ys.length).zip ys) = pre ++ ys := by
  induction ys generalizing pre suf with
  | nil =>
    cases suf with
    | nil => simp [scatterWrites]
    | cons _ _ => simp at hlen
  | cons y tl ih =>
    cases suf with
    | nil => simp at hlen
    | cons s suf' =>
      simp only [List.length_cons, List.range'_succ, List.zip_cons_cons, scatterWrites]
      rw [list_set_append_head]
      have hlen' : suf'.length = tl.length := by simp at hlen; exact hlen
      have hpre : (pre ++ [y]).length = pre.length + 1 := by simp
      rw [← hpre]
      simpa [List.append_assoc] using ih (pre ++ [y]) suf' hlen'

/-- Stream compaction via exclusive prefix sum + indexed scatter computes exact `xs.filter p`
    (preserving both exact membership AND exact relative order!). -/
theorem streamCompact_eq_filter {α : Type} (default : α) (p : α → Bool) (xs : List α) :
    streamCompact default p xs = xs.filter p := by
  unfold streamCompact seqScanExcl
  dsimp only
  rw [count_flags_eq_filter_length, keptWrites_eq_zip_range]
  have h := scatterWrites_range_prefix ([] : List α) (List.replicate (xs.filter p).length default)
    (xs.filter p) (by simp)
  change scatterWrites (List.replicate (xs.filter p).length default)
    ((List.range' 0 (xs.filter p).length).zip (xs.filter p)) = xs.filter p
  simpa using h

/-! ### 6. Deterministic Tie-Breaking Order (`KeyIdx`), Stable Radix Sort & Exact TopK -/

/-- Key paired with its original element index for deterministic tie-breaking. -/
structure KeyIdx (K : Type) where
  key : K
  idx : Nat
  deriving DecidableEq, Repr

/-- Deterministic ascending strict order: smaller key wins; equal keys break ties by smaller index. -/
def keyIdxLt (a b : KeyIdx Nat) : Prop :=
  a.key < b.key ∨ (a.key = b.key ∧ a.idx < b.idx)

/-- Deterministic descending strict order (matching `torch.topk(..., largest=True, sorted=True)`):
    larger key wins; equal keys break ties by smaller index. -/
def keyIdxDescLt (a b : KeyIdx Nat) : Prop :=
  b.key < a.key ∨ (a.key = b.key ∧ a.idx < b.idx)

/-- Boolean comparator for `keyIdxDescLt` (used in executable TopK / sort models). -/
def keyIdxDescLtB (a b : KeyIdx Nat) : Bool :=
  (b.key < a.key) || ((a.key == b.key) && (a.idx < b.idx))

theorem keyIdxDescLtB_eq_true (a b : KeyIdx Nat) :
    keyIdxDescLtB a b = true ↔ keyIdxDescLt a b := by
  simp [keyIdxDescLtB, keyIdxDescLt]

theorem keyIdxLt_irrefl (a : KeyIdx Nat) : ¬ keyIdxLt a a := by
  unfold keyIdxLt; omega

theorem keyIdxLt_trans {a b c : KeyIdx Nat} (hab : keyIdxLt a b) (hbc : keyIdxLt b c) :
    keyIdxLt a c := by
  unfold keyIdxLt at *; omega

theorem keyIdxLt_total (a b : KeyIdx Nat) :
    keyIdxLt a b ∨ a = b ∨ keyIdxLt b a := by
  cases a with | mk ka ia =>
  cases b with | mk kb ib =>
  unfold keyIdxLt
  simp only [KeyIdx.mk.injEq]
  omega

theorem keyIdxDescLt_irrefl (a : KeyIdx Nat) : ¬ keyIdxDescLt a a := by
  unfold keyIdxDescLt; omega

theorem keyIdxDescLt_trans {a b c : KeyIdx Nat}
    (hab : keyIdxDescLt a b) (hbc : keyIdxDescLt b c) :
    keyIdxDescLt a c := by
  unfold keyIdxDescLt at *; omega

theorem keyIdxDescLt_asymm {a b : KeyIdx Nat} (hab : keyIdxDescLt a b) :
    ¬ keyIdxDescLt b a := by
  unfold keyIdxDescLt at *; omega

theorem keyIdxDescLt_total (a b : KeyIdx Nat) :
    keyIdxDescLt a b ∨ a = b ∨ keyIdxDescLt b a := by
  cases a with | mk ka ia =>
  cases b with | mk kb ib =>
  unfold keyIdxDescLt
  simp only [KeyIdx.mk.injEq]
  omega

/-! #### 6a. LSD Counting Pass & Multi-Pass Stable Radix Sort -/

/-- Non-decreasingly sorted by a `Nat` key extraction function `f`. -/
def SortedBy {α : Type} (f : α → Nat) : List α → Prop
  | []           => True
  | [_]          => True
  | a :: b :: tl => f a ≤ f b ∧ SortedBy f (b :: tl)

private theorem sortedBy_iff_pairwise {α : Type} (f : α → Nat) (xs : List α) :
    SortedBy f xs ↔ List.Pairwise (fun x y => f x ≤ f y) xs := by
  induction xs with
  | nil => simp [SortedBy]
  | cons a tl ih =>
    cases tl with
    | nil => simp [SortedBy]
    | cons b tl' =>
      simp only [SortedBy, List.pairwise_cons, ih]
      constructor
      · rintro ⟨hab, hb_pw⟩
        refine ⟨?_, hb_pw⟩
        intro z hz
        cases hz with
        | head => exact hab
        | tail _ hz' =>
          have hbz : f b ≤ f z := hb_pw.1 z hz'
          exact Nat.le_trans hab hbz
      · rintro ⟨ha_all, hb_pw⟩
        exact ⟨ha_all b (List.Mem.head _), hb_pw⟩

private theorem sortedBy_filter {α : Type} (f : α → Nat) (p : α → Bool) (xs : List α)
    (hs : SortedBy f xs) : SortedBy f (xs.filter p) := by
  rw [sortedBy_iff_pairwise] at hs ⊢
  exact hs.filter p

private theorem sortedBy_append {α : Type} (f : α → Nat) (xs ys : List α)
    (hx : SortedBy f xs) (hy : SortedBy f ys)
    (hxy : ∀ x ∈ xs, ∀ y ∈ ys, f x ≤ f y) :
    SortedBy f (xs ++ ys) := by
  rw [sortedBy_iff_pairwise] at hx hy ⊢
  exact List.pairwise_append.mpr ⟨hx, hy, hxy⟩

/-- Exact mathematical denotation of one stable counting/histogram-prefix-scatter pass
    over digits `0 .. radix-1`. -/
def countingPass {α : Type} (digitOf : α → Nat) (radix : Nat) (xs : List α) : List α :=
  (List.range radix).flatMap (fun d => xs.filter (fun x => digitOf x == d))

private theorem flatMap_filter_comm {α β : Type} (p : β → Bool) (f : α → List β) (xs : List α) :
    (xs.flatMap f).filter p = xs.flatMap (fun a => (f a).filter p) := by
  induction xs with
  | nil => rfl
  | cons a tl ih => simp [List.flatMap_cons, List.filter_append, ih]

private theorem range_flatMap_single {α : Type} (n d : Nat) (hd : d < n) (g : Nat → List α)
    (hzero : ∀ k, k ≠ d → g k = []) :
    (List.range n).flatMap g = g d := by
  induction n with
  | zero => omega
  | succ m ih =>
    rw [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    by_cases hdm : d = m
    · subst hdm
      have hleft : (List.range d).flatMap g = [] := by
        rw [List.flatMap_eq_nil_iff]
        intro k hk
        rw [List.mem_range] at hk
        exact hzero k (by omega)
      rw [hleft, List.nil_append]
    · have hlt : d < m := by omega
      rw [ih hlt, hzero m (by omega), List.append_nil]

/-- Stability theorem for a single counting pass: for ANY digit `d < radix`,
    filtering the output by `digitOf x == d` yields the EXACT input sublist in original order. -/
theorem countingPass_stable {α : Type} (digitOf : α → Nat) (radix d : Nat) (hd : d < radix)
    (xs : List α) :
    (countingPass digitOf radix xs).filter (fun x => digitOf x == d) =
    xs.filter (fun x => digitOf x == d) := by
  unfold countingPass
  rw [flatMap_filter_comm]
  have hsingle := range_flatMap_single radix d hd
    (fun k => (xs.filter (fun x => digitOf x == k)).filter (fun x => digitOf x == d))
    (fun k hkd => by
      rw [List.filter_filter, List.filter_eq_nil_iff]
      intro a _ h
      have h1 : digitOf a = d := beq_iff_eq.mp (Bool.and_eq_true_iff.mp h).1
      have h2 : digitOf a = k := beq_iff_eq.mp (Bool.and_eq_true_iff.mp h).2
      exact hkd (h2.symm.trans h1))
  rw [hsingle, List.filter_filter]
  apply List.filter_congr
  intro x _
  simp

/-- Any finer predicate `q` that maps all matching elements to a single digit `d < radix`
    is preserved verbatim in order by `countingPass`. -/
theorem countingPass_preserves_filter {α : Type} (digitOf : α → Nat) (radix d : Nat)
    (hd : d < radix) (q : α → Bool) (hq : ∀ x, q x = true → digitOf x = d) (xs : List α) :
    (countingPass digitOf radix xs).filter q = xs.filter q := by
  have hq_and : ∀ ys : List α,
      ys.filter q = (ys.filter (fun x => digitOf x == d)).filter q := by
    intro ys
    rw [List.filter_filter]
    apply List.filter_congr
    intro x _
    cases h : q x
    · simp
    · simp [hq x h]
  rw [hq_and (countingPass digitOf radix xs), countingPass_stable digitOf radix d hd xs, ← hq_and]

private theorem perm_filter_split {α : Type} (p : α → Bool) (xs : List α) :
    List.Perm (xs.filter p ++ xs.filter (fun x => !p x)) xs := by
  induction xs with
  | nil => simp
  | cons a tl ih =>
    simp only [List.filter_cons]
    cases h : p a
    · simp only [Bool.false_eq_true, ↓reduceIte, Bool.not_false]
      exact (List.perm_middle).trans (ih.cons a)
    · simp only [↓reduceIte, Bool.not_true, Bool.false_eq_true, List.cons_append]
      exact ih.cons a

private theorem list_flatMap_congr {α β : Type} (f g : α → List β) (xs : List α)
    (h : ∀ a ∈ xs, f a = g a) : xs.flatMap f = xs.flatMap g := by
  induction xs with
  | nil => rfl
  | cons a tl ih =>
    simp only [List.flatMap_cons]
    rw [h a (List.Mem.head _), ih (fun b hb => h b (List.Mem.tail _ hb))]

private theorem perm_range_flatMap_filter {α : Type} (digitOf : α → Nat) :
    ∀ (n : Nat) (xs : List α), (∀ x ∈ xs, digitOf x < n) →
      List.Perm ((List.range n).flatMap (fun d => xs.filter (fun x => digitOf x == d))) xs
  | 0, xs, hlt => by
    cases xs with
    | nil => simp
    | cons a _ => exact absurd (hlt a (List.Mem.head _)) (Nat.not_lt_zero _)
  | n + 1, xs, hlt => by
    rw [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    have hsplit : List.Perm (xs.filter (fun x => decide (digitOf x < n)) ++
                             xs.filter (fun x => digitOf x == n)) xs := by
      have hp : List.Perm (xs.filter (fun x => decide (digitOf x < n)) ++
                           xs.filter (fun x => !decide (digitOf x < n))) xs :=
        perm_filter_split _ xs
      have heq : xs.filter (fun x => !decide (digitOf x < n)) =
                 xs.filter (fun x => digitOf x == n) := by
        apply List.filter_congr
        intro x hx
        have hxlt := hlt x hx
        by_cases hxn : digitOf x = n
        · simp [hxn]
        · have : digitOf x < n := by omega
          simp [this, hxn]
      rwa [heq] at hp
    have hsub : (List.range n).flatMap (fun d => xs.filter (fun x => digitOf x == d)) =
                (List.range n).flatMap (fun d =>
                  (xs.filter (fun x => decide (digitOf x < n))).filter (fun x => digitOf x == d)) := by
      apply list_flatMap_congr
      intro d hd
      rw [List.mem_range] at hd
      rw [List.filter_filter]
      apply List.filter_congr
      intro x _
      by_cases hxd : digitOf x = d
      · simp [hxd, hd]
      · simp [hxd]
    rw [hsub]
    have ih := perm_range_flatMap_filter digitOf n
      (xs.filter (fun x => decide (digitOf x < n)))
      (fun x hx => by
        rw [List.mem_filter] at hx
        exact of_decide_eq_true hx.2)
    exact (ih.append_right _).trans hsplit

/-- `countingPass` is a permutation whenever all digits lie in `[0, radix)`. -/
theorem countingPass_perm {α : Type} (digitOf : α → Nat) (radix : Nat) (xs : List α)
    (hlt : ∀ x ∈ xs, digitOf x < radix) :
    List.Perm (countingPass digitOf radix xs) xs :=
  perm_range_flatMap_filter digitOf radix xs hlt

/-- Inductive step of LSD radix sort: if `xs` is sorted by `lowKey < base`, running
    `countingPass` on `highDigit` yields a list sorted by `highDigit * base + lowKey`. -/
theorem countingPass_combines_sorted {α : Type}
    (lowKey highDigit : α → Nat) (base radix : Nat) (xs : List α)
    (hlow_bound : ∀ x ∈ xs, lowKey x < base)
    (hlow_sorted : SortedBy lowKey xs) :
    SortedBy (fun x => highDigit x * base + lowKey x) (countingPass highDigit radix xs) := by
  unfold countingPass
  have hgen : ∀ (n : Nat),
      SortedBy (fun x => highDigit x * base + lowKey x)
        ((List.range n).flatMap (fun d => xs.filter (fun x => highDigit x == d))) := by
    intro n
    induction n with
    | zero => simp [SortedBy]
    | succ m ih =>
      rw [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil]
      apply sortedBy_append
      · exact ih
      · have hfilt : SortedBy lowKey (xs.filter (fun x => highDigit x == m)) :=
          sortedBy_filter lowKey _ xs hlow_sorted
        rw [sortedBy_iff_pairwise] at hfilt ⊢
        apply List.Pairwise.imp_of_mem _ hfilt
        intro a b ha hb hab
        rw [List.mem_filter] at ha hb
        have ha' : highDigit a = m := beq_iff_eq.mp ha.2
        have hb' : highDigit b = m := beq_iff_eq.mp hb.2
        rw [ha', hb']; omega
      · intro x hx y hy
        rw [List.mem_flatMap] at hx
        rcases hx with ⟨d, hd, hxf⟩
        rw [List.mem_range] at hd
        rw [List.mem_filter] at hxf hy
        have hxd : highDigit x = d := beq_iff_eq.mp hxf.2
        have hym : highDigit y = m := beq_iff_eq.mp hy.2
        have hxlow : lowKey x < base := hlow_bound x hxf.1
        rw [hxd, hym]
        have hdm : d + 1 ≤ m := hd
        have hmul : (d + 1) * base ≤ m * base := Nat.mul_le_mul_right base hdm
        rw [Nat.add_mul, Nat.one_mul] at hmul
        omega
  exact hgen radix

/-- Multi-pass LSD radix sort (`passes` digits of base `radix ≥ 2`, extracting digit `k` via
    `(key x / radix^k) % radix`). -/
def radixSortAux {α : Type} (key : α → Nat) (radix : Nat) : Nat → Nat → List α → List α
  | _, 0, xs     => xs
  | k, p + 1, xs =>
    let xs' := countingPass (fun x => (key x / radix ^ k) % radix) radix xs
    radixSortAux key radix (k + 1) p xs'

def radixSort {α : Type} (key : α → Nat) (radix passes : Nat) (xs : List α) : List α :=
  radixSortAux key radix 0 passes xs

private theorem div_mod_radix_combine (v r k : Nat) (hr : r > 0) :
    ((v / r ^ k) % r) * r ^ k + v % r ^ k = v % r ^ (k + 1) := by
  have hpk : r ^ k > 0 := Nat.pow_pos hr
  have h1 : v = r ^ k * (v / r ^ k) + v % r ^ k := (Nat.div_add_mod v (r ^ k)).symm
  have h2 : v / r ^ k = r * ((v / r ^ k) / r) + (v / r ^ k) % r := (Nat.div_add_mod (v / r ^ k) r).symm
  have h3 : v = r ^ (k + 1) * ((v / r ^ k) / r) + (((v / r ^ k) % r) * r ^ k + v % r ^ k) := by
    calc v = r ^ k * (v / r ^ k) + v % r ^ k := h1
      _ = r ^ k * (r * ((v / r ^ k) / r) + (v / r ^ k) % r) + v % r ^ k := by rw [← h2]
      _ = r ^ k * (r * ((v / r ^ k) / r)) + r ^ k * ((v / r ^ k) % r) + v % r ^ k := by
          rw [Nat.mul_add]
      _ = (r ^ k * r) * ((v / r ^ k) / r) + (((v / r ^ k) % r) * r ^ k + v % r ^ k) := by
          rw [← Nat.mul_assoc, Nat.mul_comm (r ^ k) ((v / r ^ k) % r), Nat.add_assoc]
      _ = r ^ (k + 1) * ((v / r ^ k) / r) + (((v / r ^ k) % r) * r ^ k + v % r ^ k) := by
          rw [← Nat.pow_succ]
  have hlt : ((v / r ^ k) % r) * r ^ k + v % r ^ k < r ^ (k + 1) := by
    have ha : (v / r ^ k) % r + 1 ≤ r := Nat.mod_lt _ hr
    have hb : v % r ^ k < r ^ k := Nat.mod_lt _ hpk
    have hc : ((v / r ^ k) % r + 1) * r ^ k ≤ r * r ^ k := Nat.mul_le_mul_right (r ^ k) ha
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm r (r ^ k), ← Nat.pow_succ] at hc
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hb _) hc
  calc ((v / r ^ k) % r) * r ^ k + v % r ^ k
      = (r ^ (k + 1) * ((v / r ^ k) / r) + (((v / r ^ k) % r) * r ^ k + v % r ^ k)) % r ^ (k + 1) := by
          rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]
    _ = v % r ^ (k + 1) := by rw [← h3]

private theorem radixSort_inv {α : Type} (key : α → Nat) (radix : Nat) (hr : radix > 0) :
    ∀ (p k : Nat) (xs : List α),
      SortedBy (fun x => key x % radix ^ k) xs →
      List.Perm (radixSortAux key radix k p xs) xs ∧
      SortedBy (fun x => key x % radix ^ (k + p)) (radixSortAux key radix k p xs) ∧
      (∀ v : Nat, (radixSortAux key radix k p xs).filter (fun x => key x == v) =
                  xs.filter (fun x => key x == v))
  | 0, k, xs, hs => by
    refine ⟨?_, ?_, ?_⟩
    · simp only [radixSortAux]; exact List.Perm.refl _
    · simpa only [radixSortAux, Nat.add_zero] using hs
    · intro v; rfl
  | p + 1, k, xs, hs => by
    simp only [radixSortAux]
    let dig := fun x => (key x / radix ^ k) % radix
    let xs1 := countingPass dig radix xs
    have hdig_lt : ∀ x ∈ xs, dig x < radix := fun x _ => Nat.mod_lt _ hr
    have hperm1 : List.Perm xs1 xs := countingPass_perm dig radix xs hdig_lt
    have hcomb := countingPass_combines_sorted (fun x => key x % radix ^ k) dig (radix ^ k) radix xs
      (fun x _ => Nat.mod_lt _ (Nat.pow_pos hr)) hs
    have hsort1 : SortedBy (fun x => key x % radix ^ (k + 1)) xs1 := by
      have hfn : (fun x => dig x * radix ^ k + key x % radix ^ k) =
                 (fun x => key x % radix ^ (k + 1)) := by
        funext x
        exact div_mod_radix_combine (key x) radix k hr
      rwa [hfn] at hcomb
    have hstab1 : ∀ v : Nat, xs1.filter (fun x => key x == v) = xs.filter (fun x => key x == v) := by
      intro v
      apply countingPass_preserves_filter dig radix ((v / radix ^ k) % radix) (Nat.mod_lt _ hr)
      intro x hx
      have hkv : key x = v := beq_iff_eq.mp hx
      simp [dig, hkv]
    have ⟨hperm2, hsort2, hstab2⟩ := radixSort_inv key radix hr p (k + 1) xs1 hsort1
    have hkp : k + 1 + p = k + (p + 1) := by omega
    rw [hkp] at hsort2
    exact ⟨hperm2.trans hperm1, hsort2, fun v => by rw [hstab2 v, hstab1 v]⟩

private theorem sortedBy_const_mod1 {α : Type} (key : α → Nat) (xs : List α) :
    SortedBy (fun x => key x % 1) xs := by
  rw [sortedBy_iff_pairwise]
  induction xs with
  | nil => simp
  | cons a tl ih =>
    exact List.pairwise_cons.mpr ⟨fun b _ => by rw [Nat.mod_one, Nat.mod_one]; exact Nat.le_refl 0, ih⟩

/-- Master LSD Radix Sort Correctness & Stability Theorem:
    For any `radix > 0`, `passes`, and list `xs` whose keys satisfy `key x < radix ^ passes`,
    `radixSort` returns a list that is:
      1. a permutation of `xs`,
      2. sorted non-decreasingly by `key`, AND
      3. strictly stable (for EVERY key value `v`, equal-key elements stay in exact input order!). -/
theorem radixSort_sorted_and_stable {α : Type} (key : α → Nat) (radix passes : Nat)
    (hr : radix > 0) (xs : List α) (hbound : ∀ x ∈ xs, key x < radix ^ passes) :
    List.Perm (radixSort key radix passes xs) xs ∧
    SortedBy key (radixSort key radix passes xs) ∧
    (∀ v : Nat, (radixSort key radix passes xs).filter (fun x => key x == v) =
                xs.filter (fun x => key x == v)) := by
  have hbase : SortedBy (fun x => key x % radix ^ 0) xs := by
    simpa [Nat.pow_zero] using sortedBy_const_mod1 key xs
  have ⟨hperm, hsort_mod, hstab⟩ := radixSort_inv key radix hr passes 0 xs hbase
  rw [Nat.zero_add] at hsort_mod
  have hsort : SortedBy key (radixSort key radix passes xs) := by
    rw [sortedBy_iff_pairwise] at hsort_mod ⊢
    apply List.Pairwise.imp_of_mem _ hsort_mod
    intro a b ha hb hab
    have ha_in : a ∈ xs := hperm.subset ha
    have hb_in : b ∈ xs := hperm.subset hb
    rw [Nat.mod_eq_of_lt (hbound a ha_in), Nat.mod_eq_of_lt (hbound b hb_in)] at hab
    exact hab
  exact ⟨hperm, hsort, hstab⟩

/-! #### 6b. Exact Parallel TopK Determinism & Correctness -/

/-- Sortedness under `keyIdxDescLt` (value descending, ties broken by index ascending). -/
def SortedDesc : List (KeyIdx Nat) → Prop
  | []           => True
  | [_]          => True
  | a :: b :: tl => (keyIdxDescLt a b ∨ a = b) ∧ SortedDesc (b :: tl)

/-- Deterministic insert into a `SortedDesc` list. -/
def insertDesc (x : KeyIdx Nat) : List (KeyIdx Nat) → List (KeyIdx Nat)
  | [] => [x]
  | y :: ys =>
    if keyIdxDescLtB x y then x :: y :: ys else y :: insertDesc x ys

/-- Canonical deterministic reference sort under `keyIdxDescLt`. -/
def sortDesc : List (KeyIdx Nat) → List (KeyIdx Nat)
  | [] => []
  | x :: xs => insertDesc x (sortDesc xs)

/-- Sorted merge of two `SortedDesc` lists. -/
def mergeDesc : List (KeyIdx Nat) → List (KeyIdx Nat) → List (KeyIdx Nat)
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys =>
    if keyIdxDescLtB x y then
      x :: mergeDesc xs (y :: ys)
    else
      y :: mergeDesc (x :: xs) ys

/-- Parallel TopK merge operator: merges two local TopK buffers and keeps the best `k`. -/
def mergeTopK (k : Nat) (xs ys : List (KeyIdx Nat)) : List (KeyIdx Nat) :=
  (mergeDesc xs ys).take k

/-- Parallel divide-and-conquer / chunked TopK reduction (mirrors GPU CTA block-merge TopK). -/
def parallelTopK (k : Nat) (chunks : List (List (KeyIdx Nat))) : List (KeyIdx Nat) :=
  chunks.foldl (fun acc ch => mergeTopK k acc ((sortDesc ch).take k)) []

private theorem insertDesc_eq_mergeDesc (x : KeyIdx Nat) (ys : List (KeyIdx Nat)) :
    insertDesc x ys = mergeDesc [x] ys := by
  induction ys with
  | nil => simp [insertDesc, mergeDesc]
  | cons y tl ih =>
    simp only [insertDesc, mergeDesc]
    split <;> simp [ih]

private theorem mergeDesc_nil_right (xs : List (KeyIdx Nat)) : mergeDesc xs [] = xs := by
  cases xs <;> simp [mergeDesc]

private theorem insertDesc_comm (x y : KeyIdx Nat) (zs : List (KeyIdx Nat)) :
    insertDesc x (insertDesc y zs) = insertDesc y (insertDesc x zs) := by
  induction zs with
  | nil =>
    simp only [insertDesc]
    by_cases hxy : keyIdxDescLtB x y = true
    · have hyx : keyIdxDescLtB y x = false := by
        cases h : keyIdxDescLtB y x
        · rfl
        · exfalso
          exact keyIdxDescLt_asymm ((keyIdxDescLtB_eq_true x y).mp hxy)
                                   ((keyIdxDescLtB_eq_true y x).mp h)
      simp [hxy, hyx]
    · have hxyf : keyIdxDescLtB x y = false := Bool.eq_false_iff.mpr hxy
      by_cases hyx : keyIdxDescLtB y x = true
      · simp [hxyf, hyx]
      · have hyxf : keyIdxDescLtB y x = false := Bool.eq_false_iff.mpr hyx
        have htot := keyIdxDescLt_total x y
        have hne1 : ¬ keyIdxDescLt x y := by intro h; exact hxy ((keyIdxDescLtB_eq_true x y).mpr h)
        have hne2 : ¬ keyIdxDescLt y x := by intro h; exact hyx ((keyIdxDescLtB_eq_true y x).mpr h)
        have heq : x = y := by
          rcases htot with h1 | h2 | h3
          · exact absurd h1 hne1
          · exact h2
          · exact absurd h3 hne2
        subst heq
        simp [hxyf]
  | cons z tl ih =>
    simp only [insertDesc]
    by_cases hxz : keyIdxDescLtB x z = true <;> by_cases hyz : keyIdxDescLtB y z = true
    · simp only [hxz, hyz, ↓reduceIte, insertDesc]
      by_cases hxy : keyIdxDescLtB x y = true
      · have hyx : keyIdxDescLtB y x = false := by
          cases h : keyIdxDescLtB y x
          · rfl
          · exfalso
            exact keyIdxDescLt_asymm ((keyIdxDescLtB_eq_true x y).mp hxy)
                                     ((keyIdxDescLtB_eq_true y x).mp h)
        simp [hxy, hyx]
      · have hxyf : keyIdxDescLtB x y = false := Bool.eq_false_iff.mpr hxy
        by_cases hyx : keyIdxDescLtB y x = true
        · simp [hxyf, hyx]
        · have hyxf : keyIdxDescLtB y x = false := Bool.eq_false_iff.mpr hyx
          have hne1 : ¬ keyIdxDescLt x y := by intro h; exact hxy ((keyIdxDescLtB_eq_true x y).mpr h)
          have hne2 : ¬ keyIdxDescLt y x := by intro h; exact hyx ((keyIdxDescLtB_eq_true y x).mpr h)
          rcases keyIdxDescLt_total x y with h1 | h2 | h3
          · exact absurd h1 hne1
          · subst h2; simp [hxyf]
          · exact absurd h3 hne2
    · have hyzf : keyIdxDescLtB y z = false := Bool.eq_false_iff.mpr hyz
      have hxy : keyIdxDescLtB x y = true := by
        rw [keyIdxDescLtB_eq_true]
        have hxzl := (keyIdxDescLtB_eq_true x z).mp hxz
        have hnyz : ¬ keyIdxDescLt y z := by intro h; exact hyz ((keyIdxDescLtB_eq_true y z).mpr h)
        rcases keyIdxDescLt_total y z with h1 | h2 | h3
        · exact absurd h1 hnyz
        · subst h2; exact hxzl
        · exact keyIdxDescLt_trans hxzl h3
      have hyx : keyIdxDescLtB y x = false := by
        cases h : keyIdxDescLtB y x
        · rfl
        · exfalso
          exact keyIdxDescLt_asymm ((keyIdxDescLtB_eq_true x y).mp hxy)
                                   ((keyIdxDescLtB_eq_true y x).mp h)
      simp [hxz, hyzf, hyx, insertDesc]
    · have hxzf : keyIdxDescLtB x z = false := Bool.eq_false_iff.mpr hxz
      have hyx : keyIdxDescLtB y x = true := by
        rw [keyIdxDescLtB_eq_true]
        have hyzl := (keyIdxDescLtB_eq_true y z).mp hyz
        have hnxz : ¬ keyIdxDescLt x z := by intro h; exact hxz ((keyIdxDescLtB_eq_true x z).mpr h)
        rcases keyIdxDescLt_total x z with h1 | h2 | h3
        · exact absurd h1 hnxz
        · subst h2; exact hyzl
        · exact keyIdxDescLt_trans hyzl h3
      have hxy : keyIdxDescLtB x y = false := by
        cases h : keyIdxDescLtB x y
        · rfl
        · exfalso
          exact keyIdxDescLt_asymm ((keyIdxDescLtB_eq_true y x).mp hyx)
                                   ((keyIdxDescLtB_eq_true x y).mp h)
      simp [hxzf, hyz, hxy, insertDesc]
    · have hxzf : keyIdxDescLtB x z = false := Bool.eq_false_iff.mpr hxz
      have hyzf : keyIdxDescLtB y z = false := Bool.eq_false_iff.mpr hyz
      simp [hxzf, hyzf, insertDesc, ih]

private theorem insertDesc_sorted (x : KeyIdx Nat) (ys : List (KeyIdx Nat)) (hy : SortedDesc ys) :
    SortedDesc (insertDesc x ys) := by
  induction ys with
  | nil => simp [insertDesc, SortedDesc]
  | cons y tl ih =>
    simp only [insertDesc]
    by_cases hxy : keyIdxDescLtB x y = true
    · simp only [hxy, ↓reduceIte, SortedDesc]
      exact ⟨Or.inl ((keyIdxDescLtB_eq_true x y).mp hxy), hy⟩
    · have hxyf : keyIdxDescLtB x y = false := Bool.eq_false_iff.mpr hxy
      simp only [hxyf, Bool.false_eq_true, ↓reduceIte]
      have hyx : keyIdxDescLt y x ∨ y = x := by
        have hnx : ¬ keyIdxDescLt x y := by intro h; exact hxy ((keyIdxDescLtB_eq_true x y).mpr h)
        rcases keyIdxDescLt_total x y with h1 | h2 | h3
        · exact absurd h1 hnx
        · exact Or.inr h2.symm
        · exact Or.inl h3
      cases tl with
      | nil =>
        simp [insertDesc, SortedDesc]
        exact hyx
      | cons z tl' =>
        simp only [SortedDesc] at hy
        have ihtl := ih hy.2
        simp only [insertDesc] at ihtl ⊢
        by_cases hxz : keyIdxDescLtB x z = true
        · simp only [hxz, ↓reduceIte, SortedDesc]
          exact ⟨hyx, Or.inl ((keyIdxDescLtB_eq_true x z).mp hxz), hy.2⟩
        · have hxzf : keyIdxDescLtB x z = false := Bool.eq_false_iff.mpr hxz
          simp only [hxzf, Bool.false_eq_true, ↓reduceIte] at ihtl ⊢
          exact ⟨hy.1, ihtl⟩

theorem sortDesc_sorted (xs : List (KeyIdx Nat)) : SortedDesc (sortDesc xs) := by
  induction xs with
  | nil => simp [sortDesc, SortedDesc]
  | cons x tl ih => exact insertDesc_sorted x (sortDesc tl) ih

private theorem mergeDesc_insert_left (x : KeyIdx Nat) (xs ys : List (KeyIdx Nat))
    (hx : SortedDesc xs) (hy : SortedDesc ys) :
    mergeDesc (insertDesc x xs) ys = insertDesc x (mergeDesc xs ys) := by
  induction xs generalizing ys with
  | nil =>
    simp [insertDesc, mergeDesc, insertDesc_eq_mergeDesc]
  | cons a xs' ihx =>
    induction ys with
    | nil =>
      simp [mergeDesc_nil_right]
    | cons b ys' ihy =>
      have hx' : SortedDesc xs' := by
        cases xs' with | nil => trivial | cons _ _ => exact hx.2
      have hy' : SortedDesc ys' := by
        cases ys' with | nil => trivial | cons _ _ => exact hy.2
      simp only [insertDesc, mergeDesc]
      by_cases hxa : keyIdxDescLtB x a = true <;> by_cases hab : keyIdxDescLtB a b = true
      · have hxb : keyIdxDescLtB x b = true := by
          rw [keyIdxDescLtB_eq_true]
          exact keyIdxDescLt_trans ((keyIdxDescLtB_eq_true x a).mp hxa)
                                   ((keyIdxDescLtB_eq_true a b).mp hab)
        simp [hxa, hab, hxb, mergeDesc, insertDesc]
      · have habf : keyIdxDescLtB a b = false := Bool.eq_false_iff.mpr hab
        by_cases hxb : keyIdxDescLtB x b = true
        · simp [hxa, habf, hxb, mergeDesc, insertDesc]
        · have hxbf : keyIdxDescLtB x b = false := Bool.eq_false_iff.mpr hxb
          simp only [hxa, habf, hxbf, ↓reduceIte, Bool.false_eq_true, mergeDesc, insertDesc]
          congr 1
          have hstep := ihy hy'
          simpa [insertDesc, hxa] using hstep
      · have hxaf : keyIdxDescLtB x a = false := Bool.eq_false_iff.mpr hxa
        simp only [hxaf, hab, ↓reduceIte, Bool.false_eq_true, mergeDesc, insertDesc]
        congr 1
        exact ihx (b :: ys') hx' hy
      · have hxaf : keyIdxDescLtB x a = false := Bool.eq_false_iff.mpr hxa
        have habf : keyIdxDescLtB a b = false := Bool.eq_false_iff.mpr hab
        have hxb : keyIdxDescLtB x b = false := by
          cases h : keyIdxDescLtB x b
          · rfl
          · exfalso
            have hxbl := (keyIdxDescLtB_eq_true x b).mp h
            have hna : ¬ keyIdxDescLt x a := by intro h'; exact hxa ((keyIdxDescLtB_eq_true x a).mpr h')
            have hnab : ¬ keyIdxDescLt a b := by intro h'; exact hab ((keyIdxDescLtB_eq_true a b).mpr h')
            rcases keyIdxDescLt_total x a with h1 | h2 | h3
            · exact hna h1
            · subst h2; exact hnab hxbl
            · rcases keyIdxDescLt_total a b with h4 | h5 | h6
              · exact hnab h4
              · subst h5; exact keyIdxDescLt_asymm hxbl h3
              · exact keyIdxDescLt_asymm hxbl (keyIdxDescLt_trans h6 h3)
        simp only [hxaf, habf, hxb, Bool.false_eq_true, ↓reduceIte, mergeDesc, insertDesc]
        congr 1
        have hstep := ihy hy'
        simpa [insertDesc, hxaf] using hstep

private theorem sortDesc_append (xs ys : List (KeyIdx Nat)) :
    sortDesc (xs ++ ys) = mergeDesc (sortDesc xs) (sortDesc ys) := by
  induction xs with
  | nil => simp [sortDesc, mergeDesc]
  | cons x tl ih =>
    simp only [List.cons_append, sortDesc]
    rw [ih, mergeDesc_insert_left x (sortDesc tl) (sortDesc ys) (sortDesc_sorted tl) (sortDesc_sorted ys)]

private theorem take_mergeDesc_take (k : Nat) (xs ys : List (KeyIdx Nat)) :
    (mergeDesc (xs.take k) (ys.take k)).take k = (mergeDesc xs ys).take k := by
  induction k generalizing xs ys with
  | zero => simp
  | succ k ih =>
    cases xs with
    | nil => simp [mergeDesc, List.take_take]
    | cons x xs' =>
      cases ys with
      | nil => simp [mergeDesc_nil_right, List.take_take]
      | cons y ys' =>
        simp only [List.take_succ_cons, mergeDesc]
        by_cases hxy : keyIdxDescLtB x y = true
        · simp only [hxy, ↓reduceIte, List.take_succ_cons]
          congr 1
          have h1 : y :: ys'.take k = (y :: ys').take (k + 1) := rfl
          rw [h1]
          calc (mergeDesc (xs'.take k) ((y :: ys').take (k + 1))).take k
              = (mergeDesc ((xs'.take k).take k) (((y :: ys').take (k + 1)).take k)).take k :=
                (ih (xs'.take k) ((y :: ys').take (k + 1))).symm
            _ = (mergeDesc (xs'.take k) ((y :: ys').take k)).take k := by
                rw [List.take_take, List.take_take, Nat.min_self, Nat.min_eq_left (Nat.le_succ k)]
            _ = (mergeDesc xs' (y :: ys')).take k := ih xs' (y :: ys')
        · have hxyf : keyIdxDescLtB x y = false := Bool.eq_false_iff.mpr hxy
          simp only [hxyf, Bool.false_eq_true, ↓reduceIte, List.take_succ_cons]
          congr 1
          have h1 : x :: xs'.take k = (x :: xs').take (k + 1) := rfl
          rw [h1]
          calc (mergeDesc ((x :: xs').take (k + 1)) (ys'.take k)).take k
              = (mergeDesc (((x :: xs').take (k + 1)).take k) ((ys'.take k).take k)).take k :=
                (ih ((x :: xs').take (k + 1)) (ys'.take k)).symm
            _ = (mergeDesc ((x :: xs').take k) (ys'.take k)).take k := by
                rw [List.take_take, List.take_take, Nat.min_self, Nat.min_eq_left (Nat.le_succ k)]
            _ = (mergeDesc (x :: xs') ys').take k := ih (x :: xs') ys'

/-- Master Parallel TopK Correctness & Determinism Theorem:
    For ANY chunking `chunks` of input `(key, idx)` pairs and ANY `k`,
    chunk-wise parallel TopK merge produces the EXACT same deterministic output as
    globally sorting under `keyIdxDescLt` (value descending, smaller index wins ties)
    and taking the first `k` elements. -/
theorem topk_eq_take_sort (k : Nat) (chunks : List (List (KeyIdx Nat))) :
    parallelTopK k chunks = (sortDesc chunks.flatten).take k := by
  have hgen : ∀ (acc : List (KeyIdx Nat)) (cs : List (List (KeyIdx Nat))),
      cs.foldl (fun a ch => mergeTopK k a ((sortDesc ch).take k)) ((sortDesc acc).take k) =
      (sortDesc (acc ++ cs.flatten)).take k := by
    intro acc cs
    induction cs generalizing acc with
    | nil => simp [List.append_nil]
    | cons ch rest ih =>
      simp only [List.foldl_cons, List.flatten_cons]
      have hstep : mergeTopK k ((sortDesc acc).take k) ((sortDesc ch).take k) =
                   (sortDesc (acc ++ ch)).take k := by
        unfold mergeTopK
        rw [take_mergeDesc_take, ← sortDesc_append]
      rw [hstep, ih (acc ++ ch), List.append_assoc]
  have h := hgen [] chunks
  simpa [parallelTopK, sortDesc] using h

end Bean.Verified

/-! ### Axiom Audit (must report ONLY standard core Lean axioms: `propext`, `Quot.sound`, `Classical.choice`, or empty!) -/
#print axioms Bean.Verified.linearRecurrence_assoc
#print axioms Bean.Verified.linearRecurrence_id_left
#print axioms Bean.Verified.linearRecurrence_id_right
#print axioms Bean.Verified.segmentedOp_assoc
#print axioms Bean.Verified.segmentedOp_id_left
#print axioms Bean.Verified.segmentedOp_id_right
#print axioms Bean.Verified.koggeStone_eq_seqScan
#print axioms Bean.Verified.blelloch_eq_seqScan
#print axioms Bean.Verified.hierarchicalScan_eq_seqScan
#print axioms Bean.Verified.streamCompact_eq_filter
#print axioms Bean.Verified.keyIdxLt_trans
#print axioms Bean.Verified.keyIdxDescLt_total
#print axioms Bean.Verified.countingPass_stable
#print axioms Bean.Verified.radixSort_sorted_and_stable
#print axioms Bean.Verified.topk_eq_take_sort
