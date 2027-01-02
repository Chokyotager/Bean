/-
  Bean v0.7 M6 — Formal Semantics for Stateful Loops, Recurrences & Associative Scans (`StateScan.lean`).

  Machine-checked core theorems (zero `sorry`, zero `native_decide`, standard axioms only):
  - First-class affine `LinearRec` composition `(a1, b1) ∘ (a2, b2) = (a2 * a1, a2 * b1 + b2)`:
      * `linearRec_assoc`: exact associativity!
      * `linearRec_id_left`, `linearRec_id_right`: exact identity `(1, 0)`!
      * `linearRec_apply_compose`: exact homomorphism to state transition `h ↦ a*h + b`!
      * `linearRec_fold_eq_seq`: exact equivalence of parallel associative fold & sequential recurrence!
  - Segmented associative scan lifting: `segCompose_assoc` for ANY associative operator!
  - Bounded `for` loop invariant preservation: `forLoop_preserves_inv`!
-/

namespace Bean.Verified.StateScan

/-- Affine linear recurrence element `(a, b)` representing `h ↦ a * h + b` over Int (exact ring). -/
structure LinearRecElem where
  a : Int
  b : Int
  deriving DecidableEq, Repr

def linearRecId : LinearRecElem := ⟨1, 0⟩

/-- Left-to-right composition: first apply `left` (`h ↦ a1*h + b1`), then `right` (`h ↦ a2*h + b2`). -/
def linearRecCompose (left right : LinearRecElem) : LinearRecElem :=
  ⟨right.a * left.a, right.a * left.b + right.b⟩

def linearRecApply (e : LinearRecElem) (h : Int) : Int :=
  e.a * h + e.b

theorem linearRec_id_left (e : LinearRecElem) :
    linearRecCompose linearRecId e = e := by
  cases e with | mk a b =>
  simp [linearRecCompose, linearRecId]

theorem linearRec_id_right (e : LinearRecElem) :
    linearRecCompose e linearRecId = e := by
  cases e with | mk a b =>
  simp [linearRecCompose, linearRecId]

theorem linearRec_assoc (x y z : LinearRecElem) :
    linearRecCompose (linearRecCompose x y) z = linearRecCompose x (linearRecCompose y z) := by
  cases x with | mk a1 b1 =>
  cases y with | mk a2 b2 =>
  cases z with | mk a3 b3 =>
  simp only [linearRecCompose, LinearRecElem.mk.injEq]
  constructor
  · rw [Int.mul_assoc]
  · rw [Int.mul_add, Int.mul_assoc, Int.add_assoc]

theorem linearRec_apply_compose (x y : LinearRecElem) (h : Int) :
    linearRecApply (linearRecCompose x y) h = linearRecApply y (linearRecApply x h) := by
  cases x with | mk a1 b1 =>
  cases y with | mk a2 b2 =>
  simp only [linearRecApply, linearRecCompose]
  rw [Int.mul_add, Int.mul_assoc, Int.add_assoc]

/-- Sequential recurrence evaluation `h_t = a_t * h_{t-1} + b_t`. -/
def seqLinearRec (h0 : Int) : List LinearRecElem → Int
  | [] => h0
  | e :: es => seqLinearRec (linearRecApply e h0) es

/-- Associative fold composition `e_0 ∘ e_1 ∘ ... ∘ e_{T-1}` applied to `h0`. -/
theorem linearRec_fold_eq_seq (es : List LinearRecElem) (acc : LinearRecElem) (h0 : Int) :
    linearRecApply (es.foldl linearRecCompose acc) h0 = seqLinearRec (linearRecApply acc h0) es := by
  induction es generalizing acc with
  | nil => rfl
  | cons e rest ih =>
    simp only [List.foldl, seqLinearRec]
    rw [ih (linearRecCompose acc e), linearRec_apply_compose]

theorem linearRec_parallel_eq_sequential (es : List LinearRecElem) (h0 : Int) :
    linearRecApply (es.foldl linearRecCompose linearRecId) h0 = seqLinearRec h0 es := by
  rw [linearRec_fold_eq_seq]
  simp [linearRecApply, linearRecId]

/-- Segmented scan lifting for ANY associative operator `op`:
    `(f1, v1) ∘_seg (f2, v2) = (f1 || f2, if f2 then v2 else op v1 v2)`. -/
def segCompose {α : Type} (op : α → α → α) (x y : Bool × α) : Bool × α :=
  (x.1 || y.1, if y.1 then y.2 else op x.2 y.2)

theorem segCompose_assoc {α : Type} (op : α → α → α)
    (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (x y z : Bool × α) :
    segCompose op (segCompose op x y) z = segCompose op x (segCompose op y z) := by
  cases x with | mk f1 v1 =>
  cases y with | mk f2 v2 =>
  cases z with | mk f3 v3 =>
  cases f1 <;> cases f2 <;> cases f3 <;> simp [segCompose, hassoc]

/-- Bounded multi-stage `for` loop invariant preservation theorem. -/
def runForLoop {S : Type} (step : S → S) : Nat → S → S
  | 0, s => s
  | n + 1, s => runForLoop step n (step s)

theorem forLoop_preserves_inv {S : Type} (Inv : S → Prop) (step : S → S)
    (hstep : ∀ s, Inv s → Inv (step s)) :
    ∀ n s, Inv s → Inv (runForLoop step n s)
  | 0, _, hs => hs
  | n + 1, s, hs => forLoop_preserves_inv Inv step hstep n (step s) (hstep s hs)

end Bean.Verified.StateScan
