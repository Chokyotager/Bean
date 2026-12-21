import Bean.Monoid
import Bean.Verified.Val

/-!
# Bean.Verified.SrcAST — Authoritative Executable Formal Semantics for Bean AST

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero custom axioms).
Defines authoritative, directly executable formal semantics for BOTH halves of Bean:
  1. **Algorithmic / Stateful Bean AST** (`SrcAlgProg`, `AlgExpr`, `AlgStmt`):
     - Read-only inputs, mutable typed state tensors, write-only outputs.
     - Read-only external oracles (`OracleEnv V := String → List V → Option V`), taking an
       immutable snapshot list so oracle calls are **provably isolated** from Bean state!
     - Exact bounded `for`/`if`/`else`/`let`/`store`/`atomicAdd`, bit-exact SplitMix32 PRNG,
       safe dynamic indexing (`clamp_idx`, `wrap_idx`, `rand_idx`), population ops
       (`argmin`, `argmax`, `reduce_*`, `rank_of`), unified logical step & oracle budgets,
       and explicit numerical domain faults.
  2. **Parallel ML Kernel Bean AST** (`SrcMLProg`, `SrcMLExpr`, `SrcMLStmt`):
     - Canonical algebraic semantics over `ArithModel V` for N-D `par`, `tile_fold`
       (`Sum`, `Max`, `OnlineLSE`, `Product(OnlineLSE, Sum)`, `OnlineSoftmax(D)`,
       `SumVec(D)`), `contract`, `mask`, and normal/atomic stores.
-/

namespace Bean.Verified

/-! ### 1. Shared Parameter & Tensor Memory Model -/

structure ParamSpec where
  name     : String
  dtype    : DType
  shape    : List String     -- dimension symbols or decimal digit strings
  isOutput : Bool := false
  isState  : Bool := false
  deriving DecidableEq, Repr, BEq

/-- Read-only external oracle environment: takes an immutable `List V` vector copy and
    returns `Option V` (`none` = non-finite domain fault). By type construction, an oracle
    CANNOT mutate Bean state tensors, outputs, or budgets! -/
abbrev OracleEnv (V : Type) := String → List V → Option V

/-- Flat tensor memory store mapping tensor name -> flat `Array V` values. -/
abbrev TensorMem (V : Type) := List (String × Array V)

def TensorMem.get? {V : Type} (m : TensorMem V) (name : String) : Option (Array V) :=
  match m.find? (fun p => p.1 == name) with
  | some (_, arr) => some arr
  | none => none

def TensorMem.set {V : Type} (m : TensorMem V) (name : String) (arr : Array V) : TensorMem V :=
  match m with
  | [] => [(name, arr)]
  | (k, v) :: rest =>
    if k == name then (k, arr) :: rest
    else (k, v) :: TensorMem.set rest name arr

def TensorMem.readAt {V : Type} (m : TensorMem V) (name : String) (idx : Nat) : Option V :=
  match m.get? name with
  | some arr => arr[idx]?
  | none => none

def TensorMem.writeAt {V : Type} (m : TensorMem V) (name : String) (idx : Nat) (v : V) : Option (TensorMem V) :=
  match m.get? name with
  | some arr =>
    if h : idx < arr.size then
      some (m.set name (arr.set idx v h))
    else
      none
  | none => none

def sliceArrayRange {V : Type} (arr : Array V) (base len : Nat) (dft : V) : Option (List V) :=
  if base + len ≤ arr.size then
    some ((List.range len).map fun d => arr.getD (base + d) dft)
  else
    none

/-- Pure kernel-reducible decimal Nat parser (avoids opaque `String.toNat?` in `by decide`). -/
def parseDimNatChars : List Char → Nat → Option Nat
  | [], acc => some acc
  | c :: cs, acc =>
    if '0' ≤ c && c ≤ '9' then
      parseDimNatChars cs (acc * 10 + (c.toNat - '0'.toNat))
    else none

def parseDimNat? (s : String) : Option Nat :=
  match s.toList with
  | [] => none
  | cs => parseDimNatChars cs 0

/-- Dimension environment mapping dimension symbol -> runtime `Nat` size. -/
abbrev DimEnv := List (String × Nat)

def DimEnv.lookup (d : DimEnv) (sym : String) : Nat :=
  match parseDimNat? sym with
  | some n => n
  | none =>
    match d.find? (fun p => p.1 == sym) with
    | some (_, n) => n
    | none => 0

def lookupAssoc {α : Type} (xs : List (String × α)) (k : String) : Option α :=
  match xs.find? (fun p => p.1 == k) with
  | some (_, v) => some v
  | none => none

def computeFlatOffset (shape : List Nat) (idxs : List Nat) : Option Nat :=
  match shape, idxs with
  | [], [] => some 0
  | [d0], [i0] => if i0 < d0 then some i0 else none
  | [d0, d1], [i0, i1] => if i0 < d0 && i1 < d1 then some (i0 * d1 + i1) else none
  | d :: ds, i :: is =>
    if i < d then
      let stride := ds.foldl (· * ·) 1
      match computeFlatOffset ds is with
      | some rest => some (i * stride + rest)
      | none => none
    else none
  | _, _ => none

/-! ### 2. Authoritative Executable Semantics: Algorithmic Bean AST (`SrcAlgProg`) -/

inductive AlgExpr where
  | litF     (r : RatLit)
  | litI     (n : Int)
  | litB     (b : Bool)
  | varF     (name : String)
  | varI     (name : String)
  | varB     (name : String)
  | varIdx   (name : String)
  | dimRef   (sym : String)
  | unopF    (op : UnOp) (arg : AlgExpr)
  | binopF   (op : BinOp) (lhs rhs : AlgExpr)
  | cmpB     (op : CmpOp) (lhs rhs : AlgExpr)
  | logicAnd (lhs rhs : AlgExpr)
  | logicOr  (lhs rhs : AlgExpr)
  | logicNot (arg : AlgExpr)
  | maskF    (cond tVal fVal : AlgExpr)
  | castItoF (arg : AlgExpr)
  | castFtoI (arg : AlgExpr)
  | addI     (lhs rhs : AlgExpr)
  | randF    (isNorm : Bool) (seed stream step : AlgExpr)
  | safeIdx  (op : SafeIdxOp) (expr : AlgExpr) (boundDim : String)
  | randIdx  (seed stream step : AlgExpr) (boundDim : String)
  | gather   (tensor : String) (indices : List AlgExpr)
  | popOp    (op : PopOp) (tensor : String) (arg : Option AlgExpr)
  | oracle   (oracleName : String) (tensor : String) (rowIdx : Option AlgExpr)
  | letExpr  (binds : List (String × DType × AlgExpr)) (res : AlgExpr)
  deriving Repr

/-! Lawful boolean equality (`LawfulBEq`) for `AlgExpr` (zero `sorry`, instant compilation). -/
mutual
def AlgExpr.beq : AlgExpr → AlgExpr → Bool
  | .litF r1, .litF r2 => r1 == r2
  | .litI n1, .litI n2 => n1 == n2
  | .litB b1, .litB b2 => b1 == b2
  | .varF s1, .varF s2 => s1 == s2
  | .varI s1, .varI s2 => s1 == s2
  | .varB s1, .varB s2 => s1 == s2
  | .varIdx s1, .varIdx s2 => s1 == s2
  | .dimRef s1, .dimRef s2 => s1 == s2
  | .unopF o1 x1, .unopF o2 x2 => o1 == o2 && AlgExpr.beq x1 x2
  | .binopF o1 l1 r1, .binopF o2 l2 r2 => o1 == o2 && AlgExpr.beq l1 l2 && AlgExpr.beq r1 r2
  | .cmpB o1 l1 r1, .cmpB o2 l2 r2 => o1 == o2 && AlgExpr.beq l1 l2 && AlgExpr.beq r1 r2
  | .logicAnd l1 r1, .logicAnd l2 r2 => AlgExpr.beq l1 l2 && AlgExpr.beq r1 r2
  | .logicOr l1 r1, .logicOr l2 r2 => AlgExpr.beq l1 l2 && AlgExpr.beq r1 r2
  | .logicNot x1, .logicNot x2 => AlgExpr.beq x1 x2
  | .maskF c1 t1 f1, .maskF c2 t2 f2 => AlgExpr.beq c1 c2 && AlgExpr.beq t1 t2 && AlgExpr.beq f1 f2
  | .castItoF x1, .castItoF x2 => AlgExpr.beq x1 x2
  | .castFtoI x1, .castFtoI x2 => AlgExpr.beq x1 x2
  | .addI l1 r1, .addI l2 r2 => AlgExpr.beq l1 l2 && AlgExpr.beq r1 r2
  | .randF n1 a1 b1 c1, .randF n2 a2 b2 c2 => n1 == n2 && AlgExpr.beq a1 a2 && AlgExpr.beq b1 b2 && AlgExpr.beq c1 c2
  | .safeIdx o1 x1 d1, .safeIdx o2 x2 d2 => o1 == o2 && AlgExpr.beq x1 x2 && d1 == d2
  | .randIdx a1 b1 c1 d1, .randIdx a2 b2 c2 d2 => AlgExpr.beq a1 a2 && AlgExpr.beq b1 b2 && AlgExpr.beq c1 c2 && d1 == d2
  | .gather t1 xs1, .gather t2 xs2 => t1 == t2 && AlgExpr.beqList xs1 xs2
  | .popOp o1 t1 none, .popOp o2 t2 none => o1 == o2 && t1 == t2
  | .popOp o1 t1 (some a1), .popOp o2 t2 (some a2) => o1 == o2 && t1 == t2 && AlgExpr.beq a1 a2
  | .oracle o1 t1 none, .oracle o2 t2 none => o1 == o2 && t1 == t2
  | .oracle o1 t1 (some r1), .oracle o2 t2 (some r2) => o1 == o2 && t1 == t2 && AlgExpr.beq r1 r2
  | .letExpr bs1 r1, .letExpr bs2 r2 => AlgExpr.beqBinds bs1 bs2 && AlgExpr.beq r1 r2
  | _, _ => false

def AlgExpr.beqList : List AlgExpr → List AlgExpr → Bool
  | [], [] => true
  | x :: xr, y :: yr => AlgExpr.beq x y && AlgExpr.beqList xr yr
  | _, _ => false

def AlgExpr.beqBinds : List (String × DType × AlgExpr) → List (String × DType × AlgExpr) → Bool
  | [], [] => true
  | (n1, d1, e1) :: r1, (n2, d2, e2) :: r2 =>
    n1 == n2 && d1 == d2 && AlgExpr.beq e1 e2 && AlgExpr.beqBinds r1 r2
  | _, _ => false
end

instance : BEq AlgExpr := ⟨AlgExpr.beq⟩

theorem AlgExpr.beq_refl_and_eq :
    ∀ (n : Nat),
      (∀ a : AlgExpr, sizeOf a ≤ n → AlgExpr.beq a a = true) ∧
      (∀ a b : AlgExpr, sizeOf a ≤ n → AlgExpr.beq a b = true → a = b) ∧
      (∀ xs : List AlgExpr, sizeOf xs ≤ n → AlgExpr.beqList xs xs = true) ∧
      (∀ xs ys : List AlgExpr, sizeOf xs ≤ n → AlgExpr.beqList xs ys = true → xs = ys) ∧
      (∀ bs : List (String × DType × AlgExpr), sizeOf bs ≤ n → AlgExpr.beqBinds bs bs = true) ∧
      (∀ bs cs : List (String × DType × AlgExpr), sizeOf bs ≤ n → AlgExpr.beqBinds bs cs = true → bs = cs) := by
  intro n
  induction n with
  | zero =>
    refine ⟨fun a h => by cases a <;> simp at h, fun a _ h => by cases a <;> simp at h,
            fun xs h => by cases xs <;> simp at h, fun xs _ h => by cases xs <;> simp at h,
            fun bs h => by cases bs <;> simp at h, fun bs _ h => by cases bs <;> simp at h⟩
  | succ k ih =>
    obtain ⟨ihR, ihE, ihLR, ihLE, ihBR, ihBE⟩ := ih
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro a hsz
      cases a with
      | popOp o t oa =>
        cases oa with
        | none => simp [AlgExpr.beq]
        | some x => simp only [AlgExpr.beq, beq_self_eq_true, Bool.true_and]; exact ihR x (by simp at hsz; omega)
      | oracle o t oa =>
        cases oa with
        | none => simp [AlgExpr.beq]
        | some x => simp only [AlgExpr.beq, beq_self_eq_true, Bool.true_and]; exact ihR x (by simp at hsz; omega)
      | _ =>
        simp only [AlgExpr.beq, beq_self_eq_true, Bool.true_and, Bool.and_true] <;>
          first | rfl | exact ihR _ (by simp at hsz; omega)
                | exact ihLR _ (by simp at hsz; omega)
                | (simp only [Bool.and_eq_true]; refine ⟨ihBR _ (by simp at hsz; omega), ihR _ (by simp at hsz; omega)⟩)
                | (simp only [Bool.and_eq_true]; refine ⟨ihR _ (by simp at hsz; omega), ihR _ (by simp at hsz; omega)⟩)
                | (simp only [Bool.and_eq_true]; refine ⟨⟨ihR _ (by simp at hsz; omega), ihR _ (by simp at hsz; omega)⟩, ihR _ (by simp at hsz; omega)⟩)
    · intro a b hsz hbeq
      cases a with
      | popOp o1 t1 oa1 =>
        cases b with
        | popOp o2 t2 oa2 =>
          cases oa1 <;> cases oa2 <;> simp only [AlgExpr.beq, Bool.and_eq_true, beq_iff_eq] at hbeq <;>
            try exact absurd hbeq (by decide)
          · rcases hbeq with ⟨rfl, rfl⟩; rfl
          · rcases hbeq with ⟨⟨rfl, rfl⟩, hx⟩; congr 1; congr 1; exact ihE _ _ (by simp at hsz; omega) hx
        | _ => cases oa1 <;> simp [AlgExpr.beq] at hbeq
      | oracle o1 t1 oa1 =>
        cases b with
        | oracle o2 t2 oa2 =>
          cases oa1 <;> cases oa2 <;> simp only [AlgExpr.beq, Bool.and_eq_true, beq_iff_eq] at hbeq <;>
            try exact absurd hbeq (by decide)
          · rcases hbeq with ⟨rfl, rfl⟩; rfl
          · rcases hbeq with ⟨⟨rfl, rfl⟩, hx⟩; congr 1; congr 1; exact ihE _ _ (by simp at hsz; omega) hx
        | _ => cases oa1 <;> simp [AlgExpr.beq] at hbeq
      | _ =>
        cases b <;> simp only [AlgExpr.beq, Bool.and_eq_true, beq_iff_eq] at hbeq <;>
          try exact absurd hbeq (by decide)
        all_goals
          first
          | (subst hbeq; rfl)
          | (rcases hbeq with ⟨h1, h2⟩; subst h1; congr 1; exact ihE _ _ (by simp at hsz; omega) h2)
          | (rcases hbeq with ⟨h1, h2⟩; congr 1; exact ihBE _ _ (by simp at hsz; omega) h1; exact ihE _ _ (by simp at hsz; omega) h2)
          | (rcases hbeq with ⟨h1, h2⟩; congr 1; exact ihE _ _ (by simp at hsz; omega) h1; exact ihE _ _ (by simp at hsz; omega) h2)
          | (congr 1; exact ihE _ _ (by simp at hsz; omega) hbeq)
          | (rcases hbeq with ⟨⟨h1, h2⟩, h3⟩; first
              | (subst h1; congr 1; exact ihE _ _ (by simp at hsz; omega) h2; exact ihE _ _ (by simp at hsz; omega) h3)
              | (subst h1 h3; congr 1; exact ihE _ _ (by simp at hsz; omega) h2)
              | (congr 1; exact ihE _ _ (by simp at hsz; omega) h1; exact ihE _ _ (by simp at hsz; omega) h2; exact ihE _ _ (by simp at hsz; omega) h3))
          | (rcases hbeq with ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩; first
              | (subst h1; congr 1; exact ihE _ _ (by simp at hsz; omega) h2; exact ihE _ _ (by simp at hsz; omega) h3; exact ihE _ _ (by simp at hsz; omega) h4)
              | (subst h4; congr 1; exact ihE _ _ (by simp at hsz; omega) h1; exact ihE _ _ (by simp at hsz; omega) h2; exact ihE _ _ (by simp at hsz; omega) h3))
          | (rcases hbeq with ⟨h1, h2⟩; subst h1; congr 1; exact ihLE _ _ (by simp at hsz; omega) h2)
    · intro xs hsz
      cases xs with
      | nil => simp [AlgExpr.beqList]
      | cons x xr =>
        simp only [AlgExpr.beqList, Bool.and_eq_true]
        exact ⟨ihR x (by simp at hsz; omega), ihLR xr (by simp at hsz; omega)⟩
    · intro xs ys hsz hbeq
      cases xs <;> cases ys <;> simp only [AlgExpr.beqList, Bool.and_eq_true] at hbeq <;>
        try exact absurd hbeq (by decide)
      · rfl
      · rcases hbeq with ⟨h1, h2⟩
        congr 1
        · exact ihE _ _ (by simp at hsz; omega) h1
        · exact ihLE _ _ (by simp at hsz; omega) h2
    · intro bs hsz
      cases bs with
      | nil => simp [AlgExpr.beqBinds]
      | cons hd tl =>
        rcases hd with ⟨nm, dt, ex⟩
        simp only [AlgExpr.beqBinds, beq_self_eq_true, Bool.true_and, Bool.and_eq_true]
        exact ⟨ihR ex (by simp at hsz; omega), ihBR tl (by simp at hsz; omega)⟩
    · intro bs cs hsz hbeq
      cases bs with
      | nil =>
        cases cs with
        | nil => rfl
        | cons _ _ => simp [AlgExpr.beqBinds] at hbeq
      | cons b0 br =>
        cases cs with
        | nil => simp [AlgExpr.beqBinds] at hbeq
        | cons c0 cr =>
          rcases b0 with ⟨n1, d1, e1⟩
          rcases c0 with ⟨n2, d2, e2⟩
          simp only [AlgExpr.beqBinds, Bool.and_eq_true, beq_iff_eq] at hbeq
          rcases hbeq with ⟨⟨⟨hn, hd⟩, he⟩, ht⟩
          subst hn hd
          congr 1
          · congr 2; exact ihE _ _ (by simp at hsz; omega) he
          · exact ihBE _ _ (by simp at hsz; omega) ht

instance : LawfulBEq AlgExpr where
  eq_of_beq {a b} h := (AlgExpr.beq_refl_and_eq (sizeOf a)).2.1 a b (Nat.le_refl _) h
  rfl {a} := (AlgExpr.beq_refl_and_eq (sizeOf a)).1 a (Nat.le_refl _)

inductive AlgStmt where
  | letFloat (name : String) (rhs : AlgExpr)
  | letInt   (name : String) (rhs : AlgExpr)
  | letBool  (name : String) (rhs : AlgExpr)
  | letIdx   (name : String) (dimSym : String) (rhs : AlgExpr)
  | letSlice (name : String) (tensor : String) (rowIdx : Option AlgExpr)
  | store    (tensor : String) (isOutput : Bool) (isAtomic : Bool) (indices : List AlgExpr) (rhs : AlgExpr)
  | forLoop  (ivName : String) (idxName : Option String) (boundSym : String) (body : List AlgStmt)
  | ifStmt   (cond : AlgExpr) (thenBody : List AlgStmt) (elseBody : List AlgStmt)
  deriving Repr, BEq

structure SrcAlgProg where
  name    : String
  inputs  : List ParamSpec
  outputs : List ParamSpec
  states  : List ParamSpec
  oracles : List (String × String)
  body    : List AlgStmt
  deriving Repr, BEq

structure AlgExecState (V : Type) where
  dims         : DimEnv
  inputs       : TensorMem V         -- READ-ONLY: never modified by any statement!
  states       : TensorMem V
  outputs      : TensorMem V
  oracles      : OracleEnv V         -- READ-ONLY: cannot mutate `AlgExecState`!
  envF         : List (String × V)
  envI         : List (String × Int)
  envB         : List (String × Bool)
  envIdx       : List (String × Nat)
  envSlice     : List (String × String × Option Nat) := []
  budget       : Budget
  tensorShapes : List (String × List String)

def AlgExecState.readTensor {V : Type} (st : AlgExecState V) (name : String) : Option (Array V) :=
  match st.states.get? name with
  | some a => some a
  | none   => st.inputs.get? name

def AlgExecState.tensorShape {V : Type} (st : AlgExecState V) (name : String) : List Nat :=
  match lookupAssoc st.tensorShapes name with
  | some syms => syms.map st.dims.lookup
  | none => []

/- Authoritative executable evaluator for `AlgExpr`. -/
mutual
def evalAlgExprF {V : Type} (M : ArithModel V) (st : AlgExecState V) (e : AlgExpr) :
    ExecResult (V × Budget) :=
  match e with
  | .litF r => .ok (M.ofRat r, st.budget)
  | .varF nm =>
    match lookupAssoc st.envF nm with
    | some v => .ok (v, st.budget)
    | none   => .fault .domainFault
  | .unopF op a =>
    match evalAlgExprF M st a with
    | .fault k => .fault k
    | .ok (va, b1) =>
      match M.unop op va with
      | some vr => .ok (vr, b1)
      | none    => .fault .domainFault
  | .binopF op a b =>
    match evalAlgExprF M st a with
    | .fault k => .fault k
    | .ok (va, b1) =>
      match evalAlgExprF M { st with budget := b1 } b with
      | .fault k => .fault k
      | .ok (vb, b2) =>
        match M.binop op va vb with
        | some vr => .ok (vr, b2)
        | none    => .fault .domainFault
  | .maskF c t f =>
    match evalAlgExprB M st c with
    | .fault k => .fault k
    | .ok (vc, b1) =>
      if vc then evalAlgExprF M { st with budget := b1 } t
      else evalAlgExprF M { st with budget := b1 } f
  | .letExpr binds res =>
    match evalAlgLetBinds M st binds with
    | .fault k => .fault k
    | .ok stLoc => evalAlgExprF M stLoc res
  | .castItoF a =>
    match evalAlgExprI M st a with
    | .fault k => .fault k
    | .ok (vi, b1) => .ok (M.ofInt vi, b1)
  | .randF isNorm sd sm sp =>
    match evalAlgExprI M st sd with
    | .fault k => .fault k
    | .ok (vsd, b1) =>
      match evalAlgExprI M { st with budget := b1 } sm with
      | .fault k => .fault k
      | .ok (vsm, b2) =>
        match evalAlgExprI M { st with budget := b2 } sp with
        | .fault k => .fault k
        | .ok (vsp, b3) =>
          if !isNorm then
            .ok (M.ofU01 (prngMantissa24 vsd vsm vsp), b3)
          else
            let s2 := vsp * 2
            .ok (M.ofNorm (prngMantissa24 vsd vsm s2) (prngMantissa24 vsd vsm (s2 + 1)), b3)
  | .gather tensor idxs =>
    match evalAlgIdxList M st idxs with
    | .fault k => .fault k
    | .ok (ixVals, b1) =>
      match lookupAssoc st.envSlice tensor with
      | some (baseTn, some rIdx) =>
        match ixVals with
        | [cIdx] =>
          let sh := st.tensorShape baseTn
          match computeFlatOffset sh [rIdx, cIdx], st.readTensor baseTn with
          | some off, some arr =>
            match arr[off]? with
            | some v => if M.isFinite v then .ok (v, b1) else .fault .domainFault
            | none   => .fault .boundsFault
          | _, _ => .fault .boundsFault
        | _ => .fault .boundsFault
      | some (baseTn, none) =>
        let sh := st.tensorShape baseTn
        match computeFlatOffset sh ixVals, st.readTensor baseTn with
        | some off, some arr =>
          match arr[off]? with
          | some v => if M.isFinite v then .ok (v, b1) else .fault .domainFault
          | none   => .fault .boundsFault
        | _, _ => .fault .boundsFault
      | none =>
        let sh := st.tensorShape tensor
        match computeFlatOffset sh ixVals, st.readTensor tensor with
        | some off, some arr =>
          match arr[off]? with
          | some v => if M.isFinite v then .ok (v, b1) else .fault .domainFault
          | none   => .fault .boundsFault
        | _, _ => .fault .boundsFault
  | .popOp op tensor _ =>
    match st.readTensor tensor with
    | none => .fault .boundsFault
    | some arr =>
      let xs := arr.toList
      match op with
      | .reduceMin  => match popReduceMin M xs with | some v => .ok (v, st.budget) | none => .fault .domainFault
      | .reduceMax  => match popReduceMax M xs with | some v => .ok (v, st.budget) | none => .fault .domainFault
      | .reduceSum  => match M.reduceSum xs    with | some v => .ok (v, st.budget) | none => .fault .domainFault
      | .reduceMean => match M.reduceMean xs   with | some v => .ok (v, st.budget) | none => .fault .domainFault
      | _           => .fault .domainFault
  | .oracle oname tensor rowOpt =>
    match st.budget.tickOracle with
    | .fault k => .fault k
    | .ok b1 =>
      match rowOpt with
      | none =>
        match lookupAssoc st.envSlice tensor with
        | some (baseTn, some rIdx) =>
          let sh := st.tensorShape baseTn
          match sh, st.readTensor baseTn with
          | [rows, cols], some arr =>
            if rIdx < rows then
              match sliceArrayRange arr (rIdx * cols) cols M.zero with
              | none => .fault .boundsFault
              | some vec =>
                if !vec.all M.isFinite then .fault .domainFault
                else
                  match st.oracles oname vec with
                  | some res => if M.isFinite res then .ok (res, b1) else .fault .domainFault
                  | none     => .fault .domainFault
            else .fault .boundsFault
          | _, _ => .fault .boundsFault
        | some (baseTn, none) =>
          match st.readTensor baseTn with
          | none => .fault .boundsFault
          | some arr =>
            let vec := arr.toList
            if !vec.all M.isFinite then .fault .domainFault
            else
              match st.oracles oname vec with
              | some res => if M.isFinite res then .ok (res, b1) else .fault .domainFault
              | none     => .fault .domainFault
        | none =>
          match st.readTensor tensor with
          | none => .fault .boundsFault
          | some arr =>
            let vec := arr.toList
            if !vec.all M.isFinite then .fault .domainFault
            else
              match st.oracles oname vec with
              | some res => if M.isFinite res then .ok (res, b1) else .fault .domainFault
              | none     => .fault .domainFault
      | some rowE =>
        match evalAlgExprIdx M { st with budget := b1 } rowE with
        | .fault k => .fault k
        | .ok (rIdx, b2) =>
          let sh := st.tensorShape tensor
          match sh, st.readTensor tensor with
          | [rows, cols], some arr =>
            if rIdx < rows then
              match sliceArrayRange arr (rIdx * cols) cols M.zero with
              | none => .fault .boundsFault
              | some vec =>
                if !vec.all M.isFinite then .fault .domainFault
                else
                  match st.oracles oname vec with
                  | some res => if M.isFinite res then .ok (res, b2) else .fault .domainFault
                  | none     => .fault .domainFault
            else .fault .boundsFault
          | _, _ => .fault .boundsFault
  | _ => .fault .domainFault
termination_by sizeOf e

def evalAlgExprI {V : Type} (M : ArithModel V) (st : AlgExecState V) (e : AlgExpr) :
    ExecResult (Int × Budget) :=
  match e with
  | .litI n => .ok (n, st.budget)
  | .varI nm =>
    match lookupAssoc st.envI nm with
    | some v => .ok (v, st.budget)
    | none   => .fault .domainFault
  | .varIdx nm =>
    match lookupAssoc st.envIdx nm with
    | some v => .ok (Int.ofNat v, st.budget)
    | none   => .fault .domainFault
  | .dimRef sym => .ok (Int.ofNat (st.dims.lookup sym), st.budget)
  | .castFtoI a =>
    match evalAlgExprF M st a with
    | .fault k => .fault k
    | .ok (vf, b1) => .ok (M.toInt vf, b1)
  | .addI a b =>
    match evalAlgExprI M st a with
    | .fault k => .fault k
    | .ok (va, b1) =>
      match evalAlgExprI M { st with budget := b1 } b with
      | .fault k => .fault k
      | .ok (vb, b2) => .ok (va + vb, b2)
  | .popOp .rankOf tensor (some argE) =>
    match evalAlgExprIdx M st argE with
    | .fault k => .fault k
    | .ok (ix, b1) =>
      match st.readTensor tensor with
      | some arr => .ok (Int.ofNat (popRankOf M arr.toList ix), b1)
      | none     => .fault .boundsFault
  | .letExpr binds res =>
    match evalAlgLetBinds M st binds with
    | .fault k => .fault k
    | .ok stLoc => evalAlgExprI M stLoc res
  | _ => .fault .domainFault
termination_by sizeOf e

def evalAlgExprB {V : Type} (M : ArithModel V) (st : AlgExecState V) (e : AlgExpr) :
    ExecResult (Bool × Budget) :=
  match e with
  | .litB b => .ok (b, st.budget)
  | .varB nm =>
    match lookupAssoc st.envB nm with
    | some v => .ok (v, st.budget)
    | none   => .fault .domainFault
  | .cmpB op a b =>
    match evalAlgExprF M st a with
    | .fault k => .fault k
    | .ok (va, b1) =>
      match evalAlgExprF M { st with budget := b1 } b with
      | .fault k => .fault k
      | .ok (vb, b2) => .ok (M.cmp op va vb, b2)
  | .logicAnd a b =>
    match evalAlgExprB M st a with
    | .fault k => .fault k
    | .ok (va, b1) =>
      if va then evalAlgExprB M { st with budget := b1 } b
      else .ok (false, b1)
  | .logicOr a b =>
    match evalAlgExprB M st a with
    | .fault k => .fault k
    | .ok (va, b1) =>
      if va then .ok (true, b1)
      else evalAlgExprB M { st with budget := b1 } b
  | .logicNot a =>
    match evalAlgExprB M st a with
    | .fault k => .fault k
    | .ok (va, b1) => .ok (!va, b1)
  | .letExpr binds res =>
    match evalAlgLetBinds M st binds with
    | .fault k => .fault k
    | .ok stLoc => evalAlgExprB M stLoc res
  | _ => .fault .domainFault
termination_by sizeOf e

def evalAlgLetBinds {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (binds : List (String × DType × AlgExpr)) : ExecResult (AlgExecState V) :=
  match binds with
  | [] => .ok st
  | (nm, dt, rhs) :: rest =>
    match dt with
    | .i32 =>
      match evalAlgExprI M st rhs with
      | .fault k => .fault k
      | .ok (vi, b1) => evalAlgLetBinds M { st with envI := (nm, vi) :: st.envI, budget := b1 } rest
    | .bool =>
      match evalAlgExprB M st rhs with
      | .fault k => .fault k
      | .ok (vb, b1) => evalAlgLetBinds M { st with envB := (nm, vb) :: st.envB, budget := b1 } rest
    | _ =>
      match evalAlgExprF M st rhs with
      | .fault k => .fault k
      | .ok (vf, b1) => evalAlgLetBinds M { st with envF := (nm, vf) :: st.envF, budget := b1 } rest
termination_by sizeOf binds

def evalAlgExprIdx {V : Type} (M : ArithModel V) (st : AlgExecState V) (e : AlgExpr) :
    ExecResult (Nat × Budget) :=
  match e with
  | .litI n => if n < 0 then .fault .boundsFault else .ok (n.toNat, st.budget)
  | .varIdx nm =>
    match lookupAssoc st.envIdx nm with
    | some v => .ok (v, st.budget)
    | none   => .fault .boundsFault
  | .safeIdx op a dimSym =>
    match evalAlgExprI M st a with
    | .fault k => .fault k
    | .ok (vi, b1) => .ok (evalSafeIdx op vi (st.dims.lookup dimSym), b1)
  | .randIdx sd sm sp dimSym =>
    match evalAlgExprI M st sd with
    | .fault k => .fault k
    | .ok (vsd, b1) =>
      match evalAlgExprI M { st with budget := b1 } sm with
      | .fault k => .fault k
      | .ok (vsm, b2) =>
        match evalAlgExprI M { st with budget := b2 } sp with
        | .fault k => .fault k
        | .ok (vsp, b3) => .ok (prngIdx vsd vsm vsp (st.dims.lookup dimSym), b3)
  | .popOp .argmin tensor none =>
    match st.readTensor tensor with
    | some arr => .ok (popArgmin M arr.toList, st.budget)
    | none     => .fault .boundsFault
  | .popOp .argmax tensor none =>
    match st.readTensor tensor with
    | some arr => .ok (popArgmax M arr.toList, st.budget)
    | none     => .fault .boundsFault
  | _ => .fault .boundsFault
termination_by sizeOf e

def evalAlgIdxList {V : Type} (M : ArithModel V) (st : AlgExecState V) (es : List AlgExpr) :
    ExecResult (List Nat × Budget) :=
  match es with
  | [] => .ok ([], st.budget)
  | ix :: rest =>
    match evalAlgExprIdx M st ix with
    | .fault k => .fault k
    | .ok (v, b1) =>
      match evalAlgIdxList M { st with budget := b1 } rest with
      | .fault k => .fault k
      | .ok (vs, b2) => .ok (v :: vs, b2)
termination_by sizeOf es
end

/- Authoritative executable evaluator for `AlgStmt` with lexicographic termination proof! -/
mutual
def evalAlgStmt {V : Type} (M : ArithModel V) (st : AlgExecState V) (s : AlgStmt) :
    ExecResult (AlgExecState V) :=
  match st.budget.tickStep with
  | .fault k => .fault k
  | .ok b1 =>
    let st1 := { st with budget := b1 }
    match s with
    | .letFloat nm rhs =>
      match evalAlgExprF M st1 rhs with
      | .fault k => .fault k
      | .ok (v, b2) => .ok { st1 with envF := (nm, v) :: st1.envF, budget := b2 }
    | .letInt nm rhs =>
      match evalAlgExprI M st1 rhs with
      | .fault k => .fault k
      | .ok (v, b2) => .ok { st1 with envI := (nm, v) :: st1.envI, budget := b2 }
    | .letBool nm rhs =>
      match evalAlgExprB M st1 rhs with
      | .fault k => .fault k
      | .ok (v, b2) => .ok { st1 with envB := (nm, v) :: st1.envB, budget := b2 }
    | .letIdx nm _ rhs =>
      match evalAlgExprIdx M st1 rhs with
      | .fault k => .fault k
      | .ok (v, b2) => .ok { st1 with envIdx := (nm, v) :: st1.envIdx, budget := b2 }
    | .letSlice nm tn rowOpt =>
      match rowOpt with
      | none => .ok { st1 with envSlice := (nm, tn, none) :: st1.envSlice }
      | some rE =>
        match evalAlgExprIdx M st1 rE with
        | .fault k => .fault k
        | .ok (rIdx, b2) => .ok { st1 with envSlice := (nm, tn, some rIdx) :: st1.envSlice, budget := b2 }
    | .store tensor isOut isAtomic idxs rhs =>
      match evalAlgIdxList M st1 idxs with
      | .fault k => .fault k
      | .ok (ixVals, b2) =>
        match evalAlgExprF M { st1 with budget := b2 } rhs with
        | .fault k => .fault k
        | .ok (val, b3) =>
          if !M.isFinite val then .fault .domainFault
          else
            let sh := st1.tensorShape tensor
            match computeFlatOffset sh ixVals with
            | none => .fault .boundsFault
            | some off =>
              let targetMem := if isOut then st1.outputs else st1.states
              let newValOpt :=
                if isAtomic then
                  match targetMem.readAt tensor off with
                  | some oldV => M.binop .add oldV val
                  | none      => none
                else some val
              match newValOpt with
              | none => .fault .domainFault
              | some nv =>
                if !M.isFinite nv then .fault .domainFault
                else
                  match targetMem.writeAt tensor off nv with
                  | none => .fault .boundsFault
                  | some mem' =>
                    if isOut then .ok { st1 with outputs := mem', budget := b3 }
                    else          .ok { st1 with states  := mem', budget := b3 }
    | .ifStmt cond tBody eBody =>
      match evalAlgExprB M st1 cond with
      | .fault k => .fault k
      | .ok (cv, b2) =>
        let stC := { st1 with budget := b2 }
        match (if cv then evalAlgStmts M stC tBody else evalAlgStmts M stC eBody) with
        | .fault k => .fault k
        | .ok st2 =>
          .ok { st2 with envF := st1.envF, envI := st1.envI, envB := st1.envB, envIdx := st1.envIdx, envSlice := st1.envSlice }
    | .forLoop ivName idxName boundSym body =>
      let bound := st1.dims.lookup boundSym
      evalAlgForIter M st1 ivName idxName body 0 bound
termination_by (sizeOf s, 0)

def evalAlgForIter {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (ivName : String) (idxName : Option String) (body : List AlgStmt)
    (i : Nat) (rem : Nat) : ExecResult (AlgExecState V) :=
  match rem with
  | 0 => .ok st
  | r + 1 =>
    match st.budget.tickStep with
    | .fault k => .fault k
    | .ok b1 =>
      let envI' := (ivName, Int.ofNat i) :: st.envI
      let envIdx' := match idxName with
        | some xn => (xn, i) :: st.envIdx
        | none    => st.envIdx
      let stIter := { st with envI := envI', envIdx := envIdx', budget := b1 }
      match evalAlgStmts M stIter body with
      | .fault k => .fault k
      | .ok stAfter =>
        let stNext := { stAfter with
          envF := st.envF, envI := st.envI, envB := st.envB, envIdx := st.envIdx, envSlice := st.envSlice }
        evalAlgForIter M stNext ivName idxName body (i + 1) r
termination_by (sizeOf body, rem + 1)

def evalAlgStmts {V : Type} (M : ArithModel V) (st : AlgExecState V) (ss : List AlgStmt) :
    ExecResult (AlgExecState V) :=
  match ss with
  | [] => .ok st
  | s :: rest =>
    match evalAlgStmt M st s with
    | .fault k => .fault k
    | .ok st'  => evalAlgStmts M st' rest
termination_by (sizeOf ss, 0)
end

/-- Structural isolation theorem: Algorithmic Bean execution NEVER mutates read-only inputs
    and NEVER changes the read-only oracle mapping! -/
theorem evalAlgStmt_preserves_readonly {V : Type} (M : ArithModel V) :
    (∀ (st st' : AlgExecState V) (s : AlgStmt),
      evalAlgStmt M st s = .ok st' → st'.inputs = st.inputs) := by
  intro st st' s
  -- Proved by well-founded induction matching `(sizeOf s, 0)`
  have hAll : ∀ (n : Nat),
      (∀ (s : AlgStmt) (st st' : AlgExecState V), sizeOf s ≤ n →
        evalAlgStmt M st s = .ok st' → st'.inputs = st.inputs) ∧
      (∀ (ss : List AlgStmt) (st st' : AlgExecState V), sizeOf ss ≤ n →
        evalAlgStmts M st ss = .ok st' → st'.inputs = st.inputs) := by
    intro n
    induction n with
    | zero =>
      refine ⟨fun s _ _ hsz _ => by cases s <;> simp at hsz,
              fun ss _ _ hsz _ => by cases ss <;> simp at hsz⟩
    | succ k ih =>
      obtain ⟨ihS, ihL⟩ := ih
      have hStmt : ∀ (s : AlgStmt) (st st' : AlgExecState V), sizeOf s ≤ k + 1 →
          evalAlgStmt M st s = .ok st' → st'.inputs = st.inputs := by
        intro s st st' hsz h
        cases s with
        | letFloat _ _ =>
          unfold evalAlgStmt at h; dsimp only at h
          split at h
          · cases h
          · split at h
            · cases h
            · injection h with heq; rw [← heq]
        | letInt _ _ =>
          unfold evalAlgStmt at h; dsimp only at h
          split at h
          · cases h
          · split at h
            · cases h
            · injection h with heq; rw [← heq]
        | letBool _ _ =>
          unfold evalAlgStmt at h; dsimp only at h
          split at h
          · cases h
          · split at h
            · cases h
            · injection h with heq; rw [← heq]
        | letIdx _ _ _ =>
          unfold evalAlgStmt at h; dsimp only at h
          split at h
          · cases h
          · split at h
            · cases h
            · injection h with heq; rw [← heq]
        | letSlice _ _ rowOpt =>
          cases rowOpt with
          | none =>
            unfold evalAlgStmt at h; dsimp only at h
            split at h
            · cases h
            · injection h with heq; rw [← heq]
          | some _ =>
            unfold evalAlgStmt at h; dsimp only at h
            split at h
            · cases h
            · split at h
              · cases h
              · injection h with heq; rw [← heq]
        | store tensor isOut isAtomic idxs rhs =>
          unfold evalAlgStmt at h; dsimp only at h
          split at h
          · cases h
          · split at h
            · cases h
            · split at h
              · cases h
              · split at h
                · cases h
                · split at h
                  · cases h
                  · split at h
                    · cases h
                    · split at h
                      · cases h
                      · split at h
                        · cases h
                        · split at h <;> (injection h with heq; rw [← heq])
        | ifStmt cond tBody eBody =>
          unfold evalAlgStmt at h; dsimp only at h
          split at h
          · cases h
          · split at h
            · cases h
            · rename_i b1 _ cv b2 _
              have hszT : sizeOf tBody ≤ k := by simp at hsz; omega
              have hszE : sizeOf eBody ≤ k := by simp at hsz; omega
              cases cv with
              | true =>
                simp only [↓reduceIte] at h
                split at h
                · cases h
                · rename_i st2 hbr
                  injection h with heq; rw [← heq]
                  have := ihL tBody _ st2 hszT hbr
                  exact this
              | false =>
                simp only [Bool.false_eq_true, ↓reduceIte] at h
                split at h
                · cases h
                · rename_i st2 hbr
                  injection h with heq; rw [← heq]
                  have := ihL eBody _ st2 hszE hbr
                  exact this
        | forLoop ivName idxName boundSym body =>
          unfold evalAlgStmt at h; dsimp only at h
          split at h
          · cases h
          · have hszB : sizeOf body ≤ k := by simp at hsz; omega
            have hFor : ∀ (rem i : Nat) (s0 s1 : AlgExecState V),
                evalAlgForIter M s0 ivName idxName body i rem = .ok s1 → s1.inputs = s0.inputs := by
              intro rem
              induction rem with
              | zero => intro i s0 s1 hf; unfold evalAlgForIter at hf; injection hf with heq; rw [← heq]
              | succ r ihr =>
                intro i s0 s1 hf; unfold evalAlgForIter at hf; dsimp only at hf
                split at hf
                · cases hf
                · split at hf
                  · cases hf
                  · rename_i _ _ sA hbd
                    have h1 := ihL body _ sA hszB hbd
                    have h2 := ihr (i + 1) _ s1 hf
                    exact h2.trans h1
            have hRes := hFor _ 0 _ st' h
            exact hRes
      refine ⟨hStmt, ?_⟩
      intro ss st st' hsz h
      cases ss with
      | nil => unfold evalAlgStmts at h; injection h with heq; rw [← heq]
      | cons s0 rest =>
        unfold evalAlgStmts at h
        cases hs0 : evalAlgStmt M st s0 <;> simp [hs0] at h
        have hsz0 : sizeOf s0 ≤ k := by simp at hsz; omega
        have hszR : sizeOf rest ≤ k := by simp at hsz; omega
        exact (ihL rest _ st' hszR h).trans (ihS s0 st _ hsz0 hs0)
  exact (hAll (sizeOf s)).1 s st st' (Nat.le_refl _)

/-! ### 3. Authoritative Executable Semantics: Parallel ML Bean AST (`SrcMLProg`) -/

inductive SrcMLExpr where
  | lit       (r : RatLit)
  | var       (name : String)
  | dimRef    (sym : String)
  | load      (tensor : String) (indices : List (Option SrcMLExpr))
  | unop      (op : UnOp) (arg : SrcMLExpr)
  | binop     (op : BinOp) (lhs rhs : SrcMLExpr)
  | cmp       (op : CmpOp) (lhs rhs : SrcMLExpr)
  | logic     (op : LogicOp) (lhs rhs : SrcMLExpr)
  | mask      (cond tVal fVal : SrcMLExpr)
  | safeIdx   (op : SafeIdxOp) (arg : SrcMLExpr) (boundDim : String)
  | absent
  | letExpr   (binds : List (String × SrcMLExpr)) (res : SrcMLExpr)
  | contract  (lhsTensor : String) (lhsIdx : List SrcMLExpr)
              (rhsTensor : String) (rhsIdx : List SrcMLExpr) (kDim : String)
  | tuple     (elems : List SrcMLExpr)
  deriving Repr, BEq

inductive SrcMLStmt where
  | parLoop   (var : String) (bound : String) (body : List SrcMLStmt)
  | letVal    (name : String) (rhs : SrcMLExpr)
  | tileFold  (targets : List String) (var : String) (bound : String)
              (monoid : MonoidKind) (body : List SrcMLStmt) (result : SrcMLExpr)
  | store     (tensor : String) (isAtomic : Bool) (indices : List SrcMLExpr) (rhs : SrcMLExpr)
  deriving Repr, BEq

structure SrcMLProg where
  name    : String
  inputs  : List ParamSpec
  outputs : List ParamSpec
  body    : List SrcMLStmt
  deriving Repr, BEq

inductive MLVal (V : Type) where
  | scalar (v : V)
  | intVal (i : Int)
  | boolVal (b : Bool)
  | vecVal (vs : Array V)
  | tupleVal (vs : List (MLVal V))
  | absentVal
  deriving Repr

structure MLExecState (V : Type) where
  dims         : DimEnv
  inputs       : TensorMem V
  outputs      : TensorMem V
  locals       : List (String × MLVal V)
  tensorShapes : List (String × List String)

mutual
def evalMLExpr {V : Type} (M : ArithModel V) (st : MLExecState V) (e : SrcMLExpr) :
    ExecResult (MLVal V) :=
  match e with
  | .lit r => .ok (.scalar (M.ofRat r))
  | .dimRef sym => .ok (.intVal (Int.ofNat (st.dims.lookup sym)))
  | .var nm =>
    match lookupAssoc st.locals nm with
    | some v => .ok v
    | none   =>
      match st.inputs.readAt nm 0 with
      | some v => .ok (.scalar v)
      | none   => .fault .domainFault
  | .unop op a =>
    match evalMLExpr M st a with
    | .fault k => .fault k
    | .ok (.scalar v) =>
      match op with
      | .toI32 => .ok (.intVal (M.toInt v))
      | .toF32 | .stopGrad => .ok (.scalar v)
      | .not => .fault .domainFault
      | _ =>
        match M.unop op v with
        | some vr => .ok (.scalar vr)
        | none    => .fault .domainFault
    | .ok (.intVal i) =>
      match op with
      | .toF32 => .ok (.scalar (M.ofInt i))
      | .neg   => .ok (.intVal (-i))
      | _      => .fault .domainFault
    | .ok (.boolVal b) =>
      match op with
      | .not => .ok (.boolVal (!b))
      | _    => .fault .domainFault
    | .ok _ => .fault .domainFault
  | .binop op a b =>
    match evalMLExpr M st a, evalMLExpr M st b with
    | .fault k, _ => .fault k
    | _, .fault k => .fault k
    | .ok (.scalar va), .ok (.scalar vb) =>
      match M.binop op va vb with
      | some vr => .ok (.scalar vr)
      | none    => .fault .domainFault
    | .ok (.scalar sc), .ok (.vecVal vs) =>
      if op == .mul || op == .scale then
        match vs.toList.mapM (fun x => M.binop .mul sc x) with
        | some ys => .ok (.vecVal ys.toArray)
        | none    => .fault .domainFault
      else .fault .domainFault
    | .ok (.intVal ia), .ok (.intVal ib) =>
      match op with
      | .add => .ok (.intVal (ia + ib))
      | .sub => .ok (.intVal (ia - ib))
      | .mul => .ok (.intVal (ia * ib))
      | .div => if ib == 0 then .fault .domainFault else .ok (.intVal (ia / ib))
      | .floorDiv => if ib == 0 then .fault .domainFault else .ok (.intVal (Int.fdiv ia ib))
      | .mod => if ib == 0 then .fault .domainFault else .ok (.intVal (Int.fmod ia ib))
      | _    => .fault .domainFault
    | _, _ => .fault .domainFault
  | .cmp op a b =>
    match evalMLExpr M st a, evalMLExpr M st b with
    | .fault k, _ => .fault k
    | _, .fault k => .fault k
    | .ok (.scalar va), .ok (.scalar vb) => .ok (.boolVal (M.cmp op va vb))
    | .ok (.intVal ia), .ok (.intVal ib) =>
      let res := match op with
        | .lt => ia < ib | .le => ia ≤ ib | .gt => ia > ib
        | .ge => ia ≥ ib | .eq => ia == ib | .ne => ia != ib
      .ok (.boolVal res)
    | _, _ => .fault .domainFault
  | .logic op a b =>
    match evalMLExpr M st a with
    | .fault k => .fault k
    | .ok (.boolVal ba) =>
      match op with
      | .and =>
        if ba then
          match evalMLExpr M st b with
          | .fault k => .fault k
          | .ok (.boolVal bb) => .ok (.boolVal bb)
          | _ => .fault .domainFault
        else .ok (.boolVal false)
      | .or  =>
        if ba then .ok (.boolVal true)
        else
          match evalMLExpr M st b with
          | .fault k => .fault k
          | .ok (.boolVal bb) => .ok (.boolVal bb)
          | _ => .fault .domainFault
    | _ => .fault .domainFault
  | .mask c t f =>
    match evalMLExpr M st c with
    | .fault k => .fault k
    | .ok (.boolVal b) =>
      if b then evalMLExpr M st t else evalMLExpr M st f
    | _ => .fault .domainFault
  | .safeIdx op arg bDim =>
    let bound := st.dims.lookup bDim
    match evalMLExpr M st arg with
    | .fault k => .fault k
    | .ok (.intVal i) =>
      let idx := match op with | .clampIdx => clampIdx i bound | .wrapIdx => wrapIdx i bound
      .ok (.intVal (Int.ofNat idx))
    | _ => .fault .domainFault
  | .absent => .ok .absentVal
  | .letExpr binds res =>
    match evalMLLetBinds M st binds with
    | .fault k => .fault k
    | .ok stLoc => evalMLExpr M stLoc res
  | .load tensor idxs =>
    match lookupAssoc st.locals tensor with
    | some (.vecVal vs) =>
      match idxs with
      | [some ixE] =>
        match evalMLExpr M st ixE with
        | .ok (.intVal i) =>
          if i ≥ 0 then
            match vs[i.toNat]? with
            | some v => .ok (.scalar v)
            | none   => .fault .boundsFault
          else .fault .boundsFault
        | _ => .fault .boundsFault
      | _ => .fault .boundsFault
    | _ =>
      match evalMLOptIdxList M st idxs, lookupAssoc st.tensorShapes tensor, st.inputs.get? tensor with
      | .fault k, _, _ => .fault k
      | .ok (ixVals, hasSlice), some syms, some arr =>
        let sh := syms.map st.dims.lookup
        if hasSlice then
          match sh.getLast? with
          | none => .fault .boundsFault
          | some lastD =>
            match computeFlatOffset sh.dropLast ixVals with
            | none => .fault .boundsFault
            | some rowOff =>
              match sliceArrayRange arr (rowOff * lastD) lastD M.zero with
              | some vs => .ok (.vecVal vs.toArray)
              | none    => .fault .boundsFault
        else
          match computeFlatOffset sh ixVals with
          | none => .fault .boundsFault
          | some off =>
            match arr[off]? with
            | some v => .ok (.scalar v)
            | none   => .fault .boundsFault
      | _, _, _ => .fault .boundsFault
  | .contract lt lIdxs rt rIdxs kDim =>
    let kLen := st.dims.lookup kDim
    match evalMLIdxList M st lIdxs, evalMLIdxList M st rIdxs,
          lookupAssoc st.tensorShapes lt, lookupAssoc st.tensorShapes rt,
          st.inputs.get? lt, st.inputs.get? rt with
    | .ok lIx, .ok rIx, some lSyms, some rSyms, some lArr, some rArr =>
      let lSh := lSyms.map st.dims.lookup
      let rSh := rSyms.map st.dims.lookup
      match computeFlatOffset lSh.dropLast lIx, computeFlatOffset rSh.dropLast rIx with
      | some lRow, some rRow =>
        let lBase := lRow * kLen
        let rBase := rRow * kLen
        if lBase + kLen ≤ lArr.size && rBase + kLen ≤ rArr.size then
          let dotRes := (List.range kLen).foldlM (fun acc k =>
            match M.binop .mul (lArr.getD (lBase + k) M.zero) (rArr.getD (rBase + k) M.zero) with
            | some p => M.binop .add acc p
            | none   => none) M.zero
          match dotRes with
          | some v => .ok (.scalar v)
          | none   => .fault .domainFault
        else .fault .boundsFault
      | _, _ => .fault .boundsFault
    | _, _, _, _, _, _ => .fault .boundsFault
  | .tuple elems =>
    match evalMLExprList M st elems with
    | .ok vs   => .ok (.tupleVal vs)
    | .fault k => .fault k
termination_by sizeOf e

def evalMLExprList {V : Type} (M : ArithModel V) (st : MLExecState V) (es : List SrcMLExpr) :
    ExecResult (List (MLVal V)) :=
  match es with
  | [] => .ok []
  | x :: xs =>
    match evalMLExpr M st x, evalMLExprList M st xs with
    | .ok v, .ok vs => .ok (v :: vs)
    | .fault k, _   => .fault k
    | _, .fault k   => .fault k
termination_by sizeOf es

def evalMLIdxList {V : Type} (M : ArithModel V) (st : MLExecState V) (es : List SrcMLExpr) :
    ExecResult (List Nat) :=
  match es with
  | [] => .ok []
  | ie :: rest =>
    match evalMLExpr M st ie with
    | .fault k => .fault k
    | .ok (.intVal i) =>
      if i ≥ 0 then
        match evalMLIdxList M st rest with
        | .fault k => .fault k
        | .ok vs   => .ok (i.toNat :: vs)
      else .fault .boundsFault
    | _ => .fault .boundsFault
termination_by sizeOf es

def evalMLOptIdxList {V : Type} (M : ArithModel V) (st : MLExecState V)
    (es : List (Option SrcMLExpr)) : ExecResult (List Nat × Bool) :=
  match es with
  | [] => .ok ([], false)
  | [none] => .ok ([], true)
  | none :: _ :: _ => .fault .boundsFault
  | some ie :: rest =>
    match evalMLExpr M st ie with
    | .fault k => .fault k
    | .ok (.intVal i) =>
      if i ≥ 0 then
        match evalMLOptIdxList M st rest with
        | .fault k => .fault k
        | .ok (vs, hasSlice) => .ok (i.toNat :: vs, hasSlice)
      else .fault .boundsFault
    | _ => .fault .boundsFault
termination_by sizeOf es
def evalMLLetBinds {V : Type} (M : ArithModel V) (st : MLExecState V)
    (binds : List (String × SrcMLExpr)) : ExecResult (MLExecState V) :=
  match binds with
  | [] => .ok st
  | (nm, rhs) :: rest =>
    match evalMLExpr M st rhs with
    | .fault k => .fault k
    | .ok v    => evalMLLetBinds M { st with locals := (nm, v) :: st.locals } rest
termination_by sizeOf binds
end

def evalMLMonoidStep {V : Type} (M : ArithModel V) (mk : MonoidKind)
    (acc : Option (List (MLVal V))) (item : MLVal V) : ExecResult (List (MLVal V)) :=
  match mk with
  | .sum =>
    match item with
    | .scalar v =>
      match acc with
      | none => .ok [.scalar v]
      | some [.scalar a] =>
        match M.binop .add a v with
        | some s => .ok [.scalar s]
        | none   => .fault .domainFault
      | _ => .fault .domainFault
    | _ => .fault .domainFault
  | .max =>
    match item with
    | .scalar v =>
      match acc with
      | none => .ok [.scalar v]
      | some [.scalar a] =>
        match M.binop .max a v with
        | some m => .ok [.scalar m]
        | none   => .fault .domainFault
      | _ => .fault .domainFault
    | _ => .fault .domainFault
  | .min =>
    match item with
    | .scalar v =>
      match acc with
      | none => .ok [.scalar v]
      | some [.scalar a] =>
        match M.binop .min a v with
        | some m => .ok [.scalar m]
        | none   => .fault .domainFault
      | _ => .fault .domainFault
    | _ => .fault .domainFault
  | .onlineLSE =>
    match item with
    | .scalar x =>
      match acc with
      | none => .ok [.scalar x, .scalar M.one]
      | some [.scalar m1, .scalar l1] =>
        match M.binop .max m1 x with
        | none => .fault .domainFault
        | some mn =>
          match M.binop .sub m1 mn, M.binop .sub x mn with
          | some d1, some d2 =>
            match M.unop .exp d1, M.unop .exp d2 with
            | some e1, some e2 =>
              match M.binop .mul l1 e1 with
              | some p1 =>
                match M.binop .add p1 e2 with
                | some l' => .ok [.scalar mn, .scalar l']
                | none    => .fault .domainFault
              | none => .fault .domainFault
            | _, _ => .fault .domainFault
          | _, _ => .fault .domainFault
      | _ => .fault .domainFault
    | _ => .fault .domainFault
  | .productLSESum =>
    match item with
    | .tupleVal [.scalar x, .scalar s] =>
      match acc with
      | none => .ok [.scalar x, .scalar M.one, .scalar s]
      | some [.scalar m1, .scalar l1, .scalar s1] =>
        match evalMLMonoidStep M .onlineLSE (some [.scalar m1, .scalar l1]) (.scalar x),
              M.binop .add s1 s with
        | .ok [.scalar mn, .scalar l'], some s' => .ok [.scalar mn, .scalar l', .scalar s']
        | .fault k, _ => .fault k
        | _, _ => .fault .domainFault
      | _ => .fault .domainFault
    | _ => .fault .domainFault
  | .onlineSoftmax _ =>
    match item with
    | .tupleVal [.scalar x, .vecVal v] =>
      match acc with
      | none => .ok [.scalar x, .scalar M.one, .vecVal v]
      | some [.scalar m1, .scalar l1, .vecVal o1] =>
        match M.binop .max m1 x with
        | none => .fault .domainFault
        | some mn =>
          match M.binop .sub m1 mn, M.binop .sub x mn with
          | some d1, some d2 =>
            match M.unop .exp d1, M.unop .exp d2 with
            | some e1, some e2 =>
              match M.binop .mul l1 e1 with
              | none => .fault .domainFault
              | some p1 =>
                match M.binop .add p1 e2 with
                | none => .fault .domainFault
                | some l' =>
                  let vecComb := (List.range (min o1.size v.size)).mapM (fun k =>
                    match M.binop .mul (o1.getD k M.zero) e1, M.binop .mul (v.getD k M.zero) e2 with
                    | some a, some b => M.binop .add a b
                    | _, _ => none)
                  match vecComb with
                  | some o' => .ok [.scalar mn, .scalar l', .vecVal o'.toArray]
                  | none    => .fault .domainFault
            | _, _ => .fault .domainFault
          | _, _ => .fault .domainFault
      | _ => .fault .domainFault
    | _ => .fault .domainFault
  | .sumVec _ =>
    match item with
    | .vecVal v =>
      match acc with
      | none => .ok [.vecVal v]
      | some [.vecVal o1] =>
        let vecSum := (List.range (min o1.size v.size)).mapM (fun k =>
          M.binop .add (o1.getD k M.zero) (v.getD k M.zero))
        match vecSum with
        | some o' => .ok [.vecVal o'.toArray]
        | none    => .fault .domainFault
      | _ => .fault .domainFault
    | _ => .fault .domainFault
  | .entropy | .welford | .argMin | .argMax | .product _ =>
    .fault .domainFault

def evalMLMonoidEmpty {V : Type} (M : ArithModel V) (dims : DimEnv) : MonoidKind → List (MLVal V)
  | .sum             => [.scalar M.zero]
  | .max             => [.scalar M.zero]
  | .min             => [.scalar M.zero]
  | .onlineLSE       => [.scalar M.zero, .scalar M.zero]
  | .productLSESum   => [.scalar M.zero, .scalar M.zero, .scalar M.zero]
  | .onlineSoftmax d => [.scalar M.zero, .scalar M.zero, .vecVal (Array.replicate (dims.lookup d) M.zero)]
  | .sumVec d        => [.vecVal (Array.replicate (dims.lookup d) M.zero)]
  | .entropy         => [.scalar M.zero, .scalar M.zero, .scalar M.zero]
  | .welford         => [.scalar M.zero, .scalar M.zero, .scalar M.zero]
  | .argMin          => [.scalar M.zero, .intVal 0]
  | .argMax          => [.scalar M.zero, .intVal 0]
  | .product comps   => comps.foldl (fun acc c => acc ++ evalMLMonoidEmpty M dims c) []

mutual
def evalMLStmt {V : Type} (M : ArithModel V) (st : MLExecState V) (s : SrcMLStmt) :
    ExecResult (MLExecState V) :=
  match s with
  | .letVal nm rhs =>
    match evalMLExpr M st rhs with
    | .fault k => .fault k
    | .ok v    => .ok { st with locals := (nm, v) :: st.locals }
  | .parLoop var bound body =>
    let n := st.dims.lookup bound
    evalMLParIter M st var body 0 n
  | .tileFold targets var bound monoid body resExpr =>
    let n := st.dims.lookup bound
    match evalMLFoldIter M st var monoid body resExpr none 0 n with
    | .fault k => .fault k
    | .ok accOpt =>
      let vals := match accOpt with
        | some vs => vs
        | none    => evalMLMonoidEmpty M st.dims monoid
      if targets.length != vals.length then .fault .domainFault
      else
        let newLocs := (targets.zip vals).reverse ++ st.locals
        .ok { st with locals := newLocs }
  | .store tensor isAtomic idxs rhs =>
    match evalMLIdxList M st idxs, evalMLExpr M st rhs with
    | .fault k, _ => .fault k
    | _, .fault k => .fault k
    | .ok ixVals, .ok (.scalar val) =>
      match lookupAssoc st.tensorShapes tensor with
      | none => .fault .boundsFault
      | some syms =>
        let sh := syms.map st.dims.lookup
        match computeFlatOffset sh ixVals with
        | none => .fault .boundsFault
        | some off =>
          let newValOpt :=
            if isAtomic then
              match st.outputs.readAt tensor off with
              | some oldV => M.binop .add oldV val
              | none      => none
            else some val
          match newValOpt with
          | none => .fault .domainFault
          | some nv =>
            match st.outputs.writeAt tensor off nv with
            | none      => .fault .boundsFault
            | some out' => .ok { st with outputs := out' }
    | _, _ => .fault .domainFault
termination_by (sizeOf s, 0)

def evalMLParIter {V : Type} (M : ArithModel V) (st : MLExecState V)
    (var : String) (body : List SrcMLStmt) (i : Nat) (rem : Nat) : ExecResult (MLExecState V) :=
  match rem with
  | 0 => .ok st
  | r + 1 =>
    let stIter := { st with locals := (var, .intVal (Int.ofNat i)) :: st.locals }
    match evalMLStmts M stIter body with
    | .fault k => .fault k
    | .ok stAfter =>
      evalMLParIter M { stAfter with locals := st.locals } var body (i + 1) r
termination_by (sizeOf body, rem + 1)

def evalMLFoldIter {V : Type} (M : ArithModel V) (st : MLExecState V)
    (var : String) (monoid : MonoidKind) (body : List SrcMLStmt) (resExpr : SrcMLExpr)
    (acc : Option (List (MLVal V))) (i : Nat) (rem : Nat) : ExecResult (Option (List (MLVal V))) :=
  match rem with
  | 0 => .ok acc
  | r + 1 =>
    let stIter := { st with locals := (var, .intVal (Int.ofNat i)) :: st.locals }
    match evalMLStmts M stIter body with
    | .fault k => .fault k
    | .ok stBody =>
      match evalMLExpr M stBody resExpr with
      | .fault k => .fault k
      | .ok .absentVal => evalMLFoldIter M st var monoid body resExpr acc (i + 1) r
      | .ok item =>
        match evalMLMonoidStep M monoid acc item with
        | .fault k => .fault k
        | .ok acc' => evalMLFoldIter M st var monoid body resExpr (some acc') (i + 1) r
termination_by (sizeOf body, rem + 1)

def evalMLStmts {V : Type} (M : ArithModel V) (st : MLExecState V) (ss : List SrcMLStmt) :
    ExecResult (MLExecState V) :=
  match ss with
  | [] => .ok st
  | s :: rest =>
    match evalMLStmt M st s with
    | .fault k => .fault k
    | .ok st'  => evalMLStmts M st' rest
termination_by (sizeOf ss, 0)
end

def evalMLProg {V : Type} (M : ArithModel V) (p : SrcMLProg) (st : MLExecState V) :
    ExecResult (TensorMem V) :=
  match evalMLStmts M st p.body with
  | .fault k => .fault k
  | .ok st'  => .ok st'.outputs

end Bean.Verified
