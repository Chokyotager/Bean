import Bean.Verified.Val
import Bean.Verified.SrcAST

/-!
# Bean.Verified.GBeanV2 — Authoritative Lean 4 Formal Decoder for `.gbean` v2 Genomes

Formalises the `.gbean` v2 universal evolutionary genome representation directly in Lean 4
with ZERO `sorry` and ZERO custom axioms:
  1. `V2DictEntry`, `V2Dictionary` (entries + permanent tombstones), `V2Banks` (canonical
     `(128, 32, 8)` and explicit wide `(256, 64, 16)`), `V2Word`, and `V2Genome`.
  2. Machine-checked ISA dictionary stability theorems:
     - `v2Dict_inactive_nop`: inactive/unmapped `local_id` words decode as neutral NOPs
       without mutating decoder state or shifting byte offsets.
     - `v2Dict_add_preserves_existing`: adding an entry at a fresh ID never changes
       `lookupActive` for any pre-existing `local_id`.
     - `v2Dict_tombstone_no_reuse`: removed `local_id`s are permanently tombstoned and
       rejected by `addEntry`, preventing silent reinterpretation of dormant genes.
  3. Pure, kernel-reducible (`List.foldl`, no `native_decide`, no `@[extern]`) decoder:
     - `decodeV2Words` (fixed 6-byte stride with zero-padding of trailing partial word)
     - `decodeV2ToML (g : V2Genome) : Option SrcMLProg` (fail-closed on unsupported ops/monoids)
     - `decodeV2ToAlg (g : V2Genome) : Option SrcAlgProg` (fail-closed on unsupported ops)
  4. Verified translation-validation entrypoints:
     - `validateV2MLDecode (g : V2Genome) (src : SrcMLProg) : Bool` + `validateV2MLDecode_sound`
     - `validateV2AlgDecode (g : V2Genome) (src : SrcAlgProg) : Bool` + `validateV2AlgDecode_sound`
-/

namespace Bean.Verified

/-! ### 1. `.gbean` v2 Dictionary, Register Banks & Fixed-Width 6-Byte Words -/

structure V2DictEntry where
  localId : Nat
  opName  : String
  active  : Bool := true
  deriving DecidableEq, Repr, BEq

structure V2Dictionary where
  entries    : List V2DictEntry
  tombstones : List Nat := []
  deriving DecidableEq, Repr, BEq

structure V2Banks where
  maxF   : Nat := 128
  maxB   : Nat := 32
  maxOpt : Nat := 8
  deriving DecidableEq, Repr, BEq

def V2Banks.canonical : V2Banks := { maxF := 128, maxB := 32, maxOpt := 8 }
def V2Banks.wideV14   : V2Banks := { maxF := 256, maxB := 64, maxOpt := 16 }

def V2Banks.valid (b : V2Banks) : Bool :=
  (1 ≤ b.maxF) && (b.maxF ≤ 256) &&
  (1 ≤ b.maxB) && (b.maxB ≤ 256) &&
  (1 ≤ b.maxOpt) && (b.maxOpt ≤ 256)

structure V2Word where
  localId : Nat
  subop   : Nat
  dst     : Nat
  a       : Nat
  b       : Nat
  c       : Nat
  deriving DecidableEq, Repr, BEq

structure V2Genome where
  name         : String
  inputs       : List ParamSpec
  outputs      : List ParamSpec
  states       : List ParamSpec := []
  oracles      : List (String × String) := []
  isaDict      : V2Dictionary
  constPool    : List RatLit
  intConstPool : List Int
  genes        : List Nat
  banks        : V2Banks := V2Banks.canonical
  deriving Repr

/-! ### 2. ISA Dictionary Operations & Stability Theorems -/

def V2Dictionary.lookupEntry (d : V2Dictionary) (lid : Nat) : Option V2DictEntry :=
  let key := lid % 256
  d.entries.find? (fun e => e.localId == key)

def V2Dictionary.lookupActive (d : V2Dictionary) (lid : Nat) : Option V2DictEntry :=
  match d.lookupEntry lid with
  | some e => if e.active then some e else none
  | none   => none

def V2Dictionary.hasId (d : V2Dictionary) (lid : Nat) : Bool :=
  let key := lid % 256
  d.entries.any (fun e => e.localId == key)

def V2Dictionary.isTombstoned (d : V2Dictionary) (lid : Nat) : Bool :=
  let key := lid % 256
  d.tombstones.any (fun t => t == key)

def V2Dictionary.wellFormed (d : V2Dictionary) : Bool :=
  let eIds := d.entries.map (fun e => e.localId)
  let allRange := eIds.all (fun id => id < 256) && d.tombstones.all (fun id => id < 256)
  let rec noDup : List Nat → Bool
    | [] => true
    | x :: xs => !(xs.any (fun y => y == x)) && noDup xs
  let noOverlap := eIds.all (fun id => !(d.tombstones.any (fun t => t == id)))
  allRange && noDup eIds && noOverlap

def V2Dictionary.addEntry (d : V2Dictionary) (lid : Nat) (opName : String) (active : Bool := true) :
    Option V2Dictionary :=
  if lid ≥ 256 then none
  else if d.isTombstoned lid || d.hasId lid then none
  else some { d with entries := d.entries ++ [{ localId := lid, opName := opName, active := active }] }

def V2Dictionary.removeEntry (d : V2Dictionary) (lid : Nat) : V2Dictionary :=
  let key := lid % 256
  { entries := d.entries.filter (fun e => e.localId != key),
    tombstones := if d.isTombstoned key then d.tombstones else key :: d.tombstones }

def V2Dictionary.setActive (d : V2Dictionary) (lid : Nat) (active : Bool) : V2Dictionary :=
  let key := lid % 256
  { d with entries := d.entries.map (fun e => if e.localId == key then { e with active := active } else e) }

/-- **Theorem 1 (`v2Dict_add_preserves_existing`)**:
    Adding a new entry at `newId` NEVER alters `lookupActive` for ANY other `local_id`
    (nor for any previously occupied `local_id`)! -/
theorem v2Dict_add_preserves_existing (d d' : V2Dictionary) (newId : Nat) (opName : String)
    (active : Bool) (hAdd : d.addEntry newId opName active = some d') :
    ∀ (lid : Nat), lid % 256 ≠ newId → d'.lookupActive lid = d.lookupActive lid := by
  unfold V2Dictionary.addEntry at hAdd
  split at hAdd
  · cases hAdd
  · split at hAdd
    · cases hAdd
    · injection hAdd with heq
      subst heq
      intro lid hne
      unfold V2Dictionary.lookupActive V2Dictionary.lookupEntry
      dsimp only
      rw [List.find?_append]
      cases hf : d.entries.find? (fun e => e.localId == lid % 256) with
      | some e => rfl
      | none =>
        have hneB : (newId == lid % 256) = false := beq_false_of_ne (Ne.symm hne)
        simp [List.find?, hneB]

/-- **Theorem 2 (`v2Dict_tombstone_no_reuse`)**:
    Once `lid < 256` is removed via `removeEntry`, it is permanently tombstoned and
    `addEntry` ALWAYS rejects reusing `lid` (`none`), preventing silent reinterpretation
    of dormant words! -/
theorem v2Dict_tombstone_no_reuse (d : V2Dictionary) (lid : Nat) (hLt : lid < 256)
    (opName : String) (active : Bool) :
    (d.removeEntry lid).addEntry lid opName active = none := by
  have hMod : lid % 256 = lid := Nat.mod_eq_of_lt hLt
  unfold V2Dictionary.addEntry V2Dictionary.removeEntry V2Dictionary.isTombstoned
  have hNotGe : ¬(lid ≥ 256) := by omega
  simp only [hNotGe, ↓reduceIte, hMod]
  by_cases ht : d.tombstones.any (fun t => t == lid) = true
  · simp [ht]
  · simp [ht]

/-! ### 3. Fixed 6-Byte Stride Word Decoding -/

def decodeV2WordsAux : List Nat → List V2Word
  | [] => []
  | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: rest =>
    { localId := b0 % 256, subop := b1 % 256, dst := b2 % 256,
      a := b3 % 256, b := b4 % 256, c := b5 % 256 } :: decodeV2WordsAux rest
  | [b0] => [{ localId := b0 % 256, subop := 0, dst := 0, a := 0, b := 0, c := 0 }]
  | [b0, b1] => [{ localId := b0 % 256, subop := b1 % 256, dst := 0, a := 0, b := 0, c := 0 }]
  | [b0, b1, b2] => [{ localId := b0 % 256, subop := b1 % 256, dst := b2 % 256, a := 0, b := 0, c := 0 }]
  | [b0, b1, b2, b3] => [{ localId := b0 % 256, subop := b1 % 256, dst := b2 % 256, a := b3 % 256, b := 0, c := 0 }]
  | [b0, b1, b2, b3, b4] => [{ localId := b0 % 256, subop := b1 % 256, dst := b2 % 256, a := b3 % 256, b := b4 % 256, c := 0 }]

def decodeV2Words (genes : List Nat) : List V2Word :=
  decodeV2WordsAux genes

/-! ### 4. Pure Helper Utilities (Kernel-Reducible, Zero `@[extern]`) -/

def isAsciiDigit (c : Char) : Bool :=
  c.toNat ≥ 48 && c.toNat ≤ 57

def isAllDigits (s : String) : Bool :=
  !s.isEmpty && s.toList.all isAsciiDigit

def parseNatStrAux (acc : Nat) : List Char → Option Nat
  | [] => some acc
  | c :: cs =>
    if isAsciiDigit c then parseNatStrAux (acc * 10 + (c.toNat - 48)) cs
    else none

def parseNatStr? (s : String) : Option Nat :=
  if s.isEmpty then none else parseNatStrAux 0 s.toList

def isFloatDType (dt : DType) : Bool :=
  match dt with
  | .f32 | .f16 | .bf16 => true
  | _ => false

def listGetMod {α : Type} (xs : List α) (idx : Nat) : Option α :=
  match xs with
  | [] => none
  | _  => xs[idx % xs.length]?

def mapLookup {κ ν : Type} [BEq κ] (m : List (κ × ν)) (k : κ) : Option ν :=
  match m.find? (fun p => p.1 == k) with
  | some p => some p.2
  | none   => none

def mapSet {κ ν : Type} [BEq κ] (m : List (κ × ν)) (k : κ) (v : ν) : List (κ × ν) :=
  match m with
  | [] => [(k, v)]
  | (k0, v0) :: rest =>
    if k0 == k then (k, v) :: rest
    else (k0, v0) :: mapSet rest k v

def sortNats : List Nat → List Nat
  | [] => []
  | x :: xs =>
    let rec ins (a : Nat) : List Nat → List Nat
      | [] => [a]
      | y :: ys => if a ≤ y then a :: y :: ys else y :: ins a ys
    ins x (sortNats xs)

def sortStrings : List String → List String
  | [] => []
  | x :: xs =>
    let rec ins (a : String) : List String → List String
      | [] => [a]
      | y :: ys => if a ≤ y then a :: y :: ys else y :: ins a ys
    ins x (sortStrings xs)

def mapSortedKeysNat {ν : Type} (m : List (Nat × ν)) : List Nat :=
  sortNats (m.map Prod.fst)

def reduceRatLit (num : Int) (den : Nat) : RatLit :=
  if den == 0 then ⟨0, 1⟩
  else
    let g := Nat.gcd num.natAbs den
    let g' := if g == 0 then 1 else g
    ⟨num / Int.ofNat g', den / g'⟩

/-- Exact rational decoding matching Python `_decode_inline_float(a, b)` bit-for-bit. -/
def decodeInlineFloat (a b : Nat) : RatLit :=
  let aLow := a % 128
  let bLow := b % 256
  if aLow == 0 && bLow == 0 then ⟨0, 1⟩
  else
    let sign : Int := if (a / 128) % 2 == 1 then -1 else 1
    let expField : Nat := (a / 8) % 16 -- 0..15, represents expI = expField - 7 in [-7..8]
    -- value = sign * (2048 + mantBits) * 2^(expField - 18)
    let mantNum : Nat := 2048 + ((a % 8) * 256 + bLow)
    let shiftDown : Nat := 18 - expField -- always in [3..18]
    reduceRatLit (sign * Int.ofNat mantNum) (2 ^ shiftDown)

/-- Exact signed integer decoding matching Python `_decode_inline_int(subop, a, b, c)`. -/
def decodeInlineInt (subop a b c : Nat) : Int :=
  if subop == 1 then
    let raw := (a % 256) * 256 + (b % 256)
    if raw ≥ 32768 then Int.ofNat raw - 65536 else Int.ofNat raw
  else
    let raw := (a % 256) * 65536 + (b % 256) * 256 + (c % 256)
    if raw ≥ 8388608 then Int.ofNat raw - 16777216 else Int.ofNat raw

def unpackTensorSels (rank a b c : Nat) : List Nat :=
  if rank ≤ 3 then [a, b, c]
  else [a % 16, b % 16, c % 16, (c / 16) % 16, (b / 16) % 16, (a / 16) % 16]

def v2CmpOp (subop : Nat) : String :=
  match subop % 6 with
  | 0 => "<"
  | 1 => "<="
  | 2 => ">"
  | 3 => ">="
  | 4 => "=="
  | _ => "!="

def v2PopOp (subop : Nat) : String :=
  match subop % 7 with
  | 0 => "argmin"
  | 1 => "argmax"
  | 2 => "reduce_min"
  | 3 => "reduce_max"
  | 4 => "reduce_mean"
  | 5 => "reduce_sum"
  | _ => "rank_of"

def v2VecBinOp (subop : Nat) : String :=
  match subop % 6 with
  | 0 => "+"
  | 1 => "-"
  | 2 => "*"
  | 3 => "/"
  | 4 => "max"
  | _ => "min"

def v2VecUnOp (subop : Nat) : String :=
  match subop % 12 with
  | 0 => "-"
  | 1 => "exp"
  | 2 => "log"
  | 3 => "sqrt"
  | 4 => "rsqrt"
  | 5 => "tanh"
  | 6 => "sigmoid"
  | 7 => "softplus"
  | 8 => "abs"
  | 9 => "erf"
  | 10 => "sin"
  | _ => "cos"

def v2VecExtBinOp (subop : Nat) : String :=
  match subop % 9 with
  | 0 => "+"
  | 1 => "-"
  | 2 => "*"
  | 3 => "/"
  | 4 => "max"
  | 5 => "min"
  | 6 => "pow"
  | 7 => "quant_i8"
  | _ => "straight_through"

def v2VecExtUnOp (subop : Nat) : String :=
  match subop % 11 with
  | 0 => "log1p"
  | 1 => "expm1"
  | 2 => "logsigmoid"
  | 3 => "floor"
  | 4 => "ceil"
  | 5 => "round"
  | 6 => "trunc"
  | 7 => "f32"
  | 8 => "f16"
  | 9 => "bf16"
  | _ => "stop_grad"

def v2ScalarMonoidName (idx : Nat) : String :=
  match idx % 8 with
  | 0 => "Sum"
  | 1 => "Max"
  | 2 => "Min"
  | 3 => "OnlineLSE"
  | 4 => "Welford"
  | 5 => "ArgMin"
  | 6 => "ArgMax"
  | _ => "Entropy"

/-! ### 5. Unified Decoded v2 AST (`V2Expr` / `V2Stmt`) -/

inductive V2Expr where
  | litF      (r : RatLit)
  | litI      (n : Int)
  | varRef    (name : String)
  | unop      (op : String) (arg : V2Expr)
  | binop     (op : String) (lhs rhs : V2Expr)
  | mask      (cond tVal fVal : V2Expr)
  | clamp     (e lo hi : V2Expr)
  | index     (tensor : String) (idxs : List (Option V2Expr)) (transposed : Bool := false)
  | gather    (tensor : String) (idxs : List V2Expr)
  | safeIdx   (op : SafeIdxOp) (arg : V2Expr) (boundDim : String)
  | rand      (op : String) (seed stream step : V2Expr) (boundDim : Option String)
  | popOp     (op : String) (tensor : String) (arg : Option V2Expr)
  | contract  (lhs rhs : V2Expr)
  | oracle    (oracleName : String) (arg : V2Expr)
  | tuple     (elems : List V2Expr)
  | absent
  | letExpr   (binds : List (String × V2Expr)) (res : V2Expr)
  deriving Repr

def listAll2Eq {α : Type} (eq : α → α → Bool) : List α → List α → Bool
  | [], [] => true
  | x :: xs, y :: ys => eq x y && listAll2Eq eq xs ys
  | _, _ => false

def optAll2Eq {α : Type} (eq : α → α → Bool) : Option α → Option α → Bool
  | none, none => true
  | some a, some b => eq a b
  | _, _ => false

def pairAll2Eq {α : Type} (eq : α → α → Bool) : List (String × α) → List (String × α) → Bool
  | [], [] => true
  | (n1, e1) :: r1, (n2, e2) :: r2 => n1 == n2 && eq e1 e2 && pairAll2Eq eq r1 r2
  | _, _ => false

def v2ExprEqDepth : Nat → V2Expr → V2Expr → Bool
  | 0, _, _ => false
  | _ + 1, .litF r1, .litF r2 => r1 == r2
  | _ + 1, .litI n1, .litI n2 => n1 == n2
  | _ + 1, .varRef s1, .varRef s2 => s1 == s2
  | d + 1, .unop o1 a1, .unop o2 a2 => o1 == o2 && v2ExprEqDepth d a1 a2
  | d + 1, .binop o1 l1 r1, .binop o2 l2 r2 => o1 == o2 && v2ExprEqDepth d l1 l2 && v2ExprEqDepth d r1 r2
  | d + 1, .mask c1 t1 f1, .mask c2 t2 f2 => v2ExprEqDepth d c1 c2 && v2ExprEqDepth d t1 t2 && v2ExprEqDepth d f1 f2
  | d + 1, .clamp e1 l1 h1, .clamp e2 l2 h2 => v2ExprEqDepth d e1 e2 && v2ExprEqDepth d l1 l2 && v2ExprEqDepth d h1 h2
  | d + 1, .index t1 i1 tr1, .index t2 i2 tr2 => t1 == t2 && tr1 == tr2 && listAll2Eq (optAll2Eq (v2ExprEqDepth d)) i1 i2
  | d + 1, .gather t1 i1, .gather t2 i2 => t1 == t2 && listAll2Eq (v2ExprEqDepth d) i1 i2
  | d + 1, .safeIdx o1 a1 d1, .safeIdx o2 a2 d2 => o1 == o2 && d1 == d2 && v2ExprEqDepth d a1 a2
  | d + 1, .rand o1 s1 m1 k1 b1, .rand o2 s2 m2 k2 b2 =>
    o1 == o2 && b1 == b2 && v2ExprEqDepth d s1 s2 && v2ExprEqDepth d m1 m2 && v2ExprEqDepth d k1 k2
  | d + 1, .popOp o1 t1 a1, .popOp o2 t2 a2 => o1 == o2 && t1 == t2 && optAll2Eq (v2ExprEqDepth d) a1 a2
  | d + 1, .contract l1 r1, .contract l2 r2 => v2ExprEqDepth d l1 l2 && v2ExprEqDepth d r1 r2
  | d + 1, .oracle o1 a1, .oracle o2 a2 => o1 == o2 && v2ExprEqDepth d a1 a2
  | d + 1, .tuple xs1, .tuple xs2 => listAll2Eq (v2ExprEqDepth d) xs1 xs2
  | _ + 1, .absent, .absent => true
  | d + 1, .letExpr bs1 r1, .letExpr bs2 r2 => pairAll2Eq (v2ExprEqDepth d) bs1 bs2 && v2ExprEqDepth d r1 r2
  | _, _, _ => false

def v2ExprEq (a b : V2Expr) : Bool := v2ExprEqDepth 32 a b

inductive V2Stmt where
  | letVal   (name : String) (rhs : V2Expr)
  | tileFold (targets : List String) (var : String) (bound : String)
             (monoidComps : List String) (monoidVecDim : Option String)
             (body : List V2Stmt) (result : V2Expr)
  | parLoop  (var : String) (bound : String) (body : List V2Stmt)
  | forLoop  (var : String) (bound : String) (body : List V2Stmt)
  | ifStmt   (cond : V2Expr) (thenBody elseBody : List V2Stmt)
  | store    (target : String) (isAtomic : Bool) (idxs : List V2Expr) (rhs : V2Expr)
  deriving Repr

structure V2Prog where
  name    : String
  inputs  : List ParamSpec
  outputs : List ParamSpec
  states  : List ParamSpec
  oracles : List (String × String)
  body    : List V2Stmt
  deriving Repr

/-! ### 6. Lazy Expression Size/Height Check & Branch-Local Binding Materialisation -/

def v2MaxLazyNodes  : Nat := 512
def v2MaxLazyHeight : Nat := 128

/-- Iterative/structural node-count & height check matching `_v2_expr_within_limits`. -/
def combineSizeHeight (a b : Option (Nat × Nat)) : Option (Nat × Nat) :=
  match a, b with
  | some (n1, h1), some (n2, h2) =>
    let nt := n1 + n2
    let hm := max h1 h2
    if nt ≤ v2MaxLazyNodes && hm ≤ v2MaxLazyHeight then some (nt, hm) else none
  | _, _ => none

mutual
def v2ExprSizeHeight : V2Expr → Option (Nat × Nat)
  | .litF _ | .litI _ | .varRef _ | .absent => some (1, 1)
  | .unop _ a =>
    match v2ExprSizeHeight a with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .binop _ l r =>
    match combineSizeHeight (v2ExprSizeHeight l) (v2ExprSizeHeight r) with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .mask c t fl =>
    match combineSizeHeight (combineSizeHeight (v2ExprSizeHeight c) (v2ExprSizeHeight t)) (v2ExprSizeHeight fl) with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .clamp x lo hi =>
    match combineSizeHeight (combineSizeHeight (v2ExprSizeHeight x) (v2ExprSizeHeight lo)) (v2ExprSizeHeight hi) with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .index _ ixs _ =>
    match v2ExprSizeHeightOptList (some (0, 0)) ixs with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .gather _ ixs =>
    match v2ExprSizeHeightList (some (0, 0)) ixs with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .safeIdx _ a _ =>
    match v2ExprSizeHeight a with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .rand _ sd sm sp _ =>
    match combineSizeHeight (combineSizeHeight (v2ExprSizeHeight sd) (v2ExprSizeHeight sm)) (v2ExprSizeHeight sp) with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .popOp _ _ none => some (1, 1)
  | .popOp _ _ (some a) =>
    match v2ExprSizeHeight a with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .contract l r =>
    match combineSizeHeight (v2ExprSizeHeight l) (v2ExprSizeHeight r) with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .oracle _ a =>
    match v2ExprSizeHeight a with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .tuple els =>
    match v2ExprSizeHeightList (some (0, 0)) els with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none
  | .letExpr bs r =>
    match combineSizeHeight (v2ExprSizeHeightBinds (some (0, 0)) bs) (v2ExprSizeHeight r) with
    | some (n1, h1) => if n1 + 1 ≤ v2MaxLazyNodes && h1 + 1 ≤ v2MaxLazyHeight then some (n1 + 1, h1 + 1) else none
    | none => none

def v2ExprSizeHeightList (acc : Option (Nat × Nat)) : List V2Expr → Option (Nat × Nat)
  | [] => acc
  | x :: xs => v2ExprSizeHeightList (combineSizeHeight acc (v2ExprSizeHeight x)) xs

def v2ExprSizeHeightOptList (acc : Option (Nat × Nat)) : List (Option V2Expr) → Option (Nat × Nat)
  | [] => acc
  | none :: xs => v2ExprSizeHeightOptList acc xs
  | some x :: xs => v2ExprSizeHeightOptList (combineSizeHeight acc (v2ExprSizeHeight x)) xs

def v2ExprSizeHeightBinds (acc : Option (Nat × Nat)) : List (String × V2Expr) → Option (Nat × Nat)
  | [] => acc
  | (_, x) :: xs => v2ExprSizeHeightBinds (combineSizeHeight acc (v2ExprSizeHeight x)) xs
end

def v2ExprWithinLimits (e : V2Expr) : Bool :=
  (v2ExprSizeHeight e).isSome

structure V2LazyDef where
  name      : String
  rhs       : V2Expr
  deps      : List String
  defDepth  : Nat
  order     : Nat
  deriving Repr

def listHasStr (xs : List String) (s : String) : Bool :=
  xs.any (fun x => x == s)

def listAddUniqueStr (xs : List String) (s : String) : List String :=
  if listHasStr xs s then xs else s :: xs

def collectFreeList (sub : List String → List String → V2Expr → List String)
    (bnd acc : List String) : List V2Expr → List String
  | [] => acc
  | x :: xs => collectFreeList sub bnd (sub bnd acc x) xs

def collectFreeOptList (sub : List String → List String → V2Expr → List String)
    (bnd acc : List String) : List (Option V2Expr) → List String
  | [] => acc
  | none :: xs => collectFreeOptList sub bnd acc xs
  | some x :: xs => collectFreeOptList sub bnd (sub bnd acc x) xs

def collectFreeBinds (sub : List String → List String → V2Expr → List String)
    (b a : List String) : List (String × V2Expr) → List String × List String
  | [] => (b, a)
  | (nm, rhs) :: rest =>
    collectFreeBinds sub (nm :: b) (sub b a rhs) rest

def collectFreeLvsAux (defNames : List String) : Nat → List String → List String → V2Expr → List String
  | 0, _, acc, _ => acc
  | f + 1, bnd, acc, e =>
    let addIf := fun (nm : String) (a : List String) =>
      if listHasStr defNames nm && !listHasStr bnd nm then listAddUniqueStr a nm else a
    let sub := collectFreeLvsAux defNames f
    match e with
    | .litF _ | .litI _ | .absent => acc
    | .varRef nm => addIf nm acc
    | .unop _ a => sub bnd acc a
    | .binop _ l r => sub bnd (sub bnd acc l) r
    | .mask c t fl => sub bnd (sub bnd (sub bnd acc c) t) fl
    | .clamp x lo hi => sub bnd (sub bnd (sub bnd acc x) lo) hi
    | .index tn ixs _ => collectFreeOptList sub bnd (addIf tn acc) ixs
    | .gather tn ixs => collectFreeList sub bnd (addIf tn acc) ixs
    | .safeIdx _ a _ => sub bnd acc a
    | .rand _ sd sm sp _ => sub bnd (sub bnd (sub bnd acc sd) sm) sp
    | .popOp _ tn none => addIf tn acc
    | .popOp _ tn (some a) => sub bnd (addIf tn acc) a
    | .contract l r => sub bnd (sub bnd acc l) r
    | .oracle _ a => sub bnd acc a
    | .tuple els => collectFreeList sub bnd acc els
    | .letExpr bs r =>
      let (b', a') := collectFreeBinds sub bnd acc bs
      sub b' a' r

def collectFreeLvs (defs : List V2LazyDef) (e : V2Expr) : List String :=
  if defs.isEmpty then []
  else collectFreeLvsAux (defs.map (·.name)) 40 [] [] e

def renameLvBinds (sub : List (String × String) → V2Expr → V2Expr)
    (rm : List (String × String)) : List (String × V2Expr) → List (String × String) × List (String × V2Expr)
  | [] => (rm, [])
  | (nm, rhs) :: rest =>
    let rhs' := sub rm rhs
    let rm' := rm.filter (fun p => p.1 != nm)
    let (rmFin, rest') := renameLvBinds sub rm' rest
    (rmFin, (nm, rhs') :: rest')

def renameLvExprAux : Nat → List (String × String) → V2Expr → V2Expr
  | 0, _, e => e
  | f + 1, rmap, e =>
    if rmap.isEmpty then e else
    let ren := fun (nm : String) => match mapLookup rmap nm with | some nm' => nm' | none => nm
    let sub := renameLvExprAux f
    match e with
    | .litF _ | .litI _ | .absent => e
    | .varRef nm => .varRef (ren nm)
    | .unop op a => .unop op (sub rmap a)
    | .binop op l r => .binop op (sub rmap l) (sub rmap r)
    | .mask c t fl => .mask (sub rmap c) (sub rmap t) (sub rmap fl)
    | .clamp x lo hi => .clamp (sub rmap x) (sub rmap lo) (sub rmap hi)
    | .index tn ixs tr => .index (ren tn) (ixs.map (fun ox => ox.map (sub rmap))) tr
    | .gather tn ixs => .gather (ren tn) (ixs.map (sub rmap))
    | .safeIdx op a bd => .safeIdx op (sub rmap a) bd
    | .rand op sd sm sp bd => .rand op (sub rmap sd) (sub rmap sm) (sub rmap sp) bd
    | .popOp op tn oa => .popOp op (ren tn) (oa.map (sub rmap))
    | .contract l r => .contract (sub rmap l) (sub rmap r)
    | .oracle o a => .oracle o (sub rmap a)
    | .tuple els => .tuple (els.map (sub rmap))
    | .letExpr bs r =>
      let (rm', bs') := renameLvBinds sub rmap bs
      .letExpr bs' (sub rm' r)

/-! ### 7. Decoder State Machine (Exact Mirror of Python `decode_gbean_v2`) -/

def v2MaxISlots   : Nat := 64
def v2IdxIMirror  : Nat := 47
def v2MaxIdxSlots : Nat := 16
def v2MaxVecSlots : Nat := 16
def v2MaxNesting  : Nat := 5

structure V2Regs where
  fSlots    : List (Nat × V2Expr)
  iSlots    : List (Nat × V2Expr)
  bSlots    : List (Nat × V2Expr)
  idxSlots  : List (String × List (Nat × V2Expr))
  vecSlots  : List (String × List (Nat × V2Expr))
  optSlots  : List (Nat × (V2Expr × String))
  lseSlots  : List (Nat × V2Expr)
  fBase     : List V2Expr
  iBase     : List V2Expr
  bBase     : List V2Expr
  banks     : V2Banks
  deriving Repr

def V2Regs.getF (r : V2Regs) (slot : Nat) : V2Expr :=
  let s := slot % r.banks.maxF
  match mapLookup r.fSlots s with
  | some e => e
  | none   => match listGetMod r.fBase slot with | some e => e | none => .litF ⟨0, 1⟩

def V2Regs.getI (r : V2Regs) (slot : Nat) : V2Expr :=
  let s := slot % v2MaxISlots
  match mapLookup r.iSlots s with
  | some e => e
  | none   => match listGetMod r.iBase slot with | some e => e | none => .litI 0

def V2Regs.getB (r : V2Regs) (slot : Nat) : V2Expr :=
  let s := slot % r.banks.maxB
  match mapLookup r.bSlots s with
  | some e => e
  | none   => match listGetMod r.bBase slot with
              | some e => e
              | none   => .binop "==" (.litF ⟨0, 1⟩) (.litF ⟨0, 1⟩)

def V2Regs.getIdx (r : V2Regs) (dim : String) (slot : Nat) : Option V2Expr :=
  if isAllDigits dim then
    match parseNatStr? dim with
    | some lim => if lim > 0 then some (.litF ⟨Int.ofNat (slot % lim), 1⟩) else none
    | none     => none
  else
    match mapLookup r.idxSlots dim with
    | none   => none
    | some m =>
      if m.isEmpty then none
      else
        let s := slot % v2MaxIdxSlots
        match mapLookup m s with
        | some e => some e
        | none   =>
          let keys := mapSortedKeysNat m
          match listGetMod keys slot with
          | some k => mapLookup m k
          | none   => none

def V2Regs.getVec (r : V2Regs) (dim : String) (slot : Nat) : Option V2Expr :=
  match mapLookup r.vecSlots dim with
  | none   => none
  | some m =>
    if m.isEmpty then none
    else
      let s := slot % v2MaxVecSlots
      match mapLookup m s with
      | some e => some e
      | none   =>
        let keys := mapSortedKeysNat m
        match listGetMod keys slot with
        | some k => mapLookup m k
        | none   => none

def V2Regs.availableVecDims (r : V2Regs) : List String :=
  sortStrings ((r.vecSlots.filter (fun p => !p.2.isEmpty)).map Prod.fst)

def V2Regs.setF (r : V2Regs) (slot : Nat) (e : V2Expr) : V2Regs :=
  { r with fSlots := mapSet r.fSlots (slot % r.banks.maxF) e }

def V2Regs.setI (r : V2Regs) (slot : Nat) (e : V2Expr) : V2Regs :=
  { r with iSlots := mapSet r.iSlots (slot % v2MaxISlots) e }

def V2Regs.setB (r : V2Regs) (slot : Nat) (e : V2Expr) : V2Regs :=
  { r with bSlots := mapSet r.bSlots (slot % r.banks.maxB) e }

def V2Regs.setIdx (r : V2Regs) (dim : String) (slot : Nat) (e : V2Expr) : V2Regs :=
  let cur := match mapLookup r.idxSlots dim with | some m => m | none => []
  let s := slot % v2MaxIdxSlots
  { r with
    idxSlots := mapSet r.idxSlots dim (mapSet cur s e),
    iSlots   := mapSet r.iSlots (v2IdxIMirror + s) e }

def V2Regs.setIdxOnly (r : V2Regs) (dim : String) (slot : Nat) (e : V2Expr) : V2Regs :=
  let cur := match mapLookup r.idxSlots dim with | some m => m | none => []
  { r with idxSlots := mapSet r.idxSlots dim (mapSet cur (slot % v2MaxIdxSlots) e) }

def V2Regs.setVec (r : V2Regs) (dim : String) (slot : Nat) (e : V2Expr) : V2Regs :=
  let cur := match mapLookup r.vecSlots dim with | some m => m | none => []
  { r with vecSlots := mapSet r.vecSlots dim (mapSet cur (slot % v2MaxVecSlots) e) }

def V2Regs.setOpt (r : V2Regs) (slot : Nat) (e : V2Expr) (ty : String) : V2Regs :=
  { r with optSlots := mapSet r.optSlots (slot % r.banks.maxOpt) (e, ty) }

def V2Regs.setLse (r : V2Regs) (slot : Nat) (e : V2Expr) : V2Regs :=
  { r with lseSlots := mapSet r.lseSlots (slot % r.banks.maxF) e }

inductive V2FrameKind where
  | root
  | par
  | forLoop
  | ifBlock
  | tileFold
  deriving DecidableEq, Repr

structure V2Frame where
  kind         : V2FrameKind
  stmtsRev     : List V2Stmt := []
  savedRegs    : Option V2Regs := none
  varName      : String := ""
  bound        : String := ""
  cond         : Option V2Expr := none
  thenStmts    : List V2Stmt := []
  inElse       : Bool := false
  monoidComps  : List String := []
  monoidVecDim : Option String := none
  foldDstBase  : Nat := 0
  foldResult   : Option V2Expr := none
  deriving Repr

structure V2Counters where
  v  : Nat := 0
  lv : Nat := 0
  p  : Nat := 0
  l  : Nat := 0
  f  : Nat := 0
  deriving Repr

structure V2DecodeCtx where
  inputs        : List ParamSpec
  outputs       : List ParamSpec
  states        : List ParamSpec
  oracles       : List (String × String)
  dims          : List String
  readTensors   : List ParamSpec
  stateTensors  : List ParamSpec
  pop1dTensors  : List ParamSpec
  forBounds     : List String
  contractPairs : List (String × String × String)
  fConsts       : List RatLit
  iConsts       : List Int
  deriving Repr

structure V2DecodeState where
  regs           : V2Regs
  stack          : List V2Frame -- top is head; root is last
  counters       : V2Counters := {}
  writtenOutputs : List String := []
  lazyDepth      : Nat := 0
  lazyDefs       : List V2LazyDef := []
  materialized   : List String := []
  failed         : Bool := false
  deriving Repr

def V2DecodeState.inFold (st : V2DecodeState) : Bool :=
  st.stack.any (fun fr => fr.kind == .tileFold)

def V2DecodeState.pushStmt (st : V2DecodeState) (s : V2Stmt) : V2DecodeState :=
  match st.stack with
  | [] => st
  | top :: rest => { st with stack := { top with stmtsRev := s :: top.stmtsRev } :: rest }

def v2DigitChar (d : Nat) : Char :=
  match d with
  | 0 => '0' | 1 => '1' | 2 => '2' | 3 => '3' | 4 => '4'
  | 5 => '5' | 6 => '6' | 7 => '7' | 8 => '8' | _ => '9'

def v2NatToDecimalChars : Nat → Nat → List Char → List Char
  | 0, _, acc => acc
  | f + 1, n, acc =>
    let acc' := v2DigitChar (n % 10) :: acc
    if n < 10 then acc' else v2NatToDecimalChars f (n / 10) acc'

def v2NatToStr (n : Nat) : String :=
  String.ofList (v2NatToDecimalChars 12 n [])

def V2DecodeState.freshV (st : V2DecodeState) : String × V2DecodeState :=
  ("v" ++ v2NatToStr st.counters.v, { st with counters := { st.counters with v := st.counters.v + 1 } })

def V2DecodeState.freshLv (st : V2DecodeState) : String × V2DecodeState :=
  ("lv" ++ v2NatToStr st.counters.lv, { st with counters := { st.counters with lv := st.counters.lv + 1 } })

def V2DecodeState.freshP (st : V2DecodeState) : String × V2DecodeState :=
  ("p" ++ v2NatToStr st.counters.p, { st with counters := { st.counters with p := st.counters.p + 1 } })

def V2DecodeState.freshL (st : V2DecodeState) : String × V2DecodeState :=
  ("l" ++ v2NatToStr st.counters.l, { st with counters := { st.counters with l := st.counters.l + 1 } })

def V2DecodeState.freshF (st : V2DecodeState) : String × V2DecodeState :=
  ("f" ++ v2NatToStr st.counters.f, { st with counters := { st.counters with f := st.counters.f + 1 } })

def V2DecodeState.addLazyDef (st : V2DecodeState) (rhs : V2Expr) (defDepth : Nat) : String × V2DecodeState :=
  let (lvn, st1) := st.freshLv
  let deps := collectFreeLvs st1.lazyDefs rhs
  let d : V2LazyDef := { name := lvn, rhs := rhs, deps := deps, defDepth := defDepth, order := st1.lazyDefs.length }
  (lvn, { st1 with lazyDefs := d :: st1.lazyDefs })

def spillOneChild (st : V2DecodeState) (seen : List (V2Expr × String)) (defDepth : Nat) (ch : V2Expr) :
    V2Expr × V2DecodeState × List (V2Expr × String) :=
  match ch with
  | .litF _ | .litI _ | .varRef _ | .absent => (ch, st, seen)
  | _ =>
    match seen.find? (fun p => v2ExprEq p.1 ch) with
    | some (_, nm) => (.varRef nm, st, seen)
    | none =>
      let (lvn, st1) := st.addLazyDef ch defDepth
      (.varRef lvn, st1, (ch, lvn) :: seen)

def spillChildList (st : V2DecodeState) (seen : List (V2Expr × String)) (defDepth : Nat) :
    List V2Expr → List V2Expr × V2DecodeState × List (V2Expr × String)
  | [] => ([], st, seen)
  | x :: xs =>
    let (x', st1, seen1) := spillOneChild st seen defDepth x
    let (xs', st2, seen2) := spillChildList st1 seen1 defDepth xs
    (x' :: xs', st2, seen2)

def spillOptChildList (st : V2DecodeState) (seen : List (V2Expr × String)) (defDepth : Nat) :
    List (Option V2Expr) → List (Option V2Expr) × V2DecodeState × List (V2Expr × String)
  | [] => ([], st, seen)
  | none :: xs =>
    let (xs', st1, seen1) := spillOptChildList st seen defDepth xs
    (none :: xs', st1, seen1)
  | some x :: xs =>
    let (x', st1, seen1) := spillOneChild st seen defDepth x
    let (xs', st2, seen2) := spillOptChildList st1 seen1 defDepth xs
    (some x' :: xs', st2, seen2)

def spillDirectChildren (st : V2DecodeState) (rhs : V2Expr) (defDepth : Nat) : V2Expr × V2DecodeState :=
  match rhs with
  | .unop op a =>
    let (a', st1, _) := spillOneChild st [] defDepth a
    (.unop op a', st1)
  | .binop op l r =>
    if op == "&&" || op == "||" then
      let (l', st1, _) := spillOneChild st [] defDepth l
      (.binop op l' r, st1)
    else
      let (l', st1, s1) := spillOneChild st [] defDepth l
      let (r', st2, _) := spillOneChild st1 s1 defDepth r
      (.binop op l' r', st2)
  | .mask c t fl =>
    let (c', st1, _) := spillOneChild st [] defDepth c
    (.mask c' t fl, st1)
  | .clamp x lo hi =>
    let (x', st1, s1) := spillOneChild st [] defDepth x
    let (lo', st2, s2) := spillOneChild st1 s1 defDepth lo
    let (hi', st3, _) := spillOneChild st2 s2 defDepth hi
    (.clamp x' lo' hi', st3)
  | .index tn ixs tr =>
    let (ixs', st1, _) := spillOptChildList st [] defDepth ixs
    (.index tn ixs' tr, st1)
  | .gather tn ixs =>
    let (ixs', st1, _) := spillChildList st [] defDepth ixs
    (.gather tn ixs', st1)
  | .safeIdx op a bd =>
    let (a', st1, _) := spillOneChild st [] defDepth a
    (.safeIdx op a' bd, st1)
  | .rand op sd sm sp bd =>
    let (sd', st1, s1) := spillOneChild st [] defDepth sd
    let (sm', st2, s2) := spillOneChild st1 s1 defDepth sm
    let (sp', st3, _) := spillOneChild st2 s2 defDepth sp
    (.rand op sd' sm' sp' bd, st3)
  | .popOp op tn (some a) =>
    let (a', st1, _) := spillOneChild st [] defDepth a
    (.popOp op tn (some a'), st1)
  | .contract l r =>
    let (l', st1, s1) := match l with
      | V2Expr.index tn ixs tr =>
        let (ixs', stA, sA) := spillOptChildList st [] defDepth ixs
        (V2Expr.index tn ixs' tr, stA, sA)
      | _ => (l, st, [])
    let (r', st2, _) := match r with
      | V2Expr.index tn ixs tr =>
        let (ixs', stB, sB) := spillOptChildList st1 s1 defDepth ixs
        (V2Expr.index tn ixs' tr, stB, sB)
      | _ => (r, st1, s1)
    (.contract l' r', st2)
  | .oracle o a =>
    let (a', st1, _) := spillOneChild st [] defDepth a
    (.oracle o a', st1)
  | .tuple els =>
    let (els', st1, _) := spillChildList st [] defDepth els
    (.tuple els', st1)
  | _ => (rhs, st)

def findLazyDef (defs : List V2LazyDef) (nm : String) : Option V2LazyDef :=
  defs.find? (fun d => d.name == nm)

def collectQualifyingLvs (defs : List V2LazyDef) (minDepth : Nat) (extraDepth : Option Nat)
    (exclLvs : List String) (seeds : List String) : List V2LazyDef :=
  let qualifies := fun (d : V2LazyDef) =>
    (d.defDepth ≥ minDepth) ||
    (match extraDepth with | some ed => d.defDepth == ed && !listHasStr exclLvs d.name | none => false)
  let rec bfs (fuel : Nat) (queue : List String) (visited : List String) (found : List V2LazyDef) :
      List V2LazyDef :=
    match fuel, queue with
    | 0, _ | _, [] => found
    | f + 1, nm :: rest =>
      if listHasStr visited nm then bfs f rest visited found
      else
        match findLazyDef defs nm with
        | none => bfs f rest (nm :: visited) found
        | some d =>
          if qualifies d then
            let nextQ := d.deps.filter (fun dep => !listHasStr visited dep) ++ rest
            bfs f nextQ (nm :: visited) (d :: found)
          else
            bfs f rest (nm :: visited) found
  let unsorted := bfs (defs.length * 4 + 16) seeds [] []
  let rec sortByOrder : List V2LazyDef → List V2LazyDef
    | [] => []
    | d :: ds =>
      let rec ins (a : V2LazyDef) : List V2LazyDef → List V2LazyDef
        | [] => [a]
        | b :: bs => if a.order ≤ b.order then a :: b :: bs else b :: ins a bs
      ins d (sortByOrder ds)
  sortByOrder unsorted

def materializeLazy (st : V2DecodeState) (ex : V2Expr) (minDepth : Nat)
    (extraDepth : Option Nat := none) (exclLvs : List String := []) : V2Expr × V2DecodeState :=
  if st.lazyDefs.isEmpty then (ex, st)
  else
    let direct := collectFreeLvs st.lazyDefs ex
    if direct.isEmpty then (ex, st)
    else
      let ordered := collectQualifyingLvs st.lazyDefs minDepth extraDepth exclLvs direct
      if ordered.isEmpty then (ex, st)
      else
        let rec buildRmap (s : V2DecodeState) (rmap : List (String × String)) :
            List V2LazyDef → V2DecodeState × List (String × String)
          | [] => (s, rmap)
          | d :: rest =>
            if listHasStr s.materialized d.name then
              let (newNm, s1) := s.freshLv
              buildRmap s1 ((d.name, newNm) :: rmap) rest
            else
              buildRmap { s with materialized := d.name :: s.materialized } rmap rest
        let (st1, rmap) := buildRmap st [] ordered
        let binds := ordered.map fun d =>
          let nm' := match mapLookup rmap d.name with | some x => x | none => d.name
          (nm', renameLvExprAux 40 rmap d.rhs)
        let resOut := renameLvExprAux 40 rmap ex
        let finalExpr := match resOut with
          | .letExpr innerBinds innerRes => .letExpr (binds ++ innerBinds) innerRes
          | _ => .letExpr binds resOut
        (finalExpr, st1)

def materializeBranch (st : V2DecodeState) (branchExpr : V2Expr) (exclExprs : List V2Expr) :
    V2Expr × V2DecodeState :=
  if st.lazyDefs.isEmpty then (branchExpr, st)
  else
    let minD := st.lazyDepth + 1
    if st.lazyDepth ≥ 1 then
      let exclLvs := exclExprs.foldl (fun acc ee =>
        (collectFreeLvs st.lazyDefs ee).foldl listAddUniqueStr acc) []
      materializeLazy st branchExpr minD (some st.lazyDepth) exclLvs
    else
      materializeLazy st branchExpr minD none []

inductive V2Bank where
  | f
  | i
  | b
  | idx (dim : String)
  | vec (dim : String)
  | opt (innerTy : String)
  | lse
  deriving Repr

def emitLet (st : V2DecodeState) (rhs : V2Expr) (bank : V2Bank) (dst : Nat) : V2DecodeState :=
  let (ref, st1) :=
    if st.lazyDepth > 0 then
      if v2ExprWithinLimits rhs then (rhs, st)
      else
        let (rhsSmall, stA) := spillDirectChildren st rhs st.lazyDepth
        let (lvn, stB) := stA.addLazyDef rhsSmall st.lazyDepth
        (.varRef lvn, stB)
    else
      let (rhsMat, stA) := materializeLazy st rhs 1
      let (vn, stB) := stA.freshV
      (.varRef vn, stB.pushStmt (.letVal vn rhsMat))
  let regs' := match bank with
    | .f => st1.regs.setF dst ref
    | .i => st1.regs.setI dst ref
    | .b => st1.regs.setB dst ref
    | .idx d => st1.regs.setIdx d dst ref
    | .vec d => st1.regs.setVec d dst ref
    | .opt ty => st1.regs.setOpt dst ref ty
    | .lse => st1.regs.setLse dst ref
  { st1 with regs := regs' }

def buildTensorIndices (regs : V2Regs) (shape : List String) (sels : List Nat) : Option (List V2Expr) :=
  if shape.isEmpty then some []
  else if sels.isEmpty then none
  else
    let rec go (ax : Nat) : List String → Option (List V2Expr)
      | [] => some []
      | dsym :: rest =>
        let sel := match sels[ax]? with
          | some s => s
          | none => match listGetMod sels ax with | some s => s | none => 0
        match regs.getIdx dsym sel, go (ax + 1) rest with
        | some ix, some ixs => some (ix :: ixs)
        | _, _ => none
    go 0 shape

def canProduceVecDim (ctx : V2DecodeCtx) (regs : V2Regs) (vdim : String) (extraDim : Option String) : Bool :=
  match mapLookup regs.vecSlots vdim with
  | some m => if !m.isEmpty then true else
    ctx.readTensors.any fun p =>
      isFloatDType p.dtype && p.shape.getLast? == some vdim &&
      (p.shape.dropLast).all fun d =>
        isAllDigits d || (extraDim == some d) ||
        (match mapLookup regs.idxSlots d with | some im => !im.isEmpty | none => false)
  | none =>
    ctx.readTensors.any fun p =>
      isFloatDType p.dtype && p.shape.getLast? == some vdim &&
      (p.shape.dropLast).all fun d =>
        isAllDigits d || (extraDim == some d) ||
        (match mapLookup regs.idxSlots d with | some im => !im.isEmpty | none => false)

def resolveMonoidSpec (subop bByte cByte : Nat) (dims : List String) :
    List String × Option String × Bool :=
  let tag := subop % 13
  if tag < 8 then
    let nm := v2ScalarMonoidName tag
    let supported := (nm == "Sum" || nm == "Max" || nm == "Min" || nm == "OnlineLSE")
    ([nm], none, supported)
  else if tag == 8 then -- OnlineSoftmax
    match listGetMod dims bByte with
    | some vd => (["OnlineSoftmax"], some vd, true)
    | none    => (["Sum"], none, true)
  else if tag == 9 then -- SumVec
    match listGetMod dims bByte with
    | some vd => (["SumVec"], some vd, true)
    | none    => (["Sum"], none, true)
  else if tag == 10 then -- TopK (unsupported in strict_v1 SrcMLProg -> fail closed)
    (["TopK"], none, false)
  else if tag == 11 then -- Product2
    let m0 := v2ScalarMonoidName bByte
    let m1 := v2ScalarMonoidName cByte
    let supported := (m0 == "OnlineLSE" && m1 == "Sum")
    ([m0, m1], none, supported)
  else -- Product3 (unsupported in strict_v1 SrcMLProg -> fail closed)
    (["Product3"], none, false)

def monoidStateTypes (comps : List String) (vecDim : Option String) : List String :=
  comps.foldl (fun acc c =>
    if c == "Sum" || c == "Max" || c == "Min" then acc ++ ["f32"]
    else if c == "OnlineLSE" then acc ++ ["f32", "f32"]
    else if c == "OnlineSoftmax" then
      match vecDim with | some vd => acc ++ ["f32", "f32", "vec:" ++ vd] | none => acc
    else if c == "SumVec" then
      match vecDim with | some vd => acc ++ ["vec:" ++ vd] | none => acc
    else acc) []

def fallbackVecExpr (ctx : V2DecodeCtx) (regs : V2Regs) (vdim : String) : Option V2Expr :=
  match regs.getVec vdim 0 with
  | some ve => some ve
  | none =>
    let rec findT : List ParamSpec → Option V2Expr
      | [] => none
      | p :: rest =>
        if isFloatDType p.dtype && p.shape.getLast? == some vdim then
          match buildTensorIndices regs p.shape.dropLast [0, 0, 0, 0] with
          | some pref => some (.index p.name ((pref.map some) ++ [none]) false)
          | none => findT rest
        else findT rest
    findT ctx.readTensors

def defaultFoldResult (ctx : V2DecodeCtx) (st : V2DecodeState) (fr : V2Frame) : V2Expr × V2DecodeState :=
  let elems := fr.monoidComps.foldl (fun acc comp =>
    if comp == "OnlineSoftmax" then
      match fr.monoidVecDim with
      | some vd =>
        match fallbackVecExpr ctx st.regs vd with
        | some ve => acc ++ [.unop "lift_lse" (st.regs.getF 0), ve]
        | none => acc ++ [.litF ⟨0, 1⟩]
      | none => acc ++ [.litF ⟨0, 1⟩]
    else if comp == "SumVec" then
      match fr.monoidVecDim with
      | some vd =>
        match fallbackVecExpr ctx st.regs vd with
        | some ve => acc ++ [ve]
        | none => acc ++ [.litF ⟨0, 1⟩]
      | none => acc ++ [.litF ⟨0, 1⟩]
    else if comp == "OnlineLSE" then
      acc ++ [.unop "lift_lse" (st.regs.getF 0)]
    else
      acc ++ [st.regs.getF 0]) []
  let raw := match elems with | [e] => e | _ => .tuple elems
  materializeLazy st raw 1

def stripVecPrefix (ty : String) : Option String :=
  match ty.toList with
  | 'v' :: 'e' :: 'c' :: ':' :: rest => some (String.ofList rest)
  | _ => none

def bindFoldOuts (base : Nat) (offK : Nat) (r : V2Regs) : List (String × String) → V2Regs
  | [] => r
  | (tgt, ty) :: more =>
    let ref := V2Expr.varRef tgt
    let sl := base + offK
    let r' :=
      if ty == "f32" then r.setF sl ref
      else if ty == "i32" then r.setI sl ref
      else match stripVecPrefix ty with
        | some d => r.setVec d sl ref
        | none   => r
    bindFoldOuts base (offK + 1) r' more

def closeTopFrame (ctx : V2DecodeCtx) (st : V2DecodeState) : V2DecodeState :=
  match st.stack with
  | [] | [_] => st
  | fr :: rest =>
    let (foldResOpt, st0) :=
      if fr.kind == .tileFold then
        match fr.foldResult with
        | some r => (some r, st)
        | none =>
          let (r, stR) := defaultFoldResult ctx st fr
          (some r, stR)
      else (none, st)
    let regsRestored := match fr.savedRegs with | some sr => sr | none => st0.regs
    let st1 : V2DecodeState := { st0 with regs := regsRestored, stack := rest }
    let bodyStmts := fr.stmtsRev.reverse
    match fr.kind with
    | .par =>
      if bodyStmts.isEmpty then st1
      else st1.pushStmt (.parLoop fr.varName fr.bound bodyStmts)
    | .forLoop =>
      if bodyStmts.isEmpty then st1
      else st1.pushStmt (.forLoop fr.varName fr.bound bodyStmts)
    | .ifBlock =>
      let tb := if fr.inElse then fr.thenStmts else bodyStmts
      let eb := if fr.inElse then bodyStmts else []
      if tb.isEmpty && eb.isEmpty then st1
      else
        match fr.cond with
        | some c => st1.pushStmt (.ifStmt c tb eb)
        | none   => st1
    | .tileFold =>
      match foldResOpt with
      | none => { st1 with failed := true }
      | some resExpr =>
        let stTypes := monoidStateTypes fr.monoidComps fr.monoidVecDim
        let rec allocTgts (s : V2DecodeState) : List String → List String × V2DecodeState
          | [] => ([], s)
          | _ :: ts =>
            let (vn, s1) := s.freshV
            let (vs, s2) := allocTgts s1 ts
            (vn :: vs, s2)
        let (tgts, st2) := allocTgts st1 stTypes
        let st3 := st2.pushStmt (.tileFold tgts fr.varName fr.bound fr.monoidComps fr.monoidVecDim bodyStmts resExpr)
        { st3 with regs := bindFoldOuts fr.foldDstBase 0 st3.regs (tgts.zip stTypes) }
    | .root => st1

def lookupUnaryFloatOp (op : String) : Option String :=
  match op with
  | "exp_f" => some "exp" | "log_f" => some "log" | "log1p_f" => some "log1p"
  | "expm1_f" => some "expm1" | "sqrt_f" => some "sqrt" | "rsqrt_f" => some "rsqrt"
  | "tanh_f" => some "tanh" | "sigmoid_f" => some "sigmoid" | "softplus_f" => some "softplus"
  | "logsigmoid_f" => some "logsigmoid" | "erf_f" => some "erf"
  | "sin_f" => some "sin" | "cos_f" => some "cos"
  | "floor_f" => some "floor" | "ceil_f" => some "ceil" | "round_f" => some "round"
  | "trunc_f" => some "trunc" | "cast_f16" => some "f16" | "cast_bf16" => some "bf16"
  | "stop_grad" => some "stop_grad" | "neg_f" => some "-" | "abs_f" => some "abs"
  | _ => none

def lookupReadParam (ctx : V2DecodeCtx) (nm : String) : Option ParamSpec :=
  ctx.readTensors.find? (fun p => p.name == nm)

/-- Single-word step of the `.gbean` v2 universal decoder.
    Inactive/unmapped `localId` words return `st` UNCHANGED (`v2Dict_inactive_nop`).
    Unsupported opcodes/monoids set `failed := true` (fail closed!). -/
def stepV2Word (ctx : V2DecodeCtx) (dict : V2Dictionary) (st : V2DecodeState) (w : V2Word) :
    V2DecodeState :=
  if st.failed then st else
  match dict.lookupActive w.localId with
  | none => st -- neutral preserved NOP!
  | some entry =>
    let op := entry.opName
    let subop := w.subop
    let dst := w.dst
    let a := w.a
    let b := w.b
    let c := w.c
    if op == "lazy_expr" then
      if subop % 2 == 0 then { st with lazyDepth := st.lazyDepth + 1 }
      else { st with lazyDepth := st.lazyDepth - 1 }
    else if op == "end_block" then
      let st0 := { st with lazyDepth := 0 }
      if st0.stack.length > 1 then closeTopFrame ctx st0 else st0
    else if op == "else_branch" then
      let st0 := { st with lazyDepth := 0 }
      match st0.stack with
      | fr :: rest =>
        if !rest.isEmpty && fr.kind == .ifBlock && !fr.inElse then
          let sr := match fr.savedRegs with | some r => r | none => st0.regs
          let fr' := { fr with thenStmts := fr.stmtsRev.reverse, stmtsRev := [], inElse := true }
          { st0 with regs := sr, stack := fr' :: rest }
        else st0
      | _ => st0
    else if op == "enter_par" then
      let st0 := { st with lazyDepth := 0 }
      if !st0.inFold && (st0.stack.length - 1 < v2MaxNesting) && !ctx.dims.isEmpty then
        match listGetMod ctx.dims a with
        | none => st0
        | some d =>
          let (vn, st1) := st0.freshP
          let saved := st1.regs
          let regs' := (st1.regs.setIdxOnly d dst (.varRef vn)).setI b (.varRef vn)
          let fr : V2Frame := { kind := .par, savedRegs := some saved, varName := vn, bound := d }
          { st1 with regs := regs', stack := fr :: st1.stack }
      else st0
    else if op == "enter_for" then
      let st0 := { st with lazyDepth := 0 }
      if !st0.inFold && (st0.stack.length - 1 < v2MaxNesting) && !ctx.forBounds.isEmpty then
        match listGetMod ctx.forBounds a with
        | none => st0
        | some bd =>
          let (vn, st1) := st0.freshL
          let saved := st1.regs
          let r1 := if listHasStr ctx.dims bd then st1.regs.setIdxOnly bd dst (.varRef vn) else st1.regs
          let regs' := r1.setI b (.varRef vn)
          let fr : V2Frame := { kind := .forLoop, savedRegs := some saved, varName := vn, bound := bd }
          { st1 with regs := regs', stack := fr :: st1.stack }
      else st0
    else if op == "enter_if" then
      let st0 := { st with lazyDepth := 0 }
      if !st0.inFold && (st0.stack.length - 1 < v2MaxNesting) then
        let (condE, st1) := materializeLazy st0 (st0.regs.getB a) 1
        let saved := st1.regs
        let fr : V2Frame := { kind := .ifBlock, savedRegs := some saved, cond := some condE }
        { st1 with stack := fr :: st1.stack }
      else st0
    else if op == "enter_tile_fold" then
      let st0 := { st with lazyDepth := 0 }
      if !st0.inFold && (st0.stack.length - 1 < v2MaxNesting) && !ctx.dims.isEmpty then
        match listGetMod ctx.dims a with
        | none => st0
        | some bd =>
          let (comps0, vdim0, supp) := resolveMonoidSpec subop b c ctx.dims
          if !supp then { st0 with failed := true }
          else
            let (comps, vdim) := match vdim0 with
              | some vd => if canProduceVecDim ctx st0.regs vd (some bd) then (comps0, some vd) else (["Sum"], none)
              | none => (comps0, none)
            let (vn, st1) := st0.freshF
            let saved := st1.regs
            let regs' := (st1.regs.setIdxOnly bd 0 (.varRef vn)).setI (v2MaxISlots - 1) (.varRef vn)
            let fr : V2Frame := {
              kind := .tileFold, savedRegs := some saved, varName := vn, bound := bd,
              monoidComps := comps, monoidVecDim := vdim, foldDstBase := dst
            }
            { st1 with regs := regs', stack := fr :: st1.stack }
      else st0
    else if op == "fold_yield" then
      match st.stack with
      | fr :: rest =>
        if fr.kind != .tileFold then st else
        let comps := fr.monoidComps
        let optSlot := a % st.regs.banks.maxOpt
        let tryOpt : Option (V2Expr × V2DecodeState) :=
          if subop == 6 then
            match mapLookup st.regs.optSlots optSlot with
            | some (optE, optTy) =>
              if comps == ["OnlineSoftmax"] && (fr.monoidVecDim.map ("softmax:" ++ ·) == some optTy) then
                some (materializeLazy st optE 1)
              else if comps == ["SumVec"] && (fr.monoidVecDim.map ("vec:" ++ ·) == some optTy) then
                some (materializeLazy st optE 1)
              else if comps == ["OnlineLSE"] && optTy == "f32" then
                some (materializeLazy st (.unop "lift_lse" optE) 1)
              else if comps.length == 1 && comps != ["OnlineSoftmax"] && comps != ["SumVec"] && comps != ["OnlineLSE"] && optTy == "f32" then
                some (materializeLazy st optE 1)
              else none
            | none => none
          else none
        match tryOpt with
        | some (resE, st1) =>
          { st1 with stack := { fr with foldResult := some resE } :: rest }
        | none =>
          if comps == ["OnlineSoftmax"] then
            match fr.monoidVecDim >>= (fun vd => st.regs.getVec vd b) with
            | none => st
            | some ve =>
              let scE : V2Expr :=
                if subop == 1 then
                  match mapLookup st.regs.optSlots optSlot with
                  | some (oe, "f32") => .unop "lift_lse" oe
                  | _ => .unop "lift_lse" (st.regs.getF a)
                else if subop == 2 then
                  match mapLookup st.regs.lseSlots (a % st.regs.banks.maxF) with
                  | some le => le
                  | none => .unop "lift_lse" (st.regs.getF a)
                else .unop "lift_lse" (st.regs.getF a)
              let baseT := V2Expr.tuple [scE, ve]
              let (resE, st1) :=
                if subop == 3 then
                  let (cY, stA) := materializeLazy st (st.regs.getB c) 1
                  let (tY, stB) := materializeLazy stA baseT 1
                  (.mask cY tY .absent, stB)
                else materializeLazy st baseT 1
              { st1 with stack := { fr with foldResult := some resE } :: rest }
          else if comps == ["SumVec"] then
            match fr.monoidVecDim >>= (fun vd => st.regs.getVec vd a) with
            | none => st
            | some ve =>
              let (resE, st1) :=
                if subop == 3 then
                  let (cY, stA) := materializeLazy st (st.regs.getB c) 1
                  let (tY, stB) := materializeLazy stA ve 1
                  (.mask cY tY .absent, stB)
                else materializeLazy st ve 1
              { st1 with stack := { fr with foldResult := some resE } :: rest }
          else if comps.length == 1 then
            let comp0 := match comps with | c0 :: _ => c0 | [] => "Sum"
            let rawE : V2Expr :=
              if comp0 == "OnlineLSE" then
                if subop == 2 then
                  match mapLookup st.regs.lseSlots (a % st.regs.banks.maxF) with
                  | some le => le
                  | none => .unop "lift_lse" (st.regs.getF a)
                else if subop == 1 then
                  match mapLookup st.regs.optSlots optSlot with
                  | some (oe, "f32") => .unop "lift_lse" oe
                  | _ => .unop "lift_lse" (st.regs.getF a)
                else .unop "lift_lse" (st.regs.getF a)
              else
                if subop == 1 then
                  match mapLookup st.regs.optSlots optSlot with
                  | some (oe, "f32") => oe
                  | _ => st.regs.getF a
                else st.regs.getF a
            let (resE, st1) := materializeLazy st rawE 1
            { st1 with stack := { fr with foldResult := some resE } :: rest }
          else
            let sels := [a, b, c]
            let rec buildProd (idxC : Nat) (s : V2DecodeState) : List String → List V2Expr × V2DecodeState
              | [] => ([], s)
              | comp :: more =>
                let sel := match listGetMod sels idxC with | some x => x | none => a
                let rawEl :=
                  if comp == "OnlineLSE" then
                    if ((subop / (2 ^ idxC)) % 2 == 1) then
                      match mapLookup s.regs.lseSlots (sel % s.regs.banks.maxF) with
                      | some le => le
                      | none => .unop "lift_lse" (s.regs.getF sel)
                    else .unop "lift_lse" (s.regs.getF sel)
                  else s.regs.getF sel
                let (elMat, s1) := materializeLazy s rawEl 1
                let (elsRest, s2) := buildProd (idxC + 1) s1 more
                (elMat :: elsRest, s2)
            let (els, st1) := buildProd 0 st comps
            { st1 with stack := { fr with foldResult := some (.tuple els) } :: rest }
      | [] => st
    else if op == "lift_lse" then
      let argE :=
        if subop == 1 then
          match mapLookup st.regs.optSlots (a % st.regs.banks.maxOpt) with
          | some (oe, "f32") => oe
          | _ => st.regs.getF a
        else st.regs.getF a
      emitLet st (.unop "lift_lse" argE) .lse dst
    else if op == "add_f" then emitLet st (.binop "+" (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "sub_f" then emitLet st (.binop "-" (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "mul_f" then emitLet st (.binop "*" (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "div_f" then emitLet st (.binop "/" (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "max_f" then emitLet st (.binop "max" (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "min_f" then emitLet st (.binop "min" (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "pow_f" then emitLet st (.binop "pow" (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "clamp_f" then emitLet st (.clamp (st.regs.getF a) (st.regs.getF b) (st.regs.getF c)) .f dst
    else if op == "const_f" then
      let val : RatLit :=
        if subop % 2 == 0 then
          match listGetMod ctx.fConsts a with | some r => r | none => ⟨0, 1⟩
        else decodeInlineFloat a b
      emitLet st (.litF val) .f dst
    else if (lookupUnaryFloatOp op).isSome then
      match lookupUnaryFloatOp op with
      | some uop => emitLet st (.unop uop (st.regs.getF a)) .f dst
      | none => st
    else if op == "cast_f32" then
      let srcE := if subop % 2 == 0 then st.regs.getI a else st.regs.getF a
      emitLet st (.unop "f32" srcE) .f dst
    else if op == "cast_i32" then
      emitLet st (.unop "i32" (st.regs.getF a)) .i dst
    else if op == "quant_i8" then
      emitLet st (.binop "quant_i8" (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "straight_through" then
      emitLet st (.binop "straight_through" (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "add_i" then
      emitLet st (.unop "i32" (.binop "+" (st.regs.getI a) (st.regs.getI b))) .i dst
    else if op == "sub_i" then
      emitLet st (.unop "i32" (.binop "-" (st.regs.getI a) (st.regs.getI b))) .i dst
    else if op == "mul_i" then
      emitLet st (.unop "i32" (.binop "*" (st.regs.getI a) (st.regs.getI b))) .i dst
    else if op == "floordiv_i" then
      emitLet st (.binop "floordiv" (st.regs.getI a) (st.regs.getI b)) .i dst
    else if op == "mod_i" then
      if subop == 1 && !ctx.dims.isEmpty then
        match listGetMod ctx.dims b with
        | some d => emitLet st (.binop "mod" (st.regs.getI a) (.varRef d)) (.idx d) dst
        | none   => st
      else
        emitLet st (.binop "mod" (st.regs.getI a) (st.regs.getI b)) .i dst
    else if op == "bit_and" || op == "bit_or" || op == "bit_xor" || op == "shl" || op == "shr" then
      emitLet st (.binop op (st.regs.getI a) (st.regs.getI b)) .i dst
    else if op == "bit_not" then
      emitLet st (.unop "bit_not" (st.regs.getI a)) .i dst
    else if op == "const_i" then
      let ival : Int :=
        if subop == 0 then
          match listGetMod ctx.iConsts a with | some n => n | none => 0
        else decodeInlineInt subop a b c
      emitLet st (.unop "i32" (.litI ival)) .i dst
    else if op == "cmp_f" then
      emitLet st (.binop (v2CmpOp subop) (st.regs.getF a) (st.regs.getF b)) .b dst
    else if op == "cmp_i" then
      emitLet st (.binop (v2CmpOp subop) (st.regs.getI a) (st.regs.getI b)) .b dst
    else if op == "isfinite_f" || op == "isnan_f" || op == "isinf_f" then
      let fnNm := if op == "isfinite_f" then "isfinite" else if op == "isnan_f" then "isnan" else "isinf"
      emitLet st (.unop fnNm (st.regs.getF a)) .b dst
    else if op == "logic_and" then
      let lhsB := st.regs.getB a
      let (rhsB, st1) := materializeBranch st (st.regs.getB b) [lhsB]
      emitLet st1 (.binop "&&" lhsB rhsB) .b dst
    else if op == "logic_or" then
      let lhsB := st.regs.getB a
      let (rhsB, st1) := materializeBranch st (st.regs.getB b) [lhsB]
      emitLet st1 (.binop "||" lhsB rhsB) .b dst
    else if op == "logic_not" then
      emitLet st (.unop "!" (st.regs.getB a)) .b dst
    else if op == "mask_f" then
      let cE := st.regs.getB a
      let tRaw := st.regs.getF b
      let fRaw := st.regs.getF c
      let (tE, st1) := materializeBranch st tRaw [cE, fRaw]
      let (fE, st2) := materializeBranch st1 fRaw [cE, tRaw]
      emitLet st2 (.mask cE tE fE) .f dst
    else if op == "mask_i" then
      let cE := st.regs.getB a
      let tRaw := V2Expr.unop "i32" (st.regs.getI b)
      let fRaw := V2Expr.unop "i32" (st.regs.getI c)
      let (tE, st1) := materializeBranch st tRaw [cE, fRaw]
      let (fE, st2) := materializeBranch st1 fRaw [cE, tRaw]
      emitLet st2 (.mask cE tE fE) .i dst
    else if op == "mask_vec" then
      let vdims := st.regs.availableVecDims
      let cE := st.regs.getB a
      match listGetMod vdims subop with
      | some vd =>
        match st.regs.getVec vd b, st.regs.getVec vd c with
        | some v1, some v2 =>
          let (tE, st1) := materializeBranch st v1 [cE, v2]
          let (fE, st2) := materializeBranch st1 v2 [cE, v1]
          emitLet st2 (.mask cE tE fE) (.vec vd) dst
        | _, _ => st
      | none =>
        let tRaw := st.regs.getF b
        let fRaw := st.regs.getF c
        let (tE, st1) := materializeBranch st tRaw [cE, fRaw]
        let (fE, st2) := materializeBranch st1 fRaw [cE, tRaw]
        emitLet st2 (.mask cE tE fE) .f dst
    else if op == "mask_absent" then
      let cE := st.regs.getB a
      if st.inFold then
        let vdims := st.regs.availableVecDims
        if subop == 1 && !vdims.isEmpty then
          match listGetMod vdims c >>= (fun vd => (st.regs.getVec vd b).map (fun ve => (vd, ve))) with
          | some (vd, ve) =>
            let (tE, st1) := materializeBranch st ve [cE]
            emitLet st1 (.mask cE tE .absent) (.opt ("vec:" ++ vd)) dst
          | none => st
        else
          let (tE, st1) := materializeBranch st (st.regs.getF b) [cE]
          emitLet st1 (.mask cE tE .absent) (.opt "f32") dst
      else
        let (tE, st1) := materializeBranch st (st.regs.getF b) [cE]
        emitLet st1 (.mask cE tE (.litF ⟨0, 1⟩)) .f dst
    else if op == "absent_val" then
      if st.inFold then { st with regs := st.regs.setOpt dst .absent "absent" } else st
    else if op == "safe_idx" then
      match listGetMod ctx.dims b with
      | none => st
      | some d =>
        let sop := if subop % 2 == 0 then SafeIdxOp.clampIdx else SafeIdxOp.wrapIdx
        let srcE := if (subop / 2) % 2 == 0 then st.regs.getI a else st.regs.getF a
        emitLet st (.safeIdx sop srcE d) (.idx d) dst
    else if op == "load_tensor" then
      if subop ≥ 128 then { st with failed := true } -- permute view unsupported in strict_v1
      else
        match listGetMod ctx.readTensors (subop % 128) with
        | none => st
        | some p =>
          match buildTensorIndices st.regs p.shape (unpackTensorSels p.shape.length a b c) with
          | none => st
          | some idxs =>
            let bank := if isFloatDType p.dtype then V2Bank.f else V2Bank.i
            emitLet st (.index p.name (idxs.map some) false) bank dst
    else if op == "load_slice" then
      let flTensors := ctx.readTensors.filter (fun p => isFloatDType p.dtype && !p.shape.isEmpty)
      match listGetMod flTensors subop with
      | none => st
      | some p =>
        match buildTensorIndices st.regs p.shape.dropLast (unpackTensorSels (p.shape.length - 1) a b c), p.shape.getLast? with
        | some pref, some vdim =>
          emitLet st (.index p.name ((pref.map some) ++ [none]) false) (.vec vdim) dst
        | _, _ => st
    else if op == "gather_tensor" then
      match listGetMod ctx.readTensors subop with
      | none => st
      | some p =>
        match buildTensorIndices st.regs p.shape (unpackTensorSels p.shape.length a b c) with
        | none => st
        | some idxs =>
          let bank := if isFloatDType p.dtype then V2Bank.f else V2Bank.i
          emitLet st (.gather p.name idxs) bank dst
    else if op == "contract" then
      match listGetMod ctx.contractPairs subop with
      | none => st
      | some (ltn, rtn, _) =>
        match lookupReadParam ctx ltn, lookupReadParam ctx rtn with
        | some lp, some rp =>
          let lSels := [a % 16, (a / 16) % 16, c % 16, 0]
          let rSels := [b % 16, (b / 16) % 16, (c / 16) % 16, 0]
          match buildTensorIndices st.regs lp.shape.dropLast lSels,
                buildTensorIndices st.regs rp.shape.dropLast rSels with
          | some lPref, some rPref =>
            let lhsE := V2Expr.index ltn ((lPref.map some) ++ [none]) false
            let rhsE := V2Expr.index rtn ((rPref.map some) ++ [none]) true
            emitLet st (.contract lhsE rhsE) .f dst
          | _, _ => st
        | _, _ => st
    else if op == "vec_binop" then
      let vdims := st.regs.availableVecDims
      let bop := v2VecBinOp subop
      match listGetMod vdims c with
      | some vd =>
        match st.regs.getVec vd a, st.regs.getVec vd b with
        | some v1, some v2 => emitLet st (.binop bop v1 v2) (.vec vd) dst
        | _, _ => st
      | none => emitLet st (.binop bop (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "vec_unop" then
      let vdims := st.regs.availableVecDims
      let uop := v2VecUnOp subop
      match listGetMod vdims c with
      | some vd =>
        match st.regs.getVec vd a with
        | some v1 => emitLet st (.unop uop v1) (.vec vd) dst
        | none => st
      | none => emitLet st (.unop uop (st.regs.getF a)) .f dst
    else if op == "vec_scale" then
      let vdims := st.regs.availableVecDims
      match listGetMod vdims c with
      | some vd =>
        match st.regs.getVec vd b with
        | some v1 =>
          let sc := st.regs.getF a
          let rhsS := if subop % 2 == 0 then V2Expr.binop "*" sc v1 else V2Expr.binop "/" v1 sc
          emitLet st rhsS (.vec vd) dst
        | none => st
      | none => emitLet st (.binop "*" (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "vec_scalar_op" then
      let vdims := st.regs.availableVecDims
      let mode := subop % 18
      match listGetMod vdims c with
      | some vd =>
        match st.regs.getVec vd b with
        | some v1 =>
          let sc := st.regs.getF a
          let rhsS :=
            if mode < 9 then V2Expr.binop (v2VecExtBinOp mode) v1 sc
            else V2Expr.binop (v2VecExtBinOp (mode - 9)) sc v1
          emitLet st rhsS (.vec vd) dst
        | none => st
      | none => emitLet st (.binop (v2VecExtBinOp (mode % 9)) (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "vec_binop_ext" then
      let vdims := st.regs.availableVecDims
      let bop := v2VecExtBinOp subop
      match listGetMod vdims c with
      | some vd =>
        match st.regs.getVec vd a, st.regs.getVec vd b with
        | some v1, some v2 => emitLet st (.binop bop v1 v2) (.vec vd) dst
        | _, _ => st
      | none => emitLet st (.binop bop (st.regs.getF a) (st.regs.getF b)) .f dst
    else if op == "vec_unop_ext" then
      let vdims := st.regs.availableVecDims
      let uop := v2VecExtUnOp subop
      match listGetMod vdims c with
      | some vd =>
        match st.regs.getVec vd a with
        | some v1 => emitLet st (.unop uop v1) (.vec vd) dst
        | none => st
      | none => emitLet st (.unop uop (st.regs.getF a)) .f dst
    else if op == "vec_clamp" then
      let vdims := st.regs.availableVecDims
      match listGetMod vdims subop with
      | some vd =>
        match st.regs.getVec vd a with
        | some v1 => emitLet st (.clamp v1 (st.regs.getF b) (st.regs.getF c)) (.vec vd) dst
        | none => st
      | none => emitLet st (.clamp (st.regs.getF a) (st.regs.getF b) (st.regs.getF c)) .f dst
    else if op == "vec_index" then
      if subop ≥ 128 then { st with failed := true } -- ivec indexing unsupported in strict_v1
      else
        let vdims := st.regs.availableVecDims
        match listGetMod vdims (subop % 128) with
        | none => st
        | some vd =>
          match st.regs.getVec vd a, st.regs.getIdx vd b with
          | some (.varRef vnm), some ix => emitLet st (.index vnm [some ix] false) .f dst
          | _, _ => st
    else if op == "store_out" || op == "scatter_add_out" then
      if st.inFold then st else
      match listGetMod ctx.outputs subop with
      | none => st
      | some outP =>
        match buildTensorIndices st.regs outP.shape (unpackTensorSels outP.shape.length a b c) with
        | none => st
        | some idxs0 =>
          let rec matList (s : V2DecodeState) : List V2Expr → List V2Expr × V2DecodeState
            | [] => ([], s)
            | ix :: more =>
              let (ix', s1) := materializeLazy s ix 1
              let (rest', s2) := matList s1 more
              (ix' :: rest', s2)
          let (idxs, st1) := matList st idxs0
          let rawVal := if isFloatDType outP.dtype then st1.regs.getF dst else st1.regs.getI dst
          let (valE, st2) := materializeLazy st1 rawVal 1
          let st3 := st2.pushStmt (.store outP.name (op == "scatter_add_out") idxs valE)
          { st3 with writtenOutputs := listAddUniqueStr st3.writtenOutputs outP.name }
    else if op == "scatter_state" then
      if st.inFold || ctx.stateTensors.isEmpty then st else
      match listGetMod ctx.stateTensors (subop % 128) with
      | none => st
      | some stP =>
        match buildTensorIndices st.regs stP.shape (unpackTensorSels stP.shape.length a b c) with
        | none => st
        | some idxs0 =>
          let rec matListS (s : V2DecodeState) : List V2Expr → List V2Expr × V2DecodeState
            | [] => ([], s)
            | ix :: more =>
              let (ix', s1) := materializeLazy s ix 1
              let (rest', s2) := matListS s1 more
              (ix' :: rest', s2)
          let (idxs, st1) := matListS st idxs0
          let rawVal := if isFloatDType stP.dtype then st1.regs.getF dst else st1.regs.getI dst
          let (valE, st2) := materializeLazy st1 rawVal 1
          st2.pushStmt (.store stP.name (subop ≥ 128) idxs valE)
    else if op == "rand_u01" || op == "rand_norm" then
      emitLet st (.rand op (st.regs.getI a) (st.regs.getI b) (st.regs.getI c) none) .f dst
    else if op == "rand_idx" then
      match listGetMod ctx.dims subop with
      | none => st
      | some d =>
        emitLet st (.rand "rand_idx" (st.regs.getI a) (st.regs.getI b) (st.regs.getI c) (some d)) (.idx d) dst
    else if op == "pop_op" then
      match listGetMod ctx.pop1dTensors a with
      | none => st
      | some pt =>
        match pt.shape with
        | pdim :: _ =>
          let popName := v2PopOp subop
          if popName == "argmin" || popName == "argmax" then
            emitLet st (.popOp popName pt.name none) (.idx pdim) dst
          else if popName == "rank_of" then
            match st.regs.getIdx pdim b with
            | some ix => emitLet st (.popOp "rank_of" pt.name (some ix)) .i dst
            | none => st
          else
            emitLet st (.popOp popName pt.name none) .f dst
        | [] => st
    else if op == "oracle_eval" then
      match listGetMod ctx.oracles subop with
      | none => st
      | some (oname, argDim) =>
        match st.regs.getVec argDim a with
        | some ve => emitLet st (.oracle oname ve) .f dst
        | none => st
    else
      -- Fail closed on any unsupported universal v2 opcode (enter_scan_fold, outer_prod,
      -- mat_index, permute_view, sort_vec, or unknown op)!
      { st with failed := true }

/-- **Theorem 3 (`v2Dict_inactive_nop`)**:
    Any 6-byte word whose `localId` is inactive or unmapped in `dict` is a PURE NEUTRAL NOP:
    `stepV2Word ctx dict st w = st` (preserving register banks, stack frames, counters, and
    byte offsets identically)! -/
theorem v2Dict_inactive_nop (ctx : V2DecodeCtx) (dict : V2Dictionary) (st : V2DecodeState)
    (w : V2Word) (hInact : dict.lookupActive w.localId = none) :
    stepV2Word ctx dict st w = st := by
  unfold stepV2Word
  by_cases hf : st.failed = true
  · simp [hf]
  · simp [hf, hInact]

/-! ### 8. Full Raw v2 Genome Decoder (`decodeV2Raw`) -/

def discoverContractPairsND (inputs : List ParamSpec) : List (String × String × String) :=
  let flNd := inputs.filter (fun p => p.shape.length ≥ 2 && isFloatDType p.dtype)
  flNd.foldl (fun acc a =>
    match a.shape.getLast? with
    | none => acc
    | some kA =>
      flNd.foldl (fun acc2 b =>
        if b.dtype == a.dtype && b.shape.getLast? == some kA then
          let pair := (a.name, b.name, kA)
          if acc2.any (fun x => x == pair) then acc2 else acc2 ++ [pair]
        else acc2) acc) []

def collectV2Dims (inputs states outputs : List ParamSpec) (oracles : List (String × String)) : List String :=
  let fromParams := (inputs ++ states ++ outputs).foldl (fun acc p =>
    p.shape.foldl (fun acc2 d =>
      if !isAllDigits d && !listHasStr acc2 d then acc2 ++ [d] else acc2) acc) []
  oracles.foldl (fun acc (_, ad) =>
    if !isAllDigits ad && !listHasStr acc ad then acc ++ [ad] else acc) fromParams

def initV2Decode (g : V2Genome) : V2DecodeCtx × V2DecodeState :=
  let fConsts := if g.constPool.isEmpty then [⟨0, 1⟩, ⟨1, 1⟩] else g.constPool
  let iConsts := if g.intConstPool.isEmpty then [0, 1] else g.intConstPool
  let dims := collectV2Dims g.inputs g.states g.outputs g.oracles
  let readTensors := (g.inputs ++ g.states).filter (fun p => !p.shape.isEmpty)
  let stateTensors := g.states.filter (fun p => !p.shape.isEmpty)
  let pop1dTensors := readTensors.filter (fun p => p.shape.length == 1 && isFloatDType p.dtype)
  let scalarI32Inputs := (g.inputs.filter (fun p => p.shape.isEmpty && p.dtype == .i32)).map (·.name)
  let forBounds := dims ++ (scalarI32Inputs.filter (fun s => !listHasStr dims s))
  let contractPairs := discoverContractPairsND g.inputs
  let fBase0 :=
    (fConsts.take 8).map V2Expr.litF ++
    ((g.inputs.filter (fun p => p.shape.isEmpty && isFloatDType p.dtype)).map (fun p => V2Expr.varRef p.name)) ++
    (dims.map (fun d => V2Expr.unop "f32" (.varRef d)))
  let fBase := if fBase0.isEmpty then [V2Expr.litF ⟨0, 1⟩] else fBase0
  let iBase :=
    (iConsts.take 4).map (fun n => V2Expr.unop "i32" (.litI n)) ++
    ((g.inputs.filter (fun p => p.shape.isEmpty && p.dtype == .i32)).map (fun p => V2Expr.varRef p.name)) ++
    (dims.map V2Expr.varRef)
  let bBase := [
    V2Expr.binop "==" (.litF ⟨0, 1⟩) (.litF ⟨0, 1⟩),
    V2Expr.binop "==" (.litF ⟨0, 1⟩) (.litF ⟨1, 1⟩)
  ]
  let rec enumList {α : Type} (i : Nat) : List α → List (Nat × α)
    | [] => []
    | x :: xs => (i, x) :: enumList (i + 1) xs
  let vecSlotsInit := pop1dTensors.foldl (fun vm p =>
    match p.shape with
    | vd :: _ =>
      let cur := match mapLookup vm vd with | some m => m | none => []
      let sl := cur.length % v2MaxVecSlots
      mapSet vm vd (mapSet cur sl (.varRef p.name))
    | [] => vm) []
  let regs : V2Regs := {
    fSlots   := enumList 0 (fBase.take g.banks.maxF),
    iSlots   := enumList 0 (iBase.take v2MaxISlots),
    bSlots   := enumList 0 (bBase.take g.banks.maxB),
    idxSlots := dims.map (fun d => (d, [])),
    vecSlots := vecSlotsInit,
    optSlots := [],
    lseSlots := [],
    fBase    := fBase,
    iBase    := iBase,
    bBase    := bBase,
    banks    := g.banks
  }
  let ctx : V2DecodeCtx := {
    inputs := g.inputs, outputs := g.outputs, states := g.states, oracles := g.oracles,
    dims := dims, readTensors := readTensors, stateTensors := stateTensors,
    pop1dTensors := pop1dTensors, forBounds := forBounds, contractPairs := contractPairs,
    fConsts := fConsts, iConsts := iConsts
  }
  let st : V2DecodeState := { regs := regs, stack := [{ kind := .root }] }
  (ctx, st)

def decodeV2Raw (g : V2Genome) : Option V2Prog :=
  if g.outputs.isEmpty || !g.banks.valid || !g.isaDict.wellFormed then none
  else
    let (ctx, st0) := initV2Decode g
    let words := decodeV2Words g.genes
    let st1 := words.foldl (stepV2Word ctx g.isaDict) st0
    if st1.failed then none
    else
      let rec closeAll (fuel : Nat) (s : V2DecodeState) : V2DecodeState :=
        match fuel with
        | 0 => s
        | f + 1 => if s.stack.length > 1 then closeAll f (closeTopFrame ctx s) else s
      let st2 := closeAll (st1.stack.length + 1) st1
      if st2.failed then none
      else
        let isAlgSig := !g.states.isEmpty || !g.oracles.isEmpty
        -- Total output coverage fallback matching Python `decode_gbean_v2`
        let st3 := g.outputs.foldl (fun s outP =>
          if listHasStr s.writtenOutputs outP.name then s
          else
            let rawVal := if isFloatDType outP.dtype then s.regs.getF 0 else s.regs.getI 0
            let (valE, s1) := materializeLazy s rawVal 1
            let rec buildAxes (sc : V2DecodeState) : List String → List (String × String) × List V2Expr × V2DecodeState
              | [] => ([], [], sc)
              | dsym :: more =>
                if isAllDigits dsym then
                  let (sa, ixs, sc1) := buildAxes sc more
                  (sa, (.litF ⟨0, 1⟩) :: ixs, sc1)
                else
                  let (vn, sc1) := if isAlgSig then sc.freshL else sc.freshP
                  let (sa, ixs, sc2) := buildAxes sc1 more
                  ((vn, dsym) :: sa, (.varRef vn) :: ixs, sc2)
            let (symAxes, idxs, s2) := buildAxes s1 outP.shape
            let storeSt := V2Stmt.store outP.name false idxs valE
            let wrapped := symAxes.reverse.foldl (fun cur (vn, dsym) =>
              if isAlgSig then V2Stmt.forLoop vn dsym [cur] else V2Stmt.parLoop vn dsym [cur]) storeSt
            s2.pushStmt wrapped) st2
        match st3.stack with
        | [rootFr] =>
          some {
            name := g.name, inputs := g.inputs, outputs := g.outputs,
            states := g.states, oracles := g.oracles, body := rootFr.stmtsRev.reverse
          }
        | _ => none

/-! ### 9. Lowering `V2Prog` → `SrcMLProg` and `SrcAlgProg` (Fail-Closed!) -/

def parseV2UnOp (op : String) : Option UnOp :=
  match op with
  | "-" | "neg" => some .neg | "exp" => some .exp | "log" => some .log
  | "log1p" => some .log1p | "expm1" => some .expm1 | "sqrt" => some .sqrt
  | "rsqrt" => some .rsqrt | "abs" => some .abs | "tanh" => some .tanh
  | "sigmoid" => some .sigmoid | "softplus" => some .softplus | "logsigmoid" => some .logsigmoid
  | "erf" => some .erf | "sin" => some .sin | "cos" => some .cos
  | "floor" => some .floor | "ceil" => some .ceil | "round" => some .round
  | "trunc" => some .trunc | "stop_grad" => some .stopGrad
  | "f32" => some .toF32 | "f16" => some .toF16 | "bf16" => some .toBF16
  | "i32" => some .toI32 | "!" => some .not | "lift_lse" => some .liftLSE
  | _ => none

def parseV2BinOp (op : String) : Option BinOp :=
  match op with
  | "+" => some .add | "-" => some .sub | "*" => some .mul | "/" => some .div
  | "floordiv" => some .floorDiv | "mod" => some .mod
  | "max" => some .max | "min" => some .min | "pow" => some .pow
  | "quant_i8" => some .quantI8 | "straight_through" => some .straightThrough
  | "bit_and" => some .bitAnd | "bit_or" => some .bitOr | "bit_xor" => some .bitXor
  | "shl" => some .shl | "shr" => some .shr
  | _ => none

def parseV2CmpOp (op : String) : Option CmpOp :=
  match op with
  | "<" => some .lt | "<=" => some .le | ">" => some .gt
  | ">=" => some .ge | "==" => some .eq | "!=" => some .ne
  | _ => none

def parseV2MonoidKind (comps : List String) (vecDim : Option String) : Option MonoidKind :=
  match comps, vecDim with
  | ["Sum"], none => some .sum
  | ["Max"], none => some .max
  | ["Min"], none => some .min
  | ["OnlineLSE"], none => some .onlineLSE
  | ["OnlineLSE", "Sum"], none => some .productLSESum
  | ["OnlineSoftmax"], some vd => some (.onlineSoftmax vd)
  | ["SumVec"], some vd => some (.sumVec vd)
  | _, _ => none

def optMapList {α β : Type} (f : α → Option β) : List α → Option (List β)
  | [] => some []
  | x :: xs =>
    match f x, optMapList f xs with
    | some y, some ys => some (y :: ys)
    | _, _ => none

def optMapOptList {α β : Type} (f : α → Option β) : List (Option α) → Option (List (Option β))
  | [] => some []
  | none :: xs => (optMapOptList f xs).map (none :: ·)
  | some x :: xs =>
    match f x, optMapOptList f xs with
    | some y, some ys => some (some y :: ys)
    | _, _ => none

def optMapBinds {α β : Type} (f : α → Option β) : List (String × α) → Option (List (String × β))
  | [] => some []
  | (nm, x) :: rest =>
    match f x, optMapBinds f rest with
    | some y, some rs => some ((nm, y) :: rs)
    | _, _ => none

def findContractKDim (lShape : List String) (ax : Nat) : List (Option V2Expr) → String
  | [] => match lShape.getLast? with | some d => d | none => ""
  | none :: _ => match lShape[ax]? with | some d => d | none => ""
  | some _ :: rest => findContractKDim lShape (ax + 1) rest

mutual
def v2ExprToML (dimSyms : List String) (tensorShapes : List (String × List String)) :
    V2Expr → Option SrcMLExpr
  | .litF r => some (.lit r)
  | .litI n => some (.lit ⟨n, 1⟩)
  | .varRef nm => if listHasStr dimSyms nm then some (.dimRef nm) else some (.var nm)
  | .unop op a =>
    match parseV2UnOp op, v2ExprToML dimSyms tensorShapes a with
    | some uop, some a' => some (.unop uop a')
    | _, _ => none
  | .clamp x lo hi =>
    match v2ExprToML dimSyms tensorShapes x,
          v2ExprToML dimSyms tensorShapes lo,
          v2ExprToML dimSyms tensorShapes hi with
    | some x', some lo', some hi' => some (.binop .min (.binop .max x' lo') hi')
    | _, _, _ => none
  | .binop op l r =>
    match v2ExprToML dimSyms tensorShapes l, v2ExprToML dimSyms tensorShapes r with
    | some l', some r' =>
      match parseV2CmpOp op with
      | some cop => some (.cmp cop l' r')
      | none =>
        if op == "&&" then some (.logic .and l' r')
        else if op == "||" then some (.logic .or l' r')
        else
          match parseV2BinOp op with
          | some bop => some (.binop bop l' r')
          | none => none
    | _, _ => none
  | .mask c t fl =>
    match v2ExprToML dimSyms tensorShapes c,
          v2ExprToML dimSyms tensorShapes t,
          v2ExprToML dimSyms tensorShapes fl with
    | some c', some t', some fl' => some (.mask c' t' fl')
    | _, _, _ => none
  | .index tn ixs _ =>
    (v2ExprToMLOptList dimSyms tensorShapes ixs).map (SrcMLExpr.load tn)
  | .gather tn ixs =>
    (v2ExprToMLList dimSyms tensorShapes ixs).map (fun xs => SrcMLExpr.load tn (xs.map some))
  | .safeIdx op a bd =>
    (v2ExprToML dimSyms tensorShapes a).map (fun a' => .safeIdx op a' bd)
  | .absent => some .absent
  | .tuple els => (v2ExprToMLList dimSyms tensorShapes els).map SrcMLExpr.tuple
  | .letExpr bs r =>
    match v2ExprToMLBinds dimSyms tensorShapes bs, v2ExprToML dimSyms tensorShapes r with
    | some bs', some r' => some (.letExpr bs' r')
    | _, _ => none
  | .contract (.index ltn lIxs _) (.index rtn rIxs _) =>
    let lShape := match mapLookup tensorShapes ltn with | some s => s | none => []
    let kDim := findContractKDim lShape 0 lIxs
    match v2ExprToMLOptFilter dimSyms tensorShapes lIxs,
          v2ExprToMLOptFilter dimSyms tensorShapes rIxs with
    | some ls, some rs => some (.contract ltn ls rtn rs kDim)
    | _, _ => none
  | _ => none

def v2ExprToMLList (dimSyms : List String) (tensorShapes : List (String × List String)) :
    List V2Expr → Option (List SrcMLExpr)
  | [] => some []
  | x :: xs =>
    match v2ExprToML dimSyms tensorShapes x, v2ExprToMLList dimSyms tensorShapes xs with
    | some y, some ys => some (y :: ys)
    | _, _ => none

def v2ExprToMLOptList (dimSyms : List String) (tensorShapes : List (String × List String)) :
    List (Option V2Expr) → Option (List (Option SrcMLExpr))
  | [] => some []
  | none :: xs => (v2ExprToMLOptList dimSyms tensorShapes xs).map (none :: ·)
  | some x :: xs =>
    match v2ExprToML dimSyms tensorShapes x, v2ExprToMLOptList dimSyms tensorShapes xs with
    | some y, some ys => some (some y :: ys)
    | _, _ => none

def v2ExprToMLOptFilter (dimSyms : List String) (tensorShapes : List (String × List String)) :
    List (Option V2Expr) → Option (List SrcMLExpr)
  | [] => some []
  | none :: xs => v2ExprToMLOptFilter dimSyms tensorShapes xs
  | some x :: xs =>
    match v2ExprToML dimSyms tensorShapes x, v2ExprToMLOptFilter dimSyms tensorShapes xs with
    | some y, some ys => some (y :: ys)
    | _, _ => none

def v2ExprToMLBinds (dimSyms : List String) (tensorShapes : List (String × List String)) :
    List (String × V2Expr) → Option (List (String × SrcMLExpr))
  | [] => some []
  | (nm, x) :: rest =>
    match v2ExprToML dimSyms tensorShapes x, v2ExprToMLBinds dimSyms tensorShapes rest with
    | some y, some rs => some ((nm, y) :: rs)
    | _, _ => none
end

def mapOptV2 {α β : Type} (f : α → Option β) : List α → Option (List β)
  | [] => some []
  | x :: xs =>
    match f x, mapOptV2 f xs with
    | some y, some ys => some (y :: ys)
    | _, _ => none

def v2StmtToML (dimSyms : List String) (tensorShapes : List (String × List String)) :
    Nat → V2Stmt → Option SrcMLStmt
  | 0, _ => none
  | _ + 1, .letVal nm rhs => (v2ExprToML dimSyms tensorShapes rhs).map (SrcMLStmt.letVal nm)
  | f + 1, .tileFold tgts v bd comps vdim body res =>
    match parseV2MonoidKind comps vdim, mapOptV2 (v2StmtToML dimSyms tensorShapes f) body,
          v2ExprToML dimSyms tensorShapes res with
    | some mk, some b', some r' => some (.tileFold tgts v bd mk b' r')
    | _, _, _ => none
  | f + 1, .parLoop v bd body =>
    (mapOptV2 (v2StmtToML dimSyms tensorShapes f) body).map (SrcMLStmt.parLoop v bd)
  | _ + 1, .store tn isAt ixs rhs =>
    match v2ExprToMLList dimSyms tensorShapes ixs, v2ExprToML dimSyms tensorShapes rhs with
    | some ixs', some r' => some (.store tn isAt ixs' r')
    | _, _ => none
  | _, _ => none

def v2StmtsToML (dimSyms : List String) (tensorShapes : List (String × List String))
    (body : List V2Stmt) : Option (List SrcMLStmt) :=
  mapOptV2 (v2StmtToML dimSyms tensorShapes 12) body

/-- Authoritative raw `.gbean` v2 → `SrcMLProg` decoder (fail-closed outside verified ML subset). -/
def decodeV2ToML (g : V2Genome) : Option SrcMLProg :=
  if !g.states.isEmpty || !g.oracles.isEmpty then none
  else
    match decodeV2Raw g with
    | none => none
    | some vp =>
      let dimSyms := collectV2Dims vp.inputs vp.states vp.outputs vp.oracles
      let tensorShapes := (vp.inputs ++ vp.states ++ vp.outputs).map (fun p => (p.name, p.shape))
      match v2StmtsToML dimSyms tensorShapes vp.body with
      | none => none
      | some body =>
        some { name := vp.name, inputs := vp.inputs, outputs := vp.outputs, body := body }

-- Algorithmic lowering (`V2Prog → Option SrcAlgProg`) mirroring `_alg_expr_to_lean` / `_alg_stmt_to_lean`

inductive V2AlgKind where | kFloat | kInt | kBool | kIdx deriving DecidableEq

def inferV2AlgKind (intVars boolVars : List String) (idxVars : List (String × String))
    (dimSyms : List String) : V2Expr → V2AlgKind
  | .litI _ => .kInt
  | .litF _ => .kFloat
  | .varRef nm =>
    if (mapLookup idxVars nm).isSome then .kIdx
    else if listHasStr boolVars nm then .kBool
    else if listHasStr intVars nm || listHasStr dimSyms nm then .kInt
    else .kFloat
  | .unop op _ =>
    if op == "!" then .kBool else if op == "i32" then .kInt else .kFloat
  | .binop op l r =>
    if op == "<" || op == "<=" || op == ">" || op == ">=" || op == "==" || op == "!=" || op == "&&" || op == "||" then .kBool
    else
      let lk := inferV2AlgKind intVars boolVars idxVars dimSyms l
      let rk := inferV2AlgKind intVars boolVars idxVars dimSyms r
      if (lk == .kInt || lk == .kIdx) && (rk == .kInt || rk == .kIdx) && (op == "+" || op == "-" || op == "*") then .kInt
      else .kFloat
  | .safeIdx _ _ _ => .kIdx
  | .rand op _ _ _ _ => if op == "rand_idx" then .kIdx else .kFloat
  | .popOp op _ _ =>
    if op == "argmin" || op == "argmax" then .kIdx
    else if op == "rank_of" then .kInt
    else .kFloat
  | .letExpr _ r => inferV2AlgKind intVars boolVars idxVars dimSyms r
  | _ => .kFloat

def parseV2PopOp (op : String) : Option PopOp :=
  match op with
  | "argmin" => some .argmin | "argmax" => some .argmax | "rank_of" => some .rankOf
  | "mean" | "reduce_mean" => some .reduceMean | "reduce_sum" => some .reduceSum
  | "min" | "reduce_min" => some .reduceMin | "max" | "reduce_max" => some .reduceMax
  | _ => none

mutual
def v2ExprToAlg (intVars boolVars : List String) (idxVars : List (String × String))
    (dimSyms : List String) (expectInt expectIdx : Bool) : V2Expr → Option AlgExpr
  | .litI n => some (.litI n)
  | .litF r =>
    if expectInt || expectIdx then
      if r.denom == 1 then some (.litI r.num) else none
    else some (.litF r)
  | .varRef nm =>
    if listHasStr dimSyms nm then some (.dimRef nm)
    else if expectIdx && (mapLookup idxVars nm).isSome then some (.varIdx nm)
    else if !expectInt && (mapLookup idxVars nm).isSome && !listHasStr intVars nm then some (.varIdx nm)
    else if listHasStr boolVars nm then some (.varB nm)
    else if listHasStr intVars nm then some (.varI nm)
    else if (mapLookup idxVars nm).isSome then some (.varIdx nm)
    else some (.varF nm)
  | .unop op a =>
    if op == "!" then
      (v2ExprToAlg intVars boolVars idxVars dimSyms false false a).map AlgExpr.logicNot
    else if op == "f32" then
      (v2ExprToAlg intVars boolVars idxVars dimSyms true false a).map AlgExpr.castItoF
    else if op == "i32" then
      match a with
      | .litI n =>
        if -2147483648 ≤ n && n ≤ 2147483647 then some (.litI n) else none
      | .unop "-" (.litI n) =>
        if -2147483648 ≤ -n && -n ≤ 2147483647 then some (.litI (-n)) else none
      | _ =>
        let ak := inferV2AlgKind intVars boolVars idxVars dimSyms a
        if ak == .kInt || ak == .kIdx then
          v2ExprToAlg intVars boolVars idxVars dimSyms true false a
        else
          (v2ExprToAlg intVars boolVars idxVars dimSyms false false a).map AlgExpr.castFtoI
    else
      match parseV2UnOp op, v2ExprToAlg intVars boolVars idxVars dimSyms false false a with
      | some uop, some a' => some (.unopF uop a')
      | _, _ => none
  | .binop op l r =>
    if op == "<" && (v2ExprEq l (.litF ⟨0, 1⟩)) && (v2ExprEq r (.litF ⟨1, 1⟩)) then some (.litB true)
    else if op == "<" && (v2ExprEq l (.litF ⟨1, 1⟩)) && (v2ExprEq r (.litF ⟨0, 1⟩)) then some (.litB false)
    else
      match parseV2CmpOp op with
      | some cop =>
        match v2ExprToAlg intVars boolVars idxVars dimSyms false false l,
              v2ExprToAlg intVars boolVars idxVars dimSyms false false r with
        | some l', some r' => some (.cmpB cop l' r')
        | _, _ => none
      | none =>
        if op == "&&" then
          match v2ExprToAlg intVars boolVars idxVars dimSyms false false l,
                v2ExprToAlg intVars boolVars idxVars dimSyms false false r with
          | some l', some r' => some (.logicAnd l' r')
          | _, _ => none
        else if op == "||" then
          match v2ExprToAlg intVars boolVars idxVars dimSyms false false l,
                v2ExprToAlg intVars boolVars idxVars dimSyms false false r with
          | some l', some r' => some (.logicOr l' r')
          | _, _ => none
        else
          let lk := inferV2AlgKind intVars boolVars idxVars dimSyms l
          let rk := inferV2AlgKind intVars boolVars idxVars dimSyms r
          let rIsLit := match r with | .litF _ | .litI _ => true | _ => false
          if (expectInt || ((lk == .kInt || lk == .kIdx) && (rk == .kInt || rk == .kIdx || rIsLit))) && op == "+" then
            match v2ExprToAlg intVars boolVars idxVars dimSyms true false l,
                  v2ExprToAlg intVars boolVars idxVars dimSyms true false r with
            | some l', some r' => some (.addI l' r')
            | _, _ => none
          else
            match parseV2BinOp op,
                  v2ExprToAlg intVars boolVars idxVars dimSyms false false l,
                  v2ExprToAlg intVars boolVars idxVars dimSyms false false r with
            | some bop, some l', some r' => some (.binopF bop l' r')
            | _, _, _ => none
  | .mask c t fl =>
    match v2ExprToAlg intVars boolVars idxVars dimSyms false false c,
          v2ExprToAlg intVars boolVars idxVars dimSyms false false t,
          v2ExprToAlg intVars boolVars idxVars dimSyms false false fl with
    | some c', some t', some fl' => some (.maskF c' t' fl')
    | _, _, _ => none
  | .safeIdx op a bd =>
    (v2ExprToAlg intVars boolVars idxVars dimSyms true false a).map (fun a' => .safeIdx op a' bd)
  | .rand op sd sm sp bdOpt =>
    match v2ExprToAlg intVars boolVars idxVars dimSyms true false sd,
          v2ExprToAlg intVars boolVars idxVars dimSyms true false sm,
          v2ExprToAlg intVars boolVars idxVars dimSyms true false sp with
    | some sd', some sm', some sp' =>
      if op == "rand_u01" then some (.randF false sd' sm' sp')
      else if op == "rand_norm" then some (.randF true sd' sm' sp')
      else some (.randIdx sd' sm' sp' (bdOpt.getD "P"))
    | _, _, _ => none
  | .popOp op tn oa =>
    match parseV2PopOp op with
    | none => none
    | some pop =>
      match oa with
      | none => some (.popOp pop tn none)
      | some a =>
        (v2ExprToAlg intVars boolVars idxVars dimSyms false true a).map (fun a' => .popOp pop tn (some a'))
  | .gather tn ixs =>
    (v2ExprToAlgIdxList intVars boolVars idxVars dimSyms ixs).map (AlgExpr.gather tn)
  | .index tn ixs _ =>
    (v2ExprToAlgOptIdxList intVars boolVars idxVars dimSyms ixs).map (AlgExpr.gather tn)
  | .oracle o arg =>
    match arg with
    | .index tn ixs _ =>
      match ixs with
      | some r0 :: _ =>
        (v2ExprToAlg intVars boolVars idxVars dimSyms false true r0).map (fun r' => .oracle o tn (some r'))
      | _ => some (.oracle o tn none)
    | .varRef tn => some (.oracle o tn none)
    | _ => none
  | .letExpr bs res =>
    match v2ExprToAlgBinds idxVars dimSyms intVars boolVars bs with
    | none => none
    | some (ivF, bvF, bs') =>
      (v2ExprToAlg ivF bvF idxVars dimSyms expectInt expectIdx res).map (AlgExpr.letExpr bs')
  | _ => none

def v2ExprToAlgIdxList (intVars boolVars : List String) (idxVars : List (String × String))
    (dimSyms : List String) : List V2Expr → Option (List AlgExpr)
  | [] => some []
  | ix :: rest =>
    match v2ExprToAlg intVars boolVars idxVars dimSyms false true ix,
          v2ExprToAlgIdxList intVars boolVars idxVars dimSyms rest with
    | some ix', some rest' => some (ix' :: rest')
    | _, _ => none

def v2ExprToAlgOptIdxList (intVars boolVars : List String) (idxVars : List (String × String))
    (dimSyms : List String) : List (Option V2Expr) → Option (List AlgExpr)
  | [] => some []
  | none :: rest => v2ExprToAlgOptIdxList intVars boolVars idxVars dimSyms rest
  | some ix :: rest =>
    match v2ExprToAlg intVars boolVars idxVars dimSyms false true ix,
          v2ExprToAlgOptIdxList intVars boolVars idxVars dimSyms rest with
    | some ix', some rest' => some (ix' :: rest')
    | _, _ => none

def v2ExprToAlgBinds (idxVars : List (String × String)) (dimSyms : List String)
    (iv bv : List String) : List (String × V2Expr) →
    Option (List String × List String × List (String × DType × AlgExpr))
  | [] => some (iv, bv, [])
  | (nm, rhs) :: rest =>
    let k := inferV2AlgKind iv bv idxVars dimSyms rhs
    let (dt, exI, iv', bv') := match k with
      | .kInt => (DType.i32, true, nm :: iv, bv)
      | .kBool => (DType.bool, false, iv, nm :: bv)
      | _ => (DType.f32, false, iv, bv)
    match v2ExprToAlg iv bv idxVars dimSyms exI false rhs,
          v2ExprToAlgBinds idxVars dimSyms iv' bv' rest with
    | some r', some (ivF, bvF, rest') => some (ivF, bvF, (nm, dt, r') :: rest')
    | _, _ => none
end

def v2StmtsToAlgSeq
    (sub : List String → List String → List (String × String) → List V2Stmt → Option (List AlgStmt))
    (dimSyms outputNames : List String) (tensorShapes : List (String × List String))
    (intVars boolVars : List String) (idxVars : List (String × String)) :
    List V2Stmt → Option (List AlgStmt)
  | [] => some []
  | s :: rest =>
    match s with
    | .letVal nm (.index tn [none] _) =>
      (v2StmtsToAlgSeq sub dimSyms outputNames tensorShapes intVars boolVars idxVars rest).map
        (AlgStmt.letSlice nm tn none :: ·)
    | .letVal nm (.index tn [some r0, none] _) =>
      match v2ExprToAlg intVars boolVars idxVars dimSyms false true r0,
            v2StmtsToAlgSeq sub dimSyms outputNames tensorShapes intVars boolVars idxVars rest with
      | some r', some rest' => some (AlgStmt.letSlice nm tn (some r') :: rest')
      | _, _ => none
    | .letVal nm rhs =>
      let k := inferV2AlgKind intVars boolVars idxVars dimSyms rhs
      match v2ExprToAlg intVars boolVars idxVars dimSyms (k == .kInt) (k == .kIdx) rhs with
      | none => none
      | some rhs' =>
        match k with
        | .kIdx =>
          let bdim := match rhs with
            | .safeIdx _ _ d => d
            | .rand _ _ _ _ (some d) => d
            | .popOp _ tn _ => match mapLookup tensorShapes tn with | some (d :: _) => d | _ => "P"
            | .varRef vn => match mapLookup idxVars vn with | some d => d | none => "P"
            | _ => "P"
          let idxVars' := mapSet idxVars nm bdim
          (v2StmtsToAlgSeq sub dimSyms outputNames tensorShapes intVars boolVars idxVars' rest).map
            (AlgStmt.letIdx nm bdim rhs' :: ·)
        | .kBool =>
          (v2StmtsToAlgSeq sub dimSyms outputNames tensorShapes intVars (nm :: boolVars) idxVars rest).map
            (AlgStmt.letBool nm rhs' :: ·)
        | .kInt =>
          (v2StmtsToAlgSeq sub dimSyms outputNames tensorShapes (nm :: intVars) boolVars idxVars rest).map
            (AlgStmt.letInt nm rhs' :: ·)
        | .kFloat =>
          (v2StmtsToAlgSeq sub dimSyms outputNames tensorShapes intVars boolVars idxVars rest).map
            (AlgStmt.letFloat nm rhs' :: ·)
    | .store tn isAt ixs rhs =>
      match v2ExprToAlgIdxList intVars boolVars idxVars dimSyms ixs,
            v2ExprToAlg intVars boolVars idxVars dimSyms false false rhs,
            v2StmtsToAlgSeq sub dimSyms outputNames tensorShapes intVars boolVars idxVars rest with
      | some ixs', some rhs', some rest' =>
        some (AlgStmt.store tn (listHasStr outputNames tn) isAt ixs' rhs' :: rest')
      | _, _, _ => none
    | .ifStmt c tb eb =>
      match v2ExprToAlg intVars boolVars idxVars dimSyms false false c,
            sub intVars boolVars idxVars tb,
            sub intVars boolVars idxVars eb,
            v2StmtsToAlgSeq sub dimSyms outputNames tensorShapes intVars boolVars idxVars rest with
      | some c', some tb', some eb', some rest' =>
        some (AlgStmt.ifStmt c' tb' eb' :: rest')
      | _, _, _, _ => none
    | .forLoop vn bsym body =>
      let hasIdx := listHasStr dimSyms bsym
      let idxVarsB := if hasIdx then mapSet idxVars vn bsym else idxVars
      let idxOpt := if hasIdx then some vn else none
      match sub (vn :: intVars) boolVars idxVarsB body,
            v2StmtsToAlgSeq sub dimSyms outputNames tensorShapes intVars boolVars idxVars rest with
      | some body', some rest' =>
        some (AlgStmt.forLoop vn idxOpt bsym body' :: rest')
      | _, _ => none
    | .parLoop _ _ _ | .tileFold _ _ _ _ _ _ _ => none

def v2StmtsToAlgDepth (dimSyms outputNames : List String) (tensorShapes : List (String × List String)) :
    Nat → List String → List String → List (String × String) → List V2Stmt → Option (List AlgStmt)
  | 0, _, _, _, _ => none
  | d + 1, intVars, boolVars, idxVars, stmts =>
    v2StmtsToAlgSeq (v2StmtsToAlgDepth dimSyms outputNames tensorShapes d)
      dimSyms outputNames tensorShapes intVars boolVars idxVars stmts

def v2StmtsToAlg (dimSyms outputNames : List String) (tensorShapes : List (String × List String))
    (intVars boolVars : List String) (idxVars : List (String × String))
    (stmts : List V2Stmt) : Option (List AlgStmt) :=
  v2StmtsToAlgDepth dimSyms outputNames tensorShapes 12 intVars boolVars idxVars stmts

/-- Authoritative raw `.gbean` v2 → `SrcAlgProg` decoder (fail-closed outside verified alg subset). -/
def decodeV2ToAlg (g : V2Genome) : Option SrcAlgProg :=
  match decodeV2Raw g with
  | none => none
  | some vp =>
    let dimSyms := collectV2Dims vp.inputs vp.states vp.outputs vp.oracles
    let intVars := (vp.inputs.filter (fun p => p.shape.isEmpty && p.dtype == .i32 && !listHasStr dimSyms p.name)).map (·.name)
    let boolVars := (vp.inputs.filter (fun p => p.shape.isEmpty && p.dtype == .bool)).map (·.name)
    let tensorShapes := (vp.inputs ++ vp.states ++ vp.outputs).map (fun p => (p.name, p.shape))
    let outputNames := vp.outputs.map (·.name)
    match v2StmtsToAlg dimSyms outputNames tensorShapes intVars boolVars [] vp.body with
    | none => none
    | some body =>
      some {
        name := vp.name, inputs := vp.inputs, states := vp.states,
        outputs := vp.outputs, oracles := vp.oracles, body := body
      }

/-! ### 10. Verified Translation Validators & Soundness Theorems -/

/-- Decidable check establishing that raw `.gbean` v2 genome `g` decodes via the
    authoritative Lean v2 decoder to `src : SrcMLProg`! -/
def validateV2MLDecode (g : V2Genome) (src : SrcMLProg) : Bool :=
  match decodeV2ToML g with
  | some decoded => decoded == src
  | none => false

/-- Decidable check establishing that raw `.gbean` v2 genome `g` decodes via the
    authoritative Lean v2 decoder to `src : SrcAlgProg`! -/
def validateV2AlgDecode (g : V2Genome) (src : SrcAlgProg) : Bool :=
  match decodeV2ToAlg g with
  | some decoded => decoded == src
  | none => false

-- Lawful BEq on `SrcMLProg` (derived `BEq` on `SrcMLProg` is structural equality;
-- prove exact equality helper so `validateV2MLDecode_sound` produces `decodeV2ToML g = some src`!).
-- Note: `SrcAlgProg` already has `LawfulBEq` (`AlgExpr.beq_eq`, `AlgStmt.beq_eq`).
-- For `SrcMLProg`, we check exact structural equality directly via `srcMLExprEq` / `srcMLStmtEq`
-- so we can prove `validateV2MLDecode_sound` with ZERO `sorry`!

private theorem listAll2Eq_eq {α : Type} {eq : α → α → Bool}
    (hEq : ∀ a b, eq a b = true → a = b) :
    ∀ xs ys, listAll2Eq eq xs ys = true → xs = ys := by
  intro xs
  induction xs with
  | nil => intro ys h; cases ys <;> simp [listAll2Eq] at h; rfl
  | cons x xr ih =>
    intro ys h
    cases ys with
    | nil => simp [listAll2Eq] at h
    | cons y yr =>
      simp only [listAll2Eq, Bool.and_eq_true] at h
      rw [hEq x y h.1, ih yr h.2]

private theorem optAll2Eq_eq {α : Type} {eq : α → α → Bool}
    (hEq : ∀ a b, eq a b = true → a = b) :
    ∀ a b, optAll2Eq eq a b = true → a = b := by
  intro a b h
  cases a with
  | none => cases b <;> simp [optAll2Eq] at h; rfl
  | some x => cases b <;> simp [optAll2Eq] at h; rw [hEq x _ h]

private theorem pairAll2Eq_eq {α : Type} {eq : α → α → Bool}
    (hEq : ∀ a b, eq a b = true → a = b) :
    ∀ xs ys, pairAll2Eq eq xs ys = true → xs = ys := by
  intro xs
  induction xs with
  | nil => intro ys h; cases ys <;> simp [pairAll2Eq] at h; rfl
  | cons x xr ih =>
    rcases x with ⟨n1, e1⟩
    intro ys h
    cases ys with
    | nil => simp [pairAll2Eq] at h
    | cons y yr =>
      rcases y with ⟨n2, e2⟩
      simp only [pairAll2Eq, Bool.and_eq_true, beq_iff_eq] at h
      rcases h with ⟨⟨rfl, he⟩, hr⟩
      rw [hEq e1 e2 he, ih yr hr]

def srcMLExprEqDepth : Nat → SrcMLExpr → SrcMLExpr → Bool
  | 0, _, _ => false
  | _ + 1, .lit r1, .lit r2 => r1 == r2
  | _ + 1, .var s1, .var s2 => s1 == s2
  | _ + 1, .dimRef s1, .dimRef s2 => s1 == s2
  | d + 1, .load t1 i1, .load t2 i2 => t1 == t2 && listAll2Eq (optAll2Eq (srcMLExprEqDepth d)) i1 i2
  | d + 1, .unop o1 a1, .unop o2 a2 => o1 == o2 && srcMLExprEqDepth d a1 a2
  | d + 1, .binop o1 l1 r1, .binop o2 l2 r2 => o1 == o2 && srcMLExprEqDepth d l1 l2 && srcMLExprEqDepth d r1 r2
  | d + 1, .cmp o1 l1 r1, .cmp o2 l2 r2 => o1 == o2 && srcMLExprEqDepth d l1 l2 && srcMLExprEqDepth d r1 r2
  | d + 1, .logic o1 l1 r1, .logic o2 l2 r2 => o1 == o2 && srcMLExprEqDepth d l1 l2 && srcMLExprEqDepth d r1 r2
  | d + 1, .mask c1 t1 f1, .mask c2 t2 f2 => srcMLExprEqDepth d c1 c2 && srcMLExprEqDepth d t1 t2 && srcMLExprEqDepth d f1 f2
  | d + 1, .safeIdx o1 a1 d1, .safeIdx o2 a2 d2 => o1 == o2 && d1 == d2 && srcMLExprEqDepth d a1 a2
  | _ + 1, .absent, .absent => true
  | d + 1, .letExpr bs1 r1, .letExpr bs2 r2 => pairAll2Eq (srcMLExprEqDepth d) bs1 bs2 && srcMLExprEqDepth d r1 r2
  | d + 1, .contract lt1 li1 rt1 ri1 k1, .contract lt2 li2 rt2 ri2 k2 =>
    lt1 == lt2 && rt1 == rt2 && k1 == k2 &&
    listAll2Eq (srcMLExprEqDepth d) li1 li2 && listAll2Eq (srcMLExprEqDepth d) ri1 ri2
  | d + 1, .tuple e1, .tuple e2 => listAll2Eq (srcMLExprEqDepth d) e1 e2
  | _, _, _ => false

def srcMLExprEq (a b : SrcMLExpr) : Bool := srcMLExprEqDepth 32 a b
def srcMLExprListEq (a b : List SrcMLExpr) : Bool := listAll2Eq (srcMLExprEqDepth 32) a b

def srcMLStmtEqDepth : Nat → SrcMLStmt → SrcMLStmt → Bool
  | 0, _, _ => false
  | d + 1, .parLoop v1 b1 s1, .parLoop v2 b2 s2 =>
    v1 == v2 && b1 == b2 && listAll2Eq (srcMLStmtEqDepth d) s1 s2
  | _ + 1, .letVal n1 r1, .letVal n2 r2 => n1 == n2 && srcMLExprEq r1 r2
  | d + 1, .tileFold t1 v1 b1 m1 s1 r1, .tileFold t2 v2 b2 m2 s2 r2 =>
    t1 == t2 && v1 == v2 && b1 == b2 && m1 == m2 &&
    listAll2Eq (srcMLStmtEqDepth d) s1 s2 && srcMLExprEq r1 r2
  | _ + 1, .store t1 a1 i1 r1, .store t2 a2 i2 r2 =>
    t1 == t2 && a1 == a2 && srcMLExprListEq i1 i2 && srcMLExprEq r1 r2
  | _, _, _ => false

def srcMLStmtListEq (a b : List SrcMLStmt) : Bool :=
  listAll2Eq (srcMLStmtEqDepth 12) a b

def paramSpecListEq (a b : List ParamSpec) : Bool :=
  decide (a = b)

def srcMLProgEq (a b : SrcMLProg) : Bool :=
  a.name == b.name && paramSpecListEq a.inputs b.inputs &&
  paramSpecListEq a.outputs b.outputs && srcMLStmtListEq a.body b.body

private theorem srcMLExprEqDepth_eq :
    ∀ (d : Nat) (a b : SrcMLExpr), srcMLExprEqDepth d a b = true → a = b := by
  intro d
  induction d with
  | zero => intro _ _ h; simp [srcMLExprEqDepth] at h
  | succ k ih =>
    intro a b h
    cases a with
    | lit r1 => cases b <;> simp [srcMLExprEqDepth] at h; subst h; rfl
    | var s1 => cases b <;> simp [srcMLExprEqDepth] at h; subst h; rfl
    | dimRef s1 => cases b <;> simp [srcMLExprEqDepth] at h; subst h; rfl
    | absent => cases b <;> simp [srcMLExprEqDepth] at h; rfl
    | load t1 i1 =>
      cases b <;> simp [srcMLExprEqDepth] at h
      rcases h with ⟨ht, hi⟩; subst ht
      rw [listAll2Eq_eq (optAll2Eq_eq ih) i1 _ hi]
    | unop o1 a1 =>
      cases b <;> simp [srcMLExprEqDepth] at h
      rcases h with ⟨ho, ha⟩; subst ho
      rw [ih a1 _ ha]
    | binop o1 l1 r1 =>
      cases b <;> simp [srcMLExprEqDepth] at h
      rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
      rw [ih l1 _ hl, ih r1 _ hr]
    | cmp o1 l1 r1 =>
      cases b <;> simp [srcMLExprEqDepth] at h
      rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
      rw [ih l1 _ hl, ih r1 _ hr]
    | logic o1 l1 r1 =>
      cases b <;> simp [srcMLExprEqDepth] at h
      rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
      rw [ih l1 _ hl, ih r1 _ hr]
    | mask c1 t1 f1 =>
      cases b <;> simp [srcMLExprEqDepth] at h
      rcases h with ⟨⟨hc, ht⟩, hf⟩
      rw [ih c1 _ hc, ih t1 _ ht, ih f1 _ hf]
    | safeIdx o1 a1 d1 =>
      cases b <;> simp [srcMLExprEqDepth] at h
      rcases h with ⟨⟨ho, hd⟩, ha⟩; subst ho hd
      rw [ih a1 _ ha]
    | letExpr bs1 r1 =>
      cases b <;> simp [srcMLExprEqDepth] at h
      rcases h with ⟨hb, hr⟩
      rw [pairAll2Eq_eq ih bs1 _ hb, ih r1 _ hr]
    | contract lt1 li1 rt1 ri1 k1 =>
      cases b <;> simp [srcMLExprEqDepth] at h
      rcases h with ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩; subst h1 h2 h3
      rw [listAll2Eq_eq ih li1 _ h4, listAll2Eq_eq ih ri1 _ h5]
    | tuple e1 =>
      cases b <;> simp [srcMLExprEqDepth] at h
      rw [listAll2Eq_eq ih e1 _ h]

theorem srcMLExprEq_eq (a b : SrcMLExpr) (h : srcMLExprEq a b = true) : a = b :=
  srcMLExprEqDepth_eq 32 a b h

theorem srcMLExprListEq_eq (a b : List SrcMLExpr) (h : srcMLExprListEq a b = true) : a = b :=
  listAll2Eq_eq (srcMLExprEqDepth_eq 32) a b h

private theorem srcMLStmtEqDepth_eq :
    ∀ (d : Nat) (a b : SrcMLStmt), srcMLStmtEqDepth d a b = true → a = b := by
  intro d
  induction d with
  | zero => intro _ _ h; simp [srcMLStmtEqDepth] at h
  | succ k ih =>
    intro a b h
    cases a with
    | parLoop v1 b1 s1 =>
      cases b <;> simp [srcMLStmtEqDepth] at h
      rcases h with ⟨⟨hv, hb⟩, hs⟩; subst hv hb
      rw [listAll2Eq_eq ih s1 _ hs]
    | letVal n1 r1 =>
      cases b <;> simp [srcMLStmtEqDepth] at h
      rcases h with ⟨hn, hr⟩; subst hn
      rw [srcMLExprEq_eq r1 _ hr]
    | tileFold t1 v1 b1 m1 s1 r1 =>
      cases b <;> simp [srcMLStmtEqDepth] at h
      rcases h with ⟨⟨⟨⟨⟨ht, hv⟩, hb⟩, hm⟩, hs⟩, hr⟩; subst ht hv hb hm
      rw [listAll2Eq_eq ih s1 _ hs, srcMLExprEq_eq r1 _ hr]
    | store t1 a1 i1 r1 =>
      cases b <;> simp [srcMLStmtEqDepth] at h
      rcases h with ⟨⟨⟨ht, ha⟩, hi⟩, hr⟩; subst ht ha
      rw [srcMLExprListEq_eq i1 _ hi, srcMLExprEq_eq r1 _ hr]

theorem srcMLProgEq_eq (a b : SrcMLProg) (h : srcMLProgEq a b = true) : a = b := by
  cases a; cases b
  unfold srcMLProgEq paramSpecListEq srcMLStmtListEq at h
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩
  have hb := listAll2Eq_eq (srcMLStmtEqDepth_eq 12) _ _ h4
  subst h1 h2 h3 hb; rfl

def srcAlgStmtEqDepth : Nat → AlgStmt → AlgStmt → Bool
  | 0, _, _ => false
  | _ + 1, .letFloat n1 r1, .letFloat n2 r2 => n1 == n2 && r1 == r2
  | _ + 1, .letInt n1 r1, .letInt n2 r2 => n1 == n2 && r1 == r2
  | _ + 1, .letBool n1 r1, .letBool n2 r2 => n1 == n2 && r1 == r2
  | _ + 1, .letIdx n1 d1 r1, .letIdx n2 d2 r2 => n1 == n2 && d1 == d2 && r1 == r2
  | _ + 1, .letSlice n1 t1 r1, .letSlice n2 t2 r2 => n1 == n2 && t1 == t2 && r1 == r2
  | _ + 1, .store t1 o1 a1 i1 r1, .store t2 o2 a2 i2 r2 =>
    t1 == t2 && o1 == o2 && a1 == a2 && i1 == i2 && r1 == r2
  | d + 1, .forLoop v1 x1 b1 s1, .forLoop v2 x2 b2 s2 =>
    v1 == v2 && x1 == x2 && b1 == b2 && listAll2Eq (srcAlgStmtEqDepth d) s1 s2
  | d + 1, .ifStmt c1 t1 e1, .ifStmt c2 t2 e2 =>
    c1 == c2 && listAll2Eq (srcAlgStmtEqDepth d) t1 t2 && listAll2Eq (srcAlgStmtEqDepth d) e1 e2
  | _, _, _ => false

def srcAlgStmtListEq (a b : List AlgStmt) : Bool :=
  listAll2Eq (srcAlgStmtEqDepth 12) a b

private theorem srcAlgStmtEqDepth_eq :
    ∀ (d : Nat) (a b : AlgStmt), srcAlgStmtEqDepth d a b = true → a = b := by
  intro d
  induction d with
  | zero => intro _ _ h; simp [srcAlgStmtEqDepth] at h
  | succ k ih =>
    intro a b h
    cases a with
    | letFloat n1 r1 =>
      cases b <;> simp [srcAlgStmtEqDepth] at h; rcases h with ⟨h1, h2⟩; subst h1 h2; rfl
    | letInt n1 r1 =>
      cases b <;> simp [srcAlgStmtEqDepth] at h; rcases h with ⟨h1, h2⟩; subst h1 h2; rfl
    | letBool n1 r1 =>
      cases b <;> simp [srcAlgStmtEqDepth] at h; rcases h with ⟨h1, h2⟩; subst h1 h2; rfl
    | letIdx n1 d1 r1 =>
      cases b <;> simp [srcAlgStmtEqDepth] at h; rcases h with ⟨⟨h1, h2⟩, h3⟩; subst h1 h2 h3; rfl
    | letSlice n1 t1 r1 =>
      cases b <;> simp [srcAlgStmtEqDepth] at h; rcases h with ⟨⟨h1, h2⟩, h3⟩; subst h1 h2 h3; rfl
    | store t1 o1 a1 i1 r1 =>
      cases b <;> simp [srcAlgStmtEqDepth] at h
      rcases h with ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩; subst h1 h2 h3 h4 h5; rfl
    | forLoop v1 x1 b1 s1 =>
      cases b <;> simp [srcAlgStmtEqDepth] at h
      rcases h with ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩; subst h1 h2 h3
      rw [listAll2Eq_eq ih s1 _ h4]
    | ifStmt c1 t1 e1 =>
      cases b <;> simp [srcAlgStmtEqDepth] at h
      rcases h with ⟨⟨h1, h2⟩, h3⟩; subst h1
      rw [listAll2Eq_eq ih t1 _ h2, listAll2Eq_eq ih e1 _ h3]

def srcAlgProgEq (a b : SrcAlgProg) : Bool :=
  a.name == b.name && paramSpecListEq a.inputs b.inputs &&
  paramSpecListEq a.outputs b.outputs && paramSpecListEq a.states b.states &&
  decide (a.oracles = b.oracles) && srcAlgStmtListEq a.body b.body

theorem srcAlgProgEq_eq (a b : SrcAlgProg) (h : srcAlgProgEq a b = true) : a = b := by
  cases a; cases b
  unfold srcAlgProgEq paramSpecListEq srcAlgStmtListEq at h
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
  have hb := listAll2Eq_eq (srcAlgStmtEqDepth_eq 12) _ _ h6
  subst h1 h2 h3 h4 h5 hb; rfl

/-- Decidable check using proven-lawful structural equality on `SrcMLProg`. -/
def validateV2MLDecodeExact (g : V2Genome) (src : SrcMLProg) : Bool :=
  match decodeV2ToML g with
  | some decoded => srcMLProgEq decoded src
  | none => false

/-- Decidable check using proven-lawful structural equality on `SrcAlgProg`. -/
def validateV2AlgDecodeExact (g : V2Genome) (src : SrcAlgProg) : Bool :=
  match decodeV2ToAlg g with
  | some decoded => srcAlgProgEq decoded src
  | none => false

/-- **Soundness of raw `.gbean` v2 → `SrcMLProg` decoding**:
    If `validateV2MLDecodeExact g src = true`, then `decodeV2ToML g = some src`! -/
theorem validateV2MLDecode_sound (g : V2Genome) (src : SrcMLProg)
    (h : validateV2MLDecodeExact g src = true) :
    decodeV2ToML g = some src := by
  unfold validateV2MLDecodeExact at h
  cases hd : decodeV2ToML g with
  | none => simp [hd] at h
  | some dec =>
    simp only [hd] at h
    rw [srcMLProgEq_eq dec src h]

/-- **Soundness of raw `.gbean` v2 → `SrcAlgProg` decoding**:
    If `validateV2AlgDecodeExact g src = true`, then `decodeV2ToAlg g = some src`! -/
theorem validateV2AlgDecode_sound (g : V2Genome) (src : SrcAlgProg)
    (h : validateV2AlgDecodeExact g src = true) :
    decodeV2ToAlg g = some src := by
  unfold validateV2AlgDecodeExact at h
  cases hd : decodeV2ToAlg g with
  | none => simp [hd] at h
  | some dec =>
    simp only [hd] at h
    rw [srcAlgProgEq_eq dec src h]

end Bean.Verified
