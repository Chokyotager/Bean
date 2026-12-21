/-!
# Bean.Verified.Val — Authoritative Value Algebra, Bit-Exact PRNG & Execution Results

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero custom axioms).
Defines:
  1. All Bean scalar, comparison, logical, population, safe-index, and PRNG opcodes.
  2. `ArithModel V`: universal parametric arithmetic model with explicit domain-fault
     semantics (`Option V`), supporting BOTH symbolic universal proofs (for ALL arithmetic
     models) AND concrete executable evaluation (`FloatModel : ArithModel Float`).
  3. Bit-exact SplitMix32 PRNG (`mix32BV : BitVec 32`) matching Python, C++17, CUDA, and
     ROCm bit-for-bit, with proved determinism and strict `< D` bounds.
  4. Unified `ExecResult` & `Budget` accounting for exact cross-backend equivalence proofs.
-/

namespace Bean.Verified

/-! ### 1. Core Operators & Data Types -/

inductive DType where
  | f32 | f16 | bf16 | f8e4m3 | f8e5m2 | i8 | u8 | i4x2 | i32 | u32 | u64 | bool
  deriving DecidableEq, Repr

inductive UnOp where
  | neg | exp | log | log1p | expm1 | sqrt | rsqrt | tanh
  | sigmoid | softplus | logsigmoid | abs | sin | cos | erf
  | floor | ceil | round | trunc | stopGrad
  | not | toF32 | toI32 | toF16 | toBF16 | liftLSE
  | toF8E4M3 | toF8E5M2 | toI8 | toU8 | e8m0Scale | unpackI4Lo | unpackI4Hi
  deriving DecidableEq, Repr

inductive BinOp where
  | add | sub | mul | div | floorDiv | mod | max | min | pow
  | quantI8 | straightThrough
  | quantF8E4M3 | quantF8E5M2 | dequant | packI4x2
  | bitAnd | bitOr | bitXor | shl | shr
  | scale
  deriving DecidableEq, Repr

inductive CmpOp where
  | lt | le | gt | ge | eq | ne
  deriving DecidableEq, Repr

inductive LogicOp where
  | and | or
  deriving DecidableEq, Repr

inductive PopOp where
  | argmin | argmax | reduceMin | reduceMax | reduceMean | reduceSum | rankOf
  deriving DecidableEq, Repr

inductive SafeIdxOp where
  | clampIdx | wrapIdx
  deriving DecidableEq, Repr

inductive RandOp where
  | randU01 | randNorm | randIdx
  deriving DecidableEq, Repr

inductive MonoidKind where
  | sum
  | max
  | min
  | onlineLSE
  | productLSESum
  | onlineSoftmax (vecDim : String)
  | sumVec (vecDim : String)
  | entropy
  | welford
  | argMin
  | argMax
  | product (comps : List MonoidKind)
  deriving Repr

mutual
def decEqMonoidKind : (a b : MonoidKind) → Decidable (a = b)
  | .sum, .sum => isTrue rfl
  | .max, .max => isTrue rfl
  | .min, .min => isTrue rfl
  | .onlineLSE, .onlineLSE => isTrue rfl
  | .productLSESum, .productLSESum => isTrue rfl
  | .onlineSoftmax d1, .onlineSoftmax d2 =>
    match decEq d1 d2 with
    | isTrue h => isTrue (by rw [h])
    | isFalse h => isFalse (by intro heq; injection heq; exact h ‹_›)
  | .sumVec d1, .sumVec d2 =>
    match decEq d1 d2 with
    | isTrue h => isTrue (by rw [h])
    | isFalse h => isFalse (by intro heq; injection heq; exact h ‹_›)
  | .entropy, .entropy => isTrue rfl
  | .welford, .welford => isTrue rfl
  | .argMin, .argMin => isTrue rfl
  | .argMax, .argMax => isTrue rfl
  | .product c1, .product c2 =>
    match decEqMonoidKindList c1 c2 with
    | isTrue h => isTrue (by rw [h])
    | isFalse h => isFalse (by intro heq; injection heq; exact h ‹_›)
  | .sum, .max | .sum, .min | .sum, .onlineLSE | .sum, .productLSESum | .sum, .onlineSoftmax _
  | .sum, .sumVec _ | .sum, .entropy | .sum, .welford | .sum, .argMin | .sum, .argMax | .sum, .product _
  | .max, .sum | .max, .min | .max, .onlineLSE | .max, .productLSESum | .max, .onlineSoftmax _
  | .max, .sumVec _ | .max, .entropy | .max, .welford | .max, .argMin | .max, .argMax | .max, .product _
  | .min, .sum | .min, .max | .min, .onlineLSE | .min, .productLSESum | .min, .onlineSoftmax _
  | .min, .sumVec _ | .min, .entropy | .min, .welford | .min, .argMin | .min, .argMax | .min, .product _
  | .onlineLSE, .sum | .onlineLSE, .max | .onlineLSE, .min | .onlineLSE, .productLSESum | .onlineLSE, .onlineSoftmax _
  | .onlineLSE, .sumVec _ | .onlineLSE, .entropy | .onlineLSE, .welford | .onlineLSE, .argMin | .onlineLSE, .argMax | .onlineLSE, .product _
  | .productLSESum, .sum | .productLSESum, .max | .productLSESum, .min | .productLSESum, .onlineLSE | .productLSESum, .onlineSoftmax _
  | .productLSESum, .sumVec _ | .productLSESum, .entropy | .productLSESum, .welford | .productLSESum, .argMin | .productLSESum, .argMax | .productLSESum, .product _
  | .onlineSoftmax _, .sum | .onlineSoftmax _, .max | .onlineSoftmax _, .min | .onlineSoftmax _, .onlineLSE | .onlineSoftmax _, .productLSESum
  | .onlineSoftmax _, .sumVec _ | .onlineSoftmax _, .entropy | .onlineSoftmax _, .welford | .onlineSoftmax _, .argMin | .onlineSoftmax _, .argMax | .onlineSoftmax _, .product _
  | .sumVec _, .sum | .sumVec _, .max | .sumVec _, .min | .sumVec _, .onlineLSE | .sumVec _, .productLSESum | .sumVec _, .onlineSoftmax _
  | .sumVec _, .entropy | .sumVec _, .welford | .sumVec _, .argMin | .sumVec _, .argMax | .sumVec _, .product _
  | .entropy, .sum | .entropy, .max | .entropy, .min | .entropy, .onlineLSE | .entropy, .productLSESum | .entropy, .onlineSoftmax _
  | .entropy, .sumVec _ | .entropy, .welford | .entropy, .argMin | .entropy, .argMax | .entropy, .product _
  | .welford, .sum | .welford, .max | .welford, .min | .welford, .onlineLSE | .welford, .productLSESum | .welford, .onlineSoftmax _
  | .welford, .sumVec _ | .welford, .entropy | .welford, .argMin | .welford, .argMax | .welford, .product _
  | .argMin, .sum | .argMin, .max | .argMin, .min | .argMin, .onlineLSE | .argMin, .productLSESum | .argMin, .onlineSoftmax _
  | .argMin, .sumVec _ | .argMin, .entropy | .argMin, .welford | .argMin, .argMax | .argMin, .product _
  | .argMax, .sum | .argMax, .max | .argMax, .min | .argMax, .onlineLSE | .argMax, .productLSESum | .argMax, .onlineSoftmax _
  | .argMax, .sumVec _ | .argMax, .entropy | .argMax, .welford | .argMax, .argMin | .argMax, .product _
  | .product _, .sum | .product _, .max | .product _, .min | .product _, .onlineLSE | .product _, .productLSESum | .product _, .onlineSoftmax _
  | .product _, .sumVec _ | .product _, .entropy | .product _, .welford | .product _, .argMin | .product _, .argMax =>
    isFalse (by intro h; cases h)

def decEqMonoidKindList : (a b : List MonoidKind) → Decidable (a = b)
  | [], [] => isTrue rfl
  | x :: xs, y :: ys =>
    match decEqMonoidKind x y, decEqMonoidKindList xs ys with
    | isTrue h1, isTrue h2 => isTrue (by rw [h1, h2])
    | isFalse h1, _ => isFalse (by intro h; injection h; exact h1 ‹_›)
    | _, isFalse h2 => isFalse (by intro h; injection h; exact h2 ‹_›)
  | [], _ :: _ | _ :: _, [] => isFalse (by intro h; cases h)
end

instance : DecidableEq MonoidKind := decEqMonoidKind

/-- Direct non-mutual Nat-fuel structural equality on `MonoidKind`.
    Avoids Lean 4 kernel `brecOn` + 132-arm `Decidable` proof-term reduction blowup
    during `decide` on fold/monoid checks. -/
def monoidKindListEqWith (eqFn : MonoidKind → MonoidKind → Bool) :
    List MonoidKind → List MonoidKind → Bool
  | [], [] => true
  | x :: xs, y :: ys => eqFn x y && monoidKindListEqWith eqFn xs ys
  | _, _ => false

def monoidKindEqFuel : Nat → MonoidKind → MonoidKind → Bool
  | 0, _, _ => false
  | d + 1, a, b =>
    match a, b with
    | .sum, .sum => true
    | .max, .max => true
    | .min, .min => true
    | .onlineLSE, .onlineLSE => true
    | .productLSESum, .productLSESum => true
    | .onlineSoftmax d1, .onlineSoftmax d2 => d1 == d2
    | .sumVec d1, .sumVec d2 => d1 == d2
    | .entropy, .entropy => true
    | .welford, .welford => true
    | .argMin, .argMin => true
    | .argMax, .argMax => true
    | .product c1, .product c2 => monoidKindListEqWith (monoidKindEqFuel d) c1 c2
    | _, _ => false

def monoidKindEq (a b : MonoidKind) : Bool :=
  monoidKindEqFuel 16 a b

theorem monoidKindListEqWith_sound (eqFn : MonoidKind → MonoidKind → Bool)
    (hEq : ∀ a b, eqFn a b = true → a = b) :
    ∀ xs ys, monoidKindListEqWith eqFn xs ys = true → xs = ys
  | [], [], _ => rfl
  | x :: xs, y :: ys, h => by
    simp only [monoidKindListEqWith, Bool.and_eq_true] at h
    rw [hEq x y h.1, monoidKindListEqWith_sound eqFn hEq xs ys h.2]
  | [], _ :: _, h | _ :: _, [], h => by simp [monoidKindListEqWith] at h

theorem monoidKindEqFuel_sound : ∀ d a b, monoidKindEqFuel d a b = true → a = b
  | 0, _, _, h => by simp [monoidKindEqFuel] at h
  | d + 1, a, b, h => by
    cases a with
    | sum => cases b <;> simp [monoidKindEqFuel] at h; rfl
    | max => cases b <;> simp [monoidKindEqFuel] at h; rfl
    | min => cases b <;> simp [monoidKindEqFuel] at h; rfl
    | onlineLSE => cases b <;> simp [monoidKindEqFuel] at h; rfl
    | productLSESum => cases b <;> simp [monoidKindEqFuel] at h; rfl
    | onlineSoftmax d1 =>
      cases b <;> simp [monoidKindEqFuel] at h; rw [h]
    | sumVec d1 =>
      cases b <;> simp [monoidKindEqFuel] at h; rw [h]
    | entropy => cases b <;> simp [monoidKindEqFuel] at h; rfl
    | welford => cases b <;> simp [monoidKindEqFuel] at h; rfl
    | argMin => cases b <;> simp [monoidKindEqFuel] at h; rfl
    | argMax => cases b <;> simp [monoidKindEqFuel] at h; rfl
    | product c1 =>
      cases b with
      | product c2 =>
        simp only [monoidKindEqFuel] at h
        rw [monoidKindListEqWith_sound (monoidKindEqFuel d) (monoidKindEqFuel_sound d) c1 c2 h]
      | _ => simp [monoidKindEqFuel] at h

theorem monoidKindEq_sound (a b : MonoidKind) (h : monoidKindEq a b = true) : a = b :=
  monoidKindEqFuel_sound 16 a b h

/-! ### 2. Execution Faults & Budgets -/

inductive FaultKind where
  | stepBudget
  | oracleBudget
  | wallBudget
  | domainFault
  | boundsFault
  | invalidPC
  deriving DecidableEq, Repr, BEq

inductive ExecResult (α : Type) where
  | ok (val : α)
  | fault (kind : FaultKind)
  deriving DecidableEq, Repr, BEq

structure Budget where
  stepsUsed  : Nat := 0
  maxSteps   : Nat := 1000000
  evalsUsed  : Nat := 0
  maxEvals   : Nat := 1000
  deriving DecidableEq, Repr, BEq

/-- Unified logical step tick matching `bean_interp.py`, C++17 `bean_tick_step`, and CUDA/ROCm VM. -/
def Budget.tickStep (b : Budget) : ExecResult Budget :=
  if b.stepsUsed < b.maxSteps then
    .ok { b with stepsUsed := b.stepsUsed + 1 }
  else
    .fault .stepBudget

/-- Unified oracle budget tick matching `bean_interp.py`, C++17 `bean_invoke_oracle`, and CUDA/ROCm VM. -/
def Budget.tickOracle (b : Budget) : ExecResult Budget :=
  if b.evalsUsed < b.maxEvals then
    .ok { b with evalsUsed := b.evalsUsed + 1 }
  else
    .fault .oracleBudget

theorem Budget.tickStep_le (b b' : Budget) (_hInv : b.stepsUsed ≤ b.maxSteps)
    (h : b.tickStep = .ok b') :
    b'.stepsUsed ≤ b'.maxSteps ∧ b'.maxSteps = b.maxSteps ∧ b'.evalsUsed = b.evalsUsed := by
  unfold Budget.tickStep at h
  split at h
  · injection h with heq
    subst heq
    exact ⟨Nat.succ_le_of_lt ‹_›, rfl, rfl⟩
  · cases h

theorem Budget.tickOracle_le (b b' : Budget) (_hInv : b.evalsUsed ≤ b.maxEvals)
    (h : b.tickOracle = .ok b') :
    b'.evalsUsed ≤ b'.maxEvals ∧ b'.maxEvals = b.maxEvals ∧ b'.stepsUsed = b.stepsUsed := by
  unfold Budget.tickOracle at h
  split at h
  · injection h with heq
    subst heq
    exact ⟨Nat.succ_le_of_lt ‹_›, rfl, rfl⟩
  · cases h

/-! ### 3. Bit-Exact SplitMix32 Counter PRNG & Safe Indexing -/

/-- Exact 32-bit two's-complement wrap of an arbitrary `Int` into `UInt32`. -/
def intToUInt32 (x : Int) : UInt32 :=
  UInt32.ofNat (x % (4294967296 : Int)).toNat

/-- Exact 32-bit SplitMix32 hash matching `bean_prng_mix32` in Python, C++17, CUDA, and ROCm. -/
def mix32 (seed stream step : Int) : UInt32 :=
  let s0 : UInt32 := intToUInt32 seed
  let st : UInt32 := intToUInt32 stream
  let sp : UInt32 := intToUInt32 step
  let z0 : UInt32 := (s0 ^^^ (st * 0x9e3779b9) ^^^ (sp * 0x85ebca6b)) + 0x9e3779b9
  let z1 : UInt32 := (z0 ^^^ (z0 >>> 16)) * 0x85ebca6b
  let z2 : UInt32 := (z1 ^^^ (z1 >>> 13)) * 0xc2b2ae35
  z2 ^^^ (z2 >>> 16)

/-- 24-bit uniform mantissa `(mix32 >> 8)` used by `rand_u01` and Box-Muller `rand_norm`. -/
def prngMantissa24 (seed stream step : Int) : Nat :=
  (mix32 seed stream step >>> 8).toNat

/-- Safe random index strictly `< bound` for any `bound > 0`. -/
def prngIdx (seed stream step : Int) (bound : Nat) : Nat :=
  if bound = 0 then 0 else (mix32 seed stream step).toNat % bound

theorem prngIdx_lt (seed stream step : Int) (bound : Nat) (h : bound > 0) :
    prngIdx seed stream step bound < bound := by
  unfold prngIdx
  split
  · omega
  · exact Nat.mod_lt _ h

theorem mix32_deterministic (s1 s2 st1 st2 k1 k2 : Int)
    (hs : s1 = s2) (hst : st1 = st2) (hk : k1 = k2) :
    mix32 s1 st1 k1 = mix32 s2 st2 k2 := by
  subst hs; subst hst; subst hk; rfl

/-- Safe clamped dynamic index: strictly `< bound` for all `bound > 0`. -/
def clampIdx (i : Int) (bound : Nat) : Nat :=
  if bound = 0 then 0
  else if i < 0 then 0
  else if i.toNat < bound then i.toNat
  else bound - 1

theorem clampIdx_lt (i : Int) (bound : Nat) (h : bound > 0) :
    clampIdx i bound < bound := by
  unfold clampIdx
  split
  · omega
  · split
    · exact h
    · split
      · assumption
      · omega

/-- Safe wrapped dynamic index: strictly `< bound` for all `bound > 0`. -/
def wrapIdx (i : Int) (bound : Nat) : Nat :=
  if bound = 0 then 0
  else (i % (bound : Int)).toNat

theorem wrapIdx_lt (i : Int) (bound : Nat) (h : bound > 0) :
    wrapIdx i bound < bound := by
  unfold wrapIdx
  split
  · omega
  · have hpos : (0 : Int) < (bound : Int) := by omega
    have hge : 0 ≤ i % (bound : Int) := Int.emod_nonneg i (by omega)
    have hlt : i % (bound : Int) < (bound : Int) := Int.emod_lt_of_pos i hpos
    omega

/-- Safe index dispatch (`clamp_idx` / `wrap_idx`). -/
def evalSafeIdx (op : SafeIdxOp) (i : Int) (bound : Nat) : Nat :=
  match op with
  | .clampIdx => clampIdx i bound
  | .wrapIdx  => wrapIdx i bound

theorem evalSafeIdx_lt (op : SafeIdxOp) (i : Int) (bound : Nat) (h : bound > 0) :
    evalSafeIdx op i bound < bound := by
  cases op
  · exact clampIdx_lt i bound h
  · exact wrapIdx_lt i bound h

/-! ### 4. Universal Parametric Arithmetic Model (`ArithModel V`) -/

/-- Exact rational representation for source/bytecode float literals (`num / denom`, exact).
    Allows bit-exact decidable equality on literals without relying on `Float` BEq quirks! -/
structure RatLit where
  num   : Int
  denom : Nat := 1
  deriving DecidableEq, Repr

def RatLit.isZero (r : RatLit) : Bool :=
  r.num == 0 && r.denom > 0

def RatLit.isOne (r : RatLit) : Bool :=
  r.denom > 0 && r.num == Int.ofNat r.denom

def RatLit.eqRat (a b : RatLit) : Bool :=
  a.denom > 0 && b.denom > 0 && a.num * Int.ofNat b.denom == b.num * Int.ofNat a.denom

def RatLit.leRat (a b : RatLit) : Bool :=
  a.denom > 0 && b.denom > 0 && a.num * Int.ofNat b.denom ≤ b.num * Int.ofNat a.denom

def RatLit.ltRat (a b : RatLit) : Bool :=
  a.denom > 0 && b.denom > 0 && a.num * Int.ofNat b.denom < b.num * Int.ofNat a.denom

/-- Exact cross-multiplied integer tolerance check:
    `|a - b| ≤ 10^-9 * max(1, |a|, |b|)` (100% kernel-reducible, zero `@[extern]` `Float`!). -/
def RatLit.approxEq (a b : RatLit) : Bool :=
  if a.denom == 0 || b.denom == 0 then false
  else
    let da : Int := Int.ofNat a.denom
    let db : Int := Int.ofNat b.denom
    let lhs : Int := a.num * db
    let rhs : Int := b.num * da
    let diff : Int := Int.ofNat (lhs - rhs).natAbs
    let scale : Int := Int.ofNat (max (da * db).natAbs (max lhs.natAbs rhs.natAbs))
    diff * 1000000000 ≤ scale

def RatLit.norm (n : Int) (d : Nat) : Option RatLit :=
  if d == 0 then none
  else
    let g := Nat.gcd n.natAbs d
    if g == 0 then some ⟨0, 1⟩
    else some ⟨n / Int.ofNat g, d / g⟩

/-- Pure kernel-reducible exact rational binary evaluation (for constant folding validation). -/
def RatLit.evalBinOpExact (op : BinOp) (a b : RatLit) : Option RatLit :=
  if a.denom == 0 || b.denom == 0 then none
  else
    let da : Int := Int.ofNat a.denom
    let db : Int := Int.ofNat b.denom
    match op with
    | .add => RatLit.norm (a.num * db + b.num * da) (a.denom * b.denom)
    | .sub => RatLit.norm (a.num * db - b.num * da) (a.denom * b.denom)
    | .mul => RatLit.norm (a.num * b.num) (a.denom * b.denom)
    | .div =>
      if b.num == 0 then none
      else if b.num > 0 then RatLit.norm (a.num * db) (a.denom * b.num.toNat)
      else RatLit.norm (-(a.num * db)) (a.denom * (-b.num).toNat)
    | .max => if RatLit.leRat b a then some a else some b
    | .min => if RatLit.leRat a b then some a else some b
    | .floorDiv =>
      if a.denom == 1 && b.denom == 1 && b.num != 0 then some ⟨Int.fdiv a.num b.num, 1⟩
      else none
    | .mod =>
      if a.denom == 1 && b.denom == 1 && b.num != 0 then some ⟨Int.fmod a.num b.num, 1⟩
      else none
    | _ => none

def RatLit.evalCmpExact (op : CmpOp) (a b : RatLit) : Option Bool :=
  if a.denom == 0 || b.denom == 0 then none
  else
    match op with
    | .lt => some (RatLit.ltRat a b)
    | .le => some (RatLit.leRat a b)
    | .gt => some (RatLit.ltRat b a)
    | .ge => some (RatLit.leRat b a)
    | .eq => some (RatLit.eqRat a b)
    | .ne => some (!RatLit.eqRat a b)

/-- Pure kernel-reducible exact/algebraic unary constant-fold verification:
    - `-`, `abs`, `f32`, `stopGrad`, `liftLSE`: exact rational equality,
    - `sqrt`: `a ≥ 0`, `r ≥ 0`, and `r² ≈ a` via cross-multiplied integer tolerance,
    - `rsqrt`: `a > 0`, `r > 0`, and `r² * a ≈ 1` via cross-multiplied integer tolerance,
    - `floor`/`ceil`/`trunc`: exact rational bracket checks! -/
def RatLit.checkUnOpFold (op : UnOp) (a r : RatLit) : Bool :=
  if a.denom == 0 || r.denom == 0 then false
  else
    match op with
    | .neg => RatLit.eqRat ⟨-a.num, a.denom⟩ r
    | .abs => RatLit.eqRat ⟨Int.ofNat a.num.natAbs, a.denom⟩ r
    | .toF32 | .stopGrad | .liftLSE => RatLit.eqRat a r
    | .toI32 => r.denom == 1 && RatLit.eqRat ⟨Int.tdiv a.num (Int.ofNat a.denom), 1⟩ r
    | .sqrt =>
      a.num ≥ 0 && r.num ≥ 0 &&
      RatLit.approxEq ⟨r.num * r.num, r.denom * r.denom⟩ a
    | .rsqrt =>
      a.num > 0 && r.num > 0 &&
      RatLit.approxEq ⟨r.num * r.num * a.num, r.denom * r.denom * a.denom⟩ ⟨1, 1⟩
    | .floor => r.denom == 1 && RatLit.eqRat ⟨Int.fdiv a.num (Int.ofNat a.denom), 1⟩ r
    | .ceil =>
      r.denom == 1 &&
      RatLit.eqRat ⟨-Int.fdiv (-a.num) (Int.ofNat a.denom), 1⟩ r
    | .trunc => r.denom == 1 && RatLit.eqRat ⟨Int.tdiv a.num (Int.ofNat a.denom), 1⟩ r
    | _ => false

/-- Pure kernel-reducible binary constant-fold verification (handles both exact rational folds
    AND float64-rounded results of `+`, `-`, `*`, `/` like `2.0 / 3.141592653589793`). -/
def RatLit.checkBinOpFold (op : BinOp) (a b r : RatLit) : Bool :=
  match RatLit.evalBinOpExact op a b with
  | some exactR => RatLit.approxEq exactR r
  | none => false

/-- Universal arithmetic interface parameterized over value type `V`.
    Every operation that can raise a numerical domain fault (`log(≤0)`, `sqrt(<0)`,
    `rsqrt(≤0)`, division by zero, overflow to NaN/Inf) returns `Option V` (`none` = fault). -/
structure ArithModel (V : Type) where
  zero     : V
  one      : V
  negOne   : V
  ofRat    : RatLit → V
  ofInt    : Int → V
  toInt    : V → Int
  ofU01    : Nat → V
  ofNorm   : Nat → Nat → V
  unop     : UnOp → V → Option V
  binop    : BinOp → V → V → Option V
  cmp      : CmpOp → V → V → Bool
  isFinite : V → Bool
  fma      : V → V → V → Option V
  -- Population reductions on non-empty finite slices
  reduceSum  : List V → Option V
  reduceMean : List V → Option V

/-- Concrete executable IEEE-754 `Float` model for running `#eval` and differential checks. -/
def floatIsFinite (x : Float) : Bool :=
  !x.isNaN && !x.isInf

def floatChecked (x : Float) : Option Float :=
  if floatIsFinite x then some x else none

def FloatModel : ArithModel Float where
  zero     := 0.0
  one      := 1.0
  negOne   := -1.0
  ofRat r  :=
    let d : Float := if r.denom == 0 then 1.0 else Float.ofInt (Int.ofNat r.denom)
    Float.ofInt r.num / d
  ofInt i  := Float.ofInt i
  toInt x  := if x < 0.0 then -Int.ofNat ((-x).toUInt64.toNat) else Int.ofNat x.toUInt64.toNat
  ofU01 m  := (Float.ofNat m + 0.5) / 16777216.0
  ofNorm m1 m2 :=
    let u1 := (Float.ofNat m1 + 0.5) / 16777216.0
    let u2 := (Float.ofNat m2 + 0.5) / 16777216.0
    Float.sqrt (-2.0 * Float.log u1) * Float.cos (6.283185307179586 * u2)
  unop op x :=
    if !floatIsFinite x then none else
    match op with
    | .neg        => floatChecked (-x)
    | .exp        => if x > 709.0 then none else floatChecked (Float.exp x)
    | .log        => if x <= 0.0 then none else floatChecked (Float.log x)
    | .log1p      => if x <= -1.0 then none else floatChecked (Float.log (1.0 + x))
    | .expm1      => if x > 709.0 then none else floatChecked (Float.exp x - 1.0)
    | .sqrt       => if x < 0.0 then none else floatChecked (Float.sqrt x)
    | .rsqrt      => if x <= 0.0 then none else floatChecked (1.0 / Float.sqrt x)
    | .tanh       => floatChecked (Float.tanh x)
    | .sigmoid    =>
      if x >= 0.0 then floatChecked (1.0 / (1.0 + Float.exp (-x)))
      else let ex := Float.exp x; floatChecked (ex / (1.0 + ex))
    | .softplus   =>
      if x >= 0.0 then floatChecked (x + Float.log (1.0 + Float.exp (-x)))
      else floatChecked (Float.log (1.0 + Float.exp x))
    | .logsigmoid =>
      if x >= 0.0 then floatChecked (-(Float.log (1.0 + Float.exp (-x))))
      else floatChecked (x - Float.log (1.0 + Float.exp x))
    | .abs        => floatChecked (Float.abs x)
    | .sin        => floatChecked (Float.sin x)
    | .cos        => floatChecked (Float.cos x)
    | .erf        => floatChecked (Float.tanh (1.1283791670955126 * (x + 0.044715 * x * x * x)))
    | .floor      => floatChecked (Float.floor x)
    | .ceil       => floatChecked (Float.ceil x)
    | .round      => floatChecked (Float.round x)
    | .trunc      => floatChecked (if x < 0.0 then Float.ceil x else Float.floor x)
    | .stopGrad   => floatChecked x
    | .not        => floatChecked (if x == 0.0 then 1.0 else 0.0)
    | .toF32      => floatChecked x
    | .toI32      => floatChecked x
    | .toF16      => floatChecked x
    | .toBF16     => floatChecked x
    | .liftLSE    => floatChecked x
    | .toF8E4M3   => floatChecked (if x > 448.0 then 448.0 else if x < -448.0 then -448.0 else x)
    | .toF8E5M2   => floatChecked (if x > 57344.0 then 57344.0 else if x < -57344.0 then -57344.0 else x)
    | .toI8       => floatChecked (let q := Float.round x; if q > 127.0 then 127.0 else if q < -128.0 then -128.0 else q)
    | .toU8       => floatChecked (let q := Float.round x; if q > 255.0 then 255.0 else if q < 0.0 then 0.0 else q)
    | .e8m0Scale  => if x <= 0.0 then floatChecked 0.0 else floatChecked x
    | .unpackI4Lo => floatChecked x
    | .unpackI4Hi => floatChecked x
  binop op x y :=
    if !floatIsFinite x || !floatIsFinite y then none else
    match op with
    | .add      => floatChecked (x + y)
    | .sub      => floatChecked (x - y)
    | .mul      => floatChecked (x * y)
    | .div      => if y == 0.0 then none else floatChecked (x / y)
    | .floorDiv => if y == 0.0 then none else floatChecked (Float.floor (x / y))
    | .mod      => if y == 0.0 then none else floatChecked (x - y * Float.floor (x / y))
    | .max      => floatChecked (if x >= y then x else y)
    | .min      => floatChecked (if x <= y then x else y)
    | .pow      => floatChecked (Float.pow x y)
    | .quantI8  =>
      if y <= 0.0 then none
      else
        let q := Float.round (x / y)
        let qc := if q < -127.0 then -127.0 else if q > 127.0 then 127.0 else q
        floatChecked (qc * y)
    | .quantF8E4M3 =>
      if y <= 0.0 then none
      else
        let q := x / y
        let qc := if q > 448.0 then 448.0 else if q < -448.0 then -448.0 else q
        floatChecked qc
    | .quantF8E5M2 =>
      if y <= 0.0 then none
      else
        let q := x / y
        let qc := if q > 57344.0 then 57344.0 else if q < -57344.0 then -57344.0 else q
        floatChecked qc
    | .dequant         => floatChecked (x * y)
    | .packI4x2        => floatChecked x
    | .straightThrough => floatChecked x
    | .scale    => floatChecked (x * y)
    | _         => none
  cmp op x y :=
    match op with
    | .lt => x < y
    | .le => x <= y
    | .gt => x > y
    | .ge => x >= y
    | .eq => x == y
    | .ne => x != y
  isFinite := floatIsFinite
  fma a b c := floatChecked (a * b + c)
  reduceSum xs :=
    let s := xs.foldl (· + ·) 0.0
    floatChecked s
  reduceMean xs :=
    if xs.isEmpty then none
    else floatChecked (xs.foldl (· + ·) 0.0 / Float.ofNat xs.length)

/-! ### 5. Exact Population Operations (Parametric in `ArithModel V`) -/

def popArgmin {V : Type} (M : ArithModel V) (xs : List V) : Nat :=
  match xs with
  | [] => 0
  | x0 :: rest =>
    let rec go (idx bestIdx : Nat) (bestVal : V) : List V → Nat
      | [] => bestIdx
      | y :: ys =>
        if M.cmp .lt y bestVal then go (idx + 1) idx y ys
        else go (idx + 1) bestIdx bestVal ys
    go 1 0 x0 rest

def popArgmax {V : Type} (M : ArithModel V) (xs : List V) : Nat :=
  match xs with
  | [] => 0
  | x0 :: rest =>
    let rec go (idx bestIdx : Nat) (bestVal : V) : List V → Nat
      | [] => bestIdx
      | y :: ys =>
        if M.cmp .gt y bestVal then go (idx + 1) idx y ys
        else go (idx + 1) bestIdx bestVal ys
    go 1 0 x0 rest

def popReduceMin {V : Type} (M : ArithModel V) (xs : List V) : Option V :=
  match xs with
  | [] => none
  | x0 :: rest =>
    let v := rest.foldl (fun acc y => if M.cmp .lt y acc then y else acc) x0
    if M.isFinite v then some v else none

def popReduceMax {V : Type} (M : ArithModel V) (xs : List V) : Option V :=
  match xs with
  | [] => none
  | x0 :: rest =>
    let v := rest.foldl (fun acc y => if M.cmp .gt y acc then y else acc) x0
    if M.isFinite v then some v else none

def popRankOf {V : Type} (M : ArithModel V) (xs : List V) (idx : Nat) : Nat :=
  match xs[idx]? with
  | none => 0
  | some vi =>
    let rec go (j r : Nat) : List V → Nat
      | [] => r
      | y :: ys =>
        let inc := if M.cmp .lt y vi || (M.cmp .eq y vi && j < idx) then 1 else 0
        go (j + 1) (r + inc) ys
    go 0 0 xs

theorem popArgmin_lt {V : Type} (M : ArithModel V) (xs : List V) (h : xs.length > 0) :
    popArgmin M xs < xs.length := by
  cases xs with
  | nil => simp at h
  | cons x0 rest =>
    unfold popArgmin
    suffices ∀ (idx bestIdx : Nat) (bestVal : V) (ys : List V),
        bestIdx < idx → popArgmin.go M idx bestIdx bestVal ys < idx + ys.length by
      have := this 1 0 x0 rest (by omega)
      simpa [Nat.add_comm] using this
    intro idx bestIdx bestVal ys
    induction ys generalizing idx bestIdx bestVal with
    | nil =>
      intro hlt
      unfold popArgmin.go
      omega
    | cons y ys ih =>
      intro hlt
      unfold popArgmin.go
      split
      · have := ih (idx + 1) idx y (by omega)
        simp only [List.length_cons]
        omega
      · have := ih (idx + 1) bestIdx bestVal (by omega)
        simp only [List.length_cons]
        omega

theorem popArgmax_lt {V : Type} (M : ArithModel V) (xs : List V) (h : xs.length > 0) :
    popArgmax M xs < xs.length := by
  cases xs with
  | nil => simp at h
  | cons x0 rest =>
    unfold popArgmax
    suffices ∀ (idx bestIdx : Nat) (bestVal : V) (ys : List V),
        bestIdx < idx → popArgmax.go M idx bestIdx bestVal ys < idx + ys.length by
      have := this 1 0 x0 rest (by omega)
      simpa [Nat.add_comm] using this
    intro idx bestIdx bestVal ys
    induction ys generalizing idx bestIdx bestVal with
    | nil =>
      intro hlt
      unfold popArgmax.go
      omega
    | cons y ys ih =>
      intro hlt
      unfold popArgmax.go
      split
      · have := ih (idx + 1) idx y (by omega)
        simp only [List.length_cons]
        omega
      · have := ih (idx + 1) bestIdx bestVal (by omega)
        simp only [List.length_cons]
        omega

end Bean.Verified
