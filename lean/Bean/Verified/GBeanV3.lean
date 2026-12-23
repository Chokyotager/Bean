import Bean.Verified.CuTeLayout

/-!
# Bean.Verified.GBeanV3 — Formal Soundness for Bean v0.5 `.gbean v3` Operator Capsules

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
standard Lean kernel axioms only: `{propext, Classical.choice, Quot.sound}`).

Formalises and proves:
  1. **Fuel-Bounded `if_tile` & `while_tile` Control-Flow Termination & SMEM Safety**:
     - `TileControlOp`, `execTileControl`, `tileControlStepBound`, `tileControlPeakSmemBound`
     - `execTileControl_terminates_bounded`: exact fuel-bounded termination for arbitrary
       dynamic predicates `pred : Nat → Nat → Bool`
     - `checkTileSmemSafe` + `checkTileSmemSafe_sound`: peak SMEM never exceeds `smemCap`
       and never accumulates across loop iterations or sequential blocks
  2. **Universal `u32` Bitter-Lesson Machine Atoms**:
     - `bfe32`, `bfi32`, `fshl32`, `fshr32`, `popc32Aux`, `popc32`, `warpLutIdx`
     - `bfe32_lt_pow2`, `bfi32_lt_pow32`, `bfi32_extract_roundtrip`, `fshl32_lt_pow32`,
       `fshr32_lt_pow32`, `popc32_le_32`, `warpLutIdx_lt_32`
  3. **`.gbean v3` Operator Capsule Soundness**:
     - `CapsuleMutSlot`, `CapsuleHWCap`, `CapsuleStageDesc`, `CapsuleDagDesc`, `CapsuleSpec`
     - `slotsDisjoint`, `checkMutSlotsSafe`, `checkDagAcyclic`, `checkStageSafe`,
       `checkDagSafe`, `checkCapsuleSafe`
     - `checkMutSlotsSafe_sound`, `checkDagAcyclic_sound`, `checkStageSafe_sound`,
       `checkDagSafe_sound`, `checkCapsuleSafe_sound` (independent of host `prepare(B, A_cal)`)
-/

namespace Bean.Verified.GBeanV3

/-! ==========================================================================
    1. Fuel-Bounded `if_tile` & `while_tile` Termination and SMEM Safety
    ========================================================================== -/

/-- Structured tile-level control-flow AST with statically fuel-bounded `while_tile`. -/
inductive TileControlOp where
  | noop
  | smemUse (bytes : Nat)
  | seq (a b : TileControlOp)
  | ifTile (condId : Nat) (thenOp elseOp : TileControlOp)
  | whileTile (maxIters : Nat) (condId : Nat) (body : TileControlOp)
  deriving Repr, DecidableEq, BEq

/-- Fuel-bounded loop execution helper, structurally recursive on `fuel : Nat`.
    Terminates immediately when `fuel = 0` or `pred condId step = false`. -/
def execTileWhile (execBody : Nat → Nat × Nat) (pred : Nat → Nat → Bool)
    (condId : Nat) : Nat → Nat → Nat → Nat × Nat
  | 0, step, peak => (step, peak)
  | fuel + 1, step, peak =>
    if pred condId step then
      let res := execBody (step + 1)
      execTileWhile execBody pred condId fuel res.1 (max peak res.2)
    else
      (step, peak)

/-- Operational semantics for `TileControlOp` under an arbitrary dynamic predicate
    `pred : Nat → Nat → Bool`, returning `(nextStep, peakSmem)`. -/
def execTileControl (pred : Nat → Nat → Bool) (step : Nat) : TileControlOp → Nat × Nat
  | .noop => (step + 1, 0)
  | .smemUse bytes => (step + 1, bytes)
  | .seq a b =>
    let r1 := execTileControl pred step a
    let r2 := execTileControl pred r1.1 b
    (r2.1, max r1.2 r2.2)
  | .ifTile condId thenOp elseOp =>
    if pred condId step then
      execTileControl pred (step + 1) thenOp
    else
      execTileControl pred (step + 1) elseOp
  | .whileTile maxIters condId body =>
    execTileWhile (execTileControl pred · body) pred condId maxIters step 0

/-- Exact static upper bound on dynamic execution steps for `TileControlOp`. -/
def tileControlStepBound : TileControlOp → Nat
  | .noop => 1
  | .smemUse _ => 1
  | .seq a b => tileControlStepBound a + tileControlStepBound b
  | .ifTile _ thenOp elseOp => 1 + max (tileControlStepBound thenOp) (tileControlStepBound elseOp)
  | .whileTile maxIters _ body => maxIters * (1 + tileControlStepBound body)

/-- Static peak SMEM bound across all control-flow branches and loop iterations. -/
def tileControlPeakSmemBound : TileControlOp → Nat
  | .noop => 0
  | .smemUse bytes => bytes
  | .seq a b => max (tileControlPeakSmemBound a) (tileControlPeakSmemBound b)
  | .ifTile _ thenOp elseOp => max (tileControlPeakSmemBound thenOp) (tileControlPeakSmemBound elseOp)
  | .whileTile _ _ body => tileControlPeakSmemBound body

/-- Executable SMEM safety validator for `TileControlOp`: ensures every `smemUse`
    fits within `smemCap` and peak SMEM across `seq`/`ifTile`/`whileTile` never exceeds `smemCap`. -/
def checkTileSmemSafe (smemCap : Nat) : TileControlOp → Bool
  | .noop => true
  | .smemUse bytes => decide (bytes ≤ smemCap)
  | .seq a b => checkTileSmemSafe smemCap a && checkTileSmemSafe smemCap b
  | .ifTile _ thenOp elseOp => checkTileSmemSafe smemCap thenOp && checkTileSmemSafe smemCap elseOp
  | .whileTile _ _ body => checkTileSmemSafe smemCap body

private theorem execTileWhile_step_bound (execBody : Nat → Nat × Nat)
    (pred : Nat → Nat → Bool) (condId : Nat) (bodyBound : Nat)
    (hBody : ∀ s, (execBody s).1 ≤ s + bodyBound) :
    ∀ fuel s peak,
      (execTileWhile execBody pred condId fuel s peak).1 ≤ s + fuel * (1 + bodyBound) := by
  intro fuel
  induction fuel with
  | zero =>
    intro s peak
    simp [execTileWhile]
  | succ f ih =>
    intro s peak
    simp only [execTileWhile]
    split
    · have hb := hBody (s + 1)
      have hrec := ih (execBody (s + 1)).1 (max peak (execBody (s + 1)).2)
      have hmul : (f + 1) * (1 + bodyBound) = (1 + bodyBound) + f * (1 + bodyBound) := by
        rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
      omega
    · exact Nat.le_add_right s _

/-- **Fuel-Bounded Termination Theorem**:
    For EVERY dynamic predicate `pred` and starting step `s`, `execTileControl` terminates
    within `tileControlStepBound op` steps. -/
theorem execTileControl_terminates_bounded (pred : Nat → Nat → Bool) (s : Nat)
    (op : TileControlOp) :
    (execTileControl pred s op).1 ≤ s + tileControlStepBound op := by
  induction op generalizing s with
  | noop =>
    simp [execTileControl, tileControlStepBound]
  | smemUse bytes =>
    simp [execTileControl, tileControlStepBound]
  | seq a b iha ihb =>
    simp only [execTileControl, tileControlStepBound]
    have h1 := iha s
    have h2 := ihb (execTileControl pred s a).1
    omega
  | ifTile condId thenOp elseOp iht ihe =>
    simp only [execTileControl, tileControlStepBound]
    split
    · have ht := iht (s + 1)
      have hm : tileControlStepBound thenOp ≤
          max (tileControlStepBound thenOp) (tileControlStepBound elseOp) :=
        Nat.le_max_left _ _
      omega
    · have he := ihe (s + 1)
      have hm : tileControlStepBound elseOp ≤
          max (tileControlStepBound thenOp) (tileControlStepBound elseOp) :=
        Nat.le_max_right _ _
      omega
  | whileTile maxIters condId body ihb =>
    simp only [execTileControl, tileControlStepBound]
    exact execTileWhile_step_bound (execTileControl pred · body) pred condId
      (tileControlStepBound body) ihb maxIters s 0

private theorem execTileWhile_peak_bound (execBody : Nat → Nat × Nat)
    (pred : Nat → Nat → Bool) (condId smemCap : Nat)
    (hBody : ∀ s, (execBody s).2 ≤ smemCap) :
    ∀ fuel s peak, peak ≤ smemCap →
      (execTileWhile execBody pred condId fuel s peak).2 ≤ smemCap := by
  intro fuel
  induction fuel with
  | zero =>
    intro s peak hp
    simpa [execTileWhile] using hp
  | succ f ih =>
    intro s peak hp
    simp only [execTileWhile]
    split
    · apply ih
      exact Nat.max_le.2 ⟨hp, hBody (s + 1)⟩
    · exact hp

/-- Every dynamic execution's peak SMEM is bounded by `tileControlPeakSmemBound op`. -/
theorem execTileControl_peakSmem_le_bound (pred : Nat → Nat → Bool) (s : Nat)
    (op : TileControlOp) :
    (execTileControl pred s op).2 ≤ tileControlPeakSmemBound op := by
  induction op generalizing s with
  | noop =>
    simp [execTileControl, tileControlPeakSmemBound]
  | smemUse bytes =>
    simp [execTileControl, tileControlPeakSmemBound]
  | seq a b iha ihb =>
    simp only [execTileControl, tileControlPeakSmemBound]
    exact Nat.max_le.2
      ⟨Nat.le_trans (iha s) (Nat.le_max_left _ _),
       Nat.le_trans (ihb (execTileControl pred s a).1) (Nat.le_max_right _ _)⟩
  | ifTile condId thenOp elseOp iht ihe =>
    simp only [execTileControl, tileControlPeakSmemBound]
    split
    · exact Nat.le_trans (iht (s + 1)) (Nat.le_max_left _ _)
    · exact Nat.le_trans (ihe (s + 1)) (Nat.le_max_right _ _)
  | whileTile maxIters condId body ihb =>
    simp only [execTileControl, tileControlPeakSmemBound]
    exact execTileWhile_peak_bound (execTileControl pred · body) pred condId
      (tileControlPeakSmemBound body) ihb maxIters s 0 (Nat.zero_le _)

/-- Equivalence between `checkTileSmemSafe smemCap op` and `tileControlPeakSmemBound op ≤ smemCap`. -/
theorem checkTileSmemSafe_iff_peakBound (smemCap : Nat) (op : TileControlOp) :
    checkTileSmemSafe smemCap op = true ↔ tileControlPeakSmemBound op ≤ smemCap := by
  induction op with
  | noop =>
    simp [checkTileSmemSafe, tileControlPeakSmemBound]
  | smemUse bytes =>
    simp [checkTileSmemSafe, tileControlPeakSmemBound]
  | seq a b iha ihb =>
    simp [checkTileSmemSafe, tileControlPeakSmemBound, iha, ihb, Nat.max_le]
  | ifTile condId thenOp elseOp iht ihe =>
    simp [checkTileSmemSafe, tileControlPeakSmemBound, iht, ihe, Nat.max_le]
  | whileTile maxIters condId body ihb =>
    simp [checkTileSmemSafe, tileControlPeakSmemBound, ihb]

/-- **Tile Control-Flow SMEM Safety Theorem**:
    If `checkTileSmemSafe smemCap op = true`, then for EVERY dynamic predicate `pred`
    and starting step `s`, `(execTileControl pred s op).2 ≤ smemCap`. -/
theorem checkTileSmemSafe_sound (smemCap : Nat) (op : TileControlOp)
    (h : checkTileSmemSafe smemCap op = true) :
    ∀ (pred : Nat → Nat → Bool) (s : Nat), (execTileControl pred s op).2 ≤ smemCap := by
  intro pred s
  have hBound : tileControlPeakSmemBound op ≤ smemCap :=
    (checkTileSmemSafe_iff_peakBound smemCap op).mp h
  exact Nat.le_trans (execTileControl_peakSmem_le_bound pred s op) hBound

/-! ==========================================================================
    2. Universal `u32` Bitter-Lesson Machine Atoms
    ========================================================================== -/

/-- Unsigned 32-bit bitfield extract: bits `[pos % 32, pos % 32 + min w 32)` of `x % 2^32`
    (matches `bean_bfe_u32`). -/
def bfe32 (x pos w : Nat) : Nat :=
  ((x % (2 ^ 32)) / (2 ^ (pos % 32))) % (2 ^ (min w 32))

/-- 32-bit bitfield insert: clears bits `[pos % 32, pos % 32 + min w 32)` in `dst % 2^32`,
    inserts `(src % 2^(min w 32)) * 2^(pos % 32)`, and reduces modulo `2^32`
    (matches `bean_bfi_u32`). -/
def bfi32 (dst src pos w : Nat) : Nat :=
  let d   := dst % (2 ^ 32)
  let p   := pos % 32
  let w'  := min w 32
  let lo  := d % (2 ^ p)
  let hi  := d / (2 ^ (p + w'))
  let fld := src % (2 ^ w')
  (lo + fld * (2 ^ p) + hi * (2 ^ (p + w'))) % (2 ^ 32)

/-- 32-bit funnel shift left modulo `2^32` (matches PTX `shf.l.wrap` / CUDA `__funnelshift_l`). -/
def fshl32 (hi lo sh : Nat) : Nat :=
  let s := sh % 32
  let combined := (hi % (2 ^ 32)) * (2 ^ 32) + (lo % (2 ^ 32))
  ((combined * (2 ^ s)) / (2 ^ 32)) % (2 ^ 32)

/-- 32-bit funnel shift right modulo `2^32` (matches PTX `shf.r.wrap` / CUDA `__funnelshift_r`). -/
def fshr32 (hi lo sh : Nat) : Nat :=
  let s := sh % 32
  let combined := (hi % (2 ^ 32)) * (2 ^ 32) + (lo % (2 ^ 32))
  (combined / (2 ^ s)) % (2 ^ 32)

/-- Structural fuel-bounded popcount helper over `fuel` least-significant bits. -/
def popc32Aux : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, x => (x % 2) + popc32Aux fuel (x / 2)

/-- 32-bit population count (`popc32Aux 32 x`). -/
def popc32 (x : Nat) : Nat :=
  popc32Aux 32 x

/-- Warp-level 32-lane lookup table index (`lane % 32`). -/
def warpLutIdx (lane : Nat) : Nat :=
  lane % 32

/-- `bfe32 x pos w` is always strictly less than `2 ^ w` (and in fact `< 2 ^ (min w 32)`). -/
theorem bfe32_lt_pow2 (x pos w : Nat) : bfe32 x pos w < 2 ^ w :=
  Nat.lt_of_lt_of_le
    (Nat.mod_lt _ (Nat.two_pow_pos (min w 32)))
    (Nat.pow_le_pow_right (by decide) (Nat.min_le_left w 32))

/-- `bfi32 dst src pos w` is always strictly less than `2 ^ 32`. -/
theorem bfi32_lt_pow32 (dst src pos w : Nat) : bfi32 dst src pos w < 2 ^ 32 :=
  Nat.mod_lt _ (Nat.two_pow_pos 32)

/-- Extracting `[pos % 32, pos % 32 + min w 32)` immediately after `bfi32 dst src pos w`
    recovers `src % 2 ^ (min w 32)` whenever the bitfield fits within 32 bits. -/
theorem bfi32_extract_roundtrip (dst src pos w : Nat) (h : pos % 32 + min w 32 ≤ 32) :
    bfe32 (bfi32 dst src pos w) pos (min w 32) = src % (2 ^ (min w 32)) := by
  unfold bfe32 bfi32
  dsimp only
  let p := pos % 32
  let w' := min w 32
  let d := dst % (2 ^ 32)
  change ((d % 2 ^ p + src % 2 ^ w' * 2 ^ p + d / 2 ^ (p + w') * 2 ^ (p + w')) % 2 ^ 32 % 2 ^ 32) /
      2 ^ p % 2 ^ min w' 32 = src % 2 ^ w'
  have hmin : min w' 32 = w' := Nat.min_eq_left (Nat.min_le_right w 32)
  rw [hmin]
  have hpos : 0 < 2 ^ p := Nat.two_pow_pos p
  have hw : 0 < 2 ^ w' := Nat.two_pow_pos w'
  have hlo : d % (2 ^ p) < 2 ^ p := Nat.mod_lt d hpos
  have hfld : src % (2 ^ w') < 2 ^ w' := Nat.mod_lt src hw
  have hpow : 2 ^ (p + w') = 2 ^ w' * 2 ^ p := by
    rw [Nat.pow_add, Nat.mul_comm]
  have hlow_lt : d % (2 ^ p) + src % (2 ^ w') * (2 ^ p) < 2 ^ (p + w') := by
    have h1 : d % (2 ^ p) + src % (2 ^ w') * (2 ^ p) < 2 ^ p + src % (2 ^ w') * (2 ^ p) :=
      Nat.add_lt_add_right hlo _
    have h2 : 2 ^ p + src % (2 ^ w') * (2 ^ p) = (src % (2 ^ w') + 1) * (2 ^ p) := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
    have h3 : (src % (2 ^ w') + 1) * (2 ^ p) ≤ 2 ^ w' * (2 ^ p) :=
      Nat.mul_le_mul_right (2 ^ p) hfld
    rw [hpow]
    exact Nat.lt_of_lt_of_le (h2 ▸ h1) h3
  have hpow32 : 2 ^ 32 = 2 ^ (32 - (p + w')) * 2 ^ (p + w') := by
    rw [← Nat.pow_add, Nat.sub_add_cancel h]
  have hd_lt : d < 2 ^ 32 := Nat.mod_lt dst (Nat.two_pow_pos 32)
  have hhi_lt : d / 2 ^ (p + w') < 2 ^ (32 - (p + w')) := by
    apply Nat.lt_of_not_le
    intro hge
    have hmul : 2 ^ (32 - (p + w')) * 2 ^ (p + w') ≤ (d / 2 ^ (p + w')) * 2 ^ (p + w') :=
      Nat.mul_le_mul_right _ hge
    have hdiv : (d / 2 ^ (p + w')) * 2 ^ (p + w') ≤ d := Nat.div_mul_le_self d _
    omega
  have hraw_lt :
      d % (2 ^ p) + src % (2 ^ w') * (2 ^ p) + d / (2 ^ (p + w')) * (2 ^ (p + w')) < 2 ^ 32 := by
    have h1 :
        d % (2 ^ p) + src % (2 ^ w') * (2 ^ p) + d / (2 ^ (p + w')) * (2 ^ (p + w')) <
        2 ^ (p + w') + d / (2 ^ (p + w')) * (2 ^ (p + w')) :=
      Nat.add_lt_add_right hlow_lt _
    have h2 :
        2 ^ (p + w') + d / (2 ^ (p + w')) * (2 ^ (p + w')) =
        (d / (2 ^ (p + w')) + 1) * (2 ^ (p + w')) := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
    have h3 :
        (d / (2 ^ (p + w')) + 1) * (2 ^ (p + w')) ≤ 2 ^ (32 - (p + w')) * (2 ^ (p + w')) :=
      Nat.mul_le_mul_right _ hhi_lt
    rw [hpow32]
    exact Nat.lt_of_lt_of_le (h2 ▸ h1) h3
  rw [Nat.mod_eq_of_lt hraw_lt, Nat.mod_eq_of_lt hraw_lt]
  have hrew :
      d % 2 ^ p + src % 2 ^ w' * 2 ^ p + d / 2 ^ (p + w') * 2 ^ (p + w') =
      d % 2 ^ p + (src % 2 ^ w' + d / 2 ^ (p + w') * 2 ^ w') * 2 ^ p := by
    rw [hpow, ← Nat.mul_assoc (d / (2 ^ w' * 2 ^ p)) (2 ^ w') (2 ^ p),
        Nat.add_assoc, ← Nat.add_mul]
  rw [hrew, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hlo, Nat.zero_add,
      Nat.add_mul_mod_self_right, Nat.mod_mod]

/-- `fshl32 hi lo sh` is always strictly less than `2 ^ 32`. -/
theorem fshl32_lt_pow32 (hi lo sh : Nat) : fshl32 hi lo sh < 2 ^ 32 :=
  Nat.mod_lt _ (Nat.two_pow_pos 32)

/-- `fshr32 hi lo sh` is always strictly less than `2 ^ 32`. -/
theorem fshr32_lt_pow32 (hi lo sh : Nat) : fshr32 hi lo sh < 2 ^ 32 :=
  Nat.mod_lt _ (Nat.two_pow_pos 32)

private theorem popc32Aux_le_fuel (fuel : Nat) : ∀ x, popc32Aux fuel x ≤ fuel := by
  induction fuel with
  | zero =>
    intro x
    simp [popc32Aux]
  | succ f ih =>
    intro x
    simp only [popc32Aux]
    have hbit : x % 2 < 2 := Nat.mod_lt x (by decide)
    have hrec := ih (x / 2)
    omega

/-- 32-bit population count never exceeds 32. -/
theorem popc32_le_32 (x : Nat) : popc32 x ≤ 32 :=
  popc32Aux_le_fuel 32 x

/-- Warp lookup table index is always strictly less than 32. -/
theorem warpLutIdx_lt_32 (lane : Nat) : warpLutIdx lane < 32 :=
  Nat.mod_lt lane (by decide)

/-! ==========================================================================
    3. `.gbean v3` Operator Capsule Soundness
    ========================================================================== -/

/-- A persistent mutable state buffer slot in the capsule's device arena. -/
structure CapsuleMutSlot where
  offset    : Nat
  sizeBytes : Nat
  deriving Repr, DecidableEq, BEq

/-- Target GPU hardware capability envelope for `.gbean v3` capsule validation. -/
structure CapsuleHWCap where
  maxThreadsPerCta : Nat
  maxSmemBytes     : Nat
  maxRegsPerThread : Nat
  warpSize         : Nat
  supportsTcMma    : Bool
  supportsCpAsync  : Bool
  deriving Repr, DecidableEq, BEq

/-- Physical `ScheduleIR` + `TileControlOp` + `CuTeLayout` descriptor for one DAG stage. -/
structure CapsuleStageDesc where
  stageId       : Nat
  isExtern      : Bool
  smemBytes     : Nat
  regsPerThread : Nat
  threadsPerCta : Nat
  usesTcMma     : Bool
  usesCpAsync   : Bool
  control       : TileControlOp
  layouts       : List (Bean.Verified.CuTeLayout.Layout × Nat)
  deriving Repr, DecidableEq

/-- Forward or backward operator DAG over topologically indexed stages `0 .. numStages - 1`. -/
structure CapsuleDagDesc where
  numStages : Nat
  stages    : List CapsuleStageDesc
  edges     : List (Nat × Nat)
  deriving Repr, DecidableEq

/-- Complete `.gbean v3` Operator Capsule specification (`io_sig`, `state_sig`, `mut_state`,
    `fwd_dag`, and optional `bwd_dag`). -/
structure CapsuleSpec where
  ioCount      : Nat
  stateCount   : Nat
  scratchBase  : Nat
  scratchBytes : Nat
  mutSlots     : List CapsuleMutSlot
  fwdDag       : CapsuleDagDesc
  bwdDag       : Option CapsuleDagDesc
  deriving Repr, DecidableEq

/-- Propositional byte-range disjointness between two device buffer slots. -/
def SlotsDisjoint (a b : CapsuleMutSlot) : Prop :=
  a.offset + a.sizeBytes ≤ b.offset ∨ b.offset + b.sizeBytes ≤ a.offset

theorem SlotsDisjoint.symm {a b : CapsuleMutSlot} (h : SlotsDisjoint a b) :
    SlotsDisjoint b a :=
  Or.symm h

/-- Executable boolean disjointness check between two buffer slots. -/
def slotsDisjoint (a b : CapsuleMutSlot) : Bool :=
  decide (a.offset + a.sizeBytes ≤ b.offset) || decide (b.offset + b.sizeBytes ≤ a.offset)

theorem slotsDisjoint_iff (a b : CapsuleMutSlot) :
    slotsDisjoint a b = true ↔ SlotsDisjoint a b := by
  unfold slotsDisjoint SlotsDisjoint
  simp

/-- Executable pairwise disjointness check over a list of mutable state slots. -/
def checkPairwiseDisjoint : List CapsuleMutSlot → Bool
  | [] => true
  | s :: rest => rest.all (fun t => slotsDisjoint s t) && checkPairwiseDisjoint rest

/-- Executable validator for `mut_state` slots:
    every slot is 256-byte aligned, non-empty, disjoint from the scratch arena,
    and pairwise disjoint from every other mutable slot. -/
def checkMutSlotsSafe (scratchBase scratchBytes : Nat) (slots : List CapsuleMutSlot) : Bool :=
  let scratch : CapsuleMutSlot := { offset := scratchBase, sizeBytes := scratchBytes }
  slots.all (fun s =>
    decide (s.offset % 256 = 0) &&
    decide (s.sizeBytes > 0) &&
    slotsDisjoint s scratch) &&
  checkPairwiseDisjoint slots

/-- Executable O(|E|) topological index acyclicity validator for a capsule DAG. -/
def checkDagAcyclic (d : CapsuleDagDesc) : Bool :=
  d.edges.all (fun e => decide (e.1 < e.2) && decide (e.2 < d.numStages))

/-- Executable physical resource, ISA capability, `TileControlOp`, and `CuTeLayout`
    validator for a single capsule stage. -/
def checkStageSafe (hw : CapsuleHWCap) (st : CapsuleStageDesc) : Bool :=
  (if st.isExtern then true
   else
     decide (hw.warpSize > 0) &&
     decide (st.threadsPerCta > 0) &&
     decide (st.threadsPerCta ≤ hw.maxThreadsPerCta) &&
     decide (st.threadsPerCta % hw.warpSize = 0)) &&
  decide (st.smemBytes ≤ hw.maxSmemBytes) &&
  decide (st.regsPerThread ≤ hw.maxRegsPerThread) &&
  (!st.usesTcMma || hw.supportsTcMma) &&
  (!st.usesCpAsync || hw.supportsCpAsync) &&
  checkTileSmemSafe hw.maxSmemBytes st.control &&
  st.layouts.all (fun p => Bean.Verified.CuTeLayout.checkLayoutSafe p.1 p.2)

/-- Executable validator for an entire forward or backward capsule DAG. -/
def checkDagSafe (hw : CapsuleHWCap) (d : CapsuleDagDesc) : Bool :=
  decide (d.stages.length = d.numStages) &&
  checkDagAcyclic d &&
  d.stages.all (checkStageSafe hw)

/-- Top-level executable validator for a `.gbean v3` Operator Capsule.
    Explicitly depends only on `hw` and `cap` (independent of any host `prepare(B, A_cal)`). -/
def checkCapsuleSafe (hw : CapsuleHWCap) (cap : CapsuleSpec) : Bool :=
  decide (hw.warpSize > 0) &&
  decide (cap.ioCount > 0) &&
  decide (cap.scratchBase % 256 = 0) &&
  checkMutSlotsSafe cap.scratchBase cap.scratchBytes cap.mutSlots &&
  checkDagSafe hw cap.fwdDag &&
  (match cap.bwdDag with
   | none => true
   | some bd => checkDagSafe hw bd)

/-! ### Propositional Safety Guarantees & Soundness Theorems -/

/-- Safety contract for mutable state slots: 256B-aligned, positive size, disjoint from
    scratch arena, and pairwise disjoint. -/
def MutSlotsSafeProp (scratchBase scratchBytes : Nat) (slots : List CapsuleMutSlot) : Prop :=
  (∀ s ∈ slots,
    s.offset % 256 = 0 ∧
    s.sizeBytes > 0 ∧
    SlotsDisjoint s { offset := scratchBase, sizeBytes := scratchBytes }) ∧
  (∀ i j, (hi : i < slots.length) → (hj : j < slots.length) → i ≠ j →
    SlotsDisjoint slots[i] slots[j])

/-- Safety contract for a single capsule stage: physical CTA/warp/SMEM/register/ISA bounds,
    universal fuel-bounded termination & SMEM safety over all dynamic predicates,
    and `CuTeLayout` buffer-bounds safety for all logical indices. -/
def StageSafeProp (hw : CapsuleHWCap) (st : CapsuleStageDesc) : Prop :=
  (st.isExtern = false →
    hw.warpSize > 0 ∧
    st.threadsPerCta > 0 ∧
    st.threadsPerCta ≤ hw.maxThreadsPerCta ∧
    st.threadsPerCta % hw.warpSize = 0) ∧
  st.smemBytes ≤ hw.maxSmemBytes ∧
  st.regsPerThread ≤ hw.maxRegsPerThread ∧
  (st.usesTcMma = true → hw.supportsTcMma = true) ∧
  (st.usesCpAsync = true → hw.supportsCpAsync = true) ∧
  (∀ (pred : Nat → Nat → Bool) (s : Nat),
    (execTileControl pred s st.control).1 ≤ s + tileControlStepBound st.control ∧
    (execTileControl pred s st.control).2 ≤ hw.maxSmemBytes) ∧
  (∀ p ∈ st.layouts, ∀ idx,
    idx < Bean.Verified.CuTeLayout.layoutSize p.1 →
    Bean.Verified.CuTeLayout.evalLinearIdx p.1 idx < p.2)

/-- Safety contract for a capsule DAG: stage count match, strict topological acyclicity,
    and per-stage soundness. -/
def DagSafeProp (hw : CapsuleHWCap) (d : CapsuleDagDesc) : Prop :=
  d.stages.length = d.numStages ∧
  (∀ e ∈ d.edges, e.1 < e.2 ∧ e.2 < d.numStages) ∧
  (∀ st ∈ d.stages, StageSafeProp hw st)

/-- Complete soundness contract for a `.gbean v3` Operator Capsule. -/
def CapsuleSafeProp (hw : CapsuleHWCap) (cap : CapsuleSpec) : Prop :=
  hw.warpSize > 0 ∧
  cap.ioCount > 0 ∧
  cap.scratchBase % 256 = 0 ∧
  MutSlotsSafeProp cap.scratchBase cap.scratchBytes cap.mutSlots ∧
  DagSafeProp hw cap.fwdDag ∧
  (∀ bd, cap.bwdDag = some bd → DagSafeProp hw bd)

private theorem checkPairwiseDisjoint_sound (slots : List CapsuleMutSlot)
    (h : checkPairwiseDisjoint slots = true) :
    ∀ i j, (hi : i < slots.length) → (hj : j < slots.length) → i ≠ j →
      SlotsDisjoint slots[i] slots[j] := by
  induction slots with
  | nil =>
    intro i _ hi _ _
    simp at hi
  | cons s rest ih =>
    simp only [checkPairwiseDisjoint, Bool.and_eq_true, List.all_eq_true] at h
    rcases h with ⟨hall, hrest⟩
    intro i j hi hj hne
    cases i with
    | zero =>
      cases j with
      | zero => exact absurd rfl hne
      | succ j' =>
        simp only [List.length_cons] at hj
        have hj' : j' < rest.length := by omega
        exact (slotsDisjoint_iff s rest[j']).mp (hall rest[j'] (List.getElem_mem hj'))
    | succ i' =>
      cases j with
      | zero =>
        simp only [List.length_cons] at hi
        have hi' : i' < rest.length := by omega
        exact SlotsDisjoint.symm
          ((slotsDisjoint_iff s rest[i']).mp (hall rest[i'] (List.getElem_mem hi')))
      | succ j' =>
        simp only [List.length_cons] at hi hj
        exact ih hrest i' j' (by omega) (by omega) (by omega)

/-- **Mutable State Arena Soundness Theorem**:
    Every slot passing `checkMutSlotsSafe` is 256B-aligned, non-empty, disjoint from
    the scratch arena, and pairwise disjoint from all other slots. -/
theorem checkMutSlotsSafe_sound (scratchBase scratchBytes : Nat) (slots : List CapsuleMutSlot)
    (h : checkMutSlotsSafe scratchBase scratchBytes slots = true) :
    MutSlotsSafeProp scratchBase scratchBytes slots := by
  unfold checkMutSlotsSafe at h
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨hall, hpw⟩
  refine ⟨fun s hs => ?_, checkPairwiseDisjoint_sound slots hpw⟩
  rcases hall s hs with ⟨⟨halign, hpos⟩, hdisj⟩
  exact ⟨halign, hpos, (slotsDisjoint_iff _ _).mp hdisj⟩

/-- **DAG Topological Acyclicity Soundness Theorem**. -/
theorem checkDagAcyclic_sound (d : CapsuleDagDesc)
    (h : checkDagAcyclic d = true) :
    ∀ e ∈ d.edges, e.1 < e.2 ∧ e.2 < d.numStages := by
  unfold checkDagAcyclic at h
  simp only [List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h

/-- **Stage Soundness Theorem**:
    Any stage passing `checkStageSafe hw st` satisfies physical `ScheduleIR` resource & ISA
    bounds, fuel-bounded `TileControlOp` termination and SMEM safety for EVERY dynamic predicate,
    and `CuTeLayout` buffer-bounds safety for every in-bounds logical index. -/
theorem checkStageSafe_sound (hw : CapsuleHWCap) (st : CapsuleStageDesc)
    (h : checkStageSafe hw st = true) :
    StageSafeProp hw st := by
  unfold checkStageSafe at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
             List.all_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨hThr, hSmem⟩, hReg⟩, hTc⟩, hCp⟩, hCtrl⟩, hLayouts⟩
  refine ⟨?_, hSmem, hReg, ?_, ?_, ?_, ?_⟩
  · intro hNotExt
    simp only [hNotExt, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hThr
    exact ⟨hThr.1.1.1, hThr.1.1.2, hThr.1.2, hThr.2⟩
  · intro hUse
    rcases hTc with hFalse | hSup
    · rw [hUse] at hFalse; cases hFalse
    · exact hSup
  · intro hUse
    rcases hCp with hFalse | hSup
    · rw [hUse] at hFalse; cases hFalse
    · exact hSup
  · intro pred s
    exact ⟨execTileControl_terminates_bounded pred s st.control,
           checkTileSmemSafe_sound hw.maxSmemBytes st.control hCtrl pred s⟩
  · intro p hp idx hidx
    exact Bean.Verified.CuTeLayout.checkLayoutSafe_sound p.1 p.2 (hLayouts p hp) idx hidx

/-- **DAG Soundness Theorem**:
    Any DAG passing `checkDagSafe hw d` has exact stage count, strict topological acyclicity,
    and every stage satisfies `StageSafeProp hw`. -/
theorem checkDagSafe_sound (hw : CapsuleHWCap) (d : CapsuleDagDesc)
    (h : checkDagSafe hw d = true) :
    DagSafeProp hw d := by
  unfold checkDagSafe at h
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨hLen, hAcyc⟩, hStages⟩
  exact ⟨hLen, checkDagAcyclic_sound d hAcyc, fun st hst => checkStageSafe_sound hw st (hStages st hst)⟩

/-- **Top-Level `.gbean v3` Operator Capsule Soundness Theorem**:
    Combines 256B-aligned & pairwise-disjoint `mut_state` arena safety, `fwd_dag` acyclicity +
    stage/layout/control/SMEM/termination soundness, and optional `bwd_dag` soundness —
    universally quantified over all dynamic control-flow predicates and independent of host
    `prepare(B, A_cal)`. -/
theorem checkCapsuleSafe_sound (hw : CapsuleHWCap) (cap : CapsuleSpec)
    (h : checkCapsuleSafe hw cap = true) :
    CapsuleSafeProp hw cap := by
  unfold checkCapsuleSafe at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨hWarp, hIo⟩, hScr⟩, hMut⟩, hFwd⟩, hBwd⟩
  refine ⟨hWarp, hIo, hScr,
          checkMutSlotsSafe_sound cap.scratchBase cap.scratchBytes cap.mutSlots hMut,
          checkDagSafe_sound hw cap.fwdDag hFwd, ?_⟩
  intro bd hEq
  rw [hEq] at hBwd
  exact checkDagSafe_sound hw bd hBwd

end Bean.Verified.GBeanV3
