/-!
# Bean.Verified.CertifiedOpt — Machine-Checked Certified Near-Optimality (Bean v0.3 §4)

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
standard Lean kernel axioms only: `propext`, `Classical.choice`, `Quot.sound`).

Formalizes and proves:
  1. Pure-integer (`Nat`) hardware contract (`HWContract`), workload descriptor (`Workload`)
     covering three GPU kernel families:
       - `.reduction` (1D/2D reductions: vector width, block size, unroll, items per thread)
       - `.gemm`      (GEMM: `BM`, `BN`, `BK`, `stages`, `warps`, `split_k`)
       - `.attention` (Pattern-4 FlashAttention: `BR`, `BC`, `BK`, `warps`, `q_resident`, `kv_buf_mode`)
  2. Explicit hardware & resource constraint legality `isFeasible` (SMEM, threads/warps,
     alignment, register budget, capability flags) and sound box infeasibility `boxAllInfeasible`.
  3. Exact integer analytical cost `evalCost` combining:
       - Communication / memory-traffic lower bound (`commCost`),
       - Compute / roofline lower bound (`computeCost`),
       - Dependency critical path (`critPathCost`),
       - Occupancy / resource efficiency penalty (`occPenalty`),
     plus hardware launch floor (`launchOverheadNs`).
  4. Sound region lower bounds `regionLB` with machine-checked soundness `regionLB_sound`.
  5. Sound point-level (`dominates`, `dominates_sound`) and box-level (`boxDominatedBy`,
     `boxDominatedBy_sound`) dominance pruning.
  6. Proof-producing branch-and-bound certificate tree (`CertTree`) with complete domain
     partitioning (`boxPartitionComplete_sound`) and kernel-reducible checker `verifyCert`.
  7. Master Certified Near-Optimality Theorem `verifyCert_sound`:
     for default `epsNum = 101, epsDen = 100` (`1.01x`), proves `L > 0`, `isFeasible best`,
     `100 * evalCost best ≤ 101 * L`, and for EVERY feasible schedule `s` in the declared
     `domain`, `100 * evalCost best ≤ 101 * evalCost s`.
-/

namespace Bean.Verified.CertifiedOpt

/-! ==========================================================================
    1. Pure-Integer Arithmetic Helpers & Monotonicity Lemmas
    ========================================================================== -/

/-- Exact integer ceiling division `⌈a / b⌉` (returns 0 if `b = 0`). -/
def ceilDiv (a b : Nat) : Nat :=
  if b == 0 then 0 else (a + b - 1) / b

theorem div_mono_left {a1 a2 b : Nat} (h : a1 ≤ a2) : a1 / b ≤ a2 / b :=
  Nat.div_le_div_right h

theorem div_anti_right {a b1 b2 : Nat} (hb1 : 0 < b1) (h : b1 ≤ b2) : a / b2 ≤ a / b1 := by
  have h1 : b2 * (a / b2) ≤ a := Nat.mul_div_le a b2
  have h2 : b1 * (a / b2) ≤ b2 * (a / b2) := Nat.mul_le_mul_right (a / b2) h
  have h3 : b1 * (a / b2) ≤ a := Nat.le_trans h2 h1
  exact (Nat.le_div_iff_mul_le hb1).2 (by rw [Nat.mul_comm]; exact h3)

theorem ceilDiv_mono_left {a1 a2 b : Nat} (h : a1 ≤ a2) : ceilDiv a1 b ≤ ceilDiv a2 b := by
  unfold ceilDiv
  split
  · exact Nat.le_refl 0
  · exact Nat.div_le_div_right (by omega)

theorem ceilDiv_anti_right {a b1 b2 : Nat} (hb1 : 0 < b1) (h : b1 ≤ b2) :
    ceilDiv a b2 ≤ ceilDiv a b1 := by
  have hb2 : 0 < b2 := Nat.lt_of_lt_of_le hb1 h
  unfold ceilDiv
  have hne1 : (b1 == 0) = false := by
    cases b1 with
    | zero => omega
    | succ _ => rfl
  have hne2 : (b2 == 0) = false := by
    cases b2 with
    | zero => omega
    | succ _ => rfl
  rw [hne1, hne2]
  simp only [Bool.false_eq_true, ↓reduceIte]
  let q := (a + b1 - 1) / b1
  have hmod : (a + b1 - 1) % b1 < b1 := Nat.mod_lt _ hb1
  have hdiv : b1 * q + (a + b1 - 1) % b1 = a + b1 - 1 := Nat.div_add_mod (a + b1 - 1) b1
  have ha_le : a ≤ b1 * q := by omega
  have ha_le2 : a ≤ b2 * q := Nat.le_trans ha_le (Nat.mul_le_mul_right q h)
  have hnum : a + b2 - 1 < b2 * (q + 1) := by
    rw [Nat.mul_succ]
    omega
  have hlt : (a + b2 - 1) / b2 < q + 1 :=
    (Nat.div_lt_iff_lt_mul hb2).2 (by rw [Nat.mul_comm]; exact hnum)
  omega

theorem mul_le_mul_both {a1 a2 b1 b2 : Nat} (ha : a1 ≤ a2) (hb : b1 ≤ b2) :
    a1 * b1 ≤ a2 * b2 :=
  Nat.le_trans (Nat.mul_le_mul_right b1 ha) (Nat.mul_le_mul_left a2 hb)

theorem sub_anti_right {c a b : Nat} (h : a ≤ b) : c - b ≤ c - a := by omega

theorem max_le_max {a1 a2 b1 b2 : Nat} (ha : a1 ≤ a2) (hb : b1 ≤ b2) :
    max a1 b1 ≤ max a2 b2 :=
  Nat.max_le.2 ⟨Nat.le_trans ha (Nat.le_max_left a2 b2), Nat.le_trans hb (Nat.le_max_right a2 b2)⟩

theorem min_le_min {a1 a2 b1 b2 : Nat} (ha : a1 ≤ a2) (hb : b1 ≤ b2) :
    min a1 b1 ≤ min a2 b2 :=
  Nat.le_min.2 ⟨Nat.le_trans (Nat.min_le_left a1 b1) ha, Nat.le_trans (Nat.min_le_right a1 b1) hb⟩

/-- Capped occupancy division: `if usage == 0 then maxCap else min maxCap (limit / usage)`.
    Unconditionally anti-monotonic in `usage`. -/
def capDiv (limit usage maxCap : Nat) : Nat :=
  if usage == 0 then maxCap else min maxCap (limit / usage)

theorem capDiv_anti_usage {limit u1 u2 maxCap : Nat} (h : u1 ≤ u2) :
    capDiv limit u2 maxCap ≤ capDiv limit u1 maxCap := by
  unfold capDiv
  cases u1 with
  | zero =>
    simp only [beq_self_eq_true, ↓reduceIte]
    split
    · exact Nat.le_refl _
    · exact Nat.min_le_left _ _
  | succ k1 =>
    cases u2 with
    | zero => omega
    | succ k2 =>
      simp only [Nat.succ_ne_zero, beq_iff_eq, ↓reduceIte]
      have hdiv : limit / (k2 + 1) ≤ limit / (k1 + 1) := div_anti_right (by omega) h
      exact min_le_min (Nat.le_refl maxCap) hdiv

/-! ==========================================================================
    2. Hardware Contract, Workload Families, Schedule Points & Axis Boxes
    ========================================================================== -/

/-- Supported GPU workload families for Section 4 Certified Near-Optimality. -/
inductive WorkloadKind where
  | reduction
  | gemm
  | attention
  deriving DecidableEq, Repr, BEq

/-- Per-architecture matrix MMA hardware execution backend. -/
inductive MmaBackend where
  | fma
  | mmaSync
  | wgmmaTma
  | tcgen05
  | mfma
  deriving DecidableEq, Repr, BEq

/-- Hardware performance and resource contract in exact integer units. -/
structure HWContract where
  smCount            : Nat        -- active SMs / CUs
  maxSmemPerBlock    : Nat        -- per-CTA shared memory limit (bytes)
  maxSmemPerSm       : Nat        -- per-SM shared memory capacity (bytes)
  maxThreadsPerCta   : Nat        -- maximum threads per CTA
  maxWarpsPerCta     : Nat        -- maximum warps per CTA
  maxWarpsPerSm      : Nat        -- maximum resident warps per SM
  warpSize           : Nat        -- threads per warp / wavefront (32 or 64)
  maxRegsPerBlock    : Nat        -- register file capacity per CTA/SM (32-bit regs)
  maxRegsPerThread   : Nat        -- architectural register cap per thread (e.g. 255)
  memBwBytesPerUs    : Nat        -- effective memory bandwidth (bytes / microsecond)
  peakOpsPerUs       : Nat        -- peak matrix / TC throughput (ops / microsecond)
  scalarOpsPerUs     : Nat        -- peak scalar / SFU throughput (ops / microsecond)
  launchOverheadNs   : Nat        -- fixed kernel launch floor (nanoseconds, > 0)
  syncCostNs         : Nat        -- per-barrier / CTA sync latency (nanoseconds)
  supportsTcMma      : Bool       -- Tensor Core / MFMA matrix capability
  supportsCpAsync    : Bool       -- asynchronous global-to-SMEM copy capability
  maxBlocksPerSm     : Nat        -- max resident CTAs/WGs per SM/CU (e.g. 16, 24, 32)
  mmaBackend         : MmaBackend -- per-architecture MMA backend (.fma/.mmaSync/.wgmmaTma/.tcgen05/.mfma)
  mmaBackendBoostPct : Nat        -- backend throughput efficiency factor in % (e.g. 100/115/165/200)
  pipeLatencyNs      : Nat        -- unhidden global-to-SMEM pipeline stall latency per tile (ns)
  deriving DecidableEq, Repr, BEq

/-- Hardware contract positivity invariant (ensures well-defined rates and positive cost floor). -/
def hwValid (hw : HWContract) : Bool :=
  decide (0 < hw.smCount) &&
  decide (0 < hw.warpSize) &&
  decide (0 < hw.maxSmemPerSm) &&
  decide (0 < hw.maxRegsPerThread) &&
  decide (0 < hw.memBwBytesPerUs) &&
  decide (0 < hw.peakOpsPerUs) &&
  decide (0 < hw.scalarOpsPerUs) &&
  decide (0 < hw.launchOverheadNs) &&
  decide (0 < hw.maxBlocksPerSm) &&
  decide (0 < hw.maxWarpsPerSm) &&
  decide (0 < hw.maxRegsPerBlock) &&
  decide (0 < hw.mmaBackendBoostPct)

/-- Workload specification parameterized across the three workload families:
    - `.reduction`: `dim0 = rows`, `dim1 = cols`, `dim2 = 1`,   `dim3 = 1`
    - `.gemm`:      `dim0 = M`,    `dim1 = N`,    `dim2 = K`,   `dim3 = 1`
    - `.attention`: `dim0 = B*H`,  `dim1 = Nq`,   `dim2 = Nkv`, `dim3 = D`
    v0.5 ScheduleIR cost-model fields carry backward-compatible defaults so all
    existing v0.3 callers and certificates remain bit-exact. -/
structure Workload where
  kind             : WorkloadKind
  dim0             : Nat
  dim1             : Nat
  dim2             : Nat
  dim3             : Nat
  elemBytes        : Nat
  requireTc        : Bool
  requireAsync     : Bool
  swizzleLog2      : Nat := 0   -- > 0 eliminates SMEM bank-conflict penalty
  ctaGroupM        : Nat := 1   -- L2 tile reuse factor for grouped CTA scheduling
  subwarpThreads   : Nat := 0   -- 0 = full warp; else active subwarp lanes for small-C reductions
  dualContractFuse : Nat := 0   -- 0 = single GEMM; > 0 = k-way dual-contract (shares A, k B-slabs in SMEM)
  fp8ElemsPer16B   : Nat := 8   -- 16 for FP8 (2x TC/vector throughput) vs 8 for BF16/FP16
  intervalSkipNum  : Nat := 1   -- effective non-empty tile fraction numerator from IntervalSkip
  intervalSkipDen  : Nat := 1   -- effective non-empty tile fraction denominator (> 0)
  deriving DecidableEq, Repr, BEq

/-- v0.5 ScheduleIR parameter aliases (100% compatible with v0.3 names). -/
abbrev CostParams := Workload

/-- Six-coordinate integer schedule point:
    - `.reduction`: `(vecWidth, blockSize, unroll, itemsPerThread, 1, 0)`
    - `.gemm`:      `(BM, BN, BK, stages, warps, splitK)`
    - `.attention`: `(BR, BC, BK, warps, qResident, kvBufMode)` -/
structure SchedPoint where
  p0 : Nat
  p1 : Nat
  p2 : Nat
  p3 : Nat
  p4 : Nat
  p5 : Nat
  deriving DecidableEq, Repr, BEq

abbrev SchedulePoint := SchedPoint

/-- Closed integer interval `[lo, hi]`. -/
structure AxisRange where
  lo : Nat
  hi : Nat
  deriving DecidableEq, Repr, BEq

/-- Six-dimensional axis-aligned schedule box. -/
structure SchedBox where
  r0 : AxisRange
  r1 : AxisRange
  r2 : AxisRange
  r3 : AxisRange
  r4 : AxisRange
  r5 : AxisRange
  deriving DecidableEq, Repr, BEq

abbrev SearchSpace := SchedBox

/-- v0.5 knob helpers (all reduce to v0.3 identity values under defaults). -/
def dcWays (w : Workload) : Nat :=
  if w.dualContractFuse == 0 then 1 else max 2 w.dualContractFuse

def l2GroupDiv (w : Workload) : Nat :=
  max 1 (min 8 w.ctaGroupM)

def smemBankFactor (w : Workload) : Nat :=
  if w.swizzleLog2 == 0 then 4000 else 3200

def subwarpPack (hw : HWContract) (w : Workload) : Nat :=
  if w.subwarpThreads == 0 then 1
  else max 1 (hw.warpSize / max 1 (min hw.warpSize w.subwarpThreads))

def effRedRows (hw : HWContract) (w : Workload) : Nat :=
  if w.subwarpThreads == 0 then w.dim0
  else ceilDiv w.dim0 (subwarpPack hw w)

def maxRedVec (w : Workload) : Nat :=
  if w.fp8ElemsPer16B ≤ 8 then 4 else 16

def effSkip (val : Nat) (w : Workload) : Nat :=
  if w.intervalSkipDen == 0 || w.intervalSkipDen ≤ w.intervalSkipNum then val
  else ceilDiv (val * w.intervalSkipNum) w.intervalSkipDen

theorem effSkip_mono (w : Workload) {a b : Nat} (h : a ≤ b) :
    effSkip a w ≤ effSkip b w := by
  unfold effSkip
  split
  · exact h
  · exact ceilDiv_mono_left (Nat.mul_le_mul_right w.intervalSkipNum h)

/-- Membership of an integer in a closed `AxisRange`. -/
def inRange (x : Nat) (r : AxisRange) : Bool :=
  decide (r.lo ≤ x) && decide (x ≤ r.hi)

/-- Membership of a `SchedPoint` in a `SchedBox`. -/
def inBox (s : SchedPoint) (b : SchedBox) : Bool :=
  inRange s.p0 b.r0 && inRange s.p1 b.r1 && inRange s.p2 b.r2 &&
  inRange s.p3 b.r3 && inRange s.p4 b.r4 && inRange s.p5 b.r5

/-- Extract the lower corner of a `SchedBox`. -/
def boxLoPoint (b : SchedBox) : SchedPoint :=
  ⟨b.r0.lo, b.r1.lo, b.r2.lo, b.r3.lo, b.r4.lo, b.r5.lo⟩

/-- True iff `b` contains exactly one point `s` (`lo = hi = s.p_i` on all 6 axes). -/
def isSingletonBox (b : SchedBox) (s : SchedPoint) : Bool :=
  b.r0.lo == s.p0 && b.r0.hi == s.p0 &&
  b.r1.lo == s.p1 && b.r1.hi == s.p1 &&
  b.r2.lo == s.p2 && b.r2.hi == s.p2 &&
  b.r3.lo == s.p3 && b.r3.hi == s.p3 &&
  b.r4.lo == s.p4 && b.r4.hi == s.p4 &&
  b.r5.lo == s.p5 && b.r5.hi == s.p5

/-- True iff `b` is a singleton box (equals its own lower corner). -/
def isBoxSingleton (b : SchedBox) : Bool :=
  b.r0.lo == b.r0.hi && b.r1.lo == b.r1.hi && b.r2.lo == b.r2.hi &&
  b.r3.lo == b.r3.hi && b.r4.lo == b.r4.hi && b.r5.lo == b.r5.hi

theorem isSingletonBox_eq {b : SchedBox} {s p : SchedPoint}
    (hSing : isSingletonBox b s = true) (hIn : inBox p b = true) : p = s := by
  cases p; cases s; cases b
  simp only [isSingletonBox, inBox, inRange, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hSing hIn
  rcases hSing with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h0l, h0h⟩, h1l⟩, h1h⟩, h2l⟩, h2h⟩, h3l⟩, h3h⟩, h4l⟩, h4h⟩, h5l⟩, h5h⟩
  rcases hIn with ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
  congr <;> omega

theorem isBoxSingleton_eq {b : SchedBox} {p : SchedPoint}
    (hSing : isBoxSingleton b = true) (hIn : inBox p b = true) : p = boxLoPoint b := by
  cases p; cases b
  simp only [isBoxSingleton, boxLoPoint, inBox, inRange, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hSing hIn ⊢
  rcases hSing with ⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩
  rcases hIn with ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
  congr <;> omega

/-! ==========================================================================
    3. Alignment & Discrete Feasibility Helpers (Pow2 & Multiples)
    ========================================================================== -/

/-- Allowed powers of two up to 1024 (covers vector widths and CTA block sizes). -/
def isAllowedPow2 (x : Nat) : Bool :=
  x == 1 || x == 2 || x == 4 || x == 8 || x == 16 || x == 32 ||
  x == 64 || x == 128 || x == 256 || x == 512 || x == 1024

/-- Decidable check whether closed range `r` contains at least one allowed power of two. -/
def rangeHasPow2 (r : AxisRange) : Bool :=
  (decide (r.lo ≤ 1) && decide (1 ≤ r.hi)) ||
  (decide (r.lo ≤ 2) && decide (2 ≤ r.hi)) ||
  (decide (r.lo ≤ 4) && decide (4 ≤ r.hi)) ||
  (decide (r.lo ≤ 8) && decide (8 ≤ r.hi)) ||
  (decide (r.lo ≤ 16) && decide (16 ≤ r.hi)) ||
  (decide (r.lo ≤ 32) && decide (32 ≤ r.hi)) ||
  (decide (r.lo ≤ 64) && decide (64 ≤ r.hi)) ||
  (decide (r.lo ≤ 128) && decide (128 ≤ r.hi)) ||
  (decide (r.lo ≤ 256) && decide (256 ≤ r.hi)) ||
  (decide (r.lo ≤ 512) && decide (512 ≤ r.hi)) ||
  (decide (r.lo ≤ 1024) && decide (1024 ≤ r.hi))

theorem rangeHasPow2_sound {x : Nat} {r : AxisRange}
    (hIn : inRange x r = true) (hP : isAllowedPow2 x = true) :
    rangeHasPow2 r = true := by
  simp only [inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  simp only [isAllowedPow2, Bool.or_eq_true, beq_iff_eq] at hP
  simp only [rangeHasPow2, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  omega

/-- Bean Pattern-4 FlashAttention legal `BR` tile sizes (`{16, 32, 64, 128}`). -/
def isLegalAttnBR (x : Nat) : Bool :=
  x == 16 || x == 32 || x == 64 || x == 128

/-- Decidable check whether closed range `r` contains a legal Pattern-4 `BR` tile. -/
def rangeHasAttnBR (r : AxisRange) : Bool :=
  (decide (r.lo ≤ 16) && decide (16 ≤ r.hi)) ||
  (decide (r.lo ≤ 32) && decide (32 ≤ r.hi)) ||
  (decide (r.lo ≤ 64) && decide (64 ≤ r.hi)) ||
  (decide (r.lo ≤ 128) && decide (128 ≤ r.hi))

theorem rangeHasAttnBR_sound {x : Nat} {r : AxisRange}
    (hIn : inRange x r = true) (hBR : isLegalAttnBR x = true) :
    rangeHasAttnBR r = true := by
  simp only [inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  simp only [isLegalAttnBR, Bool.or_eq_true, beq_iff_eq] at hBR
  simp only [rangeHasAttnBR, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  omega

/-- Bean Pattern-4 FlashAttention legal `BC` tile sizes (`{16, 32, 64}`).
    Rejects illegal non-kernel-supported tiles such as `BC = 48`, `BC = 80`, or `BC = 128`. -/
def isLegalAttnBC (x : Nat) : Bool :=
  x == 16 || x == 32 || x == 64

/-- Decidable check whether closed range `r` contains a legal Pattern-4 `BC` tile. -/
def rangeHasAttnBC (r : AxisRange) : Bool :=
  (decide (r.lo ≤ 16) && decide (16 ≤ r.hi)) ||
  (decide (r.lo ≤ 32) && decide (32 ≤ r.hi)) ||
  (decide (r.lo ≤ 64) && decide (64 ≤ r.hi))

theorem rangeHasAttnBC_sound {x : Nat} {r : AxisRange}
    (hIn : inRange x r = true) (hBC : isLegalAttnBC x = true) :
    rangeHasAttnBC r = true := by
  simp only [inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  simp only [isLegalAttnBC, Bool.or_eq_true, beq_iff_eq] at hBC
  simp only [rangeHasAttnBC, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  omega

/-- Decidable check whether closed range `r` contains at least one multiple of `step > 0`. -/
def rangeHasMultiple (r : AxisRange) (step : Nat) : Bool :=
  if step == 0 then false
  else
    let nextMult := ceilDiv r.lo step * step
    decide (r.lo ≤ r.hi) && decide (nextMult ≤ r.hi)

theorem rangeHasMultiple_sound {x step : Nat} {r : AxisRange}
    (hStep : 0 < step) (hIn : inRange x r = true) (hMod : x % step = 0) :
    rangeHasMultiple r step = true := by
  simp only [inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  unfold rangeHasMultiple
  have hne : (step == 0) = false := by
    cases step with
    | zero => omega
    | succ _ => rfl
  rw [hne]
  simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · omega
  · have hx : x = step * (x / step) := by
      have hdm := Nat.div_add_mod x step
      omega
    have hcd : ceilDiv r.lo step ≤ x / step := by
      unfold ceilDiv
      rw [hne]
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hnum : r.lo + step - 1 < step * (x / step + 1) := by
        rw [Nat.mul_succ]
        omega
      have hlt : (r.lo + step - 1) / step < x / step + 1 :=
        (Nat.div_lt_iff_lt_mul hStep).2 (by rw [Nat.mul_comm]; exact hnum)
      omega
    have hmul : ceilDiv r.lo step * step ≤ (x / step) * step := Nat.mul_le_mul_right step hcd
    rw [Nat.mul_comm (x / step) step] at hmul
    omega

/-! ==========================================================================
    4. Resource Models & Hardware Legality (`isFeasible`, `boxAllInfeasible`)
    ========================================================================== -/

/-- Shared memory bytes required by a schedule point.
    For `.gemm` with `dualContractFuse > 0`, enforces exact P0-FixB dual-contract SMEM:
    `stages * (BM * BK + k * BK * BN) * elemBytes` (with `k = dcWays w`). -/
def smemBytes (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  match w.kind with
  | .reduction => (s.p1 / hw.warpSize) * 8
  | .gemm      => s.p3 * (s.p0 * s.p2 + dcWays w * s.p2 * s.p1) * w.elemBytes
  | .attention =>
      (s.p5 + 2) * s.p1 * s.p2 * w.elemBytes +
      (1 - s.p4) * s.p0 * s.p2 * w.elemBytes +
      s.p0 * 8

/-- Sound lower bound on `smemBytes` over a `SchedBox`. -/
def smemBytesLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  match w.kind with
  | .reduction => (b.r1.lo / hw.warpSize) * 8
  | .gemm      => b.r3.lo * (b.r0.lo * b.r2.lo + dcWays w * b.r2.lo * b.r1.lo) * w.elemBytes
  | .attention =>
      (b.r5.lo + 2) * b.r1.lo * b.r2.lo * w.elemBytes +
      (1 - b.r4.hi) * b.r0.lo * b.r2.lo * w.elemBytes +
      b.r0.lo * 8

theorem smemBytesLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) :
    smemBytesLB hw w b ≤ smemBytes hw w s := by
  simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  rcases hIn with ⟨⟨⟨⟨⟨⟨h0l, _⟩, ⟨h1l, _⟩⟩, ⟨h2l, _⟩⟩, ⟨h3l, _⟩⟩, ⟨_, h4h⟩⟩, ⟨h5l, _⟩⟩
  cases hk : w.kind
  · simp only [smemBytesLB, smemBytes, hk]
    exact Nat.mul_le_mul_right 8 (div_mono_left h1l)
  · simp only [smemBytesLB, smemBytes, hk]
    have hA : b.r0.lo * b.r2.lo ≤ s.p0 * s.p2 := mul_le_mul_both h0l h2l
    have hB : dcWays w * b.r2.lo * b.r1.lo ≤ dcWays w * s.p2 * s.p1 :=
      mul_le_mul_both (Nat.mul_le_mul_left (dcWays w) h2l) h1l
    have hSum : b.r0.lo * b.r2.lo + dcWays w * b.r2.lo * b.r1.lo ≤
                s.p0 * s.p2 + dcWays w * s.p2 * s.p1 :=
      Nat.add_le_add hA hB
    exact Nat.mul_le_mul_right w.elemBytes (mul_le_mul_both h3l hSum)
  · simp only [smemBytesLB, smemBytes, hk]
    have h1 : (b.r5.lo + 2) * b.r1.lo * b.r2.lo * w.elemBytes ≤
              (s.p5 + 2) * s.p1 * s.p2 * w.elemBytes := by
      have t1 : b.r5.lo + 2 ≤ s.p5 + 2 := by omega
      have t2 : (b.r5.lo + 2) * b.r1.lo ≤ (s.p5 + 2) * s.p1 := mul_le_mul_both t1 h1l
      have t3 : (b.r5.lo + 2) * b.r1.lo * b.r2.lo ≤ (s.p5 + 2) * s.p1 * s.p2 :=
        mul_le_mul_both t2 h2l
      exact Nat.mul_le_mul_right w.elemBytes t3
    have h2 : (1 - b.r4.hi) * b.r0.lo * b.r2.lo * w.elemBytes ≤
              (1 - s.p4) * s.p0 * s.p2 * w.elemBytes := by
      have t0 : 1 - b.r4.hi ≤ 1 - s.p4 := sub_anti_right h4h
      have t1 : (1 - b.r4.hi) * b.r0.lo ≤ (1 - s.p4) * s.p0 := mul_le_mul_both t0 h0l
      have t2 : (1 - b.r4.hi) * b.r0.lo * b.r2.lo ≤ (1 - s.p4) * s.p0 * s.p2 :=
        mul_le_mul_both t1 h2l
      exact Nat.mul_le_mul_right w.elemBytes t2
    have h3 : b.r0.lo * 8 ≤ s.p0 * 8 := Nat.mul_le_mul_right 8 h0l
    exact Nat.add_le_add (Nat.add_le_add h1 h2) h3

/-- Registers per thread required by a schedule point. -/
def regsPerThread (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  match w.kind with
  | .reduction => 16 + 4 * s.p3 + 2 * s.p2
  | .gemm      => 24 + ceilDiv (s.p0 * s.p1) (s.p4 * hw.warpSize) + 2 * s.p3
  | .attention =>
      24 + ceilDiv (s.p0 * (s.p2 + s.p1) + (s.p4 * s.p0 * s.p2 * w.elemBytes) / 4) (s.p3 * hw.warpSize) + 4 * s.p5

/-- Sound lower bound on `regsPerThread` over a `SchedBox`. -/
def regsPerThreadLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  match w.kind with
  | .reduction => 16 + 4 * b.r3.lo + 2 * b.r2.lo
  | .gemm      => 24 + ceilDiv (b.r0.lo * b.r1.lo) (b.r4.hi * hw.warpSize) + 2 * b.r3.lo
  | .attention =>
      24 + ceilDiv (b.r0.lo * (b.r2.lo + b.r1.lo) + (b.r4.lo * b.r0.lo * b.r2.lo * w.elemBytes) / 4)
                   (b.r3.hi * hw.warpSize) + 4 * b.r5.lo

/-- Threads per CTA for a schedule point. -/
def threadsPerCta (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  match w.kind with
  | .reduction => s.p1
  | .gemm      => s.p4 * hw.warpSize
  | .attention => s.p3 * hw.warpSize

/-- Sound lower bound on `threadsPerCta` over a `SchedBox`. -/
def threadsPerCtaLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  match w.kind with
  | .reduction => b.r1.lo
  | .gemm      => b.r4.lo * hw.warpSize
  | .attention => b.r3.lo * hw.warpSize

/-- Warps per CTA for a schedule point. -/
def warpsPerCta (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  match w.kind with
  | .reduction => s.p1 / hw.warpSize
  | .gemm      => s.p4
  | .attention => s.p3

/-- Sound lower bound on `warpsPerCta` over a `SchedBox`. -/
def warpsPerCtaLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  match w.kind with
  | .reduction => b.r1.lo / hw.warpSize
  | .gemm      => b.r4.lo
  | .attention => b.r3.lo

/-- Exact hardware & resource legality check for a schedule point. -/
def isFeasible (hw : HWContract) (w : Workload) (s : SchedPoint) : Bool :=
  hwValid hw &&
  (!w.requireTc || hw.supportsTcMma) &&
  (!w.requireAsync || hw.supportsCpAsync) &&
  decide (smemBytes hw w s ≤ hw.maxSmemPerBlock) &&
  decide (regsPerThread hw w s ≤ hw.maxRegsPerThread) &&
  decide (threadsPerCta hw w s * regsPerThread hw w s ≤ hw.maxRegsPerBlock) &&
  match w.kind with
  | .reduction =>
      isAllowedPow2 s.p0 && decide (1 ≤ s.p0) && decide (s.p0 ≤ maxRedVec w) &&
      decide (s.p0 * w.elemBytes ≤ 16) && decide (w.dim1 % s.p0 == 0) &&
      isAllowedPow2 s.p1 && decide (hw.warpSize ≤ s.p1) &&
      decide (s.p1 ≤ hw.maxThreadsPerCta) && decide (s.p1 / hw.warpSize ≤ hw.maxWarpsPerCta) &&
      decide (1 ≤ s.p2) && decide (s.p2 ≤ 8) &&
      decide (1 ≤ s.p3) && decide (s.p3 ≤ 16) && decide (s.p3 % s.p0 == 0) &&
      decide (s.p4 == 1) && decide (s.p5 == 0)
  | .gemm =>
      decide (16 ≤ s.p0) && decide (s.p0 % 16 == 0) &&
      decide (16 ≤ s.p1) && decide (s.p1 % 16 == 0) &&
      decide (16 ≤ s.p2) && decide (s.p2 % 16 == 0) &&
      decide (1 ≤ s.p3) && decide (s.p3 ≤ 6) &&
      (decide (s.p3 < 3) || hw.supportsCpAsync) &&
      decide (1 ≤ s.p4) && decide (s.p4 ≤ hw.maxWarpsPerCta) &&
      decide (s.p4 * hw.warpSize ≤ hw.maxThreadsPerCta) &&
      decide (1 ≤ s.p5) && decide (s.p5 ≤ 8)
  | .attention =>
      isLegalAttnBR s.p0 &&
      isLegalAttnBC s.p1 &&
      decide (16 ≤ s.p2) && decide (s.p2 % 16 == 0) &&
      decide (s.p2 ≤ w.dim3) && decide (w.dim3 % s.p2 == 0) &&
      decide (1 ≤ s.p3) && decide (s.p3 ≤ hw.maxWarpsPerCta) &&
      decide (s.p3 * hw.warpSize ≤ hw.maxThreadsPerCta) &&
      decide (s.p0 == s.p3 * 16) &&
      decide (s.p4 ≤ 1) &&
      decide (s.p5 ≤ 2) &&
      (decide (s.p5 == 0) || hw.supportsCpAsync)

theorem regsPerThreadLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) (hFeas : isFeasible hw w s = true) :
    regsPerThreadLB hw w b ≤ regsPerThread hw w s := by
  simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  rcases hIn with ⟨⟨⟨⟨⟨⟨h0l, _⟩, ⟨h1l, _⟩⟩, ⟨h2l, _⟩⟩, ⟨h3l, h3h⟩⟩, ⟨h4l, h4h⟩⟩, ⟨h5l, _⟩⟩
  simp only [isFeasible, hwValid, Bool.and_eq_true, decide_eq_true_eq] at hFeas
  rcases hFeas with ⟨⟨⟨⟨⟨⟨hHw, _⟩, _⟩, _⟩, _⟩, _⟩, hKind⟩
  rcases hHw with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hWarpPos⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
  cases hk : w.kind
  · simp only [regsPerThreadLB, regsPerThread, hk]
    omega
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp4Pos : 0 < s.p4 := by omega
    have hDenPos : 0 < s.p4 * hw.warpSize := Nat.mul_pos hp4Pos hWarpPos
    have hDenLe : s.p4 * hw.warpSize ≤ b.r4.hi * hw.warpSize := Nat.mul_le_mul_right hw.warpSize h4h
    have hNumLe : b.r0.lo * b.r1.lo ≤ s.p0 * s.p1 := mul_le_mul_both h0l h1l
    have hc1 := ceilDiv_mono_left (b := b.r4.hi * hw.warpSize) hNumLe
    have hc2 := ceilDiv_anti_right (a := s.p0 * s.p1) hDenPos hDenLe
    have hc := Nat.le_trans hc1 hc2
    simp only [regsPerThreadLB, regsPerThread, hk]
    omega
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp3Pos : 0 < s.p3 := by omega
    have hDenPos : 0 < s.p3 * hw.warpSize := Nat.mul_pos hp3Pos hWarpPos
    have hDenLe : s.p3 * hw.warpSize ≤ b.r3.hi * hw.warpSize := Nat.mul_le_mul_right hw.warpSize h3h
    have hNumLe : b.r0.lo * (b.r2.lo + b.r1.lo) + (b.r4.lo * b.r0.lo * b.r2.lo * w.elemBytes) / 4 ≤
                  s.p0 * (s.p2 + s.p1) + (s.p4 * s.p0 * s.p2 * w.elemBytes) / 4 := by
      have t1 : b.r0.lo * (b.r2.lo + b.r1.lo) ≤ s.p0 * (s.p2 + s.p1) :=
        mul_le_mul_both h0l (Nat.add_le_add h2l h1l)
      have t2a : b.r4.lo * b.r0.lo * b.r2.lo * w.elemBytes ≤ s.p4 * s.p0 * s.p2 * w.elemBytes :=
        Nat.mul_le_mul_right w.elemBytes (mul_le_mul_both (mul_le_mul_both h4l h0l) h2l)
      have t2 := div_mono_left (b := 4) t2a
      exact Nat.add_le_add t1 t2
    have hc1 := ceilDiv_mono_left (b := b.r3.hi * hw.warpSize) hNumLe
    have hc2 := ceilDiv_anti_right (a := s.p0 * (s.p2 + s.p1) + (s.p4 * s.p0 * s.p2 * w.elemBytes) / 4) hDenPos hDenLe
    have hc := Nat.le_trans hc1 hc2
    simp only [regsPerThreadLB, regsPerThread, hk]
    omega

theorem threadsPerCtaLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) :
    threadsPerCtaLB hw w b ≤ threadsPerCta hw w s := by
  simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  rcases hIn with ⟨⟨⟨⟨⟨_, ⟨h1l, _⟩⟩, _⟩, ⟨h3l, _⟩⟩, ⟨h4l, _⟩⟩, _⟩
  cases hk : w.kind
  · simp only [threadsPerCtaLB, threadsPerCta, hk]; exact h1l
  · simp only [threadsPerCtaLB, threadsPerCta, hk]; exact Nat.mul_le_mul_right hw.warpSize h4l
  · simp only [threadsPerCtaLB, threadsPerCta, hk]; exact Nat.mul_le_mul_right hw.warpSize h3l

theorem warpsPerCtaLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) :
    warpsPerCtaLB hw w b ≤ warpsPerCta hw w s := by
  simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  rcases hIn with ⟨⟨⟨⟨⟨_, ⟨h1l, _⟩⟩, _⟩, ⟨h3l, _⟩⟩, ⟨h4l, _⟩⟩, _⟩
  cases hk : w.kind
  · simp only [warpsPerCtaLB, warpsPerCta, hk]; exact div_mono_left h1l
  · simp only [warpsPerCtaLB, warpsPerCta, hk]; exact h4l
  · simp only [warpsPerCtaLB, warpsPerCta, hk]; exact h3l

/-- Discrete resident CTAs per SM limited by architectural block cap, SMEM, registers, and warps. -/
def ctasPerSm (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  let smemCap := capDiv hw.maxSmemPerSm (smemBytes hw w s) hw.maxBlocksPerSm
  let regCap  := capDiv hw.maxRegsPerBlock (threadsPerCta hw w s * regsPerThread hw w s) hw.maxBlocksPerSm
  let warpCap := capDiv hw.maxWarpsPerSm (warpsPerCta hw w s) hw.maxBlocksPerSm
  max 1 (min hw.maxBlocksPerSm (min smemCap (min regCap warpCap)))

/-- Sound upper bound on `ctasPerSm` over a `SchedBox`. -/
def ctasPerSmUB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  let smemCap := capDiv hw.maxSmemPerSm (smemBytesLB hw w b) hw.maxBlocksPerSm
  let regCap  := capDiv hw.maxRegsPerBlock (threadsPerCtaLB hw w b * regsPerThreadLB hw w b) hw.maxBlocksPerSm
  let warpCap := capDiv hw.maxWarpsPerSm (warpsPerCtaLB hw w b) hw.maxBlocksPerSm
  max 1 (min hw.maxBlocksPerSm (min smemCap (min regCap warpCap)))

theorem ctasPerSmUB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) (hFeas : isFeasible hw w s = true) :
    ctasPerSm hw w s ≤ ctasPerSmUB hw w b := by
  have hSmem := smemBytesLB_sound hw w b s hIn
  have hRegs := regsPerThreadLB_sound hw w b s hIn hFeas
  have hThr  := threadsPerCtaLB_sound hw w b s hIn
  have hWarp := warpsPerCtaLB_sound hw w b s hIn
  have hCtaR := mul_le_mul_both hThr hRegs
  have c1 := capDiv_anti_usage (limit := hw.maxSmemPerSm) (maxCap := hw.maxBlocksPerSm) hSmem
  have c2 := capDiv_anti_usage (limit := hw.maxRegsPerBlock) (maxCap := hw.maxBlocksPerSm) hCtaR
  have c3 := capDiv_anti_usage (limit := hw.maxWarpsPerSm) (maxCap := hw.maxBlocksPerSm) hWarp
  unfold ctasPerSm ctasPerSmUB
  exact max_le_max (Nat.le_refl 1) (min_le_min (Nat.le_refl hw.maxBlocksPerSm) (min_le_min c1 (min_le_min c2 c3)))

/-- Total CTAs launched by a schedule point (incorporating subwarp packing for `.reduction`). -/
def effNumCtas (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  match w.kind with
  | .reduction => effRedRows hw w * ceilDiv w.dim1 (s.p1 * s.p3)
  | .gemm      => ceilDiv w.dim0 s.p0 * ceilDiv w.dim1 s.p1 * s.p5
  | .attention => w.dim0 * ceilDiv w.dim1 s.p0

/-- Total CTAs launched by a schedule point (v0.3 compatibility wrapper). -/
def numCtas (w : Workload) (s : SchedPoint) : Nat :=
  match w.kind with
  | .reduction => w.dim0 * ceilDiv w.dim1 (s.p1 * s.p3)
  | .gemm      => ceilDiv w.dim0 s.p0 * ceilDiv w.dim1 s.p1 * s.p5
  | .attention => w.dim0 * ceilDiv w.dim1 s.p0

/-- Sound lower bound on `effNumCtas` over a `SchedBox`. -/
def effMinCtasLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  match w.kind with
  | .reduction => effRedRows hw w * ceilDiv w.dim1 (b.r1.hi * b.r3.hi)
  | .gemm      => ceilDiv w.dim0 b.r0.hi * ceilDiv w.dim1 b.r1.hi * b.r5.lo
  | .attention => w.dim0 * ceilDiv w.dim1 b.r0.hi

/-- Sound lower bound on `numCtas` over a `SchedBox`. -/
def minCtasLB (w : Workload) (b : SchedBox) : Nat :=
  match w.kind with
  | .reduction => w.dim0 * ceilDiv w.dim1 (b.r1.hi * b.r3.hi)
  | .gemm      => ceilDiv w.dim0 b.r0.hi * ceilDiv w.dim1 b.r1.hi * b.r5.lo
  | .attention => w.dim0 * ceilDiv w.dim1 b.r0.hi

theorem effMinCtasLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) (hFeas : isFeasible hw w s = true) :
    effMinCtasLB hw w b ≤ effNumCtas hw w s := by
  simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  rcases hIn with ⟨⟨⟨⟨⟨⟨_, h0h⟩, ⟨_, h1h⟩⟩, _⟩, ⟨_, h3h⟩⟩, _⟩, ⟨h5l, _⟩⟩
  simp only [isFeasible, hwValid, Bool.and_eq_true, decide_eq_true_eq] at hFeas
  rcases hFeas with ⟨⟨⟨⟨⟨⟨hHw, _⟩, _⟩, _⟩, _⟩, _⟩, hKind⟩
  rcases hHw with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hWarpPos⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
  cases hk : w.kind
  · simp only [hk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp1Pos : 0 < s.p1 := by omega
    have hp3Pos : 0 < s.p3 := by omega
    simp only [effMinCtasLB, effNumCtas, hk]
    exact Nat.mul_le_mul_left (effRedRows hw w) (ceilDiv_anti_right (Nat.mul_pos hp1Pos hp3Pos) (mul_le_mul_both h1h h3h))
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp0Pos : 0 < s.p0 := by omega
    have hp1Pos : 0 < s.p1 := by omega
    have hm := ceilDiv_anti_right (a := w.dim0) hp0Pos h0h
    have hn := ceilDiv_anti_right (a := w.dim1) hp1Pos h1h
    simp only [effMinCtasLB, effNumCtas, hk]
    exact mul_le_mul_both (mul_le_mul_both hm hn) h5l
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hBR, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    simp only [isLegalAttnBR, Bool.or_eq_true, beq_iff_eq] at hBR
    have hp0Pos : 0 < s.p0 := by omega
    simp only [effMinCtasLB, effNumCtas, hk]
    exact Nat.mul_le_mul_left w.dim0 (ceilDiv_anti_right hp0Pos h0h)

theorem minCtasLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) (hFeas : isFeasible hw w s = true) :
    minCtasLB w b ≤ numCtas w s := by
  simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  rcases hIn with ⟨⟨⟨⟨⟨⟨_, h0h⟩, ⟨_, h1h⟩⟩, _⟩, ⟨_, h3h⟩⟩, _⟩, ⟨h5l, _⟩⟩
  simp only [isFeasible, hwValid, Bool.and_eq_true, decide_eq_true_eq] at hFeas
  rcases hFeas with ⟨⟨⟨⟨⟨⟨hHw, _⟩, _⟩, _⟩, _⟩, _⟩, hKind⟩
  rcases hHw with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hWarpPos⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
  cases hk : w.kind
  · simp only [hk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp1Pos : 0 < s.p1 := by omega
    have hp3Pos : 0 < s.p3 := by omega
    simp only [minCtasLB, numCtas, hk]
    exact Nat.mul_le_mul_left w.dim0 (ceilDiv_anti_right (Nat.mul_pos hp1Pos hp3Pos) (mul_le_mul_both h1h h3h))
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp0Pos : 0 < s.p0 := by omega
    have hp1Pos : 0 < s.p1 := by omega
    have hm := ceilDiv_anti_right (a := w.dim0) hp0Pos h0h
    have hn := ceilDiv_anti_right (a := w.dim1) hp1Pos h1h
    simp only [minCtasLB, numCtas, hk]
    exact mul_le_mul_both (mul_le_mul_both hm hn) h5l
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hBR, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    simp only [isLegalAttnBR, Bool.or_eq_true, beq_iff_eq] at hBR
    have hp0Pos : 0 < s.p0 := by omega
    simp only [minCtasLB, numCtas, hk]
    exact Nat.mul_le_mul_left w.dim0 (ceilDiv_anti_right hp0Pos h0h)

/-- Discrete GPU execution waves: `⌈effNumCtas / (smCount * ctasPerSm)⌉`. -/
def execWaves (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  ceilDiv (effNumCtas hw w s) (hw.smCount * ctasPerSm hw w s)

/-- Sound lower bound on `execWaves` over a `SchedBox`. -/
def execWavesLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  ceilDiv (effMinCtasLB hw w b) (hw.smCount * ctasPerSmUB hw w b)

theorem execWavesLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) (hFeas : isFeasible hw w s = true) :
    execWavesLB hw w b ≤ execWaves hw w s := by
  have hMinCtas := effMinCtasLB_sound hw w b s hIn hFeas
  have hCtaUB   := ctasPerSmUB_sound hw w b s hIn hFeas
  have hFeas' := hFeas
  simp only [isFeasible, hwValid, Bool.and_eq_true, decide_eq_true_eq] at hFeas'
  rcases hFeas' with ⟨⟨⟨⟨⟨⟨hHw, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
  rcases hHw with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hSmPos, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
  have hCtaPos : 0 < ctasPerSm hw w s := by
    unfold ctasPerSm
    exact Nat.lt_of_lt_of_le (by omega) (Nat.le_max_left 1 _)
  have hDenPos : 0 < hw.smCount * ctasPerSm hw w s := Nat.mul_pos hSmPos hCtaPos
  have hDenLe  : hw.smCount * ctasPerSm hw w s ≤ hw.smCount * ctasPerSmUB hw w b :=
    Nat.mul_le_mul_left hw.smCount hCtaUB
  unfold execWavesLB execWaves
  exact Nat.le_trans (ceilDiv_mono_left hMinCtas) (ceilDiv_anti_right hDenPos hDenLe)

/-- Snap an integer range `[lo, hi]` inward to multiples of `step > 0`. -/
def tightRangeMult (r : AxisRange) (step : Nat) : AxisRange :=
  ⟨ceilDiv r.lo step * step, (r.hi / step) * step⟩

theorem tightRangeMult_sound {x step : Nat} {r : AxisRange}
    (hStep : 0 < step) (hIn : inRange x r = true) (hMod : x % step = 0) :
    inRange x (tightRangeMult r step) = true := by
  simp only [inRange, tightRangeMult, Bool.and_eq_true, decide_eq_true_eq] at hIn ⊢
  have hx : x = step * (x / step) := by
    have hdm := Nat.div_add_mod x step
    omega
  constructor
  · have hcd : ceilDiv r.lo step ≤ x / step := by
      unfold ceilDiv
      have hne : (step == 0) = false := by
        cases step with
        | zero => omega
        | succ _ => rfl
      rw [hne]
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hnum : r.lo + step - 1 < step * (x / step + 1) := by
        rw [Nat.mul_succ]
        omega
      have hlt : (r.lo + step - 1) / step < x / step + 1 :=
        (Nat.div_lt_iff_lt_mul hStep).2 (by rw [Nat.mul_comm]; exact hnum)
      omega
    have hmul : ceilDiv r.lo step * step ≤ (x / step) * step := Nat.mul_le_mul_right step hcd
    rw [Nat.mul_comm (x / step) step, ← hx] at hmul
    exact decide_eq_true hmul
  · have hdiv : x / step ≤ r.hi / step := div_mono_left hIn.2
    have hmul : (x / step) * step ≤ (r.hi / step) * step := Nat.mul_le_mul_right step hdiv
    rw [Nat.mul_comm (x / step) step, ← hx] at hmul
    exact decide_eq_true hmul

/-- Snap an integer range `[lo, hi]` inward to the tightest sub-interval spanning allowed
    discrete values `vals` (returns empty `⟨1, 0⟩` if no `v ∈ vals` lies in `[lo, hi]`). -/
def tightRangeList (r : AxisRange) (vals : List Nat) : AxisRange :=
  let ins := vals.filter (fun v => inRange v r)
  match ins with
  | [] => ⟨1, 0⟩
  | hd :: tl =>
      ⟨tl.foldl min hd, tl.foldl max hd⟩

theorem foldl_min_le_init (xs : List Nat) (init : Nat) :
    xs.foldl min init ≤ init := by
  induction xs generalizing init with
  | nil => exact Nat.le_refl _
  | cons a tl ih =>
    simp only [List.foldl_cons]
    exact Nat.le_trans (ih (min init a)) (Nat.min_le_left _ _)

theorem init_le_foldl_max (xs : List Nat) (init : Nat) :
    init ≤ xs.foldl max init := by
  induction xs generalizing init with
  | nil => exact Nat.le_refl _
  | cons a tl ih =>
    simp only [List.foldl_cons]
    exact Nat.le_trans (Nat.le_max_left _ _) (ih (max init a))

theorem foldl_min_le_mem {x init : Nat} {xs : List Nat}
    (h : x = init ∨ x ∈ xs) : xs.foldl min init ≤ x := by
  induction xs generalizing init with
  | nil =>
    rcases h with rfl | hm
    · exact Nat.le_refl _
    · cases hm
  | cons a tl ih =>
    simp only [List.foldl_cons]
    rcases h with rfl | hm
    · exact Nat.le_trans (foldl_min_le_init tl (min x a)) (Nat.min_le_left _ _)
    · cases hm with
      | head => exact Nat.le_trans (foldl_min_le_init tl (min init x)) (Nat.min_le_right _ _)
      | tail _ hmem => exact ih (Or.inr hmem)

theorem mem_le_foldl_max {x init : Nat} {xs : List Nat}
    (h : x = init ∨ x ∈ xs) : x ≤ xs.foldl max init := by
  induction xs generalizing init with
  | nil =>
    rcases h with rfl | hm
    · exact Nat.le_refl _
    · cases hm
  | cons a tl ih =>
    simp only [List.foldl_cons]
    rcases h with rfl | hm
    · exact Nat.le_trans (Nat.le_max_left _ _) (init_le_foldl_max tl (max x a))
    · cases hm with
      | head => exact Nat.le_trans (Nat.le_max_right _ _) (init_le_foldl_max tl (max init x))
      | tail _ hmem => exact ih (Or.inr hmem)

theorem tightRangeList_sound {x : Nat} {r : AxisRange} {vals : List Nat}
    (hIn : inRange x r = true) (hMem : x ∈ vals) :
    inRange x (tightRangeList r vals) = true := by
  have hInF : x ∈ vals.filter (fun v => inRange v r) := List.mem_filter.2 ⟨hMem, hIn⟩
  unfold tightRangeList
  cases hF : vals.filter (fun v => inRange v r) with
  | nil => rw [hF] at hInF; cases hInF
  | cons hd tl =>
    rw [hF] at hInF
    have hOr : x = hd ∨ x ∈ tl := by
      cases hInF with
      | head => exact Or.inl rfl
      | tail _ hm => exact Or.inr hm
    simp only [inRange, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨foldl_min_le_mem hOr, mem_le_foldl_max hOr⟩

def pow2Vals : List Nat := [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
def attnBRVals : List Nat := [16, 32, 64, 128]
def attnBCVals : List Nat := [16, 32, 64]

theorem mem_pow2Vals_of_isAllowedPow2 {x : Nat} (h : isAllowedPow2 x = true) : x ∈ pow2Vals := by
  simp only [isAllowedPow2, Bool.or_eq_true, beq_iff_eq] at h
  rcases h with (((((((((rfl | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl <;>
    simp [pow2Vals]

theorem mem_attnBRVals_of_isLegalAttnBR {x : Nat} (h : isLegalAttnBR x = true) : x ∈ attnBRVals := by
  simp only [isLegalAttnBR, Bool.or_eq_true, beq_iff_eq] at h
  rcases h with ((rfl | rfl) | rfl) | rfl <;> simp [attnBRVals]

theorem mem_attnBCVals_of_isLegalAttnBC {x : Nat} (h : isLegalAttnBC x = true) : x ∈ attnBCVals := by
  simp only [isLegalAttnBC, Bool.or_eq_true, beq_iff_eq] at h
  rcases h with (rfl | rfl) | rfl <;> simp [attnBCVals]

/-- Workload-aware sound box tightening: snaps pow2, Pattern-4 BR/BC, and multiple-of-16
    tile axes inward without discarding any feasible schedule point. -/
def tightBox (w : Workload) (b : SchedBox) : SchedBox :=
  match w.kind with
  | .reduction =>
      ⟨tightRangeList b.r0 pow2Vals, tightRangeList b.r1 pow2Vals, b.r2, b.r3, b.r4, b.r5⟩
  | .gemm =>
      ⟨tightRangeMult b.r0 16, tightRangeMult b.r1 16, tightRangeMult b.r2 16, b.r3, b.r4, b.r5⟩
  | .attention =>
      ⟨tightRangeList b.r0 attnBRVals, tightRangeList b.r1 attnBCVals, tightRangeMult b.r2 16, b.r3, b.r4, b.r5⟩

theorem tightBox_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) (hFeas : isFeasible hw w s = true) :
    inBox s (tightBox w b) = true := by
  have hIn' := hIn
  simp only [inBox, Bool.and_eq_true] at hIn'
  rcases hIn' with ⟨⟨⟨⟨⟨i0, i1⟩, i2⟩, i3⟩, i4⟩, i5⟩
  simp only [isFeasible, Bool.and_eq_true] at hFeas
  rcases hFeas with ⟨_, hKind⟩
  cases hk : w.kind
  · simp only [hk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hP0, _⟩, _⟩, _⟩, _⟩, hP1⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    simp only [tightBox, hk, inBox, Bool.and_eq_true]
    exact ⟨⟨⟨⟨⟨tightRangeList_sound i0 (mem_pow2Vals_of_isAllowedPow2 hP0),
               tightRangeList_sound i1 (mem_pow2Vals_of_isAllowedPow2 hP1)⟩, i2⟩, i3⟩, i4⟩, i5⟩
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, h0m⟩, _⟩, h1m⟩, _⟩, h2m⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    simp only [tightBox, hk, inBox, Bool.and_eq_true]
    exact ⟨⟨⟨⟨⟨tightRangeMult_sound (by omega) i0 h0m,
               tightRangeMult_sound (by omega) i1 h1m⟩,
               tightRangeMult_sound (by omega) i2 h2m⟩, i3⟩, i4⟩, i5⟩
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hBR, hBC⟩, _⟩, h2m⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    simp only [tightBox, hk, inBox, Bool.and_eq_true]
    exact ⟨⟨⟨⟨⟨tightRangeList_sound i0 (mem_attnBRVals_of_isLegalAttnBR hBR),
               tightRangeList_sound i1 (mem_attnBCVals_of_isLegalAttnBC hBC)⟩,
               tightRangeMult_sound (by omega) i2 h2m⟩, i3⟩, i4⟩, i5⟩

/-- Decidable check whether a `SchedBox` is empty (`lo > hi` on any axis). -/
def isBoxEmpty (b : SchedBox) : Bool :=
  decide (b.r0.hi < b.r0.lo) || decide (b.r1.hi < b.r1.lo) || decide (b.r2.hi < b.r2.lo) ||
  decide (b.r3.hi < b.r3.lo) || decide (b.r4.hi < b.r4.lo) || decide (b.r5.hi < b.r5.lo)

/-- Sound box-level infeasibility checker (on raw box): if `boxAllInfeasibleRaw hw w b = true`,
    then NO schedule point in `b` is feasible. -/
def boxAllInfeasibleRaw (hw : HWContract) (w : Workload) (b : SchedBox) : Bool :=
  isBoxEmpty b ||
  !hwValid hw ||
  (w.requireTc && !hw.supportsTcMma) ||
  (w.requireAsync && !hw.supportsCpAsync) ||
  decide (hw.maxSmemPerBlock < smemBytesLB hw w b) ||
  decide (hw.maxRegsPerThread < regsPerThreadLB hw w b) ||
  decide (hw.maxRegsPerBlock < threadsPerCtaLB hw w b * regsPerThreadLB hw w b) ||
  (isBoxSingleton b && !isFeasible hw w (boxLoPoint b)) ||
  match w.kind with
  | .reduction =>
      !rangeHasPow2 b.r0 || decide (b.r0.hi < 1) || decide (maxRedVec w < b.r0.lo) ||
      decide (16 < b.r0.lo * w.elemBytes) ||
      !rangeHasPow2 b.r1 || decide (b.r1.hi < hw.warpSize) ||
      decide (hw.maxThreadsPerCta < b.r1.lo) ||
      decide (hw.maxWarpsPerCta < b.r1.lo / hw.warpSize) ||
      decide (b.r2.hi < 1) || decide (8 < b.r2.lo) ||
      decide (b.r3.hi < 1) || decide (16 < b.r3.lo) || decide (b.r3.hi < b.r0.lo) ||
      decide (b.r4.hi < 1) || decide (1 < b.r4.lo) || decide (0 < b.r5.lo)
  | .gemm =>
      !rangeHasMultiple b.r0 16 || decide (b.r0.hi < 16) ||
      !rangeHasMultiple b.r1 16 || decide (b.r1.hi < 16) ||
      !rangeHasMultiple b.r2 16 || decide (b.r2.hi < 16) ||
      decide (b.r3.hi < 1) || decide (6 < b.r3.lo) ||
      (decide (3 ≤ b.r3.lo) && !hw.supportsCpAsync) ||
      decide (b.r4.hi < 1) || decide (hw.maxWarpsPerCta < b.r4.lo) ||
      decide (hw.maxThreadsPerCta < b.r4.lo * hw.warpSize) ||
      decide (b.r5.hi < 1) || decide (8 < b.r5.lo)
  | .attention =>
      !rangeHasAttnBR b.r0 || decide (b.r0.hi < 16) || decide (128 < b.r0.lo) ||
      !rangeHasAttnBC b.r1 || decide (b.r1.hi < 16) || decide (64 < b.r1.lo) ||
      !rangeHasMultiple b.r2 16 || decide (b.r2.hi < 16) ||
      decide (w.dim3 < b.r2.lo) ||
      decide (b.r3.hi < 1) || decide (hw.maxWarpsPerCta < b.r3.lo) ||
      decide (hw.maxThreadsPerCta < b.r3.lo * hw.warpSize) ||
      decide (b.r0.hi < b.r3.lo * 16) || decide (b.r3.hi * 16 < b.r0.lo) ||
      decide (1 < b.r4.lo) ||
      decide (2 < b.r5.lo) ||
      (decide (1 ≤ b.r5.lo) && !hw.supportsCpAsync)

theorem boxAllInfeasibleRaw_sound (hw : HWContract) (w : Workload) (b : SchedBox)
    (hInf : boxAllInfeasibleRaw hw w b = true) :
    ∀ s, inBox s b = true → isFeasible hw w s = false := by
  intro s hIn
  cases hFeas : isFeasible hw w s
  · rfl
  · exfalso
    have hSmemLB : smemBytesLB hw w b ≤ smemBytes hw w s := smemBytesLB_sound hw w b s hIn
    have hRegsLB : regsPerThreadLB hw w b ≤ regsPerThread hw w s := regsPerThreadLB_sound hw w b s hIn hFeas
    have hThrLB  : threadsPerCtaLB hw w b ≤ threadsPerCta hw w s := threadsPerCtaLB_sound hw w b s hIn
    have hBlkRegLB : threadsPerCtaLB hw w b * regsPerThreadLB hw w b ≤
                     threadsPerCta hw w s * regsPerThread hw w s :=
      mul_le_mul_both hThrLB hRegsLB
    have hIn' := hIn
    simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn'
    rcases hIn' with ⟨⟨⟨⟨⟨⟨h0l, h0h⟩, ⟨h1l, h1h⟩⟩, ⟨h2l, h2h⟩⟩, ⟨h3l, h3h⟩⟩, ⟨h4l, h4h⟩⟩, ⟨h5l, h5h⟩⟩
    have hFeas' := hFeas
    simp only [isFeasible, Bool.and_eq_true, decide_eq_true_eq] at hFeas'
    rcases hFeas' with ⟨⟨⟨⟨⟨⟨hHw, hTc⟩, hAs⟩, hSmem⟩, hRegs⟩, hBlkRegs⟩, hKind⟩
    unfold boxAllInfeasibleRaw at hInf
    simp only [Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hInf
    rcases hInf with (((((((hEmpty | hBadHw) | hNoTc) | hNoAs) | hBadSmem) | hBadRegs) | hBadBlkReg) | hSing) | hKindInf
    · simp only [isBoxEmpty, Bool.or_eq_true, decide_eq_true_eq] at hEmpty
      omega
    · rw [hHw] at hBadHw; cases hBadHw
    · rcases hNoTc with ⟨hReq, hNo⟩
      simp [hReq, hNo] at hTc
    · rcases hNoAs with ⟨hReq, hNo⟩
      simp [hReq, hNo] at hAs
    · omega
    · omega
    · omega
    · rcases hSing with ⟨hS, hNotF⟩
      have hEq := isBoxSingleton_eq hS hIn
      rw [← hEq] at hNotF
      rw [hFeas] at hNotF; cases hNotF
    · cases hk : w.kind
      · simp only [hk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
        simp only [hk, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hKindInf
        rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hP0, h0ge1⟩, h0le4⟩, hVecB⟩, _⟩, hP1⟩, h1geW⟩, h1leT⟩, h1divW⟩, h2ge1⟩, h2le8⟩, h3ge1⟩, h3le16⟩, h3mod0⟩, h4eq1⟩, h5eq0⟩
        have hPow0 : rangeHasPow2 b.r0 = true :=
          rangeHasPow2_sound (by simp [inRange, h0l, h0h]) hP0
        have hPow1 : rangeHasPow2 b.r1 = true :=
          rangeHasPow2_sound (by simp [inRange, h1l, h1h]) hP1
        have hDivMono : b.r1.lo / hw.warpSize ≤ s.p1 / hw.warpSize := div_mono_left h1l
        have hVecMul : b.r0.lo * w.elemBytes ≤ s.p0 * w.elemBytes := Nat.mul_le_mul_right w.elemBytes h0l
        have h0le3 : s.p0 ≤ s.p3 := by
          have hdm := Nat.div_add_mod s.p3 s.p0
          cases hq : s.p3 / s.p0 with
          | zero => rw [hq, h3mod0] at hdm; omega
          | succ k =>
            have hmul : s.p0 * 1 ≤ s.p0 * (k + 1) := Nat.mul_le_mul_left s.p0 (by omega)
            rw [hq] at hdm
            omega
        rcases hKindInf with ((((((((((((((h|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h
        · rw [hPow0] at h; cases h
        · omega
        · omega
        · omega
        · rw [hPow1] at h; cases h
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
      · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
        simp only [hk, Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hKindInf
        rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h0ge, h0m⟩, h1ge⟩, h1m⟩, h2ge⟩, h2m⟩, h3ge⟩, h3le⟩, h3as⟩, h4ge⟩, h4le⟩, h4thr⟩, h5ge⟩, h5le⟩
        have hM0 : rangeHasMultiple b.r0 16 = true :=
          rangeHasMultiple_sound (by omega) (by simp [inRange, h0l, h0h]) h0m
        have hM1 : rangeHasMultiple b.r1 16 = true :=
          rangeHasMultiple_sound (by omega) (by simp [inRange, h1l, h1h]) h1m
        have hM2 : rangeHasMultiple b.r2 16 = true :=
          rangeHasMultiple_sound (by omega) (by simp [inRange, h2l, h2h]) h2m
        have hThrM : b.r4.lo * hw.warpSize ≤ s.p4 * hw.warpSize := Nat.mul_le_mul_right hw.warpSize h4l
        rcases hKindInf with ((((((((((((h|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h
        · rw [hM0] at h; cases h
        · omega
        · rw [hM1] at h; cases h
        · omega
        · rw [hM2] at h; cases h
        · omega
        · omega
        · omega
        · rcases h with ⟨h3lo, hNoAs⟩
          rcases h3as with hlt | hSup
          · omega
          · rw [hSup] at hNoAs; cases hNoAs
        · omega
        · omega
        · omega
        · omega
        · omega
      · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
        simp only [hk, Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hKindInf
        rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hBR, hBC⟩, h2ge⟩, h2m⟩, h2leD⟩, _⟩, h3ge⟩, h3le⟩, h3thr⟩, h0eq3⟩, h4le⟩, h5le⟩, h5as⟩
        have hR0 : rangeHasAttnBR b.r0 = true :=
          rangeHasAttnBR_sound (by simp [inRange, h0l, h0h]) hBR
        have hR1 : rangeHasAttnBC b.r1 = true :=
          rangeHasAttnBC_sound (by simp [inRange, h1l, h1h]) hBC
        have hM2 : rangeHasMultiple b.r2 16 = true :=
          rangeHasMultiple_sound (by omega) (by simp [inRange, h2l, h2h]) h2m
        simp only [isLegalAttnBR, Bool.or_eq_true, beq_iff_eq] at hBR
        simp only [isLegalAttnBC, Bool.or_eq_true, beq_iff_eq] at hBC
        have hThrM : b.r3.lo * hw.warpSize ≤ s.p3 * hw.warpSize := Nat.mul_le_mul_right hw.warpSize h3l
        rcases hKindInf with (((((((((((((((h|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h)|h
        · rw [hR0] at h; cases h
        · omega
        · omega
        · rw [hR1] at h; cases h
        · omega
        · omega
        · rw [hM2] at h; cases h
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
        · rcases h with ⟨h5lo, hNoAs⟩
          rcases h5as with heq | hSup
          · omega
          · rw [hSup] at hNoAs; cases hNoAs

/-- Sound box-level infeasibility checker with workload-aware inward tightening. -/
def boxAllInfeasible (hw : HWContract) (w : Workload) (b : SchedBox) : Bool :=
  boxAllInfeasibleRaw hw w (tightBox w b)

theorem boxAllInfeasible_sound (hw : HWContract) (w : Workload) (b : SchedBox)
    (hInf : boxAllInfeasible hw w b = true) :
    ∀ s, inBox s b = true → isFeasible hw w s = false := by
  intro s hIn
  cases hFeas : isFeasible hw w s
  · rfl
  · exfalso
    have hInT := tightBox_sound hw w b s hIn hFeas
    have hFalse := boxAllInfeasibleRaw_sound hw w (tightBox w b) hInf s hInT
    rw [hFeas] at hFalse
    cases hFalse

/-! ==========================================================================
    5. Analytical Cost Model (`evalCost`) & Sound Region Lower Bounds (`regionLB`)
    ========================================================================== -/

/-- Effective matrix/compute ops rate per microsecond, incorporating per-architecture
    MMA backend throughput scaling (`mmaBackendBoostPct / 100`) and FP8 2x TC throughput
    when `fp8ElemsPer16B > 8` (16 for FP8 vs 8 for BF16/FP16). -/
def effPeakOps (hw : HWContract) (w : Workload) : Nat :=
  if w.requireTc then
    if w.fp8ElemsPer16B ≤ 8 then
      max 1 (hw.peakOpsPerUs * hw.mmaBackendBoostPct / 100)
    else
      max 1 (hw.peakOpsPerUs * hw.mmaBackendBoostPct * w.fp8ElemsPer16B / 800)
  else
    hw.scalarOpsPerUs

/-- Attention KV-pipeline unhidden stall factor (out of 20):
    - `kvBufMode = 0` (`sync_2slab`): `20/20 = 100%` unhidden stall,
    - `kvBufMode = 1` (`pipe_3slab`): `5/20  = 25%`  unhidden stall,
    - `kvBufMode ≥ 2` (`dbl_4slab`):  `2/20  = 10%`  unhidden stall. -/
def attnPipeFactor (kvBufMode : Nat) : Nat :=
  match kvBufMode with
  | 0 => 20
  | 1 => 5
  | _ => 2

theorem attnPipeFactor_anti {m1 m2 : Nat} (h : m1 ≤ m2) :
    attnPipeFactor m2 ≤ attnPipeFactor m1 := by
  unfold attnPipeFactor
  cases m1 with
  | zero =>
    cases m2 with
    | zero => simp
    | succ k2 => cases k2 <;> simp
  | succ k1 =>
    cases k1 with
    | zero =>
      cases m2 with
      | zero => omega
      | succ k2 => cases k2 <;> simp
    | succ _ =>
      cases m2 with
      | zero => omega
      | succ k2 =>
        cases k2 with
        | zero => omega
        | succ _ => simp

/-- Per-KV-tile unhidden pipeline stall latency (ns) for `.attention`. -/
def attnPipeStallNs (hw : HWContract) (kvBufMode : Nat) : Nat :=
  hw.pipeLatencyNs * attnPipeFactor kvBufMode / 20

theorem attnPipeStallNs_anti (hw : HWContract) {m1 m2 : Nat} (h : m1 ≤ m2) :
    attnPipeStallNs hw m2 ≤ attnPipeStallNs hw m1 :=
  div_mono_left (Nat.mul_le_mul_left hw.pipeLatencyNs (attnPipeFactor_anti h))

/-- GEMM multi-stage pipeline unhidden stall factor (out of 20). -/
def gemmPipeFactor (stages : Nat) : Nat :=
  match stages with
  | 0 => 20
  | 1 => 20
  | 2 => 10
  | 3 => 4
  | _ => 2

theorem gemmPipeFactor_anti {s1 s2 : Nat} (h : s1 ≤ s2) :
    gemmPipeFactor s2 ≤ gemmPipeFactor s1 := by
  unfold gemmPipeFactor
  cases s1 with
  | zero =>
    cases s2 with
    | zero => simp
    | succ k2 => cases k2 with | zero => simp | succ k3 => cases k3 with | zero => simp | succ k4 => cases k4 <;> simp
  | succ a1 =>
    cases a1 with
    | zero =>
      cases s2 with
      | zero => omega
      | succ k2 => cases k2 with | zero => simp | succ k3 => cases k3 with | zero => simp | succ k4 => cases k4 <;> simp
    | succ a2 =>
      cases a2 with
      | zero =>
        cases s2 with
        | zero => omega
        | succ k2 => cases k2 with | zero => omega | succ k3 => cases k3 with | zero => simp | succ k4 => cases k4 <;> simp
      | succ a3 =>
        cases a3 with
        | zero =>
          cases s2 with
          | zero => omega
          | succ k2 => cases k2 with | zero => omega | succ k3 => cases k3 with | zero => omega | succ k4 => cases k4 <;> simp
        | succ _ =>
          cases s2 with
          | zero => omega
          | succ k2 => cases k2 with | zero => omega | succ k3 => cases k3 with | zero => omega | succ k4 => cases k4 with | zero => omega | succ _ => simp

/-- Communication / memory-traffic cost in nanoseconds. -/
def commCost (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  match w.kind with
  | .reduction =>
      let totalElems := w.dim0 * w.dim1
      let nCtas := effRedRows hw w * ceilDiv w.dim1 (s.p1 * s.p3)
      let totalBytes := totalElems * w.elemBytes + nCtas * w.elemBytes * 2
      let vecPen := totalBytes * (4 - s.p0) / 16
      ceilDiv ((totalBytes + vecPen) * 1000) hw.memBwBytesPerUs
  | .gemm =>
      let m := w.dim0; let n := w.dim1; let k := w.dim2
      let tilesM := ceilDiv m s.p0
      let tilesN := ceilDiv n s.p1
      let kw := dcWays w
      let ioFloor := (m * k + kw * k * n + m * n) * w.elemBytes
      let tileTraffic := ((tilesN - 1) * m * k + (tilesM - 1) * kw * k * n + (s.p5 - 1) * m * n) * w.elemBytes / (2 * l2GroupDiv w)
      ceilDiv ((ioFloor + tileTraffic) * 1000) hw.memBwBytesPerUs
  | .attention =>
      let bh := w.dim0; let nq := w.dim1; let nkv := effSkip w.dim2 w; let d := w.dim3
      let qTiles := ceilDiv nq s.p0
      let kvTiles := effSkip (ceilDiv w.dim2 s.p1) w
      let dTiles := ceilDiv d s.p2
      let qoBytes := 2 * bh * nq * d * w.elemBytes
      let kvFloor := 2 * bh * nkv * d * w.elemBytes
      let kvTileTraffic := 2 * bh * (qTiles - 1) * nkv * d * w.elemBytes / 4
      let qReload := (1 - s.p4) * bh * nq * d * kvTiles * w.elemBytes / 16
      let dReload := (dTiles - 1) * bh * nq * d * w.elemBytes / 2
      ceilDiv ((qoBytes + kvFloor + kvTileTraffic + qReload + dReload) * 1000) hw.memBwBytesPerUs

/-- Sound box lower bound on `commCost`. -/
def commCostLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  match w.kind with
  | .reduction =>
      let totalElems := w.dim0 * w.dim1
      let minCtas := effRedRows hw w * ceilDiv w.dim1 (b.r1.hi * b.r3.hi)
      let minBytes := totalElems * w.elemBytes + minCtas * w.elemBytes * 2
      let minVecPen := minBytes * (4 - b.r0.hi) / 16
      ceilDiv ((minBytes + minVecPen) * 1000) hw.memBwBytesPerUs
  | .gemm =>
      let m := w.dim0; let n := w.dim1; let k := w.dim2
      let minTilesM := ceilDiv m b.r0.hi
      let minTilesN := ceilDiv n b.r1.hi
      let kw := dcWays w
      let ioFloor := (m * k + kw * k * n + m * n) * w.elemBytes
      let minTraffic := ((minTilesN - 1) * m * k + (minTilesM - 1) * kw * k * n + (b.r5.lo - 1) * m * n) * w.elemBytes / (2 * l2GroupDiv w)
      ceilDiv ((ioFloor + minTraffic) * 1000) hw.memBwBytesPerUs
  | .attention =>
      let bh := w.dim0; let nq := w.dim1; let nkv := effSkip w.dim2 w; let d := w.dim3
      let minQTiles := ceilDiv nq b.r0.hi
      let minKvTiles := effSkip (ceilDiv w.dim2 b.r1.hi) w
      let minDTiles := ceilDiv d b.r2.hi
      let qoBytes := 2 * bh * nq * d * w.elemBytes
      let kvFloor := 2 * bh * nkv * d * w.elemBytes
      let minKvTileTraffic := 2 * bh * (minQTiles - 1) * nkv * d * w.elemBytes / 4
      let minQReload := (1 - b.r4.hi) * bh * nq * d * minKvTiles * w.elemBytes / 16
      let minDReload := (minDTiles - 1) * bh * nq * d * w.elemBytes / 2
      ceilDiv ((qoBytes + kvFloor + minKvTileTraffic + minQReload + minDReload) * 1000) hw.memBwBytesPerUs

/-- Compute / roofline cost in nanoseconds. -/
def computeCost (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  match w.kind with
  | .reduction =>
      let totalElems := w.dim0 * w.dim1
      let loopOps := totalElems / s.p2 + totalElems / s.p0
      ceilDiv ((2 * totalElems + loopOps) * 1000) hw.scalarOpsPerUs
  | .gemm =>
      let m := w.dim0; let n := w.dim1; let k := w.dim2
      let kw := dcWays w
      let baseOps := 2 * kw * m * n * k
      let kLoopOps := 2 * kw * m * n * ceilDiv k s.p2
      let tileEffOps := (baseOps / 20) * ((128 - s.p0) + (128 - s.p1)) / 256
      let pipeOps := (baseOps / 16) * (4 - s.p3) / 4
      ceilDiv ((baseOps + kLoopOps + tileEffOps + pipeOps) * 1000) (effPeakOps hw w)
  | .attention =>
      let bh := w.dim0; let nq := w.dim1; let nkv := effSkip w.dim2 w; let d := w.dim3
      let baseOps := 4 * bh * nq * nkv * d
      let kvTiles := effSkip (ceilDiv w.dim2 s.p1) w
      let dTiles := ceilDiv d s.p2
      let kvPipeOps := (baseOps / 12) * attnPipeFactor s.p5 / 20
      let tileEffOps := (baseOps / 16) * ((64 - s.p0) + (64 - s.p1)) / 128
      let dSplitOps := (baseOps / 8) * (dTiles - 1)
      let softmaxOps := 6 * bh * nq * nkv + 4 * bh * nq * d * kvTiles
      ceilDiv ((baseOps + kvPipeOps + tileEffOps + dSplitOps) * 1000) (effPeakOps hw w) +
      ceilDiv (softmaxOps * 1000) hw.scalarOpsPerUs

/-- Sound box lower bound on `computeCost`. -/
def computeCostLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  match w.kind with
  | .reduction =>
      let totalElems := w.dim0 * w.dim1
      let minLoopOps := totalElems / b.r2.hi + totalElems / b.r0.hi
      ceilDiv ((2 * totalElems + minLoopOps) * 1000) hw.scalarOpsPerUs
  | .gemm =>
      let m := w.dim0; let n := w.dim1; let k := w.dim2
      let kw := dcWays w
      let baseOps := 2 * kw * m * n * k
      let minKLoopOps := 2 * kw * m * n * ceilDiv k b.r2.hi
      let minTileEffOps := (baseOps / 20) * ((128 - b.r0.hi) + (128 - b.r1.hi)) / 256
      let minPipeOps := (baseOps / 16) * (4 - b.r3.hi) / 4
      ceilDiv ((baseOps + minKLoopOps + minTileEffOps + minPipeOps) * 1000) (effPeakOps hw w)
  | .attention =>
      let bh := w.dim0; let nq := w.dim1; let nkv := effSkip w.dim2 w; let d := w.dim3
      let baseOps := 4 * bh * nq * nkv * d
      let minKvTiles := effSkip (ceilDiv w.dim2 b.r1.hi) w
      let minDTiles := ceilDiv d b.r2.hi
      let minKvPipeOps := (baseOps / 12) * attnPipeFactor b.r5.hi / 20
      let minTileEffOps := (baseOps / 16) * ((64 - b.r0.hi) + (64 - b.r1.hi)) / 128
      let minDSplitOps := (baseOps / 8) * (minDTiles - 1)
      let minSoftmaxOps := 6 * bh * nq * nkv + 4 * bh * nq * d * minKvTiles
      ceilDiv ((baseOps + minKvPipeOps + minTileEffOps + minDSplitOps) * 1000) (effPeakOps hw w) +
      ceilDiv (minSoftmaxOps * 1000) hw.scalarOpsPerUs

/-- Dependency critical path cost in nanoseconds. -/
def critPathCost (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  match w.kind with
  | .reduction =>
      hw.syncCostNs * (1 + s.p1 / (hw.warpSize * 4)) + s.p3 * 4 + ceilDiv (s.p3 * 12) s.p2
  | .gemm =>
      let kIters := ceilDiv w.dim2 (s.p2 * s.p5)
      kIters * hw.syncCostNs + (s.p5 - 1) * hw.syncCostNs * 4
  | .attention =>
      let kvTiles := effSkip (ceilDiv w.dim2 s.p1) w
      let dTiles := ceilDiv w.dim3 s.p2
      kvTiles * dTiles * (hw.syncCostNs * 2 + attnPipeStallNs hw s.p5)

/-- Sound box lower bound on `critPathCost`. -/
def critPathCostLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  match w.kind with
  | .reduction =>
      hw.syncCostNs * (1 + b.r1.lo / (hw.warpSize * 4)) + b.r3.lo * 4 + ceilDiv (b.r3.lo * 12) b.r2.hi
  | .gemm =>
      let minKIters := ceilDiv w.dim2 (b.r2.hi * b.r5.hi)
      minKIters * hw.syncCostNs + (b.r5.lo - 1) * hw.syncCostNs * 4
  | .attention =>
      let minKvTiles := effSkip (ceilDiv w.dim2 b.r1.hi) w
      let minDTiles := ceilDiv w.dim3 b.r2.hi
      minKvTiles * minDTiles * (hw.syncCostNs * 2 + attnPipeStallNs hw b.r5.hi)

/-- Occupancy, discrete wave quantization, and pipeline-stall penalty in nanoseconds. -/
def occPenalty (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  match w.kind with
  | .reduction =>
      let nCtas := effNumCtas hw w s
      let waves := execWaves hw w s
      let regPen := ceilDiv (regsPerThread hw w s * 2000) hw.maxRegsPerThread
      let idlePen := (hw.smCount - nCtas) * 40
      let schedPen := nCtas * 2
      let wavePen := waves * hw.syncCostNs
      let warpPen := (8 - s.p1 / hw.warpSize) * 150
      regPen + idlePen + schedPen + wavePen + warpPen
  | .gemm =>
      let nCtas := effNumCtas hw w s
      let waves := execWaves hw w s
      let kIters := ceilDiv w.dim2 (s.p2 * s.p5)
      let idlePen := (hw.smCount - nCtas) * 120
      let wavePen := waves * hw.syncCostNs * 4
      let pipePen := waves * kIters * (hw.pipeLatencyNs * gemmPipeFactor s.p3 / 20) / 4
      let smemPen := ceilDiv (smemBytes hw w s * smemBankFactor w) hw.maxSmemPerSm
      let regPen := ceilDiv (regsPerThread hw w s * 3000) hw.maxRegsPerThread
      let warpPen := (8 - s.p4) * 250 + s.p4 * 80
      idlePen + wavePen + pipePen + smemPen + regPen + warpPen
  | .attention =>
      let nCtas := effNumCtas hw w s
      let waves := execWaves hw w s
      let kvTiles := effSkip (ceilDiv w.dim2 s.p1) w
      let dTiles := ceilDiv w.dim3 s.p2
      let idlePen := (hw.smCount - nCtas) * 120
      let wavePen := waves * hw.syncCostNs * 30
      let pipePen := waves * kvTiles * dTiles * attnPipeStallNs hw s.p5
      let smemPen := ceilDiv (smemBytes hw w s * smemBankFactor w) hw.maxSmemPerSm
      let regPen := ceilDiv (regsPerThread hw w s * 3000) hw.maxRegsPerThread
      let warpPen := (8 - s.p3) * 200 + s.p3 * 70
      idlePen + wavePen + pipePen + smemPen + regPen + warpPen

/-- Sound box lower bound on `occPenalty`. Uses `max 1 lo` in `maxCtas` denominators and
    `execWavesLB` via `ctasPerSmUB` so the bound remains unconditionally sound. -/
def occPenaltyLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  match w.kind with
  | .reduction =>
      let minCtas := effMinCtasLB hw w b
      let maxCtas := effRedRows hw w * ceilDiv w.dim1 (max 1 b.r1.lo * max 1 b.r3.lo)
      let wavesLB := execWavesLB hw w b
      let regPen := ceilDiv (regsPerThreadLB hw w b * 2000) hw.maxRegsPerThread
      let idlePen := (hw.smCount - maxCtas) * 40
      let schedPen := minCtas * 2
      let wavePen := wavesLB * hw.syncCostNs
      let warpPen := (8 - b.r1.hi / hw.warpSize) * 150
      regPen + idlePen + schedPen + wavePen + warpPen
  | .gemm =>
      let maxCtas := ceilDiv w.dim0 (max 1 b.r0.lo) * ceilDiv w.dim1 (max 1 b.r1.lo) * b.r5.hi
      let wavesLB := execWavesLB hw w b
      let minKIters := ceilDiv w.dim2 (b.r2.hi * b.r5.hi)
      let idlePen := (hw.smCount - maxCtas) * 120
      let wavePen := wavesLB * hw.syncCostNs * 4
      let pipePen := wavesLB * minKIters * (hw.pipeLatencyNs * gemmPipeFactor b.r3.hi / 20) / 4
      let smemPen := ceilDiv (smemBytesLB hw w b * smemBankFactor w) hw.maxSmemPerSm
      let regPen := ceilDiv (regsPerThreadLB hw w b * 3000) hw.maxRegsPerThread
      let warpPen := (8 - b.r4.hi) * 250 + b.r4.lo * 80
      idlePen + wavePen + pipePen + smemPen + regPen + warpPen
  | .attention =>
      let maxCtas := w.dim0 * ceilDiv w.dim1 (max 1 b.r0.lo)
      let wavesLB := execWavesLB hw w b
      let minKvTiles := effSkip (ceilDiv w.dim2 b.r1.hi) w
      let minDTiles := ceilDiv w.dim3 b.r2.hi
      let idlePen := (hw.smCount - maxCtas) * 120
      let wavePen := wavesLB * hw.syncCostNs * 30
      let pipePen := wavesLB * minKvTiles * minDTiles * attnPipeStallNs hw b.r5.hi
      let smemPen := ceilDiv (smemBytesLB hw w b * smemBankFactor w) hw.maxSmemPerSm
      let regPen := ceilDiv (regsPerThreadLB hw w b * 3000) hw.maxRegsPerThread
      let warpPen := (8 - b.r3.hi) * 200 + b.r3.lo * 70
      idlePen + wavePen + pipePen + smemPen + regPen + warpPen

/-- Exact integer analytical schedule cost (nanoseconds). -/
def evalCost (hw : HWContract) (w : Workload) (s : SchedPoint) : Nat :=
  hw.launchOverheadNs +
  max (commCost hw w s) (max (computeCost hw w s) (critPathCost hw w s)) +
  occPenalty hw w s

/-- Sound region lower bound on a raw `SchedBox`. -/
def regionLBRaw (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  hw.launchOverheadNs +
  max (commCostLB hw w b) (max (computeCostLB hw w b) (critPathCostLB hw w b)) +
  occPenaltyLB hw w b

/-- Sound region lower bound on `evalCost` over a `SchedBox` (using workload-aware `tightBox`). -/
def regionLB (hw : HWContract) (w : Workload) (b : SchedBox) : Nat :=
  regionLBRaw hw w (tightBox w b)

/-! ### Component Lower Bound Soundness Theorems -/

theorem commCostLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) (hFeas : isFeasible hw w s = true) :
    commCostLB hw w b ≤ commCost hw w s := by
  simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  rcases hIn with ⟨⟨⟨⟨⟨⟨_, h0h⟩, ⟨_, h1h⟩⟩, ⟨_, h2h⟩⟩, ⟨_, h3h⟩⟩, ⟨_, h4h⟩⟩, ⟨h5l, _⟩⟩
  simp only [isFeasible, hwValid, Bool.and_eq_true, decide_eq_true_eq] at hFeas
  rcases hFeas with ⟨⟨⟨⟨⟨⟨hHw, _⟩, _⟩, _⟩, _⟩, _⟩, hKind⟩
  rcases hHw with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hWarpPos⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
  cases hk : w.kind
  · simp only [hk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp1Pos : 0 < s.p1 := by omega
    have hp3Pos : 0 < s.p3 := by omega
    have hProdPos : 0 < s.p1 * s.p3 := Nat.mul_pos hp1Pos hp3Pos
    have hProdLe : s.p1 * s.p3 ≤ b.r1.hi * b.r3.hi := mul_le_mul_both h1h h3h
    have hCtas : effRedRows hw w * ceilDiv w.dim1 (b.r1.hi * b.r3.hi) ≤ effRedRows hw w * ceilDiv w.dim1 (s.p1 * s.p3) :=
      Nat.mul_le_mul_left (effRedRows hw w) (ceilDiv_anti_right hProdPos hProdLe)
    have hBytes : w.dim0 * w.dim1 * w.elemBytes + effRedRows hw w * ceilDiv w.dim1 (b.r1.hi * b.r3.hi) * w.elemBytes * 2 ≤
                  w.dim0 * w.dim1 * w.elemBytes + effRedRows hw w * ceilDiv w.dim1 (s.p1 * s.p3) * w.elemBytes * 2 :=
      Nat.add_le_add_left (Nat.mul_le_mul_right 2 (Nat.mul_le_mul_right w.elemBytes hCtas)) _
    have hSub : 4 - b.r0.hi ≤ 4 - s.p0 := sub_anti_right h0h
    have hPen : (w.dim0 * w.dim1 * w.elemBytes + effRedRows hw w * ceilDiv w.dim1 (b.r1.hi * b.r3.hi) * w.elemBytes * 2) * (4 - b.r0.hi) / 16 ≤
                (w.dim0 * w.dim1 * w.elemBytes + effRedRows hw w * ceilDiv w.dim1 (s.p1 * s.p3) * w.elemBytes * 2) * (4 - s.p0) / 16 :=
      div_mono_left (mul_le_mul_both hBytes hSub)
    simp only [commCostLB, commCost, hk]
    exact ceilDiv_mono_left (Nat.mul_le_mul_right 1000 (Nat.add_le_add hBytes hPen))
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp0Pos : 0 < s.p0 := by omega
    have hp1Pos : 0 < s.p1 := by omega
    have htM : ceilDiv w.dim0 b.r0.hi ≤ ceilDiv w.dim0 s.p0 := ceilDiv_anti_right hp0Pos h0h
    have htN : ceilDiv w.dim1 b.r1.hi ≤ ceilDiv w.dim1 s.p1 := ceilDiv_anti_right hp1Pos h1h
    have hT1 : (ceilDiv w.dim1 b.r1.hi - 1) * w.dim0 * w.dim2 ≤ (ceilDiv w.dim1 s.p1 - 1) * w.dim0 * w.dim2 :=
      Nat.mul_le_mul_right w.dim2 (Nat.mul_le_mul_right w.dim0 (by omega))
    have hT2 : (ceilDiv w.dim0 b.r0.hi - 1) * dcWays w * w.dim2 * w.dim1 ≤ (ceilDiv w.dim0 s.p0 - 1) * dcWays w * w.dim2 * w.dim1 :=
      Nat.mul_le_mul_right w.dim1 (Nat.mul_le_mul_right w.dim2 (Nat.mul_le_mul_right (dcWays w) (by omega)))
    have hT3 : (b.r5.lo - 1) * w.dim0 * w.dim1 ≤ (s.p5 - 1) * w.dim0 * w.dim1 :=
      Nat.mul_le_mul_right w.dim1 (Nat.mul_le_mul_right w.dim0 (by omega))
    have hTr : ((ceilDiv w.dim1 b.r1.hi - 1) * w.dim0 * w.dim2 +
                (ceilDiv w.dim0 b.r0.hi - 1) * dcWays w * w.dim2 * w.dim1 +
                (b.r5.lo - 1) * w.dim0 * w.dim1) * w.elemBytes / (2 * l2GroupDiv w) ≤
               ((ceilDiv w.dim1 s.p1 - 1) * w.dim0 * w.dim2 +
                (ceilDiv w.dim0 s.p0 - 1) * dcWays w * w.dim2 * w.dim1 +
                (s.p5 - 1) * w.dim0 * w.dim1) * w.elemBytes / (2 * l2GroupDiv w) :=
      div_mono_left (Nat.mul_le_mul_right w.elemBytes (Nat.add_le_add (Nat.add_le_add hT1 hT2) hT3))
    simp only [commCostLB, commCost, hk]
    exact ceilDiv_mono_left (Nat.mul_le_mul_right 1000 (Nat.add_le_add_left hTr _))
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hBR, hBC⟩, h2ge⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    simp only [isLegalAttnBR, Bool.or_eq_true, beq_iff_eq] at hBR
    simp only [isLegalAttnBC, Bool.or_eq_true, beq_iff_eq] at hBC
    have hp0Pos : 0 < s.p0 := by omega
    have hp1Pos : 0 < s.p1 := by omega
    have hp2Pos : 0 < s.p2 := by omega
    have hQT : ceilDiv w.dim1 b.r0.hi ≤ ceilDiv w.dim1 s.p0 := ceilDiv_anti_right hp0Pos h0h
    have hKT : effSkip (ceilDiv w.dim2 b.r1.hi) w ≤ effSkip (ceilDiv w.dim2 s.p1) w :=
      effSkip_mono w (ceilDiv_anti_right hp1Pos h1h)
    have hDT : ceilDiv w.dim3 b.r2.hi ≤ ceilDiv w.dim3 s.p2 := ceilDiv_anti_right hp2Pos h2h
    have hKV : 2 * w.dim0 * (ceilDiv w.dim1 b.r0.hi - 1) * effSkip w.dim2 w * w.dim3 * w.elemBytes / 4 ≤
               2 * w.dim0 * (ceilDiv w.dim1 s.p0 - 1) * effSkip w.dim2 w * w.dim3 * w.elemBytes / 4 := by
      have t1 : 2 * w.dim0 * (ceilDiv w.dim1 b.r0.hi - 1) ≤ 2 * w.dim0 * (ceilDiv w.dim1 s.p0 - 1) :=
        Nat.mul_le_mul_left (2 * w.dim0) (by omega)
      exact div_mono_left (Nat.mul_le_mul_right w.elemBytes (Nat.mul_le_mul_right w.dim3 (Nat.mul_le_mul_right (effSkip w.dim2 w) t1)))
    have hQR : (1 - b.r4.hi) * w.dim0 * w.dim1 * w.dim3 * effSkip (ceilDiv w.dim2 b.r1.hi) w * w.elemBytes / 16 ≤
               (1 - s.p4) * w.dim0 * w.dim1 * w.dim3 * effSkip (ceilDiv w.dim2 s.p1) w * w.elemBytes / 16 := by
      have t0 : (1 - b.r4.hi) * w.dim0 * w.dim1 * w.dim3 ≤ (1 - s.p4) * w.dim0 * w.dim1 * w.dim3 :=
        Nat.mul_le_mul_right w.dim3 (Nat.mul_le_mul_right w.dim1 (Nat.mul_le_mul_right w.dim0 (sub_anti_right h4h)))
      exact div_mono_left (Nat.mul_le_mul_right w.elemBytes (mul_le_mul_both t0 hKT))
    have hDR : (ceilDiv w.dim3 b.r2.hi - 1) * w.dim0 * w.dim1 * w.dim3 * w.elemBytes / 2 ≤
               (ceilDiv w.dim3 s.p2 - 1) * w.dim0 * w.dim1 * w.dim3 * w.elemBytes / 2 :=
      div_mono_left (Nat.mul_le_mul_right w.elemBytes (Nat.mul_le_mul_right w.dim3
        (Nat.mul_le_mul_right w.dim1 (Nat.mul_le_mul_right w.dim0 (by omega)))))
    simp only [commCostLB, commCost, hk]
    exact ceilDiv_mono_left (Nat.mul_le_mul_right 1000
      (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add_left hKV _) hQR) hDR))

theorem computeCostLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) (hFeas : isFeasible hw w s = true) :
    computeCostLB hw w b ≤ computeCost hw w s := by
  simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  rcases hIn with ⟨⟨⟨⟨⟨⟨_, h0h⟩, ⟨_, h1h⟩⟩, ⟨_, h2h⟩⟩, ⟨_, h3h⟩⟩, ⟨_, _⟩⟩, ⟨_, h5h⟩⟩
  simp only [isFeasible, Bool.and_eq_true, decide_eq_true_eq] at hFeas
  rcases hFeas with ⟨_, hKind⟩
  cases hk : w.kind
  · simp only [hk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp0Pos : 0 < s.p0 := by omega
    have hp2Pos : 0 < s.p2 := by omega
    have h1 : w.dim0 * w.dim1 / b.r2.hi ≤ w.dim0 * w.dim1 / s.p2 := div_anti_right hp2Pos h2h
    have h2 : w.dim0 * w.dim1 / b.r0.hi ≤ w.dim0 * w.dim1 / s.p0 := div_anti_right hp0Pos h0h
    simp only [computeCostLB, computeCost, hk]
    exact ceilDiv_mono_left (Nat.mul_le_mul_right 1000 (Nat.add_le_add_left (Nat.add_le_add h1 h2) _))
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp2Pos : 0 < s.p2 := by omega
    have hK : 2 * dcWays w * w.dim0 * w.dim1 * ceilDiv w.dim2 b.r2.hi ≤ 2 * dcWays w * w.dim0 * w.dim1 * ceilDiv w.dim2 s.p2 :=
      Nat.mul_le_mul_left _ (ceilDiv_anti_right hp2Pos h2h)
    have hTile : (2 * dcWays w * w.dim0 * w.dim1 * w.dim2 / 20) * ((128 - b.r0.hi) + (128 - b.r1.hi)) / 256 ≤
                 (2 * dcWays w * w.dim0 * w.dim1 * w.dim2 / 20) * ((128 - s.p0) + (128 - s.p1)) / 256 :=
      div_mono_left (Nat.mul_le_mul_left _ (Nat.add_le_add (sub_anti_right h0h) (sub_anti_right h1h)))
    have hPipe : (2 * dcWays w * w.dim0 * w.dim1 * w.dim2 / 16) * (4 - b.r3.hi) / 4 ≤
                 (2 * dcWays w * w.dim0 * w.dim1 * w.dim2 / 16) * (4 - s.p3) / 4 :=
      div_mono_left (Nat.mul_le_mul_left _ (sub_anti_right h3h))
    simp only [computeCostLB, computeCost, hk]
    exact ceilDiv_mono_left (Nat.mul_le_mul_right 1000
      (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add_left hK _) hTile) hPipe))
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hBC⟩, h2ge⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    simp only [isLegalAttnBC, Bool.or_eq_true, beq_iff_eq] at hBC
    have hp1Pos : 0 < s.p1 := by omega
    have hp2Pos : 0 < s.p2 := by omega
    have hKT : effSkip (ceilDiv w.dim2 b.r1.hi) w ≤ effSkip (ceilDiv w.dim2 s.p1) w :=
      effSkip_mono w (ceilDiv_anti_right hp1Pos h1h)
    have hDT : ceilDiv w.dim3 b.r2.hi ≤ ceilDiv w.dim3 s.p2 := ceilDiv_anti_right hp2Pos h2h
    have hPipe : (4 * w.dim0 * w.dim1 * effSkip w.dim2 w * w.dim3 / 12) * attnPipeFactor b.r5.hi / 20 ≤
                 (4 * w.dim0 * w.dim1 * effSkip w.dim2 w * w.dim3 / 12) * attnPipeFactor s.p5 / 20 :=
      div_mono_left (Nat.mul_le_mul_left _ (attnPipeFactor_anti h5h))
    have hTile : (4 * w.dim0 * w.dim1 * effSkip w.dim2 w * w.dim3 / 16) * ((64 - b.r0.hi) + (64 - b.r1.hi)) / 128 ≤
                 (4 * w.dim0 * w.dim1 * effSkip w.dim2 w * w.dim3 / 16) * ((64 - s.p0) + (64 - s.p1)) / 128 :=
      div_mono_left (Nat.mul_le_mul_left _ (Nat.add_le_add (sub_anti_right h0h) (sub_anti_right h1h)))
    have hDSplit : (4 * w.dim0 * w.dim1 * effSkip w.dim2 w * w.dim3 / 8) * (ceilDiv w.dim3 b.r2.hi - 1) ≤
                   (4 * w.dim0 * w.dim1 * effSkip w.dim2 w * w.dim3 / 8) * (ceilDiv w.dim3 s.p2 - 1) :=
      Nat.mul_le_mul_left _ (by omega)
    have hSoft : 6 * w.dim0 * w.dim1 * effSkip w.dim2 w + 4 * w.dim0 * w.dim1 * w.dim3 * effSkip (ceilDiv w.dim2 b.r1.hi) w ≤
                 6 * w.dim0 * w.dim1 * effSkip w.dim2 w + 4 * w.dim0 * w.dim1 * w.dim3 * effSkip (ceilDiv w.dim2 s.p1) w :=
      Nat.add_le_add_left (Nat.mul_le_mul_left _ hKT) _
    simp only [computeCostLB, computeCost, hk]
    exact Nat.add_le_add
      (ceilDiv_mono_left (Nat.mul_le_mul_right 1000
        (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add_left hPipe _) hTile) hDSplit)))
      (ceilDiv_mono_left (Nat.mul_le_mul_right 1000 hSoft))

theorem critPathCostLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) (hFeas : isFeasible hw w s = true) :
    critPathCostLB hw w b ≤ critPathCost hw w s := by
  simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  rcases hIn with ⟨⟨⟨⟨⟨_, ⟨h1l, h1h⟩⟩, ⟨_, h2h⟩⟩, ⟨h3l, _⟩⟩, _⟩, ⟨h5l, h5h⟩⟩
  simp only [isFeasible, Bool.and_eq_true, decide_eq_true_eq] at hFeas
  rcases hFeas with ⟨_, hKind⟩
  cases hk : w.kind
  · simp only [hk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp2Pos : 0 < s.p2 := by omega
    have hSync : hw.syncCostNs * (1 + b.r1.lo / (hw.warpSize * 4)) ≤
                 hw.syncCostNs * (1 + s.p1 / (hw.warpSize * 4)) :=
      Nat.mul_le_mul_left _ (Nat.add_le_add_left (div_mono_left h1l) 1)
    have hDep : ceilDiv (b.r3.lo * 12) b.r2.hi ≤ ceilDiv (s.p3 * 12) s.p2 :=
      Nat.le_trans (ceilDiv_mono_left (Nat.mul_le_mul_right 12 h3l)) (ceilDiv_anti_right hp2Pos h2h)
    simp only [critPathCostLB, critPathCost, hk]
    omega
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hp2Pos : 0 < s.p2 := by omega
    have hp5Pos : 0 < s.p5 := by omega
    have hProdPos : 0 < s.p2 * s.p5 := Nat.mul_pos hp2Pos hp5Pos
    have hProdLe : s.p2 * s.p5 ≤ b.r2.hi * b.r5.hi := mul_le_mul_both h2h h5h
    have hK : ceilDiv w.dim2 (b.r2.hi * b.r5.hi) * hw.syncCostNs ≤
              ceilDiv w.dim2 (s.p2 * s.p5) * hw.syncCostNs :=
      Nat.mul_le_mul_right hw.syncCostNs (ceilDiv_anti_right hProdPos hProdLe)
    have hSk : (b.r5.lo - 1) * hw.syncCostNs * 4 ≤ (s.p5 - 1) * hw.syncCostNs * 4 :=
      Nat.mul_le_mul_right 4 (Nat.mul_le_mul_right hw.syncCostNs (by omega))
    simp only [critPathCostLB, critPathCost, hk]
    exact Nat.add_le_add hK hSk
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hBC⟩, h2ge⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    simp only [isLegalAttnBC, Bool.or_eq_true, beq_iff_eq] at hBC
    have hp1Pos : 0 < s.p1 := by omega
    have hp2Pos : 0 < s.p2 := by omega
    have hKT : effSkip (ceilDiv w.dim2 b.r1.hi) w ≤ effSkip (ceilDiv w.dim2 s.p1) w :=
      effSkip_mono w (ceilDiv_anti_right hp1Pos h1h)
    have hDT : ceilDiv w.dim3 b.r2.hi ≤ ceilDiv w.dim3 s.p2 := ceilDiv_anti_right hp2Pos h2h
    have hStall : hw.syncCostNs * 2 + attnPipeStallNs hw b.r5.hi ≤
                  hw.syncCostNs * 2 + attnPipeStallNs hw s.p5 :=
      Nat.add_le_add_left (attnPipeStallNs_anti hw h5h) _
    simp only [critPathCostLB, critPathCost, hk]
    exact mul_le_mul_both (mul_le_mul_both hKT hDT) hStall

theorem occPenaltyLB_sound (hw : HWContract) (w : Workload) (b : SchedBox) (s : SchedPoint)
    (hIn : inBox s b = true) (hFeas : isFeasible hw w s = true) :
    occPenaltyLB hw w b ≤ occPenalty hw w s := by
  have hSmemLB  := smemBytesLB_sound hw w b s hIn
  have hRegsLB  := regsPerThreadLB_sound hw w b s hIn hFeas
  have hWavesLB := execWavesLB_sound hw w b s hIn hFeas
  have hMinCtas := effMinCtasLB_sound hw w b s hIn hFeas
  simp only [inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn
  rcases hIn with ⟨⟨⟨⟨⟨⟨h0l, _⟩, ⟨h1l, h1h⟩⟩, ⟨_, h2h⟩⟩, ⟨h3l, h3h⟩⟩, ⟨h4l, h4h⟩⟩, ⟨_, h5h⟩⟩
  simp only [isFeasible, hwValid, Bool.and_eq_true, decide_eq_true_eq] at hFeas
  rcases hFeas with ⟨⟨⟨⟨⟨⟨hHw, _⟩, _⟩, _⟩, _⟩, _⟩, hKind⟩
  rcases hHw with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hWarpPos⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
  cases hk : w.kind
  · simp only [hk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hm1Pos : 0 < max 1 b.r1.lo := by omega
    have hm3Pos : 0 < max 1 b.r3.lo := by omega
    have hm1Le : max 1 b.r1.lo ≤ s.p1 := by omega
    have hm3Le : max 1 b.r3.lo ≤ s.p3 := by omega
    have hMaxCtas : effNumCtas hw w s ≤ effRedRows hw w * ceilDiv w.dim1 (max 1 b.r1.lo * max 1 b.r3.lo) := by
      simp only [effNumCtas, hk]
      exact Nat.mul_le_mul_left _ (ceilDiv_anti_right (Nat.mul_pos hm1Pos hm3Pos) (mul_le_mul_both hm1Le hm3Le))
    have hReg : ceilDiv (regsPerThreadLB hw w b * 2000) hw.maxRegsPerThread ≤
                ceilDiv (regsPerThread hw w s * 2000) hw.maxRegsPerThread :=
      ceilDiv_mono_left (Nat.mul_le_mul_right 2000 hRegsLB)
    have hIdle : (hw.smCount - effRedRows hw w * ceilDiv w.dim1 (max 1 b.r1.lo * max 1 b.r3.lo)) * 40 ≤
                 (hw.smCount - effNumCtas hw w s) * 40 :=
      Nat.mul_le_mul_right 40 (sub_anti_right hMaxCtas)
    have hSched : effMinCtasLB hw w b * 2 ≤ effNumCtas hw w s * 2 :=
      Nat.mul_le_mul_right 2 hMinCtas
    have hWave : execWavesLB hw w b * hw.syncCostNs ≤ execWaves hw w s * hw.syncCostNs :=
      Nat.mul_le_mul_right hw.syncCostNs hWavesLB
    have hWarp : (8 - b.r1.hi / hw.warpSize) * 150 ≤ (8 - s.p1 / hw.warpSize) * 150 :=
      Nat.mul_le_mul_right 150 (sub_anti_right (div_mono_left h1h))
    simp only [occPenaltyLB, occPenalty, hk]
    omega
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    have hm0Pos : 0 < max 1 b.r0.lo := by omega
    have hm1Pos : 0 < max 1 b.r1.lo := by omega
    have hm0Le : max 1 b.r0.lo ≤ s.p0 := by omega
    have hm1Le : max 1 b.r1.lo ≤ s.p1 := by omega
    have hp2Pos : 0 < s.p2 := by omega
    have hp5Pos : 0 < s.p5 := by omega
    have htM : ceilDiv w.dim0 s.p0 ≤ ceilDiv w.dim0 (max 1 b.r0.lo) := ceilDiv_anti_right hm0Pos hm0Le
    have htN : ceilDiv w.dim1 s.p1 ≤ ceilDiv w.dim1 (max 1 b.r1.lo) := ceilDiv_anti_right hm1Pos hm1Le
    have hMaxCtas : effNumCtas hw w s ≤
                    ceilDiv w.dim0 (max 1 b.r0.lo) * ceilDiv w.dim1 (max 1 b.r1.lo) * b.r5.hi := by
      simp only [effNumCtas, hk]
      exact mul_le_mul_both (mul_le_mul_both htM htN) h5h
    have hIdle : (hw.smCount - ceilDiv w.dim0 (max 1 b.r0.lo) * ceilDiv w.dim1 (max 1 b.r1.lo) * b.r5.hi) * 120 ≤
                 (hw.smCount - effNumCtas hw w s) * 120 :=
      Nat.mul_le_mul_right 120 (sub_anti_right hMaxCtas)
    have hWave : execWavesLB hw w b * hw.syncCostNs * 4 ≤ execWaves hw w s * hw.syncCostNs * 4 :=
      Nat.mul_le_mul_right 4 (Nat.mul_le_mul_right hw.syncCostNs hWavesLB)
    have hKIters : ceilDiv w.dim2 (b.r2.hi * b.r5.hi) ≤ ceilDiv w.dim2 (s.p2 * s.p5) :=
      ceilDiv_anti_right (Nat.mul_pos hp2Pos hp5Pos) (mul_le_mul_both h2h h5h)
    have hGPipe : hw.pipeLatencyNs * gemmPipeFactor b.r3.hi / 20 ≤
                  hw.pipeLatencyNs * gemmPipeFactor s.p3 / 20 :=
      div_mono_left (Nat.mul_le_mul_left hw.pipeLatencyNs (gemmPipeFactor_anti h3h))
    have hPipe : execWavesLB hw w b * ceilDiv w.dim2 (b.r2.hi * b.r5.hi) *
                   (hw.pipeLatencyNs * gemmPipeFactor b.r3.hi / 20) / 4 ≤
                 execWaves hw w s * ceilDiv w.dim2 (s.p2 * s.p5) *
                   (hw.pipeLatencyNs * gemmPipeFactor s.p3 / 20) / 4 :=
      div_mono_left (mul_le_mul_both (mul_le_mul_both hWavesLB hKIters) hGPipe)
    have hSmem : ceilDiv (smemBytesLB hw w b * smemBankFactor w) hw.maxSmemPerSm ≤
                 ceilDiv (smemBytes hw w s * smemBankFactor w) hw.maxSmemPerSm :=
      ceilDiv_mono_left (Nat.mul_le_mul_right (smemBankFactor w) hSmemLB)
    have hReg : ceilDiv (regsPerThreadLB hw w b * 3000) hw.maxRegsPerThread ≤
                ceilDiv (regsPerThread hw w s * 3000) hw.maxRegsPerThread :=
      ceilDiv_mono_left (Nat.mul_le_mul_right 3000 hRegsLB)
    have hWarp : (8 - b.r4.hi) * 250 + b.r4.lo * 80 ≤ (8 - s.p4) * 250 + s.p4 * 80 := by omega
    simp only [occPenaltyLB, occPenalty, hk]
    omega
  · simp only [hk, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hKind
    rcases hKind with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hBR, hBC⟩, h2ge⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    simp only [isLegalAttnBR, Bool.or_eq_true, beq_iff_eq] at hBR
    simp only [isLegalAttnBC, Bool.or_eq_true, beq_iff_eq] at hBC
    have hm0Pos : 0 < max 1 b.r0.lo := by omega
    have hm0Le : max 1 b.r0.lo ≤ s.p0 := by omega
    have hp1Pos : 0 < s.p1 := by omega
    have hp2Pos : 0 < s.p2 := by omega
    have hQT : ceilDiv w.dim1 s.p0 ≤ ceilDiv w.dim1 (max 1 b.r0.lo) := ceilDiv_anti_right hm0Pos hm0Le
    have hMaxCtas : effNumCtas hw w s ≤ w.dim0 * ceilDiv w.dim1 (max 1 b.r0.lo) := by
      simp only [effNumCtas, hk]
      exact Nat.mul_le_mul_left w.dim0 hQT
    have hIdle : (hw.smCount - w.dim0 * ceilDiv w.dim1 (max 1 b.r0.lo)) * 120 ≤
                 (hw.smCount - effNumCtas hw w s) * 120 :=
      Nat.mul_le_mul_right 120 (sub_anti_right hMaxCtas)
    have hWave : execWavesLB hw w b * hw.syncCostNs * 30 ≤ execWaves hw w s * hw.syncCostNs * 30 :=
      Nat.mul_le_mul_right 30 (Nat.mul_le_mul_right hw.syncCostNs hWavesLB)
    have hKT : effSkip (ceilDiv w.dim2 b.r1.hi) w ≤ effSkip (ceilDiv w.dim2 s.p1) w :=
      effSkip_mono w (ceilDiv_anti_right hp1Pos h1h)
    have hDT : ceilDiv w.dim3 b.r2.hi ≤ ceilDiv w.dim3 s.p2 := ceilDiv_anti_right hp2Pos h2h
    have hStall : attnPipeStallNs hw b.r5.hi ≤ attnPipeStallNs hw s.p5 := attnPipeStallNs_anti hw h5h
    have hPipe : execWavesLB hw w b * effSkip (ceilDiv w.dim2 b.r1.hi) w * ceilDiv w.dim3 b.r2.hi * attnPipeStallNs hw b.r5.hi ≤
                 execWaves hw w s * effSkip (ceilDiv w.dim2 s.p1) w * ceilDiv w.dim3 s.p2 * attnPipeStallNs hw s.p5 :=
      mul_le_mul_both (mul_le_mul_both (mul_le_mul_both hWavesLB hKT) hDT) hStall
    have hSmem : ceilDiv (smemBytesLB hw w b * smemBankFactor w) hw.maxSmemPerSm ≤
                 ceilDiv (smemBytes hw w s * smemBankFactor w) hw.maxSmemPerSm :=
      ceilDiv_mono_left (Nat.mul_le_mul_right (smemBankFactor w) hSmemLB)
    have hReg : ceilDiv (regsPerThreadLB hw w b * 3000) hw.maxRegsPerThread ≤
                ceilDiv (regsPerThread hw w s * 3000) hw.maxRegsPerThread :=
      ceilDiv_mono_left (Nat.mul_le_mul_right 3000 hRegsLB)
    have hWarp : (8 - b.r3.hi) * 200 + b.r3.lo * 70 ≤ (8 - s.p3) * 200 + s.p3 * 70 := by omega
    simp only [occPenaltyLB, occPenalty, hk]
    omega

/-- **Sound Region Lower Bound Theorem**: for every feasible schedule `s` in `box`,
    `regionLB hw w box ≤ evalCost hw w s`. -/
theorem regionLB_sound (hw : HWContract) (w : Workload) (box : SchedBox) (s : SchedPoint)
    (hIn : inBox s box = true) (hFeas : isFeasible hw w s = true) :
    regionLB hw w box ≤ evalCost hw w s := by
  have hInT := tightBox_sound hw w box s hIn hFeas
  have hc := commCostLB_sound hw w (tightBox w box) s hInT hFeas
  have hk := computeCostLB_sound hw w (tightBox w box) s hInT hFeas
  have hp := critPathCostLB_sound hw w (tightBox w box) s hInT hFeas
  have ho := occPenaltyLB_sound hw w (tightBox w box) s hInT hFeas
  unfold regionLB regionLBRaw evalCost
  have hmax : max (commCostLB hw w (tightBox w box)) (max (computeCostLB hw w (tightBox w box)) (critPathCostLB hw w (tightBox w box))) ≤
              max (commCost hw w s) (max (computeCost hw w s) (critPathCost hw w s)) :=
    max_le_max hc (max_le_max hk hp)
  omega

/-! ==========================================================================
    6. Sound Dominance Pruning (`dominates` & `boxDominatedBy`)
    ========================================================================== -/

/-- Point-level Pareto component dominance: `s1` is feasible and beats `s2` on every
    cost component (communication, compute, critical path, occupancy). -/
def dominates (hw : HWContract) (w : Workload) (s1 s2 : SchedPoint) : Bool :=
  isFeasible hw w s1 &&
  decide (commCost hw w s1 ≤ commCost hw w s2) &&
  decide (computeCost hw w s1 ≤ computeCost hw w s2) &&
  decide (critPathCost hw w s1 ≤ critPathCost hw w s2) &&
  decide (occPenalty hw w s1 ≤ occPenalty hw w s2)

theorem dominates_sound (hw : HWContract) (w : Workload) (s1 s2 : SchedPoint)
    (h : dominates hw w s1 s2 = true) :
    isFeasible hw w s1 = true ∧
    (isFeasible hw w s2 = true → evalCost hw w s1 ≤ evalCost hw w s2) := by
  simp only [dominates, Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨hFeas1, hc⟩, hk⟩, hp⟩, ho⟩
  refine ⟨hFeas1, fun _ => ?_⟩
  unfold evalCost
  have hmax := max_le_max hc (max_le_max hk hp)
  omega

/-- Box-level sound dominance predicate: `witness` is feasible and dominates every feasible
    schedule in `b`, either via component-wise Pareto dominance over all four lower bounds
    (on the workload-tightened box) or via total-cost dominance (`evalCost witness ≤ regionLB b`). -/
def boxDominatedBy (hw : HWContract) (w : Workload) (witness : SchedPoint) (b : SchedBox) : Bool :=
  let tb := tightBox w b
  isFeasible hw w witness &&
  (
    decide (evalCost hw w witness ≤ regionLBRaw hw w tb) ||
    (decide (commCost hw w witness ≤ commCostLB hw w tb) &&
     decide (computeCost hw w witness ≤ computeCostLB hw w tb) &&
     decide (critPathCost hw w witness ≤ critPathCostLB hw w tb) &&
     decide (occPenalty hw w witness ≤ occPenaltyLB hw w tb))
  )

theorem boxDominatedBy_sound (hw : HWContract) (w : Workload)
    (witness : SchedPoint) (b : SchedBox)
    (h : boxDominatedBy hw w witness b = true) :
    isFeasible hw w witness = true ∧
    ∀ s, inBox s b = true → isFeasible hw w s = true →
      evalCost hw w witness ≤ evalCost hw w s := by
  simp only [boxDominatedBy, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨hFeasW, hDom⟩
  refine ⟨hFeasW, fun s hIn hFeasS => ?_⟩
  rcases hDom with hTot | ⟨⟨⟨hc, hk⟩, hp⟩, ho⟩
  · exact Nat.le_trans hTot (regionLB_sound hw w b s hIn hFeasS)
  · have hInT := tightBox_sound hw w b s hIn hFeasS
    have hc' := Nat.le_trans hc (commCostLB_sound hw w (tightBox w b) s hInT hFeasS)
    have hk' := Nat.le_trans hk (computeCostLB_sound hw w (tightBox w b) s hInT hFeasS)
    have hp' := Nat.le_trans hp (critPathCostLB_sound hw w (tightBox w b) s hInT hFeasS)
    have ho' := Nat.le_trans ho (occPenaltyLB_sound hw w (tightBox w b) s hInT hFeasS)
    unfold evalCost
    have hmax := max_le_max hc' (max_le_max hk' hp')
    omega

/-! ==========================================================================
    7. Complete Domain Partitioning & Proof-Producing Certificate Tree
    ========================================================================== -/

/-- Replace axis `axis ∈ {0..5}` of `b` with range `r`. -/
def setAxis (b : SchedBox) (axis : Nat) (r : AxisRange) : SchedBox :=
  match axis with
  | 0 => { b with r0 := r }
  | 1 => { b with r1 := r }
  | 2 => { b with r2 := r }
  | 3 => { b with r3 := r }
  | 4 => { b with r4 := r }
  | 5 => { b with r5 := r }
  | _ => b

/-- Read axis `axis ∈ {0..5}` of `b`. -/
def getAxis (b : SchedBox) (axis : Nat) : AxisRange :=
  match axis with
  | 0 => b.r0
  | 1 => b.r1
  | 2 => b.r2
  | 3 => b.r3
  | 4 => b.r4
  | 5 => b.r5
  | _ => ⟨1, 0⟩

/-- Complete binary axis split predicate: checks that `leftBox` and `rightBox` form an
    exact, gap-free partition of `cur` along `axis` at `pivot` (`[lo, pivot]` and `[pivot+1, hi]`). -/
def boxPartitionComplete (cur : SchedBox) (axis pivot : Nat) (leftBox rightBox : SchedBox) : Bool :=
  let r := getAxis cur axis
  decide (axis < 6) &&
  decide (r.lo ≤ pivot) &&
  decide (pivot < r.hi) &&
  decide (leftBox = setAxis cur axis ⟨r.lo, pivot⟩) &&
  decide (rightBox = setAxis cur axis ⟨pivot + 1, r.hi⟩)

theorem boxPartitionComplete_sound (cur : SchedBox) (axis pivot : Nat) (leftBox rightBox : SchedBox)
    (h : boxPartitionComplete cur axis pivot leftBox rightBox = true) :
    ∀ s, inBox s cur = true → inBox s leftBox = true ∨ inBox s rightBox = true := by
  intro s hIn
  simp only [boxPartitionComplete, Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨hAx, hLo⟩, hHi⟩, hL⟩, hR⟩
  subst hL; subst hR
  -- Case split on axis ∈ {0,1,2,3,4,5}
  have hCases : axis = 0 ∨ axis = 1 ∨ axis = 2 ∨ axis = 3 ∨ axis = 4 ∨ axis = 5 := by omega
  rcases hCases with rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    simp only [getAxis] at hLo hHi
    simp only [setAxis, inBox, inRange, Bool.and_eq_true, decide_eq_true_eq] at hIn ⊢
    rcases hIn with ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
  · by_cases hp : s.p0 ≤ pivot
    · left; refine ⟨⟨⟨⟨⟨⟨i0l, hp⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
    · right; refine ⟨⟨⟨⟨⟨⟨by omega, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
  · by_cases hp : s.p1 ≤ pivot
    · left; refine ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, hp⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
    · right; refine ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨by omega, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
  · by_cases hp : s.p2 ≤ pivot
    · left; refine ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, hp⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
    · right; refine ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨by omega, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
  · by_cases hp : s.p3 ≤ pivot
    · left; refine ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, hp⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
    · right; refine ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨by omega, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, i5h⟩⟩
  · by_cases hp : s.p4 ≤ pivot
    · left; refine ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, hp⟩⟩, ⟨i5l, i5h⟩⟩
    · right; refine ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨by omega, i4h⟩⟩, ⟨i5l, i5h⟩⟩
  · by_cases hp : s.p5 ≤ pivot
    · left; refine ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨i5l, hp⟩⟩
    · right; refine ⟨⟨⟨⟨⟨⟨i0l, i0h⟩, ⟨i1l, i1h⟩⟩, ⟨i2l, i2h⟩⟩, ⟨i3l, i3h⟩⟩, ⟨i4l, i4h⟩⟩, ⟨by omega, i5h⟩⟩

/-- Proof-producing branch-and-bound + dominance pruning certificate tree. -/
inductive CertTree where
  | leafFeasible   (s : SchedPoint)
  | leafInfeasible (box : SchedBox)
  | pruneByLB      (box : SchedBox)
  | pruneByDom     (box : SchedBox) (witness : SchedPoint)
  | split          (axis : Nat) (pivot : Nat) (leftBox rightBox : SchedBox) (left right : CertTree)
  deriving DecidableEq, Repr, BEq

/-- Structural kernel-reducible certificate tree verifier. -/
def verifyTree (hw : HWContract) (w : Workload) (curBox : SchedBox)
    (U L epsNum epsDen : Nat) : CertTree → Bool
  | .leafFeasible s =>
      isSingletonBox (tightBox w curBox) s &&
      isFeasible hw w s &&
      decide (epsDen * U ≤ epsNum * evalCost hw w s)
  | .leafInfeasible box =>
      decide (box = curBox) &&
      boxAllInfeasible hw w curBox
  | .pruneByLB box =>
      decide (box = curBox) &&
      decide (L ≤ regionLB hw w curBox)
  | .pruneByDom box witness =>
      decide (box = curBox) &&
      decide (epsDen * U ≤ epsNum * evalCost hw w witness) &&
      boxDominatedBy hw w witness curBox
  | .split axis pivot leftBox rightBox left right =>
      boxPartitionComplete curBox axis pivot leftBox rightBox &&
      verifyTree hw w leftBox U L epsNum epsDen left &&
      verifyTree hw w rightBox U L epsNum epsDen right

theorem verifyTree_sound (hw : HWContract) (w : Workload) (curBox : SchedBox)
    (U L epsNum epsDen : Nat) (tree : CertTree)
    (hGap : epsDen * U ≤ epsNum * L)
    (hTree : verifyTree hw w curBox U L epsNum epsDen tree = true) :
    ∀ s, inBox s curBox = true → isFeasible hw w s = true →
      epsDen * U ≤ epsNum * evalCost hw w s := by
  induction tree generalizing curBox with
  | leafFeasible s0 =>
      intro s hIn hFeas
      simp only [verifyTree, Bool.and_eq_true, decide_eq_true_eq] at hTree
      rcases hTree with ⟨⟨hSing, _⟩, hBound⟩
      have hInT := tightBox_sound hw w curBox s hIn hFeas
      have hEq : s = s0 := isSingletonBox_eq hSing hInT
      rw [hEq]
      exact hBound
  | leafInfeasible box =>
      intro s hIn hFeas
      simp only [verifyTree, Bool.and_eq_true, decide_eq_true_eq] at hTree
      rcases hTree with ⟨_, hInf⟩
      have hFalse := boxAllInfeasible_sound hw w curBox hInf s hIn
      rw [hFeas] at hFalse
      cases hFalse
  | pruneByLB box =>
      intro s hIn hFeas
      simp only [verifyTree, Bool.and_eq_true, decide_eq_true_eq] at hTree
      rcases hTree with ⟨_, hLle⟩
      have hLB := regionLB_sound hw w curBox s hIn hFeas
      have hLleCost : L ≤ evalCost hw w s := Nat.le_trans hLle hLB
      exact Nat.le_trans hGap (Nat.mul_le_mul_left epsNum hLleCost)
  | pruneByDom box witness =>
      intro s hIn hFeas
      simp only [verifyTree, Bool.and_eq_true, decide_eq_true_eq] at hTree
      rcases hTree with ⟨⟨_, hWBound⟩, hDom⟩
      have hDomS := (boxDominatedBy_sound hw w witness curBox hDom).2 s hIn hFeas
      exact Nat.le_trans hWBound (Nat.mul_le_mul_left epsNum hDomS)
  | split axis pivot leftBox rightBox left right ihL ihR =>
      intro s hIn hFeas
      simp only [verifyTree, Bool.and_eq_true] at hTree
      rcases hTree with ⟨⟨hPart, hL⟩, hR⟩
      rcases boxPartitionComplete_sound curBox axis pivot leftBox rightBox hPart s hIn with hInL | hInR
      · exact ihL leftBox hL s hInL hFeas
      · exact ihR rightBox hR s hInR hFeas

/-- Top-level kernel-reducible near-optimality certificate checker.
    For exact `1.00x` optimality, pass `epsNum = 1`, `epsDen = 1`.
    For legacy `1.01x` certification, pass `epsNum = 101`, `epsDen = 100`. -/
def verifyCert (hw : HWContract) (w : Workload) (domain : SchedBox)
    (best : SchedPoint) (L epsNum epsDen : Nat) (tree : CertTree) : Bool :=
  decide (0 < L) &&
  decide (0 < epsDen) &&
  decide (epsDen ≤ epsNum) &&
  inBox best domain &&
  isFeasible hw w best &&
  decide (epsDen * evalCost hw w best ≤ epsNum * L) &&
  verifyTree hw w domain (evalCost hw w best) L epsNum epsDen tree

/-- **Master Certified Near-Optimality Theorem (Bean v0.3 §4 / v0.5 Exact 1.00x)**:
    Whenever `verifyCert` returns `true`, we have a machine-checked proof that:
      1. `L > 0`,
      2. `best` is hardware-feasible (`isFeasible hw w best = true`),
      3. `epsDen * evalCost hw w best ≤ epsNum * L` (at `1/1`: `evalCost best ≤ L`), and
      4. For EVERY feasible schedule `s` in the entire declared `domain`,
         `epsDen * evalCost hw w best ≤ epsNum * evalCost hw w s`. -/
theorem verifyCert_sound (hw : HWContract) (w : Workload) (domain : SchedBox)
    (best : SchedPoint) (L epsNum epsDen : Nat) (tree : CertTree)
    (h : verifyCert hw w domain best L epsNum epsDen tree = true) :
    L > 0 ∧
    isFeasible hw w best = true ∧
    epsDen * evalCost hw w best ≤ epsNum * L ∧
    ∀ s, inBox s domain = true → isFeasible hw w s = true →
      epsDen * evalCost hw w best ≤ epsNum * evalCost hw w s := by
  simp only [verifyCert, Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨hL, _⟩, _⟩, _⟩, hFeas⟩, hGap⟩, hTree⟩
  refine ⟨hL, hFeas, hGap, ?_⟩
  exact verifyTree_sound hw w domain (evalCost hw w best) L epsNum epsDen tree hGap hTree

/-! ==========================================================================
    8. Certified Top-k Prune-and-Measure (`verifyTopKCert_sound`, Bean v0.5)
    ========================================================================== -/

/-- Decidable membership of `s` in the certified `topK` finalist list. -/
def inTopK (s : SchedPoint) (topK : List SchedPoint) : Bool :=
  topK.any (fun c => decide (c = s))

theorem mem_of_inTopK {s : SchedPoint} {topK : List SchedPoint}
    (h : inTopK s topK = true) : s ∈ topK := by
  induction topK with
  | nil => simp [inTopK] at h
  | cons hd tl ih =>
    simp only [inTopK, List.any_cons, Bool.or_eq_true, decide_eq_true_eq] at h
    rcases h with rfl | htl
    · exact List.Mem.head tl
    · exact List.Mem.tail hd (ih htl)

/-- Check that every candidate `c ∈ topK` lies in `domain`, is feasible, and has `evalCost ≤ kthCost`. -/
def allTopKValid (hw : HWContract) (w : Workload) (domain : SchedBox)
    (topK : List SchedPoint) (kthCost : Nat) : Bool :=
  topK.all (fun c => inBox c domain && isFeasible hw w c && decide (evalCost hw w c ≤ kthCost))

theorem allTopKValid_sound (hw : HWContract) (w : Workload) (domain : SchedBox)
    (topK : List SchedPoint) (kthCost : Nat)
    (h : allTopKValid hw w domain topK kthCost = true) :
    ∀ c ∈ topK, inBox c domain = true ∧ isFeasible hw w c = true ∧ evalCost hw w c ≤ kthCost := by
  induction topK with
  | nil =>
    intro c hc; cases hc
  | cons hd tl ih =>
    simp only [allTopKValid, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
    rcases h with ⟨⟨⟨hIn, hFeas⟩, hCost⟩, hTl⟩
    intro c hc
    cases hc with
    | head => exact ⟨hIn, hFeas, hCost⟩
    | tail _ hmem => exact ih hTl c hmem

/-- Structural kernel-reducible verifier for Certified Top-k Prune-and-Measure trees.
    Every feasible schedule `s` in `curBox` not listed in `topK` is certified to satisfy
    `kthCost ≤ evalCost hw w s`. -/
def verifyTopKTree (hw : HWContract) (w : Workload) (curBox : SchedBox)
    (topK : List SchedPoint) (kthCost : Nat) : CertTree → Bool
  | .leafFeasible s =>
      isSingletonBox (tightBox w curBox) s &&
      (inTopK s topK || (isFeasible hw w s && decide (kthCost ≤ evalCost hw w s)))
  | .leafInfeasible box =>
      decide (box = curBox) &&
      boxAllInfeasible hw w curBox
  | .pruneByLB box =>
      decide (box = curBox) &&
      decide (kthCost ≤ regionLB hw w curBox)
  | .pruneByDom box witness =>
      decide (box = curBox) &&
      decide (kthCost ≤ evalCost hw w witness) &&
      boxDominatedBy hw w witness curBox
  | .split axis pivot leftBox rightBox left right =>
      boxPartitionComplete curBox axis pivot leftBox rightBox &&
      verifyTopKTree hw w leftBox topK kthCost left &&
      verifyTopKTree hw w rightBox topK kthCost right

theorem verifyTopKTree_sound (hw : HWContract) (w : Workload) (curBox : SchedBox)
    (topK : List SchedPoint) (kthCost : Nat) (tree : CertTree)
    (hTree : verifyTopKTree hw w curBox topK kthCost tree = true) :
    ∀ s, inBox s curBox = true → isFeasible hw w s = true → s ∉ topK →
      kthCost ≤ evalCost hw w s := by
  induction tree generalizing curBox with
  | leafFeasible s0 =>
      intro s hIn hFeas hNotMem
      simp only [verifyTopKTree, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hTree
      rcases hTree with ⟨hSing, hInOrBound⟩
      have hInT := tightBox_sound hw w curBox s hIn hFeas
      have hEq : s = s0 := isSingletonBox_eq hSing hInT
      subst hEq
      rcases hInOrBound with hInTK | ⟨_, hBound⟩
      · exact absurd (mem_of_inTopK hInTK) hNotMem
      · exact hBound
  | leafInfeasible box =>
      intro s hIn hFeas _
      simp only [verifyTopKTree, Bool.and_eq_true, decide_eq_true_eq] at hTree
      rcases hTree with ⟨_, hInf⟩
      have hFalse := boxAllInfeasible_sound hw w curBox hInf s hIn
      rw [hFeas] at hFalse
      cases hFalse
  | pruneByLB box =>
      intro s hIn hFeas _
      simp only [verifyTopKTree, Bool.and_eq_true, decide_eq_true_eq] at hTree
      rcases hTree with ⟨_, hKle⟩
      exact Nat.le_trans hKle (regionLB_sound hw w curBox s hIn hFeas)
  | pruneByDom box witness =>
      intro s hIn hFeas _
      simp only [verifyTopKTree, Bool.and_eq_true, decide_eq_true_eq] at hTree
      rcases hTree with ⟨⟨_, hWBound⟩, hDom⟩
      have hDomS := (boxDominatedBy_sound hw w witness curBox hDom).2 s hIn hFeas
      exact Nat.le_trans hWBound hDomS
  | split axis pivot leftBox rightBox left right ihL ihR =>
      intro s hIn hFeas hNotMem
      simp only [verifyTopKTree, Bool.and_eq_true] at hTree
      rcases hTree with ⟨⟨hPart, hL⟩, hR⟩
      rcases boxPartitionComplete_sound curBox axis pivot leftBox rightBox hPart s hIn with hInL | hInR
      · exact ihL leftBox hL s hInL hFeas hNotMem
      · exact ihR rightBox hR s hInR hFeas hNotMem

/-- Top-level kernel-reducible Certified Top-k Prune-and-Measure checker. -/
def verifyTopKCert (hw : HWContract) (w : Workload) (domain : SchedBox)
    (topK : List SchedPoint) (kthCost : Nat) (tree : CertTree) : Bool :=
  decide (0 < kthCost) &&
  allTopKValid hw w domain topK kthCost &&
  verifyTopKTree hw w domain topK kthCost tree

/-- **Master Certified Top-k Prune-and-Measure Soundness Theorem (Bean v0.5)**:
    Whenever `verifyTopKCert` returns `true`:
      1. Every finalist `c ∈ topK` lies in `domain`, is hardware-feasible, and satisfies
         `evalCost hw w c ≤ kthCost`, AND
      2. Every feasible schedule `s ∈ domain` outside `topK` satisfies
         `kthCost ≤ evalCost hw w s` (so no pruned schedule can beat the top-k set). -/
theorem verifyTopKCert_sound (hw : HWContract) (w : Workload) (domain : SchedBox)
    (topK : List SchedPoint) (kthCost : Nat) (tree : CertTree)
    (h : verifyTopKCert hw w domain topK kthCost tree = true) :
    (∀ c ∈ topK, inBox c domain = true ∧ isFeasible hw w c = true ∧ evalCost hw w c ≤ kthCost) ∧
    (∀ s, inBox s domain = true → isFeasible hw w s = true → s ∉ topK →
      kthCost ≤ evalCost hw w s) := by
  simp only [verifyTopKCert, Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨_, hAll⟩, hTree⟩
  exact ⟨allTopKValid_sound hw w domain topK kthCost hAll,
         verifyTopKTree_sound hw w domain topK kthCost tree hTree⟩

end Bean.Verified.CertifiedOpt
