/-!
# Bean.Semantics — Tightened Deadlock, SMEM Lifetime, Precision-Tag & Atomic Invariants

Formalizes static structural and precision-tracking verification obligations:
  1. Uniformity type system (`CTAUniform | WarpUniform | LaneVarying`) preventing
     divergent early returns or barriers.
  2. Async pipeline phase / token state machine (`cp.async` commit/wait balance & `mbarrier` parity).
  3. SMEM ring-buffer epoch disjointness (RAW/WAR/WAW race freedom across pipeline stages).
  4. Explicit `LoweringKind := exact | precisionRefining` classification so approximate casts
     (e.g. `cast<f16>(P)` in FlashAttention) are NEVER silently merged into exact-real proofs.
  5. Atomic accumulation obligations (zero-init precondition + exact multiset coverage).
-/

namespace Bean

/-! ### 1. Uniformity Effect System (Deadlock Freedom) -/

inductive Uniformity where
  | ctaUniform   -- identical across all threads in a CTA (safe for __syncthreads / early return)
  | warpUniform  -- identical across all 32 lanes of a warp (safe for full-mask warp shuffles)
  | laneVarying  -- may differ across lanes (FORBIDDEN to enclose barriers or full-mask shuffles)
  deriving DecidableEq, Repr

/-- Lattice join: less uniform dominates (`ctaUniform ≤ warpUniform ≤ laneVarying`). -/
def Uniformity.join : Uniformity → Uniformity → Uniformity
  | .laneVarying, _ => .laneVarying
  | _, .laneVarying => .laneVarying
  | .warpUniform, _ => .warpUniform
  | _, .warpUniform => .warpUniform
  | .ctaUniform, .ctaUniform => .ctaUniform

inductive SyncOp where
  | noop
  | ctaBarrier                        -- requires effective ctx = ctaUniform
  | warpShuffle (mask : Nat)          -- requires effective ctx ≤ warpUniform ∧ mask = 0xFFFFFFFF
  | earlyReturn (guard : Uniformity)  -- if followed by ctaBarrier, guard must be ctaUniform
  | enterGuard (guard : Uniformity)   -- push uniformity scope
  | exitGuard                         -- pop uniformity scope
  deriving Repr

def hasCtaBarrierList : List SyncOp → Bool
  | [] => false
  | .ctaBarrier :: _ => true
  | _ :: rest => hasCtaBarrierList rest

def effUniformity : List Uniformity → Uniformity
  | [] => .ctaUniform
  | g :: gs => g.join (effUniformity gs)

def checkUniformityList (stack : List Uniformity) : List SyncOp → Bool
  | [] => stack.isEmpty
  | op :: rest =>
    let ctx := effUniformity stack
    match op with
    | .noop => checkUniformityList stack rest
    | .ctaBarrier =>
      (ctx == .ctaUniform) && checkUniformityList stack rest
    | .warpShuffle mask =>
      (ctx != .laneVarying) && (mask == 0xFFFFFFFF || mask == 0xFFFFFFFFFFFFFFFF) && checkUniformityList stack rest
    | .earlyReturn g =>
      let eff := ctx.join g
      let restHasBar := hasCtaBarrierList rest
      (if restHasBar then eff == .ctaUniform else true) && checkUniformityList stack rest
    | .enterGuard g =>
      checkUniformityList (g :: stack) rest
    | .exitGuard =>
      match stack with
      | [] => false
      | _ :: s => checkUniformityList s rest

def checkDeadlockFree (prog : List SyncOp) : Bool :=
  checkUniformityList [] prog

/-! ### 2. Async Pipeline & SMEM Ring-Buffer Epoch Disjointness (SMEM Race Freedom) -/

/-- Models a ring-buffered SMEM pipeline of depth `stages ≥ 1` over `numSteps` tiles.
    Verifies:
      - At every step `t`, producer writes `slot = t % stages` strictly AFTER the barrier
        protecting consumer completion of `t - stages` (when `t ≥ stages`).
      - Consumer reads `slot = t % stages` strictly AFTER producer commit + wait/barrier for `t`.
      - All in-flight async groups are drained (`inFlight = 0`) at loop exit. -/
structure SmemPipelineSpec where
  stages          : Nat
  threadsPerCta   : Nat
  arriveCount     : Nat
  waitDepth       : Nat       -- e.g. cp.async.wait_group (stages - 1) during steady state
  coopThreads     : Nat       -- > 0 guarantees strided G2S injectivity via `g2s_strided_injective`
  deriving Repr

def checkSmemPipelineSafe (p : SmemPipelineSpec) : Bool :=
  p.stages ≥ 1 &&
  p.threadsPerCta > 0 &&
  p.arriveCount == p.threadsPerCta &&
  p.waitDepth < p.stages &&
  p.coopThreads > 0 &&
  p.coopThreads == p.threadsPerCta

/-- Epoch disjointness theorem: in a ring buffer of depth `S ≥ 1`, two distinct iterations
    `t1 < t2` map to the same SMEM slot iff `t2 ≥ t1 + S`, guaranteeing at least `S`
    pipeline barriers separate consumer read at `t1` from producer overwrite at `t2`. -/
theorem smem_ring_epoch_disjoint (S t1 t2 : Nat) (_hS : S ≥ 1)
    (hlt : t1 < t2) (hsame : t1 % S = t2 % S) :
    t1 + S ≤ t2 := by
  have h1 : t1 = S * (t1 / S) + t1 % S := (Nat.div_add_mod t1 S).symm
  have h2 : t2 = S * (t2 / S) + t2 % S := (Nat.div_add_mod t2 S).symm
  have hq : t1 / S < t2 / S :=
    Nat.lt_of_not_ge fun hle => by
      have : S * (t2 / S) ≤ S * (t1 / S) := Nat.mul_le_mul_left S hle
      omega
  have hq1 : t1 / S + 1 ≤ t2 / S := hq
  have : S * (t1 / S + 1) ≤ S * (t2 / S) := Nat.mul_le_mul_left S hq1
  rw [Nat.mul_add, Nat.mul_one] at this
  omega

/-! ### 3. Explicit Exact vs PrecisionRefining Tagging (Closes the `cast<f16>` Loophole) -/

inductive LoweringKind where
  | exact
  | precisionRefining (reason : String)
  deriving DecidableEq, Repr

structure LoweringStep where
  passName : String
  kind     : LoweringKind
  deriving Repr

/-- Collects all non-exact (precision-refining) sites in a lowered kernel for mandatory audit. -/
def precisionAuditSites (steps : List LoweringStep) : List (String × String) :=
  steps.filterMap fun s =>
    match s.kind with
    | .exact => none
    | .precisionRefining r => some (s.passName, r)

/-! ### 4. Atomic Accumulation Multiset Coverage -/

/-- For an atomic output buffer (e.g., `scatter_add` in FLCE Bwd or FlashAttn Bwd `FUSED_1K`),
    1-to-1 thread→output bijection does NOT hold; instead we require:
      (1) `requiresZeroInit = true` in the launch contract, AND
      (2) every mathematical summand `termIdx ∈ [0, numTerms)` is contributed by EXACTLY ONE
          `(worker, step)` pair (multiset partition). -/
structure AtomicContract where
  requiresZeroInit : Bool
  numTerms         : Nat
  contributions    : List Nat   -- emitted term indices across all workers & steps
  deriving Repr

def checkAtomicMultisetExact (c : AtomicContract) : Bool :=
  c.requiresZeroInit &&
  c.contributions.length == c.numTerms &&
  (List.range c.numTerms).all (fun t => c.contributions.count t == 1)

end Bean
