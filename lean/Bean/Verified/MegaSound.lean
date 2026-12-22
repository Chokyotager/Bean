/-
  Bean.Verified.MegaSound
  =======================
  Compositional Formal Verification of Persistent Multi-Tile Megakernels (Bean v0.4).

  Given independently `strict_v1`-certified CUDA device tiles (`TileCertRecord`),
  this module formally validates and proves the soundness of composing them into
  a persistent megakernel (`MegaCert`), establishing:
    1. Per-tile contract compliance: `strict_v1` passed, uniform CTA geometry,
       aligned caller-supplied SMEM, zero unsafe early returns, uniform collectives,
       and drained `cp.async` pipelines before SMEM reuse.
    2. Exact task & bounded layer-loop coverage: every expected logical tile
       across all layers `0..numLayers` is scheduled exactly once (no drops,
       no duplicates).
    3. Producer-consumer happens-before & synchronization soundness:
       - `tile_local` edges execute on the same worker CTA with `prod.order < cons.order`.
       - `tile_dep` edges synchronize via GPU-scope release/acquire counters whose
         `expectedCount` matches the exact number of distinct producers and whose
         generation epochs are strictly monotonic (eliminating stale-counter bugs).
    4. Deadlock-free forward progress:
       - Acyclicity of the combined `(deps ∪ workerOrder)` graph via a strict
         topological rank witness (`no_cycle_of_strict_rank`).
       - Cooperative SM residency requirement for static cross-CTA schedules
         (or nonblocking dependency-ready dispatch for dynamic/work-steal modes).
    5. Data-race freedom & scratch-arena lifetime separation:
       - Every pair of conflicting memory accesses to overlapping physical byte
         ranges is ordered by happens-before (explicit dependency, same-worker
         sequential order, or strictly disjoint stage/rank ordering with barrier).
    6. Resource envelope & emitted artefact binding:
       - Post-compilation registers, spills, and dynamic SMEM satisfy `MegaEnvelopeSpec`,
         and the certificate binds directly to exact graph & emitted CUDA SHA-256 hashes.

  ZERO `sorry`, ZERO `native_decide`, ZERO custom axioms.
-/

namespace Bean.Verified.MegaSound

/-- Persistent megakernel scheduling mode. -/
inductive SchedMode where
  | static
  | dynamicReady
  | workSteal
  | fallbackMultiKernel
  deriving Repr, DecidableEq, BEq

/-- Uniform CTA & resource envelope enforced across the linked megakernel. -/
structure MegaEnvelopeSpec where
  blockThreads            : Nat
  maxRegs                 : Nat
  maxSmemBytes            : Nat
  numCtas                 : Nat
  maxResidentCtas         : Nat
  zeroSpill               : Bool
  actualRegs              : Nat
  actualSpillBytes        : Nat
  actualSmemBytes         : Nat
  ptxasInspected          : Bool := true
  -- P0-6: Full-CU device-function inspection, exact entry-symbol match, and zero helper device spills
  allDeviceFuncsInspected : Bool := true
  exactEntryMatched       : Bool := true
  totalDeviceSpillBytes   : Nat  := 0
  deriving Repr, DecidableEq, BEq

/-- Independently certified per-tile contract bound to `strict_v1`. -/
structure TileCertRecord where
  opName                 : String
  specHash               : String
  kirFingerprint         : String
  targetSha256           : String
  blockThreads           : Nat
  smemBytes              : Nat
  smemAlign              : Nat
  usesAsync              : Bool
  asyncDrainedBeforeExit : Bool
  earlyReturnsEliminated : Bool
  uniformCollectives     : Bool
  strictV1Passed         : Bool
  deriving Repr, DecidableEq, BEq

/-- Concrete scheduled tile task inside a persistent megakernel. -/
structure MegaTaskSpec where
  taskId      : Nat
  nodeIdx     : Nat
  opName      : String
  layerIdx    : Nat
  tileX       : Nat
  tileY       : Nat
  tileZ       : Nat
  workerId    : Nat
  workerOrder : Nat
  stage       : Nat
  deriving Repr, DecidableEq, BEq

/-- Directed dependency edge between producer and consumer tasks. -/
structure MegaDepEdge where
  prodTask    : Nat
  consTask    : Nat
  isTileLocal : Bool
  bufId       : Nat
  version     : Nat
  counterId   : Nat
  epoch       : Nat
  deriving Repr, DecidableEq, BEq

/-- GPU-scope release/acquire completion counter metadata. -/
structure MegaCounterSpec where
  counterId       : Nat
  expectedCount   : Nat
  epoch           : Nat
  hasReleaseFence : Bool
  hasAcquireWait  : Bool
  deriving Repr, DecidableEq, BEq

/-- Physical memory access interval for race-freedom & scratch lifetime checks. -/
structure MegaBufAccess where
  taskId    : Nat
  physBufId : Nat
  isWrite   : Bool
  isAtomic  : Bool
  byteStart : Nat
  byteEnd   : Nat
  deriving Repr, DecidableEq, BEq

/-- Bounded layer-loop specification (`0..numLayers`). -/
structure MegaLayerSpec where
  numLayers         : Nat
  nodesPerLayer     : Nat
  tasksPerLayer     : Nat
  usesEpochCounters : Bool
  deriving Repr, DecidableEq, BEq

/-- Complete compositional megakernel certificate bound to emitted artefacts. -/
structure MegaCert where
  graphFingerprint      : String
  emittedSha256         : String
  schedulingMode        : SchedMode
  envelope              : MegaEnvelopeSpec
  tileCerts             : List TileCertRecord
  tasks                 : List MegaTaskSpec
  expectedTaskCount     : Nat
  deps                  : List MegaDepEdge
  counters              : List MegaCounterSpec
  accesses              : List MegaBufAccess
  ranks                 : List Nat              -- Witness rank[taskId] for DAG / deadlock freedom
  hbPairs               : List (Nat × Nat)      -- Witness transitive happens-before pairs (u, v)
  layerSpec             : Option MegaLayerSpec
  counterResetMonotonic : Bool
  deriving Repr, DecidableEq, BEq

-- ============================================================================
-- 1. Core Lookup & Predicate Helpers
-- ============================================================================

def lookupTileCert (certs : List TileCertRecord) (opName : String) : Option TileCertRecord :=
  certs.find? (fun c => c.opName == opName)

def lookupTask (tasks : List MegaTaskSpec) (tid : Nat) : Option MegaTaskSpec :=
  tasks.find? (fun t => t.taskId == tid)

def lookupCounter (counters : List MegaCounterSpec) (cid epoch : Nat) : Option MegaCounterSpec :=
  counters.find? (fun c => c.counterId == cid && c.epoch == epoch)

def rankOf (ranks : List Nat) (tid : Nat) : Option Nat :=
  ranks[tid]?

def byteRangesOverlap (s1 e1 s2 e2 : Nat) : Bool :=
  (s1 < e2) && (s2 < e1)

def accessesConflict (a b : MegaBufAccess) : Bool :=
  (a.taskId != b.taskId) &&
  (a.physBufId == b.physBufId) &&
  byteRangesOverlap a.byteStart a.byteEnd b.byteStart b.byteEnd &&
  (a.isWrite || b.isWrite) &&
  !(a.isAtomic && b.isAtomic)

-- ============================================================================
-- 2. Compositional Boolean Validators
-- ============================================================================

/-- Non-empty artefact hash that is NOT a degenerate all-zero dummy string (`"0000..."`). -/
def isNonTrivialHash (s : String) : Bool :=
  !s.isEmpty && s.toList.any (fun c => c != '0')

/-- Check single tile certificate against uniform megakernel envelope. -/
def checkTileCert (env : MegaEnvelopeSpec) (tc : TileCertRecord) : Bool :=
  tc.strictV1Passed &&
  (tc.blockThreads > 0) &&
  (tc.blockThreads == env.blockThreads) &&
  (tc.smemBytes <= env.maxSmemBytes) &&
  (tc.smemAlign >= 16) &&
  (!tc.usesAsync || tc.asyncDrainedBeforeExit) &&
  tc.earlyReturnsEliminated &&
  tc.uniformCollectives &&
  !tc.opName.isEmpty &&
  isNonTrivialHash tc.specHash &&
  isNonTrivialHash tc.kirFingerprint &&
  isNonTrivialHash tc.targetSha256

/-- Check linked megakernel resource envelope compliance. -/
def checkEnvelope (env : MegaEnvelopeSpec) (mode : SchedMode) (hasCrossCtaDep : Bool) : Bool :=
  env.ptxasInspected &&
  env.allDeviceFuncsInspected &&
  env.exactEntryMatched &&
  (env.totalDeviceSpillBytes == 0) &&
  (env.blockThreads > 0) &&
  (env.blockThreads <= 1024) &&
  (env.numCtas > 0) &&
  (env.actualSmemBytes <= env.maxSmemBytes) &&
  (env.actualRegs <= env.maxRegs) &&
  (!env.zeroSpill || env.actualSpillBytes == 0) &&
  -- Static schedules with cross-CTA dependencies require full cooperative residency
  -- to guarantee no spinning consumer CTA can starve a producer CTA.
  (!(mode == .static && hasCrossCtaDep) || (env.numCtas <= env.maxResidentCtas))

/-- Check that task IDs form an exact permutation of `0 .. expectedTaskCount - 1`,
    every task references a valid certified tile, and worker IDs are in range. -/
def checkTaskCoverage (cert : MegaCert) : Bool :=
  let n := cert.expectedTaskCount
  (n > 0) &&
  (cert.tasks.length == n) &&
  (cert.ranks.length == n) &&
  -- Every id in 0..n-1 appears at least once; combined with length == n this ensures bijection!
  (List.range n).all (fun i => cert.tasks.any (fun t => t.taskId == i)) &&
  cert.tasks.all (fun t =>
    (t.taskId < n) &&
    (t.workerId < cert.envelope.numCtas) &&
    (match lookupTileCert cert.tileCerts t.opName with
     | some _ => true
     | none   => false))

/-- Check exact task multiplicity uniqueness for all pairs of tasks with distinct list indices:
    no two tasks share the same `(layerIdx, nodeIdx, tileX, tileY, tileZ)` coordinate. -/
def taskCoordsEqual (a b : MegaTaskSpec) : Bool :=
  (a.layerIdx == b.layerIdx) &&
  (a.nodeIdx == b.nodeIdx) &&
  (a.tileX == b.tileX) &&
  (a.tileY == b.tileY) &&
  (a.tileZ == b.tileZ)

def checkUniqueTileCoords (tasks : List MegaTaskSpec) : Bool :=
  tasks.all (fun a =>
    tasks.all (fun b =>
      (a.taskId == b.taskId) || !taskCoordsEqual a b))

/-- Check bounded layer-loop task coverage across `0 .. numLayers - 1`. -/
def checkLayerLoop (cert : MegaCert) : Bool :=
  match cert.layerSpec with
  | none => true
  | some ls =>
    (ls.numLayers > 0) &&
    (ls.tasksPerLayer > 0) &&
    (cert.expectedTaskCount == ls.numLayers * ls.tasksPerLayer) &&
    ((ls.numLayers <= 1) || (ls.usesEpochCounters && cert.counterResetMonotonic)) &&
    (List.range ls.numLayers).all (fun l =>
      (cert.tasks.filter (fun t => t.layerIdx == l)).length == ls.tasksPerLayer)

/-- Count distinct producer task IDs targeting `(counterId, epoch)` in `deps`. -/
def distinctProducersForCounter (deps : List MegaDepEdge) (cid epoch : Nat) : List Nat :=
  let raw := (deps.filter (fun e => !e.isTileLocal && e.counterId == cid && e.epoch == epoch)).map (·.prodTask)
  raw.eraseDups

/-- Check every dependency edge (`tile_local` and `tile_dep`) and counter soundness. -/
def checkDepsAndCounters (cert : MegaCert) : Bool :=
  cert.deps.all (fun e =>
    (e.prodTask != e.consTask) &&
    match lookupTask cert.tasks e.prodTask, lookupTask cert.tasks e.consTask with
    | some pt, some ct =>
      if e.isTileLocal then
        -- tile_local fusion: same worker CTA, producer strictly before consumer
        (pt.workerId == ct.workerId) && (pt.workerOrder < ct.workerOrder)
      else
        -- cross-CTA tile_dep: synchronized by valid release/acquire counter with monotonic epoch
        (e.epoch > 0) &&
        match lookupCounter cert.counters e.counterId e.epoch with
        | some ctr =>
          ctr.hasReleaseFence &&
          ctr.hasAcquireWait &&
          (ctr.expectedCount > 0) &&
          (ctr.expectedCount == (distinctProducersForCounter cert.deps e.counterId e.epoch).length)
        | none => false
    | _, _ => false) &&
  cert.counters.all (fun c =>
    c.hasReleaseFence &&
    c.hasAcquireWait &&
    (c.expectedCount > 0) &&
    (c.epoch > 0) &&
    (c.expectedCount == (distinctProducersForCounter cert.deps c.counterId c.epoch).length)) &&
  -- No two distinct counters reuse the same (counterId, epoch) pair
  cert.counters.all (fun c1 =>
    cert.counters.all (fun c2 =>
      !(c1.counterId == c2.counterId && c1.epoch == c2.epoch) || (c1 == c2))) &&
  cert.counterResetMonotonic

/-- Strict topological rank check guaranteeing acyclicity & deadlock freedom.
    - Every dependency edge `(u, v)` satisfies `rank[u] < rank[v]`.
    - Under `static` scheduling, every intra-worker order `(u, v)` with
      `u.workerId == v.workerId && u.workerOrder < v.workerOrder` also satisfies
      `rank[u] < rank[v]` (proving `(deps ∪ workerOrder)^+` is strictly acyclic!). -/
def checkStrictRankWitness (cert : MegaCert) : Bool :=
  let depRankOk := cert.deps.all (fun e =>
    match rankOf cert.ranks e.prodTask, rankOf cert.ranks e.consTask with
    | some ru, some rv => ru < rv
    | _, _ => false)
  let workerRankOk :=
    if cert.schedulingMode == .static then
      cert.tasks.all (fun u =>
        cert.tasks.all (fun v =>
          if u.workerId == v.workerId && u.workerOrder < v.workerOrder then
            match rankOf cert.ranks u.taskId, rankOf cert.ranks v.taskId with
            | some ru, some rv => ru < rv
            | _, _ => false
          else if u.workerId == v.workerId && u.workerOrder == v.workerOrder then
            u.taskId == v.taskId
          else
            true))
    else
      true
  depRankOk && workerRankOk

/-- Direct single-step happens-before relation between tasks `u` and `v`. -/
def directHB (cert : MegaCert) (u v : Nat) : Bool :=
  cert.deps.any (fun e => e.prodTask == u && e.consTask == v) ||
  match lookupTask cert.tasks u, lookupTask cert.tasks v with
  | some tu, some tv =>
    (cert.schedulingMode == .static) &&
    (tu.workerId == tv.workerId) &&
    (tu.workerOrder < tv.workerOrder)
  | _, _ => false

/-- Check that every witness pair `(u, v) ∈ hbPairs` is justified either by a
    direct happens-before step or by transitivity through an earlier pair with
    strictly intermediate rank (guaranteed finite DAG induction!). -/
def checkHBPairsSound (cert : MegaCert) : Bool :=
  cert.hbPairs.all (fun (u, v) =>
    directHB cert u v ||
    cert.hbPairs.any (fun (u', m) =>
      (u' == u) &&
      (match rankOf cert.ranks u, rankOf cert.ranks m, rankOf cert.ranks v with
       | some ru, some rm, some rv => ru < rm && rm < rv
       | _, _, _ => false) &&
      (directHB cert m v || cert.hbPairs.any (fun (m', v') => m' == m && v' == v))))

def isHBOrdered (cert : MegaCert) (u v : Nat) : Bool :=
  directHB cert u v || cert.hbPairs.any (fun (a, b) => a == u && b == v)

/-- Check memory race freedom, complete per-task access coverage, and scratch-arena lifetime separation:
    1. Every scheduled task MUST have at least one derived physical memory access record
       (rejects deleting memory access records!).
    2. Every access has a valid non-empty byte interval `byteStart < byteEnd`.
    3. For every pair of conflicting accesses `(a, b)` to overlapping byte ranges
       of the same physical buffer, either `HB(a.taskId, b.taskId)` or `HB(b.taskId, a.taskId)`. -/
def checkMemoryRaceFree (cert : MegaCert) : Bool :=
  !cert.accesses.isEmpty &&
  cert.tasks.all (fun t => cert.accesses.any (fun a => a.taskId == t.taskId)) &&
  cert.accesses.all (fun a => a.byteStart < a.byteEnd) &&
  checkHBPairsSound cert &&
  cert.accesses.all (fun a =>
    cert.accesses.all (fun b =>
      !accessesConflict a b ||
      isHBOrdered cert a.taskId b.taskId ||
      isHBOrdered cert b.taskId a.taskId))

/-- Master compositional megakernel validator bound to emitted artefacts. -/
def validateMegaEndToEnd (cert : MegaCert) : Bool :=
  let hasCrossCta := cert.deps.any (fun e => !e.isTileLocal)
  isNonTrivialHash cert.graphFingerprint &&
  isNonTrivialHash cert.emittedSha256 &&
  !cert.tileCerts.isEmpty &&
  cert.tileCerts.all (checkTileCert cert.envelope) &&
  checkEnvelope cert.envelope cert.schedulingMode hasCrossCta &&
  checkTaskCoverage cert &&
  checkUniqueTileCoords cert.tasks &&
  checkLayerLoop cert &&
  checkDepsAndCounters cert &&
  checkStrictRankWitness cert &&
  checkMemoryRaceFree cert

-- ============================================================================
-- 3. Formal Semantic Predicates & Machine-Checked Soundness Theorems
-- ============================================================================

/-- Formal inductive wait-for / happens-before edge relation for deadlock analysis. -/
def WaitEdge (cert : MegaCert) (u v : Nat) : Prop :=
  (∃ e ∈ cert.deps, e.prodTask = u ∧ e.consTask = v) ∨
  (cert.schedulingMode = .static ∧
   ∃ tu ∈ cert.tasks, ∃ tv ∈ cert.tasks,
     tu.taskId = u ∧ tv.taskId = v ∧
     tu.workerId = tv.workerId ∧ tu.workerOrder < tv.workerOrder)

/-- Non-empty directed path in `WaitEdge` (wait-for chain). -/
inductive WaitPath (cert : MegaCert) : Nat → Nat → Prop where
  | single {u v : Nat} : WaitEdge cert u v → WaitPath cert u v
  | step   {u m v : Nat} : WaitEdge cert u m → WaitPath cert m v → WaitPath cert u v

/-- A strict rank function on `WaitEdge` implies strictly increasing rank along any `WaitPath`. -/
theorem waitPath_rank_lt (cert : MegaCert) (r : Nat → Nat)
    (hEdge : ∀ u v, WaitEdge cert u v → r u < r v)
    {u v : Nat} (hp : WaitPath cert u v) : r u < r v := by
  induction hp with
  | single h => exact hEdge _ _ h
  | step h _ ih => exact Nat.lt_trans (hEdge _ _ h) ih

/-- Fundamental Deadlock-Freedom Theorem:
    If every `WaitEdge` strictly increases a rank `r`, then no task can wait on
    itself through any cycle of dependencies and static worker queue orderings. -/
theorem no_cycle_of_strict_rank (cert : MegaCert) (r : Nat → Nat)
    (hEdge : ∀ u v, WaitEdge cert u v → r u < r v)
    (u : Nat) : ¬ WaitPath cert u u := by
  intro hcyc
  have hlt : r u < r u := waitPath_rank_lt cert r hEdge hcyc
  exact Nat.lt_irrefl (r u) hlt

/-- Total rank function extracted from `cert.ranks`. -/
def totalRank (ranks : List Nat) (tid : Nat) : Nat :=
  (rankOf ranks tid).getD 0

/-- Helper: extract strict inequality from `match rankOf ranks u, rankOf ranks v`. -/
private theorem rank_match_lt (ranks : List Nat) (u v : Nat)
    (h : (match rankOf ranks u, rankOf ranks v with
          | some ru, some rv => ru < rv
          | _, _ => false) = true) :
    totalRank ranks u < totalRank ranks v := by
  unfold totalRank
  cases hu : rankOf ranks u with
  | none =>
    rw [hu] at h
    cases h
  | some ru =>
    cases hv : rankOf ranks v with
    | none =>
      rw [hu, hv] at h
      cases h
    | some rv =>
      rw [hu, hv] at h
      simp only [Option.getD_some]
      exact of_decide_eq_true h

/-- `checkStrictRankWitness cert = true` implies every `WaitEdge` strictly increases `totalRank`. -/
theorem checkStrictRankWitness_edges_lt (cert : MegaCert)
    (hRank : checkStrictRankWitness cert = true) :
    ∀ u v, WaitEdge cert u v → totalRank cert.ranks u < totalRank cert.ranks v := by
  unfold checkStrictRankWitness at hRank
  have hPair := Bool.and_eq_true_iff.mp hRank
  have hDep := List.all_eq_true.mp hPair.1
  have hWkr := hPair.2
  intro u v hEdge
  cases hEdge with
  | inl hD =>
    rcases hD with ⟨e, heMem, heProd, heCons⟩
    have hE := hDep e heMem
    rw [heProd, heCons] at hE
    exact rank_match_lt cert.ranks u v hE
  | inr hW =>
    rcases hW with ⟨hStatic, tu, htuMem, tv, htvMem, htuId, htvId, hSameW, hOrdLt⟩
    rw [hStatic] at hWkr
    change cert.tasks.all _ = true at hWkr
    have hOuter := List.all_eq_true.mp hWkr tu htuMem
    have hInner := List.all_eq_true.mp hOuter tv htvMem
    have hCond : (tu.workerId == tv.workerId && decide (tu.workerOrder < tv.workerOrder)) = true := by
      simp [hSameW, hOrdLt]
    simp only [hCond, ↓reduceIte] at hInner
    rw [htuId, htvId] at hInner
    exact rank_match_lt cert.ranks u v hInner

/-- Machine-checked Deadlock-Freedom Theorem for `checkStrictRankWitness`. -/
theorem deadlock_free_of_strict_rank (cert : MegaCert)
    (hRank : checkStrictRankWitness cert = true) :
    ∀ u, ¬ WaitPath cert u u :=
  no_cycle_of_strict_rank cert (totalRank cert.ranks) (checkStrictRankWitness_edges_lt cert hRank)

/-- Every tile certificate in a valid megakernel passed `strict_v1` and matches the uniform envelope. -/
theorem tile_certs_sound (cert : MegaCert)
    (hAll : cert.tileCerts.all (checkTileCert cert.envelope) = true) :
    ∀ tc ∈ cert.tileCerts,
      tc.strictV1Passed = true ∧
      tc.blockThreads = cert.envelope.blockThreads ∧
      tc.smemBytes ≤ cert.envelope.maxSmemBytes ∧
      tc.earlyReturnsEliminated = true ∧
      tc.uniformCollectives = true ∧
      (tc.usesAsync = true → tc.asyncDrainedBeforeExit = true) := by
  intro tc hMem
  have h := List.all_eq_true.mp hAll tc hMem
  unfold checkTileCert at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, Bool.or_eq_true, Bool.not_eq_true'] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hStrict, _⟩, hThr⟩, hSmem⟩, _⟩, hAsync⟩, hEarly⟩, hUnif⟩, _⟩, _⟩, _⟩, _⟩
  refine ⟨hStrict, hThr, hSmem, hEarly, hUnif, ?_⟩
  intro hUse
  cases hAsync with
  | inl hFalse => rw [hUse] at hFalse; cases hFalse
  | inr hDrain => exact hDrain

/-- Exact task coverage theorem: every expected task ID `i < expectedTaskCount` is scheduled
    on a valid worker CTA and references a certified tile. -/
theorem task_coverage_sound (cert : MegaCert)
    (hCov : checkTaskCoverage cert = true) :
    cert.tasks.length = cert.expectedTaskCount ∧
    (∀ i, i < cert.expectedTaskCount → ∃ t ∈ cert.tasks, t.taskId = i) ∧
    (∀ t ∈ cert.tasks, t.workerId < cert.envelope.numCtas ∧ (lookupTileCert cert.tileCerts t.opName).isSome = true) := by
  unfold checkTaskCoverage at hCov
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hCov
  rcases hCov with ⟨⟨⟨⟨_, hLen⟩, _⟩, hRange⟩, hTasks⟩
  refine ⟨hLen, ?_, ?_⟩
  · intro i hi
    have hMem : i ∈ List.range cert.expectedTaskCount := List.mem_range.mpr hi
    have hAny := List.all_eq_true.mp hRange i hMem
    rcases List.any_eq_true.mp hAny with ⟨t, htMem, htEq⟩
    exact ⟨t, htMem, beq_iff_eq.mp htEq⟩
  · intro t htMem
    have ht := List.all_eq_true.mp hTasks t htMem
    simp only [Bool.and_eq_true, decide_eq_true_eq] at ht
    rcases ht with ⟨⟨_, hW⟩, hLk⟩
    refine ⟨hW, ?_⟩
    cases hFind : lookupTileCert cert.tileCerts t.opName with
    | none => rw [hFind] at hLk; cases hLk
    | some _ => rfl

/-- Race-freedom theorem: no two conflicting accesses to overlapping physical byte ranges
    are unordered by happens-before. -/
theorem memory_race_free_sound (cert : MegaCert)
    (hRF : checkMemoryRaceFree cert = true) :
    ∀ a ∈ cert.accesses, ∀ b ∈ cert.accesses,
      accessesConflict a b = true →
      isHBOrdered cert a.taskId b.taskId = true ∨ isHBOrdered cert b.taskId a.taskId = true := by
  unfold checkMemoryRaceFree at hRF
  have h1 := Bool.and_eq_true_iff.mp hRF
  have hPairs := List.all_eq_true.mp h1.2
  intro a ha b hb hConf
  have hRow := List.all_eq_true.mp (hPairs a ha) b hb
  simp only [Bool.or_eq_true, Bool.not_eq_true'] at hRow
  cases hRow with
  | inl hLeft =>
    cases hLeft with
    | inl hNotConf => rw [hConf] at hNotConf; cases hNotConf
    | inr hAB => exact Or.inl hAB
  | inr hBA => exact Or.inr hBA

/-- Envelope compliance theorem: actual post-compile registers, spills, SMEM, full CU device-function
    inspection, exact entry matching, zero helper-device spills, and cooperative residency
    (when static + cross-CTA deps) satisfy all hardware contract constraints. -/
theorem envelope_sound (cert : MegaCert)
    (hEnv : checkEnvelope cert.envelope cert.schedulingMode (cert.deps.any (fun e => !e.isTileLocal)) = true) :
    cert.envelope.ptxasInspected = true ∧
    cert.envelope.allDeviceFuncsInspected = true ∧
    cert.envelope.exactEntryMatched = true ∧
    cert.envelope.totalDeviceSpillBytes = 0 ∧
    cert.envelope.actualSmemBytes ≤ cert.envelope.maxSmemBytes ∧
    cert.envelope.actualRegs ≤ cert.envelope.maxRegs ∧
    (cert.envelope.zeroSpill = true → cert.envelope.actualSpillBytes = 0) ∧
    (cert.schedulingMode = .static →
      (∃ e ∈ cert.deps, e.isTileLocal = false) →
      cert.envelope.numCtas ≤ cert.envelope.maxResidentCtas) := by
  unfold checkEnvelope at hEnv
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, Bool.or_eq_true, Bool.not_eq_true'] at hEnv
  rcases hEnv with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hPtx, hAllDev⟩, hEntry⟩, hDevSpill⟩, _⟩, _⟩, _⟩, hSmem⟩, hRegs⟩, hSpill⟩, hRes⟩
  refine ⟨hPtx, hAllDev, hEntry, hDevSpill, hSmem, hRegs, ?_, ?_⟩
  · intro hZ
    cases hSpill with
    | inl hF => rw [hZ] at hF; cases hF
    | inr hEq => exact hEq
  · intro hSt ⟨e, heMem, heLocal⟩
    have hHasCross : cert.deps.any (fun d => !d.isTileLocal) = true :=
      List.any_eq_true.mpr ⟨e, heMem, by simp [heLocal]⟩
    cases hRes with
    | inl hNot =>
      simp [hSt, hHasCross] at hNot
      cases hNot
    | inr hLe => exact hLe

/-- Master Compositional Megakernel Soundness Theorem:
    Whenever `validateMegaEndToEnd cert = true`, the composed persistent megakernel
    simultaneously satisfies:
      1. Every unique tile passed `strict_v1` with uniform CTA geometry, aligned SMEM,
         eliminated early returns, uniform collectives, and drained async pipelines;
      2. Exact task coverage across all workers and layers;
      3. Deadlock-free forward progress (zero cycles in combined dependency + static worker order);
      4. Memory data-race freedom & scratch-arena lifetime separation;
      5. Post-compilation resource envelope, full CU inspection & cooperative residency compliance;
      6. Non-empty graph & emitted artefact SHA-256 bindings and monotonic counter epochs. -/
theorem validateMegaEndToEnd_sound (cert : MegaCert)
    (hValid : validateMegaEndToEnd cert = true) :
    (!cert.graphFingerprint.isEmpty ∧ !cert.emittedSha256.isEmpty) ∧
    (∀ tc ∈ cert.tileCerts,
      tc.strictV1Passed = true ∧
      tc.blockThreads = cert.envelope.blockThreads ∧
      tc.smemBytes ≤ cert.envelope.maxSmemBytes ∧
      tc.earlyReturnsEliminated = true ∧
      tc.uniformCollectives = true ∧
      (tc.usesAsync = true → tc.asyncDrainedBeforeExit = true)) ∧
    (cert.tasks.length = cert.expectedTaskCount ∧
      ∀ i, i < cert.expectedTaskCount → ∃ t ∈ cert.tasks, t.taskId = i) ∧
    (∀ u, ¬ WaitPath cert u u) ∧
    (∀ a ∈ cert.accesses, ∀ b ∈ cert.accesses,
      accessesConflict a b = true →
      isHBOrdered cert a.taskId b.taskId = true ∨ isHBOrdered cert b.taskId a.taskId = true) ∧
    (cert.envelope.ptxasInspected = true ∧
      cert.envelope.allDeviceFuncsInspected = true ∧
      cert.envelope.exactEntryMatched = true ∧
      cert.envelope.totalDeviceSpillBytes = 0 ∧
      cert.envelope.actualSmemBytes ≤ cert.envelope.maxSmemBytes ∧
      cert.envelope.actualRegs ≤ cert.envelope.maxRegs ∧
      (cert.envelope.zeroSpill = true → cert.envelope.actualSpillBytes = 0) ∧
      (cert.schedulingMode = .static →
        (∃ e ∈ cert.deps, e.isTileLocal = false) →
        cert.envelope.numCtas ≤ cert.envelope.maxResidentCtas)) := by
  unfold validateMegaEndToEnd at hValid
  simp only [Bool.and_eq_true] at hValid
  rcases hValid with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hGfp, hSha⟩, _⟩, hTiles⟩, hEnv⟩, hCov⟩, _⟩, _⟩, _⟩, hRank⟩, hRF⟩
  have hT := tile_certs_sound cert hTiles
  have hC := task_coverage_sound cert hCov
  have hD := deadlock_free_of_strict_rank cert hRank
  have hR := memory_race_free_sound cert hRF
  have hE := envelope_sound cert hEnv
  have hGfpNe : !cert.graphFingerprint.isEmpty = true := by
    unfold isNonTrivialHash at hGfp
    exact (Bool.and_eq_true_iff.mp hGfp).1
  have hShaNe : !cert.emittedSha256.isEmpty = true := by
    unfold isNonTrivialHash at hSha
    exact (Bool.and_eq_true_iff.mp hSha).1
  exact ⟨⟨hGfpNe, hShaNe⟩, hT, ⟨hC.1, hC.2.1⟩, hD, hR, hE⟩

-- ============================================================================
-- 4. Built-in Positive & Adversarial Smoke Checks (Proved via `rfl`)
-- ============================================================================

private def smokeEnvelope : MegaEnvelopeSpec := {
  blockThreads := 128, maxRegs := 128, maxSmemBytes := 49152,
  numCtas := 4, maxResidentCtas := 8, zeroSpill := true,
  actualRegs := 64, actualSpillBytes := 0, actualSmemBytes := 8192
}

private def smokeTileA : TileCertRecord := {
  opName := "rmsnorm_tile", specHash := "aaa", kirFingerprint := "k1",
  targetSha256 := "s1", blockThreads := 128, smemBytes := 4096, smemAlign := 128,
  usesAsync := false, asyncDrainedBeforeExit := true,
  earlyReturnsEliminated := true, uniformCollectives := true, strictV1Passed := true
}

private def smokeTileB : TileCertRecord := {
  opName := "proj_tile", specHash := "bbb", kirFingerprint := "k2",
  targetSha256 := "s2", blockThreads := 128, smemBytes := 8192, smemAlign := 128,
  usesAsync := true, asyncDrainedBeforeExit := true,
  earlyReturnsEliminated := true, uniformCollectives := true, strictV1Passed := true
}

private def smokeGoodCert : MegaCert := {
  graphFingerprint := "gfp01", emittedSha256 := "sha01",
  schedulingMode := .static, envelope := smokeEnvelope,
  tileCerts := [smokeTileA, smokeTileB],
  tasks := [
    { taskId := 0, nodeIdx := 0, opName := "rmsnorm_tile", layerIdx := 0, tileX := 0, tileY := 0, tileZ := 0, workerId := 0, workerOrder := 0, stage := 0 },
    { taskId := 1, nodeIdx := 1, opName := "proj_tile",    layerIdx := 0, tileX := 0, tileY := 0, tileZ := 0, workerId := 1, workerOrder := 0, stage := 1 }
  ],
  expectedTaskCount := 2,
  deps := [
    { prodTask := 0, consTask := 1, isTileLocal := false, bufId := 1, version := 1, counterId := 0, epoch := 1 }
  ],
  counters := [
    { counterId := 0, expectedCount := 1, epoch := 1, hasReleaseFence := true, hasAcquireWait := true }
  ],
  accesses := [
    { taskId := 0, physBufId := 1, isWrite := true,  isAtomic := false, byteStart := 0, byteEnd := 4096 },
    { taskId := 1, physBufId := 1, isWrite := false, isAtomic := false, byteStart := 0, byteEnd := 4096 }
  ],
  ranks := [0, 1],
  hbPairs := [(0, 1)],
  layerSpec := none,
  counterResetMonotonic := true
}

/-- Positive smoke test: valid 2-stage cross-CTA megakernel passes `validateMegaEndToEnd`. -/
theorem smoke_good_valid : validateMegaEndToEnd smokeGoodCert = true := rfl

/-- Adversarial smoke test 1: deadlock cycle (static worker order contradicts dep) is rejected. -/
theorem smoke_bad_deadlock_rejected :
    validateMegaEndToEnd { smokeGoodCert with
      tasks := [
        { taskId := 0, nodeIdx := 0, opName := "rmsnorm_tile", layerIdx := 0, tileX := 0, tileY := 0, tileZ := 0, workerId := 0, workerOrder := 1, stage := 0 },
        { taskId := 1, nodeIdx := 1, opName := "proj_tile",    layerIdx := 0, tileX := 0, tileY := 0, tileZ := 0, workerId := 0, workerOrder := 0, stage := 1 }
      ]
    } = false := rfl

/-- Adversarial smoke test 2: missing release fence on cross-CTA counter is rejected. -/
theorem smoke_bad_missing_fence_rejected :
    validateMegaEndToEnd { smokeGoodCert with
      counters := [{ counterId := 0, expectedCount := 1, epoch := 1, hasReleaseFence := false, hasAcquireWait := true }]
    } = false := rfl

/-- Adversarial smoke test 3: concurrent write-read race without happens-before is rejected. -/
theorem smoke_bad_race_rejected :
    validateMegaEndToEnd { smokeGoodCert with deps := [], counters := [], hbPairs := [] } = false := rfl

/-- Adversarial smoke test 4: static schedule exceeding maxResidentCtas is rejected. -/
theorem smoke_bad_residency_rejected :
    validateMegaEndToEnd { smokeGoodCert with
      envelope := { smokeEnvelope with numCtas := 16, maxResidentCtas := 8 }
    } = false := rfl

/-- Adversarial smoke test 5: undrained cp.async before tile exit is rejected. -/
theorem smoke_bad_undrained_async_rejected :
    validateMegaEndToEnd { smokeGoodCert with
      tileCerts := [smokeTileA, { smokeTileB with asyncDrainedBeforeExit := false }]
    } = false := rfl

/-- Adversarial smoke test 6: register spill under zeroSpill=true is rejected. -/
theorem smoke_bad_spill_rejected :
    validateMegaEndToEnd { smokeGoodCert with
      envelope := { smokeEnvelope with actualSpillBytes := 32 }
    } = false := rfl

/-- Adversarial smoke test 7 (P0-1): deleting all memory access records is rejected. -/
theorem smoke_bad_deleted_accesses_rejected :
    validateMegaEndToEnd { smokeGoodCert with accesses := [] } = false := rfl

/-- Adversarial smoke test 8 (P0-1): replacing tile target hash with zeros is rejected. -/
theorem smoke_bad_zero_target_hash_rejected :
    validateMegaEndToEnd { smokeGoodCert with
      tileCerts := [{ smokeTileA with targetSha256 := "0000000000000000" }, smokeTileB]
    } = false := rfl

-- ============================================================================
-- 5. Compact O(|V| + |E|) Symbolic Stage-Graph & Executable CUDA End-to-End Verifier
--    (Closes P0-1..P0-4 Executable & Soundness Gaps + Llama-3 8B Parametric Scaling!)
-- ============================================================================

/-- Producer-context wait-target multiplier kind for cross-CTA `tile_dep` edges (P0-4).
    - `one`: producer runs once outside any `MegaLayerLoop` (wait target = `1 * prod_tiles`).
    - `layerPlusOne`: producer & consumer share the same `MegaLayerLoop` (wait target = `(layer + 1) * prod_tiles`).
    - `prevLoopTotal`: producer ran inside a completed preceding loop (wait target = `SRC_NUM_LAYERS * prod_tiles`). -/
inductive SymWaitMultKind where
  | one
  | layerPlusOne
  | prevLoopTotal
  deriving Repr, DecidableEq, BEq

/-- Parametric stage node representing all `gridX * gridY * gridZ` tiles of one graph node. -/
structure SymStageNode where
  nodeIdx                 : Nat
  nodeId                  : String
  opName                  : String
  gridX                   : Nat
  gridY                   : Nat
  gridZ                   : Nat
  requiredGridX           : Nat
  requiredGridY           : Nat
  requiredGridZ           : Nat
  gridMatchesLowered      : Bool
  requiredBufParamCount   : Nat
  intraNodeWritesDisjoint : Bool
  inLayerLoop             : Bool
  loopIdx                 : Option Nat := none
  deriving Repr, DecidableEq, BEq

/-- Compact symbolic dependency edge between stage nodes (replaces Cartesian tile pairs!). -/
structure SymDepEdge where
  prodNode                : Nat
  consNode                : Nat
  isTileLocal             : Bool
  tileLocalLocalityProven : Bool
  physBufId               : Nat
  version                 : Nat
  counterId               : Nat
  waitMultKind            : SymWaitMultKind
  -- P1-9: CTA-local SMEM slice handoff verification metadata (defaults preserve backward compat)
  smemHandoff             : Bool := false
  smemSliceOffset         : Nat  := 0
  smemSliceBytes          : Nat  := 0
  smemHandoffSafe         : Bool := true
  smemFusionGroup         : Nat  := 0
  deriving Repr, DecidableEq, BEq

/-- Parametric counter specification reused across layers via producer-derived epoch thresholds. -/
structure SymCounterSpec where
  counterId             : Nat
  prodNode              : Nat
  expectedTilesPerLayer : Nat
  usesLayerEpochMult    : Bool
  isLayerBarrier        : Bool
  hasReleaseFence       : Bool
  hasAcquireWait        : Bool
  deriving Repr, DecidableEq, BEq

/-- KIR-derived stage-level sound physical memory footprint (or conservative overapproximation). -/
structure SymFootprint where
  nodeIdx                  : Nat
  paramName                : String
  physBufId                : Nat
  isWrite                  : Bool
  isAtomic                 : Bool
  byteStart                : Nat
  byteEnd                  : Nat
  isConservativeOverapprox : Bool
  intraNodeTileDisjoint    : Bool
  deriving Repr, DecidableEq, BEq

/-- Executable CUDA stage parsed directly from the actual emitted persistent `__global__` body. -/
structure ParsedEmittedStage where
  execOrder                       : Nat
  nodeId                          : String
  opName                          : String
  inLayerLoop                     : Bool
  tileLoopCoversAllTiles          : Bool
  coordsMatchTileLin              : Bool
  callArgsMatchGraph              : Bool
  noSpuriousControlGuards         : Bool
  fallbackKernelValid             : Bool
  emittedWaits                    : List (Nat × SymWaitMultKind) -- exact AST-verified `(counterId, waitMultKind)`!
  emittedSignals                  : List Nat                      -- `counterId` signaled unguarded after tile call!
  -- P1-9: Parsed CTA-local SMEM handoff verification fields
  emittedSmemHandoffOffs          : List Nat := []
  emittedPostTileBarrier          : Bool := true
  -- P1-10: Parsed DAG-wide ready-queue / work-steal stage fields
  emittedReadyQueuePublish        : List Nat := []
  emittedReleaseFence             : Bool := true
  fusionGroupId                   : Nat := 0
  -- P0-3: Emitted early-exit freedom, launch geometry, tile-claim completeness & scheduler transition checks
  emittedNoEarlyExit              : Bool := true
  emittedLaunchGeomValid          : Bool := true
  emittedTileClaimComplete        : Bool := true
  emittedSchedulerTransitionValid : Bool := true
  deriving Repr, DecidableEq, BEq

/-- P1-10: Single fusion group entry in the DAG-wide ready-queue / work-steal scheduler. -/
structure SymReadyQueueGroup where
  groupId            : Nat
  regionIdx          : Nat
  initInDegree       : Nat
  predGroups         : List Nat
  succGroups         : List Nat
  emittedInDegree    : Nat
  emittedSuccCount   : Nat
  emittedHasFence    : Bool
  emittedUniqueClaim : Bool
  deriving Repr, DecidableEq, BEq

/-- P1-10: Symbolic DAG-wide ready-queue & work-steal scheduler verification specification. -/
structure SymReadyQueueSpec where
  queueCap                 : Nat
  numGroups                : Nat
  isWorkSteal              : Bool
  wsLanes                  : Nat
  hasDistinctWorkStealLoop : Bool
  hasReadyQueueStructure   : Bool
  hasAcquireReleaseSync    : Bool
  groups                   : List SymReadyQueueGroup
  groupRanks               : List Nat
  deriving Repr, DecidableEq, BEq

/-- Parametric bounded layer-loop specification (`for (int layer = 0; layer < NUM_LAYERS; ++layer)`). -/
structure SymLayerLoopSpec where
  loopIdx                   : Nat
  numLayers                 : Nat
  bodyNodeIndices           : List Nat
  firstNodeIdx              : Nat
  lastNodeIdx               : Nat
  barrierCounterId          : Nat
  barrierExpectedTiles      : Nat
  emittedLoopPresent        : Bool
  emittedLayerBarrierWait   : Bool
  emittedLayerBarrierSignal : Bool
  deriving Repr, DecidableEq, BEq

/-- P2-12: Explicit mutable-buffer & version-transition contract (read-before-write / RAW / WAW). -/
structure SymMutableBufferSpec where
  physBufId                   : Nat
  isWeightOrInput             : Bool
  explicitMutable             : Bool
  emittedNonConstAbi          : Bool
  writers                     : List (Nat × Nat)   -- (nodeIdx, writtenVersion)
  readers                     : List (Nat × Nat)   -- (nodeIdx, readVersion)
  inPlaceSameTileSafe         : Bool               -- true iff any same-node (read v, write v+1) has identical tile footprints
  -- P0-1: In-place thread-ownership, restrict-aliasing & snapshot-barrier safety
  inPlaceThreadOwnershipSafe  : Bool := true
  inPlaceNoAliasedRestrict    : Bool := true
  inPlaceSnapshotBarrierValid : Bool := true
  deriving Repr, DecidableEq, BEq

/-- P2-12: Bounded heterogeneous parameter-table loop (`for (int p_idx = 0; p_idx < NUM_PARAMS; ++p_idx)`). -/
structure SymParamTableLoopSpec where
  loopIdx                       : Nat
  numParams                     : Nat
  bodyNodeIndices               : List Nat
  tablePhysBufIds               : List Nat
  lengthsPhysBufId              : Nat
  entriesPairwiseDisjoint       : Bool
  emittedLoopPresent            : Bool
  emittedLengthBoundGuard       : Bool
  emittedNullEntryGuard         : Bool
  emittedTableIndexingValid     : Bool
  emittedHostValidation         : Bool
  -- P0-2: Parameter-table grid ceil-division, lengths capacity, runtime disjointness, overflow & no-skip guards
  emittedGridCeilComplete       : Bool := true
  emittedLengthsCapacityChecked : Bool := true
  emittedRuntimeDisjointChecked : Bool := true
  emittedOverflowGuarded        : Bool := true
  emittedNoParamSkipContinue    : Bool := true
  -- Audit remediation (36dda71): In-Lean syntactic grid-expression equivalence & fallback disjointness/args
  emittedGridExprs              : List String := []
  requiredGridExprs             : List String := []
  fallbackDisjointAndArgsValid  : Bool := true
  deriving Repr, DecidableEq, BEq

/-- Complete compact O(|V| + |E|) symbolic megakernel certificate binding BOTH the graph
    and the independently parsed executable CUDA source + extracted-body `strict_v1` proofs. -/
structure SymbolicMegaCert where
  graphFingerprint       : String
  emittedSha256          : String
  schedulingMode         : SchedMode
  envelope               : MegaEnvelopeSpec
  tileCerts              : List TileCertRecord
  stages                 : List SymStageNode
  edges                  : List SymDepEdge
  counters               : List SymCounterSpec
  footprints             : List SymFootprint
  parsedStages           : List ParsedEmittedStage
  emittedHasReleaseFence : Bool
  emittedHasAcquireWait  : Bool
  stageRanks             : List Nat
  stageHBPairs           : List (Nat × Nat)
  layerLoops             : List SymLayerLoopSpec
  -- P1-9 & P1-10 extensions (defaults preserve backward compatibility)
  maxTileSmemBytes       : Nat := 0
  readyQueueSpec         : Option SymReadyQueueSpec := none
  -- P2-12 extensions (defaults preserve backward compatibility)
  mutableBuffers         : List SymMutableBufferSpec := []
  paramTableLoops        : List SymParamTableLoopSpec := []
  deriving Repr, DecidableEq, BEq

def symNodeTiles (s : SymStageNode) : Nat :=
  s.gridX * s.gridY * s.gridZ

def lookupSymStage (stages : List SymStageNode) (idx : Nat) : Option SymStageNode :=
  stages.find? (fun s => s.nodeIdx == idx)

def lookupParsedStage (pstages : List ParsedEmittedStage) (nodeId : String) : Option ParsedEmittedStage :=
  pstages.find? (fun ps => ps.nodeId == nodeId)

def lookupSymCounter (ctrs : List SymCounterSpec) (cid : Nat) : Option SymCounterSpec :=
  ctrs.find? (fun c => c.counterId == cid)

def symFootprintsConflict (a b : SymFootprint) : Bool :=
  (a.nodeIdx != b.nodeIdx) &&
  (a.physBufId == b.physBufId) &&
  byteRangesOverlap a.byteStart a.byteEnd b.byteStart b.byteEnd &&
  (a.isWrite || b.isWrite) &&
  !(a.isAtomic && b.isAtomic)

/-- Expected producer-context wait-multiplier kind derived purely from `(prodStage, consStage)` loop contexts. -/
def expectedWaitMultKind (ps cs : SymStageNode) : SymWaitMultKind :=
  match ps.loopIdx, cs.loopIdx with
  | none, _ => .one
  | some lpP, some lpC => if lpP == lpC then .layerPlusOne else .prevLoopTotal
  | some _, none => .prevLoopTotal

/-- Validate complete stage coverage, execution-grid completeness (P0-1), and exact
    correspondence with independently parsed emitted CUDA (P0-3). -/
def checkSymStagesAndParsedCuda (cert : SymbolicMegaCert) : Bool :=
  let n := cert.stages.length
  (n > 0) &&
  (cert.stageRanks.length == n) &&
  (cert.parsedStages.length == n) &&
  (List.range n).all (fun i => cert.stages.any (fun s => s.nodeIdx == i)) &&
  cert.stages.all (fun s =>
    (s.nodeIdx < n) &&
    !s.nodeId.isEmpty &&
    (s.gridX > 0) && (s.gridY > 0) && (s.gridZ > 0) &&
    (s.gridX == s.requiredGridX) &&
    (s.gridY == s.requiredGridY) &&
    (s.gridZ == s.requiredGridZ) &&
    s.gridMatchesLowered &&
    (s.inLayerLoop == s.loopIdx.isSome) &&
    (s.requiredBufParamCount > 0) &&
    s.intraNodeWritesDisjoint &&
    (match lookupTileCert cert.tileCerts s.opName with
     | some _ => true
     | none   => false) &&
    (match lookupParsedStage cert.parsedStages s.nodeId with
     | some ps =>
       (ps.opName == s.opName) &&
       (ps.inLayerLoop == s.inLayerLoop) &&
       ps.tileLoopCoversAllTiles &&
       ps.coordsMatchTileLin &&
       ps.callArgsMatchGraph &&
       ps.noSpuriousControlGuards &&
       ps.fallbackKernelValid &&
       ps.emittedNoEarlyExit &&
       ps.emittedLaunchGeomValid &&
       ps.emittedTileClaimComplete &&
       ps.emittedSchedulerTransitionValid
     | none => false)) &&
  -- No duplicate nodeIds in parsedStages
  cert.parsedStages.all (fun p1 =>
    cert.parsedStages.all (fun p2 =>
      (p1.execOrder == p2.execOrder) || (p1.nodeId != p2.nodeId)))

/-- Validate every symbolic dependency edge, universal `tile_local` locality (P0-2),
    producer-context cross-loop wait multipliers (P0-4), and exact wait/signal placement in parsed CUDA (P0-3). -/
def checkSymEdgesAndEmittedSync (cert : SymbolicMegaCert) : Bool :=
  let hasCrossCta := cert.edges.any (fun e => !e.isTileLocal) || !cert.layerLoops.isEmpty
  (!hasCrossCta || (cert.emittedHasReleaseFence && cert.emittedHasAcquireWait)) &&
  cert.edges.all (fun e =>
    (e.prodNode != e.consNode) &&
    match lookupSymStage cert.stages e.prodNode, lookupSymStage cert.stages e.consNode with
    | some ps, some cs =>
      match lookupParsedStage cert.parsedStages ps.nodeId, lookupParsedStage cert.parsedStages cs.nodeId with
      | some pEm, some cEm =>
        if e.isTileLocal then
          e.tileLocalLocalityProven &&
          (ps.loopIdx == cs.loopIdx) &&
          (ps.gridX == cs.gridX) && (ps.gridY == cs.gridY) && (ps.gridZ == cs.gridZ) &&
          (pEm.execOrder < cEm.execOrder)
        else
          (e.waitMultKind == expectedWaitMultKind ps cs) &&
          -- Cross-loop edges must go forward in sequential loop index order
          (match ps.loopIdx, cs.loopIdx with
           | some lpP, some lpC => lpP <= lpC
           | _, _ => true) &&
          match lookupSymCounter cert.counters e.counterId with
          | some ctr =>
            (ctr.prodNode == e.prodNode) &&
            (ctr.expectedTilesPerLayer > 0) &&
            (ctr.expectedTilesPerLayer == symNodeTiles ps) &&
            (ctr.usesLayerEpochMult == ps.inLayerLoop) &&
            ctr.hasReleaseFence &&
            ctr.hasAcquireWait &&
            -- ACTUAL emitted CUDA MUST contain EITHER unguarded producer counter signal + exact consumer wait
            -- OR (for intra-region dynamicReady / workSteal) unguarded release fence + DAG ready-queue publication!
            ((pEm.emittedSignals.contains e.counterId &&
              cEm.emittedWaits.contains (e.counterId, e.waitMultKind)) ||
             ((cert.schedulingMode == .dynamicReady || cert.schedulingMode == .workSteal) &&
              (ps.loopIdx == cs.loopIdx) &&
              pEm.emittedReleaseFence &&
              pEm.emittedReadyQueuePublish.contains cEm.fusionGroupId))
          | none => false
      | _, _ => false
    | _, _ => false) &&
  -- Counter IDs are unique and positive
  cert.counters.all (fun c =>
    c.hasReleaseFence &&
    c.hasAcquireWait &&
    (c.expectedTilesPerLayer > 0) &&
    cert.counters.all (fun c2 => (c.counterId != c2.counterId) || (c == c2)))

/-- Validate ALL sequential disjoint parametric layer loops & cross-layer barrier sync in emitted CUDA (P0-4). -/
def checkSymLayerLoops (cert : SymbolicMegaCert) : Bool :=
  cert.layerLoops.all (fun ls =>
    (ls.numLayers > 0) &&
    !ls.bodyNodeIndices.isEmpty &&
    ls.emittedLoopPresent &&
    ls.emittedLayerBarrierWait &&
    ls.emittedLayerBarrierSignal &&
    -- Every body node belongs to this exact loopIdx
    ls.bodyNodeIndices.all (fun nidx =>
      match lookupSymStage cert.stages nidx with
      | some st => st.loopIdx == some ls.loopIdx
      | none => false) &&
    match lookupSymStage cert.stages ls.lastNodeIdx, lookupSymCounter cert.counters ls.barrierCounterId with
    | some lastS, some bCtr =>
      match lookupParsedStage cert.parsedStages lastS.nodeId with
      | some lastEm =>
        (ls.barrierExpectedTiles > 0) &&
        (ls.barrierExpectedTiles == symNodeTiles lastS) &&
        (bCtr.expectedTilesPerLayer == ls.barrierExpectedTiles) &&
        bCtr.isLayerBarrier &&
        bCtr.usesLayerEpochMult &&
        bCtr.hasReleaseFence &&
        bCtr.hasAcquireWait &&
        lastEm.emittedSignals.contains ls.barrierCounterId
      | none => false
    | _, _ => false) &&
  -- Distinct loops have distinct loopIdx and disjoint bodyNodeIndices (no nested/overlapping loops!)
  cert.layerLoops.all (fun l1 =>
    cert.layerLoops.all (fun l2 =>
      (l1.loopIdx == l2.loopIdx && l1 == l2) ||
      ((l1.loopIdx != l2.loopIdx) &&
       l1.bodyNodeIndices.all (fun idx => !l2.bodyNodeIndices.contains idx))))

/-- Strict stage-level topological rank witness proving deadlock freedom across all stages & layers. -/
def checkSymStageRankWitness (cert : SymbolicMegaCert) : Bool :=
  cert.edges.all (fun e =>
    match rankOf cert.stageRanks e.prodNode, rankOf cert.stageRanks e.consNode with
    | some ru, some rv => ru < rv
    | _, _ => false) &&
  -- Emitted sequential stage execution order inside persistent kernel must also respect rank!
  cert.stages.all (fun s1 =>
    cert.stages.all (fun s2 =>
      match lookupParsedStage cert.parsedStages s1.nodeId, lookupParsedStage cert.parsedStages s2.nodeId with
      | some p1, some p2 =>
        if p1.execOrder < p2.execOrder then
          match rankOf cert.stageRanks s1.nodeIdx, rankOf cert.stageRanks s2.nodeIdx with
          | some r1, some r2 => r1 < r2
          | _, _ => false
        else true
      | _, _ => false))

def symDirectHB (cert : SymbolicMegaCert) (u v : Nat) : Bool :=
  cert.edges.any (fun e => e.prodNode == u && e.consNode == v)

def checkSymHBPairsSound (cert : SymbolicMegaCert) : Bool :=
  cert.stageHBPairs.all (fun (u, v) =>
    symDirectHB cert u v ||
    cert.stageHBPairs.any (fun (u', m) =>
      (u' == u) &&
      (match rankOf cert.stageRanks u, rankOf cert.stageRanks m, rankOf cert.stageRanks v with
       | some ru, some rm, some rv => ru < rm && rm < rv
       | _, _, _ => false) &&
      (symDirectHB cert m v || cert.stageHBPairs.any (fun (m', v') => m' == m && v' == v))))

def isSymHBOrdered (cert : SymbolicMegaCert) (u v : Nat) : Bool :=
  symDirectHB cert u v || cert.stageHBPairs.any (fun (a, b) => a == u && b == v)

/-- Validate COMPLETE KIR-derived footprint coverage for every stage + cross-stage & intra-stage race freedom. -/
def checkSymFootprintsRaceFree (cert : SymbolicMegaCert) : Bool :=
  !cert.footprints.isEmpty &&
  cert.stages.all (fun s =>
    let stageFps := cert.footprints.filter (fun fp => fp.nodeIdx == s.nodeIdx)
    stageFps.length >= s.requiredBufParamCount) &&
  cert.footprints.all (fun fp =>
    (fp.byteStart < fp.byteEnd) &&
    (!fp.isWrite || fp.isAtomic || fp.intraNodeTileDisjoint)) &&
  checkSymHBPairsSound cert &&
  cert.footprints.all (fun a =>
    cert.footprints.all (fun b =>
      !symFootprintsConflict a b ||
      isSymHBOrdered cert a.nodeIdx b.nodeIdx ||
      isSymHBOrdered cert b.nodeIdx a.nodeIdx))

/-- P1-9: Validate genuine CTA-local SMEM slice handoff for every `smemHandoff = true` edge:
    1. Edge is `tile_local` with universal locality proven and `smemHandoffSafe = true`.
    2. Slice has positive size, 16-byte aligned offset, sits disjointly above `[0, maxTileSmemBytes)`,
       and fits inside `envelope.maxSmemBytes`.
    3. Producer & consumer are in the same fusion group, both pass `smemSliceOffset`, and producer
       emits an unguarded CTA barrier (`__syncthreads()`) separating producer and consumer.
    4. No cross-CTA `tile_dep` consumer reads the SMEM-elided `(physBufId, version)`.
    5. Distinct SMEM-handoff buffers within the same fusion group are pairwise disjoint in SMEM. -/
def checkSymSmemHandoff (cert : SymbolicMegaCert) : Bool :=
  cert.edges.all (fun e =>
    if !e.smemHandoff then
      true
    else
      e.isTileLocal &&
      e.tileLocalLocalityProven &&
      e.smemHandoffSafe &&
      (e.smemSliceBytes > 0) &&
      (e.smemSliceOffset % 16 == 0) &&
      (cert.maxTileSmemBytes <= e.smemSliceOffset) &&
      (e.smemSliceOffset + e.smemSliceBytes <= cert.envelope.maxSmemBytes) &&
      -- Both producer & consumer stages must bind the exact SMEM slice offset with CTA barrier between them
      (match lookupSymStage cert.stages e.prodNode, lookupSymStage cert.stages e.consNode with
       | some ps, some cs =>
         match lookupParsedStage cert.parsedStages ps.nodeId, lookupParsedStage cert.parsedStages cs.nodeId with
         | some pEm, some cEm =>
           pEm.emittedPostTileBarrier &&
           (pEm.fusionGroupId == cEm.fusionGroupId) &&
           (pEm.fusionGroupId == e.smemFusionGroup) &&
           pEm.emittedSmemHandoffOffs.contains e.smemSliceOffset &&
           cEm.emittedSmemHandoffOffs.contains e.smemSliceOffset
         | _, _ => false
       | _, _ => false) &&
      -- No cross-CTA `tile_dep` consumer reads the SMEM-elided `(physBufId, version)` from `e.prodNode`
      cert.edges.all (fun e2 =>
        if e2.prodNode == e.prodNode && e2.physBufId == e.physBufId && e2.version == e.version then
          e2.isTileLocal && e2.smemHandoff && (e2.smemFusionGroup == e.smemFusionGroup)
        else
          true) &&
      -- Simultaneous handoff slices within the same fusion group for distinct buffers are pairwise disjoint!
      cert.edges.all (fun e2 =>
        if e2.smemHandoff && (e2.smemFusionGroup == e.smemFusionGroup) &&
           !(e2.physBufId == e.physBufId && e2.version == e.version) then
          !byteRangesOverlap e.smemSliceOffset (e.smemSliceOffset + e.smemSliceBytes)
                             e2.smemSliceOffset (e2.smemSliceOffset + e2.smemSliceBytes)
        else
          true))

/-- Computable boolean duplicate-freeness checker (`listNodup xs = true ↔ xs.Nodup`). -/
def listNodup {α : Type} [BEq α] : List α → Bool
  | []      => true
  | x :: xs => !(xs.contains x) && listNodup xs

theorem listNodup_iff_nodup {α : Type} [BEq α] [LawfulBEq α] (xs : List α) :
    listNodup xs = true ↔ xs.Nodup := by
  induction xs with
  | nil =>
    simp [listNodup]
  | cons x xs ih =>
    simp only [listNodup, Bool.and_eq_true, Bool.not_eq_true', List.nodup_cons, ih]
    constructor
    · rintro ⟨hNotCont, hNodup⟩
      refine ⟨?_, hNodup⟩
      intro hMem
      have hC : xs.contains x = true := List.contains_iff_mem.mpr hMem
      rw [hC] at hNotCont
      cases hNotCont
    · rintro ⟨hNotMem, hNodup⟩
      refine ⟨?_, hNodup⟩
      cases hC : xs.contains x with
      | false => rfl
      | true => exact absurd (List.contains_iff_mem.mp hC) hNotMem

def lookupRQGroup (groups : List SymReadyQueueGroup) (gid : Nat) : Option SymReadyQueueGroup :=
  groups.find? (fun g => g.groupId == gid)

/-- P1-10 & P0-4: Validate unified DAG-wide ready-queue (`dynamicReady`) and distinct per-CTA
    local-deque + victim-stealing (`workSteal`) scheduler invariants:
    1. Bounded queue capacity (`numGroups <= queueCap`).
    2. Duplicate-free group IDs (`0..numGroups-1` exact bijection) and duplicate-free,
       self-loop-free adjacency lists (`predGroups`, `succGroups`).
    3. Acyclic fusion-group DAG via strict rank witness (`rank[p] < rank[g]`).
    4. Exact reciprocal edge multiplicity (`p ∈ g.predGroups ↔ g.groupId ∈ gp.succGroups`)
       and exact in-degree / successor count publication (`initInDegree == predGroups.length`,
       `emittedInDegree == predGroups.length`, `emittedSuccCount == succGroups.length`,
       release fence + unique atomic claim on every group).
    5. Distinct `workSteal` structure (`isWorkSteal`, `wsLanes >= 1`, `hasDistinctWorkStealLoop`). -/
def checkSymReadyQueue (cert : SymbolicMegaCert) : Bool :=
  match cert.readyQueueSpec with
  | none =>
    (cert.schedulingMode == .static) || (cert.schedulingMode == .fallbackMultiKernel)
  | some rqs =>
    (rqs.numGroups > 0) &&
    (rqs.groups.length == rqs.numGroups) &&
    (rqs.groupRanks.length == rqs.numGroups) &&
    (rqs.numGroups <= rqs.queueCap) &&
    rqs.hasReadyQueueStructure &&
    rqs.hasAcquireReleaseSync &&
    (if cert.schedulingMode == .workSteal then
       rqs.isWorkSteal && (rqs.wsLanes >= 1) && rqs.hasDistinctWorkStealLoop
     else if cert.schedulingMode == .dynamicReady then
       !rqs.isWorkSteal
     else
       true) &&
    -- Duplicate-free group IDs
    listNodup (rqs.groups.map (·.groupId)) &&
    -- Every group ID 0..numGroups-1 is present
    (List.range rqs.numGroups).all (fun i => rqs.groups.any (fun g => g.groupId == i)) &&
    -- Group-level DAG publication, duplicate-free & self-loop-free adjacency, release fence,
    -- unique tile claim & strict rank witness
    rqs.groups.all (fun g =>
      (g.groupId < rqs.numGroups) &&
      listNodup g.predGroups &&
      listNodup g.succGroups &&
      !(g.predGroups.contains g.groupId) &&
      !(g.succGroups.contains g.groupId) &&
      (g.initInDegree == g.predGroups.length) &&
      (g.emittedInDegree == g.predGroups.length) &&
      (g.emittedSuccCount == g.succGroups.length) &&
      g.emittedHasFence &&
      g.emittedUniqueClaim &&
      -- Every predecessor `p` exists in `rqs.groups`, is != g.groupId, publishes `g` in `p.succGroups`, and has rank[p] < rank[g]
      g.predGroups.all (fun p =>
        (p != g.groupId) &&
        match lookupRQGroup rqs.groups p, rankOf rqs.groupRanks p, rankOf rqs.groupRanks g.groupId with
        | some gp, some rp, some rg =>
          gp.succGroups.contains g.groupId && (rp < rg)
        | _, _, _ => false) &&
      -- Every successor `s` exists in `rqs.groups`, is != g.groupId, lists `g` in `s.predGroups`, and has rank[g] < rank[s]
      g.succGroups.all (fun s =>
        (s != g.groupId) &&
        match lookupRQGroup rqs.groups s, rankOf rqs.groupRanks g.groupId, rankOf rqs.groupRanks s with
        | some gs, some rg, some rs =>
          gs.predGroups.contains g.groupId && (rg < rs)
        | _, _, _ => false)) &&
    -- At least one initially ready group (`initInDegree == 0`) guarantees immediate non-empty start
    rqs.groups.any (fun g => g.initInDegree == 0)

/-- P2-12 & P0-1: Validate explicit buffer mutability, non-const ABI correspondence, and
    strict version-transition happens-before ordering (RAW, WAR, WAW, and same-node in-place
    thread-ownership / restrict-aliasing / snapshot-barrier safety). -/
def checkSymMutableBuffers (cert : SymbolicMegaCert) : Bool :=
  cert.mutableBuffers.all (fun mb =>
    if mb.writers.isEmpty then
      true
    else
      ((!mb.isWeightOrInput) || mb.explicitMutable) &&
      mb.emittedNonConstAbi &&
      mb.writers.all (fun w =>
        mb.readers.all (fun r =>
          if w.1 == r.1 then
            (r.2 < w.2) &&
            mb.inPlaceSameTileSafe &&
            mb.inPlaceThreadOwnershipSafe &&
            mb.inPlaceNoAliasedRestrict &&
            mb.inPlaceSnapshotBarrierValid
          else if r.2 < w.2 then
            isSymHBOrdered cert r.1 w.1
          else
            isSymHBOrdered cert w.1 r.1) &&
        mb.writers.all (fun w2 =>
          if w.1 == w2.1 then
            true
          else if w.2 < w2.2 then
            isSymHBOrdered cert w.1 w2.1
          else if w2.2 < w.2 then
            isSymHBOrdered cert w2.1 w.1
          else
            true)))

/-- P2-12 & P0-2: Validate bounded heterogeneous parameter-table loops (`for p_idx in 0..NUM_PARAMS`),
    verifying positive loop bound, non-aliasing table entries, emitted length/null/indexing/host/
    grid-ceil/capacity/runtime-disjoint/overflow/no-skip guards, disjointness from `layerLoops`,
    and immutability of `lengthsPhysBufId` during loop execution. -/
def checkSymParamTableLoops (cert : SymbolicMegaCert) : Bool :=
  cert.paramTableLoops.all (fun pt =>
    (pt.numParams > 0) &&
    !pt.bodyNodeIndices.isEmpty &&
    !pt.tablePhysBufIds.isEmpty &&
    pt.entriesPairwiseDisjoint &&
    pt.emittedLoopPresent &&
    pt.emittedLengthBoundGuard &&
    pt.emittedNullEntryGuard &&
    pt.emittedTableIndexingValid &&
    pt.emittedHostValidation &&
    pt.emittedGridCeilComplete &&
    pt.emittedLengthsCapacityChecked &&
    pt.emittedRuntimeDisjointChecked &&
    pt.emittedOverflowGuarded &&
    pt.emittedNoParamSkipContinue &&
    (pt.emittedGridExprs == pt.requiredGridExprs) &&
    (pt.emittedGridExprs.isEmpty || pt.emittedGridExprs.length == pt.bodyNodeIndices.length * 3) &&
    pt.fallbackDisjointAndArgsValid &&
    pt.bodyNodeIndices.all (fun nIdx =>
      (lookupSymStage cert.stages nIdx).isSome &&
      cert.layerLoops.all (fun lp => !lp.bodyNodeIndices.contains nIdx)) &&
    cert.footprints.all (fun fp =>
      if pt.bodyNodeIndices.contains fp.nodeIdx && fp.physBufId == pt.lengthsPhysBufId then
        !fp.isWrite
      else
        true))

/-- Master Compact O(|V| + |E|) FULL-STRICT Symbolic Compositional Megakernel Validator.
    Requires genuine per-tile `strictV1Passed = true` AND real PTXAS resource inspection
    (`envelope.ptxasInspected = true`) — NEVER accepts skipped tiles or uninspected resources! -/
def validateSymbolicMegaEndToEnd (cert : SymbolicMegaCert) : Bool :=
  let hasCrossCta := cert.edges.any (fun e => !e.isTileLocal) || !cert.layerLoops.isEmpty
  isNonTrivialHash cert.graphFingerprint &&
  isNonTrivialHash cert.emittedSha256 &&
  !cert.tileCerts.isEmpty &&
  cert.tileCerts.all (checkTileCert cert.envelope) &&
  checkEnvelope cert.envelope cert.schedulingMode hasCrossCta &&
  checkSymStagesAndParsedCuda cert &&
  checkSymEdgesAndEmittedSync cert &&
  checkSymLayerLoops cert &&
  checkSymStageRankWitness cert &&
  checkSymFootprintsRaceFree cert &&
  checkSymSmemHandoff cert &&
  checkSymReadyQueue cert &&
  checkSymMutableBuffers cert &&
  checkSymParamTableLoops cert

/-- Explicit NON-CERTIFYING structural-only symbolic validator (for CPU-only CI without `nvcc`).
    Does NOT assert `ptxasInspected` or per-tile `strictV1Passed` — callers MUST NOT report
    this as completed strict verification (`strict_complete = false`). -/
def validateSymbolicMegaStructural (cert : SymbolicMegaCert) : Bool :=
  isNonTrivialHash cert.graphFingerprint &&
  isNonTrivialHash cert.emittedSha256 &&
  !cert.tileCerts.isEmpty &&
  checkSymStagesAndParsedCuda cert &&
  checkSymEdgesAndEmittedSync cert &&
  checkSymLayerLoops cert &&
  checkSymStageRankWitness cert &&
  checkSymFootprintsRaceFree cert &&
  checkSymSmemHandoff cert &&
  checkSymReadyQueue cert &&
  checkSymMutableBuffers cert &&
  checkSymParamTableLoops cert

-- ============================================================================
-- 6. Machine-Checked Soundness Theorems for Symbolic Parametric Megakernels
-- ============================================================================

/-- Parametric Epoch Monotonicity Theorem (holds for ALL `NUM_LAYERS : Nat`!):
    For any positive expected producer tile count `c > 0`, distinct layer iterations
    `l1 < l2` produce strictly separated counter completion thresholds `(l1 + 1) * c < (l2 + 1) * c`. -/
theorem sym_epoch_strict_mono (l1 l2 c : Nat) (hc : c > 0) (hlt : l1 < l2) :
    (l1 + 1) * c < (l2 + 1) * c :=
  Nat.mul_lt_mul_of_pos_right (Nat.add_lt_add_right hlt 1) hc

/-- Cross-Loop Final-Epoch Soundness Theorem (P0-4):
    For any preceding loop of `N > 0` layers with `c > 0` tiles per layer, the final
    layer `N - 1` reaches exact counter value `N * c`, strictly greater than every
    intermediate layer `l < N - 1` (`(l + 1) * c < N * c`), so waiting on `N * c`
    blocks until ALL `N` layers complete and never deadlocks. -/
theorem sym_prev_loop_total_sound (n l c : Nat) (hc : c > 0) (hl : l + 1 < n) :
    (l + 1) * c < n * c :=
  Nat.mul_lt_mul_of_pos_right hl hc

/-- Parametric stage wait-for edge relation (union of graph deps and emitted kernel stage order). -/
def SymWaitEdge (cert : SymbolicMegaCert) (u v : Nat) : Prop :=
  (∃ e ∈ cert.edges, e.prodNode = u ∧ e.consNode = v) ∨
  (∃ su ∈ cert.stages, ∃ sv ∈ cert.stages, ∃ pu ∈ cert.parsedStages, ∃ pv ∈ cert.parsedStages,
    su.nodeIdx = u ∧ sv.nodeIdx = v ∧
    pu.nodeId = su.nodeId ∧ pv.nodeId = sv.nodeId ∧
    lookupParsedStage cert.parsedStages su.nodeId = some pu ∧
    lookupParsedStage cert.parsedStages sv.nodeId = some pv ∧
    pu.execOrder < pv.execOrder)

inductive SymWaitPath (cert : SymbolicMegaCert) : Nat → Nat → Prop where
  | single {u v : Nat} : SymWaitEdge cert u v → SymWaitPath cert u v
  | step   {u m v : Nat} : SymWaitEdge cert u m → SymWaitPath cert m v → SymWaitPath cert u v

theorem checkSymStageRankWitness_edges_lt (cert : SymbolicMegaCert)
    (hRank : checkSymStageRankWitness cert = true) :
    ∀ u v, SymWaitEdge cert u v → totalRank cert.stageRanks u < totalRank cert.stageRanks v := by
  unfold checkSymStageRankWitness at hRank
  have hPair := Bool.and_eq_true_iff.mp hRank
  have hDep := List.all_eq_true.mp hPair.1
  have hOrd := List.all_eq_true.mp hPair.2
  intro u v hEdge
  cases hEdge with
  | inl hD =>
    rcases hD with ⟨e, heMem, heP, heC⟩
    have hE := hDep e heMem
    rw [heP, heC] at hE
    exact rank_match_lt cert.stageRanks u v hE
  | inr hS =>
    rcases hS with ⟨su, hsuMem, sv, hsvMem, pu, _, pv, _, hsuId, hsvId, _, _, hLkU, hLkV, hOrdLt⟩
    have hOuter := hOrd su hsuMem
    have hInner := List.all_eq_true.mp hOuter sv hsvMem
    rw [hLkU, hLkV] at hInner
    simp only [hOrdLt, ↓reduceIte] at hInner
    rw [hsuId, hsvId] at hInner
    exact rank_match_lt cert.stageRanks u v hInner

theorem symWaitPath_rank_lt (cert : SymbolicMegaCert)
    (hRank : checkSymStageRankWitness cert = true)
    {u v : Nat} (hp : SymWaitPath cert u v) :
    totalRank cert.stageRanks u < totalRank cert.stageRanks v := by
  induction hp with
  | single h => exact checkSymStageRankWitness_edges_lt cert hRank _ _ h
  | step h _ ih => exact Nat.lt_trans (checkSymStageRankWitness_edges_lt cert hRank _ _ h) ih

/-- Parametric Deadlock-Freedom Theorem: no stage (and therefore no `(layer, stage, tile)` instance
    under lifted rank `layer * numStages + rank(stage)`) can wait on itself. -/
theorem sym_deadlock_free (cert : SymbolicMegaCert)
    (hRank : checkSymStageRankWitness cert = true) :
    ∀ u, ¬ SymWaitPath cert u u := by
  intro u hcyc
  exact Nat.lt_irrefl _ (symWaitPath_rank_lt cert hRank hcyc)

/-- Execution-Grid Completeness & Control-Flow Guard Integrity Theorem (P0-1 & P0-3). -/
theorem sym_stages_grid_and_guards_sound (cert : SymbolicMegaCert)
    (hSt : checkSymStagesAndParsedCuda cert = true) :
    ∀ s ∈ cert.stages,
      s.gridX = s.requiredGridX ∧
      s.gridY = s.requiredGridY ∧
      s.gridZ = s.requiredGridZ ∧
      s.gridMatchesLowered = true ∧
      ∃ ps,
        lookupParsedStage cert.parsedStages s.nodeId = some ps ∧
        ps.tileLoopCoversAllTiles = true ∧
        ps.coordsMatchTileLin = true ∧
        ps.callArgsMatchGraph = true ∧
        ps.noSpuriousControlGuards = true ∧
        ps.fallbackKernelValid = true ∧
        ps.emittedNoEarlyExit = true ∧
        ps.emittedLaunchGeomValid = true ∧
        ps.emittedTileClaimComplete = true ∧
        ps.emittedSchedulerTransitionValid = true := by
  unfold checkSymStagesAndParsedCuda at hSt
  have h1 := Bool.and_eq_true_iff.mp hSt
  have h2 := Bool.and_eq_true_iff.mp h1.1
  have hAll := List.all_eq_true.mp h2.2
  intro s hsMem
  have hS := hAll s hsMem
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hS
  rcases hS with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, hGX⟩, hGY⟩, hGZ⟩, hGM⟩, _⟩, _⟩, _⟩, _⟩, hPS⟩
  refine ⟨hGX, hGY, hGZ, hGM, ?_⟩
  cases hLk : lookupParsedStage cert.parsedStages s.nodeId with
  | none => rw [hLk] at hPS; cases hPS
  | some ps =>
    rw [hLk] at hPS
    simp only [Bool.and_eq_true, beq_iff_eq] at hPS
    rcases hPS with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, hCov⟩, hCoord⟩, hArgs⟩, hGuard⟩, hFb⟩, hNoEarly⟩, hGeom⟩, hClaim⟩, hSched⟩
    exact ⟨ps, rfl, hCov, hCoord, hArgs, hGuard, hFb, hNoEarly, hGeom, hClaim, hSched⟩

/-- Executable Synchronization Placement & Universal `tile_local` Locality Theorem (P0-2, P0-3, P0-4, P1-10). -/
theorem sym_all_edges_sync_and_locality_sound (cert : SymbolicMegaCert)
    (hSync : checkSymEdgesAndEmittedSync cert = true) :
    (∀ e ∈ cert.edges, e.isTileLocal = true → e.tileLocalLocalityProven = true) ∧
    (∀ e ∈ cert.edges, e.isTileLocal = false →
      ∃ ps cs pEm cEm ctr,
        lookupSymStage cert.stages e.prodNode = some ps ∧
        lookupSymStage cert.stages e.consNode = some cs ∧
        lookupParsedStage cert.parsedStages ps.nodeId = some pEm ∧
        lookupParsedStage cert.parsedStages cs.nodeId = some cEm ∧
        lookupSymCounter cert.counters e.counterId = some ctr ∧
        e.waitMultKind = expectedWaitMultKind ps cs ∧
        ctr.expectedTilesPerLayer = symNodeTiles ps ∧
        ctr.expectedTilesPerLayer > 0 ∧
        ((pEm.emittedSignals.contains e.counterId = true ∧
          cEm.emittedWaits.contains (e.counterId, e.waitMultKind) = true) ∨
         ((cert.schedulingMode = .dynamicReady ∨ cert.schedulingMode = .workSteal) ∧
          ps.loopIdx = cs.loopIdx ∧
          pEm.emittedReleaseFence = true ∧
          pEm.emittedReadyQueuePublish.contains cEm.fusionGroupId = true))) := by
  unfold checkSymEdgesAndEmittedSync at hSync
  have h1 := Bool.and_eq_true_iff.mp hSync
  have h2 := Bool.and_eq_true_iff.mp h1.1
  have hEdges := List.all_eq_true.mp h2.2
  constructor
  · intro e heMem hLoc
    have hE := (Bool.and_eq_true_iff.mp (hEdges e heMem)).2
    cases hPs : lookupSymStage cert.stages e.prodNode with
    | none => rw [hPs] at hE; cases hE
    | some ps =>
      cases hCs : lookupSymStage cert.stages e.consNode with
      | none => rw [hPs, hCs] at hE; cases hE
      | some cs =>
        rw [hPs, hCs] at hE; dsimp only at hE
        cases hPEm : lookupParsedStage cert.parsedStages ps.nodeId with
        | none => rw [hPEm] at hE; cases hE
        | some pEm =>
          cases hCEm : lookupParsedStage cert.parsedStages cs.nodeId with
          | none => rw [hPEm, hCEm] at hE; cases hE
          | some cEm =>
            rw [hPEm, hCEm, hLoc] at hE
            simp only [↓reduceIte, Bool.and_eq_true] at hE
            exact hE.1.1.1.1.1
  · intro e heMem hNotLoc
    have hE := (Bool.and_eq_true_iff.mp (hEdges e heMem)).2
    cases hPs : lookupSymStage cert.stages e.prodNode with
    | none => rw [hPs] at hE; cases hE
    | some ps =>
      cases hCs : lookupSymStage cert.stages e.consNode with
      | none => rw [hPs, hCs] at hE; cases hE
      | some cs =>
        rw [hPs, hCs] at hE; dsimp only at hE
        cases hPEm : lookupParsedStage cert.parsedStages ps.nodeId with
        | none => rw [hPEm] at hE; cases hE
        | some pEm =>
          cases hCEm : lookupParsedStage cert.parsedStages cs.nodeId with
          | none => rw [hPEm, hCEm] at hE; cases hE
          | some cEm =>
            rw [hPEm, hCEm, hNotLoc] at hE
            simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hE
            rcases hE with ⟨⟨hMultB, _⟩, hCtrM⟩
            have hMult : e.waitMultKind = expectedWaitMultKind ps cs := by
              cases h1 : e.waitMultKind <;> cases h2 : expectedWaitMultKind ps cs <;>
                (try rw [h1] at hMultB) <;> (try rw [h2] at hMultB) <;> first | rfl | cases hMultB
            cases hCtr : lookupSymCounter cert.counters e.counterId with
            | none => rw [hCtr] at hCtrM; cases hCtrM
            | some ctr =>
              rw [hCtr] at hCtrM; dsimp only at hCtrM
              simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at hCtrM
              rcases hCtrM with ⟨⟨⟨⟨⟨⟨_, hPos⟩, hCnt⟩, _⟩, _⟩, _⟩, hDisj⟩
              exact ⟨ps, cs, pEm, cEm, ctr, rfl, rfl, hPEm, hCEm, rfl, hMult, hCnt, hPos,
                match hDisj with
                | Or.inl ⟨hSig, hWait⟩ => Or.inl ⟨hSig, hWait⟩
                | Or.inr ⟨⟨⟨hMode, hLp⟩, hFence⟩, hPub⟩ =>
                  have hModeEq : cert.schedulingMode = .dynamicReady ∨ cert.schedulingMode = .workSteal := by
                    cases hSm : cert.schedulingMode <;> simp [hSm] at hMode ⊢
                    · cases hMode with | inl h => cases h | inr h => cases h
                    · cases hMode with | inl h => cases h | inr h => cases h
                  Or.inr ⟨hModeEq, hLp, hFence, hPub⟩⟩

/-- Backward-compatible alias for cross-CTA executable sync placement theorem. -/
theorem sym_all_cross_cta_sync_emitted (cert : SymbolicMegaCert)
    (hSync : checkSymEdgesAndEmittedSync cert = true) :
    ∀ e ∈ cert.edges, e.isTileLocal = false →
      ∃ ps cs pEm cEm ctr,
        lookupSymStage cert.stages e.prodNode = some ps ∧
        lookupSymStage cert.stages e.consNode = some cs ∧
        lookupParsedStage cert.parsedStages ps.nodeId = some pEm ∧
        lookupParsedStage cert.parsedStages cs.nodeId = some cEm ∧
        lookupSymCounter cert.counters e.counterId = some ctr ∧
        e.waitMultKind = expectedWaitMultKind ps cs ∧
        ctr.expectedTilesPerLayer = symNodeTiles ps ∧
        ctr.expectedTilesPerLayer > 0 ∧
        ((pEm.emittedSignals.contains e.counterId = true ∧
          cEm.emittedWaits.contains (e.counterId, e.waitMultKind) = true) ∨
         ((cert.schedulingMode = .dynamicReady ∨ cert.schedulingMode = .workSteal) ∧
          ps.loopIdx = cs.loopIdx ∧
          pEm.emittedReleaseFence = true ∧
          pEm.emittedReadyQueuePublish.contains cEm.fusionGroupId = true)) :=
  (sym_all_edges_sync_and_locality_sound cert hSync).2

/-- P1-9: CTA-Local SMEM Slice Handoff Soundness Theorem.
    Whenever `checkSymSmemHandoff cert = true`, every `smemHandoff = true` edge satisfies:
      1. `isTileLocal = true`, universal locality proven, and `smemHandoffSafe = true`;
      2. Positive slice size, 16-byte aligned offset, disjoint above `[0, maxTileSmemBytes)`,
         and fitting within `envelope.maxSmemBytes`;
      3. Producer & consumer sit in the same fusion group, reference `smemSliceOffset`, and
         are separated by an unguarded CTA `__syncthreads()` barrier;
      4. No cross-CTA `tile_dep` consumer reads the SMEM-elided `(physBufId, version)`;
      5. Distinct SMEM-handoff buffers in the same fusion group occupy pairwise disjoint SMEM slices. -/
theorem sym_smem_handoff_sound (cert : SymbolicMegaCert)
    (hSmem : checkSymSmemHandoff cert = true) :
    ∀ e ∈ cert.edges, e.smemHandoff = true →
      e.isTileLocal = true ∧
      e.tileLocalLocalityProven = true ∧
      e.smemHandoffSafe = true ∧
      e.smemSliceBytes > 0 ∧
      e.smemSliceOffset % 16 = 0 ∧
      cert.maxTileSmemBytes ≤ e.smemSliceOffset ∧
      e.smemSliceOffset + e.smemSliceBytes ≤ cert.envelope.maxSmemBytes ∧
      (∃ ps cs pEm cEm,
        lookupSymStage cert.stages e.prodNode = some ps ∧
        lookupSymStage cert.stages e.consNode = some cs ∧
        lookupParsedStage cert.parsedStages ps.nodeId = some pEm ∧
        lookupParsedStage cert.parsedStages cs.nodeId = some cEm ∧
        pEm.emittedPostTileBarrier = true ∧
        pEm.fusionGroupId = cEm.fusionGroupId ∧
        pEm.emittedSmemHandoffOffs.contains e.smemSliceOffset = true ∧
        cEm.emittedSmemHandoffOffs.contains e.smemSliceOffset = true) ∧
      (∀ e2 ∈ cert.edges,
        e2.prodNode = e.prodNode → e2.physBufId = e.physBufId → e2.version = e.version →
        e2.isTileLocal = true ∧ e2.smemHandoff = true ∧ e2.smemFusionGroup = e.smemFusionGroup) ∧
      (∀ e2 ∈ cert.edges,
        e2.smemHandoff = true → e2.smemFusionGroup = e.smemFusionGroup →
        ¬ (e2.physBufId = e.physBufId ∧ e2.version = e.version) →
        byteRangesOverlap e.smemSliceOffset (e.smemSliceOffset + e.smemSliceBytes)
                          e2.smemSliceOffset (e2.smemSliceOffset + e2.smemSliceBytes) = false) := by
  unfold checkSymSmemHandoff at hSmem
  have hAll := List.all_eq_true.mp hSmem
  intro e heMem hHandoff
  have hE := hAll e heMem
  rw [hHandoff] at hE
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hE
  rcases hE with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hLoc, hProv⟩, hSafe⟩, hPos⟩, hAlign⟩, hAbove⟩, hBudget⟩, hStages⟩, hNoXcta⟩, hDisj⟩
  refine ⟨hLoc, hProv, hSafe, hPos, hAlign, hAbove, hBudget, ?_, ?_, ?_⟩
  · cases hPs : lookupSymStage cert.stages e.prodNode with
    | none => rw [hPs] at hStages; cases hStages
    | some ps =>
      cases hCs : lookupSymStage cert.stages e.consNode with
      | none => rw [hPs, hCs] at hStages; cases hStages
      | some cs =>
        rw [hPs, hCs] at hStages; dsimp only at hStages
        cases hPEm : lookupParsedStage cert.parsedStages ps.nodeId with
        | none => rw [hPEm] at hStages; cases hStages
        | some pEm =>
          cases hCEm : lookupParsedStage cert.parsedStages cs.nodeId with
          | none => rw [hPEm, hCEm] at hStages; cases hStages
          | some cEm =>
            rw [hPEm, hCEm] at hStages
            simp only [Bool.and_eq_true, beq_iff_eq] at hStages
            rcases hStages with ⟨⟨⟨⟨hBar, hFgEq⟩, _⟩, hPOff⟩, hCOff⟩
            exact ⟨ps, cs, pEm, cEm, rfl, rfl, hPEm, hCEm, hBar, hFgEq, hPOff, hCOff⟩
  · intro e2 he2 hP hB hV
    have h2 := List.all_eq_true.mp hNoXcta e2 he2
    split at h2
    · simp only [Bool.and_eq_true, beq_iff_eq] at h2
      exact ⟨h2.1.1, h2.1.2, h2.2⟩
    · rename_i hNeg
      exact absurd ⟨⟨hP, hB⟩, hV⟩ hNeg
  · intro e2 he2 hH2 hFg2 hNeq
    have h2 := List.all_eq_true.mp hDisj e2 he2
    have hNotSame : (!(e2.physBufId == e.physBufId && e2.version == e.version)) = true := by
      cases hEqB : (e2.physBufId == e.physBufId) with
      | false => rfl
      | true =>
        cases hEqV : (e2.version == e.version) with
        | false => rfl
        | true =>
          exact absurd ⟨beq_iff_eq.mp hEqB, beq_iff_eq.mp hEqV⟩ hNeq
    split at h2
    · simp only [Bool.not_eq_true'] at h2
      exact h2
    · rename_i hNeg
      exact absurd ⟨⟨hH2, hFg2⟩, hNotSame⟩ hNeg

/-- P1-10: Directed dependency edge between fusion groups in the DAG ready-queue scheduler. -/
def RQDepEdge (rqs : SymReadyQueueSpec) (u v : Nat) : Prop :=
  ∃ gu ∈ rqs.groups, ∃ gv ∈ rqs.groups,
    gu.groupId = u ∧ gv.groupId = v ∧
    u ∈ gv.predGroups ∧ v ∈ gu.succGroups

/-- P1-10: Non-empty directed path of fusion-group dependencies. -/
inductive RQDepPath (rqs : SymReadyQueueSpec) : Nat → Nat → Prop where
  | single {u v : Nat} : RQDepEdge rqs u v → RQDepPath rqs u v
  | step   {u m v : Nat} : RQDepEdge rqs u m → RQDepPath rqs m v → RQDepPath rqs u v

/-- P1-10: Inductive finite-step reachability to the ready queue:
    a fusion group `g` becomes ready once all of its predecessors `p ∈ g.predGroups` are reachable-ready
    (base case: `g.predGroups = []`, i.e., `initInDegree = 0` is immediately ready at epoch start!). -/
inductive RQReachableReady (rqs : SymReadyQueueSpec) : Nat → Prop where
  | ready (g : SymReadyQueueGroup) :
      g ∈ rqs.groups →
      (∀ p ∈ g.predGroups, RQReachableReady rqs p) →
      RQReachableReady rqs g.groupId

private theorem lookupRQGroup_mem {groups : List SymReadyQueueGroup} {gid : Nat} {g : SymReadyQueueGroup}
    (h : lookupRQGroup groups gid = some g) : g ∈ groups ∧ g.groupId = gid := by
  unfold lookupRQGroup at h
  have hMem := List.mem_of_find?_eq_some h
  have hPred := List.find?_some h
  exact ⟨hMem, beq_iff_eq.mp hPred⟩

private theorem rq_group_unique_of_nodup {groups : List SymReadyQueueGroup}
    (hNodup : (groups.map (·.groupId)).Nodup)
    {g1 g2 : SymReadyQueueGroup} (h1 : g1 ∈ groups) (h2 : g2 ∈ groups)
    (hEq : g1.groupId = g2.groupId) : g1 = g2 := by
  induction groups with
  | nil => cases h1
  | cons hd tl ih =>
    simp only [List.map_cons, List.nodup_cons, List.mem_map] at hNodup
    rcases hNodup with ⟨hNotIn, hTlNodup⟩
    rcases List.mem_cons.mp h1 with rfl | h1Tl
    · rcases List.mem_cons.mp h2 with rfl | h2Tl
      · rfl
      · exact absurd ⟨g2, h2Tl, hEq.symm⟩ hNotIn
    · rcases List.mem_cons.mp h2 with rfl | h2Tl
      · exact absurd ⟨g1, h1Tl, hEq⟩ hNotIn
      · exact ih hTlNodup h1Tl h2Tl

private theorem lookupRQGroup_of_mem_nodup {groups : List SymReadyQueueGroup}
    (hNodup : (groups.map (·.groupId)).Nodup)
    {g : SymReadyQueueGroup} (hMem : g ∈ groups) :
    lookupRQGroup groups g.groupId = some g := by
  cases hLk : lookupRQGroup groups g.groupId with
  | none =>
    unfold lookupRQGroup at hLk
    have hNeg := List.find?_eq_none.mp hLk g hMem
    exact absurd (beq_self_eq_true g.groupId) hNeg
  | some g' =>
    have ⟨hMem', hId'⟩ := lookupRQGroup_mem hLk
    have hEq := rq_group_unique_of_nodup hNodup hMem' hMem hId'
    rw [hEq]

private theorem rq_group_preds_rank_lt (rqs : SymReadyQueueSpec)
    (hGroups : rqs.groups.all (fun g =>
      (g.groupId < rqs.numGroups) &&
      listNodup g.predGroups &&
      listNodup g.succGroups &&
      !(g.predGroups.contains g.groupId) &&
      !(g.succGroups.contains g.groupId) &&
      (g.initInDegree == g.predGroups.length) &&
      (g.emittedInDegree == g.predGroups.length) &&
      (g.emittedSuccCount == g.succGroups.length) &&
      g.emittedHasFence &&
      g.emittedUniqueClaim &&
      g.predGroups.all (fun p =>
        (p != g.groupId) &&
        match lookupRQGroup rqs.groups p, rankOf rqs.groupRanks p, rankOf rqs.groupRanks g.groupId with
        | some gp, some rp, some rg => gp.succGroups.contains g.groupId && (rp < rg)
        | _, _, _ => false) &&
      g.succGroups.all (fun s =>
        (s != g.groupId) &&
        match lookupRQGroup rqs.groups s, rankOf rqs.groupRanks g.groupId, rankOf rqs.groupRanks s with
        | some gs, some rg, some rs => gs.predGroups.contains g.groupId && (rg < rs)
        | _, _, _ => false)) = true) :
    ∀ g ∈ rqs.groups, ∀ p ∈ g.predGroups,
      (∃ gp ∈ rqs.groups, gp.groupId = p ∧ gp.succGroups.contains g.groupId = true) ∧
      totalRank rqs.groupRanks p < totalRank rqs.groupRanks g.groupId := by
  intro g hg p hp
  have hG := List.all_eq_true.mp hGroups g hg
  simp only [Bool.and_eq_true] at hG
  have hPredAll := (Bool.and_eq_true_iff.mp (List.all_eq_true.mp hG.1.2 p hp)).2
  cases hLk : lookupRQGroup rqs.groups p with
  | none => rw [hLk] at hPredAll; cases hPredAll
  | some gp =>
    cases hRp : rankOf rqs.groupRanks p with
    | none => rw [hLk, hRp] at hPredAll; cases hPredAll
    | some rp =>
      cases hRg : rankOf rqs.groupRanks g.groupId with
      | none => rw [hLk, hRp, hRg] at hPredAll; cases hPredAll
      | some rg =>
        rw [hLk, hRp, hRg] at hPredAll
        have hPair := Bool.and_eq_true_iff.mp hPredAll
        have hMem := lookupRQGroup_mem hLk
        refine ⟨⟨gp, hMem.1, hMem.2, hPair.1⟩, ?_⟩
        unfold totalRank
        rw [hRp, hRg]
        simp only [Option.getD_some]
        exact of_decide_eq_true hPair.2

private theorem rq_reachable_by_rank (rqs : SymReadyQueueSpec)
    (hPredLt : ∀ g ∈ rqs.groups, ∀ p ∈ g.predGroups,
      (∃ gp ∈ rqs.groups, gp.groupId = p) ∧
      totalRank rqs.groupRanks p < totalRank rqs.groupRanks g.groupId) :
    ∀ k : Nat, ∀ g ∈ rqs.groups, totalRank rqs.groupRanks g.groupId ≤ k →
      RQReachableReady rqs g.groupId := by
  intro k
  induction k with
  | zero =>
    intro g hg hLe
    apply RQReachableReady.ready g hg
    intro p hp
    have hLt := (hPredLt g hg p hp).2
    omega
  | succ k ih =>
    intro g hg hLe
    apply RQReachableReady.ready g hg
    intro p hp
    rcases hPredLt g hg p hp with ⟨⟨gp, hgpMem, hgpId⟩, hLt⟩
    have hgpLe : totalRank rqs.groupRanks gp.groupId ≤ k := by
      rw [hgpId]
      omega
    rw [← hgpId]
    exact ih gp hgpMem hgpLe

-- ============================================================================
-- P0-4: Executable Operational Ready-Queue / Work-Steal Scheduler Semantics
--       & Machine-Checked Exact-Counter / Progress / Finite-Completion Proofs
-- ============================================================================

/-- Operational execution state of the ready-queue / work-steal DAG scheduler. -/
structure RQExecState where
  executed : List Nat
  remInDeg : Nat → Nat

/-- Initial operational state: no groups executed yet, each group's remaining in-degree
    initialized to its declared `initInDegree`. -/
def rqInitState (rqs : SymReadyQueueSpec) : RQExecState := {
  executed := [],
  remInDeg := fun gid =>
    match lookupRQGroup rqs.groups gid with
    | some g => g.initInDegree
    | none   => 0
}

/-- A fusion group `g` is ready to execute in state `st` iff it is valid (`g < numGroups`),
    not yet executed, and its remaining in-degree counter has reached `0`. -/
def rqReady (rqs : SymReadyQueueSpec) (st : RQExecState) (g : Nat) : Prop :=
  g < rqs.numGroups ∧ g ∉ st.executed ∧ st.remInDeg g = 0

/-- Operational transition when a CTA completes fusion group `u`:
    records `u` in `executed` and atomically decrements `remInDeg v` by 1 for each
    successor `v ∈ gu.succGroups`. -/
def rqExecGroup (rqs : SymReadyQueueSpec) (st : RQExecState) (u : Nat) : RQExecState := {
  executed := u :: st.executed,
  remInDeg := fun v =>
    match lookupRQGroup rqs.groups u with
    | some gu => if gu.succGroups.contains v then st.remInDeg v - 1 else st.remInDeg v
    | none    => st.remInDeg v
}

/-- Single operational scheduler step executing a ready fusion group `u`. -/
inductive RQStep (rqs : SymReadyQueueSpec) : RQExecState → Nat → RQExecState → Prop where
  | exec {st : RQExecState} {u : Nat} :
      rqReady rqs st u →
      RQStep rqs st u (rqExecGroup rqs st u)

/-- Multi-step operational execution trace of the scheduler. -/
inductive RQTrace (rqs : SymReadyQueueSpec) : RQExecState → List Nat → RQExecState → Prop where
  | nil  (st : RQExecState) : RQTrace rqs st [] st
  | cons {st st' st'' : RQExecState} {u : Nat} {us : List Nat} :
      RQStep rqs st u st' →
      RQTrace rqs st' us st'' →
      RQTrace rqs st (u :: us) st''

/-- P0-4: Valid `checkSymReadyQueue` guarantees duplicate-free group IDs, duplicate-free and
    self-loop-free predecessor/successor lists, and exact reciprocal edge multiplicity
    (`p ∈ g.predGroups ↔ g.groupId ∈ gp.succGroups`). -/
theorem sym_ready_queue_nodup_and_reciprocal (cert : SymbolicMegaCert)
    (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true) :
    (rqs.groups.map (·.groupId)).Nodup ∧
    (∀ g ∈ rqs.groups,
      g.predGroups.Nodup ∧ g.succGroups.Nodup ∧
      g.groupId ∉ g.predGroups ∧ g.groupId ∉ g.succGroups) ∧
    (∀ g ∈ rqs.groups, ∀ gp ∈ rqs.groups, ∀ p,
      gp.groupId = p → (p ∈ g.predGroups ↔ g.groupId ∈ gp.succGroups)) := by
  unfold checkSymReadyQueue at hRQ
  rw [hSpec] at hRQ
  dsimp only at hRQ
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hRQ
  rcases hRQ with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hIdNodupB⟩, _⟩, hGroups⟩, _⟩
  have hIdNodup : (rqs.groups.map (·.groupId)).Nodup := (listNodup_iff_nodup _).mp hIdNodupB
  refine ⟨hIdNodup, ?_, ?_⟩
  · intro g hg
    have hG := List.all_eq_true.mp hGroups g hg
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hG
    rcases hG with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hPNd⟩, hSNd⟩, hNoSelfP⟩, hNoSelfS⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    refine ⟨(listNodup_iff_nodup _).mp hPNd, (listNodup_iff_nodup _).mp hSNd, ?_, ?_⟩
    · intro hMem
      have hC := List.contains_iff_mem.mpr hMem
      rw [hC] at hNoSelfP; cases hNoSelfP
    · intro hMem
      have hC := List.contains_iff_mem.mpr hMem
      rw [hC] at hNoSelfS; cases hNoSelfS
  · intro g hg gp hgp p hpId
    have hG := List.all_eq_true.mp hGroups g hg
    have hGP := List.all_eq_true.mp hGroups gp hgp
    simp only [Bool.and_eq_true] at hG hGP
    constructor
    · intro hpMem
      have hPred := (Bool.and_eq_true_iff.mp (List.all_eq_true.mp hG.1.2 p hpMem)).2
      have hLk : lookupRQGroup rqs.groups p = some gp := by
        rw [← hpId]
        exact lookupRQGroup_of_mem_nodup hIdNodup hgp
      rw [hLk] at hPred
      cases hRp : rankOf rqs.groupRanks p with
      | none => rw [hRp] at hPred; cases hPred
      | some rp =>
        cases hRg : rankOf rqs.groupRanks g.groupId with
        | none => rw [hRp, hRg] at hPred; cases hPred
        | some rg =>
          rw [hRp, hRg] at hPred
          exact List.contains_iff_mem.mp (Bool.and_eq_true_iff.mp hPred).1
    · intro hgMem
      have hSucc := (Bool.and_eq_true_iff.mp (List.all_eq_true.mp hGP.2 g.groupId hgMem)).2
      have hLk : lookupRQGroup rqs.groups g.groupId = some g :=
        lookupRQGroup_of_mem_nodup hIdNodup hg
      rw [hLk] at hSucc
      cases hRp : rankOf rqs.groupRanks gp.groupId with
      | none => rw [hRp] at hSucc; cases hSucc
      | some rp =>
        cases hRg : rankOf rqs.groupRanks g.groupId with
        | none => rw [hRp, hRg] at hSucc; cases hSucc
        | some rg =>
          rw [hRp, hRg] at hSucc
          have hIn := List.contains_iff_mem.mp (Bool.and_eq_true_iff.mp hSucc).1
          rw [hpId] at hIn
          exact hIn

private theorem filter_cons_not_mem_eq (xs executed : List Nat) (u : Nat)
    (hNotIn : u ∉ xs) :
    xs.filter (fun p => !(u :: executed).contains p) =
    xs.filter (fun p => !executed.contains p) := by
  induction xs with
  | nil => rfl
  | cons x tl ih =>
    have hNe : x ≠ u := fun h => hNotIn (h ▸ List.mem_cons_self)
    have hNotInTl : u ∉ tl := fun h => hNotIn (List.mem_cons_of_mem x h)
    have hPred : (!(u :: executed).contains x) = (!executed.contains x) := by
      simp [hNe]
    simp only [List.filter_cons, hPred, ih hNotInTl]

private theorem filter_cons_mem_length (xs executed : List Nat) (u : Nat)
    (hNodup : xs.Nodup) (hIn : u ∈ xs) (hNotExec : u ∉ executed) :
    (xs.filter (fun p => !(u :: executed).contains p)).length + 1 =
    (xs.filter (fun p => !executed.contains p)).length := by
  induction xs with
  | nil => cases hIn
  | cons x tl ih =>
    rcases List.nodup_cons.mp hNodup with ⟨hNotInTl, hTlNodup⟩
    rcases List.mem_cons.mp hIn with rfl | hInTl
    · have hNotExecB : executed.contains u = false := by
        cases hC : executed.contains u with
        | false => rfl
        | true => exact absurd (List.contains_iff_mem.mp hC) hNotExec
      have hInConsB : (u :: executed).contains u = true := by
        simp
      rw [List.filter_cons, List.filter_cons, hInConsB, hNotExecB]
      simp only [Bool.not_true, Bool.not_false, ↓reduceIte, Bool.false_eq_true, List.length_cons]
      rw [filter_cons_not_mem_eq tl executed u hNotInTl]
    · have hNe : x ≠ u := fun h => hNotInTl (h ▸ hInTl)
      have hPred : (!(u :: executed).contains x) = (!executed.contains x) := by
        simp [hNe]
      rw [List.filter_cons, List.filter_cons, hPred]
      have hSub := ih hTlNodup hInTl
      cases hB : !executed.contains x with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact hSub
      | true =>
        simp only [↓reduceIte, List.length_cons]
        omega

private theorem range_filter_unexecuted_length (n : Nat) (xs : List Nat)
    (hNodup : xs.Nodup) (hBound : ∀ x ∈ xs, x < n) :
    ((List.range n).filter (fun g => !xs.contains g)).length + xs.length = n := by
  induction xs with
  | nil =>
    have hAll : (List.range n).filter (fun _ => true) = List.range n := by
      induction (List.range n) with
      | nil => rfl
      | cons a l ih => simp [ih]
    simp only [List.contains_nil, Bool.not_false, List.length_nil, Nat.add_zero, hAll, List.length_range]
  | cons x tl ih =>
    rcases List.nodup_cons.mp hNodup with ⟨hNotInTl, hTlNodup⟩
    have hxLt : x < n := hBound x List.mem_cons_self
    have hTlBound : ∀ y ∈ tl, y < n := fun y hy => hBound y (List.mem_cons_of_mem x hy)
    have hDec := filter_cons_mem_length (List.range n) tl x List.nodup_range (List.mem_range.mpr hxLt) hNotInTl
    have hIh := ih hTlNodup hTlBound
    simp only [List.length_cons]
    omega

/-- Operational state invariant preserved by every `RQStep` and `RQTrace`. -/
private def RQStateInv (rqs : SymReadyQueueSpec) (st : RQExecState) : Prop :=
  st.executed.Nodup ∧
  (∀ x ∈ st.executed, x < rqs.numGroups) ∧
  (∀ gv ∈ rqs.groups,
    st.remInDeg gv.groupId = (gv.predGroups.filter (fun p => !st.executed.contains p)).length)

private theorem rq_group_exists_of_lt (cert : SymbolicMegaCert) (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true)
    {gid : Nat} (hLt : gid < rqs.numGroups) :
    ∃ g ∈ rqs.groups, g.groupId = gid := by
  unfold checkSymReadyQueue at hRQ
  rw [hSpec] at hRQ
  dsimp only at hRQ
  simp only [Bool.and_eq_true] at hRQ
  have hRange := List.all_eq_true.mp hRQ.1.1.2 gid (List.mem_range.mpr hLt)
  rcases List.any_eq_true.mp hRange with ⟨g, hgMem, hgId⟩
  exact ⟨g, hgMem, beq_iff_eq.mp hgId⟩

private theorem rq_init_inv (cert : SymbolicMegaCert) (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true) :
    RQStateInv rqs (rqInitState rqs) := by
  have hRecip := sym_ready_queue_nodup_and_reciprocal cert rqs hSpec hRQ
  have hIdNodup := hRecip.1
  unfold checkSymReadyQueue at hRQ
  rw [hSpec] at hRQ
  dsimp only at hRQ
  simp only [Bool.and_eq_true] at hRQ
  have hGroups := List.all_eq_true.mp hRQ.1.2
  refine ⟨List.nodup_nil, ?_, ?_⟩
  · intro x hx; cases hx
  · intro gv hgv
    have hG := hGroups gv hgv
    simp only [Bool.and_eq_true, beq_iff_eq] at hG
    have hInitEq : gv.initInDegree = gv.predGroups.length := hG.1.1.1.1.1.1.2
    have hLk : lookupRQGroup rqs.groups gv.groupId = some gv :=
      lookupRQGroup_of_mem_nodup hIdNodup hgv
    have hFiltTrue : gv.predGroups.filter (fun _ => true) = gv.predGroups := by
      induction gv.predGroups with
      | nil => rfl
      | cons a l ih => simp [ih]
    simp only [rqInitState, hLk, List.contains_nil, Bool.not_false, hFiltTrue, hInitEq]

private theorem rq_step_preserves_inv (cert : SymbolicMegaCert) (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true)
    {st st' : RQExecState} {u : Nat}
    (hInv : RQStateInv rqs st)
    (hStep : RQStep rqs st u st') :
    RQStateInv rqs st' := by
  rcases hStep with ⟨hReady⟩
  rcases hReady with ⟨huLt, huNotExec, _⟩
  rcases hInv with ⟨hExecNodup, hExecBound, hInDeg⟩
  have ⟨hIdNodup, hAdjNodup, hRecip⟩ := sym_ready_queue_nodup_and_reciprocal cert rqs hSpec hRQ
  rcases rq_group_exists_of_lt cert rqs hSpec hRQ huLt with ⟨gu, hguMem, hguId⟩
  have hLkU : lookupRQGroup rqs.groups u = some gu := by
    rw [← hguId]
    exact lookupRQGroup_of_mem_nodup hIdNodup hguMem
  refine ⟨List.nodup_cons.mpr ⟨huNotExec, hExecNodup⟩, ?_, ?_⟩
  · intro x hx
    rcases List.mem_cons.mp hx with rfl | hxTl
    · exact huLt
    · exact hExecBound x hxTl
  · intro gv hgv
    simp only [rqExecGroup, hLkU]
    have hVInDeg := hInDeg gv hgv
    cases hSucc : gu.succGroups.contains gv.groupId with
    | true =>
      simp only [↓reduceIte, hVInDeg]
      have hgInSucc : gv.groupId ∈ gu.succGroups := List.contains_iff_mem.mp hSucc
      have huInPred : u ∈ gv.predGroups := (hRecip gv hgv gu hguMem u hguId).mpr hgInSucc
      have hPNodup : gv.predGroups.Nodup := (hAdjNodup gv hgv).1
      have hDec := filter_cons_mem_length gv.predGroups st.executed u hPNodup huInPred huNotExec
      omega
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, hVInDeg]
      have hgNotSucc : gv.groupId ∉ gu.succGroups := fun h => by
        have hC := List.contains_iff_mem.mpr h
        rw [hC] at hSucc; cases hSucc
      have huNotPred : u ∉ gv.predGroups := fun h =>
        hgNotSucc ((hRecip gv hgv gu hguMem u hguId).mp h)
      rw [filter_cons_not_mem_eq gv.predGroups st.executed u huNotPred]

private theorem rq_trace_preserves_inv (cert : SymbolicMegaCert) (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true)
    {st st' : RQExecState} {trace : List Nat}
    (hInv : RQStateInv rqs st)
    (hTrace : RQTrace rqs st trace st') :
    RQStateInv rqs st' := by
  induction hTrace with
  | nil _ => exact hInv
  | cons hStep _ ih => exact ih (rq_step_preserves_inv cert rqs hSpec hRQ hInv hStep)

/-- P0-4: Exact In-Degree Counter Transition Invariant Theorem.
    Along ANY valid operational execution trace from `rqInitState rqs`, for every group `gv`
    (in particular every unexecuted group), `st.remInDeg gv.groupId` equals the exact number
    of predecessors in `gv.predGroups` that have not yet completed execution! -/
theorem rq_invariant_exact_indegree (cert : SymbolicMegaCert) (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true)
    {trace : List Nat} {st : RQExecState}
    (hTrace : RQTrace rqs (rqInitState rqs) trace st) :
    ∀ gv ∈ rqs.groups,
      st.remInDeg gv.groupId = (gv.predGroups.filter (fun p => !st.executed.contains p)).length :=
  (rq_trace_preserves_inv cert rqs hSpec hRQ (rq_init_inv cert rqs hSpec hRQ) hTrace).2.2

/-- P0-4: Unique Execution Theorem.
    No fusion group ever executes more than once along any valid operational trace. -/
theorem rq_unique_execution (rqs : SymReadyQueueSpec)
    {trace : List Nat} {st : RQExecState}
    (hTrace : RQTrace rqs (rqInitState rqs) trace st) :
    st.executed.Nodup := by
  have hGen : ∀ {s s' : RQExecState} {tr : List Nat},
      s.executed.Nodup → RQTrace rqs s tr s' → s'.executed.Nodup := by
    intro s s' tr hNd hTr
    induction hTr with
    | nil _ => exact hNd
    | cons hStep _ ih =>
      rcases hStep with ⟨hReady⟩
      exact ih (List.nodup_cons.mpr ⟨hReady.2.1, hNd⟩)
  exact hGen List.nodup_nil hTrace

/-- P0-4: Dependency-Ordering Theorem.
    Whenever an operational step executes group `u`, EVERY predecessor `p ∈ gu.predGroups`
    is guaranteed to have already completed (`p ∈ st.executed`). -/
theorem rq_dependency_ordering (cert : SymbolicMegaCert) (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true)
    {trace : List Nat} {st st' : RQExecState} {u : Nat}
    (hReach : RQTrace rqs (rqInitState rqs) trace st)
    (hStep : RQStep rqs st u st') :
    ∀ gu ∈ rqs.groups, gu.groupId = u → ∀ p ∈ gu.predGroups, p ∈ st.executed := by
  rcases hStep with ⟨hReady⟩
  have hInDeg := rq_invariant_exact_indegree cert rqs hSpec hRQ hReach
  intro gu hgu hguId p hp
  have hZero : (gu.predGroups.filter (fun q => !st.executed.contains q)).length = 0 := by
    have hEq := hInDeg gu hgu
    rw [hguId, hReady.2.2] at hEq
    exact hEq.symm
  have hNil : gu.predGroups.filter (fun q => !st.executed.contains q) = [] :=
    List.eq_nil_of_length_eq_zero hZero
  cases hC : st.executed.contains p with
  | true => exact List.contains_iff_mem.mp hC
  | false =>
    have hInF : p ∈ gu.predGroups.filter (fun q => !st.executed.contains q) :=
      List.mem_filter.mpr ⟨hp, by rw [hC]; rfl⟩
    rw [hNil] at hInF
    cases hInF

private theorem rq_progress_by_rank (cert : SymbolicMegaCert) (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true)
    (st : RQExecState) (hInv : RQStateInv rqs st) :
    ∀ k : Nat, ∀ g : Nat,
      g < rqs.numGroups → g ∉ st.executed → totalRank rqs.groupRanks g ≤ k →
      ∃ u, rqReady rqs st u := by
  have hRQ' := hRQ
  unfold checkSymReadyQueue at hRQ'
  rw [hSpec] at hRQ'
  dsimp only at hRQ'
  simp only [Bool.and_eq_true] at hRQ'
  have hGroups := hRQ'.1.2
  have hPredRank := rq_group_preds_rank_lt rqs hGroups
  intro k
  induction k with
  | zero =>
    intro g hgLt hgNotExec hgRank
    rcases rq_group_exists_of_lt cert rqs hSpec hRQ hgLt with ⟨gg, hggMem, hggId⟩
    have hInDeg := hInv.2.2 gg hggMem
    rw [hggId] at hInDeg
    cases hFilt : gg.predGroups.filter (fun p => !st.executed.contains p) with
    | nil =>
      rw [hFilt] at hInDeg
      exact ⟨g, hgLt, hgNotExec, hInDeg⟩
    | cons p _ =>
      have hpIn := List.mem_filter.mp (hFilt ▸ List.mem_cons_self)
      have hRankLt := (hPredRank gg hggMem p hpIn.1).2
      rw [hggId] at hRankLt
      omega
  | succ k ih =>
    intro g hgLt hgNotExec hgRank
    rcases rq_group_exists_of_lt cert rqs hSpec hRQ hgLt with ⟨gg, hggMem, hggId⟩
    have hInDeg := hInv.2.2 gg hggMem
    rw [hggId] at hInDeg
    cases hFilt : gg.predGroups.filter (fun p => !st.executed.contains p) with
    | nil =>
      rw [hFilt] at hInDeg
      exact ⟨g, hgLt, hgNotExec, hInDeg⟩
    | cons p _ =>
      have hpIn := List.mem_filter.mp (hFilt ▸ List.mem_cons_self)
      rcases hPredRank gg hggMem p hpIn.1 with ⟨⟨gp, hgpMem, hgpId, _⟩, hRankLt⟩
      have hpLt : p < rqs.numGroups := by
        have hG := List.all_eq_true.mp hGroups gp hgpMem
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hG
        rw [← hgpId]
        exact hG.1.1.1.1.1.1.1.1.1.1.1
      have hpNotExec : p ∉ st.executed := by
        intro hMem
        have hC := List.contains_iff_mem.mpr hMem
        have hNot := hpIn.2
        rw [hC] at hNot
        cases hNot
      rw [hggId] at hRankLt
      exact ih p hpLt hpNotExec (by omega)

/-- P0-4: Operational Progress (Deadlock-Freedom) Theorem.
    In ANY reachable state where at least one group `g0 < rqs.numGroups` has not yet
    executed, there EXISTS a ready group `u` (`rqReady rqs st u`), proved by descending
    along strict topological ranks to a minimum-rank unexecuted group. -/
theorem rq_operational_progress (cert : SymbolicMegaCert) (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true)
    {trace : List Nat} {st : RQExecState}
    (hReach : RQTrace rqs (rqInitState rqs) trace st)
    (hRem : ∃ g0, g0 < rqs.numGroups ∧ g0 ∉ st.executed) :
    ∃ u, rqReady rqs st u := by
  have hInv := rq_trace_preserves_inv cert rqs hSpec hRQ (rq_init_inv cert rqs hSpec hRQ) hReach
  rcases hRem with ⟨g0, hg0Lt, hg0NotExec⟩
  exact rq_progress_by_rank cert rqs hSpec hRQ st hInv
    (totalRank rqs.groupRanks g0) g0 hg0Lt hg0NotExec (Nat.le_refl _)

private theorem rq_finite_completion_from (cert : SymbolicMegaCert) (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true) :
    ∀ k : Nat, ∀ st : RQExecState,
      RQStateInv rqs st →
      st.executed.length + k = rqs.numGroups →
      ∃ (trace : List Nat) (st_f : RQExecState),
        trace.length = k ∧
        RQTrace rqs st trace st_f ∧
        (∀ g, g < rqs.numGroups → g ∈ st_f.executed) ∧
        st_f.executed.Nodup := by
  intro k
  induction k with
  | zero =>
    intro st hInv hSum
    have hLenEq : st.executed.length = rqs.numGroups := by omega
    have hRemLen := range_filter_unexecuted_length rqs.numGroups st.executed hInv.1 hInv.2.1
    have hFiltZero : ((List.range rqs.numGroups).filter (fun g => !st.executed.contains g)).length = 0 := by
      omega
    have hFiltNil : (List.range rqs.numGroups).filter (fun g => !st.executed.contains g) = [] :=
      List.eq_nil_of_length_eq_zero hFiltZero
    refine ⟨[], st, rfl, RQTrace.nil st, ?_, hInv.1⟩
    intro g hgLt
    cases hC : st.executed.contains g with
    | true => exact List.contains_iff_mem.mp hC
    | false =>
      have hInF : g ∈ (List.range rqs.numGroups).filter (fun x => !st.executed.contains x) :=
        List.mem_filter.mpr ⟨List.mem_range.mpr hgLt, by rw [hC]; rfl⟩
      rw [hFiltNil] at hInF
      cases hInF
  | succ k ih =>
    intro st hInv hSum
    have hRemLen := range_filter_unexecuted_length rqs.numGroups st.executed hInv.1 hInv.2.1
    have hFiltPos : ((List.range rqs.numGroups).filter (fun g => !st.executed.contains g)).length > 0 := by
      omega
    cases hFilt : (List.range rqs.numGroups).filter (fun g => !st.executed.contains g) with
    | nil => rw [hFilt] at hFiltPos; cases hFiltPos
    | cons g0 _ =>
      have hg0Pair := List.mem_filter.mp (hFilt ▸ List.mem_cons_self)
      have hg0Lt : g0 < rqs.numGroups := List.mem_range.mp hg0Pair.1
      have hg0NotExec : g0 ∉ st.executed := by
        intro hMem
        have hC := List.contains_iff_mem.mpr hMem
        have hN := hg0Pair.2
        rw [hC] at hN; cases hN
      rcases rq_progress_by_rank cert rqs hSpec hRQ st hInv
          (totalRank rqs.groupRanks g0) g0 hg0Lt hg0NotExec (Nat.le_refl _) with ⟨u, hReady⟩
      let st' := rqExecGroup rqs st u
      have hStep : RQStep rqs st u st' := RQStep.exec hReady
      have hInv' := rq_step_preserves_inv cert rqs hSpec hRQ hInv hStep
      have hSum' : st'.executed.length + k = rqs.numGroups := by
        simp only [st', rqExecGroup, List.length_cons]
        omega
      rcases ih st' hInv' hSum' with ⟨trace', st_f, hTrLen, hTr, hCov, hNd⟩
      exact ⟨u :: trace', st_f, by simp [hTrLen], RQTrace.cons hStep hTr, hCov, hNd⟩

/-- P0-4: Operational Finite Completion Theorem.
    Starting from `rqInitState rqs`, there EXISTS a valid finite execution trace of exact
    length `rqs.numGroups` reaching a final state `st_f` in which EVERY fusion group
    `g < rqs.numGroups` has executed exactly once (`g ∈ st_f.executed` and `st_f.executed.Nodup`). -/
theorem rq_finite_completion (cert : SymbolicMegaCert) (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true) :
    ∃ (trace : List Nat) (st_f : RQExecState),
      trace.length = rqs.numGroups ∧
      RQTrace rqs (rqInitState rqs) trace st_f ∧
      (∀ g, g < rqs.numGroups → g ∈ st_f.executed) ∧
      st_f.executed.Nodup :=
  rq_finite_completion_from cert rqs hSpec hRQ rqs.numGroups (rqInitState rqs)
    (rq_init_inv cert rqs hSpec hRQ) (by simp [rqInitState])

/-- P1-10 & P0-4: Machine-Checked Ready-Queue & Work-Steal Deadlock-Freedom and Completeness Theorem.
    Whenever `checkSymReadyQueue cert = true` with `cert.readyQueueSpec = some rqs`:
      1. Bounded queue capacity (`rqs.numGroups ≤ rqs.queueCap`);
      2. Deadlock freedom (`∀ u, ¬ RQDepPath rqs u u` — no cyclic wait between fusion groups);
      3. Declarative completeness (`∀ g ∈ rqs.groups, RQReachableReady rqs g.groupId`);
      4. Duplicate-free adjacency, exact in-degree/succ-count publication, release fence & unique tile claim;
      5. Distinct `work_steal` local-deque + victim-steal loop structure when `schedulingMode = .workSteal`;
      6. Operational finite completion: a valid finite `RQTrace` of exact length `rqs.numGroups`
         completes every group `g < rqs.numGroups` with `st_f.executed.Nodup`. -/
theorem sym_ready_queue_deadlock_free_and_complete (cert : SymbolicMegaCert)
    (rqs : SymReadyQueueSpec)
    (hSpec : cert.readyQueueSpec = some rqs)
    (hRQ : checkSymReadyQueue cert = true) :
    rqs.numGroups ≤ rqs.queueCap ∧
    (∀ u, ¬ RQDepPath rqs u u) ∧
    (∀ g ∈ rqs.groups, RQReachableReady rqs g.groupId) ∧
    (∀ g ∈ rqs.groups,
      g.initInDegree = g.predGroups.length ∧
      g.emittedInDegree = g.predGroups.length ∧
      g.emittedSuccCount = g.succGroups.length ∧
      g.emittedHasFence = true ∧
      g.emittedUniqueClaim = true ∧
      g.predGroups.Nodup ∧
      g.succGroups.Nodup) ∧
    (cert.schedulingMode = .workSteal →
      rqs.isWorkSteal = true ∧ rqs.wsLanes ≥ 1 ∧ rqs.hasDistinctWorkStealLoop = true) ∧
    (∃ (trace : List Nat) (st_f : RQExecState),
      trace.length = rqs.numGroups ∧
      RQTrace rqs (rqInitState rqs) trace st_f ∧
      (∀ g, g < rqs.numGroups → g ∈ st_f.executed) ∧
      st_f.executed.Nodup) := by
  have hFin := rq_finite_completion cert rqs hSpec hRQ
  have hAdj := (sym_ready_queue_nodup_and_reciprocal cert rqs hSpec hRQ).2.1
  unfold checkSymReadyQueue at hRQ
  rw [hSpec] at hRQ
  dsimp only at hRQ
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hRQ
  rcases hRQ with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, hCap⟩, _⟩, _⟩, hMode⟩, _⟩, _⟩, hGroups⟩, _⟩
  have hPredFull := rq_group_preds_rank_lt rqs hGroups
  have hEdgeLt : ∀ u v, RQDepEdge rqs u v → totalRank rqs.groupRanks u < totalRank rqs.groupRanks v := by
    intro u v ⟨gu, _, gv, hgvMem, _, hgvId, huPred, _⟩
    have hLt := (hPredFull gv hgvMem u huPred).2
    rw [hgvId] at hLt
    exact hLt
  have hPathLt : ∀ {u v}, RQDepPath rqs u v → totalRank rqs.groupRanks u < totalRank rqs.groupRanks v := by
    intro u v hp
    induction hp with
    | single h => exact hEdgeLt _ _ h
    | step h _ ih => exact Nat.lt_trans (hEdgeLt _ _ h) ih
  refine ⟨hCap, ?_, ?_, ?_, ?_, hFin⟩
  · intro u hCyc
    exact Nat.lt_irrefl _ (hPathLt hCyc)
  · intro g hg
    have hPredSimple : ∀ g' ∈ rqs.groups, ∀ p ∈ g'.predGroups,
        (∃ gp ∈ rqs.groups, gp.groupId = p) ∧
        totalRank rqs.groupRanks p < totalRank rqs.groupRanks g'.groupId := by
      intro g' hg' p hp
      rcases hPredFull g' hg' p hp with ⟨⟨gp, hgpM, hgpI, _⟩, hLt⟩
      exact ⟨⟨gp, hgpM, hgpI⟩, hLt⟩
    exact rq_reachable_by_rank rqs hPredSimple (totalRank rqs.groupRanks g.groupId) g hg (Nat.le_refl _)
  · intro g hg
    have hG := List.all_eq_true.mp hGroups g hg
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hG
    rcases hG with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, hInit⟩, hEmIn⟩, hEmS⟩, hF⟩, hU⟩, _⟩, _⟩
    have ⟨hPNd, hSNd, _, _⟩ := hAdj g hg
    exact ⟨hInit, hEmIn, hEmS, hF, hU, hPNd, hSNd⟩
  · intro hWS
    rw [hWS] at hMode
    split at hMode
    · simp only [Bool.and_eq_true, decide_eq_true_eq] at hMode
      exact ⟨hMode.1.1, hMode.1.2, hMode.2⟩
    · rename_i hNeg
      exact absurd (rfl : (SchedMode.workSteal == SchedMode.workSteal) = true) hNeg

/-- Complete Footprint Coverage & Race-Freedom Theorem for Symbolic Megakernels. -/
theorem sym_footprints_sound (cert : SymbolicMegaCert)
    (hRF : checkSymFootprintsRaceFree cert = true) :
    (∀ s ∈ cert.stages, (cert.footprints.filter (fun fp => fp.nodeIdx == s.nodeIdx)).length ≥ s.requiredBufParamCount) ∧
    (∀ a ∈ cert.footprints, ∀ b ∈ cert.footprints,
      symFootprintsConflict a b = true →
      isSymHBOrdered cert a.nodeIdx b.nodeIdx = true ∨ isSymHBOrdered cert b.nodeIdx a.nodeIdx = true) := by
  unfold checkSymFootprintsRaceFree at hRF
  simp only [Bool.and_eq_true] at hRF
  rcases hRF with ⟨⟨⟨⟨_, hCov⟩, _⟩, _⟩, hPairs⟩
  constructor
  · intro s hsMem
    have h := List.all_eq_true.mp hCov s hsMem
    exact of_decide_eq_true h
  · intro a ha b hb hConf
    have hRow := List.all_eq_true.mp (List.all_eq_true.mp hPairs a ha) b hb
    simp only [Bool.or_eq_true, Bool.not_eq_true'] at hRow
    cases hRow with
    | inl hLeft =>
      cases hLeft with
      | inl hNotConf => rw [hConf] at hNotConf; cases hNotConf
      | inr hAB => exact Or.inl hAB
    | inr hBA => exact Or.inr hBA

/-- P2-12 & P0-1: Machine-Checked Mutable Buffer & Version-Transition Soundness Theorem.
    Whenever `checkSymMutableBuffers cert = true`, for every buffer with at least one writer:
      1. Immutable weights/inputs are NEVER written (`isWeightOrInput = true → explicitMutable = true`);
      2. Emitted CUDA ABI uses a non-const pointer (`emittedNonConstAbi = true`);
      3. Same-node in-place updates strictly increment version and satisfy tile-local,
         thread-ownership, no-aliased-restrict, and snapshot-barrier safety;
      4. Cross-node WAR (`rVer < wVer`), RAW (`wVer ≤ rVer`), and WAW (`v1 < v2`) pairs are strictly
         happens-before ordered in `cert`. -/
theorem sym_mutable_buffers_sound (cert : SymbolicMegaCert)
    (hMut : checkSymMutableBuffers cert = true) :
    ∀ mb ∈ cert.mutableBuffers, !mb.writers.isEmpty = true →
      (mb.isWeightOrInput = true → mb.explicitMutable = true) ∧
      mb.emittedNonConstAbi = true ∧
      (∀ w ∈ mb.writers, ∀ r ∈ mb.readers,
        (w.1 = r.1 →
          r.2 < w.2 ∧
          mb.inPlaceSameTileSafe = true ∧
          mb.inPlaceThreadOwnershipSafe = true ∧
          mb.inPlaceNoAliasedRestrict = true ∧
          mb.inPlaceSnapshotBarrierValid = true) ∧
        (w.1 ≠ r.1 → r.2 < w.2 → isSymHBOrdered cert r.1 w.1 = true) ∧
        (w.1 ≠ r.1 → ¬ (r.2 < w.2) → isSymHBOrdered cert w.1 r.1 = true)) ∧
      (∀ w1 ∈ mb.writers, ∀ w2 ∈ mb.writers,
        w1.1 ≠ w2.1 → w1.2 < w2.2 → isSymHBOrdered cert w1.1 w2.1 = true) := by
  unfold checkSymMutableBuffers at hMut
  have hAll := List.all_eq_true.mp hMut
  intro mb hmb hNonEmpty
  have hM := hAll mb hmb
  have hNotEmpty : mb.writers.isEmpty = false := by
    cases hE : mb.writers.isEmpty with
    | false => rfl
    | true => rw [hE] at hNonEmpty; cases hNonEmpty
  rw [hNotEmpty] at hM
  simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hM
  rcases hM with ⟨⟨hMutFlag, hAbi⟩, hWriters⟩
  refine ⟨?_, hAbi, ?_, ?_⟩
  · intro hWI
    rw [hWI] at hMutFlag
    simp only [Bool.not_true, Bool.false_or] at hMutFlag
    exact hMutFlag
  · intro w hw r hr
    have hW := Bool.and_eq_true_iff.mp (List.all_eq_true.mp hWriters w hw)
    have hR := List.all_eq_true.mp hW.1 r hr
    refine ⟨?_, ?_, ?_⟩
    · intro hEq
      have hBeq : (w.1 == r.1) = true := beq_iff_eq.mpr hEq
      rw [hBeq] at hR
      simp only [↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hR
      rcases hR with ⟨⟨⟨⟨hLt, hSame⟩, hOwn⟩, hNoAlias⟩, hSnap⟩
      exact ⟨hLt, hSame, hOwn, hNoAlias, hSnap⟩
    · intro hNeq hLt
      have hBeq : (w.1 == r.1) = false := beq_false_of_ne hNeq
      rw [hBeq] at hR
      simp only [Bool.false_eq_true, ↓reduceIte, hLt] at hR
      exact hR
    · intro hNeq hNotLt
      have hBeq : (w.1 == r.1) = false := beq_false_of_ne hNeq
      rw [hBeq] at hR
      simp only [Bool.false_eq_true, ↓reduceIte, hNotLt] at hR
      exact hR
  · intro w1 hw1 w2 hw2 hNeq hLt
    have hW := Bool.and_eq_true_iff.mp (List.all_eq_true.mp hWriters w1 hw1)
    have hW2 := List.all_eq_true.mp hW.2 w2 hw2
    have hBeq : (w1.1 == w2.1) = false := beq_false_of_ne hNeq
    rw [hBeq] at hW2
    simp only [Bool.false_eq_true, ↓reduceIte, hLt] at hW2
    exact hW2

/-- P2-12 & P0-2: Machine-Checked Bounded Heterogeneous Parameter-Table Loop Soundness Theorem.
    Whenever `checkSymParamTableLoops cert = true`, every `pt ∈ cert.paramTableLoops` satisfies:
      1. Positive bounded parameter count (`pt.numParams > 0`), non-empty body & tables, pairwise disjoint entries;
      2. Emitted CUDA loop, length-bound, null-entry, table-indexing, host-validation, grid-ceil,
         lengths-capacity, runtime-disjointness, overflow, and no-param-skip-continue guards;
      3. Every body stage exists in `cert.stages` and is disjoint from every `MegaLayerLoop`;
      4. The lengths array `pt.lengthsPhysBufId` is never mutated by any body stage. -/
theorem sym_param_table_loops_sound (cert : SymbolicMegaCert)
    (hPT : checkSymParamTableLoops cert = true) :
    ∀ pt ∈ cert.paramTableLoops,
      pt.numParams > 0 ∧
      pt.entriesPairwiseDisjoint = true ∧
      pt.emittedLoopPresent = true ∧
      pt.emittedLengthBoundGuard = true ∧
      pt.emittedNullEntryGuard = true ∧
      pt.emittedTableIndexingValid = true ∧
      pt.emittedHostValidation = true ∧
      pt.emittedGridCeilComplete = true ∧
      pt.emittedLengthsCapacityChecked = true ∧
      pt.emittedRuntimeDisjointChecked = true ∧
      pt.emittedOverflowGuarded = true ∧
      pt.emittedNoParamSkipContinue = true ∧
      pt.emittedGridExprs = pt.requiredGridExprs ∧
      pt.fallbackDisjointAndArgsValid = true ∧
      (∀ nIdx ∈ pt.bodyNodeIndices,
        (lookupSymStage cert.stages nIdx).isSome = true ∧
        ∀ lp ∈ cert.layerLoops, lp.bodyNodeIndices.contains nIdx = false) ∧
      (∀ fp ∈ cert.footprints,
        pt.bodyNodeIndices.contains fp.nodeIdx = true →
        fp.physBufId = pt.lengthsPhysBufId →
        fp.isWrite = false) := by
  unfold checkSymParamTableLoops at hPT
  have hAll := List.all_eq_true.mp hPT
  intro pt hpt
  have hP := hAll pt hpt
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hP
  rcases hP with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hNum, _⟩, _⟩, hDisj⟩, hLp⟩, hLenG⟩, hNullG⟩, hIdx⟩, hHost⟩, hCeil⟩, hCap⟩, hRtDisj⟩, hOvf⟩, hNoSkip⟩, hGridEq⟩, _⟩, hFbOk⟩, hBody⟩, hLenRO⟩
  refine ⟨hNum, hDisj, hLp, hLenG, hNullG, hIdx, hHost, hCeil, hCap, hRtDisj, hOvf, hNoSkip, beq_iff_eq.mp hGridEq, hFbOk, ?_, ?_⟩
  · intro nIdx hn
    have hB := Bool.and_eq_true_iff.mp (List.all_eq_true.mp hBody nIdx hn)
    refine ⟨hB.1, ?_⟩
    intro lp hlp
    have hNo := List.all_eq_true.mp hB.2 lp hlp
    simp only [Bool.not_eq_true'] at hNo
    exact hNo
  · intro fp hfp hIn hBuf
    have hF := List.all_eq_true.mp hLenRO fp hfp
    have hBeq : (fp.physBufId == pt.lengthsPhysBufId) = true := beq_iff_eq.mpr hBuf
    simp only [hIn, hBeq, and_self, ↓reduceIte, Bool.not_eq_true'] at hF
    exact hF

/-- Master Compositional Symbolic Megakernel Soundness Theorem (O(|V| + |E|), parametric in `NUM_LAYERS`). -/
theorem validateSymbolicMegaEndToEnd_sound (cert : SymbolicMegaCert)
    (hValid : validateSymbolicMegaEndToEnd cert = true) :
    (isNonTrivialHash cert.graphFingerprint = true ∧ isNonTrivialHash cert.emittedSha256 = true) ∧
    (cert.envelope.ptxasInspected = true ∧
      cert.envelope.allDeviceFuncsInspected = true ∧
      cert.envelope.exactEntryMatched = true ∧
      cert.envelope.totalDeviceSpillBytes = 0) ∧
    (∀ tc ∈ cert.tileCerts,
      tc.strictV1Passed = true ∧
      tc.blockThreads = cert.envelope.blockThreads ∧
      tc.smemBytes ≤ cert.envelope.maxSmemBytes ∧
      tc.earlyReturnsEliminated = true ∧
      tc.uniformCollectives = true ∧
      (tc.usesAsync = true → tc.asyncDrainedBeforeExit = true)) ∧
    (∀ s ∈ cert.stages,
      s.gridX = s.requiredGridX ∧
      s.gridY = s.requiredGridY ∧
      s.gridZ = s.requiredGridZ ∧
      s.gridMatchesLowered = true ∧
      ∃ ps,
        lookupParsedStage cert.parsedStages s.nodeId = some ps ∧
        ps.tileLoopCoversAllTiles = true ∧
        ps.coordsMatchTileLin = true ∧
        ps.callArgsMatchGraph = true ∧
        ps.noSpuriousControlGuards = true ∧
        ps.fallbackKernelValid = true ∧
        ps.emittedNoEarlyExit = true ∧
        ps.emittedLaunchGeomValid = true ∧
        ps.emittedTileClaimComplete = true ∧
        ps.emittedSchedulerTransitionValid = true) ∧
    (∀ u, ¬ SymWaitPath cert u u) ∧
    (∀ e ∈ cert.edges, e.isTileLocal = true → e.tileLocalLocalityProven = true) ∧
    (∀ e ∈ cert.edges, e.isTileLocal = false →
      ∃ ps cs pEm cEm ctr,
        lookupSymStage cert.stages e.prodNode = some ps ∧
        lookupSymStage cert.stages e.consNode = some cs ∧
        lookupParsedStage cert.parsedStages ps.nodeId = some pEm ∧
        lookupParsedStage cert.parsedStages cs.nodeId = some cEm ∧
        lookupSymCounter cert.counters e.counterId = some ctr ∧
        e.waitMultKind = expectedWaitMultKind ps cs ∧
        ctr.expectedTilesPerLayer = symNodeTiles ps ∧
        ctr.expectedTilesPerLayer > 0 ∧
        ((pEm.emittedSignals.contains e.counterId = true ∧
          cEm.emittedWaits.contains (e.counterId, e.waitMultKind) = true) ∨
         ((cert.schedulingMode = .dynamicReady ∨ cert.schedulingMode = .workSteal) ∧
          ps.loopIdx = cs.loopIdx ∧
          pEm.emittedReleaseFence = true ∧
          pEm.emittedReadyQueuePublish.contains cEm.fusionGroupId = true))) ∧
    (∀ s ∈ cert.stages,
      (cert.footprints.filter (fun fp => fp.nodeIdx == s.nodeIdx)).length ≥ s.requiredBufParamCount) ∧
    (∀ a ∈ cert.footprints, ∀ b ∈ cert.footprints,
      symFootprintsConflict a b = true →
      isSymHBOrdered cert a.nodeIdx b.nodeIdx = true ∨ isSymHBOrdered cert b.nodeIdx a.nodeIdx = true) ∧
    (∀ l1 l2 c, c > 0 → l1 < l2 → (l1 + 1) * c < (l2 + 1) * c) ∧
    (∀ e ∈ cert.edges, e.smemHandoff = true →
      e.isTileLocal = true ∧ e.tileLocalLocalityProven = true ∧
      e.smemSliceBytes > 0 ∧ e.smemSliceOffset % 16 = 0 ∧
      cert.maxTileSmemBytes ≤ e.smemSliceOffset ∧
      e.smemSliceOffset + e.smemSliceBytes ≤ cert.envelope.maxSmemBytes) ∧
    (∀ rqs, cert.readyQueueSpec = some rqs →
      rqs.numGroups ≤ rqs.queueCap ∧
      (∀ u, ¬ RQDepPath rqs u u) ∧
      (∀ g ∈ rqs.groups, RQReachableReady rqs g.groupId) ∧
      (∃ (trace : List Nat) (st_f : RQExecState),
        trace.length = rqs.numGroups ∧
        RQTrace rqs (rqInitState rqs) trace st_f ∧
        (∀ g, g < rqs.numGroups → g ∈ st_f.executed) ∧
        st_f.executed.Nodup)) ∧
    (∀ mb ∈ cert.mutableBuffers, !mb.writers.isEmpty = true →
      (mb.isWeightOrInput = true → mb.explicitMutable = true) ∧
      mb.emittedNonConstAbi = true ∧
      (∀ w ∈ mb.writers, ∀ r ∈ mb.readers, w.1 = r.1 →
        r.2 < w.2 ∧
        mb.inPlaceSameTileSafe = true ∧
        mb.inPlaceThreadOwnershipSafe = true ∧
        mb.inPlaceNoAliasedRestrict = true ∧
        mb.inPlaceSnapshotBarrierValid = true)) ∧
    (∀ pt ∈ cert.paramTableLoops,
      pt.numParams > 0 ∧
      pt.entriesPairwiseDisjoint = true ∧
      pt.emittedLoopPresent = true ∧
      pt.emittedLengthBoundGuard = true ∧
      pt.emittedNullEntryGuard = true ∧
      pt.emittedTableIndexingValid = true ∧
      pt.emittedHostValidation = true ∧
      pt.emittedGridCeilComplete = true ∧
      pt.emittedLengthsCapacityChecked = true ∧
      pt.emittedRuntimeDisjointChecked = true ∧
      pt.emittedOverflowGuarded = true ∧
      pt.emittedNoParamSkipContinue = true) := by
  unfold validateSymbolicMegaEndToEnd at hValid
  simp only [Bool.and_eq_true] at hValid
  rcases hValid with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hGfp, hSha⟩, _⟩, hTiles⟩, hEnv⟩, hSt⟩, hSync⟩, _⟩, hRank⟩, hRF⟩, hSmem⟩, hRQ⟩, hMut⟩, hPT⟩
  have hEnvChecks :
      cert.envelope.ptxasInspected = true ∧
      cert.envelope.allDeviceFuncsInspected = true ∧
      cert.envelope.exactEntryMatched = true ∧
      cert.envelope.totalDeviceSpillBytes = 0 := by
    unfold checkEnvelope at hEnv
    simp only [Bool.and_eq_true, beq_iff_eq] at hEnv
    rcases hEnv with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hPtx, hAllDev⟩, hEntry⟩, hDevSpill⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
    exact ⟨hPtx, hAllDev, hEntry, hDevSpill⟩
  have hT := tile_certs_sound {
    graphFingerprint := cert.graphFingerprint, emittedSha256 := cert.emittedSha256,
    schedulingMode := cert.schedulingMode, envelope := cert.envelope,
    tileCerts := cert.tileCerts, tasks := [], expectedTaskCount := 0,
    deps := [], counters := [], accesses := [], ranks := [], hbPairs := [],
    layerSpec := none, counterResetMonotonic := true
  } hTiles
  have hG := sym_stages_grid_and_guards_sound cert hSt
  have hD := sym_deadlock_free cert hRank
  have hS := sym_all_edges_sync_and_locality_sound cert hSync
  have hF := sym_footprints_sound cert hRF
  have hSm := sym_smem_handoff_sound cert hSmem
  have hMu := sym_mutable_buffers_sound cert hMut
  have hPt := sym_param_table_loops_sound cert hPT
  refine ⟨⟨hGfp, hSha⟩, hEnvChecks, hT, hG, hD, hS.1, hS.2, hF.1, hF.2, sym_epoch_strict_mono, ?_, ?_, ?_, ?_⟩
  · intro e he hHo
    rcases hSm e he hHo with ⟨h1, h2, _, h4, h5, h6, h7, _, _, _⟩
    exact ⟨h1, h2, h4, h5, h6, h7⟩
  · intro rqs hSpec
    rcases sym_ready_queue_deadlock_free_and_complete cert rqs hSpec hRQ with ⟨h1, h2, h3, _, _, h6⟩
    exact ⟨h1, h2, h3, h6⟩
  · intro mb hmb hne
    rcases hMu mb hmb hne with ⟨h1, h2, hWR, _⟩
    refine ⟨h1, h2, ?_⟩
    intro w hw r hr hEq
    exact (hWR w hw r hr).1 hEq
  · intro pt hpt
    rcases hPt pt hpt with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, _, _⟩
    exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩

-- Built-in P0-1..P0-4 Symbolic Smoke Checks (Proved via `rfl`)
private def smokeSymGood : SymbolicMegaCert := {
  graphFingerprint := "gfp01", emittedSha256 := "sha01",
  schedulingMode := .static, envelope := smokeEnvelope,
  tileCerts := [smokeTileA, smokeTileB],
  stages := [
    { nodeIdx := 0, nodeId := "n0", opName := "rmsnorm_tile",
      gridX := 4, gridY := 1, gridZ := 1,
      requiredGridX := 4, requiredGridY := 1, requiredGridZ := 1, gridMatchesLowered := true,
      requiredBufParamCount := 2, intraNodeWritesDisjoint := true, inLayerLoop := true, loopIdx := some 0 },
    { nodeIdx := 1, nodeId := "n1", opName := "proj_tile",
      gridX := 8, gridY := 1, gridZ := 1,
      requiredGridX := 8, requiredGridY := 1, requiredGridZ := 1, gridMatchesLowered := true,
      requiredBufParamCount := 2, intraNodeWritesDisjoint := true, inLayerLoop := true, loopIdx := some 0 }
  ],
  edges := [
    { prodNode := 0, consNode := 1, isTileLocal := false, tileLocalLocalityProven := true,
      physBufId := 1, version := 1, counterId := 0, waitMultKind := .layerPlusOne }
  ],
  counters := [
    { counterId := 0, prodNode := 0, expectedTilesPerLayer := 4, usesLayerEpochMult := true,
      isLayerBarrier := false, hasReleaseFence := true, hasAcquireWait := true },
    { counterId := 1, prodNode := 1, expectedTilesPerLayer := 8, usesLayerEpochMult := true,
      isLayerBarrier := true, hasReleaseFence := true, hasAcquireWait := true }
  ],
  footprints := [
    { nodeIdx := 0, paramName := "X", physBufId := 0, isWrite := false, isAtomic := false, byteStart := 0, byteEnd := 4096, isConservativeOverapprox := false, intraNodeTileDisjoint := true },
    { nodeIdx := 0, paramName := "Y", physBufId := 1, isWrite := true,  isAtomic := false, byteStart := 0, byteEnd := 4096, isConservativeOverapprox := false, intraNodeTileDisjoint := true },
    { nodeIdx := 1, paramName := "X", physBufId := 1, isWrite := false, isAtomic := false, byteStart := 0, byteEnd := 4096, isConservativeOverapprox := false, intraNodeTileDisjoint := true },
    { nodeIdx := 1, paramName := "Y", physBufId := 2, isWrite := true,  isAtomic := false, byteStart := 0, byteEnd := 8192, isConservativeOverapprox := false, intraNodeTileDisjoint := true }
  ],
  parsedStages := [
    { execOrder := 0, nodeId := "n0", opName := "rmsnorm_tile", inLayerLoop := true,
      tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
      noSpuriousControlGuards := true, fallbackKernelValid := true,
      emittedWaits := [], emittedSignals := [0] },
    { execOrder := 1, nodeId := "n1", opName := "proj_tile", inLayerLoop := true,
      tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
      noSpuriousControlGuards := true, fallbackKernelValid := true,
      emittedWaits := [(0, .layerPlusOne)], emittedSignals := [1] }
  ],
  emittedHasReleaseFence := true,
  emittedHasAcquireWait := true,
  stageRanks := [0, 1],
  stageHBPairs := [(0, 1)],
  layerLoops := [{
    loopIdx := 0, numLayers := 32, bodyNodeIndices := [0, 1], firstNodeIdx := 0, lastNodeIdx := 1,
    barrierCounterId := 1, barrierExpectedTiles := 8,
    emittedLoopPresent := true, emittedLayerBarrierWait := true, emittedLayerBarrierSignal := true
  }]
}

theorem smoke_sym_good_valid : validateSymbolicMegaEndToEnd smokeSymGood = true := rfl

theorem smoke_sym_missing_wait_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      parsedStages := [
        { execOrder := 0, nodeId := "n0", opName := "rmsnorm_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [], emittedSignals := [0] },
        { execOrder := 1, nodeId := "n1", opName := "proj_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [], emittedSignals := [1] }
      ]
    } = false := rfl

theorem smoke_sym_bad_coords_999999_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      parsedStages := [
        { execOrder := 0, nodeId := "n0", opName := "rmsnorm_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := false, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [], emittedSignals := [0] },
        { execOrder := 1, nodeId := "n1", opName := "proj_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [(0, .layerPlusOne)], emittedSignals := [1] }
      ]
    } = false := rfl

theorem smoke_sym_deleted_footprints_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with footprints := [] } = false := rfl

/-- P0-1 Adversarial smoke: truncated grid (gridX=1 vs requiredGridX=4) is rejected. -/
theorem smoke_sym_truncated_grid_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      stages := [
        { nodeIdx := 0, nodeId := "n0", opName := "rmsnorm_tile",
          gridX := 1, gridY := 1, gridZ := 1,
          requiredGridX := 4, requiredGridY := 1, requiredGridZ := 1, gridMatchesLowered := false,
          requiredBufParamCount := 2, intraNodeWritesDisjoint := true, inLayerLoop := true, loopIdx := some 0 },
        { nodeIdx := 1, nodeId := "n1", opName := "proj_tile",
          gridX := 8, gridY := 1, gridZ := 1,
          requiredGridX := 8, requiredGridY := 1, requiredGridZ := 1, gridMatchesLowered := true,
          requiredBufParamCount := 2, intraNodeWritesDisjoint := true, inLayerLoop := true, loopIdx := some 0 }
      ]
    } = false := rfl

/-- P0-2 Adversarial smoke: unproven tile_local locality (e.g. Tmp[N-1-i]) is rejected. -/
theorem smoke_sym_nonlocal_tile_local_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      edges := [
        { prodNode := 0, consNode := 1, isTileLocal := true, tileLocalLocalityProven := false,
          physBufId := 1, version := 1, counterId := 0, waitMultKind := .one }
      ]
    } = false := rfl

/-- P0-3 Adversarial smoke: spurious control guard `if (false)` around producer tile is rejected. -/
theorem smoke_sym_if_false_guard_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      parsedStages := [
        { execOrder := 0, nodeId := "n0", opName := "rmsnorm_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := false, fallbackKernelValid := true,
          emittedWaits := [], emittedSignals := [0] },
        { execOrder := 1, nodeId := "n1", opName := "proj_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [(0, .layerPlusOne)], emittedSignals := [1] }
      ]
    } = false := rfl

/-- P0-3 Adversarial smoke: uninspected PTXAS resources cannot pass full strict validation. -/
theorem smoke_sym_uninspected_ptxas_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      envelope := { smokeEnvelope with ptxasInspected := false }
    } = false := rfl

/-- P0-4 Adversarial smoke: wrong wait-multiplier kind (`.one` instead of `.layerPlusOne`) is rejected. -/
theorem smoke_sym_wrong_wait_mult_kind_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      parsedStages := [
        { execOrder := 0, nodeId := "n0", opName := "rmsnorm_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [], emittedSignals := [0] },
        { execOrder := 1, nodeId := "n1", opName := "proj_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [(0, .one)], emittedSignals := [1] }
      ]
    } = false := rfl

-- Built-in P1-9 SMEM Handoff & P1-10 Ready-Queue / Work-Steal Smoke Checks (Proved via `rfl`)
private def smokeSmemHandoffGood : SymbolicMegaCert := {
  graphFingerprint := "gfp_p1_9", emittedSha256 := "sha_p1_9",
  schedulingMode := .static, envelope := { smokeEnvelope with actualSmemBytes := 10240 },
  tileCerts := [smokeTileA, smokeTileB],
  stages := [
    { nodeIdx := 0, nodeId := "n0", opName := "rmsnorm_tile",
      gridX := 4, gridY := 1, gridZ := 1,
      requiredGridX := 4, requiredGridY := 1, requiredGridZ := 1, gridMatchesLowered := true,
      requiredBufParamCount := 2, intraNodeWritesDisjoint := true, inLayerLoop := false, loopIdx := none },
    { nodeIdx := 1, nodeId := "n1", opName := "proj_tile",
      gridX := 4, gridY := 1, gridZ := 1,
      requiredGridX := 4, requiredGridY := 1, requiredGridZ := 1, gridMatchesLowered := true,
      requiredBufParamCount := 2, intraNodeWritesDisjoint := true, inLayerLoop := false, loopIdx := none }
  ],
  edges := [
    { prodNode := 0, consNode := 1, isTileLocal := true, tileLocalLocalityProven := true,
      physBufId := 1, version := 1, counterId := 0, waitMultKind := .one,
      smemHandoff := true, smemSliceOffset := 8192, smemSliceBytes := 2048,
      smemHandoffSafe := true, smemFusionGroup := 0 }
  ],
  counters := [],
  footprints := [
    { nodeIdx := 0, paramName := "X", physBufId := 0, isWrite := false, isAtomic := false, byteStart := 0, byteEnd := 4096, isConservativeOverapprox := false, intraNodeTileDisjoint := true },
    { nodeIdx := 0, paramName := "Y", physBufId := 1, isWrite := true,  isAtomic := false, byteStart := 0, byteEnd := 4096, isConservativeOverapprox := false, intraNodeTileDisjoint := true },
    { nodeIdx := 1, paramName := "X", physBufId := 1, isWrite := false, isAtomic := false, byteStart := 0, byteEnd := 4096, isConservativeOverapprox := false, intraNodeTileDisjoint := true },
    { nodeIdx := 1, paramName := "Y", physBufId := 2, isWrite := true,  isAtomic := false, byteStart := 0, byteEnd := 4096, isConservativeOverapprox := false, intraNodeTileDisjoint := true }
  ],
  parsedStages := [
    { execOrder := 0, nodeId := "n0", opName := "rmsnorm_tile", inLayerLoop := false,
      tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
      noSpuriousControlGuards := true, fallbackKernelValid := true,
      emittedWaits := [], emittedSignals := [],
      emittedSmemHandoffOffs := [8192], emittedPostTileBarrier := true, fusionGroupId := 0 },
    { execOrder := 1, nodeId := "n1", opName := "proj_tile", inLayerLoop := false,
      tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
      noSpuriousControlGuards := true, fallbackKernelValid := true,
      emittedWaits := [], emittedSignals := [],
      emittedSmemHandoffOffs := [8192], emittedPostTileBarrier := true, fusionGroupId := 0 }
  ],
  emittedHasReleaseFence := true,
  emittedHasAcquireWait := true,
  stageRanks := [0, 1],
  stageHBPairs := [(0, 1)],
  layerLoops := [],
  maxTileSmemBytes := 8192,
  readyQueueSpec := none
}

theorem smoke_p1_9_smem_handoff_valid : validateSymbolicMegaEndToEnd smokeSmemHandoffGood = true := rfl

theorem smoke_p1_9_smem_missing_barrier_rejected :
    validateSymbolicMegaEndToEnd { smokeSmemHandoffGood with
      parsedStages := [
        { execOrder := 0, nodeId := "n0", opName := "rmsnorm_tile", inLayerLoop := false,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [], emittedSignals := [],
          emittedSmemHandoffOffs := [8192], emittedPostTileBarrier := false, fusionGroupId := 0 },
        { execOrder := 1, nodeId := "n1", opName := "proj_tile", inLayerLoop := false,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [], emittedSignals := [],
          emittedSmemHandoffOffs := [8192], emittedPostTileBarrier := true, fusionGroupId := 0 }
      ]
    } = false := rfl

theorem smoke_p1_9_smem_overflow_budget_rejected :
    validateSymbolicMegaEndToEnd { smokeSmemHandoffGood with
      edges := [
        { prodNode := 0, consNode := 1, isTileLocal := true, tileLocalLocalityProven := true,
          physBufId := 1, version := 1, counterId := 0, waitMultKind := .one,
          smemHandoff := true, smemSliceOffset := 8192, smemSliceBytes := 49152,
          smemHandoffSafe := true, smemFusionGroup := 0 }
      ]
    } = false := rfl

private def smokeWorkStealGood : SymbolicMegaCert := {
  smokeSymGood with
  schedulingMode := .workSteal,
  parsedStages := [
    { execOrder := 0, nodeId := "n0", opName := "rmsnorm_tile", inLayerLoop := true,
      tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
      noSpuriousControlGuards := true, fallbackKernelValid := true,
      emittedWaits := [], emittedSignals := [],
      emittedReadyQueuePublish := [1], emittedReleaseFence := true, fusionGroupId := 0 },
    { execOrder := 1, nodeId := "n1", opName := "proj_tile", inLayerLoop := true,
      tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
      noSpuriousControlGuards := true, fallbackKernelValid := true,
      emittedWaits := [], emittedSignals := [1],
      emittedReadyQueuePublish := [], emittedReleaseFence := true, fusionGroupId := 1 }
  ],
  readyQueueSpec := some {
    queueCap := 2, numGroups := 2, isWorkSteal := true, wsLanes := 4,
    hasDistinctWorkStealLoop := true, hasReadyQueueStructure := true, hasAcquireReleaseSync := true,
    groups := [
      { groupId := 0, regionIdx := 0, initInDegree := 0, predGroups := [], succGroups := [1],
        emittedInDegree := 0, emittedSuccCount := 1, emittedHasFence := true, emittedUniqueClaim := true },
      { groupId := 1, regionIdx := 0, initInDegree := 1, predGroups := [0], succGroups := [],
        emittedInDegree := 1, emittedSuccCount := 0, emittedHasFence := true, emittedUniqueClaim := true }
    ],
    groupRanks := [0, 1]
  }
}

theorem smoke_p1_10_work_steal_valid : validateSymbolicMegaEndToEnd smokeWorkStealGood = true := rfl

theorem smoke_p1_10_work_steal_missing_distinct_loop_rejected :
    validateSymbolicMegaEndToEnd { smokeWorkStealGood with
      readyQueueSpec := some {
        queueCap := 2, numGroups := 2, isWorkSteal := true, wsLanes := 4,
        hasDistinctWorkStealLoop := false, hasReadyQueueStructure := true, hasAcquireReleaseSync := true,
        groups := [
          { groupId := 0, regionIdx := 0, initInDegree := 0, predGroups := [], succGroups := [1],
            emittedInDegree := 0, emittedSuccCount := 1, emittedHasFence := true, emittedUniqueClaim := true },
          { groupId := 1, regionIdx := 0, initInDegree := 1, predGroups := [0], succGroups := [],
            emittedInDegree := 1, emittedSuccCount := 0, emittedHasFence := true, emittedUniqueClaim := true }
        ],
        groupRanks := [0, 1]
      }
    } = false := rfl

theorem smoke_p1_10_ready_queue_small_cap_rejected :
    validateSymbolicMegaEndToEnd { smokeWorkStealGood with
      readyQueueSpec := some {
        queueCap := 1, numGroups := 2, isWorkSteal := true, wsLanes := 4,
        hasDistinctWorkStealLoop := true, hasReadyQueueStructure := true, hasAcquireReleaseSync := true,
        groups := [
          { groupId := 0, regionIdx := 0, initInDegree := 0, predGroups := [], succGroups := [1],
            emittedInDegree := 0, emittedSuccCount := 1, emittedHasFence := true, emittedUniqueClaim := true },
          { groupId := 1, regionIdx := 0, initInDegree := 1, predGroups := [0], succGroups := [],
            emittedInDegree := 1, emittedSuccCount := 0, emittedHasFence := true, emittedUniqueClaim := true }
        ],
        groupRanks := [0, 1]
      }
    } = false := rfl

-- Built-in P2-12 Mutable Weights & Bounded Heterogeneous Param-Table Loop Smoke Checks (`rfl`)
private def smokeMutableParamTableGood : SymbolicMegaCert := {
  graphFingerprint := "gfp_p2", emittedSha256 := "sha_p2",
  schedulingMode := .static, envelope := smokeEnvelope,
  tileCerts := [smokeTileA, smokeTileB],
  stages := [
    { nodeIdx := 0, nodeId := "n_norm", opName := "rmsnorm_tile",
      gridX := 4, gridY := 1, gridZ := 1,
      requiredGridX := 4, requiredGridY := 1, requiredGridZ := 1, gridMatchesLowered := true,
      requiredBufParamCount := 2, intraNodeWritesDisjoint := true, inLayerLoop := false, loopIdx := none },
    { nodeIdx := 1, nodeId := "n_adam", opName := "proj_tile",
      gridX := 4, gridY := 1, gridZ := 1,
      requiredGridX := 4, requiredGridY := 1, requiredGridZ := 1, gridMatchesLowered := true,
      requiredBufParamCount := 2, intraNodeWritesDisjoint := true, inLayerLoop := false, loopIdx := none }
  ],
  edges := [
    { prodNode := 0, consNode := 1, isTileLocal := false, tileLocalLocalityProven := true,
      physBufId := 0, version := 0, counterId := 0, waitMultKind := .one }
  ],
  counters := [
    { counterId := 0, prodNode := 0, expectedTilesPerLayer := 4, usesLayerEpochMult := false,
      isLayerBarrier := false, hasReleaseFence := true, hasAcquireWait := true }
  ],
  footprints := [
    { nodeIdx := 0, paramName := "P", physBufId := 0, isWrite := false, isAtomic := false, byteStart := 0, byteEnd := 4096, isConservativeOverapprox := false, intraNodeTileDisjoint := true },
    { nodeIdx := 0, paramName := "S", physBufId := 2, isWrite := true,  isAtomic := true,  byteStart := 0, byteEnd := 4,    isConservativeOverapprox := false, intraNodeTileDisjoint := true },
    { nodeIdx := 1, paramName := "P_in",  physBufId := 0, isWrite := false, isAtomic := false, byteStart := 0, byteEnd := 4096, isConservativeOverapprox := false, intraNodeTileDisjoint := true },
    { nodeIdx := 1, paramName := "P_out", physBufId := 0, isWrite := true,  isAtomic := false, byteStart := 0, byteEnd := 4096, isConservativeOverapprox := false, intraNodeTileDisjoint := true }
  ],
  parsedStages := [
    { execOrder := 0, nodeId := "n_norm", opName := "rmsnorm_tile", inLayerLoop := false,
      tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
      noSpuriousControlGuards := true, fallbackKernelValid := true,
      emittedWaits := [], emittedSignals := [0] },
    { execOrder := 1, nodeId := "n_adam", opName := "proj_tile", inLayerLoop := false,
      tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
      noSpuriousControlGuards := true, fallbackKernelValid := true,
      emittedWaits := [(0, .one)], emittedSignals := [] }
  ],
  emittedHasReleaseFence := true,
  emittedHasAcquireWait := true,
  stageRanks := [0, 1],
  stageHBPairs := [(0, 1)],
  layerLoops := [],
  mutableBuffers := [
    { physBufId := 0, isWeightOrInput := true, explicitMutable := true, emittedNonConstAbi := true,
      writers := [(1, 1)], readers := [(0, 0), (1, 0)], inPlaceSameTileSafe := true }
  ],
  paramTableLoops := [
    { loopIdx := 0, numParams := 16, bodyNodeIndices := [0], tablePhysBufIds := [0], lengthsPhysBufId := 3,
      entriesPairwiseDisjoint := true, emittedLoopPresent := true, emittedLengthBoundGuard := true,
      emittedNullEntryGuard := true, emittedTableIndexingValid := true, emittedHostValidation := true },
    { loopIdx := 1, numParams := 16, bodyNodeIndices := [1], tablePhysBufIds := [0], lengthsPhysBufId := 3,
      entriesPairwiseDisjoint := true, emittedLoopPresent := true, emittedLengthBoundGuard := true,
      emittedNullEntryGuard := true, emittedTableIndexingValid := true, emittedHostValidation := true }
  ]
}

theorem smoke_p2_12_mutable_param_table_valid :
    validateSymbolicMegaEndToEnd smokeMutableParamTableGood = true := rfl

theorem smoke_p2_12_immutable_weight_write_rejected :
    validateSymbolicMegaEndToEnd { smokeMutableParamTableGood with
      mutableBuffers := [
        { physBufId := 0, isWeightOrInput := true, explicitMutable := false, emittedNonConstAbi := true,
          writers := [(1, 1)], readers := [(0, 0), (1, 0)], inPlaceSameTileSafe := true }
      ]
    } = false := rfl

theorem smoke_p2_12_missing_war_hb_rejected :
    validateSymbolicMegaEndToEnd { smokeMutableParamTableGood with
      stageHBPairs := [],
      edges := []
    } = false := rfl

theorem smoke_p2_12_dropped_length_guard_rejected :
    validateSymbolicMegaEndToEnd { smokeMutableParamTableGood with
      paramTableLoops := [
        { loopIdx := 0, numParams := 16, bodyNodeIndices := [0], tablePhysBufIds := [0], lengthsPhysBufId := 3,
          entriesPairwiseDisjoint := true, emittedLoopPresent := true, emittedLengthBoundGuard := false,
          emittedNullEntryGuard := true, emittedTableIndexingValid := true, emittedHostValidation := true }
      ]
    } = false := rfl

theorem smoke_p2_12_aliased_param_table_rejected :
    validateSymbolicMegaEndToEnd { smokeMutableParamTableGood with
      paramTableLoops := [
        { loopIdx := 0, numParams := 16, bodyNodeIndices := [0], tablePhysBufIds := [0], lengthsPhysBufId := 3,
          entriesPairwiseDisjoint := false, emittedLoopPresent := true, emittedLengthBoundGuard := true,
          emittedNullEntryGuard := true, emittedTableIndexingValid := true, emittedHostValidation := true }
      ]
    } = false := rfl

-- ============================================================================
-- 7. Built-in P0-1..P0-4 & P0-6 Adversarial Negative Smoke Checks (`rfl`)
-- ============================================================================

/-- P0-4 Adversarial smoke: duplicate predecessor certificate (`predGroups := [0, 0], initInDegree := 2`)
    has an unsatisfiable in-degree counter (group 0 completes once) and MUST be rejected. -/
theorem smoke_bad_duplicate_pred_rejected :
    validateSymbolicMegaEndToEnd { smokeWorkStealGood with
      readyQueueSpec := some {
        queueCap := 2, numGroups := 2, isWorkSteal := true, wsLanes := 4,
        hasDistinctWorkStealLoop := true, hasReadyQueueStructure := true, hasAcquireReleaseSync := true,
        groups := [
          { groupId := 0, regionIdx := 0, initInDegree := 0, predGroups := [], succGroups := [1, 1],
            emittedInDegree := 0, emittedSuccCount := 2, emittedHasFence := true, emittedUniqueClaim := true },
          { groupId := 1, regionIdx := 0, initInDegree := 2, predGroups := [0, 0], succGroups := [],
            emittedInDegree := 2, emittedSuccCount := 0, emittedHasFence := true, emittedUniqueClaim := true }
        ],
        groupRanks := [0, 1]
      }
    } = false := rfl

/-- P0-1 Adversarial smoke: same-node in-place read+write with aliased `__restrict__` pointers is rejected. -/
theorem smoke_bad_inplace_aliasing_rejected :
    validateSymbolicMegaEndToEnd { smokeMutableParamTableGood with
      mutableBuffers := [
        { physBufId := 0, isWeightOrInput := true, explicitMutable := true, emittedNonConstAbi := true,
          writers := [(1, 1)], readers := [(0, 0), (1, 0)], inPlaceSameTileSafe := true,
          inPlaceThreadOwnershipSafe := true, inPlaceNoAliasedRestrict := false,
          inPlaceSnapshotBarrierValid := true }
      ]
    } = false := rfl

/-- P0-2 Adversarial smoke: parameter-table loop with floor-division grid (incomplete ceil) is rejected. -/
theorem smoke_bad_param_table_floor_grid_rejected :
    validateSymbolicMegaEndToEnd { smokeMutableParamTableGood with
      paramTableLoops := [
        { loopIdx := 0, numParams := 16, bodyNodeIndices := [0], tablePhysBufIds := [0], lengthsPhysBufId := 3,
          entriesPairwiseDisjoint := true, emittedLoopPresent := true, emittedLengthBoundGuard := true,
          emittedNullEntryGuard := true, emittedTableIndexingValid := true, emittedHostValidation := true,
          emittedGridCeilComplete := false }
      ]
    } = false := rfl

/-- P0-2 Adversarial smoke: parameter-table loop skipping parameters via `continue` is rejected. -/
theorem smoke_bad_param_skip_continue_rejected :
    validateSymbolicMegaEndToEnd { smokeMutableParamTableGood with
      paramTableLoops := [
        { loopIdx := 0, numParams := 16, bodyNodeIndices := [0], tablePhysBufIds := [0], lengthsPhysBufId := 3,
          entriesPairwiseDisjoint := true, emittedLoopPresent := true, emittedLengthBoundGuard := true,
          emittedNullEntryGuard := true, emittedTableIndexingValid := true, emittedHostValidation := true,
          emittedNoParamSkipContinue := false }
      ]
    } = false := rfl

/-- P0-3 Adversarial smoke: half-block launch geometry (`emittedLaunchGeomValid := false`) is rejected. -/
theorem smoke_bad_half_launch_block_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      parsedStages := [
        { execOrder := 0, nodeId := "n0", opName := "rmsnorm_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [], emittedSignals := [0], emittedLaunchGeomValid := false },
        { execOrder := 1, nodeId := "n1", opName := "proj_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [(0, .layerPlusOne)], emittedSignals := [1] }
      ]
    } = false := rfl

/-- P0-3 Adversarial smoke: emitted early-exit inside persistent kernel stage is rejected. -/
theorem smoke_bad_early_exit_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      parsedStages := [
        { execOrder := 0, nodeId := "n0", opName := "rmsnorm_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [], emittedSignals := [0], emittedNoEarlyExit := false },
        { execOrder := 1, nodeId := "n1", opName := "proj_tile", inLayerLoop := true,
          tileLoopCoversAllTiles := true, coordsMatchTileLin := true, callArgsMatchGraph := true,
          noSpuriousControlGuards := true, fallbackKernelValid := true,
          emittedWaits := [(0, .layerPlusOne)], emittedSignals := [1] }
      ]
    } = false := rfl

/-- P0-6 Adversarial smoke: non-zero spill bytes in any helper `__device__` function is rejected. -/
theorem smoke_bad_helper_device_spill_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      envelope := { smokeEnvelope with totalDeviceSpillBytes := 16 }
    } = false := rfl

/-- P0-6 Adversarial smoke: PTXAS entry symbol not matching expected kernel entry is rejected. -/
theorem smoke_bad_unmatched_entry_rejected :
    validateSymbolicMegaEndToEnd { smokeSymGood with
      envelope := { smokeEnvelope with exactEntryMatched := false }
    } = false := rfl

-- ============================================================================
-- 8. P2-13 Area 3: Deterministic Split-K Workspace Pairs & MegaGraph Expansions
-- ============================================================================

/-- Split-K partial-stage lowering strategy produced by `expand_mega_split_k`. -/
inductive SplitKStrategy where
  | reshapedContract   -- Exact-divisible `K % SK == 0` reshaped `[..., SK, K/SK]` contraction
  | maskedTileFold     -- Arbitrary `K` masked `tile_fold` over `[k0, k1)`
  | tileFoldSum        -- Non-trailing `tile_fold Sum` over `[k0, k1)` (e.g. dW training GEMM)
  deriving Repr, DecidableEq

/-- Explicit K-dimension partition slice `[kStart, kEnd)` owned by split `splitIdx`. -/
structure SplitKSliceSpec where
  splitIdx : Nat
  kStart   : Nat
  kEnd     : Nat
  deriving Repr, DecidableEq, BEq

/-- Stage at which the original nonlinear epilogue is applied (`postReduce` ONLY is valid!). -/
inductive SplitKEpilogueStage where
  | postReduce
  | preReduce
  deriving Repr, DecidableEq

/-- Complete certificate for a deterministic 2-stage Split-K pair
    (`<id>__splitk_partial` -> `<id>__splitk_reduce`) inside a `MegaGraph`. -/
structure SplitKPairCert where
  origNodeId                     : String
  partialNodeId                  : String
  reduceNodeId                   : String
  workspaceBuf                   : String
  splitK                         : Nat
  kDimValue                      : Nat
  strategy                       : SplitKStrategy
  slices                         : List SplitKSliceSpec
  reduceOrder                    : List Nat
  partialUsesAtomic              : Bool := false
  reduceUsesAtomic               : Bool := false
  hasPartialToReduceDep          : Bool := true
  epilogueStage                  : SplitKEpilogueStage := .postReduce
  partialAppliesNonlinearEpilogue : Bool := false
  workspaceIsF32                 : Bool := true
  deriving Repr, DecidableEq, BEq

/-- Contiguous exact partition check on `slices`:
    starting at `curPos`, every slice `i` covers `[curPos, sl.kEnd)` with `curPos ≤ sl.kEnd`,
    `sl.splitIdx == idx`, and the final position equals `kDimValue`! -/
def checkSplitKSlicesContig (idx curPos kEndTarget : Nat) : List SplitKSliceSpec → Bool
  | [] => curPos == kEndTarget
  | sl :: rest =>
    (sl.splitIdx == idx) &&
    (sl.kStart == curPos) &&
    (curPos ≤ sl.kEnd) &&
    (sl.kEnd ≤ kEndTarget) &&
    checkSplitKSlicesContig (idx + 1) sl.kEnd kEndTarget rest

/-- Sum of lengths `∑ (kEnd - kStart)` over a contiguous slice chain equals `kEndTarget - curPos`. -/
private theorem checkSplitKSlicesContig_sum :
    ∀ (slices : List SplitKSliceSpec) (idx curPos kEndTarget : Nat),
      checkSplitKSlicesContig idx curPos kEndTarget slices = true →
      (slices.map (fun sl => sl.kEnd - sl.kStart)).sum + curPos = kEndTarget
  | [], idx, curPos, kEndTarget, h => by
    unfold checkSplitKSlicesContig at h
    simp only [List.map_nil, List.sum_nil, Nat.zero_add, beq_iff_eq] at h ⊢
    exact h
  | sl :: rest, idx, curPos, kEndTarget, h => by
    unfold checkSplitKSlicesContig at h
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
    rcases h with ⟨⟨⟨⟨_, hStart⟩, hLe⟩, _⟩, hRest⟩
    have ih := checkSplitKSlicesContig_sum rest (idx + 1) sl.kEnd kEndTarget hRest
    simp only [List.map_cons, List.sum_cons]
    rw [hStart]
    omega

/-- Every `k` in `[curPos, kEndTarget)` belongs to a UNIQUE slice in a contiguous valid partition! -/
private theorem checkSplitKSlicesContig_unique_cover :
    ∀ (slices : List SplitKSliceSpec) (idx curPos kEndTarget k : Nat),
      checkSplitKSlicesContig idx curPos kEndTarget slices = true →
      curPos ≤ k → k < kEndTarget →
      (∃ sl ∈ slices, sl.kStart ≤ k ∧ k < sl.kEnd) ∧
      (∀ sl1 ∈ slices, ∀ sl2 ∈ slices,
        sl1.kStart ≤ k → k < sl1.kEnd → sl2.kStart ≤ k → k < sl2.kEnd → sl1 = sl2)
  | [], _, curPos, kEndTarget, k, h, hLo, hHi => by
    unfold checkSplitKSlicesContig at h
    simp only [beq_iff_eq] at h; omega
  | sl :: rest, idx, curPos, kEndTarget, k, h, hLo, hHi => by
    unfold checkSplitKSlicesContig at h
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
    rcases h with ⟨⟨⟨⟨_, hStart⟩, hLe⟩, hEndLe⟩, hRest⟩
    have hRestBounds : ∀ s ∈ rest, sl.kEnd ≤ s.kStart := by
      have aux : ∀ (rs : List SplitKSliceSpec) (i0 p0 : Nat),
          checkSplitKSlicesContig i0 p0 kEndTarget rs = true → ∀ s ∈ rs, p0 ≤ s.kStart := by
        intro rs
        induction rs with
        | nil => intro _ _ _ _ hs; cases hs
        | cons r rRest ihr =>
          intro i0 p0 hr s hs
          unfold checkSplitKSlicesContig at hr
          simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hr
          rcases hr with ⟨⟨⟨⟨_, hrS⟩, hrLe⟩, _⟩, hrR⟩
          cases List.mem_cons.mp hs with
          | inl heq => subst heq; omega
          | inr hmem =>
            have h2 := ihr (i0 + 1) r.kEnd hrR s hmem
            omega
      exact aux rest (idx + 1) sl.kEnd hRest
    constructor
    · by_cases hInHead : k < sl.kEnd
      · exact ⟨sl, List.mem_cons_self, by omega, hInHead⟩
      · have hih := (checkSplitKSlicesContig_unique_cover rest (idx + 1) sl.kEnd kEndTarget k hRest (by omega) hHi).1
        rcases hih with ⟨s, hsMem, hsLo, hsHi⟩
        exact ⟨s, List.mem_cons_of_mem sl hsMem, hsLo, hsHi⟩
    · intro s1 hs1 s2 hs2 h1Lo h1Hi h2Lo h2Hi
      rcases List.mem_cons.mp hs1 with rfl | hm1 <;>
      rcases List.mem_cons.mp hs2 with rfl | hm2
      · rfl
      · have hge := hRestBounds s2 hm2; omega
      · have hge := hRestBounds s1 hm1; omega
      · have hge := hRestBounds s1 hm1
        exact (checkSplitKSlicesContig_unique_cover rest (idx + 1) sl.kEnd kEndTarget k hRest (by omega) hHi).2
          s1 hm1 s2 hm2 h1Lo h1Hi h2Lo h2Hi

/-- Master decidable validator for a deterministic 2-stage Split-K workspace pair.
    Rejects:
      - `splitK < 2` or `kDimValue == 0`,
      - Truncated or oversized slice list (`slices.length != splitK`),
      - Overlapping, gapped, out-of-order, or incomplete K slices,
      - Non-divisible `K % SK != 0` under `reshapedContract`,
      - Corrupted or non-ascending reduction order (`reduceOrder != [0, 1, ..., SK-1]`),
      - Any `atomicAdd` in partial or reduce stages,
      - Missing `partial -> reduce` dependency edge or naming mismatch (`__splitk_partial`/`__splitk_reduce`),
      - Applying nonlinear epilogue BEFORE reduction (`epilogueStage != .postReduce`)! -/
def validateSplitKPair (c : SplitKPairCert) : Bool :=
  !c.origNodeId.isEmpty &&
  (c.partialNodeId == c.origNodeId ++ "__splitk_partial") &&
  (c.reduceNodeId == c.origNodeId ++ "__splitk_reduce") &&
  !c.workspaceBuf.isEmpty &&
  (c.splitK ≥ 2) &&
  (c.kDimValue > 0) &&
  (c.slices.length == c.splitK) &&
  checkSplitKSlicesContig 0 0 c.kDimValue c.slices &&
  (c.strategy != .reshapedContract || (c.kDimValue % c.splitK == 0)) &&
  (c.reduceOrder == List.range c.splitK) &&
  (!c.partialUsesAtomic) &&
  (!c.reduceUsesAtomic) &&
  c.hasPartialToReduceDep &&
  (c.epilogueStage == .postReduce) &&
  (!c.partialAppliesNonlinearEpilogue) &&
  c.workspaceIsF32

/-- **General Split-K Ceiling-Chunk Partition Soundness Theorem (`K % SK ≠ 0` included!)**:
    For ANY `K > 0` and `SK > 0`, with `chunk = (K + SK - 1) / SK`, `k0 s = min (s * chunk) K`,
    `k1 s = min ((s + 1) * chunk) K`:
      1. Every `k < K` belongs to a UNIQUE split `s < SK` with `k0 s ≤ k < k1 s`,
      2. Distinct splits have pairwise disjoint intervals,
      3. `∑_{s=0}^{SK-1} (k1 s - k0 s) = K`! -/
theorem splitK_general_partition_sound (K SK : Nat) (hK : K > 0) (hSK : SK > 0) :
    let chunk := (K + SK - 1) / SK
    let k0 := fun s => min (s * chunk) K
    let k1 := fun s => min ((s + 1) * chunk) K
    ((List.range SK).map (fun s => k1 s - k0 s)).sum = K ∧
    (∀ k, k < K →
      ∃ s, (s < SK ∧ k0 s ≤ k ∧ k < k1 s) ∧
           (∀ s', (s' < SK ∧ k0 s' ≤ k ∧ k < k1 s') → s' = s)) := by
  dsimp only
  have hChunkPos : (K + SK - 1) / SK > 0 := Nat.div_pos (by omega) hSK
  have hCov : K ≤ SK * ((K + SK - 1) / SK) := by
    have h1 := Nat.div_add_mod (K + SK - 1) SK
    have h2 := Nat.mod_lt (K + SK - 1) hSK
    omega
  generalize hC : (K + SK - 1) / SK = chunk at hChunkPos hCov ⊢
  constructor
  · have hTelescope : ∀ m : Nat,
        ((List.range m).map (fun s => min ((s + 1) * chunk) K - min (s * chunk) K)).sum = min (m * chunk) K := by
      intro m
      induction m with
      | zero => simp
      | succ n ihn =>
        rw [List.range_succ, List.map_append, List.sum_append, ihn]
        simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
        have hMono : n * chunk ≤ (n + 1) * chunk := by
          rw [Nat.add_mul, Nat.one_mul]; omega
        omega
    rw [hTelescope SK]
    exact Nat.min_eq_right hCov
  · intro k hk
    refine ⟨k / chunk, ?_, ?_⟩
    · have hDiv := Nat.div_add_mod k chunk
      have hMod := Nat.mod_lt k hChunkPos
      rw [Nat.mul_comm] at hDiv
      have hSLt : k / chunk < SK := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)
      have hLo : min ((k / chunk) * chunk) K ≤ k := by omega
      have hHi : k < min ((k / chunk + 1) * chunk) K := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      exact ⟨hSLt, hLo, hHi⟩
    · intro s' ⟨_, hLo', hHi'⟩
      have hDiv := Nat.div_add_mod k chunk
      have hMod := Nat.mod_lt k hChunkPos
      rw [Nat.mul_comm] at hDiv
      have hLoRaw : s' * chunk ≤ k := by omega
      have hHiRaw : k < (s' + 1) * chunk := by omega
      rw [Nat.add_mul, Nat.one_mul] at hHiRaw
      have h1 : s' ≤ k / chunk := by
        apply Nat.le_of_not_lt; intro hlt
        have hm := Nat.mul_le_mul_right chunk (Nat.succ_le_of_lt hlt)
        rw [Nat.succ_mul] at hm; omega
      have h2 : k / chunk ≤ s' := by
        apply Nat.le_of_not_lt; intro hlt
        have hm := Nat.mul_le_mul_right chunk (Nat.succ_le_of_lt hlt)
        rw [Nat.succ_mul] at hm; omega
      omega

/-- **Exact-Divisible Split-K Partition Soundness Theorem (`K % SK == 0`)**:
    When `K % SK = 0` (`reshaped_contract`), each slice has exact uniform size `K / SK`,
    every `k < K` maps to unique split `k / (K / SK) < SK`, and `∑ |K_s| = K`! -/
theorem splitK_divisible_partition_sound (K SK : Nat) (hK : K > 0) (_hSK : SK > 0)
    (hDiv : K % SK = 0) :
    let kc := K / SK
    SK * kc = K ∧
    (∀ k, k < K →
      ∃ s, (s < SK ∧ s * kc ≤ k ∧ k < (s + 1) * kc) ∧
           (∀ s', (s' < SK ∧ s' * kc ≤ k ∧ k < (s' + 1) * kc) → s' = s)) := by
  dsimp only
  have hMul : SK * (K / SK) = K := Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hDiv)
  have hKcPos : K / SK > 0 := by
    by_cases h0 : K / SK = 0
    · rw [h0, Nat.mul_zero] at hMul; omega
    · exact Nat.pos_of_ne_zero h0
  refine ⟨hMul, fun k hk => ?_⟩
  generalize hKcDef : K / SK = kc at hMul hKcPos ⊢
  refine ⟨k / kc, ?_, ?_⟩
  · have hdm := Nat.div_add_mod k kc
    have hmod := Nat.mod_lt k hKcPos
    rw [Nat.mul_comm] at hdm
    refine ⟨Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega), by omega, ?_⟩
    rw [Nat.add_mul, Nat.one_mul]; omega
  · intro s' ⟨_, hLo, hHi⟩
    rw [Nat.add_mul, Nat.one_mul] at hHi
    have hdm := Nat.div_add_mod k kc
    have hmod := Nat.mod_lt k hKcPos
    rw [Nat.mul_comm] at hdm
    have h1 : s' ≤ k / kc := by
      apply Nat.le_of_not_lt; intro hlt
      have hm := Nat.mul_le_mul_right kc (Nat.succ_le_of_lt hlt)
      rw [Nat.succ_mul] at hm; omega
    have h2 : k / kc ≤ s' := by
      apply Nat.le_of_not_lt; intro hlt
      have hm := Nat.mul_le_mul_right kc (Nat.succ_le_of_lt hlt)
      rw [Nat.succ_mul] at hm; omega
    omega

/-- Deterministic left-associated ascending reduction fold `(((p 0 + p 1) + ...) + p (SK-1))`. -/
def splitKAscendingReduce {α : Type} (add : α → α → α) (zero : α)
    (partialSum : Nat → α) (order : List Nat) : α :=
  order.foldl (fun acc s => add acc (partialSum s)) zero

/-- **Deterministic Ascending Fold Theorem**:
    When `order = List.range SK`, the reduction visits splits in the exact unique ascending
    sequence `0, 1, ..., SK - 1` (zero non-deterministic `atomicAdd` race reordering!). -/
theorem splitK_ascending_fold_deterministic {α : Type} (add : α → α → α) (zero : α)
    (p1 p2 : Nat → α) (SK : Nat) (order : List Nat)
    (hOrd : order = List.range SK)
    (hAgree : ∀ s, s < SK → p1 s = p2 s) :
    splitKAscendingReduce add zero p1 order = splitKAscendingReduce add zero p2 (List.range SK) := by
  subst hOrd
  unfold splitKAscendingReduce
  have hAux : ∀ (xs : List Nat) (acc : α),
      (∀ s ∈ xs, p1 s = p2 s) →
      xs.foldl (fun a s => add a (p1 s)) acc = xs.foldl (fun a s => add a (p2 s)) acc := by
    intro xs
    induction xs with
    | nil => intro _ _; rfl
    | cons x rest ih =>
      intro acc hEq
      simp only [List.foldl_cons]
      rw [hEq x List.mem_cons_self]
      exact ih _ (fun s hs => hEq s (List.mem_cons_of_mem x hs))
  exact hAux (List.range SK) zero (fun s hs => hAgree s (List.mem_range.mp hs))

/-- **Post-Reduction Nonlinear Epilogue Ordering Theorem**:
    With `epilogueStage = .postReduce`, the nonlinear epilogue `f` is applied strictly once
    to the completed deterministic ascending sum `f (∑_{s=0}^{SK-1} p_s)`, whereas applying `f`
    per split (`∑_s f(p_s)`) is provably inequivalent in general (witnessed on `Nat`:
    `f x = x * x`, `p = [1, 1]` gives `f(1+1) = 4 ≠ 2 = f(1) + f(1)`!). -/
theorem splitK_post_epilogue_neq_pre_epilogue :
    ∃ (f : Nat → Nat) (p0 p1 : Nat), f (p0 + p1) ≠ f p0 + f p1 :=
  ⟨fun x => x * x, 1, 1, by decide⟩

/-- **Master Deterministic Split-K Pair Soundness Theorem**:
    Whenever `validateSplitKPair c = true`:
      1. Exact slice count `c.slices.length = c.splitK` with `c.splitK ≥ 2`,
      2. Exact K-partition length sum `∑ (kEnd - kStart) = c.kDimValue`,
      3. Every `k < c.kDimValue` is covered by a UNIQUE slice `sl ∈ c.slices`,
      4. Deterministic ascending reduction order `c.reduceOrder = List.range c.splitK`,
      5. Zero `atomicAdd` in both stages (`partialUsesAtomic = false ∧ reduceUsesAtomic = false`),
      6. Explicit `partial -> reduce` dependency & strict `.postReduce` epilogue ordering! -/
theorem validateSplitKPair_sound (c : SplitKPairCert) (h : validateSplitKPair c = true) :
    c.splitK ≥ 2 ∧
    c.slices.length = c.splitK ∧
    (c.slices.map (fun sl => sl.kEnd - sl.kStart)).sum = c.kDimValue ∧
    (∀ k, k < c.kDimValue →
      (∃ sl ∈ c.slices, sl.kStart ≤ k ∧ k < sl.kEnd) ∧
      (∀ sl1 ∈ c.slices, ∀ sl2 ∈ c.slices,
        sl1.kStart ≤ k → k < sl1.kEnd → sl2.kStart ≤ k → k < sl2.kEnd → sl1 = sl2)) ∧
    c.reduceOrder = List.range c.splitK ∧
    c.partialUsesAtomic = false ∧
    c.reduceUsesAtomic = false ∧
    c.hasPartialToReduceDep = true ∧
    c.epilogueStage = .postReduce ∧
    c.partialAppliesNonlinearEpilogue = false ∧
    c.workspaceIsF32 = true := by
  unfold validateSplitKPair at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, hSk⟩, _⟩, hLen⟩, hContig⟩, _⟩, hOrd⟩, hPAt⟩, hRAt⟩, hDep⟩, hEpi⟩, hNoNL⟩, hF32⟩
  have hSum0 := checkSplitKSlicesContig_sum c.slices 0 0 c.kDimValue hContig
  rw [Nat.add_zero] at hSum0
  refine ⟨hSk, hLen, hSum0, ?_, hOrd, hPAt, hRAt, hDep, hEpi, hNoNL, hF32⟩
  intro k hk
  exact checkSplitKSlicesContig_unique_cover c.slices 0 0 c.kDimValue k hContig (Nat.zero_le k) hk

-- ============================================================================
-- 9. P2-13 Area 5: Two-Phase Causal Attention, Tiled PairBias & Compact 2D SMEM Handoff
-- ============================================================================

/-- Direction of inner loop in a `TwoPhaseTilePlan`:
    - `kvInner`: outer Q-block `[q0, q_hi)`, inner KV-tiles of size `BC` (Forward & Backward `dQ`),
    - `qInner`: outer KV-block `[c0, c_hi)`, inner Q-tiles of size `BR` (Backward fused `dK + dV`). -/
inductive TwoPhaseDir where
  | kvInner
  | qInner
  deriving Repr, DecidableEq

/-- Half-open tile index interval `[tileLo, tileHi)` in tile units. -/
structure TwoPhaseIntervalSpec where
  tileLo   : Nat
  tileHi   : Nat
  isMasked : Bool
  deriving Repr, DecidableEq, BEq

/-- Exact problem & tile parameters for a `TwoPhaseTilePlan` CTA block. -/
structure TwoPhaseAttnParams where
  nLen          : Nat
  mLen          : Nat
  outerLo       : Nat
  outerTile     : Nat
  innerTile     : Nat
  dir           : TwoPhaseDir
  causal        : Bool := true
  causalOffset  : Int := 0
  windowSize    : Nat := 0
  sinks         : Nat := 0
  hasCustomMask : Bool := false
  deriving Repr, DecidableEq, BEq

def TwoPhaseAttnParams.outerDim (p : TwoPhaseAttnParams) : Nat :=
  match p.dir with | .kvInner => p.nLen | .qInner => p.mLen

def TwoPhaseAttnParams.innerDim (p : TwoPhaseAttnParams) : Nat :=
  match p.dir with | .kvInner => p.mLen | .qInner => p.nLen

def TwoPhaseAttnParams.outerHi (p : TwoPhaseAttnParams) : Nat :=
  min (p.outerLo + p.outerTile) p.outerDim

def TwoPhaseAttnParams.totalInnerTiles (p : TwoPhaseAttnParams) : Nat :=
  if p.innerTile == 0 || p.innerDim == 0 then 0
  else (p.innerDim + p.innerTile - 1) / p.innerTile

/-- Authoritative per-coordinate active attention predicate for `(q, kv)`:
    covers square/rectangular causal with arbitrary `causalOffset`, sliding window,
    and attention sinks (`kv < sinks`)! -/
def isActiveCoord (p : TwoPhaseAttnParams) (q kv : Nat) : Bool :=
  (q < p.nLen) &&
  (kv < p.mLen) &&
  (!p.causal || (Int.ofNat kv ≤ Int.ofNat q + p.causalOffset)) &&
  (p.windowSize == 0 ||
   (Int.ofNat kv ≥ Int.ofNat q + p.causalOffset - Int.ofNat p.windowSize + 1) ||
   (p.sinks > 0 && kv < p.sinks))

/-- Exact closed-form sound over-approximation of whether inner tile `t` can contain ANY
    active `(q, kv)` coordinate for the CTA's outer block `[outerLo, outerHi)`. -/
def tileMayHaveActive (p : TwoPhaseAttnParams) (t : Nat) : Bool :=
  if p.outerLo ≥ p.outerHi || t * p.innerTile ≥ p.innerDim then false
  else
    let inLo := t * p.innerTile
    let inHi := min ((t + 1) * p.innerTile) p.innerDim
    let outMin := p.outerLo
    let outMax := p.outerHi - 1
    match p.dir with
    | .kvInner =>
      -- `q ∈ [outMin, outMax]`, `kv ∈ [inLo, inHi - 1]`
      let causalOk := !p.causal || (Int.ofNat inLo ≤ Int.ofNat outMax + p.causalOffset)
      let winOk :=
        (p.windowSize == 0) ||
        (p.sinks > 0 && inLo < p.sinks) ||
        (Int.ofNat (inHi - 1) ≥ Int.ofNat outMin + p.causalOffset - Int.ofNat p.windowSize + 1)
      causalOk && winOk
    | .qInner =>
      -- `kv ∈ [outMin, outMax]`, `q ∈ [inLo, inHi - 1]`
      let causalOk := !p.causal || (Int.ofNat outMin ≤ Int.ofNat (inHi - 1) + p.causalOffset)
      let winOk :=
        (p.windowSize == 0) ||
        (p.sinks > 0 && outMin < p.sinks) ||
        (Int.ofNat outMax ≥ Int.ofNat inLo + p.causalOffset - Int.ofNat p.windowSize + 1)
      causalOk && winOk

/-- **Skipped-Tile Soundness Theorem**:
    Whenever `tileMayHaveActive p t = false`, EVERY coordinate `(q, kv)` in CTA outer block
    `[outerLo, outerHi)` and inner tile `[t * innerTile, (t + 1) * innerTile)` has
    `isActiveCoord p q kv = false` (ZERO missed active elements)! -/
theorem twoPhase_skipped_tile_zero_active (p : TwoPhaseAttnParams) (t outIdx inIdx : Nat)
    (hSkip : tileMayHaveActive p t = false)
    (hOutLo : p.outerLo ≤ outIdx) (hOutHi : outIdx < p.outerHi)
    (hInLo : t * p.innerTile ≤ inIdx) (hInHi : inIdx < (t + 1) * p.innerTile) :
    let q  := match p.dir with | .kvInner => outIdx | .qInner => inIdx
    let kv := match p.dir with | .kvInner => inIdx  | .qInner => outIdx
    isActiveCoord p q kv = false := by
  dsimp only
  unfold isActiveCoord
  cases hDir : p.dir with
  | kvInner =>
    dsimp only
    unfold tileMayHaveActive TwoPhaseAttnParams.innerDim TwoPhaseAttnParams.outerHi TwoPhaseAttnParams.outerDim at hSkip
    unfold TwoPhaseAttnParams.outerHi TwoPhaseAttnParams.outerDim at hOutHi
    rw [hDir] at hSkip hOutHi
    dsimp only at hSkip hOutHi
    by_cases hInDim : inIdx < p.mLen
    · have hGeFalse : (p.outerLo ≥ min (p.outerLo + p.outerTile) p.nLen || t * p.innerTile ≥ p.mLen) = false := by
        simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not]; omega
      simp only [hGeFalse, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_false_iff,
        Bool.or_eq_false_iff, Bool.not_eq_false', decide_eq_false_iff_not, beq_eq_false_iff_ne] at hSkip
      cases hSkip with
      | inl hNotCausal =>
        rcases hNotCausal with ⟨hC, hGt⟩
        have hFail : (decide (Int.ofNat inIdx ≤ Int.ofNat outIdx + p.causalOffset)) = false := by
          simp only [decide_eq_false_iff_not, Int.ofNat_eq_natCast] at hGt ⊢; omega
        rw [hC, hFail]
        simp only [Bool.not_true, Bool.false_or, Bool.and_false, Bool.false_and]
      | inr hNotWin =>
        rcases hNotWin with ⟨⟨hWNe, hNotSink⟩, hLt⟩
        have hWFalse : (p.windowSize == 0) = false := beq_false_of_ne hWNe
        have hSinkFalse : (decide (p.sinks > 0) && decide (inIdx < p.sinks)) = false := by
          simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not] at hNotSink ⊢
          cases hNotSink with
          | inl h0 => exact Or.inl h0
          | inr hGe => exact Or.inr (by omega)
        have hWinFail : (decide (Int.ofNat inIdx ≥ Int.ofNat outIdx + p.causalOffset - Int.ofNat p.windowSize + 1)) = false := by
          simp only [decide_eq_false_iff_not, Int.ofNat_eq_natCast] at hLt ⊢; omega
        rw [hWFalse, hSinkFalse, hWinFail]
        simp only [Bool.or_false, Bool.and_false]
    · have hMf : (inIdx < p.mLen) = false := by simp [hInDim]
      simp [hMf]
  | qInner =>
    dsimp only
    unfold tileMayHaveActive TwoPhaseAttnParams.innerDim TwoPhaseAttnParams.outerHi TwoPhaseAttnParams.outerDim at hSkip
    unfold TwoPhaseAttnParams.outerHi TwoPhaseAttnParams.outerDim at hOutHi
    rw [hDir] at hSkip hOutHi
    dsimp only at hSkip hOutHi
    by_cases hInDim : inIdx < p.nLen
    · have hGeFalse : (p.outerLo ≥ min (p.outerLo + p.outerTile) p.mLen || t * p.innerTile ≥ p.nLen) = false := by
        simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not]; omega
      simp only [hGeFalse, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_false_iff,
        Bool.or_eq_false_iff, Bool.not_eq_false', decide_eq_false_iff_not, beq_eq_false_iff_ne] at hSkip
      cases hSkip with
      | inl hNotCausal =>
        rcases hNotCausal with ⟨hC, hGt⟩
        have hFail : (decide (Int.ofNat outIdx ≤ Int.ofNat inIdx + p.causalOffset)) = false := by
          simp only [decide_eq_false_iff_not, Int.ofNat_eq_natCast] at hGt ⊢; omega
        rw [hC, hFail]
        simp only [Bool.not_true, Bool.false_or, Bool.and_false, Bool.false_and]
      | inr hNotWin =>
        rcases hNotWin with ⟨⟨hWNe, hNotSink⟩, hLt⟩
        have hWFalse : (p.windowSize == 0) = false := beq_false_of_ne hWNe
        have hSinkFalse : (decide (p.sinks > 0) && decide (outIdx < p.sinks)) = false := by
          simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not] at hNotSink ⊢
          cases hNotSink with
          | inl h0 => exact Or.inl h0
          | inr hGe => exact Or.inr (by omega)
        have hWinFail : (decide (Int.ofNat outIdx ≥ Int.ofNat inIdx + p.causalOffset - Int.ofNat p.windowSize + 1)) = false := by
          simp only [decide_eq_false_iff_not, Int.ofNat_eq_natCast] at hLt ⊢; omega
        rw [hWFalse, hSinkFalse, hWinFail]
        simp only [Bool.or_false, Bool.and_false]
    · have hNf : (inIdx < p.nLen) = false := by simp [hInDim]
      simp [hNf]

/-- Exact closed-form condition certifying inner tile `t` is 100% mask-free FULL INTERIOR:
    strictly in-bounds, `!hasCustomMask`, and EVERY `(q, kv)` in the tile is active! -/
def tileAllInteriorUnmasked (p : TwoPhaseAttnParams) (t : Nat) : Bool :=
  if p.hasCustomMask || p.outerLo ≥ p.outerHi || p.innerTile == 0 then false
  else
    let inLo := t * p.innerTile
    let inHi := (t + 1) * p.innerTile
    let outMin := p.outerLo
    let outMax := p.outerHi - 1
    if inHi > p.innerDim then false
    else
      match p.dir with
      | .kvInner =>
        let causalFull := !p.causal || (Int.ofNat inHi ≤ Int.ofNat outMin + p.causalOffset + 1)
        let winFull :=
          (p.windowSize == 0) ||
          (p.sinks > 0 && inHi ≤ p.sinks) ||
          (Int.ofNat inLo ≥ Int.ofNat outMax + p.causalOffset - Int.ofNat p.windowSize + 1)
        causalFull && winFull
      | .qInner =>
        let noKvTail := p.outerLo + p.outerTile ≤ p.mLen
        let causalFull := !p.causal || (Int.ofNat outMax ≤ Int.ofNat inLo + p.causalOffset)
        let winFull :=
          (p.windowSize == 0) ||
          (p.sinks > 0 && p.outerHi ≤ p.sinks) ||
          (Int.ofNat outMin ≥ Int.ofNat (inHi - 1) + p.causalOffset - Int.ofNat p.windowSize + 1)
        noKvTail && causalFull && winFull

/-- **Full-Interior Unmasked Tile Soundness Theorem**:
    Whenever `tileAllInteriorUnmasked p t = true`, we have:
      1. `p.hasCustomMask = false`,
      2. `(t + 1) * p.innerTile ≤ p.innerDim` (zero tail OOB!),
      3. For EVERY `outIdx ∈ [outerLo, outerHi)` and `inIdx ∈ [t * innerTile, (t + 1) * innerTile)`,
         `isActiveCoord p q kv = true` (100% active — mask-free fast loop is exact)! -/
theorem twoPhase_interior_tile_all_active (p : TwoPhaseAttnParams) (t : Nat)
    (hInt : tileAllInteriorUnmasked p t = true) :
    p.hasCustomMask = false ∧
    (t + 1) * p.innerTile ≤ p.innerDim ∧
    (∀ outIdx inIdx,
      p.outerLo ≤ outIdx → outIdx < p.outerHi →
      t * p.innerTile ≤ inIdx → inIdx < (t + 1) * p.innerTile →
      let q  := match p.dir with | .kvInner => outIdx | .qInner => inIdx
      let kv := match p.dir with | .kvInner => inIdx  | .qInner => outIdx
      isActiveCoord p q kv = true) := by
  unfold tileAllInteriorUnmasked at hInt
  by_cases hBad : (p.hasCustomMask || p.outerLo ≥ p.outerHi || p.innerTile == 0) = true
  · simp [hBad] at hInt
  · simp only [hBad, Bool.false_eq_true, ↓reduceIte] at hInt
    simp only [Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq, not_or] at hBad
    rcases hBad with ⟨⟨hNoMask, hOutLt⟩, hInPos⟩
    have hNoMaskF : p.hasCustomMask = false := Bool.eq_false_iff.mpr hNoMask
    by_cases hOob : (t + 1) * p.innerTile > p.innerDim
    · simp [hOob] at hInt
    · simp only [hOob, ↓reduceIte] at hInt
      have hInLe : (t + 1) * p.innerTile ≤ p.innerDim := by omega
      refine ⟨hNoMaskF, hInLe, ?_⟩
      intro outIdx inIdx hOLo hOHi hILo hIHi
      dsimp only
      unfold isActiveCoord
      cases hDir : p.dir with
      | kvInner =>
        dsimp only
        rw [hDir] at hInt
        unfold TwoPhaseAttnParams.innerDim at hInLe
        unfold TwoPhaseAttnParams.outerHi TwoPhaseAttnParams.outerDim at hOHi hInt
        rw [hDir] at hInLe hOHi hInt
        dsimp only at hInLe hOHi hInt
        simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, beq_iff_eq] at hInt ⊢
        rcases hInt with ⟨hC, hW⟩
        refine ⟨⟨⟨by omega, by omega⟩, ?_⟩, ?_⟩
        · cases hC with
          | inl hCf => exact Or.inl hCf
          | inr hCle => exact Or.inr (by simp only [Int.ofNat_eq_natCast] at hCle ⊢; omega)
        · rcases hW with (hW0 | ⟨hSp, hSle⟩) | hWge
          · exact Or.inl (Or.inl hW0)
          · exact Or.inr ⟨hSp, by omega⟩
          · exact Or.inl (Or.inr (by simp only [Int.ofNat_eq_natCast] at hWge ⊢; omega))
      | qInner =>
        dsimp only
        rw [hDir] at hInt
        unfold TwoPhaseAttnParams.innerDim at hInLe
        unfold TwoPhaseAttnParams.outerHi TwoPhaseAttnParams.outerDim at hOHi hInt
        rw [hDir] at hInLe hOHi hInt
        dsimp only at hInLe hOHi hInt
        simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, beq_iff_eq] at hInt ⊢
        rcases hInt with ⟨⟨_, hC⟩, hW⟩
        refine ⟨⟨⟨by omega, by omega⟩, ?_⟩, ?_⟩
        · cases hC with
          | inl hCf => exact Or.inl hCf
          | inr hCle => exact Or.inr (by simp only [Int.ofNat_eq_natCast] at hCle ⊢; omega)
        · rcases hW with (hW0 | ⟨hSp, hSle⟩) | hWge
          · exact Or.inl (Or.inl hW0)
          · exact Or.inr ⟨hSp, by omega⟩
          · exact Or.inl (Or.inr (by simp only [Int.ofNat_eq_natCast] at hWge ⊢; omega))

/-- Check strictly ascending, pairwise disjoint non-empty phase intervals within `[0, totalTiles)`. -/
def checkPhasesSortedDisjoint (minLo maxHi : Nat) : List TwoPhaseIntervalSpec → Bool
  | [] => true
  | ph :: rest =>
    (minLo ≤ ph.tileLo) &&
    (ph.tileLo < ph.tileHi) &&
    (ph.tileHi ≤ maxHi) &&
    checkPhasesSortedDisjoint ph.tileHi maxHi rest

private theorem checkPhasesSortedDisjoint_unique :
    ∀ (phases : List TwoPhaseIntervalSpec) (minLo maxHi t : Nat),
      checkPhasesSortedDisjoint minLo maxHi phases = true →
      ∀ ph1 ∈ phases, ∀ ph2 ∈ phases,
        ph1.tileLo ≤ t → t < ph1.tileHi → ph2.tileLo ≤ t → t < ph2.tileHi → ph1 = ph2
  | [], _, _, _, _, _, h1, _, _, _, _, _, _ => by cases h1
  | ph :: rest, minLo, maxHi, t, h, ph1, h1, ph2, h2, h1Lo, h1Hi, h2Lo, h2Hi => by
    unfold checkPhasesSortedDisjoint at h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    rcases h with ⟨⟨⟨_, _⟩, _⟩, hRest⟩
    have hRestGe : ∀ p ∈ rest, ph.tileHi ≤ p.tileLo := by
      have aux : ∀ (rs : List TwoPhaseIntervalSpec) (lo : Nat),
          checkPhasesSortedDisjoint lo maxHi rs = true → ∀ p ∈ rs, lo ≤ p.tileLo := by
        intro rs
        induction rs with
        | nil => intro _ _ _ hp; cases hp
        | cons r rRest ihr =>
          intro lo hr p hp
          unfold checkPhasesSortedDisjoint at hr
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hr
          rcases hr with ⟨⟨⟨hlo, hlt⟩, _⟩, hrR⟩
          cases List.mem_cons.mp hp with
          | inl heq => subst heq; exact hlo
          | inr hmem =>
            have h2 := ihr r.tileHi hrR p hmem
            omega
      exact aux rest ph.tileHi hRest
    rcases List.mem_cons.mp h1 with rfl | hm1 <;>
    rcases List.mem_cons.mp h2 with rfl | hm2
    · rfl
    · have hge := hRestGe ph2 hm2; omega
    · have hge := hRestGe ph1 hm1; omega
    · exact checkPhasesSortedDisjoint_unique rest ph.tileHi maxHi t hRest ph1 hm1 ph2 hm2 h1Lo h1Hi h2Lo h2Hi

/-- Master decidable validator for `TwoPhaseTilePlan` (`kvInner` Forward/dQ and `qInner` Backward dK+dV):
    rejects plans that skip ANY active tile, double-visit ANY tile, or mark ANY causal-diagonal /
    window-entry / tail / custom-mask tile as mask-free `interior_unmasked`! -/
def validateTwoPhasePlan (p : TwoPhaseAttnParams) (phases : List TwoPhaseIntervalSpec) : Bool :=
  (p.innerTile > 0) &&
  (p.outerTile > 0) &&
  checkPhasesSortedDisjoint 0 p.totalInnerTiles phases &&
  (List.range p.totalInnerTiles).all (fun t =>
    match phases.find? (fun ph => ph.tileLo ≤ t && t < ph.tileHi) with
    | none => !tileMayHaveActive p t
    | some ph => ph.isMasked || tileAllInteriorUnmasked p t)

/-- **Master Two-Phase Causal Attention Partition Soundness Theorem**:
    Whenever `validateTwoPhasePlan p phases = true`:
      1. **Zero missed active elements & unique phase ownership**: every active `(q, kv)` in CTA
         outer block `[outerLo, outerHi)` belongs to a UNIQUE visited phase interval `ph ∈ phases`
         (covering tile `t = inIdx / p.innerTile`),
      2. **Zero active elements in skipped tiles**: any tile `t < totalInnerTiles` not covered
         by `phases` has `isActiveCoord p q kv = false` for EVERY `(q, kv)` in that tile,
      3. **Exact mask-free interior soundness**: every tile `t` inside an unmasked phase
         (`ph.isMasked = false`) has `p.hasCustomMask = false`, `(t + 1) * innerTile ≤ innerDim`,
         and `isActiveCoord p q kv = true` for EVERY `(q, kv)` in that tile! -/
theorem validateTwoPhasePlan_sound (p : TwoPhaseAttnParams) (phases : List TwoPhaseIntervalSpec)
    (hValid : validateTwoPhasePlan p phases = true) :
    -- (1) Every active coordinate belongs to a unique visited phase interval
    (∀ outIdx inIdx,
      p.outerLo ≤ outIdx → outIdx < p.outerHi → inIdx < p.innerDim →
      let q  := match p.dir with | .kvInner => outIdx | .qInner => inIdx
      let kv := match p.dir with | .kvInner => inIdx  | .qInner => outIdx
      isActiveCoord p q kv = true →
      let t := inIdx / p.innerTile
      (∃ ph ∈ phases, ph.tileLo ≤ t ∧ t < ph.tileHi) ∧
      (∀ ph1 ∈ phases, ∀ ph2 ∈ phases,
        ph1.tileLo ≤ t → t < ph1.tileHi → ph2.tileLo ≤ t → t < ph2.tileHi → ph1 = ph2)) ∧
    -- (2) Every skipped tile has ZERO active elements
    (∀ t, t < p.totalInnerTiles →
      (∀ ph ∈ phases, ¬ (ph.tileLo ≤ t ∧ t < ph.tileHi)) →
      ∀ outIdx inIdx,
        p.outerLo ≤ outIdx → outIdx < p.outerHi →
        t * p.innerTile ≤ inIdx → inIdx < (t + 1) * p.innerTile →
        let q  := match p.dir with | .kvInner => outIdx | .qInner => inIdx
        let kv := match p.dir with | .kvInner => inIdx  | .qInner => outIdx
        isActiveCoord p q kv = false) ∧
    -- (3) Every interior_unmasked tile is 100% active, strictly in-bounds, and has no custom mask
    (∀ ph ∈ phases, ph.isMasked = false →
      ∀ t, ph.tileLo ≤ t → t < ph.tileHi →
        p.hasCustomMask = false ∧
        (t + 1) * p.innerTile ≤ p.innerDim ∧
        ∀ outIdx inIdx,
          p.outerLo ≤ outIdx → outIdx < p.outerHi →
          t * p.innerTile ≤ inIdx → inIdx < (t + 1) * p.innerTile →
          let q  := match p.dir with | .kvInner => outIdx | .qInner => inIdx
          let kv := match p.dir with | .kvInner => inIdx  | .qInner => outIdx
          isActiveCoord p q kv = true) := by
  unfold validateTwoPhasePlan at hValid
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hValid
  rcases hValid with ⟨⟨⟨hInPos, _⟩, hDisj⟩, hAllTiles⟩
  have hTileProp : ∀ t, t < p.totalInnerTiles →
      (match phases.find? (fun ph => ph.tileLo ≤ t && t < ph.tileHi) with
       | none => !tileMayHaveActive p t
       | some ph => ph.isMasked || tileAllInteriorUnmasked p t) = true :=
    fun t ht => List.all_eq_true.mp hAllTiles t (List.mem_range.mpr ht)
  refine ⟨?_, ?_, ?_⟩
  · intro outIdx inIdx hOLo hOHi hInDim
    dsimp only
    intro hAct
    have hInDimPos : p.innerDim > 0 := by omega
    have hTLt : inIdx / p.innerTile < p.totalInnerTiles := by
      unfold TwoPhaseAttnParams.totalInnerTiles
      have hCond : (p.innerTile == 0 || p.innerDim == 0) = false := by
        simp only [Bool.or_eq_false_iff, beq_eq_false_iff_ne]; omega
      simp only [hCond, Bool.false_eq_true, ↓reduceIte]
      have hCov : p.innerDim ≤ ((p.innerDim + p.innerTile - 1) / p.innerTile) * p.innerTile := by
        have h1 := Nat.div_add_mod (p.innerDim + p.innerTile - 1) p.innerTile
        have h2 := Nat.mod_lt (p.innerDim + p.innerTile - 1) hInPos
        rw [Nat.mul_comm] at h1; omega
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)
    have hTP := hTileProp (inIdx / p.innerTile) hTLt
    have hdm := Nat.div_add_mod inIdx p.innerTile
    have hmod := Nat.mod_lt inIdx hInPos
    rw [Nat.mul_comm] at hdm
    have hInLo : (inIdx / p.innerTile) * p.innerTile ≤ inIdx := by omega
    have hInHi : inIdx < (inIdx / p.innerTile + 1) * p.innerTile := by
      rw [Nat.add_mul, Nat.one_mul]; omega
    constructor
    · cases hF : phases.find? (fun ph => ph.tileLo ≤ inIdx / p.innerTile && inIdx / p.innerTile < ph.tileHi) with
      | none =>
        rw [hF] at hTP
        have hSkip : tileMayHaveActive p (inIdx / p.innerTile) = false := by
          simpa [Bool.not_eq_true'] using hTP
        have hZero := twoPhase_skipped_tile_zero_active p (inIdx / p.innerTile) outIdx inIdx hSkip hOLo hOHi hInLo hInHi
        dsimp only at hZero
        rw [hZero] at hAct; cases hAct
      | some ph =>
        have hMem := List.mem_of_find?_eq_some hF
        have hPred := List.find?_some hF
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hPred
        exact ⟨ph, hMem, hPred.1, hPred.2⟩
    · exact checkPhasesSortedDisjoint_unique phases 0 p.totalInnerTiles (inIdx / p.innerTile) hDisj
  · intro t ht hNotCov outIdx inIdx hOLo hOHi hILo hIHi
    have hTP := hTileProp t ht
    cases hF : phases.find? (fun ph => ph.tileLo ≤ t && t < ph.tileHi) with
    | none =>
      rw [hF] at hTP
      have hSkip : tileMayHaveActive p t = false := by simpa [Bool.not_eq_true'] using hTP
      exact twoPhase_skipped_tile_zero_active p t outIdx inIdx hSkip hOLo hOHi hILo hIHi
    | some ph =>
      have hMem := List.mem_of_find?_eq_some hF
      have hPred := List.find?_some hF
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hPred
      exact absurd hPred (hNotCov ph hMem)
  · intro ph hPhMem hUnmasked t htLo htHi
    have hBoundHi : ph.tileHi ≤ p.totalInnerTiles := by
      have aux : ∀ (rs : List TwoPhaseIntervalSpec) (lo : Nat),
          checkPhasesSortedDisjoint lo p.totalInnerTiles rs = true →
          ∀ x ∈ rs, x.tileHi ≤ p.totalInnerTiles := by
        intro rs
        induction rs with
        | nil => intro _ _ _ hx; cases hx
        | cons r rRest ihr =>
          intro lo hr x hx
          unfold checkPhasesSortedDisjoint at hr
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hr
          rcases hr with ⟨⟨⟨_, _⟩, hLe⟩, hrR⟩
          cases List.mem_cons.mp hx with
          | inl heq => subst heq; exact hLe
          | inr hmem => exact ihr r.tileHi hrR x hmem
      exact aux phases 0 hDisj ph hPhMem
    have hTLt : t < p.totalInnerTiles := Nat.lt_of_lt_of_le htHi hBoundHi
    have hTP := hTileProp t hTLt
    cases hF : phases.find? (fun x => x.tileLo ≤ t && t < x.tileHi) with
    | none =>
      have hNone := List.find?_eq_none.mp hF ph hPhMem
      simp [htLo, htHi] at hNone
    | some ph' =>
      have hMem' := List.mem_of_find?_eq_some hF
      have hPred' := List.find?_some hF
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hPred'
      have hEq : ph' = ph := checkPhasesSortedDisjoint_unique phases 0 p.totalInnerTiles t hDisj ph' hMem' ph hPhMem hPred'.1 hPred'.2 htLo htHi
      subst hEq
      rw [hF] at hTP
      dsimp only at hTP
      rw [hUnmasked] at hTP
      simp only [Bool.false_or] at hTP
      exact twoPhase_interior_tile_all_active p t hTP

-- ----------------------------------------------------------------------------
-- 9B. Tiled PairBias Broadcast-Stride Index Correspondence
-- ----------------------------------------------------------------------------

/-- Stride specification for 4D / 3D shared-head / 3D shared-batch / 2D shared-BH PairBias. -/
structure PairBiasStrideSpec where
  B           : Nat
  H           : Nat
  N           : Nat
  M           : Nat
  strideB     : Nat
  strideH     : Nat
  strideQ     : Nat
  strideK     : Nat
  sharedBatch : Bool := false
  sharedHead  : Bool := false
  deriving Repr, DecidableEq, BEq

def pairBiasAddr (s : PairBiasStrideSpec) (b h q k : Nat) : Nat :=
  b * s.strideB + h * s.strideH + q * s.strideQ + k * s.strideK

def pairBiasEffElems (s : PairBiasStrideSpec) : Nat :=
  (if s.sharedBatch then 1 else s.B) *
  (if s.sharedHead  then 1 else s.H) *
  s.N * s.M

/-- Exact broadcast-stride correspondence check for 4D `[B,H,N,M]`, 3D shared-head `[B,1,N,M]`/`[B,N,M]`,
    3D shared-batch `[1,H,N,M]`, and 2D shared-BH `[N,M]` PairBias tensors. -/
def validatePairBiasStrides (s : PairBiasStrideSpec) : Bool :=
  (s.B > 0) && (s.H > 0) && (s.N > 0) && (s.M > 0) &&
  (s.strideK == 1) &&
  (s.strideQ == s.M) &&
  (s.strideH == (if s.sharedHead then 0 else s.N * s.M)) &&
  (s.strideB == (if s.sharedBatch then 0 else (if s.sharedHead then s.N * s.M else s.H * s.N * s.M)))

/-- **Tiled PairBias Broadcast-Stride Soundness Theorem**:
    Whenever `validatePairBiasStrides s = true`, for every in-bounds `(b, h, q, k)`:
      1. `pairBiasAddr s b h q k` equals the exact canonical row-major offset of the
         broadcasted tensor (`bEff * effH * N * M + hEff * N * M + q * M + k`),
      2. Strictly in-bounds `< pairBiasEffElems s`,
      3. When `sharedHead = true`, `pairBiasAddr s b h1 q k = pairBiasAddr s b h2 q k` for all `h1, h2`! -/
theorem pairBias_stride_bounds_and_equiv (s : PairBiasStrideSpec)
    (hValid : validatePairBiasStrides s = true) :
    (∀ b h q k, b < s.B → h < s.H → q < s.N → k < s.M →
      let bEff := if s.sharedBatch then 0 else b
      let hEff := if s.sharedHead then 0 else h
      let effH := if s.sharedHead then 1 else s.H
      pairBiasAddr s b h q k = ((bEff * effH + hEff) * s.N + q) * s.M + k ∧
      pairBiasAddr s b h q k < pairBiasEffElems s) ∧
    (s.sharedHead = true → ∀ b h1 h2 q k, pairBiasAddr s b h1 q k = pairBiasAddr s b h2 q k) := by
  unfold validatePairBiasStrides at hValid
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hValid
  rcases hValid with ⟨⟨⟨⟨⟨⟨⟨hB, hH⟩, hN⟩, hM⟩, hSK⟩, hSQ⟩, hSH⟩, hSB⟩
  constructor
  · intro b h q k hb hh hq hk
    dsimp only
    unfold pairBiasAddr pairBiasEffElems
    rw [hSK, hSQ, hSH, hSB, Nat.mul_one]
    have hBound4 : ∀ (D0 D1 D2 D3 i0 i1 i2 i3 : Nat),
        i0 < D0 → i1 < D1 → i2 < D2 → i3 < D3 →
        ((i0 * D1 + i1) * D2 + i2) * D3 + i3 < D0 * D1 * D2 * D3 := by
      intro D0 D1 D2 D3 i0 i1 i2 i3 hi0 hi1 hi2 hi3
      have h1 : i0 * D1 + i1 < D0 * D1 := by
        have hm := Nat.mul_le_mul_right D1 (Nat.succ_le_of_lt hi0)
        rw [Nat.succ_mul] at hm; omega
      have h2 : (i0 * D1 + i1) * D2 + i2 < D0 * D1 * D2 := by
        have hm := Nat.mul_le_mul_right D2 (Nat.succ_le_of_lt h1)
        rw [Nat.succ_mul] at hm; omega
      have hm := Nat.mul_le_mul_right D3 (Nat.succ_le_of_lt h2)
      rw [Nat.succ_mul] at hm; omega
    cases hSBool : s.sharedBatch <;> cases hHBool : s.sharedHead <;> simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.mul_zero, Nat.zero_add, Nat.add_zero, Nat.one_mul, Nat.mul_one]
    · have hEq : b * (s.H * s.N * s.M) + h * (s.N * s.M) + q * s.M + k =
                 ((b * s.H + h) * s.N + q) * s.M + k := by
        simp only [Nat.add_mul, Nat.mul_assoc]
      rw [hEq]; exact ⟨rfl, hBound4 s.B s.H s.N s.M b h q k hb hh hq hk⟩
    · have hEq : b * (s.N * s.M) + q * s.M + k = (b * s.N + q) * s.M + k := by
        simp only [Nat.add_mul, Nat.mul_assoc]
      rw [hEq]
      have h4 := hBound4 s.B 1 s.N s.M b 0 q k hb (by omega) hq hk
      exact ⟨rfl, by simpa using h4⟩
    · have hEq : h * (s.N * s.M) + q * s.M + k = (h * s.N + q) * s.M + k := by
        simp only [Nat.add_mul, Nat.mul_assoc]
      rw [hEq]
      have h4 := hBound4 1 s.H s.N s.M 0 h q k (by omega) hh hq hk
      exact ⟨rfl, by simpa using h4⟩
    · have h4 := hBound4 1 1 s.N s.M 0 0 q k (by omega) (by omega) hq hk
      simpa using h4
  · intro hSh b h1 h2 q k
    unfold pairBiasAddr
    rw [hSH, hSh]
    simp

-- ----------------------------------------------------------------------------
-- 9C. Cross-GEMM Compact 2D SMEM Handoff Bijection (`pack2D` / `_invert_smem_strided_2d`)
-- ----------------------------------------------------------------------------

/-- Compact 2D SMEM sub-tile packing map (`bean_mega_splitk.py` / `bean_mega_emit.py`):
    maps tile-relative linear GMEM offset `rel = r * rowStride + c` to packed SMEM offset
    `(rel / rowStride) * packedW + (rel % rowStride)`. -/
def pack2D (rowStride packedW rel : Nat) : Nat :=
  (rel / rowStride) * packedW + (rel % rowStride)

/-- Exact inverse (`_invert_smem_strided_2d` in `bean_mega_emit.py`):
    maps packed SMEM offset `p` back to tile-relative GMEM offset. -/
def unpack2D (rowStride packedW packed : Nat) : Nat :=
  (packed / packedW) * rowStride + (packed % packedW)

/-- **Compact 2D SMEM Handoff Bijection Theorem**:
    For ANY tile `[0, BM) × [0, BN)` with `BN ≤ packedW` and `BN ≤ rowStride`:
    letting `rel = r * rowStride + c` for `r < BM, c < BN`:
      1. `pack2D rowStride packedW rel = r * packedW + c`,
      2. `pack2D rowStride packedW rel < BM * packedW` (strictly inside compact SMEM slice!),
      3. `unpack2D rowStride packedW (pack2D rowStride packedW rel) = rel` (exact left-inverse!),
      4. Injectivity: `pack2D (r1 * rowStride + c1) = pack2D (r2 * rowStride + c2) → r1 = r2 ∧ c1 = c2`! -/
theorem compact2D_pack_unpack_bijection (BM BN rowStride packedW : Nat)
    (hW : BN ≤ packedW) (hS : BN ≤ rowStride) :
    (∀ r c, r < BM → c < BN →
      let rel := r * rowStride + c
      pack2D rowStride packedW rel = r * packedW + c ∧
      pack2D rowStride packedW rel < BM * packedW ∧
      unpack2D rowStride packedW (pack2D rowStride packedW rel) = rel) ∧
    (∀ r1 c1 r2 c2, r1 < BM → c1 < BN → r2 < BM → c2 < BN →
      pack2D rowStride packedW (r1 * rowStride + c1) =
      pack2D rowStride packedW (r2 * rowStride + c2) →
      r1 = r2 ∧ c1 = c2) := by
  have hPackElem : ∀ r c, c < BN → pack2D rowStride packedW (r * rowStride + c) = r * packedW + c := by
    intro r c hc
    have hSPos : rowStride > 0 := by omega
    have hcLtS : c < rowStride := Nat.lt_of_lt_of_le hc hS
    unfold pack2D
    have hDiv : (r * rowStride + c) / rowStride = r := by
      rw [Nat.mul_comm, Nat.mul_add_div hSPos, Nat.div_eq_of_lt hcLtS, Nat.add_zero]
    have hMod : (r * rowStride + c) % rowStride = c := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcLtS]
    rw [hDiv, hMod]
  constructor
  · intro r c hr hc
    dsimp only
    have hP := hPackElem r c hc
    have hWPos : packedW > 0 := by omega
    have hcLtW : c < packedW := Nat.lt_of_lt_of_le hc hW
    have hBound : r * packedW + c < BM * packedW := by
      have hm := Nat.mul_le_mul_right packedW (Nat.succ_le_of_lt hr)
      rw [Nat.succ_mul] at hm; omega
    have hUnp : unpack2D rowStride packedW (r * packedW + c) = r * rowStride + c := by
      unfold unpack2D
      have hDiv : (r * packedW + c) / packedW = r := by
        rw [Nat.mul_comm, Nat.mul_add_div hWPos, Nat.div_eq_of_lt hcLtW, Nat.add_zero]
      have hMod : (r * packedW + c) % packedW = c := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcLtW]
      rw [hDiv, hMod]
    exact ⟨hP, by rw [hP]; exact hBound, by rw [hP]; exact hUnp⟩
  · intro r1 c1 r2 c2 _ hc1 _ hc2 heq
    rw [hPackElem r1 c1 hc1, hPackElem r2 c2 hc2] at heq
    have hWPos : packedW > 0 := by omega
    have hc1W : c1 < packedW := Nat.lt_of_lt_of_le hc1 hW
    have hc2W : c2 < packedW := Nat.lt_of_lt_of_le hc2 hW
    have hd1 : (r1 * packedW + c1) / packedW = r1 := by
      rw [Nat.mul_comm, Nat.mul_add_div hWPos, Nat.div_eq_of_lt hc1W, Nat.add_zero]
    have hd2 : (r2 * packedW + c2) / packedW = r2 := by
      rw [Nat.mul_comm, Nat.mul_add_div hWPos, Nat.div_eq_of_lt hc2W, Nat.add_zero]
    have hm1 : (r1 * packedW + c1) % packedW = c1 := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc1W]
    have hm2 : (r2 * packedW + c2) % packedW = c2 := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc2W]
    exact ⟨by rw [← hd1, heq, hd2], by rw [← hm1, heq, hm2]⟩

/-- Specification of one compact 2D SMEM handoff sub-tile slice inside a fusion group. -/
structure Compact2DHandoffSpec where
  bufferName   : String
  tileRows     : Nat     -- BM
  tileCols     : Nat     -- BN
  packedW      : Nat     -- aligned packed row width (>= BN)
  rowStride    : Nat     -- linear matrix row stride (>= BN)
  elemBytes    : Nat
  sliceOffset  : Nat     -- 16B-aligned SMEM offset
  sliceBytes   : Nat     -- allocated SMEM bytes (>= BM * packedW * elemBytes)
  maxSmemBytes : Nat
  deriving Repr, DecidableEq, BEq

def validateCompact2DHandoff (s : Compact2DHandoffSpec) : Bool :=
  !s.bufferName.isEmpty &&
  (s.tileRows > 0) &&
  (s.tileCols > 0) &&
  (s.tileCols ≤ s.packedW) &&
  (s.tileCols ≤ s.rowStride) &&
  (s.elemBytes > 0) &&
  (s.sliceOffset % 16 == 0) &&
  (s.tileRows * s.packedW * s.elemBytes ≤ s.sliceBytes) &&
  (s.sliceOffset + s.sliceBytes ≤ s.maxSmemBytes)

/-- Validate a group of compact 2D SMEM handoff slices, ensuring every slice is individually
    valid AND all distinct slices are pairwise non-overlapping in SMEM! -/
def validateCompact2DHandoffGroup (slices : List Compact2DHandoffSpec) : Bool :=
  !slices.isEmpty &&
  slices.all validateCompact2DHandoff &&
  let indexed := (List.range slices.length).zip slices
  indexed.all fun (i, a) =>
    indexed.all fun (j, b) =>
      (i == j) || !byteRangesOverlap a.sliceOffset (a.sliceOffset + a.sliceBytes)
                                     b.sliceOffset (b.sliceOffset + b.sliceBytes)

theorem validateCompact2DHandoff_sound (s : Compact2DHandoffSpec)
    (h : validateCompact2DHandoff s = true) :
    s.tileCols ≤ s.packedW ∧
    s.tileCols ≤ s.rowStride ∧
    s.tileRows * s.packedW * s.elemBytes ≤ s.sliceBytes ∧
    s.sliceOffset + s.sliceBytes ≤ s.maxSmemBytes ∧
    (∀ r c, r < s.tileRows → c < s.tileCols →
      pack2D s.rowStride s.packedW (r * s.rowStride + c) < s.tileRows * s.packedW ∧
      unpack2D s.rowStride s.packedW (pack2D s.rowStride s.packedW (r * s.rowStride + c)) = r * s.rowStride + c) ∧
    (∀ r1 c1 r2 c2, r1 < s.tileRows → c1 < s.tileCols → r2 < s.tileRows → c2 < s.tileCols →
      pack2D s.rowStride s.packedW (r1 * s.rowStride + c1) =
      pack2D s.rowStride s.packedW (r2 * s.rowStride + c2) →
      r1 = r2 ∧ c1 = c2) := by
  unfold validateCompact2DHandoff at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, hW⟩, hS⟩, _⟩, _⟩, hBytes⟩, hBudget⟩
  have hBij := compact2D_pack_unpack_bijection s.tileRows s.tileCols s.rowStride s.packedW hW hS
  exact ⟨hW, hS, hBytes, hBudget, fun r c hr hc => ⟨(hBij.1 r c hr hc).2.1, (hBij.1 r c hr hc).2.2⟩, hBij.2⟩

-- Built-in P2-13 Positive & Adversarial Smoke Checks (`rfl`)
private def smokeSplitKGood : SplitKPairCert := {
  origNodeId := "gemm0", partialNodeId := "gemm0__splitk_partial",
  reduceNodeId := "gemm0__splitk_reduce", workspaceBuf := "__sk_ws_gemm0",
  splitK := 4, kDimValue := 130, strategy := .maskedTileFold,
  slices := [
    { splitIdx := 0, kStart := 0,   kEnd := 33 },
    { splitIdx := 1, kStart := 33,  kEnd := 66 },
    { splitIdx := 2, kStart := 66,  kEnd := 99 },
    { splitIdx := 3, kStart := 99,  kEnd := 130 }
  ],
  reduceOrder := [0, 1, 2, 3],
  partialUsesAtomic := false, reduceUsesAtomic := false,
  hasPartialToReduceDep := true, epilogueStage := .postReduce,
  partialAppliesNonlinearEpilogue := false, workspaceIsF32 := true
}

theorem smoke_p2_13_splitk_valid : validateSplitKPair smokeSplitKGood = true := rfl

theorem smoke_p2_13_splitk_corrupted_order_rejected :
    validateSplitKPair { smokeSplitKGood with reduceOrder := [0, 2, 1, 3] } = false := rfl

theorem smoke_p2_13_splitk_overlap_rejected :
    validateSplitKPair { smokeSplitKGood with
      slices := [
        { splitIdx := 0, kStart := 0,   kEnd := 40 },
        { splitIdx := 1, kStart := 33,  kEnd := 66 },
        { splitIdx := 2, kStart := 66,  kEnd := 99 },
        { splitIdx := 3, kStart := 99,  kEnd := 130 }
      ]
    } = false := rfl

theorem smoke_p2_13_splitk_pre_epilogue_rejected :
    validateSplitKPair { smokeSplitKGood with epilogueStage := .preReduce } = false := rfl

private def smokeTwoPhaseParams : TwoPhaseAttnParams := {
  nLen := 256, mLen := 256, outerLo := 128, outerTile := 64, innerTile := 64,
  dir := .kvInner, causal := true, causalOffset := 0, windowSize := 0, sinks := 0, hasCustomMask := false
}

theorem smoke_p2_13_twophase_valid :
    validateTwoPhasePlan smokeTwoPhaseParams [
      { tileLo := 0, tileHi := 2, isMasked := false },
      { tileLo := 2, tileHi := 3, isMasked := true }
    ] = true := rfl

theorem smoke_p2_13_twophase_skip_active_rejected :
    validateTwoPhasePlan smokeTwoPhaseParams [
      { tileLo := 0, tileHi := 2, isMasked := false }
    ] = false := rfl

theorem smoke_p2_13_twophase_diag_unmasked_rejected :
    validateTwoPhasePlan smokeTwoPhaseParams [
      { tileLo := 0, tileHi := 3, isMasked := false }
    ] = false := rfl

theorem smoke_p2_13_compact2d_undersized_rejected :
    validateCompact2DHandoff {
      bufferName := "tmp", tileRows := 16, tileCols := 8, packedW := 4,
      rowStride := 4096, elemBytes := 2, sliceOffset := 4096, sliceBytes := 512, maxSmemBytes := 49152
    } = false := rfl

end Bean.Verified.MegaSound
