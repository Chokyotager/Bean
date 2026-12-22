/-!
# Bean.Verified.MultiGPU — Formal Verification of Multi-GPU Compositional Execution (Bean v0.4)

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
standard Lean kernel axioms `{propext, Classical.choice, Quot.sound}` only).

Formalizes multi-GPU compositional graphs (`MultiGpuCert`) with explicit device ownership,
interconnect topology (`nvlink` / `pcie` / `hostStaged`), first-class collectives
(`allReduce`, `reduceScatter`, `allGather`), buffer lifetimes, cross-device synchronization,
and global rank witnesses.

Proves:
  1. `multiGpu_collective_matching`:
     Every collective barrier has identical `(commOp, reduceKind, commId, groupId, participants,
     elemCount, dtype)` across all participating ranks AND executes in identical topological
     order across all shared participants.
  2. `multiGpu_no_cross_device_race`:
     Every cross-device conflicting access pair (write on `dev_a`, read/write on `dev_b`,
     `dev_a ≠ dev_b`, overlapping byte ranges on the same buffer) is separated by a verified
     happens-before chain passing through an explicit matched collective or P2P synchronization
     event.
  3. `multiGpu_deadlock_free`:
     A strict global rank witness across all local compute edges, same-stream orders, and
     cross-device collective/P2P synchronization edges guarantees:
       (a) strict acyclicity of the combined wait-for graph (`¬ WaitPath cert u u`), and
       (b) finite completion / deadlock freedom under explicitly documented
           `CollectiveRuntimeProgress` assumptions.
  4. Positive & adversarial negative `rfl` smoke theorems verifying:
       - valid 2-GPU Tensor-Parallel MLP (`allReduce` + `reduceScatter` + `allGather`) passes;
       - mismatched rank order (`rank 0: AR0->AR1`, `rank 1: AR1->AR0` deadlock) is rejected;
       - missing participant rank is rejected;
       - mismatched element count across ranks is rejected;
       - unsynchronized cross-device memory race is rejected.
-/

namespace Bean.Verified.MultiGPU

/-! ==========================================================================
    1. Core Multi-GPU Compositional IR & Certificate Types
    ========================================================================== -/

/-- First-class compositional multi-GPU collective operations. -/
inductive CommOp where
  | allReduce
  | reduceScatter
  | allGather
  deriving DecidableEq, Repr

/-- Reduction operator for `allReduce` and `reduceScatter`. -/
inductive ReduceKind where
  | sum
  | max
  | min
  deriving DecidableEq, Repr

/-- Element dtype tag matched across all collective participants. -/
inductive DTypeTag where
  | f32
  | f16
  | bf16
  | fp8
  | fp4
  deriving DecidableEq, Repr

/-- Physical interconnect classification between device ranks. -/
inductive LinkKind where
  | nvlink
  | pcie
  | hostStaged
  deriving DecidableEq, Repr

abbrev DeviceRank := Nat

/-- Named communicator group with participating device ranks. -/
structure CommGroup where
  groupId      : Nat
  participants : List DeviceRank
  deriving DecidableEq, Repr

/-- Exact collective descriptor that must match identically on every participating rank. -/
structure CollectiveDesc where
  commId       : Nat
  commOp       : CommOp
  reduceKind   : ReduceKind
  groupId      : Nat
  participants : List DeviceRank
  elemCount    : Nat
  dtype        : DTypeTag
  deriving DecidableEq, Repr

/-- Classification of a scheduled multi-GPU stage. -/
inductive MultiGpuStageKind where
  | compute
  | collective (desc : CollectiveDesc)
  | p2pSend (dst : DeviceRank) (transferId : Nat)
  | p2pRecv (src : DeviceRank) (transferId : Nat)
  deriving DecidableEq, Repr

/-- Single scheduled execution stage pinned to a specific device rank and CUDA stream. -/
structure MultiGpuStage where
  stageId    : Nat
  device     : DeviceRank
  localOrder : Nat
  streamId   : Nat
  kind       : MultiGpuStageKind
  deriving DecidableEq, Repr

/-- Dependency / synchronization edge kind. -/
inductive MultiGpuEdgeKind where
  | localDep
  | collectiveSync (commId : Nat)
  | p2pEvent (transferId : Nat)
  | streamEvent (eventId : Nat)
  deriving DecidableEq, Repr

/-- Directed dependency edge between stages (`src` happens before `dst`). -/
structure MultiGpuEdge where
  src  : Nat
  dst  : Nat
  kind : MultiGpuEdgeKind
  deriving DecidableEq, Repr

/-- Explicit device buffer ownership and lifetime envelope. -/
structure DeviceBufLifetime where
  bufId       : Nat
  ownerDevice : DeviceRank
  allocOrder  : Nat
  freeOrder   : Nat
  sizeBytes   : Nat
  deriving DecidableEq, Repr

/-- Memory access record for cross-device and same-device race checking. -/
structure DeviceBufAccess where
  stageId   : Nat
  device    : DeviceRank
  bufId     : Nat
  isWrite   : Bool
  byteStart : Nat
  byteEnd   : Nat
  deriving DecidableEq, Repr

/-- Directed interconnect link between two ranks in the device topology. -/
structure TopologyLink where
  src    : DeviceRank
  dst    : DeviceRank
  kind   : LinkKind
  bwGbps : Nat
  deriving DecidableEq, Repr

/-- Complete compositional multi-GPU execution certificate. -/
structure MultiGpuCert where
  worldSize : Nat
  topology  : List TopologyLink
  groups    : List CommGroup
  stages    : List MultiGpuStage
  edges     : List MultiGpuEdge
  lifetimes : List DeviceBufLifetime
  accesses  : List DeviceBufAccess
  ranks     : List Nat              -- Global topological rank witness indexed by `stageId`
  hbPairs   : List (Nat × Nat)      -- Transitive happens-before witness pairs `(u, v)`
  deriving DecidableEq, Repr


/-! ==========================================================================
    2. Decidable Lookup Helpers & Predicates
    ========================================================================== -/

def isStrictlySorted : List Nat → Bool
  | [] => true
  | [_] => true
  | x :: y :: rest => (x < y) && isStrictlySorted (y :: rest)

def lookupStage (stages : List MultiGpuStage) (sid : Nat) : Option MultiGpuStage :=
  stages.find? (fun s => s.stageId == sid)

def lookupLifetime (lifetimes : List DeviceBufLifetime) (bufId : Nat) (dev : DeviceRank) :
    Option DeviceBufLifetime :=
  lifetimes.find? (fun l => l.bufId == bufId && l.ownerDevice == dev)

def rankOf (ranks : List Nat) (sid : Nat) : Option Nat :=
  ranks[sid]?

def byteRangesOverlap (s1 e1 s2 e2 : Nat) : Bool :=
  (s1 < e2) && (s2 < e1)

def accessesConflict (a b : DeviceBufAccess) : Bool :=
  (a.stageId != b.stageId) &&
  (a.bufId == b.bufId) &&
  byteRangesOverlap a.byteStart a.byteEnd b.byteStart b.byteEnd &&
  (a.isWrite || b.isWrite)

def isSyncStageKind : MultiGpuStageKind → Bool
  | .collective _ => true
  | .p2pSend _ _  => true
  | .p2pRecv _ _  => true
  | .compute      => false

def hasDirectEdge (cert : MultiGpuCert) (u v : Nat) : Bool :=
  cert.edges.any (fun e => e.src == u && e.dst == v)

def inHbPairs (cert : MultiGpuCert) (u v : Nat) : Bool :=
  cert.hbPairs.any (fun p => p.1 == u && p.2 == v)

def collectiveDescOf (s : MultiGpuStage) : Option CollectiveDesc :=
  match s.kind with
  | .collective d => some d
  | _ => none


/-! ==========================================================================
    3. Compositional Multi-GPU Validators
    ========================================================================== -/

/-- Validate topology well-formedness (`worldSize > 0`, valid endpoints, positive BW). -/
def checkTopology (cert : MultiGpuCert) : Bool :=
  (cert.worldSize > 0) &&
  cert.topology.all (fun l =>
    (l.src < cert.worldSize) && (l.dst < cert.worldSize) && (l.bwGbps > 0))

/-- Validate contiguous stage IDs `0..n-1` and valid device ranks. -/
def checkStageIdsLoop (ws : Nat) : List MultiGpuStage → Nat → Bool
  | [], _ => true
  | s :: rest, idx =>
      (s.stageId == idx) && (s.device < ws) && checkStageIdsLoop ws rest (idx + 1)

def checkStagesWellFormed (cert : MultiGpuCert) : Bool :=
  !cert.stages.isEmpty &&
  checkStageIdsLoop cert.worldSize cert.stages 0 &&
  (cert.ranks.length == cert.stages.length)

/-- Validate single collective descriptor well-formedness. -/
def checkCollectiveDescValid (ws : Nat) (dev : DeviceRank) (d : CollectiveDesc) : Bool :=
  !d.participants.isEmpty &&
  isStrictlySorted d.participants &&
  d.participants.all (fun r => r < ws) &&
  d.participants.contains dev &&
  (d.elemCount > 0) &&
  match d.commOp with
  | .allReduce     => true
  | .reduceScatter => d.elemCount % d.participants.length == 0
  | .allGather     => d.elemCount % d.participants.length == 0

/-- Find the collective stage for `(rank, commId)` in `stages`. -/
def findCollectiveStage (stages : List MultiGpuStage) (r : DeviceRank) (cid : Nat) :
    Option MultiGpuStage :=
  stages.find? (fun s =>
    s.device == r &&
    match s.kind with
    | .collective d => d.commId == cid
    | _ => false)

/-- Validate exact collective matching & matching collective order across all participating ranks:
    1. Every collective stage has valid participants & divisible `elemCount`.
    2. Every `r ∈ desc.participants` has a collective stage with identical `CollectiveDesc`.
    3. For any two collectives `d1, d2` executed on rank `r1` with `s1.localOrder < s2.localOrder`,
       every rank `r2 ∈ d1.participants ∩ d2.participants` executes them in the exact same order
       `t1.localOrder < t2.localOrder` (preventing rank-order deadlock!). -/
def checkCollectiveMatching (cert : MultiGpuCert) : Bool :=
  cert.stages.all (fun s1 =>
    match s1.kind with
    | .collective d1 =>
        checkCollectiveDescValid cert.worldSize s1.device d1 &&
        -- Every participating rank has an identically parameterized collective stage
        d1.participants.all (fun r =>
          match findCollectiveStage cert.stages r d1.commId with
          | some t => t.kind == .collective d1
          | none => false) &&
        -- Every pair of collectives on the same rank respects identical order on all shared ranks
        cert.stages.all (fun s2 =>
          match s2.kind with
          | .collective d2 =>
              if (s1.device == s2.device) && (s1.localOrder < s2.localOrder) then
                d1.participants.all (fun r =>
                  if d2.participants.contains r then
                    match findCollectiveStage cert.stages r d1.commId,
                          findCollectiveStage cert.stages r d2.commId with
                    | some t1, some t2 => t1.localOrder < t2.localOrder
                    | _, _ => false
                  else
                    true)
              else
                true
          | _ => true)
    | _ => true)

/-- Validate explicit buffer ownership, lifetimes, and in-bounds accesses. -/
def checkBufferLifetimes (cert : MultiGpuCert) : Bool :=
  cert.lifetimes.all (fun l =>
    (l.ownerDevice < cert.worldSize) && (l.allocOrder <= l.freeOrder) && (l.sizeBytes > 0)) &&
  cert.accesses.all (fun a =>
    (a.byteStart < a.byteEnd) &&
    match lookupStage cert.stages a.stageId, lookupLifetime cert.lifetimes a.bufId a.device with
    | some st, some lf =>
        (st.device == a.device) &&
        (a.byteEnd <= lf.sizeBytes) &&
        (lf.allocOrder <= st.localOrder) &&
        (st.localOrder <= lf.freeOrder)
    | _, _ => false)

/-- Validate edge endpoints and cross-device synchronization semantics. -/
def checkEdgeValid (cert : MultiGpuCert) (e : MultiGpuEdge) : Bool :=
  match lookupStage cert.stages e.src, lookupStage cert.stages e.dst with
  | some su, some sv =>
      match e.kind with
      | .localDep => su.device == sv.device
      | .streamEvent _ => su.device == sv.device
      | .collectiveSync cid =>
          match su.kind with
          | .collective d => (d.commId == cid) && d.participants.contains sv.device
          | _ => false
      | .p2pEvent tid =>
          (su.device != sv.device) &&
          (su.kind == .p2pSend sv.device tid) &&
          (sv.kind == .p2pRecv su.device tid)
  | _, _ => false

/-- Validate strict global rank witness across edges, same-stream local order,
    and barrier rank equality across all participants of each collective `commId`. -/
def checkDeadlockFreeRanks (cert : MultiGpuCert) : Bool :=
  -- 1. All explicit edges strictly increase global rank
  cert.edges.all (fun e =>
    checkEdgeValid cert e &&
    match rankOf cert.ranks e.src, rankOf cert.ranks e.dst with
    | some ru, some rv => ru < rv
    | _, _ => false) &&
  -- 2. All same-device, same-stream local orders strictly increase global rank
  cert.stages.all (fun s1 =>
    cert.stages.all (fun s2 =>
      if (s1.device == s2.device) && (s1.streamId == s2.streamId) && (s1.localOrder < s2.localOrder) then
        match rankOf cert.ranks s1.stageId, rankOf cert.ranks s2.stageId with
        | some r1, some r2 => r1 < r2
        | _, _ => false
      else
        true)) &&
  -- 3. All participating stages of the same collective `commId` share an identical barrier rank
  cert.stages.all (fun s1 =>
    cert.stages.all (fun s2 =>
      match s1.kind, s2.kind with
      | .collective d1, .collective d2 =>
          if d1.commId == d2.commId then
            match rankOf cert.ranks s1.stageId, rankOf cert.ranks s2.stageId with
            | some r1, some r2 => r1 == r2
            | _, _ => false
          else
            true
      | _, _ => true))

/-- Validate happens-before witness pairs `hbPairs` are sound w.r.t. `cert.edges` and strict rank. -/
def checkHbPairsSound (cert : MultiGpuCert) : Bool :=
  cert.hbPairs.all (fun p =>
    let u := p.1
    let v := p.2
    (match rankOf cert.ranks u, rankOf cert.ranks v with
     | some ru, some rv => ru < rv
     | _, _ => false) &&
    (hasDirectEdge cert u v ||
     cert.hbPairs.any (fun q => q.1 == u && hasDirectEdge cert q.2 v)))

/-- Check if two stages `u, v` are separated by an explicit matched collective or P2P
    synchronization stage along `hbPairs`. -/
def hasCrossDeviceSyncWitness (cert : MultiGpuCert) (u v : Nat) : Bool :=
  inHbPairs cert u v &&
  cert.stages.any (fun sync =>
    isSyncStageKind sync.kind &&
    ((sync.stageId == u) || inHbPairs cert u sync.stageId) &&
    ((sync.stageId == v) || inHbPairs cert sync.stageId v))

/-- Validate cross-device & same-device data-race freedom across all buffer accesses. -/
def checkRaceFree (cert : MultiGpuCert) : Bool :=
  cert.accesses.all (fun a =>
    cert.accesses.all (fun b =>
      if accessesConflict a b then
        if a.device == b.device then
          inHbPairs cert a.stageId b.stageId || inHbPairs cert b.stageId a.stageId
        else
          hasCrossDeviceSyncWitness cert a.stageId b.stageId ||
          hasCrossDeviceSyncWitness cert b.stageId a.stageId
      else
        true))

/-- Master compositional multi-GPU certificate validator. -/
def validateMultiGpuCert (cert : MultiGpuCert) : Bool :=
  checkTopology cert &&
  checkStagesWellFormed cert &&
  checkCollectiveMatching cert &&
  checkBufferLifetimes cert &&
  checkDeadlockFreeRanks cert &&
  checkHbPairsSound cert &&
  checkRaceFree cert


/-! ==========================================================================
    4. Soundness Proofs: Collective Matching, Race-Freedom & Deadlock Freedom
    ========================================================================== -/

private theorem bool_and_true_left {a b : Bool} (h : (a && b) = true) : a = true := by
  cases a <;> cases b <;> simp at h ⊢

private theorem bool_and_true_right {a b : Bool} (h : (a && b) = true) : b = true := by
  cases a <;> cases b <;> simp at h ⊢

private theorem list_all_mem {α : Type} {p : α → Bool} {xs : List α}
    (h : xs.all p = true) {x : α} (hx : x ∈ xs) : p x = true :=
  List.all_eq_true.mp h x hx

private theorem list_any_exists {α : Type} {p : α → Bool} {xs : List α}
    (h : xs.any p = true) : ∃ x ∈ xs, p x = true :=
  List.any_eq_true.mp h

/-- **Theorem 1 (`multiGpu_collective_matching`)**:
    Whenever `validateMultiGpuCert cert = true`:
      1. Every collective stage `s1` with descriptor `d1` has valid participants and divisible `elemCount`.
      2. Every participating rank `r ∈ d1.participants` executes a matching collective stage `t`
         with identical `(commOp, reduceKind, commId, groupId, participants, elemCount, dtype)`.
      3. For any two collectives `s1 (d1)` and `s2 (d2)` on rank `s1.device` with
         `s1.localOrder < s2.localOrder`, every shared participant `r ∈ d1.participants ∩ d2.participants`
         executes `d1` strictly before `d2` (`t1.localOrder < t2.localOrder`). -/
theorem multiGpu_collective_matching (cert : MultiGpuCert)
    (hval : validateMultiGpuCert cert = true) :
    ∀ s1 ∈ cert.stages, ∀ d1, s1.kind = .collective d1 →
      checkCollectiveDescValid cert.worldSize s1.device d1 = true ∧
      (∀ r ∈ d1.participants,
        ∃ t, findCollectiveStage cert.stages r d1.commId = some t ∧
             t.kind = .collective d1) ∧
      (∀ s2 ∈ cert.stages, ∀ d2, s2.kind = .collective d2 →
        s1.device = s2.device → s1.localOrder < s2.localOrder →
        ∀ r ∈ d1.participants, r ∈ d2.participants →
          ∃ t1 t2,
            findCollectiveStage cert.stages r d1.commId = some t1 ∧
            findCollectiveStage cert.stages r d2.commId = some t2 ∧
            t1.localOrder < t2.localOrder) := by
  unfold validateMultiGpuCert at hval
  have hcm : checkCollectiveMatching cert = true := by
    have h1 := bool_and_true_left hval
    have h2 := bool_and_true_left h1
    have h3 := bool_and_true_left h2
    have h4 := bool_and_true_left h3
    exact bool_and_true_right h4
  intro s1 hs1 d1 hkind1
  have hs1_ok := list_all_mem hcm hs1
  rw [hkind1] at hs1_ok
  dsimp at hs1_ok
  have hdesc_and_part := bool_and_true_left hs1_ok
  have hdesc_ok := bool_and_true_left hdesc_and_part
  have hpart_ok := bool_and_true_right hdesc_and_part
  have hord_ok := bool_and_true_right hs1_ok
  refine ⟨hdesc_ok, ?_, ?_⟩
  · intro r hr
    have htr := list_all_mem hpart_ok hr
    cases hf : findCollectiveStage cert.stages r d1.commId with
    | none => rw [hf] at htr; simp at htr
    | some t =>
      rw [hf] at htr
      dsimp at htr
      exact ⟨t, rfl, by simpa using htr⟩
  · intro s2 hs2 d2 hkind2 hdev hlt r hr1 hr2
    have hs2_ok := list_all_mem hord_ok hs2
    rw [hkind2] at hs2_ok
    dsimp at hs2_ok
    have hcond : ((s1.device == s2.device) && (s1.localOrder < s2.localOrder)) = true := by
      simp [hdev, hlt]
    rw [hcond] at hs2_ok
    dsimp at hs2_ok
    have hr_ok := list_all_mem hs2_ok hr1
    have hcont : d2.participants.contains r = true := by
      exact List.elem_eq_true_of_mem hr2
    rw [hcont] at hr_ok
    dsimp at hr_ok
    cases hf1 : findCollectiveStage cert.stages r d1.commId with
    | none => rw [hf1] at hr_ok; simp at hr_ok
    | some t1 =>
      cases hf2 : findCollectiveStage cert.stages r d2.commId with
      | none => rw [hf1, hf2] at hr_ok; simp at hr_ok
      | some t2 =>
        rw [hf1, hf2] at hr_ok
        dsimp at hr_ok
        exact ⟨t1, t2, rfl, rfl, by simpa using hr_ok⟩

/-- Direct happens-before relation defined by `cert.edges`. -/
def DirectEdgeRel (cert : MultiGpuCert) (u v : Nat) : Prop :=
  ∃ e ∈ cert.edges, e.src = u ∧ e.dst = v

/-- Transitive happens-before closure over `cert.edges`. -/
inductive HbReachable (cert : MultiGpuCert) : Nat → Nat → Prop where
  | single {u v : Nat} : DirectEdgeRel cert u v → HbReachable cert u v
  | snoc {u w v : Nat} : HbReachable cert u w → DirectEdgeRel cert w v → HbReachable cert u v

/-- Reflexive-transitive happens-before closure over `cert.edges`. -/
inductive HbReachableRefl (cert : MultiGpuCert) : Nat → Nat → Prop where
  | refl (u : Nat) : HbReachableRefl cert u u
  | step {u v : Nat} : HbReachable cert u v → HbReachableRefl cert u v

private theorem directEdge_of_hasDirectEdge {cert : MultiGpuCert} {u v : Nat}
    (h : hasDirectEdge cert u v = true) : DirectEdgeRel cert u v := by
  rcases list_any_exists h with ⟨e, he, hmatch⟩
  have h1 := bool_and_true_left hmatch
  have h2 := bool_and_true_right hmatch
  exact ⟨e, he, by simpa using h1, by simpa using h2⟩

private theorem edge_strict_rank {cert : MultiGpuCert}
    (hded : checkDeadlockFreeRanks cert = true) {u v : Nat}
    (hdir : DirectEdgeRel cert u v) :
    ∃ ru rv, rankOf cert.ranks u = some ru ∧ rankOf cert.ranks v = some rv ∧ ru < rv := by
  unfold checkDeadlockFreeRanks at hded
  have hedges := bool_and_true_left (bool_and_true_left hded)
  rcases hdir with ⟨e, he, hsrc, hdst⟩
  have he_ok := list_all_mem hedges he
  have hrank := bool_and_true_right he_ok
  rw [hsrc, hdst] at hrank
  cases hru : rankOf cert.ranks u with
  | none => rw [hru] at hrank; simp at hrank
  | some ru =>
    cases hrv : rankOf cert.ranks v with
    | none => rw [hru, hrv] at hrank; simp at hrank
    | some rv =>
      rw [hru, hrv] at hrank
      exact ⟨ru, rv, rfl, rfl, by simpa using hrank⟩

private theorem inHbPairs_of_mem {cert : MultiGpuCert} {p : Nat × Nat} (hp : p ∈ cert.hbPairs) :
    inHbPairs cert p.1 p.2 = true := by
  unfold inHbPairs
  exact List.any_eq_true.mpr ⟨p, hp, by simp⟩

/-- Every witness pair `(u, v) ∈ hbPairs` is a genuine transitive path in `cert.edges`. -/
theorem hbPairs_sound (cert : MultiGpuCert)
    (hded : checkDeadlockFreeRanks cert = true)
    (hhb : checkHbPairsSound cert = true) :
    ∀ u v, inHbPairs cert u v = true → HbReachable cert u v := by
  have haux : ∀ gap u v ru rv,
      inHbPairs cert u v = true →
      rankOf cert.ranks u = some ru →
      rankOf cert.ranks v = some rv →
      rv - ru ≤ gap →
      HbReachable cert u v := by
    intro gap
    induction gap with
    | zero =>
      intro u v ru rv hin hru hrv hgap
      rcases list_any_exists hin with ⟨p, hp, hpm⟩
      have hpu : p.1 = u := by simpa using bool_and_true_left hpm
      have hpv : p.2 = v := by simpa using bool_and_true_right hpm
      have hpok := list_all_mem hhb hp
      rw [hpu, hpv] at hpok
      dsimp at hpok
      have hrank := bool_and_true_left hpok
      rw [hru, hrv] at hrank
      dsimp at hrank
      have hlt : ru < rv := by simpa using hrank
      omega
    | succ g ih =>
      intro u v ru rv hin hru hrv hgap
      rcases list_any_exists hin with ⟨p, hp, hpm⟩
      have hpu : p.1 = u := by simpa using bool_and_true_left hpm
      have hpv : p.2 = v := by simpa using bool_and_true_right hpm
      have hpok := list_all_mem hhb hp
      rw [hpu, hpv] at hpok
      dsimp at hpok
      have hstep := bool_and_true_right hpok
      cases hdir : hasDirectEdge cert u v with
      | true => exact HbReachable.single (directEdge_of_hasDirectEdge hdir)
      | false =>
        rw [hdir] at hstep
        have hstep_any : cert.hbPairs.any (fun q => q.1 == u && hasDirectEdge cert q.2 v) = true := by
          cases h : cert.hbPairs.any (fun q => q.1 == u && hasDirectEdge cert q.2 v) with
          | true => rfl
          | false => rw [h] at hstep; cases hstep
        rcases list_any_exists hstep_any with ⟨q, hq, hqm⟩
        have hqu : q.1 = u := by simpa using bool_and_true_left hqm
        have hqv : hasDirectEdge cert q.2 v = true := bool_and_true_right hqm
        have hdir_qv : DirectEdgeRel cert q.2 v := directEdge_of_hasDirectEdge hqv
        rcases edge_strict_rank hded hdir_qv with ⟨rq, rv', hrq, hrv', hlt2⟩
        have hrv_eq : rv' = rv := by rw [hrv'] at hrv; injection hrv
        subst hrv_eq
        have hin_uq : inHbPairs cert u q.2 = true := by
          have htmp := inHbPairs_of_mem hq
          rwa [hqu] at htmp
        have hreach_uq : HbReachable cert u q.2 :=
          ih u q.2 ru rq hin_uq hru hrq (by omega)
        exact HbReachable.snoc hreach_uq hdir_qv
  intro u v hin
  rcases list_any_exists hin with ⟨p, hp, hpm⟩
  have hpu : p.1 = u := by simpa using bool_and_true_left hpm
  have hpv : p.2 = v := by simpa using bool_and_true_right hpm
  have hpok := list_all_mem hhb hp
  rw [hpu, hpv] at hpok
  dsimp at hpok
  have hrank := bool_and_true_left hpok
  cases hru : rankOf cert.ranks u with
  | none => rw [hru] at hrank; simp at hrank
  | some ru =>
    cases hrv : rankOf cert.ranks v with
    | none => rw [hru, hrv] at hrank; simp at hrank
    | some rv =>
      exact haux (rv - ru) u v ru rv hin hru hrv (Nat.le_refl _)

/-- **Theorem 2 (`multiGpu_no_cross_device_race`)**:
    Whenever `validateMultiGpuCert cert = true`, for ANY two conflicting accesses
    `a` on `dev_a` and `b` on `dev_b` with `dev_a ≠ dev_b` (overlapping byte ranges on the
    same buffer, at least one write), there exists an explicit matched synchronization stage
    `sync ∈ cert.stages` (a collective barrier or P2P send/recv event) separating `a` and `b`
    along a verified happens-before chain in `cert.edges`. -/
theorem multiGpu_no_cross_device_race (cert : MultiGpuCert)
    (hval : validateMultiGpuCert cert = true) :
    ∀ a ∈ cert.accesses, ∀ b ∈ cert.accesses,
      accessesConflict a b = true →
      a.device ≠ b.device →
      ∃ sync ∈ cert.stages,
        isSyncStageKind sync.kind = true ∧
        ((HbReachableRefl cert a.stageId sync.stageId ∧
          HbReachableRefl cert sync.stageId b.stageId ∧
          HbReachable cert a.stageId b.stageId) ∨
         (HbReachableRefl cert b.stageId sync.stageId ∧
          HbReachableRefl cert sync.stageId a.stageId ∧
          HbReachable cert b.stageId a.stageId)) := by
  unfold validateMultiGpuCert at hval
  have hrf : checkRaceFree cert = true := bool_and_true_right hval
  have hpre1 := bool_and_true_left hval
  have hhb : checkHbPairsSound cert = true := bool_and_true_right hpre1
  have hded : checkDeadlockFreeRanks cert = true := bool_and_true_right (bool_and_true_left hpre1)
  have hsound := hbPairs_sound cert hded hhb
  intro a ha b hb hconf hneq
  have hab := list_all_mem (list_all_mem hrf ha) hb
  rw [hconf] at hab
  dsimp at hab
  have hdev_false : (a.device == b.device) = false := by
    cases hbeq : (a.device == b.device) with
    | false => rfl
    | true => exact absurd (by simpa using hbeq) hneq
  rw [hdev_false] at hab
  dsimp at hab
  have extract_sync : ∀ u v, hasCrossDeviceSyncWitness cert u v = true →
      ∃ sync ∈ cert.stages,
        isSyncStageKind sync.kind = true ∧
        HbReachableRefl cert u sync.stageId ∧
        HbReachableRefl cert sync.stageId v ∧
        HbReachable cert u v := by
    intro u v hw
    unfold hasCrossDeviceSyncWitness at hw
    have huv := bool_and_true_left hw
    have hany := bool_and_true_right hw
    rcases list_any_exists hany with ⟨sync, hsync_mem, hsync_ok⟩
    have hk_and_u := bool_and_true_left hsync_ok
    have hk := bool_and_true_left hk_and_u
    have hu_sync := bool_and_true_right hk_and_u
    have hsync_v := bool_and_true_right hsync_ok
    have h1 : HbReachableRefl cert u sync.stageId := by
      cases heq : (sync.stageId == u) with
      | true =>
        have hsu : sync.stageId = u := by simpa using heq
        rw [hsu]; exact HbReachableRefl.refl u
      | false =>
        rw [heq] at hu_sync; simp at hu_sync
        exact HbReachableRefl.step (hsound u sync.stageId hu_sync)
    have h2 : HbReachableRefl cert sync.stageId v := by
      cases heq : (sync.stageId == v) with
      | true =>
        have hsv : sync.stageId = v := by simpa using heq
        rw [hsv]; exact HbReachableRefl.refl v
      | false =>
        rw [heq] at hsync_v; simp at hsync_v
        exact HbReachableRefl.step (hsound sync.stageId v hsync_v)
    exact ⟨sync, hsync_mem, hk, h1, h2, hsound u v huv⟩
  cases hcase : hasCrossDeviceSyncWitness cert a.stageId b.stageId with
  | true =>
    rcases extract_sync a.stageId b.stageId hcase with ⟨sync, hm, hk, h1, h2, h3⟩
    exact ⟨sync, hm, hk, Or.inl ⟨h1, h2, h3⟩⟩
  | false =>
    rw [hcase] at hab
    simp at hab
    rcases extract_sync b.stageId a.stageId hab with ⟨sync, hm, hk, h1, h2, h3⟩
    exact ⟨sync, hm, hk, Or.inr ⟨h1, h2, h3⟩⟩


/-! ==========================================================================
    5. Combined Wait-For Graph Acyclicity & Deadlock Freedom Under Runtime Progress
    ========================================================================== -/

/-- One strict wait-for step `u → v` (`v` waits for `u` to complete):
    - an explicit edge `(u, v) ∈ cert.edges` (`localDep`, `streamEvent`, `collectiveSync`, `p2pEvent`), OR
    - same-device, same-stream sequential execution order (`s1.localOrder < s2.localOrder`), OR
    - cross-rank collective barrier transit: `u` precedes collective `cid` on rank `r1`,
      and `v` is another participant stage of collective `cid` on rank `r2` (so `rank(u) < rank(s1) = rank(v)`). -/
inductive StrictWaitStep (cert : MultiGpuCert) : Nat → Nat → Prop where
  | edge {u v : Nat} : DirectEdgeRel cert u v → StrictWaitStep cert u v
  | streamOrder {s1 s2 : MultiGpuStage} :
      s1 ∈ cert.stages → s2 ∈ cert.stages →
      s1.device = s2.device → s1.streamId = s2.streamId →
      s1.localOrder < s2.localOrder →
      StrictWaitStep cert s1.stageId s2.stageId
  | collectiveBarrierStep {u : Nat} {s1 s2 : MultiGpuStage} {d1 d2 : CollectiveDesc} :
      DirectEdgeRel cert u s1.stageId →
      s1 ∈ cert.stages → s2 ∈ cert.stages →
      s1.kind = .collective d1 → s2.kind = .collective d2 →
      d1.commId = d2.commId →
      StrictWaitStep cert u s2.stageId

/-- Non-empty path in the combined multi-GPU wait-for graph. -/
inductive WaitPath (cert : MultiGpuCert) : Nat → Nat → Prop where
  | single {u v : Nat} : StrictWaitStep cert u v → WaitPath cert u v
  | trans {u w v : Nat} : WaitPath cert u w → StrictWaitStep cert w v → WaitPath cert u v

/-- Every `StrictWaitStep` strictly increases the global topological rank witness. -/
theorem strictWaitStep_increases_rank (cert : MultiGpuCert)
    (hded : checkDeadlockFreeRanks cert = true) {u v : Nat}
    (hstep : StrictWaitStep cert u v) :
    ∃ ru rv, rankOf cert.ranks u = some ru ∧ rankOf cert.ranks v = some rv ∧ ru < rv := by
  cases hstep with
  | edge hdir => exact edge_strict_rank hded hdir
  | streamOrder hs1 hs2 hdev hstr hlt =>
    unfold checkDeadlockFreeRanks at hded
    have hstream := bool_and_true_right (bool_and_true_left hded)
    have hok := list_all_mem (list_all_mem hstream hs1) hs2
    simp [hdev, hstr, hlt] at hok
    cases hr1 : rankOf cert.ranks _ with
    | none => rw [hr1] at hok; simp at hok
    | some r1 =>
      cases hr2 : rankOf cert.ranks _ with
      | none => rw [hr1, hr2] at hok; simp at hok
      | some r2 =>
        rw [hr1, hr2] at hok
        exact ⟨r1, r2, rfl, rfl, by simpa using hok⟩
  | @collectiveBarrierStep u s1 s2 d1 d2 hdir hs1 hs2 hk1 hk2 hcid =>
    rcases edge_strict_rank hded hdir with ⟨ru, r1, hru, hr1, hlt⟩
    unfold checkDeadlockFreeRanks at hded
    have hcoll := bool_and_true_right hded
    have hok := list_all_mem (list_all_mem hcoll hs1) hs2
    rw [hk1, hk2] at hok
    simp [hcid, hr1] at hok
    cases hr2 : rankOf cert.ranks s2.stageId with
    | none => rw [hr2] at hok; simp at hok
    | some r2 =>
      rw [hr2] at hok
      have heq : r1 = r2 := by simpa using hok
      subst heq
      exact ⟨ru, r1, hru, rfl, hlt⟩

/-- Every non-empty `WaitPath` strictly increases the global topological rank witness. -/
theorem waitPath_increases_rank (cert : MultiGpuCert)
    (hded : checkDeadlockFreeRanks cert = true) {u v : Nat}
    (hpath : WaitPath cert u v) :
    ∃ ru rv, rankOf cert.ranks u = some ru ∧ rankOf cert.ranks v = some rv ∧ ru < rv := by
  induction hpath with
  | single hstep => exact strictWaitStep_increases_rank cert hded hstep
  | trans _ hstep ih =>
    rcases ih with ⟨ru, rw1, hru, hrw1, hlt1⟩
    rcases strictWaitStep_increases_rank cert hded hstep with ⟨rw2, rv, hrw2, hrv, hlt2⟩
    have heq : rw1 = rw2 := by rw [hrw1] at hrw2; injection hrw2
    subst heq
    exact ⟨ru, rv, hru, hrv, Nat.lt_trans hlt1 hlt2⟩

/-- Explicit runtime progress assumptions under which acyclicity + collective matching
    guarantee finite completion of every stage across all devices:
    1. Every stage completes once all its strict wait-for predecessors (`StrictWaitStep`) have completed.
       (This captures: finite local kernel termination, NCCL/P2P/host-staged collective progress once
       all matched participants arrive, and CUDA event delivery once producer completes.) -/
structure CollectiveRuntimeProgress (cert : MultiGpuCert) (Completed : Nat → Prop) : Prop where
  stageCompletesWhenDepsDone :
    ∀ s ∈ cert.stages,
      (∀ u, StrictWaitStep cert u s.stageId → Completed u) →
      Completed s.stageId

/-- **Theorem 3 (`multiGpu_deadlock_free`)**:
    Whenever `validateMultiGpuCert cert = true`:
      1. The combined multi-GPU wait-for graph (local deps + stream order + collective barriers + P2P)
         is strictly acyclic (`∀ u, ¬ WaitPath cert u u`).
      2. Under explicit `CollectiveRuntimeProgress` assumptions, EVERY stage `s ∈ cert.stages`
         completes in finite steps (no deadlock, no indefinite wait)! -/
theorem multiGpu_deadlock_free (cert : MultiGpuCert)
    (hval : validateMultiGpuCert cert = true) :
    (∀ u, ¬ WaitPath cert u u) ∧
    (∀ (Completed : Nat → Prop),
      CollectiveRuntimeProgress cert Completed →
      ∀ s ∈ cert.stages, Completed s.stageId) := by
  unfold validateMultiGpuCert at hval
  have hpre := bool_and_true_left (bool_and_true_left hval)
  have hded : checkDeadlockFreeRanks cert = true := bool_and_true_right hpre
  have hwf : checkStagesWellFormed cert = true :=
    bool_and_true_right (bool_and_true_left (bool_and_true_left (bool_and_true_left hpre)))
  constructor
  · intro u hcyc
    rcases waitPath_increases_rank cert hded hcyc with ⟨r1, r2, hr1, hr2, hlt⟩
    have heq : r1 = r2 := by rw [hr1] at hr2; injection hr2
    omega
  · intro Completed hprog
    -- Prove by strong induction on global topological rank `r`
    have hbyRank : ∀ r s, s ∈ cert.stages → rankOf cert.ranks s.stageId = some r →
        Completed s.stageId := by
      intro r
      induction r using Nat.strongRecOn with
      | ind r ih =>
        intro s hs hrank_s
        apply hprog.stageCompletesWhenDepsDone s hs
        intro u hwait
        rcases strictWaitStep_increases_rank cert hded hwait with ⟨ru, rs, hru, hrs, hlt⟩
        have heq : rs = r := by rw [hrs] at hrank_s; injection hrank_s
        subst heq
        -- Prove `u` corresponds to a stage in `cert.stages`
        have hu_stage : ∃ su ∈ cert.stages, su.stageId = u := by
          have hstage_ids : checkStageIdsLoop cert.worldSize cert.stages 0 = true :=
            bool_and_true_right (bool_and_true_left hwf)
          have hlen_eq : cert.ranks.length = cert.stages.length := by
            have hl := bool_and_true_right hwf
            simpa using hl
          have hu_lt : u < cert.stages.length := by
            unfold rankOf at hru
            have hlt_r : u < cert.ranks.length := by
              cases Nat.lt_or_ge u cert.ranks.length with
              | inl h => exact h
              | inr hge =>
                rw [List.getElem?_eq_none hge] at hru
                cases hru
            omega
          -- Every index `k < stages.length` has stage with `stageId = k`
          have hidx_mem : ∀ (xs : List MultiGpuStage) (base k : Nat),
              checkStageIdsLoop cert.worldSize xs base = true →
              k < xs.length →
              ∃ sx ∈ xs, sx.stageId = base + k := by
            intro xs
            induction xs with
            | nil => intro _ _ _ hk; cases hk
            | cons hd tl iht =>
              intro base k hloop hk
              unfold checkStageIdsLoop at hloop
              have hhd := bool_and_true_left (bool_and_true_left hloop)
              have htl := bool_and_true_right hloop
              cases k with
              | zero =>
                exact ⟨hd, List.Mem.head _, by simpa using hhd⟩
              | succ k' =>
                have hk' : k' < tl.length := by simp at hk; omega
                rcases iht (base + 1) k' htl hk' with ⟨sx, hmem, hsid⟩
                exact ⟨sx, List.Mem.tail _ hmem, by omega⟩
          rcases hidx_mem cert.stages 0 u hstage_ids hu_lt with ⟨su, hmem, hsid⟩
          exact ⟨su, hmem, by omega⟩
        rcases hu_stage with ⟨su, hsu_mem, hsu_id⟩
        rw [← hsu_id] at hru ⊢
        exact ih ru hlt su hsu_mem hru
    intro s hs
    have hlen_eq : cert.ranks.length = cert.stages.length := by
      have hl := bool_and_true_right hwf
      simpa using hl
    have hstage_ids : checkStageIdsLoop cert.worldSize cert.stages 0 = true :=
      bool_and_true_right (bool_and_true_left hwf)
    have hsid_lt : ∀ (xs : List MultiGpuStage) (base : Nat),
        checkStageIdsLoop cert.worldSize xs base = true →
        ∀ x ∈ xs, x.stageId < base + xs.length := by
      intro xs
      induction xs with
      | nil => intro _ _ _ hx; cases hx
      | cons hd tl iht =>
        intro base hloop x hx
        unfold checkStageIdsLoop at hloop
        have hhd : hd.stageId = base := by simpa using bool_and_true_left (bool_and_true_left hloop)
        have htl := bool_and_true_right hloop
        cases hx with
        | head => simp; omega
        | tail _ hm =>
          have h := iht (base + 1) htl x hm
          simp; omega
    have hlt_s : s.stageId < cert.ranks.length := by
      have h := hsid_lt cert.stages 0 hstage_ids s hs
      omega
    cases hrs : rankOf cert.ranks s.stageId with
    | none =>
      unfold rankOf at hrs
      rw [List.getElem?_eq_getElem hlt_s] at hrs
      cases hrs
    | some r => exact hbyRank r s hs hrs


/-! ==========================================================================
    6. Positive Witness & Adversarial Negative `rfl` Smoke Theorems
    ========================================================================== -/

private def arDesc0 : CollectiveDesc :=
  { commId := 0, commOp := .allReduce, reduceKind := .sum,
    groupId := 0, participants := [0, 1], elemCount := 1024, dtype := .f32 }

private def rsDesc1 : CollectiveDesc :=
  { commId := 1, commOp := .reduceScatter, reduceKind := .sum,
    groupId := 0, participants := [0, 1], elemCount := 1024, dtype := .f32 }

private def agDesc2 : CollectiveDesc :=
  { commId := 2, commOp := .allGather, reduceKind := .sum,
    groupId := 0, participants := [0, 1], elemCount := 1024, dtype := .f32 }

/-- Valid 2-GPU Tensor-Parallel MLP certificate with `allReduce` + `reduceScatter` + `allGather`,
    explicit NVLink/PCIe topology, buffer lifetimes, and cross-device sync edges. -/
def tpMlp2GpuCert : MultiGpuCert :=
  { worldSize := 2
    topology := [
      { src := 0, dst := 1, kind := .nvlink, bwGbps := 300 },
      { src := 1, dst := 0, kind := .nvlink, bwGbps := 300 }
    ]
    groups := [{ groupId := 0, participants := [0, 1] }]
    stages := [
      -- Stage 0: dev 0 col+row MLP GEMM
      { stageId := 0, device := 0, localOrder := 0, streamId := 0, kind := .compute },
      -- Stage 1: dev 1 col+row MLP GEMM
      { stageId := 1, device := 1, localOrder := 0, streamId := 0, kind := .compute },
      -- Stage 2: dev 0 allReduce(0)
      { stageId := 2, device := 0, localOrder := 1, streamId := 1, kind := .collective arDesc0 },
      -- Stage 3: dev 1 allReduce(0)
      { stageId := 3, device := 1, localOrder := 1, streamId := 1, kind := .collective arDesc0 },
      -- Stage 4: dev 0 reduceScatter(1)
      { stageId := 4, device := 0, localOrder := 2, streamId := 1, kind := .collective rsDesc1 },
      -- Stage 5: dev 1 reduceScatter(1)
      { stageId := 5, device := 1, localOrder := 2, streamId := 1, kind := .collective rsDesc1 },
      -- Stage 6: dev 0 allGather(2)
      { stageId := 6, device := 0, localOrder := 3, streamId := 1, kind := .collective agDesc2 },
      -- Stage 7: dev 1 allGather(2)
      { stageId := 7, device := 1, localOrder := 3, streamId := 1, kind := .collective agDesc2 },
      -- Stage 8: dev 0 consumer epilogue reading reduced buffer
      { stageId := 8, device := 0, localOrder := 4, streamId := 0, kind := .compute },
      -- Stage 9: dev 1 consumer epilogue reading reduced buffer
      { stageId := 9, device := 1, localOrder := 4, streamId := 0, kind := .compute }
    ]
    edges := [
      { src := 0, dst := 2, kind := .streamEvent 0 },
      { src := 1, dst := 3, kind := .streamEvent 1 },
      { src := 2, dst := 4, kind := .collectiveSync 0 },
      { src := 3, dst := 5, kind := .collectiveSync 0 },
      { src := 2, dst := 5, kind := .collectiveSync 0 },
      { src := 3, dst := 4, kind := .collectiveSync 0 },
      { src := 4, dst := 6, kind := .collectiveSync 1 },
      { src := 5, dst := 7, kind := .collectiveSync 1 },
      { src := 6, dst := 8, kind := .collectiveSync 2 },
      { src := 7, dst := 9, kind := .collectiveSync 2 },
      { src := 6, dst := 9, kind := .collectiveSync 2 },
      { src := 7, dst := 8, kind := .collectiveSync 2 }
    ]
    lifetimes := [
      { bufId := 0, ownerDevice := 0, allocOrder := 0, freeOrder := 4, sizeBytes := 4096 },
      { bufId := 0, ownerDevice := 1, allocOrder := 0, freeOrder := 4, sizeBytes := 4096 }
    ]
    accesses := [
      { stageId := 0, device := 0, bufId := 0, isWrite := true,  byteStart := 0, byteEnd := 4096 },
      { stageId := 9, device := 1, bufId := 0, isWrite := false, byteStart := 0, byteEnd := 4096 }
    ]
    ranks := [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    hbPairs := [
      (0, 2), (2, 4), (4, 6), (6, 9),
      (0, 4), (0, 6), (0, 9), (2, 6), (2, 9), (4, 9)
    ]
  }

/-- Positive `rfl` smoke theorem: valid 2-GPU TP-MLP certificate passes all checks. -/
theorem tp_mlp_2gpu_valid : validateMultiGpuCert tpMlp2GpuCert = true := rfl

private def arDesc1 : CollectiveDesc :=
  { commId := 1, commOp := .allReduce, reduceKind := .sum,
    groupId := 0, participants := [0, 1], elemCount := 1024, dtype := .f32 }

/-- Adversarial Certificate 1: Rank-order inversion deadlock (`rank 0: AR0 -> AR1`, `rank 1: AR1 -> AR0`). -/
def badRankOrderDeadlockCert : MultiGpuCert :=
  { worldSize := 2
    topology := [{ src := 0, dst := 1, kind := .nvlink, bwGbps := 300 }]
    groups := [{ groupId := 0, participants := [0, 1] }]
    stages := [
      { stageId := 0, device := 0, localOrder := 0, streamId := 1, kind := .collective arDesc0 },
      { stageId := 1, device := 0, localOrder := 1, streamId := 1, kind := .collective arDesc1 },
      { stageId := 2, device := 1, localOrder := 0, streamId := 1, kind := .collective arDesc1 },
      { stageId := 3, device := 1, localOrder := 1, streamId := 1, kind := .collective arDesc0 }
    ]
    edges := []
    lifetimes := []
    accesses := []
    ranks := [0, 1, 1, 0]
    hbPairs := []
  }

/-- Negative `rfl` rejection: rank-order inversion (`rank 0: AR0->AR1, rank 1: AR1->AR0`) MUST fail. -/
theorem reject_mismatched_rank_order :
    validateMultiGpuCert badRankOrderDeadlockCert = false := rfl

/-- Adversarial Certificate 2: Missing participant rank (rank 1 omits `AR0`). -/
def badMissingParticipantCert : MultiGpuCert :=
  { worldSize := 2
    topology := [{ src := 0, dst := 1, kind := .pcie, bwGbps := 32 }]
    groups := [{ groupId := 0, participants := [0, 1] }]
    stages := [
      { stageId := 0, device := 0, localOrder := 0, streamId := 1, kind := .collective arDesc0 },
      { stageId := 1, device := 1, localOrder := 0, streamId := 0, kind := .compute }
    ]
    edges := []
    lifetimes := []
    accesses := []
    ranks := [0, 0]
    hbPairs := []
  }

/-- Negative `rfl` rejection: missing participant rank in collective MUST fail. -/
theorem reject_missing_participant :
    validateMultiGpuCert badMissingParticipantCert = false := rfl

private def arDesc0WrongCount : CollectiveDesc :=
  { commId := 0, commOp := .allReduce, reduceKind := .sum,
    groupId := 0, participants := [0, 1], elemCount := 512, dtype := .f32 }

/-- Adversarial Certificate 3: Mismatched element count (`rank 0: 1024`, `rank 1: 512`). -/
def badElemCountCert : MultiGpuCert :=
  { worldSize := 2
    topology := [{ src := 0, dst := 1, kind := .pcie, bwGbps := 32 }]
    groups := [{ groupId := 0, participants := [0, 1] }]
    stages := [
      { stageId := 0, device := 0, localOrder := 0, streamId := 1, kind := .collective arDesc0 },
      { stageId := 1, device := 1, localOrder := 0, streamId := 1, kind := .collective arDesc0WrongCount }
    ]
    edges := []
    lifetimes := []
    accesses := []
    ranks := [0, 0]
    hbPairs := []
  }

/-- Negative `rfl` rejection: mismatched collective element count across ranks MUST fail. -/
theorem reject_mismatched_elem_count :
    validateMultiGpuCert badElemCountCert = false := rfl

/-- Adversarial Certificate 4: Unsynchronized cross-device memory race (write on dev 0, read on dev 1). -/
def badCrossDeviceRaceCert : MultiGpuCert :=
  { worldSize := 2
    topology := [{ src := 0, dst := 1, kind := .hostStaged, bwGbps := 16 }]
    groups := [{ groupId := 0, participants := [0, 1] }]
    stages := [
      { stageId := 0, device := 0, localOrder := 0, streamId := 0, kind := .compute },
      { stageId := 1, device := 1, localOrder := 0, streamId := 0, kind := .compute }
    ]
    edges := []
    lifetimes := [
      { bufId := 0, ownerDevice := 0, allocOrder := 0, freeOrder := 1, sizeBytes := 4096 },
      { bufId := 0, ownerDevice := 1, allocOrder := 0, freeOrder := 1, sizeBytes := 4096 }
    ]
    accesses := [
      { stageId := 0, device := 0, bufId := 0, isWrite := true,  byteStart := 0, byteEnd := 4096 },
      { stageId := 1, device := 1, bufId := 0, isWrite := false, byteStart := 0, byteEnd := 4096 }
    ]
    ranks := [0, 0]
    hbPairs := []
  }

/-- Negative `rfl` rejection: unsynchronized cross-device memory race MUST fail. -/
theorem reject_cross_device_race :
    validateMultiGpuCert badCrossDeviceRaceCert = false := rfl

end Bean.Verified.MultiGPU
