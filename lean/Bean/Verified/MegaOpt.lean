/-!
# Bean.Verified.MegaOpt — Machine-Checked Exact 1.00x MegaGraph Fusion-Cut Optimality (Bean v0.5 P4-12b)

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
standard Lean kernel axioms only: `propext`, `Classical.choice`, `Quot.sound`).

Formalizes and proves exact `1.00x` (and general `epsNum / epsDen`) optimality of
Megakernel DAG fusion-cut partitions over `MegaOptGraph` (`numNodes ≤ 64`):
  1. `MegaOptGraph`, `MegaCostParams`, `MegaPartition`.
  2. `ValidPartition`:
       - Segment index bounds (`segOf.length = numNodes`, `segOf[v] < numSegs`, `numSegs ≤ numNodes`)
       - Topological acyclicity (`segOf[u] ≤ segOf[v]` for every edge `(u, v)`)
       - Extern node singleton isolation (`isExtern[u] = true → ∀ v ≠ u, segOf[u] ≠ segOf[v]`)
       - Per-segment SMEM sum (`≤ smemCapBytes`) and register peak (`≤ regCap`) capacity bounds
  3. `evalMegaCost`:
       - Cut-edge HBM traffic (`hbmByteWeight * 2 * outputBytes[u]` per cut edge `segOf[u] < segOf[v]`)
       - Kernel launch overhead (`numSegs * kernelLaunchPenalty`)
       - Persistent/cross-segment barrier overhead (`(numSegs - 1) * persistentBarrierPenalty`)
  4. Sound optimistic lower bound `megaLowerBound` (committed cut edges + unavoidable
     extern-incident cut edges + lower bound on segment count from opened segments,
     remaining isolated externs, and SMEM capacity floor) with machine-checked soundness
     `megaLowerBound_sound`.
  5. Compact `MegaCertTree` with cutoff-pruned branching and kernel-reducible verifier
     `verifyMegaCert`, plus master theorem `verifyMegaCert_sound`.
-/

namespace Bean.Verified.MegaOpt

/-! ==========================================================================
    1. Pure-Integer Helpers & List Lemmas
    ========================================================================== -/

/-- Exact integer ceiling division `⌈a / b⌉` (returns 0 if `b = 0`). -/
def ceilDiv (a b : Nat) : Nat :=
  if b == 0 then 0 else (a + b - 1) / b

/-- Safe `Nat` lookup with default `0`. -/
def listGetNat (xs : List Nat) (i : Nat) : Nat :=
  xs.getD i 0

/-- Safe `Bool` lookup with default `false`. -/
def listGetBool (xs : List Bool) (i : Nat) : Bool :=
  xs.getD i false

theorem listGetNat_eq_of_getElem? {xs ys : List Nat} {i : Nat}
    (h : xs[i]? = ys[i]?) : listGetNat xs i = listGetNat ys i := by
  simp [listGetNat, List.getD_eq_getElem?_getD, h]

theorem listGetNat_mem_of_lt {xs : List Nat} {i : Nat} (h : i < xs.length) :
    listGetNat xs i ∈ xs := by
  have hget : xs[i]? = some xs[i] := List.getElem?_eq_getElem h
  simp only [listGetNat, List.getD_eq_getElem?_getD, hget, Option.getD_some]
  exact List.getElem_mem h

theorem listGetNat_append_left {xs ys : List Nat} {i : Nat} (h : i < xs.length) :
    listGetNat (xs ++ ys) i = listGetNat xs i := by
  apply listGetNat_eq_of_getElem?
  exact List.getElem?_append_left h

theorem foldl_add_ge_init {α : Type} (f : α → Nat) (xs : List α) (init : Nat) :
    init ≤ xs.foldl (fun acc x => acc + f x) init := by
  induction xs generalizing init with
  | nil => exact Nat.le_refl init
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    exact Nat.le_trans (Nat.le_add_right init (f hd)) (ih (init + f hd))

theorem foldl_add_shift {α : Type} (f : α → Nat) (xs : List α) (init : Nat) :
    xs.foldl (fun acc x => acc + f x) init = init + xs.foldl (fun acc x => acc + f x) 0 := by
  induction xs generalizing init with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [ih (init + f hd), ih (f hd)]
    omega

theorem foldl_add_mono {α : Type} (f g : α → Nat) (xs : List α) (init1 init2 : Nat)
    (hInit : init1 ≤ init2) (hFg : ∀ x ∈ xs, f x ≤ g x) :
    xs.foldl (fun acc x => acc + f x) init1 ≤ xs.foldl (fun acc x => acc + g x) init2 := by
  induction xs generalizing init1 init2 with
  | nil => exact hInit
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    have hHd : f hd ≤ g hd := hFg hd (List.Mem.head tl)
    exact ih (init1 + f hd) (init2 + g hd) (Nat.add_le_add hInit hHd)
      (fun x hx => hFg x (List.Mem.tail hd hx))

theorem foldl_max_ge_init {α : Type} (f : α → Nat) (xs : List α) (init : Nat) :
    init ≤ xs.foldl (fun acc x => max acc (f x)) init := by
  induction xs generalizing init with
  | nil => exact Nat.le_refl init
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    exact Nat.le_trans (Nat.le_max_left init (f hd)) (ih (max init (f hd)))

theorem foldl_max_le_iff {α : Type} (f : α → Nat) (xs : List α) (init bound : Nat) :
    xs.foldl (fun acc x => max acc (f x)) init ≤ bound ↔
    (init ≤ bound ∧ ∀ x ∈ xs, f x ≤ bound) := by
  induction xs generalizing init with
  | nil =>
    simp
  | cons hd tl ih =>
    simp only [List.foldl_cons, ih, Nat.max_le]
    constructor
    · intro ⟨⟨hi, hhd⟩, htl⟩
      refine ⟨hi, fun x hx => ?_⟩
      cases hx with
      | head => exact hhd
      | tail _ hmem => exact htl x hmem
    · intro ⟨hi, hall⟩
      exact ⟨⟨hi, hall hd (List.Mem.head tl)⟩, fun x hx => hall x (List.Mem.tail hd hx)⟩

theorem foldl_max_mono {α : Type} (f g : α → Nat) (xs : List α) (init1 init2 : Nat)
    (hInit : init1 ≤ init2) (hFg : ∀ x ∈ xs, f x ≤ g x) :
    xs.foldl (fun acc x => max acc (f x)) init1 ≤ xs.foldl (fun acc x => max acc (g x)) init2 := by
  induction xs generalizing init1 init2 with
  | nil => exact hInit
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    have hHd : f hd ≤ g hd := hFg hd (List.Mem.head tl)
    have hMax : max init1 (f hd) ≤ max init2 (g hd) :=
      Nat.max_le.2 ⟨Nat.le_trans hInit (Nat.le_max_left _ _), Nat.le_trans hHd (Nat.le_max_right _ _)⟩
    exact ih (max init1 (f hd)) (max init2 (g hd)) hMax
      (fun x hx => hFg x (List.Mem.tail hd hx))

/-- Pure core Lean 4 pigeonhole length bound: any `Nodup` list `xs` whose elements all
    appear in `ys` has `xs.length ≤ ys.length`. -/
theorem nodup_length_le_of_subset {xs ys : List Nat}
    (hNd : xs.Nodup) (hSub : ∀ x ∈ xs, x ∈ ys) :
    xs.length ≤ ys.length := by
  induction xs generalizing ys with
  | nil => exact Nat.zero_le _
  | cons a tl ih =>
    rw [List.nodup_cons] at hNd
    rcases hNd with ⟨hNotMem, hNdTl⟩
    have haMem : a ∈ ys := hSub a (List.Mem.head tl)
    have hSubTl : ∀ x ∈ tl, x ∈ ys.erase a := by
      intro x hx
      have hne : x ≠ a := fun hEq => hNotMem (hEq ▸ hx)
      have hxYs : x ∈ ys := hSub x (List.Mem.tail a hx)
      exact (List.mem_erase_of_ne hne).2 hxYs
    have hLenTl := ih hNdTl hSubTl
    have hEraseLen : (ys.erase a).length = ys.length - 1 := List.length_erase_of_mem haMem
    have hYsPos : 0 < ys.length := List.length_pos_of_mem haMem
    simp only [List.length_cons]
    omega

/-- Any `Nodup` list of `Nat`s strictly less than `m` has length `≤ m`. -/
theorem nodup_lt_length_le {xs : List Nat} {m : Nat}
    (hNd : xs.Nodup) (hLt : ∀ x ∈ xs, x < m) :
    xs.length ≤ m := by
  have hSub : ∀ x ∈ xs, x ∈ List.range m := fun x hx => List.mem_range.2 (hLt x hx)
  have hLe := nodup_length_le_of_subset hNd hSub
  rw [List.length_range] at hLe
  exact hLe

theorem list_range_append_prefix (m n : Nat) (h : m ≤ n) :
    ∃ suf, List.range n = List.range m ++ suf := by
  refine ⟨(List.range (n - m)).map (m + ·), ?_⟩
  have hEq : m + (n - m) = n := by omega
  rw [← List.range_add, hEq]

/-- Pure recursive duplicate removal on `List Nat`. -/
def dedupNat : List Nat → List Nat
  | [] => []
  | a :: tl =>
    let rest := dedupNat tl
    if rest.any (fun x => decide (x = a)) then rest else a :: rest

theorem mem_of_mem_dedupNat {xs : List Nat} {x : Nat} (h : x ∈ dedupNat xs) : x ∈ xs := by
  induction xs with
  | nil => simp [dedupNat] at h
  | cons a tl ih =>
    simp only [dedupNat] at h
    split at h
    · exact List.Mem.tail a (ih h)
    · cases h with
      | head => exact List.Mem.head tl
      | tail _ hmem => exact List.Mem.tail a (ih hmem)

theorem nodup_dedupNat (xs : List Nat) : (dedupNat xs).Nodup := by
  induction xs with
  | nil => simp [dedupNat]
  | cons a tl ih =>
    simp only [dedupNat]
    split
    · exact ih
    · rename_i hNot
      rw [List.nodup_cons]
      refine ⟨fun ha => ?_, ih⟩
      have hAny : (dedupNat tl).any (fun x => decide (x = a)) = true :=
        List.any_eq_true.2 ⟨a, ha, decide_eq_true rfl⟩
      exact hNot hAny

theorem nodup_filter_self {α : Type} (p : α → Bool) {xs : List α} (hNd : xs.Nodup) :
    (xs.filter p).Nodup := by
  induction xs with
  | nil => simp
  | cons a tl ih =>
    rw [List.nodup_cons] at hNd
    simp only [List.filter_cons]
    cases p a
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact ih hNd.2
    · simp only [↓reduceIte, List.nodup_cons]
      refine ⟨fun ha => hNd.1 (List.mem_filter.1 ha).1, ih hNd.2⟩

theorem nodup_map_inj {α β : Type} {f : α → β} {xs : List α}
    (hInj : ∀ u ∈ xs, ∀ v ∈ xs, f u = f v → u = v) (hNd : xs.Nodup) :
    (xs.map f).Nodup := by
  induction xs with
  | nil => simp
  | cons a tl ih =>
    rw [List.nodup_cons] at hNd
    simp only [List.map_cons, List.nodup_cons]
    refine ⟨fun hMem => ?_, ih (fun u hu v hv => hInj u (List.Mem.tail a hu) v (List.Mem.tail a hv)) hNd.2⟩
    rcases List.mem_map.1 hMem with ⟨b, hb, hEq⟩
    have hba : b = a := hInj b (List.Mem.tail a hb) a (List.Mem.head tl) hEq
    exact hNd.1 (hba ▸ hb)

theorem sizeOf_getElem_lt {α : Type} [SizeOf α] (xs : List α) (i : Nat) (hi : i < xs.length) :
    sizeOf xs[i] < sizeOf xs := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons a tl ih =>
    cases i with
    | zero =>
      simp only [List.getElem_cons_zero, List.cons.sizeOf_spec]
      omega
    | succ k =>
      simp only [List.length_cons] at hi
      simp only [List.getElem_cons_succ, List.cons.sizeOf_spec]
      have hSub := ih k (by omega)
      omega

theorem list_eq_of_length_and_getElem? {xs ys : List Nat}
    (hLen : xs.length = ys.length)
    (hElem : ∀ i, i < xs.length → ys[i]? = xs[i]?) :
    ys = xs := by
  apply List.ext_getElem
  · omega
  · intro i h1 h2
    have h := hElem i h2
    rw [List.getElem?_eq_getElem h1, List.getElem?_eq_getElem h2] at h
    exact Option.some.inj h

/-! ==========================================================================
    2. MegaOptGraph, MegaCostParams, MegaPartition & ValidPartition
    ========================================================================== -/

/-- Fusion-cut optimization graph over at most 64 topologically indexed nodes. -/
structure MegaOptGraph where
  numNodes    : Nat
  edges       : List (Nat × Nat)
  isExtern    : List Bool
  smemBytes   : List Nat
  regEst      : List Nat
  outputBytes : List Nat
  deriving DecidableEq, Repr, BEq

/-- Cost and hardware capacity parameters for Megakernel fusion-cut optimality. -/
structure MegaCostParams where
  hbmByteWeight            : Nat
  kernelLaunchPenalty      : Nat
  persistentBarrierPenalty : Nat
  smemCapBytes             : Nat
  regCap                   : Nat
  deriving DecidableEq, Repr, BEq

/-- Concrete partition mapping each node `v ∈ {0..numNodes-1}` to segment `segOf[v] < numSegs`. -/
structure MegaPartition where
  segOf   : List Nat
  numSegs : Nat
  deriving DecidableEq, Repr, BEq

/-- Total SMEM bytes required by all nodes assigned to segment `s`. -/
def segSmem (g : MegaOptGraph) (segOf : List Nat) (s : Nat) : Nat :=
  (List.range segOf.length).foldl
    (fun acc i => acc + if listGetNat segOf i == s then listGetNat g.smemBytes i else 0)
    0

/-- Peak register estimate among all nodes assigned to segment `s`. -/
def segMaxReg (g : MegaOptGraph) (segOf : List Nat) (s : Nat) : Nat :=
  (List.range segOf.length).foldl
    (fun acc i => max acc (if listGetNat segOf i == s then listGetNat g.regEst i else 0))
    0

/-- Extern isolation check: no extern node may share a segment with any distinct node. -/
def externIsolated (g : MegaOptGraph) (segOf : List Nat) : Bool :=
  (List.range g.numNodes).all fun u =>
    if listGetBool g.isExtern u then
      (List.range g.numNodes).all fun v =>
        decide (u = v) || decide (listGetNat segOf u ≠ listGetNat segOf v)
    else true

/-- Per-segment SMEM sum and register peak capacity check. -/
def segCapsOk (g : MegaOptGraph) (params : MegaCostParams) (p : MegaPartition) : Bool :=
  (List.range p.numSegs).all fun s =>
    decide (segSmem g p.segOf s ≤ params.smemCapBytes) &&
    decide (segMaxReg g p.segOf s ≤ params.regCap)

/-- Complete validity predicate for a Megakernel fusion-cut partition:
    1. `numNodes ≤ 64`, `segOf.length = numNodes`, `numSegs ≤ numNodes` (`numSegs > 0` if `numNodes > 0`),
       and every assigned segment ID `< numSegs`.
    2. Topological acyclicity: `segOf[u] ≤ segOf[v]` for every edge `(u, v) ∈ g.edges`.
    3. Extern isolation: every extern node is in its own singleton segment.
    4. Per-segment SMEM sum `≤ smemCapBytes` and register peak `≤ regCap`. -/
def ValidPartition (g : MegaOptGraph) (params : MegaCostParams) (p : MegaPartition) : Bool :=
  decide (g.numNodes ≤ 64) &&
  decide (p.segOf.length = g.numNodes) &&
  (if g.numNodes == 0 then decide (p.numSegs = 0)
   else decide (0 < p.numSegs) && decide (p.numSegs ≤ g.numNodes)) &&
  p.segOf.all (fun s => decide (s < p.numSegs)) &&
  g.edges.all (fun e => decide (listGetNat p.segOf e.1 ≤ listGetNat p.segOf e.2)) &&
  externIsolated g p.segOf &&
  segCapsOk g params p

/-! ==========================================================================
    3. Exact Cost Function (`evalMegaCost`)
    ========================================================================== -/

/-- Cut-edge HBM traffic penalty: write + read (`2 * outputBytes[u]`) weighted by `hbmByteWeight`
    whenever edge `(u, v)` crosses segments (`segOf[u] < segOf[v]`). -/
def edgeCutCost (g : MegaOptGraph) (params : MegaCostParams) (segOf : List Nat) (e : Nat × Nat) : Nat :=
  if listGetNat segOf e.1 < listGetNat segOf e.2 then
    params.hbmByteWeight * 2 * listGetNat g.outputBytes e.1
  else 0

/-- Total HBM cut-edge cost across all edges in `g`. -/
def totalCutCost (g : MegaOptGraph) (params : MegaCostParams) (segOf : List Nat) : Nat :=
  g.edges.foldl (fun acc e => acc + edgeCutCost g params segOf e) 0

/-- Launch + cross-segment barrier overhead for `numSegs` segments. -/
def segLaunchCost (params : MegaCostParams) (numSegs : Nat) : Nat :=
  if numSegs == 0 then 0
  else numSegs * params.kernelLaunchPenalty + (numSegs - 1) * params.persistentBarrierPenalty

theorem segLaunchCost_mono (params : MegaCostParams) {n1 n2 : Nat} (h : n1 ≤ n2) :
    segLaunchCost params n1 ≤ segLaunchCost params n2 := by
  unfold segLaunchCost
  cases n1 with
  | zero => simp
  | succ k1 =>
    cases n2 with
    | zero => omega
    | succ k2 =>
      simp only [Nat.succ_ne_zero, beq_iff_eq, ↓reduceIte, Nat.add_sub_cancel]
      have h1 : (k1 + 1) * params.kernelLaunchPenalty ≤ (k2 + 1) * params.kernelLaunchPenalty :=
        Nat.mul_le_mul_right _ h
      have h2 : k1 * params.persistentBarrierPenalty ≤ k2 * params.persistentBarrierPenalty :=
        Nat.mul_le_mul_right _ (by omega)
      exact Nat.add_le_add h1 h2

/-- Exact integer cost of a Megakernel partition. -/
def evalMegaCost (g : MegaOptGraph) (params : MegaCostParams) (p : MegaPartition) : Nat :=
  totalCutCost g params p.segOf + segLaunchCost params p.numSegs

/-! ==========================================================================
    4. Prefix Consistency & Sound Optimistic Lower Bound (`megaLowerBound`)
    ========================================================================== -/

/-- Partial prefix assignment `π` is consistent with full partition `p`. -/
def consistent (π : List Nat) (p : MegaPartition) : Prop :=
  π.length ≤ p.segOf.length ∧ ∀ i, i < π.length → p.segOf[i]? = π[i]?

theorem consistent_nil (p : MegaPartition) : consistent [] p :=
  ⟨Nat.zero_le _, fun _ hi => absurd hi (Nat.not_lt_zero _)⟩

theorem consistent_getNat {π : List Nat} {p : MegaPartition}
    (hC : consistent π p) {i : Nat} (hi : i < π.length) :
    listGetNat p.segOf i = listGetNat π i :=
  listGetNat_eq_of_getElem? (hC.2 i hi)

theorem consistent_append_singleton {π : List Nat} {p : MegaPartition}
    (hC : consistent π p) (hLt : π.length < p.segOf.length) :
    consistent (π ++ [listGetNat p.segOf π.length]) p := by
  refine ⟨by simp; omega, fun i hi => ?_⟩
  simp only [List.length_append, List.length_singleton] at hi
  by_cases hOld : i < π.length
  · rw [List.getElem?_append_left hOld]
    exact hC.2 i hOld
  · have hEq : i = π.length := by omega
    subst hEq
    rw [List.getElem?_append_right (Nat.le_refl _)]
    simp only [Nat.sub_self, List.getElem?_cons_zero]
    have hget : p.segOf[π.length]? = some p.segOf[π.length] := List.getElem?_eq_getElem hLt
    simp only [listGetNat, List.getD_eq_getElem?_getD, hget, Option.getD_some]

/-- Maximum segment ID + 1 observed in `π` (`0` if `π = []`). -/
def maxSegPlus1 (π : List Nat) : Nat :=
  π.foldl (fun acc s => max acc (s + 1)) 0

/-- Number of distinct segment IDs already opened in `π`. -/
def countUniqueSegs (π : List Nat) : Nat :=
  (dedupNat π).length

/-- Unassigned extern node indices `i ≥ startIdx` in `g`. -/
def remExternNodes (g : MegaOptGraph) (startIdx : Nat) : List Nat :=
  (List.range g.numNodes).filter (fun i => decide (startIdx ≤ i) && listGetBool g.isExtern i)

/-- Number of unassigned extern nodes at indices `≥ startIdx`. -/
def remExternCount (g : MegaOptGraph) (startIdx : Nat) : Nat :=
  (remExternNodes g startIdx).length

/-- Minimum number of segments required by any valid extension of `π`. -/
def minSegsLB (g : MegaOptGraph) (π : List Nat) : Nat :=
  let base := if g.numNodes == 0 then 0 else 1
  max base (max (maxSegPlus1 π) (countUniqueSegs π + remExternCount g π.length))

/-- Per-edge optimistic lower bound: counts edges that are EITHER already committed as cuts
    within `π` OR incident to an isolated extern node (hence unavoidably cut in every valid partition). -/
def edgeCutLB (g : MegaOptGraph) (params : MegaCostParams) (π : List Nat) (e : Nat × Nat) : Nat :=
  let committedCut :=
    decide (e.1 < π.length) && decide (e.2 < π.length) &&
    decide (listGetNat π e.1 < listGetNat π e.2)
  let unavoidableExternCut :=
    decide (e.1 < g.numNodes) && decide (e.2 < g.numNodes) && decide (e.1 ≠ e.2) &&
    (listGetBool g.isExtern e.1 || listGetBool g.isExtern e.2)
  if committedCut || unavoidableExternCut then
    params.hbmByteWeight * 2 * listGetNat g.outputBytes e.1
  else 0

/-- Sum of `edgeCutLB` over all edges in `g`. -/
def totalCutLB (g : MegaOptGraph) (params : MegaCostParams) (π : List Nat) : Nat :=
  g.edges.foldl (fun acc e => acc + edgeCutLB g params π e) 0

/-- Sound optimistic lower bound on `evalMegaCost` over all valid extensions of `π`,
    optionally incorporating a forced minimum segment floor `minSegsFloor` (used by cutoff pruning). -/
def megaLowerBoundWithMinSegs (g : MegaOptGraph) (params : MegaCostParams)
    (π : List Nat) (minSegsFloor : Nat) : Nat :=
  totalCutLB g params π + segLaunchCost params (max (minSegsLB g π) minSegsFloor)

/-- Sound optimistic lower bound on `evalMegaCost` over all valid extensions of `π`. -/
def megaLowerBound (g : MegaOptGraph) (params : MegaCostParams) (π : List Nat) : Nat :=
  totalCutLB g params π + segLaunchCost params (minSegsLB g π)

/-! ### Unpacking `ValidPartition` & Lower Bound Soundness Proofs -/

theorem validPartition_elim {g : MegaOptGraph} {params : MegaCostParams} {p : MegaPartition}
    (hV : ValidPartition g params p = true) :
    g.numNodes ≤ 64 ∧
    p.segOf.length = g.numNodes ∧
    (if g.numNodes == 0 then p.numSegs = 0 else 0 < p.numSegs ∧ p.numSegs ≤ g.numNodes) ∧
    (∀ s ∈ p.segOf, s < p.numSegs) ∧
    (∀ e ∈ g.edges, listGetNat p.segOf e.1 ≤ listGetNat p.segOf e.2) ∧
    (∀ u < g.numNodes, listGetBool g.isExtern u = true →
      ∀ v < g.numNodes, u ≠ v → listGetNat p.segOf u ≠ listGetNat p.segOf v) ∧
    (∀ s < p.numSegs, segSmem g p.segOf s ≤ params.smemCapBytes ∧ segMaxReg g p.segOf s ≤ params.regCap) := by
  simp only [ValidPartition, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hV
  rcases hV with ⟨⟨⟨⟨⟨⟨hN, hLen⟩, hSegs⟩, hInSeg⟩, hEdges⟩, hExt⟩, hCaps⟩
  refine ⟨hN, hLen, ?_, hInSeg, hEdges, ?_, ?_⟩
  · cases hZero : (g.numNodes == 0)
    · simp only [hZero, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hSegs
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact hSegs
    · simp only [hZero, ↓reduceIte, decide_eq_true_eq] at hSegs
      simp only [↓reduceIte]
      exact hSegs
  · intro u hu hExtU v hv hNe
    simp only [externIsolated, List.all_eq_true, List.mem_range] at hExt
    have hU := hExt u hu
    simp only [hExtU, ↓reduceIte, List.all_eq_true, List.mem_range, Bool.or_eq_true, decide_eq_true_eq] at hU
    rcases hU v hv with hEq | hNeSeg
    · exact absurd hEq hNe
    · exact hNeSeg
  · intro s hs
    simp only [segCapsOk, List.all_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq] at hCaps
    exact hCaps s hs

theorem mem_pi_implies_mem_segOf {π : List Nat} {p : MegaPartition}
    (hC : consistent π p) {s : Nat} (hs : s ∈ π) :
    s ∈ p.segOf := by
  rcases List.getElem_of_mem hs with ⟨i, hi, rfl⟩
  have h1 : p.segOf[i]? = π[i]? := hC.2 i hi
  have h2 : π[i]? = some π[i] := List.getElem?_eq_getElem hi
  have hLt : i < p.segOf.length := Nat.lt_of_lt_of_le hi hC.1
  have h3 : p.segOf[i]? = some p.segOf[i] := List.getElem?_eq_getElem hLt
  rw [h2, h3] at h1
  have hEq : p.segOf[i] = π[i] := Option.some.inj h1
  rw [← hEq]
  exact List.getElem_mem hLt

theorem mem_pi_exists_idx {π : List Nat} {s : Nat} (hs : s ∈ π) :
    ∃ i, i < π.length ∧ listGetNat π i = s := by
  rcases List.getElem_of_mem hs with ⟨i, hi, rfl⟩
  refine ⟨i, hi, ?_⟩
  have hget : π[i]? = some π[i] := List.getElem?_eq_getElem hi
  simp [listGetNat, List.getD_eq_getElem?_getD, hget]

theorem maxSegPlus1_le_numSegs {g : MegaOptGraph} {params : MegaCostParams}
    {p : MegaPartition} {π : List Nat}
    (hV : ValidPartition g params p = true) (hC : consistent π p) :
    maxSegPlus1 π ≤ p.numSegs := by
  have hInSeg := (validPartition_elim hV).2.2.2.1
  unfold maxSegPlus1
  rw [foldl_max_le_iff]
  refine ⟨Nat.zero_le _, fun s hs => ?_⟩
  have hsLt : s < p.numSegs := hInSeg s (mem_pi_implies_mem_segOf hC hs)
  omega

theorem countUnique_plus_remExtern_le_numSegs {g : MegaOptGraph} {params : MegaCostParams}
    {p : MegaPartition} {π : List Nat}
    (hV : ValidPartition g params p = true) (hC : consistent π p) :
    countUniqueSegs π + remExternCount g π.length ≤ p.numSegs := by
  have ⟨_, hLen, _, hInSeg, _, hExt, _⟩ := validPartition_elim hV
  let extIdx := remExternNodes g π.length
  let extSegs := extIdx.map (fun i => listGetNat p.segOf i)
  let uniqPi := dedupNat π
  let combined := uniqPi ++ extSegs
  have hNdPi : uniqPi.Nodup := nodup_dedupNat π
  have hExtIdxProp : ∀ i ∈ extIdx, i < g.numNodes ∧ π.length ≤ i ∧ listGetBool g.isExtern i = true := by
    intro i hi
    simp only [extIdx, remExternNodes, List.mem_filter, List.mem_range, Bool.and_eq_true, decide_eq_true_eq] at hi
    exact ⟨hi.1, hi.2.1, hi.2.2⟩
  have hNdExtIdx : extIdx.Nodup := nodup_filter_self _ List.nodup_range
  have hNdExtSegs : extSegs.Nodup := by
    apply nodup_map_inj _ hNdExtIdx
    intro u hu v hv hEq
    by_cases hUV : u = v
    · exact hUV
    · exfalso
      have ⟨huLt, _, huExt⟩ := hExtIdxProp u hu
      have ⟨hvLt, _, _⟩ := hExtIdxProp v hv
      exact hExt u huLt huExt v hvLt hUV hEq
  have hDisj : ∀ s ∈ uniqPi, s ∉ extSegs := by
    intro s hsPi hsExt
    have hsMemPi : s ∈ π := mem_of_mem_dedupNat hsPi
    rcases mem_pi_exists_idx hsMemPi with ⟨i, hiLt, hiEq⟩
    have hSegI : listGetNat p.segOf i = s := by
      rw [consistent_getNat hC hiLt, hiEq]
    simp only [extSegs, List.mem_map] at hsExt
    rcases hsExt with ⟨j, hjMem, hjEq⟩
    have ⟨hjLt, hjGe, hjExt⟩ := hExtIdxProp j hjMem
    have hiLtN : i < g.numNodes := by have := hC.1; omega
    have hNe : j ≠ i := by omega
    exact hExt j hjLt hjExt i hiLtN hNe (by rw [hjEq, hSegI])
  have hNdComb : combined.Nodup := List.nodup_append.2 ⟨hNdPi, hNdExtSegs, fun a ha b hb hEq => hDisj a ha (hEq ▸ hb)⟩
  have hLtComb : ∀ s ∈ combined, s < p.numSegs := by
    intro s hs
    simp only [combined, List.mem_append] at hs
    rcases hs with hsPi | hsExt
    · exact hInSeg s (mem_pi_implies_mem_segOf hC (mem_of_mem_dedupNat hsPi))
    · simp only [extSegs, List.mem_map] at hsExt
      rcases hsExt with ⟨j, hjMem, rfl⟩
      have ⟨hjLt, _, _⟩ := hExtIdxProp j hjMem
      have hjLen : j < p.segOf.length := by omega
      exact hInSeg _ (listGetNat_mem_of_lt hjLen)
  have hLe := nodup_lt_length_le hNdComb hLtComb
  simp only [combined, extSegs, uniqPi, extIdx, List.length_append, List.length_map] at hLe
  exact hLe

theorem minSegsLB_sound {g : MegaOptGraph} {params : MegaCostParams}
    {p : MegaPartition} {π : List Nat}
    (hV : ValidPartition g params p = true) (hC : consistent π p) :
    minSegsLB g π ≤ p.numSegs := by
  have ⟨_, _, hSegs, _, _, _, _⟩ := validPartition_elim hV
  have hBase : (if g.numNodes == 0 then 0 else 1) ≤ p.numSegs := by
    cases hZ : (g.numNodes == 0)
    · simp only [hZ, Bool.false_eq_true, ↓reduceIte] at hSegs ⊢; omega
    · simp only [hZ, ↓reduceIte] at hSegs ⊢; omega
  have hMax := maxSegPlus1_le_numSegs hV hC
  have hCnt := countUnique_plus_remExtern_le_numSegs hV hC
  unfold minSegsLB
  exact Nat.max_le.2 ⟨hBase, Nat.max_le.2 ⟨hMax, hCnt⟩⟩

theorem edgeCutLB_le_edgeCutCost {g : MegaOptGraph} {params : MegaCostParams}
    {p : MegaPartition} {π : List Nat}
    (hV : ValidPartition g params p = true) (hC : consistent π p)
    {e : Nat × Nat} (he : e ∈ g.edges) :
    edgeCutLB g params π e ≤ edgeCutCost g params p.segOf e := by
  have ⟨_, _, _, _, hEdges, hExt, _⟩ := validPartition_elim hV
  unfold edgeCutLB edgeCutCost
  by_cases hCond :
    ((decide (e.1 < π.length) && decide (e.2 < π.length) &&
      decide (listGetNat π e.1 < listGetNat π e.2)) ||
     (decide (e.1 < g.numNodes) && decide (e.2 < g.numNodes) && decide (e.1 ≠ e.2) &&
      (listGetBool g.isExtern e.1 || listGetBool g.isExtern e.2))) = true
  · simp only [hCond, ↓reduceIte]
    simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hCond
    have hLt : listGetNat p.segOf e.1 < listGetNat p.segOf e.2 := by
      rcases hCond with ⟨⟨h1, h2⟩, hOrd⟩ | ⟨⟨⟨hu, hv⟩, hNe⟩, hEx⟩
      · rw [consistent_getNat hC h1, consistent_getNat hC h2]
        exact hOrd
      · have hLe := hEdges e he
        rcases hEx with hEu | hEv
        · have hNeSeg := hExt e.1 hu hEu e.2 hv hNe
          omega
        · have hNeSeg := hExt e.2 hv hEv e.1 hu (Ne.symm hNe)
          omega
    simp only [hLt, ↓reduceIte]
    exact Nat.le_refl _
  · simp only [hCond]
    exact Nat.zero_le _

theorem totalCutLB_sound {g : MegaOptGraph} {params : MegaCostParams}
    {p : MegaPartition} {π : List Nat}
    (hV : ValidPartition g params p = true) (hC : consistent π p) :
    totalCutLB g params π ≤ totalCutCost g params p.segOf :=
  foldl_add_mono _ _ g.edges 0 0 (Nat.le_refl 0)
    (fun _e he => edgeCutLB_le_edgeCutCost hV hC he)

/-- **Sound MegaGraph Lower Bound Theorem (with segment floor)**:
    for every `ValidPartition` `p` consistent with `π` having `minSegsFloor ≤ p.numSegs`,
    `megaLowerBoundWithMinSegs g params π minSegsFloor ≤ evalMegaCost g params p`. -/
theorem megaLowerBoundWithMinSegs_sound (g : MegaOptGraph) (params : MegaCostParams)
    (π : List Nat) (minSegsFloor : Nat) (p : MegaPartition)
    (hV : ValidPartition g params p = true) (hC : consistent π p)
    (hFloor : minSegsFloor ≤ p.numSegs) :
    megaLowerBoundWithMinSegs g params π minSegsFloor ≤ evalMegaCost g params p := by
  have hCut := totalCutLB_sound hV hC
  have hSeg := Nat.max_le.2 ⟨minSegsLB_sound hV hC, hFloor⟩
  have hLaunch := segLaunchCost_mono params hSeg
  unfold megaLowerBoundWithMinSegs evalMegaCost
  exact Nat.add_le_add hCut hLaunch

/-- **Master Sound MegaGraph Lower Bound Theorem**:
    for every `ValidPartition` `p` consistent with partial assignment `π`,
    `megaLowerBound g params π ≤ evalMegaCost g params p`. -/
theorem megaLowerBound_sound (g : MegaOptGraph) (params : MegaCostParams)
    (π : List Nat) (p : MegaPartition)
    (hV : ValidPartition g params p = true) (hC : consistent π p) :
    megaLowerBound g params π ≤ evalMegaCost g params p := by
  have hCut := totalCutLB_sound hV hC
  have hLaunch := segLaunchCost_mono params (minSegsLB_sound hV hC)
  unfold megaLowerBound evalMegaCost
  exact Nat.add_le_add hCut hLaunch

/-! ==========================================================================
    5. Partial Infeasibility Pruning (`partialInfeasible`)
    ========================================================================== -/

theorem segSmem_prefix_le {g : MegaOptGraph} {p : MegaPartition} {π : List Nat}
    (hC : consistent π p) (s : Nat) :
    segSmem g π s ≤ segSmem g p.segOf s := by
  unfold segSmem
  rcases list_range_append_prefix π.length p.segOf.length hC.1 with ⟨suf, hEq⟩
  rw [hEq, List.foldl_append]
  have hPre :
      (List.range π.length).foldl
        (fun acc i => acc + if listGetNat π i == s then listGetNat g.smemBytes i else 0) 0 ≤
      (List.range π.length).foldl
        (fun acc i => acc + if listGetNat p.segOf i == s then listGetNat g.smemBytes i else 0) 0 := by
    apply foldl_add_mono _ _ (List.range π.length) 0 0 (Nat.le_refl 0)
    intro i hi
    have hiLt : i < π.length := List.mem_range.1 hi
    rw [consistent_getNat hC hiLt]
    exact Nat.le_refl _
  exact Nat.le_trans hPre (foldl_add_ge_init _ suf _)

theorem segMaxReg_prefix_le {g : MegaOptGraph} {p : MegaPartition} {π : List Nat}
    (hC : consistent π p) (s : Nat) :
    segMaxReg g π s ≤ segMaxReg g p.segOf s := by
  unfold segMaxReg
  rcases list_range_append_prefix π.length p.segOf.length hC.1 with ⟨suf, hEq⟩
  rw [hEq, List.foldl_append]
  have hPre :
      (List.range π.length).foldl
        (fun acc i => max acc (if listGetNat π i == s then listGetNat g.regEst i else 0)) 0 ≤
      (List.range π.length).foldl
        (fun acc i => max acc (if listGetNat p.segOf i == s then listGetNat g.regEst i else 0)) 0 := by
    apply foldl_max_mono _ _ (List.range π.length) 0 0 (Nat.le_refl 0)
    intro i hi
    have hiLt : i < π.length := List.mem_range.1 hi
    rw [consistent_getNat hC hiLt]
    exact Nat.le_refl _
  exact Nat.le_trans hPre (foldl_max_ge_init _ suf _)

/-- Decidable sound partial-assignment infeasibility checker.
    Returns `true` if `π` already violates graph size, segment bounds, topological edge order,
    extern singleton isolation, or per-segment SMEM/register capacity caps. -/
def partialInfeasible (g : MegaOptGraph) (params : MegaCostParams) (π : List Nat) : Bool :=
  decide (64 < g.numNodes) ||
  decide (g.numNodes < π.length) ||
  π.any (fun s => decide (g.numNodes ≤ s)) ||
  g.edges.any (fun e =>
    decide (e.1 < π.length) && decide (e.2 < π.length) &&
    decide (listGetNat π e.2 < listGetNat π e.1)) ||
  (List.range π.length).any (fun u =>
    if listGetBool g.isExtern u then
      (List.range π.length).any (fun v =>
        decide (u ≠ v) && decide (listGetNat π u = listGetNat π v))
    else false) ||
  π.any (fun s =>
    decide (params.smemCapBytes < segSmem g π s) ||
    decide (params.regCap < segMaxReg g π s))

theorem partialInfeasible_sound (g : MegaOptGraph) (params : MegaCostParams)
    (π : List Nat) (p : MegaPartition)
    (hInf : partialInfeasible g params π = true)
    (hV : ValidPartition g params p = true) (hC : consistent π p) : False := by
  have ⟨hN, hLen, hSegs, hInSeg, hEdges, hExt, hCaps⟩ := validPartition_elim hV
  have hNumSegsLe : p.numSegs ≤ g.numNodes := by
    cases hZ : (g.numNodes == 0)
    · simp only [hZ, Bool.false_eq_true, ↓reduceIte] at hSegs; exact hSegs.2
    · simp only [hZ, ↓reduceIte] at hSegs; omega
  unfold partialInfeasible at hInf
  simp only [Bool.or_eq_true, List.any_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq] at hInf
  rcases hInf with ((((hBig | hLong) | hBadSeg) | hBadEdge) | hBadExt) | hBadCap
  · omega
  · have := hC.1; omega
  · rcases hBadSeg with ⟨s, hsPi, hsGe⟩
    have hsLt := hInSeg s (mem_pi_implies_mem_segOf hC hsPi)
    omega
  · rcases hBadEdge with ⟨e, he, ⟨h1, h2⟩, hOrd⟩
    have hLe := hEdges e he
    rw [consistent_getNat hC h1, consistent_getNat hC h2] at hLe
    omega
  · rcases hBadExt with ⟨u, hu, hInner⟩
    cases hEu : listGetBool g.isExtern u
    · rw [hEu] at hInner; cases hInner
    · simp only [hEu, ↓reduceIte, List.any_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq] at hInner
      rcases hInner with ⟨v, hv, hNe, hEq⟩
      have huN : u < g.numNodes := by have := hC.1; omega
      have hvN : v < g.numNodes := by have := hC.1; omega
      have hNeSeg := hExt u huN hEu v hvN hNe
      rw [consistent_getNat hC hu, consistent_getNat hC hv] at hNeSeg
      exact hNeSeg hEq
  · rcases hBadCap with ⟨s, hsPi, hCap⟩
    have hsLt := hInSeg s (mem_pi_implies_mem_segOf hC hsPi)
    have ⟨hSm, hRg⟩ := hCaps s hsLt
    rcases hCap with hSmBad | hRgBad
    · have := segSmem_prefix_le (g := g) hC s; omega
    · have := segMaxReg_prefix_le (g := g) hC s; omega

/-! ==========================================================================
    6. Compact `MegaCertTree`, Verifier `verifyMegaCert` & Master Soundness
    ========================================================================== -/

/-- Compact branch-and-bound certificate tree for exact `1.00x` (or `epsNum/epsDen`)
    Megakernel fusion-cut optimality.
    `branch cutoff children` branches on `segOf[k] ∈ {0, ..., cutoff - 1}` and prunes
    ALL `segOf[k] ≥ cutoff` in O(1) via `megaLowerBoundWithMinSegs g params π (cutoff + 1)`. -/
inductive MegaCertTree where
  | leafPrune
  | leafInfeasible
  | leafComplete
  | branch (cutoff : Nat) (children : List MegaCertTree)
  deriving Repr, BEq

/-- Helper: minimal valid segment count for a complete assignment `π` of length `g.numNodes`. -/
def minCompleteSegs (g : MegaOptGraph) (π : List Nat) : Nat :=
  if g.numNodes == 0 then 0 else max 1 (maxSegPlus1 π)

/-- Check every child `s ∈ {0, ..., children.length - 1}` against `π ++ [s]`. -/
def verifyMegaTree (g : MegaOptGraph) (params : MegaCostParams) (best : MegaPartition)
    (epsNum epsDen : Nat) (π : List Nat) : MegaCertTree → Bool
  | .leafPrune =>
      decide (epsDen * evalMegaCost g params best ≤ epsNum * megaLowerBound g params π)
  | .leafInfeasible =>
      partialInfeasible g params π
  | .leafComplete =>
      decide (π.length = g.numNodes) &&
      (let pMin : MegaPartition := ⟨π, minCompleteSegs g π⟩
       !ValidPartition g params pMin ||
       decide (epsDen * evalMegaCost g params best ≤ epsNum * evalMegaCost g params pMin))
  | .branch cutoff children =>
      decide (π.length < g.numNodes) &&
      decide (children.length = cutoff) &&
      (decide (g.numNodes ≤ cutoff) ||
       decide (epsDen * evalMegaCost g params best ≤
               epsNum * megaLowerBoundWithMinSegs g params π (cutoff + 1))) &&
      verifyMegaChildren g params best epsNum epsDen π 0 children
where
  verifyMegaChildren (g : MegaOptGraph) (params : MegaCostParams) (best : MegaPartition)
      (epsNum epsDen : Nat) (π : List Nat) (idx : Nat) : List MegaCertTree → Bool
    | [] => true
    | c :: cs =>
        verifyMegaTree g params best epsNum epsDen (π ++ [idx]) c &&
        verifyMegaChildren g params best epsNum epsDen π (idx + 1) cs

/-- Soundness of `leafComplete` when `π.length = g.numNodes`. -/
theorem leafComplete_sound {g : MegaOptGraph} {params : MegaCostParams}
    {best p : MegaPartition} {epsNum epsDen : Nat} {π : List Nat}
    (hLenPi : π.length = g.numNodes)
    (hV : ValidPartition g params p = true) (hC : consistent π p)
    (hChk : (!ValidPartition g params ⟨π, minCompleteSegs g π⟩ ||
             decide (epsDen * evalMegaCost g params best ≤
                     epsNum * evalMegaCost g params ⟨π, minCompleteSegs g π⟩)) = true) :
    epsDen * evalMegaCost g params best ≤ epsNum * evalMegaCost g params p := by
  have ⟨hN, hLenP, hSegs, hInSeg, hEdges, hExt, hCaps⟩ := validPartition_elim hV
  have hEqSeg : p.segOf = π :=
    list_eq_of_length_and_getElem? (by omega) hC.2
  -- Prove `minCompleteSegs g π ≤ p.numSegs`
  have hMinLe : minCompleteSegs g π ≤ p.numSegs := by
    unfold minCompleteSegs
    cases hZ : (g.numNodes == 0)
    · simp only [hZ, Bool.false_eq_true, ↓reduceIte] at hSegs ⊢
      exact Nat.max_le.2 ⟨hSegs.1, maxSegPlus1_le_numSegs hV hC⟩
    · simp only [hZ, ↓reduceIte] at hSegs ⊢
      omega
  -- Prove `ValidPartition g params ⟨π, minCompleteSegs g π⟩ = true`
  have hVPMin : ValidPartition g params ⟨π, minCompleteSegs g π⟩ = true := by
    have hMax : ∀ s ∈ π, s < minCompleteSegs g π := by
      intro s hs
      have h1 : s + 1 ≤ maxSegPlus1 π := by
        have := (foldl_max_le_iff (fun x => x + 1) π 0 (maxSegPlus1 π)).1 (Nat.le_refl _)
        exact this.2 s hs
      have hPos : g.numNodes ≠ 0 := by
        have hPiPos : 0 < π.length := List.length_pos_of_mem hs
        omega
      have hZ : (g.numNodes == 0) = false := by
        cases hgn : g.numNodes with
        | zero => exact absurd hgn hPos
        | succ _ => rfl
      unfold minCompleteSegs
      rw [hZ]; simp only [Bool.false_eq_true, ↓reduceIte]
      omega
    have hSegsMin : (if g.numNodes == 0 then decide (minCompleteSegs g π = 0)
                     else decide (0 < minCompleteSegs g π) && decide (minCompleteSegs g π ≤ g.numNodes)) = true := by
      unfold minCompleteSegs
      cases hZ : (g.numNodes == 0)
      · simp only [hZ, Bool.false_eq_true, ↓reduceIte] at hSegs ⊢
        simp only [Bool.and_eq_true, decide_eq_true_eq]
        constructor
        · exact Nat.lt_of_lt_of_le (by omega) (Nat.le_max_left 1 _)
        · have hMaxLe := maxSegPlus1_le_numSegs hV hC
          have : max 1 (maxSegPlus1 π) ≤ p.numSegs := Nat.max_le.2 ⟨hSegs.1, hMaxLe⟩
          omega
      · simp only [↓reduceIte, decide_eq_true_eq]
    have hCapsMin : segCapsOk g params ⟨π, minCompleteSegs g π⟩ = true := by
      simp only [segCapsOk, List.all_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq]
      intro s hs
      have hsP : s < p.numSegs := Nat.lt_of_lt_of_le hs hMinLe
      have hC' := hCaps s hsP
      rw [hEqSeg] at hC'
      exact hC'
    have hExtMin : externIsolated g π = true := by
      simp only [externIsolated, List.all_eq_true, List.mem_range]
      intro u hu
      cases hEu : listGetBool g.isExtern u
      · simp
      · simp only [↓reduceIte, List.all_eq_true, List.mem_range, Bool.or_eq_true, decide_eq_true_eq]
        intro v hv
        by_cases hEq : u = v
        · exact Or.inl hEq
        · right
          have hNe := hExt u hu hEu v hv hEq
          rw [hEqSeg] at hNe
          exact hNe
    have hEdgesMin : ∀ e ∈ g.edges, listGetNat π e.1 ≤ listGetNat π e.2 := by
      intro e he
      have hE := hEdges e he
      rw [hEqSeg] at hE
      exact hE
    simp only [ValidPartition, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
    exact ⟨⟨⟨⟨⟨⟨hN, hLenPi⟩, hSegsMin⟩, hMax⟩, hEdgesMin⟩, hExtMin⟩, hCapsMin⟩
  simp only [hVPMin, Bool.not_true, Bool.false_or, decide_eq_true_eq] at hChk
  have hCostLe : evalMegaCost g params ⟨π, minCompleteSegs g π⟩ ≤ evalMegaCost g params p := by
    unfold evalMegaCost
    rw [hEqSeg]
    exact Nat.add_le_add_left (segLaunchCost_mono params hMinLe) _
  exact Nat.le_trans hChk (Nat.mul_le_mul_left epsNum hCostLe)

/-- Helper indexing lemma for `verifyMegaTree.verifyMegaChildren`. -/
theorem verifyMegaChildren_get {g : MegaOptGraph} {params : MegaCostParams}
    {best : MegaPartition} {epsNum epsDen : Nat} {π : List Nat}
    (children : List MegaCertTree) (idx offset : Nat)
    (hAll : verifyMegaTree.verifyMegaChildren g params best epsNum epsDen π idx children = true)
    (hLt : offset < children.length) :
    verifyMegaTree g params best epsNum epsDen (π ++ [idx + offset]) children[offset] = true := by
  induction children generalizing idx offset with
  | nil => simp at hLt
  | cons c cs ih =>
    simp only [verifyMegaTree.verifyMegaChildren, Bool.and_eq_true] at hAll
    cases offset with
    | zero =>
      simp only [Nat.add_zero, List.getElem_cons_zero]
      exact hAll.1
    | succ k =>
      simp only [List.length_cons] at hLt
      simp only [List.getElem_cons_succ]
      have hSub := ih (idx + 1) k hAll.2 (by omega)
      have hIdx : idx + 1 + k = idx + (k + 1) := by omega
      rw [hIdx] at hSub
      exact hSub

/-- Structural soundness theorem for `verifyMegaTree`. -/
theorem verifyMegaTree_sound (g : MegaOptGraph) (params : MegaCostParams)
    (best : MegaPartition) (epsNum epsDen : Nat) :
    ∀ (tree : MegaCertTree) (π : List Nat),
      verifyMegaTree g params best epsNum epsDen π tree = true →
      ∀ p, ValidPartition g params p = true → consistent π p →
        epsDen * evalMegaCost g params best ≤ epsNum * evalMegaCost g params p := by
  intro tree
  match tree with
  | .leafPrune =>
    intro π hTree p hV hC
    simp only [verifyMegaTree, decide_eq_true_eq] at hTree
    have hLB := megaLowerBound_sound g params π p hV hC
    exact Nat.le_trans hTree (Nat.mul_le_mul_left epsNum hLB)
  | .leafInfeasible =>
    intro π hTree p hV hC
    simp only [verifyMegaTree] at hTree
    exact absurd (partialInfeasible_sound g params π p hTree hV hC) id
  | .leafComplete =>
    intro π hTree p hV hC
    simp only [verifyMegaTree, Bool.and_eq_true, decide_eq_true_eq] at hTree
    exact leafComplete_sound hTree.1 hV hC hTree.2
  | .branch cutoff children =>
    intro π hTree p hV hC
    simp only [verifyMegaTree, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hTree
    rcases hTree with ⟨⟨⟨hPiLt, hChLen⟩, hTail⟩, hKids⟩
    have ⟨_, hLenP, hSegs, hInSeg, _, _, _⟩ := validPartition_elim hV
    have hPiLtP : π.length < p.segOf.length := by omega
    let s := listGetNat p.segOf π.length
    have hsLtSegs : s < p.numSegs := hInSeg s (listGetNat_mem_of_lt hPiLtP)
    have hNumSegsLe : p.numSegs ≤ g.numNodes := by
      cases hZ : (g.numNodes == 0)
      · simp only [hZ, Bool.false_eq_true, ↓reduceIte] at hSegs; exact hSegs.2
      · simp only [hZ, ↓reduceIte] at hSegs; omega
    by_cases hsCut : s < cutoff
    · have hsCh : s < children.length := by omega
      have hChildTrue := verifyMegaChildren_get children 0 s hKids hsCh
      simp only [Nat.zero_add] at hChildTrue
      have hC' : consistent (π ++ [s]) p := consistent_append_singleton hC hPiLtP
      exact verifyMegaTree_sound g params best epsNum epsDen children[s] (π ++ [s]) hChildTrue p hV hC'
    · rcases hTail with hCutGe | hTailBound
      · omega
      · have hFloor : cutoff + 1 ≤ p.numSegs := by omega
        have hLB := megaLowerBoundWithMinSegs_sound g params π (cutoff + 1) p hV hC hFloor
        exact Nat.le_trans hTailBound (Nat.mul_le_mul_left epsNum hLB)
termination_by tree => sizeOf tree
decreasing_by
  have h1 : sizeOf children[listGetNat p.segOf π.length] < sizeOf children :=
    sizeOf_getElem_lt children (listGetNat p.segOf π.length) hsCh
  simp only [MegaCertTree.branch.sizeOf_spec]
  omega

/-- Top-level kernel-reducible Megakernel fusion-cut optimality certificate checker.
    For exact `1.00x` optimality, pass `epsNum = 1`, `epsDen = 1`. -/
def verifyMegaCert (g : MegaOptGraph) (params : MegaCostParams) (best : MegaPartition)
    (epsNum epsDen : Nat) (tree : MegaCertTree) : Bool :=
  decide (0 < epsDen) &&
  decide (epsDen ≤ epsNum) &&
  ValidPartition g params best &&
  verifyMegaTree g params best epsNum epsDen [] tree

/-- **Master Exact 1.00x MegaGraph Fusion-Cut Optimality Soundness Theorem (Bean v0.5 P4-12b)**:
    Whenever `verifyMegaCert` returns `true`, we have a machine-checked proof that:
      1. `best` is a valid partition (`ValidPartition g params best = true`), and
      2. For EVERY valid partition `p` of `g`,
         `epsDen * evalMegaCost g params best ≤ epsNum * evalMegaCost g params p`
         (for exact `1.00x`, `evalMegaCost g params best ≤ evalMegaCost g params p`). -/
theorem verifyMegaCert_sound (g : MegaOptGraph) (params : MegaCostParams)
    (best : MegaPartition) (epsNum epsDen : Nat) (tree : MegaCertTree)
    (h : verifyMegaCert g params best epsNum epsDen tree = true) :
    ValidPartition g params best = true ∧
    ∀ p, ValidPartition g params p = true →
      epsDen * evalMegaCost g params best ≤ epsNum * evalMegaCost g params p := by
  simp only [verifyMegaCert, Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨_, _⟩, hBest⟩, hTree⟩
  exact ⟨hBest, fun p hVp => verifyMegaTree_sound g params best epsNum epsDen tree [] hTree p hVp (consistent_nil p)⟩

end Bean.Verified.MegaOpt
