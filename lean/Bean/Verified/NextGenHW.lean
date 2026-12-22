/-!
# Bean.Verified.NextGenHW — Machine-Checked Proofs for Next-Gen & Legacy GPU Hardware

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
standard Lean kernel axioms only).

Formalizes and proves:
  1. **OCP E2M1 (NVFP4 / MXFP4) Exact LUT, Sign Symmetry, Boundedness & fp4x2 Packing**:
     - `e2m1Decode : Fin 16 → RatLit` matching `{±0.0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0}`
     - `unpack_pack_fp4x2` and `pack_unpack_fp4x2` (exact lossless 2×E2M1 byte bijection)
     - `e2m1_sign_symmetry` (`decode (signFlip x) = -(decode x)`)
     - `e2m1_bounded` (`|decode x| ≤ 6`)
     - `nvfp4_swizzle_bijective` (`128 × 4` CUTLASS/cuBLASLt `SfAtom` scale layout bijection)
  2. **Hopper TMA Alignment & `mbarrier` Pipeline Race-Freedom**:
     - 16-byte global / 128-byte SMEM alignment predicates & preservation lemmas
     - `TmaPhaseState` state machine (`uninit → init → expectTx → bulkCopy → waitParity`)
     - `tma_pipeline_race_free`: no consumer read is permitted before matching `waitParity`
       completes all expected bytes (`completedBytes = expectedBytes`)
  3. **Volta `sm_70` WMMA `16×16×16` & AMD CDNA MFMA `16×16×16` Wave64 Bijective Tile Coverage**:
     - `volta_wmma_coverage`: exact bijection between warp/tile/fragment coordinates and
       output matrix tile `(Fin bm × Fin bn)` whenever `warpsM * wm * 16 = bm` and
       `warpsN * wn * 16 = bn`
     - `cdna_mfma_16x16_coverage`: exact bijection between `(Fin 64 × Fin 4)` (wave64 lanes ×
       4 accumulator VGPRs) and `(Fin 16 × Fin 16)` (`64 × 4 = 256 = 16 × 16`)
-/

namespace Bean.Verified.NextGenHW

/-! ==========================================================================
    1. OCP E2M1 (NVFP4 / MXFP4) Exact Rational LUT & fp4x2 Bit-Packing Proofs
    ========================================================================== -/

/-- Exact rational literal `num / den` with positive denominator `den > 0`. -/
structure RatLit where
  num    : Int
  den    : Nat
  denPos : 0 < den
  deriving DecidableEq, Repr

/-- Exact negation of a `RatLit`. -/
def RatLit.neg (r : RatLit) : RatLit :=
  { num := -r.num, den := r.den, denPos := r.denPos }

/-- Exact magnitude bound `|num / den| ≤ bound`, encoded without division as `|num| ≤ bound * den`. -/
def RatLit.absLe (r : RatLit) (bound : Nat) : Prop :=
  r.num.natAbs ≤ bound * r.den

/-- Exact 16-entry OCP MX FP4 E2M1 LUT (`{±0.0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0}`). -/
def e2m1Decode (x : Fin 16) : RatLit :=
  match x.val with
  | 0  => ⟨ 0, 1, by omega⟩
  | 1  => ⟨ 1, 2, by omega⟩
  | 2  => ⟨ 1, 1, by omega⟩
  | 3  => ⟨ 3, 2, by omega⟩
  | 4  => ⟨ 2, 1, by omega⟩
  | 5  => ⟨ 3, 1, by omega⟩
  | 6  => ⟨ 4, 1, by omega⟩
  | 7  => ⟨ 6, 1, by omega⟩
  | 8  => ⟨ 0, 1, by omega⟩
  | 9  => ⟨-1, 2, by omega⟩
  | 10 => ⟨-1, 1, by omega⟩
  | 11 => ⟨-3, 2, by omega⟩
  | 12 => ⟨-2, 1, by omega⟩
  | 13 => ⟨-3, 1, by omega⟩
  | 14 => ⟨-4, 1, by omega⟩
  | _  => ⟨-6, 1, by omega⟩

/-- Flip the E2M1 sign bit (bit 3, i.e., XOR with 8 = `(x + 8) % 16`). -/
def signFlip (x : Fin 16) : Fin 16 :=
  ⟨(x.val + 8) % 16, by omega⟩

/-- Sign-bit flip is an involution on `Fin 16`. -/
theorem signFlip_involutive (x : Fin 16) : signFlip (signFlip x) = x := by
  apply Fin.ext
  change ((x.val + 8) % 16 + 8) % 16 = x.val
  omega

/-- Exact E2M1 sign symmetry: flipping bit 3 negates the decoded rational value. -/
theorem e2m1_sign_symmetry : ∀ x : Fin 16, e2m1Decode (signFlip x) = (e2m1Decode x).neg := by
  decide

/-- Exact E2M1 saturation bound: every 4-bit code decodes to a value with `|decode x| ≤ 6`. -/
theorem e2m1_bounded : ∀ x : Fin 16, (e2m1Decode x).absLe 6 := by
  intro x
  unfold RatLit.absLe
  revert x
  decide

/-- Pack two 4-bit E2M1 codes (`lo`, `hi`) into a single byte `Fin 256`. -/
def packFp4x2 (lo hi : Fin 16) : Fin 256 :=
  ⟨lo.val + 16 * hi.val, by omega⟩

/-- Unpack low 4-bit E2M1 nibble from a packed byte. -/
def unpackFp4x2Lo (b : Fin 256) : Fin 16 :=
  ⟨b.val % 16, by omega⟩

/-- Unpack high 4-bit E2M1 nibble from a packed byte. -/
def unpackFp4x2Hi (b : Fin 256) : Fin 16 :=
  ⟨b.val / 16, by omega⟩

/-- Lossless round-trip: unpacking a packed `fp4x2` byte recovers both `lo` and `hi`. -/
theorem unpack_pack_fp4x2 :
    ∀ lo hi : Fin 16,
      unpackFp4x2Lo (packFp4x2 lo hi) = lo ∧ unpackFp4x2Hi (packFp4x2 lo hi) = hi := by
  intro lo hi
  constructor
  · apply Fin.ext
    change (lo.val + 16 * hi.val) % 16 = lo.val
    omega
  · apply Fin.ext
    change (lo.val + 16 * hi.val) / 16 = hi.val
    omega

/-- Inverse round-trip: repacking unpacked `lo` and `hi` nibbles recovers the original byte. -/
theorem pack_unpack_fp4x2 :
    ∀ b : Fin 256, packFp4x2 (unpackFp4x2Lo b) (unpackFp4x2Hi b) = b := by
  intro b
  apply Fin.ext
  change b.val % 16 + 16 * (b.val / 16) = b.val
  omega

/-- Valid MXFP4 E8M0 scale predicate: excludes `255` (the OCP E8M0 NaN sentinel). -/
def validE8M0Scale (e : Fin 256) : Prop := e.val < 255

theorem e8m0_nan_rejected : ¬ validE8M0Scale ⟨255, by omega⟩ := by
  unfold validE8M0Scale
  dsimp
  omega

/-- Blackwell / CUTLASS `128 × 4` NVFP4 `SfAtom` swizzle map `((32, 4), 4)` -> `Fin 512`. -/
def nvfp4SwizzleAtom (r : Fin 128) (c : Fin 4) : Fin 512 :=
  ⟨(r.val % 32) * 16 + (r.val / 32) * 4 + c.val, by omega⟩

/-- Inverse of `nvfp4SwizzleAtom`. -/
def nvfp4UnswizzleAtom (idx : Fin 512) : Fin 128 × Fin 4 :=
  (⟨((idx.val % 16) / 4) * 32 + idx.val / 16, by omega⟩,
   ⟨idx.val % 4, by omega⟩)

/-- `nvfp4SwizzleAtom` is a bijection between `Fin 128 × Fin 4` and `Fin 512`. -/
theorem nvfp4_swizzle_bijective :
    (∀ r c, nvfp4UnswizzleAtom (nvfp4SwizzleAtom r c) = (r, c)) ∧
    (∀ idx, nvfp4SwizzleAtom (nvfp4UnswizzleAtom idx).1 (nvfp4UnswizzleAtom idx).2 = idx) := by
  constructor
  · intro r c
    apply Prod.ext
    · apply Fin.ext
      change ((((r.val % 32) * 16 + (r.val / 32) * 4 + c.val) % 16) / 4) * 32 +
             ((r.val % 32) * 16 + (r.val / 32) * 4 + c.val) / 16 = r.val
      omega
    · apply Fin.ext
      change ((r.val % 32) * 16 + (r.val / 32) * 4 + c.val) % 4 = c.val
      omega
  · intro idx
    apply Fin.ext
    change (((((idx.val % 16) / 4) * 32 + idx.val / 16) % 32) * 16 +
            ((((idx.val % 16) / 4) * 32 + idx.val / 16) / 32) * 4 +
            idx.val % 4) = idx.val
    omega


/-! ==========================================================================
    2. Hopper TMA Alignment & `mbarrier` Pipeline Race-Freedom
    ========================================================================== -/

/-- Hopper TMA global tensor base/row alignment requirement: 16 bytes. -/
def tmaGlobalAligned (addr : Nat) : Prop := addr % 16 = 0

/-- Hopper TMA shared memory destination alignment requirement: 128 bytes. -/
def tmaSmemAligned (addr : Nat) : Prop := addr % 128 = 0

/-- 128-byte SMEM alignment strictly implies 16-byte alignment. -/
theorem tma_smem_implies_global_aligned (addr : Nat) (h : tmaSmemAligned addr) :
    tmaGlobalAligned addr := by
  unfold tmaSmemAligned tmaGlobalAligned at *
  omega

/-- Adding a 16-byte aligned row stride preserves 16-byte TMA global alignment. -/
theorem tma_global_offset_aligned (base stride row : Nat)
    (hb : tmaGlobalAligned base) (hs : tmaGlobalAligned stride) :
    tmaGlobalAligned (base + row * stride) := by
  unfold tmaGlobalAligned at *
  have hmul : (row * stride) % 16 = 0 := by
    rw [Nat.mul_mod, hs, Nat.mul_zero, Nat.zero_mod]
  omega

/-- Adding a 128-byte aligned stage size preserves 128-byte TMA SMEM alignment. -/
theorem tma_smem_stage_aligned (base stageBytes stageIdx : Nat)
    (hb : tmaSmemAligned base) (hs : tmaSmemAligned stageBytes) :
    tmaSmemAligned (base + stageIdx * stageBytes) := by
  unfold tmaSmemAligned at *
  have hmul : (stageIdx * stageBytes) % 128 = 0 := by
    rw [Nat.mul_mod, hs, Nat.mul_zero, Nat.zero_mod]
  omega

/-- Hopper TMA `mbarrier` transaction lifecycle state machine:
    `uninit → init → expectTx → bulkCopy → waitParity` (and cyclic reuse `waitParity → init`). -/
inductive TmaPhaseState where
  | uninit
  | init (parity : Bool)
  | expectTx (parity : Bool) (expectedBytes : Nat) (completedBytes : Nat)
  | bulkCopy (parity : Bool) (expectedBytes : Nat) (completedBytes : Nat)
  | waitParity (parity : Bool) (expectedBytes : Nat) (completedBytes : Nat)
  deriving DecidableEq, Repr

/-- Allowed hardware operations on a TMA `mbarrier` stage. -/
inductive TmaOp where
  | mbarrierInit
  | mbarrierExpectTx (bytes : Nat)
  | bulkCopyTx (txBytes : Nat)
  | mbarrierWaitParity (expectedParity : Bool)
  | consumerRead
  | releaseForNextStage
  deriving DecidableEq, Repr

/-- Exact transition semantics of a Hopper TMA + `mbarrier` pipeline stage. -/
inductive TmaStep : TmaPhaseState → TmaOp → TmaPhaseState → Prop where
  | doInit :
      TmaStep .uninit .mbarrierInit (.init false)
  | doExpectTx (p : Bool) (bytes : Nat) (hpos : 0 < bytes) :
      TmaStep (.init p) (.mbarrierExpectTx bytes) (.expectTx p bytes 0)
  | doFirstCopy (p : Bool) (exp tx : Nat) (hle : tx ≤ exp) :
      TmaStep (.expectTx p exp 0) (.bulkCopyTx tx) (.bulkCopy p exp tx)
  | doNextCopy (p : Bool) (exp comp tx : Nat) (hle : comp + tx ≤ exp) :
      TmaStep (.bulkCopy p exp comp) (.bulkCopyTx tx) (.bulkCopy p exp (comp + tx))
  | doWaitParity (p : Bool) (exp comp : Nat) (hdone : comp = exp) :
      TmaStep (.bulkCopy p exp comp) (.mbarrierWaitParity p) (.waitParity (!p) exp comp)
  | doConsumerRead (p : Bool) (exp comp : Nat) (hdone : comp = exp) :
      TmaStep (.waitParity p exp comp) .consumerRead (.waitParity p exp comp)
  | doRelease (p : Bool) (exp comp : Nat) :
      TmaStep (.waitParity p exp comp) .releaseForNextStage (.init p)

/-- Reflexive-transitive reachability from `.uninit` along a recorded operation trace. -/
inductive TmaReachable : List TmaOp → TmaPhaseState → Prop where
  | start : TmaReachable [] .uninit
  | step {ops : List TmaOp} {s1 s2 : TmaPhaseState} {op : TmaOp} :
      TmaReachable ops s1 → TmaStep s1 op s2 → TmaReachable (ops ++ [op]) s2

/-- Invariant: in any reachable state, `waitParity` ALWAYS has `completedBytes = expectedBytes > 0`,
    and every `expectTx`/`bulkCopy` has `completedBytes ≤ expectedBytes` and `0 < expectedBytes`. -/
def TmaStateInv : TmaPhaseState → Prop
  | .uninit => True
  | .init _ => True
  | .expectTx _ exp comp => 0 < exp ∧ comp ≤ exp
  | .bulkCopy _ exp comp => 0 < exp ∧ comp ≤ exp
  | .waitParity _ exp comp => 0 < exp ∧ comp = exp

theorem tma_step_preserves_inv {s1 s2 : TmaPhaseState} {op : TmaOp}
    (hinv : TmaStateInv s1) (hstep : TmaStep s1 op s2) : TmaStateInv s2 := by
  cases hstep with
  | doInit => trivial
  | doExpectTx _ _ hpos => exact ⟨hpos, Nat.zero_le _⟩
  | doFirstCopy _ _ _ hle => exact ⟨hinv.1, hle⟩
  | doNextCopy _ _ _ _ hle => exact ⟨hinv.1, hle⟩
  | doWaitParity _ _ _ hdone => exact ⟨hinv.1, hdone⟩
  | doConsumerRead _ _ _ hdone => exact ⟨hinv.1, hdone⟩
  | doRelease _ _ _ => trivial

theorem tma_reachable_inv {ops : List TmaOp} {s : TmaPhaseState}
    (hr : TmaReachable ops s) : TmaStateInv s := by
  induction hr with
  | start => trivial
  | step _ hstep ih => exact tma_step_preserves_inv ih hstep

/-- Predicate: a state permits consumer SMEM reads. -/
def ConsumerCanRead (s : TmaPhaseState) : Prop :=
  ∃ s', TmaStep s .consumerRead s'

/-- **TMA Pipeline Race-Freedom Theorem**:
    1. A consumer SMEM read can NEVER occur in `uninit`, `init`, `expectTx`, or `bulkCopy`.
    2. In any reachable state permitting a consumer read, the stage MUST be in `waitParity`
       with all expected transaction bytes strictly completed (`completedBytes = expectedBytes > 0`). -/
theorem tma_pipeline_race_free {ops : List TmaOp} {s : TmaPhaseState}
    (hr : TmaReachable ops s) (hread : ConsumerCanRead s) :
    ∃ p exp, s = .waitParity p exp exp ∧ 0 < exp := by
  have hinv := tma_reachable_inv hr
  rcases hread with ⟨s', hstep⟩
  cases hstep with
  | doConsumerRead p exp comp hdone =>
      subst hdone
      exact ⟨p, comp, rfl, hinv.1⟩

/-- Explicit negative safety corollaries: consumer read is impossible before `waitParity`. -/
theorem tma_no_read_during_bulkCopy (p : Bool) (exp comp : Nat) :
    ¬ ConsumerCanRead (.bulkCopy p exp comp) := by
  rintro ⟨s', hstep⟩
  cases hstep

theorem tma_no_read_during_expectTx (p : Bool) (exp comp : Nat) :
    ¬ ConsumerCanRead (.expectTx p exp comp) := by
  rintro ⟨s', hstep⟩
  cases hstep


/-! ==========================================================================
    3. Volta `sm_70` WMMA `16×16×16` & AMD CDNA MFMA `16×16×16` Wave64 Coverage
    ========================================================================== -/

/-- Forward coordinate map for Volta `sm_70` WMMA `16×16×16` tiled CTA:
    `(warpM, tileM, fragRow, warpN, tileN, fragCol) ↦ (row, col)` in `Fin bm × Fin bn`. -/
def voltaWmmaRow {warpsM wm bm : Nat} (hM : warpsM * wm * 16 = bm)
    (wM : Fin warpsM) (tM : Fin wm) (r : Fin 16) : Fin bm :=
  ⟨(wM.val * wm + tM.val) * 16 + r.val, by
    have hw : wM.val + 1 ≤ warpsM := wM.isLt
    have ht : tM.val < wm := tM.isLt
    have h1 : wM.val * wm + tM.val < warpsM * wm := by
      calc wM.val * wm + tM.val
          < wM.val * wm + wm := Nat.add_lt_add_left ht _
        _ = (wM.val + 1) * wm := by rw [Nat.succ_mul]
        _ ≤ warpsM * wm := Nat.mul_le_mul_right wm hw
    omega⟩

def voltaWmmaCol {warpsN wn bn : Nat} (hN : warpsN * wn * 16 = bn)
    (wN : Fin warpsN) (tN : Fin wn) (c : Fin 16) : Fin bn :=
  ⟨(wN.val * wn + tN.val) * 16 + c.val, by
    have hw : wN.val + 1 ≤ warpsN := wN.isLt
    have ht : tN.val < wn := tN.isLt
    have h1 : wN.val * wn + tN.val < warpsN * wn := by
      calc wN.val * wn + tN.val
          < wN.val * wn + wn := Nat.add_lt_add_left ht _
        _ = (wN.val + 1) * wn := by rw [Nat.succ_mul]
        _ ≤ warpsN * wn := Nat.mul_le_mul_right wn hw
    omega⟩

/-- Inverse decomposition of a CTA row into `(warpM, tileM, fragRow)`. -/
def voltaWmmaRowInv {warpsM wm bm : Nat} (hM : warpsM * wm * 16 = bm) (hwm : 0 < wm)
    (row : Fin bm) : Fin warpsM × Fin wm × Fin 16 :=
  (⟨(row.val / 16) / wm, by
      have hq : row.val / 16 < warpsM * wm := by omega
      exact (Nat.div_lt_iff_lt_mul hwm).2 hq⟩,
   ⟨(row.val / 16) % wm, Nat.mod_lt _ hwm⟩,
   ⟨row.val % 16, by omega⟩)

/-- Inverse decomposition of a CTA col into `(warpN, tileN, fragCol)`. -/
def voltaWmmaColInv {warpsN wn bn : Nat} (hN : warpsN * wn * 16 = bn) (hwn : 0 < wn)
    (col : Fin bn) : Fin warpsN × Fin wn × Fin 16 :=
  (⟨(col.val / 16) / wn, by
      have hq : col.val / 16 < warpsN * wn := by omega
      exact (Nat.div_lt_iff_lt_mul hwn).2 hq⟩,
   ⟨(col.val / 16) % wn, Nat.mod_lt _ hwn⟩,
   ⟨col.val % 16, by omega⟩)

private theorem volta_1d_left_inv {W T B : Nat} (hB : W * T * 16 = B) (hT : 0 < T)
    (w : Fin W) (t : Fin T) (f : Fin 16) :
    voltaWmmaRowInv hB hT (voltaWmmaRow hB w t f) = (w, t, f) := by
  have hdiv16 : ((w.val * T + t.val) * 16 + f.val) / 16 = w.val * T + t.val := by
    omega
  have hmod16 : ((w.val * T + t.val) * 16 + f.val) % 16 = f.val := by
    omega
  have hdivT : (w.val * T + t.val) / T = w.val := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hT, Nat.div_eq_of_lt t.isLt, Nat.zero_add]
  have hmodT : (w.val * T + t.val) % T = t.val := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt t.isLt]
  refine Prod.ext (Fin.ext ?_) (Prod.ext (Fin.ext ?_) (Fin.ext ?_))
  · change (((w.val * T + t.val) * 16 + f.val) / 16) / T = w.val
    rw [hdiv16, hdivT]
  · change (((w.val * T + t.val) * 16 + f.val) / 16) % T = t.val
    rw [hdiv16, hmodT]
  · change ((w.val * T + t.val) * 16 + f.val) % 16 = f.val
    exact hmod16

private theorem volta_1d_right_inv {W T B : Nat} (hB : W * T * 16 = B) (hT : 0 < T)
    (x : Fin B) :
    let d := voltaWmmaRowInv hB hT x
    voltaWmmaRow hB d.1 d.2.1 d.2.2 = x := by
  apply Fin.ext
  change (((x.val / 16) / T) * T + (x.val / 16) % T) * 16 + x.val % 16 = x.val
  have h1 : (x.val / 16) / T * T + (x.val / 16) % T = x.val / 16 := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod (x.val / 16) T
  rw [h1]
  omega

/-- **Volta `sm_70` WMMA `16×16×16` Bijective Tile-Coverage Theorem**:
    Every output element `(row, col) ∈ Fin bm × Fin bn` is computed by a UNIQUE
    `(warpM, tileM, fragRow, warpN, tileN, fragCol)` with zero gaps and zero collisions. -/
theorem volta_wmma_coverage {warpsM wm bm warpsN wn bn : Nat}
    (hM : warpsM * wm * 16 = bm) (hN : warpsN * wn * 16 = bn)
    (hwm : 0 < wm) (hwn : 0 < wn) :
    (∀ wM tM r wN tN c,
      voltaWmmaRowInv hM hwm (voltaWmmaRow hM wM tM r) = (wM, tM, r) ∧
      voltaWmmaColInv hN hwn (voltaWmmaCol hN wN tN c) = (wN, tN, c)) ∧
    (∀ (row : Fin bm) (col : Fin bn),
      let dr := voltaWmmaRowInv hM hwm row
      let dc := voltaWmmaColInv hN hwn col
      voltaWmmaRow hM dr.1 dr.2.1 dr.2.2 = row ∧
      voltaWmmaCol hN dc.1 dc.2.1 dc.2.2 = col) := by
  constructor
  · intro wM tM r wN tN c
    exact ⟨volta_1d_left_inv hM hwm wM tM r, volta_1d_left_inv hN hwn wN tN c⟩
  · intro row col
    exact ⟨volta_1d_right_inv hM hwm row, volta_1d_right_inv hN hwn col⟩

/-- Exact AMD CDNA `v_mfma_f32_16x16x16` wave64 output mapping:
    `64` lanes × `4` FP32 VGPRs = `256` = `16 × 16` tile.
    - `row = 4 * (lane / 16) + reg`
    - `col = lane % 16` -/
def cdnaMfmaCoords (lane : Fin 64) (reg : Fin 4) : Fin 16 × Fin 16 :=
  (⟨4 * (lane.val / 16) + reg.val, by omega⟩,
   ⟨lane.val % 16, by omega⟩)

/-- Inverse of `cdnaMfmaCoords`: maps `(row, col) ∈ Fin 16 × Fin 16` back to `(lane, reg)`. -/
def cdnaMfmaInverse (row col : Fin 16) : Fin 64 × Fin 4 :=
  (⟨(row.val / 4) * 16 + col.val, by omega⟩,
   ⟨row.val % 4, by omega⟩)

/-- Arithmetic identity: wave64 (64 lanes) × 4 VGPRs = 256 = 16 × 16 MFMA accumulator tile. -/
theorem cdna_mfma_16x16_elem_count : 64 * 4 = 16 * 16 := rfl

/-- **AMD CDNA MFMA `16×16×16` Wave64 Bijective Tile-Coverage Theorem**:
    `cdnaMfmaCoords` and `cdnaMfmaInverse` form an exact bijection between
    `Fin 64 × Fin 4` and `Fin 16 × Fin 16`. -/
theorem cdna_mfma_16x16_coverage :
    (∀ (lane : Fin 64) (reg : Fin 4),
      let rc := cdnaMfmaCoords lane reg
      cdnaMfmaInverse rc.1 rc.2 = (lane, reg)) ∧
    (∀ (row col : Fin 16),
      let lr := cdnaMfmaInverse row col
      cdnaMfmaCoords lr.1 lr.2 = (row, col)) := by
  constructor
  · intro lane reg
    apply Prod.ext
    · apply Fin.ext
      change ((4 * (lane.val / 16) + reg.val) / 4) * 16 + lane.val % 16 = lane.val
      omega
    · apply Fin.ext
      change (4 * (lane.val / 16) + reg.val) % 4 = reg.val
      omega
  · intro row col
    apply Prod.ext
    · apply Fin.ext
      change 4 * (((row.val / 4) * 16 + col.val) / 16) + row.val % 4 = row.val
      omega
    · apply Fin.ext
      change ((row.val / 4) * 16 + col.val) % 16 = col.val
      omega


/-! ==========================================================================
    4. Hopper `sm_90a` WGMMA + TMA Warp-Specialised Circular Ring Pipeline
    ========================================================================== -/

/-- Configuration of a Hopper `sm_90a` warp-specialised CTA (1 TMA producer WG +
    `numConsumerWgs` WGMMA consumer WGs, each warpgroup = 128 threads). -/
structure HopperWarpSpecConfig where
  stages         : Nat
  numProducerWgs : Nat
  numConsumerWgs : Nat
  producerRegs   : Nat
  consumerRegs   : Nat
  mTile          : Nat
  nTile          : Nat
  kTile          : Nat
  deriving DecidableEq, Repr

/-- Hopper `sm_90a` CTA register file ceiling: 65,536 32-bit registers per CTA,
    dynamic reallocation via `setmaxnreg.dec` / `setmaxnreg.inc` in multiples of 8. -/
def hopperRegBudgetValid (cfg : HopperWarpSpecConfig) : Bool :=
  (cfg.stages >= 2) && (cfg.stages <= 4) &&
  (cfg.numProducerWgs == 1) &&
  (cfg.numConsumerWgs >= 1) && (cfg.numConsumerWgs <= 2) &&
  (cfg.producerRegs % 8 == 0) && (cfg.consumerRegs % 8 == 0) &&
  (cfg.producerRegs <= cfg.consumerRegs) &&
  ((cfg.numProducerWgs * cfg.producerRegs + cfg.numConsumerWgs * cfg.consumerRegs) * 128 <= 65536)

/-- Concrete Hopper 2-WG (256-thread) GEMM config: WG0 producer 40 regs, WG1 consumer 232 regs. -/
def hopperGemm1ConsumerCfg : HopperWarpSpecConfig :=
  { stages := 2, numProducerWgs := 1, numConsumerWgs := 1,
    producerRegs := 40, consumerRegs := 232, mTile := 64, nTile := 64, kTile := 16 }

/-- Concrete Hopper 3-WG (384-thread) GEMM/Attention config: WG0 producer 40 regs, WG1..2 consumers 168 regs. -/
def hopperPingPong2ConsumerCfg : HopperWarpSpecConfig :=
  { stages := 3, numProducerWgs := 1, numConsumerWgs := 2,
    producerRegs := 40, consumerRegs := 168, mTile := 64, nTile := 128, kTile := 16 }

theorem hopper_gemm_1wg_reg_budget_valid :
    hopperRegBudgetValid hopperGemm1ConsumerCfg = true := rfl

theorem hopper_pingpong_2wg_reg_budget_valid :
    hopperRegBudgetValid hopperPingPong2ConsumerCfg = true := rfl

/-- Warpgroup role assignment in Hopper warp-specialised kernels:
    WG0 = TMA producer (`setmaxnreg.dec`), WG1..WGk = WGMMA consumers (`setmaxnreg.inc`). -/
inductive HopperWgRole where
  | tmaProducer
  | wgmmaConsumer
  deriving DecidableEq, Repr

def hopperRoleOfWg (wgId : Nat) : HopperWgRole :=
  if wgId == 0 then .tmaProducer else .wgmmaConsumer

/-- Producer and consumer warpgroup roles are strictly disjoint:
    WG0 never issues WGMMA, and WG >= 1 never issues TMA producer loads. -/
theorem hopper_warp_spec_roles_disjoint (wgId : Nat) :
    (hopperRoleOfWg wgId = .tmaProducer ↔ wgId = 0) ∧
    (hopperRoleOfWg wgId = .wgmmaConsumer ↔ 0 < wgId) := by
  unfold hopperRoleOfWg
  by_cases h : wgId = 0
  · subst h
    simp
  · have hpos : 0 < wgId := Nat.pos_of_ne_zero h
    have hbeq : (wgId == 0) = false := by
      cases wgId with
      | zero => exact absurd rfl h
      | succ _ => rfl
    simp [hbeq, h, hpos]

/-- Multi-stage circular ring buffer pipeline state for `S` stages (`S ∈ {2, 3, 4}`).
    - `prodStep`: total TMA tiles issued by WG0 producer so far
    - `consStep`: total tiles fully consumed & released by WGMMA consumer WGs so far -/
structure RingPipelineState (stages : Nat) where
  prodStep : Nat
  consStep : Nat
  deriving DecidableEq, Repr

/-- Producer/consumer ring-buffer transitions matching `mbar_full[s]` / `mbar_empty[s]`:
    - `prodIssue`: allowed iff `prodStep < consStep + stages` (enforced by waiting on `mbar_empty[s]`
      with parity `((prodStep / stages) % 2) ^ 1` whenever `prodStep ≥ stages`)
    - `consFinish`: allowed iff `consStep < prodStep` (enforced by waiting on `mbar_full[s]`
      with parity `(consStep / stages) % 2`) -/
inductive RingStep (stages : Nat) : RingPipelineState stages → RingPipelineState stages → Prop where
  | prodIssue {st : RingPipelineState stages} (hroom : st.prodStep < st.consStep + stages) :
      RingStep stages st { prodStep := st.prodStep + 1, consStep := st.consStep }
  | consFinish {st : RingPipelineState stages} (havail : st.consStep < st.prodStep) :
      RingStep stages st { prodStep := st.prodStep, consStep := st.consStep + 1 }

inductive RingReachable (stages : Nat) : RingPipelineState stages → Prop where
  | start : RingReachable stages ⟨0, 0⟩
  | step {s1 s2 : RingPipelineState stages} :
      RingReachable stages s1 → RingStep stages s1 s2 → RingReachable stages s2

/-- Ring slot index and alternating `mbarrier` phase parity for iteration `kt`. -/
def ringSlot (stages kt : Nat) : Nat := kt % stages
def ringParity (stages kt : Nat) : Bool := ((kt / stages) % 2) == 1

/-- Every full wraparound of `stages` iterations strictly flips the `mbarrier` parity bit. -/
theorem ring_parity_flips_per_wrap (stages kt : Nat) (hS : 0 < stages) :
    ringParity stages (kt + stages) = !(ringParity stages kt) := by
  unfold ringParity
  have hdiv : (kt + stages) / stages = kt / stages + 1 := by
    rw [Nat.add_div_right _ hS]
  rw [hdiv]
  have hmod : (kt / stages + 1) % 2 = 1 - (kt / stages) % 2 := by omega
  rw [hmod]
  cases h : (kt / stages) % 2 with
  | zero => rfl
  | succ m =>
    have hm : m = 0 := by omega
    subst hm
    rfl

/-- **Hopper Multi-Stage Circular Ring Pipeline Soundness Theorem**:
    For every reachable state of an `S`-stage (`S ≥ 2`) producer/consumer TMA+WGMMA ring buffer:
      1. `consStep ≤ prodStep` (consumer never reads an unissued tile),
      2. `prodStep ≤ consStep + stages` (producer never overwrites an in-flight unconsumed slot),
      3. No two simultaneously in-flight tiles `k1 < k2` in `[consStep, prodStep)` ever alias
         the same SMEM ring slot (`ringSlot stages k1 ≠ ringSlot stages k2`)! -/
theorem hopper_ring_pipeline_sound {stages : Nat} (_hS : 0 < stages)
    {st : RingPipelineState stages} (hr : RingReachable stages st) :
    st.consStep ≤ st.prodStep ∧
    st.prodStep ≤ st.consStep + stages ∧
    (∀ k1 k2, st.consStep ≤ k1 → k1 < k2 → k2 < st.prodStep →
      ringSlot stages k1 ≠ ringSlot stages k2) := by
  have hbounds : st.consStep ≤ st.prodStep ∧ st.prodStep ≤ st.consStep + stages := by
    induction hr with
    | start => exact ⟨Nat.le_refl 0, Nat.zero_le _⟩
    | step _ hstep ih =>
      cases hstep with
      | prodIssue hroom => exact ⟨by dsimp; omega, by dsimp; omega⟩
      | consFinish havail => exact ⟨havail, by dsimp; omega⟩
  refine ⟨hbounds.1, hbounds.2, ?_⟩
  intro k1 k2 hk1 hlt hk2 heq
  unfold ringSlot at heq
  have hdiff_lt : k2 - k1 < stages := by omega
  have hdiff_pos : 0 < k2 - k1 := by omega
  have hdiv_sub : (k2 - k1) % stages = 0 := by
    have h1 := Nat.div_add_mod k1 stages
    have h2 := Nat.div_add_mod k2 stages
    have hq_le : k1 / stages ≤ k2 / stages := Nat.div_le_div_right (Nat.le_of_lt hlt)
    have hsub : k2 - k1 = stages * (k2 / stages - k1 / stages) := by
      rw [Nat.mul_sub_left_distrib]
      omega
    rw [hsub, Nat.mul_mod_right]
  have hlt_mod : (k2 - k1) % stages = k2 - k1 := Nat.mod_eq_of_lt hdiff_lt
  omega


/-! ==========================================================================
    5. Blackwell `sm_100a` vs `sm_120a` Strict ISA Capability Soundness
    ========================================================================== -/

/-- Supported NVIDIA CUDA SM architecture targets in Bean v0.4. -/
inductive GpuArchTarget where
  | sm_61
  | sm_70
  | sm_75
  | sm_80
  | sm_86
  | sm_89
  | sm_90a
  | sm_100a
  | sm_120a
  deriving DecidableEq, Repr

/-- Block-scaled FP4 scale vector multiplicity across `K = 64`. -/
inductive Fp4ScaleVec where
  | scaleVec2X  -- 2 scales per K=64 (block_size = 32, MXFP4)
  | scaleVec4X  -- 4 scales per K=64 (block_size = 16, NVFP4)
  deriving DecidableEq, Repr

/-- Block-scaled FP4 scale factor element dtype. -/
inductive Fp4ScaleDtype where
  | ue8m0       -- OCP MXFP4 power-of-two exponent scale
  | ue4m3       -- NVIDIA NVFP4 unsigned FP8 E4M3FN scale
  deriving DecidableEq, Repr

/-- Block-scaled FP4 format mode. -/
inductive Fp4Mode where
  | mxfp4
  | nvfp4
  deriving DecidableEq, Repr

/-- Exact block size for each FP4 mode. -/
def fp4BlockSize : Fp4Mode → Nat
  | .mxfp4 => 32
  | .nvfp4 => 16

/-- Exact number of block scales per `K = 64` MMA tile. -/
def fp4ScaleVecCount : Fp4ScaleVec → Nat
  | .scaleVec2X => 2
  | .scaleVec4X => 4

/-- Exact Blackwell block-scaled FP4 `(mode, scale_vec, scale_dtype)` pairing contract:
    - NVFP4: 16-element blocks ↔ `.scale_vec::4X` + `.ue4m3`
    - MXFP4: 32-element blocks ↔ `.scale_vec::2X` + `.ue8m0` -/
def fp4ScaleSpecValid (mode : Fp4Mode) (sv : Fp4ScaleVec) (sd : Fp4ScaleDtype) : Bool :=
  match mode, sv, sd with
  | .nvfp4, .scaleVec4X, .ue4m3 => true
  | .mxfp4, .scaleVec2X, .ue8m0 => true
  | _, _, _ => false

/-- Numerical contract: whenever `fp4ScaleSpecValid mode sv sd = true`,
    `fp4BlockSize mode * fp4ScaleVecCount sv = 64` (exact K-tile coverage with zero remainder). -/
theorem fp4_block_scale_k64_contract (mode : Fp4Mode) (sv : Fp4ScaleVec) (sd : Fp4ScaleDtype)
    (h : fp4ScaleSpecValid mode sv sd = true) :
    fp4BlockSize mode * fp4ScaleVecCount sv = 64 := by
  cases mode <;> cases sv <;> cases sd <;> simp [fp4ScaleSpecValid, fp4BlockSize, fp4ScaleVecCount] at h ⊢

/-- Hardware Tensor Core / TMA operations modeled for strict ISA capability soundness. -/
inductive TensorCoreOp where
  | wgmmaAsync (m n k : Nat)
  | tmaBulkLoad2D (tileBytes rowBytes : Nat)
  | tcgen05Mma (mode : Fp4Mode) (sv : Fp4ScaleVec) (sd : Fp4ScaleDtype)
  | tcgen05Fp8Mma
  | mmaSyncMxf4Nvf4 (sv : Fp4ScaleVec) (sd : Fp4ScaleDtype)
  | portableFp4Emu (mode : Fp4Mode)
  deriving DecidableEq, Repr

/-- Strict architecture-to-ISA legality predicate enforcing Hopper & Blackwell separation:
    - `wgmmaAsync`: Hopper `sm_90a` only (`m = 64`, `n ∈ {64, 128}`, `k ∈ {16, 32}`)
    - `tmaBulkLoad2D`: `sm_90a` / `sm_100a` / `sm_120a` with 128B SMEM & 16B global row alignment
    - `tcgen05Mma` / `tcgen05Fp8Mma`: datacenter Blackwell `sm_100a` ONLY (TMEM + UMMA)
    - `mmaSyncMxf4Nvf4`: consumer Blackwell `sm_120a` ONLY with exact `(.scaleVec4X, .ue4m3)` or
      `(.scaleVec2X, .ue8m0)`
    - `portableFp4Emu`: legal on ALL CUDA architectures (`sm_61`..`sm_120a`) -/
def opLegalOnArch (arch : GpuArchTarget) (op : TensorCoreOp) : Bool :=
  match op with
  | .wgmmaAsync m n k =>
      (arch == .sm_90a) && (m == 64) && ((n == 64) || (n == 128)) && ((k == 16) || (k == 32))
  | .tmaBulkLoad2D tileBytes rowBytes =>
      ((arch == .sm_90a) || (arch == .sm_100a) || (arch == .sm_120a)) &&
      (tileBytes > 0) && (tileBytes % 128 == 0) && (rowBytes > 0) && (rowBytes % 16 == 0)
  | .tcgen05Mma mode sv sd =>
      (arch == .sm_100a) && fp4ScaleSpecValid mode sv sd
  | .tcgen05Fp8Mma =>
      (arch == .sm_100a)
  | .mmaSyncMxf4Nvf4 sv sd =>
      (arch == .sm_120a) &&
      (((sv == .scaleVec4X) && (sd == .ue4m3)) || ((sv == .scaleVec2X) && (sd == .ue8m0)))
  | .portableFp4Emu _ =>
      true

/-- Datacenter Blackwell `sm_100a` strictly rejects warp-level `mma.sync.kind::mxf4nvf4`. -/
theorem sm100a_rejects_warp_mma_mxf4nvf4 (sv : Fp4ScaleVec) (sd : Fp4ScaleDtype) :
    opLegalOnArch .sm_100a (.mmaSyncMxf4Nvf4 sv sd) = false := by
  cases sv <;> cases sd <;> rfl

/-- Consumer Blackwell `sm_120a` strictly rejects datacenter `tcgen05.mma` FP4 instructions. -/
theorem sm120a_rejects_tcgen05 (mode : Fp4Mode) (sv : Fp4ScaleVec) (sd : Fp4ScaleDtype) :
    opLegalOnArch .sm_120a (.tcgen05Mma mode sv sd) = false := by
  cases mode <;> cases sv <;> cases sd <;> rfl

/-- Consumer Blackwell `sm_120a` strictly rejects datacenter `tcgen05.mma` FP8 instructions. -/
theorem sm120a_rejects_tcgen05_fp8 :
    opLegalOnArch .sm_120a .tcgen05Fp8Mma = false := rfl

/-- **Blackwell ISA Separation Theorem**:
    Datacenter `sm_100a` and Consumer `sm_120a` share ZERO native Tensor Core MMA instructions
    (any op legal on both must be TMA bulk load or portable FP4 emulation). -/
theorem blackwell_isa_disjoint (op : TensorCoreOp)
    (h100 : opLegalOnArch .sm_100a op = true)
    (h120 : opLegalOnArch .sm_120a op = true) :
    (∃ tb rb, op = .tmaBulkLoad2D tb rb) ∨ (∃ m, op = .portableFp4Emu m) := by
  cases op with
  | wgmmaAsync m n k => simp [opLegalOnArch] at h100
  | tmaBulkLoad2D tb rb => exact Or.inl ⟨tb, rb, rfl⟩
  | tcgen05Mma mode sv sd => simp [opLegalOnArch] at h120
  | tcgen05Fp8Mma => simp [opLegalOnArch] at h120
  | mmaSyncMxf4Nvf4 sv sd => simp [opLegalOnArch] at h100
  | portableFp4Emu m => exact Or.inr ⟨m, rfl⟩

/-- Ampere `sm_86` (RTX 3090) strictly rejects Hopper/Blackwell native ops and accepts portable FP4. -/
theorem sm86_rejects_nextgen_native :
    (∀ m n k, opLegalOnArch .sm_86 (.wgmmaAsync m n k) = false) ∧
    (∀ tb rb, opLegalOnArch .sm_86 (.tmaBulkLoad2D tb rb) = false) ∧
    (∀ mode sv sd, opLegalOnArch .sm_86 (.tcgen05Mma mode sv sd) = false) ∧
    (∀ sv sd, opLegalOnArch .sm_86 (.mmaSyncMxf4Nvf4 sv sd) = false) ∧
    (∀ mode, opLegalOnArch .sm_86 (.portableFp4Emu mode) = true) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro m n k; rfl
  · intro tb rb; rfl
  · intro mode sv sd; rfl
  · intro sv sd; rfl
  · intro mode; rfl

-- Concrete negative `rfl` rejection witnesses required by P3-15
theorem sm120a_rejects_scale2x_ue4m3 :
    opLegalOnArch .sm_120a (.mmaSyncMxf4Nvf4 .scaleVec2X .ue4m3) = false := rfl

theorem sm120a_rejects_scale4x_ue8m0 :
    opLegalOnArch .sm_120a (.mmaSyncMxf4Nvf4 .scaleVec4X .ue8m0) = false := rfl

theorem sm100a_rejects_m16n8k64_nvfp4 :
    opLegalOnArch .sm_100a (.mmaSyncMxf4Nvf4 .scaleVec4X .ue4m3) = false := rfl

theorem sm100a_rejects_m16n8k64_mxfp4 :
    opLegalOnArch .sm_100a (.mmaSyncMxf4Nvf4 .scaleVec2X .ue8m0) = false := rfl

-- Concrete positive `rfl` acceptance witnesses
theorem sm120a_accepts_nvfp4_4x_ue4m3 :
    opLegalOnArch .sm_120a (.mmaSyncMxf4Nvf4 .scaleVec4X .ue4m3) = true := rfl

theorem sm120a_accepts_mxfp4_2x_ue8m0 :
    opLegalOnArch .sm_120a (.mmaSyncMxf4Nvf4 .scaleVec2X .ue8m0) = true := rfl

theorem sm100a_accepts_tcgen05_nvfp4 :
    opLegalOnArch .sm_100a (.tcgen05Mma .nvfp4 .scaleVec4X .ue4m3) = true := rfl

theorem sm100a_accepts_tcgen05_mxfp4 :
    opLegalOnArch .sm_100a (.tcgen05Mma .mxfp4 .scaleVec2X .ue8m0) = true := rfl

theorem sm100a_accepts_tcgen05_fp8 :
    opLegalOnArch .sm_100a .tcgen05Fp8Mma = true := rfl

theorem sm90a_accepts_wgmma_m64n64k16 :
    opLegalOnArch .sm_90a (.wgmmaAsync 64 64 16) = true := rfl

theorem sm90a_accepts_wgmma_m64n128k16 :
    opLegalOnArch .sm_90a (.wgmmaAsync 64 128 16) = true := rfl

end Bean.Verified.NextGenHW
