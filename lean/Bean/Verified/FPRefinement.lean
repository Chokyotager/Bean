import Bean.Monoid
import Bean.Verified.Val

/-!
# Bean.Verified.FPRefinement — Floating-Point Refinement & Hardware Execution Contracts

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero custom axioms).
Formalizes:
  1. Explicit `PrecisionTag` & `FPContract` distinguishing exact real-algebraic lowerings
     (`FPMode.exact`) from precision-refining lowerings (`f16`/`bf16`, `fast_math`,
     `tc_mma`, FP32 `atomicAdd`, tiled FP32 reassociation).
  2. Explicit `HWContract` for CPU, CUDA, and ROCm (CDNA wave64 / RDNA wave32, LDS/SMEM
     limits, thread-count limits, zero-PTX ROCm constraint).
  3. Monotonic numerical `ErrorBound` refinement algebra + exact-real specialization
     grounded in `Bean.ExpField` (`Bean/Monoid.lean`).
-/

namespace Bean.Verified

/-! ### 1. Precision Tags & Floating-Point Contracts -/

inductive PrecisionTag where
  | exact
  | fastExp
  | fastRsqrt
  | loadF16
  | loadBF16
  | storeF16
  | storeBF16
  | castF16
  | castBF16
  | tcMmaF16
  | tcMmaBF16
  | loadF8E4M3
  | loadF8E5M2
  | loadI8
  | loadU8
  | loadI4
  | storeF8E4M3
  | storeF8E5M2
  | storeI8
  | storeU8
  | storeI4
  | castF8E4M3
  | castF8E5M2
  | castI8
  | castU8
  | tcMmaI8
  | tcMmaF8E4M3
  | tcMmaF8E5M2
  | dequantOp
  | mxBlockScale
  | atomicF32Add
  | dotMixedF16
  | dotMixedBF16
  | fp32Reassoc
  | custom (reason : String)
  deriving DecidableEq, Repr, BEq

inductive FPMode where
  | exact
  | ieeeF32
  | mixedPrecision
  | fastMath
  deriving DecidableEq, Repr, BEq

/-- Explicit numerical contract supplied by the compilation campaign / verifier.
    Under `mode = .exact`, NO non-exact `PrecisionTag` is permitted anywhere in KernelIR!
    Under `ieeeF32` / `mixedPrecision` / `fastMath`, every non-exact tag derived directly
    from KernelIR MUST belong to `allowedTags`, and error budgets are bounded explicitly. -/
structure FPContract where
  mode           : FPMode := .ieeeF32
  allowedTags    : List PrecisionTag := []
  maxRelErrScale : Nat := 0   -- upper bound in units of 2^-24 (f32) or 2^-10 (f16)
  maxAbsErrScale : Nat := 0
  deriving DecidableEq, Repr, BEq

def FPContract.strictExact : FPContract :=
  { mode := .exact, allowedTags := [], maxRelErrScale := 0, maxAbsErrScale := 0 }

def FPContract.ieeeStandard : FPContract :=
  { mode := .ieeeF32, allowedTags := [.fp32Reassoc], maxRelErrScale := 16, maxAbsErrScale := 16 }

def FPContract.mixedStandard : FPContract :=
  { mode := .mixedPrecision
    allowedTags := [.fp32Reassoc, .loadF16, .loadBF16, .storeF16, .storeBF16,
                    .castF16, .castBF16, .tcMmaF16, .tcMmaBF16,
                    .dotMixedF16, .dotMixedBF16, .atomicF32Add]
    maxRelErrScale := 1024
    maxAbsErrScale := 1024 }

def FPContract.fastMathStandard : FPContract :=
  { mode := .fastMath
    allowedTags := [.fp32Reassoc, .fastExp, .fastRsqrt, .loadF16, .loadBF16,
                    .storeF16, .storeBF16, .castF16, .castBF16,
                    .tcMmaF16, .tcMmaBF16, .dotMixedF16, .dotMixedBF16, .atomicF32Add]
    maxRelErrScale := 4096
    maxAbsErrScale := 4096 }

def FPContract.lowPrecStandard : FPContract :=
  { mode := .mixedPrecision
    allowedTags := [.fp32Reassoc, .loadF16, .loadBF16, .storeF16, .storeBF16,
                    .castF16, .castBF16, .tcMmaF16, .tcMmaBF16,
                    .loadF8E4M3, .loadF8E5M2, .loadI8, .loadU8, .loadI4,
                    .storeF8E4M3, .storeF8E5M2, .storeI8, .storeU8, .storeI4,
                    .castF8E4M3, .castF8E5M2, .castI8, .castU8,
                    .tcMmaI8, .tcMmaF8E4M3, .tcMmaF8E5M2, .dequantOp, .mxBlockScale,
                    .dotMixedF16, .dotMixedBF16, .atomicF32Add]
    maxRelErrScale := 8192
    maxAbsErrScale := 8192 }

def FPContract.lowPrecFastMath : FPContract :=
  { mode := .fastMath
    allowedTags := FPContract.lowPrecStandard.allowedTags ++ [.fastExp, .fastRsqrt]
    maxRelErrScale := 16384
    maxAbsErrScale := 16384 }

/-- Decidable check: does a precision tag satisfy `c : FPContract`? -/
def FPContract.permits (c : FPContract) (tag : PrecisionTag) : Bool :=
  match tag with
  | .exact => true
  | _ =>
    match c.mode with
    | .exact => false
    | _      => c.allowedTags.contains tag

/-- Decidable check: do ALL precision tags derived from executable KernelIR satisfy `c`? -/
def FPContract.permitsAll (c : FPContract) (tags : List PrecisionTag) : Bool :=
  tags.all c.permits

/-- Soundness lemma closing the `cast<f16>` / `fast_math` / `atomic` loophole:
    if `c.mode = .exact` and `c.permitsAll tags = true`, then EVERY tag in `tags` MUST be `.exact`! -/
theorem FPContract.exact_forbids_non_exact (c : FPContract) (tags : List PrecisionTag)
    (hExact : c.mode = .exact) (hPerm : c.permitsAll tags = true) :
    ∀ t ∈ tags, t = .exact := by
  intro t ht
  unfold FPContract.permitsAll at hPerm
  rw [List.all_eq_true] at hPerm
  have hp := hPerm t ht
  unfold FPContract.permits at hp
  cases t with
  | exact => rfl
  | _ =>
    rw [hExact] at hp
    cases hp

/-! ### 2. Hardware Target Execution Contracts (CPU / CUDA / ROCm) -/

inductive TargetArch where
  | cpu
  | cuda
  | rocm
  deriving DecidableEq, Repr, BEq

structure HWContract where
  arch               : TargetArch
  supportedWaveSizes : List Nat := [32]
  maxSmemBytes       : Nat := 49152
  maxThreadsPerCta   : Nat := 1024
  forbidPtxAsm       : Bool := false
  deriving DecidableEq, Repr, BEq

def HWContract.cpuDefault : HWContract :=
  { arch := .cpu, supportedWaveSizes := [1, 4, 8, 16, 32], maxSmemBytes := 0,
    maxThreadsPerCta := 1024, forbidPtxAsm := true }

def HWContract.cudaDefault : HWContract :=
  { arch := .cuda, supportedWaveSizes := [32], maxSmemBytes := 49152,
    maxThreadsPerCta := 1024, forbidPtxAsm := false }

def HWContract.cudaAmpere : HWContract :=
  { arch := .cuda, supportedWaveSizes := [32], maxSmemBytes := 101376,
    maxThreadsPerCta := 1024, forbidPtxAsm := false }

def HWContract.cudaA100 : HWContract :=
  { arch := .cuda, supportedWaveSizes := [32], maxSmemBytes := 166912,
    maxThreadsPerCta := 1024, forbidPtxAsm := false }

def HWContract.rocmCDNA : HWContract :=
  { arch := .rocm, supportedWaveSizes := [64], maxSmemBytes := 65536,
    maxThreadsPerCta := 1024, forbidPtxAsm := true }

def HWContract.rocmRDNA : HWContract :=
  { arch := .rocm, supportedWaveSizes := [32, 64], maxSmemBytes := 65536,
    maxThreadsPerCta := 1024, forbidPtxAsm := true }

def HWContract.rocmAny : HWContract :=
  { arch := .rocm, supportedWaveSizes := [32, 64], maxSmemBytes := 65536,
    maxThreadsPerCta := 1024, forbidPtxAsm := true }

/-- Checks hardware launch parameters against `HWContract`. -/
def HWContract.checkLaunch (hw : HWContract) (arch : TargetArch) (waveSize threadsPerCta smemBytes : Nat) : Bool :=
  (arch == hw.arch) &&
  (match arch with
   | .cpu => threadsPerCta ≥ 1
   | .cuda | .rocm =>
     hw.supportedWaveSizes.contains waveSize &&
     waveSize > 0 &&
     threadsPerCta > 0 &&
     threadsPerCta ≤ hw.maxThreadsPerCta &&
     threadsPerCta % waveSize == 0 &&
     smemBytes ≤ hw.maxSmemBytes)

/-- Required full warp/wavefront active mask for a given wavefront width. -/
def expectedWaveMask (waveSize : Nat) : Nat :=
  if waveSize == 64 then 0xFFFFFFFFFFFFFFFF else 0xFFFFFFFF

/-! ### 3. Monotonic Numerical Refinement & Exact-Real Equivalence Bridge -/

/-- Monotonic ULP / rounding-unit error bound model (`errUnits` in units of machine epsilon). -/
structure ErrorBudget where
  errUnits : Nat
  deriving DecidableEq, Repr, BEq

def ErrorBudget.exact : ErrorBudget := ⟨0⟩

def ErrorBudget.tagCost : PrecisionTag → Nat
  | .exact        => 0
  | .fp32Reassoc  => 1
  | .loadBF16     => 16
  | .storeBF16    => 16
  | .castBF16     => 16
  | .dotMixedBF16 => 32
  | .tcMmaBF16    => 32
  | .loadF16      => 8
  | .storeF16     => 8
  | .castF16      => 8
  | .dotMixedF16  => 16
  | .tcMmaF16     => 16
  | .loadF8E4M3   => 64
  | .loadF8E5M2   => 128
  | .loadI8       => 32
  | .loadU8       => 32
  | .loadI4       => 128
  | .storeF8E4M3  => 64
  | .storeF8E5M2  => 128
  | .storeI8      => 32
  | .storeU8      => 32
  | .storeI4      => 128
  | .castF8E4M3   => 64
  | .castF8E5M2   => 128
  | .castI8       => 32
  | .castU8       => 32
  | .tcMmaI8      => 32
  | .tcMmaF8E4M3  => 64
  | .tcMmaF8E5M2  => 128
  | .dequantOp    => 16
  | .mxBlockScale => 16
  | .fastExp      => 8
  | .fastRsqrt    => 4
  | .atomicF32Add => 4
  | .custom _     => 64

def ErrorBudget.ofTags (tags : List PrecisionTag) : ErrorBudget :=
  ⟨tags.foldl (fun acc t => acc + ErrorBudget.tagCost t) 0⟩

theorem ErrorBudget.ofTags_all_exact (tags : List PrecisionTag)
    (h : ∀ t ∈ tags, t = .exact) :
    (ErrorBudget.ofTags tags).errUnits = 0 := by
  unfold ErrorBudget.ofTags
  suffices ∀ (init : Nat), (tags.foldl (fun acc t => acc + ErrorBudget.tagCost t) init) = init by
    exact this 0
  induction tags with
  | nil => intro init; rfl
  | cons x xs ih =>
    intro init
    have hx : x = .exact := h x (by simp)
    subst hx
    have hxs : ∀ t ∈ xs, t = .exact := fun t ht => h t (by simp [ht])
    simp only [List.foldl_cons, ErrorBudget.tagCost, Nat.add_zero]
    exact ih hxs init

/-- Exact-real monoid chunk-fusion soundness bridge (re-exporting `Bean.ExpField` proofs
    for arbitrary chunk sizes `B > 0` across all Bean ML monoids). -/
theorem exact_monoid_chunk_refinement {R : Type} [Bean.ExpField R] (B : Nat) (hB : B > 0) :
    (∀ xs : List R, Bean.chunkFoldM (Bean.ExpField.sumMonoid R) B hB xs = Bean.foldM (Bean.ExpField.sumMonoid R) xs) ∧
    (∀ xs : List R, Bean.ExpField.denoteLSE (Bean.chunkFoldM (Bean.ExpField.onlineLSEMonoid R) B hB xs) =
                    Bean.foldM (Bean.ExpField.sumMonoid R) (xs.map Bean.ExpField.exp)) ∧
    (∀ ps : List (R × R), Bean.chunkFoldM (Bean.ExpField.onlineSoftmaxMonoid R) B hB ps =
                          Bean.foldM (Bean.ExpField.onlineSoftmaxMonoid R) ps) ∧
    (∀ ps : List (R × R), Bean.chunkFoldM (Bean.productMonoid (Bean.ExpField.onlineLSEMonoid R) (Bean.ExpField.sumMonoid R)) B hB ps =
                          Bean.foldM (Bean.productMonoid (Bean.ExpField.onlineLSEMonoid R) (Bean.ExpField.sumMonoid R)) ps) ∧
    (∀ xs : List R, Bean.chunkFoldM (Bean.ExpField.sumMonoid R) B hB xs = Bean.foldM (Bean.ExpField.sumMonoid R) xs) :=
  ⟨Bean.chunkFold_eq_fold (Bean.ExpField.sumMonoid R) B hB,
   Bean.ExpField.chunked_onlineLSE_denote_exact B hB,
   Bean.chunkFold_eq_fold (Bean.ExpField.onlineSoftmaxMonoid R) B hB,
   Bean.chunkFold_eq_fold (Bean.productMonoid (Bean.ExpField.onlineLSEMonoid R) (Bean.ExpField.sumMonoid R)) B hB,
   Bean.ExpField.tiled_dot_eq_naive B hB⟩

end Bean.Verified
