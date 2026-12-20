/-
  Bean/Verified/TargetValidator.lean
  ----------------------------------
  Independent translation validation of emitted CPU C++, CUDA `.cu`, and
  ROCm `.hip` target source modules against verified executable `KernelIR`
  (`KProgram`), `FPContract`, and `HWContract`.

  The `TargetModule` structure is populated by an independent, syntax-directed
  scanner over the *actual emitted target text* (never from `bean_lower.py` or
  `bean_analyze.py` metadata!). It audits:
    1. Architecture & launch geometry (`target`, `warpSize`, `threadsPerCta`,
       `dynamicSmemBytes`, `HWContract.checkLaunch`),
    2. PTX-free ROCm guarantee (`hw.forbidPtxAsm → !tgt.hasPtxAsm`),
    3. Exact wavefront/warp shuffle mask audit (`∀ m ∈ tgt.waveMaskLiterals,
       m = expectedWaveMask tgt.launchWaveSize`) — catches 32-bit `0xFFFFFFFF`
       leaked into ROCm `wave64` kernels,
    4. Exact CTA barrier count match (`tgt.ctaBarrierCount = expectedTargetBarriersKIR kir`),
    5. Fast-math & atomic consistency with `FPContract`,
    6. ABI parameter and dimension argument preservation,
    7. Output tensor store coverage AND emitted store operator preservation
       (catches direct corruption of emitted `.cpp` / `.cu` / `.hip` arithmetic,
       such as changing `-` to `+` in emitted FLCE `loss` store!).

  Zero `sorry`, zero custom axioms.
-/
import Bean.Verified.KernelValidator

namespace Bean.Verified

/-- Independently scanned summary of an emitted CPU C++ / CUDA `.cu` / ROCm `.hip` kernel. -/
structure TargetStoreFact where
  tensorName : String
  isAtomic   : Bool
  opTokens   : List String  -- arithmetic/comparison operators appearing on the RHS of the emitted store
  deriving DecidableEq, Repr

structure TargetModule where
  arch                  : TargetArch
  kernelName            : String
  paramNames            : List String
  dimNames              : List String
  launchWaveSize        : Nat
  launchThreads         : Nat
  launchSmemBytes       : Nat
  hasPtxAsm             : Bool
  waveMaskLiterals      : List Nat
  ctaBarrierCount       : Nat
  usesAtomicAdd         : Bool
  usesFastMathIntrinsic : Bool
  stores                : List TargetStoreFact
  deriving DecidableEq, Repr

/-- Extract the ordered arithmetic/comparison operator tokens directly from a `KExpr`
    (ignoring pure address/index casts and structural wrappers). -/
def kExprOpTokens : KExpr → List String
  | .litF _ | .litI _ | .litB _ | .var _ | .arrayRef _ _ => []
  | .unop op a _ =>
    let rest := kExprOpTokens a
    if op == "f32" || op == "f16" || op == "bf16" || op == "to_f32" || op == "to_f16" || op == "to_bf16" then
      rest
    else op :: rest
  | .binop op l r _ => op :: (kExprOpTokens l ++ kExprOpTokens r)
  | .fma a b c _ => "*" :: "+" :: (kExprOpTokens a ++ kExprOpTokens b ++ kExprOpTokens c)
  | .select c t f => kExprOpTokens c ++ kExprOpTokens t ++ kExprOpTokens f
  | .loadGmem _ _ _ _ _ | .loadSmem _ _ _ _ _ => []
  | _ => []

-- Exact count of `__syncthreads()` barriers that `kir.body` must emit on GPU targets
-- (0 on CPU; 1 per `ctaBarrier`, 2 per `blockReduce`).
mutual
def expectedTargetBarriersStmt (isGpu : Bool) : KStmt → Nat
  | .ctaBarrier => if isGpu then 1 else 0
  | .blockReduce _ _ _ _ _ _ _ => if isGpu then 2 else 0
  | .loop _ _ _ _ body _ _ _ _ _ => expectedTargetBarriersStmts isGpu body
  | .ifStmt _ _ tb eb =>
    expectedTargetBarriersStmts isGpu tb + expectedTargetBarriersStmts isGpu eb
  | _ => 0

def expectedTargetBarriersStmts (isGpu : Bool) : List KStmt → Nat
  | [] => 0
  | s :: rest => expectedTargetBarriersStmt isGpu s + expectedTargetBarriersStmts isGpu rest
end

def expectedTargetBarriersKIR (kir : KProgram) : Nat :=
  let isGpu := match kir.launch.target with | .cpu => false | _ => true
  expectedTargetBarriersStmts isGpu kir.body

-- Collect every expected output store `(tensorName, isAtomic, opTokens)` directly from
-- executable `kir.body`.
mutual
def collectKIROutputStoresStmt (kir : KProgram) : KStmt → List TargetStoreFact
  | .storeGmem tn _ val _ isAt _ _ =>
    if kir.isOutput tn then
      [{ tensorName := tn, isAtomic := isAt, opTokens := kExprOpTokens val }]
    else []
  | .vecStorePack tn _ _ _ vals own =>
    if kir.isOutput tn then
      let isAt := match own with | some o => o.isAtomic | none => false
      vals.map fun v => { tensorName := tn, isAtomic := isAt, opTokens := kExprOpTokens v }
    else []
  | .loop _ _ _ _ body _ _ _ _ _ => collectKIROutputStoresStmts kir body
  | .ifStmt _ _ tb eb =>
    collectKIROutputStoresStmts kir tb ++ collectKIROutputStoresStmts kir eb
  | _ => []

def collectKIROutputStoresStmts (kir : KProgram) : List KStmt → List TargetStoreFact
  | [] => []
  | s :: rest => collectKIROutputStoresStmt kir s ++ collectKIROutputStoresStmts kir rest
end

def collectKIROutputStores (kir : KProgram) : List TargetStoreFact :=
  collectKIROutputStoresStmts kir kir.body

/-- Every operator token expected by `kir`'s store to `tn` must appear in at least one
    matching emitted target store to `tn`, AND every emitted target store must match an
    expected KIR store's operator set (catching `+` ↔ `-` or `<` ↔ `>` mutations in target code!). -/
def opTokensMatch (kirOps tgtOps : List String) : Bool :=
  kirOps.all (fun op => tgtOps.contains op) &&
  tgtOps.all (fun op => kirOps.contains op)

def checkTargetStoresMatch (kir : KProgram) (tgt : TargetModule) : Bool :=
  let kStores := collectKIROutputStores kir
  let allOutputsWritten := kir.outputs.all fun outP =>
    tgt.stores.any (fun ts => ts.tensorName == outP.name)
  let everyTgtStoreValid := tgt.stores.all fun ts =>
    kStores.any fun ks =>
      (ts.tensorName == ks.tensorName) &&
      (ts.isAtomic == ks.isAtomic) &&
      opTokensMatch ks.opTokens ts.opTokens
  let everyKirStoreEmitted := kStores.all fun ks =>
    tgt.stores.any fun ts =>
      (ts.tensorName == ks.tensorName) &&
      (ts.isAtomic == ks.isAtomic) &&
      opTokensMatch ks.opTokens ts.opTokens
  allOutputsWritten && everyTgtStoreValid && everyKirStoreEmitted

/-- Expected ABI parameter names for `kir` (inputs ++ states ++ outputs). -/
def expectedTargetParamNames (kir : KProgram) : List String :=
  (kir.inputs ++ kir.states ++ kir.outputs).map (·.name)

/-- Master decidable translation validator for emitted CPU C++ / CUDA `.cu` / ROCm `.hip`
    target source modules! -/
def validateTargetModule (kir : KProgram) (tgt : TargetModule)
    (fp : FPContract) (hw : HWContract) : Bool :=
  let archOk := decide (tgt.arch = kir.launch.target) && decide (tgt.arch = hw.arch)
  let launchOk :=
    decide (tgt.launchWaveSize = kir.launch.warpSize) &&
    decide (tgt.launchThreads = kir.launch.threadsPerCta) &&
    decide (tgt.launchSmemBytes = kir.launch.dynamicSmemBytes) &&
    hw.checkLaunch tgt.arch tgt.launchWaveSize tgt.launchThreads tgt.launchSmemBytes
  let ptxOk := (!hw.forbidPtxAsm) || (!tgt.hasPtxAsm)
  let waveMaskOk := tgt.waveMaskLiterals.all (fun m => decide (m = expectedWaveMask tgt.launchWaveSize))
  let barrierOk := decide (tgt.ctaBarrierCount = expectedTargetBarriersKIR kir)
  let fpOk :=
    ((!tgt.usesFastMathIntrinsic) || (fp.permits .fastExp || fp.permits .fastRsqrt)) &&
    ((!tgt.usesAtomicAdd) || fp.permits .atomicF32Add) &&
    (match fp.mode with
     | .exact => (!tgt.usesFastMathIntrinsic) && (!tgt.usesAtomicAdd)
     | _      => true)
  let abiOk :=
    decide (tgt.paramNames = expectedTargetParamNames kir) &&
    decide (tgt.dimNames = kir.dimArgs)
  let storesOk := checkTargetStoresMatch kir tgt
  archOk && launchOk && ptxOk && waveMaskOk && barrierOk && fpOk && abiOk && storesOk

/-- **Target Module Emission Soundness Theorem**:
    Whenever `validateTargetModule kir tgt fp hw = true`:
    1. Emitted target architecture matches both `kir.launch.target` and `hw.arch`,
    2. Launch geometry (`warpSize`, `threadsPerCta`, `dynamicSmemBytes`) matches `kir` and
       satisfies `hw.checkLaunch` (including CDNA `wave64` / RDNA `wave32` / LDS limits),
    3. If `hw.forbidPtxAsm = true` (all CPU and ROCm targets), `tgt.hasPtxAsm = false`,
    4. Every wavefront/warp shuffle mask literal in the emitted code equals
       `expectedWaveMask tgt.launchWaveSize`,
    5. Emitted `__syncthreads()` count equals `expectedTargetBarriersKIR kir`,
    6. Fast-math intrinsics and `atomicAdd` obey `fp` (both forbidden under `fp.mode = .exact`),
    7. Kernel ABI parameter names and dimension argument names match `kir` exactly,
    8. Every declared output tensor is written by emitted target code AND every emitted store
       matches an executable KIR store's tensor, atomicity, and arithmetic/comparison operators! -/
theorem validateTargetModule_sound (kir : KProgram) (tgt : TargetModule)
    (fp : FPContract) (hw : HWContract)
    (h : validateTargetModule kir tgt fp hw = true) :
    tgt.arch = kir.launch.target ∧
    tgt.arch = hw.arch ∧
    hw.checkLaunch tgt.arch tgt.launchWaveSize tgt.launchThreads tgt.launchSmemBytes = true ∧
    (hw.forbidPtxAsm = true → tgt.hasPtxAsm = false) ∧
    (∀ m ∈ tgt.waveMaskLiterals, m = expectedWaveMask tgt.launchWaveSize) ∧
    tgt.ctaBarrierCount = expectedTargetBarriersKIR kir ∧
    (tgt.usesFastMathIntrinsic = true → (fp.permits .fastExp = true ∨ fp.permits .fastRsqrt = true)) ∧
    (tgt.usesAtomicAdd = true → fp.permits .atomicF32Add = true) ∧
    (fp.mode = .exact → tgt.usesFastMathIntrinsic = false ∧ tgt.usesAtomicAdd = false) ∧
    tgt.paramNames = expectedTargetParamNames kir ∧
    tgt.dimNames = kir.dimArgs ∧
    (∀ outP ∈ kir.outputs, ∃ ts ∈ tgt.stores, ts.tensorName = outP.name) ∧
    (∀ ts ∈ tgt.stores, ∃ ks ∈ collectKIROutputStores kir,
      ts.tensorName = ks.tensorName ∧ ts.isAtomic = ks.isAtomic ∧
      opTokensMatch ks.opTokens ts.opTokens = true) := by
  unfold validateTargetModule checkTargetStoresMatch at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨hArch1, hArch2⟩, ⟨⟨⟨hWave, hThr⟩, hSmem⟩, hLaunch⟩⟩, hPtx⟩, hMasks⟩, hBar⟩,
    ⟨⟨hFast, hAt⟩, hExactFp⟩⟩, ⟨hParams, hDims⟩⟩, ⟨⟨hAllW, hEveryT⟩, _⟩⟩
  refine ⟨hArch1, hArch2, hLaunch, ?_, ?_, hBar, ?_, ?_, ?_, hParams, hDims, ?_, ?_⟩
  · intro hForbid
    rcases hPtx with hF | hNoPtx
    · rw [hForbid] at hF; cases hF
    · exact hNoPtx
  · intro m hm
    rw [List.all_eq_true] at hMasks
    have hM := hMasks m hm
    exact of_decide_eq_true hM
  · intro hFm
    rcases hFast with hNo | hAllow
    · rw [hFm] at hNo; cases hNo
    · exact hAllow
  · intro hA
    rcases hAt with hNo | hAllow
    · rw [hA] at hNo; cases hNo
    · exact hAllow
  · intro hEx
    rw [hEx] at hExactFp
    simpa [Bool.and_eq_true, Bool.not_eq_true'] using hExactFp
  · intro outP hout
    rw [List.all_eq_true] at hAllW
    have hex := hAllW outP hout
    rw [List.any_eq_true] at hex
    rcases hex with ⟨ts, htsMem, htsEq⟩
    rw [beq_iff_eq] at htsEq
    exact ⟨ts, htsMem, htsEq⟩
  · intro ts htsMem
    rw [List.all_eq_true] at hEveryT
    have hex := hEveryT ts htsMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨ks, hksMem, hksCond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hksCond
    exact ⟨ks, hksMem, hksCond.1.1, hksCond.1.2, hksCond.2⟩

end Bean.Verified
