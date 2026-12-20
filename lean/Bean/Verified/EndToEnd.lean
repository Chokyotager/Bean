/-
  Bean/Verified/EndToEnd.lean
  ---------------------------
  End-to-end machine-checked compiler correctness theorems for Bean, composing:
    1. Compositional algorithmic pipeline (`end_to_end_alg_sound`):
        raw `.gbean` bytes → `SrcAlgProg` → `CompiledBytecode` (`VMInstr`)
        → 4×`uint32_t` CUDA VM device word stream → executable `KProgram`
        → emitted CPU/CUDA/ROCm `TargetModule` (ordered `TargetExpr` ASTs!)
    2. Hand-authored algorithmic source pipeline (`end_to_end_alg_src_sound`):
        `SrcAlgProg` → executable `KProgram` → emitted `TargetModule`
    3. ML tensor kernel pipeline (`end_to_end_ml_sound`):
        `SrcMLProg` → executable `KProgram` (ZERO self-attesting metadata;
        verifying loop bounds, fold/contract coverage, row-major addressing,
        output ownership & safety!) → emitted `TargetModule` (ordered `TargetExpr` ASTs!)
    4. Optimization-preserving ML pipeline (`end_to_end_ml_opt_sound`):
        original `SrcMLProg` → optimized `SrcMLProg` → executable `KProgram`
        → emitted `TargetModule`!

  Zero `sorry`, zero custom axioms.
-/
import Bean.Verified.AlgValidator
import Bean.Verified.OptSound
import Bean.Verified.TargetValidator

namespace Bean.Verified

private theorem evalAlgStmts_preserves_inputs {V : Type} (M : ArithModel V) :
    ∀ (ss : List AlgStmt) (st st' : AlgExecState V),
      evalAlgStmts M st ss = .ok st' → st'.inputs = st.inputs
  | [], st, st', h => by
    unfold evalAlgStmts at h; injection h with hEq; rw [hEq]
  | s :: rest, st, st', h => by
    unfold evalAlgStmts at h
    cases h1 : evalAlgStmt M st s with
    | fault k => simp [h1] at h
    | ok st1 =>
      simp only [h1] at h
      have hi1 := evalAlgStmt_preserves_readonly M st st1 s h1
      have hi2 := evalAlgStmts_preserves_inputs M rest st1 st' h
      rw [hi2, hi1]

/-! ### 1. End-to-End Compositional Algorithmic Compiler Correctness -/

def validateEndToEndAlg
    (layout : VMLayout)
    (genomeBytes : Option (List Nat))
    (src : SrcAlgProg)
    (vm : List VMInstr)
    (packedWords : List UInt32)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  let decodeOk := match genomeBytes with
    | some bs => validateAlgGenomeDecode layout bs vm
    | none    => true
  decodeOk &&
  validateVMWordStream vm packedWords &&
  validateAlgBytecode layout src vm &&
  validateAlgKIR src kir fp hw &&
  validateTargetModule kir tgt fp hw

theorem end_to_end_alg_sound
    (layout : VMLayout)
    (genomeBytes : Option (List Nat))
    (src : SrcAlgProg)
    (vm : List VMInstr)
    (packedWords : List UInt32)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract)
    (h : validateEndToEndAlg layout genomeBytes src vm packedWords kir tgt fp hw = true) :
    (∀ bs, genomeBytes = some bs → validateAlgGenomeDecode layout bs vm = true) ∧
    validateVMWordStream vm packedWords = true ∧
    (∀ (V : Type) (M : ArithModel V) (env : AlgInitEnv V),
      evalVM M layout vm (env.toVMState M layout) = evalSrcAlg M layout src env) ∧
    (∀ (V : Type) (M : ArithModel V) (st st' : AlgExecState V),
      evalAlgStmts M st src.body = .ok st' → st'.inputs = st.inputs) ∧
    src.inputs = kir.inputs ∧
    src.states = kir.states ∧
    src.outputs = kir.outputs ∧
    checkAlgKStmtsMatch kir src.body kir.body = true ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    hw.checkLaunch kir.launch.target kir.launch.warpSize kir.launch.threadsPerCta kir.launch.dynamicSmemBytes = true ∧
    (hw.forbidPtxAsm = true → tgt.hasPtxAsm = false) ∧
    (∀ m ∈ tgt.waveMaskLiterals, m = expectedWaveMask tgt.launchWaveSize) ∧
    tgt.ctaBarrierCount = expectedTargetBarriersKIR kir ∧
    tgt.paramNames = expectedTargetParamNames kir ∧
    tgt.dimNames = kir.dimArgs ∧
    (∀ ts ∈ tgt.stores, ∃ ks ∈ collectKIROutputStores kir,
      ts.tensorName = ks.tensorName ∧ ts.isAtomic = ks.isAtomic ∧
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env ks.offsetExpr = evalTargetExpr M env ts.offsetExpr ∧
        evalTargetExpr M env ks.valExpr = evalTargetExpr M env ts.valExpr)) := by
  unfold validateEndToEndAlg at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨hDec, hWords⟩, hVM⟩, hKIR⟩, hTgt⟩
  have hKIRSound := validateAlgKIR_sound src kir fp hw hKIR
  have hTgtSound := validateTargetModule_sound kir tgt fp hw hTgt
  refine ⟨?_, hWords, ?_, ?_, hKIRSound.1, hKIRSound.2.1, hKIRSound.2.2.1, hKIRSound.2.2.2.1,
    hKIRSound.2.2.2.2.1, hKIRSound.2.2.2.2.2.1, hKIRSound.2.2.2.2.2.2.1,
    hKIRSound.2.2.2.2.2.2.2.1, hKIRSound.2.2.2.2.2.2.2.2,
    hTgtSound.2.2.2.1, hTgtSound.2.2.2.2.1, hTgtSound.2.2.2.2.2.1,
    hTgtSound.2.2.2.2.2.2.2.2.2.1, hTgtSound.2.2.2.2.2.2.2.2.2.2.1,
    hTgtSound.2.2.2.2.2.2.2.2.2.2.2.2⟩
  · intro bs hbs
    rw [hbs] at hDec
    exact hDec
  · intro V M env
    exact validateAlgBytecode_sound M layout src vm hVM env
  · intro V M st st' hOk
    exact evalAlgStmts_preserves_inputs M src.body st st' hOk

/-! ### 2. End-to-End Hand-Authored Algorithmic Source Correctness (`SrcAlgProg` → `KProgram` → `TargetModule`) -/

def validateEndToEndAlgSrc
    (src : SrcAlgProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  validateAlgKIR src kir fp hw &&
  validateTargetModule kir tgt fp hw

theorem end_to_end_alg_src_sound
    (src : SrcAlgProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract)
    (h : validateEndToEndAlgSrc src kir tgt fp hw = true) :
    (∀ (V : Type) (M : ArithModel V) (st st' : AlgExecState V),
      evalAlgStmts M st src.body = .ok st' → st'.inputs = st.inputs) ∧
    src.inputs = kir.inputs ∧
    src.states = kir.states ∧
    src.outputs = kir.outputs ∧
    checkAlgKStmtsMatch kir src.body kir.body = true ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    hw.checkLaunch kir.launch.target kir.launch.warpSize kir.launch.threadsPerCta kir.launch.dynamicSmemBytes = true ∧
    (hw.forbidPtxAsm = true → tgt.hasPtxAsm = false) ∧
    (∀ m ∈ tgt.waveMaskLiterals, m = expectedWaveMask tgt.launchWaveSize) ∧
    tgt.ctaBarrierCount = expectedTargetBarriersKIR kir ∧
    tgt.paramNames = expectedTargetParamNames kir ∧
    tgt.dimNames = kir.dimArgs ∧
    (∀ ts ∈ tgt.stores, ∃ ks ∈ collectKIROutputStores kir,
      ts.tensorName = ks.tensorName ∧ ts.isAtomic = ks.isAtomic ∧
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env ks.offsetExpr = evalTargetExpr M env ts.offsetExpr ∧
        evalTargetExpr M env ks.valExpr = evalTargetExpr M env ts.valExpr)) := by
  unfold validateEndToEndAlgSrc at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hKIR, hTgt⟩
  have hK := validateAlgKIR_sound src kir fp hw hKIR
  have hT := validateTargetModule_sound kir tgt fp hw hTgt
  refine ⟨?_, hK.1, hK.2.1, hK.2.2.1, hK.2.2.2.1,
    hK.2.2.2.2.1, hK.2.2.2.2.2.1, hK.2.2.2.2.2.2.1, hK.2.2.2.2.2.2.2.1, hK.2.2.2.2.2.2.2.2,
    hT.2.2.2.1, hT.2.2.2.2.1, hT.2.2.2.2.2.1,
    hT.2.2.2.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2.2.2.2.1,
    hT.2.2.2.2.2.2.2.2.2.2.2.2⟩
  intro V M st st' hOk
  exact evalAlgStmts_preserves_inputs M src.body st st' hOk

/-! ### 3. End-to-End ML Tensor Kernel Compiler Correctness -/

def validateEndToEndML
    (src : SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  validateMLKIR src kir fp hw &&
  validateTargetModule kir tgt fp hw

theorem end_to_end_ml_sound
    (src : SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract)
    (h : validateEndToEndML src kir tgt fp hw = true) :
    src.inputs = kir.inputs ∧
    src.outputs = kir.outputs ∧
    (∀ outP ∈ src.outputs, ∃ ks ∈ (extractKIRMLSummary kir).stores, ks.1 = outP.name) ∧
    (∀ ks ∈ (extractKIRMLSummary kir).stores,
      ∃ ss ∈ (extractSrcMLSummary src).stores,
        ks.1 = ss.1 ∧ ks.2.1 = ss.2.1 ∧
        (∀ aenv, evalAddr aenv ss.2.2.1 = evalAddr aenv ks.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V) (env : CanonValEnv V),
          evalCanonML M env ss.2.2.2 = evalCanonML M env ks.2.2.2)) ∧
    (∀ sf ∈ (extractSrcMLSummary src).folds, sf ∈ (extractKIRMLSummary kir).folds) ∧
    (∀ sc ∈ (extractSrcMLSummary src).contracts, sc ∈ (extractKIRMLSummary kir).contracts) ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    hw.checkLaunch kir.launch.target kir.launch.warpSize kir.launch.threadsPerCta kir.launch.dynamicSmemBytes = true ∧
    (fp.mode = .exact →
      (∀ t ∈ derivePrecisionFromKIR kir, t = .exact) ∧
      tgt.usesFastMathIntrinsic = false ∧
      tgt.usesAtomicAdd = false) ∧
    tgt.arch = kir.launch.target ∧
    tgt.arch = hw.arch ∧
    (hw.forbidPtxAsm = true → tgt.hasPtxAsm = false) ∧
    (∀ m ∈ tgt.waveMaskLiterals, m = expectedWaveMask tgt.launchWaveSize) ∧
    tgt.ctaBarrierCount = expectedTargetBarriersKIR kir ∧
    tgt.paramNames = expectedTargetParamNames kir ∧
    tgt.dimNames = kir.dimArgs ∧
    (∀ outP ∈ kir.outputs, ∃ ts ∈ tgt.stores, ts.tensorName = outP.name) ∧
    (∀ ts ∈ tgt.stores, ∃ ks ∈ collectKIROutputStores kir,
      ts.tensorName = ks.tensorName ∧ ts.isAtomic = ks.isAtomic ∧
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env ks.offsetExpr = evalTargetExpr M env ts.offsetExpr ∧
        evalTargetExpr M env ks.valExpr = evalTargetExpr M env ts.valExpr)) := by
  unfold validateEndToEndML at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hML, hTgt⟩
  have hM := validateMLKIR_sound src kir fp hw hML
  have hT := validateTargetModule_sound kir tgt fp hw hTgt
  refine ⟨hM.1, hM.2.1, hM.2.2.1, hM.2.2.2.1, hM.2.2.2.2.1, hM.2.2.2.2.2.1,
    hM.2.2.2.2.2.2.1, hM.2.2.2.2.2.2.2.1, hM.2.2.2.2.2.2.2.2.1, hM.2.2.2.2.2.2.2.2.2.1,
    hM.2.2.2.2.2.2.2.2.2.2.1, ?_,
    hT.1, hT.2.1, hT.2.2.2.1, hT.2.2.2.2.1, hT.2.2.2.2.2.1,
    hT.2.2.2.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2.2.2.2.1,
    hT.2.2.2.2.2.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2.2.2.2.2.2⟩
  intro hEx
  have hFpT := hT.2.2.2.2.2.2.2.2.1 hEx
  exact ⟨hM.2.2.2.2.2.2.2.2.2.2.2 hEx, hFpT.1, hFpT.2⟩

/-! ### 4. End-to-End Optimization-Preserving ML Pipeline (`origSrc` → `optSrc` → `KProgram` → `TargetModule`) -/

def validateEndToEndMLWithOpt
    (origSrc optSrc : SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  validateMLOptEquiv origSrc optSrc &&
  validateEndToEndML optSrc kir tgt fp hw

/-- **End-to-End Optimization-Preserving ML Soundness Theorem**:
    Composes `validateMLOptEquiv_sound` (`origSrc ≡ optSrc`) with `end_to_end_ml_sound`
    (`optSrc ≡ kir ≡ tgt`) by transitivity to establish exact semantic, address, fold/contract
    coverage, safety, and ordered target-expression preservation directly from `origSrc`
    through optimization, `KernelIR`, and emitted CPU/CUDA/ROCm code! -/
theorem end_to_end_ml_opt_sound
    (origSrc optSrc : SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract)
    (h : validateEndToEndMLWithOpt origSrc optSrc kir tgt fp hw = true) :
    origSrc.inputs = kir.inputs ∧
    origSrc.outputs = kir.outputs ∧
    (∀ ks ∈ (extractKIRMLSummary kir).stores,
      ∃ os ∈ (extractSrcMLSummary origSrc).stores,
        ks.1 = os.1 ∧ ks.2.1 = os.2.1 ∧
        (∀ aenv, evalAddr aenv os.2.2.1 = evalAddr aenv ks.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V), CommArithLaw M → ∀ (env : CanonValEnv V),
          evalCanonML M env os.2.2.2 = evalCanonML M env ks.2.2.2)) ∧
    (∀ sf ∈ (extractSrcMLSummary origSrc).folds, sf ∈ (extractKIRMLSummary kir).folds) ∧
    (∀ sc ∈ (extractSrcMLSummary origSrc).contracts, sc ∈ (extractKIRMLSummary kir).contracts) ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    (∀ ts ∈ tgt.stores, ∃ ks ∈ collectKIROutputStores kir,
      ts.tensorName = ks.tensorName ∧ ts.isAtomic = ks.isAtomic ∧
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env ks.offsetExpr = evalTargetExpr M env ts.offsetExpr ∧
        evalTargetExpr M env ks.valExpr = evalTargetExpr M env ts.valExpr)) := by
  unfold validateEndToEndMLWithOpt at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hOpt, hE2E⟩
  have hO := validateMLOptEquiv_sound origSrc optSrc hOpt
  have hE := end_to_end_ml_sound optSrc kir tgt fp hw hE2E
  refine ⟨hO.1.trans hE.1, hO.2.1.trans hE.2.1, ?_, ?_, ?_,
    hE.2.2.2.2.2.2.1, hE.2.2.2.2.2.2.2.1, hE.2.2.2.2.2.2.2.2.1, hE.2.2.2.2.2.2.2.2.2.1,
    hE.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
  · intro ks hks
    rcases hE.2.2.2.1 ks hks with ⟨ps, hpsMem, h1, h2, hAddr1, hVal1⟩
    rcases hO.2.2.1 ps hpsMem with ⟨os, hosMem, h3, h4, hAddr2, hVal2⟩
    refine ⟨os, hosMem, h1.trans h3, h2.trans h4, ?_, ?_⟩
    · intro aenv; exact (hAddr2 aenv).trans (hAddr1 aenv)
    · intro V M hComm env; exact (hVal2 V M hComm env).trans (hVal1 V M env)
  · intro sf hsf
    exact hE.2.2.2.2.1 sf (hO.2.2.2.1 sf hsf)
  · intro sc hsc
    exact hE.2.2.2.2.2.1 sc (hO.2.2.2.2 sc hsc)

end Bean.Verified
