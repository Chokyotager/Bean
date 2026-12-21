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
import Bean.Verified.AlgOptValidator
import Bean.Verified.AlgValidator
import Bean.Verified.GBeanV2
import Bean.Verified.IntervalSkip
import Bean.Verified.KernelExecSound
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
        evalTargetExpr M env ks.valExpr = evalTargetExpr M env ts.valExpr)) ∧
    checkTargetBodyMatch kir tgt = true := by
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
    hTgtSound.2.2.2.2.2.2.2.2.2.2.2.2.1, hTgtSound.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩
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
        evalTargetExpr M env ks.valExpr = evalTargetExpr M env ts.valExpr)) ∧
    checkTargetBodyMatch kir tgt = true := by
  unfold validateEndToEndAlgSrc at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hKIR, hTgt⟩
  have hK := validateAlgKIR_sound src kir fp hw hKIR
  have hT := validateTargetModule_sound kir tgt fp hw hTgt
  refine ⟨?_, hK.1, hK.2.1, hK.2.2.1, hK.2.2.2.1,
    hK.2.2.2.2.1, hK.2.2.2.2.2.1, hK.2.2.2.2.2.2.1, hK.2.2.2.2.2.2.2.1, hK.2.2.2.2.2.2.2.2,
    hT.2.2.2.1, hT.2.2.2.2.1, hT.2.2.2.2.2.1,
    hT.2.2.2.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2.2.2.2.1,
    hT.2.2.2.2.2.2.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩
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
        ks.1 = ss.1 ∧
        (ks.2.1 = ss.2.1 ∨ (ss.2.1 = false ∧ ks.2.1 = true ∧ isPureLinearContract (normCanonExpr ss.2.2.2) = true)) ∧
        (∀ aenv, evalAddr aenv ss.2.2.1 = evalAddr aenv ks.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V),
          SymContractLaw env → evalCanonML M aenv env ss.2.2.2 = evalCanonML M aenv env ks.2.2.2)) ∧
    (∀ sf ∈ (extractSrcMLSummary src).folds,
      ∃ kf ∈ (extractKIRMLSummary kir).folds,
        kf.1 = sf.1 ∧ kf.2.1 = sf.2.1 ∧
        (∀ (V : Type) (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V),
          SymContractLaw env → sf.2.2.map (evalCanonML M aenv env) = kf.2.2.map (evalCanonML M aenv env))) ∧
    (∀ sc ∈ (extractSrcMLSummary src).contracts,
      ∃ kc ∈ (extractKIRMLSummary kir).contracts,
        ∀ aenv, sc.2.2.2.2 = kc.2.2.2.2 ∧
          ((sc.1 = kc.1 ∧ sc.2.2.1 = kc.2.2.1 ∧ evalAddr aenv sc.2.1 = evalAddr aenv kc.2.1 ∧ evalAddr aenv sc.2.2.2.1 = evalAddr aenv kc.2.2.2.1) ∨
           (sc.1 = kc.2.2.1 ∧ sc.2.2.1 = kc.1 ∧ evalAddr aenv sc.2.1 = evalAddr aenv kc.2.2.2.1 ∧ evalAddr aenv sc.2.2.2.1 = evalAddr aenv kc.2.1))) ∧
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
        evalTargetExpr M env ks.valExpr = evalTargetExpr M env ts.valExpr)) ∧
    (∀ ta ∈ tgt.accums, ∃ ka ∈ collectKIRAccumFacts kir,
      ta.op = ka.op ∧
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env ka.dstExpr = evalTargetExpr M env ta.dstExpr ∧
        evalTargetExpr M env ka.srcExpr = evalTargetExpr M env ta.srcExpr)) ∧
    (∀ td ∈ tgt.decls, ∃ kd ∈ collectKIRFloatDecls kir,
      td.1 = kd.1 ∧
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env kd.2 = evalTargetExpr M env td.2)) ∧
    checkTargetBodyMatch kir tgt = true := by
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
    hT.2.2.2.2.2.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2.2.2.2.2.2.1,
    hT.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
    hT.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩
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
    (`optSrc ≡ kir ≡ tgt`) by transitivity to establish exact semantic, input/output address,
    fold-body & predicate, contraction-row, safety, and target store/reduction/decl preservation
    directly from `origSrc` through optimization, `KernelIR`, and emitted CPU/CUDA/ROCm code! -/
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
        ks.1 = os.1 ∧
        (ks.2.1 = os.2.1 ∨ (os.2.1 = false ∧ ks.2.1 = true ∧
          ∃ ps ∈ (extractSrcMLSummary optSrc).stores,
            isPureLinearContract (normCanonExpr ps.2.2.2) = true ∧
            (∀ (V : Type) (M : ArithModel V), OptArithLaw M → ∀ (aenv : AddrValEnv) (env : CanonValEnv V),
              SymContractLaw env → evalCanonML M aenv env os.2.2.2 = evalCanonML M aenv env ps.2.2.2))) ∧
        (∀ aenv, evalAddr aenv os.2.2.1 = evalAddr aenv ks.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V), OptArithLaw M → ∀ (aenv : AddrValEnv) (env : CanonValEnv V),
          SymContractLaw env → evalCanonML M aenv env os.2.2.2 = evalCanonML M aenv env ks.2.2.2)) ∧
    (∀ sf ∈ (extractSrcMLSummary origSrc).folds,
      ∃ kf ∈ (extractKIRMLSummary kir).folds,
        kf.1 = sf.1 ∧ kf.2.1 = sf.2.1 ∧
        (∀ (V : Type) (M : ArithModel V), OptArithLaw M → ∀ (aenv : AddrValEnv) (env : CanonValEnv V),
          SymContractLaw env → sf.2.2.map (evalCanonML M aenv env) = kf.2.2.map (evalCanonML M aenv env))) ∧
    (∀ sc ∈ (extractSrcMLSummary origSrc).contracts,
      ∃ kc ∈ (extractKIRMLSummary kir).contracts,
        ∀ aenv, sc.2.2.2.2 = kc.2.2.2.2 ∧
          ((sc.1 = kc.1 ∧ sc.2.2.1 = kc.2.2.1 ∧ evalAddr aenv sc.2.1 = evalAddr aenv kc.2.1 ∧ evalAddr aenv sc.2.2.2.1 = evalAddr aenv kc.2.2.2.1) ∨
           (sc.1 = kc.2.2.1 ∧ sc.2.2.1 = kc.1 ∧ evalAddr aenv sc.2.1 = evalAddr aenv kc.2.2.2.1 ∧ evalAddr aenv sc.2.2.2.1 = evalAddr aenv kc.2.1))) ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    (∀ ts ∈ tgt.stores, ∃ ks ∈ collectKIROutputStores kir,
      ts.tensorName = ks.tensorName ∧ ts.isAtomic = ks.isAtomic ∧
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env ks.offsetExpr = evalTargetExpr M env ts.offsetExpr ∧
        evalTargetExpr M env ks.valExpr = evalTargetExpr M env ts.valExpr)) ∧
    (∀ ta ∈ tgt.accums, ∃ ka ∈ collectKIRAccumFacts kir,
      ta.op = ka.op ∧
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env ka.dstExpr = evalTargetExpr M env ta.dstExpr ∧
        evalTargetExpr M env ka.srcExpr = evalTargetExpr M env ta.srcExpr)) ∧
    checkTargetBodyMatch kir tgt = true := by
  unfold validateEndToEndMLWithOpt at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hOpt, hE2E⟩
  have hO := validateMLOptEquiv_sound origSrc optSrc hOpt
  have hE := end_to_end_ml_sound optSrc kir tgt fp hw hE2E
  refine ⟨hO.1.trans hE.1, hO.2.1.trans hE.2.1, ?_, ?_, ?_,
    hE.2.2.2.2.2.2.1, hE.2.2.2.2.2.2.2.1, hE.2.2.2.2.2.2.2.2.1, hE.2.2.2.2.2.2.2.2.2.1,
    hE.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
    hE.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
    hE.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
  · intro ks hks
    rcases hE.2.2.2.1 ks hks with ⟨ps, hpsMem, h1, h2, hAddr1, hVal1⟩
    rcases hO.2.2.1 ps hpsMem with ⟨os, hosMem, h3, h4, hAddr2, hVal2⟩
    refine ⟨os, hosMem, h1.trans h3, ?_, ?_, ?_⟩
    · rcases h2 with hAtEq | ⟨hpf, hkt, hlin⟩
      · exact Or.inl (hAtEq.trans h4)
      · exact Or.inr ⟨h4.symm.trans hpf, hkt, ps, hpsMem, hlin, hVal2⟩
    · intro aenv; exact (hAddr2 aenv).trans (hAddr1 aenv)
    · intro V M hComm aenv env hSym
      exact (hVal2 V M hComm aenv env hSym).trans (hVal1 V M aenv env hSym)
  · intro sf hsf
    rcases hO.2.2.2.1 sf hsf with ⟨pf, hpfMem, h1, h2, hBody1⟩
    rcases hE.2.2.2.2.1 pf hpfMem with ⟨kf, hkfMem, h3, h4, hBody2⟩
    refine ⟨kf, hkfMem, h3.trans h1, h4.trans h2, ?_⟩
    intro V M hComm aenv env hSym
    exact (hBody1 V M hComm aenv env hSym).trans (hBody2 V M aenv env hSym)
  · intro sc hsc
    rcases hO.2.2.2.2 sc hsc with ⟨pc, hpcMem, hC1⟩
    rcases hE.2.2.2.2.2.1 pc hpcMem with ⟨kc, hkcMem, hC2⟩
    refine ⟨kc, hkcMem, ?_⟩
    intro aenv
    rcases hC1 aenv with ⟨hk1, h1Dir | h1Swap⟩
    · rcases hC2 aenv with ⟨hk2, h2Dir | h2Swap⟩
      · exact ⟨hk1.trans hk2, Or.inl ⟨h1Dir.1.trans h2Dir.1, h1Dir.2.1.trans h2Dir.2.1,
          h1Dir.2.2.1.trans h2Dir.2.2.1, h1Dir.2.2.2.trans h2Dir.2.2.2⟩⟩
      · exact ⟨hk1.trans hk2, Or.inr ⟨h1Dir.1.trans h2Swap.1, h1Dir.2.1.trans h2Swap.2.1,
          h1Dir.2.2.1.trans h2Swap.2.2.1, h1Dir.2.2.2.trans h2Swap.2.2.2⟩⟩
    · rcases hC2 aenv with ⟨hk2, h2Dir | h2Swap⟩
      · exact ⟨hk1.trans hk2, Or.inr ⟨h1Swap.1.trans h2Dir.2.1, h1Swap.2.1.trans h2Dir.1,
          h1Swap.2.2.1.trans h2Dir.2.2.2, h1Swap.2.2.2.trans h2Dir.2.2.1⟩⟩
      · exact ⟨hk1.trans hk2, Or.inl ⟨h1Swap.1.trans h2Swap.2.1, h1Swap.2.1.trans h2Swap.1,
          h1Swap.2.2.1.trans h2Swap.2.2.2, h1Swap.2.2.2.trans h2Swap.2.2.1⟩⟩

/-! ### 5. End-to-End Interval-Skip Certificate Verification -/

def validateIntervalSkipCerts (certs : List IntervalSkipCert) : Bool :=
  certs.all checkIntervalSkipCert

theorem validateIntervalSkipCerts_sound (certs : List IntervalSkipCert)
    (h : validateIntervalSkipCerts certs = true) :
    ∀ c ∈ certs, ∀ (env : String → Int) (x : Int) (ov : Bool),
      0 ≤ x → x < env c.boundSym → evalSymPred env x ov c.pred = true →
      c.tileSize > 0 ∧
      checkMonoidNeutrals c.monoid c.neutrals = true ∧
      inUnion env x c.kirIntervals := by
  intro c hc env x ov hLo hHi hPred
  unfold validateIntervalSkipCerts at h
  rw [List.all_eq_true] at h
  exact checkIntervalSkipCert_sound c env x ov hLo hHi (h c hc) hPred

def validateEndToEndMLWithSkip
    (src : SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (skipCerts : List IntervalSkipCert)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  validateIntervalSkipCerts skipCerts &&
  validateEndToEndML src kir tgt fp hw

theorem end_to_end_ml_skip_sound
    (src : SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (skipCerts : List IntervalSkipCert)
    (fp : FPContract)
    (hw : HWContract)
    (h : validateEndToEndMLWithSkip src kir tgt skipCerts fp hw = true) :
    (∀ c ∈ skipCerts, ∀ (env : String → Int) (x : Int) (ov : Bool),
      0 ≤ x → x < env c.boundSym → evalSymPred env x ov c.pred = true →
      c.tileSize > 0 ∧
      checkMonoidNeutrals c.monoid c.neutrals = true ∧
      inUnion env x c.kirIntervals) ∧
    src.inputs = kir.inputs ∧
    src.outputs = kir.outputs ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true := by
  unfold validateEndToEndMLWithSkip at h
  simp only [Bool.and_eq_true] at h
  have hSkip := validateIntervalSkipCerts_sound skipCerts h.1
  have hML := end_to_end_ml_sound src kir tgt fp hw h.2
  exact ⟨hSkip, hML.1, hML.2.1, hML.2.2.2.2.2.2.1, hML.2.2.2.2.2.2.2.1,
    hML.2.2.2.2.2.2.2.2.1, hML.2.2.2.2.2.2.2.2.2.1⟩

/-! ### 6. Big-Step Operational Source-to-Target Simulation (`end_to_end_ml_exec_sound` / `end_to_end_alg_exec_sound`) -/

def validateEndToEndMLDirectExec
    (src : SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  validateEndToEndML src kir tgt fp hw &&
  validateMLDirectKIR src kir &&
  validateTargetDirectExec kir tgt

/-- **End-to-End Big-Step Operational Source-to-Target Simulation (ML)**:
    Composes `validateMLDirectKIR_exec_sound` (`evalMLProg → evalMLKIR`) with
    `validateTargetDirectExec_sound` (`evalTargetProg = evalMLKIR`) and `end_to_end_ml_sound`!
    For EVERY `ArithModel V` and related initial states `st, kst`, executing the parsed
    emitted C++ target AST `tgt.body` yields the EXACT SAME output tensor memory `outMem`
    as executing the source ML AST `src`! -/
theorem end_to_end_ml_exec_sound
    (src : SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract)
    (h : validateEndToEndMLDirectExec src kir tgt fp hw = true) :
    (∀ (V : Type) (M : ArithModel V) (st : MLExecState V) (kst : MLKIRState V) (outMem : TensorMem V),
      MLKIRStateRel M kir st kst →
      evalMLProg M src st = .ok outMem →
      evalTargetProg M tgt kst = .ok outMem) ∧
    src.inputs = kir.inputs ∧
    src.outputs = kir.outputs ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    checkTargetBodyMatch kir tgt = true := by
  unfold validateEndToEndMLDirectExec at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨hE2E, hDirKIR⟩, hDirTgt⟩
  have hML := end_to_end_ml_sound src kir tgt fp hw hE2E
  have hSimKIR := validateMLDirectKIR_exec_sound src kir hDirKIR
  have hSimTgt := validateTargetDirectExec_sound kir tgt hDirTgt
  refine ⟨?_, hML.1, hML.2.1, hML.2.2.2.2.2.2.1, hML.2.2.2.2.2.2.2.1,
    hML.2.2.2.2.2.2.2.2.1, hML.2.2.2.2.2.2.2.2.2.1,
    hML.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
  intro V M st kst outMem hRel hEval
  rw [hSimTgt V M kst]
  exact hSimKIR V M st kst outMem hRel hEval

def validateEndToEndAlgDirectExec
    (src : SrcAlgProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  validateEndToEndAlgSrc src kir tgt fp hw &&
  validateAlgDirectKIR src kir

/-- **End-to-End Big-Step Operational Source-to-KIR Simulation + Target Control-Flow Verification (Algorithmic)**:
    Establishes identical final mutable states, outputs, and unified step/oracle budgets
    between `evalAlgStmts` and `evalAlgKStmts`, together with full target body lockstep verification! -/
theorem end_to_end_alg_exec_sound
    (src : SrcAlgProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract)
    (h : validateEndToEndAlgDirectExec src kir tgt fp hw = true) :
    (∀ (V : Type) (M : ArithModel V) (st st' : AlgExecState V) (kst : AlgKIRState V),
      AlgIdEnvRel M kir (algInitLiveNames src) st kst →
      evalAlgStmts M st src.body = .ok st' →
      ∃ kst', evalAlgKStmts M kst kir.body = .ok kst' ∧
        kst'.states = st'.states ∧ kst'.outputs = st'.outputs ∧ kst'.budget = st'.budget) ∧
    src.inputs = kir.inputs ∧
    src.states = kir.states ∧
    src.outputs = kir.outputs ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    checkTargetBodyMatch kir tgt = true := by
  unfold validateEndToEndAlgDirectExec at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hE2E, hDirKIR⟩
  have hAlg := end_to_end_alg_src_sound src kir tgt fp hw hE2E
  have hSim := validateAlgDirectKIR_exec_sound src kir hDirKIR
  exact ⟨hSim, hAlg.2.1, hAlg.2.2.1, hAlg.2.2.2.1, hAlg.2.2.2.2.2.1,
    hAlg.2.2.2.2.2.2.1, hAlg.2.2.2.2.2.2.2.1, hAlg.2.2.2.2.2.2.2.2.1,
    hAlg.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩

/-! ### 7. End-to-End Optimization-Preserving Algorithmic Pipeline (`origSrc → optSrc → KProgram → TargetModule`) -/

def validateEndToEndAlgWithOpt
    (origSrc optSrc : SrcAlgProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  validateAlgOptEquiv origSrc optSrc &&
  validateEndToEndAlgSrc optSrc kir tgt fp hw

theorem end_to_end_alg_opt_sound
    (origSrc optSrc : SrcAlgProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract)
    (h : validateEndToEndAlgWithOpt origSrc optSrc kir tgt fp hw = true) :
    origSrc.inputs = kir.inputs ∧
    origSrc.outputs = kir.outputs ∧
    origSrc.states = kir.states ∧
    (∀ (V : Type) (M : ArithModel V), AlgOptArithLaw M →
      ∀ (st st' : AlgExecState V),
        AlgScopeMatches (initAlgScope origSrc) st →
        evalAlgStmts M st origSrc.body = .ok st' →
        ∃ stOpt',
          evalAlgStmts M st optSrc.body = .ok stOpt' ∧
          stOpt'.states = st'.states ∧
          stOpt'.outputs = st'.outputs ∧
          BudgetLe stOpt'.budget st'.budget) ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    checkTargetBodyMatch kir tgt = true := by
  unfold validateEndToEndAlgWithOpt at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hOpt, hE2E⟩
  have hO := validateAlgOptEquiv_sound origSrc optSrc hOpt
  have hA := end_to_end_alg_src_sound optSrc kir tgt fp hw hE2E
  exact ⟨hO.1.trans hA.2.1, hO.2.1.trans hA.2.2.2.1, hO.2.2.1.trans hA.2.2.1,
    hO.2.2.2.2, hA.2.2.2.2.2.1, hA.2.2.2.2.2.2.1, hA.2.2.2.2.2.2.2.1,
    hA.2.2.2.2.2.2.2.2.1, hA.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩

/-! ### 8. End-to-End Raw `.gbean` v2 Genome-to-Target Pipelines -/

def validateEndToEndV2ML
    (g : V2Genome)
    (decodedSrc : SrcMLProg)
    (optSrcOpt : Option SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  validateV2MLDecodeExact g decodedSrc &&
  match optSrcOpt with
  | none        => validateEndToEndML decodedSrc kir tgt fp hw
  | some optSrc => validateEndToEndMLWithOpt decodedSrc optSrc kir tgt fp hw

/-- **End-to-End Raw `.gbean` v2 ML Genome-to-Target Correctness Theorem**:
    Certifies raw 6-byte v2 genome decoding (with genome-local ISA dictionary, tombstones,
    bank widths, constant pools, and branch-local `LetExpr` scopes) composed with optional
    ML optimization, `KernelIR` lowering, and full emitted target control-flow verification! -/
theorem end_to_end_v2_ml_sound
    (g : V2Genome)
    (decodedSrc : SrcMLProg)
    (optSrcOpt : Option SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract)
    (h : validateEndToEndV2ML g decodedSrc optSrcOpt kir tgt fp hw = true) :
    decodeV2ToML g = some decodedSrc ∧
    decodedSrc.inputs = kir.inputs ∧
    decodedSrc.outputs = kir.outputs ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    checkTargetBodyMatch kir tgt = true := by
  unfold validateEndToEndV2ML at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hDec, hPipe⟩
  have hD := validateV2MLDecode_sound g decodedSrc hDec
  cases optSrcOpt with
  | none =>
    have hML := end_to_end_ml_sound decodedSrc kir tgt fp hw hPipe
    exact ⟨hD, hML.1, hML.2.1, hML.2.2.2.2.2.2.1, hML.2.2.2.2.2.2.2.1,
      hML.2.2.2.2.2.2.2.2.1, hML.2.2.2.2.2.2.2.2.2.1,
      hML.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
  | some optSrc =>
    have hML := end_to_end_ml_opt_sound decodedSrc optSrc kir tgt fp hw hPipe
    exact ⟨hD, hML.1, hML.2.1, hML.2.2.2.2.2.1, hML.2.2.2.2.2.2.1,
      hML.2.2.2.2.2.2.2.1, hML.2.2.2.2.2.2.2.2.1,
      hML.2.2.2.2.2.2.2.2.2.2.2⟩

def validateEndToEndV2Alg
    (g : V2Genome)
    (decodedSrc : SrcAlgProg)
    (optSrcOpt : Option SrcAlgProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  validateV2AlgDecodeExact g decodedSrc &&
  match optSrcOpt with
  | none        => validateEndToEndAlgSrc decodedSrc kir tgt fp hw
  | some optSrc => validateEndToEndAlgWithOpt decodedSrc optSrc kir tgt fp hw

/-- **End-to-End Raw `.gbean` v2 Algorithmic Genome-to-Target Correctness Theorem**:
    Certifies raw 6-byte v2 genome decoding into `SrcAlgProg` composed with optional
    whole-program algorithmic optimization, `KernelIR` lowering, and full target body
    control-flow verification! -/
theorem end_to_end_v2_alg_sound
    (g : V2Genome)
    (decodedSrc : SrcAlgProg)
    (optSrcOpt : Option SrcAlgProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract)
    (h : validateEndToEndV2Alg g decodedSrc optSrcOpt kir tgt fp hw = true) :
    decodeV2ToAlg g = some decodedSrc ∧
    decodedSrc.inputs = kir.inputs ∧
    decodedSrc.outputs = kir.outputs ∧
    decodedSrc.states = kir.states ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    checkTargetBodyMatch kir tgt = true := by
  unfold validateEndToEndV2Alg at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hDec, hPipe⟩
  have hD := validateV2AlgDecode_sound g decodedSrc hDec
  cases optSrcOpt with
  | none =>
    have hA := end_to_end_alg_src_sound decodedSrc kir tgt fp hw hPipe
    exact ⟨hD, hA.2.1, hA.2.2.2.1, hA.2.2.1, hA.2.2.2.2.2.1,
      hA.2.2.2.2.2.2.1, hA.2.2.2.2.2.2.2.1, hA.2.2.2.2.2.2.2.2.1,
      hA.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
  | some optSrc =>
    have hA := end_to_end_alg_opt_sound decodedSrc optSrc kir tgt fp hw hPipe
    exact ⟨hD, hA.1, hA.2.1, hA.2.2.1, hA.2.2.2.2.1,
      hA.2.2.2.2.2.1, hA.2.2.2.2.2.2.1, hA.2.2.2.2.2.2.2.1,
      hA.2.2.2.2.2.2.2.2⟩

end Bean.Verified
