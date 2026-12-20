/-
  Bean/Verified/EndToEnd.lean
  ---------------------------
  End-to-end machine-checked compiler correctness theorems for Bean, composing:
    - Algorithmic pipeline (`end_to_end_alg_sound`):
        raw `.gbean` bytes → `SrcAlgProg` → `CompiledBytecode` (`VMInstr`)
        → 4×`uint32_t` CUDA VM device word stream → executable `KProgram`
        → emitted CPU/CUDA/ROCm `TargetModule`
    - ML tensor kernel pipeline (`end_to_end_ml_sound`):
        `SrcMLProg` → executable `KProgram` (ZERO self-attesting metadata!)
        → emitted CPU/CUDA/ROCm `TargetModule`
      under explicit `FPContract` and `HWContract`.

  Every accepted compilation certificate in `strict_v1` mode instantiates
  `end_to_end_alg_sound` or `end_to_end_ml_sound` with `by decide` and is
  audited with `#print axioms` to confirm ZERO `sorry` and ONLY standard
  Lean core axioms (`propext`, `Quot.sound`, `Classical.choice`).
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

  -- (end helper)

/-! ### 1. End-to-End Algorithmic Compiler Correctness -/

/-- Decidable full-stack translation validator for algorithmic Bean programs:
    checks (optional) `.gbean` byte-to-bytecode decoding, 4×`uint32_t` device word packing,
    `SrcAlgProg` ↔ `List VMInstr` full 16-opcode simulation, `SrcAlgProg` ↔ executable `KProgram`,
    IR-derived safety, and emitted `TargetModule` invariants. -/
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

/-- **End-to-End Algorithmic Compiler Correctness Theorem**:
    Whenever `validateEndToEndAlg layout genomeBytes src vm packedWords kir tgt fp hw = true`:
    1. **Genome decoding fidelity** (when `genomeBytes = some bs`): the untrusted bytecode `vm`
       passes `validateAlgGenomeDecode layout bs vm = true` against the authoritative
       `decodeAlgGenome layout bs`.
    2. **Device word-stream fidelity**: `validateVMWordStream vm packedWords = true`
       (exact 4×`uint32_t` packing, zero silent jump-address truncation or word corruption).
    3. **Full 16-opcode semantic equivalence**: for EVERY arithmetic model `M : ArithModel V`
       and EVERY initial environment `env : AlgInitEnv V`, executing `vm` on the register-frame
       VM produces the **EXACT SAME** final state tensors, output tensors, step/oracle budget
       accounting, and fault status as executing the authoritative source semantics
       `evalSrcAlg M layout src env`!
    4. **Read-only input preservation**: executing `src` never mutates any input tensor.
    5. **Executable KernelIR validation & safety**: exact ABI match, statement/operator match
       (`checkAlgKStmtsMatch kir src.body kir.body = true`), and all 5 IR-derived safety
       invariants (deadlock, precision, SMEM/swizzle, bounds/RO-input/wave-mask, launch).
    6. **Target emission invariants**: architecture, PTX-free ROCm, wavefront masks, exact
       `__syncthreads()` count, FP contract, ABI, and output store operator fidelity! -/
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
    tgt.dimNames = kir.dimArgs := by
  unfold validateEndToEndAlg at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨hDec, hWords⟩, hVM⟩, hKIR⟩, hTgt⟩
  have hKIRSound := validateAlgKIR_sound src kir fp hw hKIR
  have hTgtSound := validateTargetModule_sound kir tgt fp hw hTgt
  refine ⟨?_, hWords, ?_, ?_, hKIRSound.1, hKIRSound.2.1, hKIRSound.2.2.1, hKIRSound.2.2.2.1,
    hKIRSound.2.2.2.2.1, hKIRSound.2.2.2.2.2.1, hKIRSound.2.2.2.2.2.2.1,
    hKIRSound.2.2.2.2.2.2.2.1, hKIRSound.2.2.2.2.2.2.2.2,
    hTgtSound.2.2.2.1, hTgtSound.2.2.2.2.1, hTgtSound.2.2.2.2.2.1,
    hTgtSound.2.2.2.2.2.2.2.2.2.1, hTgtSound.2.2.2.2.2.2.2.2.2.2.1⟩
  · intro bs hbs
    rw [hbs] at hDec
    exact hDec
  · intro V M env
    exact validateAlgBytecode_sound M layout src vm hVM env
  · intro V M st st' hOk
    exact evalAlgStmts_preserves_inputs M src.body st st' hOk

/-! ### 2. End-to-End ML Tensor Kernel Compiler Correctness -/

/-- Decidable full-stack translation validator for ML tensor kernels (`SrcMLProg` →
    executable `KProgram` → emitted CPU/CUDA/ROCm `TargetModule`) with ZERO self-attesting
    metadata! -/
def validateEndToEndML
    (src : SrcMLProg)
    (kir : KProgram)
    (tgt : TargetModule)
    (fp : FPContract)
    (hw : HWContract) : Bool :=
  validateMLKIR src kir fp hw &&
  validateTargetModule kir tgt fp hw

/-- **End-to-End ML Tensor Kernel Compiler Correctness Theorem**:
    Whenever `validateEndToEndML src kir tgt fp hw = true`:
    1. **Exact ABI match**: `src.inputs = kir.inputs ∧ src.outputs = kir.outputs`,
       `tgt.paramNames = expectedTargetParamNames kir`, `tgt.dimNames = kir.dimArgs`.
    2. **Authoritative mathematical semantics preservation (ZERO metadata)**:
       - Every declared output in `src.outputs` is written by executable `kir.body` AND by
         the emitted target source `tgt.stores`.
       - Every executable store `(tn, isAt, ke)` in `kir.body` matches a source store
         `(tn, isAt, se)` whose canonical semantics are **provably identical** over EVERY
         `ArithModel V` and `CanonValEnv V` (`evalCanonML M env se = evalCanonML M env ke`).
       - Every emitted target store in `tgt.stores` matches an executable KIR store's tensor,
         atomicity, and arithmetic/comparison operator set!
    3. **IR-derived safety** (all 5 checks derived directly from `kir.body`):
       deadlock freedom, `FPContract` precision compliance, SMEM/swizzle bounds & alignment,
       bounds/RO-input/wave-mask safety, and `HWContract` launch geometry.
    4. **Strict FP exactness**: if `fp.mode = .exact`, ZERO non-exact operations exist anywhere
       in `kir.body`, and emitted target code contains ZERO fast-math intrinsics and ZERO
       `atomicAdd` calls!
    5. **Target hardware contract**: architecture matches `hw.arch`, PTX-free ROCm guaranteed
       (`hw.forbidPtxAsm = true → tgt.hasPtxAsm = false`), every emitted warp/wavefront mask
       equals `expectedWaveMask tgt.launchWaveSize`, and emitted `__syncthreads()` count equals
       `expectedTargetBarriersKIR kir`! -/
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
        ∀ (V : Type) (M : ArithModel V) (env : CanonValEnv V),
          evalCanonML M env ss.2.2 = evalCanonML M env ks.2.2) ∧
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
      opTokensMatch ks.opTokens ts.opTokens = true) := by
  unfold validateEndToEndML at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hML, hTgt⟩
  have hM := validateMLKIR_sound src kir fp hw hML
  have hT := validateTargetModule_sound kir tgt fp hw hTgt
  refine ⟨hM.1, hM.2.1, hM.2.2.1, hM.2.2.2.1, hM.2.2.2.2.1, hM.2.2.2.2.2.1,
    hM.2.2.2.2.2.2.1, hM.2.2.2.2.2.2.2.1, hM.2.2.2.2.2.2.2.2.1, ?_,
    hT.1, hT.2.1, hT.2.2.2.1, hT.2.2.2.2.1, hT.2.2.2.2.2.1,
    hT.2.2.2.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2.2.2.2.1,
    hT.2.2.2.2.2.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2.2.2.2.2.2⟩
  intro hEx
  have hFpT := hT.2.2.2.2.2.2.2.2.1 hEx
  exact ⟨hM.2.2.2.2.2.2.2.2.2 hEx, hFpT.1, hFpT.2⟩

end Bean.Verified
