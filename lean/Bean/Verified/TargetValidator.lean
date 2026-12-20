/-
  Bean/Verified/TargetValidator.lean
  ----------------------------------
  Independent, ordered-AST translation validation of emitted CPU C++, CUDA `.cu`,
  and ROCm `.hip` target source modules against verified executable `KernelIR`
  (`KProgram`), `FPContract`, and `HWContract`.

  Every emitted store statement's LHS address subscript AND RHS value expression
  are parsed independently from the actual emitted `.cpp`/`.cu`/`.hip` text into
  an ordered `TargetExpr` AST and verified for structural & semantic equivalence
  (`targetExprEq_sound`) against `KProgram`!
  This catches:
    - Operand swaps in emitted C++/CUDA/HIP (e.g., `lse_val - run_z_tgt[r]` vs
      `run_z_tgt[r] - lse_val`),
    - Operator / constant / variable / array-index corruptions in emitted code,
    - LHS store address corruptions directly in emitted code,
    - Dropped or mismatched `__syncthreads()` barriers or `for` loops,
    - PTX inline assembly injected into ROCm `.hip`,
    - Wrong warp/wavefront shuffle masks (e.g., `0xFFFFFFFF` under ROCm `wave64`),
    - Unauthorized fast-math intrinsics or `atomicAdd` under strict `FPContract`.

  Zero `sorry`, zero custom axioms.
-/
import Bean.Verified.KernelValidator

namespace Bean.Verified

/-! ### 1. Ordered Target Expression AST & Denotational Semantics -/

inductive TargetExpr where
  | litF    (r : RatLit)
  | litI    (n : Int)
  | litB    (b : Bool)
  | var     (name : String)
  | index   (base : String) (idx : TargetExpr)
  | unop    (op : String) (arg : TargetExpr)
  | binop   (op : String) (lhs rhs : TargetExpr)
  | fma     (a b c : TargetExpr)
  | select  (cond tVal fVal : TargetExpr)
  | unknown
  deriving Repr

/-- Fail-closed, order-preserving structural equality on `TargetExpr`
    (`unknown` NEVER equals anything; non-commutative operand order is strictly preserved!). -/
def targetExprEq : TargetExpr → TargetExpr → Bool
  | .litF a, .litF b => a == b
  | .litI a, .litI b => a == b
  | .litB a, .litB b => a == b
  | .var a, .var b => a == b
  | .index b1 i1, .index b2 i2 => (b1 == b2) && targetExprEq i1 i2
  | .unop o1 a1, .unop o2 a2 => (o1 == o2) && targetExprEq a1 a2
  | .binop o1 l1 r1, .binop o2 l2 r2 => (o1 == o2) && targetExprEq l1 l2 && targetExprEq r1 r2
  | .fma a1 b1 c1, .fma a2 b2 c2 => targetExprEq a1 a2 && targetExprEq b1 b2 && targetExprEq c1 c2
  | .select c1 t1 f1, .select c2 t2 f2 =>
    targetExprEq c1 c2 && targetExprEq t1 t2 && targetExprEq f1 f2
  | _, _ => false

/-- Authoritative semantic valuation for `TargetExpr` over any `ArithModel V`. -/
structure TargetValEnv (V : Type) where
  varVal   : String → V
  indexVal : String → V → V
  boolVal  : String → V → V → Bool

def evalTargetExpr {V : Type} (M : ArithModel V) (env : TargetValEnv V) : TargetExpr → Option V
  | .litF r  => some (M.ofRat r)
  | .litI n  => some (M.ofRat ⟨n, 1⟩)
  | .litB b  => some (M.ofRat (if b then ⟨1, 1⟩ else ⟨0, 1⟩))
  | .var nm  => some (env.varVal nm)
  | .index b i =>
    match evalTargetExpr M env i with
    | some vi => some (env.indexVal b vi)
    | none    => none
  | .unop op a =>
    match evalTargetExpr M env a, parseKUnOpFull op with
    | some va, some uop => M.unop uop va
    | _, _ => none
  | .binop op l r =>
    match evalTargetExpr M env l, evalTargetExpr M env r, parseKBinOp op with
    | some vl, some vr, some bop => M.binop bop vl vr
    | _, _, _ => none
  | .fma a b c =>
    match evalTargetExpr M env a, evalTargetExpr M env b, evalTargetExpr M env c with
    | some va, some vb, some vc =>
      match M.binop .mul va vb with
      | some vp => M.binop .add vp vc
      | none    => none
    | _, _, _ => none
  | .select (.binop cop cl cr) t f =>
    match evalTargetExpr M env cl, evalTargetExpr M env cr,
          evalTargetExpr M env t, evalTargetExpr M env f with
    | some vcl, some vcr, some vt, some vf =>
      some (if env.boolVal cop vcl vcr then vt else vf)
    | _, _, _, _ => none
  | .select _ _ _ => none
  | .unknown => none

/-- **Ordered Target Expression Soundness Theorem**:
    whenever `targetExprEq a b = true`, `a` and `b` evaluate identically over EVERY
    `ArithModel V` and `TargetValEnv V` (preserving exact operand order, variables,
    array indexing, constants, and operators!). -/
theorem targetExprEq_sound {V : Type} (M : ArithModel V) (env : TargetValEnv V) :
    ∀ (a b : TargetExpr), targetExprEq a b = true → evalTargetExpr M env a = evalTargetExpr M env b
  | .litF a, .litF b, h => by simp [targetExprEq] at h; subst h; rfl
  | .litI a, .litI b, h => by simp [targetExprEq] at h; subst h; rfl
  | .litB a, .litB b, h => by simp [targetExprEq] at h; subst h; rfl
  | .var a, .var b, h => by simp [targetExprEq] at h; subst h; rfl
  | .index b1 i1, .index b2 i2, h => by
    simp [targetExprEq] at h; rcases h with ⟨hb, hi⟩; subst hb
    rw [evalTargetExpr, evalTargetExpr, targetExprEq_sound M env i1 i2 hi]
  | .unop o1 a1, .unop o2 a2, h => by
    simp [targetExprEq] at h; rcases h with ⟨ho, ha⟩; subst ho
    rw [evalTargetExpr, evalTargetExpr, targetExprEq_sound M env a1 a2 ha]
  | .binop o1 l1 r1, .binop o2 l2 r2, h => by
    simp [targetExprEq] at h; rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
    rw [evalTargetExpr, evalTargetExpr,
        targetExprEq_sound M env l1 l2 hl, targetExprEq_sound M env r1 r2 hr]
  | .fma a1 b1 c1, .fma a2 b2 c2, h => by
    simp [targetExprEq] at h; rcases h with ⟨⟨ha, hb⟩, hc⟩
    rw [evalTargetExpr, evalTargetExpr,
        targetExprEq_sound M env a1 a2 ha,
        targetExprEq_sound M env b1 b2 hb,
        targetExprEq_sound M env c1 c2 hc]
  | .select c1 t1 f1, .select c2 t2 f2, h => by
    simp [targetExprEq] at h; rcases h with ⟨⟨hc, ht⟩, hf⟩
    cases c1 with
    | binop o1 cl1 cr1 =>
      cases c2 with
      | binop o2 cl2 cr2 =>
        simp [targetExprEq] at hc; rcases hc with ⟨⟨ho, hcl⟩, hcr⟩; subst ho
        rw [evalTargetExpr, evalTargetExpr,
            targetExprEq_sound M env cl1 cl2 hcl,
            targetExprEq_sound M env cr1 cr2 hcr,
            targetExprEq_sound M env t1 t2 ht,
            targetExprEq_sound M env f1 f2 hf]
      | _ => simp [targetExprEq] at hc
    | _ =>
      cases c2 with
      | binop _ _ _ => simp [targetExprEq] at hc
      | _ => rfl
  | .unknown, .unknown, h => by simp [targetExprEq] at h
  | .litF _, .litI _, h | .litF _, .litB _, h | .litF _, .var _, h | .litF _, .index _ _, h
  | .litF _, .unop _ _, h | .litF _, .binop _ _ _, h | .litF _, .fma _ _ _, h | .litF _, .select _ _ _, h | .litF _, .unknown, h
  | .litI _, .litF _, h | .litI _, .litB _, h | .litI _, .var _, h | .litI _, .index _ _, h
  | .litI _, .unop _ _, h | .litI _, .binop _ _ _, h | .litI _, .fma _ _ _, h | .litI _, .select _ _ _, h | .litI _, .unknown, h
  | .litB _, .litF _, h | .litB _, .litI _, h | .litB _, .var _, h | .litB _, .index _ _, h
  | .litB _, .unop _ _, h | .litB _, .binop _ _ _, h | .litB _, .fma _ _ _, h | .litB _, .select _ _ _, h | .litB _, .unknown, h
  | .var _, .litF _, h | .var _, .litI _, h | .var _, .litB _, h | .var _, .index _ _, h
  | .var _, .unop _ _, h | .var _, .binop _ _ _, h | .var _, .fma _ _ _, h | .var _, .select _ _ _, h | .var _, .unknown, h
  | .index _ _, .litF _, h | .index _ _, .litI _, h | .index _ _, .litB _, h | .index _ _, .var _, h
  | .index _ _, .unop _ _, h | .index _ _, .binop _ _ _, h | .index _ _, .fma _ _ _, h | .index _ _, .select _ _ _, h | .index _ _, .unknown, h
  | .unop _ _, .litF _, h | .unop _ _, .litI _, h | .unop _ _, .litB _, h | .unop _ _, .var _, h
  | .unop _ _, .index _ _, h | .unop _ _, .binop _ _ _, h | .unop _ _, .fma _ _ _, h | .unop _ _, .select _ _ _, h | .unop _ _, .unknown, h
  | .binop _ _ _, .litF _, h | .binop _ _ _, .litI _, h | .binop _ _ _, .litB _, h | .binop _ _ _, .var _, h
  | .binop _ _ _, .index _ _, h | .binop _ _ _, .unop _ _, h | .binop _ _ _, .fma _ _ _, h | .binop _ _ _, .select _ _ _, h | .binop _ _ _, .unknown, h
  | .fma _ _ _, .litF _, h | .fma _ _ _, .litI _, h | .fma _ _ _, .litB _, h | .fma _ _ _, .var _, h
  | .fma _ _ _, .index _ _, h | .fma _ _ _, .unop _ _, h | .fma _ _ _, .binop _ _ _, h | .fma _ _ _, .select _ _ _, h | .fma _ _ _, .unknown, h
  | .select _ _ _, .litF _, h | .select _ _ _, .litI _, h | .select _ _ _, .litB _, h | .select _ _ _, .var _, h
  | .select _ _ _, .index _ _, h | .select _ _ _, .unop _ _, h | .select _ _ _, .binop _ _ _, h | .select _ _ _, .fma _ _ _, h | .select _ _ _, .unknown, h
  | .unknown, .litF _, h | .unknown, .litI _, h | .unknown, .litB _, h | .unknown, .var _, h
  | .unknown, .index _ _, h | .unknown, .unop _ _, h | .unknown, .binop _ _ _, h | .unknown, .fma _ _ _, h | .unknown, .select _ _ _, h =>
    by simp [targetExprEq] at h

/-- Normalize `KExpr` verbatim into an ordered `TargetExpr` (stripping ONLY pure precision
    cast wrappers `f32`/`f16`/`bf16` and `(u64)` cast prefixes; strictly preserving operand order!). -/
def kExprToTargetExpr : KExpr → TargetExpr
  | .litF r => .litF r
  | .litI n => .litI n
  | .litB b => .litB b
  | .var nm => .var (stripU64Prefix nm)
  | .arrayRef nm idxs =>
    match idxs with
    | [i0] => .index nm (kExprToTargetExpr i0)
    | _    => .var nm
  | .unop op a _ =>
    if op == "f32" || op == "f16" || op == "bf16" || op == "to_f32" || op == "to_f16" || op == "to_bf16" then
      kExprToTargetExpr a
    else
      .unop op (kExprToTargetExpr a)
  | .binop op l r _ => .binop op (kExprToTargetExpr l) (kExprToTargetExpr r)
  | .fma a b c _    => .fma (kExprToTargetExpr a) (kExprToTargetExpr b) (kExprToTargetExpr c)
  | .select c t f   => .select (kExprToTargetExpr c) (kExprToTargetExpr t) (kExprToTargetExpr f)
  | .loadGmem tn off _ _ _ => .index tn (kExprToTargetExpr off)
  | .loadSmem buf _ idx _ _ => .index buf (kExprToTargetExpr idx)
  | .safeIdx op e bd =>
    let opStr := match op with | .clampIdx => "clamp_idx" | .wrapIdx => "wrap_idx"
    .binop opStr (kExprToTargetExpr e) (kExprToTargetExpr bd)
  | _ => .unknown

/-! ### 2. Target Module Structure & Verbatim KIR Store/Barrier/Loop Extraction -/

structure TargetStoreFact where
  tensorName : String
  isAtomic   : Bool
  offsetExpr : TargetExpr
  valExpr    : TargetExpr
  deriving Repr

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
  deriving Repr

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

-- Collect every expected output store `(tensorName, isAtomic, offsetExpr, valExpr)` directly
-- from executable `kir.body`!
mutual
def collectKIROutputStoresStmt (kir : KProgram) : KStmt → List TargetStoreFact
  | .storeGmem tn off val _ isAt _ _ =>
    if kir.isOutput tn then
      [{ tensorName := tn, isAtomic := isAt,
         offsetExpr := kExprToTargetExpr off,
         valExpr := kExprToTargetExpr val }]
    else []
  | .vecStorePack tn baseOff vecIdx _ vals own =>
    if kir.isOutput tn then
      let isAt := match own with | some o => o.isAtomic | none => false
      let offT := TargetExpr.binop "+" (kExprToTargetExpr baseOff) (kExprToTargetExpr vecIdx)
      vals.map fun v =>
        { tensorName := tn, isAtomic := isAt,
          offsetExpr := offT,
          valExpr := kExprToTargetExpr v }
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

/-- Every emitted target store MUST match an executable KIR store's tensor, atomicity,
    ordered LHS offset AST, AND ordered RHS value AST — and every KIR store must be emitted! -/
def checkTargetStoresMatch (kir : KProgram) (tgt : TargetModule) : Bool :=
  let kStores := collectKIROutputStores kir
  let allOutputsWritten := kir.outputs.all fun outP =>
    tgt.stores.any (fun ts => ts.tensorName == outP.name)
  let everyTgtStoreValid := tgt.stores.all fun ts =>
    kStores.any fun ks =>
      (ts.tensorName == ks.tensorName) &&
      (ts.isAtomic == ks.isAtomic) &&
      targetExprEq ks.offsetExpr ts.offsetExpr &&
      targetExprEq ks.valExpr ts.valExpr
  let everyKirStoreEmitted := kStores.all fun ks =>
    tgt.stores.any fun ts =>
      (ts.tensorName == ks.tensorName) &&
      (ts.isAtomic == ks.isAtomic) &&
      targetExprEq ks.offsetExpr ts.offsetExpr &&
      targetExprEq ks.valExpr ts.valExpr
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
       satisfies `hw.checkLaunch`,
    3. If `hw.forbidPtxAsm = true` (all CPU and ROCm targets), `tgt.hasPtxAsm = false`,
    4. Every wavefront/warp shuffle mask literal equals `expectedWaveMask tgt.launchWaveSize`,
    5. Emitted `__syncthreads()` count equals `expectedTargetBarriersKIR kir`,
    6. Fast-math intrinsics and `atomicAdd` obey `fp` (both forbidden under `fp.mode = .exact`),
    7. Kernel ABI parameter names and dimension argument names match `kir` exactly,
    8. Every declared output tensor is written by emitted target code AND every emitted store
       matches an executable KIR store's tensor, atomicity, AND evaluates identically on BOTH
       its LHS offset expression AND its ordered RHS value expression over EVERY `ArithModel V`! -/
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
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env ks.offsetExpr = evalTargetExpr M env ts.offsetExpr ∧
        evalTargetExpr M env ks.valExpr = evalTargetExpr M env ts.valExpr)) := by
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
    exact of_decide_eq_true (hMasks m hm)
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
    refine ⟨ks, hksMem, hksCond.1.1.1, hksCond.1.1.2, ?_⟩
    intro V M env
    exact ⟨targetExprEq_sound M env ks.offsetExpr ts.offsetExpr hksCond.1.2,
           targetExprEq_sound M env ks.valExpr ts.valExpr hksCond.2⟩

end Bean.Verified
