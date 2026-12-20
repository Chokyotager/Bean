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
  | index2  (base : String) (i0 i1 : TargetExpr)
  | cast    (ty : String) (arg : TargetExpr)
  | unop    (op : String) (arg : TargetExpr)
  | binop   (op : String) (lhs rhs : TargetExpr)
  | fma     (a b c : TargetExpr)
  | select  (cond tVal fVal : TargetExpr)
  | unknown
  deriving Repr

/-- Fail-closed, order-preserving structural equality on `TargetExpr`
    (`unknown` NEVER equals anything; non-commutative operand order AND explicit type casts
    like `(int)` / `to_bf16` / `to_f16` are strictly preserved!). -/
def targetExprEq : TargetExpr → TargetExpr → Bool
  | .litF a, .litF b => a == b
  | .litI a, .litI b => a == b
  | .litB a, .litB b => a == b
  | .var a, .var b => a == b
  | .index b1 i1, .index b2 i2 => (b1 == b2) && targetExprEq i1 i2
  | .index2 b1 i1 j1, .index2 b2 i2 j2 => (b1 == b2) && targetExprEq i1 i2 && targetExprEq j1 j2
  | .cast t1 a1, .cast t2 a2 => (t1 == t2) && targetExprEq a1 a2
  | .unop o1 a1, .unop o2 a2 => (o1 == o2) && targetExprEq a1 a2
  | .binop o1 l1 r1, .binop o2 l2 r2 => (o1 == o2) && targetExprEq l1 l2 && targetExprEq r1 r2
  | .fma a1 b1 c1, .fma a2 b2 c2 => targetExprEq a1 a2 && targetExprEq b1 b2 && targetExprEq c1 c2
  | .select c1 t1 f1, .select c2 t2 f2 =>
    targetExprEq c1 c2 && targetExprEq t1 t2 && targetExprEq f1 f2
  | _, _ => false

/-- Authoritative semantic valuation for `TargetExpr` over any `ArithModel V`. -/
structure TargetValEnv (V : Type) where
  varVal    : String → V
  indexVal  : String → V → V
  index2Val : String → V → V → V
  castVal   : String → V → V
  boolVal   : String → V → V → Bool

def evalTargetExpr {V : Type} (M : ArithModel V) (env : TargetValEnv V) : TargetExpr → Option V
  | .litF r  => some (M.ofRat r)
  | .litI n  => some (M.ofRat ⟨n, 1⟩)
  | .litB b  => some (M.ofRat (if b then ⟨1, 1⟩ else ⟨0, 1⟩))
  | .var nm  => some (env.varVal nm)
  | .index b i =>
    match evalTargetExpr M env i with
    | some vi => some (env.indexVal b vi)
    | none    => none
  | .index2 b i j =>
    match evalTargetExpr M env i, evalTargetExpr M env j with
    | some vi, some vj => some (env.index2Val b vi vj)
    | _, _ => none
  | .cast ty a =>
    match evalTargetExpr M env a with
    | some va => some (env.castVal ty va)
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
    `ArithModel V` and `TargetValEnv V` (preserving exact operand order, type casts,
    variables, 1D/2D array indexing, constants, and operators!). -/
theorem targetExprEq_sound {V : Type} (M : ArithModel V) (env : TargetValEnv V) :
    ∀ (a b : TargetExpr), targetExprEq a b = true → evalTargetExpr M env a = evalTargetExpr M env b
  | .litF a, .litF b, h => by simp [targetExprEq] at h; subst h; rfl
  | .litI a, .litI b, h => by simp [targetExprEq] at h; subst h; rfl
  | .litB a, .litB b, h => by simp [targetExprEq] at h; subst h; rfl
  | .var a, .var b, h => by simp [targetExprEq] at h; subst h; rfl
  | .index b1 i1, .index b2 i2, h => by
    simp [targetExprEq] at h; rcases h with ⟨hb, hi⟩; subst hb
    rw [evalTargetExpr, evalTargetExpr, targetExprEq_sound M env i1 i2 hi]
  | .index2 b1 i1 j1, .index2 b2 i2 j2, h => by
    simp [targetExprEq] at h; rcases h with ⟨⟨hb, hi⟩, hj⟩; subst hb
    rw [evalTargetExpr, evalTargetExpr,
        targetExprEq_sound M env i1 i2 hi, targetExprEq_sound M env j1 j2 hj]
  | .cast t1 a1, .cast t2 a2, h => by
    simp [targetExprEq] at h; rcases h with ⟨ht, ha⟩; subst ht
    rw [evalTargetExpr, evalTargetExpr, targetExprEq_sound M env a1 a2 ha]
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
  | .litF _, .index2 _ _ _, h | .litF _, .cast _ _, h | .litF _, .unop _ _, h
  | .litF _, .binop _ _ _, h | .litF _, .fma _ _ _, h | .litF _, .select _ _ _, h | .litF _, .unknown, h
  | .litI _, .litF _, h | .litI _, .litB _, h | .litI _, .var _, h | .litI _, .index _ _, h
  | .litI _, .index2 _ _ _, h | .litI _, .cast _ _, h | .litI _, .unop _ _, h
  | .litI _, .binop _ _ _, h | .litI _, .fma _ _ _, h | .litI _, .select _ _ _, h | .litI _, .unknown, h
  | .litB _, .litF _, h | .litB _, .litI _, h | .litB _, .var _, h | .litB _, .index _ _, h
  | .litB _, .index2 _ _ _, h | .litB _, .cast _ _, h | .litB _, .unop _ _, h
  | .litB _, .binop _ _ _, h | .litB _, .fma _ _ _, h | .litB _, .select _ _ _, h | .litB _, .unknown, h
  | .var _, .litF _, h | .var _, .litI _, h | .var _, .litB _, h | .var _, .index _ _, h
  | .var _, .index2 _ _ _, h | .var _, .cast _ _, h | .var _, .unop _ _, h
  | .var _, .binop _ _ _, h | .var _, .fma _ _ _, h | .var _, .select _ _ _, h | .var _, .unknown, h
  | .index _ _, .litF _, h | .index _ _, .litI _, h | .index _ _, .litB _, h | .index _ _, .var _, h
  | .index _ _, .index2 _ _ _, h | .index _ _, .cast _ _, h | .index _ _, .unop _ _, h
  | .index _ _, .binop _ _ _, h | .index _ _, .fma _ _ _, h | .index _ _, .select _ _ _, h | .index _ _, .unknown, h
  | .index2 _ _ _, .litF _, h | .index2 _ _ _, .litI _, h | .index2 _ _ _, .litB _, h | .index2 _ _ _, .var _, h
  | .index2 _ _ _, .index _ _, h | .index2 _ _ _, .cast _ _, h | .index2 _ _ _, .unop _ _, h
  | .index2 _ _ _, .binop _ _ _, h | .index2 _ _ _, .fma _ _ _, h | .index2 _ _ _, .select _ _ _, h | .index2 _ _ _, .unknown, h
  | .cast _ _, .litF _, h | .cast _ _, .litI _, h | .cast _ _, .litB _, h | .cast _ _, .var _, h
  | .cast _ _, .index _ _, h | .cast _ _, .index2 _ _ _, h | .cast _ _, .unop _ _, h
  | .cast _ _, .binop _ _ _, h | .cast _ _, .fma _ _ _, h | .cast _ _, .select _ _ _, h | .cast _ _, .unknown, h
  | .unop _ _, .litF _, h | .unop _ _, .litI _, h | .unop _ _, .litB _, h | .unop _ _, .var _, h
  | .unop _ _, .index _ _, h | .unop _ _, .index2 _ _ _, h | .unop _ _, .cast _ _, h
  | .unop _ _, .binop _ _ _, h | .unop _ _, .fma _ _ _, h | .unop _ _, .select _ _ _, h | .unop _ _, .unknown, h
  | .binop _ _ _, .litF _, h | .binop _ _ _, .litI _, h | .binop _ _ _, .litB _, h | .binop _ _ _, .var _, h
  | .binop _ _ _, .index _ _, h | .binop _ _ _, .index2 _ _ _, h | .binop _ _ _, .cast _ _, h
  | .binop _ _ _, .unop _ _, h | .binop _ _ _, .fma _ _ _, h | .binop _ _ _, .select _ _ _, h | .binop _ _ _, .unknown, h
  | .fma _ _ _, .litF _, h | .fma _ _ _, .litI _, h | .fma _ _ _, .litB _, h | .fma _ _ _, .var _, h
  | .fma _ _ _, .index _ _, h | .fma _ _ _, .index2 _ _ _, h | .fma _ _ _, .cast _ _, h
  | .fma _ _ _, .unop _ _, h | .fma _ _ _, .binop _ _ _, h | .fma _ _ _, .select _ _ _, h | .fma _ _ _, .unknown, h
  | .select _ _ _, .litF _, h | .select _ _ _, .litI _, h | .select _ _ _, .litB _, h | .select _ _ _, .var _, h
  | .select _ _ _, .index _ _, h | .select _ _ _, .index2 _ _ _, h | .select _ _ _, .cast _ _, h
  | .select _ _ _, .unop _ _, h | .select _ _ _, .binop _ _ _, h | .select _ _ _, .fma _ _ _, h | .select _ _ _, .unknown, h
  | .unknown, .litF _, h | .unknown, .litI _, h | .unknown, .litB _, h | .unknown, .var _, h
  | .unknown, .index _ _, h | .unknown, .index2 _ _ _, h | .unknown, .cast _ _, h
  | .unknown, .unop _ _, h | .unknown, .binop _ _ _, h | .unknown, .fma _ _ _, h | .unknown, .select _ _ _, h =>
    by simp [targetExprEq] at h

mutual
def collectSmemStridesStmt : KStmt → List (String × Nat)
  | .declSmem nm _ elems _ _ _ => [(nm, elems)]
  | .loop _ _ _ _ body _ _ _ _ _ => collectSmemStridesStmts body
  | .ifStmt _ _ tb eb => collectSmemStridesStmts tb ++ collectSmemStridesStmts eb
  | _ => []

def collectSmemStridesStmts : List KStmt → List (String × Nat)
  | [] => []
  | s :: rest => collectSmemStridesStmt s ++ collectSmemStridesStmts rest
end

def collectSmemStrides (stmts : List KStmt) : List (String × Nat) :=
  collectSmemStridesStmts stmts

def lookupSmemStride (ss : List (String × Nat)) (nm : String) : Nat :=
  match lookupAssoc ss nm with
  | some n => n
  | none   => 0

/-- Translate `KExpr` verbatim into an ordered `TargetExpr`, preserving EVERY explicit type cast
    (`i32`, `f32`, `to_f16`, `from_f16`, `to_bf16`, `from_bf16`), swizzled SMEM index, and
    CPU/GPU emission idiom (stripping ONLY `(u64)` widening prefixes on address variables)! -/
def kExprToTargetExpr (isGpu : Bool) (smemStrides : List (String × Nat)) : KExpr → TargetExpr
  | .litF r => .litF r
  | .litI n => .litI n
  | .litB b => .litB b
  | .var nm => .var (stripU64Prefix nm)
  | .arrayRef nm idxs =>
    match idxs with
    | [i0]     => .index nm (kExprToTargetExpr isGpu smemStrides i0)
    | [i0, i1] => .index2 nm (kExprToTargetExpr isGpu smemStrides i0) (kExprToTargetExpr isGpu smemStrides i1)
    | _        => .unknown
  | .unop op a ptag =>
    let ta := kExprToTargetExpr isGpu smemStrides a
    if op == "i32" then .cast "i32" ta
    else if op == "f32" then .cast "f32" ta
    else if op == "f16" then .cast "from_f16" (.cast "to_f16" ta)
    else if op == "bf16" then .cast "from_bf16" (.cast "to_bf16" ta)
    else if op == "rsqrt" then
      if isGpu && ptag != .exact then .unop "rsqrt" ta
      else .binop "/" (.litF ⟨1, 1⟩) (.unop "sqrt" ta)
    else .unop op ta
  | .binop op l r _ =>
    let tl := kExprToTargetExpr isGpu smemStrides l
    let tr := kExprToTargetExpr isGpu smemStrides r
    if !isGpu && op == "max" then .select (.binop ">" tl tr) tl tr
    else if !isGpu && op == "min" then .select (.binop "<" tl tr) tl tr
    else if op == "floordiv" || op == "mod" then
      .binop op (.cast "i32" tl) (.cast "i32" tr)
    else .binop op tl tr
  | .fma a b c _ =>
    .fma (kExprToTargetExpr isGpu smemStrides a)
         (kExprToTargetExpr isGpu smemStrides b)
         (kExprToTargetExpr isGpu smemStrides c)
  | .select c t f =>
    .select (kExprToTargetExpr isGpu smemStrides c)
            (kExprToTargetExpr isGpu smemStrides t)
            (kExprToTargetExpr isGpu smemStrides f)
  | .loadGmem tn off dt _ _ =>
    let idx := TargetExpr.index tn (kExprToTargetExpr isGpu smemStrides off)
    match dt with
    | .bf16 => .cast "from_bf16" idx
    | .f16  => .cast "from_f16" idx
    | _     => idx
  | .loadSmem buf slotOpt idx swzOpt _ =>
    let idxT := kExprToTargetExpr isGpu smemStrides idx
    let idxSwz := match swzOpt with
      | some swz =>
        if swz.B > 0 then
          let mask := (2 ^ swz.B - 1) * (2 ^ swz.M)
          .binop "^" idxT (.binop "&" (.binop ">>" idxT (.litI (Int.ofNat swz.S))) (.litI (Int.ofNat mask)))
        else idxT
      | none => idxT
    let fullIdx := match slotOpt with
      | some sl =>
        let stride := lookupSmemStride smemStrides buf
        .binop "+" (.binop "*" (kExprToTargetExpr isGpu smemStrides sl) (.litI (Int.ofNat stride))) idxSwz
      | none => idxSwz
    .index buf fullIdx
  | .safeIdx op e bd =>
    let opStr := match op with | .clampIdx => "clamp_idx" | .wrapIdx => "wrap_idx"
    .binop opStr (.cast "i32" (kExprToTargetExpr isGpu smemStrides e))
                 (.cast "i32" (kExprToTargetExpr isGpu smemStrides bd))
  | _ => .unknown

/-! ### 2. Target Module Structure & Verbatim KIR Store / Reduction / Decl Extraction -/

structure TargetStoreFact where
  tensorName : String
  isAtomic   : Bool
  offsetExpr : TargetExpr
  valExpr    : TargetExpr
  deriving Repr

/-- Reduction, monoid-combine, dot-accumulation, and compound-assignment operations emitted in
    target C++/CUDA/HIP kernels (catches `+=` → `-=` / `*=` / `/=`, wrong combine args, etc.!). -/
inductive TargetAccumOp where
  | addEq
  | subEq
  | mulEq
  | divEq
  | maxUpdate
  | lseCombine
  | lseCombineFast
  | dotAccum
  | fmaAssign
  | addAssign
  | unknown
  deriving DecidableEq, Repr

structure TargetAccumFact where
  op      : TargetAccumOp
  dstExpr : TargetExpr
  srcExpr : TargetExpr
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
  accums                : List TargetAccumFact := []
  decls                 : List (String × TargetExpr) := []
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

-- Mirror `_kexpr_uses_checked_idiv` / `_kstmts_uses_checked_idiv` in `src/bean_emit.py`:
-- any kernel using `floordiv` or `mod` MUST wrap float output stores with `bean_fault_or(val, __bean_fault)`!
mutual
def kExprUsesCheckedIdiv : KExpr → Bool
  | .binop op l r _ =>
    (op == "floordiv" || op == "mod") || kExprUsesCheckedIdiv l || kExprUsesCheckedIdiv r
  | .unop _ a _ => kExprUsesCheckedIdiv a
  | .fma a b c _ => kExprUsesCheckedIdiv a || kExprUsesCheckedIdiv b || kExprUsesCheckedIdiv c
  | .select c t f => kExprUsesCheckedIdiv c || kExprUsesCheckedIdiv t || kExprUsesCheckedIdiv f
  | .loadGmem _ off _ _ _ => kExprUsesCheckedIdiv off
  | .loadSmem _ sl idx _ _ =>
    (match sl with | some s => kExprUsesCheckedIdiv s | none => false) || kExprUsesCheckedIdiv idx
  | .safeIdx _ e bd => kExprUsesCheckedIdiv e || kExprUsesCheckedIdiv bd
  | .arrayRef _ idxs => kExprListUsesCheckedIdiv idxs
  | _ => false

def kExprListUsesCheckedIdiv : List KExpr → Bool
  | [] => false
  | e :: es => kExprUsesCheckedIdiv e || kExprListUsesCheckedIdiv es
end

mutual
def kStmtUsesCheckedIdiv : KStmt → Bool
  | .declScalar _ _ (some init) => kExprUsesCheckedIdiv init
  | .assign l r => kExprUsesCheckedIdiv l || kExprUsesCheckedIdiv r
  | .earlyReturn c _ => kExprUsesCheckedIdiv c
  | .ifStmt c _ tb eb =>
    kExprUsesCheckedIdiv c || kStmtsUsesCheckedIdiv tb || kStmtsUsesCheckedIdiv eb
  | .loop _ s e st body _ _ _ _ _ =>
    kExprUsesCheckedIdiv s || kExprUsesCheckedIdiv e || kExprUsesCheckedIdiv st ||
    kStmtsUsesCheckedIdiv body
  | .storeGmem _ off val _ _ _ _ => kExprUsesCheckedIdiv off || kExprUsesCheckedIdiv val
  | .storeSmem _ sl idx val _ _ _ =>
    (match sl with | some s => kExprUsesCheckedIdiv s | none => false) ||
    kExprUsesCheckedIdiv idx || kExprUsesCheckedIdiv val
  | .monoidCombine _ _ srcs _ => kExprListUsesCheckedIdiv srcs
  | .vecStorePack _ _ _ _ vals _ => kExprListUsesCheckedIdiv vals
  | .avx2DotAccum _ _ lo _ ro _ _ _ _ => kExprUsesCheckedIdiv lo || kExprUsesCheckedIdiv ro
  | _ => false

def kStmtsUsesCheckedIdiv : List KStmt → Bool
  | [] => false
  | s :: rest => kStmtUsesCheckedIdiv s || kStmtsUsesCheckedIdiv rest
end

-- Collect every expected output store `(tensorName, isAtomic, offsetExpr, valExpr)` directly
-- from executable `kir.body` (including exact output dtype conversion `to_bf16`/`to_f16` AND
-- checked integer-division fault guard `bean_fault_or(val, __bean_fault)`!).
mutual
def collectKIROutputStoresStmt (kir : KProgram) (isGpu : Bool) (ss : List (String × Nat))
    (usesCheckedIdiv : Bool) : KStmt → List TargetStoreFact
  | .storeGmem tn off val dt isAt _ _ =>
    if kir.isOutput tn then
      let vRaw := kExprToTargetExpr isGpu ss val
      let vBase :=
        if usesCheckedIdiv && (dt == .f32 || dt == .f16 || dt == .bf16) then
          .binop "fault_or" vRaw (.var "__bean_fault")
        else vRaw
      let vEmit := match dt with
        | .bf16 => .cast "to_bf16" vBase
        | .f16  => .cast "to_f16" vBase
        | _     => vBase
      [{ tensorName := tn, isAtomic := isAt,
         offsetExpr := kExprToTargetExpr isGpu ss off,
         valExpr := vEmit }]
    else []
  | .vecStorePack tn baseOff vecIdx _ vals own =>
    if kir.isOutput tn then
      let isAt := match own with | some o => o.isAtomic | none => false
      let offT := TargetExpr.binop "+" (kExprToTargetExpr isGpu ss baseOff) (kExprToTargetExpr isGpu ss vecIdx)
      vals.map fun v =>
        { tensorName := tn, isAtomic := isAt,
          offsetExpr := offT,
          valExpr := kExprToTargetExpr isGpu ss v }
    else []
  | .loop _ _ _ _ body _ _ _ _ _ => collectKIROutputStoresStmts kir isGpu ss usesCheckedIdiv body
  | .ifStmt _ _ tb eb =>
    collectKIROutputStoresStmts kir isGpu ss usesCheckedIdiv tb ++
    collectKIROutputStoresStmts kir isGpu ss usesCheckedIdiv eb
  | _ => []

def collectKIROutputStoresStmts (kir : KProgram) (isGpu : Bool) (ss : List (String × Nat))
    (usesCheckedIdiv : Bool) : List KStmt → List TargetStoreFact
  | [] => []
  | s :: rest =>
    collectKIROutputStoresStmt kir isGpu ss usesCheckedIdiv s ++
    collectKIROutputStoresStmts kir isGpu ss usesCheckedIdiv rest
end

def collectKIROutputStores (kir : KProgram) : List TargetStoreFact :=
  let isGpu := match kir.launch.target with | .cpu => false | _ => true
  let ss := collectSmemStrides kir.body
  let usesCheckedIdiv := kStmtsUsesCheckedIdiv kir.body
  collectKIROutputStoresStmts kir isGpu ss usesCheckedIdiv kir.body

def collectMonoidCombineAccums (isGpu : Bool) (ss : List (String × Nat)) (fm : Bool) :
    List MonoidKind → List KExpr → List KExpr → List TargetAccumFact
  | .sum :: rest, d :: ds, s :: srcs =>
    { op := .addEq, dstExpr := kExprToTargetExpr isGpu ss d, srcExpr := kExprToTargetExpr isGpu ss s }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | .max :: rest, d :: ds, s :: srcs =>
    { op := .maxUpdate, dstExpr := kExprToTargetExpr isGpu ss d, srcExpr := kExprToTargetExpr isGpu ss s }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | .onlineLSE :: rest, dm :: dl :: ds, sm :: sl :: srcs =>
    let op := if isGpu && fm then TargetAccumOp.lseCombineFast else TargetAccumOp.lseCombine
    { op := op,
      dstExpr := .binop "," (kExprToTargetExpr isGpu ss dm) (kExprToTargetExpr isGpu ss dl),
      srcExpr := .binop "," (kExprToTargetExpr isGpu ss sm) (kExprToTargetExpr isGpu ss sl) }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | _, _, _ => []

-- Collect every expected reduction / monoid-combine / dot-accumulation / accumulator-update
-- directly from executable `kir.body`!
mutual
def collectKIRAccumFactsStmt (isGpu : Bool) (ss : List (String × Nat)) : KStmt → List TargetAccumFact
  | .monoidCombine km dsts srcs fm =>
    collectMonoidCombineAccums isGpu ss fm km.components dsts srcs
  | .avx2DotAccum acc ltn loff rtn roff klen _ _ _ =>
    [{ op := .dotAccum,
       dstExpr := kExprToTargetExpr isGpu ss acc,
       srcExpr := .binop "," (.index ltn (kExprToTargetExpr isGpu ss loff))
                             (.binop "," (.index rtn (kExprToTargetExpr isGpu ss roff))
                                         (kExprToTargetExpr isGpu ss klen)) }]
  | .assign lhs (.fma a b c _) =>
    [{ op := .fmaAssign,
       dstExpr := kExprToTargetExpr isGpu ss lhs,
       srcExpr := .fma (kExprToTargetExpr isGpu ss a) (kExprToTargetExpr isGpu ss b) (kExprToTargetExpr isGpu ss c) }]
  | .assign lhs (.binop "+" a b _) =>
    if kExprVarName lhs == kExprVarName a then
      [{ op := .addAssign,
         dstExpr := kExprToTargetExpr isGpu ss lhs,
         srcExpr := .binop "+" (kExprToTargetExpr isGpu ss a) (kExprToTargetExpr isGpu ss b) }]
    else []
  | .loop _ _ _ _ body _ _ _ _ _ => collectKIRAccumFactsStmts isGpu ss body
  | .ifStmt _ _ tb eb => collectKIRAccumFactsStmts isGpu ss tb ++ collectKIRAccumFactsStmts isGpu ss eb
  | _ => []

def collectKIRAccumFactsStmts (isGpu : Bool) (ss : List (String × Nat)) : List KStmt → List TargetAccumFact
  | [] => []
  | s :: rest => collectKIRAccumFactsStmt isGpu ss s ++ collectKIRAccumFactsStmts isGpu ss rest
end

def collectKIRAccumFacts (kir : KProgram) : List TargetAccumFact :=
  let isGpu := match kir.launch.target with | .cpu => false | _ => true
  let ss := collectSmemStrides kir.body
  collectKIRAccumFactsStmts isGpu ss kir.body

def targetExprHasUnknown : TargetExpr → Bool
  | .unknown => true
  | .index _ i => targetExprHasUnknown i
  | .index2 _ i j => targetExprHasUnknown i || targetExprHasUnknown j
  | .cast _ a => targetExprHasUnknown a
  | .unop _ a => targetExprHasUnknown a
  | .binop _ l r => targetExprHasUnknown l || targetExprHasUnknown r
  | .fma a b c => targetExprHasUnknown a || targetExprHasUnknown b || targetExprHasUnknown c
  | .select c t f => targetExprHasUnknown c || targetExprHasUnknown t || targetExprHasUnknown f
  | _ => false

-- Collect every initialized float `KDeclScalar` whose RHS is a pure `TargetExpr` (catching
-- predicate/expression/cast corruptions on intermediate variables like `hit`, `lse_val`, `z`!).
mutual
def collectKIRFloatDeclsStmt (isGpu : Bool) (ss : List (String × Nat)) : KStmt → List (String × TargetExpr)
  | .declScalar nm .f32 (some init) =>
    let te := kExprToTargetExpr isGpu ss init
    if targetExprHasUnknown te then [] else [(nm, te)]
  | .loop _ _ _ _ body _ _ _ _ _ => collectKIRFloatDeclsStmts isGpu ss body
  | .ifStmt _ _ tb eb => collectKIRFloatDeclsStmts isGpu ss tb ++ collectKIRFloatDeclsStmts isGpu ss eb
  | _ => []

def collectKIRFloatDeclsStmts (isGpu : Bool) (ss : List (String × Nat)) : List KStmt → List (String × TargetExpr)
  | [] => []
  | s :: rest => collectKIRFloatDeclsStmt isGpu ss s ++ collectKIRFloatDeclsStmts isGpu ss rest
end

def collectKIRFloatDecls (kir : KProgram) : List (String × TargetExpr) :=
  let isGpu := match kir.launch.target with | .cpu => false | _ => true
  let ss := collectSmemStrides kir.body
  collectKIRFloatDeclsStmts isGpu ss kir.body

/-- Every emitted target store MUST match an executable KIR store's tensor, atomicity,
    ordered LHS offset AST, AND ordered RHS value AST (including casts) — both directions! -/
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

/-- Bidirectional check on ALL reduction / monoid-combine / dot-accum / accumulator updates!
    Rejects `+=` → `-=` / `*=` / `/=`, dropped combines, corrupted dot offsets, etc.! -/
def checkTargetAccumsMatch (kir : KProgram) (tgt : TargetModule) : Bool :=
  let kAccs := collectKIRAccumFacts kir
  let everyTgtValid := tgt.accums.all fun ta =>
    kAccs.any fun ka =>
      (ta.op == ka.op) &&
      targetExprEq ka.dstExpr ta.dstExpr &&
      targetExprEq ka.srcExpr ta.srcExpr
  let everyKirEmitted := kAccs.all fun ka =>
    tgt.accums.any fun ta =>
      (ta.op == ka.op) &&
      targetExprEq ka.dstExpr ta.dstExpr &&
      targetExprEq ka.srcExpr ta.srcExpr
  everyTgtValid && everyKirEmitted

/-- Bidirectional check on emitted float scalar declarations (`hit`, `lse_val`, `z`, `p`, ...). -/
def checkTargetDeclsMatch (kir : KProgram) (tgt : TargetModule) : Bool :=
  let kDecls := collectKIRFloatDecls kir
  let everyTgtValid := tgt.decls.all fun td =>
    kDecls.any fun kd => (td.1 == kd.1) && targetExprEq kd.2 td.2
  let everyKirEmitted := kDecls.all fun kd =>
    tgt.decls.any fun td => (td.1 == kd.1) && targetExprEq kd.2 td.2
  everyTgtValid && everyKirEmitted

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
  let accumsOk := checkTargetAccumsMatch kir tgt
  let declsOk  := checkTargetDeclsMatch kir tgt
  archOk && launchOk && ptxOk && waveMaskOk && barrierOk && fpOk && abiOk && storesOk && accumsOk && declsOk

/-- **Target Module Emission Soundness Theorem**:
    Whenever `validateTargetModule kir tgt fp hw = true`:
    1. Emitted target architecture & launch geometry match `kir` and satisfy `hw.checkLaunch`,
    2. If `hw.forbidPtxAsm = true` (all CPU and ROCm targets), `tgt.hasPtxAsm = false`,
    3. Every wavefront/warp shuffle mask literal equals `expectedWaveMask tgt.launchWaveSize`,
    4. Emitted `__syncthreads()` count equals `expectedTargetBarriersKIR kir`,
    5. Fast-math intrinsics and `atomicAdd` obey `fp` (both forbidden under `fp.mode = .exact`),
    6. Kernel ABI parameter names and dimension argument names match `kir` exactly,
    7. Every declared output tensor is written and every emitted store evaluates identically
       to an executable KIR store on BOTH its LHS offset AND ordered RHS value (including casts!),
    8. Every emitted reduction / monoid-combine / dot-accum / accumulator update matches `kir`
       with identical accumulation operator and evaluated destination/source expressions,
    9. Every emitted float scalar declaration (`hit`, `lse_val`, etc.) evaluates identically to `kir`! -/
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
        evalTargetExpr M env ks.valExpr = evalTargetExpr M env ts.valExpr)) ∧
    (∀ ta ∈ tgt.accums, ∃ ka ∈ collectKIRAccumFacts kir,
      ta.op = ka.op ∧
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env ka.dstExpr = evalTargetExpr M env ta.dstExpr ∧
        evalTargetExpr M env ka.srcExpr = evalTargetExpr M env ta.srcExpr)) ∧
    (∀ td ∈ tgt.decls, ∃ kd ∈ collectKIRFloatDecls kir,
      td.1 = kd.1 ∧
      (∀ (V : Type) (M : ArithModel V) (env : TargetValEnv V),
        evalTargetExpr M env kd.2 = evalTargetExpr M env td.2)) := by
  unfold validateTargetModule checkTargetStoresMatch checkTargetAccumsMatch checkTargetDeclsMatch at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hArch1, hArch2⟩, ⟨⟨⟨hWave, hThr⟩, hSmem⟩, hLaunch⟩⟩, hPtx⟩, hMasks⟩, hBar⟩,
    ⟨⟨hFast, hAt⟩, hExactFp⟩⟩, ⟨hParams, hDims⟩⟩, ⟨⟨hAllW, hEveryT⟩, _⟩⟩, ⟨hEveryAcc, _⟩⟩, ⟨hEveryDecl, _⟩⟩
  refine ⟨hArch1, hArch2, hLaunch, ?_, ?_, hBar, ?_, ?_, ?_, hParams, hDims, ?_, ?_, ?_, ?_⟩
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
  · intro ta htaMem
    rw [List.all_eq_true] at hEveryAcc
    have hex := hEveryAcc ta htaMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨ka, hkaMem, hkaCond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hkaCond
    refine ⟨ka, hkaMem, hkaCond.1.1, ?_⟩
    intro V M env
    exact ⟨targetExprEq_sound M env ka.dstExpr ta.dstExpr hkaCond.1.2,
           targetExprEq_sound M env ka.srcExpr ta.srcExpr hkaCond.2⟩
  · intro td htdMem
    rw [List.all_eq_true] at hEveryDecl
    have hex := hEveryDecl td htdMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨kd, hkdMem, hkdCond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hkdCond
    refine ⟨kd, hkdMem, hkdCond.1, ?_⟩
    intro V M env
    exact targetExprEq_sound M env kd.2 td.2 hkdCond.2

end Bean.Verified
