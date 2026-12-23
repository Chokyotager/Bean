/-
  Bean/Verified/TargetValidator.lean
  ----------------------------------
  Independent, structured control-flow & ordered-AST translation validation of emitted
  CPU C++, CUDA `.cu`, and ROCm `.hip` target source modules against verified executable
  `KernelIR` (`KProgram`), `FPContract`, and `HWContract`.

  v0.3 upgrades:
    1. `TargetExpr.letExpr` & `TargetExpr.call`: exact validation of branch-local C++17
       immediately-invoked lambdas `([&]() -> T { ... return (...); }())` and algorithmic
       runtime intrinsics (`bean_prng_*`, `bean_argmin`, `bean_invoke_oracle`, ...).
    2. Full structured `TargetStmt` AST covering EVERY emitted statement & control-flow
       construct (`forLoop` with `var`, `start`, `end`, `step`, `cmpOp`, `ifStmt`,
       `earlyReturn`, `declScalar`, `declArray`, `declSmem`, `assign`, `storeGmem`,
       `storeSmem`, `vecLoad`, `vecStore`, `ctaBarrier`, `accum`, `warpReduce`,
       `blockReduce`, `tcMmaLoop`, and fail-closed `unknownStmt`).
    3. Lockstep `checkTargetBodyMatch` verifying EVERY emitted loop's induction variable,
       start, comparison operator (`<`), upper bound, **stride**, branch condition, early
       return, monoid initialization, reduction/accumulation, declaration, and store!
       Catches loop-stride corruptions (`t += 2`, `r += 2`, `v += 2`, `i += 512`),
       loop-bound/comparison corruptions (`<` → `<=`, `V` → `V - 1`), dropped/reordered
       statements, and any unrecognised emitted statement (fail-closed!).
    4. Authoritative operational semantics `evalTargetStmts` on `TargetStmt` and a
       machine-checked big-step simulation theorem `validateTargetDirectExec_sound`
       establishing exact output-tensor equivalence between `evalMLKIR` and `evalTargetProg`
       on direct kernels!

  Zero `sorry`, zero custom axioms.
-/
import Bean.Verified.KernelValidator
import Bean.Verified.KernelExecSound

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
  | letExpr (ty : String) (binds : List (String × String × TargetExpr)) (res : TargetExpr)
  | call    (fn : String) (args : List TargetExpr)
  | unknown
  deriving Repr

-- Fail-closed, order-preserving structural equality on `TargetExpr`
-- (`unknown` NEVER equals anything; non-commutative operand order, branch-local lambda
-- bindings, function calls, and explicit type casts are strictly preserved!).
mutual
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
  | .letExpr ty1 bs1 r1, .letExpr ty2 bs2 r2 =>
    (ty1 == ty2) && targetBindsEq bs1 bs2 && targetExprEq r1 r2
  | .call f1 as1, .call f2 as2 =>
    (f1 == f2) && targetExprListEq as1 as2
  | _, _ => false

def targetBindsEq : List (String × String × TargetExpr) → List (String × String × TargetExpr) → Bool
  | [], [] => true
  | (t1, n1, e1) :: r1, (t2, n2, e2) :: r2 =>
    (t1 == t2) && (n1 == n2) && targetExprEq e1 e2 && targetBindsEq r1 r2
  | _, _ => false

def targetExprListEq : List TargetExpr → List TargetExpr → Bool
  | [], [] => true
  | a :: r1, b :: r2 => targetExprEq a b && targetExprListEq r1 r2
  | _, _ => false
end

/-- Authoritative semantic valuation for `TargetExpr` over any `ArithModel V`. -/
structure TargetValEnv (V : Type) where
  varVal    : String → V
  indexVal  : String → V → V
  index2Val : String → V → V → V
  castVal   : String → V → V
  boolVal   : String → V → V → Bool
  callVal   : String → List V → Option V := fun _ _ => none

def TargetValEnv.bindVar {V : Type} (env : TargetValEnv V) (nm : String) (v : V) : TargetValEnv V :=
  { env with varVal := fun x => if x == nm then v else env.varVal x }

mutual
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
    match evalTargetExpr M env cl, evalTargetExpr M env cr with
    | some vcl, some vcr =>
      if env.boolVal cop vcl vcr then evalTargetExpr M env t else evalTargetExpr M env f
    | _, _ => none
  | .select _ _ _ => none
  | .letExpr _ binds res =>
    match evalTargetBinds M env binds with
    | some env' => evalTargetExpr M env' res
    | none      => none
  | .call fn args =>
    match evalTargetExprList M env args with
    | some vs => env.callVal fn vs
    | none    => none
  | .unknown => none

def evalTargetBinds {V : Type} (M : ArithModel V) (env : TargetValEnv V) :
    List (String × String × TargetExpr) → Option (TargetValEnv V)
  | [] => some env
  | (_, nm, e) :: rest =>
    match evalTargetExpr M env e with
    | some v => evalTargetBinds M (env.bindVar nm v) rest
    | none   => none

def evalTargetExprList {V : Type} (M : ArithModel V) (env : TargetValEnv V) :
    List TargetExpr → Option (List V)
  | [] => some []
  | e :: rest =>
    match evalTargetExpr M env e, evalTargetExprList M env rest with
    | some v, some vs => some (v :: vs)
    | _, _ => none
end

/-- Structural equality on `TargetExpr` implies identical AST (hence identical semantics
    under EVERY valuation, operational or denotational!). -/
private theorem targetExprEq_eq_all :
    ∀ (n : Nat),
      (∀ (a b : TargetExpr), sizeOf a ≤ n → targetExprEq a b = true → a = b) ∧
      (∀ (bs1 bs2 : List (String × String × TargetExpr)), sizeOf bs1 ≤ n →
        targetBindsEq bs1 bs2 = true → bs1 = bs2) ∧
      (∀ (l1 l2 : List TargetExpr), sizeOf l1 ≤ n →
        targetExprListEq l1 l2 = true → l1 = l2) := by
  intro n
  induction n with
  | zero =>
    refine ⟨fun a _ hsz _ => by cases a <;> simp at hsz,
            fun bs1 _ hsz _ => by cases bs1 <;> simp at hsz,
            fun l1 _ hsz _ => by cases l1 <;> simp at hsz⟩
  | succ k ih =>
    rcases ih with ⟨ihE, ihB, ihL⟩
    refine ⟨?_, ?_, ?_⟩
    · intro a b hsz h
      cases a with
      | litF r1 => cases b <;> simp [targetExprEq] at h; subst h; rfl
      | litI i1 => cases b <;> simp [targetExprEq] at h; subst h; rfl
      | litB b1 => cases b <;> simp [targetExprEq] at h; subst h; rfl
      | var nm1 => cases b <;> simp [targetExprEq] at h; subst h; rfl
      | unknown => cases b <;> simp [targetExprEq] at h
      | index s1 e1 =>
        cases b <;> simp [targetExprEq] at h
        rcases h with ⟨hs, he⟩; subst hs
        rw [ihE e1 _ (by simp at hsz; omega) he]
      | index2 s1 e1 e2 =>
        cases b <;> simp [targetExprEq] at h
        rcases h with ⟨⟨hs, h1⟩, h2⟩; subst hs
        rw [ihE e1 _ (by simp at hsz; omega) h1, ihE e2 _ (by simp at hsz; omega) h2]
      | cast t1 e1 =>
        cases b <;> simp [targetExprEq] at h
        rcases h with ⟨ht, he⟩; subst ht
        rw [ihE e1 _ (by simp at hsz; omega) he]
      | unop o1 e1 =>
        cases b <;> simp [targetExprEq] at h
        rcases h with ⟨ho, he⟩; subst ho
        rw [ihE e1 _ (by simp at hsz; omega) he]
      | binop o1 l1 r1 =>
        cases b <;> simp [targetExprEq] at h
        rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
        rw [ihE l1 _ (by simp at hsz; omega) hl, ihE r1 _ (by simp at hsz; omega) hr]
      | fma x1 y1 z1 =>
        cases b <;> simp [targetExprEq] at h
        rcases h with ⟨⟨hx, hy⟩, hz⟩
        rw [ihE x1 _ (by simp at hsz; omega) hx, ihE y1 _ (by simp at hsz; omega) hy,
            ihE z1 _ (by simp at hsz; omega) hz]
      | select c1 t1 f1 =>
        cases b <;> simp [targetExprEq] at h
        rcases h with ⟨⟨hc, ht⟩, hf⟩
        rw [ihE c1 _ (by simp at hsz; omega) hc, ihE t1 _ (by simp at hsz; omega) ht,
            ihE f1 _ (by simp at hsz; omega) hf]
      | letExpr ty1 bs1 r1 =>
        cases b <;> simp [targetExprEq] at h
        rcases h with ⟨⟨ht, hb⟩, hr⟩; subst ht
        rw [ihB bs1 _ (by simp at hsz; omega) hb, ihE r1 _ (by simp at hsz; omega) hr]
      | call f1 as1 =>
        cases b <;> simp [targetExprEq] at h
        rcases h with ⟨hf, ha⟩; subst hf
        rw [ihL as1 _ (by simp at hsz; omega) ha]
    · intro bs1 bs2 hsz h
      cases bs1 with
      | nil => cases bs2 <;> simp [targetBindsEq] at h; rfl
      | cons b1 rest1 =>
        cases bs2 with
        | nil => rcases b1 with ⟨_, _, _⟩; simp [targetBindsEq] at h
        | cons b2 rest2 =>
          rcases b1 with ⟨t1, n1, e1⟩; rcases b2 with ⟨t2, n2, e2⟩
          simp [targetBindsEq] at h
          rcases h with ⟨⟨⟨ht, hn⟩, he⟩, hr⟩; subst ht hn
          rw [ihE e1 e2 (by simp at hsz; omega) he, ihB rest1 rest2 (by simp at hsz; omega) hr]
    · intro l1 l2 hsz h
      cases l1 with
      | nil => cases l2 <;> simp [targetExprListEq] at h; rfl
      | cons e1 rest1 =>
        cases l2 with
        | nil => simp [targetExprListEq] at h
        | cons e2 rest2 =>
          simp [targetExprListEq] at h
          rcases h with ⟨he, hr⟩
          rw [ihE e1 e2 (by simp at hsz; omega) he, ihL rest1 rest2 (by simp at hsz; omega) hr]

theorem targetExprEq_eq (a b : TargetExpr) (h : targetExprEq a b = true) : a = b :=
  (targetExprEq_eq_all (sizeOf a)).1 a b (Nat.le_refl _) h

/-- **Ordered Target Expression Soundness Theorem**:
    whenever `targetExprEq a b = true`, `a` and `b` evaluate identically over EVERY
    `ArithModel V` and `TargetValEnv V` (preserving exact operand order, lazy branches,
    branch-local `letExpr` lambdas, function calls, type casts, variables, 1D/2D array
    indexing, constants, and operators!). -/
theorem targetExprEq_sound {V : Type} (M : ArithModel V) (env : TargetValEnv V)
    (a b : TargetExpr) (h : targetExprEq a b = true) :
    evalTargetExpr M env a = evalTargetExpr M env b := by
  rw [targetExprEq_eq a b h]

mutual
def collectSmemStridesStmt : KStmt → List (String × Nat)
  | .declSmem nm _ elems _ _ _ _ => [(nm, elems)]
  | .loop _ _ _ _ body _ _ _ _ _ => collectSmemStridesStmts body
  | .ifStmt _ _ tb eb => collectSmemStridesStmts tb ++ collectSmemStridesStmts eb
  | _ => []

def collectSmemStridesStmts : List KStmt → List (String × Nat)
  | [] => []
  | s :: rest => collectSmemStridesStmt s ++ collectSmemStridesStmts rest
end

def collectSmemStrides (stmts : List KStmt) : List (String × Nat) :=
  collectSmemStridesStmts stmts

def collectDynSmemOffsets (stmts : List KStmt) : List (String × Nat) :=
  let usesTyped := stmts.any fun s =>
    match s with
    | .declSmem _ dt _ _ _ true _ => isSubWordDType dt
    | _ => false
  let rec go (cursor : Nat) : List KStmt → List (String × Nat)
    | [] => []
    | .declSmem nm dt elems stages _ true alias0 :: rest =>
      if alias0 then
        (nm, 0) :: go cursor rest
      else if usesTyped then
        let aligned := ((cursor + 15) / 16) * 16
        (nm, aligned) :: go (aligned + elems * stages * smemDTypeBytes dt) rest
      else
        (nm, cursor) :: go (cursor + elems * stages) rest
    | _ :: rest => go cursor rest
  go 0 stmts

def lookupSmemStride (ss : List (String × Nat)) (nm : String) : Nat :=
  match lookupAssoc ss nm with
  | some n => n
  | none   => 0

def dtypeToCStr : DType → String
  | .f32    => "float"
  | .f16    => "unsigned short"
  | .bf16   => "unsigned short"
  | .f8e4m3 => "unsigned char"
  | .f8e5m2 => "unsigned char"
  | .i8     => "signed char"
  | .u8     => "unsigned char"
  | .i4x2   => "unsigned char"
  | .i32    => "int"
  | .u32    => "unsigned int"
  | .u64    => "u64"
  | .bool   => "bool"

def dtypeToLambdaCStr : DType → String
  | .f32  => "float"
  | .i32  => "int"
  | .u64  => "uint64_t"
  | .bool => "bool"
  | _     => "float"

def parseHexChar (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c && c ≤ 'f' then some (10 + (c.toNat - 'a'.toNat))
  else if 'A' ≤ c && c ≤ 'F' then some (10 + (c.toNat - 'A'.toNat))
  else none

def parseHexU32Var (nm : String) : Option Int :=
  match nm.toList with
  | '0' :: 'x' :: rest | '0' :: 'X' :: rest =>
    let digits := match rest.reverse with
      | 'u' :: dsRev | 'U' :: dsRev => dsRev.reverse
      | _ => rest
    if digits.isEmpty then none
    else
      match digits.foldlM (fun acc c => (parseHexChar c).map (fun v => acc * 16 + v)) 0 with
      | some n => some (Int.ofNat n)
      | none => none
  | _ => none

-- Translate `KExpr` verbatim into an ordered `TargetExpr`, preserving EVERY explicit type cast,
-- branch-local `KLetExpr` lambda, swizzled SMEM index, algorithmic runtime call, and CPU/GPU
-- emission idiom (stripping ONLY `(u64)` widening prefixes on address variables)!
mutual
def kExprToTargetExpr (isGpu : Bool) (smemStrides : List (String × Nat)) : KExpr → TargetExpr
  | .litF r => .litF r
  | .litI n => .litI n
  | .litB b => .litB b
  | .var nm =>
    if isGpu then
      match parseHexU32Var nm with
      | some hv => .litI hv
      | none => .var (stripU64Prefix nm)
    else .var (stripU64Prefix nm)
  | .arrayRef nm idxs =>
    match idxs with
    | [i0]         => .index nm (kExprToTargetExpr isGpu smemStrides i0)
    | [i0, i1]     => .index2 nm (kExprToTargetExpr isGpu smemStrides i0) (kExprToTargetExpr isGpu smemStrides i1)
    | [i0, i1, i2] => .index nm (.binop "," (kExprToTargetExpr isGpu smemStrides i0)
                                  (.binop "," (kExprToTargetExpr isGpu smemStrides i1)
                                              (kExprToTargetExpr isGpu smemStrides i2)))
    | _            => .unknown
  | .unop op a ptag =>
    let ta := kExprToTargetExpr isGpu smemStrides a
    if op == "i32" then .cast "i32" ta
    else if op == "f32" then .cast "f32" ta
    else if op == "f16" then .cast "from_f16" (.cast "to_f16" ta)
    else if op == "bf16" then .cast "from_bf16" (.cast "to_bf16" ta)
    else if op == "f8e4m3" then .cast "from_f8e4m3" (.cast "to_f8e4m3" (.cast "f32" ta))
    else if op == "f8e5m2" then .cast "from_f8e5m2" (.cast "to_f8e5m2" (.cast "f32" ta))
    else if isGpu && op == "f8e4m3_u32" then .cast "u32" (.cast "to_f8e4m3" (.cast "f32" ta))
    else if isGpu && op == "f8e5m2_u32" then .cast "u32" (.cast "to_f8e5m2" (.cast "f32" ta))
    else if op == "i8" then .cast "to_i8_i32" (.cast "f32" ta)
    else if op == "u8" then .cast "to_u8_i32" (.cast "f32" ta)
    else if op == "e8m0_scale" then .unop "e8m0_scale" (.cast "f32" ta)
    else if op == "unpack_i4_lo" then .unop "unpack_i4_lo" (.cast "u8" (.cast "i32" ta))
    else if op == "unpack_i4_hi" then .unop "unpack_i4_hi" (.cast "u8" (.cast "i32" ta))
    else if op == "stop_grad" then ta
    else if op == "bit_not" then .unop "bit_not" (.cast "i32" ta)
    else if op == "isfinite" || op == "isnan" || op == "isinf" then .unop op (.cast "f32" ta)
    else if op == "rsqrt" then
      if isGpu && ptag != .exact then .unop "rsqrt" ta
      else .binop "/" (.litF ⟨1, 1⟩) (.unop "sqrt" ta)
    else .unop op ta
  | .binop op l r _ =>
    let tl := kExprToTargetExpr isGpu smemStrides l
    let tr := kExprToTargetExpr isGpu smemStrides r
    if !isGpu && op == "max" then .select (.binop ">" tl tr) tl tr
    else if !isGpu && op == "min" then .select (.binop "<" tl tr) tl tr
    else if op == "straight_through" then tl
    else if op == "pack_bf16x2" then .call "bean_pack_bf16x2" [tl, tr]
    else if op == "pack_f16x2" then .call "bean_pack_f16x2" [tl, tr]
    else if isGpu && op == "shfl_sync_full" then .call "__shfl_sync" [.litI 4294967295, tl, tr]
    else if op == "quant_f8e4m3" || op == "quant_f8e5m2" || op == "dequant" then
      .binop op (.cast "f32" tl) (.cast "f32" tr)
    else if op == "pack_i4x2" then
      .binop op (.cast "i32" tl) (.cast "i32" tr)
    else if op == "pow" then
      if isGpu then .binop "pow" tl tr else .binop "pow" (.cast "f32" tl) (.cast "f32" tr)
    else if op == "floordiv" || op == "mod" then
      .binop op (.cast "i32" tl) (.cast "i32" tr)
    else if op == "bit_and" || op == "bit_or" || op == "bit_xor" then
      .binop op (.cast "i32" tl) (.cast "i32" tr)
    else if op == "shl" || op == "shr" then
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
  | .letExpr dt binds res =>
    .letExpr (dtypeToLambdaCStr dt)
             (kLetBindsToTarget isGpu smemStrides binds)
             (kExprToTargetExpr isGpu smemStrides res)
  | .loadGmem tn off dt _ _ =>
    let idx := TargetExpr.index tn (kExprToTargetExpr isGpu smemStrides off)
    match dt with
    | .bf16   => .cast "from_bf16" idx
    | .f16    => .cast "from_f16" idx
    | .f8e4m3 => .cast "from_f8e4m3" idx
    | .f8e5m2 => .cast "from_f8e5m2" idx
    | .i8     => .cast "i32" idx
    | .u8     => .cast "i32" idx
    | .i4x2   => .cast "i32" idx
    | _       => idx
  | .loadGmemRaw tn off rawMode dt useI32Off =>
    let offT :=
      if useI32Off then .cast "u32" (kExprToTargetExpr isGpu smemStrides off)
      else kExprToTargetExpr isGpu smemStrides off
    let idx := TargetExpr.index tn offT
    if rawMode == "u16x2_raw" then .cast "u16x2_raw" idx
    else if rawMode == "u16_raw" then .cast "u32" idx
    else if rawMode == "u8x4_raw" then .cast "u8x4_raw" idx
    else if rawMode == "u8_raw" then .cast "u32" idx
    else match dt with
      | .bf16   => .cast "from_bf16" idx
      | .f16    => .cast "from_f16" idx
      | .f8e4m3 => .cast "from_f8e4m3" idx
      | .f8e5m2 => .cast "from_f8e5m2" idx
      | .i8     => .cast "i32" idx
      | .u8     => .cast "i32" idx
      | .i4x2   => .cast "i32" idx
      | _       => idx
  | .loadSmem buf slotOpt idx swzOpt _ dt =>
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
    let rawIdx := TargetExpr.index buf fullIdx
    match dt with
    | .bf16   => .cast "from_bf16" rawIdx
    | .f16    => .cast "from_f16" rawIdx
    | .f8e4m3 => .cast "from_f8e4m3" rawIdx
    | .f8e5m2 => .cast "from_f8e5m2" rawIdx
    | .i8     => .cast "i32" rawIdx
    | .u8     => .cast "i32" rawIdx
    | _       => rawIdx
  | .safeIdx op e bd =>
    let opStr := match op with | .clampIdx => "clamp_idx" | .wrapIdx => "wrap_idx"
    .binop opStr (.cast "i32" (kExprToTargetExpr isGpu smemStrides e))
                 (.cast "i32" (kExprToTargetExpr isGpu smemStrides bd))
  | .rand op sd sm sp bdOpt =>
    let s1 := TargetExpr.cast "i32" (kExprToTargetExpr isGpu smemStrides sd)
    let s2 := TargetExpr.cast "i32" (kExprToTargetExpr isGpu smemStrides sm)
    let s3 := TargetExpr.cast "i32" (kExprToTargetExpr isGpu smemStrides sp)
    match op, bdOpt with
    | .randU01, _        => .call "bean_prng_u01" [s1, s2, s3]
    | .randNorm, _       => .call "bean_prng_norm" [s1, s2, s3]
    | .randIdx, some bd  => .call "bean_prng_idx" [s1, s2, s3, .cast "i32" (kExprToTargetExpr isGpu smemStrides bd)]
    | .randIdx, none     => .unknown
  | .popOp op tn lenE argOpt =>
    let fn := match op with
      | .argmin     => "bean_argmin"
      | .argmax     => "bean_argmax"
      | .reduceMin  => "bean_reduce_min"
      | .reduceMax  => "bean_reduce_max"
      | .reduceSum  => "bean_reduce_sum"
      | .reduceMean => "bean_reduce_mean"
      | .rankOf     => "bean_rank_of"
    let ln := TargetExpr.cast "i32" (kExprToTargetExpr isGpu smemStrides lenE)
    match op, argOpt with
    | .rankOf, some ag => .call fn [.var tn, ln, .cast "i32" (kExprToTargetExpr isGpu smemStrides ag)]
    | .rankOf, none    => .unknown
    | _, _             => .call fn [.var tn, ln]
  | .oracleCall oname tn off vlen _ =>
    .call "bean_invoke_oracle" [
      .var ("__oracle_" ++ oname),
      .var ("__oracle_ctx_" ++ oname),
      .binop "+" (.var tn) (kExprToTargetExpr isGpu smemStrides off),
      .cast "i32" (kExprToTargetExpr isGpu smemStrides vlen),
      .var "__budget"
    ]

def kLetBindsToTarget (isGpu : Bool) (smemStrides : List (String × Nat)) :
    List (String × DType × KExpr) → List (String × String × TargetExpr)
  | [] => []
  | (nm, dt, rhs) :: rest =>
    (dtypeToLambdaCStr dt, nm, kExprToTargetExpr isGpu smemStrides rhs) ::
    kLetBindsToTarget isGpu smemStrides rest
end

/-! ### 2. Structured Target Statement AST & Control-Flow Validation -/

/-- Reduction, monoid-combine, dot-accumulation, and compound-assignment operations emitted in
    target C++/CUDA/HIP kernels (catches `+=` → `-=` / `*=` / `/=`, wrong combine args, etc.!). -/
inductive TargetAccumOp where
  | addEq
  | subEq
  | mulEq
  | divEq
  | maxUpdate
  | minUpdate
  | lseCombine
  | lseCombineFast
  | welfordCombine
  | argminCombine
  | argmaxCombine
  | entropyCombine
  | dotAccum
  | dotAccumBF16
  | dotAccumF16
  | dotAccumF8E4M3
  | dotAccumF8E5M2
  | dotAccumF8E4M3F8E5M2
  | dotAccumF8E5M2F8E4M3
  | dotAccumI8
  | fmaAssign
  | addAssign
  | unknown
  deriving DecidableEq, Repr

structure TargetStoreFact where
  tensorName : String
  isAtomic   : Bool
  offsetExpr : TargetExpr
  valExpr    : TargetExpr
  deriving Repr

structure TargetAccumFact where
  op      : TargetAccumOp
  dstExpr : TargetExpr
  srcExpr : TargetExpr
  deriving Repr

/-- Structured reduction operator parsed from GPU `KWarpReduce` / `KBlockReduce` clauses. -/
inductive TargetReduceOp where
  | sum
  | max
  | min
  | onlineLSE (fastMath : Bool)
  | entropy
  | welford
  | argMin
  | argMax
  | unknown
  deriving DecidableEq, Repr

/-- Complete structured warp-butterfly reduction parsed from emitted GPU code. -/
structure TargetWarpReduceSpec where
  halfWarp   : Nat
  cmpOp      : String
  shiftAmt   : Nat
  ops        : List TargetReduceOp
  stateExprs : List TargetExpr
  shflArgs   : List TargetExpr
  shflOffs   : List TargetExpr
  deriving Repr

/-- Complete structured thread-0 cross-warp merge loop clause inside `KBlockReduce` (`warp_shfl`). -/
structure TargetMergeClause where
  op        : TargetReduceOp
  initVals  : List TargetExpr
  loopVar   : String
  loopStart : TargetExpr
  loopCmp   : String
  loopEnd   : TargetExpr
  loopStep  : TargetExpr
  readSmem  : List (String × TargetExpr)
  writeSmem : List (String × TargetExpr)
  deriving Repr

/-- Complete structured shared-memory tree-reduction clause inside `KBlockReduce` (`smem_tree`). -/
structure TargetTreeClause where
  op      : TargetReduceOp
  dstSmem : List (String × TargetExpr)
  srcSmem : List (String × TargetExpr)
  deriving Repr

/-- Complete structured block-reduction AST parsed from emitted GPU `KBlockReduce` blocks. -/
inductive TargetBlockReduceSpec where
  | warpShfl
      (warpSpec     : TargetWarpReduceSpec)
      (leaderMask   : Nat)
      (leaderStores : List (String × TargetExpr × TargetExpr))
      (hasBarrier1  : Bool)
      (mergeClauses : List TargetMergeClause)
      (hasBarrier2  : Bool)
      (broadcasts   : List (TargetExpr × String × TargetExpr))
      (hasBarrier3  : Bool)
  | smemTree
      (initStores     : List (String × TargetExpr × TargetExpr))
      (hasBarrier1    : Bool)
      (treeInit       : Nat)
      (treeCmp        : String)
      (treeShift      : Nat)
      (treeGuard      : TargetExpr)
      (treeClauses    : List TargetTreeClause)
      (treeHasBarrier : Bool)
      (broadcasts     : List (TargetExpr × String × TargetExpr))
      (hasPostBarrier : Bool)
  deriving Repr

/-- Single `unsigned int <dst> = bean_pack_<dt>x2(<sm0>[<idx0>], <sm1>[<idx1>]);` packing binding. -/
structure TargetTcPackBind where
  dstVar : String
  dtype  : DType
  smem0  : String
  idx0   : TargetExpr
  smem1  : String
  idx1   : TargetExpr
  deriving Repr

/-- Complete CUDA PTX `mma.sync` branch inside `KTcMmaTile` (`#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)`). -/
structure TargetTcPtxBranch where
  archGuard : String
  moExpr    : TargetExpr
  noExpr    : TargetExpr
  packs     : List TargetTcPackBind
  ptxAsm    : String
  outOps    : List (String × String)
  inOps     : List (String × String)
  deriving Repr

/-- Complete portable FMA contraction branch (`#else` on CUDA, or main body on ROCm). -/
structure TargetTcFmaBranch where
  moExpr  : TargetExpr
  noExpr  : TargetExpr
  kkVar   : String
  kkStart : TargetExpr
  kkCmp   : String
  kkEnd   : TargetExpr
  kkStep  : TargetExpr
  loads   : List (String × String × TargetExpr)
  fmas    : List (String × TargetExpr × TargetExpr × TargetExpr)
  deriving Repr

/-- Complete executable specification of a `KTcMmaTile` loop (`for (int __ks = ...)`). -/
structure TargetTcMmaSpec where
  ksVar     : String
  ksStart   : TargetExpr
  ksCmp     : String
  ksEnd     : TargetExpr
  ksStep    : TargetExpr
  ptxBranch : Option TargetTcPtxBranch
  fmaBranch : TargetTcFmaBranch
  deriving Repr

/-- Exact parsed `KAsyncCopyG2S` emitted CUDA/ROCm block: verifies buffer, slot/row/col
    XOR-swizzled destination index, GMEM tensor & offset, row/col bounds, alignment guard,
    `cp.async.cg.shared.global` (16B) call on CUDA, AND portable elementwise fallback loop! -/
structure TargetAsyncCopySpec where
  bufName         : String
  dstBaseExpr     : TargetExpr
  gmemTensor      : String
  gmemOffExpr     : TargetExpr
  rowValidExpr    : TargetExpr
  colBaseExpr     : TargetExpr
  colBoundExpr    : TargetExpr
  elems16         : Nat
  alignedGuard    : Option String
  hasCpAsync      : Bool
  fallbackOk      : Bool
  unpredicated    : Bool := false
  colPredicated   : Bool := false
  cpAsyncPredExpr : Option TargetExpr := none
  deriving Repr

/-- Structured inner loop header (`for (int <var> = <start>; <var> <cmp> <endE>; <var> += <step>)`). -/
structure TargetLoopHdr where
  var   : String
  start : TargetExpr
  cmp   : String
  endE  : TargetExpr
  step  : TargetExpr
  deriving Repr

/-- Per-B-target PTX fragment load & MMA spec (for fused shared-A dual/multi-contract `KTcMmaGrid`). -/
structure TargetTcMmaGridPtxBSpec where
  bLoop         : TargetLoopHdr := { var := "", start := .litI 0, cmp := "", endE := .litI 0, step := .litI 0 }
  mmaOuter      : TargetLoopHdr := { var := "", start := .litI 0, cmp := "", endE := .litI 0, step := .litI 0 }
  mmaInner      : TargetLoopHdr := { var := "", start := .litI 0, cmp := "", endE := .litI 0, step := .litI 0 }
  rBExpr        : TargetExpr := .litI 0
  k8BExpr       : TargetExpr := .litI 0
  ldmBFn        : String := ""
  ldmBDst       : String := ""
  bLoadBuf      : String := ""
  bLoadIdx      : TargetExpr := .litI 0
  rbExpr        : TargetExpr := .litI 0
  packBExprs    : List (String × TargetExpr) := []
  fragReuse     : String := "mn"
  ptxAsm        : String := ""
  accArray      : String := ""
  mmaOuts       : List String := []
  mmaIns        : List String := []
  transB        : Bool := false
  ppPrefetchRB  : TargetExpr := .litI 0
  ppPrefetchK8B : TargetExpr := .litI 0
  ppPrefetchDst : String := ""
  ppPrefetchIdx : TargetExpr := .litI 0
  ppLoop        : TargetLoopHdr := { var := "", start := .litI 0, cmp := "", endE := .litI 0, step := .litI 0 }
  ppCond        : TargetExpr := .litB false
  ppCurExpr     : TargetExpr := .litI 0
  ptxAsm2       : String := ""
  mmaOuts2      : List String := []
  mmaIns2       : List String := []
  deriving Repr

/-- Per-B-target portable fallback B-load & FMA/INT8 update spec (for fused shared-A `KTcMmaGrid`). -/
structure TargetTcMmaGridFmaBSpec where
  bLoop    : TargetLoopHdr
  c0Expr   : TargetExpr
  c1Expr   : TargetExpr
  vb0Expr  : TargetExpr
  vb1Expr  : TargetExpr
  fmaMLoop : TargetLoopHdr
  fmaNLoop : TargetLoopHdr
  accArray : String
  fmas     : List (TargetExpr × TargetExpr × TargetExpr × TargetExpr)
  deriving Repr

/-- Exact parsed `KTcMmaGrid` CUDA `sm_80+` PTX branch (`ldmatrix` / pack + `mma.sync`).
    Every executable statement, loop header, address, lane mask, K-selector, conversion,
    and register binding is captured exhaustively (any extra/inserted statement fails closed). -/
structure TargetTcMmaGridPtxSpec where
  useLdmatrix : Bool
  aRegs       : Nat
  bRegs       : Nat
  aLoop       : TargetLoopHdr
  bLoop       : TargetLoopHdr
  mmaOuter    : TargetLoopHdr
  mmaInner    : TargetLoopHdr
  rAExpr      : TargetExpr
  k8AExpr     : TargetExpr
  ldmAFn      : String
  ldmADst     : String
  aLoadBuf    : String
  aLoadIdx    : TargetExpr
  rBExpr      : TargetExpr
  k8BExpr     : TargetExpr
  ldmBFn      : String
  ldmBDst     : String
  bLoadBuf    : String
  bLoadIdx    : TargetExpr
  r0Expr      : TargetExpr
  r1Expr      : TargetExpr
  rbExpr      : TargetExpr
  packAExprs  : List (String × TargetExpr)
  packBExprs  : List (String × TargetExpr)
  fragReuse   : String
  ptxAsm      : String
  accArray    : String
  mmaOuts     : List String
  mmaIns      : List String
  regAArray             : String := ""
  regACopies            : List (String × TargetExpr) := []
  transB                : Bool := false
  ptxArchMin            : Nat := 800
  regAFromF32Acc        : String := ""
  useLdmatrixX4PingPong : Bool := false
  ppPrefetchRB          : TargetExpr := .litI 0
  ppPrefetchK8B         : TargetExpr := .litI 0
  ppPrefetchDst         : String := ""
  ppPrefetchIdx         : TargetExpr := .litI 0
  ppLoop                : TargetLoopHdr := { var := "", start := .litI 0, cmp := "", endE := .litI 0, step := .litI 0 }
  ppCond                : TargetExpr := .litB false
  ppCurExpr             : TargetExpr := .litI 0
  ptxAsm2               : String := ""
  mmaOuts2              : List String := []
  mmaIns2               : List String := []
  ktShift               : Nat := 4
  extraBTargets         : List TargetTcMmaGridPtxBSpec := []
  deriving Repr

/-- Exact parsed `KTcMmaGrid` portable `<sm_80` / ROCm FMA fallback branch.
    Every executable statement, loop header, intermediate index, conversion, SMEM load,
    and FMA update is captured exhaustively (any extra/inserted statement fails closed). -/
structure TargetTcMmaGridFmaSpec where
  kkLoop         : TargetLoopHdr
  kCurExpr       : TargetExpr
  aLoop          : TargetLoopHdr
  r0Expr         : TargetExpr
  r1Expr         : TargetExpr
  va0Expr        : TargetExpr
  va1Expr        : TargetExpr
  bLoop          : TargetLoopHdr
  c0Expr         : TargetExpr
  c1Expr         : TargetExpr
  vb0Expr        : TargetExpr
  vb1Expr        : TargetExpr
  fmaMLoop       : TargetLoopHdr
  fmaNLoop       : TargetLoopHdr
  accArray       : String
  fmas           : List (TargetExpr × TargetExpr × TargetExpr × TargetExpr)
  regAArray      : String := ""
  regASrcLn      : TargetExpr := .litI 0
  regAShfl0      : TargetExpr := .litI 0
  regAShfl1      : TargetExpr := .litI 0
  isInt8         : Bool := false
  regAFromF32Acc : String := ""
  regAKtShift    : Nat := 4
  regABsh        : TargetExpr := .litI 0
  extraBTargets  : List TargetTcMmaGridFmaBSpec := []
  deriving Repr

/-- Complete parsed `KTcMmaGrid` loop specification for independent Lean 4 validation. -/
structure TargetTcMmaGridSpec where
  ksVar     : String
  ksStart   : TargetExpr
  ksCmp     : String
  ksEnd     : TargetExpr
  ksStep    : TargetExpr
  moExpr    : TargetExpr
  noExpr    : TargetExpr
  wmTiles   : Nat
  wnTiles   : Nat
  ptxBranch : Option TargetTcMmaGridPtxSpec
  fmaBranch : TargetTcMmaGridFmaSpec
  deriving Repr

/-- Complete structured statement AST parsed directly from emitted C++/CUDA/ROCm kernel bodies.
    `unknownStmt` is fail-closed: any unrecognized line in emitted target code causes
    `checkTargetBodyMatch` to return `false`! -/
inductive TargetStmt where
  | declScalar    (ty : String) (name : String) (init : Option TargetExpr)
  | declPtr       (ty : String) (isConst : Bool) (name : String) (baseTensor : String) (offsetExpr : TargetExpr)
  | declArray     (ty : String) (name : String) (dims : List Nat) (initVal : Option TargetExpr)
  | declSmem      (name : String) (isDynamic : Bool) (elems : Nat)
  | assign        (lhs rhs : TargetExpr)
  | storeGmem     (tensorName : String) (isAtomic : Bool) (offsetExpr valExpr : TargetExpr)
  | storeSmem     (bufName : String) (idxExpr valExpr : TargetExpr)
  | asyncCopyG2S  (spec : TargetAsyncCopySpec)
  | asyncCommit
  | asyncWait     (waitGroups : Nat)
  | vecLoad       (tensorName : String) (baseOff vecIdx : TargetExpr) (dstVars : List String) (dtype : DType := .f32)
  | vecStore      (tensorName : String) (baseOff vecIdx : TargetExpr) (vals : List TargetExpr) (dtype : DType := .f32)
  | forLoop       (var : String) (startExpr endExpr stepExpr : TargetExpr) (cmpOp : String) (body : List TargetStmt)
  | ifStmt        (cond : TargetExpr) (thenBody elseBody : List TargetStmt)
  | earlyReturn   (cond : TargetExpr)
  | ctaBarrier
  | accum         (op : TargetAccumOp) (dstExpr srcExpr : TargetExpr)
  | warpReduce    (spec : TargetWarpReduceSpec)
  | blockReduce   (blkSize warpSize : Nat) (smemBuf : String) (spec : TargetBlockReduceSpec)
  | tcMmaLoop     (spec : TargetTcMmaSpec)
  | tcMmaGridLoop (spec : TargetTcMmaGridSpec)
  | unknownStmt   (snippet : String)
  deriving Repr

structure TargetModule where
  arch                  : TargetArch
  kernelName            : String
  paramNames            : List String
  dimNames              : List String
  abiParams             : List (String × String) := []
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
  body                  : List TargetStmt := []
  deriving Repr

-- Exact count of `__syncthreads()` barriers that `kir.body` must emit on GPU targets
-- (0 on CPU; 1 per `ctaBarrier`, 3 per `blockReduce` including post-broadcast WAR-race barrier).
mutual
def expectedTargetBarriersStmt (isGpu : Bool) : KStmt → Nat
  | .ctaBarrier => if isGpu then 1 else 0
  | .blockReduce _ _ _ _ _ _ _ => if isGpu then 3 else 0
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
  | .letExpr _ binds res => kLetBindsUsesCheckedIdiv binds || kExprUsesCheckedIdiv res
  | .loadGmem _ off _ _ _ => kExprUsesCheckedIdiv off
  | .loadGmemRaw _ off _ _ _ => kExprUsesCheckedIdiv off
  | .loadSmem _ sl idx _ _ =>
    (match sl with | some s => kExprUsesCheckedIdiv s | none => false) || kExprUsesCheckedIdiv idx
  | .safeIdx _ e bd => kExprUsesCheckedIdiv e || kExprUsesCheckedIdiv bd
  | .rand _ sd sm sp bd =>
    kExprUsesCheckedIdiv sd || kExprUsesCheckedIdiv sm || kExprUsesCheckedIdiv sp ||
    (match bd with | some b => kExprUsesCheckedIdiv b | none => false)
  | .popOp _ _ ln ag =>
    kExprUsesCheckedIdiv ln || (match ag with | some a => kExprUsesCheckedIdiv a | none => false)
  | .oracleCall _ _ off vl _ => kExprUsesCheckedIdiv off || kExprUsesCheckedIdiv vl
  | .arrayRef _ idxs => kExprListUsesCheckedIdiv idxs
  | _ => false

def kLetBindsUsesCheckedIdiv : List (String × DType × KExpr) → Bool
  | [] => false
  | (_, _, rhs) :: rest => kExprUsesCheckedIdiv rhs || kLetBindsUsesCheckedIdiv rest

def kExprListUsesCheckedIdiv : List KExpr → Bool
  | [] => false
  | e :: es => kExprUsesCheckedIdiv e || kExprListUsesCheckedIdiv es
end

mutual
def kStmtUsesCheckedIdiv : KStmt → Bool
  | .declScalar _ _ (some init) => kExprUsesCheckedIdiv init
  | .declPtr _ _ off _ _ => kExprUsesCheckedIdiv off
  | .declArray _ _ _ (some init) => kExprUsesCheckedIdiv init
  | .assign l r => kExprUsesCheckedIdiv l || kExprUsesCheckedIdiv r
  | .earlyReturn c _ => kExprUsesCheckedIdiv c
  | .ifStmt c _ tb eb =>
    kExprUsesCheckedIdiv c || kStmtsUsesCheckedIdiv tb || kStmtsUsesCheckedIdiv eb
  | .loop _ s e st body _ _ _ _ _ =>
    kExprUsesCheckedIdiv s || kExprUsesCheckedIdiv e || kExprUsesCheckedIdiv st ||
    kStmtsUsesCheckedIdiv body
  | .storeGmem _ off val _ _ _ _ => kExprUsesCheckedIdiv off || kExprUsesCheckedIdiv val
  | .storeGmemPtr _ off val _ _ _ _ => kExprUsesCheckedIdiv off || kExprUsesCheckedIdiv val
  | .storeSmem _ sl idx val _ _ _ _ =>
    (match sl with | some s => kExprUsesCheckedIdiv s | none => false) ||
    kExprUsesCheckedIdiv idx || kExprUsesCheckedIdiv val
  | .asyncCopyG2S _ sl r vc _ goff rv cb cbd _ _ _ _ _ _ _ _ _ =>
    (match sl with | some s => kExprUsesCheckedIdiv s | none => false) ||
    kExprUsesCheckedIdiv r || kExprUsesCheckedIdiv vc || kExprUsesCheckedIdiv goff ||
    kExprUsesCheckedIdiv rv || kExprUsesCheckedIdiv cb || kExprUsesCheckedIdiv cbd
  | .asyncCommit | .asyncWait _ => false
  | .monoidCombine _ _ srcs _ => kExprListUsesCheckedIdiv srcs
  | .vecStorePack _ _ _ _ vals _ _ _ => kExprListUsesCheckedIdiv vals
  | .avx2DotAccum _ _ lo _ ro _ _ _ _ => kExprUsesCheckedIdiv lo || kExprUsesCheckedIdiv ro
  | _ => false

def kStmtsUsesCheckedIdiv : List KStmt → Bool
  | [] => false
  | s :: rest => kStmtUsesCheckedIdiv s || kStmtsUsesCheckedIdiv rest
end

def expectedStoreValTarget (isGpu : Bool) (ss : List (String × Nat))
    (isAlg : Bool) (usesCheckedIdiv : Bool) (dt : DType) (val : KExpr) : TargetExpr :=
  let vRaw := kExprToTargetExpr isGpu ss val
  if isAlg then vRaw
  else
    let vBase :=
      if usesCheckedIdiv && (dt == .f32 || dt == .f16 || dt == .bf16 || dt == .f8e4m3 || dt == .f8e5m2) then
        .binop "fault_or" (.cast "f32" vRaw) (.var "__bean_fault")
      else vRaw
    match dt with
    | .bf16   => .cast "to_bf16" vBase
    | .f16    => .cast "to_f16" vBase
    | .f8e4m3 => .cast "to_f8e4m3" (if usesCheckedIdiv then vBase else .cast "f32" vBase)
    | .f8e5m2 => .cast "to_f8e5m2" (if usesCheckedIdiv then vBase else .cast "f32" vBase)
    | .i8     => .cast "i8" (.cast "to_i8_i32" (.cast "f32" vBase))
    | .u8     => .cast "u8" (.cast "to_u8_i32" (.cast "f32" vBase))
    | .i4x2   => .cast "u8" (.binop "&" (.cast "i32" vBase) (.litI 255))
    | _       => vBase

-- Collect hoisted pointer-to-base-tensor bindings (`_Oh_1 -> O`) across `kir.body`.
mutual
def collectPtrBaseStmt : KStmt → List (String × String)
  | .declPtr nm base _ _ _ => [(nm, base)]
  | .loop _ _ _ _ body _ _ _ _ _ => collectPtrBaseStmts body
  | .ifStmt _ _ tb eb => collectPtrBaseStmts tb ++ collectPtrBaseStmts eb
  | _ => []

def collectPtrBaseStmts : List KStmt → List (String × String)
  | [] => []
  | s :: rest => collectPtrBaseStmt s ++ collectPtrBaseStmts rest
end

-- Collect every expected output store `(tensorName, isAtomic, offsetExpr, valExpr)` directly
-- from executable `kir.body` (including exact output dtype conversion `to_bf16`/`to_f16` AND
-- checked integer-division fault guard `bean_fault_or(val, __bean_fault)`!).
mutual
def collectKIROutputStoresStmt (kir : KProgram) (isGpu : Bool) (ss : List (String × Nat))
    (ptrs : List (String × String)) (isAlg usesCheckedIdiv : Bool) : KStmt → List TargetStoreFact
  | .storeGmem tn off val dt isAt _ _ =>
    let effTn := (lookupAssoc ptrs tn).getD tn
    if kir.isOutput effTn then
      [{ tensorName := effTn, isAtomic := isAt,
         offsetExpr := kExprToTargetExpr isGpu ss off,
         valExpr := expectedStoreValTarget isGpu ss isAlg usesCheckedIdiv dt val }]
    else []
  | .storeGmemPtr tn off val dt isAt _ _ =>
    let effTn := (lookupAssoc ptrs tn).getD tn
    if kir.isOutput effTn then
      [{ tensorName := effTn, isAtomic := isAt,
         offsetExpr := .cast "u32" (kExprToTargetExpr isGpu ss off),
         valExpr := expectedStoreValTarget isGpu ss isAlg usesCheckedIdiv dt val }]
    else []
  | .vecStorePack tn baseOff vecIdx _ vals own dt useI32Off =>
    let effTn := (lookupAssoc ptrs tn).getD tn
    if kir.isOutput effTn then
      let isAt := match own with | some o => o.isAtomic | none => false
      let baseT :=
        if useI32Off then .cast "u32" (kExprToTargetExpr isGpu ss baseOff)
        else kExprToTargetExpr isGpu ss baseOff
      let offT := TargetExpr.binop "+" baseT (kExprToTargetExpr isGpu ss vecIdx)
      let wrapLane (v : KExpr) : TargetExpr :=
        let vt := kExprToTargetExpr isGpu ss v
        match dt with
        | .bf16   => .cast "to_bf16" vt
        | .f16    => .cast "to_f16" vt
        | .f8e4m3 => .cast "to_f8e4m3" (.cast "f32" vt)
        | .f8e5m2 => .cast "to_f8e5m2" (.cast "f32" vt)
        | .i8     => .cast "to_i8" (.cast "f32" vt)
        | .u8     => .cast "to_u8" (.cast "f32" vt)
        | _       => vt
      vals.map fun v =>
        { tensorName := effTn, isAtomic := isAt,
          offsetExpr := offT,
          valExpr := wrapLane v }
    else []
  | .loop _ _ _ _ body _ _ _ _ _ => collectKIROutputStoresStmts kir isGpu ss ptrs isAlg usesCheckedIdiv body
  | .ifStmt _ _ tb eb =>
    collectKIROutputStoresStmts kir isGpu ss ptrs isAlg usesCheckedIdiv tb ++
    collectKIROutputStoresStmts kir isGpu ss ptrs isAlg usesCheckedIdiv eb
  | _ => []

def collectKIROutputStoresStmts (kir : KProgram) (isGpu : Bool) (ss : List (String × Nat))
    (ptrs : List (String × String)) (isAlg usesCheckedIdiv : Bool) : List KStmt → List TargetStoreFact
  | [] => []
  | s :: rest =>
    collectKIROutputStoresStmt kir isGpu ss ptrs isAlg usesCheckedIdiv s ++
    collectKIROutputStoresStmts kir isGpu ss ptrs isAlg usesCheckedIdiv rest
end

mutual
def kExprHasAlgOp : KExpr → Bool
  | .rand _ _ _ _ _ | .popOp _ _ _ _ | .oracleCall _ _ _ _ _ => true
  | .unop _ a _ => kExprHasAlgOp a
  | .binop _ l r _ => kExprHasAlgOp l || kExprHasAlgOp r
  | .fma a b c _ => kExprHasAlgOp a || kExprHasAlgOp b || kExprHasAlgOp c
  | .select c t f => kExprHasAlgOp c || kExprHasAlgOp t || kExprHasAlgOp f
  | .letExpr _ bs r => kBindsHasAlgOp bs || kExprHasAlgOp r
  | .loadGmem _ o _ _ _ => kExprHasAlgOp o
  | .loadGmemRaw _ o _ _ _ => kExprHasAlgOp o
  | .safeIdx _ e b => kExprHasAlgOp e || kExprHasAlgOp b
  | _ => false

def kBindsHasAlgOp : List (String × DType × KExpr) → Bool
  | [] => false
  | (_, _, e) :: rest => kExprHasAlgOp e || kBindsHasAlgOp rest

def kStmtHasAlgOp : KStmt → Bool
  | .declScalar _ _ (some e) => kExprHasAlgOp e
  | .assign _ e => kExprHasAlgOp e
  | .storeGmem _ o v _ _ _ _ => kExprHasAlgOp o || kExprHasAlgOp v
  | .ifStmt c _ tb eb => kExprHasAlgOp c || kStmtsHasAlgOp tb || kStmtsHasAlgOp eb
  | .loop _ s e st b _ _ _ _ _ => kExprHasAlgOp s || kExprHasAlgOp e || kExprHasAlgOp st || kStmtsHasAlgOp b
  | _ => false

def kStmtsHasAlgOp : List KStmt → Bool
  | [] => false
  | s :: rest => kStmtHasAlgOp s || kStmtsHasAlgOp rest
end

def kirIsAlg (kir : KProgram) : Bool :=
  !kir.states.isEmpty || kStmtsHasAlgOp kir.body

def collectKIROutputStores (kir : KProgram) : List TargetStoreFact :=
  let isGpu := match kir.launch.target with | .cpu => false | _ => true
  let ss := collectSmemStrides kir.body
  let ptrs := collectPtrBaseStmts kir.body
  let isAlg := kirIsAlg kir
  let usesCheckedIdiv := kStmtsUsesCheckedIdiv kir.body
  collectKIROutputStoresStmts kir isGpu ss ptrs isAlg usesCheckedIdiv kir.body

def collectMonoidInitAssigns (isGpu : Bool) (ss : List (String × Nat)) :
    List MonoidKind → List KExpr → List (TargetExpr × TargetExpr)
  | .sum :: rest, v :: vs =>
    (kExprToTargetExpr isGpu ss v, .litF ⟨0, 1⟩) :: collectMonoidInitAssigns isGpu ss rest vs
  | .max :: rest, v :: vs =>
    (kExprToTargetExpr isGpu ss v, .litF ⟨-1000000000000000000000000000000, 1⟩) :: collectMonoidInitAssigns isGpu ss rest vs
  | .min :: rest, v :: vs =>
    (kExprToTargetExpr isGpu ss v, .litF ⟨1000000000000000000000000000000, 1⟩) :: collectMonoidInitAssigns isGpu ss rest vs
  | .onlineLSE :: rest, vm :: vl :: vs =>
    (kExprToTargetExpr isGpu ss vm, .litF ⟨-1000000000000000000000000000000, 1⟩) ::
    (kExprToTargetExpr isGpu ss vl, .litF ⟨0, 1⟩) :: collectMonoidInitAssigns isGpu ss rest vs
  | .entropy :: rest, vm :: vl :: vs0 :: vs =>
    (kExprToTargetExpr isGpu ss vm, .litF ⟨-1000000000000000000000000000000, 1⟩) ::
    (kExprToTargetExpr isGpu ss vl, .litF ⟨0, 1⟩) ::
    (kExprToTargetExpr isGpu ss vs0, .litF ⟨0, 1⟩) :: collectMonoidInitAssigns isGpu ss rest vs
  | .welford :: rest, vc :: vm :: vq :: vs =>
    (kExprToTargetExpr isGpu ss vc, .litF ⟨0, 1⟩) ::
    (kExprToTargetExpr isGpu ss vm, .litF ⟨0, 1⟩) ::
    (kExprToTargetExpr isGpu ss vq, .litF ⟨0, 1⟩) :: collectMonoidInitAssigns isGpu ss rest vs
  | .argMin :: rest, vv :: vi :: vs =>
    (kExprToTargetExpr isGpu ss vv, .litF ⟨1000000000000000000000000000000, 1⟩) ::
    (kExprToTargetExpr isGpu ss vi, .litI (-1)) :: collectMonoidInitAssigns isGpu ss rest vs
  | .argMax :: rest, vv :: vi :: vs =>
    (kExprToTargetExpr isGpu ss vv, .litF ⟨-1000000000000000000000000000000, 1⟩) ::
    (kExprToTargetExpr isGpu ss vi, .litI (-1)) :: collectMonoidInitAssigns isGpu ss rest vs
  | _, _ => []

def collectMonoidCombineAccums (isGpu : Bool) (ss : List (String × Nat)) (fm : Bool) :
    List MonoidKind → List KExpr → List KExpr → List TargetAccumFact
  | .sum :: rest, d :: ds, s :: srcs =>
    { op := .addEq, dstExpr := kExprToTargetExpr isGpu ss d, srcExpr := kExprToTargetExpr isGpu ss s }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | .max :: rest, d :: ds, s :: srcs =>
    { op := .maxUpdate, dstExpr := kExprToTargetExpr isGpu ss d, srcExpr := kExprToTargetExpr isGpu ss s }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | .min :: rest, d :: ds, s :: srcs =>
    { op := .minUpdate, dstExpr := kExprToTargetExpr isGpu ss d, srcExpr := kExprToTargetExpr isGpu ss s }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | .onlineLSE :: rest, dm :: dl :: ds, sm :: sl :: srcs =>
    let op := if isGpu && fm then TargetAccumOp.lseCombineFast else TargetAccumOp.lseCombine
    { op := op,
      dstExpr := .binop "," (kExprToTargetExpr isGpu ss dm) (kExprToTargetExpr isGpu ss dl),
      srcExpr := .binop "," (kExprToTargetExpr isGpu ss sm) (kExprToTargetExpr isGpu ss sl) }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | .entropy :: rest, dm :: dl :: ds0 :: ds, sm :: sl :: ss0 :: srcs =>
    { op := .entropyCombine,
      dstExpr := .binop "," (kExprToTargetExpr isGpu ss dm) (.binop "," (kExprToTargetExpr isGpu ss dl) (kExprToTargetExpr isGpu ss ds0)),
      srcExpr := .binop "," (kExprToTargetExpr isGpu ss sm) (.binop "," (kExprToTargetExpr isGpu ss sl) (kExprToTargetExpr isGpu ss ss0)) }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | .welford :: rest, dc :: dm :: dq :: ds, sc :: sm :: sq :: srcs =>
    { op := .welfordCombine,
      dstExpr := .binop "," (kExprToTargetExpr isGpu ss dc) (.binop "," (kExprToTargetExpr isGpu ss dm) (kExprToTargetExpr isGpu ss dq)),
      srcExpr := .binop "," (kExprToTargetExpr isGpu ss sc) (.binop "," (kExprToTargetExpr isGpu ss sm) (kExprToTargetExpr isGpu ss sq)) }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | .argMin :: rest, dv :: di :: ds, sv :: si :: srcs =>
    { op := .argminCombine,
      dstExpr := .binop "," (kExprToTargetExpr isGpu ss dv) (kExprToTargetExpr isGpu ss di),
      srcExpr := .binop "," (kExprToTargetExpr isGpu ss sv) (.cast "i32" (kExprToTargetExpr isGpu ss si)) }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | .argMax :: rest, dv :: di :: ds, sv :: si :: srcs =>
    { op := .argmaxCombine,
      dstExpr := .binop "," (kExprToTargetExpr isGpu ss dv) (kExprToTargetExpr isGpu ss di),
      srcExpr := .binop "," (kExprToTargetExpr isGpu ss sv) (.cast "i32" (kExprToTargetExpr isGpu ss si)) }
      :: collectMonoidCombineAccums isGpu ss fm rest ds srcs
  | _, _, _ => []

-- Collect every expected reduction / monoid-combine / dot-accumulation / accumulator-update
-- directly from executable `kir.body`!
mutual
def collectKIRAccumFactsStmt (isGpu : Bool) (ss : List (String × Nat)) : KStmt → List TargetAccumFact
  | .monoidCombine km dsts srcs fm =>
    collectMonoidCombineAccums isGpu ss fm km.components dsts srcs
  | .avx2DotAccum acc ltn loff rtn roff klen sw ldt rdt =>
    let dop :=
      if ldt == .bf16 && rdt == .bf16 then TargetAccumOp.dotAccumBF16
      else if ldt == .f16 && rdt == .f16 then TargetAccumOp.dotAccumF16
      else if ldt == .f8e4m3 && rdt == .f8e4m3 then TargetAccumOp.dotAccumF8E4M3
      else if ldt == .f8e5m2 && rdt == .f8e5m2 then TargetAccumOp.dotAccumF8E5M2
      else if ldt == .f8e4m3 && rdt == .f8e5m2 then TargetAccumOp.dotAccumF8E4M3F8E5M2
      else if ldt == .f8e5m2 && rdt == .f8e4m3 then TargetAccumOp.dotAccumF8E5M2F8E4M3
      else if ldt == .i8 && rdt == .i8 then TargetAccumOp.dotAccumI8
      else TargetAccumOp.dotAccum
    let kTail :=
      if dop == TargetAccumOp.dotAccum then
        TargetExpr.binop "," (kExprToTargetExpr isGpu ss klen) (.litI (Int.ofNat sw))
      else
        kExprToTargetExpr isGpu ss klen
    [{ op := dop,
       dstExpr := kExprToTargetExpr isGpu ss acc,
       srcExpr := .binop "," (.index ltn (kExprToTargetExpr isGpu ss loff))
                             (.binop "," (.index rtn (kExprToTargetExpr isGpu ss roff)) kTail) }]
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
  | .assign lhs (.binop "max" a b _) =>
    if isGpu && kExprEq lhs a then
      [{ op := .maxUpdate,
         dstExpr := kExprToTargetExpr isGpu ss lhs,
         srcExpr := kExprToTargetExpr isGpu ss b }]
    else []
  | .assign lhs (.binop "min" a b _) =>
    if isGpu && kExprEq lhs a then
      [{ op := .minUpdate,
         dstExpr := kExprToTargetExpr isGpu ss lhs,
         srcExpr := kExprToTargetExpr isGpu ss b }]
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

mutual
def targetExprHasUnknown : TargetExpr → Bool
  | .unknown => true
  | .index _ i => targetExprHasUnknown i
  | .index2 _ i j => targetExprHasUnknown i || targetExprHasUnknown j
  | .cast _ a => targetExprHasUnknown a
  | .unop _ a => targetExprHasUnknown a
  | .binop _ l r => targetExprHasUnknown l || targetExprHasUnknown r
  | .fma a b c => targetExprHasUnknown a || targetExprHasUnknown b || targetExprHasUnknown c
  | .select c t f => targetExprHasUnknown c || targetExprHasUnknown t || targetExprHasUnknown f
  | .letExpr _ bs r => targetBindsHasUnknown bs || targetExprHasUnknown r
  | .call _ args => targetExprListHasUnknown args
  | _ => false

def targetBindsHasUnknown : List (String × String × TargetExpr) → Bool
  | [] => false
  | (_, _, e) :: rest => targetExprHasUnknown e || targetBindsHasUnknown rest

def targetExprListHasUnknown : List TargetExpr → Bool
  | [] => false
  | e :: rest => targetExprHasUnknown e || targetExprListHasUnknown rest
end

-- Collect every initialized float `KDeclScalar` whose RHS is a pure `TargetExpr` (excluding
-- algorithmic runtime calls handled in `checkTargetBodyMatch`).
mutual
def collectKIRFloatDeclsStmt (isGpu : Bool) (ss : List (String × Nat)) : KStmt → List (String × TargetExpr)
  | .declScalar nm .f32 (some init) =>
    match init with
    | .rand _ _ _ _ _ | .popOp _ _ _ _ | .oracleCall _ _ _ _ _ => []
    | _ =>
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

/-! ### 3. Lockstep Structured Control-Flow & Statement-Body Validator -/

def matchTargetAssignPrefix :
    List (TargetExpr × TargetExpr) → List TargetStmt → Option (List TargetStmt)
  | [], ts => some ts
  | (el, er) :: rest, .assign tl tr :: tsRest =>
    if targetExprEq el tl && targetExprEq er tr then
      matchTargetAssignPrefix rest tsRest
    else none
  | _, _ => none

def matchTargetAccumPrefix :
    List TargetAccumFact → List TargetStmt → Option (List TargetStmt)
  | [], ts => some ts
  | ka :: rest, .accum op td ts :: tsRest =>
    if (ka.op == op) && targetExprEq ka.dstExpr td && targetExprEq ka.srcExpr ts then
      matchTargetAccumPrefix rest tsRest
    else none
  | _, _ => none

def kStoreSmemIdxTarget (isGpu : Bool) (ss : List (String × Nat))
    (buf : String) (slotOpt : Option KExpr) (idx : KExpr) (swzOpt : Option KSwizzle) : TargetExpr :=
  let idxT := kExprToTargetExpr isGpu ss idx
  let idxSwz := match swzOpt with
    | some swz =>
      if swz.B > 0 then
        let mask := (2 ^ swz.B - 1) * (2 ^ swz.M)
        .binop "^" idxT (.binop "&" (.binop ">>" idxT (.litI (Int.ofNat swz.S))) (.litI (Int.ofNat mask)))
      else idxT
    | none => idxT
  match slotOpt with
  | some sl =>
    let stride := lookupSmemStride ss buf
    .binop "+" (.binop "*" (kExprToTargetExpr isGpu ss sl) (.litI (Int.ofNat stride))) idxSwz
  | none => idxSwz

def natLog2Exact : Nat → Nat
  | 2  => 1
  | 4  => 2
  | 8  => 3
  | 16 => 4
  | 32 => 5
  | 64 => 6
  | _  => 0

def expectedReduceOp (fm : Bool) : MonoidKind → TargetReduceOp
  | .sum       => .sum
  | .max       => .max
  | .min       => .min
  | .onlineLSE => .onlineLSE fm
  | .entropy   => .entropy
  | .welford   => .welford
  | .argMin    => .argMin
  | .argMax    => .argMax
  | _          => .unknown

def checkSmemRefListEq : List (String × TargetExpr) → List (String × TargetExpr) → Bool
  | [], [] => true
  | (s1, e1) :: r1, (s2, e2) :: r2 =>
    (s1 == s2) && targetExprEq e1 e2 && checkSmemRefListEq r1 r2
  | _, _ => false

def checkSmemStoreListEq :
    List (String × TargetExpr × TargetExpr) → List (String × TargetExpr × TargetExpr) → Bool
  | [], [] => true
  | (s1, i1, v1) :: r1, (s2, i2, v2) :: r2 =>
    (s1 == s2) && targetExprEq i1 i2 && targetExprEq v1 v2 && checkSmemStoreListEq r1 r2
  | _, _ => false

def checkBroadcastListEq :
    List (TargetExpr × String × TargetExpr) → List (TargetExpr × String × TargetExpr) → Bool
  | [], [] => true
  | (v1, s1, i1) :: r1, (v2, s2, i2) :: r2 =>
    targetExprEq v1 v2 && (s1 == s2) && targetExprEq i1 i2 && checkBroadcastListEq r1 r2
  | _, _ => false

def checkWarpReduceSpec (isGpu : Bool) (ss : List (String × Nat))
    (km : KMonoid) (vars : List KExpr) (fm : Bool) (ws : Nat) (subW : Nat := 0)
    (spec : TargetWarpReduceSpec) : Bool :=
  let expectedVars := vars.map (kExprToTargetExpr isGpu ss)
  let expectedOps := km.components.map (expectedReduceOp fm)
  let redW := if subW > 0 then subW else ws
  let subWOk := subW == 0 || ((subW == 4 || subW == 8 || subW == 16 || subW == 32) && subW ≤ ws && ws % subW == 0)
  subWOk &&
  (redW > 0) && (redW % 2 == 0) &&
  (spec.halfWarp == redW / 2) &&
  (spec.cmpOp == ">") &&
  (spec.shiftAmt == 1) &&
  !expectedOps.isEmpty &&
  !(expectedOps.any (· == .unknown)) &&
  (spec.ops == expectedOps) &&
  targetExprListEq expectedVars spec.stateExprs &&
  targetExprListEq expectedVars spec.shflArgs &&
  (spec.shflOffs.length == expectedVars.length) &&
  spec.shflOffs.all (fun e => targetExprEq (.var "__off") e)

def expectedLeaderStores (sm : String) (blk log2ws : Nat) (idx : Nat) :
    List TargetExpr → List (String × TargetExpr × TargetExpr)
  | [] => []
  | sv :: rest =>
    let smIdx := TargetExpr.binop "+" (.litI (Int.ofNat (idx * blk)))
                   (.binop ">>" (.var "tid") (.litI (Int.ofNat log2ws)))
    (sm, smIdx, sv) :: expectedLeaderStores sm blk log2ws (idx + 1) rest

def expectedTreeInitStores (sm : String) (blk : Nat) (idx : Nat) :
    List TargetExpr → List (String × TargetExpr × TargetExpr)
  | [] => []
  | sv :: rest =>
    let smIdx := TargetExpr.binop "+" (.litI (Int.ofNat (idx * blk))) (.var "tid")
    (sm, smIdx, sv) :: expectedTreeInitStores sm blk (idx + 1) rest

def expectedBroadcasts (sm : String) (blk : Nat) (idx : Nat) :
    List TargetExpr → List (TargetExpr × String × TargetExpr)
  | [] => []
  | sv :: rest =>
    (sv, sm, .litI (Int.ofNat (idx * blk))) :: expectedBroadcasts sm blk (idx + 1) rest

def expectedMergeClauses (sm : String) (blk warps : Nat) (fm : Bool) (pos : Nat) :
    List MonoidKind → Option (List TargetMergeClause)
  | [] => some []
  | .sum :: rest =>
    match expectedMergeClauses sm blk warps fm (pos + 1) rest with
    | none => none
    | some tl =>
      some ({
        op := .sum,
        initVals := [.litF ⟨0, 1⟩],
        loopVar := "__w",
        loopStart := .litI 0,
        loopCmp := "<",
        loopEnd := .litI (Int.ofNat warps),
        loopStep := .litI 1,
        readSmem := [(sm, .binop "+" (.litI (Int.ofNat (pos * blk))) (.var "__w"))],
        writeSmem := [(sm, .litI (Int.ofNat (pos * blk)))]
      } :: tl)
  | .max :: rest =>
    match expectedMergeClauses sm blk warps fm (pos + 1) rest with
    | none => none
    | some tl =>
      some ({
        op := .max,
        initVals := [.litF ⟨-1000000000000000000000000000000, 1⟩],
        loopVar := "__w",
        loopStart := .litI 0,
        loopCmp := "<",
        loopEnd := .litI (Int.ofNat warps),
        loopStep := .litI 1,
        readSmem := [(sm, .binop "+" (.litI (Int.ofNat (pos * blk))) (.var "__w"))],
        writeSmem := [(sm, .litI (Int.ofNat (pos * blk)))]
      } :: tl)
  | .min :: rest =>
    match expectedMergeClauses sm blk warps fm (pos + 1) rest with
    | none => none
    | some tl =>
      some ({
        op := .min,
        initVals := [.litF ⟨1000000000000000000000000000000, 1⟩],
        loopVar := "__w",
        loopStart := .litI 0,
        loopCmp := "<",
        loopEnd := .litI (Int.ofNat warps),
        loopStep := .litI 1,
        readSmem := [(sm, .binop "+" (.litI (Int.ofNat (pos * blk))) (.var "__w"))],
        writeSmem := [(sm, .litI (Int.ofNat (pos * blk)))]
      } :: tl)
  | .onlineLSE :: rest =>
    match expectedMergeClauses sm blk warps fm (pos + 2) rest with
    | none => none
    | some tl =>
      some ({
        op := .onlineLSE fm,
        initVals := [.litF ⟨-1000000000000000000000000000000, 1⟩, .litF ⟨0, 1⟩],
        loopVar := "__w",
        loopStart := .litI 0,
        loopCmp := "<",
        loopEnd := .litI (Int.ofNat warps),
        loopStep := .litI 1,
        readSmem := [
          (sm, .binop "+" (.litI (Int.ofNat (pos * blk))) (.var "__w")),
          (sm, .binop "+" (.litI (Int.ofNat ((pos + 1) * blk))) (.var "__w"))
        ],
        writeSmem := [
          (sm, .litI (Int.ofNat (pos * blk))),
          (sm, .litI (Int.ofNat ((pos + 1) * blk)))
        ]
      } :: tl)
  | _ :: _ => none

def checkMergeClauseEq (e a : TargetMergeClause) : Bool :=
  (e.op == a.op) &&
  targetExprListEq e.initVals a.initVals &&
  (e.loopVar == a.loopVar) &&
  targetExprEq e.loopStart a.loopStart &&
  (e.loopCmp == a.loopCmp) &&
  targetExprEq e.loopEnd a.loopEnd &&
  targetExprEq e.loopStep a.loopStep &&
  checkSmemRefListEq e.readSmem a.readSmem &&
  checkSmemRefListEq e.writeSmem a.writeSmem

def checkMergeClausesEq : List TargetMergeClause → List TargetMergeClause → Bool
  | [], [] => true
  | e :: r1, a :: r2 => checkMergeClauseEq e a && checkMergeClausesEq r1 r2
  | _, _ => false

def expectedTreeClauses (sm : String) (blk : Nat) (fm : Bool) (pos : Nat) :
    List MonoidKind → Option (List TargetTreeClause)
  | [] => some []
  | .sum :: rest =>
    match expectedTreeClauses sm blk fm (pos + 1) rest with
    | none => none
    | some tl =>
      let dst := TargetExpr.binop "+" (.litI (Int.ofNat (pos * blk))) (.var "tid")
      let src := TargetExpr.binop "+" dst (.var "__s")
      some ({ op := .sum, dstSmem := [(sm, dst)], srcSmem := [(sm, src)] } :: tl)
  | .max :: rest =>
    match expectedTreeClauses sm blk fm (pos + 1) rest with
    | none => none
    | some tl =>
      let dst := TargetExpr.binop "+" (.litI (Int.ofNat (pos * blk))) (.var "tid")
      let src := TargetExpr.binop "+" dst (.var "__s")
      some ({ op := .max, dstSmem := [(sm, dst)], srcSmem := [(sm, src)] } :: tl)
  | .min :: rest =>
    match expectedTreeClauses sm blk fm (pos + 1) rest with
    | none => none
    | some tl =>
      let dst := TargetExpr.binop "+" (.litI (Int.ofNat (pos * blk))) (.var "tid")
      let src := TargetExpr.binop "+" dst (.var "__s")
      some ({ op := .min, dstSmem := [(sm, dst)], srcSmem := [(sm, src)] } :: tl)
  | .onlineLSE :: rest =>
    match expectedTreeClauses sm blk fm (pos + 2) rest with
    | none => none
    | some tl =>
      let dst0 := TargetExpr.binop "+" (.litI (Int.ofNat (pos * blk))) (.var "tid")
      let dst1 := TargetExpr.binop "+" (.litI (Int.ofNat ((pos + 1) * blk))) (.var "tid")
      let src0 := TargetExpr.binop "+" dst0 (.var "__s")
      let src1 := TargetExpr.binop "+" dst1 (.var "__s")
      some ({
        op := .onlineLSE fm,
        dstSmem := [(sm, dst0), (sm, dst1)],
        srcSmem := [(sm, src0), (sm, src1)]
      } :: tl)
  | _ :: _ => none

def checkTreeClauseEq (e a : TargetTreeClause) : Bool :=
  (e.op == a.op) &&
  checkSmemRefListEq e.dstSmem a.dstSmem &&
  checkSmemRefListEq e.srcSmem a.srcSmem

def checkTreeClausesEq : List TargetTreeClause → List TargetTreeClause → Bool
  | [], [] => true
  | e :: r1, a :: r2 => checkTreeClauseEq e a && checkTreeClausesEq r1 r2
  | _, _ => false

def checkBlockReduceSpec (isGpu : Bool) (ss : List (String × Nat))
    (km : KMonoid) (vars : List KExpr) (sm : String) (blk : Nat)
    (mode : String) (fm : Bool) (ws : Nat) (spec : TargetBlockReduceSpec) : Bool :=
  let expectedVars := vars.map (kExprToTargetExpr isGpu ss)
  let expBcasts := expectedBroadcasts sm blk 0 expectedVars
  if mode == "warp_shfl" then
    match spec with
    | .warpShfl wSpec lMask lStores hb1 mClauses hb2 bcasts hb3 =>
      let log2ws := natLog2Exact ws
      if ws == 0 || blk % ws != 0 || log2ws == 0 then false else
      let warps := blk / ws
      match expectedMergeClauses sm blk warps fm 0 km.components with
      | none => false
      | some expMerge =>
        !expMerge.isEmpty &&
        checkWarpReduceSpec isGpu ss km vars fm ws 0 wSpec &&
        (lMask == ws - 1) &&
        checkSmemStoreListEq (expectedLeaderStores sm blk log2ws 0 expectedVars) lStores &&
        hb1 &&
        checkMergeClausesEq expMerge mClauses &&
        hb2 &&
        checkBroadcastListEq expBcasts bcasts &&
        hb3
    | _ => false
  else if mode == "smem_tree" then
    match spec with
    | .smemTree iStores hb1 tInit tCmp tShift tGuard tClauses thb bcasts hpb =>
      if blk == 0 || blk % 2 != 0 then false else
      match expectedTreeClauses sm blk fm 0 km.components with
      | none => false
      | some expTree =>
        !expTree.isEmpty &&
        checkSmemStoreListEq (expectedTreeInitStores sm blk 0 expectedVars) iStores &&
        hb1 &&
        (tInit == blk / 2) &&
        (tCmp == ">") &&
        (tShift == 1) &&
        targetExprEq (.binop "<" (.var "tid") (.var "__s")) tGuard &&
        checkTreeClausesEq expTree tClauses &&
        thb &&
        checkBroadcastListEq expBcasts bcasts &&
        hpb
    | _ => false
  else
    false

def checkTcPackBindEq (e a : TargetTcPackBind) : Bool :=
  (e.dstVar == a.dstVar) &&
  (e.dtype == a.dtype) &&
  (e.smem0 == a.smem0) &&
  targetExprEq e.idx0 a.idx0 &&
  (e.smem1 == a.smem1) &&
  targetExprEq e.idx1 a.idx1

def checkTcPackBindListEq : List TargetTcPackBind → List TargetTcPackBind → Bool
  | [], [] => true
  | e :: r1, a :: r2 => checkTcPackBindEq e a && checkTcPackBindListEq r1 r2
  | _, _ => false

def checkTcLoadListEq :
    List (String × String × TargetExpr) → List (String × String × TargetExpr) → Bool
  | [], [] => true
  | (d1, s1, i1) :: r1, (d2, s2, i2) :: r2 =>
    (d1 == d2) && (s1 == s2) && targetExprEq i1 i2 && checkTcLoadListEq r1 r2
  | _, _ => false

def checkTcFmaListEq :
    List (String × TargetExpr × TargetExpr × TargetExpr) →
    List (String × TargetExpr × TargetExpr × TargetExpr) → Bool
  | [], [] => true
  | (d1, a1, b1, c1) :: r1, (d2, a2, b2, c2) :: r2 =>
    (d1 == d2) && targetExprEq a1 a2 && targetExprEq b1 b2 && targetExprEq c1 c2 &&
    checkTcFmaListEq r1 r2
  | _, _ => false

def expectedTcPackIdx (bkI rowE : TargetExpr) (kOff : Int) : TargetExpr :=
  let base := TargetExpr.binop "+"
    (.binop "+" (.binop "*" rowE bkI) (.var "__ks"))
    (.binop "*" (.litI 2) (.var "mt"))
  if kOff == 0 then base else .binop "+" base (.litI kOff)

def expectedTcFmaIdx (bkI rowE : TargetExpr) : TargetExpr :=
  .binop "+" (.binop "+" (.binop "*" rowE bkI) (.var "__ks")) (.var "__kk")

def checkTcMmaSpec (arch : TargetArch) (ss : List (String × Nat))
    (accs : List String) (sa sb : String) (dt : DType) (bk : Nat)
    (warpMOff warpNOff : KExpr) (spec : TargetTcMmaSpec) : Bool :=
  match accs with
  | [d0, d1, d2, d3] =>
    if !(dt == .bf16 || dt == .f16) || bk == 0 || bk % 16 != 0 then false else
    let moT := kExprToTargetExpr true ss warpMOff
    let noT := kExprToTargetExpr true ss warpNOff
    let bkI := TargetExpr.litI (Int.ofNat bk)
    let outerOk :=
      (spec.ksVar == "__ks") &&
      targetExprEq (.litI 0) spec.ksStart &&
      (spec.ksCmp == "<") &&
      targetExprEq bkI spec.ksEnd &&
      targetExprEq (.litI 16) spec.ksStep
    -- PTX `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)` branch (required on CUDA, forbidden on ROCm)
    let ptxOk := match arch, spec.ptxBranch with
      | .cuda, some pb =>
        let rowA0 := TargetExpr.binop "+" (.var "__mo") (.var "mg")
        let rowA1 := TargetExpr.binop "+" rowA0 (.litI 8)
        let rowB  := TargetExpr.binop "+" (.var "__no") (.var "mg")
        let expPacks : List TargetTcPackBind := [
          { dstVar := "__a0", dtype := dt, smem0 := sa, idx0 := expectedTcPackIdx bkI rowA0 0, smem1 := sa, idx1 := expectedTcPackIdx bkI rowA0 1 },
          { dstVar := "__a1", dtype := dt, smem0 := sa, idx0 := expectedTcPackIdx bkI rowA1 0, smem1 := sa, idx1 := expectedTcPackIdx bkI rowA1 1 },
          { dstVar := "__a2", dtype := dt, smem0 := sa, idx0 := expectedTcPackIdx bkI rowA0 8, smem1 := sa, idx1 := expectedTcPackIdx bkI rowA0 9 },
          { dstVar := "__a3", dtype := dt, smem0 := sa, idx0 := expectedTcPackIdx bkI rowA1 8, smem1 := sa, idx1 := expectedTcPackIdx bkI rowA1 9 },
          { dstVar := "__b0", dtype := dt, smem0 := sb, idx0 := expectedTcPackIdx bkI rowB  0, smem1 := sb, idx1 := expectedTcPackIdx bkI rowB  1 },
          { dstVar := "__b1", dtype := dt, smem0 := sb, idx0 := expectedTcPackIdx bkI rowB  8, smem1 := sb, idx1 := expectedTcPackIdx bkI rowB  9 }
        ]
        let ptxDt := match dt with | .bf16 => "bf16" | _ => "f16"
        let expAsm := "mma.sync.aligned.m16n8k16.row.col.f32." ++ ptxDt ++ "." ++ ptxDt ++ ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        let expOuts := [("+f", d0), ("+f", d1), ("+f", d2), ("+f", d3)]
        let expIns  := [("r", "__a0"), ("r", "__a1"), ("r", "__a2"), ("r", "__a3"), ("r", "__b0"), ("r", "__b1")]
        (pb.archGuard == "defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)") &&
        targetExprEq moT pb.moExpr &&
        targetExprEq noT pb.noExpr &&
        checkTcPackBindListEq expPacks pb.packs &&
        (pb.ptxAsm == expAsm) &&
        (pb.outOps == expOuts) &&
        (pb.inOps == expIns)
      | .rocm, none => true
      | _, _ => false
    -- Portable FMA contraction branch (`#else` on CUDA, main body on ROCm)
    let fb := spec.fmaBranch
    let rowFmaA0 := TargetExpr.binop "+" (.var "__mo") (.var "mg")
    let rowFmaA1 := TargetExpr.binop "+" rowFmaA0 (.litI 8)
    let rowFmaB0 := TargetExpr.binop "+" (.var "__no") (.binop "*" (.litI 2) (.var "mt"))
    let rowFmaB1 := TargetExpr.binop "+" rowFmaB0 (.litI 1)
    let expLoads : List (String × String × TargetExpr) := [
      ("__va0", sa, expectedTcFmaIdx bkI rowFmaA0),
      ("__va1", sa, expectedTcFmaIdx bkI rowFmaA1),
      ("__vb0", sb, expectedTcFmaIdx bkI rowFmaB0),
      ("__vb1", sb, expectedTcFmaIdx bkI rowFmaB1)
    ]
    let expFmas : List (String × TargetExpr × TargetExpr × TargetExpr) := [
      (d0, .var "__va0", .var "__vb0", .var d0),
      (d1, .var "__va0", .var "__vb1", .var d1),
      (d2, .var "__va1", .var "__vb0", .var d2),
      (d3, .var "__va1", .var "__vb1", .var d3)
    ]
    let fmaOk :=
      targetExprEq moT fb.moExpr &&
      targetExprEq noT fb.noExpr &&
      (fb.kkVar == "__kk") &&
      targetExprEq (.litI 0) fb.kkStart &&
      (fb.kkCmp == "<") &&
      targetExprEq (.litI 16) fb.kkEnd &&
      targetExprEq (.litI 1) fb.kkStep &&
      checkTcLoadListEq expLoads fb.loads &&
      checkTcFmaListEq expFmas fb.fmas
    outerOk && ptxOk && fmaOk
  | _ => false

/-- Lockstep structural & semantic matcher between executable `KStmt` list and parsed
    emitted `TargetStmt` list!
    Every single loop (`var`, `start`, `cmpOp == "<"`, `end_`, **`step`**), branch (`cond`,
    `thenBody`, `elseBody`), `earlyReturn`, scalar/array/SMEM declaration (including dynamic
    SMEM byte offsets), assignment, store, vector load/store dtype, monoid init/combine,
    dot-accum, warp/block reduction (including shuffle loops, leader stores, cross-warp merge
    loops, SMEM tree loops, operators, strides, SMEM indices, and broadcasts), complete TC MMA
    loop (PTX packing/operands AND fallback loop/FMAs), and barrier must match in exact order!
    Any `unknownStmt` immediately fails closed (`false`). -/
def expectedAsyncDstBase (ss : List (String × Nat)) (buf : String)
    (slotOpt : Option KExpr) (rowE vcE : KExpr) (dt : DType) (rowStride swzMask : Nat) : TargetExpr :=
  let shift16 : Int :=
    if dt == .f8e4m3 || dt == .f8e5m2 || dt == .i8 || dt == .u8 || dt == .i4x2 then 4
    else if dt == .f16 || dt == .bf16 then 3
    else 2
  let rT := kExprToTargetExpr true ss rowE
  let vcT := kExprToTargetExpr true ss vcE
  let swzVc :=
    if swzMask > 0 then .binop "^" vcT (.binop "&" rT (.litI (Int.ofNat swzMask)))
    else vcT
  let rowOff := TargetExpr.binop "*" rT (.litI (Int.ofNat rowStride))
  let colOff := TargetExpr.binop "<<" swzVc (.litI shift16)
  match slotOpt with
  | some sl =>
    let stride := lookupSmemStride ss buf
    .binop "+" (.binop "+" (.binop "*" (kExprToTargetExpr true ss sl) (.litI (Int.ofNat stride))) rowOff) colOff
  | none => .binop "+" rowOff colOff

def checkAsyncCopySpec (arch : TargetArch) (ss : List (String × Nat))
    (buf : String) (slotOpt : Option KExpr) (rowE vcE : KExpr)
    (gmemT : String) (gmemOff rvE cbE cbdE : KExpr)
    (dt : DType) (rowStride swzMask : Nat) (alGuard : Option String)
    (unpredicated useI32Off colPredicated : Bool)
    (tSpec : TargetAsyncCopySpec) : Bool :=
  let elems16 :=
    if dt == .f8e4m3 || dt == .f8e5m2 || dt == .i8 || dt == .u8 || dt == .i4x2 then 16
    else if dt == .f16 || dt == .bf16 then 8
    else 4
  let expDst := expectedAsyncDstBase ss buf slotOpt rowE vcE dt rowStride swzMask
  let expGmemOff :=
    if useI32Off then TargetExpr.cast "u32" (kExprToTargetExpr true ss gmemOff)
    else kExprToTargetExpr true ss gmemOff
  let expRv := kExprToTargetExpr true ss rvE
  let expCb := kExprToTargetExpr true ss cbE
  let expCbd := kExprToTargetExpr true ss cbdE
  if unpredicated then
    let archAsyncOk := match arch with
      | .cuda => tSpec.hasCpAsync
      | .rocm => !tSpec.hasCpAsync
      | .cpu  => false
    tSpec.unpredicated &&
    (!tSpec.colPredicated) &&
    (tSpec.bufName == buf) &&
    (tSpec.gmemTensor == gmemT) &&
    archAsyncOk &&
    tSpec.fallbackOk &&
    targetExprEq expDst tSpec.dstBaseExpr &&
    targetExprEq expGmemOff tSpec.gmemOffExpr
  else
    let archAsyncOk := match arch with
      | .cuda =>
        let predOk :=
          if colPredicated then
            tSpec.colPredicated &&
            match tSpec.cpAsyncPredExpr with
            | some pE => targetExprEq (.binop "&&" expRv (.binop "<" expCb expCbd)) pE
            | none => false
          else
            (!tSpec.colPredicated)
        tSpec.hasCpAsync && (tSpec.alignedGuard == alGuard) && predOk
      | .rocm => !tSpec.hasCpAsync && (tSpec.alignedGuard == none) && (!tSpec.colPredicated)
      | .cpu  => false
    (!tSpec.unpredicated) &&
    (tSpec.bufName == buf) &&
    (tSpec.gmemTensor == gmemT) &&
    (tSpec.elems16 == elems16) &&
    archAsyncOk &&
    tSpec.fallbackOk &&
    targetExprEq expDst tSpec.dstBaseExpr &&
    targetExprEq expGmemOff tSpec.gmemOffExpr &&
    targetExprEq expRv tSpec.rowValidExpr &&
    targetExprEq expCb tSpec.colBaseExpr &&
    targetExprEq expCbd tSpec.colBoundExpr

def checkTcGridFmaListEq :
    List (TargetExpr × TargetExpr × TargetExpr × TargetExpr) →
    List (TargetExpr × TargetExpr × TargetExpr × TargetExpr) → Bool
  | [], [] => true
  | (d1, a1, b1, c1) :: r1, (d2, a2, b2, c2) :: r2 =>
    targetExprEq d1 d2 && targetExprEq a1 a2 && targetExprEq b1 b2 && targetExprEq c1 c2 &&
    checkTcGridFmaListEq r1 r2
  | _, _ => false

def expectedTcGridLdmatrixIdx (ss : List (String × Nat)) (buf : String)
    (slotOpt : Option KExpr) (rVar k8Var : String) (bk swzMask : Nat) : TargetExpr :=
  let k8Swz :=
    if swzMask > 0 then .binop "^" (.var k8Var) (.binop "&" (.var rVar) (.litI (Int.ofNat swzMask)))
    else .var k8Var
  let rowOff := TargetExpr.binop "*" (.var rVar) (.litI (Int.ofNat bk))
  let colOff := TargetExpr.binop "<<" k8Swz (.litI 3)
  match slotOpt with
  | some sl =>
    let stride := lookupSmemStride ss buf
    .binop "+" (.binop "+" (.binop "*" (kExprToTargetExpr true ss sl) (.litI (Int.ofNat stride))) rowOff) colOff
  | none => .binop "+" rowOff colOff

def checkTargetLoopHdr (hdr : TargetLoopHdr) (v : String) (endN : Nat) : Bool :=
  (hdr.var == v) &&
  targetExprEq (.litI 0) hdr.start &&
  (hdr.cmp == "<") &&
  targetExprEq (.litI (Int.ofNat endN)) hdr.endE &&
  targetExprEq (.litI 1) hdr.step

def checkNamedExprListEq : List (String × TargetExpr) → List (String × TargetExpr) → Bool
  | [], [] => true
  | (n1, e1) :: r1, (n2, e2) :: r2 => (n1 == n2) && targetExprEq e1 e2 && checkNamedExprListEq r1 r2
  | _, _ => false

def expectedTcGridSwzElemIdxE (ss : List (String × Nat)) (buf : String)
    (slotOpt : Option KExpr) (rE kE : TargetExpr) (rowStride swzMask : Nat)
    (chunkShift : Int := 3) (chunkMask : Int := 7) : TargetExpr :=
  let rowOff := TargetExpr.binop "*" rE (.litI (Int.ofNat rowStride))
  let baseRow := match slotOpt with
    | some sl =>
      let stride := lookupSmemStride ss buf
      .binop "+" (.binop "*" (kExprToTargetExpr true ss sl) (.litI (Int.ofNat stride))) rowOff
    | none => rowOff
  if swzMask > 0 then
    let k8Swz := TargetExpr.binop "^" (.binop ">>" kE (.litI chunkShift)) (.binop "&" rE (.litI (Int.ofNat swzMask)))
    .binop "+" (.binop "+" baseRow (.binop "<<" k8Swz (.litI chunkShift))) (.binop "&" kE (.litI chunkMask))
  else
    .binop "+" baseRow kE

def expectedTcGridSwzElemIdx (ss : List (String × Nat)) (buf : String)
    (slotOpt : Option KExpr) (rVar : String) (kE : TargetExpr) (rowStride swzMask : Nat)
    (chunkShift : Int := 3) (chunkMask : Int := 7) : TargetExpr :=
  expectedTcGridSwzElemIdxE ss buf slotOpt (.var rVar) kE rowStride swzMask chunkShift chunkMask

def expectedTcGridSmemReadF32 (ss : List (String × Nat)) (buf : String) (sdt : DType)
    (slotOpt : Option KExpr) (rVar : String) (kE : TargetExpr) (rowStride swzMask : Nat)
    (chunkShift : Int := 3) (chunkMask : Int := 7) : TargetExpr :=
  let idxE := expectedTcGridSwzElemIdx ss buf slotOpt rVar kE rowStride swzMask chunkShift chunkMask
  let ref := TargetExpr.index buf idxE
  match sdt with
  | .bf16   => .cast "from_bf16" ref
  | .f16    => .cast "from_f16" ref
  | .f8e4m3 => .cast "from_f8e4m3" ref
  | .f8e5m2 => .cast "from_f8e5m2" ref
  | .i8     => .cast "i32" ref
  | .u8     => .cast "i32" ref
  | _       => ref

def expectedTcGridLdmatrixTransIdx (ss : List (String × Nat)) (buf : String)
    (slotOpt : Option KExpr) (rVar n8Var : String) (bn swzMask : Nat) : TargetExpr :=
  let n8Swz :=
    if swzMask > 0 then .binop "^" (.var n8Var) (.binop "&" (.var rVar) (.litI (Int.ofNat swzMask)))
    else .var n8Var
  let rowOff := TargetExpr.binop "*" (.var rVar) (.litI (Int.ofNat bn))
  let colOff := TargetExpr.binop "<<" n8Swz (.litI 3)
  match slotOpt with
  | some sl =>
    let stride := lookupSmemStride ss buf
    .binop "+" (.binop "+" (.binop "*" (kExprToTargetExpr true ss sl) (.litI (Int.ofNat stride))) rowOff) colOff
  | none => .binop "+" rowOff colOff

def checkTcMmaGridSpec (arch : TargetArch) (ss : List (String × Nat))
    (accArr sa sb : String) (dt sdt : DType) (bn bk wmT wnT : Nat)
    (wmE wnE : KExpr) (slA slB : Option KExpr) (mK swzA swzB : Nat)
    (useLdm : Bool) (fragR : String) (regA : String) (transB : Bool) (dtBOpt : Option DType)
    (useX4PP : Bool) (regAF32 : String)
    (extraB : List (String × String × Nat × Bool × Option DType) := [])
    (tSpec : TargetTcMmaGridSpec) : Bool :=
  let moT := kExprToTargetExpr true ss wmE
  let noT := kExprToTargetExpr true ss wnE
  let is1B := dt == .i8 || dt == .f8e4m3 || dt == .f8e5m2
  let dtB := match dtBOpt with | some d => d | none => dt
  let useRegA := (!regA.isEmpty && (sdt == .bf16 || sdt == .f16 || is1B)) || (!regAF32.isEmpty && !is1B)
  let expUseLdm := (sdt == .bf16 || sdt == .f16 || is1B) && useLdm
  let expPtxUseLdm := expUseLdm && !(useRegA && transB && is1B)
  let expX4PP := useX4PP && (wmT == 1 || wnT ≥ 8) && wnT ≥ 2 && wnT % 2 == 0 && mK == 16 && (sdt == .bf16 || sdt == .f16) && useLdm && !is1B
  let outerOk :=
    (tSpec.ksVar == "__ks") &&
    targetExprEq (.litI 0) tSpec.ksStart &&
    (tSpec.ksCmp == "<") &&
    targetExprEq (.litI (Int.ofNat bk)) tSpec.ksEnd &&
    targetExprEq (.litI (Int.ofNat mK)) tSpec.ksStep &&
    targetExprEq moT tSpec.moExpr &&
    targetExprEq noT tSpec.noExpr &&
    (tSpec.wmTiles == wmT) &&
    (tSpec.wnTiles == wnT)
  let ptxDtA := match dt with | .bf16 => "bf16" | .f16 => "f16" | .i8 => "s8" | .f8e4m3 => "e4m3" | .f8e5m2 => "e5m2" | _ => "f16"
  let ptxDtB := match dtB with | .bf16 => "bf16" | .f16 => "f16" | .i8 => "s8" | .f8e4m3 => "e4m3" | .f8e5m2 => "e5m2" | _ => "f16"
  let packCallFn := if dt == .bf16 then "bean_pack_bf16x2" else "bean_pack_f16x2"
  let expAsm :=
    if dt == .i8 then
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    else if dt == .f8e4m3 || dt == .f8e5m2 then
      "mma.sync.aligned.m16n8k32.row.col.f32." ++ ptxDtA ++ "." ++ ptxDtB ++ ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    else if mK == 16 then
      "mma.sync.aligned.m16n8k16.row.col.f32." ++ ptxDtA ++ "." ++ ptxDtB ++ ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    else
      "mma.sync.aligned.m16n8k8.row.col.f32." ++ ptxDtA ++ "." ++ ptxDtB ++ ".f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
  let expOuts : List String := [
    accArr ++ "[__tm][__tn][0]", accArr ++ "[__tm][__tn][1]",
    accArr ++ "[__tm][__tn][2]", accArr ++ "[__tm][__tn][3]"
  ]
  let expIns : List String :=
    if mK == 16 || mK == 32 then
      ["__fA[__tm][0]", "__fA[__tm][1]", "__fA[__tm][2]", "__fA[__tm][3]", "__fB[__tn][0]", "__fB[__tn][1]"]
    else
      ["__fA[__tm][0]", "__fA[__tm][1]", "__fB[__tn][0]"]
  let expArchMin := if dt == .f8e4m3 || dt == .f8e5m2 then 890 else 800
  let expR0 : TargetExpr := .binop "+" (.binop "+" (.var "__mo") (.binop "*" (.var "__tm") (.litI 16))) (.var "mg")
  let expR1 : TargetExpr := .binop "+" (.var "__r0") (.litI 8)
  let expRb : TargetExpr := .binop "+" (.binop "+" (.var "__no") (.binop "*" (.var "__tn") (.litI 8))) (.var "mg")
  let f32AccElem (kIdx : TargetExpr) (slot : Int) : TargetExpr :=
    .unop "f32_as_u32" (.index regAF32 (.binop "," (.litI 0) (.binop "," kIdx (.litI slot))))
  let ptxOk := match arch, tSpec.ptxBranch with
    | .cuda, some ptx =>
      let aFragOk :=
        if useRegA && !regAF32.isEmpty then
          let kt2 : TargetExpr := .binop "*" (.litI 2) (.var "__kt")
          let kt2p1 : TargetExpr := .binop "+" kt2 (.litI 1)
          let expCopies : List (String × TargetExpr) := [
            ("__fA[0][0]", f32AccElem kt2 0),
            ("__fA[0][1]", f32AccElem kt2 2),
            ("__fA[0][2]", f32AccElem kt2p1 0),
            ("__fA[0][3]", f32AccElem kt2p1 2)
          ]
          (ptx.regAFromF32Acc == regAF32) &&
          checkNamedExprListEq expCopies ptx.regACopies
        else if useRegA then
          let expCopies : List (String × TargetExpr) := [
            ("__fA[0][0]", .index2 regA (.var "__kt") (.litI 0)),
            ("__fA[0][1]", .index2 regA (.var "__kt") (.litI 1)),
            ("__fA[0][2]", .index2 regA (.var "__kt") (.litI 2)),
            ("__fA[0][3]", .index2 regA (.var "__kt") (.litI 3))
          ]
          (ptx.ktShift == (if is1B then 5 else 4)) &&
          (ptx.regAArray == regA) &&
          checkNamedExprListEq expCopies ptx.regACopies
        else if expUseLdm then
          let expRA : TargetExpr := .binop "+" (.binop "+" (.var "__mo") (.binop "*" (.var "__tm") (.litI 16))) (.binop "&" (.var "lane") (.litI 15))
          let sh := if is1B then 4 else 3
          let expK8A : TargetExpr :=
            if mK == 16 || mK == 32 then .binop "+" (.binop ">>" (.var "__ks") (.litI sh)) (.binop "&" (.binop ">>" (.var "lane") (.litI 4)) (.litI 1))
            else .binop ">>" (.var "__ks") (.litI sh)
          let expLdmAFn := if mK == 16 || mK == 32 then "bean_ldmatrix_x4" else "bean_ldmatrix_x2"
          let k8ASwz :=
            if swzA > 0 then .binop "^" (.var (if is1B then "__k16A" else "__k8A")) (.binop "&" (.var "__rA") (.litI (Int.ofNat swzA)))
            else .var (if is1B then "__k16A" else "__k8A")
          let rowOffA := TargetExpr.binop "*" (.var "__rA") (.litI (Int.ofNat bk))
          let colOffA := TargetExpr.binop "<<" k8ASwz (.litI sh)
          let expIdxA := match slA with
            | some sl => .binop "+" (.binop "+" (.binop "*" (kExprToTargetExpr true ss sl) (.litI (Int.ofNat (lookupSmemStride ss sa)))) rowOffA) colOffA
            | none => .binop "+" rowOffA colOffA
          checkTargetLoopHdr ptx.aLoop "__tm" wmT &&
          targetExprEq expRA ptx.rAExpr &&
          targetExprEq expK8A ptx.k8AExpr &&
          (ptx.ldmAFn == expLdmAFn) && (ptx.ldmADst == "__fA[__tm]") &&
          (ptx.aLoadBuf == sa) &&
          targetExprEq expIdxA ptx.aLoadIdx
        else
          let k2mt : TargetExpr := .binop "+" (.var "__ks") (.binop "*" (.litI 2) (.var "mt"))
          let k2mt1 : TargetExpr := .binop "+" k2mt (.litI 1)
          let k2mt8 : TargetExpr := .binop "+" k2mt (.litI 8)
          let k2mt9 : TargetExpr := .binop "+" k2mt (.litI 9)
          let mkPackA (rV : String) (k0 k1 : TargetExpr) : TargetExpr :=
            .call packCallFn [
              expectedTcGridSmemReadF32 ss sa sdt slA rV k0 bk swzA,
              expectedTcGridSmemReadF32 ss sa sdt slA rV k1 bk swzA
            ]
          let expPackA : List (String × TargetExpr) :=
            if mK == 16 then [
              ("__fA[__tm][0]", mkPackA "__r0" k2mt k2mt1),
              ("__fA[__tm][1]", mkPackA "__r1" k2mt k2mt1),
              ("__fA[__tm][2]", mkPackA "__r0" k2mt8 k2mt9),
              ("__fA[__tm][3]", mkPackA "__r1" k2mt8 k2mt9)
            ] else [
              ("__fA[__tm][0]", mkPackA "__r0" k2mt k2mt1),
              ("__fA[__tm][1]", mkPackA "__r1" k2mt k2mt1)
            ]
          checkTargetLoopHdr ptx.aLoop "__tm" wmT &&
          targetExprEq expR0 ptx.r0Expr &&
          targetExprEq expR1 ptx.r1Expr &&
          checkNamedExprListEq expPackA ptx.packAExprs
      if expX4PP then
        let nPairs := wnT / 2
        let expLdmFn := if transB then "bean_ldmatrix_x4_trans" else "bean_ldmatrix_x4"
        let mkX4RB (tpE : TargetExpr) : TargetExpr :=
          if transB then .binop "+" (.var "__ks") (.binop "&" (.var "lane") (.litI 15))
          else .binop "+" (.binop "+" (.binop "+" (.var "__no") (.binop "*" tpE (.litI 16))) (.binop "*" (.binop ">>" (.var "lane") (.litI 4)) (.litI 8))) (.binop "&" (.var "lane") (.litI 7))
        let mkX4K8B (tpE : TargetExpr) : TargetExpr :=
          if transB then .binop "+" (.binop "+" (.binop ">>" (.var "__no") (.litI 3)) (.binop "*" tpE (.litI 2))) (.binop "&" (.binop ">>" (.var "lane") (.litI 4)) (.litI 1))
          else .binop "+" (.binop ">>" (.var "__ks") (.litI 3)) (.binop "&" (.binop ">>" (.var "lane") (.litI 3)) (.litI 1))
        let expX4Idx : TargetExpr :=
          if transB then expectedTcGridLdmatrixTransIdx ss sb slB "__rB" "__n8B" bn swzB
          else expectedTcGridLdmatrixIdx ss sb slB "__rB" "__k8B" bk swzB
        let mIdxStr : String := if wmT == 1 then "0" else "__tm"
        let expOuts1 : List String := [
          accArr ++ "[" ++ mIdxStr ++ "][2 * __tp][0]", accArr ++ "[" ++ mIdxStr ++ "][2 * __tp][1]",
          accArr ++ "[" ++ mIdxStr ++ "][2 * __tp][2]", accArr ++ "[" ++ mIdxStr ++ "][2 * __tp][3]"
        ]
        let expOuts2 : List String := [
          accArr ++ "[" ++ mIdxStr ++ "][2 * __tp + 1][0]", accArr ++ "[" ++ mIdxStr ++ "][2 * __tp + 1][1]",
          accArr ++ "[" ++ mIdxStr ++ "][2 * __tp + 1][2]", accArr ++ "[" ++ mIdxStr ++ "][2 * __tp + 1][3]"
        ]
        let expIns1 : List String := [
          "__fA[" ++ mIdxStr ++ "][0]", "__fA[" ++ mIdxStr ++ "][1]",
          "__fA[" ++ mIdxStr ++ "][2]", "__fA[" ++ mIdxStr ++ "][3]",
          "__kv[__cur][0]", "__kv[__cur][1]"
        ]
        let expIns2 : List String := [
          "__fA[" ++ mIdxStr ++ "][0]", "__fA[" ++ mIdxStr ++ "][1]",
          "__fA[" ++ mIdxStr ++ "][2]", "__fA[" ++ mIdxStr ++ "][3]",
          "__kv[__cur][2]", "__kv[__cur][3]"
        ]
        let ppMLoopOk : Bool :=
          if wmT == 1 then ptx.mmaInner.var.isEmpty
          else checkTargetLoopHdr ptx.mmaInner "__tm" wmT
        let checkExtraX4 (exSpec : String × String × Nat × Bool × Option DType) (eb : TargetTcMmaGridPtxBSpec) : Bool :=
          let (eAcc, eSb, eSwzB, eTransB, _) := exSpec
          let eLdmFn := if eTransB then "bean_ldmatrix_x4_trans" else "bean_ldmatrix_x4"
          let mkERB (tpE : TargetExpr) : TargetExpr :=
            if eTransB then .binop "+" (.var "__ks") (.binop "&" (.var "lane") (.litI 15))
            else .binop "+" (.binop "+" (.binop "+" (.var "__no") (.binop "*" tpE (.litI 16))) (.binop "*" (.binop ">>" (.var "lane") (.litI 4)) (.litI 8))) (.binop "&" (.var "lane") (.litI 7))
          let mkEK8B (tpE : TargetExpr) : TargetExpr :=
            if eTransB then .binop "+" (.binop "+" (.binop ">>" (.var "__no") (.litI 3)) (.binop "*" tpE (.litI 2))) (.binop "&" (.binop ">>" (.var "lane") (.litI 4)) (.litI 1))
            else .binop "+" (.binop ">>" (.var "__ks") (.litI 3)) (.binop "&" (.binop ">>" (.var "lane") (.litI 3)) (.litI 1))
          let eIdx : TargetExpr :=
            if eTransB then expectedTcGridLdmatrixTransIdx ss eSb slB "__rB" "__n8B" bn eSwzB
            else expectedTcGridLdmatrixIdx ss eSb slB "__rB" "__k8B" bk eSwzB
          let eOuts1 : List String := [
            eAcc ++ "[" ++ mIdxStr ++ "][2 * __tp][0]", eAcc ++ "[" ++ mIdxStr ++ "][2 * __tp][1]",
            eAcc ++ "[" ++ mIdxStr ++ "][2 * __tp][2]", eAcc ++ "[" ++ mIdxStr ++ "][2 * __tp][3]"
          ]
          let eOuts2 : List String := [
            eAcc ++ "[" ++ mIdxStr ++ "][2 * __tp + 1][0]", eAcc ++ "[" ++ mIdxStr ++ "][2 * __tp + 1][1]",
            eAcc ++ "[" ++ mIdxStr ++ "][2 * __tp + 1][2]", eAcc ++ "[" ++ mIdxStr ++ "][2 * __tp + 1][3]"
          ]
          let eMLoopOk : Bool := if wmT == 1 then eb.mmaInner.var.isEmpty else checkTargetLoopHdr eb.mmaInner "__tm" wmT
          (eb.transB == eTransB) &&
          targetExprEq (mkERB (.litI 0)) eb.rBExpr &&
          targetExprEq (mkEK8B (.litI 0)) eb.k8BExpr &&
          (eb.ldmBFn == eLdmFn) && (eb.ldmBDst == "__kv[0]") &&
          (eb.bLoadBuf == eSb) &&
          targetExprEq eIdx eb.bLoadIdx &&
          checkTargetLoopHdr eb.ppLoop "__tp" nPairs &&
          targetExprEq (.binop "<" (.binop "+" (.var "__tp") (.litI 1)) (.litI (Int.ofNat nPairs))) eb.ppCond &&
          targetExprEq (mkERB (.binop "+" (.var "__tp") (.litI 1))) eb.ppPrefetchRB &&
          targetExprEq (mkEK8B (.binop "+" (.var "__tp") (.litI 1))) eb.ppPrefetchK8B &&
          (eb.ppPrefetchDst == "__kv[(__tp + 1) & 1]") &&
          targetExprEq eIdx eb.ppPrefetchIdx &&
          targetExprEq (.binop "&" (.var "__tp") (.litI 1)) eb.ppCurExpr &&
          eMLoopOk &&
          (eb.ptxAsm == expAsm) && (eb.ptxAsm2 == expAsm) &&
          (eb.accArray == eAcc) &&
          (eb.mmaOuts == eOuts1) && (eb.mmaIns == expIns1) &&
          (eb.mmaOuts2 == eOuts2) && (eb.mmaIns2 == expIns2)
        let extraX4Ok := (extraB.length == ptx.extraBTargets.length) &&
          (extraB.zip ptx.extraBTargets).all (fun p => checkExtraX4 p.1 p.2)
        (ptx.ptxArchMin == expArchMin) &&
        ptx.useLdmatrix &&
        ptx.useLdmatrixX4PingPong &&
        (ptx.transB == transB) &&
        (ptx.aRegs == 4) &&
        aFragOk &&
        targetExprEq (mkX4RB (.litI 0)) ptx.rBExpr &&
        targetExprEq (mkX4K8B (.litI 0)) ptx.k8BExpr &&
        (ptx.ldmBFn == expLdmFn) && (ptx.ldmBDst == "__kv[0]") &&
        (ptx.bLoadBuf == sb) &&
        targetExprEq expX4Idx ptx.bLoadIdx &&
        checkTargetLoopHdr ptx.ppLoop "__tp" nPairs &&
        targetExprEq (.binop "<" (.binop "+" (.var "__tp") (.litI 1)) (.litI (Int.ofNat nPairs))) ptx.ppCond &&
        targetExprEq (mkX4RB (.binop "+" (.var "__tp") (.litI 1))) ptx.ppPrefetchRB &&
        targetExprEq (mkX4K8B (.binop "+" (.var "__tp") (.litI 1))) ptx.ppPrefetchK8B &&
        (ptx.ppPrefetchDst == "__kv[(__tp + 1) & 1]") &&
        targetExprEq expX4Idx ptx.ppPrefetchIdx &&
        targetExprEq (.binop "&" (.var "__tp") (.litI 1)) ptx.ppCurExpr &&
        ppMLoopOk &&
        (ptx.ptxAsm == expAsm) &&
        (ptx.ptxAsm2 == expAsm) &&
        (ptx.accArray == accArr) &&
        (ptx.mmaOuts == expOuts1) &&
        (ptx.mmaIns == expIns1) &&
        (ptx.mmaOuts2 == expOuts2) &&
        (ptx.mmaIns2 == expIns2) &&
        extraX4Ok
      else
        let mmaLoopOk :=
          if fragR == "nm" then
            checkTargetLoopHdr ptx.mmaOuter "__tn" wnT && checkTargetLoopHdr ptx.mmaInner "__tm" wmT
          else
            checkTargetLoopHdr ptx.mmaOuter "__tm" wmT && checkTargetLoopHdr ptx.mmaInner "__tn" wnT
        let bFragOk :=
          if transB && expUseLdm && is1B then
            let expCB : TargetExpr := .binop "+" (.binop "+" (.var "__no") (.binop "*" (.var "__tn") (.litI 8))) (.var "mg")
            let expK0B : TargetExpr := .binop "+" (.var "__ks") (.binop "*" (.var "mt") (.litI 4))
            let mkByteRead (kOff : Int) : TargetExpr :=
              let rE := if kOff == 0 then .var "__k0B" else .binop "+" (.var "__k0B") (.litI kOff)
              .cast "u32" (.index sb (expectedTcGridSwzElemIdxE ss sb slB rE (.var "__cB") bn swzB 4 15))
            let mkPack4 (baseOff : Int) : TargetExpr :=
              .binop "|"
                (.binop "|"
                  (.binop "|" (mkByteRead baseOff) (.binop "<<" (mkByteRead (baseOff + 1)) (.litI 8)))
                  (.binop "<<" (mkByteRead (baseOff + 2)) (.litI 16)))
                (.binop "<<" (mkByteRead (baseOff + 3)) (.litI 24))
            let expPackB : List (String × TargetExpr) := [
              ("__fB[__tn][0]", mkPack4 0),
              ("__fB[__tn][1]", mkPack4 16)
            ]
            (ptx.transB == true) &&
            checkTargetLoopHdr ptx.bLoop "__tn" wnT &&
            targetExprEq expCB ptx.rBExpr &&
            targetExprEq expK0B ptx.k8BExpr &&
            checkNamedExprListEq expPackB ptx.packBExprs
          else if transB && expUseLdm then
            let expRB : TargetExpr := .binop "+" (.var "__ks") (.binop "&" (.var "lane") (.litI 15))
            let expN8B : TargetExpr := .binop "+" (.binop ">>" (.var "__no") (.litI 3)) (.var "__tn")
            (ptx.transB == true) &&
            checkTargetLoopHdr ptx.bLoop "__tn" wnT &&
            targetExprEq expRB ptx.rBExpr &&
            targetExprEq expN8B ptx.k8BExpr &&
            (ptx.ldmBFn == "bean_ldmatrix_x2_trans") && (ptx.ldmBDst == "__fB[__tn]") &&
            (ptx.bLoadBuf == sb) &&
            targetExprEq (expectedTcGridLdmatrixTransIdx ss sb slB "__rB" "__n8B" bn swzB) ptx.bLoadIdx
          else if expUseLdm then
            let expRB : TargetExpr := .binop "+" (.binop "+" (.var "__no") (.binop "*" (.var "__tn") (.litI 8))) (.binop "&" (.var "lane") (.litI 7))
            let sh := if is1B then 4 else 3
            let expK8B : TargetExpr :=
              if mK == 16 || mK == 32 then .binop "+" (.binop ">>" (.var "__ks") (.litI sh)) (.binop "&" (.binop ">>" (.var "lane") (.litI 3)) (.litI 1))
              else .binop ">>" (.var "__ks") (.litI sh)
            let expLdmBFn := if mK == 16 || mK == 32 then "bean_ldmatrix_x2" else "bean_ldmatrix_x1"
            let expLdmBDst := if mK == 16 || mK == 32 then "__fB[__tn]" else "__fB[__tn][0]"
            let k8BSwz :=
              if swzB > 0 then .binop "^" (.var (if is1B then "__k16B" else "__k8B")) (.binop "&" (.var "__rB") (.litI (Int.ofNat swzB)))
              else .var (if is1B then "__k16B" else "__k8B")
            let rowOffB := TargetExpr.binop "*" (.var "__rB") (.litI (Int.ofNat bk))
            let colOffB := TargetExpr.binop "<<" k8BSwz (.litI sh)
            let expIdxB := match slB with
              | some sl => .binop "+" (.binop "+" (.binop "*" (kExprToTargetExpr true ss sl) (.litI (Int.ofNat (lookupSmemStride ss sb)))) rowOffB) colOffB
              | none => .binop "+" rowOffB colOffB
            checkTargetLoopHdr ptx.bLoop "__tn" wnT &&
            targetExprEq expRB ptx.rBExpr &&
            targetExprEq expK8B ptx.k8BExpr &&
            (ptx.ldmBFn == expLdmBFn) && (ptx.ldmBDst == expLdmBDst) &&
            (ptx.bLoadBuf == sb) &&
            targetExprEq expIdxB ptx.bLoadIdx
          else
            let k2mt : TargetExpr := .binop "+" (.var "__ks") (.binop "*" (.litI 2) (.var "mt"))
            let k2mt1 : TargetExpr := .binop "+" k2mt (.litI 1)
            let k2mt8 : TargetExpr := .binop "+" k2mt (.litI 8)
            let k2mt9 : TargetExpr := .binop "+" k2mt (.litI 9)
            let mkPackB (k0 k1 : TargetExpr) : TargetExpr :=
              .call packCallFn [
                expectedTcGridSmemReadF32 ss sb sdt slB "__rb" k0 bk swzB,
                expectedTcGridSmemReadF32 ss sb sdt slB "__rb" k1 bk swzB
              ]
            let expPackB : List (String × TargetExpr) :=
              if mK == 16 then [
                ("__fB[__tn][0]", mkPackB k2mt k2mt1),
                ("__fB[__tn][1]", mkPackB k2mt8 k2mt9)
              ] else [
                ("__fB[__tn][0]", mkPackB k2mt k2mt1)
              ]
            checkTargetLoopHdr ptx.bLoop "__tn" wnT &&
            targetExprEq expRb ptx.rbExpr &&
            checkNamedExprListEq expPackB ptx.packBExprs
        let checkExtraStd (exSpec : String × String × Nat × Bool × Option DType) (eb : TargetTcMmaGridPtxBSpec) : Bool :=
          let (eAcc, eSb, eSwzB, eTransB, eDtBOpt) := exSpec
          let eDtB := match eDtBOpt with | some d => d | none => dt
          let ePtxDtB := match eDtB with | .bf16 => "bf16" | .f16 => "f16" | .i8 => "s8" | .f8e4m3 => "e4m3" | .f8e5m2 => "e5m2" | _ => "f16"
          let eAsm :=
            if dt == .i8 then
              "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            else if dt == .f8e4m3 || dt == .f8e5m2 then
              "mma.sync.aligned.m16n8k32.row.col.f32." ++ ptxDtA ++ "." ++ ePtxDtB ++ ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            else if mK == 16 then
              "mma.sync.aligned.m16n8k16.row.col.f32." ++ ptxDtA ++ "." ++ ePtxDtB ++ ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            else
              "mma.sync.aligned.m16n8k8.row.col.f32." ++ ptxDtA ++ "." ++ ePtxDtB ++ ".f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
          let eOuts : List String := [
            eAcc ++ "[__tm][__tn][0]", eAcc ++ "[__tm][__tn][1]",
            eAcc ++ "[__tm][__tn][2]", eAcc ++ "[__tm][__tn][3]"
          ]
          let eMmaLoopOk :=
            if fragR == "nm" then
              checkTargetLoopHdr eb.mmaOuter "__tn" wnT && checkTargetLoopHdr eb.mmaInner "__tm" wmT
            else
              checkTargetLoopHdr eb.mmaOuter "__tm" wmT && checkTargetLoopHdr eb.mmaInner "__tn" wnT
          let eBFragOk :=
            if eTransB && expUseLdm && !is1B then
              let expRB : TargetExpr := .binop "+" (.var "__ks") (.binop "&" (.var "lane") (.litI 15))
              let expN8B : TargetExpr := .binop "+" (.binop ">>" (.var "__no") (.litI 3)) (.var "__tn")
              (eb.transB == true) &&
              checkTargetLoopHdr eb.bLoop "__tn" wnT &&
              targetExprEq expRB eb.rBExpr &&
              targetExprEq expN8B eb.k8BExpr &&
              (eb.ldmBFn == "bean_ldmatrix_x2_trans") && (eb.ldmBDst == "__fB[__tn]") &&
              (eb.bLoadBuf == eSb) &&
              targetExprEq (expectedTcGridLdmatrixTransIdx ss eSb slB "__rB" "__n8B" bn eSwzB) eb.bLoadIdx
            else if expUseLdm && !eTransB then
              let expRB : TargetExpr := .binop "+" (.binop "+" (.var "__no") (.binop "*" (.var "__tn") (.litI 8))) (.binop "&" (.var "lane") (.litI 7))
              let sh := if is1B then 4 else 3
              let expK8B : TargetExpr :=
                if mK == 16 || mK == 32 then .binop "+" (.binop ">>" (.var "__ks") (.litI sh)) (.binop "&" (.binop ">>" (.var "lane") (.litI 3)) (.litI 1))
                else .binop ">>" (.var "__ks") (.litI sh)
              let expLdmBFn := if mK == 16 || mK == 32 then "bean_ldmatrix_x2" else "bean_ldmatrix_x1"
              let expLdmBDst := if mK == 16 || mK == 32 then "__fB[__tn]" else "__fB[__tn][0]"
              let k8BSwz :=
                if eSwzB > 0 then .binop "^" (.var (if is1B then "__k16B" else "__k8B")) (.binop "&" (.var "__rB") (.litI (Int.ofNat eSwzB)))
                else .var (if is1B then "__k16B" else "__k8B")
              let rowOffB := TargetExpr.binop "*" (.var "__rB") (.litI (Int.ofNat bk))
              let colOffB := TargetExpr.binop "<<" k8BSwz (.litI sh)
              let expIdxB := match slB with
                | some sl => .binop "+" (.binop "+" (.binop "*" (kExprToTargetExpr true ss sl) (.litI (Int.ofNat (lookupSmemStride ss eSb)))) rowOffB) colOffB
                | none => .binop "+" rowOffB colOffB
              checkTargetLoopHdr eb.bLoop "__tn" wnT &&
              targetExprEq expRB eb.rBExpr &&
              targetExprEq expK8B eb.k8BExpr &&
              (eb.ldmBFn == expLdmBFn) && (eb.ldmBDst == expLdmBDst) &&
              (eb.bLoadBuf == eSb) &&
              targetExprEq expIdxB eb.bLoadIdx
            else
              let k2mt : TargetExpr := .binop "+" (.var "__ks") (.binop "*" (.litI 2) (.var "mt"))
              let k2mt1 : TargetExpr := .binop "+" k2mt (.litI 1)
              let k2mt8 : TargetExpr := .binop "+" k2mt (.litI 8)
              let k2mt9 : TargetExpr := .binop "+" k2mt (.litI 9)
              let mkPackB (k0 k1 : TargetExpr) : TargetExpr :=
                .call packCallFn [
                  expectedTcGridSmemReadF32 ss eSb sdt slB "__rb" k0 bk eSwzB,
                  expectedTcGridSmemReadF32 ss eSb sdt slB "__rb" k1 bk eSwzB
                ]
              let expPackB : List (String × TargetExpr) :=
                if mK == 16 then [
                  ("__fB[__tn][0]", mkPackB k2mt k2mt1),
                  ("__fB[__tn][1]", mkPackB k2mt8 k2mt9)
                ] else [
                  ("__fB[__tn][0]", mkPackB k2mt k2mt1)
                ]
              (!is1B) && (!eTransB) &&
              checkTargetLoopHdr eb.bLoop "__tn" wnT &&
              targetExprEq expRb eb.rbExpr &&
              checkNamedExprListEq expPackB eb.packBExprs
          eMmaLoopOk && eBFragOk && (eb.fragReuse == fragR) &&
          (eb.ptxAsm == eAsm) && (eb.accArray == eAcc) &&
          (eb.mmaOuts == eOuts) && (eb.mmaIns == expIns)
        let extraStdOk := (extraB.length == ptx.extraBTargets.length) &&
          (extraB.zip ptx.extraBTargets).all (fun p => checkExtraStd p.1 p.2)
        (ptx.ptxArchMin == expArchMin) &&
        (!ptx.useLdmatrixX4PingPong) &&
        (ptx.useLdmatrix == expPtxUseLdm) &&
        (ptx.aRegs == (if mK == 16 || mK == 32 then 4 else 2)) &&
        (ptx.bRegs == (if mK == 16 || mK == 32 then 2 else 1)) &&
        mmaLoopOk &&
        aFragOk &&
        bFragOk &&
        (ptx.fragReuse == fragR) &&
        (ptx.ptxAsm == expAsm) &&
        (ptx.accArray == accArr) &&
        (ptx.mmaOuts == expOuts) &&
        (ptx.mmaIns == expIns) &&
        extraStdOk
    | .rocm, none => true
    | _, _ => false
  let fb := tSpec.fmaBranch
  let accRef (s : Nat) : TargetExpr :=
    .index accArr (.binop "," (.var "__tm") (.binop "," (.var "__tn") (.litI (Int.ofNat s))))
  let va0 : TargetExpr := .index "__va0" (.var "__tm")
  let va1 : TargetExpr := .index "__va1" (.var "__tm")
  let vb0 : TargetExpr := .index "__vb0" (.var "__tn")
  let vb1 : TargetExpr := .index "__vb1" (.var "__tn")
  let expFmas : List (TargetExpr × TargetExpr × TargetExpr × TargetExpr) := [
    (accRef 0, va0, vb0, accRef 0),
    (accRef 1, va0, vb1, accRef 1),
    (accRef 2, va1, vb0, accRef 2),
    (accRef 3, va1, vb1, accRef 3)
  ]
  let expKCur : TargetExpr := .binop "+" (.var "__ks") (.var "__kk")
  let expC0 : TargetExpr := .binop "+" (.binop "+" (.var "__no") (.binop "*" (.var "__tn") (.litI 8))) (.binop "*" (.litI 2) (.var "mt"))
  let expC1 : TargetExpr := .binop "+" (.var "__c0") (.litI 1)
  let cShift : Int := if is1B then 4 else 3
  let cMask : Int := if is1B then 15 else 7
  let fbAOk :=
    if useRegA && is1B then
      let expSrcLn : TargetExpr := .binop "|" (.binop "<<" (.var "mg") (.litI 2)) (.binop ">>" (.binop "&" (.var "__kk") (.litI 15)) (.litI 2))
      let expBsh : TargetExpr := .binop "*" (.binop "&" (.var "__kk") (.litI 3)) (.litI 8)
      let unpackCast := if dt == .f8e4m3 then "from_f8e4m3" else if dt == .f8e5m2 then "from_f8e5m2" else "i32"
      let expVa0R : TargetExpr := .cast unpackCast (.cast "u8" (.binop "&" (.binop ">>" (.var "__uA0") (.var "__bsh")) (.litI 255)))
      let expVa1R : TargetExpr := .cast unpackCast (.cast "u8" (.binop "&" (.binop ">>" (.var "__uA1") (.var "__bsh")) (.litI 255)))
      (fb.regAKtShift == 5) &&
      (fb.regAArray == regA) &&
      targetExprEq expSrcLn fb.regASrcLn &&
      targetExprEq expBsh fb.regABsh &&
      targetExprEq expVa0R fb.va0Expr &&
      targetExprEq expVa1R fb.va1Expr
    else if useRegA then
      let expSrcLn : TargetExpr := .binop "|" (.binop "<<" (.var "mg") (.litI 2)) (.binop ">>" (.binop "&" (.var "__kk") (.litI 7)) (.litI 1))
      let unpackCast := if dt == .bf16 then "from_bf16" else "from_f16"
      let expVa0R : TargetExpr := .cast unpackCast (.cast "u16" (.select (.binop "&" (.var "__kk") (.litI 1)) (.binop ">>" (.var "__uA0") (.litI 16)) (.binop "&" (.var "__uA0") (.litI 65535))))
      let expVa1R : TargetExpr := .cast unpackCast (.cast "u16" (.select (.binop "&" (.var "__kk") (.litI 1)) (.binop ">>" (.var "__uA1") (.litI 16)) (.binop "&" (.var "__uA1") (.litI 65535))))
      let regSrcOk :=
        if !regAF32.isEmpty then
          let kt2 : TargetExpr := .binop "*" (.litI 2) (.var "__kt")
          let kt2p1 : TargetExpr := .binop "+" kt2 (.litI 1)
          let expS0 : TargetExpr := .select (.binop "<" (.var "__kk") (.litI 8)) (f32AccElem kt2 0) (f32AccElem kt2p1 0)
          let expS1 : TargetExpr := .select (.binop "<" (.var "__kk") (.litI 8)) (f32AccElem kt2 2) (f32AccElem kt2p1 2)
          (fb.regAFromF32Acc == regAF32) && targetExprEq expS0 fb.regAShfl0 && targetExprEq expS1 fb.regAShfl1
        else
          (fb.regAArray == regA)
      (fb.regAKtShift == 4) &&
      regSrcOk &&
      targetExprEq expSrcLn fb.regASrcLn &&
      targetExprEq expVa0R fb.va0Expr &&
      targetExprEq expVa1R fb.va1Expr
    else
      let expVa0 := expectedTcGridSmemReadF32 ss sa (if is1B then dt else sdt) slA "__r0" (.var "__k_cur") bk swzA cShift cMask
      let expVa1 := expectedTcGridSmemReadF32 ss sa (if is1B then dt else sdt) slA "__r1" (.var "__k_cur") bk swzA cShift cMask
      checkTargetLoopHdr fb.aLoop "__tm" wmT &&
      targetExprEq expR0 fb.r0Expr &&
      targetExprEq expR1 fb.r1Expr &&
      targetExprEq expVa0 fb.va0Expr &&
      targetExprEq expVa1 fb.va1Expr
  let expVb0 :=
    if transB then expectedTcGridSmemReadF32 ss sb (if is1B then dtB else sdt) slB "__k_cur" (.var "__c0") bn swzB cShift cMask
    else expectedTcGridSmemReadF32 ss sb (if is1B then dtB else sdt) slB "__c0" (.var "__k_cur") bk swzB cShift cMask
  let expVb1 :=
    if transB then expectedTcGridSmemReadF32 ss sb (if is1B then dtB else sdt) slB "__k_cur" (.var "__c1") bn swzB cShift cMask
    else expectedTcGridSmemReadF32 ss sb (if is1B then dtB else sdt) slB "__c1" (.var "__k_cur") bk swzB cShift cMask
  let checkExtraFb (exSpec : String × String × Nat × Bool × Option DType) (efb : TargetTcMmaGridFmaBSpec) : Bool :=
    let (eAcc, eSb, eSwzB, eTransB, eDtBOpt) := exSpec
    let eSdtB := if is1B then (match eDtBOpt with | some d => d | none => dt) else sdt
    let eVb0 :=
      if eTransB then expectedTcGridSmemReadF32 ss eSb eSdtB slB "__k_cur" (.var "__c0") bn eSwzB cShift cMask
      else expectedTcGridSmemReadF32 ss eSb eSdtB slB "__c0" (.var "__k_cur") bk eSwzB cShift cMask
    let eVb1 :=
      if eTransB then expectedTcGridSmemReadF32 ss eSb eSdtB slB "__k_cur" (.var "__c1") bn eSwzB cShift cMask
      else expectedTcGridSmemReadF32 ss eSb eSdtB slB "__c1" (.var "__k_cur") bk eSwzB cShift cMask
    let eAccRef (s : Nat) : TargetExpr :=
      .index eAcc (.binop "," (.var "__tm") (.binop "," (.var "__tn") (.litI (Int.ofNat s))))
    let eFmas : List (TargetExpr × TargetExpr × TargetExpr × TargetExpr) := [
      (eAccRef 0, va0, vb0, eAccRef 0),
      (eAccRef 1, va0, vb1, eAccRef 1),
      (eAccRef 2, va1, vb0, eAccRef 2),
      (eAccRef 3, va1, vb1, eAccRef 3)
    ]
    checkTargetLoopHdr efb.bLoop "__tn" wnT &&
    targetExprEq expC0 efb.c0Expr &&
    targetExprEq expC1 efb.c1Expr &&
    targetExprEq eVb0 efb.vb0Expr &&
    targetExprEq eVb1 efb.vb1Expr &&
    checkTargetLoopHdr efb.fmaMLoop "__tm" wmT &&
    checkTargetLoopHdr efb.fmaNLoop "__tn" wnT &&
    (efb.accArray == eAcc) &&
    checkTcGridFmaListEq eFmas efb.fmas
  let extraFbOk := (extraB.length == fb.extraBTargets.length) &&
    (extraB.zip fb.extraBTargets).all (fun p => checkExtraFb p.1 p.2)
  let fmaOk :=
    (fb.isInt8 == (dt == .i8)) &&
    checkTargetLoopHdr fb.kkLoop "__kk" mK &&
    targetExprEq expKCur fb.kCurExpr &&
    fbAOk &&
    checkTargetLoopHdr fb.bLoop "__tn" wnT &&
    targetExprEq expC0 fb.c0Expr &&
    targetExprEq expC1 fb.c1Expr &&
    targetExprEq expVb0 fb.vb0Expr &&
    targetExprEq expVb1 fb.vb1Expr &&
    checkTargetLoopHdr fb.fmaMLoop "__tm" wmT &&
    checkTargetLoopHdr fb.fmaNLoop "__tn" wnT &&
    (fb.accArray == accArr) &&
    checkTcGridFmaListEq expFmas fb.fmas &&
    extraFbOk
  outerOk && ptxOk && fmaOk

def checkTargetBodyList (arch : TargetArch) (isGpu : Bool) (ss dynOffs : List (String × Nat))
    (isAlg usesCheckedIdiv : Bool)
    (sub : List KStmt → List TargetStmt → Bool) :
    List KStmt → List TargetStmt → Bool
  | [], [] => true
  | .declSmem nm _ elems stages _ dyn _ :: ksRest, .declSmem tnm tdyn telems :: tsRest =>
    let offOrElemsOk :=
      if dyn then telems == lookupSmemStride dynOffs nm
      else telems == elems * stages
    (nm == tnm) && (dyn == tdyn) && offOrElemsOk &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .declScalar nm dt initOpt :: ksRest, .declScalar tty tnm tinitOpt :: tsRest =>
    let initOk := match initOpt, tinitOpt with
      | none, none => true
      | some ki, some ti => targetExprEq (kExprToTargetExpr isGpu ss ki) ti
      | _, _ => false
    (dtypeToCStr dt == tty) && (nm == tnm) && initOk &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .declPtr nm base off dt isC :: ksRest, .declPtr tty tisC tnm tbase toff :: tsRest =>
    (dtypeToCStr dt == tty) && (isC == tisC) && (nm == tnm) && (base == tbase) &&
    targetExprEq (kExprToTargetExpr isGpu ss off) toff &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .declArray nm dt dims initOpt :: ksRest, .declArray tty tnm tdims tinitOpt :: tsRest =>
    let initOk := match initOpt, tinitOpt with
      | none, none => true
      | some ki, some ti => targetExprEq (kExprToTargetExpr isGpu ss ki) ti
      | _, _ => false
    (dtypeToCStr dt == tty) && (nm == tnm) && (dims == tdims) && initOk &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .assign l r :: ksRest, .assign tl tr :: tsRest =>
    targetExprEq (kExprToTargetExpr isGpu ss l) tl &&
    targetExprEq (kExprToTargetExpr isGpu ss r) tr &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .assign l (.fma a b c _) :: ksRest, .accum .fmaAssign td ts :: tsRest =>
    targetExprEq (kExprToTargetExpr isGpu ss l) td &&
    targetExprEq (.fma (kExprToTargetExpr isGpu ss a) (kExprToTargetExpr isGpu ss b) (kExprToTargetExpr isGpu ss c)) ts &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .assign l (.binop "+" a b pt) :: ksRest, .accum .addAssign td ts :: tsRest =>
    targetExprEq (kExprToTargetExpr isGpu ss l) td &&
    targetExprEq (kExprToTargetExpr isGpu ss (.binop "+" a b pt)) ts &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .assign l (.binop "max" a b _) :: ksRest, .accum .maxUpdate td ts :: tsRest =>
    isGpu && kExprEq l a &&
    targetExprEq (kExprToTargetExpr isGpu ss l) td &&
    targetExprEq (kExprToTargetExpr isGpu ss b) ts &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .assign l (.binop "min" a b _) :: ksRest, .accum .minUpdate td ts :: tsRest =>
    isGpu && kExprEq l a &&
    targetExprEq (kExprToTargetExpr isGpu ss l) td &&
    targetExprEq (kExprToTargetExpr isGpu ss b) ts &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .earlyReturn c _ :: ksRest, .earlyReturn tc :: tsRest =>
    targetExprEq (kExprToTargetExpr isGpu ss c) tc &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .ifStmt c _ tb eb :: ksRest, .ifStmt tc ttb teb :: tsRest =>
    targetExprEq (kExprToTargetExpr isGpu ss c) tc &&
    sub tb ttb && sub eb teb &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .loop v s e step body _ _ _ _ _ :: ksRest, .forLoop tv ts te tstep tcmp tbody :: tsRest =>
    (v == tv) && (tcmp == "<") &&
    targetExprEq (kExprToTargetExpr isGpu ss s) ts &&
    targetExprEq (kExprToTargetExpr isGpu ss e) te &&
    targetExprEq (kExprToTargetExpr isGpu ss step) tstep &&
    sub body tbody &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .ctaBarrier :: ksRest, .ctaBarrier :: tsRest =>
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .asyncCommit :: ksRest, ts =>
    match arch, ts with
    | .cuda, .asyncCommit :: tsRest =>
      checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
    | .rocm, _ =>
      checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest ts
    | _, _ => false
  | .asyncWait wg :: ksRest, ts =>
    match arch, ts with
    | .cuda, .asyncWait twg :: tsRest =>
      (wg == twg) &&
      checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
    | .rocm, _ =>
      checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest ts
    | _, _ => false
  | .asyncCopyG2S buf sl r vc gt goff rv cb cbd dt stride swz alG _ _ unpred useI32 colPred :: ksRest, .asyncCopyG2S tSpec :: tsRest =>
    checkAsyncCopySpec arch ss buf sl r vc gt goff rv cb cbd dt stride swz alG unpred useI32 colPred tSpec &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .storeSmem buf sl idx val swzOpt _ _ dt :: ksRest, .storeSmem tbuf tidx tval :: tsRest =>
    let expVal := match dt with
      | .bf16   => TargetExpr.cast "to_bf16" (kExprToTargetExpr isGpu ss val)
      | .f16    => TargetExpr.cast "to_f16" (kExprToTargetExpr isGpu ss val)
      | .f8e4m3 => TargetExpr.cast "to_f8e4m3" (.cast "f32" (kExprToTargetExpr isGpu ss val))
      | .f8e5m2 => TargetExpr.cast "to_f8e5m2" (.cast "f32" (kExprToTargetExpr isGpu ss val))
      | .i8     => TargetExpr.cast "i8" (.cast "to_i8_i32" (.cast "f32" (kExprToTargetExpr isGpu ss val)))
      | .u8     => TargetExpr.cast "u8" (.cast "to_u8_i32" (.cast "f32" (kExprToTargetExpr isGpu ss val)))
      | _       => kExprToTargetExpr isGpu ss val
    (buf == tbuf) &&
    targetExprEq (kStoreSmemIdxTarget isGpu ss buf sl idx swzOpt) tidx &&
    targetExprEq expVal tval &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .storeGmem tn off val dt isAt _ _ :: ksRest, .storeGmem ttn tisAt toff tval :: tsRest =>
    (tn == ttn) && (isAt == tisAt) &&
    targetExprEq (kExprToTargetExpr isGpu ss off) toff &&
    targetExprEq (expectedStoreValTarget isGpu ss isAlg usesCheckedIdiv dt val) tval &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .storeGmemPtr tn off val dt isAt _ _ :: ksRest, .storeGmem ttn tisAt toff tval :: tsRest =>
    (tn == ttn) && (isAt == tisAt) &&
    targetExprEq (.cast "u32" (kExprToTargetExpr isGpu ss off)) toff &&
    targetExprEq (expectedStoreValTarget isGpu ss isAlg usesCheckedIdiv dt val) tval &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .vecLoadPack tn base vidx vw dsts dt :: ksRest, .vecLoad ttn tbase tvidx tdsts tdt :: tsRest =>
    (tn == ttn) && (dt == tdt) && (dsts == tdsts) && (dsts.length == vw) &&
    targetExprEq (kExprToTargetExpr isGpu ss base) tbase &&
    targetExprEq (kExprToTargetExpr isGpu ss vidx) tvidx &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .vecStorePack tn base vidx vw vals _ dt useI32 :: ksRest, .vecStore ttn tbase tvidx tvals tdt :: tsRest =>
    let expVals :=
      if dt == .f8e4m3 || dt == .f8e5m2 || dt == .i8 || dt == .u8 then
        vals.map (fun v => TargetExpr.cast "f32" (kExprToTargetExpr isGpu ss v))
      else
        vals.map (kExprToTargetExpr isGpu ss)
    let expBase :=
      if useI32 then .cast "u32" (kExprToTargetExpr isGpu ss base)
      else kExprToTargetExpr isGpu ss base
    (tn == ttn) && (dt == tdt) && (tvals.length == vw) &&
    targetExprEq expBase tbase &&
    targetExprEq (kExprToTargetExpr isGpu ss vidx) tvidx &&
    targetExprListEq expVals tvals &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .monoidInit km vars :: ksRest, ts =>
    let expected := collectMonoidInitAssigns isGpu ss km.components vars
    if expected.isEmpty then false else
    match matchTargetAssignPrefix expected ts with
    | some tsRest => checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
    | none => false
  | .monoidCombine km dsts srcs fm :: ksRest, ts =>
    let expected := collectMonoidCombineAccums isGpu ss fm km.components dsts srcs
    if expected.isEmpty then false else
    match matchTargetAccumPrefix expected ts with
    | some tsRest => checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
    | none => false
  | .avx2DotAccum acc ltn loff rtn roff klen sw ldt rdt :: ksRest, .accum top td ts :: tsRest =>
    let expOp :=
      if ldt == .bf16 && rdt == .bf16 then TargetAccumOp.dotAccumBF16
      else if ldt == .f16 && rdt == .f16 then TargetAccumOp.dotAccumF16
      else if ldt == .f8e4m3 && rdt == .f8e4m3 then TargetAccumOp.dotAccumF8E4M3
      else if ldt == .f8e5m2 && rdt == .f8e5m2 then TargetAccumOp.dotAccumF8E5M2
      else if ldt == .f8e4m3 && rdt == .f8e5m2 then TargetAccumOp.dotAccumF8E4M3F8E5M2
      else if ldt == .f8e5m2 && rdt == .f8e4m3 then TargetAccumOp.dotAccumF8E5M2F8E4M3
      else if ldt == .i8 && rdt == .i8 then TargetAccumOp.dotAccumI8
      else TargetAccumOp.dotAccum
    let kTail :=
      if expOp == TargetAccumOp.dotAccum then
        TargetExpr.binop "," (kExprToTargetExpr isGpu ss klen) (.litI (Int.ofNat sw))
      else
        kExprToTargetExpr isGpu ss klen
    let expSrc := TargetExpr.binop ","
      (.index ltn (kExprToTargetExpr isGpu ss loff))
      (.binop "," (.index rtn (kExprToTargetExpr isGpu ss roff)) kTail)
    (top == expOp) &&
    targetExprEq (kExprToTargetExpr isGpu ss acc) td &&
    targetExprEq expSrc ts &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .warpReduce km vars _ fm ws subW :: ksRest, .warpReduce tSpec :: tsRest =>
    checkWarpReduceSpec isGpu ss km vars fm ws subW tSpec &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .blockReduce km vars sm blk mode fm ws :: ksRest, .blockReduce tblk tws tsm tSpec :: tsRest =>
    (tblk == blk) && (tws == ws) && (tsm == sm) &&
    checkBlockReduceSpec isGpu ss km vars sm blk mode fm ws tSpec &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .tcMmaTile accs sa sb dt bk wm wn _ :: ksRest, .tcMmaLoop tSpec :: tsRest =>
    checkTcMmaSpec arch ss accs sa sb dt bk wm wn tSpec &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | .tcMmaGrid acc sa sb dt sdt _ bn bk wmT wnT wm wn slA slB _ _ mK swzA swzB uLdm fragR _ _ _ _ regA transB dtBOpt useX4PP regAF32 extraB :: ksRest, .tcMmaGridLoop tSpec :: tsRest =>
    checkTcMmaGridSpec arch ss acc sa sb dt sdt bn bk wmT wnT wm wn slA slB mK swzA swzB uLdm fragR regA transB dtBOpt useX4PP regAF32 extraB tSpec &&
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv sub ksRest tsRest
  | _, _ => false

def checkTargetBodyDepth (arch : TargetArch) (isGpu : Bool) (ss dynOffs : List (String × Nat))
    (isAlg usesCheckedIdiv : Bool) : Nat → List KStmt → List TargetStmt → Bool
  | 0, _, _ => false
  | d + 1, ks, ts =>
    checkTargetBodyList arch isGpu ss dynOffs isAlg usesCheckedIdiv
      (checkTargetBodyDepth arch isGpu ss dynOffs isAlg usesCheckedIdiv d) ks ts

def matchAssumeGuardsPrefix : List KAssumeClause → List TargetStmt → Option (List TargetStmt)
  | [], ts => some ts
  | cl :: rest, .earlyReturn tc :: tsRest =>
    let expCond : Option TargetExpr :=
      if cl.op == "mod" then
        some (.binop "!=" (.binop "%" (.var cl.dim) (.litI (Int.ofNat cl.value))) (.litI 0))
      else if cl.op == "ge" then
        some (.binop "<" (.var cl.dim) (.litI (Int.ofNat cl.value)))
      else none
    match expCond with
    | some ec =>
      if targetExprEq ec tc then matchAssumeGuardsPrefix rest tsRest else none
    | none => none
  | _ :: _, _ => none

def checkTargetBodyMatch (kir : KProgram) (tgt : TargetModule) : Bool :=
  let arch := kir.launch.target
  let isGpu := match arch with | .cpu => false | _ => true
  let ss := collectSmemStrides kir.body
  let dynOffs := collectDynSmemOffsets kir.body
  let isAlg := kirIsAlg kir
  let usesCheckedIdiv := kStmtsUsesCheckedIdiv kir.body
  match matchAssumeGuardsPrefix kir.assumptions tgt.body with
  | none => false
  | some bodyNoAssume =>
    checkTargetBodyDepth arch isGpu ss dynOffs isAlg usesCheckedIdiv 32 kir.body bodyNoAssume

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

/-- Exact expected C/C++ ABI type string for a single kernel parameter. -/
def expectedParamAbiType (isMutable : Bool) (p : ParamSpec) : String :=
  let ct := dtypeToCStr p.dtype
  if p.shape.isEmpty then ct
  else if isMutable then ct ++ "*"
  else "const " ++ ct ++ "*"

/-- Exact expected ordered `(normalizedCType, paramName)` ABI signature for `kir`
    (covering EVERY input, state, output, and `int` dimension parameter!). -/
def expectedTargetAbiParams (kir : KProgram) : List (String × String) :=
  kir.inputs.map (fun p => (expectedParamAbiType false p, p.name)) ++
  kir.states.map (fun p => (expectedParamAbiType true p, p.name)) ++
  kir.outputs.map (fun p => (expectedParamAbiType true p, p.name)) ++
  kir.dimArgs.map (fun d => ("int", d))

private def addUniqueStrT (nm : String) (xs : List String) : List String :=
  if xs.contains nm then xs else nm :: xs

private def mergeStrsT (dst src : List String) : List String :=
  src.foldl (fun acc x => addUniqueStrT x acc) dst

private def removeStrT (nm : String) (xs : List String) : List String :=
  if xs.contains nm then xs.filter (· != nm) else xs

private def isWarpUniformDivisorT (ws : Nat) (d : Int) : Bool :=
  if ws == 32 then d == 32 || d == 64 || (d > 0 && d % 32 == 0)
  else if ws == 64 then d == 64 || (d > 0 && d % 64 == 0)
  else ws > 0 && d >= Int.ofNat ws && d % Int.ofNat ws == 0

private def isWarpUniformShiftT (ws : Nat) (sh : Int) : Bool :=
  if ws == 32 then sh >= 5
  else if ws == 64 then sh >= 6
  else if ws == 16 then sh >= 4
  else if ws == 8 then sh >= 3
  else if ws == 4 then sh >= 2
  else if ws == 2 then sh >= 1
  else false

private def isTidAliasTargetExpr (tidAliases : List String) : TargetExpr → Bool
  | .var nm => tidAliases.contains nm
  | .cast _ (.var nm) => tidAliases.contains nm
  | .cast _ (.cast _ (.var nm)) => tidAliases.contains nm
  | _ => false

/-- Recognize warp-uniform linear thread-ID quotients (`tid / ws`, `tid >> log2(ws)`,
    `threadIdx.x / ws`, `threadIdx.x >> log2(ws)`, or multiples thereof) in emitted
    target expressions: CTA-divergent (`.cta`) but NOT warp-divergent (`.warp`). -/
def isWarpUniformQuotientTarget (ws : Nat) (tidAliases : List String) : TargetExpr → Bool
  | .binop "/" lhs (.litI d) | .binop "floordiv" lhs (.litI d) =>
    isTidAliasTargetExpr tidAliases lhs && isWarpUniformDivisorT ws d
  | .binop ">>" lhs (.litI sh) | .binop "shr" lhs (.litI sh) =>
    isTidAliasTargetExpr tidAliases lhs && isWarpUniformShiftT ws sh
  | _ => false

/-- Single-pass 3-level transitive divergence lattice on `TargetExpr`.
    Short-circuits immediately at `.warp` and fails closed (`.warp`) on fuel exhaustion. -/
def targetExprDivLevelD (ws : Nat) (tidAliases : List String) :
    Nat → List String → List String → TargetExpr → DivLv
  | 0, _, _, _ => .warp
  | d + 1, warpDiv, ctaOnly, e =>
    match e with
    | .litF _ | .litI _ | .litB _ | .unknown => .unif
    | .var nm =>
      if warpDiv.contains nm then .warp
      else if ctaOnly.contains nm then .cta
      else .unif
    | .index base idx =>
      if warpDiv.contains base then .warp
      else
        let baseLv := if ctaOnly.contains base then DivLv.cta else .unif
        baseLv.join (targetExprDivLevelD ws tidAliases d warpDiv ctaOnly idx)
    | .index2 base i0 i1 =>
      if warpDiv.contains base then .warp
      else
        let b0 := if ctaOnly.contains base then DivLv.cta else .unif
        match b0.join (targetExprDivLevelD ws tidAliases d warpDiv ctaOnly i0) with
        | .warp => .warp
        | b1 => b1.join (targetExprDivLevelD ws tidAliases d warpDiv ctaOnly i1)
    | .cast _ a | .unop _ a => targetExprDivLevelD ws tidAliases d warpDiv ctaOnly a
    | .binop op l r =>
      if (op == "/" || op == "floordiv" || op == ">>" || op == "shr") &&
         isWarpUniformQuotientTarget ws tidAliases e then .cta
      else
        match targetExprDivLevelD ws tidAliases d warpDiv ctaOnly l with
        | .warp => .warp
        | ll => ll.join (targetExprDivLevelD ws tidAliases d warpDiv ctaOnly r)
    | .fma a b c =>
      match targetExprDivLevelD ws tidAliases d warpDiv ctaOnly a with
      | .warp => .warp
      | la =>
        match la.join (targetExprDivLevelD ws tidAliases d warpDiv ctaOnly b) with
        | .warp => .warp
        | lb => lb.join (targetExprDivLevelD ws tidAliases d warpDiv ctaOnly c)
    | .select c t f =>
      match targetExprDivLevelD ws tidAliases d warpDiv ctaOnly c with
      | .warp => .warp
      | lc =>
        match lc.join (targetExprDivLevelD ws tidAliases d warpDiv ctaOnly t) with
        | .warp => .warp
        | lt => lt.join (targetExprDivLevelD ws tidAliases d warpDiv ctaOnly f)
    | .letExpr _ bs res =>
      let (w', c') := bs.foldl (fun (w, c) b =>
        match targetExprDivLevelD ws tidAliases d w c b.2.2 with
        | .warp => (addUniqueStrT b.2.1 w, c)
        | .cta  => (w, addUniqueStrT b.2.1 c)
        | .unif => (w, c)) (warpDiv, ctaOnly)
      targetExprDivLevelD ws tidAliases d w' c' res
    | .call _ args =>
      args.foldl (fun lv a =>
        match lv with
        | .warp => .warp
        | _ => lv.join (targetExprDivLevelD ws tidAliases d warpDiv ctaOnly a)) .unif

def isWarpCollectiveCallName (fn : String) : Bool :=
  fn == "__shfl_sync" || fn == "__shfl_down_sync" || fn == "__shfl_xor_sync" ||
  fn == "__shfl_up_sync" || fn == "__shfl" || fn == "__shfl_down" || fn == "__shfl_xor"

/-- Enforce uniform warp participation for full-mask collectives directly on parsed emitted
    target expressions: REJECTS any `__shfl_sync` inside a ternary `? :` arm, short-circuit
    `&&`/`||` RHS, or lane-varying `if` branch! -/
def targetExprUniformCollectivesD : Nat → Bool → TargetExpr → Bool
  | 0, _, _ => false
  | d + 1, inDiv, e =>
    match e with
    | .litF _ | .litI _ | .litB _ | .var _ | .unknown => true
    | .index _ i => targetExprUniformCollectivesD d inDiv i
    | .index2 _ i j => targetExprUniformCollectivesD d inDiv i && targetExprUniformCollectivesD d inDiv j
    | .cast _ a | .unop _ a => targetExprUniformCollectivesD d inDiv a
    | .binop op l r =>
      if op == "&&" || op == "||" then
        targetExprUniformCollectivesD d inDiv l && targetExprUniformCollectivesD d true r
      else
        targetExprUniformCollectivesD d inDiv l && targetExprUniformCollectivesD d inDiv r
    | .fma a b c =>
      targetExprUniformCollectivesD d inDiv a && targetExprUniformCollectivesD d inDiv b &&
      targetExprUniformCollectivesD d inDiv c
    | .select c t f =>
      targetExprUniformCollectivesD d inDiv c &&
      targetExprUniformCollectivesD d true t &&
      targetExprUniformCollectivesD d true f
    | .letExpr _ bs res =>
      bs.all (fun b => targetExprUniformCollectivesD d inDiv b.2.2) &&
      targetExprUniformCollectivesD d inDiv res
    | .call fn args =>
      if isWarpCollectiveCallName fn then
        (!inDiv) && args.all (targetExprUniformCollectivesD d false)
      else
        args.all (targetExprUniformCollectivesD d inDiv)

def targetExprUniformCollectives (inDiv : Bool) (e : TargetExpr) : Bool :=
  targetExprUniformCollectivesD 64 inDiv e

/-- Block-scoped state for fast transitive warp- and CTA-level divergence dataflow analysis on `TargetModule`. -/
structure TargetDivState where
  warpDiv     : List String
  ctaOnly     : List String
  tidAliases  : List String
  smemBufs    : List String := []
  locals      : List String := []
  mutW        : List String := []
  mutC        : List String := []
  inWarpDiv   : Bool := false
  inCtaDiv    : Bool := false
  hasEarlyRet : Bool := false
  ok          : Bool := true
  deriving Repr

def initTargetDivState : TargetDivState :=
  { warpDiv    := ["threadIdx.x", "threadIdx.y", "threadIdx.z", "tid", "lane", "mt", "mg"]
    ctaOnly    := ["wid", "warp_id", "warp_m", "warp_n"]
    tidAliases := ["threadIdx.x", "tid"] }

private def tRecordMut (st : TargetDivState) (nm : String) (lv : DivLv) : TargetDivState :=
  match lv with
  | .warp =>
    let w' := addUniqueStrT nm st.warpDiv
    let mw' := if st.locals.contains nm then st.mutW else addUniqueStrT nm st.mutW
    { st with warpDiv := w', mutW := mw' }
  | .cta =>
    if st.warpDiv.contains nm then st
    else
      let c' := addUniqueStrT nm st.ctaOnly
      let mc' := if st.locals.contains nm then st.mutC else addUniqueStrT nm st.mutC
      { st with ctaOnly := c', mutC := mc' }
  | .unif => st

private def tRecordDecl (st : TargetDivState) (nm : String) (lv : DivLv) (isTidA : Bool) : TargetDivState :=
  let ta' := if isTidA then addUniqueStrT nm st.tidAliases else removeStrT nm st.tidAliases
  let loc' := nm :: st.locals
  match lv with
  | .warp => { st with warpDiv := addUniqueStrT nm st.warpDiv, locals := loc', tidAliases := ta' }
  | .cta  => { st with ctaOnly := addUniqueStrT nm st.ctaOnly, locals := loc', tidAliases := ta' }
  | .unif => { st with locals := loc', tidAliases := ta' }

private def tApplyOuterMuts (st : TargetDivState) (mW mC : List String) : TargetDivState :=
  let st1 := mW.foldl (fun acc nm => tRecordMut acc nm .warp) st
  mC.foldl (fun acc nm => tRecordMut acc nm .cta) st1

private def tCurDivLv (st : TargetDivState) : DivLv :=
  if st.inWarpDiv then .warp else if st.inCtaDiv then .cta else .unif

private def tAlreadyTopMut (st : TargetDivState) (nm : String) : Bool :=
  st.warpDiv.contains nm && (st.locals.contains nm || st.mutW.contains nm)

private def targetTaintAssign (ws : Nat) (st : TargetDivState) (lhs rhs : TargetExpr) : TargetDivState :=
  match lhs with
  | .var nm =>
    if tAlreadyTopMut st nm && !st.tidAliases.contains nm then st
    else
      let baseLv := tCurDivLv st
      let rhsLv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly rhs)
      let isTidA := (!st.inWarpDiv) && (!st.inCtaDiv) && isTidAliasTargetExpr st.tidAliases rhs
      let st1 := tRecordMut st nm rhsLv
      { st1 with tidAliases := if isTidA then addUniqueStrT nm st1.tidAliases else removeStrT nm st1.tidAliases }
  | .index arr idx =>
    if tAlreadyTopMut st arr then st
    else
      let baseLv := tCurDivLv st
      let rhsLv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly rhs)
      let lv : DivLv := match rhsLv with
        | .warp => .warp
        | _ => rhsLv.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly idx)
      tRecordMut st arr lv
  | .index2 arr i0 i1 =>
    if tAlreadyTopMut st arr then st
    else
      let baseLv := tCurDivLv st
      let rhsLv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly rhs)
      let lv : DivLv := match rhsLv with
        | .warp => .warp
        | _ =>
          match rhsLv.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly i0) with
          | .warp => .warp
          | l1 => l1.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly i1)
      tRecordMut st arr lv
  | .binop "," l r =>
    let st1 := targetTaintAssign ws st l rhs
    targetTaintAssign ws st1 r rhs
  | _ => st

def targetStmtDivCheckD (ws : Nat) (rec : TargetDivState → List TargetStmt → TargetDivState)
    (st : TargetDivState) (stmt : TargetStmt) : TargetDivState :=
  if !st.ok then st
  else
    match stmt with
    | .declScalar _ nm (some e) =>
      let eOk := targetExprUniformCollectives st.inWarpDiv e
      let baseLv := tCurDivLv st
      let lv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly e)
      let isTidA := (!st.inWarpDiv) && (!st.inCtaDiv) && isTidAliasTargetExpr st.tidAliases e
      let st1 := tRecordDecl st nm lv isTidA
      { st1 with ok := st.ok && eOk }
    | .declScalar _ nm none =>
      tRecordDecl st nm (tCurDivLv st) false
    | .declPtr _ _ nm base off =>
      let eOk := targetExprUniformCollectives st.inWarpDiv off
      let baseLv : DivLv :=
        if st.inWarpDiv || st.warpDiv.contains base then .warp
        else if st.inCtaDiv || st.ctaOnly.contains base then .cta
        else .unif
      let lv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly off)
      let st1 := tRecordDecl st nm lv false
      { st1 with ok := st.ok && eOk }
    | .declArray _ nm _ (some e) =>
      let eOk := targetExprUniformCollectives st.inWarpDiv e
      let baseLv := tCurDivLv st
      let lv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly e)
      let st1 := tRecordDecl st nm lv false
      { st1 with ok := st.ok && eOk }
    | .declArray _ nm _ none =>
      tRecordDecl st nm (tCurDivLv st) false
    | .declSmem nm _ _ =>
      { st with smemBufs := addUniqueStrT nm st.smemBufs }
    | .assign l r =>
      let eOk := targetExprUniformCollectives st.inWarpDiv l && targetExprUniformCollectives st.inWarpDiv r
      let st1 := targetTaintAssign ws st l r
      { st1 with ok := st.ok && eOk }
    | .accum _ d s =>
      let eOk := targetExprUniformCollectives st.inWarpDiv d && targetExprUniformCollectives st.inWarpDiv s
      let st1 := targetTaintAssign ws st d s
      { st1 with ok := st.ok && eOk }
    | .earlyReturn c =>
      let eOk := targetExprUniformCollectives st.inWarpDiv c
      let cLv := if st.inWarpDiv then DivLv.warp
                 else targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly c
      let wDiv' := st.inWarpDiv || (cLv == .warp)
      let cDiv' := st.inCtaDiv || wDiv' || (cLv != .unif)
      { st with inWarpDiv := wDiv', inCtaDiv := cDiv', hasEarlyRet := true, ok := st.ok && eOk }
    | .ifStmt c tb eb =>
      let condOk := targetExprUniformCollectives st.inWarpDiv c
      let cLv := if st.inWarpDiv then DivLv.warp
                 else targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly c
      let wDiv' := st.inWarpDiv || (cLv == .warp)
      let cDiv' := st.inCtaDiv || wDiv' || (cLv != .unif)
      let stIn : TargetDivState := {
        warpDiv     := st.warpDiv
        ctaOnly     := st.ctaOnly
        tidAliases  := st.tidAliases
        smemBufs    := st.smemBufs
        locals      := []
        mutW        := []
        mutC        := []
        inWarpDiv   := wDiv'
        inCtaDiv    := cDiv'
        hasEarlyRet := false
        ok          := st.ok && condOk }
      let stT := rec stIn tb
      if eb.isEmpty then
        let stOut := tApplyOuterMuts st stT.mutW stT.mutC
        { stOut with
          inWarpDiv   := st.inWarpDiv || (wDiv' && stT.hasEarlyRet)
          inCtaDiv    := st.inCtaDiv || (cDiv' && stT.hasEarlyRet)
          hasEarlyRet := st.hasEarlyRet || stT.hasEarlyRet
          ok          := stT.ok }
      else
        let stE := rec { stIn with ok := stT.ok } eb
        let anyRet := stT.hasEarlyRet || stE.hasEarlyRet
        let stOut := tApplyOuterMuts (tApplyOuterMuts st stT.mutW stT.mutC) stE.mutW stE.mutC
        { stOut with
          inWarpDiv   := st.inWarpDiv || (wDiv' && anyRet)
          inCtaDiv    := st.inCtaDiv || (cDiv' && anyRet)
          hasEarlyRet := st.hasEarlyRet || anyRet
          ok          := stE.ok }
    | .forLoop lvar s e stp _ body =>
      let hdrExprOk :=
        targetExprUniformCollectives st.inWarpDiv s &&
        targetExprUniformCollectives st.inWarpDiv e &&
        targetExprUniformCollectives st.inWarpDiv stp
      let baseLv := tCurDivLv st
      let hdrLv : DivLv := match baseLv with
        | .warp => .warp
        | _ =>
          match baseLv.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly s) with
          | .warp => .warp
          | l1 =>
            match l1.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly e) with
            | .warp => .warp
            | l2 => l2.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly stp)
      let hdrW := hdrLv == .warp
      let hdrC := hdrLv != .unif
      let mkPass (w c : List String) (okIn : Bool) : TargetDivState := {
        warpDiv     := if hdrW then addUniqueStrT lvar w else w
        ctaOnly     := if !hdrW && hdrC then addUniqueStrT lvar c else c
        tidAliases  := removeStrT lvar st.tidAliases
        smemBufs    := st.smemBufs
        locals      := [lvar]
        mutW        := []
        mutC        := []
        inWarpDiv   := hdrW
        inCtaDiv    := hdrC
        hasEarlyRet := false
        ok          := okIn }
      let st1 := rec (mkPass st.warpDiv st.ctaOnly (st.ok && hdrExprOk)) body
      let w1 := mergeStrsT st.warpDiv st1.mutW
      let c1 := mergeStrsT st.ctaOnly st1.mutC
      let grew1 := w1.length != st.warpDiv.length || c1.length != st.ctaOnly.length
      let (w2, c2, ok2, mutW2, mutC2, grew2) :=
        if st1.ok && grew1 then
          let st2 := rec (mkPass w1 c1 true) body
          let wn := mergeStrsT w1 st2.mutW
          let cn := mergeStrsT c1 st2.mutC
          (wn, cn, st2.ok, mergeStrsT st1.mutW st2.mutW, mergeStrsT st1.mutC st2.mutC,
           wn.length != w1.length || cn.length != c1.length)
        else (w1, c1, st1.ok, st1.mutW, st1.mutC, false)
      let (ok3, mutW3, mutC3) :=
        if ok2 && grew2 then
          let st3 := rec (mkPass w2 c2 true) body
          (st3.ok, mergeStrsT mutW2 st3.mutW, mergeStrsT mutC2 st3.mutC)
        else (ok2, mutW2, mutC2)
      let stOut := tApplyOuterMuts st mutW3 mutC3
      { stOut with ok := ok3 }
    | .storeGmem _ _ off v =>
      { st with ok := st.ok && targetExprUniformCollectives st.inWarpDiv off && targetExprUniformCollectives st.inWarpDiv v }
    | .storeSmem buf ix v =>
      let eOk := targetExprUniformCollectives st.inWarpDiv ix && targetExprUniformCollectives st.inWarpDiv v
      let st1 := if tAlreadyTopMut st buf then st else tRecordMut st buf (tCurDivLv st)
      { st1 with ok := st.ok && eOk }
    | .asyncCopyG2S spec =>
      if tAlreadyTopMut st spec.bufName then st else tRecordMut st spec.bufName (tCurDivLv st)
    | .vecLoad tn bo vi dsts _ =>
      let eOk := targetExprUniformCollectives st.inWarpDiv bo && targetExprUniformCollectives st.inWarpDiv vi
      let baseLv : DivLv :=
        if st.inWarpDiv || st.warpDiv.contains tn then .warp
        else if st.inCtaDiv || st.ctaOnly.contains tn then .cta
        else .unif
      let lv : DivLv := match baseLv with
        | .warp => .warp
        | _ =>
          match baseLv.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly bo) with
          | .warp => .warp
          | l1 => l1.join (targetExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly vi)
      let st1 := dsts.foldl (fun acc nm => tRecordDecl acc nm lv false) st
      { st1 with ok := st.ok && eOk }
    | .vecStore _ bo vi vals _ =>
      let eOk :=
        targetExprUniformCollectives st.inWarpDiv bo && targetExprUniformCollectives st.inWarpDiv vi &&
        vals.all (targetExprUniformCollectives st.inWarpDiv)
      { st with ok := st.ok && eOk }
    | .ctaBarrier =>
      -- A uniform CTA barrier synchronizes all `__shared__` buffers across every thread in the CTA:
      -- post-barrier loads from a synchronized SMEM buffer at a uniform index are CTA-uniform,
      -- while loads at thread-varying indices still inherit the index divergence and thread-local
      -- `declArray` buffers remain tainted.
      let ok' := st.ok && !st.inCtaDiv
      if ok' && !st.inWarpDiv then
        let w' := st.warpDiv.filter (fun nm => !st.smemBufs.contains nm)
        let c' := st.ctaOnly.filter (fun nm => !st.smemBufs.contains nm)
        { st with warpDiv := w', ctaOnly := c', ok := true }
      else
        { st with ok := ok' }
    | .asyncCommit | .asyncWait _ | .blockReduce _ _ _ _ =>
      { st with ok := st.ok && !st.inCtaDiv }
    | .warpReduce _ | .tcMmaLoop _ | .tcMmaGridLoop _ =>
      { st with ok := st.ok && !st.inWarpDiv }
    | .unknownStmt _ => st

def targetStmtsDivCheckD (ws : Nat) : Nat → TargetDivState → List TargetStmt → TargetDivState
  | 0, st, _ => { st with ok := false }
  | d + 1, st, stmts => stmts.foldl (targetStmtDivCheckD ws (targetStmtsDivCheckD ws d)) st

def checkTargetUniformCollectives (tgt : TargetModule) : Bool :=
  match tgt.arch with
  | .cpu => true
  | _    => (targetStmtsDivCheckD tgt.launchWaveSize 32 initTargetDivState tgt.body).ok

/-- Master decidable translation validator for emitted CPU C++ / CUDA `.cu` / ROCm `.hip`
    target source modules (enforcing FULL lockstep control-flow, loop bounds/strides,
    branches, declarations, reductions, vector dtypes, stores, exact ABI types, uniform
    warp collectives, and hardware/FP contracts)! -/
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
    decide (tgt.dimNames = kir.dimArgs) &&
    decide (tgt.abiParams = expectedTargetAbiParams kir)
  let storesOk := checkTargetStoresMatch kir tgt
  let accumsOk := checkTargetAccumsMatch kir tgt
  let declsOk  := checkTargetDeclsMatch kir tgt
  let bodyOk   := checkTargetBodyMatch kir tgt
  let unifOk   := checkTargetUniformCollectives tgt
  archOk && launchOk && ptxOk && waveMaskOk && barrierOk && fpOk && abiOk &&
    storesOk && accumsOk && declsOk && bodyOk && unifOk

/-- **Target Module Emission Soundness Theorem**:
    Whenever `validateTargetModule kir tgt fp hw = true`:
    1. Emitted target architecture & launch geometry match `kir` and satisfy `hw.checkLaunch`,
    2. If `hw.forbidPtxAsm = true` (all CPU and ROCm targets), `tgt.hasPtxAsm = false`,
    3. Every wavefront/warp shuffle mask literal equals `expectedWaveMask tgt.launchWaveSize`,
    4. Emitted `__syncthreads()` count equals `expectedTargetBarriersKIR kir`,
    5. Fast-math intrinsics and `atomicAdd` obey `fp` (both forbidden under `fp.mode = .exact`),
    6. Kernel ABI parameter names, dimension argument names, AND exact C/C++ parameter types match `kir`,
    7. Every declared output tensor is written and every emitted store evaluates identically
       to an executable KIR store on BOTH its LHS offset AND ordered RHS value (including casts!),
    8. Every emitted reduction / monoid-combine / dot-accum / accumulator update matches `kir`
       with identical accumulation operator and evaluated destination/source expressions,
    9. Every emitted float scalar declaration evaluates identically to `kir`,
    10. The ENTIRE emitted control-flow & statement body `tgt.body` matches `kir.body` in
        lockstep (`checkTargetBodyMatch kir tgt = true`), verifying every loop's induction
        variable, start, `<` comparison, end, **stride**, branch condition, early return,
        vector load/store dtype, monoid init/combine, full GPU warp/block reduction
        (operators, strides, SMEM indices, barriers, broadcasts), and store with zero unrecognised statements! -/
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
        evalTargetExpr M env kd.2 = evalTargetExpr M env td.2)) ∧
    checkTargetBodyMatch kir tgt = true ∧
    tgt.abiParams = expectedTargetAbiParams kir := by
  unfold validateTargetModule checkTargetStoresMatch checkTargetAccumsMatch checkTargetDeclsMatch at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hArch1, hArch2⟩, ⟨⟨⟨hWave, hThr⟩, hSmem⟩, hLaunch⟩⟩, hPtx⟩, hMasks⟩, hBar⟩,
    ⟨⟨hFast, hAt⟩, hExactFp⟩⟩, ⟨⟨hParams, hDims⟩, hAbi⟩⟩, ⟨⟨hAllW, hEveryT⟩, _⟩⟩, ⟨hEveryAcc, _⟩⟩, ⟨hEveryDecl, _⟩⟩, hBody⟩, _hUnif⟩
  refine ⟨hArch1, hArch2, hLaunch, ?_, ?_, hBar, ?_, ?_, ?_, hParams, hDims, ?_, ?_, ?_, ?_, hBody, hAbi⟩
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

/-! ### 4. Authoritative Target Control-Flow Operational Semantics & Big-Step Simulation -/

-- Operational evaluator for structured `TargetExpr` directly on `MLKIRState V`
-- (matching C++17 evaluation semantics: lazy `&&`/`||`/ternary, branch-local lambdas,
-- exact integer arithmetic & comparisons, safe indexing, and global tensor loads).
mutual
def evalTargetKExpr {V : Type} (M : ArithModel V) (st : MLKIRState V) (e : TargetExpr) :
    ExecResult (KVal V) :=
  match e with
  | .litF r => .ok (.vF (M.ofRat r))
  | .litI n => .ok (.vI n)
  | .litB b => .ok (.vB b)
  | .var nm =>
    match lookupAssoc st.env nm with
    | some v => .ok v
    | none   =>
      match st.inputs.readAt nm 0 with
      | some v => .ok (.vF v)
      | none   => .ok (.vI (Int.ofNat (st.dims.lookup nm)))
  | .index tn idxE =>
    match evalTargetKExpr M st idxE with
    | .fault k => .fault k
    | .ok (.vI oi) =>
      if oi < 0 then .fault .boundsFault
      else
        match st.inputs.readAt tn oi.toNat with
        | some v => .ok (.vF v)
        | none   => .fault .boundsFault
    | _ => .fault .domainFault
  | .cast ty a =>
    match evalTargetKExpr M st a with
    | .fault k => .fault k
    | .ok (.vF v) =>
      if ty == "i32" then .ok (.vI (M.toInt v))
      else if ty == "f32" then .ok (.vF v)
      else .fault .domainFault
    | .ok (.vI i) =>
      if ty == "f32" then .ok (.vF (M.ofInt i))
      else if ty == "i32" then .ok (.vI i)
      else .fault .domainFault
    | _ => .fault .domainFault
  | .unop op a =>
    match evalTargetKExpr M st a with
    | .fault k => .fault k
    | .ok av =>
      if op == "!" then
        match av with | .vB bv => .ok (.vB (!bv)) | _ => .fault .domainFault
      else
        match parseKUnOp op, av with
        | some uop, .vF fv =>
          match M.unop uop fv with | some r => .ok (.vF r) | none => .fault .domainFault
        | some .neg, .vI iv => .ok (.vI (-iv))
        | _, _ => .fault .domainFault
  | .binop op l r =>
    match evalTargetKExpr M st l with
    | .fault k => .fault k
    | .ok lv =>
      if op == "&&" then
        match lv with
        | .vB false => .ok (.vB false)
        | .vB true =>
          match evalTargetKExpr M st r with
          | .fault k => .fault k
          | .ok (.vB rb) => .ok (.vB rb)
          | _ => .fault .domainFault
        | _ => .fault .domainFault
      else if op == "||" then
        match lv with
        | .vB true => .ok (.vB true)
        | .vB false =>
          match evalTargetKExpr M st r with
          | .fault k => .fault k
          | .ok (.vB rb) => .ok (.vB rb)
          | _ => .fault .domainFault
        | _ => .fault .domainFault
      else if op == "clamp_idx" || op == "wrap_idx" then
        match lv with
        | .vI iv =>
          match evalTargetKExpr M st r with
          | .fault k => .fault k
          | .ok (.vI bv) =>
            let sop := if op == "clamp_idx" then SafeIdxOp.clampIdx else SafeIdxOp.wrapIdx
            .ok (.vI (Int.ofNat (evalSafeIdx sop iv bv.toNat)))
          | _ => .fault .domainFault
        | _ => .fault .domainFault
      else
        match evalTargetKExpr M st r with
        | .fault k => .fault k
        | .ok rv =>
          match parseKCmpOp op with
          | some cop =>
            match lv, rv with
            | .vF a, .vF b => .ok (.vB (M.cmp cop a b))
            | .vI a, .vI b => .ok (.vB (evalIntCmp cop a b))
            | _, _ => .fault .domainFault
          | none =>
            match parseKBinOp op with
            | some bop =>
              match lv, rv with
              | .vF a, .vF b =>
                match M.binop bop a b with
                | some res => .ok (.vF res)
                | none => .fault .domainFault
              | .vI a, .vI b =>
                match bop with
                | .add => .ok (.vI (a + b))
                | .sub => .ok (.vI (a - b))
                | .mul => .ok (.vI (a * b))
                | .div => if b == 0 then .fault .domainFault else .ok (.vI (a / b))
                | .floorDiv => if b == 0 then .fault .domainFault else .ok (.vI (Int.fdiv a b))
                | .mod => if b == 0 then .fault .domainFault else .ok (.vI (Int.fmod a b))
                | _ => .fault .domainFault
              | _, _ => .fault .domainFault
            | none => .fault .domainFault
  | .select c t f =>
    match evalTargetKExpr M st c with
    | .fault k => .fault k
    | .ok (.vB b) => if b then evalTargetKExpr M st t else evalTargetKExpr M st f
    | _ => .fault .domainFault
  | .letExpr _ binds res =>
    match evalTargetKLetBinds M st binds with
    | .fault k => .fault k
    | .ok stLoc => evalTargetKExpr M stLoc res
  | _ => .fault .domainFault
termination_by sizeOf e

def evalTargetKLetBinds {V : Type} (M : ArithModel V) (st : MLKIRState V)
    (binds : List (String × String × TargetExpr)) : ExecResult (MLKIRState V) :=
  match binds with
  | [] => .ok st
  | (_, nm, rhs) :: rest =>
    match evalTargetKExpr M st rhs with
    | .fault k => .fault k
    | .ok v    => evalTargetKLetBinds M (st.setVar nm v) rest
termination_by sizeOf binds
end

-- Authoritative operational semantics for structured `TargetStmt` control flow
-- (executing REAL loop bounds, `<` check, and **step**, branches, early returns,
-- scalar declarations, assignments, and global output stores!).
mutual
def evalTargetStmt {V : Type} (M : ArithModel V) (st : MLKIRState V) (s : TargetStmt) :
    ExecResult (MLKIRState V) :=
  if st.returned then .ok st else
  match s with
  | .declScalar _ nm (some init) =>
    match evalTargetKExpr M st init with
    | .fault k => .fault k
    | .ok v    => .ok (st.setVar nm v)
  | .declScalar tty nm none =>
    let dft : KVal V :=
      if tty == "int" || tty == "u64" || tty == "uint64_t" then .vI 0
      else if tty == "bool" then .vB false
      else .vF M.zero
    .ok (st.setVar nm dft)
  | .assign (.var nm) rhs =>
    match evalTargetKExpr M st rhs with
    | .fault k => .fault k
    | .ok v    => .ok (st.updateVar nm v)
  | .accum .addAssign (.var nm) rhs =>
    match evalTargetKExpr M st rhs with
    | .fault k => .fault k
    | .ok v    => .ok (st.updateVar nm v)
  | .earlyReturn c =>
    match evalTargetKExpr M st c with
    | .fault k => .fault k
    | .ok (.vB true)  => .ok { st with returned := true }
    | .ok (.vB false) => .ok st
    | _ => .fault .domainFault
  | .ifStmt c tb eb =>
    match evalTargetKExpr M st c with
    | .fault k => .fault k
    | .ok (.vB b) =>
      if b then
        match evalTargetStmts M st tb with
        | .fault k => .fault k
        | .ok st2  => .ok { st2 with env := st.env }
      else
        match evalTargetStmts M st eb with
        | .fault k => .fault k
        | .ok st2  => .ok { st2 with env := st.env }
    | _ => .fault .domainFault
  | .forLoop var startE endE stepE cmpOp body =>
    if cmpOp != "<" then .fault .domainFault else
    match evalTargetKExpr M st startE with
    | .fault k => .fault k
    | .ok (.vI sv) =>
      match evalTargetKExpr M st endE with
      | .fault k => .fault k
      | .ok (.vI ev) =>
        match evalTargetKExpr M st stepE with
        | .fault k => .fault k
        | .ok (.vI stpv) =>
          match loopTripCount sv ev stpv with
          | none => .fault .domainFault
          | some trips => evalTargetLoopIter M st var body sv stpv trips
        | .ok _ => .fault .domainFault
      | .ok _ => .fault .domainFault
    | .ok _ => .fault .domainFault
  | .storeGmem tn isAt offE valE =>
    match evalTargetKExpr M st offE with
    | .fault k => .fault k
    | .ok (.vI oi) =>
      if oi < 0 then .fault .boundsFault
      else
        match evalTargetKExpr M st valE with
        | .fault k => .fault k
        | .ok (.vF v) =>
          let newValOpt :=
            if isAt then
              match st.outputs.readAt tn oi.toNat with
              | some oldV => M.binop .add oldV v
              | none      => none
            else some v
          match newValOpt with
          | none => .fault .domainFault
          | some nv =>
            match st.outputs.writeAt tn oi.toNat nv with
            | none      => .fault .boundsFault
            | some out' => .ok { st with outputs := out' }
        | .ok _ => .fault .domainFault
    | .ok _ => .fault .domainFault
  | _ => .fault .domainFault
termination_by (sizeOf s, 0)

def evalTargetLoopIter {V : Type} (M : ArithModel V) (st : MLKIRState V)
    (var : String) (body : List TargetStmt) (cur step : Int) (rem : Nat) :
    ExecResult (MLKIRState V) :=
  match rem with
  | 0 => .ok st
  | r + 1 =>
    if st.returned then .ok st else
    match evalTargetStmts M (st.setVar var (.vI cur)) body with
    | .fault k => .fault k
    | .ok stAfter =>
      evalTargetLoopIter M { stAfter with env := st.env } var body (cur + step) step r
termination_by (sizeOf body, rem + 1)

def evalTargetStmts {V : Type} (M : ArithModel V) (st : MLKIRState V) (ss : List TargetStmt) :
    ExecResult (MLKIRState V) :=
  match ss with
  | [] => .ok st
  | s :: rest =>
    match evalTargetStmt M st s with
    | .fault k => .fault k
    | .ok st'  => evalTargetStmts M st' rest
termination_by (sizeOf ss, 0)
end

/-- Execute an emitted target module body from initial state `kst`, returning final output memory. -/
def evalTargetProg {V : Type} (M : ArithModel V) (tgt : TargetModule) (kst : MLKIRState V) :
    ExecResult (TensorMem V) :=
  match evalTargetStmts M kst tgt.body with
  | .fault k => .fault k
  | .ok kst' => .ok kst'.outputs

-- Direct operational target-execution subset check (exact 1-to-1 operational equivalence
-- between `evalMLKExpr`/`evalMLKStmts` and `evalTargetKExpr`/`evalTargetStmts` on CPU/direct kernels
-- without fast-math/bf16/f16/checked-idiv wrappers).
mutual
def isDirectExecKExpr : KExpr → Bool
  | .litF _ | .litI _ | .litB _ => true
  | .var nm => stripU64Prefix nm == nm
  | .unop op a _ =>
    (op != "f16") && (op != "bf16") && (op != "f8e4m3") && (op != "f8e5m2") &&
    (op != "i8") && (op != "u8") && (op != "e8m0_scale") &&
    (op != "unpack_i4_lo") && (op != "unpack_i4_hi") &&
    (op != "stop_grad") && (op != "bit_not") &&
    (op != "isfinite") && (op != "isnan") && (op != "isinf") && (op != "rsqrt") &&
    isDirectExecKExpr a
  | .binop op l r _ =>
    (op != "max") && (op != "min") && (op != "straight_through") &&
    (op != "pack_bf16x2") && (op != "pack_f16x2") &&
    (op != "quant_f8e4m3") && (op != "quant_f8e5m2") && (op != "dequant") && (op != "pack_i4x2") &&
    (op != "pow") &&
    (op != "floordiv") && (op != "mod") && (op != "bit_and") && (op != "bit_or") &&
    (op != "bit_xor") && (op != "shl") && (op != "shr") &&
    (op != "clamp_idx") && (op != "wrap_idx") &&
    isDirectExecKExpr l && isDirectExecKExpr r
  | .select c t f => isDirectExecKExpr c && isDirectExecKExpr t && isDirectExecKExpr f
  | .letExpr _ binds res => isDirectExecKBinds binds && isDirectExecKExpr res
  | .loadGmem _ off dt _ _ => (dt == .f32) && isDirectExecKExpr off
  | _ => false

def isDirectExecKBinds : List (String × DType × KExpr) → Bool
  | [] => true
  | (_, _, rhs) :: rest => isDirectExecKExpr rhs && isDirectExecKBinds rest
end

mutual
def isDirectExecKStmt : KStmt → Bool
  | .declScalar _ _ none => true
  | .declScalar _ _ (some e) => isDirectExecKExpr e
  | .assign (.var nm) rhs => (stripU64Prefix nm == nm) && isDirectExecKExpr rhs
  | .earlyReturn c _ => isDirectExecKExpr c
  | .ifStmt c _ tb eb => isDirectExecKExpr c && isDirectExecKStmts tb && isDirectExecKStmts eb
  | .loop _ s e st body _ _ _ _ _ =>
    isDirectExecKExpr s && isDirectExecKExpr e && isDirectExecKExpr st && isDirectExecKStmts body
  | .storeGmem _ off val dt _ _ _ => (dt == .f32) && isDirectExecKExpr off && isDirectExecKExpr val
  | _ => false

def isDirectExecKStmts : List KStmt → Bool
  | [] => true
  | s :: rest => isDirectExecKStmt s && isDirectExecKStmts rest
end

private theorem evalTargetKExpr_eq_evalMLKExpr {V : Type} (M : ArithModel V) (ss : List (String × Nat)) :
    ∀ (n : Nat),
      (∀ (ke : KExpr) (st : MLKIRState V), sizeOf ke ≤ n → isDirectExecKExpr ke = true →
        evalTargetKExpr M st (kExprToTargetExpr false ss ke) = evalMLKExpr M st ke) ∧
      (∀ (bs : List (String × DType × KExpr)) (st : MLKIRState V), sizeOf bs ≤ n →
        isDirectExecKBinds bs = true →
        evalTargetKLetBinds M st (kLetBindsToTarget false ss bs) = evalMLKLetBinds M st bs) := by
  intro n
  induction n with
  | zero =>
    refine ⟨fun ke _ hsz _ => by cases ke <;> simp at hsz,
            fun bs _ hsz _ => by cases bs <;> simp at hsz⟩
  | succ k ih =>
    rcases ih with ⟨ihE, ihB⟩
    have hE : ∀ (ke : KExpr) (st : MLKIRState V), sizeOf ke ≤ k + 1 → isDirectExecKExpr ke = true →
        evalTargetKExpr M st (kExprToTargetExpr false ss ke) = evalMLKExpr M st ke := by
      intro ke st hsz hDir
      cases ke with
      | litF r => simp [kExprToTargetExpr, evalTargetKExpr, evalMLKExpr]
      | litI i => simp [kExprToTargetExpr, evalTargetKExpr, evalMLKExpr]
      | litB b => simp [kExprToTargetExpr, evalTargetKExpr, evalMLKExpr]
      | var nm =>
        simp only [isDirectExecKExpr, beq_iff_eq] at hDir
        simp only [kExprToTargetExpr, hDir]; unfold evalTargetKExpr evalMLKExpr; rfl
      | unop op a ptag =>
        simp only [isDirectExecKExpr, Bool.and_eq_true, bne_iff_ne] at hDir
        rcases hDir with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hf16, hbf16⟩, hf8e4⟩, hf8e5⟩, hi8⟩, hu8⟩, he8m0⟩, hu4l⟩, hu4h⟩, hsg⟩, hbn⟩, hfin⟩, hnan⟩, hinf⟩, hrsq⟩, ha⟩
        have hEqA := ihE a st (by simp at hsz; omega) ha
        have hf16b : (op == "f16") = false := beq_false_of_ne hf16
        have hbf16b : (op == "bf16") = false := beq_false_of_ne hbf16
        have hf8e4b : (op == "f8e4m3") = false := beq_false_of_ne hf8e4
        have hf8e5b : (op == "f8e5m2") = false := beq_false_of_ne hf8e5
        have hi8b : (op == "i8") = false := beq_false_of_ne hi8
        have hu8b : (op == "u8") = false := beq_false_of_ne hu8
        have he8m0b : (op == "e8m0_scale") = false := beq_false_of_ne he8m0
        have hu4lb : (op == "unpack_i4_lo") = false := beq_false_of_ne hu4l
        have hu4hb : (op == "unpack_i4_hi") = false := beq_false_of_ne hu4h
        have hsgb : (op == "stop_grad") = false := beq_false_of_ne hsg
        have hbnb : (op == "bit_not") = false := beq_false_of_ne hbn
        have hfinb : (op == "isfinite") = false := beq_false_of_ne hfin
        have hnanb : (op == "isnan") = false := beq_false_of_ne hnan
        have hinfb : (op == "isinf") = false := beq_false_of_ne hinf
        have hrsqb : (op == "rsqrt") = false := beq_false_of_ne hrsq
        by_cases hi : op = "i32"
        · subst hi
          have hkt : kExprToTargetExpr false ss (.unop "i32" a ptag) =
              .cast "i32" (kExprToTargetExpr false ss a) := by
            simp [kExprToTargetExpr]
          rw [hkt]; unfold evalTargetKExpr evalMLKExpr; rw [hEqA]
          cases evalMLKExpr M st a with
          | fault _ => rfl
          | ok kv => cases kv <;> simp
        · have hib : (op == "i32") = false := beq_false_of_ne hi
          by_cases hf : op = "f32"
          · subst hf
            have hkt : kExprToTargetExpr false ss (.unop "f32" a ptag) =
                .cast "f32" (kExprToTargetExpr false ss a) := by
              simp [kExprToTargetExpr]
            rw [hkt]; unfold evalTargetKExpr evalMLKExpr; rw [hEqA]
            cases evalMLKExpr M st a with
            | fault _ => rfl
            | ok kv => cases kv <;> simp
          · have hfb : (op == "f32") = false := beq_false_of_ne hf
            simp only [kExprToTargetExpr, hib, hfb, hf16b, hbf16b, hf8e4b, hf8e5b, hi8b, hu8b,
              he8m0b, hu4lb, hu4hb, hsgb, hbnb, hfinb, hnanb, hinfb, hrsqb,
              Bool.false_eq_true, Bool.false_and, Bool.or_self, ↓reduceIte]
            unfold evalTargetKExpr evalMLKExpr; rw [hEqA]
            cases evalMLKExpr M st a with
            | fault _ => rfl
            | ok kv =>
              simp only [hfb, hib, hf16b, hbf16b, hsgb, Bool.false_eq_true, Bool.or_self, ↓reduceIte]
              rfl
      | binop op l r pt =>
        simp only [isDirectExecKExpr, Bool.and_eq_true, bne_iff_ne] at hDir
        rcases hDir with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hmax, hmin⟩, hst⟩, hpbf⟩, hpf16⟩, hqf4⟩, hqf5⟩, hdq⟩, hpi4⟩, hpow⟩, hfd⟩, hmod⟩, hba⟩, hbo⟩, hbx⟩, hshl⟩, hshr⟩, hcl⟩, hwr⟩, hl⟩, hr⟩
        have hEqL := ihE l st (by simp at hsz; omega) hl
        have hEqR := ihE r st (by simp at hsz; omega) hr
        have hmaxb : (op == "max") = false := beq_false_of_ne hmax
        have hminb : (op == "min") = false := beq_false_of_ne hmin
        have hstb  : (op == "straight_through") = false := beq_false_of_ne hst
        have hpbfb : (op == "pack_bf16x2") = false := beq_false_of_ne hpbf
        have hpf16b : (op == "pack_f16x2") = false := beq_false_of_ne hpf16
        have hqf4b : (op == "quant_f8e4m3") = false := beq_false_of_ne hqf4
        have hqf5b : (op == "quant_f8e5m2") = false := beq_false_of_ne hqf5
        have hdqb  : (op == "dequant") = false := beq_false_of_ne hdq
        have hpi4b : (op == "pack_i4x2") = false := beq_false_of_ne hpi4
        have hpowb : (op == "pow") = false := beq_false_of_ne hpow
        have hfdb  : (op == "floordiv") = false := beq_false_of_ne hfd
        have hmodb : (op == "mod") = false := beq_false_of_ne hmod
        have hbab  : (op == "bit_and") = false := beq_false_of_ne hba
        have hbob  : (op == "bit_or") = false := beq_false_of_ne hbo
        have hbxb  : (op == "bit_xor") = false := beq_false_of_ne hbx
        have hshlb : (op == "shl") = false := beq_false_of_ne hshl
        have hshrb : (op == "shr") = false := beq_false_of_ne hshr
        have hclb  : (op == "clamp_idx") = false := beq_false_of_ne hcl
        have hwrb  : (op == "wrap_idx") = false := beq_false_of_ne hwr
        simp only [kExprToTargetExpr, hmaxb, hminb, hstb, hpbfb, hpf16b, hqf4b, hqf5b, hdqb, hpi4b,
          hpowb, hfdb, hmodb, hbab, hbob, hbxb, hshlb, hshrb,
          Bool.not_false, Bool.true_and, Bool.false_and, Bool.false_eq_true, Bool.or_self, ↓reduceIte]
        unfold evalTargetKExpr evalMLKExpr
        rw [hEqL]
        cases evalMLKExpr M st l with
        | fault _ => rfl
        | ok lv =>
          simp only [hclb, hwrb, Bool.or_self, Bool.false_eq_true, ↓reduceIte, hEqR]
          by_cases hAnd : op == "&&"
          · simp only [hAnd, ↓reduceIte]
            cases lv with
            | vB b =>
              cases b with
              | false => rfl
              | true =>
                cases evalMLKExpr M st r with
                | fault _ => rfl
                | ok rv => cases rv <;> rfl
            | vF _ | vI _ => rfl
          · by_cases hOr : op == "||"
            · simp only [hAnd, hOr, ↓reduceIte]
              cases lv with
              | vB b =>
                cases b with
                | true => rfl
                | false =>
                  cases evalMLKExpr M st r with
                  | fault _ => rfl
                  | ok rv => cases rv <;> rfl
              | vF _ | vI _ => rfl
            · simp only [hAnd, hOr]
              rfl
      | select c t f =>
        simp only [isDirectExecKExpr, Bool.and_eq_true] at hDir
        rcases hDir with ⟨⟨hc, ht⟩, hf⟩
        unfold kExprToTargetExpr evalTargetKExpr evalMLKExpr
        rw [ihE c st (by simp at hsz; omega) hc]
        cases evalMLKExpr M st c with
        | fault _ => rfl
        | ok vc =>
          cases vc with
          | vB b =>
            cases b <;> simp [ihE t st (by simp at hsz; omega) ht, ihE f st (by simp at hsz; omega) hf]
          | vF _ | vI _ => rfl
      | letExpr dt binds res =>
        simp only [isDirectExecKExpr, Bool.and_eq_true] at hDir
        rcases hDir with ⟨hb, hr⟩
        unfold kExprToTargetExpr evalTargetKExpr evalMLKExpr
        rw [ihB binds st (by simp at hsz; omega) hb]
        cases evalMLKLetBinds M st binds with
        | fault _ => rfl
        | ok stLoc => exact ihE res stLoc (by simp at hsz; omega) hr
      | loadGmem tn off dt _ _ =>
        simp only [isDirectExecKExpr, Bool.and_eq_true, beq_iff_eq] at hDir
        rcases hDir with ⟨hdt, hoff⟩; subst hdt
        unfold kExprToTargetExpr evalTargetKExpr evalMLKExpr
        rw [ihE off st (by simp at hsz; omega) hoff]
        cases evalMLKExpr M st off with
        | fault _ => rfl
        | ok v => cases v <;> rfl
      | loadGmemRaw _ _ _ _ _ | safeIdx _ _ _ | arrayRef _ _ | fma _ _ _ _ | loadSmem _ _ _ _ _ | rand _ _ _ _ _
      | popOp _ _ _ _ | oracleCall _ _ _ _ _ => simp [isDirectExecKExpr] at hDir
    refine ⟨hE, ?_⟩
    intro bs st hsz hDir
    cases bs with
    | nil => unfold kLetBindsToTarget evalTargetKLetBinds evalMLKLetBinds; rfl
    | cons b0 rest =>
      rcases b0 with ⟨nm, dt, rhs⟩
      simp only [isDirectExecKBinds, Bool.and_eq_true] at hDir
      unfold kLetBindsToTarget evalTargetKLetBinds evalMLKLetBinds
      rw [hE rhs st (by simp at hsz; omega) hDir.1]
      cases evalMLKExpr M st rhs with
      | fault _ => rfl
      | ok v => exact ihB rest (st.setVar nm v) (by simp at hsz; omega) hDir.2

private theorem checkTargetBodyDepth_exec_sound {V : Type} (M : ArithModel V)
    (arch : TargetArch) (ss dynOffs : List (String × Nat)) :
    ∀ (d : Nat) (ks : List KStmt) (ts : List TargetStmt) (st : MLKIRState V),
      isDirectExecKStmts ks = true →
      checkTargetBodyDepth arch false ss dynOffs false false d ks ts = true →
      evalTargetStmts M st ts = evalMLKStmts M st ks := by
  intro d
  induction d with
  | zero => intro _ _ _ _ h; simp [checkTargetBodyDepth] at h
  | succ d ihd =>
    intro ks
    induction ks with
    | nil =>
      intro ts st _ hChk
      cases ts with
      | nil => unfold evalTargetStmts evalMLKStmts; rfl
      | cons _ _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
    | cons k kRest ihk =>
      intro ts st hDir hChk
      simp only [isDirectExecKStmts, Bool.and_eq_true] at hDir
      rcases hDir with ⟨hkDir, hRestDir⟩
      have hExprEq := fun e s hE => (evalTargetKExpr_eq_evalMLKExpr M ss (sizeOf e)).1 e s (Nat.le_refl _) hE
      cases k with
      | declScalar nm dt initOpt =>
        cases ts with
        | nil => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
        | cons t tRest =>
          cases t with
          | declScalar tty tnm tinitOpt =>
            simp only [checkTargetBodyDepth, checkTargetBodyList, Bool.and_eq_true, beq_iff_eq] at hChk
            rcases hChk with ⟨⟨⟨htype, hnm⟩, hInit⟩, hRest⟩; subst hnm; rw [← htype]
            unfold evalTargetStmts evalMLKStmts evalTargetStmt evalMLKStmt
            cases hRet : st.returned
            · simp only [Bool.false_eq_true, ↓reduceIte]
              cases initOpt with
              | none =>
                cases tinitOpt with
                | none =>
                  cases dt <;> (
                    dsimp only [dtypeToCStr]
                    exact ihk tRest _ hRestDir hRest)
                | some _ => simp at hInit
              | some ki =>
                cases tinitOpt with
                | none => simp at hInit
                | some ti =>
                  dsimp only
                  have hEqI := targetExprEq_eq _ _ hInit
                  rw [← hEqI, hExprEq ki st hkDir]
                  cases evalMLKExpr M st ki with
                  | fault _ => rfl
                  | ok v => exact ihk tRest (st.setVar nm v) hRestDir hRest
            · simp only [↓reduceIte]; exact ihk tRest st hRestDir hRest
          | _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
      | assign lhs rhs =>
        cases lhs with
        | var nm =>
          simp only [isDirectExecKStmt, Bool.and_eq_true, beq_iff_eq] at hkDir
          cases ts with
          | nil => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
          | cons t tRest =>
            cases t with
            | assign tl tr =>
              simp only [checkTargetBodyDepth, checkTargetBodyList, Bool.and_eq_true] at hChk
              rcases hChk with ⟨⟨hL, hR⟩, hRest⟩
              have hEqL := targetExprEq_eq _ _ hL
              have hEqR := targetExprEq_eq _ _ hR
              unfold kExprToTargetExpr at hEqL; rw [hkDir.1] at hEqL
              rw [← hEqL, ← hEqR]
              unfold evalTargetStmts evalMLKStmts evalTargetStmt evalMLKStmt
              cases hRet : st.returned
              · simp only [Bool.false_eq_true, ↓reduceIte, hExprEq rhs st hkDir.2]
                cases evalMLKExpr M st rhs with
                | fault _ => rfl
                | ok v => exact ihk tRest (st.updateVar nm v) hRestDir hRest
              · simp only [↓reduceIte]; exact ihk tRest st hRestDir hRest
            | accum op td tr =>
              cases op with
              | addAssign =>
                cases rhs with
                | binop bop a b pt =>
                  by_cases hPlus : bop = "+"
                  · subst hPlus
                    simp only [checkTargetBodyDepth, checkTargetBodyList, Bool.and_eq_true] at hChk
                    rcases hChk with ⟨⟨hL, hR⟩, hRest⟩
                    have hEqL := targetExprEq_eq _ _ hL
                    have hEqR := targetExprEq_eq _ _ hR
                    unfold kExprToTargetExpr at hEqL; rw [hkDir.1] at hEqL
                    rw [← hEqL, ← hEqR]
                    unfold evalTargetStmts evalMLKStmts evalTargetStmt evalMLKStmt
                    cases hRet : st.returned
                    · simp only [Bool.false_eq_true, ↓reduceIte, hExprEq (.binop "+" a b pt) st hkDir.2]
                      cases evalMLKExpr M st (.binop "+" a b pt) with
                      | fault _ => rfl
                      | ok v => exact ihk tRest (st.updateVar nm v) hRestDir hRest
                    · simp only [↓reduceIte]; exact ihk tRest st hRestDir hRest
                  · have hF : checkTargetBodyDepth arch false ss dynOffs false false (d + 1)
                        (.assign (.var nm) (.binop bop a b pt) :: kRest)
                        (.accum .addAssign td tr :: tRest) = false := by
                      unfold checkTargetBodyDepth checkTargetBodyList; simp [hPlus]
                    rw [hF] at hChk; cases hChk
                | _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
              | fmaAssign =>
                cases rhs with
                | fma _ _ _ _ => simp [isDirectExecKExpr] at hkDir
                | _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
              | maxUpdate =>
                cases rhs with
                | binop bop a b pt =>
                  by_cases hOp : bop = "max"
                  · subst hOp; simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
                  · have hF : checkTargetBodyDepth arch false ss dynOffs false false (d + 1)
                        (.assign (.var nm) (.binop bop a b pt) :: kRest)
                        (.accum .maxUpdate td tr :: tRest) = false := by
                      unfold checkTargetBodyDepth checkTargetBodyList; simp [hOp]
                    rw [hF] at hChk; cases hChk
                | _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
              | minUpdate =>
                cases rhs with
                | binop bop a b pt =>
                  by_cases hOp : bop = "min"
                  · subst hOp; simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
                  · have hF : checkTargetBodyDepth arch false ss dynOffs false false (d + 1)
                        (.assign (.var nm) (.binop bop a b pt) :: kRest)
                        (.accum .minUpdate td tr :: tRest) = false := by
                      unfold checkTargetBodyDepth checkTargetBodyList; simp [hOp]
                    rw [hF] at hChk; cases hChk
                | _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
              | addEq | subEq | mulEq | divEq | lseCombine | lseCombineFast
              | welfordCombine | argminCombine | argmaxCombine | entropyCombine
              | dotAccum | dotAccumBF16 | dotAccumF16
              | dotAccumF8E4M3 | dotAccumF8E5M2 | dotAccumF8E4M3F8E5M2 | dotAccumF8E5M2F8E4M3 | dotAccumI8
              | unknown =>
                simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
            | _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
        | _ => simp [isDirectExecKStmt] at hkDir
      | earlyReturn c _ =>
        cases ts with
        | nil => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
        | cons t tRest =>
          cases t with
          | earlyReturn tc =>
            simp only [checkTargetBodyDepth, checkTargetBodyList, Bool.and_eq_true] at hChk
            have hEqC := targetExprEq_eq _ _ hChk.1
            rw [← hEqC]
            unfold evalTargetStmts evalMLKStmts evalTargetStmt evalMLKStmt
            cases hRet : st.returned
            · simp only [Bool.false_eq_true, ↓reduceIte, hExprEq c st hkDir]
              cases evalMLKExpr M st c with
              | fault _ => rfl
              | ok kv =>
                cases kv with
                | vB b =>
                  cases b with
                  | true  => exact ihk tRest { st with returned := true } hRestDir hChk.2
                  | false => exact ihk tRest st hRestDir hChk.2
                | vF _ | vI _ => rfl
            · simp only [↓reduceIte]; exact ihk tRest st hRestDir hChk.2
          | _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
      | ifStmt c _ tb eb =>
        simp only [isDirectExecKStmt, Bool.and_eq_true] at hkDir
        rcases hkDir with ⟨⟨hcD, htbD⟩, hebD⟩
        cases ts with
        | nil => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
        | cons t tRest =>
          cases t with
          | ifStmt tc ttb teb =>
            simp only [checkTargetBodyDepth, checkTargetBodyList, Bool.and_eq_true] at hChk
            rcases hChk with ⟨⟨⟨hC, hTb⟩, hEb⟩, hRest⟩
            have hEqC := targetExprEq_eq _ _ hC
            rw [← hEqC]
            unfold evalTargetStmts evalMLKStmts evalTargetStmt evalMLKStmt
            cases hRet : st.returned
            · simp only [Bool.false_eq_true, ↓reduceIte, hExprEq c st hcD]
              cases evalMLKExpr M st c with
              | fault _ => rfl
              | ok kv =>
                cases kv with
                | vB b =>
                  cases b with
                  | true =>
                    simp only [↓reduceIte, ihd tb ttb st htbD hTb]
                    cases evalMLKStmts M st tb with
                    | fault _ => rfl
                    | ok st2 => exact ihk tRest { st2 with env := st.env } hRestDir hRest
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte, ihd eb teb st hebD hEb]
                    cases evalMLKStmts M st eb with
                    | fault _ => rfl
                    | ok st2 => exact ihk tRest { st2 with env := st.env } hRestDir hRest
                | vF _ | vI _ => rfl
            · simp only [↓reduceIte]; exact ihk tRest st hRestDir hRest
          | _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
      | loop var sE eE stepE body _ _ _ _ _ =>
        simp only [isDirectExecKStmt, Bool.and_eq_true] at hkDir
        rcases hkDir with ⟨⟨⟨hsD, heD⟩, hstD⟩, hbD⟩
        cases ts with
        | nil => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
        | cons t tRest =>
          cases t with
          | forLoop tvar tsE teE tstepE tcmp tbody =>
            simp only [checkTargetBodyDepth, checkTargetBodyList, Bool.and_eq_true, beq_iff_eq] at hChk
            rcases hChk with ⟨⟨⟨⟨⟨⟨hvar, hcmp⟩, hS⟩, hE⟩, hSt⟩, hB⟩, hRest⟩
            subst hvar hcmp
            have hEqS := targetExprEq_eq _ _ hS
            have hEqE := targetExprEq_eq _ _ hE
            have hEqSt := targetExprEq_eq _ _ hSt
            rw [← hEqS, ← hEqE, ← hEqSt]
            have hIterEq : ∀ (rem : Nat) (cur step : Int) (s0 : MLKIRState V),
                evalTargetLoopIter M s0 var tbody cur step rem =
                evalMLKLoopIter M s0 var body cur step rem := by
              intro rem
              induction rem with
              | zero => intro _ _ _; unfold evalTargetLoopIter evalMLKLoopIter; rfl
              | succ r ihr =>
                intro cur step s0
                unfold evalTargetLoopIter evalMLKLoopIter
                cases s0.returned
                · simp only [Bool.false_eq_true, ↓reduceIte, ihd body tbody (s0.setVar var (.vI cur)) hbD hB]
                  cases evalMLKStmts M (s0.setVar var (.vI cur)) body with
                  | fault _ => rfl
                  | ok stAfter => exact ihr (cur + step) step { stAfter with env := s0.env }
                · simp only [↓reduceIte]
            unfold evalTargetStmts evalMLKStmts evalTargetStmt evalMLKStmt
            cases hRet : st.returned
            · simp only [Bool.false_eq_true, ↓reduceIte, bne_self_eq_false,
                hExprEq sE st hsD, hExprEq eE st heD, hExprEq stepE st hstD]
              cases evalMLKExpr M st sE with
              | fault _ => rfl
              | ok vs =>
                cases vs with
                | vI sv =>
                  cases evalMLKExpr M st eE with
                  | fault _ => rfl
                  | ok ve =>
                    cases ve with
                    | vI ev =>
                      cases evalMLKExpr M st stepE with
                      | fault _ => rfl
                      | ok vst =>
                        cases vst with
                        | vI stpv =>
                          dsimp only
                          cases hTrips : loopTripCount sv ev stpv with
                          | none => rfl
                          | some trips =>
                            dsimp only
                            rw [hIterEq]
                            cases evalMLKLoopIter M st var body sv stpv trips with
                            | fault _ => rfl
                            | ok stAfter => exact ihk tRest stAfter hRestDir hRest
                        | vF _ | vB _ => rfl
                    | vF _ | vB _ => rfl
                | vF _ | vB _ => rfl
            · simp only [↓reduceIte]; exact ihk tRest st hRestDir hRest
          | _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
      | storeGmem tn off val dt isAt _ _ =>
        simp only [isDirectExecKStmt, Bool.and_eq_true, beq_iff_eq] at hkDir
        rcases hkDir with ⟨⟨hdt, hoffD⟩, hvalD⟩; subst hdt
        cases ts with
        | nil => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
        | cons t tRest =>
          cases t with
          | storeGmem ttn tisAt toff tval =>
            simp only [checkTargetBodyDepth, checkTargetBodyList, Bool.and_eq_true, beq_iff_eq] at hChk
            rcases hChk with ⟨⟨⟨⟨htn, hat⟩, hoff⟩, hval⟩, hRest⟩
            subst htn hat
            have hEqO := targetExprEq_eq _ _ hoff
            have hEqV := targetExprEq_eq _ _ hval
            unfold expectedStoreValTarget at hEqV
            simp only [Bool.false_eq_true, Bool.false_and, ↓reduceIte] at hEqV
            rw [← hEqO, ← hEqV]
            unfold evalTargetStmts evalMLKStmts evalTargetStmt evalMLKStmt
            cases hRet : st.returned
            · simp only [Bool.false_eq_true, ↓reduceIte, hExprEq off st hoffD, hExprEq val st hvalD]
              cases evalMLKExpr M st off with
              | fault _ => rfl
              | ok vo =>
                cases vo with
                | vI oi =>
                  by_cases hNeg : oi < 0
                  · simp only [hNeg, ↓reduceIte]
                  · simp only [hNeg, ↓reduceIte]
                    cases evalMLKExpr M st val with
                    | fault _ => rfl
                    | ok vv =>
                      cases vv with
                      | vF fv =>
                        dsimp only
                        cases (if isAt then match st.outputs.readAt tn oi.toNat with
                          | some oldV => M.binop .add oldV fv | none => none else some fv) with
                        | none => rfl
                        | some nv =>
                          dsimp only
                          cases st.outputs.writeAt tn oi.toNat nv with
                          | none => rfl
                          | some out' =>
                            dsimp only
                            exact ihk tRest { st with outputs := out', returned := false } hRestDir hRest
                      | vI _ | vB _ => rfl
                | vF _ | vB _ => rfl
            · simp only [↓reduceIte]; exact ihk tRest st hRestDir hRest
          | _ => simp [checkTargetBodyDepth, checkTargetBodyList] at hChk
      | declPtr _ _ _ _ _ | storeGmemPtr _ _ _ _ _ _ _
      | declArray _ _ _ _ | declSmem _ _ _ _ _ _ _ | ctaBarrier | storeSmem _ _ _ _ _ _ _ _
      | asyncCopyG2S _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ | asyncCommit | asyncWait _
      | vecLoadPack _ _ _ _ _ _ | vecStorePack _ _ _ _ _ _ _ | monoidInit _ _ | monoidCombine _ _ _ _
      | avx2DotAccum _ _ _ _ _ _ _ _ _ | warpReduce _ _ _ _ _ _ | blockReduce _ _ _ _ _ _ _
      | tcMmaTile _ _ _ _ _ _ _ _ | tcMmaGrid _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
        simp [isDirectExecKStmt] at hkDir

def validateTargetDirectExec (kir : KProgram) (tgt : TargetModule) : Bool :=
  (match kir.launch.target with | .cpu => true | _ => false) &&
  !(kirIsAlg kir) &&
  !(kStmtsUsesCheckedIdiv kir.body) &&
  kir.assumptions.isEmpty &&
  isDirectExecKStmts kir.body &&
  decide (tgt.abiParams = expectedTargetAbiParams kir) &&
  checkTargetBodyMatch kir tgt

/-- **Target Operational Simulation Theorem**:
    Whenever `validateTargetDirectExec kir tgt = true`, executing the parsed emitted C++
    control-flow & statement AST `tgt.body` via `evalTargetProg` produces the EXACT SAME
    `ExecResult (TensorMem V)` as executing `kir` via `evalMLKIR` for EVERY `ArithModel V`
    and EVERY initial state `kst`! -/
theorem validateTargetDirectExec_sound (kir : KProgram) (tgt : TargetModule)
    (h : validateTargetDirectExec kir tgt = true) :
    ∀ (V : Type) (M : ArithModel V) (kst : MLKIRState V),
      evalTargetProg M tgt kst = evalMLKIR M kir kst := by
  unfold validateTargetDirectExec checkTargetBodyMatch at h
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
  rcases h with ⟨⟨⟨⟨⟨⟨hCpu, hNotAlg⟩, hNoIdiv⟩, hNoAss⟩, hDir⟩, _⟩, hBody⟩
  have hAssNil : kir.assumptions = [] := List.isEmpty_iff.mp hNoAss
  have hIsGpu : (match kir.launch.target with | .cpu => false | _ => true) = false := by
    cases hTgt : kir.launch.target <;> rw [hTgt] at hCpu <;> simp at hCpu ⊢
  rw [hIsGpu, hNotAlg, hNoIdiv, hAssNil] at hBody
  simp only [matchAssumeGuardsPrefix] at hBody
  intro V M kst
  unfold evalTargetProg evalMLKIR
  rw [checkTargetBodyDepth_exec_sound M kir.launch.target (collectSmemStrides kir.body) (collectDynSmemOffsets kir.body) 32 kir.body tgt.body kst hDir hBody]
  rfl

/-! ### 6. P2-13 Target-Level Validators (`reg_pack`, `FP8Contract`, Multi-Output P4 Backward) -/

/-- Target-level check that an emitted `TargetModule` contains a matching `vecStore` for
    `tensor` with exact width `vw` AND a scalar fallback `storeGmem` targeting `tensor`! -/
def targetStmtsHasVecStoreD (tn : String) (vw : Nat) : Nat → List TargetStmt → Bool
  | 0, _ => false
  | d + 1, stmts =>
    stmts.any fun s =>
      match s with
      | .vecStore t _ _ vals _ => t == tn && vals.length == vw
      | .ifStmt _ tb eb => targetStmtsHasVecStoreD tn vw d tb || targetStmtsHasVecStoreD tn vw d eb
      | .forLoop _ _ _ _ _ b => targetStmtsHasVecStoreD tn vw d b
      | _ => false

def targetStmtsHasScalarStoreD (tn : String) : Nat → List TargetStmt → Bool
  | 0, _ => false
  | d + 1, stmts =>
    stmts.any fun s =>
      match s with
      | .storeGmem t _ _ _ => t == tn
      | .ifStmt _ tb eb => targetStmtsHasScalarStoreD tn d tb || targetStmtsHasScalarStoreD tn d eb
      | .forLoop _ _ _ _ _ b => targetStmtsHasScalarStoreD tn d b
      | _ => false

/-- Target-level validator for register-packed (`reg_pack`) / vectorised epilogues:
    checks `validateRegPackEpilogue spec`, AND verifies emitted `TargetModule` contains BOTH
    the packed vector store (exact lane width) AND the scalar tail fallback store! -/
def validateTargetRegPackEpilogue (spec : RegPackEpilogueSpec) (tgt : TargetModule)
    (requireTargetVecStmt : Bool := true) : Bool :=
  validateRegPackEpilogue spec &&
  (!requireTargetVecStmt ||
    (targetStmtsHasVecStoreD spec.outputTensor spec.vecWidth 32 tgt.body &&
     targetStmtsHasScalarStoreD spec.outputTensor 32 tgt.body))

theorem validateTargetRegPackEpilogue_sound (spec : RegPackEpilogueSpec) (tgt : TargetModule)
    (reqStmt : Bool) (h : validateTargetRegPackEpilogue spec tgt reqStmt = true) :
    spec.vecWidth = spec.packDType.lanes ∧
    spec.vecWidth > 0 ∧
    (∀ i, i < spec.vecWidth → spec.laneMapping[i]? = some i) ∧
    spec.hasAlignmentGuard = true ∧
    spec.hasScalarTailFallback = true ∧
    (reqStmt = true →
      targetStmtsHasVecStoreD spec.outputTensor spec.vecWidth 32 tgt.body = true ∧
      targetStmtsHasScalarStoreD spec.outputTensor 32 tgt.body = true) := by
  unfold validateTargetRegPackEpilogue at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at h
  have hE := validateRegPackEpilogue_sound spec h.1
  refine ⟨hE.1, hE.2.1, hE.2.2.2.1, hE.2.2.2.2.1, hE.2.2.2.2.2.1, ?_⟩
  intro hReq
  cases h.2 with
  | inl hF => rw [hReq] at hF; cases hF
  | inr hBoth => exact hBoth

/-- Target-level FP8 PTX / fallback instruction verification record extracted from emitted CUDA. -/
structure TargetFP8Audit where
  hasMmaM16N8K32Ptx    : Bool
  ptxFmtA              : Option FP8Format
  ptxFmtB              : Option FP8Format
  ptxAccumIsF32        : Bool
  hasSatfiniteCvt      : Bool
  hasPortableLutBranch : Bool
  hasSilentScaleClamp  : Bool
  deriving DecidableEq, Repr, BEq

/-- Target-level validator binding `FP8Contract` to the actual emitted CUDA PTX/LUT audit!
    Fails closed on any format mismatch, non-FP32 accum, missing `satfinite` rounding,
    missing portable LUT on `<sm_89`, `m16n8k32` emitted for `<sm_89` without arch guard,
    or silent scale clamping! -/
def validateTargetFP8Contract (c : FP8Contract) (audit : TargetFP8Audit) : Bool :=
  validateFP8Contract c &&
  audit.ptxAccumIsF32 &&
  (!audit.hasSilentScaleClamp) &&
  (match audit.ptxFmtA with | some fa => fa == c.fmtA | none => !audit.hasMmaM16N8K32Ptx) &&
  (match audit.ptxFmtB with | some fb => fb == c.fmtB | none => !audit.hasMmaM16N8K32Ptx) &&
  (!c.usesNativeM16N8K32 || audit.hasMmaM16N8K32Ptx) &&
  (c.targetSmArch ≥ 89 || audit.hasPortableLutBranch) &&
  (c.rounding != .rn_satfinite || audit.hasSatfiniteCvt)

theorem validateTargetFP8Contract_sound (c : FP8Contract) (audit : TargetFP8Audit)
    (h : validateTargetFP8Contract c audit = true) :
    c.accumDType = .f32 ∧
    c.rounding = .rn_satfinite ∧
    c.invalidScalePolicy = .reject_or_nan ∧
    audit.ptxAccumIsF32 = true ∧
    audit.hasSilentScaleClamp = false ∧
    (c.usesNativeM16N8K32 = true → c.targetSmArch ≥ 89 ∧ audit.hasMmaM16N8K32Ptx = true) ∧
    (c.targetSmArch < 89 → audit.hasPortableLutBranch = true) ∧
    audit.hasSatfiniteCvt = true := by
  unfold validateTargetFP8Contract at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', bne_iff_ne, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨hC, hAcc⟩, hNoClamp⟩, _⟩, _⟩, hNat⟩, hLut⟩, hSat⟩
  have hCS := validateFP8Contract_sound c hC
  refine ⟨hCS.1, hCS.2.1, hCS.2.2.1, hAcc, hNoClamp, ?_, ?_, ?_⟩
  · intro hUse
    refine ⟨hCS.2.2.2.2.1 hUse, ?_⟩
    cases hNat with
    | inl hF => rw [hUse] at hF; cases hF
    | inr hP => exact hP
  · intro hLt
    cases hLut with
    | inl hGe => omega
    | inr hB => exact hB
  · cases hSat with
    | inl hNe => exact absurd hCS.2.1 hNe
    | inr hS => exact hS

/-- Target-level validator for multi-output 2-contract Pattern-4 attention backward kernels:
    verifies `validateP4BwdMultiOutput spec` AND checks every declared output tensor has an
    emitted store in `emittedStoredOutputs` (fails closed if any output store is dropped!). -/
def validateTargetP4BwdMultiOutput (spec : P4BwdMultiOutputSpec)
    (emittedStoredOutputs : List String) (emittedAccResets : List String)
    (emittedMmaCount : Nat) : Bool :=
  validateP4BwdMultiOutput spec &&
  spec.outputs.all (fun o => emittedStoredOutputs.contains o.outputTensor) &&
  spec.outputs.all (fun o => emittedAccResets.contains o.outputTensor) &&
  (emittedMmaCount ≥ spec.scoreContracts.length + spec.outputs.length)

theorem validateTargetP4BwdMultiOutput_sound (spec : P4BwdMultiOutputSpec)
    (emittedStoredOutputs emittedAccResets : List String) (emittedMmaCount : Nat)
    (h : validateTargetP4BwdMultiOutput spec emittedStoredOutputs emittedAccResets emittedMmaCount = true) :
    (spec.outputs.map (·.outputTensor)).Nodup ∧
    (∀ o ∈ spec.outputs,
      o.accZeroInit = true ∧
      o.hasActiveStore = true ∧
      emittedStoredOutputs.contains o.outputTensor = true ∧
      emittedAccResets.contains o.outputTensor = true) ∧
    emittedMmaCount ≥ spec.scoreContracts.length + spec.outputs.length ∧
    (∀ idx, idx < spec.outerDim →
      idx / spec.outerTile < spec.gridX ∧
      idx % spec.outerTile < spec.outerTile ∧
      (idx / spec.outerTile) * spec.outerTile + (idx % spec.outerTile) = idx) := by
  unfold validateTargetP4BwdMultiOutput at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨hS, hSt⟩, hRst⟩, hMma⟩
  have hSS := validateP4BwdMultiOutput_sound spec hS
  refine ⟨hSS.1, ?_, hMma, hSS.2.2.2⟩
  intro o ho
  have hO := hSS.2.1 o ho
  exact ⟨hO.1, hO.2.1, List.all_eq_true.mp hSt o ho, List.all_eq_true.mp hRst o ho⟩

end Bean.Verified
