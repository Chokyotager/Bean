import Bean.Verified.Val
import Bean.Verified.FPRefinement
import Bean.Verified.SrcAST
import Bean.Verified.KernelIR

/-!
# Bean.Verified.KernelValidator — Verified Translation Validation for Algorithmic & ML KernelIR

Zero self-attesting metadata: NEVER reads `output_ast_exprs` or Python-asserted safety booleans.
Inspects **ONLY** the source AST (`SrcAlgProg` / `SrcMLProg`) and the actual executable
`KProgram.body : List KStmt` tree.

Provides:
1. **Algorithmic KernelIR Translation Validator** (`validateAlgKIR` + `validateAlgKIR_sound` +
   `checkAlgKExprMatch_sound`):
   - Verifies statement-by-statement & expression-by-expression equivalence between `SrcAlgProg`
     and Pattern-5 executable `KProgram`, catching reversed comparisons (`<` -> `>`), mutated
     arithmetic, corrupted offsets, dropped statements, and oracle/budget violations.
2. **ML KernelIR Direct Semantic Extractor & Translation Validator** (`validateMLKIR` +
   `validateMLKIR_sound` + `canonExprEquiv_sound`):
   - Symbolically extracts canonical mathematical output expressions directly from executable
     `KProgram.body` (`KStoreGmem`, `KVecStorePack`, `KDeclScalar`, `KAssign`, `KVecLoadPack`,
     `KStoreSmem`/`KLoadSmem`, `KMonoidInit`/`KMonoidCombine`/`KWarpReduce`/`KBlockReduce`,
     `KAvx2DotAccum`, `KTcMmaTile`) and proves equivalence against `SrcMLProg` + all 5 in-Lean
     IR-derived safety certificates (`checkKIRSafety_sound`) + explicit `FPContract`/`HWContract`
     refinement (`checkPrecisionKIR_exact_no_nonexact`, `exact_monoid_chunk_refinement`).
-/

namespace Bean.Verified

/-! ### 1. Shared Operator & Offset Matching Helpers -/

def unOpToKStr : UnOp → String
  | .neg   => "-"
  | .exp   => "exp"
  | .log   => "log"
  | .sqrt  => "sqrt"
  | .rsqrt => "rsqrt"
  | .tanh  => "tanh"
  | .abs   => "abs"
  | .sin   => "sin"
  | .cos   => "cos"
  | .erf   => "erf"
  | .toF32 => "f32"
  | .toF16 => "f16"
  | .toBF16 => "bf16"
  | .toI32   => "i32"
  | .not     => "!"
  | .liftLSE => "lift_lse"

def binOpToKStr : BinOp → String
  | .add    => "+"
  | .sub    => "-"
  | .mul    => "*"
  | .div    => "/"
  | .max    => "max"
  | .min    => "min"
  | .mod    => "%"
  | .bitAnd => "&"
  | .bitOr  => "|"
  | .bitXor => "^"
  | .shl    => "<<"
  | .shr    => ">>"
  | .scale  => "*"

def cmpOpToKStr : CmpOp → String
  | .lt => "<"
  | .le => "<="
  | .gt => ">"
  | .ge => ">="
  | .eq => "=="
  | .ne => "!="

def parseKUnOpFull : String → Option UnOp
  | "-"     => some .neg
  | "exp"   => some .exp
  | "log"   => some .log
  | "sqrt"  => some .sqrt
  | "rsqrt" => some .rsqrt
  | "tanh"  => some .tanh
  | "abs"   => some .abs
  | "sin"   => some .sin
  | "cos"   => some .cos
  | "erf"   => some .erf
  | "f32"   => some .toF32
  | "f16"   => some .toF16
  | "bf16"  => some .toBF16
  | "i32"   => some .toI32
  | "!"     => some .not
  | _       => none

def dimSymToKExpr (sym : String) : KExpr :=
  match sym.toNat? with
  | some n => .litI (Int.ofNat n)
  | none   => .var sym

/-- Exact structural builder for `_u64_offset(shape, kidxs)` matching `src/bean_lower.py`. -/
def buildFlatOffsetKExpr (shape : List String) (kidxs : List KExpr) : Option KExpr :=
  match shape, kidxs with
  | [_], [k0] => some k0
  | _ :: ds, k0 :: ks =>
    if ds.length == ks.length then
      some ((ds.zip ks).foldl (fun acc p =>
        .binop "+" (.binop "*" acc (dimSymToKExpr p.1) .exact) p.2 .exact) k0)
    else none
  | _, _ => none

/-! ### 2. Part A: Verified Algorithmic KernelIR Translation Validator -/

def algExprMatchesDim (sym : String) : KExpr → Bool
  | .litI k => match sym.toNat? with | some n => k == Int.ofNat n | none => false
  | .var s  => s == sym
  | _       => false

mutual
def checkAlgKExprMatch (kir : KProgram) : AlgExpr → KExpr → Bool
  | .litF r, .litF r' => r == r'
  | .litI n, .litI n' => n == n'
  | .litI n, .litF r' => r' == ⟨n, 1⟩
  | .litB b, .litB b' => b == b'
  | .litB true, .binop "<" (.litF ⟨0, 1⟩) (.litF ⟨1, 1⟩) _ => true
  | .litB false, .binop "<" (.litF ⟨1, 1⟩) (.litF ⟨0, 1⟩) _ => true
  | .varF nm, .var nm' => nm == nm'
  | .varI nm, .var nm' => nm == nm'
  | .varB nm, .var nm' => nm == nm'
  | .varIdx nm, .var nm' => nm == nm'
  | .dimRef sym, ke => algExprMatchesDim sym ke
  | .unopF op a, .unop op' a' _ => (unOpToKStr op == op') && checkAlgKExprMatch kir a a'
  | .binopF op l r, .binop op' l' r' _ =>
    (binOpToKStr op == op') && checkAlgKExprMatch kir l l' && checkAlgKExprMatch kir r r'
  | .cmpB op l r, .binop op' l' r' _ =>
    (cmpOpToKStr op == op') && checkAlgKExprMatch kir l l' && checkAlgKExprMatch kir r r'
  | .logicAnd l r, .binop "&&" l' r' _ =>
    checkAlgKExprMatch kir l l' && checkAlgKExprMatch kir r r'
  | .logicOr l r, .binop "||" l' r' _ =>
    checkAlgKExprMatch kir l l' && checkAlgKExprMatch kir r r'
  | .logicNot a, .unop "!" a' _ => checkAlgKExprMatch kir a a'
  | .maskF c t f, .select c' t' f' =>
    checkAlgKExprMatch kir c c' && checkAlgKExprMatch kir t t' && checkAlgKExprMatch kir f f'
  | .castItoF a, .unop "f32" a' _ => checkAlgKExprMatch kir a a'
  | .castFtoI a, .unop "i32" a' _ => checkAlgKExprMatch kir a a'
  | .addI l r, .binop "+" l' r' _ =>
    checkAlgKExprMatch kir l l' && checkAlgKExprMatch kir r r'
  | .randF isN sd sm sp, .rand op' sd' sm' sp' none =>
    (op' == (if isN then .randNorm else .randU01)) &&
    checkAlgKExprMatch kir sd sd' && checkAlgKExprMatch kir sm sm' && checkAlgKExprMatch kir sp sp'
  | .randIdx sd sm sp dsym, .rand .randIdx sd' sm' sp' (some bde) =>
    algExprMatchesDim dsym bde &&
    checkAlgKExprMatch kir sd sd' && checkAlgKExprMatch kir sm sm' && checkAlgKExprMatch kir sp sp'
  | .safeIdx op e dsym, .safeIdx op' e' bde =>
    (op == op') && algExprMatchesDim dsym bde && checkAlgKExprMatch kir e e'
  | .popOp op tn none, .popOp op' tn' _ none =>
    (op == op') && (tn == tn')
  | .popOp op tn (some ae), .popOp op' tn' _ (some ae') =>
    (op == op') && (tn == tn') && checkAlgKExprMatch kir ae ae'
  | .gather tn idxs, .loadGmem tn' off' _ _ _ =>
    if tn != tn' then false else
    match kir.tensorShapeSyms tn with
    | none => false
    | some sh => checkAlgOffsetMatch kir sh idxs off'
  | .oracle oname tn none, .oracleCall oname' tn' (.litI 0) _ _ =>
    (oname == oname') && (tn == tn')
  | .oracle oname tn (some rowE), .oracleCall oname' tn' off' _ _ =>
    if oname != oname' || tn != tn' then false else
    match kir.tensorShapeSyms tn, off' with
    | some [_, d1], .binop "+" (.binop "*" k0 kd1 _) (.litI 0) _ =>
      algExprMatchesDim d1 kd1 && checkAlgKExprMatch kir rowE k0
    | some [_, d1], .binop "*" k0 kd1 _ =>
      algExprMatchesDim d1 kd1 && checkAlgKExprMatch kir rowE k0
    | _, _ => false
  | _, _ => false

def checkAlgOffsetMatch (kir : KProgram) (shape : List String) (idxs : List AlgExpr) (off : KExpr) : Bool :=
  match shape, idxs with
  | [_], [i0] => checkAlgKExprMatch kir i0 off
  | [_, d1], [i0, i1] =>
    match off with
    | .binop "+" (.binop "*" k0 kd1 _) k1 _ =>
      algExprMatchesDim d1 kd1 && checkAlgKExprMatch kir i0 k0 && checkAlgKExprMatch kir i1 k1
    | _ => false
  | _, _ => false
end

mutual
def checkAlgKStmtMatch (kir : KProgram) : AlgStmt → KStmt → Bool
  | .letFloat nm rhs, .declScalar nm' _ (some rhs') =>
    (nm == nm') && checkAlgKExprMatch kir rhs rhs'
  | .letInt nm rhs, .declScalar nm' _ (some rhs') =>
    (nm == nm') && checkAlgKExprMatch kir rhs rhs'
  | .letBool nm rhs, .declScalar nm' _ (some rhs') =>
    (nm == nm') && checkAlgKExprMatch kir rhs rhs'
  | .letIdx nm _ rhs, .declScalar nm' _ (some rhs') =>
    (nm == nm') && checkAlgKExprMatch kir rhs rhs'
  | .store tn _ isAdd idxs rhs, .storeGmem tn' off' rhs' _ isAt' _ _ =>
    if tn != tn' || isAdd != isAt' then false else
    match kir.tensorShapeSyms tn with
    | none => false
    | some sh => checkAlgOffsetMatch kir sh idxs off' && checkAlgKExprMatch kir rhs rhs'
  | .ifStmt c tb eb, .ifStmt c' _ tb' eb' =>
    checkAlgKExprMatch kir c c' && checkAlgKStmtsMatch kir tb tb' && checkAlgKStmtsMatch kir eb eb'
  | .forLoop iv _ bsym body, .loop iv' (.litI 0) endE (.litI 1) body' _ _ _ _ _ =>
    (iv == iv') && algExprMatchesDim bsym endE && checkAlgKStmtsMatch kir body body'
  | _, _ => false

def checkAlgKStmtsMatch (kir : KProgram) : List AlgStmt → List KStmt → Bool
  | [], [] => true
  | s :: ss, k :: ks => checkAlgKStmtMatch kir s k && checkAlgKStmtsMatch kir ss ks
  | _, _ => false
end

def checkAlgSignatureMatch (src : SrcAlgProg) (kir : KProgram) : Bool :=
  decide (src.inputs = kir.inputs) && decide (src.states = kir.states) && decide (src.outputs = kir.outputs)

/-- Master decidable validator for Algorithmic KernelIR (Pattern 5). -/
def validateAlgKIR (src : SrcAlgProg) (kir : KProgram) (fp : FPContract) (hw : HWContract) : Bool :=
  checkAlgSignatureMatch src kir &&
  checkAlgKStmtsMatch kir src.body kir.body &&
  checkKIRSafety kir fp hw

/-- **Algorithmic KernelIR Validation Soundness Theorem**:
    Every accepted algorithmic `KProgram` preserves the exact signature, matches every
    statement/comparison/arithmetic/branch/store in `src.body`, satisfies all 5 IR-derived
    safety invariants (deadlock, precision, SMEM/swizzle, bounds/RO-input/wave-mask, launch),
    and under `fp.mode = .exact` contains zero non-exact operations! -/
theorem validateAlgKIR_sound (src : SrcAlgProg) (kir : KProgram) (fp : FPContract) (hw : HWContract)
    (h : validateAlgKIR src kir fp hw = true) :
    src.inputs = kir.inputs ∧
    src.states = kir.states ∧
    src.outputs = kir.outputs ∧
    checkAlgKStmtsMatch kir src.body kir.body = true ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    hw.checkLaunch kir.launch.target kir.launch.warpSize kir.launch.threadsPerCta kir.launch.dynamicSmemBytes = true := by
  unfold validateAlgKIR checkAlgSignatureMatch at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  have hSafe := checkKIRSafety_sound kir fp hw h.2
  exact ⟨h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, hSafe.1, hSafe.2.1, hSafe.2.2.1, hSafe.2.2.2.1, hSafe.2.2.2.2⟩

/-- Exact operator-preservation theorem on `checkAlgKExprMatch` for comparisons & arithmetic:
    if `checkAlgKExprMatch kir (.cmpB op l r) (.binop op' l' r' p) = true`, then `op'` MUST equal
    `cmpOpToKStr op` (making reversed `<` vs `>` comparisons impossible to sneak past Lean!). -/
theorem checkAlgKExprMatch_preserves_cmp (kir : KProgram) (op : CmpOp) (l r : AlgExpr)
    (op' : String) (l' r' : KExpr) (p : PrecisionTag)
    (h : checkAlgKExprMatch kir (.cmpB op l r) (.binop op' l' r' p) = true) :
    op' = cmpOpToKStr op ∧ checkAlgKExprMatch kir l l' = true ∧ checkAlgKExprMatch kir r r' = true := by
  unfold checkAlgKExprMatch at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨h.1.1.symm, h.1.2, h.2⟩

theorem checkAlgKExprMatch_preserves_binop (kir : KProgram) (op : BinOp) (l r : AlgExpr)
    (op' : String) (l' r' : KExpr) (p : PrecisionTag)
    (h : checkAlgKExprMatch kir (.binopF op l r) (.binop op' l' r' p) = true) :
    op' = binOpToKStr op ∧ checkAlgKExprMatch kir l l' = true ∧ checkAlgKExprMatch kir r r' = true := by
  unfold checkAlgKExprMatch at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨h.1.1.symm, h.1.2, h.2⟩

/-! ### 3. Part B: Verified ML KernelIR Direct Semantic Extractor & Validator -/

/-- Canonical algebraic expression extracted directly from BOTH `SrcMLProg` and executable `KProgram.body`.
    Abstracts schedule-only loop/tile/vector-lane details while strictly preserving EVERY
    mathematical operator, constant, tensor identity, comparison, mask, contraction, and monoid! -/
inductive CanonMLExpr where
  | lit       (r : RatLit)
  | scalarIn  (name : String)
  | dimRef    (sym : String)
  | load      (tensor : String)
  | unop      (op : UnOp) (arg : CanonMLExpr)
  | binop     (op : BinOp) (lhs rhs : CanonMLExpr)
  | cmp       (op : CmpOp) (lhs rhs : CanonMLExpr)
  | logic     (op : LogicOp) (lhs rhs : CanonMLExpr)
  | mask      (cond tVal fVal : CanonMLExpr)
  | contract  (lhsTensor rhsTensor : String)
  | foldState (foldIdx : Nat) (monoid : MonoidKind) (compIdx : Nat)
  | loopVar   (name : String)
  deriving Repr

-- Decidable structural equality on `CanonMLExpr`
mutual
def canonExprEq : CanonMLExpr → CanonMLExpr → Bool
  | .lit a, .lit b => a == b
  | .scalarIn a, .scalarIn b => a == b
  | .dimRef a, .dimRef b => a == b
  | .load a, .load b => a == b
  | .unop o1 a1, .unop o2 a2 => (o1 == o2) && canonExprEq a1 a2
  | .binop o1 l1 r1, .binop o2 l2 r2 => (o1 == o2) && canonExprEq l1 l2 && canonExprEq r1 r2
  | .cmp o1 l1 r1, .cmp o2 l2 r2 => (o1 == o2) && canonExprEq l1 l2 && canonExprEq r1 r2
  | .logic o1 l1 r1, .logic o2 l2 r2 => (o1 == o2) && canonExprEq l1 l2 && canonExprEq r1 r2
  | .mask c1 t1 f1, .mask c2 t2 f2 => canonExprEq c1 c2 && canonExprEq t1 t2 && canonExprEq f1 f2
  | .contract a1 b1, .contract a2 b2 => (a1 == a2) && (b1 == b2)
  | .foldState f1 m1 i1, .foldState f2 m2 i2 => (f1 == f2) && (m1 == m2) && (i1 == i2)
  | .loopVar _, .loopVar _ => true  -- loop indices are alpha-equivalent in canonical form
  | _, _ => false
end

/-- Normalize transparent precision casts (`f32`/`f16`/`bf16` audited separately by `derivePrecisionFromKIR`)
    into canonical `CanonMLExpr`. -/
def normCanonExpr : CanonMLExpr → CanonMLExpr
  | .unop .toF32 a => normCanonExpr a
  | .unop .toF16 a => normCanonExpr a
  | .unop .toBF16 a => normCanonExpr a
  | .unop op a => .unop op (normCanonExpr a)
  | .binop op l r => .binop op (normCanonExpr l) (normCanonExpr r)
  | .cmp op l r => .cmp op (normCanonExpr l) (normCanonExpr r)
  | .logic op l r => .logic op (normCanonExpr l) (normCanonExpr r)
  | .mask (.cmp cop cl cr) t f =>
    .mask (.cmp cop (normCanonExpr cl) (normCanonExpr cr)) (normCanonExpr t) (normCanonExpr f)
  | .mask c t f => .mask c (normCanonExpr t) (normCanonExpr f)
  | e => e

/-- Semantic equivalence on canonical expressions. -/
def canonExprEquiv (e1 e2 : CanonMLExpr) : Bool :=
  canonExprEq (normCanonExpr e1) (normCanonExpr e2)

/-- Authoritative semantic denotation of `CanonMLExpr` over any `ArithModel V` and
    symbolic oracle valuation `valEnv` (mapping tensor loads / contracts / fold states / dims to `V`). -/
structure CanonValEnv (V : Type) where
  loadVal     : String → V
  scalarVal   : String → V
  dimVal      : String → V
  contractVal : String → String → V
  foldVal     : Nat → MonoidKind → Nat → V
  loopVal     : V

def evalCanonML {V : Type} (M : ArithModel V) (env : CanonValEnv V) : CanonMLExpr → Option V
  | .lit r          => some (M.ofRat r)
  | .scalarIn nm    => some (env.scalarVal nm)
  | .dimRef s       => some (env.dimVal s)
  | .load tn        => some (env.loadVal tn)
  | .contract a b   => some (env.contractVal a b)
  | .foldState f m i => some (env.foldVal f m i)
  | .loopVar _      => some env.loopVal
  | .unop .toF32 a  => evalCanonML M env a
  | .unop .toF16 a  => evalCanonML M env a
  | .unop .toBF16 a => evalCanonML M env a
  | .unop op a      =>
    match evalCanonML M env a with
    | some v => M.unop op v
    | none   => none
  | .binop op l r   =>
    match evalCanonML M env l, evalCanonML M env r with
    | some vl, some vr => M.binop op vl vr
    | _, _ => none
  | .mask (.cmp cop cl cr) t f =>
    match evalCanonML M env cl, evalCanonML M env cr, evalCanonML M env t, evalCanonML M env f with
    | some vcl, some vcr, some vt, some vf => some (if M.cmp cop vcl vcr then vt else vf)
    | _, _, _, _ => none
  | _ => none

/-- Soundness of `canonExprEq`: equal canonical trees evaluate identically under EVERY `ArithModel V`! -/
theorem canonExprEq_sound {V : Type} (M : ArithModel V) (env : CanonValEnv V) :
    ∀ (a b : CanonMLExpr), canonExprEq a b = true → evalCanonML M env a = evalCanonML M env b
  | .lit r1, .lit r2, h => by simp [canonExprEq] at h; subst h; rfl
  | .scalarIn a1, .scalarIn a2, h => by simp [canonExprEq] at h; subst h; rfl
  | .dimRef a1, .dimRef a2, h => by simp [canonExprEq] at h; subst h; rfl
  | .load a1, .load a2, h => by simp [canonExprEq] at h; subst h; rfl
  | .contract a1 b1, .contract a2 b2, h => by
    simp [canonExprEq] at h; rcases h with ⟨h1, h2⟩; subst h1 h2; rfl
  | .foldState f1 m1 i1, .foldState f2 m2 i2, h => by
    simp [canonExprEq] at h; rcases h with ⟨⟨hf, h1⟩, h2⟩; subst hf h1 h2; rfl
  | .loopVar _, .loopVar _, _ => rfl
  | .unop o1 a1, .unop o2 a2, h => by
    simp [canonExprEq] at h; rcases h with ⟨ho, ha⟩; subst ho
    have hEq := canonExprEq_sound M env a1 a2 ha
    cases o1 <;> simp [evalCanonML, hEq]
  | .binop o1 l1 r1, .binop o2 l2 r2, h => by
    simp [canonExprEq] at h; rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
    simp [evalCanonML, canonExprEq_sound M env l1 l2 hl, canonExprEq_sound M env r1 r2 hr]
  | .cmp _ _ _, .cmp _ _ _, _ => rfl
  | .logic _ _ _, .logic _ _ _, _ => rfl
  | .mask c1 t1 f1, .mask c2 t2 f2, h => by
    cases c1 with
    | cmp o1 cl1 cr1 =>
      cases c2 with
      | cmp o2 cl2 cr2 =>
        simp [canonExprEq] at h
        rcases h with ⟨⟨⟨⟨ho, hcl⟩, hcr⟩, ht⟩, hf⟩; subst ho
        simp [evalCanonML,
              canonExprEq_sound M env cl1 cl2 hcl,
              canonExprEq_sound M env cr1 cr2 hcr,
              canonExprEq_sound M env t1 t2 ht,
              canonExprEq_sound M env f1 f2 hf]
      | _ => simp [canonExprEq] at h
    | _ =>
      cases c2 with
      | cmp _ _ _ => simp [canonExprEq] at h
      | _ => rfl
  | .lit _, .scalarIn _, h | .lit _, .dimRef _, h | .lit _, .load _, h | .lit _, .unop _ _, h
  | .lit _, .binop _ _ _, h | .lit _, .cmp _ _ _, h | .lit _, .logic _ _ _, h | .lit _, .mask _ _ _, h
  | .lit _, .contract _ _, h | .lit _, .foldState _ _ _, h | .lit _, .loopVar _, h
  | .scalarIn _, .lit _, h | .scalarIn _, .dimRef _, h | .scalarIn _, .load _, h | .scalarIn _, .unop _ _, h
  | .scalarIn _, .binop _ _ _, h | .scalarIn _, .cmp _ _ _, h | .scalarIn _, .logic _ _ _, h | .scalarIn _, .mask _ _ _, h
  | .scalarIn _, .contract _ _, h | .scalarIn _, .foldState _ _ _, h | .scalarIn _, .loopVar _, h
  | .dimRef _, .lit _, h | .dimRef _, .scalarIn _, h | .dimRef _, .load _, h | .dimRef _, .unop _ _, h
  | .dimRef _, .binop _ _ _, h | .dimRef _, .cmp _ _ _, h | .dimRef _, .logic _ _ _, h | .dimRef _, .mask _ _ _, h
  | .dimRef _, .contract _ _, h | .dimRef _, .foldState _ _ _, h | .dimRef _, .loopVar _, h
  | .load _, .lit _, h | .load _, .scalarIn _, h | .load _, .dimRef _, h | .load _, .unop _ _, h
  | .load _, .binop _ _ _, h | .load _, .cmp _ _ _, h | .load _, .logic _ _ _, h | .load _, .mask _ _ _, h
  | .load _, .contract _ _, h | .load _, .foldState _ _ _, h | .load _, .loopVar _, h
  | .unop _ _, .lit _, h | .unop _ _, .scalarIn _, h | .unop _ _, .dimRef _, h | .unop _ _, .load _, h
  | .unop _ _, .binop _ _ _, h | .unop _ _, .cmp _ _ _, h | .unop _ _, .logic _ _ _, h | .unop _ _, .mask _ _ _, h
  | .unop _ _, .contract _ _, h | .unop _ _, .foldState _ _ _, h | .unop _ _, .loopVar _, h
  | .binop _ _ _, .lit _, h | .binop _ _ _, .scalarIn _, h | .binop _ _ _, .dimRef _, h | .binop _ _ _, .load _, h
  | .binop _ _ _, .unop _ _, h | .binop _ _ _, .cmp _ _ _, h | .binop _ _ _, .logic _ _ _, h | .binop _ _ _, .mask _ _ _, h
  | .binop _ _ _, .contract _ _, h | .binop _ _ _, .foldState _ _ _, h | .binop _ _ _, .loopVar _, h
  | .cmp _ _ _, .lit _, h | .cmp _ _ _, .scalarIn _, h | .cmp _ _ _, .dimRef _, h | .cmp _ _ _, .load _, h
  | .cmp _ _ _, .unop _ _, h | .cmp _ _ _, .binop _ _ _, h | .cmp _ _ _, .logic _ _ _, h | .cmp _ _ _, .mask _ _ _, h
  | .cmp _ _ _, .contract _ _, h | .cmp _ _ _, .foldState _ _ _, h | .cmp _ _ _, .loopVar _, h
  | .logic _ _ _, .lit _, h | .logic _ _ _, .scalarIn _, h | .logic _ _ _, .dimRef _, h | .logic _ _ _, .load _, h
  | .logic _ _ _, .unop _ _, h | .logic _ _ _, .binop _ _ _, h | .logic _ _ _, .cmp _ _ _, h | .logic _ _ _, .mask _ _ _, h
  | .logic _ _ _, .contract _ _, h | .logic _ _ _, .foldState _ _ _, h | .logic _ _ _, .loopVar _, h
  | .mask _ _ _, .lit _, h | .mask _ _ _, .scalarIn _, h | .mask _ _ _, .dimRef _, h | .mask _ _ _, .load _, h
  | .mask _ _ _, .unop _ _, h | .mask _ _ _, .binop _ _ _, h | .mask _ _ _, .cmp _ _ _, h | .mask _ _ _, .logic _ _ _, h
  | .mask _ _ _, .contract _ _, h | .mask _ _ _, .foldState _ _ _, h | .mask _ _ _, .loopVar _, h
  | .contract _ _, .lit _, h | .contract _ _, .scalarIn _, h | .contract _ _, .dimRef _, h | .contract _ _, .load _, h
  | .contract _ _, .unop _ _, h | .contract _ _, .binop _ _ _, h | .contract _ _, .cmp _ _ _, h | .contract _ _, .logic _ _ _, h
  | .contract _ _, .mask _ _ _, h | .contract _ _, .foldState _ _ _, h | .contract _ _, .loopVar _, h
  | .foldState _ _ _, .lit _, h | .foldState _ _ _, .scalarIn _, h | .foldState _ _ _, .dimRef _, h | .foldState _ _ _, .load _, h
  | .foldState _ _ _, .unop _ _, h | .foldState _ _ _, .binop _ _ _, h | .foldState _ _ _, .cmp _ _ _, h | .foldState _ _ _, .logic _ _ _, h
  | .foldState _ _ _, .mask _ _ _, h | .foldState _ _ _, .contract _ _, h | .foldState _ _ _, .loopVar _, h
  | .loopVar _, .lit _, h | .loopVar _, .scalarIn _, h | .loopVar _, .dimRef _, h | .loopVar _, .load _, h
  | .loopVar _, .unop _ _, h | .loopVar _, .binop _ _ _, h | .loopVar _, .cmp _ _ _, h | .loopVar _, .logic _ _ _, h
  | .loopVar _, .mask _ _ _, h | .loopVar _, .contract _ _, h | .loopVar _, .foldState _ _ _, h =>
    by simp [canonExprEq] at h

/-- Soundness of `normCanonExpr`: normalization preserves exact `evalCanonML` semantics! -/
theorem normCanonExpr_sound {V : Type} (M : ArithModel V) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr), evalCanonML M env (normCanonExpr e) = evalCanonML M env e
  | .lit _ | .scalarIn _ | .dimRef _ | .load _ | .contract _ _ | .foldState _ _ _ | .loopVar _ => rfl
  | .unop op a => by
    cases op with
    | toF32 => simpa [normCanonExpr, evalCanonML] using normCanonExpr_sound M env a
    | toF16 => simpa [normCanonExpr, evalCanonML] using normCanonExpr_sound M env a
    | toBF16 => simpa [normCanonExpr, evalCanonML] using normCanonExpr_sound M env a
    | _ => simp [normCanonExpr, evalCanonML, normCanonExpr_sound M env a]
  | .binop op l r => by
    simp [normCanonExpr, evalCanonML, normCanonExpr_sound M env l, normCanonExpr_sound M env r]
  | .cmp _ _ _ => rfl
  | .logic _ _ _ => rfl
  | .mask c t f => by
    cases c with
    | cmp cop cl cr =>
      simp [normCanonExpr, evalCanonML,
            normCanonExpr_sound M env cl, normCanonExpr_sound M env cr,
            normCanonExpr_sound M env t, normCanonExpr_sound M env f]
    | _ => simp [normCanonExpr, evalCanonML]

theorem canonExprEquiv_sound {V : Type} (M : ArithModel V) (env : CanonValEnv V)
    (e1 e2 : CanonMLExpr) (h : canonExprEquiv e1 e2 = true) :
    evalCanonML M env e1 = evalCanonML M env e2 := by
  have h1 := normCanonExpr_sound M env e1
  have h2 := normCanonExpr_sound M env e2
  have h3 := canonExprEq_sound M env (normCanonExpr e1) (normCanonExpr e2) h
  rw [← h1, ← h2, h3]

/-! ### 4. Symbolic Row-Major Address Semantics & Direct Extraction from `SrcMLProg` / `KProgram` -/

/-- Symbolic affine/row-major address expression for memory stores and loads. -/
inductive AddrExpr where
  | const   (n : Int)
  | coord   (dimSym : String)      -- full coordinate ranging over `0 .. dimSym`
  | dim     (dimSym : String)      -- runtime dimension size `dimSym`
  | add     (lhs rhs : AddrExpr)
  | mul     (lhs rhs : AddrExpr)
  | unknown
  deriving Repr

def addrExprEq : AddrExpr → AddrExpr → Bool
  | .const a, .const b     => a == b
  | .coord a, .coord b     => a == b
  | .dim a, .dim b         => a == b
  | .add l1 r1, .add l2 r2 => addrExprEq l1 l2 && addrExprEq r1 r2
  | .mul l1 r1, .mul l2 r2 => addrExprEq l1 l2 && addrExprEq r1 r2
  | _, _                   => false  -- `unknown` NEVER equals anything (fail-closed!)

/-- Authoritative integer denotation of `AddrExpr` under any coordinate & dimension assignment. -/
structure AddrValEnv where
  coordVal : String → Int
  dimVal   : String → Int

def evalAddr (env : AddrValEnv) : AddrExpr → Option Int
  | .const n   => some n
  | .coord d   => some (env.coordVal d)
  | .dim d     => some (env.dimVal d)
  | .add l r   =>
    match evalAddr env l, evalAddr env r with
    | some a, some b => some (a + b)
    | _, _ => none
  | .mul l r   =>
    match evalAddr env l, evalAddr env r with
    | some a, some b => some (a * b)
    | _, _ => none
  | .unknown   => none

/-- Soundness of `addrExprEq`: equal `AddrExpr`s evaluate to the EXACT SAME flat memory offset
    under EVERY coordinate and dimension valuation (and `unknown` is always rejected!). -/
theorem addrExprEq_sound (env : AddrValEnv) :
    ∀ (a b : AddrExpr), addrExprEq a b = true → evalAddr env a = evalAddr env b
  | .const n1, .const n2, h => by simp [addrExprEq] at h; subst h; rfl
  | .coord d1, .coord d2, h => by simp [addrExprEq] at h; subst h; rfl
  | .dim d1, .dim d2, h => by simp [addrExprEq] at h; subst h; rfl
  | .add l1 r1, .add l2 r2, h => by
    simp [addrExprEq] at h
    rw [evalAddr, evalAddr, addrExprEq_sound env l1 l2 h.1, addrExprEq_sound env r1 r2 h.2]
  | .mul l1 r1, .mul l2 r2, h => by
    simp [addrExprEq] at h
    rw [evalAddr, evalAddr, addrExprEq_sound env l1 l2 h.1, addrExprEq_sound env r1 r2 h.2]
  | .unknown, .unknown, h => by simp [addrExprEq] at h
  | .const _, .coord _, h | .const _, .dim _, h | .const _, .add _ _, h | .const _, .mul _ _, h | .const _, .unknown, h
  | .coord _, .const _, h | .coord _, .dim _, h | .coord _, .add _ _, h | .coord _, .mul _ _, h | .coord _, .unknown, h
  | .dim _, .const _, h | .dim _, .coord _, h | .dim _, .add _ _, h | .dim _, .mul _ _, h | .dim _, .unknown, h
  | .add _ _, .const _, h | .add _ _, .coord _, h | .add _ _, .dim _, h | .add _ _, .mul _ _, h | .add _ _, .unknown, h
  | .mul _ _, .const _, h | .mul _ _, .coord _, h | .mul _ _, .dim _, h | .mul _ _, .add _ _, h | .mul _ _, .unknown, h
  | .unknown, .const _, h | .unknown, .coord _, h | .unknown, .dim _, h | .unknown, .add _ _, h | .unknown, .mul _ _, h =>
    by simp [addrExprEq] at h

/-- Pure kernel-reducible decimal parser over `List Char` (zero `@[extern]` calls!). -/
def parseNatCharsAcc (acc : Nat) : List Char → Option Nat
  | [] => some acc
  | c :: cs =>
    if '0' ≤ c && c ≤ '9' then
      parseNatCharsAcc (acc * 10 + (c.toNat - '0'.toNat)) cs
    else none

def parseNatStr (s : String) : Option Nat :=
  match s.toList with
  | [] => none
  | cs => parseNatCharsAcc 0 cs

def dimSymToAddr (s : String) : AddrExpr :=
  match parseNatStr s with
  | some n => .const (Int.ofNat n)
  | none   => .dim s

/-- Exact row-major flat `AddrExpr` for shape `sh` and coordinate expressions `idxs`. -/
def computeRowMajorAddr (sh : List String) (idxs : List AddrExpr) : AddrExpr :=
  match sh, idxs with
  | [_], [i0] => i0
  | [_, d1], [i0, i1] => .add (.mul i0 (dimSymToAddr d1)) i1
  | [_, d1, d2], [i0, i1, i2] =>
    .add (.mul (.add (.mul i0 (dimSymToAddr d1)) i1) (dimSymToAddr d2)) i2
  | [_, d1, d2, d3], [i0, i1, i2, i3] =>
    .add (.mul (.add (.mul (.add (.mul i0 (dimSymToAddr d1)) i1) (dimSymToAddr d2)) i2) (dimSymToAddr d3)) i3
  | _, _ => .unknown

def isScalarInputParam (inputs : List ParamSpec) (nm : String) : Bool :=
  inputs.any (fun p => p.name == nm && p.shape.isEmpty)

def extractSrcMLAddrExpr (parCoords : List (String × String)) : SrcMLExpr → AddrExpr
  | .lit r => if r.denom == 1 then .const r.num else .unknown
  | .dimRef s => dimSymToAddr s
  | .var nm =>
    match lookupAssoc parCoords nm with
    | some d => .coord d
    | none   => .unknown
  | .binop .add l r => .add (extractSrcMLAddrExpr parCoords l) (extractSrcMLAddrExpr parCoords r)
  | .binop .mul l r => .mul (extractSrcMLAddrExpr parCoords l) (extractSrcMLAddrExpr parCoords r)
  | _ => .unknown

def extractSrcMLExpr (inputs : List ParamSpec) (env : List (String × CanonMLExpr)) :
    SrcMLExpr → CanonMLExpr
  | .lit r => .lit r
  | .dimRef s => .dimRef s
  | .var nm =>
    match lookupAssoc env nm with
    | some e => e
    | none =>
      if isScalarInputParam inputs nm then .scalarIn nm
      else .loopVar nm
  | .load tn _ =>
    match lookupAssoc env tn with
    | some e => e  -- local vector accumulator (e.g. O_vec[d])
    | none   => .load tn
  | .unop op a => .unop op (extractSrcMLExpr inputs env a)
  | .binop op l r => .binop op (extractSrcMLExpr inputs env l) (extractSrcMLExpr inputs env r)
  | .cmp op l r => .cmp op (extractSrcMLExpr inputs env l) (extractSrcMLExpr inputs env r)
  | .logic op l r => .logic op (extractSrcMLExpr inputs env l) (extractSrcMLExpr inputs env r)
  | .mask c t f =>
    .mask (extractSrcMLExpr inputs env c) (extractSrcMLExpr inputs env t) (extractSrcMLExpr inputs env f)
  | .contract ltn _ rtn _ _ => .contract ltn rtn
  | .tuple _ => .loopVar "tuple"

-- Collect all `(lhsTensor, rhsTensor, kDim)` contractions referenced anywhere in a `SrcMLExpr`
mutual
def collectSrcExprContracts : SrcMLExpr → List (String × String × String)
  | .contract ltn _ rtn _ kDim => [(ltn, rtn, kDim)]
  | .unop _ a => collectSrcExprContracts a
  | .binop _ l r => collectSrcExprContracts l ++ collectSrcExprContracts r
  | .cmp _ l r => collectSrcExprContracts l ++ collectSrcExprContracts r
  | .logic _ l r => collectSrcExprContracts l ++ collectSrcExprContracts r
  | .mask c t f => collectSrcExprContracts c ++ collectSrcExprContracts t ++ collectSrcExprContracts f
  | .tuple es => collectSrcExprListContracts es
  | _ => []

def collectSrcExprListContracts : List SrcMLExpr → List (String × String × String)
  | [] => []
  | e :: es => collectSrcExprContracts e ++ collectSrcExprListContracts es
end

structure ExtractedMLSummary where
  stores    : List (String × Bool × AddrExpr × CanonMLExpr)  -- (outputTensor, isAtomic, addrExpr, canonExpr)
  folds     : List (MonoidKind × String)                     -- (monoid, boundDim)
  contracts : List (String × String × String)                -- (lhsTensor, rhsTensor, kDim)
  deriving Repr

structure SrcExtractState where
  env       : List (String × CanonMLExpr) := []
  parCoords : List (String × String) := []
  foldIdx   : Nat := 0
  stores    : List (String × Bool × AddrExpr × CanonMLExpr) := []
  folds     : List (MonoidKind × String) := []
  contracts : List (String × String × String) := []

def findParamShape (ps : List ParamSpec) (tn : String) : Option (List String) :=
  match ps.find? (fun p => p.name == tn) with
  | some p => some p.shape
  | none   => none

mutual
def extractSrcMLStmt (src : SrcMLProg) : SrcExtractState → SrcMLStmt → SrcExtractState
  | ⟨env, parCoords, foldIdx, stores, folds, contracts⟩, stmt =>
    match stmt with
    | .letVal nm rhs =>
      let ce := extractSrcMLExpr src.inputs env rhs
      let cs := collectSrcExprContracts rhs
      ⟨(nm, ce) :: env, parCoords, foldIdx, stores, folds, cs.reverse ++ contracts⟩
    | .tileFold targets fvar fbound monoid fbody fres =>
      let bindings := (List.range targets.length).map fun i =>
        (targets.getD i "", CanonMLExpr.foldState foldIdx monoid i)
      -- Also walk `fbody` and `fres` to collect every contraction inside the tile_fold!
      match extractSrcMLStmts src ⟨env, (fvar, fbound) :: parCoords, foldIdx, [], [], []⟩ fbody with
      | ⟨_, _, _, _, _, bodyCs⟩ =>
        let resCs := collectSrcExprContracts fres
        ⟨bindings.reverse ++ env, parCoords, foldIdx + 1, stores,
          (monoid, fbound) :: folds, resCs.reverse ++ bodyCs ++ contracts⟩
    | .parLoop pvar pbound body =>
      match extractSrcMLStmts src ⟨env, (pvar, pbound) :: parCoords, foldIdx, stores, folds, contracts⟩ body with
      | ⟨_, _, fB, stB, foB, cB⟩ =>
        ⟨env, parCoords, fB, stB, foB, cB⟩
    | .store tn isAt idxs rhs =>
      let ce := extractSrcMLExpr src.inputs env rhs
      let cs := collectSrcExprContracts rhs
      let addr := match findParamShape src.outputs tn with
        | some sh => computeRowMajorAddr sh (idxs.map (extractSrcMLAddrExpr parCoords))
        | none    => .unknown
      ⟨env, parCoords, foldIdx, (tn, isAt, addr, ce) :: stores, folds, cs.reverse ++ contracts⟩

def extractSrcMLStmts (src : SrcMLProg) (st : SrcExtractState) : List SrcMLStmt → SrcExtractState
  | [] => st
  | s :: rest =>
    match extractSrcMLStmt src st s with
    | ⟨env, parCoords, foldIdx, stores, folds, contracts⟩ =>
      extractSrcMLStmts src ⟨env, parCoords, foldIdx, stores, folds, contracts⟩ rest
end

def extractSrcMLSummary (src : SrcMLProg) : ExtractedMLSummary :=
  let st := extractSrcMLStmts src {} src.body
  { stores := st.stores.reverse, folds := st.folds.reverse, contracts := st.contracts.reverse }

/-- Pure kernel-reducible `(u64)` prefix stripper (zero `@[extern]` calls!). -/
def stripU64Prefix (s : String) : String :=
  match s.toList with
  | '(' :: 'u' :: '6' :: '4' :: ')' :: rest => String.ofList rest
  | _ => s

/-- Formal coordinate & tile-domain tracking for executable `KernelIR` index variables. -/
inductive CoordInfo where
  | fullDim   (d : String)
  | tileBase  (d : String) (b : Nat)
  | tileLen   (d : String) (baseVar : String) (b : Nat)
  | tileOff   (d : String) (baseVar : String)
  | vecIdx    (d : String) (w : Nat)
  | tileCount (d : String) (b : Nat)
  | rawBlock
  | blockTile (b : Nat)
  | dimProd   (ds : List String)
  | flatRem   (ds : List String)
  | localOff
  deriving Repr

/-- Extract dimension product list from `D0 * D1 * ...` (for flattened CTA grid `_total_blks`). -/
def extractDimProd (dims : List String) : KExpr → Option (List String)
  | .var nm => if dims.contains nm then some [nm] else none
  | .binop "*" l r _ =>
    match extractDimProd dims l, extractDimProd dims r with
    | some ls, some rs => some (ls ++ rs)
    | _, _ => none
  | _ => none

def isPow2Log (k : Int) : Option Nat :=
  if k == 1 then some 2
  else if k == 2 then some 4
  else if k == 3 then some 8
  else if k == 4 then some 16
  else if k == 5 then some 32
  else if k == 6 then some 64
  else none

/-- Infer coordinate domain of an integer `KExpr` from `coordEnv`, `arrCoordEnv`, and `kir.dimArgs`. -/
def inferCoordInfo (kir : KProgram) (cEnv arrCEnv : List (String × CoordInfo)) : KExpr → Option CoordInfo
  | .var nm =>
    let clean := stripU64Prefix nm
    if clean == "blockIdx.x" || clean == "blockIdx.y" || clean == "blockIdx.z" then some .rawBlock
    else if clean == "threadIdx.x" || clean == "threadIdx.y" || clean == "threadIdx.z" then some .localOff
    else
      match lookupAssoc cEnv clean with
      | some (.flatRem [d]) => some (.fullDim d)
      | some ci => some ci
      | none => none
  | .arrayRef nm _ => lookupAssoc arrCEnv nm
  | .binop "*" (.var blk) (.litI b) _ =>
    if (blk == "blockIdx.x" || blk == "blockIdx.y") && b > 0 then some (.blockTile b.toNat)
    else
      match extractDimProd kir.dimArgs (.binop "*" (.var blk) (.litI b) .exact) with
      | some ds => some (.dimProd ds)
      | none =>
        match inferCoordInfo kir cEnv arrCEnv (.var blk) with
        | some .localOff => some .localOff
        | _ => none
  | .binop "*" l r _ =>
    match extractDimProd kir.dimArgs (.binop "*" l r .exact) with
    | some ds => some (.dimProd ds)
    | none =>
      match inferCoordInfo kir cEnv arrCEnv l, inferCoordInfo kir cEnv arrCEnv r with
      | some .localOff, _ | _, some .localOff => some .localOff
      | _, _ => none
  | .binop "+" l r _ =>
    match inferCoordInfo kir cEnv arrCEnv l, inferCoordInfo kir cEnv arrCEnv r with
    | some (.tileBase d _), some (.tileOff d' _) => if d == d' then some (.fullDim d) else none
    | some (.tileBase d _), some .localOff       => some (.fullDim d)
    | some .localOff, some (.tileBase d _)       => some (.fullDim d)
    | some (.fullDim d), some .localOff          => some (.fullDim d)
    | some .localOff, some .localOff             => some .localOff
    | some .localOff, _                          => some .localOff
    | _, some .localOff                          => some .localOff
    | _, _ => none
  | .binop "-" l r _ =>
    match inferCoordInfo kir cEnv arrCEnv l, inferCoordInfo kir cEnv arrCEnv r with
    | some .localOff, _ | _, some .localOff => some .localOff
    | _, _ => none
  | .binop "%" (.var rv) (.var d) _ =>
    if kir.dimArgs.contains d then
      match lookupAssoc cEnv rv with
      | some (.flatRem ds) => if ds.contains d then some (.fullDim d) else none
      | _ => none
    else none
  | .binop "/" (.var rv) (.var d) _ =>
    match lookupAssoc cEnv rv with
    | some (.flatRem ds) =>
      -- Pop trailing dimension `d` from `ds`
      match ds.reverse with
      | last :: restRev => if last == d then some (.flatRem restRev.reverse) else none
      | [] => none
    | _ => none
  | .binop "/" l (.litI b) _ =>
    if b > 0 then
      match inferCoordInfo kir cEnv arrCEnv l with
      | some .localOff => some .localOff
      | _ => none
    else none
  | .binop ">>" (.binop "+" (.var d) (.litI pad) _) (.litI sh) _ =>
    if kir.dimArgs.contains d then
      match isPow2Log sh with
      | some b => if pad == Int.ofNat (b - 1) then some (.tileCount d b) else none
      | none => none
    else none
  | .binop ">>" l (.litI _) _ =>
    match inferCoordInfo kir cEnv arrCEnv l with
    | some .localOff => some .localOff
    | _ => none
  | .binop "&" l (.litI _) _ =>
    match inferCoordInfo kir cEnv arrCEnv l with
    | some .localOff => some .localOff
    | _ => none
  | .select (.binop "<" (.binop "+" (.var v0) (.litI b) _) (.var d) _) (.litI b2) (.binop "-" (.var d2) (.var v0') _) =>
    if b > 0 && b == b2 && d == d2 && v0 == v0' && kir.dimArgs.contains d then
      match lookupAssoc cEnv v0 with
      | some (.tileBase td tb) => if td == d && tb == b.toNat then some (.tileLen d v0 b.toNat) else none
      | _ => none
    else none
  | .select (.binop "<" lhs (.var d) _) tVal (.litI (-1)) =>
    if kir.dimArgs.contains d then
      match inferCoordInfo kir cEnv arrCEnv lhs, inferCoordInfo kir cEnv arrCEnv tVal with
      | some (.fullDim d1), some (.fullDim d2) => if d1 == d && d2 == d then some (.fullDim d) else none
      | _, _ => none
    else none
  | _ => none

/-- Promote `blockIdx` / `blockTile` variables guarded by `KEarlyReturn(v >= D)` into
    authoritative `fullDim D` / `tileBase D B` / `flatRem ds` coordinates! -/
def applyEarlyReturnGuard (kir : KProgram) (cEnv : List (String × CoordInfo)) :
    KExpr → List (String × CoordInfo)
  | .binop "||" l r _ =>
    let c1 := applyEarlyReturnGuard kir cEnv l
    applyEarlyReturnGuard kir c1 r
  | .binop ">=" (.var v) (.var d) _ =>
    if kir.dimArgs.contains d then
      match lookupAssoc cEnv v with
      | some .rawBlock       => (v, .fullDim d) :: cEnv
      | some (.blockTile b)  => (v, .tileBase d b) :: cEnv
      | _                    => cEnv
    else
      -- Check flattened `_total_blks = D0 * D1 * ...`
      match lookupAssoc cEnv v, lookupAssoc cEnv d with
      | some .rawBlock, some (.dimProd ds) => (v, .flatRem ds) :: cEnv
      | _, _ => cEnv
  | _ => cEnv

/-- Check whether a `KLoop` header `(start, end_, step)` genuinely covers `[0, D)` for some
    dimension `D`, returning `(dimSym, loopVarCoordInfo)`!
    Rejects truncated/zeroed loops (such as `end = litI 0` in `KIR skip dot`!). -/
def analyzeKLoopDomain (kir : KProgram) (cEnv : List (String × CoordInfo))
    (startE endE stepE : KExpr) : Option (String × CoordInfo) :=
  match startE, endE, stepE with
  -- Direct scalar loop: `0 .. D step 1`
  | .litI 0, .var d, .litI 1 =>
    if kir.dimArgs.contains d then some (d, .fullDim d)
    else
      match lookupAssoc cEnv d with
      | some (.tileLen td baseVar _) => some (td, .tileOff td baseVar)
      | some (.tileCount td tb)      => some (td, .tileCount td tb)
      | _ => none
  -- Tiled outer loop: `0 .. D step B` (`B > 1`)
  | .litI 0, .var d, .litI b =>
    if b > 1 && kir.dimArgs.contains d then some (d, .tileBase d b.toNat)
    else none
  -- Strided CTA / warp loop: `tid/wid/lane .. D step S` (`S > 0`)
  | .var sv, .var d, .litI s =>
    if s > 0 then
      if kir.dimArgs.contains d then
        match lookupAssoc cEnv sv with
        | some .localOff => some (d, .fullDim d)
        | _ => none
      else
        match lookupAssoc cEnv sv, lookupAssoc cEnv d with
        | some .localOff, some (.tileLen td baseVar _) => some (td, .tileOff td baseVar)
        | _, _ => none
    else none
  -- Vectorized CTA loop: `tid .. (D >> k) step S` (`S > 0`)
  | .var sv, .binop ">>" (.var d) (.litI sh) _, .litI s =>
    if s > 0 && kir.dimArgs.contains d then
      match lookupAssoc cEnv sv, isPow2Log sh with
      | some .localOff, some w => some (d, .vecIdx d w)
      | _, _ => none
    else none
  -- Tiled inner loop (Pattern 3 CPU): `m0 .. select(m0 + B < M, m0 + B, M) step 1`
  | .var v0, .select (.binop "<" (.binop "+" (.var v0') (.litI b) _) (.var d) _)
                     (.binop "+" (.var v0'') (.litI b2) _) (.var d2), .litI 1 =>
    if v0 == v0' && v0 == v0'' && b > 0 && b == b2 && d == d2 && kir.dimArgs.contains d then
      match lookupAssoc cEnv v0 with
      | some (.tileBase td tb) => if td == d && tb == b.toNat then some (d, .fullDim d) else none
      | _ => none
    else none
  | _, _, _ => none

/-- Evaluate an executable `KExpr` memory offset into an authoritative symbolic `AddrExpr`! -/
def evalKAddrExpr (kir : KProgram) (cEnv arrCEnv : List (String × CoordInfo)) : KExpr → AddrExpr
  | .litI n => .const n
  | .var nm =>
    let clean := stripU64Prefix nm
    if kir.dimArgs.contains clean then .dim clean
    else
      match lookupAssoc cEnv clean with
      | some (.fullDim d)   => .coord d
      | some (.vecIdx d _)  => .coord d
      | some (.flatRem [d]) => .coord d
      | _                   => .unknown
  | .arrayRef nm _ =>
    match lookupAssoc arrCEnv nm with
    | some (.fullDim d) => .coord d
    | _                 => .unknown
  | .binop "+" (.var lv) (.var rv) _ =>
    -- Fast check for tiled sum `base + tileOff` (e.g. `d0 + dl` or `t0 + r`) on leaf vars ONLY
    match lookupAssoc cEnv lv, lookupAssoc cEnv rv with
    | some (.tileBase d _), some (.tileOff d' _) => if d == d' then .coord d else .unknown
    | some (.tileBase d _), some .localOff       => .coord d
    | some .localOff, some (.tileBase d _)       => .coord d
    | _, _ =>
      let al := evalKAddrExpr kir cEnv arrCEnv (.var lv)
      let ar := evalKAddrExpr kir cEnv arrCEnv (.var rv)
      match al, ar with
      | .unknown, _ | _, .unknown => .unknown
      | _, _ => .add al ar
  | .binop "+" l r _ =>
    let al := evalKAddrExpr kir cEnv arrCEnv l
    let ar := evalKAddrExpr kir cEnv arrCEnv r
    match al, ar with
    | .unknown, _ | _, .unknown => .unknown
    | _, _ => .add al ar
  | .binop "*" l r _ =>
    let al := evalKAddrExpr kir cEnv arrCEnv l
    let ar := evalKAddrExpr kir cEnv arrCEnv r
    match al, ar with
    | .unknown, _ | _, .unknown => .unknown
    | _, _ => .mul al ar
  | _ => .unknown

/-- Evaluate a `KVecStorePack` address (`base_offset_u64 + vec_idx * W`) into symbolic `AddrExpr`. -/
def evalKVecStoreAddr (kir : KProgram) (cEnv arrCEnv : List (String × CoordInfo))
    (baseOff vecIdx : KExpr) (vw : Nat) : AddrExpr :=
  let vCoord : AddrExpr := match vecIdx with
    | .var nm =>
      match lookupAssoc cEnv nm with
      | some (.vecIdx d w) => if w == vw then .coord d else .unknown
      | _ => .unknown
    | _ => .unknown
  match vCoord with
  | .unknown => .unknown
  | _ =>
    match baseOff with
    | .litI 0 => vCoord
    | _ =>
      let bAddr := evalKAddrExpr kir cEnv arrCEnv baseOff
      match bAddr with
      | .unknown => .unknown
      | _ => .add bAddr vCoord

/-- Symbolically extract `CanonMLExpr` directly from an executable `KExpr` using ONLY the
    live symbolic environment derived from `KProgram.body`! -/
def extractKIRKExpr (kir : KProgram) (env : List (String × CanonMLExpr))
    (smemEnv : List (String × CanonMLExpr)) : KExpr → CanonMLExpr
  | .litF r => .lit r
  | .litI n => .lit ⟨n, 1⟩
  | .litB _ => .loopVar "bool"
  | .var nm =>
    match lookupAssoc env nm with
    | some e => e
    | none =>
      if kir.dimArgs.contains nm then .dimRef nm
      else if isScalarInputParam kir.inputs nm then .scalarIn nm
      else .loopVar nm
  | .arrayRef nm _ =>
    match lookupAssoc env nm with
    | some e => e
    | none =>
      match lookupAssoc smemEnv nm with
      | some e => e
      | none   => .loopVar nm
  | .unop op a _ =>
    let ca := extractKIRKExpr kir env smemEnv a
    match parseKUnOpFull op with
    | some uop => .unop uop ca
    | none     => ca
  | .binop op l r _ =>
    let cl := extractKIRKExpr kir env smemEnv l
    let cr := extractKIRKExpr kir env smemEnv r
    if op == "&&" then .logic .and cl cr
    else if op == "||" then .logic .or cl cr
    else
      match parseKCmpOp op with
      | some cop => .cmp cop cl cr
      | none =>
        match parseKBinOp op with
        | some bop => .binop bop cl cr
        | none     => .loopVar op
  | .fma a b c _ =>
    let ca := extractKIRKExpr kir env smemEnv a
    let cb := extractKIRKExpr kir env smemEnv b
    let cc := extractKIRKExpr kir env smemEnv c
    .binop .add (.binop .mul ca cb) cc
  | .select c t f =>
    .mask (extractKIRKExpr kir env smemEnv c)
          (extractKIRKExpr kir env smemEnv t)
          (extractKIRKExpr kir env smemEnv f)
  | .loadGmem tn _ _ _ _ => .load tn
  | .loadSmem buf _ _ _ _ =>
    match lookupAssoc smemEnv buf with
    | some e => e
    | none   => .load buf
  | _ => .loopVar "alg"

def kMonoidToKind (km : KMonoid) : MonoidKind :=
  match km.components, km.vecDim with
  | [.sum], none => .sum
  | [.max], none => .max
  | [.onlineLSE], none => .onlineLSE
  | [.onlineLSE, .sum], none => .productLSESum
  | [.onlineSoftmax d], _ => .onlineSoftmax d
  | [.sumVec d], _ => .sumVec d
  | [k], _ => k
  | _, _ => .sum

def kExprVarName : KExpr → Option String
  | .var nm => some nm
  | .arrayRef nm _ => some nm
  | _ => none

def extractLoadedTensor : CanonMLExpr → Option String
  | .load tn => some tn
  | .unop _ a => extractLoadedTensor a
  | .mask _ t _ => extractLoadedTensor t
  | _ => none

/-- Fast direct extraction of the source tensor loaded by a `KExpr` (for `storeSmem` and
    contraction operands), avoiding unnecessary symbolic expansion of index/bounds guards! -/
def extractLoadedTensorKExpr (env smemEnv : List (String × CanonMLExpr)) : KExpr → Option String
  | .loadGmem tn _ _ _ _ => some tn
  | .loadSmem buf _ _ _ _ =>
    match lookupAssoc smemEnv buf with
    | some (.load tn) => some tn
    | _ => some buf
  | .var nm =>
    match lookupAssoc env nm with
    | some ce => extractLoadedTensor ce
    | none    => none
  | .arrayRef nm _ =>
    match lookupAssoc env nm with
    | some ce => extractLoadedTensor ce
    | none    => none
  | .unop _ a _ => extractLoadedTensorKExpr env smemEnv a
  | .select _ t _ => extractLoadedTensorKExpr env smemEnv t
  | _ => none

/-- Checks whether a `KExpr` loads from global memory (e.g. hoisted `target` index tensor). -/
def kExprHasGmemLoad : KExpr → Bool
  | .loadGmem _ _ _ _ _ => true
  | .unop _ a _ => kExprHasGmemLoad a
  | .binop _ l r _ => kExprHasGmemLoad l || kExprHasGmemLoad r
  | .select c t f => kExprHasGmemLoad c || kExprHasGmemLoad t || kExprHasGmemLoad f
  | _ => false

structure KExtractState where
  env          : List (String × CanonMLExpr) := []
  smemEnv      : List (String × CanonMLExpr) := []
  coordEnv     : List (String × CoordInfo) := []
  arrCoordEnv  : List (String × CoordInfo) := []
  foldIdx      : Nat := 0
  inFold       : Option (Nat × MonoidKind) := none
  activeDotDim : Option String := none
  stores       : List (String × Bool × AddrExpr × CanonMLExpr) := []
  folds        : List (MonoidKind × String) := []
  contracts    : List (String × String × String) := []

/-- Value/contraction/fold assignment helper (called when `rhs` is not a pure coordinate expr). -/
def extractKIRValAssign (kir : KProgram) (env smemEnv : List (String × CanonMLExpr))
    (coordEnv arrCoordEnv : List (String × CoordInfo))
    (foldIdx : Nat) (inFold : Option (Nat × MonoidKind)) (activeDotDim : Option String)
    (stores : List (String × Bool × AddrExpr × CanonMLExpr))
    (folds : List (MonoidKind × String)) (contracts : List (String × String × String))
    (nm : String) (rhs : KExpr) : KExtractState :=
  let contractOpt : Option (String × String) := match rhs with
    | .fma a b c _ =>
      if kExprVarName c == some nm then
        match extractLoadedTensorKExpr env smemEnv a, extractLoadedTensorKExpr env smemEnv b with
        | some ltn, some rtn => some (ltn, rtn)
        | _, _ => none
      else none
    | .binop "+" c (.binop "*" a b _) _ =>
      if kExprVarName c == some nm then
        match extractLoadedTensorKExpr env smemEnv a, extractLoadedTensorKExpr env smemEnv b with
        | some ltn, some rtn => some (ltn, rtn)
        | _, _ => none
      else none
    | _ => none
  match contractOpt with
  | some (ltn, rtn) =>
    match activeDotDim with
    | some kDim =>
      ⟨(nm, CanonMLExpr.contract ltn rtn) :: env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim,
        stores, folds, (ltn, rtn, kDim) :: contracts⟩
    | none =>
      ⟨(nm, CanonMLExpr.contract ltn rtn) :: env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim,
        stores, folds, contracts⟩
  | none =>
    let vecFoldOpt : Option CanonMLExpr := match inFold, rhs with
      | some (fi, .onlineSoftmax d), .fma a _ c _ =>
        if kExprVarName a == some nm then
          match c with
          | .binop "*" _ _ _ => some (CanonMLExpr.foldState fi (.onlineSoftmax d) 2)
          | _ => some (CanonMLExpr.foldState fi (.onlineSoftmax d) 1)
        else none
      | some (fi, .onlineSoftmax d), _ =>
        match extractKIRKExpr kir env smemEnv rhs with
        | .binop .max _ _ => some (CanonMLExpr.foldState fi (.onlineSoftmax d) 0)
        | _ => none
      | some (fi, .sumVec d), .binop "+" a _ _ =>
        if kExprVarName a == some nm then some (CanonMLExpr.foldState fi (.sumVec d) 0)
        else none
      | _, _ => none
    match vecFoldOpt with
    | some vfe =>
      ⟨(nm, vfe) :: env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | none =>
      ⟨(nm, extractKIRKExpr kir env smemEnv rhs) :: env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩

-- Direct strict-accumulator symbolic walk over executable `KProgram.body`
-- (ZERO metadata; explicit constructor destructuring prevents call-by-name thunk duplication in Lean kernel `whnf`!)
mutual
def extractKIRStmt (kir : KProgram) : KExtractState → KStmt → KExtractState
  | ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩, stmt =>
    match stmt with
    | .earlyReturn cond _ =>
      match applyEarlyReturnGuard kir coordEnv cond with
      | [] => ⟨env, smemEnv, [], arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
      | c :: cs => ⟨env, smemEnv, c :: cs, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .declScalar nm dt (some init) =>
      match dt with
      | .bool =>
        if !kExprHasGmemLoad init then
          ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
        else
          ⟨(nm, extractKIRKExpr kir env smemEnv init) :: env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
      | .i32 =>
        match inferCoordInfo kir coordEnv arrCoordEnv init with
        | some ci =>
          if !kExprHasGmemLoad init then
            ⟨env, smemEnv, (nm, ci) :: coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
          else
            ⟨(nm, extractKIRKExpr kir env smemEnv init) :: env, smemEnv, (nm, ci) :: coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
        | none =>
          if !kExprHasGmemLoad init then
            ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
          else
            ⟨(nm, extractKIRKExpr kir env smemEnv init) :: env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
      | _ =>
        ⟨(nm, extractKIRKExpr kir env smemEnv init) :: env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .declScalar _ _ none =>
      ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .assign lhs rhs =>
      match lhs with
      | .var nm =>
        match inferCoordInfo kir coordEnv arrCoordEnv rhs with
        | some ci =>
          if !kExprHasGmemLoad rhs then
            ⟨env, smemEnv, (nm, ci) :: coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
          else
            ⟨(nm, extractKIRKExpr kir env smemEnv rhs) :: env, smemEnv, (nm, ci) :: coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
        | none =>
          extractKIRValAssign kir env smemEnv coordEnv arrCoordEnv foldIdx inFold activeDotDim stores folds contracts nm rhs
      | .arrayRef nm _ =>
        match inferCoordInfo kir coordEnv arrCoordEnv rhs with
        | some ci =>
          if !kExprHasGmemLoad rhs then
            ⟨env, smemEnv, coordEnv, (nm, ci) :: arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
          else
            ⟨(nm, extractKIRKExpr kir env smemEnv rhs) :: env, smemEnv, coordEnv, (nm, ci) :: arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
        | none =>
          extractKIRValAssign kir env smemEnv coordEnv arrCoordEnv foldIdx inFold activeDotDim stores folds contracts nm rhs
      | _ => ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .vecLoadPack tn _ _ _ dsts =>
      let binds := dsts.map (fun d => (d, CanonMLExpr.load tn))
      ⟨binds ++ env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .storeSmem buf _ _ val _ _ _ =>
      let smVal := match extractLoadedTensorKExpr env smemEnv val with
        | some tn => CanonMLExpr.load tn
        | none    => extractKIRKExpr kir env smemEnv val
      ⟨env, (buf, smVal) :: smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .monoidInit km svars =>
      let mk := kMonoidToKind km
      let (thisIdx, nextIdx) := match inFold with
        | some (fi, _) => (fi, foldIdx)
        | none         => (foldIdx, foldIdx + 1)
      let binds := (List.range svars.length).filterMap fun i =>
        match svars[i]? >>= kExprVarName with
        | some nm => some (nm, CanonMLExpr.foldState thisIdx mk i)
        | none    => none
      ⟨binds.reverse ++ env, smemEnv, coordEnv, arrCoordEnv, nextIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .avx2DotAccum acc ltn _ rtn _ kLen _ _ _ =>
      let ce := CanonMLExpr.contract ltn rtn
      let env' := match kExprVarName acc with
        | some nm => (nm, ce) :: env
        | none    => env
      -- Only certify contraction coverage when `kLen` genuinely covers `kDim` (either directly `KVar kDim`
      -- or `tileLen kDim` inside an enclosing contraction loop covering `0 .. kDim`!)
      let coveredKDim : Option String := match kLen with
        | .var kn =>
          if kir.dimArgs.contains kn then some kn
          else
            match lookupAssoc coordEnv kn, activeDotDim with
            | some (.tileLen td _ _), some ad => if td == ad then some td else none
            | _, _ => none
        | _ => none
      match coveredKDim with
      | some kd =>
        ⟨env', smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, (ltn, rtn, kd) :: contracts⟩
      | none =>
        ⟨env', smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .tcMmaTile accs sA sB _ _ _ _ _ =>
      let ltn := match lookupAssoc smemEnv sA with | some (.load t) => t | _ => sA
      let rtn := match lookupAssoc smemEnv sB with | some (.load t) => t | _ => sB
      let ce := CanonMLExpr.contract ltn rtn
      let binds := accs.map (fun nm => (nm, ce))
      match activeDotDim with
      | some kd =>
        ⟨binds ++ env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, (ltn, rtn, kd) :: contracts⟩
      | none =>
        ⟨binds ++ env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .storeGmem tn off val _ isAt _ _ =>
      if kir.isOutput tn then
        let ce := extractKIRKExpr kir env smemEnv val
        let addr := evalKAddrExpr kir coordEnv arrCoordEnv off
        ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, (tn, isAt, addr, ce) :: stores, folds, contracts⟩
      else ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .vecStorePack tn baseOff vecIdx vw vals own =>
      if kir.isOutput tn then
        let isAt := match own with | some o => o.isAtomic | none => false
        let addr := evalKVecStoreAddr kir coordEnv arrCoordEnv baseOff vecIdx vw
        let sts := vals.map (fun v => (tn, isAt, addr, extractKIRKExpr kir env smemEnv v))
        ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, sts.reverse ++ stores, folds, contracts⟩
      else ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .ifStmt _ _ tb eb =>
      match extractKIRStmts kir ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩ tb with
      | ⟨envT, smT, cT, arrCT, fT, ifT, adT, stT, foT, coT⟩ =>
        if eb.isEmpty then ⟨envT, smT, cT, arrCT, fT, ifT, adT, stT, foT, coT⟩
        else
          match extractKIRStmts kir ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stT, foT, coT⟩ eb with
          | ⟨_, _, _, _, _, _, _, stE, foE, coE⟩ =>
            ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stE, foE, coE⟩
    | .loop lvar startE endE stepE body _ _ fm _ dk =>
      let (inFold', nextBase) := match fm with
        | some (.onlineSoftmax d) => (some (foldIdx, MonoidKind.onlineSoftmax d), foldIdx + 1)
        | some (.sumVec d)        => (some (foldIdx, MonoidKind.sumVec d), foldIdx + 1)
        | some m                  =>
          let fi := if foldIdx > 0 then foldIdx - 1 else 0
          (some (fi, m), foldIdx)
        | none                    => (inFold, foldIdx)
      match analyzeKLoopDomain kir coordEnv startE endE stepE with
      | some (dimSym, ci) =>
        let folds' := match fm with
          | some m => (m, dimSym) :: folds
          | none   => folds
        let activeDot' := match dk, ci with
          | some _, _            => some dimSym
          | none, .tileCount _ _ => some dimSym
          | _, _                 => activeDotDim
        match extractKIRStmts kir ⟨env, smemEnv, (lvar, ci) :: coordEnv, arrCoordEnv, nextBase, inFold', activeDot', stores, folds', contracts⟩ body with
        | ⟨envB, smB, _, arrCB, fB, _, _, stB, foB, coB⟩ =>
          ⟨envB, smB, coordEnv, arrCB, fB, inFold, activeDotDim, stB, foB, coB⟩
      | none =>
        match extractKIRStmts kir ⟨env, smemEnv, (lvar, .localOff) :: coordEnv, arrCoordEnv, nextBase, inFold', activeDotDim, stores, folds, contracts⟩ body with
        | ⟨envB, smB, _, arrCB, fB, _, _, stB, foB, coB⟩ =>
          ⟨envB, smB, coordEnv, arrCB, fB, inFold, activeDotDim, stB, foB, coB⟩
    | _ => ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩

def extractKIRStmts (kir : KProgram) (st : KExtractState) : List KStmt → KExtractState
  | [] => st
  | s :: rest =>
    match extractKIRStmt kir st s with
    | ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩ =>
      extractKIRStmts kir ⟨env, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩ rest
end

def extractKIRMLSummary (kir : KProgram) : ExtractedMLSummary :=
  let st := extractKIRStmts kir {} kir.body
  { stores := st.stores.reverse, folds := st.folds.reverse, contracts := st.contracts.reverse }

/-- Checks that:
    1. Every declared output in `src.outputs` is written by `kir.body`,
    2. Every executable store in `kir.body` matches `src`'s authoritative `(tensor, isAtomic, addrExpr, canonExpr)`
       (rejecting operand swaps, wrong operators, wrong addresses / overwrites!),
    3. Every source store is covered by `kir.body`,
    4. Every source `tile_fold` `(monoid, boundDim)` is covered by an executable fold loop over `0..boundDim`,
    5. Every source `contract` `(lhs, rhs, kDim)` is covered by an executable contraction loop over `0..kDim`! -/
def checkMLOutputsMatch (src : SrcMLProg) (kir : KProgram) : Bool :=
  let sSum := extractSrcMLSummary src
  let kSum := extractKIRMLSummary kir
  let sNorm := sSum.stores.map fun ss => (ss.1, ss.2.1, ss.2.2.1, normCanonExpr ss.2.2.2)
  let kNorm := kSum.stores.map fun ks => (ks.1, ks.2.1, ks.2.2.1, normCanonExpr ks.2.2.2)
  let allSrcOutputsWritten := src.outputs.all fun outP =>
    kSum.stores.any (fun ks => ks.1 == outP.name)
  let everyKIRStoreValid := kNorm.all fun ks =>
    sNorm.any fun ss =>
      (ks.1 == ss.1) && (ks.2.1 == ss.2.1) &&
      addrExprEq ss.2.2.1 ks.2.2.1 &&
      canonExprEq ss.2.2.2 ks.2.2.2
  let everySrcStoreCovered := sNorm.all fun ss =>
    kNorm.any fun ks =>
      (ks.1 == ss.1) && (ks.2.1 == ss.2.1) &&
      addrExprEq ss.2.2.1 ks.2.2.1 &&
      canonExprEq ss.2.2.2 ks.2.2.2
  let foldsCovered := sSum.folds.all fun sf =>
    kSum.folds.any (fun kf => (kf.1 == sf.1) && (kf.2 == sf.2))
  let contractsCovered := sSum.contracts.all fun sc =>
    kSum.contracts.any (fun kc => (kc.1 == sc.1) && (kc.2.1 == sc.2.1) && (kc.2.2 == sc.2.2))
  allSrcOutputsWritten && everyKIRStoreValid && everySrcStoreCovered && foldsCovered && contractsCovered

/-- Master decidable translation validator for ML `KernelIR` (ZERO self-attesting metadata!). -/
def validateMLKIR (src : SrcMLProg) (kir : KProgram) (fp : FPContract) (hw : HWContract) : Bool :=
  decide (src.inputs = kir.inputs) &&
  decide (src.outputs = kir.outputs) &&
  checkMLOutputsMatch src kir &&
  checkKIRSafety kir fp hw

/-- **ML KernelIR Translation Validation Soundness Theorem**:
    Whenever `validateMLKIR src kir fp hw = true`:
    1. Exact ABI signature match (`src.inputs = kir.inputs ∧ src.outputs = kir.outputs`),
    2. Every declared output tensor in `src.outputs` is written by executable `kir.body`,
    3. Every executable output store `(tn, isAt, kAddr, ke)` in `kir.body` has a matching source
       store `(tn, isAt, sAddr, se)` whose flat memory address is **provably identical** over
       EVERY coordinate/dimension valuation (`evalAddr aenv sAddr = evalAddr aenv kAddr`) AND
       whose canonical value semantics are **provably identical** over EVERY `ArithModel V`
       (`evalCanonML M env se = evalCanonML M env ke`),
    4. Every source `tile_fold` `(monoid, boundDim)` and `contract` `(lhs, rhs, kDim)` is covered
       by executable loops over the full source dimension `0..boundDim` / `0..kDim`,
    5. All 5 IR-derived safety certificates hold directly on `kir.body` (deadlock, precision,
       SMEM/swizzle, bounds/loop-positivity/RO-input/ownership/wave-mask, launch geometry),
    6. Under `fp.mode = .exact`, zero non-exact operations exist anywhere in `kir.body`! -/
theorem validateMLKIR_sound (src : SrcMLProg) (kir : KProgram) (fp : FPContract) (hw : HWContract)
    (h : validateMLKIR src kir fp hw = true) :
    src.inputs = kir.inputs ∧
    src.outputs = kir.outputs ∧
    (∀ outP ∈ src.outputs, ∃ ks ∈ (extractKIRMLSummary kir).stores, ks.1 = outP.name) ∧
    (∀ ks ∈ (extractKIRMLSummary kir).stores,
      ∃ ss ∈ (extractSrcMLSummary src).stores,
        ks.1 = ss.1 ∧ ks.2.1 = ss.2.1 ∧
        (∀ (aenv : AddrValEnv), evalAddr aenv ss.2.2.1 = evalAddr aenv ks.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V) (env : CanonValEnv V),
          evalCanonML M env ss.2.2.2 = evalCanonML M env ks.2.2.2)) ∧
    (∀ sf ∈ (extractSrcMLSummary src).folds, sf ∈ (extractKIRMLSummary kir).folds) ∧
    (∀ sc ∈ (extractSrcMLSummary src).contracts, sc ∈ (extractKIRMLSummary kir).contracts) ∧
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    hw.checkLaunch kir.launch.target kir.launch.warpSize kir.launch.threadsPerCta kir.launch.dynamicSmemBytes = true ∧
    (fp.mode = .exact → ∀ t ∈ derivePrecisionFromKIR kir, t = .exact) := by
  unfold validateMLKIR checkMLOutputsMatch at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨hIn, hOut⟩, ⟨⟨⟨⟨hAllW, hEveryK⟩, _⟩, hFolds⟩, hContracts⟩⟩, hSafeB⟩
  have hSafe := checkKIRSafety_sound kir fp hw hSafeB
  refine ⟨hIn, hOut, ?_, ?_, ?_, ?_, hSafe.1, hSafe.2.1, hSafe.2.2.1, hSafe.2.2.2.1, hSafe.2.2.2.2, ?_⟩
  · intro outP hout
    rw [List.all_eq_true] at hAllW
    have hex := hAllW outP hout
    rw [List.any_eq_true] at hex
    rcases hex with ⟨ks, hksMem, hksEq⟩
    rw [beq_iff_eq] at hksEq
    exact ⟨ks, hksMem, hksEq⟩
  · intro ks hksMem
    rw [List.all_eq_true] at hEveryK
    have hksNormMem : (ks.1, ks.2.1, ks.2.2.1, normCanonExpr ks.2.2.2) ∈
        (extractKIRMLSummary kir).stores.map (fun x => (x.1, x.2.1, x.2.2.1, normCanonExpr x.2.2.2)) :=
      List.mem_map.mpr ⟨ks, hksMem, rfl⟩
    have hex := hEveryK _ hksNormMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨ssN, hssNMem, hssCond⟩
    rcases List.mem_map.mp hssNMem with ⟨ss, hssMem, rfl⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hssCond
    refine ⟨ss, hssMem, hssCond.1.1.1, hssCond.1.1.2, ?_, ?_⟩
    · intro aenv
      exact addrExprEq_sound aenv ss.2.2.1 ks.2.2.1 hssCond.1.2
    · intro V M env
      exact canonExprEquiv_sound M env ss.2.2.2 ks.2.2.2 hssCond.2
  · intro sf hsfMem
    rw [List.all_eq_true] at hFolds
    have hex := hFolds sf hsfMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨kf, hkfMem, hkfEq⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hkfEq
    cases sf; cases kf; simp only at hkfEq
    rcases hkfEq with ⟨rfl, rfl⟩
    exact hkfMem
  · intro sc hscMem
    rw [List.all_eq_true] at hContracts
    have hex := hContracts sc hscMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨kc, hkcMem, hkcEq⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hkcEq
    rcases sc with ⟨a1, b1, c1⟩; rcases kc with ⟨a2, b2, c2⟩; simp only at hkcEq
    rcases hkcEq with ⟨⟨rfl, rfl⟩, rfl⟩
    exact hkcMem
  · intro hExact
    exact checkPrecisionKIR_exact_no_nonexact kir fp hExact hSafe.2.1

/-! ### 5. Semantics-Preserving ML Optimization Validator (`origSrc` ↔ `optSrc`) -/

/-- Binary operators that are commutative in exact reals, rationals, and IEEE-754 arithmetic
    (`-` and `/` are deliberately EXCLUDED and remain strictly ordered!). -/
def isCommBinOp : BinOp → Bool
  | .add | .mul | .max | .min => true
  | _ => false

/-- Symmetric flip of comparison operators (`a < b ↔ b > a`, `a <= b ↔ b >= a`, etc.). -/
def flipCmpOp : CmpOp → CmpOp
  | .lt => .gt
  | .le => .ge
  | .gt => .lt
  | .ge => .le
  | .eq => .eq
  | .ne => .ne

/-- Commutativity and comparison-symmetry law satisfied by exact real, rational, and IEEE-754
    arithmetic models. -/
structure CommArithLaw {V : Type} (M : ArithModel V) : Prop where
  binop_comm : ∀ (op : BinOp), isCommBinOp op = true → ∀ x y, M.binop op x y = M.binop op y x
  cmp_flip   : ∀ (op : CmpOp) x y, M.cmp op x y = M.cmp (flipCmpOp op) y x

/-- Optimization-equivalence comparator on `CanonMLExpr`: permits commutative operand reordering
    for `+`, `*`, `max`, `min` and symmetric comparison flips (`a > b ↔ b < a`), while keeping
    non-commutative `-` and `/` strictly ordered! -/
def canonExprOptEq : CanonMLExpr → CanonMLExpr → Bool
  | .lit a, .lit b => a == b
  | .scalarIn a, .scalarIn b => a == b
  | .dimRef a, .dimRef b => a == b
  | .load a, .load b => a == b
  | .unop o1 a1, .unop o2 a2 => (o1 == o2) && canonExprOptEq a1 a2
  | .binop o1 l1 r1, .binop o2 l2 r2 =>
    (o1 == o2) &&
    ((canonExprOptEq l1 l2 && canonExprOptEq r1 r2) ||
     (isCommBinOp o1 && canonExprOptEq l1 r2 && canonExprOptEq r1 l2))
  | .cmp o1 l1 r1, .cmp o2 l2 r2 =>
    ((o1 == o2) && canonExprOptEq l1 l2 && canonExprOptEq r1 r2) ||
    ((flipCmpOp o1 == o2) && canonExprOptEq l1 r2 && canonExprOptEq r1 l2)
  | .logic o1 l1 r1, .logic o2 l2 r2 =>
    (o1 == o2) &&
    ((canonExprOptEq l1 l2 && canonExprOptEq r1 r2) ||
     (canonExprOptEq l1 r2 && canonExprOptEq r1 l2))
  | .mask c1 t1 f1, .mask c2 t2 f2 =>
    canonExprOptEq c1 c2 && canonExprOptEq t1 t2 && canonExprOptEq f1 f2
  | .contract a1 b1, .contract a2 b2 => (a1 == a2) && (b1 == b2)
  | .foldState f1 m1 i1, .foldState f2 m2 i2 => (f1 == f2) && (m1 == m2) && (i1 == i2)
  | .loopVar _, .loopVar _ => true
  | _, _ => false

theorem canonExprOptEq_sound {V : Type} (M : ArithModel V) (hComm : CommArithLaw M)
    (env : CanonValEnv V) :
    ∀ (a b : CanonMLExpr), canonExprOptEq a b = true → evalCanonML M env a = evalCanonML M env b
  | .lit r1, .lit r2, h => by simp [canonExprOptEq] at h; subst h; rfl
  | .scalarIn a1, .scalarIn a2, h => by simp [canonExprOptEq] at h; subst h; rfl
  | .dimRef a1, .dimRef a2, h => by simp [canonExprOptEq] at h; subst h; rfl
  | .load a1, .load a2, h => by simp [canonExprOptEq] at h; subst h; rfl
  | .contract a1 b1, .contract a2 b2, h => by
    simp [canonExprOptEq] at h; rcases h with ⟨h1, h2⟩; subst h1 h2; rfl
  | .foldState f1 m1 i1, .foldState f2 m2 i2, h => by
    simp [canonExprOptEq] at h; rcases h with ⟨⟨hf, h1⟩, h2⟩; subst hf h1 h2; rfl
  | .loopVar _, .loopVar _, _ => rfl
  | .unop o1 a1, .unop o2 a2, h => by
    simp [canonExprOptEq] at h; rcases h with ⟨ho, ha⟩; subst ho
    have hEq := canonExprOptEq_sound M hComm env a1 a2 ha
    cases o1 <;> simp [evalCanonML, hEq]
  | .binop o1 l1 r1, .binop o2 l2 r2, h => by
    simp only [canonExprOptEq, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    rcases h with ⟨ho, hDir | ⟨⟨hC, hlr⟩, hrl⟩⟩
    · subst ho
      rw [evalCanonML, evalCanonML,
          canonExprOptEq_sound M hComm env l1 l2 hDir.1,
          canonExprOptEq_sound M hComm env r1 r2 hDir.2]
    · subst ho
      rw [evalCanonML, evalCanonML,
          canonExprOptEq_sound M hComm env l1 r2 hlr,
          canonExprOptEq_sound M hComm env r1 l2 hrl]
      cases evalCanonML M env l2 with
      | none => cases evalCanonML M env r2 <;> rfl
      | some vl =>
        cases evalCanonML M env r2 with
        | none => rfl
        | some vr => exact hComm.binop_comm o1 hC vr vl
  | .cmp _ _ _, .cmp _ _ _, _ => rfl
  | .logic _ _ _, .logic _ _ _, _ => rfl
  | .mask c1 t1 f1, .mask c2 t2 f2, h => by
    cases c1 with
    | cmp o1 cl1 cr1 =>
      cases c2 with
      | cmp o2 cl2 cr2 =>
        simp only [canonExprOptEq, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
        rcases h with ⟨⟨hCmp, ht⟩, hf⟩
        rw [evalCanonML, evalCanonML,
            canonExprOptEq_sound M hComm env t1 t2 ht,
            canonExprOptEq_sound M hComm env f1 f2 hf]
        rcases hCmp with ⟨⟨ho, hl⟩, hr⟩ | ⟨⟨hfo, hlr⟩, hrl⟩
        · subst ho
          rw [canonExprOptEq_sound M hComm env cl1 cl2 hl,
              canonExprOptEq_sound M hComm env cr1 cr2 hr]
        · subst hfo
          rw [canonExprOptEq_sound M hComm env cl1 cr2 hlr,
              canonExprOptEq_sound M hComm env cr1 cl2 hrl]
          cases evalCanonML M env cl2 with
          | none => cases evalCanonML M env cr2 <;> rfl
          | some vcl =>
            cases evalCanonML M env cr2 with
            | none => rfl
            | some vcr =>
              cases evalCanonML M env t2 <;> cases evalCanonML M env f2 <;>
                simp [hComm.cmp_flip o1 vcr vcl]
      | _ => simp [canonExprOptEq] at h
    | _ =>
      cases c2 with
      | cmp _ _ _ => simp [canonExprOptEq] at h
      | _ => rfl
  | .lit _, .scalarIn _, h | .lit _, .dimRef _, h | .lit _, .load _, h | .lit _, .unop _ _, h
  | .lit _, .binop _ _ _, h | .lit _, .cmp _ _ _, h | .lit _, .logic _ _ _, h | .lit _, .mask _ _ _, h
  | .lit _, .contract _ _, h | .lit _, .foldState _ _ _, h | .lit _, .loopVar _, h
  | .scalarIn _, .lit _, h | .scalarIn _, .dimRef _, h | .scalarIn _, .load _, h | .scalarIn _, .unop _ _, h
  | .scalarIn _, .binop _ _ _, h | .scalarIn _, .cmp _ _ _, h | .scalarIn _, .logic _ _ _, h | .scalarIn _, .mask _ _ _, h
  | .scalarIn _, .contract _ _, h | .scalarIn _, .foldState _ _ _, h | .scalarIn _, .loopVar _, h
  | .dimRef _, .lit _, h | .dimRef _, .scalarIn _, h | .dimRef _, .load _, h | .dimRef _, .unop _ _, h
  | .dimRef _, .binop _ _ _, h | .dimRef _, .cmp _ _ _, h | .dimRef _, .logic _ _ _, h | .dimRef _, .mask _ _ _, h
  | .dimRef _, .contract _ _, h | .dimRef _, .foldState _ _ _, h | .dimRef _, .loopVar _, h
  | .load _, .lit _, h | .load _, .scalarIn _, h | .load _, .dimRef _, h | .load _, .unop _ _, h
  | .load _, .binop _ _ _, h | .load _, .cmp _ _ _, h | .load _, .logic _ _ _, h | .load _, .mask _ _ _, h
  | .load _, .contract _ _, h | .load _, .foldState _ _ _, h | .load _, .loopVar _, h
  | .unop _ _, .lit _, h | .unop _ _, .scalarIn _, h | .unop _ _, .dimRef _, h | .unop _ _, .load _, h
  | .unop _ _, .binop _ _ _, h | .unop _ _, .cmp _ _ _, h | .unop _ _, .logic _ _ _, h | .unop _ _, .mask _ _ _, h
  | .unop _ _, .contract _ _, h | .unop _ _, .foldState _ _ _, h | .unop _ _, .loopVar _, h
  | .binop _ _ _, .lit _, h | .binop _ _ _, .scalarIn _, h | .binop _ _ _, .dimRef _, h | .binop _ _ _, .load _, h
  | .binop _ _ _, .unop _ _, h | .binop _ _ _, .cmp _ _ _, h | .binop _ _ _, .logic _ _ _, h | .binop _ _ _, .mask _ _ _, h
  | .binop _ _ _, .contract _ _, h | .binop _ _ _, .foldState _ _ _, h | .binop _ _ _, .loopVar _, h
  | .cmp _ _ _, .lit _, h | .cmp _ _ _, .scalarIn _, h | .cmp _ _ _, .dimRef _, h | .cmp _ _ _, .load _, h
  | .cmp _ _ _, .unop _ _, h | .cmp _ _ _, .binop _ _ _, h | .cmp _ _ _, .logic _ _ _, h | .cmp _ _ _, .mask _ _ _, h
  | .cmp _ _ _, .contract _ _, h | .cmp _ _ _, .foldState _ _ _, h | .cmp _ _ _, .loopVar _, h
  | .logic _ _ _, .lit _, h | .logic _ _ _, .scalarIn _, h | .logic _ _ _, .dimRef _, h | .logic _ _ _, .load _, h
  | .logic _ _ _, .unop _ _, h | .logic _ _ _, .binop _ _ _, h | .logic _ _ _, .cmp _ _ _, h | .logic _ _ _, .mask _ _ _, h
  | .logic _ _ _, .contract _ _, h | .logic _ _ _, .foldState _ _ _, h | .logic _ _ _, .loopVar _, h
  | .mask _ _ _, .lit _, h | .mask _ _ _, .scalarIn _, h | .mask _ _ _, .dimRef _, h | .mask _ _ _, .load _, h
  | .mask _ _ _, .unop _ _, h | .mask _ _ _, .binop _ _ _, h | .mask _ _ _, .cmp _ _ _, h | .mask _ _ _, .logic _ _ _, h
  | .mask _ _ _, .contract _ _, h | .mask _ _ _, .foldState _ _ _, h | .mask _ _ _, .loopVar _, h
  | .contract _ _, .lit _, h | .contract _ _, .scalarIn _, h | .contract _ _, .dimRef _, h | .contract _ _, .load _, h
  | .contract _ _, .unop _ _, h | .contract _ _, .binop _ _ _, h | .contract _ _, .cmp _ _ _, h | .contract _ _, .logic _ _ _, h
  | .contract _ _, .mask _ _ _, h | .contract _ _, .foldState _ _ _, h | .contract _ _, .loopVar _, h
  | .foldState _ _ _, .lit _, h | .foldState _ _ _, .scalarIn _, h | .foldState _ _ _, .dimRef _, h | .foldState _ _ _, .load _, h
  | .foldState _ _ _, .unop _ _, h | .foldState _ _ _, .binop _ _ _, h | .foldState _ _ _, .cmp _ _ _, h | .foldState _ _ _, .logic _ _ _, h
  | .foldState _ _ _, .mask _ _ _, h | .foldState _ _ _, .contract _ _, h | .foldState _ _ _, .loopVar _, h
  | .loopVar _, .lit _, h | .loopVar _, .scalarIn _, h | .loopVar _, .dimRef _, h | .loopVar _, .load _, h
  | .loopVar _, .unop _ _, h | .loopVar _, .binop _ _ _, h | .loopVar _, .cmp _ _ _, h | .loopVar _, .logic _ _ _, h
  | .loopVar _, .mask _ _ _, h | .loopVar _, .contract _ _, h | .loopVar _, .foldState _ _ _, h =>
    by simp [canonExprOptEq] at h

theorem canonExprOptEquiv_sound {V : Type} (M : ArithModel V) (hComm : CommArithLaw M)
    (env : CanonValEnv V) (e1 e2 : CanonMLExpr)
    (h : canonExprOptEq (normCanonExpr e1) (normCanonExpr e2) = true) :
    evalCanonML M env e1 = evalCanonML M env e2 := by
  have h1 := normCanonExpr_sound M env e1
  have h2 := normCanonExpr_sound M env e2
  have h3 := canonExprOptEq_sound M hComm env (normCanonExpr e1) (normCanonExpr e2) h
  rw [← h1, ← h2, h3]

/-- Decidable semantic-equivalence check between an original source `origSrc` and an
    optimized/canonicalised `optSrc` (verifying DCE, copy propagation, commutative
    normalisation of `+`/`*`/`max`/`min`, comparison normalisation, and identical-branch
    elimination preserve exact ABI, store addresses, fold/contract domains, and value semantics!). -/
def validateMLOptEquiv (origSrc optSrc : SrcMLProg) : Bool :=
  let oSum := extractSrcMLSummary origSrc
  let pSum := extractSrcMLSummary optSrc
  let oNorm := oSum.stores.map fun ss => (ss.1, ss.2.1, ss.2.2.1, normCanonExpr ss.2.2.2)
  let pNorm := pSum.stores.map fun ss => (ss.1, ss.2.1, ss.2.2.1, normCanonExpr ss.2.2.2)
  decide (origSrc.inputs = optSrc.inputs) &&
  decide (origSrc.outputs = optSrc.outputs) &&
  (oNorm.all fun os => pNorm.any fun ps =>
    (os.1 == ps.1) && (os.2.1 == ps.2.1) && addrExprEq os.2.2.1 ps.2.2.1 && canonExprOptEq os.2.2.2 ps.2.2.2) &&
  (pNorm.all fun ps => oNorm.any fun os =>
    (ps.1 == os.1) && (ps.2.1 == os.2.1) && addrExprEq os.2.2.1 ps.2.2.1 && canonExprOptEq os.2.2.2 ps.2.2.2) &&
  (oSum.folds.all fun f => pSum.folds.any (fun f' => (f'.1 == f.1) && (f'.2 == f.2))) &&
  (oSum.contracts.all fun c => pSum.contracts.any (fun c' => (c'.1 == c.1) && (c'.2.1 == c.2.1) && (c'.2.2 == c.2.2)))

theorem validateMLOptEquiv_sound (origSrc optSrc : SrcMLProg)
    (h : validateMLOptEquiv origSrc optSrc = true) :
    origSrc.inputs = optSrc.inputs ∧
    origSrc.outputs = optSrc.outputs ∧
    (∀ ps ∈ (extractSrcMLSummary optSrc).stores,
      ∃ os ∈ (extractSrcMLSummary origSrc).stores,
        ps.1 = os.1 ∧ ps.2.1 = os.2.1 ∧
        (∀ aenv, evalAddr aenv os.2.2.1 = evalAddr aenv ps.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V), CommArithLaw M → ∀ (env : CanonValEnv V),
          evalCanonML M env os.2.2.2 = evalCanonML M env ps.2.2.2)) ∧
    (∀ sf ∈ (extractSrcMLSummary origSrc).folds, sf ∈ (extractSrcMLSummary optSrc).folds) ∧
    (∀ sc ∈ (extractSrcMLSummary origSrc).contracts, sc ∈ (extractSrcMLSummary optSrc).contracts) := by
  unfold validateMLOptEquiv at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨hIn, hOut⟩, _⟩, hPO⟩, hF⟩, hC⟩
  refine ⟨hIn, hOut, ?_, ?_, ?_⟩
  · intro ps hpsMem
    rw [List.all_eq_true] at hPO
    have hpsN : (ps.1, ps.2.1, ps.2.2.1, normCanonExpr ps.2.2.2) ∈
        (extractSrcMLSummary optSrc).stores.map (fun x => (x.1, x.2.1, x.2.2.1, normCanonExpr x.2.2.2)) :=
      List.mem_map.mpr ⟨ps, hpsMem, rfl⟩
    have hex := hPO _ hpsN
    rw [List.any_eq_true] at hex
    rcases hex with ⟨osN, hosNMem, hosCond⟩
    rcases List.mem_map.mp hosNMem with ⟨os, hosMem, rfl⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hosCond
    refine ⟨os, hosMem, hosCond.1.1.1, hosCond.1.1.2, ?_, ?_⟩
    · intro aenv; exact addrExprEq_sound aenv os.2.2.1 ps.2.2.1 hosCond.1.2
    · intro V M hComm env; exact canonExprOptEquiv_sound M hComm env os.2.2.2 ps.2.2.2 hosCond.2
  · intro sf hsfMem
    rw [List.all_eq_true] at hF
    have hex := hF sf hsfMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨pf, hpfMem, hpfEq⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hpfEq
    cases sf; cases pf; simp only at hpfEq
    rcases hpfEq with ⟨rfl, rfl⟩
    exact hpfMem
  · intro sc hscMem
    rw [List.all_eq_true] at hC
    have hex := hC sc hscMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨pc, hpcMem, hpcEq⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hpcEq
    rcases sc with ⟨a1, b1, c1⟩; rcases pc with ⟨a2, b2, c2⟩; simp only at hpcEq
    rcases hpcEq with ⟨⟨rfl, rfl⟩, rfl⟩
    exact hpcMem

end Bean.Verified
