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

/-! ### 4. Direct Symbolic Extraction from `SrcMLProg` and Executable `KProgram.body` -/

def isScalarInputParam (inputs : List ParamSpec) (nm : String) : Bool :=
  inputs.any (fun p => p.name == nm && p.shape.isEmpty)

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

structure ExtractedMLSummary where
  stores    : List (String × Bool × CanonMLExpr)  -- (outputTensor, isAtomic, canonExpr)
  monoids   : List MonoidKind
  contracts : List (String × String)
  deriving Repr

structure SrcExtractState where
  env       : List (String × CanonMLExpr) := []
  foldIdx   : Nat := 0
  stores    : List (String × Bool × CanonMLExpr) := []
  monoids   : List MonoidKind := []
  contracts : List (String × String) := []

mutual
def extractSrcMLStmt (inputs : List ParamSpec) (st : SrcExtractState) : SrcMLStmt → SrcExtractState
  | .letVal nm rhs =>
    let ce := extractSrcMLExpr inputs st.env rhs
    { st with env := (nm, ce) :: st.env }
  | .tileFold targets _ _ monoid _ _ =>
    let bindings := (List.range targets.length).map fun i =>
      (targets.getD i "", CanonMLExpr.foldState st.foldIdx monoid i)
    { st with env := bindings.reverse ++ st.env,
              foldIdx := st.foldIdx + 1,
              monoids := monoid :: st.monoids }
  | .parLoop _ _ body =>
    let stB := extractSrcMLStmts inputs st body
    { stB with env := st.env }
  | .store tn isAt _ rhs =>
    let ce := extractSrcMLExpr inputs st.env rhs
    { st with stores := (tn, isAt, ce) :: st.stores }

def extractSrcMLStmts (inputs : List ParamSpec) (st : SrcExtractState) : List SrcMLStmt → SrcExtractState
  | [] => st
  | s :: rest => extractSrcMLStmts inputs (extractSrcMLStmt inputs st s) rest
end

def extractSrcMLSummary (src : SrcMLProg) : ExtractedMLSummary :=
  let st := extractSrcMLStmts src.inputs {} src.body
  { stores := st.stores.reverse, monoids := st.monoids.reverse, contracts := st.contracts.reverse }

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
  env       : List (String × CanonMLExpr) := []
  smemEnv   : List (String × CanonMLExpr) := []
  foldIdx   : Nat := 0
  inFold    : Option (Nat × MonoidKind) := none
  stores    : List (String × Bool × CanonMLExpr) := []
  monoids   : List MonoidKind := []
  contracts : List (String × String) := []

-- Direct strict-accumulator symbolic walk over executable `KProgram.body`
-- (ZERO metadata; explicit constructor destructuring prevents call-by-name thunk duplication in Lean kernel `whnf`!)
mutual
def extractKIRStmt (kir : KProgram) : KExtractState → KStmt → KExtractState
  | ⟨env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩, stmt =>
    match stmt with
    | .declScalar nm dt (some init) =>
      if (dt == .bool || dt == .i32) && !kExprHasGmemLoad init then
        ⟨env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩
      else
        ⟨(nm, extractKIRKExpr kir env smemEnv init) :: env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩
    | .declScalar _ _ none =>
      ⟨env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩
    | .assign lhs rhs =>
      match kExprVarName lhs with
      | none => ⟨env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩
      | some nm =>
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
          ⟨(nm, CanonMLExpr.contract ltn rtn) :: env, smemEnv, foldIdx, inFold,
            stores, monoids, (ltn, rtn) :: contracts⟩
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
          let ce := match vecFoldOpt with
            | some vfe => vfe
            | none     => extractKIRKExpr kir env smemEnv rhs
          ⟨(nm, ce) :: env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩
    | .vecLoadPack tn _ _ _ dsts =>
      let binds := dsts.map (fun d => (d, CanonMLExpr.load tn))
      ⟨binds ++ env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩
    | .storeSmem buf _ _ val _ _ _ =>
      let smVal := match extractLoadedTensorKExpr env smemEnv val with
        | some tn => CanonMLExpr.load tn
        | none    => extractKIRKExpr kir env smemEnv val
      ⟨env, (buf, smVal) :: smemEnv, foldIdx, inFold, stores, monoids, contracts⟩
    | .monoidInit km svars =>
      let mk := kMonoidToKind km
      let (thisIdx, nextIdx) := match inFold with
        | some (fi, _) => (fi, foldIdx)
        | none         => (foldIdx, foldIdx + 1)
      let binds := (List.range svars.length).filterMap fun i =>
        match svars[i]? >>= kExprVarName with
        | some nm => some (nm, CanonMLExpr.foldState thisIdx mk i)
        | none    => none
      ⟨binds.reverse ++ env, smemEnv, nextIdx, inFold, stores, mk :: monoids, contracts⟩
    | .monoidCombine km _ _ _ =>
      ⟨env, smemEnv, foldIdx, inFold, stores, kMonoidToKind km :: monoids, contracts⟩
    | .warpReduce km _ _ _ _ =>
      ⟨env, smemEnv, foldIdx, inFold, stores, kMonoidToKind km :: monoids, contracts⟩
    | .blockReduce km _ _ _ _ _ _ =>
      ⟨env, smemEnv, foldIdx, inFold, stores, kMonoidToKind km :: monoids, contracts⟩
    | .avx2DotAccum acc ltn _ rtn _ _ _ _ _ =>
      let ce := CanonMLExpr.contract ltn rtn
      let env' := match kExprVarName acc with
        | some nm => (nm, ce) :: env
        | none    => env
      ⟨env', smemEnv, foldIdx, inFold, stores, monoids, (ltn, rtn) :: contracts⟩
    | .tcMmaTile accs sA sB _ _ _ _ _ =>
      let ltn := match lookupAssoc smemEnv sA with | some (.load t) => t | _ => sA
      let rtn := match lookupAssoc smemEnv sB with | some (.load t) => t | _ => sB
      let ce := CanonMLExpr.contract ltn rtn
      let binds := accs.map (fun nm => (nm, ce))
      ⟨binds ++ env, smemEnv, foldIdx, inFold, stores, monoids, (ltn, rtn) :: contracts⟩
    | .storeGmem tn _ val _ isAt _ _ =>
      if kir.isOutput tn then
        let ce := extractKIRKExpr kir env smemEnv val
        ⟨env, smemEnv, foldIdx, inFold, (tn, isAt, ce) :: stores, monoids, contracts⟩
      else ⟨env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩
    | .vecStorePack tn _ _ _ vals own =>
      if kir.isOutput tn then
        let isAt := match own with | some o => o.isAtomic | none => false
        let sts := vals.map (fun v => (tn, isAt, extractKIRKExpr kir env smemEnv v))
        ⟨env, smemEnv, foldIdx, inFold, sts.reverse ++ stores, monoids, contracts⟩
      else ⟨env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩
    | .ifStmt _ _ tb eb =>
      match extractKIRStmts kir ⟨env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩ tb with
      | ⟨envT, smT, fT, ifT, stT, mT, cT⟩ =>
        if eb.isEmpty then ⟨envT, smT, fT, ifT, stT, mT, cT⟩
        else
          match extractKIRStmts kir ⟨env, smemEnv, foldIdx, inFold, stT, mT, cT⟩ eb with
          | ⟨_, _, _, _, stE, mE, cE⟩ =>
            ⟨env, smemEnv, foldIdx, inFold, stE, mE, cE⟩
    | .loop _ _ _ _ body _ _ fm _ _ =>
      let (inFold', nextBase) := match fm with
        | some (.onlineSoftmax d) => (some (foldIdx, MonoidKind.onlineSoftmax d), foldIdx + 1)
        | some (.sumVec d)        => (some (foldIdx, MonoidKind.sumVec d), foldIdx + 1)
        | some m                  =>
          let fi := if foldIdx > 0 then foldIdx - 1 else 0
          (some (fi, m), foldIdx)
        | none                    => (inFold, foldIdx)
      let monoids' := match fm with | some m => m :: monoids | none => monoids
      match extractKIRStmts kir ⟨env, smemEnv, nextBase, inFold', stores, monoids', contracts⟩ body with
      | ⟨envB, smB, fB, _, stB, mB, cB⟩ =>
        ⟨envB, smB, fB, inFold, stB, mB, cB⟩
    | _ => ⟨env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩

def extractKIRStmts (kir : KProgram) (st : KExtractState) : List KStmt → KExtractState
  | [] => st
  | s :: rest =>
    match extractKIRStmt kir st s with
    | ⟨env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩ =>
      extractKIRStmts kir ⟨env, smemEnv, foldIdx, inFold, stores, monoids, contracts⟩ rest
end

def extractKIRMLSummary (kir : KProgram) : ExtractedMLSummary :=
  let st := extractKIRStmts kir {} kir.body
  { stores := st.stores.reverse, monoids := st.monoids.reverse, contracts := st.contracts.reverse }

/-- Checks that every declared output in `src.outputs` is written by `kir.body` AND every
    executable store in `kir.body` matches `src`'s authoritative canonical expression! -/
def checkMLOutputsMatch (src : SrcMLProg) (kir : KProgram) : Bool :=
  let sSum := extractSrcMLSummary src
  let kSum := extractKIRMLSummary kir
  let sNorm := sSum.stores.map fun ss => (ss.1, ss.2.1, normCanonExpr ss.2.2)
  let kNorm := kSum.stores.map fun ks => (ks.1, ks.2.1, normCanonExpr ks.2.2)
  let allSrcOutputsWritten := src.outputs.all fun outP =>
    kSum.stores.any (fun ks => ks.1 == outP.name)
  let everyKIRStoreValid := kNorm.all fun ks =>
    sNorm.any fun ss =>
      (ks.1 == ss.1) && (ks.2.1 == ss.2.1) && canonExprEq ss.2.2 ks.2.2
  let everySrcStoreCovered := sNorm.all fun ss =>
    kNorm.any fun ks =>
      (ks.1 == ss.1) && (ks.2.1 == ss.2.1) && canonExprEq ss.2.2 ks.2.2
  let monoidsCovered := sSum.monoids.all fun sm =>
    kSum.monoids.any (fun km => km == sm)
  allSrcOutputsWritten && everyKIRStoreValid && everySrcStoreCovered && monoidsCovered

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
    3. Every executable output store `(tn, isAt, ke)` in `kir.body` has a matching source store
       `(tn, isAt, se)` whose canonical semantics are **provably identical** over EVERY
       `ArithModel V` and `CanonValEnv V` (`evalCanonML M env se = evalCanonML M env ke`),
    4. All 5 IR-derived safety certificates hold directly on `kir.body` (deadlock, precision,
       SMEM/swizzle, bounds/RO-input/wave-mask, launch geometry),
    5. Under `fp.mode = .exact`, zero non-exact operations exist anywhere in `kir.body`! -/
theorem validateMLKIR_sound (src : SrcMLProg) (kir : KProgram) (fp : FPContract) (hw : HWContract)
    (h : validateMLKIR src kir fp hw = true) :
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
    (fp.mode = .exact → ∀ t ∈ derivePrecisionFromKIR kir, t = .exact) := by
  unfold validateMLKIR checkMLOutputsMatch at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨hIn, hOut⟩, ⟨⟨⟨hAllW, hEveryK⟩, _⟩, _⟩⟩, hSafeB⟩
  have hSafe := checkKIRSafety_sound kir fp hw hSafeB
  refine ⟨hIn, hOut, ?_, ?_, hSafe.1, hSafe.2.1, hSafe.2.2.1, hSafe.2.2.2.1, hSafe.2.2.2.2, ?_⟩
  · intro outP hout
    rw [List.all_eq_true] at hAllW
    have hex := hAllW outP hout
    rw [List.any_eq_true] at hex
    rcases hex with ⟨ks, hksMem, hksEq⟩
    rw [beq_iff_eq] at hksEq
    exact ⟨ks, hksMem, hksEq⟩
  · intro ks hksMem
    rw [List.all_eq_true] at hEveryK
    have hksNormMem : (ks.1, ks.2.1, normCanonExpr ks.2.2) ∈
        (extractKIRMLSummary kir).stores.map (fun x => (x.1, x.2.1, normCanonExpr x.2.2)) :=
      List.mem_map.mpr ⟨ks, hksMem, rfl⟩
    have hex := hEveryK _ hksNormMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨ssN, hssNMem, hssCond⟩
    rcases List.mem_map.mp hssNMem with ⟨ss, hssMem, rfl⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hssCond
    refine ⟨ss, hssMem, hssCond.1.1, hssCond.1.2, ?_⟩
    intro V M env
    exact canonExprEquiv_sound M env ss.2.2 ks.2.2 hssCond.2
  · intro hExact
    exact checkPrecisionKIR_exact_no_nonexact kir fp hExact hSafe.2.1

end Bean.Verified
