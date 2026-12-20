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
  | .add      => "+"
  | .sub      => "-"
  | .mul      => "*"
  | .div      => "/"
  | .floorDiv => "floordiv"
  | .max      => "max"
  | .min      => "min"
  | .mod      => "mod"
  | .bitAnd   => "&"
  | .bitOr    => "|"
  | .bitXor   => "^"
  | .shl      => "<<"
  | .shr      => ">>"
  | .scale    => "*"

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

/-! ### 3. Symbolic Row-Major & Tile-Local Address Semantics -/

/-- Symbolic affine / row-major / tile-local address expression for memory loads, stores,
    contraction operands, and intermediate tile arrays. -/
inductive AddrExpr where
  | const    (n : Int)
  | coord    (dimSym : String)      -- full coordinate ranging over `0 .. dimSym`
  | dim      (dimSym : String)      -- runtime dimension size `dimSym`
  | tileOff  (dimSym : String)      -- tile-local offset `0 .. tileLen` within `dimSym`
  | localIdx (name : String)        -- bounded local register/array index (e.g. warp row `r`)
  | add      (lhs rhs : AddrExpr)
  | mul      (lhs rhs : AddrExpr)
  | unknown
  deriving Repr

def addrExprEq : AddrExpr → AddrExpr → Bool
  | .const a, .const b       => a == b
  | .coord a, .coord b       => a == b
  | .dim a, .dim b           => a == b
  | .tileOff a, .tileOff b   => a == b
  | .localIdx a, .localIdx b => a == b
  | .add l1 r1, .add l2 r2   => addrExprEq l1 l2 && addrExprEq r1 r2
  | .mul l1 r1, .mul l2 r2   => addrExprEq l1 l2 && addrExprEq r1 r2
  | _, _                     => false  -- `unknown` NEVER equals anything (fail-closed!)

def addrExprListEq : List AddrExpr → List AddrExpr → Bool
  | [], []           => true
  | a :: as, b :: bs => addrExprEq a b && addrExprListEq as bs
  | _, _             => false

/-- Authoritative integer denotation of `AddrExpr` under any coordinate & dimension assignment. -/
structure AddrValEnv where
  coordVal    : String → Int
  dimVal      : String → Int
  tileOffVal  : String → Int
  localIdxVal : String → Int

def evalAddr (env : AddrValEnv) : AddrExpr → Option Int
  | .const n    => some n
  | .coord d    => some (env.coordVal d)
  | .dim d      => some (env.dimVal d)
  | .tileOff d  => some (env.tileOffVal d)
  | .localIdx s => some (env.localIdxVal s)
  | .add l r    =>
    match evalAddr env l, evalAddr env r with
    | some a, some b => some (a + b)
    | _, _ => none
  | .mul l r    =>
    match evalAddr env l, evalAddr env r with
    | some a, some b => some (a * b)
    | _, _ => none
  | .unknown    => none

/-- Soundness of `addrExprEq`: equal `AddrExpr`s evaluate to the EXACT SAME flat memory offset
    under EVERY coordinate, tile-offset, local-index, and dimension valuation (`unknown` fails closed!). -/
theorem addrExprEq_sound (env : AddrValEnv) :
    ∀ (a b : AddrExpr), addrExprEq a b = true → evalAddr env a = evalAddr env b
  | .const n1, .const n2, h => by simp [addrExprEq] at h; subst h; rfl
  | .coord d1, .coord d2, h => by simp [addrExprEq] at h; subst h; rfl
  | .dim d1, .dim d2, h => by simp [addrExprEq] at h; subst h; rfl
  | .tileOff d1, .tileOff d2, h => by simp [addrExprEq] at h; subst h; rfl
  | .localIdx s1, .localIdx s2, h => by simp [addrExprEq] at h; subst h; rfl
  | .add l1 r1, .add l2 r2, h => by
    simp [addrExprEq] at h
    rw [evalAddr, evalAddr, addrExprEq_sound env l1 l2 h.1, addrExprEq_sound env r1 r2 h.2]
  | .mul l1 r1, .mul l2 r2, h => by
    simp [addrExprEq] at h
    rw [evalAddr, evalAddr, addrExprEq_sound env l1 l2 h.1, addrExprEq_sound env r1 r2 h.2]
  | .unknown, .unknown, h => by simp [addrExprEq] at h
  | .const _, .coord _, h | .const _, .dim _, h | .const _, .tileOff _, h | .const _, .localIdx _, h
  | .const _, .add _ _, h | .const _, .mul _ _, h | .const _, .unknown, h
  | .coord _, .const _, h | .coord _, .dim _, h | .coord _, .tileOff _, h | .coord _, .localIdx _, h
  | .coord _, .add _ _, h | .coord _, .mul _ _, h | .coord _, .unknown, h
  | .dim _, .const _, h | .dim _, .coord _, h | .dim _, .tileOff _, h | .dim _, .localIdx _, h
  | .dim _, .add _ _, h | .dim _, .mul _ _, h | .dim _, .unknown, h
  | .tileOff _, .const _, h | .tileOff _, .coord _, h | .tileOff _, .dim _, h | .tileOff _, .localIdx _, h
  | .tileOff _, .add _ _, h | .tileOff _, .mul _ _, h | .tileOff _, .unknown, h
  | .localIdx _, .const _, h | .localIdx _, .coord _, h | .localIdx _, .dim _, h | .localIdx _, .tileOff _, h
  | .localIdx _, .add _ _, h | .localIdx _, .mul _ _, h | .localIdx _, .unknown, h
  | .add _ _, .const _, h | .add _ _, .coord _, h | .add _ _, .dim _, h | .add _ _, .tileOff _, h
  | .add _ _, .localIdx _, h | .add _ _, .mul _ _, h | .add _ _, .unknown, h
  | .mul _ _, .const _, h | .mul _ _, .coord _, h | .mul _ _, .dim _, h | .mul _ _, .tileOff _, h
  | .mul _ _, .localIdx _, h | .mul _ _, .add _ _, h | .mul _ _, .unknown, h
  | .unknown, .const _, h | .unknown, .coord _, h | .unknown, .dim _, h | .unknown, .tileOff _, h
  | .unknown, .localIdx _, h | .unknown, .add _ _, h | .unknown, .mul _ _, h =>
    by simp [addrExprEq] at h

/-! ### 4. Part B: Verified ML KernelIR Direct Semantic Extractor & Validator -/

/-- Canonical algebraic expression extracted directly from BOTH `SrcMLProg` and executable `KProgram.body`.
    Strictly preserves EVERY mathematical operator, constant, coordinate dimension, input tensor
    address, comparison, boolean logic, mask, contraction operand row addresses, and monoid state.
    `unknown` is fail-closed and NEVER equals anything! -/
inductive CanonMLExpr where
  | lit       (r : RatLit)
  | scalarIn  (name : String)
  | dimRef    (sym : String)
  | coord     (dimSym : String)
  | load      (tensor : String) (addr : AddrExpr)
  | unop      (op : UnOp) (arg : CanonMLExpr)
  | binop     (op : BinOp) (lhs rhs : CanonMLExpr)
  | cmp       (op : CmpOp) (lhs rhs : CanonMLExpr)
  | logic     (op : LogicOp) (lhs rhs : CanonMLExpr)
  | mask      (cond tVal fVal : CanonMLExpr)
  | contract  (lhsTensor : String) (lhsRow : AddrExpr)
              (rhsTensor : String) (rhsRow : AddrExpr)
  | foldState (foldIdx : Nat) (monoid : MonoidKind) (compIdx : Nat)
  | unknown
  deriving Repr

/-- Decidable structural equality on `CanonMLExpr` (allows symmetric dot-product operand pairing
    `(A[rA], B[rB]) ↔ (B[rB], A[rA])` where each tensor stays bound to its own row `AddrExpr`!).
    `unknown` NEVER matches anything. -/
def canonExprEq : CanonMLExpr → CanonMLExpr → Bool
  | .lit a, .lit b => a == b
  | .scalarIn a, .scalarIn b => a == b
  | .dimRef a, .dimRef b => a == b
  | .coord a, .coord b => a == b
  | .load t1 a1, .load t2 a2 => (t1 == t2) && addrExprEq a1 a2
  | .unop o1 a1, .unop o2 a2 => (o1 == o2) && canonExprEq a1 a2
  | .binop o1 l1 r1, .binop o2 l2 r2 => (o1 == o2) && canonExprEq l1 l2 && canonExprEq r1 r2
  | .cmp o1 l1 r1, .cmp o2 l2 r2 => (o1 == o2) && canonExprEq l1 l2 && canonExprEq r1 r2
  | .logic o1 l1 r1, .logic o2 l2 r2 => (o1 == o2) && canonExprEq l1 l2 && canonExprEq r1 r2
  | .mask c1 t1 f1, .mask c2 t2 f2 => canonExprEq c1 c2 && canonExprEq t1 t2 && canonExprEq f1 f2
  | .contract l1 lr1 r1 rr1, .contract l2 lr2 r2 rr2 =>
    ((l1 == l2) && (r1 == r2) && addrExprEq lr1 lr2 && addrExprEq rr1 rr2) ||
    ((l1 == r2) && (r1 == l2) && addrExprEq lr1 rr2 && addrExprEq rr1 lr2)
  | .foldState f1 m1 i1, .foldState f2 m2 i2 => (f1 == f2) && (m1 == m2) && (i1 == i2)
  | _, _ => false

/-- Normalize transparent precision casts (`f32`/`f16`/`bf16` audited separately by `derivePrecisionFromKIR`)
    and `lift_lse` into canonical `CanonMLExpr`. -/
def normCanonExpr : CanonMLExpr → CanonMLExpr
  | .unop .toF32 a   => normCanonExpr a
  | .unop .toF16 a   => normCanonExpr a
  | .unop .toBF16 a  => normCanonExpr a
  | .unop .liftLSE a => normCanonExpr a
  | .unop op a       => .unop op (normCanonExpr a)
  | .binop op l r    => .binop op (normCanonExpr l) (normCanonExpr r)
  | .cmp op l r      => .cmp op (normCanonExpr l) (normCanonExpr r)
  | .logic op l r    => .logic op (normCanonExpr l) (normCanonExpr r)
  | .mask c t f      => .mask (normCanonExpr c) (normCanonExpr t) (normCanonExpr f)
  | e => e

/-- Semantic equivalence on canonical expressions. -/
def canonExprEquiv (e1 e2 : CanonMLExpr) : Bool :=
  canonExprEq (normCanonExpr e1) (normCanonExpr e2)

/-- Authoritative semantic denotation environment for `CanonMLExpr` over any `ArithModel V`
    and symbolic memory valuation (indexed by evaluated flat `Option Int` addresses!). -/
structure CanonValEnv (V : Type) where
  loadVal     : String → Option Int → V
  scalarVal   : String → V
  dimVal      : String → V
  coordVal    : String → V
  contractVal : String → Option Int → String → Option Int → V
  foldVal     : Nat → MonoidKind → Nat → V

/-- Dot-product commutativity (`dot(A[i,:], B[j,:]) = dot(B[j,:], A[i,:])`), keeping each
    tensor strictly paired with its own row address. -/
structure SymContractLaw {V : Type} (env : CanonValEnv V) : Prop where
  contract_sym : ∀ l lr r rr, env.contractVal l lr r rr = env.contractVal r rr l lr

mutual
def evalCanonML {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) :
    CanonMLExpr → Option V
  | .lit r                 => some (M.ofRat r)
  | .scalarIn nm           => some (env.scalarVal nm)
  | .dimRef s              => some (env.dimVal s)
  | .coord d               => some (env.coordVal d)
  | .load tn addr          => some (env.loadVal tn (evalAddr aenv addr))
  | .contract l lr r rr    => some (env.contractVal l (evalAddr aenv lr) r (evalAddr aenv rr))
  | .foldState f m i       => some (env.foldVal f m i)
  | .unop .toF32 a         => evalCanonML M aenv env a
  | .unop .toF16 a         => evalCanonML M aenv env a
  | .unop .toBF16 a        => evalCanonML M aenv env a
  | .unop .liftLSE a       => evalCanonML M aenv env a
  | .unop op a             =>
    match evalCanonML M aenv env a with
    | some v => M.unop op v
    | none   => none
  | .binop op l r          =>
    match evalCanonML M aenv env l, evalCanonML M aenv env r with
    | some vl, some vr => M.binop op vl vr
    | _, _ => none
  | .mask c t f            =>
    match evalCanonBool M aenv env c, evalCanonML M aenv env t, evalCanonML M aenv env f with
    | some b, some vt, some vf => some (if b then vt else vf)
    | _, _, _ => none
  | .cmp _ _ _ | .logic _ _ _ | .unknown => none

def evalCanonBool {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) :
    CanonMLExpr → Option Bool
  | .cmp cop cl cr =>
    match evalCanonML M aenv env cl, evalCanonML M aenv env cr with
    | some vcl, some vcr => some (M.cmp cop vcl vcr)
    | _, _ => none
  | .logic .and l r =>
    match evalCanonBool M aenv env l, evalCanonBool M aenv env r with
    | some a, some b => some (a && b)
    | _, _ => none
  | .logic .or l r =>
    match evalCanonBool M aenv env l, evalCanonBool M aenv env r with
    | some a, some b => some (a || b)
    | _, _ => none
  | .unop .not a =>
    match evalCanonBool M aenv env a with
    | some b => some (!b)
    | none => none
  | .unop .toF32 a | .unop .toF16 a | .unop .toBF16 a | .unop .liftLSE a =>
    evalCanonBool M aenv env a
  | _ => none
end

/-- Soundness of `canonExprEq`: equal canonical trees evaluate identically (both values and
    predicates) under EVERY `ArithModel V`, `AddrValEnv`, and symmetric `CanonValEnv V`! -/
theorem canonExprEq_sound_both {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (env : CanonValEnv V) (hSym : SymContractLaw env) :
    ∀ (a b : CanonMLExpr), canonExprEq a b = true →
      evalCanonML M aenv env a = evalCanonML M aenv env b ∧
      evalCanonBool M aenv env a = evalCanonBool M aenv env b
  | .lit r1, .lit r2, h => by simp [canonExprEq] at h; subst h; exact ⟨rfl, rfl⟩
  | .scalarIn a1, .scalarIn a2, h => by simp [canonExprEq] at h; subst h; exact ⟨rfl, rfl⟩
  | .dimRef a1, .dimRef a2, h => by simp [canonExprEq] at h; subst h; exact ⟨rfl, rfl⟩
  | .coord a1, .coord a2, h => by simp [canonExprEq] at h; subst h; exact ⟨rfl, rfl⟩
  | .load t1 a1, .load t2 a2, h => by
    simp only [canonExprEq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨ht, ha⟩; subst ht
    exact ⟨by simp [evalCanonML, addrExprEq_sound aenv a1 a2 ha], rfl⟩
  | .contract l1 lr1 r1 rr1, .contract l2 lr2 r2 rr2, h => by
    simp only [canonExprEq, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨⟨hl, hr⟩, hlr⟩, hrr⟩ | ⟨⟨⟨hlr, hrl⟩, ha1⟩, ha2⟩
    · subst hl hr
      exact ⟨by simp [evalCanonML, addrExprEq_sound aenv lr1 lr2 hlr, addrExprEq_sound aenv rr1 rr2 hrr], rfl⟩
    · subst hlr hrl
      exact ⟨by
        simp [evalCanonML, addrExprEq_sound aenv lr1 rr2 ha1, addrExprEq_sound aenv rr1 lr2 ha2,
              hSym.contract_sym], rfl⟩
  | .foldState f1 m1 i1, .foldState f2 m2 i2, h => by
    simp [canonExprEq] at h; rcases h with ⟨⟨hf, h1⟩, h2⟩; subst hf h1 h2; exact ⟨rfl, rfl⟩
  | .unop o1 a1, .unop o2 a2, h => by
    simp only [canonExprEq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨ho, ha⟩; subst ho
    have ih := canonExprEq_sound_both M aenv env hSym a1 a2 ha
    constructor
    · cases o1 <;> simp [evalCanonML, ih.1]
    · cases o1 <;> simp [evalCanonBool, ih.2]
  | .binop o1 l1 r1, .binop o2 l2 r2, h => by
    simp only [canonExprEq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
    have ihl := canonExprEq_sound_both M aenv env hSym l1 l2 hl
    have ihr := canonExprEq_sound_both M aenv env hSym r1 r2 hr
    exact ⟨by simp [evalCanonML, ihl.1, ihr.1], rfl⟩
  | .cmp o1 l1 r1, .cmp o2 l2 r2, h => by
    simp only [canonExprEq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
    have ihl := canonExprEq_sound_both M aenv env hSym l1 l2 hl
    have ihr := canonExprEq_sound_both M aenv env hSym r1 r2 hr
    exact ⟨rfl, by simp [evalCanonBool, ihl.1, ihr.1]⟩
  | .logic o1 l1 r1, .logic o2 l2 r2, h => by
    simp only [canonExprEq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
    have ihl := canonExprEq_sound_both M aenv env hSym l1 l2 hl
    have ihr := canonExprEq_sound_both M aenv env hSym r1 r2 hr
    exact ⟨rfl, by cases o1 <;> simp [evalCanonBool, ihl.2, ihr.2]⟩
  | .mask c1 t1 f1, .mask c2 t2 f2, h => by
    simp only [canonExprEq, Bool.and_eq_true] at h
    rcases h with ⟨⟨hc, ht⟩, hf⟩
    have ihc := canonExprEq_sound_both M aenv env hSym c1 c2 hc
    have iht := canonExprEq_sound_both M aenv env hSym t1 t2 ht
    have ihf := canonExprEq_sound_both M aenv env hSym f1 f2 hf
    exact ⟨by simp [evalCanonML, ihc.2, iht.1, ihf.1], rfl⟩
  | .unknown, .unknown, h => by simp [canonExprEq] at h
  | .lit _, .scalarIn _, h | .lit _, .dimRef _, h | .lit _, .coord _, h | .lit _, .load _ _, h
  | .lit _, .unop _ _, h | .lit _, .binop _ _ _, h | .lit _, .cmp _ _ _, h | .lit _, .logic _ _ _, h
  | .lit _, .mask _ _ _, h | .lit _, .contract _ _ _ _, h | .lit _, .foldState _ _ _, h | .lit _, .unknown, h
  | .scalarIn _, .lit _, h | .scalarIn _, .dimRef _, h | .scalarIn _, .coord _, h | .scalarIn _, .load _ _, h
  | .scalarIn _, .unop _ _, h | .scalarIn _, .binop _ _ _, h | .scalarIn _, .cmp _ _ _, h | .scalarIn _, .logic _ _ _, h
  | .scalarIn _, .mask _ _ _, h | .scalarIn _, .contract _ _ _ _, h | .scalarIn _, .foldState _ _ _, h | .scalarIn _, .unknown, h
  | .dimRef _, .lit _, h | .dimRef _, .scalarIn _, h | .dimRef _, .coord _, h | .dimRef _, .load _ _, h
  | .dimRef _, .unop _ _, h | .dimRef _, .binop _ _ _, h | .dimRef _, .cmp _ _ _, h | .dimRef _, .logic _ _ _, h
  | .dimRef _, .mask _ _ _, h | .dimRef _, .contract _ _ _ _, h | .dimRef _, .foldState _ _ _, h | .dimRef _, .unknown, h
  | .coord _, .lit _, h | .coord _, .scalarIn _, h | .coord _, .dimRef _, h | .coord _, .load _ _, h
  | .coord _, .unop _ _, h | .coord _, .binop _ _ _, h | .coord _, .cmp _ _ _, h | .coord _, .logic _ _ _, h
  | .coord _, .mask _ _ _, h | .coord _, .contract _ _ _ _, h | .coord _, .foldState _ _ _, h | .coord _, .unknown, h
  | .load _ _, .lit _, h | .load _ _, .scalarIn _, h | .load _ _, .dimRef _, h | .load _ _, .coord _, h
  | .load _ _, .unop _ _, h | .load _ _, .binop _ _ _, h | .load _ _, .cmp _ _ _, h | .load _ _, .logic _ _ _, h
  | .load _ _, .mask _ _ _, h | .load _ _, .contract _ _ _ _, h | .load _ _, .foldState _ _ _, h | .load _ _, .unknown, h
  | .unop _ _, .lit _, h | .unop _ _, .scalarIn _, h | .unop _ _, .dimRef _, h | .unop _ _, .coord _, h
  | .unop _ _, .load _ _, h | .unop _ _, .binop _ _ _, h | .unop _ _, .cmp _ _ _, h | .unop _ _, .logic _ _ _, h
  | .unop _ _, .mask _ _ _, h | .unop _ _, .contract _ _ _ _, h | .unop _ _, .foldState _ _ _, h | .unop _ _, .unknown, h
  | .binop _ _ _, .lit _, h | .binop _ _ _, .scalarIn _, h | .binop _ _ _, .dimRef _, h | .binop _ _ _, .coord _, h
  | .binop _ _ _, .load _ _, h | .binop _ _ _, .unop _ _, h | .binop _ _ _, .cmp _ _ _, h | .binop _ _ _, .logic _ _ _, h
  | .binop _ _ _, .mask _ _ _, h | .binop _ _ _, .contract _ _ _ _, h | .binop _ _ _, .foldState _ _ _, h | .binop _ _ _, .unknown, h
  | .cmp _ _ _, .lit _, h | .cmp _ _ _, .scalarIn _, h | .cmp _ _ _, .dimRef _, h | .cmp _ _ _, .coord _, h
  | .cmp _ _ _, .load _ _, h | .cmp _ _ _, .unop _ _, h | .cmp _ _ _, .binop _ _ _, h | .cmp _ _ _, .logic _ _ _, h
  | .cmp _ _ _, .mask _ _ _, h | .cmp _ _ _, .contract _ _ _ _, h | .cmp _ _ _, .foldState _ _ _, h | .cmp _ _ _, .unknown, h
  | .logic _ _ _, .lit _, h | .logic _ _ _, .scalarIn _, h | .logic _ _ _, .dimRef _, h | .logic _ _ _, .coord _, h
  | .logic _ _ _, .load _ _, h | .logic _ _ _, .unop _ _, h | .logic _ _ _, .binop _ _ _, h | .logic _ _ _, .cmp _ _ _, h
  | .logic _ _ _, .mask _ _ _, h | .logic _ _ _, .contract _ _ _ _, h | .logic _ _ _, .foldState _ _ _, h | .logic _ _ _, .unknown, h
  | .mask _ _ _, .lit _, h | .mask _ _ _, .scalarIn _, h | .mask _ _ _, .dimRef _, h | .mask _ _ _, .coord _, h
  | .mask _ _ _, .load _ _, h | .mask _ _ _, .unop _ _, h | .mask _ _ _, .binop _ _ _, h | .mask _ _ _, .cmp _ _ _, h
  | .mask _ _ _, .logic _ _ _, h | .mask _ _ _, .contract _ _ _ _, h | .mask _ _ _, .foldState _ _ _, h | .mask _ _ _, .unknown, h
  | .contract _ _ _ _, .lit _, h | .contract _ _ _ _, .scalarIn _, h | .contract _ _ _ _, .dimRef _, h | .contract _ _ _ _, .coord _, h
  | .contract _ _ _ _, .load _ _, h | .contract _ _ _ _, .unop _ _, h | .contract _ _ _ _, .binop _ _ _, h | .contract _ _ _ _, .cmp _ _ _, h
  | .contract _ _ _ _, .logic _ _ _, h | .contract _ _ _ _, .mask _ _ _, h | .contract _ _ _ _, .foldState _ _ _, h | .contract _ _ _ _, .unknown, h
  | .foldState _ _ _, .lit _, h | .foldState _ _ _, .scalarIn _, h | .foldState _ _ _, .dimRef _, h | .foldState _ _ _, .coord _, h
  | .foldState _ _ _, .load _ _, h | .foldState _ _ _, .unop _ _, h | .foldState _ _ _, .binop _ _ _, h | .foldState _ _ _, .cmp _ _ _, h
  | .foldState _ _ _, .logic _ _ _, h | .foldState _ _ _, .mask _ _ _, h | .foldState _ _ _, .contract _ _ _ _, h | .foldState _ _ _, .unknown, h
  | .unknown, .lit _, h | .unknown, .scalarIn _, h | .unknown, .dimRef _, h | .unknown, .coord _, h
  | .unknown, .load _ _, h | .unknown, .unop _ _, h | .unknown, .binop _ _ _, h | .unknown, .cmp _ _ _, h
  | .unknown, .logic _ _ _, h | .unknown, .mask _ _ _, h | .unknown, .contract _ _ _ _, h | .unknown, .foldState _ _ _, h =>
    by simp [canonExprEq] at h

theorem canonExprEq_sound {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (env : CanonValEnv V) (hSym : SymContractLaw env) (a b : CanonMLExpr)
    (h : canonExprEq a b = true) :
    evalCanonML M aenv env a = evalCanonML M aenv env b :=
  (canonExprEq_sound_both M aenv env hSym a b h).1

/-- Soundness of `normCanonExpr`: normalization preserves exact `evalCanonML` and `evalCanonBool`! -/
theorem normCanonExpr_sound_both {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr),
      evalCanonML M aenv env (normCanonExpr e) = evalCanonML M aenv env e ∧
      evalCanonBool M aenv env (normCanonExpr e) = evalCanonBool M aenv env e
  | .lit _ | .scalarIn _ | .dimRef _ | .coord _ | .load _ _
  | .contract _ _ _ _ | .foldState _ _ _ | .unknown => ⟨rfl, rfl⟩
  | .unop op a => by
    have ih := normCanonExpr_sound_both M aenv env a
    cases op <;> exact ⟨by simp [normCanonExpr, evalCanonML, ih.1], by simp [normCanonExpr, evalCanonBool, ih.2]⟩
  | .binop op l r => by
    have ihl := normCanonExpr_sound_both M aenv env l
    have ihr := normCanonExpr_sound_both M aenv env r
    exact ⟨by simp [normCanonExpr, evalCanonML, ihl.1, ihr.1], rfl⟩
  | .cmp op l r => by
    have ihl := normCanonExpr_sound_both M aenv env l
    have ihr := normCanonExpr_sound_both M aenv env r
    exact ⟨rfl, by simp [normCanonExpr, evalCanonBool, ihl.1, ihr.1]⟩
  | .logic op l r => by
    have ihl := normCanonExpr_sound_both M aenv env l
    have ihr := normCanonExpr_sound_both M aenv env r
    exact ⟨rfl, by cases op <;> simp [normCanonExpr, evalCanonBool, ihl.2, ihr.2]⟩
  | .mask c t f => by
    have ihc := normCanonExpr_sound_both M aenv env c
    have iht := normCanonExpr_sound_both M aenv env t
    have ihf := normCanonExpr_sound_both M aenv env f
    exact ⟨by simp [normCanonExpr, evalCanonML, ihc.2, iht.1, ihf.1], rfl⟩

theorem canonExprEquiv_sound {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (env : CanonValEnv V) (hSym : SymContractLaw env) (e1 e2 : CanonMLExpr)
    (h : canonExprEquiv e1 e2 = true) :
    evalCanonML M aenv env e1 = evalCanonML M aenv env e2 := by
  have h1 := (normCanonExpr_sound_both M aenv env e1).1
  have h2 := (normCanonExpr_sound_both M aenv env e2).1
  have h3 := canonExprEq_sound M aenv env hSym (normCanonExpr e1) (normCanonExpr e2) h
  rw [← h1, ← h2, h3]

def canonExprListEq : List CanonMLExpr → List CanonMLExpr → Bool
  | [], []           => true
  | a :: as, b :: bs => canonExprEquiv a b && canonExprListEq as bs
  | _, _             => false

theorem canonExprListEq_sound {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (env : CanonValEnv V) (hSym : SymContractLaw env) :
    ∀ (xs ys : List CanonMLExpr), canonExprListEq xs ys = true →
      xs.map (evalCanonML M aenv env) = ys.map (evalCanonML M aenv env)
  | [], [], _ => rfl
  | a :: as, b :: bs, h => by
    simp only [canonExprListEq, Bool.and_eq_true] at h
    simp [canonExprEquiv_sound M aenv env hSym a b h.1, canonExprListEq_sound M aenv env hSym as bs h.2]
  | [], _ :: _, h | _ :: _, [], h => by simp [canonExprListEq] at h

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

def findParamShape (ps : List ParamSpec) (tn : String) : Option (List String) :=
  match ps.find? (fun p => p.name == tn) with
  | some p => some p.shape
  | none   => none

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

/-- Compute exact row-major `AddrExpr` for a source tensor load `tn[idxs]` (supporting full
    rank indexing and slice axes `none` / trailing slice `tn[row, :]` inside vector-valued folds!). -/
def extractSrcLoadAddr (inputs : List ParamSpec) (parCoords : List (String × String))
    (tn : String) (idxs : List (Option SrcMLExpr)) : AddrExpr :=
  match findParamShape inputs tn with
  | none => .unknown
  | some sh =>
    if idxs.length == sh.length then
      let aIdxs := (sh.zip idxs).map fun (d, oix) =>
        match oix with
        | some ix => extractSrcMLAddrExpr parCoords ix
        | none    => .coord d
      computeRowMajorAddr sh aIdxs
    else if idxs.length + 1 == sh.length then
      let aIdxs := idxs.map fun oix =>
        match oix with
        | some ix => extractSrcMLAddrExpr parCoords ix
        | none    => .unknown
      match sh.reverse with
      | lastDim :: _ => computeRowMajorAddr sh (aIdxs ++ [.coord lastDim])
      | [] => .unknown
    else .unknown

def extractSrcMLExpr (inputs : List ParamSpec) (parCoords : List (String × String))
    (env : List (String × CanonMLExpr)) : SrcMLExpr → CanonMLExpr
  | .lit r => .lit r
  | .dimRef s => .dimRef s
  | .var nm =>
    match lookupAssoc env nm with
    | some e => e
    | none =>
      match lookupAssoc parCoords nm with
      | some d => .coord d
      | none =>
        if isScalarInputParam inputs nm then .scalarIn nm
        else .unknown
  | .load tn idxs =>
    match lookupAssoc env tn with
    | some e => e  -- local vector accumulator (e.g. O_vec[d])
    | none   => .load tn (extractSrcLoadAddr inputs parCoords tn idxs)
  | .unop op a => .unop op (extractSrcMLExpr inputs parCoords env a)
  | .binop op l r => .binop op (extractSrcMLExpr inputs parCoords env l) (extractSrcMLExpr inputs parCoords env r)
  | .cmp op l r => .cmp op (extractSrcMLExpr inputs parCoords env l) (extractSrcMLExpr inputs parCoords env r)
  | .logic op l r => .logic op (extractSrcMLExpr inputs parCoords env l) (extractSrcMLExpr inputs parCoords env r)
  | .mask c t f =>
    .mask (extractSrcMLExpr inputs parCoords env c)
          (extractSrcMLExpr inputs parCoords env t)
          (extractSrcMLExpr inputs parCoords env f)
  | .contract ltn lidxs rtn ridxs _ =>
    let lRow := match lidxs with | [r0] => extractSrcMLAddrExpr parCoords r0 | _ => .unknown
    let rRow := match ridxs with | [r0] => extractSrcMLAddrExpr parCoords r0 | _ => .unknown
    .contract ltn lRow rtn rRow
  | .tuple _ => .unknown

-- Collect all `(lhsTensor, lhsRowAddr, rhsTensor, rhsRowAddr, kDim)` contractions in a `SrcMLExpr`
mutual
def collectSrcExprContracts (parCoords : List (String × String)) :
    SrcMLExpr → List (String × AddrExpr × String × AddrExpr × String)
  | .contract ltn lidxs rtn ridxs kDim =>
    let lRow := match lidxs with | [r0] => extractSrcMLAddrExpr parCoords r0 | _ => .unknown
    let rRow := match ridxs with | [r0] => extractSrcMLAddrExpr parCoords r0 | _ => .unknown
    [(ltn, lRow, rtn, rRow, kDim)]
  | .unop _ a => collectSrcExprContracts parCoords a
  | .binop _ l r => collectSrcExprContracts parCoords l ++ collectSrcExprContracts parCoords r
  | .cmp _ l r => collectSrcExprContracts parCoords l ++ collectSrcExprContracts parCoords r
  | .logic _ l r => collectSrcExprContracts parCoords l ++ collectSrcExprContracts parCoords r
  | .mask c t f =>
    collectSrcExprContracts parCoords c ++ collectSrcExprContracts parCoords t ++ collectSrcExprContracts parCoords f
  | .tuple es => collectSrcExprListContracts parCoords es
  | _ => []

def collectSrcExprListContracts (parCoords : List (String × String)) :
    List SrcMLExpr → List (String × AddrExpr × String × AddrExpr × String)
  | [] => []
  | e :: es => collectSrcExprContracts parCoords e ++ collectSrcExprListContracts parCoords es
end

structure ExtractedMLSummary where
  stores    : List (String × Bool × AddrExpr × CanonMLExpr)
  folds     : List (MonoidKind × String × List CanonMLExpr)
  contracts : List (String × AddrExpr × String × AddrExpr × String)
  deriving Repr

structure SrcExtractState where
  env       : List (String × CanonMLExpr) := []
  parCoords : List (String × String) := []
  foldIdx   : Nat := 0
  stores    : List (String × Bool × AddrExpr × CanonMLExpr) := []
  folds     : List (MonoidKind × String × List CanonMLExpr) := []
  contracts : List (String × AddrExpr × String × AddrExpr × String) := []

mutual
def extractSrcMLStmt (src : SrcMLProg) : SrcExtractState → SrcMLStmt → SrcExtractState
  | ⟨env, parCoords, foldIdx, stores, folds, contracts⟩, stmt =>
    match stmt with
    | .letVal nm rhs =>
      let ce := extractSrcMLExpr src.inputs parCoords env rhs
      let cs := collectSrcExprContracts parCoords rhs
      ⟨(nm, ce) :: env, parCoords, foldIdx, stores, folds, cs.reverse ++ contracts⟩
    | .tileFold targets fvar fbound monoid fbody fres =>
      let bindings := (List.range targets.length).map fun i =>
        (targets.getD i "", CanonMLExpr.foldState foldIdx monoid i)
      let fParCoords := (fvar, fbound) :: parCoords
      match extractSrcMLStmts src ⟨env, fParCoords, foldIdx, [], [], []⟩ fbody with
      | ⟨envF, _, _, _, _, bodyCs⟩ =>
        let resCs := collectSrcExprContracts fParCoords fres
        let bodyInputs : List CanonMLExpr := match fres with
          | .tuple es => es.map (extractSrcMLExpr src.inputs fParCoords envF)
          | e         => [extractSrcMLExpr src.inputs fParCoords envF e]
        ⟨bindings.reverse ++ env, parCoords, foldIdx + 1, stores,
          (monoid, fbound, bodyInputs) :: folds, resCs.reverse ++ bodyCs ++ contracts⟩
    | .parLoop pvar pbound body =>
      match extractSrcMLStmts src ⟨env, (pvar, pbound) :: parCoords, foldIdx, stores, folds, contracts⟩ body with
      | ⟨_, _, fB, stB, foB, cB⟩ =>
        ⟨env, parCoords, fB, stB, foB, cB⟩
    | .store tn isAt idxs rhs =>
      let ce := extractSrcMLExpr src.inputs parCoords env rhs
      let cs := collectSrcExprContracts parCoords rhs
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

/-- Lookup an intermediate tile-local array binding keyed strictly by `(arrayName, indexAddrList)`!
    Any index mismatch (e.g. `run_z_tgt[0]` instead of `run_z_tgt[r]`) returns `none` (fail-closed!). -/
def lookupArrEnv {α : Type} (env : List ((String × List AddrExpr) × α))
    (nm : String) (idxs : List AddrExpr) : Option α :=
  match env with
  | [] => none
  | ((kNm, kIdxs), v) :: rest =>
    if kNm == nm && addrExprListEq kIdxs idxs then some v
    else lookupArrEnv rest nm idxs

/-- Evaluate an executable `KExpr` used as an intermediate tile-array subscript (e.g. `r`, `c_i`, `j`, `0`). -/
def evalKLocalIdx (cEnv : List (String × CoordInfo)) : KExpr → AddrExpr
  | .litI n => .const n
  | .var nm =>
    match lookupAssoc cEnv nm with
    | some (.tileOff d _) => .tileOff d
    | some (.fullDim d)   => .coord d
    | some (.vecIdx d _)  => .coord d
    | some .localOff      => .localIdx nm
    | _                   => .localIdx nm
  | .binop "+" l r _ =>
    match evalKLocalIdx cEnv l, evalKLocalIdx cEnv r with
    | .unknown, _ | _, .unknown => .unknown
    | al, ar => .add al ar
  | .binop "*" l r _ =>
    match evalKLocalIdx cEnv l, evalKLocalIdx cEnv r with
    | .unknown, _ | _, .unknown => .unknown
    | al, ar => .mul al ar
  | _ => .unknown

/-- Infer coordinate domain of an integer `KExpr` from `coordEnv`, `arrCoordEnv`, and `kir.dimArgs`. -/
def inferCoordInfo (kir : KProgram) (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo)) : KExpr → Option CoordInfo
  | .var nm =>
    let clean := stripU64Prefix nm
    if clean == "blockIdx.x" || clean == "blockIdx.y" || clean == "blockIdx.z" then some .rawBlock
    else if clean == "threadIdx.x" || clean == "threadIdx.y" || clean == "threadIdx.z" then some .localOff
    else
      match lookupAssoc cEnv clean with
      | some (.flatRem [d]) => some (.fullDim d)
      | some ci => some ci
      | none => none
  | .arrayRef nm idxs => lookupArrEnv arrCEnv nm (idxs.map (evalKLocalIdx cEnv))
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
  | .binop "<<" (.var ks) (.litI sh) _ =>
    match lookupAssoc cEnv ks, isPow2Log sh with
    | some (.tileCount d b), some b' => if b == b' then some (.tileBase d b) else none
    | _, _ => none
  | .binop "<<" (.binop "+" (.var ks) (.litI 1) _) (.litI sh) _ =>
    match lookupAssoc cEnv ks, isPow2Log sh with
    | some (.tileCount d b), some b' => if b == b' then some (.tileBase d b) else none
    | _, _ => none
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
  | .litI 0, .var d, .litI 1 =>
    if kir.dimArgs.contains d then some (d, .fullDim d)
    else
      match lookupAssoc cEnv d with
      | some (.tileLen td baseVar _) => some (td, .tileOff td baseVar)
      | some (.tileCount td tb)      => some (td, .tileCount td tb)
      | _ => none
  | .litI 0, .var d, .litI b =>
    if b > 1 && kir.dimArgs.contains d then some (d, .tileBase d b.toNat)
    else none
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
  | .var sv, .binop ">>" (.var d) (.litI sh) _, .litI s =>
    if s > 0 && kir.dimArgs.contains d then
      match lookupAssoc cEnv sv, isPow2Log sh with
      | some .localOff, some w => some (d, .vecIdx d w)
      | _, _ => none
    else none
  | .var v0, .select (.binop "<" (.binop "+" (.var v0') (.litI b) _) (.var d) _)
                     (.binop "+" (.var v0'') (.litI b2) _) (.var d2), .litI 1 =>
    if v0 == v0' && v0 == v0'' && b > 0 && b == b2 && d == d2 && kir.dimArgs.contains d then
      match lookupAssoc cEnv v0 with
      | some (.tileBase td tb) => if td == d && tb == b.toNat then some (d, .fullDim d) else none
      | _ => none
    else none
  | _, _, _ => none

/-- Evaluate an executable `KExpr` memory offset into an authoritative symbolic `AddrExpr`! -/
def evalKAddrExpr (kir : KProgram) (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo)) : KExpr → AddrExpr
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
  | .arrayRef nm idxs =>
    match lookupArrEnv arrCEnv nm (idxs.map (evalKLocalIdx cEnv)) with
    | some (.fullDim d) => .coord d
    | _                 => .unknown
  | .binop "+" (.var lv) (.var rv) _ =>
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

/-- Evaluate a `KVecLoadPack` / `KVecStorePack` address (`base_offset_u64 + vec_idx * W`) into `AddrExpr`. -/
def evalKVecAddr (kir : KProgram) (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo))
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

/-- Extract the symbolic row `AddrExpr` from a 2D contraction offset `(row * kDim) + k0` or `row * kDim`
    (for `KAvx2DotAccum`). Rejects constant `0` or wrong stride/dimension (fail-closed!). -/
def extractKDotRowAddr (kir : KProgram) (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo)) (kDim : String) : KExpr → AddrExpr
  | .binop "+" (.binop "*" rowE (.var kd) _) (.var kv) _ =>
    if kd == kDim then
      match lookupAssoc cEnv kv with
      | some (.tileBase td _) => if td == kDim then evalKAddrExpr kir cEnv arrCEnv rowE else .unknown
      | _ => .unknown
    else .unknown
  | .binop "*" rowE (.var kd) _ =>
    if kd == kDim then evalKAddrExpr kir cEnv arrCEnv rowE else .unknown
  | .litI n => .const n
  | _ => .unknown

/-- Extract the symbolic row `AddrExpr` from a 2D flat load address `(row * kDim) + coord kDim`. -/
def extractRowFromFlatAddr (kDim : String) : AddrExpr → AddrExpr
  | .add (.mul rowA (.dim kd)) (.coord kd') =>
    if kd == kDim && kd' == kDim then rowA else .unknown
  | .add (.mul rowA (.const n)) (.coord kd') =>
    if kd' == kDim && addrExprEq (dimSymToAddr kDim) (.const n) then rowA else .unknown
  | _ => .unknown

/-- Check structural equality of two small index `KExpr`s (used solely to verify OOB bounds
    guards `select(idx >= 0, loadGmem(tn, idx), _)` match the exact same offset expression!). -/
def kIdxExprEq : KExpr → KExpr → Bool
  | .var a, .var b => a == b
  | .litI a, .litI b => a == b
  | .arrayRef a [i1], .arrayRef b [i2] => a == b && kIdxExprEq i1 i2
  | _, _ => false

/-- Evaluate a comparison operand in `extractKIRKExpr` (recognizing coordinate expressions
    like `v0 + c_i` or `v0 + lane` as `CanonMLExpr.coord d`!). -/
def extractKIRCmpOperand (kir : KProgram) (env : List (String × CanonMLExpr))
    (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo))
    (e : KExpr) (fallback : CanonMLExpr) : CanonMLExpr :=
  match e with
  | .var nm =>
    match lookupAssoc env nm with
    | some ce => ce
    | none =>
      match lookupAssoc cEnv nm with
      | some (.fullDim d) => .coord d
      | _ => fallback
  | .binop "+" _ _ _ =>
    match inferCoordInfo kir cEnv arrCEnv e with
    | some (.fullDim d) => .coord d
    | _ => fallback
  | _ => fallback

/-- Symbolically extract `CanonMLExpr` directly from an executable `KExpr` using ONLY the
    live symbolic environment derived from `KProgram.body`!
    Strictly verifies input tensor addresses and intermediate tile-array subscripts! -/
def extractKIRKExpr (kir : KProgram) (env : List (String × CanonMLExpr))
    (arrEnv : List ((String × List AddrExpr) × CanonMLExpr))
    (smemEnv : List (String × CanonMLExpr))
    (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo)) : KExpr → CanonMLExpr
  | .litF r => .lit r
  | .litI n => .lit ⟨n, 1⟩
  | .litB _ => .unknown
  | .var nm =>
    match lookupAssoc env nm with
    | some e => e
    | none =>
      if kir.dimArgs.contains nm then .dimRef nm
      else if isScalarInputParam kir.inputs nm then .scalarIn nm
      else
        match lookupAssoc cEnv nm with
        | some (.fullDim d) => .coord d
        | _ => .unknown
  | .arrayRef nm idxs =>
    match lookupArrEnv arrEnv nm (idxs.map (evalKLocalIdx cEnv)) with
    | some e => e
    | none   => .unknown
  | .unop op a _ =>
    let ca := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv a
    match parseKUnOpFull op with
    | some uop => .unop uop ca
    | none     => .unknown
  | .binop op l r _ =>
    if op == "&&" then
      .logic .and (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv l)
                  (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv r)
    else if op == "||" then
      .logic .or (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv l)
                 (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv r)
    else
      match parseKCmpOp op with
      | some cop =>
        let cl := extractKIRCmpOperand kir env cEnv arrCEnv l
                    (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv l)
        let cr := extractKIRCmpOperand kir env cEnv arrCEnv r
                    (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv r)
        .cmp cop cl cr
      | none =>
        match parseKBinOp op with
        | some bop =>
          .binop bop (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv l)
                     (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv r)
        | none => .unknown
  | .fma a b c _ =>
    let ca := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv a
    let cb := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv b
    let cc := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv c
    .binop .add (.binop .mul ca cb) cc
  | .select (.binop ">=" idx1 (.litI 0) _) (.loadGmem tn idx2 _ _ _) _ =>
    -- Compiler-inserted OOB guard `select(idx >= 0, tn[idx], default)` on hoisted 1D load
    if kIdxExprEq idx1 idx2 then .load tn (evalKAddrExpr kir cEnv arrCEnv idx2)
    else .unknown
  | .select c t f =>
    .mask (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv c)
          (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv t)
          (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv f)
  | .loadGmem tn off _ _ _ => .load tn (evalKAddrExpr kir cEnv arrCEnv off)
  | .loadSmem buf _ _ _ _ =>
    match lookupAssoc smemEnv buf with
    | some e => e
    | none   => .unknown
  | _ => .unknown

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

def extractLoadedTensorAddr : CanonMLExpr → Option (String × AddrExpr)
  | .load tn addr => some (tn, addr)
  | .unop _ a => extractLoadedTensorAddr a
  | .mask _ t _ => extractLoadedTensorAddr t
  | _ => none

/-- Fast direct extraction of `(tensorName, flatAddrExpr)` loaded by a `KExpr` (for `storeSmem`
    and contraction operands), preserving exact input tensor addresses! -/
def extractLoadedTensorAddrKExpr (kir : KProgram) (env : List (String × CanonMLExpr))
    (arrEnv : List ((String × List AddrExpr) × CanonMLExpr))
    (smemEnv : List (String × CanonMLExpr))
    (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo)) :
    KExpr → Option (String × AddrExpr)
  | .loadGmem tn off _ _ _ => some (tn, evalKAddrExpr kir cEnv arrCEnv off)
  | .loadSmem buf _ _ _ _ =>
    match lookupAssoc smemEnv buf with
    | some (.load tn addr) => some (tn, addr)
    | _ => none
  | .var nm =>
    match lookupAssoc env nm with
    | some ce => extractLoadedTensorAddr ce
    | none    => none
  | .arrayRef nm idxs =>
    match lookupArrEnv arrEnv nm (idxs.map (evalKLocalIdx cEnv)) with
    | some ce => extractLoadedTensorAddr ce
    | none    => none
  | .unop _ a _ => extractLoadedTensorAddrKExpr kir env arrEnv smemEnv cEnv arrCEnv a
  | .select _ t _ => extractLoadedTensorAddrKExpr kir env arrEnv smemEnv cEnv arrCEnv t
  | _ => none

/-- Extract the element-level `CanonMLExpr` inputs from a `KMonoidCombine` `srcs` list according
    to `km.components` (taking score `m` and skipping weight `1.0` for `OnlineLSE`). -/
def extractMonoidSrcInputs : List MonoidKind → List CanonMLExpr → List CanonMLExpr
  | [], _ => []
  | .onlineLSE :: rest, m :: _ :: srcs => m :: extractMonoidSrcInputs rest srcs
  | _ :: rest, x :: srcs => x :: extractMonoidSrcInputs rest srcs
  | _, [] => []

def isBareFoldState : CanonMLExpr → Bool
  | .foldState _ _ _ => true
  | _ => false

/-- Checks whether a `KExpr` loads from global memory (e.g. hoisted `target` index tensor). -/
def kExprHasGmemLoad : KExpr → Bool
  | .loadGmem _ _ _ _ _ => true
  | .unop _ a _ => kExprHasGmemLoad a
  | .binop _ l r _ => kExprHasGmemLoad l || kExprHasGmemLoad r
  | .select c t f => kExprHasGmemLoad c || kExprHasGmemLoad t || kExprHasGmemLoad f
  | _ => false

structure KExtractState where
  env          : List (String × CanonMLExpr) := []
  arrEnv       : List ((String × List AddrExpr) × CanonMLExpr) := []
  smemEnv      : List (String × CanonMLExpr) := []
  coordEnv     : List (String × CoordInfo) := []
  arrCoordEnv  : List ((String × List AddrExpr) × CoordInfo) := []
  foldIdx      : Nat := 0
  inFold       : Option (Nat × MonoidKind × String) := none
  activeDotDim : Option String := none
  stores       : List (String × Bool × AddrExpr × CanonMLExpr) := []
  folds        : List (MonoidKind × String × List CanonMLExpr) := []
  contracts    : List (String × AddrExpr × String × AddrExpr × String) := []

/-- Value/contraction/fold assignment helper (strictly updates `env` or index-keyed `arrEnv`). -/
def extractKIRValAssign (kir : KProgram) (env : List (String × CanonMLExpr))
    (arrEnv : List ((String × List AddrExpr) × CanonMLExpr))
    (smemEnv : List (String × CanonMLExpr))
    (coordEnv : List (String × CoordInfo))
    (arrCoordEnv : List ((String × List AddrExpr) × CoordInfo))
    (foldIdx : Nat) (inFold : Option (Nat × MonoidKind × String)) (activeDotDim : Option String)
    (stores : List (String × Bool × AddrExpr × CanonMLExpr))
    (folds : List (MonoidKind × String × List CanonMLExpr))
    (contracts : List (String × AddrExpr × String × AddrExpr × String))
    (lhs : KExpr) (rhs : KExpr) : KExtractState :=
  let bindVal (v : CanonMLExpr) (fo' : List (MonoidKind × String × List CanonMLExpr))
      (co' : List (String × AddrExpr × String × AddrExpr × String)) : KExtractState :=
    match lhs with
    | .var nm =>
      ⟨(nm, v) :: env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, fo', co'⟩
    | .arrayRef nm idxs =>
      let lIdxs := idxs.map (evalKLocalIdx coordEnv)
      ⟨env, ((nm, lIdxs), v) :: arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, fo', co'⟩
    | _ =>
      ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, fo', co'⟩
  match kExprVarName lhs with
  | none =>
    ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
  | some nm =>
    -- 1. Check contraction accumulation (`acc = fma(a, b, acc)` or `acc = acc + a * b`)
    let contractOpt : Option (String × AddrExpr × String × AddrExpr) := match rhs with
      | .fma a b c _ =>
        if kExprVarName c == some nm then
          match extractLoadedTensorAddrKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv a,
                extractLoadedTensorAddrKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv b with
          | some (ltn, la), some (rtn, ra) => some (ltn, la, rtn, ra)
          | _, _ => none
        else none
      | .binop "+" c (.binop "*" a b _) _ =>
        if kExprVarName c == some nm then
          match extractLoadedTensorAddrKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv a,
                extractLoadedTensorAddrKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv b with
          | some (ltn, la), some (rtn, ra) => some (ltn, la, rtn, ra)
          | _, _ => none
        else none
      | _ => none
    match contractOpt with
    | some (ltn, la, rtn, ra) =>
      match activeDotDim with
      | some kDim =>
        let lRow := extractRowFromFlatAddr kDim la
        let rRow := extractRowFromFlatAddr kDim ra
        bindVal (CanonMLExpr.contract ltn lRow rtn rRow) folds ((ltn, lRow, rtn, rRow, kDim) :: contracts)
      | none =>
        bindVal (CanonMLExpr.contract ltn .unknown rtn .unknown) folds contracts
    | none =>
      -- 2. Check Pattern-4 vector-valued fold accumulation (`OnlineSoftmax` / `SumVec`)
      match inFold, rhs with
      | some (fi, .onlineSoftmax d, dimSym), .fma a _ c _ =>
        if kExprVarName a == some nm then
          match c with
          | .binop "*" vEl _ _ =>
            let scE := match lookupAssoc env "sc_j" with | some e => e | none => .unknown
            let vE := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv vEl
            bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 2)
              ((.onlineSoftmax d, dimSym, [scE, vE]) :: folds) contracts
          | _ =>
            bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 1) folds contracts
        else
          bindVal (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv rhs) folds contracts
      | some (fi, .onlineSoftmax d, _), _ =>
        let ce := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv rhs
        match ce with
        | .binop .max _ _ => bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 0) folds contracts
        | _ => bindVal ce folds contracts
      | some (fi, .sumVec d, dimSym), .binop "+" a vEl _ =>
        if kExprVarName a == some nm then
          let vE := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv vEl
          bindVal (CanonMLExpr.foldState fi (.sumVec d) 0)
            ((.sumVec d, dimSym, [vE]) :: folds) contracts
        else
          bindVal (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv rhs) folds contracts
      | _, _ =>
        bindVal (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv rhs) folds contracts

-- Direct strict-accumulator symbolic walk over executable `KProgram.body`
-- (ZERO metadata; explicit constructor destructuring prevents call-by-name thunk duplication in Lean kernel `whnf`!)
mutual
def extractKIRStmt (kir : KProgram) : KExtractState → KStmt → KExtractState
  | ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩, stmt =>
    match stmt with
    | .earlyReturn cond _ =>
      match applyEarlyReturnGuard kir coordEnv cond with
      | [] => ⟨env, arrEnv, smemEnv, [], arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
      | c :: cs => ⟨env, arrEnv, smemEnv, c :: cs, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .declScalar nm dt (some init) =>
      match dt with
      | .bool =>
        if !kExprHasGmemLoad init then
          ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
        else
          ⟨(nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv init) :: env,
            arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
      | .i32 =>
        match inferCoordInfo kir coordEnv arrCoordEnv init with
        | some ci =>
          if !kExprHasGmemLoad init then
            ⟨env, arrEnv, smemEnv, (nm, ci) :: coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
          else
            ⟨(nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv init) :: env,
              arrEnv, smemEnv, (nm, ci) :: coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
        | none =>
          if !kExprHasGmemLoad init then
            ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
          else
            ⟨(nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv init) :: env,
              arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
      | _ =>
        ⟨(nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv init) :: env,
          arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .declScalar _ _ none =>
      ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .assign lhs rhs =>
      match lhs with
      | .var nm =>
        match inferCoordInfo kir coordEnv arrCoordEnv rhs with
        | some ci =>
          if !kExprHasGmemLoad rhs then
            ⟨env, arrEnv, smemEnv, (nm, ci) :: coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
          else
            ⟨(nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv rhs) :: env,
              arrEnv, smemEnv, (nm, ci) :: coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
        | none =>
          extractKIRValAssign kir env arrEnv smemEnv coordEnv arrCoordEnv foldIdx inFold activeDotDim stores folds contracts lhs rhs
      | .arrayRef nm idxs =>
        match inferCoordInfo kir coordEnv arrCoordEnv rhs with
        | some ci =>
          let lIdxs := idxs.map (evalKLocalIdx coordEnv)
          if !kExprHasGmemLoad rhs then
            ⟨env, arrEnv, smemEnv, coordEnv, ((nm, lIdxs), ci) :: arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
          else
            ⟨env, ((nm, lIdxs), extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv rhs) :: arrEnv,
              smemEnv, coordEnv, ((nm, lIdxs), ci) :: arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
        | none =>
          extractKIRValAssign kir env arrEnv smemEnv coordEnv arrCoordEnv foldIdx inFold activeDotDim stores folds contracts lhs rhs
      | _ =>
        ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .vecLoadPack tn baseOff vecIdx vw dsts =>
      let addr := evalKVecAddr kir coordEnv arrCoordEnv baseOff vecIdx vw
      let binds := dsts.map (fun d => (d, CanonMLExpr.load tn addr))
      ⟨binds ++ env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .storeSmem buf _ _ val _ _ _ =>
      let smVal := match extractLoadedTensorAddrKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv val with
        | some (tn, addr) => CanonMLExpr.load tn addr
        | none            => extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv val
      ⟨env, arrEnv, (buf, smVal) :: smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .monoidInit km svars =>
      let mk := kMonoidToKind km
      let (thisIdx, nextIdx) := match inFold with
        | some (fi, _, _) => (fi, foldIdx)
        | none            => (foldIdx, foldIdx + 1)
      let rec bindSvars (i : Nat) (e : List (String × CanonMLExpr))
          (ae : List ((String × List AddrExpr) × CanonMLExpr)) :
          List KExpr → (List (String × CanonMLExpr) × List ((String × List AddrExpr) × CanonMLExpr))
        | [] => (e, ae)
        | .var nm :: rest =>
          bindSvars (i + 1) ((nm, CanonMLExpr.foldState thisIdx mk i) :: e) ae rest
        | .arrayRef nm idxs :: rest =>
          let lIdxs := idxs.map (evalKLocalIdx coordEnv)
          bindSvars (i + 1) e (((nm, lIdxs), CanonMLExpr.foldState thisIdx mk i) :: ae) rest
        | _ :: rest => bindSvars (i + 1) e ae rest
      match bindSvars 0 env arrEnv svars with
      | (env', arrEnv') =>
        ⟨env', arrEnv', smemEnv, coordEnv, arrCoordEnv, nextIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .monoidCombine km _ srcs _ =>
      match inFold with
      | some (_, mk, dimSym) =>
        let rawSrcs := srcs.map (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv)
        let bodyInputs := extractMonoidSrcInputs km.components rawSrcs
        if !bodyInputs.isEmpty && !(bodyInputs.all isBareFoldState) then
          ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores,
            (mk, dimSym, bodyInputs) :: folds, contracts⟩
        else
          ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
      | none =>
        ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .avx2DotAccum acc ltn lhsOff rtn rhsOff kLen _ _ _ =>
      let coveredKDim : Option String := match kLen with
        | .var kn =>
          if kir.dimArgs.contains kn then some kn
          else
            match lookupAssoc coordEnv kn, activeDotDim with
            | some (.tileLen td _ _), some ad => if td == ad then some td else none
            | _, _ => none
        | _ => none
      let (lRow, rRow, contracts') := match coveredKDim with
        | some kd =>
          let lr := extractKDotRowAddr kir coordEnv arrCoordEnv kd lhsOff
          let rr := extractKDotRowAddr kir coordEnv arrCoordEnv kd rhsOff
          (lr, rr, (ltn, lr, rtn, rr, kd) :: contracts)
        | none => (.unknown, .unknown, contracts)
      let ce := CanonMLExpr.contract ltn lRow rtn rRow
      match acc with
      | .var nm =>
        ⟨(nm, ce) :: env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts'⟩
      | .arrayRef nm idxs =>
        let lIdxs := idxs.map (evalKLocalIdx coordEnv)
        ⟨env, ((nm, lIdxs), ce) :: arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts'⟩
      | _ =>
        ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts'⟩
    | .tcMmaTile accs sA sB _ _ _ _ _ =>
      let (ltn, la) := match lookupAssoc smemEnv sA with | some (.load t a) => (t, a) | _ => (sA, .unknown)
      let (rtn, ra) := match lookupAssoc smemEnv sB with | some (.load t a) => (t, a) | _ => (sB, .unknown)
      match activeDotDim with
      | some kd =>
        let lRow := extractRowFromFlatAddr kd la
        let rRow := extractRowFromFlatAddr kd ra
        let ce := CanonMLExpr.contract ltn lRow rtn rRow
        let binds := accs.map (fun nm => (nm, ce))
        ⟨binds ++ env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds,
          (ltn, lRow, rtn, rRow, kd) :: contracts⟩
      | none =>
        let ce := CanonMLExpr.contract ltn .unknown rtn .unknown
        let binds := accs.map (fun nm => (nm, ce))
        ⟨binds ++ env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .storeGmem tn off val _ isAt _ _ =>
      if kir.isOutput tn then
        let ce := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv val
        let addr := evalKAddrExpr kir coordEnv arrCoordEnv off
        ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim,
          (tn, isAt, addr, ce) :: stores, folds, contracts⟩
      else ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .vecStorePack tn baseOff vecIdx vw vals own =>
      if kir.isOutput tn then
        let isAt := match own with | some o => o.isAtomic | none => false
        let addr := evalKVecAddr kir coordEnv arrCoordEnv baseOff vecIdx vw
        let sts := vals.map (fun v => (tn, isAt, addr, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv v))
        ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim,
          sts.reverse ++ stores, folds, contracts⟩
      else ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩
    | .ifStmt _ _ tb eb =>
      match extractKIRStmts kir ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩ tb with
      | ⟨envT, arrT, smT, cT, arrCT, fT, ifT, adT, stT, foT, coT⟩ =>
        if eb.isEmpty then ⟨envT, arrT, smT, cT, arrCT, fT, ifT, adT, stT, foT, coT⟩
        else
          match extractKIRStmts kir ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stT, foT, coT⟩ eb with
          | ⟨_, _, _, _, _, _, _, _, stE, foE, coE⟩ =>
            ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stE, foE, coE⟩
    | .loop lvar startE endE stepE body _ _ fm _ dk =>
      match analyzeKLoopDomain kir coordEnv startE endE stepE with
      | some (dimSym, ci) =>
        let (inFold', nextBase) := match fm with
          | some (.onlineSoftmax d) => (some (foldIdx, MonoidKind.onlineSoftmax d, dimSym), foldIdx + 1)
          | some (.sumVec d)        => (some (foldIdx, MonoidKind.sumVec d, dimSym), foldIdx + 1)
          | some m                  =>
            let fi := if foldIdx > 0 then foldIdx - 1 else 0
            (some (fi, m, dimSym), foldIdx)
          | none                    => (inFold, foldIdx)
        let activeDot' := match dk, ci with
          | some _, _            => some dimSym
          | none, .tileCount _ _ => some dimSym
          | _, _                 => activeDotDim
        match extractKIRStmts kir ⟨env, arrEnv, smemEnv, (lvar, ci) :: coordEnv, arrCoordEnv, nextBase, inFold', activeDot', stores, folds, contracts⟩ body with
        | ⟨envB, arrB, smB, _, arrCB, fB, _, _, stB, foB, coB⟩ =>
          ⟨envB, arrB, smB, coordEnv, arrCB, fB, inFold, activeDotDim, stB, foB, coB⟩
      | none =>
        match extractKIRStmts kir ⟨env, arrEnv, smemEnv, (lvar, .localOff) :: coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩ body with
        | ⟨envB, arrB, smB, _, arrCB, fB, _, _, stB, foB, coB⟩ =>
          ⟨envB, arrB, smB, coordEnv, arrCB, fB, inFold, activeDotDim, stB, foB, coB⟩
    | _ => ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩

def extractKIRStmts (kir : KProgram) (st : KExtractState) : List KStmt → KExtractState
  | [] => st
  | s :: rest =>
    match extractKIRStmt kir st s with
    | ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩ =>
      extractKIRStmts kir ⟨env, arrEnv, smemEnv, coordEnv, arrCoordEnv, foldIdx, inFold, activeDotDim, stores, folds, contracts⟩ rest
end

def extractKIRMLSummary (kir : KProgram) : ExtractedMLSummary :=
  let st := extractKIRStmts kir {} kir.body
  { stores := st.stores.reverse, folds := st.folds.reverse, contracts := st.contracts.reverse }

/-- Check equivalence of two contraction records `(ltn, lRow, rtn, rRow, kDim)` modulo
    symmetric dot-product pairing `(A[rA], B[rB]) ↔ (B[rB], A[rA])` (each tensor stays strictly
    bound to its own row `AddrExpr`!). -/
def contractEntryEq (a b : String × AddrExpr × String × AddrExpr × String) : Bool :=
  (a.2.2.2.2 == b.2.2.2.2) &&
  (((a.1 == b.1) && (a.2.2.1 == b.2.2.1) && addrExprEq a.2.1 b.2.1 && addrExprEq a.2.2.2.1 b.2.2.2.1) ||
   ((a.1 == b.2.2.1) && (a.2.2.1 == b.1) && addrExprEq a.2.1 b.2.2.2.1 && addrExprEq a.2.2.2.1 b.2.1))

theorem contractEntryEq_sound (aenv : AddrValEnv)
    (a b : String × AddrExpr × String × AddrExpr × String) (h : contractEntryEq a b = true) :
    a.2.2.2.2 = b.2.2.2.2 ∧
    ((a.1 = b.1 ∧ a.2.2.1 = b.2.2.1 ∧ evalAddr aenv a.2.1 = evalAddr aenv b.2.1 ∧ evalAddr aenv a.2.2.2.1 = evalAddr aenv b.2.2.2.1) ∨
     (a.1 = b.2.2.1 ∧ a.2.2.1 = b.1 ∧ evalAddr aenv a.2.1 = evalAddr aenv b.2.2.2.1 ∧ evalAddr aenv a.2.2.2.1 = evalAddr aenv b.2.1)) := by
  unfold contractEntryEq at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
  rcases h with ⟨hk, hDir | hSwap⟩
  · refine ⟨hk, Or.inl ⟨hDir.1.1.1, hDir.1.1.2, addrExprEq_sound aenv _ _ hDir.1.2, addrExprEq_sound aenv _ _ hDir.2⟩⟩
  · refine ⟨hk, Or.inr ⟨hSwap.1.1.1, hSwap.1.1.2, addrExprEq_sound aenv _ _ hSwap.1.2, addrExprEq_sound aenv _ _ hSwap.2⟩⟩

/-- Checks bidirectional semantic equivalence of:
    1. All declared output stores (tensor name, atomic flag, exact row-major `AddrExpr`, `CanonMLExpr`),
    2. All `tile_fold` reductions (monoid, full `0..boundDim` coverage, AND exact reduction body inputs & predicates!),
    3. All `contract` operations (operand tensors, exact operand row `AddrExpr`s, AND full `0..kDim` coverage!). -/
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
    kSum.folds.any (fun kf => (kf.1 == sf.1) && (kf.2.1 == sf.2.1) && canonExprListEq sf.2.2 kf.2.2)
  let everyKIRFoldValid := kSum.folds.all fun kf =>
    sSum.folds.any (fun sf => (kf.1 == sf.1) && (kf.2.1 == sf.2.1) && canonExprListEq sf.2.2 kf.2.2)
  let contractsCovered := sSum.contracts.all fun sc =>
    kSum.contracts.any (fun kc => contractEntryEq sc kc)
  let everyKIRContractValid := kSum.contracts.all fun kc =>
    sSum.contracts.any (fun sc => contractEntryEq sc kc)
  allSrcOutputsWritten && everyKIRStoreValid && everySrcStoreCovered &&
  foldsCovered && everyKIRFoldValid && contractsCovered && everyKIRContractValid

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
    3. Every executable output store `(tn, isAt, kAddr, ke)` in `kir.body` matches a source
       store `(tn, isAt, sAddr, se)` with provably identical flat memory addresses AND
       provably identical canonical value semantics (including input load addresses & tile-array indices!),
    4. Every source `tile_fold` `(monoid, boundDim, sBodies)` is implemented by an executable fold loop
       over `0..boundDim` with provably identical reduction-body & predicate semantics (`sBodies.map eval = kBodies.map eval`),
    5. Every source `contract` `(ltn, lRow, rtn, rRow, kDim)` is implemented by an executable contraction
       over `0..kDim` with provably identical operand tensors and row addresses,
    6. All 5 IR-derived safety certificates hold directly on `kir.body`! -/
theorem validateMLKIR_sound (src : SrcMLProg) (kir : KProgram) (fp : FPContract) (hw : HWContract)
    (h : validateMLKIR src kir fp hw = true) :
    src.inputs = kir.inputs ∧
    src.outputs = kir.outputs ∧
    (∀ outP ∈ src.outputs, ∃ ks ∈ (extractKIRMLSummary kir).stores, ks.1 = outP.name) ∧
    (∀ ks ∈ (extractKIRMLSummary kir).stores,
      ∃ ss ∈ (extractSrcMLSummary src).stores,
        ks.1 = ss.1 ∧ ks.2.1 = ss.2.1 ∧
        (∀ (aenv : AddrValEnv), evalAddr aenv ss.2.2.1 = evalAddr aenv ks.2.2.1) ∧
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
    (fp.mode = .exact → ∀ t ∈ derivePrecisionFromKIR kir, t = .exact) := by
  unfold validateMLKIR checkMLOutputsMatch at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨hIn, hOut⟩, ⟨⟨⟨⟨⟨⟨hAllW, hEveryK⟩, _⟩, hFolds⟩, _⟩, hContracts⟩, _⟩⟩, hSafeB⟩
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
    · intro aenv; exact addrExprEq_sound aenv ss.2.2.1 ks.2.2.1 hssCond.1.2
    · intro V M aenv env hSym; exact canonExprEquiv_sound M aenv env hSym ss.2.2.2 ks.2.2.2 hssCond.2
  · intro sf hsfMem
    rw [List.all_eq_true] at hFolds
    have hex := hFolds sf hsfMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨kf, hkfMem, hkfCond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hkfCond
    refine ⟨kf, hkfMem, hkfCond.1.1, hkfCond.1.2, ?_⟩
    intro V M aenv env hSym
    exact canonExprListEq_sound M aenv env hSym sf.2.2 kf.2.2 hkfCond.2
  · intro sc hscMem
    rw [List.all_eq_true] at hContracts
    have hex := hContracts sc hscMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨kc, hkcMem, hkcCond⟩
    refine ⟨kc, hkcMem, fun aenv => contractEntryEq_sound aenv sc kc hkcCond⟩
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
    for `+`, `*`, `max`, `min`, symmetric comparison flips (`a > b ↔ b < a`), and symmetric
    dot-product pairing, while keeping `-`, `/`, predicates, and addresses strictly preserved! -/
def canonExprOptEq : CanonMLExpr → CanonMLExpr → Bool
  | .lit a, .lit b => a == b
  | .scalarIn a, .scalarIn b => a == b
  | .dimRef a, .dimRef b => a == b
  | .coord a, .coord b => a == b
  | .load t1 a1, .load t2 a2 => (t1 == t2) && addrExprEq a1 a2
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
  | .contract l1 lr1 r1 rr1, .contract l2 lr2 r2 rr2 =>
    ((l1 == l2) && (r1 == r2) && addrExprEq lr1 lr2 && addrExprEq rr1 rr2) ||
    ((l1 == r2) && (r1 == l2) && addrExprEq lr1 rr2 && addrExprEq rr1 lr2)
  | .foldState f1 m1 i1, .foldState f2 m2 i2 => (f1 == f2) && (m1 == m2) && (i1 == i2)
  | _, _ => false

theorem canonExprOptEq_sound_both {V : Type} (M : ArithModel V) (hComm : CommArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env) :
    ∀ (a b : CanonMLExpr), canonExprOptEq a b = true →
      evalCanonML M aenv env a = evalCanonML M aenv env b ∧
      evalCanonBool M aenv env a = evalCanonBool M aenv env b
  | .lit r1, .lit r2, h => by simp [canonExprOptEq] at h; subst h; exact ⟨rfl, rfl⟩
  | .scalarIn a1, .scalarIn a2, h => by simp [canonExprOptEq] at h; subst h; exact ⟨rfl, rfl⟩
  | .dimRef a1, .dimRef a2, h => by simp [canonExprOptEq] at h; subst h; exact ⟨rfl, rfl⟩
  | .coord a1, .coord a2, h => by simp [canonExprOptEq] at h; subst h; exact ⟨rfl, rfl⟩
  | .load t1 a1, .load t2 a2, h => by
    simp only [canonExprOptEq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨ht, ha⟩; subst ht
    exact ⟨by simp [evalCanonML, addrExprEq_sound aenv a1 a2 ha], rfl⟩
  | .contract l1 lr1 r1 rr1, .contract l2 lr2 r2 rr2, h => by
    simp only [canonExprOptEq, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨⟨hl, hr⟩, hlr⟩, hrr⟩ | ⟨⟨⟨hlr, hrl⟩, ha1⟩, ha2⟩
    · subst hl hr
      exact ⟨by simp [evalCanonML, addrExprEq_sound aenv lr1 lr2 hlr, addrExprEq_sound aenv rr1 rr2 hrr], rfl⟩
    · subst hlr hrl
      exact ⟨by
        simp [evalCanonML, addrExprEq_sound aenv lr1 rr2 ha1, addrExprEq_sound aenv rr1 lr2 ha2,
              hSym.contract_sym], rfl⟩
  | .foldState f1 m1 i1, .foldState f2 m2 i2, h => by
    simp [canonExprOptEq] at h; rcases h with ⟨⟨hf, h1⟩, h2⟩; subst hf h1 h2; exact ⟨rfl, rfl⟩
  | .unop o1 a1, .unop o2 a2, h => by
    simp only [canonExprOptEq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨ho, ha⟩; subst ho
    have ih := canonExprOptEq_sound_both M hComm aenv env hSym a1 a2 ha
    constructor
    · cases o1 <;> simp [evalCanonML, ih.1]
    · cases o1 <;> simp [evalCanonBool, ih.2]
  | .binop o1 l1 r1, .binop o2 l2 r2, h => by
    simp only [canonExprOptEq, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    rcases h with ⟨ho, hDir | ⟨⟨hC, hlr⟩, hrl⟩⟩
    · subst ho
      have ihl := canonExprOptEq_sound_both M hComm aenv env hSym l1 l2 hDir.1
      have ihr := canonExprOptEq_sound_both M hComm aenv env hSym r1 r2 hDir.2
      exact ⟨by simp [evalCanonML, ihl.1, ihr.1], rfl⟩
    · subst ho
      have ihlr := canonExprOptEq_sound_both M hComm aenv env hSym l1 r2 hlr
      have ihrl := canonExprOptEq_sound_both M hComm aenv env hSym r1 l2 hrl
      refine ⟨?_, rfl⟩
      rw [evalCanonML, evalCanonML, ihlr.1, ihrl.1]
      cases evalCanonML M aenv env l2 with
      | none => cases evalCanonML M aenv env r2 <;> rfl
      | some vl =>
        cases evalCanonML M aenv env r2 with
        | none => rfl
        | some vr => exact hComm.binop_comm o1 hC vr vl
  | .cmp o1 l1 r1, .cmp o2 l2 r2, h => by
    simp only [canonExprOptEq, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    refine ⟨rfl, ?_⟩
    rcases h with ⟨⟨ho, hl⟩, hr⟩ | ⟨⟨hfo, hlr⟩, hrl⟩
    · subst ho
      have ihl := canonExprOptEq_sound_both M hComm aenv env hSym l1 l2 hl
      have ihr := canonExprOptEq_sound_both M hComm aenv env hSym r1 r2 hr
      simp [evalCanonBool, ihl.1, ihr.1]
    · subst hfo
      have ihlr := canonExprOptEq_sound_both M hComm aenv env hSym l1 r2 hlr
      have ihrl := canonExprOptEq_sound_both M hComm aenv env hSym r1 l2 hrl
      rw [evalCanonBool, evalCanonBool, ihlr.1, ihrl.1]
      cases evalCanonML M aenv env l2 with
      | none => cases evalCanonML M aenv env r2 <;> rfl
      | some vl =>
        cases evalCanonML M aenv env r2 with
        | none => rfl
        | some vr => simp [hComm.cmp_flip o1 vr vl]
  | .logic o1 l1 r1, .logic o2 l2 r2, h => by
    simp only [canonExprOptEq, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    refine ⟨rfl, ?_⟩
    rcases h with ⟨ho, hDir | hSwap⟩
    · subst ho
      have ihl := canonExprOptEq_sound_both M hComm aenv env hSym l1 l2 hDir.1
      have ihr := canonExprOptEq_sound_both M hComm aenv env hSym r1 r2 hDir.2
      cases o1 <;> simp [evalCanonBool, ihl.2, ihr.2]
    · subst ho
      have ihlr := canonExprOptEq_sound_both M hComm aenv env hSym l1 r2 hSwap.1
      have ihrl := canonExprOptEq_sound_both M hComm aenv env hSym r1 l2 hSwap.2
      cases o1 <;> rw [evalCanonBool, evalCanonBool, ihlr.2, ihrl.2] <;>
        cases evalCanonBool M aenv env l2 <;> cases evalCanonBool M aenv env r2 <;>
        simp [Bool.and_comm, Bool.or_comm]
  | .mask c1 t1 f1, .mask c2 t2 f2, h => by
    simp only [canonExprOptEq, Bool.and_eq_true] at h
    rcases h with ⟨⟨hc, ht⟩, hf⟩
    have ihc := canonExprOptEq_sound_both M hComm aenv env hSym c1 c2 hc
    have iht := canonExprOptEq_sound_both M hComm aenv env hSym t1 t2 ht
    have ihf := canonExprOptEq_sound_both M hComm aenv env hSym f1 f2 hf
    exact ⟨by simp [evalCanonML, ihc.2, iht.1, ihf.1], rfl⟩
  | .unknown, .unknown, h => by simp [canonExprOptEq] at h
  | .lit _, .scalarIn _, h | .lit _, .dimRef _, h | .lit _, .coord _, h | .lit _, .load _ _, h
  | .lit _, .unop _ _, h | .lit _, .binop _ _ _, h | .lit _, .cmp _ _ _, h | .lit _, .logic _ _ _, h
  | .lit _, .mask _ _ _, h | .lit _, .contract _ _ _ _, h | .lit _, .foldState _ _ _, h | .lit _, .unknown, h
  | .scalarIn _, .lit _, h | .scalarIn _, .dimRef _, h | .scalarIn _, .coord _, h | .scalarIn _, .load _ _, h
  | .scalarIn _, .unop _ _, h | .scalarIn _, .binop _ _ _, h | .scalarIn _, .cmp _ _ _, h | .scalarIn _, .logic _ _ _, h
  | .scalarIn _, .mask _ _ _, h | .scalarIn _, .contract _ _ _ _, h | .scalarIn _, .foldState _ _ _, h | .scalarIn _, .unknown, h
  | .dimRef _, .lit _, h | .dimRef _, .scalarIn _, h | .dimRef _, .coord _, h | .dimRef _, .load _ _, h
  | .dimRef _, .unop _ _, h | .dimRef _, .binop _ _ _, h | .dimRef _, .cmp _ _ _, h | .dimRef _, .logic _ _ _, h
  | .dimRef _, .mask _ _ _, h | .dimRef _, .contract _ _ _ _, h | .dimRef _, .foldState _ _ _, h | .dimRef _, .unknown, h
  | .coord _, .lit _, h | .coord _, .scalarIn _, h | .coord _, .dimRef _, h | .coord _, .load _ _, h
  | .coord _, .unop _ _, h | .coord _, .binop _ _ _, h | .coord _, .cmp _ _ _, h | .coord _, .logic _ _ _, h
  | .coord _, .mask _ _ _, h | .coord _, .contract _ _ _ _, h | .coord _, .foldState _ _ _, h | .coord _, .unknown, h
  | .load _ _, .lit _, h | .load _ _, .scalarIn _, h | .load _ _, .dimRef _, h | .load _ _, .coord _, h
  | .load _ _, .unop _ _, h | .load _ _, .binop _ _ _, h | .load _ _, .cmp _ _ _, h | .load _ _, .logic _ _ _, h
  | .load _ _, .mask _ _ _, h | .load _ _, .contract _ _ _ _, h | .load _ _, .foldState _ _ _, h | .load _ _, .unknown, h
  | .unop _ _, .lit _, h | .unop _ _, .scalarIn _, h | .unop _ _, .dimRef _, h | .unop _ _, .coord _, h
  | .unop _ _, .load _ _, h | .unop _ _, .binop _ _ _, h | .unop _ _, .cmp _ _ _, h | .unop _ _, .logic _ _ _, h
  | .unop _ _, .mask _ _ _, h | .unop _ _, .contract _ _ _ _, h | .unop _ _, .foldState _ _ _, h | .unop _ _, .unknown, h
  | .binop _ _ _, .lit _, h | .binop _ _ _, .scalarIn _, h | .binop _ _ _, .dimRef _, h | .binop _ _ _, .coord _, h
  | .binop _ _ _, .load _ _, h | .binop _ _ _, .unop _ _, h | .binop _ _ _, .cmp _ _ _, h | .binop _ _ _, .logic _ _ _, h
  | .binop _ _ _, .mask _ _ _, h | .binop _ _ _, .contract _ _ _ _, h | .binop _ _ _, .foldState _ _ _, h | .binop _ _ _, .unknown, h
  | .cmp _ _ _, .lit _, h | .cmp _ _ _, .scalarIn _, h | .cmp _ _ _, .dimRef _, h | .cmp _ _ _, .coord _, h
  | .cmp _ _ _, .load _ _, h | .cmp _ _ _, .unop _ _, h | .cmp _ _ _, .binop _ _ _, h | .cmp _ _ _, .logic _ _ _, h
  | .cmp _ _ _, .mask _ _ _, h | .cmp _ _ _, .contract _ _ _ _, h | .cmp _ _ _, .foldState _ _ _, h | .cmp _ _ _, .unknown, h
  | .logic _ _ _, .lit _, h | .logic _ _ _, .scalarIn _, h | .logic _ _ _, .dimRef _, h | .logic _ _ _, .coord _, h
  | .logic _ _ _, .load _ _, h | .logic _ _ _, .unop _ _, h | .logic _ _ _, .binop _ _ _, h | .logic _ _ _, .cmp _ _ _, h
  | .logic _ _ _, .mask _ _ _, h | .logic _ _ _, .contract _ _ _ _, h | .logic _ _ _, .foldState _ _ _, h | .logic _ _ _, .unknown, h
  | .mask _ _ _, .lit _, h | .mask _ _ _, .scalarIn _, h | .mask _ _ _, .dimRef _, h | .mask _ _ _, .coord _, h
  | .mask _ _ _, .load _ _, h | .mask _ _ _, .unop _ _, h | .mask _ _ _, .binop _ _ _, h | .mask _ _ _, .cmp _ _ _, h
  | .mask _ _ _, .logic _ _ _, h | .mask _ _ _, .contract _ _ _ _, h | .mask _ _ _, .foldState _ _ _, h | .mask _ _ _, .unknown, h
  | .contract _ _ _ _, .lit _, h | .contract _ _ _ _, .scalarIn _, h | .contract _ _ _ _, .dimRef _, h | .contract _ _ _ _, .coord _, h
  | .contract _ _ _ _, .load _ _, h | .contract _ _ _ _, .unop _ _, h | .contract _ _ _ _, .binop _ _ _, h | .contract _ _ _ _, .cmp _ _ _, h
  | .contract _ _ _ _, .logic _ _ _, h | .contract _ _ _ _, .mask _ _ _, h | .contract _ _ _ _, .foldState _ _ _, h | .contract _ _ _ _, .unknown, h
  | .foldState _ _ _, .lit _, h | .foldState _ _ _, .scalarIn _, h | .foldState _ _ _, .dimRef _, h | .foldState _ _ _, .coord _, h
  | .foldState _ _ _, .load _ _, h | .foldState _ _ _, .unop _ _, h | .foldState _ _ _, .binop _ _ _, h | .foldState _ _ _, .cmp _ _ _, h
  | .foldState _ _ _, .logic _ _ _, h | .foldState _ _ _, .mask _ _ _, h | .foldState _ _ _, .contract _ _ _ _, h | .foldState _ _ _, .unknown, h
  | .unknown, .lit _, h | .unknown, .scalarIn _, h | .unknown, .dimRef _, h | .unknown, .coord _, h
  | .unknown, .load _ _, h | .unknown, .unop _ _, h | .unknown, .binop _ _ _, h | .unknown, .cmp _ _ _, h
  | .unknown, .logic _ _ _, h | .unknown, .mask _ _ _, h | .unknown, .contract _ _ _ _, h | .unknown, .foldState _ _ _, h =>
    by simp [canonExprOptEq] at h

theorem canonExprOptEq_sound {V : Type} (M : ArithModel V) (hComm : CommArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env) (a b : CanonMLExpr)
    (h : canonExprOptEq a b = true) :
    evalCanonML M aenv env a = evalCanonML M aenv env b :=
  (canonExprOptEq_sound_both M hComm aenv env hSym a b h).1

theorem canonExprOptEquiv_sound {V : Type} (M : ArithModel V) (hComm : CommArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env) (e1 e2 : CanonMLExpr)
    (h : canonExprOptEq (normCanonExpr e1) (normCanonExpr e2) = true) :
    evalCanonML M aenv env e1 = evalCanonML M aenv env e2 := by
  have h1 := (normCanonExpr_sound_both M aenv env e1).1
  have h2 := (normCanonExpr_sound_both M aenv env e2).1
  have h3 := canonExprOptEq_sound M hComm aenv env hSym (normCanonExpr e1) (normCanonExpr e2) h
  rw [← h1, ← h2, h3]

def canonExprOptListEq : List CanonMLExpr → List CanonMLExpr → Bool
  | [], []           => true
  | a :: as, b :: bs => canonExprOptEq (normCanonExpr a) (normCanonExpr b) && canonExprOptListEq as bs
  | _, _             => false

theorem canonExprOptListEq_sound {V : Type} (M : ArithModel V) (hComm : CommArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env) :
    ∀ (xs ys : List CanonMLExpr), canonExprOptListEq xs ys = true →
      xs.map (evalCanonML M aenv env) = ys.map (evalCanonML M aenv env)
  | [], [], _ => rfl
  | a :: as, b :: bs, h => by
    simp only [canonExprOptListEq, Bool.and_eq_true] at h
    simp [canonExprOptEquiv_sound M hComm aenv env hSym a b h.1,
          canonExprOptListEq_sound M hComm aenv env hSym as bs h.2]
  | [], _ :: _, h | _ :: _, [], h => by simp [canonExprOptListEq] at h

/-- Decidable semantic-equivalence check between an original source `origSrc` and an
    optimized/canonicalised `optSrc`: checks ABI, store addresses + values, **every reduction
    body & predicate inside `tile_fold`**, and every contraction's operand row addresses! -/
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
  (oSum.folds.all fun f => pSum.folds.any (fun f' => (f'.1 == f.1) && (f'.2.1 == f.2.1) && canonExprOptListEq f.2.2 f'.2.2)) &&
  (pSum.folds.all fun f' => oSum.folds.any (fun f => (f'.1 == f.1) && (f'.2.1 == f.2.1) && canonExprOptListEq f.2.2 f'.2.2)) &&
  (oSum.contracts.all fun c => pSum.contracts.any (fun c' => contractEntryEq c c')) &&
  (pSum.contracts.all fun c' => oSum.contracts.any (fun c => contractEntryEq c c'))

theorem validateMLOptEquiv_sound (origSrc optSrc : SrcMLProg)
    (h : validateMLOptEquiv origSrc optSrc = true) :
    origSrc.inputs = optSrc.inputs ∧
    origSrc.outputs = optSrc.outputs ∧
    (∀ ps ∈ (extractSrcMLSummary optSrc).stores,
      ∃ os ∈ (extractSrcMLSummary origSrc).stores,
        ps.1 = os.1 ∧ ps.2.1 = os.2.1 ∧
        (∀ aenv, evalAddr aenv os.2.2.1 = evalAddr aenv ps.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V), CommArithLaw M → ∀ (aenv : AddrValEnv) (env : CanonValEnv V),
          SymContractLaw env → evalCanonML M aenv env os.2.2.2 = evalCanonML M aenv env ps.2.2.2)) ∧
    (∀ sf ∈ (extractSrcMLSummary origSrc).folds,
      ∃ pf ∈ (extractSrcMLSummary optSrc).folds,
        pf.1 = sf.1 ∧ pf.2.1 = sf.2.1 ∧
        (∀ (V : Type) (M : ArithModel V), CommArithLaw M → ∀ (aenv : AddrValEnv) (env : CanonValEnv V),
          SymContractLaw env → sf.2.2.map (evalCanonML M aenv env) = pf.2.2.map (evalCanonML M aenv env))) ∧
    (∀ sc ∈ (extractSrcMLSummary origSrc).contracts,
      ∃ pc ∈ (extractSrcMLSummary optSrc).contracts,
        ∀ aenv, sc.2.2.2.2 = pc.2.2.2.2 ∧
          ((sc.1 = pc.1 ∧ sc.2.2.1 = pc.2.2.1 ∧ evalAddr aenv sc.2.1 = evalAddr aenv pc.2.1 ∧ evalAddr aenv sc.2.2.2.1 = evalAddr aenv pc.2.2.2.1) ∨
           (sc.1 = pc.2.2.1 ∧ sc.2.2.1 = pc.1 ∧ evalAddr aenv sc.2.1 = evalAddr aenv pc.2.2.2.1 ∧ evalAddr aenv sc.2.2.2.1 = evalAddr aenv pc.2.1))) := by
  unfold validateMLOptEquiv at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨hIn, hOut⟩, _⟩, hPO⟩, hF⟩, _⟩, hC⟩, _⟩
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
    · intro V M hComm aenv env hSym
      exact canonExprOptEquiv_sound M hComm aenv env hSym os.2.2.2 ps.2.2.2 hosCond.2
  · intro sf hsfMem
    rw [List.all_eq_true] at hF
    have hex := hF sf hsfMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨pf, hpfMem, hpfCond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hpfCond
    refine ⟨pf, hpfMem, hpfCond.1.1, hpfCond.1.2, ?_⟩
    intro V M hComm aenv env hSym
    exact canonExprOptListEq_sound M hComm aenv env hSym sf.2.2 pf.2.2 hpfCond.2
  · intro sc hscMem
    rw [List.all_eq_true] at hC
    have hex := hC sc hscMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨pc, hpcMem, hpcCond⟩
    exact ⟨pc, hpcMem, fun aenv => contractEntryEq_sound aenv sc pc hpcCond⟩

end Bean.Verified
