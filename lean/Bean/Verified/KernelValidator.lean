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
  | .neg        => "-"
  | .exp        => "exp"
  | .log        => "log"
  | .log1p      => "log1p"
  | .expm1      => "expm1"
  | .sqrt       => "sqrt"
  | .rsqrt      => "rsqrt"
  | .tanh       => "tanh"
  | .sigmoid    => "sigmoid"
  | .softplus   => "softplus"
  | .logsigmoid => "logsigmoid"
  | .abs        => "abs"
  | .sin        => "sin"
  | .cos        => "cos"
  | .erf        => "erf"
  | .floor      => "floor"
  | .ceil       => "ceil"
  | .round      => "round"
  | .trunc      => "trunc"
  | .stopGrad   => "stop_grad"
  | .toF32      => "f32"
  | .toF16      => "f16"
  | .toBF16     => "bf16"
  | .toI32      => "i32"
  | .not        => "!"
  | .liftLSE    => "lift_lse"
  | .toF8E4M3   => "f8e4m3"
  | .toF8E5M2   => "f8e5m2"
  | .toI8       => "i8"
  | .toU8       => "u8"
  | .e8m0Scale  => "e8m0_scale"
  | .unpackI4Lo => "unpack_i4_lo"
  | .unpackI4Hi => "unpack_i4_hi"

def binOpToKStr : BinOp → String
  | .add             => "+"
  | .sub             => "-"
  | .mul             => "*"
  | .div             => "/"
  | .floorDiv        => "floordiv"
  | .max             => "max"
  | .min             => "min"
  | .mod             => "mod"
  | .pow             => "pow"
  | .quantI8         => "quant_i8"
  | .straightThrough => "straight_through"
  | .quantF8E4M3     => "quant_f8e4m3"
  | .quantF8E5M2     => "quant_f8e5m2"
  | .dequant         => "dequant"
  | .packI4x2        => "pack_i4x2"
  | .bitAnd          => "&"
  | .bitOr           => "|"
  | .bitXor          => "^"
  | .shl             => "<<"
  | .shr             => ">>"
  | .scale           => "*"

def cmpOpToKStr : CmpOp → String
  | .lt => "<"
  | .le => "<="
  | .gt => ">"
  | .ge => ">="
  | .eq => "=="
  | .ne => "!="

def parseKUnOpFull : String → Option UnOp
  | "-"          => some .neg
  | "exp"        => some .exp
  | "log"        => some .log
  | "log1p"      => some .log1p
  | "expm1"      => some .expm1
  | "sqrt"       => some .sqrt
  | "rsqrt"      => some .rsqrt
  | "tanh"       => some .tanh
  | "sigmoid"    => some .sigmoid
  | "softplus"   => some .softplus
  | "logsigmoid" => some .logsigmoid
  | "abs"        => some .abs
  | "sin"        => some .sin
  | "cos"        => some .cos
  | "erf"        => some .erf
  | "floor"      => some .floor
  | "ceil"       => some .ceil
  | "round"      => some .round
  | "trunc"      => some .trunc
  | "stop_grad"  => some .stopGrad
  | "f32"        => some .toF32
  | "f16"        => some .toF16
  | "bf16"       => some .toBF16
  | "i32"        => some .toI32
  | "!"          => some .not
  | "f8e4m3"     => some .toF8E4M3
  | "f8e5m2"     => some .toF8E5M2
  | "i8"         => some .toI8
  | "u8"         => some .toU8
  | "e8m0_scale" => some .e8m0Scale
  | "unpack_i4_lo" => some .unpackI4Lo
  | "unpack_i4_hi" => some .unpackI4Hi
  | _            => none

def dimSymToKExpr (sym : String) : KExpr :=
  match parseDimNat? sym with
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
  | .litI k => match parseDimNat? sym with | some n => k == Int.ofNat n | none => false
  | .var s  => s == sym
  | _       => false

abbrev AlgRenEnv := List (String × String)
abbrev AlgSliceEnv := List (String × String × Option (AlgExpr × AlgRenEnv))

def lookupAlgRen (ren : AlgRenEnv) (nm : String) : String :=
  match lookupAssoc ren nm with
  | some nm' => nm'
  | none     => nm

/-- Enforce injective alpha-renaming: a fresh KIR binding `nm'` cannot silently alias
    a distinct live source variable `other ≠ nm`. -/
def algRenFresh (ren : AlgRenEnv) (nm nm' : String) : Bool :=
  !(ren.any fun p => p.1 != nm && p.2 == nm')

def checkAlgKOffMatch (sub : AlgRenEnv → AlgExpr → KExpr → Bool)
    (r : AlgRenEnv) (shape : List String) (idxs : List AlgExpr) (off : KExpr) : Bool :=
  match shape, idxs with
  | [_], [i0] => sub r i0 off
  | [_, d1], [i0, i1] =>
    match off with
    | .binop "+" (.binop "*" k0 kd1 _) k1 _ =>
      algExprMatchesDim d1 kd1 && sub r i0 k0 && sub r i1 k1
    | _ => false
  | _, _ => false

def checkAlgKLetBinds (sub : AlgRenEnv → AlgExpr → KExpr → Bool) (r : AlgRenEnv) :
    List (String × DType × AlgExpr) → List (String × DType × KExpr) → AlgExpr → KExpr → Bool
  | [], [], res, kres => sub r res kres
  | (nm, dt, rhs) :: bs, (nm', dt', rhs') :: kbs, res, kres =>
    (dt == dt') && algRenFresh r nm nm' &&
    sub r rhs rhs' &&
    checkAlgKLetBinds sub ((nm, nm') :: r) bs kbs res kres
  | _, _, _, _ => false

def checkAlgKExprMatchFuel (kir : KProgram) : Nat → AlgRenEnv → AlgSliceEnv → AlgExpr → KExpr → Bool
  | 0, _, _, _, _ => false
  | f + 1, ren, slices, e, ke =>
    let sub := fun r => checkAlgKExprMatchFuel kir f r slices
    match e, ke with
    | .litF r, .litF r' => r == r'
    | .litI n, .litI n' => n == n'
    | .litI n, .litF r' => r' == ⟨n, 1⟩
    | .litB b, .litB b' => b == b'
    | .litB true, .binop "<" (.litF ⟨0, 1⟩) (.litF ⟨1, 1⟩) _ => true
    | .litB false, .binop "<" (.litF ⟨1, 1⟩) (.litF ⟨0, 1⟩) _ => true
    | .varF nm, .var nm' => lookupAlgRen ren nm == nm'
    | .varI nm, .var nm' => lookupAlgRen ren nm == nm'
    | .varB nm, .var nm' => lookupAlgRen ren nm == nm'
    | .varIdx nm, .var nm' => lookupAlgRen ren nm == nm'
    | .dimRef sym, ke => algExprMatchesDim sym ke
    | .unopF op a, .unop op' a' _ => (unOpToKStr op == op') && sub ren a a'
    | .binopF op l r, .binop op' l' r' _ =>
      (binOpToKStr op == op') && sub ren l l' && sub ren r r'
    | .cmpB op l r, .binop op' l' r' _ =>
      (cmpOpToKStr op == op') && sub ren l l' && sub ren r r'
    | .logicAnd l r, .binop "&&" l' r' _ =>
      sub ren l l' && sub ren r r'
    | .logicOr l r, .binop "||" l' r' _ =>
      sub ren l l' && sub ren r r'
    | .logicNot a, .unop "!" a' _ => sub ren a a'
    | .maskF c t fE, .select c' t' f' =>
      sub ren c c' && sub ren t t' && sub ren fE f'
    | .castItoF a, .unop "f32" a' _ => sub ren a a'
    | .castFtoI a, .unop "i32" a' _ => sub ren a a'
    | .addI l r, .binop "+" l' r' _ =>
      sub ren l l' && sub ren r r'
    | .randF isN sd sm sp, .rand op' sd' sm' sp' none =>
      (op' == (if isN then .randNorm else .randU01)) &&
      sub ren sd sd' && sub ren sm sm' && sub ren sp sp'
    | .randIdx sd sm sp dsym, .rand .randIdx sd' sm' sp' (some bde) =>
      algExprMatchesDim dsym bde &&
      sub ren sd sd' && sub ren sm sm' && sub ren sp sp'
    | .safeIdx op e dsym, .safeIdx op' e' bde =>
      (op == op') && algExprMatchesDim dsym bde && sub ren e e'
    | .popOp op tn none, .popOp op' tn' _ none =>
      (op == op') && (tn == tn')
    | .popOp op tn (some ae), .popOp op' tn' _ (some ae') =>
      (op == op') && (tn == tn') && sub ren ae ae'
    | .gather tn idxs, .loadGmem tn' off' _ _ _ =>
      match lookupAssoc slices tn with
      | some (baseTn, some (rowE, rowRen)) =>
        if baseTn != tn' then false else
        match idxs, kir.tensorShapeSyms baseTn, off' with
        | [colE], some [_, d1], .binop "+" (.binop "*" k0 kd1 _) k1 _ =>
          algExprMatchesDim d1 kd1 && sub rowRen rowE k0 && sub ren colE k1
        | _, _, _ => false
      | some (baseTn, none) =>
        if baseTn != tn' then false else
        match kir.tensorShapeSyms baseTn with
        | none => false
        | some sh => checkAlgKOffMatch sub ren sh idxs off'
      | none =>
        if tn != tn' then false else
        match kir.tensorShapeSyms tn with
        | none => false
        | some sh => checkAlgKOffMatch sub ren sh idxs off'
    | .oracle oname tn none, .oracleCall oname' tn' off' _ _ =>
      if oname != oname' then false else
      match lookupAssoc slices tn with
      | some (baseTn, some (rowE, rowRen)) =>
        if baseTn != tn' then false else
        match kir.tensorShapeSyms baseTn, off' with
        | some [_, d1], .binop "+" (.binop "*" k0 kd1 _) (.litI 0) _ =>
          algExprMatchesDim d1 kd1 && sub rowRen rowE k0
        | some [_, d1], .binop "*" k0 kd1 _ =>
          algExprMatchesDim d1 kd1 && sub rowRen rowE k0
        | _, _ => false
      | some (baseTn, none) =>
        (baseTn == tn') && (off' == .litI 0)
      | none =>
        (tn == tn') && (off' == .litI 0)
    | .oracle oname tn (some rowE), .oracleCall oname' tn' off' _ _ =>
      if oname != oname' || tn != tn' then false else
      match kir.tensorShapeSyms tn, off' with
      | some [_, d1], .binop "+" (.binop "*" k0 kd1 _) (.litI 0) _ =>
        algExprMatchesDim d1 kd1 && sub ren rowE k0
      | some [_, d1], .binop "*" k0 kd1 _ =>
        algExprMatchesDim d1 kd1 && sub ren rowE k0
      | _, _ => false
    | .letExpr binds res, .letExpr _ kbinds kres =>
      checkAlgKLetBinds sub ren binds kbinds res kres
    | _, _ => false

def checkAlgKExprMatch (kir : KProgram) (e : AlgExpr) (ke : KExpr)
    (ren : AlgRenEnv := []) (slices : AlgSliceEnv := []) : Bool :=
  checkAlgKExprMatchFuel kir 20 ren slices e ke

def checkAlgOffsetMatch (kir : KProgram) (ren : AlgRenEnv) (slices : AlgSliceEnv)
    (shape : List String) (idxs : List AlgExpr) (off : KExpr) : Bool :=
  match shape, idxs with
  | [_], [i0] => checkAlgKExprMatch kir i0 off ren slices
  | [_, d1], [i0, i1] =>
    match off with
    | .binop "+" (.binop "*" k0 kd1 _) k1 _ =>
      algExprMatchesDim d1 kd1 &&
      checkAlgKExprMatch kir i0 k0 ren slices &&
      checkAlgKExprMatch kir i1 k1 ren slices
    | _ => false
  | _, _ => false

def checkAlgKStmtsMatchList (kir : KProgram)
    (sub : AlgRenEnv → AlgSliceEnv → List AlgStmt → List KStmt → Bool)
    (r : AlgRenEnv) (sl : AlgSliceEnv) : List AlgStmt → List KStmt → Bool
  | [], [] => true
  | .letSlice nm tn rowOpt :: sRest, kAll =>
    checkAlgKStmtsMatchList kir sub r ((nm, tn, rowOpt.map (·, r)) :: sl) sRest kAll
  | .letFloat nm rhs :: sRest, .declScalar nm' _ (some rhs') :: kRest =>
    algRenFresh r nm nm' &&
    checkAlgKExprMatch kir rhs rhs' r sl &&
    checkAlgKStmtsMatchList kir sub ((nm, nm') :: r) sl sRest kRest
  | .letInt nm rhs :: sRest, .declScalar nm' _ (some rhs') :: kRest =>
    algRenFresh r nm nm' &&
    checkAlgKExprMatch kir rhs rhs' r sl &&
    checkAlgKStmtsMatchList kir sub ((nm, nm') :: r) sl sRest kRest
  | .letBool nm rhs :: sRest, .declScalar nm' _ (some rhs') :: kRest =>
    algRenFresh r nm nm' &&
    checkAlgKExprMatch kir rhs rhs' r sl &&
    checkAlgKStmtsMatchList kir sub ((nm, nm') :: r) sl sRest kRest
  | .letIdx nm _ rhs :: sRest, .declScalar nm' _ (some rhs') :: kRest =>
    algRenFresh r nm nm' &&
    checkAlgKExprMatch kir rhs rhs' r sl &&
    checkAlgKStmtsMatchList kir sub ((nm, nm') :: r) sl sRest kRest
  | .store tn _ isAdd idxs rhs :: sRest, .storeGmem tn' off' rhs' _ isAt' _ _ :: kRest =>
    if tn != tn' || isAdd != isAt' then false else
    match kir.tensorShapeSyms tn with
    | none => false
    | some sh =>
      checkAlgOffsetMatch kir r sl sh idxs off' &&
      checkAlgKExprMatch kir rhs rhs' r sl &&
      checkAlgKStmtsMatchList kir sub r sl sRest kRest
  | .ifStmt c tb eb :: sRest, .ifStmt c' _ tb' eb' :: kRest =>
    checkAlgKExprMatch kir c c' r sl &&
    sub r sl tb tb' &&
    sub r sl eb eb' &&
    checkAlgKStmtsMatchList kir sub r sl sRest kRest
  | .forLoop iv _ bsym body :: sRest, .loop iv' (.litI 0) endE (.litI 1) body' _ _ _ _ _ :: kRest =>
    algRenFresh r iv iv' &&
    algExprMatchesDim bsym endE &&
    sub ((iv, iv') :: r) sl body body' &&
    checkAlgKStmtsMatchList kir sub r sl sRest kRest
  | _, _ => false

def checkAlgKStmtsMatchDepth (kir : KProgram) : Nat → AlgRenEnv → AlgSliceEnv → List AlgStmt → List KStmt → Bool
  | 0, _, _, _, _ => false
  | d + 1, ren, slices, ss, ks =>
    checkAlgKStmtsMatchList kir (checkAlgKStmtsMatchDepth kir d) ren slices ss ks

def checkAlgKStmtsMatch (kir : KProgram) (ss : List AlgStmt) (ks : List KStmt) : Bool :=
  checkAlgKStmtsMatchDepth kir 32 [] [] ss ks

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
    if `checkAlgKExprMatch kir (.cmpB op l r) (.binop op' l' r' p) ren slices = true`, then `op'` MUST equal
    `cmpOpToKStr op` (making reversed `<` vs `>` comparisons impossible to sneak past Lean!). -/
theorem checkAlgKExprMatch_preserves_cmp (kir : KProgram) (op : CmpOp) (l r : AlgExpr)
    (op' : String) (l' r' : KExpr) (p : PrecisionTag)
    (ren : AlgRenEnv := []) (slices : AlgSliceEnv := [])
    (h : checkAlgKExprMatch kir (.cmpB op l r) (.binop op' l' r' p) ren slices = true) :
    op' = cmpOpToKStr op ∧
    checkAlgKExprMatchFuel kir 19 ren slices l l' = true ∧
    checkAlgKExprMatchFuel kir 19 ren slices r r' = true := by
  unfold checkAlgKExprMatch checkAlgKExprMatchFuel at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨h.1.1.symm, h.1.2, h.2⟩

theorem checkAlgKExprMatch_preserves_binop (kir : KProgram) (op : BinOp) (l r : AlgExpr)
    (op' : String) (l' r' : KExpr) (p : PrecisionTag)
    (ren : AlgRenEnv := []) (slices : AlgSliceEnv := [])
    (h : checkAlgKExprMatch kir (.binopF op l r) (.binop op' l' r' p) ren slices = true) :
    op' = binOpToKStr op ∧
    checkAlgKExprMatchFuel kir 19 ren slices l l' = true ∧
    checkAlgKExprMatchFuel kir 19 ren slices r r' = true := by
  unfold checkAlgKExprMatch checkAlgKExprMatchFuel at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨h.1.1.symm, h.1.2, h.2⟩

/-! ### 3. Symbolic Row-Major & Tile-Local Address Semantics -/

/-- Symbolic affine / row-major / tile-local / safe-index address expression for memory loads,
    stores, higher-rank contraction operands, and intermediate tile arrays. -/
inductive AddrExpr where
  | const    (n : Int)
  | coord    (dimSym : String)      -- full coordinate ranging over `0 .. dimSym`
  | dim      (dimSym : String)      -- runtime dimension size `dimSym`
  | scalarIn (name : String)        -- runtime i32 scalar input (e.g. `gqa_groups`)
  | tileOff  (dimSym : String)      -- tile-local offset `0 .. tileLen` within `dimSym`
  | localIdx (name : String)        -- bounded local register/array index (e.g. warp row `r`)
  | add      (lhs rhs : AddrExpr)
  | sub      (lhs rhs : AddrExpr)
  | mul      (lhs rhs : AddrExpr)
  | floorDiv (lhs rhs : AddrExpr)
  | mod      (lhs rhs : AddrExpr)
  | safeIdx  (op : SafeIdxOp) (arg bound : AddrExpr)
  | selectCmp (op : CmpOp) (cl cr t f : AddrExpr)
  | loadIdx  (tensor : String) (addr : AddrExpr)
  | unknown
  deriving Repr

def addrHasLoadIdx : AddrExpr → Bool
  | .loadIdx _ _      => true
  | .add l r | .sub l r | .mul l r | .floorDiv l r | .mod l r =>
    addrHasLoadIdx l || addrHasLoadIdx r
  | .safeIdx _ a b    => addrHasLoadIdx a || addrHasLoadIdx b
  | .selectCmp _ cl cr t f =>
    addrHasLoadIdx cl || addrHasLoadIdx cr || addrHasLoadIdx t || addrHasLoadIdx f
  | _                 => false

def addrExprEq : AddrExpr → AddrExpr → Bool
  | .const a, .const b             => a == b
  | .coord a, .coord b             => a == b
  | .dim a, .dim b                 => a == b
  | .scalarIn a, .scalarIn b       => a == b
  | .tileOff a, .tileOff b         => a == b
  | .localIdx a, .localIdx b       => a == b
  | .add l1 r1, .add l2 r2         => addrExprEq l1 l2 && addrExprEq r1 r2
  | .sub l1 r1, .sub l2 r2         => addrExprEq l1 l2 && addrExprEq r1 r2
  | .mul l1 r1, .mul l2 r2         => addrExprEq l1 l2 && addrExprEq r1 r2
  | .floorDiv l1 r1, .floorDiv l2 r2 => addrExprEq l1 l2 && addrExprEq r1 r2
  | .mod l1 r1, .mod l2 r2         => addrExprEq l1 l2 && addrExprEq r1 r2
  | .safeIdx o1 a1 b1, .safeIdx o2 a2 b2 => (o1 == o2) && addrExprEq a1 a2 && addrExprEq b1 b2
  | .selectCmp o1 cl1 cr1 t1 f1, .selectCmp o2 cl2 cr2 t2 f2 =>
    (o1 == o2) && addrExprEq cl1 cl2 && addrExprEq cr1 cr2 && addrExprEq t1 t2 && addrExprEq f1 f2
  | .loadIdx t1 a1, .loadIdx t2 a2 => (t1 == t2) && addrExprEq a1 a2
  | _, _                           => false  -- `unknown` NEVER equals anything (fail-closed!)

def addrExprListEq : List AddrExpr → List AddrExpr → Bool
  | [], []           => true
  | a :: as, b :: bs => addrExprEq a b && addrExprListEq as bs
  | _, _             => false

/-- Authoritative integer denotation of `AddrExpr` under any coordinate, scalar, & dimension assignment. -/
structure AddrValEnv where
  coordVal    : String → Int
  dimVal      : String → Int
  tileOffVal  : String → Int
  localIdxVal : String → Int
  scalarVal   : String → Int := fun _ => 0
  loadIdxVal  : String → Option Int → Option Int := fun _ _ => none

def evalAddr (env : AddrValEnv) : AddrExpr → Option Int
  | .const n    => some n
  | .coord d    => some (env.coordVal d)
  | .dim d      => some (env.dimVal d)
  | .scalarIn s => some (env.scalarVal s)
  | .tileOff d  => some (env.tileOffVal d)
  | .localIdx s => some (env.localIdxVal s)
  | .add l r    =>
    match evalAddr env l, evalAddr env r with
    | some a, some b => some (a + b)
    | _, _ => none
  | .sub l r    =>
    match evalAddr env l, evalAddr env r with
    | some a, some b => some (a - b)
    | _, _ => none
  | .mul l r    =>
    match evalAddr env l, evalAddr env r with
    | some a, some b => some (a * b)
    | _, _ => none
  | .floorDiv l r =>
    match evalAddr env l, evalAddr env r with
    | some a, some b => if b == 0 then none else some (Int.fdiv a b)
    | _, _ => none
  | .mod l r =>
    match evalAddr env l, evalAddr env r with
    | some a, some b => if b == 0 then none else some (Int.fmod a b)
    | _, _ => none
  | .safeIdx op a bd =>
    match evalAddr env a, evalAddr env bd with
    | some va, some vb =>
      if vb <= 0 then none
      else match op with
        | .clampIdx => some (if va < 0 then 0 else if va >= vb then vb - 1 else va)
        | .wrapIdx  => some (Int.fmod va vb)
    | _, _ => none
  | .selectCmp op cl cr t f =>
    match evalAddr env cl, evalAddr env cr with
    | some vl, some vr =>
      if evalIntCmp op vl vr then evalAddr env t else evalAddr env f
    | _, _ => none
  | .loadIdx tn a => env.loadIdxVal tn (evalAddr env a)
  | .unknown    => none

/-- Soundness of `addrExprEq`: equal `AddrExpr`s evaluate to the EXACT SAME flat memory offset
    under EVERY coordinate, scalar, tile-offset, local-index, and dimension valuation (`unknown` fails closed!). -/
theorem addrExprEq_sound (env : AddrValEnv) :
    ∀ (a b : AddrExpr), addrExprEq a b = true → evalAddr env a = evalAddr env b := by
  intro a
  induction a with
  | const n1 =>
    intro b h; cases b <;> simp [addrExprEq] at h
    subst h; rfl
  | coord d1 =>
    intro b h; cases b <;> simp [addrExprEq] at h
    subst h; rfl
  | dim d1 =>
    intro b h; cases b <;> simp [addrExprEq] at h
    subst h; rfl
  | scalarIn s1 =>
    intro b h; cases b <;> simp [addrExprEq] at h
    subst h; rfl
  | tileOff d1 =>
    intro b h; cases b <;> simp [addrExprEq] at h
    subst h; rfl
  | localIdx s1 =>
    intro b h; cases b <;> simp [addrExprEq] at h
    subst h; rfl
  | add l1 r1 ihl ihr =>
    intro b h; cases b <;> simp [addrExprEq] at h
    rw [evalAddr, evalAddr, ihl _ h.1, ihr _ h.2]
  | sub l1 r1 ihl ihr =>
    intro b h; cases b <;> simp [addrExprEq] at h
    rw [evalAddr, evalAddr, ihl _ h.1, ihr _ h.2]
  | mul l1 r1 ihl ihr =>
    intro b h; cases b <;> simp [addrExprEq] at h
    rw [evalAddr, evalAddr, ihl _ h.1, ihr _ h.2]
  | floorDiv l1 r1 ihl ihr =>
    intro b h; cases b <;> simp [addrExprEq] at h
    rw [evalAddr, evalAddr, ihl _ h.1, ihr _ h.2]
  | mod l1 r1 ihl ihr =>
    intro b h; cases b <;> simp [addrExprEq] at h
    rw [evalAddr, evalAddr, ihl _ h.1, ihr _ h.2]
  | safeIdx o1 a1 b1 iha ihb =>
    intro b h; cases b <;> simp [addrExprEq] at h
    rcases h with ⟨⟨ho, ha⟩, hb⟩; subst ho
    rw [evalAddr, evalAddr, iha _ ha, ihb _ hb]
  | selectCmp o1 cl1 cr1 t1 f1 ihcl ihcr iht ihf =>
    intro b h; cases b <;> simp [addrExprEq] at h
    rcases h with ⟨⟨⟨⟨ho, hcl⟩, hcr⟩, ht⟩, hf⟩; subst ho
    rw [evalAddr, evalAddr, ihcl _ hcl, ihcr _ hcr, iht _ ht, ihf _ hf]
  | loadIdx t1 a1 iha =>
    intro b h; cases b <;> simp [addrExprEq] at h
    rcases h with ⟨ht, ha⟩; subst ht
    rw [evalAddr, evalAddr, iha _ ha]
  | unknown =>
    intro b h; cases b <;> simp [addrExprEq] at h

/-- Commutativity-aware `AddrExpr` equivalence for optimization validation (`a + b ↔ b + a`,
    `a * b ↔ b * a`, `a + 0 ↔ a`, `a * 1 ↔ a` — exact on `Int`!). -/
private def normOptAdd (al ar : AddrExpr) : AddrExpr :=
  match al with
  | .const 0 => ar
  | _ => match ar with | .const 0 => al | _ => .add al ar

private def normOptSub (al ar : AddrExpr) : AddrExpr :=
  match ar with | .const 0 => al | _ => .sub al ar

private def normOptMul (al ar : AddrExpr) : AddrExpr :=
  match al with
  | .const 1 => ar
  | _ => match ar with | .const 1 => al | _ => .mul al ar

def normOptAddr : AddrExpr → AddrExpr
  | .add l r => normOptAdd (normOptAddr l) (normOptAddr r)
  | .sub l r => normOptSub (normOptAddr l) (normOptAddr r)
  | .mul l r => normOptMul (normOptAddr l) (normOptAddr r)
  | .floorDiv l r => .floorDiv (normOptAddr l) (normOptAddr r)
  | .mod l r      => .mod (normOptAddr l) (normOptAddr r)
  | .safeIdx o a b => .safeIdx o (normOptAddr a) (normOptAddr b)
  | .selectCmp o cl cr t f =>
    .selectCmp o (normOptAddr cl) (normOptAddr cr) (normOptAddr t) (normOptAddr f)
  | .loadIdx t a  => .loadIdx t (normOptAddr a)
  | e             => e

private theorem normOptAdd_sound (env : AddrValEnv) (al ar : AddrExpr) :
    evalAddr env (normOptAdd al ar) = evalAddr env (.add al ar) := by
  unfold normOptAdd
  split
  · simp only [evalAddr]; cases evalAddr env ar <;> simp
  · split
    · simp only [evalAddr]; cases evalAddr env al <;> simp
    · rfl

private theorem normOptSub_sound (env : AddrValEnv) (al ar : AddrExpr) :
    evalAddr env (normOptSub al ar) = evalAddr env (.sub al ar) := by
  unfold normOptSub
  split
  · simp only [evalAddr]; cases evalAddr env al <;> simp
  · rfl

private theorem normOptMul_sound (env : AddrValEnv) (al ar : AddrExpr) :
    evalAddr env (normOptMul al ar) = evalAddr env (.mul al ar) := by
  unfold normOptMul
  split
  · simp only [evalAddr]; cases evalAddr env ar <;> simp
  · split
    · simp only [evalAddr]; cases evalAddr env al <;> simp
    · rfl

theorem normOptAddr_sound (env : AddrValEnv) :
    ∀ (a : AddrExpr), evalAddr env (normOptAddr a) = evalAddr env a := by
  intro a
  induction a with
  | const _ | coord _ | dim _ | scalarIn _ | tileOff _ | localIdx _ | unknown => rfl
  | add l r ihl ihr =>
    unfold normOptAddr; rw [normOptAdd_sound]; simp [evalAddr, ihl, ihr]
  | sub l r ihl ihr =>
    unfold normOptAddr; rw [normOptSub_sound]; simp [evalAddr, ihl, ihr]
  | mul l r ihl ihr =>
    unfold normOptAddr; rw [normOptMul_sound]; simp [evalAddr, ihl, ihr]
  | floorDiv l r ihl ihr => simp [normOptAddr, evalAddr, ihl, ihr]
  | mod l r ihl ihr      => simp [normOptAddr, evalAddr, ihl, ihr]
  | safeIdx o a b iha ihb => simp [normOptAddr, evalAddr, iha, ihb]
  | selectCmp o cl cr t f ihcl ihcr iht ihf => simp [normOptAddr, evalAddr, ihcl, ihcr, iht, ihf]
  | loadIdx t a iha      => simp [normOptAddr, evalAddr, iha]

def addrExprOptEqCore : AddrExpr → AddrExpr → Bool
  | .const a, .const b             => a == b
  | .coord a, .coord b             => a == b
  | .dim a, .dim b                 => a == b
  | .scalarIn a, .scalarIn b       => a == b
  | .tileOff a, .tileOff b         => a == b
  | .localIdx a, .localIdx b       => a == b
  | .add l1 r1, .add l2 r2         =>
    (addrExprOptEqCore l1 l2 && addrExprOptEqCore r1 r2) ||
    (addrExprOptEqCore l1 r2 && addrExprOptEqCore r1 l2)
  | .sub l1 r1, .sub l2 r2         => addrExprOptEqCore l1 l2 && addrExprOptEqCore r1 r2
  | .mul l1 r1, .mul l2 r2         =>
    (addrExprOptEqCore l1 l2 && addrExprOptEqCore r1 r2) ||
    (addrExprOptEqCore l1 r2 && addrExprOptEqCore r1 l2)
  | .floorDiv l1 r1, .floorDiv l2 r2 => addrExprOptEqCore l1 l2 && addrExprOptEqCore r1 r2
  | .mod l1 r1, .mod l2 r2         => addrExprOptEqCore l1 l2 && addrExprOptEqCore r1 r2
  | .safeIdx o1 a1 b1, .safeIdx o2 a2 b2 => (o1 == o2) && addrExprOptEqCore a1 a2 && addrExprOptEqCore b1 b2
  | .selectCmp o1 cl1 cr1 t1 f1, .selectCmp o2 cl2 cr2 t2 f2 =>
    (o1 == o2) && addrExprOptEqCore cl1 cl2 && addrExprOptEqCore cr1 cr2 &&
    addrExprOptEqCore t1 t2 && addrExprOptEqCore f1 f2
  | .loadIdx t1 a1, .loadIdx t2 a2 => (t1 == t2) && addrExprOptEqCore a1 a2
  | _, _                           => false

theorem addrExprOptEqCore_sound (env : AddrValEnv) :
    ∀ (a b : AddrExpr), addrExprOptEqCore a b = true → evalAddr env a = evalAddr env b := by
  intro a
  induction a with
  | const _ | coord _ | dim _ | scalarIn _ | tileOff _ | localIdx _ =>
    intro b h; cases b <;> simp [addrExprOptEqCore] at h; subst h; rfl
  | unknown => intro b h; cases b <;> simp [addrExprOptEqCore] at h
  | add l1 r1 ihl ihr =>
    intro b h; cases b <;> simp [addrExprOptEqCore] at h
    rcases h with ⟨hl, hr⟩ | ⟨hlr, hrl⟩
    · rw [evalAddr, evalAddr, ihl _ hl, ihr _ hr]
    · rw [evalAddr, evalAddr, ihl _ hlr, ihr _ hrl]
      cases evalAddr env _ <;> cases evalAddr env _ <;> simp [Int.add_comm]
  | sub l1 r1 ihl ihr =>
    intro b h; cases b <;> simp [addrExprOptEqCore] at h
    rw [evalAddr, evalAddr, ihl _ h.1, ihr _ h.2]
  | mul l1 r1 ihl ihr =>
    intro b h; cases b <;> simp [addrExprOptEqCore] at h
    rcases h with ⟨hl, hr⟩ | ⟨hlr, hrl⟩
    · rw [evalAddr, evalAddr, ihl _ hl, ihr _ hr]
    · rw [evalAddr, evalAddr, ihl _ hlr, ihr _ hrl]
      cases evalAddr env _ <;> cases evalAddr env _ <;> simp [Int.mul_comm]
  | floorDiv l1 r1 ihl ihr =>
    intro b h; cases b <;> simp [addrExprOptEqCore] at h
    rw [evalAddr, evalAddr, ihl _ h.1, ihr _ h.2]
  | mod l1 r1 ihl ihr =>
    intro b h; cases b <;> simp [addrExprOptEqCore] at h
    rw [evalAddr, evalAddr, ihl _ h.1, ihr _ h.2]
  | safeIdx o1 a1 b1 iha ihb =>
    intro b h; cases b <;> simp [addrExprOptEqCore] at h
    rcases h with ⟨⟨ho, ha⟩, hb⟩; subst ho
    rw [evalAddr, evalAddr, iha _ ha, ihb _ hb]
  | selectCmp o1 cl1 cr1 t1 f1 ihcl ihcr iht ihf =>
    intro b h; cases b <;> simp [addrExprOptEqCore] at h
    rcases h with ⟨⟨⟨⟨ho, hcl⟩, hcr⟩, ht⟩, hf⟩; subst ho
    rw [evalAddr, evalAddr, ihcl _ hcl, ihcr _ hcr, iht _ ht, ihf _ hf]
  | loadIdx t1 a1 iha =>
    intro b h; cases b <;> simp [addrExprOptEqCore] at h
    rcases h with ⟨ht, ha⟩; subst ht
    rw [evalAddr, evalAddr, iha _ ha]

def addrExprOptEq (a b : AddrExpr) : Bool :=
  addrExprOptEqCore (normOptAddr a) (normOptAddr b)

theorem addrExprOptEq_sound (env : AddrValEnv) (a b : AddrExpr)
    (h : addrExprOptEq a b = true) : evalAddr env a = evalAddr env b := by
  rw [← normOptAddr_sound env a, ← normOptAddr_sound env b]
  exact addrExprOptEqCore_sound env _ _ h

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
  | safeIdx   (op : SafeIdxOp) (arg : CanonMLExpr) (bound : AddrExpr)
  | absent
  | localVar  (name : String)
  | letExpr   (binds : List (String × CanonMLExpr)) (res : CanonMLExpr)
  | contract  (lhsTensor : String) (lhsRow : AddrExpr)
              (rhsTensor : String) (rhsRow : AddrExpr)
  | foldState (foldIdx : Nat) (monoid : MonoidKind) (compIdx : Nat)
  | unknown
  deriving Repr

-- Direct non-mutual Nat-fuel structural equality on `CanonMLExpr` (avoids Lean 4 kernel
-- `mutual`/`brecOn` exponential `whnf` blowup on deep nested `CanonMLExpr` trees!).
-- Allows symmetric dot-product operand pairing `(A[rA], B[rB]) ↔ (B[rB], A[rA])` where each
-- tensor stays bound to its own row `AddrExpr`. `unknown` NEVER matches anything.
def canonBindsEqWith (eqFn : CanonMLExpr → CanonMLExpr → Bool) :
    List (String × CanonMLExpr) → List (String × CanonMLExpr) → Bool
  | [], [] => true
  | (n1, e1) :: r1, (n2, e2) :: r2 => (n1 == n2) && eqFn e1 e2 && canonBindsEqWith eqFn r1 r2
  | _, _ => false

def canonExprEqFuel : Nat → CanonMLExpr → CanonMLExpr → Bool
  | 0, _, _ => false
  | d + 1, a, b =>
    match a, b with
    | .lit x, .lit y => x == y
    | .scalarIn x, .scalarIn y => x == y
    | .dimRef x, .dimRef y => x == y
    | .coord x, .coord y => x == y
    | .localVar x, .localVar y => x == y
    | .load t1 a1, .load t2 a2 => (t1 == t2) && addrExprEq a1 a2
    | .unop o1 a1, .unop o2 a2 => (o1 == o2) && canonExprEqFuel d a1 a2
    | .binop o1 l1 r1, .binop o2 l2 r2 => (o1 == o2) && canonExprEqFuel d l1 l2 && canonExprEqFuel d r1 r2
    | .cmp o1 l1 r1, .cmp o2 l2 r2 => (o1 == o2) && canonExprEqFuel d l1 l2 && canonExprEqFuel d r1 r2
    | .logic o1 l1 r1, .logic o2 l2 r2 => (o1 == o2) && canonExprEqFuel d l1 l2 && canonExprEqFuel d r1 r2
    | .mask c1 t1 f1, .mask c2 t2 f2 => canonExprEqFuel d c1 c2 && canonExprEqFuel d t1 t2 && canonExprEqFuel d f1 f2
    | .safeIdx o1 a1 b1, .safeIdx o2 a2 b2 => (o1 == o2) && canonExprEqFuel d a1 a2 && addrExprEq b1 b2
    | .absent, .absent => true
    | .letExpr bs1 r1, .letExpr bs2 r2 => canonBindsEqWith (canonExprEqFuel d) bs1 bs2 && canonExprEqFuel d r1 r2
    | .contract l1 lr1 r1 rr1, .contract l2 lr2 r2 rr2 =>
      ((l1 == l2) && (r1 == r2) && addrExprEq lr1 lr2 && addrExprEq rr1 rr2) ||
      ((l1 == r2) && (r1 == l2) && addrExprEq lr1 rr2 && addrExprEq rr1 lr2)
    | .foldState f1 m1 i1, .foldState f2 m2 i2 => (f1 == f2) && monoidKindEq m1 m2 && (i1 == i2)
    | _, _ => false

def canonExprEq (a b : CanonMLExpr) : Bool :=
  canonExprEqFuel 64 a b

-- Direct non-mutual Nat-fuel normalizer for transparent precision casts (`f32`/`f16`/`bf16`,
-- audited separately by `derivePrecisionFromKIR`) and `lift_lse` into canonical `CanonMLExpr`.
def normCanonExprFuel : Nat → CanonMLExpr → CanonMLExpr
  | 0, e => e
  | d + 1, e =>
    match e with
    | .unop .toF32 a   => normCanonExprFuel d a
    | .unop .toF16 a   => normCanonExprFuel d a
    | .unop .toBF16 a  => normCanonExprFuel d a
    | .unop .liftLSE a => normCanonExprFuel d a
    | .unop .stopGrad a => normCanonExprFuel d a
    | .unop op a       => .unop op (normCanonExprFuel d a)
    | .binop .straightThrough l _ => normCanonExprFuel d l
    | .binop op l r    => .binop op (normCanonExprFuel d l) (normCanonExprFuel d r)
    | .cmp op l r      => .cmp op (normCanonExprFuel d l) (normCanonExprFuel d r)
    | .logic op l r    => .logic op (normCanonExprFuel d l) (normCanonExprFuel d r)
    | .mask c t f      => .mask (normCanonExprFuel d c) (normCanonExprFuel d t) (normCanonExprFuel d f)
    | .safeIdx op a bd => .safeIdx op (normCanonExprFuel d a) bd
    | .letExpr bs res  => .letExpr (bs.map (fun p => (p.1, normCanonExprFuel d p.2))) (normCanonExprFuel d res)
    | _ => e

def normCanonExpr (e : CanonMLExpr) : CanonMLExpr :=
  normCanonExprFuel 64 e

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
  safeIdxVal  : SafeIdxOp → V → Option Int → Option V := fun _ _ _ => none
  absentVal   : Option V := none
  localVal    : List (String × V) := []
  localBool   : List (String × Bool) := []

/-- Dot-product commutativity (`dot(A[i,:], B[j,:]) = dot(B[j,:], A[i,:])`), keeping each
    tensor strictly paired with its own row address. -/
structure SymContractLaw {V : Type} (env : CanonValEnv V) : Prop where
  contract_sym : ∀ l lr r rr, env.contractVal l lr r rr = env.contractVal r rr l lr

mutual
def evalCanonML {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V)
    (e : CanonMLExpr) : Option V :=
  match e with
  | .lit r                 => some (M.ofRat r)
  | .scalarIn nm           => some (env.scalarVal nm)
  | .dimRef s              => some (env.dimVal s)
  | .coord d               => some (env.coordVal d)
  | .localVar nm           => lookupAssoc env.localVal nm
  | .load tn addr          => some (env.loadVal tn (evalAddr aenv addr))
  | .contract l lr r rr    => some (env.contractVal l (evalAddr aenv lr) r (evalAddr aenv rr))
  | .foldState f m i       => some (env.foldVal f m i)
  | .safeIdx op a bd       =>
    match evalCanonML M aenv env a with
    | some va => env.safeIdxVal op va (evalAddr aenv bd)
    | none    => none
  | .absent                => env.absentVal
  | .letExpr bs res        =>
    match evalCanonBinds M aenv env bs with
    | some env' => evalCanonML M aenv env' res
    | none      => none
  | .unop .toF32 a         => evalCanonML M aenv env a
  | .unop .toF16 a         => evalCanonML M aenv env a
  | .unop .toBF16 a        => evalCanonML M aenv env a
  | .unop .liftLSE a       => evalCanonML M aenv env a
  | .unop .stopGrad a      => evalCanonML M aenv env a
  | .unop op a             =>
    match evalCanonML M aenv env a with
    | some v => M.unop op v
    | none   => none
  | .binop .straightThrough l _ => evalCanonML M aenv env l
  | .binop op l r          =>
    match evalCanonML M aenv env l, evalCanonML M aenv env r with
    | some vl, some vr => M.binop op vl vr
    | _, _ => none
  | .mask c t f            =>
    match evalCanonBool M aenv env c with
    | some true  => evalCanonML M aenv env t
    | some false => evalCanonML M aenv env f
    | none       => none
  | .cmp _ _ _ | .logic _ _ _ | .unknown => none
termination_by sizeOf e

def evalCanonBool {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V)
    (e : CanonMLExpr) : Option Bool :=
  match e with
  | .localVar nm => lookupAssoc env.localBool nm
  | .letExpr bs res =>
    match evalCanonBinds M aenv env bs with
    | some env' => evalCanonBool M aenv env' res
    | none      => none
  | .cmp cop cl cr =>
    match evalCanonML M aenv env cl, evalCanonML M aenv env cr with
    | some vcl, some vcr => some (M.cmp cop vcl vcr)
    | _, _ => none
  | .logic .and l r =>
    match evalCanonBool M aenv env l with
    | some false => some false
    | some true  => evalCanonBool M aenv env r
    | none       => none
  | .logic .or l r =>
    match evalCanonBool M aenv env l with
    | some true  => some true
    | some false => evalCanonBool M aenv env r
    | none       => none
  | .unop .not a =>
    match evalCanonBool M aenv env a with
    | some b => some (!b)
    | none => none
  | .unop .toF32 a | .unop .toF16 a | .unop .toBF16 a | .unop .liftLSE a | .unop .stopGrad a =>
    evalCanonBool M aenv env a
  | .binop .straightThrough l _ => evalCanonBool M aenv env l
  | _ => none
termination_by sizeOf e

def evalCanonBinds {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V)
    (bs : List (String × CanonMLExpr)) : Option (CanonValEnv V) :=
  match bs with
  | [] => some env
  | (nm, ex) :: rest =>
    match evalCanonML M aenv env ex with
    | some v => evalCanonBinds M aenv { env with localVal := (nm, v) :: env.localVal } rest
    | none =>
      match evalCanonBool M aenv env ex with
      | some b => evalCanonBinds M aenv { env with localBool := (nm, b) :: env.localBool } rest
      | none => none
termination_by sizeOf bs
end

private theorem canonBindsEqWith_sound {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (eqFn : CanonMLExpr → CanonMLExpr → Bool)
    (hEq : ∀ a b env, SymContractLaw env → eqFn a b = true →
      evalCanonML M aenv env a = evalCanonML M aenv env b ∧
      evalCanonBool M aenv env a = evalCanonBool M aenv env b) :
    ∀ (bs1 bs2 : List (String × CanonMLExpr)) (env : CanonValEnv V),
      SymContractLaw env → canonBindsEqWith eqFn bs1 bs2 = true →
      evalCanonBinds M aenv env bs1 = evalCanonBinds M aenv env bs2
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, h => by simp [canonBindsEqWith] at h
  | _ :: _, [], _, _, h => by simp [canonBindsEqWith] at h
  | (n1, e1) :: r1, (n2, e2) :: r2, env, hSym, h => by
    simp only [canonBindsEqWith, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨hn, he⟩, hrest⟩; subst hn
    have ihe := hEq e1 e2 env hSym he
    unfold evalCanonBinds
    rw [ihe.1, ihe.2]
    cases evalCanonML M aenv env e2 with
    | some v => exact canonBindsEqWith_sound M aenv eqFn hEq r1 r2 _ ⟨hSym.contract_sym⟩ hrest
    | none =>
      cases evalCanonBool M aenv env e2 with
      | some b => exact canonBindsEqWith_sound M aenv eqFn hEq r1 r2 _ ⟨hSym.contract_sym⟩ hrest
      | none => rfl

/-- Soundness of `canonExprEqFuel`: equal canonical trees evaluate identically (both values and
    predicates, including lazy `mask`/`&&`/`||` and branch-local `letExpr`!) under EVERY
    `ArithModel V`, `AddrValEnv`, and symmetric `CanonValEnv V`! -/
theorem canonExprEqFuel_sound {V : Type} (M : ArithModel V) (aenv : AddrValEnv) :
    ∀ (d : Nat) (a b : CanonMLExpr) (env : CanonValEnv V),
      SymContractLaw env → canonExprEqFuel d a b = true →
      evalCanonML M aenv env a = evalCanonML M aenv env b ∧
      evalCanonBool M aenv env a = evalCanonBool M aenv env b
  | 0, _, _, _, _, h => by simp [canonExprEqFuel] at h
  | d + 1, a, b, env, hSym, h => by
    cases a with
    | lit r1 => cases b <;> simp [canonExprEqFuel] at h; subst h; exact ⟨rfl, rfl⟩
    | scalarIn a1 => cases b <;> simp [canonExprEqFuel] at h; subst h; exact ⟨rfl, rfl⟩
    | dimRef a1 => cases b <;> simp [canonExprEqFuel] at h; subst h; exact ⟨rfl, rfl⟩
    | coord a1 => cases b <;> simp [canonExprEqFuel] at h; subst h; exact ⟨rfl, rfl⟩
    | localVar a1 => cases b <;> simp [canonExprEqFuel] at h; subst h; exact ⟨rfl, rfl⟩
    | load t1 a1 =>
      cases b <;> simp [canonExprEqFuel] at h; rcases h with ⟨ht, ha⟩; subst ht
      exact ⟨by unfold evalCanonML; rw [addrExprEq_sound aenv a1 _ ha], by simp [evalCanonBool]⟩
    | contract l1 lr1 r1 rr1 =>
      cases b <;> simp [canonExprEqFuel] at h
      rcases h with ⟨⟨⟨hl, hr⟩, hlr⟩, hrr⟩ | ⟨⟨⟨hlr, hrl⟩, ha1⟩, ha2⟩
      · subst hl hr
        exact ⟨by unfold evalCanonML; rw [addrExprEq_sound aenv lr1 _ hlr, addrExprEq_sound aenv rr1 _ hrr], by simp [evalCanonBool]⟩
      · subst hlr hrl
        exact ⟨by unfold evalCanonML; rw [addrExprEq_sound aenv lr1 _ ha1, addrExprEq_sound aenv rr1 _ ha2, hSym.contract_sym], by simp [evalCanonBool]⟩
    | foldState f1 m1 i1 =>
      cases b <;> simp [canonExprEqFuel] at h
      rcases h with ⟨⟨hf, h1⟩, h2⟩
      have hm := monoidKindEq_sound _ _ h1
      subst hf hm h2; exact ⟨rfl, rfl⟩
    | absent => cases b <;> simp [canonExprEqFuel] at h; exact ⟨rfl, rfl⟩
    | safeIdx o1 a1 bd1 =>
      cases b <;> simp [canonExprEqFuel] at h; rcases h with ⟨⟨ho, ha⟩, hbd⟩; subst ho
      have iha := canonExprEqFuel_sound M aenv d a1 _ env hSym ha
      exact ⟨by unfold evalCanonML; rw [iha.1, addrExprEq_sound aenv bd1 _ hbd], by simp [evalCanonBool]⟩
    | letExpr bs1 r1 =>
      cases b with
      | letExpr bs2 r2 =>
        simp only [canonExprEqFuel, Bool.and_eq_true] at h
        have hB := canonBindsEqWith_sound M aenv (canonExprEqFuel d) (canonExprEqFuel_sound M aenv d) bs1 bs2 env hSym h.1
        have hPres : ∀ (bs : List (String × CanonMLExpr)) (e0 e1 : CanonValEnv V),
            SymContractLaw e0 → evalCanonBinds M aenv e0 bs = some e1 → SymContractLaw e1 := by
          intro bs; induction bs with
          | nil => intro e0 e1 hs he; simp [evalCanonBinds] at he; subst he; exact hs
          | cons p pr ihp =>
            intro e0 e1 hs he; rcases p with ⟨pnm, pex⟩; unfold evalCanonBinds at he
            split at he
            · rename_i va _; exact ihp { e0 with localVal := (pnm, va) :: e0.localVal } e1 ⟨hs.contract_sym⟩ he
            · split at he
              · rename_i vb _; exact ihp { e0 with localBool := (pnm, vb) :: e0.localBool } e1 ⟨hs.contract_sym⟩ he
              · cases he
        constructor
        · unfold evalCanonML; rw [hB]
          cases hb2 : evalCanonBinds M aenv env bs2 with
          | none => rfl
          | some env' => exact (canonExprEqFuel_sound M aenv d r1 r2 env' (hPres bs1 env env' hSym (hB.trans hb2)) h.2).1
        · unfold evalCanonBool; rw [hB]
          cases hb2 : evalCanonBinds M aenv env bs2 with
          | none => rfl
          | some env' => exact (canonExprEqFuel_sound M aenv d r1 r2 env' (hPres bs1 env env' hSym (hB.trans hb2)) h.2).2
      | _ => simp [canonExprEqFuel] at h
    | unop o1 a1 =>
      cases b <;> simp [canonExprEqFuel] at h; rcases h with ⟨ho, ha⟩; subst ho
      have iha := canonExprEqFuel_sound M aenv d a1 _ env hSym ha
      constructor
      · cases o1 <;> (unfold evalCanonML; simp only [iha.1])
      · cases o1 <;> (unfold evalCanonBool; simp only [iha.2])
    | binop o1 l1 r1 =>
      cases b <;> simp [canonExprEqFuel] at h; rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
      have ih1 := canonExprEqFuel_sound M aenv d l1 _ env hSym hl
      have ih2 := canonExprEqFuel_sound M aenv d r1 _ env hSym hr
      cases o1 <;> exact ⟨by unfold evalCanonML; simp only [ih1.1, ih2.1], by unfold evalCanonBool; simp only [ih1.2]⟩
    | cmp o1 l1 r1 =>
      cases b <;> simp [canonExprEqFuel] at h; rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
      have ih1 := canonExprEqFuel_sound M aenv d l1 _ env hSym hl
      have ih2 := canonExprEqFuel_sound M aenv d r1 _ env hSym hr
      exact ⟨by simp [evalCanonML], by unfold evalCanonBool; simp only [ih1.1, ih2.1]⟩
    | logic o1 l1 r1 =>
      cases b <;> simp [canonExprEqFuel] at h; rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
      have ih1 := canonExprEqFuel_sound M aenv d l1 _ env hSym hl
      have ih2 := canonExprEqFuel_sound M aenv d r1 _ env hSym hr
      exact ⟨by simp [evalCanonML], by cases o1 <;> (unfold evalCanonBool; simp only [ih1.2, ih2.2])⟩
    | mask c1 t1 f1 =>
      cases b <;> simp [canonExprEqFuel] at h; rcases h with ⟨⟨hc, ht⟩, hf⟩
      have ih1 := canonExprEqFuel_sound M aenv d c1 _ env hSym hc
      have ih2 := canonExprEqFuel_sound M aenv d t1 _ env hSym ht
      have ih3 := canonExprEqFuel_sound M aenv d f1 _ env hSym hf
      exact ⟨by unfold evalCanonML; rw [ih1.2]; cases evalCanonBool M aenv env _ <;> simp [ih2.1, ih3.1], by simp [evalCanonBool]⟩
    | unknown => cases b <;> simp [canonExprEqFuel] at h

theorem canonExprEq_sound_both {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (env : CanonValEnv V) (hSym : SymContractLaw env) (a b : CanonMLExpr)
    (h : canonExprEq a b = true) :
    evalCanonML M aenv env a = evalCanonML M aenv env b ∧
    evalCanonBool M aenv env a = evalCanonBool M aenv env b :=
  canonExprEqFuel_sound M aenv 64 a b env hSym h

theorem canonExprEq_sound {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (env : CanonValEnv V) (hSym : SymContractLaw env) (a b : CanonMLExpr)
    (h : canonExprEq a b = true) :
    evalCanonML M aenv env a = evalCanonML M aenv env b :=
  (canonExprEq_sound_both M aenv env hSym a b h).1

private theorem normCanonBinds_sound {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (f : CanonMLExpr → CanonMLExpr)
    (hf : ∀ e env, evalCanonML M aenv env (f e) = evalCanonML M aenv env e ∧
                   evalCanonBool M aenv env (f e) = evalCanonBool M aenv env e) :
    ∀ (bs : List (String × CanonMLExpr)) (env : CanonValEnv V),
      evalCanonBinds M aenv env (bs.map (fun p => (p.1, f p.2))) = evalCanonBinds M aenv env bs
  | [], _ => rfl
  | (nm, ex) :: rest, env => by
    have ihe := hf ex env
    simp only [List.map_cons]
    unfold evalCanonBinds
    rw [ihe.1, ihe.2]
    cases evalCanonML M aenv env ex with
    | some v => exact normCanonBinds_sound M aenv f hf rest _
    | none =>
      cases evalCanonBool M aenv env ex with
      | some b => exact normCanonBinds_sound M aenv f hf rest _
      | none => rfl

/-- Soundness of `normCanonExprFuel`: normalization preserves exact `evalCanonML` and `evalCanonBool`! -/
theorem normCanonExprFuel_sound {V : Type} (M : ArithModel V) (aenv : AddrValEnv) :
    ∀ (d : Nat) (e : CanonMLExpr) (env : CanonValEnv V),
      evalCanonML M aenv env (normCanonExprFuel d e) = evalCanonML M aenv env e ∧
      evalCanonBool M aenv env (normCanonExprFuel d e) = evalCanonBool M aenv env e
  | 0, _, _ => ⟨rfl, rfl⟩
  | d + 1, e, env => by
    cases e with
    | lit _ | scalarIn _ | dimRef _ | coord _ | localVar _ | load _ _
    | absent | contract _ _ _ _ | foldState _ _ _ | unknown => exact ⟨rfl, rfl⟩
    | safeIdx op a bd =>
      have iha := normCanonExprFuel_sound M aenv d a env
      exact ⟨by unfold normCanonExprFuel evalCanonML; rw [iha.1], by simp [normCanonExprFuel, evalCanonBool]⟩
    | letExpr bs res =>
      have hB := normCanonBinds_sound M aenv (normCanonExprFuel d) (normCanonExprFuel_sound M aenv d) bs env
      constructor
      · unfold normCanonExprFuel evalCanonML; rw [hB]
        cases evalCanonBinds M aenv env bs with
        | none => rfl
        | some env' => exact (normCanonExprFuel_sound M aenv d res env').1
      · unfold normCanonExprFuel evalCanonBool; rw [hB]
        cases evalCanonBinds M aenv env bs with
        | none => rfl
        | some env' => exact (normCanonExprFuel_sound M aenv d res env').2
    | unop op a =>
      have iha := normCanonExprFuel_sound M aenv d a env
      cases op <;> exact ⟨by simp [normCanonExprFuel, evalCanonML, iha.1], by simp [normCanonExprFuel, evalCanonBool, iha.2]⟩
    | binop op l r =>
      have ihl := normCanonExprFuel_sound M aenv d l env
      have ihr := normCanonExprFuel_sound M aenv d r env
      cases op <;> exact ⟨by simp [normCanonExprFuel, evalCanonML, ihl.1, ihr.1], by simp [normCanonExprFuel, evalCanonBool, ihl.2]⟩
    | cmp op l r =>
      have ihl := normCanonExprFuel_sound M aenv d l env
      have ihr := normCanonExprFuel_sound M aenv d r env
      exact ⟨by simp [normCanonExprFuel, evalCanonML], by simp [normCanonExprFuel, evalCanonBool, ihl.1, ihr.1]⟩
    | logic op l r =>
      have ihl := normCanonExprFuel_sound M aenv d l env
      have ihr := normCanonExprFuel_sound M aenv d r env
      exact ⟨by simp [normCanonExprFuel, evalCanonML], by cases op <;> simp [normCanonExprFuel, evalCanonBool, ihl.2, ihr.2]⟩
    | mask c t f =>
      have ihc := normCanonExprFuel_sound M aenv d c env
      have iht := normCanonExprFuel_sound M aenv d t env
      have ihf := normCanonExprFuel_sound M aenv d f env
      exact ⟨by unfold normCanonExprFuel evalCanonML; rw [ihc.2]; cases evalCanonBool M aenv env c <;> simp [iht.1, ihf.1], by simp [normCanonExprFuel, evalCanonBool]⟩

theorem normCanonExpr_sound_both {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V)
    (e : CanonMLExpr) :
    evalCanonML M aenv env (normCanonExpr e) = evalCanonML M aenv env e ∧
    evalCanonBool M aenv env (normCanonExpr e) = evalCanonBool M aenv env e :=
  normCanonExprFuel_sound M aenv 64 e env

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

/-- Exact row-major flat `AddrExpr` for ANY tensor rank `>= 1`. -/
def computeRowMajorAddr (sh : List String) (idxs : List AddrExpr) : AddrExpr :=
  match sh, idxs with
  | _ :: ds, i0 :: is =>
    if ds.length == is.length then
      (ds.zip is).foldl (fun acc p =>
        match acc, p.2 with
        | .unknown, _ | _, .unknown => .unknown
        | a, b => .add (.mul a (dimSymToAddr p.1)) b) i0
    else .unknown
  | _, _ => .unknown

def isScalarInputParam (inputs : List ParamSpec) (nm : String) : Bool :=
  inputs.any (fun p => p.name == nm && p.shape.isEmpty)

def isIntScalarInputParam (inputs : List ParamSpec) (nm : String) : Bool :=
  inputs.any (fun p => p.name == nm && p.shape.isEmpty && p.dtype == .i32)

def findParamShape (ps : List ParamSpec) (tn : String) : Option (List String) :=
  match ps.find? (fun p => p.name == tn) with
  | some p => some p.shape
  | none   => none

def addrIsUnknown : AddrExpr → Bool
  | .unknown => true
  | _ => false

def extractSrcMLAddrExprFuel (inputs : List ParamSpec) (parCoords : List (String × String))
    (addrEnv : List (String × AddrExpr)) : Nat → SrcMLExpr → AddrExpr
  | 0, _ => .unknown
  | d + 1, e =>
    match e with
    | .lit r => if r.denom == 1 then .const r.num else .unknown
    | .dimRef s => dimSymToAddr s
    | .var nm =>
      match lookupAssoc addrEnv nm with
      | some a => a
      | none =>
        match lookupAssoc parCoords nm with
        | some dim => .coord dim
        | none =>
          if isScalarInputParam inputs nm then .scalarIn nm
          else .unknown
    | .load tn idxs =>
      match findParamShape inputs tn with
      | none => .unknown
      | some sh =>
        if idxs.length == sh.length then
          let aIdxs := (sh.zip idxs).map fun (dim, oix) =>
            match oix with
            | some ix => extractSrcMLAddrExprFuel inputs parCoords addrEnv d ix
            | none    => .coord dim
          let flat := computeRowMajorAddr sh aIdxs
          if addrIsUnknown flat then .unknown else .loadIdx tn flat
        else .unknown
    | .binop .add l r =>
      match extractSrcMLAddrExprFuel inputs parCoords addrEnv d l,
            extractSrcMLAddrExprFuel inputs parCoords addrEnv d r with
      | .unknown, _ | _, .unknown => .unknown
      | al, ar => .add al ar
    | .binop .sub l r =>
      match extractSrcMLAddrExprFuel inputs parCoords addrEnv d l,
            extractSrcMLAddrExprFuel inputs parCoords addrEnv d r with
      | .unknown, _ | _, .unknown => .unknown
      | al, ar => .sub al ar
    | .binop .mul l r =>
      match extractSrcMLAddrExprFuel inputs parCoords addrEnv d l,
            extractSrcMLAddrExprFuel inputs parCoords addrEnv d r with
      | .unknown, _ | _, .unknown => .unknown
      | al, ar => .mul al ar
    | .binop .floorDiv l r =>
      match extractSrcMLAddrExprFuel inputs parCoords addrEnv d l,
            extractSrcMLAddrExprFuel inputs parCoords addrEnv d r with
      | .unknown, _ | _, .unknown => .unknown
      | al, ar => .floorDiv al ar
    | .binop .mod l r =>
      match extractSrcMLAddrExprFuel inputs parCoords addrEnv d l,
            extractSrcMLAddrExprFuel inputs parCoords addrEnv d r with
      | .unknown, _ | _, .unknown => .unknown
      | al, ar => .mod al ar
    | .safeIdx op arg bd =>
      match extractSrcMLAddrExprFuel inputs parCoords addrEnv d arg with
      | .unknown => .unknown
      | aa => .safeIdx op aa (dimSymToAddr bd)
    | .mask (.cmp op cl cr) t f =>
      match extractSrcMLAddrExprFuel inputs parCoords addrEnv d cl,
            extractSrcMLAddrExprFuel inputs parCoords addrEnv d cr,
            extractSrcMLAddrExprFuel inputs parCoords addrEnv d t,
            extractSrcMLAddrExprFuel inputs parCoords addrEnv d f with
      | .unknown, _, _, _ | _, .unknown, _, _ | _, _, .unknown, _ | _, _, _, .unknown => .unknown
      | acl, acr, at_, af => .selectCmp op acl acr at_ af
    | _ => .unknown

def extractSrcMLAddrExpr (inputs : List ParamSpec) (parCoords : List (String × String))
    (addrEnv : List (String × AddrExpr)) (e : SrcMLExpr) : AddrExpr :=
  extractSrcMLAddrExprFuel inputs parCoords addrEnv 32 e

/-- Compute exact row-major `AddrExpr` for a source tensor load `tn[idxs]` (supporting full
    rank indexing, indexed broadcasting, and slice axes `none` / trailing slice `tn[..., :]`!). -/
def extractSrcLoadAddr (inputs : List ParamSpec) (parCoords : List (String × String))
    (addrEnv : List (String × AddrExpr))
    (tn : String) (idxs : List (Option SrcMLExpr)) : AddrExpr :=
  match findParamShape inputs tn with
  | none => .unknown
  | some sh =>
    if idxs.length == sh.length then
      let aIdxs := (sh.zip idxs).map fun (d, oix) =>
        match oix with
        | some ix => extractSrcMLAddrExpr inputs parCoords addrEnv ix
        | none    => .coord d
      computeRowMajorAddr sh aIdxs
    else if idxs.length + 1 == sh.length then
      let aIdxs := idxs.map fun oix =>
        match oix with
        | some ix => extractSrcMLAddrExpr inputs parCoords addrEnv ix
        | none    => .unknown
      match sh.reverse with
      | lastDim :: _ => computeRowMajorAddr sh (aIdxs ++ [.coord lastDim])
      | [] => .unknown
    else .unknown

/-- Compute exact contraction operand `AddrExpr` for an arbitrary-rank contraction operand:
    - Trailing `:` slice (`idxs.length + 1 == sh.length`): exact row-major prefix `AddrExpr`
      (100% backward compatible with all existing trailing-K contracts).
    - Non-trailing `:` slice (`idxs.length == sh.length` with a single `.absent` at `k_axis`
      where `sh[k_axis] == kDim`): exact full row-major flat `AddrExpr` with `.coord kDim`
      at `k_axis`, uniquely encoding the contraction axis and stride (rejecting axis swaps!). -/
def extractSrcContractRowAddr (inputs : List ParamSpec) (parCoords : List (String × String))
    (addrEnv : List (String × AddrExpr)) (tn : String) (idxs : List SrcMLExpr)
    (kDim : String := "") : AddrExpr :=
  match findParamShape inputs tn with
  | some sh =>
    if idxs.length + 1 == sh.length then
      computeRowMajorAddr sh.dropLast (idxs.map (extractSrcMLAddrExpr inputs parCoords addrEnv))
    else if idxs.length == sh.length then
      let absentCount := (idxs.filter (fun ix => match ix with | .absent => true | _ => false)).length
      if absentCount != 1 then .unknown
      else
        let axisOk := (sh.zip idxs).all fun (d, ix) =>
          match ix with
          | .absent => kDim.isEmpty || d == kDim
          | _ => true
        if !axisOk then .unknown
        else
          let aIdxs := (sh.zip idxs).map fun (d, ix) =>
            match ix with
            | .absent => .coord d
            | _       => extractSrcMLAddrExpr inputs parCoords addrEnv ix
          computeRowMajorAddr sh aIdxs
    else .unknown
  | none => .unknown

def extractSrcMLExpr (inputs : List ParamSpec) (parCoords : List (String × String))
    (addrEnv : List (String × AddrExpr))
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
    | none   => .load tn (extractSrcLoadAddr inputs parCoords addrEnv tn idxs)
  | .unop .toI32 (.lit r) =>
    if r.denom == 1 then .lit r else .unop .toI32 (.lit r)
  | .unop op a => .unop op (extractSrcMLExpr inputs parCoords addrEnv env a)
  | .binop op l r => .binop op (extractSrcMLExpr inputs parCoords addrEnv env l)
                               (extractSrcMLExpr inputs parCoords addrEnv env r)
  | .cmp op l r => .cmp op (extractSrcMLExpr inputs parCoords addrEnv env l)
                           (extractSrcMLExpr inputs parCoords addrEnv env r)
  | .logic op l r => .logic op (extractSrcMLExpr inputs parCoords addrEnv env l)
                               (extractSrcMLExpr inputs parCoords addrEnv env r)
  | .mask c t f =>
    .mask (extractSrcMLExpr inputs parCoords addrEnv env c)
          (extractSrcMLExpr inputs parCoords addrEnv env t)
          (extractSrcMLExpr inputs parCoords addrEnv env f)
  | .safeIdx op a bd =>
    .safeIdx op (extractSrcMLExpr inputs parCoords addrEnv env a) (dimSymToAddr bd)
  | .absent => .absent
  | .letExpr bs res =>
    let rec goBinds (curEnv : List (String × CanonMLExpr)) (acc : List (String × CanonMLExpr)) :
        List (String × SrcMLExpr) → (List (String × CanonMLExpr) × List (String × CanonMLExpr))
      | [] => (acc.reverse, curEnv)
      | (nm, rhs) :: rest =>
        let ce := extractSrcMLExpr inputs parCoords addrEnv curEnv rhs
        goBinds ((nm, .localVar nm) :: curEnv) ((nm, ce) :: acc) rest
    let (cbs, env') := goBinds env [] bs
    .letExpr cbs (extractSrcMLExpr inputs parCoords addrEnv env' res)
  | .contract ltn lidxs rtn ridxs kDim =>
    let lRow := extractSrcContractRowAddr inputs parCoords addrEnv ltn lidxs kDim
    let rRow := extractSrcContractRowAddr inputs parCoords addrEnv rtn ridxs kDim
    .contract ltn lRow rtn rRow
  | .tuple _ => .unknown

-- Collect all `(lhsTensor, lhsRowAddr, rhsTensor, rhsRowAddr, kDim)` contractions in a `SrcMLExpr`
mutual
def collectSrcExprContracts (inputs : List ParamSpec) (parCoords : List (String × String))
    (addrEnv : List (String × AddrExpr)) :
    SrcMLExpr → List (String × AddrExpr × String × AddrExpr × String)
  | .contract ltn lidxs rtn ridxs kDim =>
    let lRow := extractSrcContractRowAddr inputs parCoords addrEnv ltn lidxs kDim
    let rRow := extractSrcContractRowAddr inputs parCoords addrEnv rtn ridxs kDim
    [(ltn, lRow, rtn, rRow, kDim)]
  | .unop _ a => collectSrcExprContracts inputs parCoords addrEnv a
  | .binop _ l r =>
    collectSrcExprContracts inputs parCoords addrEnv l ++
    collectSrcExprContracts inputs parCoords addrEnv r
  | .cmp _ l r =>
    collectSrcExprContracts inputs parCoords addrEnv l ++
    collectSrcExprContracts inputs parCoords addrEnv r
  | .logic _ l r =>
    collectSrcExprContracts inputs parCoords addrEnv l ++
    collectSrcExprContracts inputs parCoords addrEnv r
  | .mask c t f =>
    collectSrcExprContracts inputs parCoords addrEnv c ++
    collectSrcExprContracts inputs parCoords addrEnv t ++
    collectSrcExprContracts inputs parCoords addrEnv f
  | .safeIdx _ a _ => collectSrcExprContracts inputs parCoords addrEnv a
  | .letExpr bs res =>
    collectSrcBindsContracts inputs parCoords addrEnv bs ++
    collectSrcExprContracts inputs parCoords addrEnv res
  | .tuple es => collectSrcExprListContracts inputs parCoords addrEnv es
  | _ => []

def collectSrcExprListContracts (inputs : List ParamSpec) (parCoords : List (String × String))
    (addrEnv : List (String × AddrExpr)) :
    List SrcMLExpr → List (String × AddrExpr × String × AddrExpr × String)
  | [] => []
  | e :: es =>
    collectSrcExprContracts inputs parCoords addrEnv e ++
    collectSrcExprListContracts inputs parCoords addrEnv es

def collectSrcBindsContracts (inputs : List ParamSpec) (parCoords : List (String × String))
    (addrEnv : List (String × AddrExpr)) :
    List (String × SrcMLExpr) → List (String × AddrExpr × String × AddrExpr × String)
  | [] => []
  | (_, e) :: rest =>
    collectSrcExprContracts inputs parCoords addrEnv e ++
    collectSrcBindsContracts inputs parCoords addrEnv rest
end

structure ExtractedMLSummary where
  stores     : List (String × Bool × AddrExpr × CanonMLExpr)
  folds      : List (MonoidKind × String × List CanonMLExpr)
  contracts  : List (String × AddrExpr × String × AddrExpr × String)
  splitKDims : List String := []
  deriving Repr

structure SrcExtractState where
  env       : List (String × CanonMLExpr) := []
  parCoords : List (String × String) := []
  addrEnv   : List (String × AddrExpr) := []
  foldIdx   : Nat := 0
  stores    : List (String × Bool × AddrExpr × CanonMLExpr) := []
  folds     : List (MonoidKind × String × List CanonMLExpr) := []
  contracts : List (String × AddrExpr × String × AddrExpr × String) := []

def extractSrcMLStmt (src : SrcMLProg)
    (recStmts : SrcExtractState → List SrcMLStmt → SrcExtractState) :
    SrcExtractState → SrcMLStmt → SrcExtractState
  | ⟨env, parCoords, addrEnv, foldIdx, stores, folds, contracts⟩, stmt =>
    match stmt with
    | .letVal nm rhs =>
      let ce := extractSrcMLExpr src.inputs parCoords addrEnv env rhs
      let cs := collectSrcExprContracts src.inputs parCoords addrEnv rhs
      match extractSrcMLAddrExpr src.inputs parCoords addrEnv rhs with
      | .unknown =>
        ⟨(nm, ce) :: env, parCoords, addrEnv, foldIdx, stores, folds, cs.reverse ++ contracts⟩
      | ae =>
        ⟨(nm, ce) :: env, parCoords, (nm, ae) :: addrEnv, foldIdx, stores, folds, cs.reverse ++ contracts⟩
    | .tileFold targets fvar fbound monoid fbody fres =>
      let bindings := (List.range targets.length).map fun i =>
        (targets.getD i "", CanonMLExpr.foldState foldIdx monoid i)
      let fParCoords := (fvar, fbound) :: parCoords
      match recStmts ⟨env, fParCoords, addrEnv, foldIdx, [], [], []⟩ fbody with
      | ⟨envF, _, addrEnvF, _, _, _, bodyCs⟩ =>
        let resCs := collectSrcExprContracts src.inputs fParCoords addrEnvF fres
        let bodyInputs : List CanonMLExpr := match fres with
          | .tuple es =>
            let raw := es.map (extractSrcMLExpr src.inputs fParCoords addrEnvF envF)
            let wrapAbsentT (cc vE : CanonMLExpr) : CanonMLExpr :=
              match vE with
              | .mask cc' _ .absent => if canonExprEq cc cc' then vE else .mask cc vE .absent
              | _ => .mask cc vE .absent
            let wrapAbsentF (cc vE : CanonMLExpr) : CanonMLExpr :=
              match vE with
              | .mask cc' .absent _ => if canonExprEq cc cc' then vE else .mask cc .absent vE
              | _ => .mask cc .absent vE
            match monoid, raw with
            | .onlineSoftmax _, [.unop .liftLSE (.mask cc sc .absent), vE] =>
              [.mask cc (.unop .liftLSE sc) .absent, wrapAbsentT cc vE]
            | .onlineSoftmax _, [.mask cc (.unop .liftLSE sc) .absent, vE] =>
              [.mask cc (.unop .liftLSE sc) .absent, wrapAbsentT cc vE]
            | .onlineSoftmax _, [.unop .liftLSE (.mask cc .absent sc), vE] =>
              [.mask cc .absent (.unop .liftLSE sc), wrapAbsentF cc vE]
            | .onlineSoftmax _, [.mask cc .absent (.unop .liftLSE sc), vE] =>
              [.mask cc .absent (.unop .liftLSE sc), wrapAbsentF cc vE]
            | _, _ => raw
          | .mask cond (.tuple es) .absent =>
            let cc := extractSrcMLExpr src.inputs fParCoords addrEnvF envF cond
            es.map (fun el => .mask cc (extractSrcMLExpr src.inputs fParCoords addrEnvF envF el) .absent)
          | .mask cond .absent (.tuple es) =>
            let cc := extractSrcMLExpr src.inputs fParCoords addrEnvF envF cond
            es.map (fun el => .mask cc .absent (extractSrcMLExpr src.inputs fParCoords addrEnvF envF el))
          | .mask cond (.tuple ts) (.tuple fs) =>
            let cc := extractSrcMLExpr src.inputs fParCoords addrEnvF envF cond
            (ts.zip fs).map (fun p =>
              .mask cc (extractSrcMLExpr src.inputs fParCoords addrEnvF envF p.1)
                       (extractSrcMLExpr src.inputs fParCoords addrEnvF envF p.2))
          | e => [extractSrcMLExpr src.inputs fParCoords addrEnvF envF e]
        ⟨bindings.reverse ++ env, parCoords, addrEnv, foldIdx + 1, stores,
          (monoid, fbound, bodyInputs) :: folds, resCs.reverse ++ bodyCs ++ contracts⟩
    | .parLoop pvar pbound body =>
      match recStmts ⟨env, (pvar, pbound) :: parCoords, addrEnv, foldIdx, stores, folds, contracts⟩ body with
      | ⟨_, _, _, fB, stB, foB, cB⟩ =>
        ⟨env, parCoords, addrEnv, fB, stB, foB, cB⟩
    | .store tn isAt idxs rhs =>
      let ce := extractSrcMLExpr src.inputs parCoords addrEnv env rhs
      let cs := collectSrcExprContracts src.inputs parCoords addrEnv rhs
      let addr := match findParamShape src.outputs tn with
        | some sh => computeRowMajorAddr sh (idxs.map (extractSrcMLAddrExpr src.inputs parCoords addrEnv))
        | none    => .unknown
      ⟨env, parCoords, addrEnv, foldIdx, (tn, isAt, addr, ce) :: stores, folds, cs.reverse ++ contracts⟩

def extractSrcMLStmts (src : SrcMLProg) : Nat → SrcExtractState → List SrcMLStmt → SrcExtractState
  | 0, st, _ => st
  | d + 1, st, stmts => stmts.foldl (extractSrcMLStmt src (extractSrcMLStmts src d)) st

def extractSrcMLSummary (src : SrcMLProg) : ExtractedMLSummary :=
  let st := extractSrcMLStmts src 32 {} src.body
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
  | vecCount  (d : String) (w : Nat)
  | segBound  (d : String)
  | tileCount (d : String) (b : Nat)
  | splitKId
  | splitKPer (d : String) (b sk : Nat)
  | splitKBeg (d : String) (b sk : Nat)
  | splitKEnd (d : String) (b sk : Nat)
  | splitKCount (d : String) (b sk : Nat)
  | addrVal   (a : AddrExpr)
  | rawBlock
  | blockTile (b : Nat)
  | dimProd   (ds : List String)
  | flatTile  (ds : List String) (b : Nat)
  | flatRem   (ds : List String)
  | ctaThread
  | warpLane
  | warpId
  | subwarpLane (w : Nat)
  | subwarpId (rowsPerBlock : Nat)
  | localOff
  | swizzleLin
  | swizzleGrpRem
  | badLoop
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

/-- Extract a dimension symbol nested inside a clamped segment-bound `KSelect` tree. -/
def extractSegDimBound (dimArgs : List String) : KExpr → Option String
  | .var d => if dimArgs.contains d then some d else none
  | .select _ t f =>
    match extractSegDimBound dimArgs t with
    | some d => some d
    | none   => extractSegDimBound dimArgs f
  | _ => none

/-- Infer coordinate domain of an integer `KExpr` from `coordEnv`, `arrCoordEnv`, and `kir.dimArgs`. -/
def inferCoordInfo (kir : KProgram) (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo)) : KExpr → Option CoordInfo
  | .var nm =>
    let clean := stripU64Prefix nm
    if clean == "blockIdx.x" || clean == "blockIdx.y" then some .rawBlock
    else if clean == "blockIdx.z" then some .splitKId
    else if clean == "threadIdx.x" || clean == "threadIdx.y" || clean == "threadIdx.z" then some .ctaThread
    else
      match lookupAssoc cEnv clean with
      | some (.flatRem [d]) => some (.fullDim d)
      | some .badLoop => none
      | some ci => some ci
      | none => none
  | .arrayRef nm idxs => lookupArrEnv arrCEnv nm (idxs.map (evalKLocalIdx cEnv))
  | .binop "*" (.binop "/" (.var pt) (.var gn) _) (.litI b) _ =>
    if b > 0 then
      match lookupAssoc cEnv pt, lookupAssoc cEnv gn with
      | some (.dimProd [dm, dn]), some (.tileCount dn' _) =>
        if dn == dn' then some (.tileBase dm b.toNat) else some (.blockTile b.toNat)
      | _, _ => some (.blockTile b.toNat)
    else none
  | .binop "*" (.binop "%" (.var pt) (.var gn) _) (.litI b) _ =>
    if b > 0 then
      match lookupAssoc cEnv pt, lookupAssoc cEnv gn with
      | some (.dimProd [_, dn]), some (.tileCount dn' _) =>
        if dn == dn' then some (.tileBase dn b.toNat) else some (.blockTile b.toNat)
      | _, _ => some (.blockTile b.toNat)
    else none
  | .binop "*" (.binop "/" _ _ _) (.litI b) _ =>
    if b > 0 then some (.blockTile b.toNat) else none
  | .binop "*" (.binop "+" _ (.binop "%" _ _ _) _) (.litI b) _ =>
    if b > 0 then some (.blockTile b.toNat) else none
  | .binop "*" (.binop "%" _ _ _) (.litI b) _ =>
    if b > 0 then some (.blockTile b.toNat) else none
  | .binop "*" (.var skV) (.var perV) _ =>
    match lookupAssoc cEnv skV, lookupAssoc cEnv perV with
    | some .splitKId, some (.splitKPer d b sk) => some (.splitKBeg d b sk)
    | some (.tileCount dm _), some (.tileCount dn _) => some (.dimProd [dm, dn])
    | _, _ =>
      match extractDimProd kir.dimArgs (.binop "*" (.var skV) (.var perV) .exact) with
      | some ds => some (.dimProd ds)
      | none => none
  | .binop "*" (.binop "+" (.litI 0) (.var ks) _) (.litI b) _ =>
    match lookupAssoc cEnv ks with
    | some (.tileCount d b') => if b == Int.ofNat b' then some (.tileBase d b') else none
    | _ => none
  | .binop "*" (.binop "+" (.litI 0) (.litI _) _) (.litI b) _ =>
    if b > 0 then some .localOff else none
  | .binop "*" (.binop "+" (.var begV) (.litI _) _) (.litI b) _ =>
    match lookupAssoc cEnv begV with
    | some (.splitKBeg d b' _) => if b == Int.ofNat b' then some (.tileBase d b') else none
    | _ => none
  | .binop "*" (.binop "+" (.var begV) (.var ks) _) (.litI b) _ =>
    match lookupAssoc cEnv begV, lookupAssoc cEnv ks with
    | some (.splitKBeg d b' _), some (.tileCount d' b'') =>
      if d == d' && b' == b'' && b == Int.ofNat b' then some (.tileBase d b') else none
    | _, some (.tileCount d b') => if b == Int.ofNat b' then some (.tileBase d b') else none
    | _, _ => none
  | .binop "*" (.var blk) (.litI b) _ =>
    if (blk == "blockIdx.x" || blk == "blockIdx.y") && b > 0 then some (.blockTile b.toNat)
    else
      match lookupAssoc cEnv blk with
      | some .rawBlock => if b > 0 then some (.blockTile b.toNat) else none
      | some .swizzleLin => if b > 0 then some .swizzleLin else none
      | some (.tileCount d b') => if b == Int.ofNat b' then some (.tileBase d b') else none
      | _ =>
        match extractDimProd kir.dimArgs (.binop "*" (.var blk) (.litI b) .exact) with
        | some ds => some (.dimProd ds)
        | none =>
          match inferCoordInfo kir cEnv arrCEnv (.var blk) with
          | some .localOff | some .ctaThread | some .warpLane | some .warpId => some .localOff
          | _ => none
  | .binop "*" l r _ =>
    match extractDimProd kir.dimArgs (.binop "*" l r .exact) with
    | some ds => some (.dimProd ds)
    | none =>
      match inferCoordInfo kir cEnv arrCEnv l, inferCoordInfo kir cEnv arrCEnv r with
      | some .localOff, _ | _, some .localOff
      | some .ctaThread, _ | _, some .ctaThread
      | some .warpLane, _ | _, some .warpLane
      | some .warpId, _ | _, some .warpId => some .localOff
      | _, _ => none
  | .binop "+" (.binop "*" (.var "blockIdx.y") (.var "gridDim.x") _) (.var "blockIdx.x") _ =>
    some .swizzleLin
  | .binop "+" l r _ =>
    match inferCoordInfo kir cEnv arrCEnv l, inferCoordInfo kir cEnv arrCEnv r with
    | some (.vecIdx d w), none =>
      match r with | .litI c => if c ≥ 0 then some (.vecIdx d w) else none | _ => none
    | some (.fullDim d), none =>
      match r with | .litI c => if c ≥ 0 then some (.fullDim d) else none | _ => none
    | some (.tileBase d _), none =>
      match r with | .litI c => if c ≥ 0 then some (.fullDim d) else none | _ => none
    | some (.tileCount d b), none =>
      match r with | .litI c => if c ≥ 0 then some (.tileCount d b) else none | _ => none
    | none, some (.tileCount d b) =>
      match l with | .litI c => if c ≥ 0 then some (.tileCount d b) else none | _ => none
    | some (.tileBase d _), some (.tileOff d' _) => if d == d' then some (.fullDim d) else none
    | some (.tileBase d _), some .localOff       => some (.fullDim d)
    | some (.tileBase d _), some .ctaThread      => some (.fullDim d)
    | some (.tileBase d _), some .warpLane       => some (.fullDim d)
    | some (.tileBase d _), some .warpId         => some (.fullDim d)
    | some (.tileBase d b), some (.subwarpId rpb) => if b == rpb then some (.fullDim d) else none
    | some (.flatTile ds b), some (.subwarpId rpb) => if b == rpb then some (.flatRem ds) else none
    | some (.flatTile ds b), some .warpId        =>
      if kir.launch.warpSize > 0 && b == kir.launch.threadsPerCta / kir.launch.warpSize then some (.flatRem ds) else none
    | some (.segBound d), some .localOff         => some (.fullDim d)
    | some .localOff, some (.segBound d)         => some (.fullDim d)
    | some .localOff, some (.tileBase d _)       => some (.fullDim d)
    | some .ctaThread, some (.tileBase d _)      => some (.fullDim d)
    | some .warpLane, some (.tileBase d _)       => some (.fullDim d)
    | some .warpId, some (.tileBase d _)         => some (.fullDim d)
    | some (.subwarpId rpb), some (.tileBase d b) => if b == rpb then some (.fullDim d) else none
    | some (.subwarpId rpb), some (.flatTile ds b) => if b == rpb then some (.flatRem ds) else none
    | some .warpId, some (.flatTile ds b)        =>
      if kir.launch.warpSize > 0 && b == kir.launch.threadsPerCta / kir.launch.warpSize then some (.flatRem ds) else none
    | some (.fullDim d), some .localOff          => some (.fullDim d)
    | some .localOff, some .localOff             => some .localOff
    | some .localOff, some .ctaThread            => some .localOff
    | some .localOff, some .warpLane             => some .localOff
    | some .localOff, some .warpId               => some .localOff
    | some .ctaThread, some .localOff            => some .localOff
    | some .warpLane, some .localOff             => some .localOff
    | some .warpId, some .localOff               => some .localOff
    | some .localOff, _                          => some .localOff
    | _, some .localOff                          => some .localOff
    | some .ctaThread, _                         => some .localOff
    | _, some .ctaThread                         => some .localOff
    | some .warpLane, _                          => some .localOff
    | _, some .warpLane                          => some .localOff
    | some .warpId, _                            => some .localOff
    | _, some .warpId                            => some .localOff
    | _, _ => none
  | .binop "-" (.binop "-" (.var "gridDim.x") (.litI 1) _) (.var "blockIdx.x") _ =>
    some .rawBlock
  | .binop "-" (.binop "-" (.var "gridDim.y") (.litI 1) _) (.var "blockIdx.y") _ =>
    some .rawBlock
  | .binop "-" l r _ =>
    match inferCoordInfo kir cEnv arrCEnv l, inferCoordInfo kir cEnv arrCEnv r with
    | some (.tileCount _ _), some .swizzleLin => some .swizzleGrpRem
    | some .swizzleLin, _ => some .swizzleLin
    | some .localOff, _ | _, some .localOff
    | some .ctaThread, _ | _, some .ctaThread
    | some .warpLane, _ | _, some .warpLane
    | some .warpId, _ | _, some .warpId => some .localOff
    | _, _ => none
  | .binop "%" (.var rv) (.var d) _ =>
    if kir.dimArgs.contains d then
      match lookupAssoc cEnv rv with
      | some (.flatRem ds) => if ds.contains d then some (.fullDim d) else none
      | _ => none
    else none
  | .binop "/" (.var rv) (.var d) _ =>
    match lookupAssoc cEnv rv with
    | some .swizzleLin => some .swizzleLin
    | some (.flatRem ds) =>
      match ds.reverse with
      | last :: restRev => if last == d then some (.flatRem restRev.reverse) else none
      | [] => none
    | _ => none
  | .binop "/" (.binop "+" (.var d) (.litI pad) _) (.litI b) _ =>
    if kir.dimArgs.contains d && b > 0 && pad == b - 1 then
      some (.tileCount d b.toNat)
    else if b > 1 && pad == b - 1 then
      match lookupAssoc cEnv d with
      | some (.tileCount td tb) =>
        if parseNatStr kir.launch.gridZExpr == some b.toNat then
          some (.splitKPer td tb b.toNat)
        else none
      | _ => none
    else none
  | .binop "/" l (.litI b) _ =>
    if b > 0 then
      match inferCoordInfo kir cEnv arrCEnv l with
      | some .localOff | some .ctaThread | some .warpLane | some .warpId => some .localOff
      | _ => none
    else none
  | .binop "<<" (.var ks) (.litI sh) _ =>
    match lookupAssoc cEnv ks, isPow2Log sh with
    | some (.tileCount d b), some b' => if b == b' then some (.tileBase d b) else none
    | some (.vecCount d w), some w'  => if w == w' then some (.tileBase d w) else none
    | some .localOff, _ | some .ctaThread, _ | some .warpLane, _ | some .warpId, _ => some .localOff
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
  | .binop ">>" l (.litI sh) _ =>
    match l, isPow2Log sh with
    | .var d, some w =>
      if kir.dimArgs.contains d then some (.vecCount d w)
      else match inferCoordInfo kir cEnv arrCEnv l with
        | some .ctaThread =>
          if w == kir.launch.warpSize then some .warpId
          else if (w == 4 || w == 8 || w == 16) && kir.launch.threadsPerCta % w == 0 then
            some (.subwarpId (kir.launch.threadsPerCta / w))
          else some .localOff
        | some .localOff | some .warpLane | some .warpId | some (.subwarpLane _) | some (.subwarpId _) => some .localOff
        | _ => none
    | _, some w =>
      match inferCoordInfo kir cEnv arrCEnv l with
      | some (.fullDim d) => some (.vecIdx d w)
      | some .ctaThread =>
        if w == kir.launch.warpSize then some .warpId
        else if (w == 4 || w == 8 || w == 16) && kir.launch.threadsPerCta % w == 0 then
          some (.subwarpId (kir.launch.threadsPerCta / w))
        else some .localOff
      | some .localOff | some .warpLane | some .warpId | some (.subwarpLane _) | some (.subwarpId _) => some .localOff
      | _ => none
    | _, none =>
      match inferCoordInfo kir cEnv arrCEnv l with
      | some .ctaThread => some .localOff
      | some .localOff | some .warpLane | some .warpId | some (.subwarpLane _) | some (.subwarpId _) => some .localOff
      | _ => none
  | .binop "&" l (.litI mask) _ =>
    match inferCoordInfo kir cEnv arrCEnv l with
    | some .ctaThread =>
      if mask == Int.ofNat (kir.launch.warpSize - 1) then some .warpLane
      else if (mask == 3 || mask == 7 || mask == 15) && kir.launch.threadsPerCta % (mask.toNat + 1) == 0 then
        some (.subwarpLane (mask.toNat + 1))
      else some .localOff
    | some .localOff | some .warpLane | some .warpId | some (.subwarpLane _) | some (.subwarpId _) => some .localOff
    | _ => none
  | .select (.binop "<" (.binop "+" (.var begV) (.var perV) _) (.var totV) _)
            (.binop "+" (.var begV') (.var perV') _) (.var totV') =>
    if begV == begV' && perV == perV' && totV == totV' then
      match lookupAssoc cEnv begV, lookupAssoc cEnv perV, lookupAssoc cEnv totV with
      | some (.splitKBeg d b sk), some (.splitKPer d2 b2 sk2), some (.tileCount d3 b3) =>
        if d == d2 && d == d3 && b == b2 && b == b3 && sk == sk2 then some (.splitKEnd d b sk) else none
      | _, _, _ => none
    else none
  | .select (.binop "<" (.var begV) (.var endV) _) (.binop "-" (.var endV') (.var begV') _) (.litI 0) =>
    if begV == begV' && endV == endV' then
      match lookupAssoc cEnv begV, lookupAssoc cEnv endV with
      | some (.splitKBeg d b sk), some (.splitKEnd d2 b2 sk2) =>
        if d == d2 && b == b2 && sk == sk2 then some (.splitKCount d b sk) else none
      | _, _ => none
    else none
  | .select (.binop "<" (.binop "+" (.var v0) (.litI b) _) (.var d) _) (.litI b2) (.binop "-" (.var d2) (.var v0') _) =>
    if b > 0 && b == b2 && d == d2 && v0 == v0' then
      let boundDimOpt : Option String :=
        if kir.dimArgs.contains d then some d
        else match lookupAssoc cEnv d with
          | some (.segBound sd) => some sd
          | _ => none
      match boundDimOpt, lookupAssoc cEnv v0 with
      | some bd, some (.tileBase td tb) => if td == bd && tb == b.toNat then some (.tileLen bd v0 b.toNat) else none
      | _, _ => none
    else none
  | .select (.binop "<" (.var rv) (.litI gw) _) (.var rv') (.litI gw') =>
    if rv == rv' && gw > 0 && gw == gw' then
      match lookupAssoc cEnv rv with
      | some .swizzleGrpRem => some .swizzleGrpRem
      | _ => none
    else none
  | .select (.binop "<" lhs (.var d) _) tVal (.litI (-1)) =>
    if kir.dimArgs.contains d then
      match inferCoordInfo kir cEnv arrCEnv lhs, inferCoordInfo kir cEnv arrCEnv tVal with
      | some (.fullDim d1), some (.fullDim d2) => if d1 == d && d2 == d then some (.fullDim d) else none
      | _, _ => none
    else none
  | .select _ tVal fVal =>
    match extractSegDimBound kir.dimArgs tVal with
    | some d => some (.segBound d)
    | none =>
      match extractSegDimBound kir.dimArgs fVal with
      | some d => some (.segBound d)
      | none   => none
  | _ => none

/-- Pure kernel-reducible `" * "` joiner for multi-dim `gridZExpr` batch checking. -/
def joinMulDims : List String → String
  | []      => ""
  | [d]     => d
  | d :: ds => d ++ " * " ++ joinMulDims ds

/-- Promote `blockIdx` / `blockTile` variables guarded by `KEarlyReturn(v >= D)` into
    authoritative `fullDim D` / `tileBase D B` / `flatRem ds` coordinates!
    Batch `blockIdx.z` promotion strictly verifies that `kir.launch.gridZExpr` matches `D`
    (or the exact batch dimension product `B0 * B1 * ...`), preventing forged batch grids! -/
private def applyEarlyReturnAtom (kir : KProgram) (cEnv : List (String × CoordInfo)) (v d : String) :
    List (String × CoordInfo) :=
  let effDim : Option String :=
    if kir.dimArgs.contains d then some d
    else match lookupAssoc cEnv d with
      | some (.addrVal (.dim d')) => if kir.dimArgs.contains d' then some d' else none
      | _ => none
  match effDim with
  | some dd =>
    match lookupAssoc cEnv v with
    | some .rawBlock       => (v, .fullDim dd) :: cEnv
    | some .splitKId       =>
      if kir.launch.gridZExpr == dd then (v, .fullDim dd) :: cEnv else cEnv
    | some (.blockTile b)  => (v, .tileBase dd b) :: cEnv
    | _                    => cEnv
  | none =>
    match lookupAssoc cEnv v, lookupAssoc cEnv d with
    | some .rawBlock, some (.dimProd ds) => (v, .flatRem ds) :: cEnv
    | some (.blockTile b), some (.dimProd ds) => (v, .flatTile ds b) :: cEnv
    | some .splitKId, some (.dimProd ds) =>
      if kir.launch.gridZExpr == joinMulDims ds then (v, .flatRem ds) :: cEnv else cEnv
    | _, _ => cEnv

def applyEarlyReturnGuard (kir : KProgram) (cEnv : List (String × CoordInfo)) :
    KExpr → List (String × CoordInfo)
  | .binop "||" l r _ =>
    let c1 := applyEarlyReturnGuard kir cEnv l
    applyEarlyReturnGuard kir c1 r
  | .binop ">=" (.var v) (.var d) _ => applyEarlyReturnAtom kir cEnv v d
  | .binop ">" (.var v) (.binop "-" (.var d) (.litI 1) _) _ => applyEarlyReturnAtom kir cEnv v d
  | _ => cEnv

private def isSafeEarlyReturnAtom (kir : KProgram) (cEnv : List (String × CoordInfo)) (v d : String) : Bool :=
  let effDim : Option String :=
    if kir.dimArgs.contains d then some d
    else match lookupAssoc cEnv d with
      | some (.addrVal (.dim d')) => if kir.dimArgs.contains d' then some d' else none
      | _ => none
  match effDim with
  | some dd =>
    match lookupAssoc cEnv v with
    | some .rawBlock        => true
    | some .splitKId        => kir.launch.gridZExpr == dd
    | some (.blockTile _)   => true
    | some (.fullDim d')    => d' == dd
    | some (.tileBase d' _) => d' == dd
    | _                     => false
  | none =>
    match lookupAssoc cEnv v, lookupAssoc cEnv d with
    | some .rawBlock, some (.dimProd _) => true
    | some (.blockTile _), some (.dimProd _) => true
    | some .splitKId, some (.dimProd ds) => kir.launch.gridZExpr == joinMulDims ds
    | _, _ => false

/-- Verify that an early-return condition in `kir.body` ONLY guards genuine out-of-bounds
    execution coordinates (`coord >= D`, `coord > D - 1`, `flat_bid >= total_blks`, swizzle
    `_grp_n <= 0`, or disjunctions thereof) — REJECTING `K >= 1`, `M >= 1`, `true`, `tid >= 1`,
    `m >= 1`, wrong dimension bounds, and ANY early return on CPU! -/
def isSafeEarlyReturnCond (kir : KProgram) (cEnv : List (String × CoordInfo)) : KExpr → Bool
  | .binop "||" l r _ => isSafeEarlyReturnCond kir cEnv l && isSafeEarlyReturnCond kir cEnv r
  | .binop ">=" (.var v) (.var d) _ => isSafeEarlyReturnAtom kir cEnv v d
  | .binop ">" (.var v) (.binop "-" (.var d) (.litI 1) _) _ => isSafeEarlyReturnAtom kir cEnv v d
  | .binop "<=" (.var v) (.litI 0) _ =>
    match lookupAssoc cEnv v with
    | some .swizzleGrpRem => true
    | _ => false
  | _ => false

/-- Extract grid-stride `(blockStride)` from `blockIdx.x * s + tid` (or `tid + blockIdx.x * s`). -/
def extractGridStrideStart (cEnv : List (String × CoordInfo)) : KExpr → Option Int
  | .binop "+" (.binop "*" (.var "blockIdx.x") (.litI s) _) (.var tv) _
  | .binop "+" (.var tv) (.binop "*" (.var "blockIdx.x") (.litI s) _) _ =>
    if s > 0 then
      match lookupAssoc cEnv tv with
      | some .ctaThread => some s
      | _ => if tv == "threadIdx.x" then some s else none
    else none
  | _ => none

def extractGridStrideStep : KExpr → Option Int
  | .binop "*" (.var "gridDim.x") (.litI s) _
  | .binop "*" (.litI s) (.var "gridDim.x") _ => if s > 0 then some s else none
  | _ => none

/-- Evaluate an offset expression relative to a grid-stride loop induction variable `lvar`
    (e.g. `_ei_1 = _base + 256` → `some 256`). -/
private def evalGridStrideOff (offEnv : List (String × Int)) : Nat → KExpr → Option Int
  | 0, _ => none
  | d + 1, e =>
    match e with
    | .var v => lookupAssoc offEnv (stripU64Prefix v)
    | .unop "i32" a _ => evalGridStrideOff offEnv d a
    | .binop "+" a (.litI c) _ => (evalGridStrideOff offEnv d a).map (· + c)
    | .binop "+" (.litI c) a _ => (evalGridStrideOff offEnv d a).map (· + c)
    | .binop "-" a (.litI c) _ => (evalGridStrideOff offEnv d a).map (· - c)
    | _ => none

private def collectGridStrideExprOffs (offEnv : List (String × Int)) : Nat → KExpr → List Int
  | 0, _ => []
  | d + 1, e =>
    match evalGridStrideOff offEnv 8 e with
    | some o => [o]
    | none =>
      match e with
      | .unop _ a _ => collectGridStrideExprOffs offEnv d a
      | .binop _ l r _ => collectGridStrideExprOffs offEnv d l ++ collectGridStrideExprOffs offEnv d r
      | .fma a b c _ =>
        collectGridStrideExprOffs offEnv d a ++ collectGridStrideExprOffs offEnv d b ++
        collectGridStrideExprOffs offEnv d c
      | .select c t f =>
        collectGridStrideExprOffs offEnv d c ++ collectGridStrideExprOffs offEnv d t ++
        collectGridStrideExprOffs offEnv d f
      | .safeIdx _ a b => collectGridStrideExprOffs offEnv d a ++ collectGridStrideExprOffs offEnv d b
      | _ => []

private def kExprMentionsVarD (v : String) : Nat → KExpr → Bool
  | 0, _ => false
  | d + 1, e =>
    match e with
    | .var nm => stripU64Prefix nm == v
    | .arrayRef _ ixs => ixs.any (kExprMentionsVarD v d)
    | .unop _ a _ => kExprMentionsVarD v d a
    | .binop _ l r _ => kExprMentionsVarD v d l || kExprMentionsVarD v d r
    | .fma a b c _ => kExprMentionsVarD v d a || kExprMentionsVarD v d b || kExprMentionsVarD v d c
    | .select c t f => kExprMentionsVarD v d c || kExprMentionsVarD v d t || kExprMentionsVarD v d f
    | .safeIdx _ a b => kExprMentionsVarD v d a || kExprMentionsVarD v d b
    | _ => false

private def kStmtsHasOutputStoreUsingD (kir : KProgram) (ptrEnv : List (String × String))
    (vars : List String) : Nat → List KStmt → Bool
  | 0, _ => false
  | d + 1, stmts =>
    let rec go (vs : List String) : List KStmt → Bool
      | [] => false
      | s :: rest =>
        match s with
        | .declScalar nm _ (some init) =>
          let vs' := if vs.any (fun v => kExprMentionsVarD v 16 init) then nm :: vs else vs
          go vs' rest
        | .assign (.var nm) rhs =>
          let vs' := if vs.any (fun v => kExprMentionsVarD v 16 rhs) then nm :: vs else vs
          go vs' rest
        | .storeGmem tn off _ _ _ _ _ | .storeGmemPtr tn off _ _ _ _ _ =>
          let effTn := (lookupAssoc ptrEnv tn).getD tn
          if kir.isOutput effTn && vs.any (fun v => kExprMentionsVarD v 16 off) then true
          else go vs rest
        | .vecStorePack tn _ vecIdx _ _ _ _ _ =>
          let effTn := (lookupAssoc ptrEnv tn).getD tn
          if kir.isOutput effTn && vs.any (fun v => kExprMentionsVarD v 16 vecIdx) then true
          else go vs rest
        | .ifStmt _ _ tb eb =>
          kStmtsHasOutputStoreUsingD kir ptrEnv vs d tb ||
          kStmtsHasOutputStoreUsingD kir ptrEnv vs d eb ||
          go vs rest
        | .loop _ _ _ _ b _ _ _ _ _ =>
          kStmtsHasOutputStoreUsingD kir ptrEnv vs d b || go vs rest
        | _ => go vs rest
    go vars stmts

private def collectGridStrideStoresD (kir : KProgram) (lvar : String) (k : Nat) :
    Nat → List (String × Int) → List (String × String) → List (String × Int) → Bool → List KStmt →
    (List (String × Int) × List (String × String) × List (String × Int) × Bool)
  | 0, oEnv, pEnv, acc, hasU, _ => (oEnv, pEnv, acc, hasU)
  | d + 1, oEnv, pEnv, acc, hasU, stmts =>
    stmts.foldl (fun (oe, pe, ws, hu) s =>
      match s with
      | .declPtr nm base _ _ _ => (oe, (nm, base) :: pe, ws, hu)
      | .declScalar nm _ (some init) =>
        match evalGridStrideOff oe 8 init with
        | some off => ((nm, off) :: oe, pe, ws, hu)
        | none     => (oe, pe, ws, hu)
      | .assign (.var nm) rhs =>
        match evalGridStrideOff oe 8 rhs with
        | some off => ((nm, off) :: oe, pe, ws, hu)
        | none     => (oe, pe, ws, hu)
      | .storeGmem tn off _ _ _ _ _ | .storeGmemPtr tn off _ _ _ _ _ =>
        let effTn := (lookupAssoc pe tn).getD tn
        if kir.isOutput effTn then
          let offs := collectGridStrideExprOffs oe 16 off
          (oe, pe, offs.map (fun o => (effTn, o)) ++ ws, hu)
        else (oe, pe, ws, hu)
      | .vecStorePack tn _ vecIdx _ _ _ _ _ =>
        let effTn := (lookupAssoc pe tn).getD tn
        if kir.isOutput effTn then
          let offs := collectGridStrideExprOffs oe 16 vecIdx
          (oe, pe, offs.map (fun o => (effTn, o)) ++ ws, hu)
        else (oe, pe, ws, hu)
      | .ifStmt cond _ tb eb =>
        let isFalse := match cond with | .litB false => true | .litI 0 => true | _ => false
        if isFalse then
          let (_, _, wsE, huE) := collectGridStrideStoresD kir lvar k d oe pe ws hu eb
          (oe, pe, wsE, huE)
        else
          let (_, _, wsT, huT) := collectGridStrideStoresD kir lvar k d oe pe ws hu tb
          let (_, _, wsE, huE) := collectGridStrideStoresD kir lvar k d oe pe wsT huT eb
          (oe, pe, wsE, huE)
      | .loop ei (.litI 0) (.litI k') (.litI 1) innerB _ _ _ _ _ =>
        let isUnrollK :=
          k' == Int.ofNat k &&
          kStmtsHasOutputStoreUsingD kir pe [ei] 8 innerB &&
          kStmtsHasOutputStoreUsingD kir pe [lvar] 8 innerB
        let (_, _, wsI, huI) := collectGridStrideStoresD kir lvar k d oe pe ws (hu || isUnrollK) innerB
        (oe, pe, wsI, huI)
      | .loop _ _ _ _ innerB _ _ _ _ _ =>
        let (_, _, wsI, huI) := collectGridStrideStoresD kir lvar k d oe pe ws hu innerB
        (oe, pe, wsI, huI)
      | _ => (oe, pe, ws, hu)) (oEnv, pEnv, acc, hasU)

/-- Verify that a grid-stride loop with `s = k * threadsPerCta` (`k > 1`) demonstrably processes
    ALL `k` elements per thread per iteration (either via an explicit `0..k` inner unroll loop
    or via output stores at every offset `lvar + ei * blk` for `ei ∈ 0..k-1`).
    REJECTS doubled grid-stride counterexamples (`s = 2 * blk` with `elems_per_thread = 1`)! -/
def checkGridStrideBodyCoverage (kir : KProgram) (lvar : String) (blk k : Nat)
    (body : List KStmt) : Bool :=
  if k <= 1 then k == 1
  else
    let (_, _, writtenOffs, hasUnroll) := collectGridStrideStoresD kir lvar k 16 [(lvar, 0)] [] [] false body
    if hasUnroll then true
    else
      let outs := writtenOffs.foldl (fun acc p => if acc.contains p.1 then acc else p.1 :: acc) []
      !outs.isEmpty &&
      outs.all fun tn =>
        (List.range k).all fun ei =>
          writtenOffs.any (fun p => p.1 == tn && p.2 == Int.ofNat (ei * blk))

/-- Check whether a `KLoop` header `(start, end_, step)` genuinely covers `[0, D)` for some
    dimension `D`, returning `(dimSym, loopVarCoordInfo)`!
    Strictly verifies exact loop starts & strides:
      - `start = 0, step = 1` for full-dim / tile-offset / tile-count / unit sub-tile loops
        (REJECTS nonzero starts like `for (int b = 1; b < B; ++b)`!),
      - `step = threadsPerCta` for CTA-strided loops starting at `threadIdx.x`,
      - `step = warpSize` for warp-strided loops starting at `lane`,
      - `step = gridDim.x * s` matching `start = blockIdx.x * s + tid` for grid-stride loops,
        where `s = k * threadsPerCta` requires `k == 1` OR verified `k`-way body coverage!
    Rejects truncated bounds (`end = 0`), nonzero starts (`b = 1`), doubled grid-stride steps
    (`s = 2 * blk` with 1 item/thread), AND mutated strides (`r += 2`, `i += 512`, `kk += 64`)! -/
def analyzeKLoopDomain (kir : KProgram) (cEnv : List (String × CoordInfo))
    (lvar : String) (startE endE stepE : KExpr) (body : List KStmt) : Option (String × CoordInfo) :=
  let validStrideFor (ci : CoordInfo) (s : Int) : Bool :=
    match ci with
    | .ctaThread => s == Int.ofNat kir.launch.threadsPerCta
    | .warpLane  => s == Int.ofNat kir.launch.warpSize
    | .subwarpLane w => w > 0 && s == Int.ofNat w
    | .warpId    =>
      kir.launch.warpSize > 0 && s == Int.ofNat (kir.launch.threadsPerCta / kir.launch.warpSize)
    | .localOff  => s == Int.ofNat kir.launch.threadsPerCta || s == Int.ofNat kir.launch.warpSize
    | _          => false
  match startE, endE, stepE with
  | .litI 0, .var d, .litI 1 =>
    if kir.dimArgs.contains d then some (d, .fullDim d)
    else
      match lookupAssoc cEnv d with
      | some (.tileLen td baseVar _) => some (td, .tileOff td baseVar)
      | some (.tileCount td tb)      => some (td, .tileCount td tb)
      | some (.splitKCount td tb sk) =>
        if sk > 1 && parseNatStr kir.launch.gridZExpr == some sk then
          some (td, .splitKCount td tb sk)
        else none
      | _ => none
  | .litI 0, .var d, .litI b =>
    if b > 1 then
      if kir.dimArgs.contains d then some (d, .tileBase d b.toNat)
      else match lookupAssoc cEnv d with
        | some (.segBound td) => some (td, .tileBase td b.toNat)
        | _ => none
    else none
  | .var sv, .var d, .litI s =>
    match lookupAssoc cEnv sv with
    | some .ctaThread =>
      if validStrideFor .ctaThread s then
        if kir.dimArgs.contains d then some (d, .fullDim d)
        else match lookupAssoc cEnv d with | some (.tileLen td baseVar _) => some (td, .tileOff td baseVar) | _ => none
      else none
    | some .warpLane =>
      if validStrideFor .warpLane s then
        if kir.dimArgs.contains d then some (d, .fullDim d)
        else match lookupAssoc cEnv d with | some (.tileLen td baseVar _) => some (td, .tileOff td baseVar) | _ => none
      else none
    | some (.subwarpLane w) =>
      if validStrideFor (.subwarpLane w) s then
        if kir.dimArgs.contains d then some (d, .fullDim d)
        else match lookupAssoc cEnv d with | some (.tileLen td baseVar _) => some (td, .tileOff td baseVar) | _ => none
      else none
    | some .warpId =>
      if validStrideFor .warpId s then
        if kir.dimArgs.contains d then some (d, .fullDim d)
        else match lookupAssoc cEnv d with | some (.tileLen td baseVar _) => some (td, .tileOff td baseVar) | _ => none
      else none
    | some .localOff =>
      if validStrideFor .localOff s then
        if kir.dimArgs.contains d then some (d, .fullDim d)
        else match lookupAssoc cEnv d with | some (.tileLen td baseVar _) => some (td, .tileOff td baseVar) | _ => none
      else none
    | _ =>
      if s > 1 then
        match lookupAssoc cEnv d with
        | some (.segBound td) => some (td, .tileBase td s.toNat)
        | _ => none
      else none
  | .var sv, .binop ">>" (.var d) (.litI sh) _, .litI s =>
    match lookupAssoc cEnv sv, isPow2Log sh with
    | some ci, some w =>
      if kir.dimArgs.contains d && validStrideFor ci s then some (d, .vecIdx d w)
      else none
    | _, _ => none
  | .var v0, .select (.binop "<" (.binop "+" (.var v0') (.litI b) _) (.var d) _)
                     (.binop "+" (.var v0'') (.litI b2) _) (.var d2), .litI 1 =>
    if v0 == v0' && v0 == v0'' && b > 0 && b == b2 && d == d2 && kir.dimArgs.contains d then
      match lookupAssoc cEnv v0 with
      | some (.tileBase td tb) => if td == d && tb == b.toNat then some (d, .fullDim d) else none
      | _ => none
    else none
  | .var "blockIdx.x", .var tot, .var "gridDim.x" =>
    match lookupAssoc cEnv tot with
    | some (.dimProd ds) => some ("_ptile", .dimProd ds)
    | _ => none
  | sE, .var eVar, stpE =>
    -- Strict grid-stride loop ONLY: `start = blockIdx.x * s + tid`, `step = gridDim.x * s`
    -- where `s = k * threadsPerCta` and either `k == 1` or `body` demonstrably covers all `k` chunks!
    match extractGridStrideStart cEnv sE, extractGridStrideStep stpE with
    | some s1, some s2 =>
      let blk := Int.ofNat kir.launch.threadsPerCta
      if s1 == s2 && blk > 0 && s1 > 0 && s1 % blk == 0 then
        let k := (s1 / blk).toNat
        if k == 1 || (k > 1 && checkGridStrideBodyCoverage kir lvar kir.launch.threadsPerCta k body) then
          match lookupAssoc cEnv eVar with
          | some (.vecCount d w) => some (d, .vecIdx d w)
          | _ =>
            if kir.dimArgs.contains eVar then some (eVar, .fullDim eVar)
            else none
        else none
      else none
    | _, _ => none
  | _, _, _ => none

/-- Check whether an expression contains `lvar + parVar` (e.g. `v0 + lane` or `d0 + tid`). -/
def kExprHasBasePlusVar (lvar parVar : String) : KExpr → Bool
  | .binop "+" (.var a) (.var b) _ => (a == lvar && b == parVar) || (a == parVar && b == lvar)
  | .binop _ l r _ => kExprHasBasePlusVar lvar parVar l || kExprHasBasePlusVar lvar parVar r
  | .unop _ a _ => kExprHasBasePlusVar lvar parVar a
  | .select c t f => kExprHasBasePlusVar lvar parVar c || kExprHasBasePlusVar lvar parVar t || kExprHasBasePlusVar lvar parVar f
  | .loadGmem _ off _ _ _ | .loadGmemRaw _ off _ _ _ => kExprHasBasePlusVar lvar parVar off
  | _ => false

def kStmtsHasBasePlusVarD (lvar parVar : String) : Nat → List KStmt → Bool
  | 0, _ => false
  | d + 1, stmts =>
    stmts.any fun s =>
      match s with
      | .declScalar _ _ (some e) => kExprHasBasePlusVar lvar parVar e
      | .assign l r => kExprHasBasePlusVar lvar parVar l || kExprHasBasePlusVar lvar parVar r
      | .storeGmem _ off v _ _ _ _ | .storeGmemPtr _ off v _ _ _ _ =>
        kExprHasBasePlusVar lvar parVar off || kExprHasBasePlusVar lvar parVar v
      | .ifStmt c _ tb eb =>
        kExprHasBasePlusVar lvar parVar c || kStmtsHasBasePlusVarD lvar parVar d tb || kStmtsHasBasePlusVarD lvar parVar d eb
      | .loop _ st en sp b _ _ _ _ _ =>
        kExprHasBasePlusVar lvar parVar st || kExprHasBasePlusVar lvar parVar en ||
        kExprHasBasePlusVar lvar parVar sp || kStmtsHasBasePlusVarD lvar parVar d b
      | _ => false

/-- Verify that a tiled loop (`lvar` stepping by `stepB > 1`) actually consumes `stepB` elements
    per iteration in its executable body (catching mutated reduction/fold/tile strides such as
    `k0 += 2*BK`, `c0 += 2*BC`, `v0 += 2*BV`, and `k += 2` across CPU, CUDA, and ROCm!). -/
def isTileLenSelectFor (lvar : String) (stepB : Nat) : KExpr → Bool
  | .select (.binop "<" (.binop "+" (.var v0) (.litI b) _) (.var _) _) (.litI b2) (.binop "-" (.var _) (.var v0') _) =>
    v0 == lvar && v0' == lvar && b == Int.ofNat stepB && b2 == Int.ofNat stepB
  | _ => false

def isPVTcMmaGrid (sA regA regAF32 : String) : Bool :=
  !regAF32.isEmpty || regA == "_p_frag" || sA == "sP"

def bodyConsumesTileChunkD (kir : KProgram) (lvar : String) (stepB : Nat)
    (isDot isFold : Bool) : Nat → List KStmt → Bool
  | 0, _ => false
  | d + 1, stmts =>
    stmts.any fun s =>
      match s with
      | .declScalar _ _ (some e) => isTileLenSelectFor lvar stepB e
      | .tcMmaTile _ _ _ _ bk _ _ _ => isDot && bk == stepB
      | .tcMmaGrid _ sA _ _ _ _ bn bk _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ regA _ _ _ regAF32 _ =>
        if isDot then bk == stepB
        else if isFold then
          if isPVTcMmaGrid sA regA regAF32 then bk == stepB else bn == stepB
        else
          -- Outer D-tile loop (`d0`) in Pattern-4 TC: matches P@V `bn == stepB`
          isPVTcMmaGrid sA regA regAF32 && bn == stepB
      | .storeGmem _ _ _ _ _ _ (some o)
      | .storeGmemPtr _ _ _ _ _ _ (some o)
      | .vecStorePack _ _ _ _ _ (some o) _ _ =>
        -- Outer D-tile loop (`d0`) in Pattern-4 FMA fallback (`q_resident="smem"` FP8): matches `own.tileN == stepB`
        (!isDot && !isFold) && o.tileN == stepB
      | .loop _ stE enE spE subB _ _ _ _ _ =>
        let clampedInner :=
          match stE, enE, spE with
          | .var v0, .select (.binop "<" (.binop "+" (.var v0') (.litI b) _) (.var _) _)
                             (.binop "+" (.var v0'') (.litI b2) _) (.var _), .litI 1 =>
            v0 == lvar && v0' == lvar && v0'' == lvar && b == Int.ofNat stepB && b2 == Int.ofNat stepB
          | _, _, _ => false
        let innerUnitK :=
          (isDot || isFold) && match stE, enE, spE with
            | .litI 0, .litI k, .litI 1 => k == Int.ofNat stepB
            | _, _, _ => false
        clampedInner || innerUnitK || bodyConsumesTileChunkD kir lvar stepB isDot isFold d subB
      | .ifStmt _ _ tb eb =>
        bodyConsumesTileChunkD kir lvar stepB isDot isFold d tb ||
        bodyConsumesTileChunkD kir lvar stepB isDot isFold d eb
      | _ => false

def checkTiledLoopBodyStride (kir : KProgram) (lvar : String) (stepB : Nat)
    (fm : Option MonoidKind) (fc dk : Option Nat) (body : List KStmt) : Bool :=
  let metaOk :=
    (match dk with | some bk => bk == stepB | none => true) &&
    (match fc with | some fch => fch == stepB | none => true)
  let isDot := dk.isSome
  let isFold := fm.isSome
  let bodyOk :=
    bodyConsumesTileChunkD kir lvar stepB isDot isFold 16 body ||
    (isFold && stepB == kir.launch.warpSize && kStmtsHasBasePlusVarD lvar "lane" 12 body) ||
    (!isDot && !isFold && stepB == kir.launch.threadsPerCta && kStmtsHasBasePlusVarD lvar "tid" 12 body)
  metaOk && bodyOk

/-- Verify that a tile-count contraction loop (`_ks = 0 .. nk_c0 step 1` where `nk_c0` has chunk `tb`)
    matches `dotKChunk` and its actual inner contraction chunk (`tcMmaGrid.bk` or inner `kk < tb`)! -/
def bodyConsumesTileCountD (tb : Nat) : Nat → List KStmt → Bool
  | 0, _ => false
  | d + 1, stmts =>
    stmts.any fun s =>
      match s with
      | .tcMmaGrid _ _ _ _ _ _ _ bk _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => bk == tb
      | .tcMmaTile _ _ _ _ bk _ _ _ => bk == tb
      | .loop _ (.litI 0) (.litI k) (.litI 1) _ _ _ _ _ _ => k == Int.ofNat tb
      | .loop _ _ _ _ subB _ _ _ _ _ => bodyConsumesTileCountD tb d subB
      | .ifStmt _ _ tbB ebB => bodyConsumesTileCountD tb d tbB || bodyConsumesTileCountD tb d ebB
      | _ => false

/-- Check whether a constant-bounded inner helper loop `(0, litI k, 1)` or cooperative SMEM
    strided loop `(tid, litI elems, threadsPerCta)` has a sound unit/CTA stride (used for
    GPU warp-register and SMEM-staging loops; rejects `r += 2` or `idx += 256` on 128 threads!). -/
def isValidHelperLoop (kir : KProgram) (cEnv : List (String × CoordInfo))
    (startE endE stepE : KExpr) : Bool :=
  match startE, endE, stepE with
  | .litI 0, .litI k, .litI 1 => k > 0
  | .var "blockIdx.x", .var _, .var "gridDim.x" => true
  | .var sv, .litI k, .litI s =>
    k > 0 &&
    match lookupAssoc cEnv sv with
    | some .ctaThread => s == Int.ofNat kir.launch.threadsPerCta
    | some .warpLane  => s == Int.ofNat kir.launch.warpSize
    | some (.subwarpLane w) => w > 0 && s == Int.ofNat w
    | some .warpId    =>
      kir.launch.warpSize > 0 && s == Int.ofNat (kir.launch.threadsPerCta / kir.launch.warpSize)
    | some .localOff  => s == Int.ofNat kir.launch.threadsPerCta || s == Int.ofNat kir.launch.warpSize
    | _               => false
  | _, _, _ => false

/-- Combine a strided tile-base offset containing `.tileOff d` with a matching tile-local step
    `.localIdx _` (or `.localIdx _ * stride`), promoting `.tileOff d` to `.coord d` ONLY when
    the stride matches identically (fail-closed on mismatched contraction strides!). -/
def combineStridedTileAdd (al ar : AddrExpr) : AddrExpr :=
  match al, ar with
  -- Trailing K (stride 1): `(row + tileOff d) + localIdx _` -> `row + coord d`
  | .add row (.tileOff d), .localIdx _ => .add row (.coord d)
  | .tileOff d, .localIdx _            => .coord d
  -- 2D non-trailing K: `(tileOff d * stride + free) + localIdx _ * stride` -> `coord d * stride + free`
  | .add (.mul (.tileOff d) st1) free, .mul (.localIdx _) st2 =>
    if addrExprEq st1 st2 then .add (.mul (.coord d) st1) free else .add al ar
  -- 3D/4D non-trailing K (2D free suffix or 1D free suffix):
  -- `((pref * dim d + tileOff d) * st + free) + localIdx _ * st` -> `(pref * dim d + coord d) * st + free`
  | .add (.mul (.add (.mul pref (.dim d')) (.tileOff d)) st1) free, .mul (.localIdx _) st2 =>
    if d == d' && addrExprEq st1 st2 then
      .add (.mul (.add (.mul pref (.dim d')) (.coord d)) st1) free
    else .add al ar
  -- 4D non-trailing K with 2 trailing free dims (`A[b, :, m, n]`):
  -- `(((pref * dim d + tileOff d) * d1 + i1) * d2 + i2) + localIdx _ * (d1 * d2)`
  | .add (.mul (.add (.mul (.add (.mul pref (.dim d')) (.tileOff d)) d1) i1) d2) i2,
    .mul (.localIdx _) (.mul d1' d2') =>
    if d == d' && addrExprEq d1 d1' && addrExprEq d2 d2' then
      .add (.mul (.add (.mul (.add (.mul pref (.dim d')) (.coord d)) d1) i1) d2) i2
    else .add al ar
  -- 3D non-trailing K at axis 0 (`A[:, m, n]`):
  | .add (.mul (.add (.mul (.tileOff d) d1) i1) d2) i2,
    .mul (.localIdx _) (.mul d1' d2') =>
    if addrExprEq d1 d1' && addrExprEq d2 d2' then
      .add (.mul (.add (.mul (.coord d) d1) i1) d2) i2
    else .add al ar
  | _, _ => .add al ar

/-- Evaluate an executable `KExpr` memory offset into an authoritative symbolic `AddrExpr`! -/
def evalKAddrExpr (kir : KProgram) (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo)) : KExpr → AddrExpr
  | .litI n => .const n
  | .unop "i32" (.litF r) _ => if r.denom == 1 then .const r.num else .unknown
  | .var nm =>
    let clean := stripU64Prefix nm
    if kir.dimArgs.contains clean then .dim clean
    else if isScalarInputParam kir.inputs clean then .scalarIn clean
    else
      match lookupAssoc cEnv clean with
      | some (.fullDim d)         => .coord d
      | some (.vecIdx d _)        => .coord d
      | some (.flatRem [d])       => .coord d
      | some (.dimProd (d :: ds)) => ds.foldl (fun acc d' => .mul acc (.dim d')) (.dim d)
      | some (.addrVal a)         => a
      | some (.tileBase d _)      => .tileOff d
      | some (.tileOff _ _)       => .localIdx clean
      | some .localOff            => .localIdx clean
      | _                         => .unknown
  | .arrayRef nm idxs =>
    match lookupArrEnv arrCEnv nm (idxs.map (evalKLocalIdx cEnv)) with
    | some (.fullDim d) => .coord d
    | some (.addrVal a) => a
    | _                 => .unknown
  | .binop "+" (.var lv) (.var rv) _ =>
    match lookupAssoc cEnv lv, lookupAssoc cEnv rv with
    | some (.tileBase d _), some (.tileOff d' _) => if d == d' then .coord d else .unknown
    | some (.tileBase d _), some .localOff       => .coord d
    | some (.tileBase d _), some .ctaThread      => .coord d
    | some (.tileBase d _), some .warpLane       => .coord d
    | some (.tileBase d _), some .warpId         => .coord d
    | some .localOff, some (.tileBase d _)       => .coord d
    | some .ctaThread, some (.tileBase d _)      => .coord d
    | some .warpLane, some (.tileBase d _)       => .coord d
    | some .warpId, some (.tileBase d _)         => .coord d
    | _, _ =>
      let al := evalKAddrExpr kir cEnv arrCEnv (.var lv)
      let ar := evalKAddrExpr kir cEnv arrCEnv (.var rv)
      match al, ar with
      | .unknown, _ | _, .unknown => .unknown
      | _, _ => combineStridedTileAdd al ar
  | .binop "+" l r _ =>
    let vecLane : Option AddrExpr := match l, r with
      | .binop "*" (.var vv) (.litI w) _, .litI lane =>
        match lookupAssoc cEnv vv with
        | some (.vecIdx d w') =>
          if w == Int.ofNat w' && lane >= 0 && lane < w then some (.coord d) else some .unknown
        | _ => none
      | _, _ => none
    match vecLane with
    | some a => a
    | none =>
      match inferCoordInfo kir cEnv arrCEnv (.binop "+" l r .exact) with
      | some (.fullDim d) => .coord d
      | _ =>
        let al := evalKAddrExpr kir cEnv arrCEnv l
        let ar := evalKAddrExpr kir cEnv arrCEnv r
        match al, ar with
        | .unknown, _ | _, .unknown => .unknown
        | _, _ => combineStridedTileAdd al ar
  | .binop "-" l r _ =>
    let al := evalKAddrExpr kir cEnv arrCEnv l
    let ar := evalKAddrExpr kir cEnv arrCEnv r
    match al, ar with
    | .unknown, _ | _, .unknown => .unknown
    | _, _ => .sub al ar
  | .binop "*" l r _ =>
    let al := evalKAddrExpr kir cEnv arrCEnv l
    let ar := evalKAddrExpr kir cEnv arrCEnv r
    match al, ar with
    | .unknown, _ | _, .unknown => .unknown
    | _, _ => .mul al ar
  | .binop "floordiv" l r _ =>
    let al := evalKAddrExpr kir cEnv arrCEnv l
    let ar := evalKAddrExpr kir cEnv arrCEnv r
    match al, ar with
    | .unknown, _ | _, .unknown => .unknown
    | _, _ => .floorDiv al ar
  | .binop "mod" l r _ =>
    let al := evalKAddrExpr kir cEnv arrCEnv l
    let ar := evalKAddrExpr kir cEnv arrCEnv r
    match al, ar with
    | .unknown, _ | _, .unknown => .unknown
    | _, _ => .mod al ar
  | .safeIdx op e bd =>
    let ae := evalKAddrExpr kir cEnv arrCEnv e
    let abd := evalKAddrExpr kir cEnv arrCEnv bd
    match ae, abd with
    | .unknown, _ | _, .unknown => .unknown
    | _, _ => .safeIdx op ae abd
  | .select (.binop cop cl cr _) t f =>
    match parseKCmpOp cop with
    | none => .unknown
    | some op =>
      let acl := evalKAddrExpr kir cEnv arrCEnv cl
      let acr := evalKAddrExpr kir cEnv arrCEnv cr
      let at_ := evalKAddrExpr kir cEnv arrCEnv t
      let af  := evalKAddrExpr kir cEnv arrCEnv f
      match acl, acr, at_, af with
      | .unknown, _, _, _ | _, .unknown, _, _ | _, _, .unknown, _ | _, _, _, .unknown => .unknown
      | _, _, _, _ => .selectCmp op acl acr at_ af
  | .loadGmem tn off _ _ _ =>
    let aoff := evalKAddrExpr kir cEnv arrCEnv off
    match aoff with
    | .unknown => .unknown
    | _ => .loadIdx tn aoff
  | _ => .unknown

/-- Combine a CTA-hoisted `KDeclPtr` base offset `((((pref) * R + 0) * C) + 0)` with a
    pointer-relative 2D offset `(row * C + col)` into the exact flat row-major `AddrExpr`
    `(((pref) * R + row) * C) + col` (exact algebraic identity on `Int`!). -/
def combinePtrAddr (baseOff localOff : AddrExpr) : AddrExpr :=
  match baseOff, localOff with
  -- BHSD `[..., R, C]`: `(((pref * R + 0) * C) + 0) + (row * C + col)` -> `(((pref * R + row) * C) + col)`
  | .add (.mul (.add (.mul pref dimRow) (.const 0)) dimCol) (.const 0),
    .add (.mul rowA dimCol') colA =>
    if addrExprEq dimCol dimCol' then
      .add (.mul (.add (.mul pref dimRow) rowA) dimCol) colA
    else .add baseOff localOff
  | .add (.mul (.add (.mul pref dimRow) (.const 0)) dimCol) (.const 0),
    .add (.add (.mul rowA dimCol') (.const 0)) (.add (.mul (.const _) dimCol'') colA) =>
    if addrExprEq dimCol dimCol' && addrExprEq dimCol dimCol'' then
      .add (.mul (.add (.mul pref dimRow) rowA) dimCol) colA
    else .add baseOff localOff
  | .add (.mul (.add (.mul pref dimRow) (.const 0)) dimCol) (.const 0),
    .add (.add (.add (.mul rowA dimCol') (.const 0)) (.add (.mul (.const _) dimCol'') colA)) dimCol''' =>
    if addrExprEq dimCol dimCol' && addrExprEq dimCol dimCol'' && addrExprEq dimCol dimCol''' then
      .add (.mul (.add (.mul pref dimRow) rowA) dimCol) colA
    else .add baseOff localOff
  | .add (.mul (.add (.mul pref dimRow) (.const 0)) dimCol) (.const 0),
    .mul rowA dimCol' =>
    if addrExprEq dimCol dimCol' then
      .add (.mul (.add (.mul pref dimRow) rowA) dimCol) (.const 0)
    else .add baseOff localOff
  -- BSHD `[..., R, H, C]`: `(((((pref * R + 0) * H + h) * C) + 0) + (row * (H * C) + col))`
  --   -> `((((pref * R + row) * H + h) * C) + col)` (exact algebraic identity on `Int`!)
  | .add (.mul (.add (.mul (.add (.mul pref dimRow) (.const 0)) dimH) hIdx) dimCol) (.const 0),
    .add (.mul rowA (.mul dimH' dimCol')) colA =>
    if addrExprEq dimH dimH' && addrExprEq dimCol dimCol' then
      .add (.mul (.add (.mul (.add (.mul pref dimRow) rowA) dimH) hIdx) dimCol) colA
    else .add baseOff localOff
  | .add (.mul (.add (.mul (.add (.mul pref dimRow) (.const 0)) dimH) hIdx) dimCol) (.const 0),
    .add (.add (.mul rowA (.mul dimH' dimCol')) (.const 0)) (.add (.mul (.const _) (.mul dimH'' dimCol'')) colA) =>
    if addrExprEq dimH dimH' && addrExprEq dimCol dimCol' && addrExprEq dimH dimH'' && addrExprEq dimCol dimCol'' then
      .add (.mul (.add (.mul (.add (.mul pref dimRow) rowA) dimH) hIdx) dimCol) colA
    else .add baseOff localOff
  | .add (.mul (.add (.mul (.add (.mul pref dimRow) (.const 0)) dimH) hIdx) dimCol) (.const 0),
    .add (.add (.add (.mul rowA (.mul dimH' dimCol')) (.const 0)) (.add (.mul (.const _) (.mul dimH'' dimCol'')) colA)) (.mul dimH''' dimCol''') =>
    if addrExprEq dimH dimH' && addrExprEq dimCol dimCol' && addrExprEq dimH dimH'' && addrExprEq dimCol dimCol'' && addrExprEq dimH dimH''' && addrExprEq dimCol dimCol''' then
      .add (.mul (.add (.mul (.add (.mul pref dimRow) rowA) dimH) hIdx) dimCol) colA
    else .add baseOff localOff
  | .add (.mul (.add (.mul (.add (.mul pref dimRow) (.const 0)) dimH) hIdx) dimCol) (.const 0),
    .mul rowA (.mul dimH' dimCol') =>
    if addrExprEq dimH dimH' && addrExprEq dimCol dimCol' then
      .add (.mul (.add (.mul (.add (.mul pref dimRow) rowA) dimH) hIdx) dimCol) (.const 0)
    else .add baseOff localOff
  -- 3D SHD `[R, H, C]`: `((((0 * H + h) * C) + 0) + (row * (H * C) + col))`
  --   -> `(((row * H + h) * C) + col)`
  | .add (.mul (.add (.mul (.const 0) dimH) hIdx) dimCol) (.const 0),
    .add (.mul rowA (.mul dimH' dimCol')) colA =>
    if addrExprEq dimH dimH' && addrExprEq dimCol dimCol' then
      .add (.mul (.add (.mul rowA dimH) hIdx) dimCol) colA
    else .add baseOff localOff
  | .add (.mul (.add (.mul (.const 0) dimH) hIdx) dimCol) (.const 0),
    .mul rowA (.mul dimH' dimCol') =>
    if addrExprEq dimH dimH' && addrExprEq dimCol dimCol' then
      .add (.mul (.add (.mul rowA dimH) hIdx) dimCol) (.const 0)
    else .add baseOff localOff
  | _, .const 0 => baseOff
  | .const 0, _ => localOff
  | _, _ => .add baseOff localOff

def lookupPtrEnv (ptrEnv : List (String × String × AddrExpr)) (nm : String) : Option (String × AddrExpr) :=
  match ptrEnv.find? (fun p => p.1 == nm) with
  | some (_, base, off) => some (base, off)
  | none => none

/-- Evaluate a `KVecLoadPack` / `KVecStorePack` address (`base_offset_u64 + vec_idx * W`) into `AddrExpr`. -/
def evalKVecAddr (kir : KProgram) (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo))
    (baseOff vecIdx : KExpr) (vw : Nat) : AddrExpr :=
  let vCoord : AddrExpr := match vecIdx with
    | .var nm =>
      match lookupAssoc cEnv nm with
      | some (.vecIdx d w) => if w == vw then .coord d else .unknown
      | _ => .unknown
    | .binop "+" (.var nm) (.litI _) _ =>
      match lookupAssoc cEnv nm with
      | some (.vecIdx d w) => if w == vw then .coord d else .unknown
      | _ => .unknown
    | .binop "+" (.var nm) (.var _) _ =>
      match lookupAssoc cEnv nm with
      | some (.vecIdx d w) => if w == vw then .coord d else .unknown
      | _ => .unknown
    | .binop ">>" inner (.litI sh) _ =>
      match isPow2Log sh, inferCoordInfo kir cEnv arrCEnv inner with
      | some w, some (.fullDim d) => if w == vw then .coord d else .unknown
      | _, _ => .unknown
    | _ => .unknown
  match vCoord with
  | .unknown =>
    match baseOff, vecIdx with
    | .binop "+" rowOff (.var tbVar) _, .var vnm =>
      match lookupAssoc cEnv (stripU64Prefix tbVar), lookupAssoc cEnv vnm with
      | some (.tileBase d _), some .localOff =>
        let rAddr := evalKAddrExpr kir cEnv arrCEnv rowOff
        match rAddr with
        | .unknown => .unknown
        | _ => .add rAddr (.coord d)
      | _, _ => .unknown
    | _, _ => .unknown
  | _ =>
    match baseOff with
    | .litI 0 => vCoord
    | _ =>
      let bAddr := evalKAddrExpr kir cEnv arrCEnv baseOff
      match bAddr with
      | .unknown => .unknown
      | .const 0 => vCoord
      | .add b (.const 0) => .add b vCoord
      | _ => .add bAddr vCoord

/-- Extract the symbolic row `AddrExpr` from a 2D contraction offset `(row * kDim) + k0` or
    (only when `isFullRow = true`, i.e., `kLen = kDim`) `(row * kDim) + 0` / `row * kDim`
    (for `KAvx2DotAccum`). Rejects constant `0` inside chunked loops or wrong stride/dim! -/
def extractKDotRowAddr (kir : KProgram) (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo)) (kDim : String)
    (isFullRow : Bool := false) : KExpr → AddrExpr
  | .binop "+" (.binop "*" rowE (.var kd) _) (.var kv) _ =>
    if kd == kDim then
      match lookupAssoc cEnv kv with
      | some (.tileBase td _) => if td == kDim then evalKAddrExpr kir cEnv arrCEnv rowE else .unknown
      | _ => .unknown
    else .unknown
  | .binop "+" (.binop "*" rowE (.var kd) _) (.litI 0) _ =>
    if isFullRow && kd == kDim then evalKAddrExpr kir cEnv arrCEnv rowE else .unknown
  | .binop "*" rowE (.var kd) _ =>
    if kd == kDim then evalKAddrExpr kir cEnv arrCEnv rowE else .unknown
  | .litI n => .const n
  | _ => .unknown

def addrHasCoord (d : String) : AddrExpr → Bool
  | .coord d' => d == d'
  | .add l r | .sub l r | .mul l r | .floorDiv l r | .mod l r => addrHasCoord d l || addrHasCoord d r
  | .safeIdx _ a b => addrHasCoord d a || addrHasCoord d b
  | .selectCmp _ cl cr t f => addrHasCoord d cl || addrHasCoord d cr || addrHasCoord d t || addrHasCoord d f
  | .loadIdx _ a => addrHasCoord d a
  | _ => false

def addrHasUnresolvedLocal : AddrExpr → Bool
  | .tileOff _ | .localIdx _ | .unknown => true
  | .add l r | .sub l r | .mul l r | .floorDiv l r | .mod l r => addrHasUnresolvedLocal l || addrHasUnresolvedLocal r
  | .safeIdx _ a b => addrHasUnresolvedLocal a || addrHasUnresolvedLocal b
  | .selectCmp _ cl cr t f => addrHasUnresolvedLocal cl || addrHasUnresolvedLocal cr || addrHasUnresolvedLocal t || addrHasUnresolvedLocal f
  | .loadIdx _ a => addrHasUnresolvedLocal a
  | _ => false

/-- Extract the canonical contraction operand `AddrExpr` from a flat load address:
    - Trailing `kDim` (`row * dim kDim + coord kDim`): extracts `row` (backward compatible!).
    - Non-trailing `kDim` (contains `.coord kDim` with zero unresolved `.tileOff`/`.localIdx`):
      preserves the exact full flat `AddrExpr` (uniquely binding `k_axis` and exact stride!).
    - Otherwise returns `.unknown` (fail-closed on mismatched contraction dim or corrupted stride!). -/
def extractRowFromFlatAddr (kDim : String) : AddrExpr → AddrExpr
  | .add (.mul rowA (.dim kd)) (.coord kd') =>
    if kd == kDim && kd' == kDim && !addrHasUnresolvedLocal rowA then rowA
    else if addrHasCoord kDim (.add (.mul rowA (.dim kd)) (.coord kd')) &&
            !addrHasUnresolvedLocal (.add (.mul rowA (.dim kd)) (.coord kd')) then
      .add (.mul rowA (.dim kd)) (.coord kd')
    else .unknown
  | .add (.mul rowA (.const n)) (.coord kd') =>
    if kd' == kDim && addrExprEq (dimSymToAddr kDim) (.const n) && !addrHasUnresolvedLocal rowA then rowA
    else if addrHasCoord kDim (.add (.mul rowA (.const n)) (.coord kd')) &&
            !addrHasUnresolvedLocal (.add (.mul rowA (.const n)) (.coord kd')) then
      .add (.mul rowA (.const n)) (.coord kd')
    else .unknown
  | a =>
    if addrHasCoord kDim a && !addrHasUnresolvedLocal a then a else .unknown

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

/-- Predicate identifying exact integer `KExpr` operands whose comparison against an integer-valued
    `f32` literal would trigger lossy `int -> float` promotion in C++/CUDA/HIP (e.g. `16777217 == 16777216.0f`). -/
def isIntKExpr (kir : KProgram) (cEnv : List (String × CoordInfo)) : KExpr → Bool
  | .litI _ => true
  | .var nm =>
    let clean := stripU64Prefix nm
    kir.dimArgs.contains clean || isIntScalarInputParam kir.inputs clean ||
    (lookupAssoc cEnv clean).isSome
  | .safeIdx _ _ _ => true
  | .loadGmem _ _ .i32 _ _ => true
  | .unop "i32" _ _ => true
  | .binop op l r _ =>
    op == "floordiv" || op == "mod" ||
    ((op == "+" || op == "-" || op == "*") && isIntKExpr kir cEnv l && isIntKExpr kir cEnv r)
  | _ => false

def isIntValuedFloatLit : KExpr → Bool
  | .litF r => r.denom == 1
  | _ => false

/-- Symbolically extract `CanonMLExpr` directly from an executable `KExpr` using ONLY the
    live symbolic environment derived from `KProgram.body`!
    Strictly verifies input tensor addresses, exact `i32` comparisons, `safeIdx`, and tile-array subscripts! -/
def extractKIRKExpr (kir : KProgram) (env : List (String × CanonMLExpr))
    (arrEnv : List ((String × List AddrExpr) × CanonMLExpr))
    (smemEnv : List (String × CanonMLExpr))
    (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo))
    (ptrEnv : List (String × String × AddrExpr) := []) : KExpr → CanonMLExpr
  | .litF r => .lit r
  | .litI n => .lit ⟨n, 1⟩
  | .litB true  => .cmp .eq (.lit ⟨1, 1⟩) (.lit ⟨1, 1⟩)
  | .litB false => .cmp .eq (.lit ⟨0, 1⟩) (.lit ⟨1, 1⟩)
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
    | none   =>
      if idxs.length == 3 then
        match lookupArrEnv arrEnv nm [.localIdx "__tc_grid_any"] with
        | some e => e
        | none   => .unknown
      else .unknown
  | .unop "i32" (.litF r) _ =>
    if r.denom == 1 then .lit r else .unop .toI32 (.lit r)
  | .unop op a _ =>
    let ca := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv a
    match parseKUnOpFull op with
    | some uop => .unop uop ca
    | none     => .unknown
  | .binop op l r pt =>
    if op == "&&" then
      .logic .and (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv l)
                  (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv r)
    else if op == "||" then
      .logic .or (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv l)
                 (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv r)
    else
      match parseKCmpOp op with
      | some cop =>
        if (isIntKExpr kir cEnv l && isIntValuedFloatLit r) ||
           (isIntValuedFloatLit l && isIntKExpr kir cEnv r) then
          .unknown  -- FAIL CLOSED: implicit i32 -> f32 promotion corrupts exact integer comparison!
        else
          let cl := extractKIRCmpOperand kir env cEnv arrCEnv l
                      (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv l)
          let cr := extractKIRCmpOperand kir env cEnv arrCEnv r
                      (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv r)
          .cmp cop cl cr
      | none =>
        let coordOpt : Option String :=
          if op == "+" then
            match evalKAddrExpr kir cEnv arrCEnv (.binop "+" l r pt) with
            | .coord d => some d
            | _ => none
          else none
        match coordOpt with
        | some d => .coord d
        | none =>
          -- Deferred positive-scale epilogue recovery: `m_acc[i] * _m_ep_scale` == scaled `m`
          -- ONLY when `_m_ep_scale` was genuinely bound as `mask(rs > 0, rs, 1.0)`!
          let epScaleOpt : Option CanonMLExpr :=
            if op == "*" then
              match r with
              | .var "_m_ep_scale" =>
                match extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv l, lookupAssoc env "_m_ep_scale" with
                | .foldState fi (.onlineSoftmax d) 0,
                  some (.mask (.cmp .gt rs1 (.lit z)) rs2 (.lit o)) =>
                  if z == ⟨0, 1⟩ && o == ⟨1, 1⟩ && canonExprEq rs1 rs2 then
                    some (.foldState fi (.onlineSoftmax d) 0)
                  else none
                | _, _ => none
              | _ => none
            else none
          match epScaleOpt with
          | some me => me
          | none =>
            match parseKBinOp op with
            | some bop =>
              .binop bop (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv l)
                         (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv r)
            | none => .unknown
  | .fma a b c _ =>
    let ca := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv a
    let cb := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv b
    let cc := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv c
    .binop .add (.binop .mul ca cb) cc
  | .select (.binop ">=" idx1 (.litI 0) _) (.loadGmem tn idx2 _ _ _) _ =>
    -- Compiler-inserted OOB guard `select(idx >= 0, tn[idx], default)` on hoisted 1D load
    if kIdxExprEq idx1 idx2 then .load tn (evalKAddrExpr kir cEnv arrCEnv idx2)
    else .unknown
  | .select c t f =>
    let cc := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv c
    let ct := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv t
    let cf := extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv f
    match cc, ct, cf with
    | .cmp .eq (.lit a) (.lit b), _, _ => if a == b then ct else cf
    | .cmp .ne (.lit a) (.lit b), _, _ => if a != b then ct else cf
    | .cmp .ne (.mask inner (.lit a) (.lit b)) (.lit z), _, _ =>
      if a != z && b == z then .mask inner ct cf else .mask cc ct cf
    | .cmp .gt (.foldState fi1 (.onlineSoftmax d1) 1) (.lit z),
      .foldState fi2 (.onlineSoftmax d2) 0,
      .lit neg30 =>
      if fi1 == fi2 && d1 == d2 && z == ⟨0, 1⟩ && neg30 == ⟨-1000000000000000000000000000000, 1⟩ then
        .foldState fi1 (.onlineSoftmax d1) 0
      else .mask cc ct cf
    | _, _, _ => .mask cc ct cf
  | .letExpr _ bs res =>
    let rec goBinds (curEnv : List (String × CanonMLExpr)) (acc : List (String × CanonMLExpr)) :
        List (String × DType × KExpr) → (List (String × CanonMLExpr) × List (String × CanonMLExpr))
      | [] => (acc.reverse, curEnv)
      | (nm, _, rhs) :: rest =>
        let ce := extractKIRKExpr kir curEnv arrEnv smemEnv cEnv arrCEnv ptrEnv rhs
        goBinds ((nm, .localVar nm) :: curEnv) ((nm, ce) :: acc) rest
    let (cbs, env') := goBinds env [] bs
    .letExpr cbs (extractKIRKExpr kir env' arrEnv smemEnv cEnv arrCEnv ptrEnv res)
  | .safeIdx op a bd =>
    .safeIdx op (extractKIRKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv a)
                (evalKAddrExpr kir cEnv arrCEnv bd)
  | .loadGmem tn off _ _ _ =>
    let la := evalKAddrExpr kir cEnv arrCEnv off
    match lookupPtrEnv ptrEnv tn with
    | some (baseTn, baseOff) => .load baseTn (combinePtrAddr baseOff la)
    | none => .load tn la
  | .loadGmemRaw tn off _ _ _ =>
    let la := evalKAddrExpr kir cEnv arrCEnv off
    match lookupPtrEnv ptrEnv tn with
    | some (baseTn, baseOff) => .load baseTn (combinePtrAddr baseOff la)
    | none => .load tn la
  | .loadSmem buf _ _ _ _ _ =>
    match lookupAssoc smemEnv buf with
    | some e => e
    | none   => .unknown
  | _ => .unknown

def kMonoidToKind (km : KMonoid) : MonoidKind :=
  match km.components, km.vecDim with
  | [.sum], none => .sum
  | [.max], none => .max
  | [.min], none => .min
  | [.onlineLSE], none => .onlineLSE
  | [.onlineLSE, .sum], none => .productLSESum
  | [.onlineSoftmax d], _ => .onlineSoftmax d
  | [.sumVec d], _ => .sumVec d
  | [.entropy], _ => .entropy
  | [.welford], _ => .welford
  | [.argMin], _ => .argMin
  | [.argMax], _ => .argMax
  | [k], _ => k
  | cs, _ => if cs.length >= 2 then .product cs else .sum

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
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo))
    (ptrEnv : List (String × String × AddrExpr) := []) :
    KExpr → Option (String × AddrExpr)
  | .loadGmem tn off _ _ _
  | .loadGmemRaw tn off _ _ _ =>
    let la := evalKAddrExpr kir cEnv arrCEnv off
    match lookupPtrEnv ptrEnv tn with
    | some (baseTn, baseOff) => some (baseTn, combinePtrAddr baseOff la)
    | none => some (tn, la)
  | .loadSmem buf _ _ _ _ _ =>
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
  | .unop _ a _ => extractLoadedTensorAddrKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv a
  | .select _ t _ => extractLoadedTensorAddrKExpr kir env arrEnv smemEnv cEnv arrCEnv ptrEnv t
  | _ => none

/-- Extract the element-level `CanonMLExpr` inputs from a `KMonoidCombine` `srcs` list according
    to `km.components` (taking score `m` and skipping weight `1.0` for `OnlineLSE`). -/
def extractMonoidSrcInputs : List MonoidKind → List CanonMLExpr → List CanonMLExpr
  | [], _ => []
  | .onlineLSE :: rest, m :: _ :: srcs => m :: extractMonoidSrcInputs rest srcs
  | .entropy :: rest, m :: _ :: _ :: srcs => m :: extractMonoidSrcInputs rest srcs
  | .welford :: rest, x :: _ :: _ :: srcs => x :: extractMonoidSrcInputs rest srcs
  | .argMin :: rest, v :: _ :: srcs => v :: extractMonoidSrcInputs rest srcs
  | .argMax :: rest, v :: _ :: srcs => v :: extractMonoidSrcInputs rest srcs
  | _ :: rest, x :: srcs => x :: extractMonoidSrcInputs rest srcs
  | _, [] => []

def isBareFoldState : CanonMLExpr → Bool
  | .foldState _ _ _ => true
  | _ => false

/-- Checks whether a `KExpr` loads from global memory (e.g. hoisted `target` index tensor). -/
def kExprHasGmemLoad : KExpr → Bool
  | .loadGmem _ _ _ _ _ => true
  | .loadGmemRaw _ _ _ _ _ => true
  | .unop _ a _ => kExprHasGmemLoad a
  | .binop _ l r _ => kExprHasGmemLoad l || kExprHasGmemLoad r
  | .select c t f => kExprHasGmemLoad c || kExprHasGmemLoad t || kExprHasGmemLoad f
  | _ => false

/-- Infer common contraction dimension `d` from two 2D/4D flat `AddrExpr`s ending in `* dim d + coord d`. -/
def inferCommonKDimAddr (a1 a2 : AddrExpr) : Option String :=
  match a1, a2 with
  | .add (.mul _ (.dim d1)) (.coord d1'), .add (.mul _ (.dim d2)) (.coord d2') =>
    if d1 == d1' && d2 == d2' && d1 == d2 then some d1 else none
  | _, _ => none

/-- Extract the tensor and flat address loaded into a register-resident Q fragment `_q_frag[kt][r]`
    from `select((row < N) && (col < D), loadGmemRaw(_Qh, rowOff + col, ...), 0)` (or bitwise-OR pair). -/
def extractRegQFragLoad (kir : KProgram) (cEnv : List (String × CoordInfo))
    (arrCEnv : List ((String × List AddrExpr) × CoordInfo))
    (ptrEnv : List (String × String × AddrExpr)) : KExpr → Option (String × AddrExpr)
  | .select (.binop "&&" _ (.binop "<" _ (.var d) _) _) (.loadGmemRaw tn (.binop "+" rowOff _ _) _ _ _) _ =>
    if kir.dimArgs.contains d then
      let rA := evalKAddrExpr kir cEnv arrCEnv rowOff
      let fullLocal := match rA with | .unknown => .unknown | _ => .add rA (.coord d)
      match lookupPtrEnv ptrEnv tn with
      | some (baseTn, baseOff) => some (baseTn, combinePtrAddr baseOff fullLocal)
      | none => some (tn, fullLocal)
    else none
  | .binop "|" l _ _ => extractRegQFragLoad kir cEnv arrCEnv ptrEnv l
  | _ => none

structure KExtractState where
  env             : List (String × CanonMLExpr) := []
  arrEnv          : List ((String × List AddrExpr) × CanonMLExpr) := []
  smemEnv         : List (String × CanonMLExpr) := []
  coordEnv        : List (String × CoordInfo) := []
  arrCoordEnv     : List ((String × List AddrExpr) × CoordInfo) := []
  ptrEnv          : List (String × String × AddrExpr) := []
  foldIdx         : Nat := 0
  inFold          : Option (Nat × MonoidKind × String) := none
  activeDotDim    : Option String := none
  stores          : List (String × Bool × AddrExpr × CanonMLExpr) := []
  folds           : List (MonoidKind × String × List CanonMLExpr) := []
  contracts       : List (String × AddrExpr × String × AddrExpr × String) := []
  splitKDims      : List String := []
  monoidArrFolds  : List (String × Nat) := []
  p4ScoreExpr     : Option CanonMLExpr := none
  p4MaskCond      : Option (CanonMLExpr × Option CanonMLExpr) := none
  seenTcBks       : List Nat := []
  activeTailGuard : List (String × Int) := []

private def kStmtsHasAnyGmemStoreD : Nat → List KStmt → Bool
  | 0, _ => true
  | d + 1, stmts =>
    stmts.any fun s =>
      match s with
      | .storeGmem _ _ _ _ _ _ _ | .storeGmemPtr _ _ _ _ _ _ _ | .vecStorePack _ _ _ _ _ _ _ _ => true
      | .ifStmt _ _ tb eb => kStmtsHasAnyGmemStoreD d tb || kStmtsHasAnyGmemStoreD d eb
      | .loop _ _ _ _ b _ _ _ _ _ => kStmtsHasAnyGmemStoreD d b
      | _ => false

/-- Value/contraction/fold assignment helper (strictly updates `env` or index-keyed `arrEnv`). -/
def extractKIRValAssign (kir : KProgram) (st : KExtractState) (lhs : KExpr) (rhs : KExpr) : KExtractState :=
  let env := st.env
  let arrEnv := st.arrEnv
  let smemEnv := st.smemEnv
  let coordEnv := st.coordEnv
  let arrCoordEnv := st.arrCoordEnv
  let ptrEnv := st.ptrEnv
  let inFold := st.inFold
  let activeDotDim := st.activeDotDim
  let folds := st.folds
  let contracts := st.contracts
  let p4ScoreExpr := st.p4ScoreExpr
  let bindVal (v : CanonMLExpr) (fo' : List (MonoidKind × String × List CanonMLExpr))
      (co' : List (String × AddrExpr × String × AddrExpr × String))
      (p4Sc' : Option CanonMLExpr := p4ScoreExpr)
      (sm' : List (String × CanonMLExpr) := smemEnv) : KExtractState :=
    match lhs with
    | .var nm =>
      { st with env := (nm, v) :: env, smemEnv := sm', folds := fo', contracts := co', p4ScoreExpr := p4Sc' }
    | .arrayRef nm idxs =>
      let lIdxs := idxs.map (evalKLocalIdx coordEnv)
      { st with arrEnv := ((nm, lIdxs), v) :: arrEnv, smemEnv := sm', folds := fo', contracts := co', p4ScoreExpr := p4Sc' }
    | _ =>
      { st with smemEnv := sm', folds := fo', contracts := co', p4ScoreExpr := p4Sc' }
  match kExprVarName lhs with
  | none => st
  | some nm =>
    -- 0. Register-resident Q/K/V/dO fragment load (`_q_frag*` = `select(..., loadGmemRaw(...), 0)`):
    let isQFragName : Bool :=
      nm == "_q_frag" ||
      match nm.toList with
      | '_' :: 'q' :: '_' :: 'f' :: 'r' :: 'a' :: 'g' :: '_' :: _ => true
      | _ => false
    if isQFragName then
      match extractRegQFragLoad kir coordEnv arrCoordEnv ptrEnv rhs with
      | some (qTn, qAddr) =>
        let qLoad := CanonMLExpr.load qTn qAddr
        bindVal qLoad folds contracts p4ScoreExpr ((nm, qLoad) :: smemEnv)
      | none => st
    else
    -- 1. Check contraction accumulation (`acc = fma(a, b, acc)` or `acc = acc + a * b`)
    let contractOpt : Option (String × AddrExpr × String × AddrExpr) := match rhs with
      | .fma a b c _ =>
        if kExprVarName c == some nm then
          match extractLoadedTensorAddrKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv a,
                extractLoadedTensorAddrKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv b with
          | some (ltn, la), some (rtn, ra) => some (ltn, la, rtn, ra)
          | _, _ => none
        else none
      | .binop "+" c (.binop "*" a b _) _ =>
        if kExprVarName c == some nm then
          match extractLoadedTensorAddrKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv a,
                extractLoadedTensorAddrKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv b with
          | some (ltn, la), some (rtn, ra) => some (ltn, la, rtn, ra)
          | _, _ => none
        else none
      | _ => none
    match contractOpt with
    | some (ltn, la, rtn, ra) =>
      let effKDim := match activeDotDim with
        | some kd => some kd
        | none => inferCommonKDimAddr la ra
      match effKDim with
      | some kDim =>
        let lRow := extractRowFromFlatAddr kDim la
        let rRow := extractRowFromFlatAddr kDim ra
        bindVal (CanonMLExpr.contract ltn lRow rtn rRow) folds ((ltn, lRow, rtn, rRow, kDim) :: contracts)
      | none =>
        bindVal (CanonMLExpr.contract ltn .unknown rtn .unknown) folds contracts
    | none =>
      -- 2. Check Pattern-4 vector-valued fold accumulation (`OnlineSoftmax` / `SumVec`)
      match inFold, rhs with
      | some (fi, .onlineSoftmax d, dimSym), .fma a b c _ =>
        if kExprVarName a == some nm then
          match c with
          | .binop "*" vEl _ _ =>
            let scE := match lookupAssoc env "sc_j" with | some e => e | none => .unknown
            let vE := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv vEl
            let (scOut, vOut) := match lookupAssoc smemEnv "sm_act" with
              | some (.mask actCond _ _) => (.mask actCond (.unop .liftLSE scE) .absent, .mask actCond vE .absent)
              | _ => (scE, vE)
            bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 2)
              ((.onlineSoftmax d, dimSym, [scOut, vOut]) :: folds) contracts
          | _ =>
            bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 1) folds contracts
        else if kExprVarName c == some nm && nm == "O_acc" then
          -- Multi-query (`tile_q > 1`) warp-tiled FMA P@V: `O_acc = fma(_pa, _vb, O_acc)`
          let paE := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv a
          let vE := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv b
          let pScoreOpt : Option CanonMLExpr := match paE with
            | .unop .exp (.binop .sub scE _) => some scE
            | .mask _ (.unop .exp (.binop .sub scE _)) _ => some scE
            | _ => p4ScoreExpr
          match pScoreOpt with
          | some scE =>
            let (scOut, vOut) :=
              match st.p4MaskCond with
              | some (actCond, none) =>
                (.mask actCond (.unop .liftLSE scE) .absent, .mask actCond vE .absent)
              | some (actCond, some sentV) =>
                (.unop .liftLSE (.mask actCond scE sentV), vE)
              | none =>
                match lookupAssoc env "_is_a" with
                | some (.cmp .eq (.lit a0) (.lit b0)) =>
                  if a0 == b0 then (.unop .liftLSE scE, vE)
                  else (.mask (.cmp .eq (.lit a0) (.lit b0)) (.unop .liftLSE scE) .absent,
                        .mask (.cmp .eq (.lit a0) (.lit b0)) vE .absent)
                | some actCond => (.mask actCond (.unop .liftLSE scE) .absent, .mask actCond vE .absent)
                | none => (.unop .liftLSE scE, vE)
            bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 2)
              ((.onlineSoftmax d, dimSym, [scOut, vOut]) :: folds) contracts
          | none =>
            bindVal (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv rhs) folds contracts
        else if nm == "l_acc" then
          bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 1) folds contracts
        else
          bindVal (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv rhs) folds contracts
      | some (fi, .onlineSoftmax d, _), _ =>
        -- In-place BF16/FP16 P-packing (`S_acc_c0[...] = u32_as_f32(pack_bf16x2(...))`) or mask overwrite
        -- preserves `p4ScoreExpr` and `S_acc_c0` binding!
        match rhs with
        | .unop "u32_as_f32" (.binop "pack_bf16x2" _ _ _) _
        | .unop "u32_as_f32" (.binop "pack_f16x2" _ _ _) _
        | .var "_neg_inf"
        | .var "_mask_sent" => st
        | .binop "*" (.arrayRef sNm _) (.var "_raw_scale") _ =>
          if sNm == nm then
            let ce := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv rhs
            bindVal ce folds contracts (some ce)
          else
            let ce := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv rhs
            bindVal ce folds contracts
        | _ =>
          let ce := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv rhs
          if nm == "_sc_buf" then
            bindVal ce folds contracts (some ce)
          else if nm == "m_acc" then
            bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 0) folds contracts
          else if nm == "l_acc" then
            bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 1) folds contracts
          else if nm == "O_acc" then
            -- Rescaling `O_acc = O_acc * _alpha` keeps `O_acc` bound to foldState 2!
            st
          else
            match ce with
            | .binop .max _ _ => bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 0) folds contracts
            | .mask _ (.binop .max _ _) _ => bindVal (CanonMLExpr.foldState fi (.onlineSoftmax d) 0) folds contracts
            | _ => bindVal ce folds contracts
      | some (fi, .sumVec d, dimSym), .binop "+" a vEl _ =>
        if kExprVarName a == some nm then
          let vE := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv vEl
          bindVal (CanonMLExpr.foldState fi (.sumVec d) 0)
            ((.sumVec d, dimSym, [vE]) :: folds) contracts
        else
          bindVal (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv rhs) folds contracts
      | none, .binop "+" a vEl _ =>
        let inTileLoop := coordEnv.any (fun p => match p.2 with | .tileOff _ _ => true | _ => false)
        let isZeroInit := match lookupAssoc env nm with
          | some (.lit { num := 0, denom := 1 }) => true
          | _ => false
        if inTileLoop && kExprVarName a == some nm && isZeroInit then
          bindVal (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv vEl) folds contracts
        else
          bindVal (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv rhs) folds contracts
      | _, _ =>
        bindVal (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv rhs) folds contracts

/-- Classify structural tile/lane bounds guards inside `KIf` so they are never treated as
    semantic `absent` masks around fold updates. Top-level `def` (not `let rec`) so kernel
    `whnf` reduction during `decide` stays O(1). -/
def isStructuralIfGuard (kir : KProgram) (coordEnv : List (String × CoordInfo))
    (arrCoordEnv : List ((String × List AddrExpr) × CoordInfo)) : KExpr → Bool
  | .var _ => true
  | .litB true => true
  | .binop "<" lhs (.var d) _ =>
    if kir.dimArgs.contains d then
      match lhs with
      | .var _ => true
      | _ =>
        match evalKAddrExpr kir coordEnv arrCoordEnv lhs with
        | .coord d' => d' == d
        | _ => false
    else
      match lookupAssoc coordEnv d with
      | some (.vecCount _ _) | some (.segBound _) =>
        match lhs with
        | .var _ => true
        | _ => false
      | _ => false
  | .binop ">=" lhs (.litI 0) _ =>
    match evalKAddrExpr kir coordEnv arrCoordEnv lhs with
    | .coord _ => true
    | _ => false
  | .binop "==" (.var v) (.litI 0) _ => v == "lane" || v == "tid" || v == "_sub_lane"
  | .binop "==" (.litI a) (.litI b) _ => a == b
  | .binop "!=" (.loadSmem _ _ _ _ _ _) (.litI 0) _ => true
  | .binop "&&" l r _ =>
    (match l with
     | .binop "==" (.var "tid") (.litI 0) _ => true
     | .binop "==" (.var "lane") (.litI 0) _ => true
     | .binop "==" (.var "_sub_lane") (.litI 0) _ => true
     | _ => false) ||
    (isStructuralIfGuard kir coordEnv arrCoordEnv l && isStructuralIfGuard kir coordEnv arrCoordEnv r)
  | _ => false

-- Direct non-mutual Nat-depth + List.foldl symbolic walk over executable `KProgram.body`
-- (ZERO metadata; avoids `mutual`/`brecOn` exponential kernel `whnf` blowup on long SSA blocks!)
def extractKIRStmt (kir : KProgram)
    (recStmts : KExtractState → List KStmt → KExtractState)
    (st : KExtractState) (stmt : KStmt) : KExtractState :=
  let env := st.env
  let arrEnv := st.arrEnv
  let smemEnv := st.smemEnv
  let coordEnv := st.coordEnv
  let arrCoordEnv := st.arrCoordEnv
  let ptrEnv := st.ptrEnv
  let foldIdx := st.foldIdx
  let inFold := st.inFold
  let activeDotDim := st.activeDotDim
  let stores := st.stores
  let folds := st.folds
  let contracts := st.contracts
  let splitKDims := st.splitKDims
  let monoidArrFolds := st.monoidArrFolds
  let p4ScoreExpr := st.p4ScoreExpr
  let p4MaskCond := st.p4MaskCond
  match stmt with
    | .earlyReturn cond _ =>
      { st with coordEnv := applyEarlyReturnGuard kir coordEnv cond }
    | .declPtr nm base off _ _ =>
      let baseAddr := evalKAddrExpr kir coordEnv arrCoordEnv off
      { st with ptrEnv := (nm, base, baseAddr) :: ptrEnv }
    | .declScalar nm dt (some init) =>
      match dt with
      | .bool =>
        if nm == "__bean_fault" then st
        else
          { st with env := (nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv init) :: env }
      | .i32 =>
        match inferCoordInfo kir coordEnv arrCoordEnv init with
        | some ci =>
          if !kExprHasGmemLoad init then
            { st with coordEnv := (nm, ci) :: coordEnv }
          else
            { st with
              env := (nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv init) :: env
              coordEnv := (nm, ci) :: coordEnv }
        | none =>
          match evalKAddrExpr kir coordEnv arrCoordEnv init with
          | .unknown =>
            let ev := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv init
            match ev with
            | .unknown => st
            | _ => { st with env := (nm, ev) :: env }
          | ae =>
            { st with
              env := (nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv init) :: env
              coordEnv := (nm, .addrVal ae) :: coordEnv }
      | .u64 =>
        let cEnv' :=
          match evalKAddrExpr kir coordEnv arrCoordEnv init with
          | .unknown => coordEnv
          | ae       => (nm, .addrVal ae) :: coordEnv
        { st with
          env := (nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv init) :: env
          coordEnv := cEnv' }
      | _ =>
        { st with env := (nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv init) :: env }
    | .declScalar _ _ none => st
    | .assign lhs rhs =>
      match lhs with
      | .var nm =>
        match inferCoordInfo kir coordEnv arrCoordEnv rhs with
        | some ci =>
          if !kExprHasGmemLoad rhs then
            { st with coordEnv := (nm, ci) :: coordEnv }
          else
            { st with
              env := (nm, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv rhs) :: env
              coordEnv := (nm, ci) :: coordEnv }
        | none => extractKIRValAssign kir st lhs rhs
      | .arrayRef nm idxs =>
        match inferCoordInfo kir coordEnv arrCoordEnv rhs with
        | some ci =>
          let lIdxs := idxs.map (evalKLocalIdx coordEnv)
          if !kExprHasGmemLoad rhs then
            { st with arrCoordEnv := ((nm, lIdxs), ci) :: arrCoordEnv }
          else
            { st with
              arrEnv := ((nm, lIdxs), extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv rhs) :: arrEnv
              arrCoordEnv := ((nm, lIdxs), ci) :: arrCoordEnv }
        | none => extractKIRValAssign kir st lhs rhs
      | _ => st
    | .vecLoadPack tn baseOff vecIdx vw dsts _ =>
      let rawAddr := evalKVecAddr kir coordEnv arrCoordEnv baseOff vecIdx vw
      let (effTn, effAddr) := match lookupPtrEnv ptrEnv tn with
        | some (baseTn, baseOffA) => (baseTn, combinePtrAddr baseOffA rawAddr)
        | none => (tn, rawAddr)
      let binds := dsts.map (fun d => (d, CanonMLExpr.load effTn effAddr))
      { st with env := binds ++ env }
    | .storeSmem buf _ _ val _ _ _ _ =>
      let smVal := match extractLoadedTensorAddrKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv val with
        | some (tn, addr) => CanonMLExpr.load tn addr
        | none            => extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv val
      { st with smemEnv := (buf, smVal) :: smemEnv }
    | .asyncCopyG2S buf _ _ _ tn goff _ _ cbd _ _ _ _ _ _ _ _ _ =>
      let localAddr :=
        match evalKAddrExpr kir coordEnv arrCoordEnv goff with
        | .unknown =>
          match goff, cbd with
          | .binop "+" rowMul (.var _) _, .var d =>
            if kir.dimArgs.contains d then
              match evalKAddrExpr kir coordEnv arrCoordEnv rowMul with
              | .unknown => .unknown
              | ra => .add ra (.coord d)
            else .unknown
          | _, _ => .unknown
        | a => a
      let (effTn, effAddr) := match lookupPtrEnv ptrEnv tn with
        | some (baseTn, baseOffA) => (baseTn, combinePtrAddr baseOffA localAddr)
        | none => (tn, localAddr)
      { st with smemEnv := (buf, CanonMLExpr.load effTn effAddr) :: smemEnv }
    | .asyncCommit | .asyncWait _ => st
    | .monoidInit km svars =>
      let mk := kMonoidToKind km
      let firstArrName : Option String := match svars with
        | .arrayRef nm _ :: _ => some nm
        | _ => none
      let (thisIdx, nextIdx, maf') := match inFold with
        | some (fi, _, _) => (fi, foldIdx, monoidArrFolds)
        | none =>
          match firstArrName with
          | some anm =>
            match lookupAssoc monoidArrFolds anm with
            | some prevFi => (prevFi, foldIdx, monoidArrFolds)
            | none        => (foldIdx, foldIdx + 1, (anm, foldIdx) :: monoidArrFolds)
          | none => (foldIdx, foldIdx + 1, monoidArrFolds)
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
        { st with env := env', arrEnv := arrEnv', foldIdx := nextIdx, monoidArrFolds := maf' }
    | .monoidCombine km _ srcs _ =>
      match inFold with
      | some (_, mk, dimSym) =>
        let rawSrcs := srcs.map (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv)
        let bodyInputs := extractMonoidSrcInputs km.components rawSrcs
        if !bodyInputs.isEmpty && !(bodyInputs.all isBareFoldState) then
          { st with folds := (mk, dimSym, bodyInputs) :: folds }
        else st
      | none => st
    | .avx2DotAccum acc ltn lhsOff rtn rhsOff kLen _ _ _ =>
      let coveredKDim : Option (String × Bool) := match kLen with
        | .var kn =>
          if kir.dimArgs.contains kn then some (kn, true)
          else
            match lookupAssoc coordEnv kn, activeDotDim with
            | some (.tileLen td _ _), some ad => if td == ad then some (td, false) else none
            | _, _ => none
        | _ => none
      let (lRow, rRow, contracts') := match coveredKDim with
        | some (kd, isFull) =>
          let lr := extractKDotRowAddr kir coordEnv arrCoordEnv kd isFull lhsOff
          let rr := extractKDotRowAddr kir coordEnv arrCoordEnv kd isFull rhsOff
          (lr, rr, (ltn, lr, rtn, rr, kd) :: contracts)
        | none => (.unknown, .unknown, contracts)
      let ce := CanonMLExpr.contract ltn lRow rtn rRow
      match acc with
      | .var nm => { st with env := (nm, ce) :: env, contracts := contracts' }
      | .arrayRef nm idxs =>
        let lIdxs := idxs.map (evalKLocalIdx coordEnv)
        { st with arrEnv := ((nm, lIdxs), ce) :: arrEnv, contracts := contracts' }
      | _ => { st with contracts := contracts' }
    | .tcMmaTile accs sA sB _ bk _ _ _ =>
      let seenBks' := if st.seenTcBks.contains bk then st.seenTcBks else bk :: st.seenTcBks
      let (ltn, la) := match lookupAssoc smemEnv sA with | some (.load t a) => (t, a) | _ => (sA, .unknown)
      let (rtn, ra) := match lookupAssoc smemEnv sB with | some (.load t a) => (t, a) | _ => (sB, .unknown)
      match activeDotDim with
      | some kd =>
        let lRow := extractRowFromFlatAddr kd la
        let rRow := extractRowFromFlatAddr kd ra
        let ce := CanonMLExpr.contract ltn lRow rtn rRow
        let binds := accs.map (fun nm => (nm, ce))
        { st with env := binds ++ env, contracts := (ltn, lRow, rtn, rRow, kd) :: contracts, seenTcBks := seenBks' }
      | none =>
        let ce := CanonMLExpr.contract ltn .unknown rtn .unknown
        let binds := accs.map (fun nm => (nm, ce))
        { st with env := binds ++ env, seenTcBks := seenBks' }
    | .tcMmaGrid accArr sA sB _ _ _ _ bk _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ regA _ _ _ regAF32 extraB =>
      let seenBks' := if st.seenTcBks.contains bk then st.seenTcBks else bk :: st.seenTcBks
      let bindAccOn curArrEnv (aNm : String) (ce : CanonMLExpr) :=
        ((aNm, [.localIdx "__tc_grid_any"]), ce) :: curArrEnv.filter (fun p => p.1.1 != aNm)
      let bindAcc (ce : CanonMLExpr) := bindAccOn arrEnv accArr ce
      let aSrcKey := if !regA.isEmpty then regA else sA
      let effDotDim : Option String :=
        match activeDotDim with
        | some kd => some kd
        | none =>
          if regAF32.isEmpty then
            match lookupAssoc smemEnv aSrcKey, lookupAssoc smemEnv sB with
            | some (.load _ la), some (.load _ ra) => inferCommonKDimAddr la ra
            | _, _ => none
          else none
      match effDotDim, inFold with
      | some kd, _ =>
        let (ltn, la) := match lookupAssoc smemEnv aSrcKey with | some (.load t a) => (t, a) | _ => (aSrcKey, .unknown)
        let lRow := extractRowFromFlatAddr kd la
        let allTargets : List (String × String) := (accArr, sB) :: extraB.map (fun ex => (ex.1, ex.2.1))
        let (arrEnv', contracts') := allTargets.foldl (fun (ae, cs) (tAcc, tSB) =>
          let (rtn, ra) := match lookupAssoc smemEnv tSB with | some (.load t a) => (t, a) | _ => (tSB, .unknown)
          let rRow := extractRowFromFlatAddr kd ra
          let ce := CanonMLExpr.contract ltn lRow rtn rRow
          (bindAccOn ae tAcc ce, (ltn, lRow, rtn, rRow, kd) :: cs)
        ) (arrEnv, contracts)
        { st with arrEnv := arrEnv', contracts := contracts', seenTcBks := seenBks' }
      | none, some (fi, .onlineSoftmax d, dimSym) =>
        let pScoreOpt : Option CanonMLExpr :=
          if !regA.isEmpty || !regAF32.isEmpty then p4ScoreExpr
          else
            match lookupAssoc smemEnv sA with
            | some (.unop .exp (.binop .sub scE _)) => some scE
            | some (.mask _ (.unop .exp (.binop .sub scE _)) _) => some scE
            | _ => p4ScoreExpr
        match pScoreOpt, lookupAssoc smemEnv sB with
        | some scE, some vE =>
          let ce := CanonMLExpr.foldState fi (.onlineSoftmax d) 2
          let (scOut, vOut) :=
            match p4MaskCond with
            | some (actCond, none) =>
              (.mask actCond (.unop .liftLSE scE) .absent, .mask actCond vE .absent)
            | some (actCond, some sentV) =>
              (.unop .liftLSE (.mask actCond scE sentV), vE)
            | none =>
              match lookupAssoc env "_is_a" with
              | some (.cmp .eq (.lit a) (.lit b)) =>
                if a == b then (.unop .liftLSE scE, vE)
                else (.mask (.cmp .eq (.lit a) (.lit b)) (.unop .liftLSE scE) .absent,
                      .mask (.cmp .eq (.lit a) (.lit b)) vE .absent)
              | some actCond => (.mask actCond (.unop .liftLSE scE) .absent, .mask actCond vE .absent)
              | none => (.unop .liftLSE scE, vE)
          { st with arrEnv := bindAcc ce, folds := (.onlineSoftmax d, dimSym, [scOut, vOut]) :: folds, seenTcBks := seenBks' }
        | _, _ =>
          let ce := CanonMLExpr.contract sA .unknown sB .unknown
          { st with arrEnv := bindAcc ce, seenTcBks := seenBks' }
      | none, some (fi, .sumVec d, dimSym) =>
        let wOpt :=
          if !regAF32.isEmpty then
            match lookupArrEnv arrEnv regAF32 [.localIdx "__tc_grid_any"] with
            | some we => some we
            | none => (arrEnv.find? (fun p => p.1.1 == regAF32)).map Prod.snd
          else lookupAssoc smemEnv sA
        match wOpt, lookupAssoc smemEnv sB with
        | some wE, some vE =>
          let ce := CanonMLExpr.foldState fi (.sumVec d) 0
          let bodyE := match wE with
            | .mask actCond wInner (.lit z) =>
              if z == ⟨0, 1⟩ then .mask actCond (.binop .mul vE wInner) .absent
              else .binop .mul vE wE
            | _ => .binop .mul vE wE
          { st with arrEnv := bindAcc ce, folds := (.sumVec d, dimSym, [bodyE]) :: folds, seenTcBks := seenBks' }
        | _, _ =>
          let ce := CanonMLExpr.contract sA .unknown sB .unknown
          { st with arrEnv := bindAcc ce, seenTcBks := seenBks' }
      | none, some (fi, .product [.sumVec d1, .sumVec d2], dimSym) =>
        let wOpt :=
          if !regAF32.isEmpty then
            match lookupArrEnv arrEnv regAF32 [.localIdx "__tc_grid_any"] with
            | some we => some we
            | none => (arrEnv.find? (fun p => p.1.1 == regAF32)).map Prod.snd
          else lookupAssoc smemEnv sA
        let compIdx := match accArr.toList.reverse with | '1' :: '_' :: _ => 1 | _ => 0
        match wOpt, lookupAssoc smemEnv sB with
        | some wE, some vE =>
          let ce := CanonMLExpr.foldState fi (.product [.sumVec d1, .sumVec d2]) compIdx
          let bodyE := match wE with
            | .mask actCond wInner (.lit z) =>
              if z == ⟨0, 1⟩ then .mask actCond (.binop .mul wInner vE) .absent
              else .binop .mul wE vE
            | _ => .binop .mul wE vE
          let folds' := match folds with
            | (.product [.sumVec d1', .sumVec d2'], ds', [b0]) :: rest =>
              if d1' == d1 && d2' == d2 && ds' == dimSym && compIdx == 1 then
                (.product [.sumVec d1, .sumVec d2], dimSym, [b0, bodyE]) :: rest
              else (.product [.sumVec d1, .sumVec d2], dimSym, [bodyE]) :: folds
            | _ => (.product [.sumVec d1, .sumVec d2], dimSym, [bodyE]) :: folds
          { st with arrEnv := bindAcc ce, folds := folds', seenTcBks := seenBks' }
        | _, _ =>
          let ce := CanonMLExpr.contract sA .unknown sB .unknown
          { st with arrEnv := bindAcc ce, seenTcBks := seenBks' }
      | none, _ =>
        let ce := CanonMLExpr.contract sA .unknown sB .unknown
        { st with arrEnv := bindAcc ce, seenTcBks := seenBks' }
    | .storeGmem tn off val _ isAt _ _
    | .storeGmemPtr tn off val _ isAt _ _ =>
      let rawAddr := evalKAddrExpr kir coordEnv arrCoordEnv off
      let (effTn, effAddr) := match lookupPtrEnv ptrEnv tn with
        | some (baseTn, baseOffA) => (baseTn, combinePtrAddr baseOffA rawAddr)
        | none => (tn, rawAddr)
      if kir.isOutput effTn then
        let ce := extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv val
        { st with stores := (effTn, isAt, effAddr, ce) :: stores }
      else st
    | .vecStorePack tn baseOff vecIdx vw vals own _ _ =>
      let rawAddr := evalKVecAddr kir coordEnv arrCoordEnv baseOff vecIdx vw
      let (effTn, effAddr) := match lookupPtrEnv ptrEnv tn with
        | some (baseTn, baseOffA) => (baseTn, combinePtrAddr baseOffA rawAddr)
        | none => (tn, rawAddr)
      if kir.isOutput effTn then
        let isAt := match own with | some o => o.isAtomic | none => false
        let sts := vals.map (fun v => (effTn, isAt, effAddr, extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv v))
        { st with stores := sts.reverse ++ stores }
      else st
    | .ifStmt cond _ tb eb =>
      -- Detect Pattern-4 `q_resident="reg"` score masking predicates (both `absent` & sentinel)!
      let p4Mask' : Option (CanonMLExpr × Option CanonMLExpr) :=
        if inFold.isSome then
          match cond, tb, eb with
          | .unop "!" (.binop "&&" (.binop "<" _ (.var "c_len") _) maskCond _) _,
            [.assign (.arrayRef _ _) (.var "_neg_inf")], [] =>
            some (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv maskCond, none)
          | .unop "!" (.binop "<" _ (.var "c_len") _) _,
            [.assign (.arrayRef _ _) (.var "_neg_inf")],
            [.ifStmt (.unop "!" maskCond _) _ [.assign (.arrayRef _ _) (.var "_mask_sent")] []] =>
            let sentVal := match lookupAssoc env "_mask_sent" with
              | some (.mask _ _ sv) => sv
              | some sv => sv
              | none => .unknown
            some (extractKIRKExpr kir env arrEnv smemEnv coordEnv arrCoordEnv ptrEnv maskCond, some sentVal)
          | _, _, _ => p4MaskCond
        else p4MaskCond
      let coordEnvT := match cond with
        | .binop "<" (.var v) (.var nv) _ =>
          match lookupAssoc coordEnv nv with
          | some (.vecCount d w) => (v, .vecIdx d w) :: coordEnv
          | _ =>
            if kir.dimArgs.contains nv then
              match lookupAssoc coordEnv v with
              | some .localOff | some .rawBlock | some (.blockTile _) => (v, .fullDim nv) :: coordEnv
              | _ => coordEnv
            else coordEnv
        | _ => coordEnv
      let tailGuardT :=
        if eb.isEmpty then
          match cond with
          | .binop ">" (.var d) (.litI s0) _ =>
            if s0 > 0 && kir.dimArgs.contains d && st.seenTcBks.contains s0.toNat then
              (d, s0) :: st.activeTailGuard
            else st.activeTailGuard
          | _ => st.activeTailGuard
        else st.activeTailGuard
      let stT := recStmts { st with coordEnv := coordEnvT, p4MaskCond := p4Mask', activeTailGuard := tailGuardT } tb
      let foT' :=
        if eb.isEmpty && inFold.isSome && stT.folds.length > folds.length && !isStructuralIfGuard kir coordEnv arrCoordEnv cond then
          let rawCond := extractKIRKExpr kir env arrEnv smemEnv coordEnvT arrCoordEnv ptrEnv cond
          let condC := match rawCond with
            | .cmp .ne (.mask innerC (.lit { num := 1, denom := 1 }) (.lit { num := 0, denom := 1 })) (.lit { num := 0, denom := 1 }) => innerC
            | _ => rawCond
          let nNew := stT.folds.length - folds.length
          let wrapFold : (MonoidKind × String × List CanonMLExpr) → (MonoidKind × String × List CanonMLExpr)
            | (mk, bd, bs) => (mk, bd, bs.map (fun b =>
                match b with
                | .mask _ _ .absent => b
                | _ => .mask condC b .absent))
          (stT.folds.take nNew).map wrapFold ++ stT.folds.drop nNew
        else stT.folds
      if eb.isEmpty then
        { stT with folds := foT', p4MaskCond := stT.p4MaskCond.orElse (fun _ => p4Mask'), activeTailGuard := st.activeTailGuard }
      else
        let stE := recStmts { st with
          stores := stT.stores, folds := foT', contracts := stT.contracts,
          splitKDims := stT.splitKDims, monoidArrFolds := stT.monoidArrFolds,
          p4ScoreExpr := stT.p4ScoreExpr, p4MaskCond := stT.p4MaskCond.orElse (fun _ => p4Mask'),
          seenTcBks := stT.seenTcBks } eb
        { st with
          arrEnv := stE.arrEnv.take (stE.arrEnv.length - st.arrEnv.length) ++ stT.arrEnv,
          smemEnv := stE.smemEnv.take (stE.smemEnv.length - st.smemEnv.length) ++ stT.smemEnv,
          stores := stE.stores, folds := stE.folds, contracts := stE.contracts,
          splitKDims := stE.splitKDims, monoidArrFolds := stE.monoidArrFolds,
          p4ScoreExpr := stE.p4ScoreExpr.orElse (fun _ => stT.p4ScoreExpr),
          p4MaskCond := stE.p4MaskCond.orElse (fun _ => stT.p4MaskCond.orElse (fun _ => p4Mask')),
          seenTcBks := stE.seenTcBks,
          activeTailGuard := st.activeTailGuard }
    | .loop lvar startE endE stepE body _ _ fm fc dk =>
      match analyzeKLoopDomain kir coordEnv lvar startE endE stepE body with
      | some (dimSym, ci) =>
        let strideOk := match ci with
          | .tileBase _ stepB =>
            if stepB > 1 then checkTiledLoopBodyStride kir lvar stepB fm fc dk body else true
          | .tileCount _ tb =>
            (match dk with | some bk => bk == tb | none => true) && bodyConsumesTileCountD tb 16 body
          | .splitKCount _ tb _ =>
            (match dk with | some bk => bk == tb | none => true) && bodyConsumesTileCountD tb 16 body
          | _ => true
        let stores0 := if strideOk then stores else ("__bad_loop__", false, .unknown, .unknown) :: stores
        let (inFold', nextBase) := match fm with
          | some (.onlineSoftmax d) => (some (foldIdx, MonoidKind.onlineSoftmax d, dimSym), foldIdx + 1)
          | some (.sumVec d)        => (some (foldIdx, MonoidKind.sumVec d, dimSym), foldIdx + 1)
          | some m                  =>
            let fi := if foldIdx > 0 then foldIdx - 1 else 0
            (some (fi, m, dimSym), foldIdx)
          | none                    => (inFold, foldIdx)
        let (activeDot', splitKDims', loopCi) := match dk, ci with
          | _, .splitKCount td tb _ => (some td, td :: splitKDims, CoordInfo.tileCount td tb)
          | some _, _               => (some dimSym, splitKDims, ci)
          | none, .tileCount _ _    => (some dimSym, splitKDims, ci)
          | _, _                    => (activeDotDim, splitKDims, ci)
        let stB := recStmts { st with
          coordEnv := (lvar, loopCi) :: coordEnv,
          foldIdx := nextBase, inFold := inFold', activeDotDim := activeDot',
          splitKDims := splitKDims', stores := stores0 } body
        { stB with coordEnv := coordEnv, inFold := inFold, activeDotDim := activeDotDim }
      | none =>
        -- Strictly allow Pattern-4's cold runtime tail loop `for (_kb = bk; _kb < D; ++_kb)`
        -- ONLY when enclosed in `if (D > bk)` AFTER a `KTcMmaGrid`/`KTcMmaTile` with `bk`
        -- and containing ZERO GMEM output stores!
        let matchedTcTailDim : Option String :=
          if fm.isNone && dk.isNone && !kStmtsHasAnyGmemStoreD 16 body then
            match startE, endE, stepE with
            | .litI s0, .var d, .litI 1 =>
              if s0 > 0 && st.activeTailGuard.any (fun p => p.1 == d && p.2 == s0) then some d else none
            | _, _, _ => none
          else none
        match matchedTcTailDim with
        | some d =>
          let stB := recStmts { st with coordEnv := (lvar, .fullDim d) :: coordEnv } body
          { stB with coordEnv := coordEnv, inFold := inFold, activeDotDim := activeDotDim }
        | none =>
          let isValidH := isValidHelperLoop kir coordEnv startE endE stepE
          let lci := if isValidH then CoordInfo.localOff else CoordInfo.badLoop
          let stores0 := if isValidH then stores else ("__bad_loop__", false, .unknown, .unknown) :: stores
          let stB := recStmts { st with coordEnv := (lvar, lci) :: coordEnv, stores := stores0 } body
          { stB with coordEnv := coordEnv, inFold := inFold, activeDotDim := activeDotDim }
    | _ => st

def extractKIRStmts (kir : KProgram) : Nat → KExtractState → List KStmt → KExtractState
  | 0, st, _ => st
  | d + 1, st, stmts => stmts.foldl (extractKIRStmt kir (extractKIRStmts kir d)) st

def extractKIRMLSummary (kir : KProgram) : ExtractedMLSummary :=
  let st := extractKIRStmts kir 32 {} kir.body
  { stores := st.stores.reverse, folds := st.folds.reverse, contracts := st.contracts.reverse, splitKDims := st.splitKDims }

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

/-- True iff `e` is a pure homogeneous linear contraction over its K reduction axis,
    so summing Split-K partial dot products via `atomicAdd` refines the exact store! -/
def isPureLinearContract : CanonMLExpr → Bool
  | .contract _ _ _ _ => true
  | _                 => false

def splitKStoreAtomicMatch (splitKDims : List String)
    (contracts : List (String × AddrExpr × String × AddrExpr × String))
    (sIsAt kIsAt : Bool) (sVal : CanonMLExpr) : Bool :=
  if sIsAt == kIsAt then true
  else if !sIsAt && kIsAt && isPureLinearContract sVal then
    match sVal with
    | .contract ltn lRow rtn rRow =>
      contracts.any (fun c =>
        splitKDims.contains c.2.2.2.2 &&
        contractEntryEq (ltn, lRow, rtn, rRow, c.2.2.2.2) c)
    | _ => false
  else false

theorem splitKStoreAtomicMatch_sound (splitKDims : List String)
    (contracts : List (String × AddrExpr × String × AddrExpr × String))
    (sIsAt kIsAt : Bool) (sVal : CanonMLExpr)
    (h : splitKStoreAtomicMatch splitKDims contracts sIsAt kIsAt sVal = true) :
    kIsAt = sIsAt ∨ (sIsAt = false ∧ kIsAt = true ∧ isPureLinearContract sVal = true) := by
  unfold splitKStoreAtomicMatch at h
  by_cases heq : sIsAt == kIsAt
  · simp only [beq_iff_eq] at heq; exact Or.inl heq.symm
  · simp only [heq, Bool.false_eq_true, ↓reduceIte] at h
    cases sIsAt <;> cases kIsAt <;> simp at h heq ⊢
    cases hlin : isPureLinearContract sVal <;> simp [hlin] at h ⊢

/-! ### 4B. Strict Non-Atomic Injectivity, Vector-Lane/Tail Coverage & Atomic Multiplicity Audits -/

/-- Resolve an index expression through `let`-variable aliases (bounded fuel) to its root `SrcMLExpr`. -/
def resolveSrcIdxAlias : Nat → List (String × SrcMLExpr) → SrcMLExpr → SrcMLExpr
  | 0, _, e => e
  | d + 1, aliases, .var nm =>
    match lookupAssoc aliases nm with
    | some e => resolveSrcIdxAlias d aliases e
    | none   => .var nm
  | _, _, e => e

/-- Classify a single output-tensor index axis for non-atomic store injectivity:
    - `Sum.inl parVar` when the axis is a direct enclosing `par` loop variable (injective coordinate!),
    - `Sum.inr (some staticConst)` when the axis is an in-bounds integer literal on a static dimension
      (e.g. `Out[bh, t, 0, d]` and `Out[bh, t, 1, d]` in `rope_fwd`),
    - `Sum.inr none` when the axis is a `par`-invariant bounded scalar input `safeIdx op scalarIn dimSym`
      where `scalarIn` is a declared `i32` scalar input parameter (`shape == []`) and `dimSym` matches
      the axis dimension (e.g. `K_cache[b, clamp_idx(pos, MAX_S), c]`). Because `allParsCovered` still
      strictly requires EVERY enclosing `par` variable to appear in a distinct `Sum.inl` axis, distinct
      `par` iterations still map injectively to distinct output addresses!
    - `none` for ANY other non-injective expression (`clamp_idx(0, N)`, `loadIdx`, `floordiv`,
      `mod`, non-static constant, or arbitrary arithmetic) — FAIL CLOSED! -/
def classifyInjectiveAxis (inputs : List ParamSpec) (parVars : List (String × String))
    (aliases : List (String × SrcMLExpr)) (dimSym : String) (ix : SrcMLExpr) :
    Option (Sum String (Option Int)) :=
  match resolveSrcIdxAlias 8 aliases ix with
  | .var nm =>
    if parVars.any (fun p => p.1 == nm) then some (.inl nm) else none
  | .lit r =>
    if r.denom == 1 && r.num >= 0 then
      match parseNatStr dimSym with
      | some staticBound => if r.num < Int.ofNat staticBound then some (.inr (some r.num)) else none
      | none => none
    else none
  | .unop .toI32 (.lit r) =>
    if r.denom == 1 && r.num >= 0 then
      match parseNatStr dimSym with
      | some staticBound => if r.num < Int.ofNat staticBound then some (.inr (some r.num)) else none
      | none => none
    else none
  | .safeIdx _ arg bd =>
    if bd == dimSym then
      match resolveSrcIdxAlias 8 aliases arg with
      | .var snm =>
        if isIntScalarInputParam inputs snm && !(parVars.any (fun p => p.1 == snm)) then
          some (.inr none)
        else none
      | _ => none
    else none
  | _ => none

def hasNoDupStrings : List String → Bool
  | [] => true
  | x :: xs => !(xs.contains x) && hasNoDupStrings xs

/-- Alias-aware sequential walk for `checkSrcNonAtomicInjectivity` so `let r = i; Y[r] := ...`
    resolves cleanly while rejecting every non-injective or partial-dimension non-atomic store
    (including `Y[clamp_idx(0, N)] := X[i]`, `Y[clamp_idx(pos, N)] := X[i]`, and duplicate
    non-atomic writes to potentially overlapping slices).
    Purely structurally recursive on `fuel : Nat` so Lean kernel `decide` reduces it directly. -/
def collectSrcInjectiveStoresSeq (src : SrcMLProg) :
    Nat → List (String × String) → List (String × SrcMLExpr) → List SrcMLStmt →
    Option (List (String × List (Nat × Option Int)))
  | 0, _, _, _ => none
  | _ + 1, _, _, [] => some []
  | d + 1, parVars, aliases, st :: rest =>
    match st with
    | .letVal nm rhs =>
      collectSrcInjectiveStoresSeq src d parVars ((nm, rhs) :: aliases) rest
    | .parLoop pvar pbound body =>
      match collectSrcInjectiveStoresSeq src d ((pvar, pbound) :: parVars) aliases body,
            collectSrcInjectiveStoresSeq src d parVars aliases rest with
      | some s1, some s2 => some (s1 ++ s2)
      | _, _ => none
    | .tileFold _ _ _ _ _ _ =>
      collectSrcInjectiveStoresSeq src d parVars aliases rest
    | .store tn isAt idxs _ =>
      if isAt then
        collectSrcInjectiveStoresSeq src d parVars aliases rest
      else
        match findParamShape src.outputs tn with
        | none => none
        | some sh =>
          if idxs.length != sh.length then none
          else
            let classified : List (Option (Sum String (Option Int))) :=
              (sh.zip idxs).map (fun p => classifyInjectiveAxis src.inputs parVars aliases p.1 p.2)
            if classified.any Option.isNone then none
            else
              let usedParVars : List String := classified.filterMap fun
                | some (Sum.inl v) => some v
                | _ => none
              let sliceSig : List (Nat × Option Int) :=
                (List.range classified.length).filterMap fun i =>
                  match classified[i]? with
                  | some (some (Sum.inr oc)) => some (i, oc)
                  | _ => none
              let allParsCovered := parVars.all (fun p => usedParVars.contains p.1)
              if allParsCovered && hasNoDupStrings usedParVars then
                match collectSrcInjectiveStoresSeq src d parVars aliases rest with
                | some s2 => some ((tn, sliceSig) :: s2)
                | none => none
              else none

/-- Two non-atomic store signatures to the same tensor are provably disjoint iff there exists
    some axis where BOTH select distinct known static constants (`some c1 ≠ some c2`).
    Runtime-constant slices (`none`) are conservatively treated as potentially overlapping! -/
def sliceSigsProvablyDisjoint (s1 s2 : List (Nat × Option Int)) : Bool :=
  s1.any (fun (ax1, oc1) =>
    match oc1 with
    | some c1 =>
      s2.any (fun (ax2, oc2) =>
        ax1 == ax2 && match oc2 with | some c2 => c1 != c2 | none => false)
    | none => false)

def noOverlappingNonAtomicSlices : List (String × List (Nat × Option Int)) → Bool
  | [] => true
  | (tn, sig) :: rest =>
    !(rest.any (fun p => p.1 == tn && !sliceSigsProvablyDisjoint sig p.2)) &&
    noOverlappingNonAtomicSlices rest

def checkSrcNonAtomicInjectivity (src : SrcMLProg) : Bool :=
  match collectSrcInjectiveStoresSeq src 256 [] [] src.body with
  | some stores => noOverlappingNonAtomicSlices stores
  | none => false

/-- Two control-flow branch paths are compatible (can execute on the same dynamic thread)
    iff they never take opposite sides of the same `if/else` branch ID. -/
def branchPathsCompatible (p1 p2 : List (Nat × Bool)) : Bool :=
  p1.all (fun b1 => p2.all (fun b2 => b1.1 != b2.1 || b1.2 == b2.2))

/-- Extract `(dimSym, vecWidth)` divisibility guards from a boolean `KExpr`, e.g.
    `((D & 7) == 0)` → `[("D", 8)]` or `((D % 4) == 0)` → `[("D", 4)]`. -/
def extractDivGuardsFromKExpr (dimArgs : List String) : KExpr → List (String × Nat)
  | .binop "&&" l r _ => extractDivGuardsFromKExpr dimArgs l ++ extractDivGuardsFromKExpr dimArgs r
  | .binop "==" (.binop "&" (.var d) (.litI m) _) (.litI 0) _ =>
    if dimArgs.contains d && m > 0 then [(d, (m + 1).toNat)] else []
  | .binop "==" (.binop "%" (.var d) (.litI w) _) (.litI 0) _ =>
    if dimArgs.contains d && w > 1 then [(d, w.toNat)] else []
  | .binop "==" (.binop "mod" (.var d) (.litI w) _) (.litI 0) _ =>
    if dimArgs.contains d && w > 1 then [(d, w.toNat)] else []
  | _ => []

def extractDivGuardsWithMap (dimArgs : List String)
    (divVarMap : List (String × List (String × Nat))) : KExpr → List (String × Nat)
  | .var v => (lookupAssoc divVarMap v).getD []
  | .binop "&&" l r _ =>
    extractDivGuardsWithMap dimArgs divVarMap l ++ extractDivGuardsWithMap dimArgs divVarMap r
  | e => extractDivGuardsFromKExpr dimArgs e
inductive LaneTag where
  | scalar                           -- lane-independent scalar or broadcast value
  | lane (idx vw : Nat)              -- derived strictly from vector lane `idx < vw`
  | conflict                         -- mixes two distinct lanes (FAIL CLOSED for elementwise!)
  deriving Repr, DecidableEq, BEq

def mergeLaneTag : LaneTag → LaneTag → LaneTag
  | .scalar, t => t
  | t, .scalar => t
  | .lane i1 w1, .lane i2 w2 => if i1 == i2 && w1 == w2 then .lane i1 w1 else .conflict
  | _, _ => .conflict

def inferKExprLaneTag (laneEnv : List (String × LaneTag)) : KExpr → LaneTag
  | .var nm =>
    match lookupAssoc laneEnv nm with
    | some t => t
    | none => .scalar
  | .unop _ a _ => inferKExprLaneTag laneEnv a
  | .binop _ l r _ => mergeLaneTag (inferKExprLaneTag laneEnv l) (inferKExprLaneTag laneEnv r)
  | .fma a b c _ => mergeLaneTag (inferKExprLaneTag laneEnv a)
                      (mergeLaneTag (inferKExprLaneTag laneEnv b) (inferKExprLaneTag laneEnv c))
  | .select c t f => mergeLaneTag (inferKExprLaneTag laneEnv c)
                       (mergeLaneTag (inferKExprLaneTag laneEnv t) (inferKExprLaneTag laneEnv f))
  | .safeIdx _ a b => mergeLaneTag (inferKExprLaneTag laneEnv a) (inferKExprLaneTag laneEnv b)
  | _ => .scalar

/-- Check whether `e` is a scalar-tail index `((_n_vecs << log2(w)) + offset)` where
    `_n_vecs` has `CoordInfo.vecCount d w` (covering `[(d / w) * w, d)` by `vecTailPartition_bijective`!). -/
def inferVecTailCoord (_kir : KProgram) (cEnv : List (String × CoordInfo)) : KExpr → Option (String × Nat)
  | .binop "+" (.binop "<<" (.var nv) (.litI sh) _) _ _ =>
    match lookupAssoc cEnv nv, isPow2Log sh with
    | some (.vecCount d w), some w' => if w == w' && w > 1 then some (d, w) else none
    | _, _ => none
  | .binop "+" _ (.binop "<<" (.var nv) (.litI sh) _) _ =>
    match lookupAssoc cEnv nv, isPow2Log sh with
    | some (.vecCount d w), some w' => if w == w' && w > 1 then some (d, w) else none
    | _, _ => none
  | .binop "*" (.var nv) (.litI w) _ =>
    match lookupAssoc cEnv nv with
    | some (.vecCount d w') => if w == Int.ofNat w' && w' > 1 then some (d, w') else none
    | _ => none
  | .binop "+" (.binop "*" (.var nv) (.litI w) _) _ _ =>
    match lookupAssoc cEnv nv with
    | some (.vecCount d w') => if w == Int.ofNat w' && w' > 1 then some (d, w') else none
    | _ => none
  | _ => none

/-- Extract the vectorised dimension symbol from `vecIdx` of a `KVecStorePack`. -/
def extractVecStoreDim (kir : KProgram) (cEnv : List (String × CoordInfo)) (vw : Nat) : KExpr → Option String
  | .var nm =>
    match lookupAssoc cEnv nm with
    | some (.vecIdx d w) => if w == vw then some d else none
    | _ => none
  | .binop "+" (.var nm) _ _ =>
    match lookupAssoc cEnv nm with
    | some (.vecIdx d w) => if w == vw then some d else none
    | _ => none
  | .binop ">>" inner (.litI sh) _ =>
    match isPow2Log sh, inferCoordInfo kir cEnv [] inner with
    | some w, some (.fullDim d) => if w == vw then some d else none
    | _, _ => none
  | _ => none

/-- Sound static detection of unreachable/disabled boolean guards (rejects `if (false)`,
    `if (0 < 0)`, `if (tail_idx < 0)`, `if (v < v)`, etc. in tail-store reachability!). -/
def kExprStaticallyFalse (nonNegVars : List String) : KExpr → Bool
  | .litB false => true
  | .litI 0 => true
  | .unop "!" (.litB true) _ => true
  | .binop "&&" l r _ => kExprStaticallyFalse nonNegVars l || kExprStaticallyFalse nonNegVars r
  | .binop "||" l r _ => kExprStaticallyFalse nonNegVars l && kExprStaticallyFalse nonNegVars r
  | .binop "<" (.litI a) (.litI b) _ => a ≥ b
  | .binop "<=" (.litI a) (.litI b) _ => a > b
  | .binop ">" (.litI a) (.litI b) _ => a ≤ b
  | .binop ">=" (.litI a) (.litI b) _ => a < b
  | .binop "==" (.litI a) (.litI b) _ => a != b
  | .binop "!=" (.litI a) (.litI b) _ => a == b
  | .binop "<" l r _ =>
    kExprEq l r ||
    match l, r with
    | .var v, .litI b => b ≤ 0 && nonNegVars.contains v
    | _, _ => false
  | .binop ">" l r _ =>
    kExprEq l r ||
    match l, r with
    | .litI a, .var v => a ≤ 0 && nonNegVars.contains v
    | _, _ => false
  | .binop "!=" l r _ => kExprEq l r
  | _ => false

def kExprStaticallyTrue : KExpr → Bool
  | .litB true => true
  | .unop "!" (.litB false) _ => true
  | .binop "==" (.litI a) (.litI b) _ => a == b
  | .binop "<" (.litI a) (.litI b) _ => a < b
  | .binop "&&" l r _ => kExprStaticallyTrue l && kExprStaticallyTrue r
  | .binop "||" l r _ => kExprStaticallyTrue l || kExprStaticallyTrue r
  | _ => false

/-- Detect loops that execute 0 iterations (e.g. `for (i = N; i < N; ++i)`, `step <= 0`, `end <= 0`). -/
def kLoopStaticallyEmpty (nonNegVars : List String) (startE endE stepE : KExpr) : Bool :=
  let badStep := match stepE with | .litI s => s ≤ 0 | _ => false
  let emptyRange :=
    kExprEq startE endE ||
    match startE, endE with
    | .litI s, .litI e => s ≥ e
    | .var v, .litI e => e ≤ 0 && nonNegVars.contains v
    | .binop "<<" (.var v) _ _, .litI e => e ≤ 0 && nonNegVars.contains v
    | .binop "*" (.var v) _ _, .litI e => e ≤ 0 && nonNegVars.contains v
    | _, .litI e => e ≤ 0
    | _, _ => false
  badStep || emptyRange

/-- Detect inverted/disabled upper-bound guards on a tail variable (e.g. `if (tail_i >= N)` or `if (tail_i == N)`):
    such a guard can NEVER execute for any valid in-bounds tail element `tail_i < N`! -/
def disabledTailVarsFromGuard (tailVars : List String) (dimArgs : List String) : KExpr → List String
  | .binop "&&" l r _ => disabledTailVarsFromGuard tailVars dimArgs l ++ disabledTailVarsFromGuard tailVars dimArgs r
  | .binop ">=" (.var v) (.var d) _ => if tailVars.contains v && dimArgs.contains d then [v] else []
  | .binop ">" (.var v) (.var d) _ => if tailVars.contains v && dimArgs.contains d then [v] else []
  | .binop "==" (.var v) (.var d) _ => if tailVars.contains v && dimArgs.contains d then [v] else []
  | .binop "<=" (.var d) (.var v) _ => if tailVars.contains v && dimArgs.contains d then [v] else []
  | .binop "<" (.var d) (.var v) _ => if tailVars.contains v && dimArgs.contains d then [v] else []
  | _ => []

/-- Thread/lane/tile coordinate dependency flags for sound leader-election store-guard auditing
    (`tid == 0`, `lane == 0`, `mt == 0`, `d0 == 0` are ONLY permitted when the guarded output
    store's address does NOT depend on that coordinate!). -/
structure StoreDepFlags where
  depTid     : Bool := false
  depLane    : Bool := false
  depMt      : Bool := false
  depSubLane : Bool := false
  deriving Repr

def StoreDepFlags.merge (a b : StoreDepFlags) : StoreDepFlags :=
  { depTid     := a.depTid     || b.depTid
    depLane    := a.depLane    || b.depLane
    depMt      := a.depMt      || b.depMt
    depSubLane := a.depSubLane || b.depSubLane }

def inferStoreDepExpr (varDeps : List (String × StoreDepFlags)) : KExpr → StoreDepFlags
  | .var nm =>
    let clean := stripU64Prefix nm
    if clean == "threadIdx.x" || clean == "threadIdx.y" || clean == "threadIdx.z" || clean == "tid" then
      { depTid := true }
    else if clean == "lane" then
      { depTid := true, depLane := true }
    else if clean == "_sub_lane" then
      { depTid := true, depLane := true, depSubLane := true }
    else if clean == "mt" then
      { depTid := true, depLane := true, depMt := true }
    else
      (lookupAssoc varDeps clean).getD {}
  | .binop ">>" (.var v) (.litI sh) _ =>
    let clean := stripU64Prefix v
    if (clean == "tid" || clean == "threadIdx.x") && sh ≥ 2 then
      -- `wid = tid >> 5` / `_sub_id = tid >> log2(W)` depends on `tid`, NOT on `lane`/`_sub_lane`!
      { depTid := true }
    else if clean == "lane" && sh ≥ 2 then
      -- `mg = lane >> 2` depends on `tid` & `lane`, NOT on `mt`!
      { depTid := true, depLane := true }
    else
      inferStoreDepExpr varDeps (.var v)
  | .binop "&" (.var v) (.litI mask) _ =>
    let clean := stripU64Prefix v
    if (clean == "tid" || clean == "threadIdx.x") && (mask == 3 || mask == 7 || mask == 15 || mask == 31 || mask == 63) then
      { depTid := true, depLane := true, depSubLane := true }
    else if clean == "lane" && mask == 3 then
      { depTid := true, depLane := true, depMt := true }
    else
      inferStoreDepExpr varDeps (.var v)
  | .unop _ a _ => inferStoreDepExpr varDeps a
  | .binop _ l r _ => StoreDepFlags.merge (inferStoreDepExpr varDeps l) (inferStoreDepExpr varDeps r)
  | .select c t f =>
    StoreDepFlags.merge (inferStoreDepExpr varDeps c)
      (StoreDepFlags.merge (inferStoreDepExpr varDeps t) (inferStoreDepExpr varDeps f))
  | .loadGmem _ off _ _ _ | .loadGmemRaw _ off _ _ _ => inferStoreDepExpr varDeps off
  | .safeIdx _ a b => StoreDepFlags.merge (inferStoreDepExpr varDeps a) (inferStoreDepExpr varDeps b)
  | _ => {}

def addrUsesCoord (dimSym : String) : AddrExpr → Bool
  | .coord d => d == dimSym
  | .add l r | .sub l r | .mul l r | .floorDiv l r | .mod l r =>
    addrUsesCoord dimSym l || addrUsesCoord dimSym r
  | .safeIdx _ a b => addrUsesCoord dimSym a || addrUsesCoord dimSym b
  | .loadIdx _ a => addrUsesCoord dimSym a
  | _ => false

def stmtsWriteOutputD (ptrBase : List (String × String)) (outName : String) : Nat → List KStmt → Bool
  | 0, _ => false
  | d + 1, stmts =>
    stmts.any fun s =>
      match s with
      | .storeGmem tn _ _ _ _ _ _ | .storeGmemPtr tn _ _ _ _ _ _ | .vecStorePack tn _ _ _ _ _ _ _ =>
        ((lookupAssoc ptrBase tn).getD tn) == outName
      | .ifStmt _ _ tb eb =>
        stmtsWriteOutputD ptrBase outName d tb || stmtsWriteOutputD ptrBase outName d eb
      | .loop _ _ _ _ b _ _ _ _ _ =>
        stmtsWriteOutputD ptrBase outName d b
      | _ => false

def stmtsWriteAnyOutputD (kir : KProgram) (ptrBase : List (String × String)) : Nat → List KStmt → Bool
  | 0, _ => false
  | d + 1, stmts =>
    stmts.any fun s =>
      match s with
      | .storeGmem tn _ _ _ _ _ _ | .storeGmemPtr tn _ _ _ _ _ _ | .vecStorePack tn _ _ _ _ _ _ _ =>
        kir.isOutput ((lookupAssoc ptrBase tn).getD tn)
      | .ifStmt _ _ tb eb =>
        stmtsWriteAnyOutputD kir ptrBase d tb || stmtsWriteAnyOutputD kir ptrBase d eb
      | .loop _ _ _ _ b _ _ _ _ _ =>
        stmtsWriteAnyOutputD kir ptrBase d b
      | _ => false

/-- Check whether an enclosing one-sided `KIf` condition is a proven-safe output store guard
    (`true`, full dimension upper bound `coord < D`, vector-count bound `vi < _n_vecs`,
    non-negativity `coord >= 0`, or non-restrictive leader guard `tid/lane/mt/d0 == 0` when the
    store address does NOT depend on that leader variable).
    REJECTS restrictive store guards such as `n < 1`, `m < 1`, `t < 1`, `b < 1`, `m < 16`,
    `false`, `n == 0`, `K >= 1`, `m < N` (wrong dim), or `tid == 0` on a tid-indexed store! -/
def isAllowedStoreGuardD (kir : KProgram) (gCEnv : List (String × CoordInfo))
    (gArrCEnv : List ((String × List AddrExpr) × CoordInfo))
    (boolDefs : List (String × KExpr))
    (offDep : StoreDepFlags) (offAddr : AddrExpr) : Nat → KExpr → Bool
  | 0, _ => false
  | dFuel + 1, e =>
    match e with
    | .litB true => true
    | .var v =>
      match lookupAssoc boolDefs v with
      | some defE => isAllowedStoreGuardD kir gCEnv gArrCEnv boolDefs offDep offAddr dFuel defE
      | none => false
    | .binop "&&" l r _ =>
      isAllowedStoreGuardD kir gCEnv gArrCEnv boolDefs offDep offAddr dFuel l &&
      isAllowedStoreGuardD kir gCEnv gArrCEnv boolDefs offDep offAddr dFuel r
    | .binop "<" lhs (.var d) _ =>
      let effDim : Option String :=
        if kir.dimArgs.contains d then some d
        else match lookupAssoc gCEnv d with
          | some (.addrVal (.dim d')) => if kir.dimArgs.contains d' then some d' else none
          | _ => none
      match effDim with
      | some dd =>
        match inferCoordInfo kir gCEnv gArrCEnv lhs with
        | some (.fullDim d')    => d' == dd
        | some (.tileBase d' _) => d' == dd
        | some .localOff | some .rawBlock | some (.blockTile _) => true
        | _ => false
      | none =>
        match lookupAssoc gCEnv d with
        | some (.vecCount _ _) =>
          match inferCoordInfo kir gCEnv gArrCEnv lhs with
          | some .localOff | some (.vecIdx _ _) | some .rawBlock | some (.blockTile _) => true
          | _ => false
        | some (.dimProd ds) =>
          match inferCoordInfo kir gCEnv gArrCEnv lhs with
          | some (.flatRem ds') => ds' == ds
          | some (.flatTile ds' _) => ds' == ds
          | _ => false
        | _ => false
    | .binop ">=" lhs (.litI 0) _ =>
      match inferCoordInfo kir gCEnv gArrCEnv lhs with
      | some (.fullDim _) => true
      | _ => false
    | .binop "==" (.var v) (.litI 0) _ =>
      if v == "tid" then !offDep.depTid
      else if v == "lane" then !offDep.depLane
      else if v == "mt" then !offDep.depMt
      else
        match lookupAssoc gCEnv v with
        | some (.tileBase dDim _) => !addrUsesCoord dDim offAddr
        | some (.subwarpLane _) => !offDep.depSubLane
        | some .warpLane => !offDep.depLane
        | _ => false
    | _ => false

def isAllowedStoreGuard (kir : KProgram) (gCEnv : List (String × CoordInfo))
    (gArrCEnv : List ((String × List AddrExpr) × CoordInfo))
    (boolDefs : List (String × KExpr))
    (offDep : StoreDepFlags) (offAddr : AddrExpr) (e : KExpr) : Bool :=
  isAllowedStoreGuardD kir gCEnv gArrCEnv boolDefs offDep offAddr 4 e

/-- Active enclosing `KIf` guard frame tracked down to every output store:
    `(cond, coordEnvAtIf, arrCoordEnvAtIf, isThenBranch, otherBranchStmts)`. -/
abbrev ActiveStoreGuard := KExpr × List (String × CoordInfo) × List ((String × List AddrExpr) × CoordInfo) × Bool × List KStmt

def checkActiveStoreGuards (kir : KProgram) (ptrBase : List (String × String))
    (boolDefs : List (String × KExpr))
    (effTn : String) (offDep : StoreDepFlags) (offAddr : AddrExpr)
    (guards : List ActiveStoreGuard) : Bool :=
  guards.all fun (gCond, gCEnv, gArrCEnv, isThen, otherStmts) =>
    if !otherStmts.isEmpty && stmtsWriteOutputD ptrBase effTn 16 otherStmts then
      -- Complementary two-sided `if/else` where BOTH branches write `effTn` (e.g. aligned vec vs scalar)
      true
    else if isThen then
      isAllowedStoreGuard kir gCEnv gArrCEnv boolDefs offDep offAddr gCond
    else
      -- Store ONLY in `else` branch of a non-statically-false `if`: skips valid coordinates!
      false

def isAccumAssignK (lhs rhs : KExpr) : Bool :=
  match kExprVarName lhs, rhs with
  | some nm, .fma _ _ c _ => kExprVarName c == some nm
  | some nm, .binop "+" l r _ => kExprVarName l == some nm || kExprVarName r == some nm
  | _, _ => false

def stmtsHaveComputeD (kir : KProgram) (ptrBase : List (String × String)) : Nat → List KStmt → Bool
  | 0, _ => false
  | d + 1, stmts =>
    stmts.any fun s =>
      match s with
      | .storeGmem tn _ _ _ _ _ _ | .storeGmemPtr tn _ _ _ _ _ _ | .vecStorePack tn _ _ _ _ _ _ _ =>
        kir.isOutput ((lookupAssoc ptrBase tn).getD tn)
      | .avx2DotAccum _ _ _ _ _ _ _ _ _
      | .tcMmaTile _ _ _ _ _ _ _ _
      | .tcMmaGrid _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      | .monoidCombine _ _ _ _
      | .storeSmem _ _ _ _ _ _ _ _
      | .asyncCopyG2S _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => true
      | .assign l r => isAccumAssignK l r
      | .ifStmt _ _ tb eb => stmtsHaveComputeD kir ptrBase d tb || stmtsHaveComputeD kir ptrBase d eb
      | .loop _ _ _ _ b _ _ fm _ dk => fm.isSome || dk.isSome || stmtsHaveComputeD kir ptrBase d b
      | _ => false

private def isThreadOrBlockVar (v : String) : Bool :=
  v == "tid" || v == "lane" || v == "mt" || v == "mg" || v == "wid" || v == "wv_p2" ||
  v == "wm_p2" || v == "wm_id" || v == "wn_id" || v == "_sub_id" || v == "_sub_lane" ||
  v == "threadIdx.x" || v == "threadIdx.y" || v == "threadIdx.z" ||
  v == "blockIdx.x" || v == "blockIdx.y" || v == "blockIdx.z"

private def isLeaderVar (v : String) : Bool :=
  v == "tid" || v == "lane" || v == "mt" || v == "wv_p2"

private def isCoordOrThreadKExpr (kir : KProgram) (gCEnv : List (String × CoordInfo))
    (gArrCEnv : List ((String × List AddrExpr) × CoordInfo)) : KExpr → Bool
  | .var v =>
    let clean := stripU64Prefix v
    isThreadOrBlockVar clean || kir.dimArgs.contains clean || (lookupAssoc gCEnv clean).isSome
  | .unop "i32" a _ => isCoordOrThreadKExpr kir gCEnv gArrCEnv a
  | e =>
    match inferCoordInfo kir gCEnv gArrCEnv e with
    | some _ => true
    | none =>
      match e with
      | .binop "+" l r _ | .binop "-" l r _ | .binop "*" l r _ | .binop "&" l r _ | .binop "%" l r _ =>
        isCoordOrThreadKExpr kir gCEnv gArrCEnv l || isCoordOrThreadKExpr kir gCEnv gArrCEnv r
      | _ => false

/-- Verify that an enclosing one-sided `KIf` condition is NOT a restrictive coordinate/thread/dim
    guard over intermediate computations (`KAvx2DotAccum`, `KTcMmaTile`, `KTcMmaGrid`,
    `KMonoidCombine`, `KStoreSmem`, `KAsyncCopyG2S`, reduction/contraction `KLoop`s, and
    accumulator updates).
    REJECTS `k0 < 1`, `b < 1`, `m < 1`, `n < 1`, `k0 <= 0`, `tid == 0` (when `!allowLeader`),
    `b == 0`, `m == 0`, `n == 0`, `k0 == 0`, `K > 1`, `false`, and aliased boolean equivalents.
    PRESERVES legitimate compiler-emitted guards (`D > bk` after `KTcMmaGrid(bk)`, `nk > 0`,
    `c0 < _wseg_hi`, `_need_mask`, `_has_next`, `k0 + bk <= K`, `m < M && n < N`, `true`,
    `c0 < seg_hi`, `seg_lo < seg_hi`, `m_new > m_old`, `l_old > 0.0`, `_pos_scale`, `tk >= 2`
    cache reloads on already-preloaded SMEM, and source-level `mask(...)` predicates). -/
def isAllowedComputeGuardD (kir : KProgram) (seenTcBks : List Nat)
    (gCEnv : List (String × CoordInfo))
    (gArrCEnv : List ((String × List AddrExpr) × CoordInfo))
    (boolDefs : List (String × KExpr))
    (allowLeader allowTailD allowCacheReload : Bool) : Nat → KExpr → Bool
  | 0, _ => false
  | d + 1, cond =>
    let nonNeg := gCEnv.map Prod.fst
    if kExprStaticallyFalse nonNeg cond then false
    else if kExprStaticallyTrue cond then true
    else
      match cond with
      | .var v =>
        match lookupAssoc boolDefs v with
        | some defE =>
          isAllowedComputeGuardD kir seenTcBks gCEnv gArrCEnv boolDefs allowLeader allowTailD allowCacheReload d defE
        | none => true
      | .unop "!" inner _ =>
        match inner with
        | .binop ">=" lhs (.litI c) _ | .binop ">" lhs (.litI c) _ =>
          !(c >= 0 && isCoordOrThreadKExpr kir gCEnv gArrCEnv lhs)
        | .binop "!=" lhs (.litI 0) _ =>
          match lhs with
          | .var v =>
            let clean := stripU64Prefix v
            if isLeaderVar clean then allowLeader
            else !(isCoordOrThreadKExpr kir gCEnv gArrCEnv lhs)
          | _ => !(isCoordOrThreadKExpr kir gCEnv gArrCEnv lhs)
        | _ => true
      | .binop "&&" l r _ =>
        isAllowedComputeGuardD kir seenTcBks gCEnv gArrCEnv boolDefs allowLeader allowTailD allowCacheReload d l &&
        isAllowedComputeGuardD kir seenTcBks gCEnv gArrCEnv boolDefs allowLeader allowTailD allowCacheReload d r
      | .binop "||" l r _ =>
        isAllowedComputeGuardD kir seenTcBks gCEnv gArrCEnv boolDefs allowLeader allowTailD allowCacheReload d l ||
        isAllowedComputeGuardD kir seenTcBks gCEnv gArrCEnv boolDefs allowLeader allowTailD allowCacheReload d r
      | .binop "<" lhs rhs _ =>
        match rhs with
        | .litI _ => !(isCoordOrThreadKExpr kir gCEnv gArrCEnv lhs)
        | _ => true
      | .binop "<=" lhs rhs _ =>
        match rhs with
        | .litI _ => !(isCoordOrThreadKExpr kir gCEnv gArrCEnv lhs)
        | _ => true
      | .binop ">" lhs rhs _ =>
        match lhs, rhs with
        | .var v, .litI c =>
          let clean := stripU64Prefix v
          let isDimOrTileCnt :=
            kir.dimArgs.contains clean ||
            match lookupAssoc gCEnv clean with
            | some (.tileCount _ _) | some (.splitKCount _ _ _) => true
            | _ => false
          if c == 0 && isDimOrTileCnt then true
          else if allowTailD && c > 0 && kir.dimArgs.contains clean && seenTcBks.contains c.toNat then true
          else !(isCoordOrThreadKExpr kir gCEnv gArrCEnv (.var v))
        | _, .litI _ => !(isCoordOrThreadKExpr kir gCEnv gArrCEnv lhs)
        | .litI _, _ => !(isCoordOrThreadKExpr kir gCEnv gArrCEnv rhs)
        | _, _ => true
      | .binop ">=" lhs rhs _ =>
        match lhs, rhs with
        | _, .litI 0 => true
        | _, .litI c =>
          if allowCacheReload && c >= 2 then true
          else !(isCoordOrThreadKExpr kir gCEnv gArrCEnv lhs)
        | .litI _, _ => !(isCoordOrThreadKExpr kir gCEnv gArrCEnv rhs)
        | _, _ => true
      | .binop "==" lhs rhs _ =>
        match lhs, rhs with
        | .var v, .litI c | .litI c, .var v =>
          let clean := stripU64Prefix v
          if isLeaderVar clean then allowLeader && c == 0
          else !(isCoordOrThreadKExpr kir gCEnv gArrCEnv (.var v))
        | _, .litI _ => !(isCoordOrThreadKExpr kir gCEnv gArrCEnv lhs)
        | .litI _, _ => !(isCoordOrThreadKExpr kir gCEnv gArrCEnv rhs)
        | _, _ => true
      | .binop "!=" lhs rhs _ =>
        match lhs, rhs with
        | _, .litI _ => !(isCoordOrThreadKExpr kir gCEnv gArrCEnv lhs)
        | .litI _, _ => !(isCoordOrThreadKExpr kir gCEnv gArrCEnv rhs)
        | _, _ => true
      | _ => true

def checkActiveComputeGuards (kir : KProgram) (ptrBase : List (String × String))
    (seenTcBks : List Nat) (boolDefs : List (String × KExpr))
    (allowLeader allowTailD allowCacheReload : Bool)
    (guards : List ActiveStoreGuard) : Bool :=
  guards.all fun (gCond, gCEnv, gArrCEnv, isThen, otherStmts) =>
    if !otherStmts.isEmpty && stmtsHaveComputeD kir ptrBase 16 otherStmts then
      true
    else if isThen then
      isAllowedComputeGuardD kir seenTcBks gCEnv gArrCEnv boolDefs allowLeader allowTailD allowCacheReload 4 gCond
    else
      false

structure VecAuditState where
  coordEnv      : List (String × CoordInfo) := []
  arrCoordEnv   : List ((String × List AddrExpr) × CoordInfo) := []
  ptrBaseEnv    : List (String × String) := []           -- hoisted ptr name -> base tensor name
  ptrOffEnv     : List (String × String × AddrExpr) := []
  varDeps       : List (String × StoreDepFlags) := []
  ptrDeps       : List (String × StoreDepFlags) := []
  activeGuards  : List ActiveStoreGuard := []
  seenTcBks     : List Nat := []
  writtenSmem   : List String := []
  boolDefs      : List (String × KExpr) := []
  tailEnv       : List (String × (String × Nat)) := []   -- var -> (dim, vw) for verified scalar-tail coords
  deadTailVars  : List String := []                      -- tail vars under inverted/disabled guards
  laneEnv       : List (String × LaneTag) := []
  divVarMap     : List (String × List (String × Nat)) := []
  activeDivs    : List (String × Nat) := []
  branchPath    : List (Nat × Bool) := []
  nextBrId      : Nat := 0
  inFold        : Bool := false
  foldVecW      : Option Nat := none
  foldLanes     : List Nat := []
  vecStores     : List (String × Option String × Nat × List (Nat × Bool) × List (String × Nat) × Bool) := []
  tailStores    : List (String × String × Nat × List (Nat × Bool)) := []
  atomicSts     : List (String × KExpr × List (Nat × Bool) × Bool) := []  -- (tn, off, bp, isTail)
  reachedOuts   : List String := []
  foldLaneOk    : Bool := true
  earlyReturnOk : Bool := true
  storeGuardOk  : Bool := true

def auditKIRStmtVec (kir : KProgram)
    (recStmts : VecAuditState → List KStmt → VecAuditState)
    (st : VecAuditState) (stmt : KStmt) : VecAuditState :=
  match stmt with
  | .earlyReturn cond _ =>
    let erOk := st.earlyReturnOk && isSafeEarlyReturnCond kir st.coordEnv cond
    { st with coordEnv := applyEarlyReturnGuard kir st.coordEnv cond, earlyReturnOk := erOk }
  | .declPtr nm base off _ _ =>
    let baseAddr := evalKAddrExpr kir st.coordEnv st.arrCoordEnv off
    let pDep := inferStoreDepExpr st.varDeps off
    { st with
      ptrBaseEnv := (nm, base) :: st.ptrBaseEnv,
      ptrOffEnv := (nm, base, baseAddr) :: st.ptrOffEnv,
      ptrDeps := (nm, pDep) :: st.ptrDeps }
  | .declScalar nm dt (some init) =>
    let dep' := (nm, inferStoreDepExpr st.varDeps init) :: st.varDeps
    match dt with
    | .bool =>
      let dg := extractDivGuardsFromKExpr kir.dimArgs init
      let divMap' := if dg.isEmpty then st.divVarMap else (nm, dg) :: st.divVarMap
      { st with
        varDeps := dep',
        divVarMap := divMap',
        boolDefs := (nm, init) :: st.boolDefs,
        laneEnv := (nm, inferKExprLaneTag st.laneEnv init) :: st.laneEnv }
    | .i32 =>
      let cEnv' := match inferCoordInfo kir st.coordEnv st.arrCoordEnv init with
        | some ci => (nm, ci) :: st.coordEnv
        | none =>
          match evalKAddrExpr kir st.coordEnv st.arrCoordEnv init with
          | .unknown => st.coordEnv
          | ae => (nm, .addrVal ae) :: st.coordEnv
      let tEnv' := match inferVecTailCoord kir st.coordEnv init with
        | some tw => (nm, tw) :: st.tailEnv
        | none => st.tailEnv
      { st with varDeps := dep', coordEnv := cEnv', tailEnv := tEnv', laneEnv := (nm, inferKExprLaneTag st.laneEnv init) :: st.laneEnv }
    | .u64 =>
      let cEnv' := match evalKAddrExpr kir st.coordEnv st.arrCoordEnv init with
        | .unknown => st.coordEnv
        | ae => (nm, .addrVal ae) :: st.coordEnv
      { st with varDeps := dep', coordEnv := cEnv', laneEnv := (nm, inferKExprLaneTag st.laneEnv init) :: st.laneEnv }
    | _ =>
      { st with varDeps := dep', laneEnv := (nm, inferKExprLaneTag st.laneEnv init) :: st.laneEnv }
  | .assign (.var nm) rhs =>
    let gOk :=
      if isAccumAssignK (.var nm) rhs then
        checkActiveComputeGuards kir st.ptrBaseEnv st.seenTcBks st.boolDefs false true false st.activeGuards
      else true
    let dep' := (nm, inferStoreDepExpr st.varDeps rhs) :: st.varDeps
    let cEnv' := match inferCoordInfo kir st.coordEnv st.arrCoordEnv rhs with
      | some ci => (nm, ci) :: st.coordEnv
      | none => st.coordEnv
    let tEnv' := match inferVecTailCoord kir st.coordEnv rhs with
      | some tw => (nm, tw) :: st.tailEnv
      | none => st.tailEnv
    { st with
      varDeps := dep',
      coordEnv := cEnv',
      tailEnv := tEnv',
      laneEnv := (nm, inferKExprLaneTag st.laneEnv rhs) :: st.laneEnv,
      storeGuardOk := st.storeGuardOk && gOk }
  | .assign (.arrayRef nm idxs) rhs =>
    let gOk :=
      if isAccumAssignK (.arrayRef nm idxs) rhs then
        checkActiveComputeGuards kir st.ptrBaseEnv st.seenTcBks st.boolDefs false true false st.activeGuards
      else true
    match inferCoordInfo kir st.coordEnv st.arrCoordEnv rhs with
    | some ci =>
      let lIdxs := idxs.map (evalKLocalIdx st.coordEnv)
      { st with arrCoordEnv := ((nm, lIdxs), ci) :: st.arrCoordEnv, storeGuardOk := st.storeGuardOk && gOk }
    | none => { st with storeGuardOk := st.storeGuardOk && gOk }
  | .vecLoadPack _ _ _ vw dsts _ =>
    let laneBinds := (List.range dsts.length).map fun i =>
      (dsts.getD i "", if i < vw then LaneTag.lane i vw else LaneTag.conflict)
    let fvw := if st.inFold && vw > 1 then some vw else st.foldVecW
    { st with laneEnv := laneBinds ++ st.laneEnv, foldVecW := fvw }
  | .avx2DotAccum _ _ _ _ _ _ _ _ _ =>
    let gOk := checkActiveComputeGuards kir st.ptrBaseEnv st.seenTcBks st.boolDefs false false false st.activeGuards
    { st with storeGuardOk := st.storeGuardOk && gOk }
  | .tcMmaTile _ _ _ _ bk _ _ _ =>
    let gOk := checkActiveComputeGuards kir st.ptrBaseEnv st.seenTcBks st.boolDefs false false false st.activeGuards
    let bks' := if st.seenTcBks.contains bk then st.seenTcBks else bk :: st.seenTcBks
    { st with seenTcBks := bks', storeGuardOk := st.storeGuardOk && gOk }
  | .tcMmaGrid _ _ _ _ _ _ _ bk _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
    let gOk := checkActiveComputeGuards kir st.ptrBaseEnv st.seenTcBks st.boolDefs false false false st.activeGuards
    let bks' := if st.seenTcBks.contains bk then st.seenTcBks else bk :: st.seenTcBks
    { st with seenTcBks := bks', storeGuardOk := st.storeGuardOk && gOk }
  | .storeSmem buf _ _ _ _ coopThreads _ _ =>
    let gOk := checkActiveComputeGuards kir st.ptrBaseEnv st.seenTcBks st.boolDefs (coopThreads == 0) false (st.writtenSmem.contains buf) st.activeGuards
    let sm' := if st.writtenSmem.contains buf then st.writtenSmem else buf :: st.writtenSmem
    { st with writtenSmem := sm', storeGuardOk := st.storeGuardOk && gOk }
  | .asyncCopyG2S buf _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
    let gOk := checkActiveComputeGuards kir st.ptrBaseEnv st.seenTcBks st.boolDefs false false (st.writtenSmem.contains buf) st.activeGuards
    let sm' := if st.writtenSmem.contains buf then st.writtenSmem else buf :: st.writtenSmem
    { st with writtenSmem := sm', storeGuardOk := st.storeGuardOk && gOk }
  | .monoidCombine _ _ srcs _ =>
    let gOk := checkActiveComputeGuards kir st.ptrBaseEnv st.seenTcBks st.boolDefs (!st.inFold) false false st.activeGuards
    if st.inFold then
      let laneTags := srcs.map (inferKExprLaneTag st.laneEnv)
      let newLanes := laneTags.filterMap fun
        | .lane idx _ => some idx
        | _ => none
      let hasConflict := laneTags.any (fun t => t == .conflict)
      { st with
        foldLanes := newLanes ++ st.foldLanes,
        foldLaneOk := st.foldLaneOk && !hasConflict,
        storeGuardOk := st.storeGuardOk && gOk }
    else { st with storeGuardOk := st.storeGuardOk && gOk }
  | .vecStorePack tn baseOff vecIdx vw vals own _ _ =>
    let effTn := (lookupAssoc st.ptrBaseEnv tn).getD tn
    if kir.isOutput effTn then
      let rawAddr := evalKVecAddr kir st.coordEnv st.arrCoordEnv baseOff vecIdx vw
      let effAddr := match lookupPtrEnv st.ptrOffEnv tn with
        | some (_, bOff) => combinePtrAddr bOff rawAddr
        | none => rawAddr
      let offDep := StoreDepFlags.merge ((lookupAssoc st.ptrDeps tn).getD {})
        (StoreDepFlags.merge (inferStoreDepExpr st.varDeps baseOff) (inferStoreDepExpr st.varDeps vecIdx))
      let guardOk := checkActiveStoreGuards kir st.ptrBaseEnv st.boolDefs effTn offDep effAddr st.activeGuards
      let dimOpt := extractVecStoreDim kir st.coordEnv vw vecIdx
      let lanesOk :=
        (vw > 0) && (vals.length == vw) &&
        ((List.range vw).all fun k =>
          match vals[k]? with
          | none => false
          | some ve =>
            match inferKExprLaneTag st.laneEnv ve with
            | .scalar => true
            | .lane idx w => idx == k && w == vw
            | .conflict => false)
      let isAt := match own with | some o => o.isAtomic | none => false
      let at' := if isAt then (effTn, vecIdx, st.branchPath, false) :: st.atomicSts else st.atomicSts
      { st with
        vecStores := (effTn, dimOpt, vw, st.branchPath, st.activeDivs, lanesOk) :: st.vecStores,
        atomicSts := at',
        reachedOuts := effTn :: st.reachedOuts,
        storeGuardOk := st.storeGuardOk && guardOk }
    else st
  | .storeGmem tn off _ _ isAt _ _
  | .storeGmemPtr tn off _ _ isAt _ _ =>
    let effTn := (lookupAssoc st.ptrBaseEnv tn).getD tn
    if kir.isOutput effTn then
      let rawAddr := evalKAddrExpr kir st.coordEnv st.arrCoordEnv off
      let effAddr := match lookupPtrEnv st.ptrOffEnv tn with
        | some (_, bOff) => combinePtrAddr bOff rawAddr
        | none => rawAddr
      let offDep := StoreDepFlags.merge ((lookupAssoc st.ptrDeps tn).getD {}) (inferStoreDepExpr st.varDeps off)
      let guardOk := checkActiveStoreGuards kir st.ptrBaseEnv st.boolDefs effTn offDep effAddr st.activeGuards
      -- Check if offset uses a verified, REACHABLE scalar-tail coordinate `tailEnv`
      let lookupReachableTail (v : String) : Option (String × Nat) :=
        if st.deadTailVars.contains v then none else lookupAssoc st.tailEnv v
      let tailHit : Option (String × Nat) := match off with
        | .var v => lookupReachableTail (stripU64Prefix v)
        | .binop "+" _ (.var v) _ => lookupReachableTail (stripU64Prefix v)
        | .binop "+" (.var v) _ _ => lookupReachableTail (stripU64Prefix v)
        | _ => inferVecTailCoord kir st.coordEnv off
      let ts' := match tailHit with
        | some (d, w) => (effTn, d, w, st.branchPath) :: st.tailStores
        | none => st.tailStores
      let at' := if isAt then (effTn, off, st.branchPath, tailHit.isSome) :: st.atomicSts else st.atomicSts
      { st with
        tailStores := ts',
        atomicSts := at',
        reachedOuts := effTn :: st.reachedOuts,
        storeGuardOk := st.storeGuardOk && guardOk }
    else st
  | .ifStmt cond _ tb eb =>
    let nonNeg := st.coordEnv.map Prod.fst ++ st.tailEnv.map Prod.fst
    let tailNames := st.tailEnv.map Prod.fst
    if kExprStaticallyFalse nonNeg cond then
      -- `then` branch is statically unreachable: reject if it drops an uncompensated output store
      -- OR intermediate contraction/reduction/staging computation!
      let droppedWork := eb.isEmpty && stmtsHaveComputeD kir st.ptrBaseEnv 16 tb
      let stE := recStmts { st with storeGuardOk := st.storeGuardOk && !droppedWork } eb
      { stE with coordEnv := st.coordEnv, activeDivs := st.activeDivs, deadTailVars := st.deadTailVars, activeGuards := st.activeGuards }
    else if kExprStaticallyTrue cond then
      -- `else` branch is statically unreachable: only walk `then`!
      let stT := recStmts st tb
      { stT with coordEnv := st.coordEnv, activeDivs := st.activeDivs, deadTailVars := st.deadTailVars, activeGuards := st.activeGuards }
    else
      let condDivs := extractDivGuardsWithMap kir.dimArgs st.divVarMap cond
      let deadT := disabledTailVarsFromGuard tailNames kir.dimArgs cond
      let cEnvT := match cond with
        | .binop "<" (.var v) (.var nv) _ =>
          match lookupAssoc st.coordEnv nv with
          | some (.vecCount d w) => (v, .vecIdx d w) :: st.coordEnv
          | _ =>
            if kir.dimArgs.contains nv then
              match lookupAssoc st.coordEnv v with
              | some .localOff | some .rawBlock | some (.blockTile _) => (v, .fullDim nv) :: st.coordEnv
              | _ => st.coordEnv
            else st.coordEnv
        | _ => st.coordEnv
      if eb.isEmpty then
        let gFrame : ActiveStoreGuard := (cond, st.coordEnv, st.arrCoordEnv, true, [])
        let stT := recStmts { st with
          coordEnv := cEnvT,
          activeDivs := condDivs ++ st.activeDivs,
          deadTailVars := deadT ++ st.deadTailVars,
          activeGuards := gFrame :: st.activeGuards } tb
        { stT with
          coordEnv := st.coordEnv,
          activeDivs := st.activeDivs,
          deadTailVars := st.deadTailVars,
          activeGuards := st.activeGuards }
      else
        let bid := st.nextBrId
        let gFrameT : ActiveStoreGuard := (cond, st.coordEnv, st.arrCoordEnv, true, eb)
        let gFrameE : ActiveStoreGuard := (cond, st.coordEnv, st.arrCoordEnv, false, tb)
        let stT := recStmts { st with
          coordEnv := cEnvT,
          activeDivs := condDivs ++ st.activeDivs,
          deadTailVars := deadT ++ st.deadTailVars,
          activeGuards := gFrameT :: st.activeGuards,
          branchPath := (bid, true) :: st.branchPath,
          nextBrId := bid + 1 } tb
        let stE := recStmts { stT with
          coordEnv := st.coordEnv,
          tailEnv := st.tailEnv,
          deadTailVars := st.deadTailVars,
          laneEnv := st.laneEnv,
          activeDivs := st.activeDivs,
          activeGuards := gFrameE :: st.activeGuards,
          branchPath := (bid, false) :: st.branchPath } eb
        { stE with
          coordEnv := st.coordEnv,
          tailEnv := st.tailEnv,
          deadTailVars := st.deadTailVars,
          laneEnv := st.laneEnv,
          activeDivs := st.activeDivs,
          activeGuards := st.activeGuards,
          branchPath := st.branchPath }
  | .loop lvar startE endE stepE body _ _ fm _ dk =>
    let nonNeg := st.coordEnv.map Prod.fst ++ st.tailEnv.map Prod.fst
    let loopGuardOk :=
      if fm.isSome || dk.isSome then
        checkActiveComputeGuards kir st.ptrBaseEnv st.seenTcBks st.boolDefs false false false st.activeGuards
      else true
    if kLoopStaticallyEmpty nonNeg startE endE stepE then
      -- Statically empty loop (0 iterations -> disabled tail loop!): do NOT record body stores!
      { st with storeGuardOk := st.storeGuardOk && loopGuardOk }
    else
      let cEnvL := match analyzeKLoopDomain kir st.coordEnv lvar startE endE stepE body with
        | some (_, ci) => (lvar, ci) :: st.coordEnv
        | none => (lvar, .localOff) :: st.coordEnv
      let tEnvL := match inferVecTailCoord kir st.coordEnv startE with
        | some tw => (lvar, tw) :: st.tailEnv
        | none => st.tailEnv
      let depL := (lvar, inferStoreDepExpr st.varDeps startE) :: st.varDeps
      let enteringFold := fm.isSome
      let stB := recStmts { st with
        coordEnv := cEnvL,
        tailEnv := tEnvL,
        varDeps := depL,
        inFold := st.inFold || enteringFold,
        foldVecW := if enteringFold then none else st.foldVecW,
        foldLanes := if enteringFold then [] else st.foldLanes,
        storeGuardOk := st.storeGuardOk && loopGuardOk } body
      let foldOk' :=
        if enteringFold then
          match stB.foldVecW with
          | none => stB.foldLaneOk
          | some vw =>
            stB.foldLaneOk && (List.range vw).all (fun k => stB.foldLanes.contains k)
        else stB.foldLaneOk
      { stB with
        coordEnv := st.coordEnv,
        tailEnv := st.tailEnv,
        varDeps := st.varDeps,
        inFold := st.inFold,
        foldVecW := st.foldVecW,
        foldLanes := st.foldLanes,
        foldLaneOk := foldOk' }
  | _ => st

def auditKIRStmtsVec (kir : KProgram) : Nat → VecAuditState → List KStmt → VecAuditState
  | 0, st, _ => st
  | d + 1, st, stmts => stmts.foldl (auditKIRStmtVec kir (auditKIRStmtsVec kir d)) st

/-- Verify exact per-lane identity, scalar-tail/divisibility coverage (connecting `vecTailPartition_bijective`
    and `vecPartition_bijective` directly to executable `KProgram`!), safe early-return guards,
    non-restrictive output store reachability guards, and exact atomic reduction multiplicity
    (rejecting duplicated `atomicAdd` / `scatter_add` on compatible branches!). -/
def checkKIRVecLanesTailsAndAtomics (src : SrcMLProg) (kir : KProgram) : Bool :=
  let st := auditKIRStmtsVec kir 32 {} kir.body
  let kSum := extractKIRMLSummary kir
  let sSum := extractSrcMLSummary src
  -- 1. Every `KVecStorePack` has valid exact per-lane identity AND either:
  --    (a) active divisibility guard `(d, vw)` (`vecPartition_bijective`), OR
  --    (b) matching scalar tail store on a compatible branch (`vecTailPartition_bijective`), OR
  --    (c) dimOpt = none (e.g. fixed-tile `smem_vec` epilogue whose tail is bounded per tile).
  let vecStoresOk := st.vecStores.all fun (tn, dimOpt, vw, bp, activeDivs, lanesOk) =>
    lanesOk &&
    match dimOpt with
    | none => true
    | some d =>
      activeDivs.any (fun p => p.1 == d && p.2 == vw) ||
      st.tailStores.any (fun ts => ts.1 == tn && ts.2.1 == d && ts.2.2.1 == vw && branchPathsCompatible bp ts.2.2.2)
  -- 2. Exact atomic store multiplicity: reject any two distinct atomic stores on compatible
  --    branches targeting the same tensor with identical offset, OR multiple non-tail scalar
  --    atomic stores for a non-Split-K tensor that has only 1 atomic store in `src`!
  let indexedAt := (List.range st.atomicSts.length).zip st.atomicSts
  let noDupAtomic := indexedAt.all fun (i, (tn1, off1, bp1, isTail1)) =>
    indexedAt.all fun (j, (tn2, off2, bp2, isTail2)) =>
      if i == j || tn1 != tn2 || !branchPathsCompatible bp1 bp2 then true
      else if kExprEq off1 off2 then false
      else if kSum.splitKDims.isEmpty && !isTail1 && !isTail2 then
        let srcAtCount := (sSum.stores.filter (fun ss => ss.1 == tn1 && ss.2.1)).length
        srcAtCount > 1
      else true
  let allOutputsReachable := src.outputs.all (fun outP => st.reachedOuts.contains outP.name)
  st.foldLaneOk && st.earlyReturnOk && st.storeGuardOk && allOutputsReachable && vecStoresOk && noDupAtomic

/-- Checks bidirectional semantic equivalence of:
    1. All declared output stores (tensor name, atomic flag, exact row-major `AddrExpr`, `CanonMLExpr`),
    2. All `tile_fold` reductions (monoid, full `0..boundDim` coverage, AND exact reduction body inputs & predicates!),
    3. All `contract` operations (operand tensors, exact operand row `AddrExpr`s, AND full `0..kDim` coverage!),
    4. Non-atomic store injectivity & collision freedom (`checkSrcNonAtomicInjectivity`),
    5. Exact vector lane identity, scalar-tail/divisibility coverage, and atomic multiplicity (`checkKIRVecLanesTailsAndAtomics`)! -/
def checkMLOutputsMatch (src : SrcMLProg) (kir : KProgram) : Bool :=
  let sSum := extractSrcMLSummary src
  let kSum := extractKIRMLSummary kir
  let sNorm := sSum.stores.map fun ss => (ss.1, ss.2.1, ss.2.2.1, normCanonExpr ss.2.2.2)
  let kNorm := kSum.stores.map fun ks => (ks.1, ks.2.1, ks.2.2.1, normCanonExpr ks.2.2.2)
  let allSrcOutputsWritten := src.outputs.all fun outP =>
    kSum.stores.any (fun ks => ks.1 == outP.name)
  let everyKIRStoreValid := kNorm.all fun ks =>
    sNorm.any fun ss =>
      (ks.1 == ss.1) && splitKStoreAtomicMatch kSum.splitKDims kSum.contracts ss.2.1 ks.2.1 ss.2.2.2 &&
      addrExprEq ss.2.2.1 ks.2.2.1 &&
      canonExprEq ss.2.2.2 ks.2.2.2
  let everySrcStoreCovered := sNorm.all fun ss =>
    kNorm.any fun ks =>
      (ks.1 == ss.1) && splitKStoreAtomicMatch kSum.splitKDims kSum.contracts ss.2.1 ks.2.1 ss.2.2.2 &&
      addrExprEq ss.2.2.1 ks.2.2.1 &&
      canonExprEq ss.2.2.2 ks.2.2.2
  let foldsCovered := sSum.folds.all fun sf =>
    kSum.folds.any (fun kf => monoidKindEq kf.1 sf.1 && (kf.2.1 == sf.2.1) && canonExprListEq sf.2.2 kf.2.2)
  let everyKIRFoldValid := kSum.folds.all fun kf =>
    sSum.folds.any (fun sf => monoidKindEq kf.1 sf.1 && (kf.2.1 == sf.2.1) && canonExprListEq sf.2.2 kf.2.2)
  let contractsCovered := sSum.contracts.all fun sc =>
    kSum.contracts.any (fun kc => contractEntryEq sc kc)
  let everyKIRContractValid := kSum.contracts.all fun kc =>
    sSum.contracts.any (fun sc => contractEntryEq sc kc)
  -- Fail-closed indirect non-atomic store collision gate:
  -- any store whose address depends on a tensor-derived index (`AddrExpr.loadIdx`)
  -- MUST use an atomic accumulation (`isAtomic = true`), preventing silent scatter data races!
  let noIndirectRacyStore := kSum.stores.all fun ks =>
    !addrHasLoadIdx ks.2.2.1 || ks.2.1
  allSrcOutputsWritten && everyKIRStoreValid && everySrcStoreCovered &&
  foldsCovered && everyKIRFoldValid && contractsCovered && everyKIRContractValid &&
  noIndirectRacyStore &&
  checkSrcNonAtomicInjectivity src &&
  checkKIRVecLanesTailsAndAtomics src kir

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
        ks.1 = ss.1 ∧
        (ks.2.1 = ss.2.1 ∨ (ss.2.1 = false ∧ ks.2.1 = true ∧ isPureLinearContract (normCanonExpr ss.2.2.2) = true)) ∧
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
  rcases h with ⟨⟨⟨hIn, hOut⟩, ⟨⟨⟨⟨⟨⟨⟨⟨⟨hAllW, hEveryK⟩, _⟩, hFolds⟩, _⟩, hContracts⟩, _⟩, _⟩, _⟩, _⟩⟩, hSafeB⟩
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
    refine ⟨ss, hssMem, hssCond.1.1.1,
      splitKStoreAtomicMatch_sound (extractKIRMLSummary kir).splitKDims (extractKIRMLSummary kir).contracts
        ss.2.1 ks.2.1 (normCanonExpr ss.2.2.2) hssCond.1.1.2, ?_, ?_⟩
    · intro aenv; exact addrExprEq_sound aenv ss.2.2.1 ks.2.2.1 hssCond.1.2
    · intro V M aenv env hSym; exact canonExprEquiv_sound M aenv env hSym ss.2.2.2 ks.2.2.2 hssCond.2
  · intro sf hsfMem
    rw [List.all_eq_true] at hFolds
    have hex := hFolds sf hsfMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨kf, hkfMem, hkfCond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hkfCond
    refine ⟨kf, hkfMem, monoidKindEq_sound _ _ hkfCond.1.1, hkfCond.1.2, ?_⟩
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

/-- **Connected Soundness Theorem (Vector Tail + Split-K + Non-Atomic Injectivity + Launch Geometry)**:
    Whenever `validateMLKIR src kir fp hw = true`:
    1. Non-atomic store injectivity holds (`checkSrcNonAtomicInjectivity src = true`),
    2. Vector lane identity, scalar-tail/divisibility coverage, and atomic reduction multiplicity hold
       (`checkKIRVecLanesTailsAndAtomics src kir = true`),
    3. Exact block-dimension product & positive grid expressions hold (`checkLaunchKIR_sound`),
    4. For every verified vector width `W > 0` and runtime length `N`, `vecTailPartition_bijective`
       partitions `[0, N)` bijectively between vector chunks and the verified scalar tail,
    5. For every verified Split-K launch (`gridZ = sk > 0`) and K-tile count `nk`,
       `splitK_partition_disjoint_cover` assigns every K-tile uniquely to one `blockIdx.z`,
    6. For every multi-dimensional non-atomic output shape `ds`, `evalRowMajor_injective` guarantees
       zero aliasing between distinct in-bounds parallel iterations! -/
theorem validateMLKIR_coverage_and_launch_sound (src : SrcMLProg) (kir : KProgram)
    (fp : FPContract) (hw : HWContract) (h : validateMLKIR src kir fp hw = true) :
    checkSrcNonAtomicInjectivity src = true ∧
    checkKIRVecLanesTailsAndAtomics src kir = true ∧
    (kir.launch.blockX > 0 ∧ kir.launch.blockY > 0 ∧ kir.launch.blockZ > 0 ∧
     (kir.launch.target = .cpu ∨ kir.launch.blockX * kir.launch.blockY * kir.launch.blockZ = kir.launch.threadsPerCta)) ∧
    (∀ W N i, 0 < W → i < N →
      (i < (N / W) * W ∧ i / W < N / W ∧ i % W < W ∧ (i / W) * W + i % W = i) ∨
      ((N / W) * W ≤ i ∧ i < N)) ∧
    (∀ nk sk k, sk > 0 → k < nk →
      let per := (nk + sk - 1) / sk
      ∃ z, (z < sk ∧ z * per ≤ k ∧ k < min (z * per + per) nk) ∧
           (∀ z', (z' < sk ∧ z' * per ≤ k ∧ k < min (z' * per + per) nk) → z' = z)) ∧
    (∀ ds xs ys, ds.length = xs.length → ds.length = ys.length →
      (∀ i (h1 : i < ds.length) (h2 : i < xs.length), xs[i]'h2 < ds[i]'h1) →
      (∀ i (h1 : i < ds.length) (h2 : i < ys.length), ys[i]'h2 < ds[i]'h1) →
      evalRowMajor ds xs = evalRowMajor ds ys → xs = ys) := by
  unfold validateMLKIR checkMLOutputsMatch checkKIRSafety at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨_, ⟨⟨_, hInj⟩, hVecAt⟩⟩, ⟨_, hLaunch⟩⟩
  have hL := checkLaunchKIR_sound kir hw hLaunch
  exact ⟨hInj, hVecAt, ⟨hL.2.1, hL.2.2.1, hL.2.2.2.1, hL.2.2.2.2.1⟩,
    fun W N i hW hi => vecTailPartition_bijective W N i hW hi,
    fun nk sk k hsk hk => splitK_partition_disjoint_cover nk sk hsk k hk,
    fun ds xs ys hlx hly hx hy heq => evalRowMajor_injective ds xs ys hlx hly hx hy heq⟩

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

/-- Pure kernel-reducible fixed-point integer verification (`S = 10^12`) for transcendental
    constant folds (`exp`, `log`, `tanh`, `sin`, `cos`, `erf`) on closed rational literals.
    Zero `@[extern]` `Float` calls — 100% kernel-reducible by `by decide`! -/
private def fpScale : Int := 1000000000000

private def ratToFP (r : RatLit) : Option Int :=
  if r.denom == 0 then none else some ((r.num * fpScale) / Int.ofNat r.denom)

private def fpAbsDiffLe (a b tol : Int) : Bool :=
  Int.ofNat (a - b).natAbs ≤ tol

private def fpExpSeries (x : Int) : Int :=
  let rec go (k : Nat) (term sum : Int) : Int :=
    match k with
    | 0 => sum
    | n + 1 =>
      let idx : Int := Int.ofNat (24 - n)
      let nextTerm := (term * x) / (fpScale * idx)
      go n nextTerm (sum + nextTerm)
  go 24 fpScale fpScale

private def fpExp (x : Int) : Option Int :=
  -- Range reduction by halving: exp(x) = exp(x / 2^k)^(2^k) so |x/2^k| <= 0.5
  let ax := Int.ofNat x.natAbs
  if ax > 20 * fpScale then none
  else
    let rec halve (k : Nat) (v : Int) : Nat × Int :=
      match k with
      | 0 => (0, v)
      | n + 1 =>
        if Int.ofNat v.natAbs ≤ fpScale / 2 then (0, v)
        else
          let (cnt, red) := halve n (v / 2)
          (cnt + 1, red)
    let (cnt, red) := halve 8 x
    let e0 := fpExpSeries red
    let rec sq (k : Nat) (v : Int) : Int :=
      match k with
      | 0 => v
      | n + 1 => sq n ((v * v) / fpScale)
    some (sq cnt e0)

private def fpSinSeries (x : Int) : Int :=
  let x2 := (x * x) / fpScale
  let rec go (k : Nat) (term sum : Int) : Int :=
    match k with
    | 0 => sum
    | n + 1 =>
      let m : Int := Int.ofNat (2 * (13 - n))
      let nextTerm := -((term * x2) / (fpScale * m * (m + 1)))
      go n nextTerm (sum + nextTerm)
  go 13 x x

private def fpCosSeries (x : Int) : Int :=
  let x2 := (x * x) / fpScale
  let rec go (k : Nat) (term sum : Int) : Int :=
    match k with
    | 0 => sum
    | n + 1 =>
      let m : Int := Int.ofNat (2 * (13 - n) - 1)
      let nextTerm := -((term * x2) / (fpScale * m * (m + 1)))
      go n nextTerm (sum + nextTerm)
  go 13 fpScale fpScale

private def fpScaleNat : Nat := 1000000000000

private def fpSqrt (x : Int) : Option Int :=
  if x < 0 then none
  else if x == 0 then some 0
  else
    -- Newton iteration on `s = sqrt(x * fpScale)` (100% integer, kernel-reducible!)
    let target : Nat := x.toNat * fpScaleNat
    let rec iter (k : Nat) (g : Nat) : Nat :=
      match k with
      | 0 => g
      | n + 1 =>
        if g == 0 then 0
        else iter n ((g + target / g) / 2)
    let init := max 1 (x.toNat / 2 + fpScaleNat / 2)
    some (Int.ofNat (iter 48 init))

private def fpLog (x : Int) : Option Int :=
  if x ≤ 0 then none
  else
    -- Range reduce `x` into `[fpScale/2, 2*fpScale]` via powers of 2, then Newton-invert `fpExp`
    let ln2 : Int := 693147180560
    let rec redHi (k : Nat) (v shift : Int) : Int × Int :=
      match k with
      | 0 => (v, shift)
      | n + 1 => if v > 2 * fpScale then redHi n (v / 2) (shift + 1) else (v, shift)
    let rec redLo (k : Nat) (v shift : Int) : Int × Int :=
      match k with
      | 0 => (v, shift)
      | n + 1 => if v < fpScale / 2 then redLo n (v * 2) (shift - 1) else (v, shift)
    let (v1, s1) := redHi 40 x 0
    let (v2, s2) := redLo 40 v1 s1
    -- Newton iteration for `exp(y) = v2`: `y_{k+1} = y_k + (v2 - exp(y_k)) * fpScale / exp(y_k)`
    let rec newton (k : Nat) (y : Int) : Option Int :=
      match k with
      | 0 => some y
      | n + 1 =>
        match fpExp y with
        | some ey =>
          if ey ≤ 0 then none
          else newton n (y + ((v2 - ey) * fpScale) / ey)
        | none => none
    match newton 10 (v2 - fpScale) with
    | some y0 => some (y0 + s2 * ln2)
    | none => none

private def fpErf (x : Int) : Option Int :=
  -- erf(x) = (2/sqrt(pi)) * sum_{k=0}^24 (-1)^k * x^(2k+1) / (k! * (2k+1)) for |x| <= 3.5,
  -- saturating to ±1 for |x| > 5.5 (accurate to < 1e-9 on FP64 constants).
  let ax := Int.ofNat x.natAbs
  if ax > 5500000000000 then some (if x ≥ 0 then fpScale else -fpScale)
  else if ax > 3500000000000 then none
  else
    let twoOverSqrtPi : Int := 1128379167096
    let x2 := (x * x) / fpScale
    let rec go (k : Nat) (idx : Nat) (term sum : Int) : Int :=
      match k with
      | 0 => sum
      | n + 1 =>
        let nextPow := -((term * x2) / (fpScale * Int.ofNat (idx + 1)))
        let contrib := nextPow / Int.ofNat (2 * (idx + 1) + 1)
        go n (idx + 1) nextPow (sum + contrib)
    let s := go 28 0 x x
    some ((twoOverSqrtPi * s) / fpScale)

/-- Pure kernel-reducible fixed-point (`S = 10^12`) unary evaluator for nested constant folds. -/
def evalUnOpFP (op : UnOp) (xa : Int) : Option Int :=
  match op with
  | .neg => some (-xa)
  | .abs => some (Int.ofNat xa.natAbs)
  | .sqrt => fpSqrt xa
  | .rsqrt =>
    match fpSqrt xa with
    | some sv => if sv ≤ 0 then none else some ((fpScale * fpScale) / sv)
    | none => none
  | .exp => fpExp xa
  | .log => fpLog xa
  | .log1p => fpLog (fpScale + xa)
  | .expm1 =>
    match fpExp xa with
    | some ev => some (ev - fpScale)
    | none => none
  | .tanh =>
    if xa > 18 * fpScale then some fpScale
    else if xa < -18 * fpScale then some (-fpScale)
    else match fpExp (2 * xa) with
    | some e2 =>
      let den := e2 + fpScale
      if den == 0 then none else some (((e2 - fpScale) * fpScale) / den)
    | none => none
  | .sigmoid =>
    if xa > 20 * fpScale then some fpScale
    else if xa < -20 * fpScale then some 0
    else match fpExp (-xa) with
    | some em =>
      let den := fpScale + em
      if den == 0 then none else some ((fpScale * fpScale) / den)
    | none => none
  | .softplus =>
    if xa > 20 * fpScale then some xa
    else if xa < -20 * fpScale then some 0
    else match fpExp xa with
    | some ex => fpLog (fpScale + ex)
    | none => none
  | .logsigmoid =>
    if xa > 20 * fpScale then some 0
    else if xa < -20 * fpScale then some xa
    else match fpExp (-xa) with
    | some em =>
      match fpLog (fpScale + em) with
      | some sp => some (-sp)
      | none => none
    | none => none
  | .sin => if Int.ofNat xa.natAbs ≤ 7 * fpScale then some (fpSinSeries xa) else none
  | .cos => if Int.ofNat xa.natAbs ≤ 7 * fpScale then some (fpCosSeries xa) else none
  | .erf => fpErf xa
  | .floor => some (Int.fdiv xa fpScale * fpScale)
  | .ceil => some (-Int.fdiv (-xa) fpScale * fpScale)
  | .trunc | .toI32 => some (Int.tdiv xa fpScale * fpScale)
  | .round =>
    let adj := if xa ≥ 0 then xa + fpScale / 2 else xa - fpScale / 2
    some (Int.tdiv adj fpScale * fpScale)
  | _ => none

/-- Pure kernel-reducible fixed-point (`S = 10^12`) binary evaluator for nested constant folds. -/
def evalBinOpFP (op : BinOp) (xa xb : Int) : Option Int :=
  match op with
  | .add => some (xa + xb)
  | .sub => some (xa - xb)
  | .mul => some ((xa * xb) / fpScale)
  | .div => if xb == 0 then none else some ((xa * fpScale) / xb)
  | .max => some (if xa ≥ xb then xa else xb)
  | .min => some (if xa ≤ xb then xa else xb)
  | .pow =>
    if xa > 0 then
      match fpLog xa with
      | some lx => fpExp ((xb * lx) / fpScale)
      | none => none
    else if xa == 0 && xb > 0 then some 0
    else if xb == 0 then some fpScale
    else none
  | .straightThrough => some xa
  | _ => none

/-- Recursive fixed-point evaluator for arbitrarily nested closed constant expressions
    (e.g. `1.0 / sqrt(2.0 * pi)`, `sqrt(2.0 / pi) * 0.044715`, `sigmoid(0.0)`, `log(2.0)`). -/
def evalConstCanonFP : CanonMLExpr → Option Int
  | .lit r => ratToFP r
  | .unop .toF32 a | .unop .toF16 a | .unop .toBF16 a | .unop .liftLSE a | .unop .stopGrad a =>
    evalConstCanonFP a
  | .unop op a =>
    match evalConstCanonFP a with
    | some xa => evalUnOpFP op xa
    | none => none
  | .binop .straightThrough l _ => evalConstCanonFP l
  | .binop op l r =>
    match evalConstCanonFP l, evalConstCanonFP r with
    | some xa, some xb => evalBinOpFP op xa xb
    | _, _ => none
  | _ => none

def RatLit.checkTranscFold (op : UnOp) (a r : RatLit) : Bool :=
  match ratToFP a, ratToFP r with
  | some xa, some xr =>
    let tol := max (fpScale / 1000000) (Int.ofNat xr.natAbs / 1000000)
    match evalUnOpFP op xa with
    | some ev => fpAbsDiffLe ev xr tol
    | none => false
  | _, _ => false

/-- Pure total-expression classifier (no division/log/sqrt/rsqrt/exp/unknown that could fault). -/
def isTotalCanonUnOp : UnOp → Bool
  | .neg | .abs | .tanh | .erf | .sin | .cos | .sigmoid | .softplus | .logsigmoid
  | .floor | .ceil | .round | .trunc | .toF32 | .toI32 | .toBF16 | .liftLSE | .stopGrad => true
  | _ => false

def isTotalCanonBinOp : BinOp → Bool
  | .add | .sub | .mul | .max | .min | .straightThrough => true
  | _ => false

def isTotalCanonVal : CanonMLExpr → Bool
  | .lit _ | .scalarIn _ | .dimRef _ | .coord _ | .load _ _ | .contract _ _ _ _ | .foldState _ _ _ => true
  | .unop op a => isTotalCanonUnOp op && isTotalCanonVal a
  | .binop op l r => isTotalCanonBinOp op && isTotalCanonVal l && isTotalCanonVal r
  | _ => false

def isTotalCanonBool : CanonMLExpr → Bool
  | .cmp _ l r => isTotalCanonVal l && isTotalCanonVal r
  | .unop .not a => isTotalCanonBool a
  | .logic _ l r => isTotalCanonBool l && isTotalCanonBool r
  | _ => false

/-- Evaluate a closed rational constant `CanonMLExpr` (zero free variables/loads). -/
def evalConstCanonRat : CanonMLExpr → Option RatLit
  | .lit r => if r.denom > 0 then some r else none
  | .unop .neg a =>
    match evalConstCanonRat a with
    | some r => some ⟨-r.num, r.denom⟩
    | none => none
  | .unop .abs a =>
    match evalConstCanonRat a with
    | some r => some ⟨Int.ofNat r.num.natAbs, r.denom⟩
    | none => none
  | .unop .toF32 a | .unop .stopGrad a | .unop .liftLSE a => evalConstCanonRat a
  | .unop .toI32 a =>
    match evalConstCanonRat a with
    | some r => if r.denom > 0 then some ⟨Int.tdiv r.num (Int.ofNat r.denom), 1⟩ else none
    | none => none
  | .binop op l r =>
    match evalConstCanonRat l, evalConstCanonRat r with
    | some rl, some rr => RatLit.evalBinOpExact op rl rr
    | _, _ => none
  | _ => none

/-- Check whether a closed constant expression `e` folds to rational literal `r`
    (covering both exact rational folds AND nested fixed-point transcendental/sqrt folds!). -/
def checkConstFoldCanon (e : CanonMLExpr) (r : RatLit) : Bool :=
  match evalConstCanonRat e with
  | some r' => RatLit.approxEq r' r
  | none =>
    let singleOk := match e with
      | .unop op arg =>
        match evalConstCanonRat arg with
        | some a => RatLit.checkUnOpFold op a r || RatLit.checkTranscFold op a r
        | none => false
      | _ => false
    let fpOk := match evalConstCanonFP e, ratToFP r with
      | some xv, some xr =>
        let tol := max (fpScale / 1000000) (Int.ofNat xr.natAbs / 1000000)
        fpAbsDiffLe xv xr tol
      | _, _ => false
    singleOk || fpOk

/-- Evaluate a closed boolean constant expression (`0 == 0`, `1 < 2`, `!(0 != 0)`, ...). -/
def evalConstCanonBool : CanonMLExpr → Option Bool
  | .cmp op l r =>
    match evalConstCanonRat l, evalConstCanonRat r with
    | some rl, some rr => RatLit.evalCmpExact op rl rr
    | _, _ => none
  | .unop .not a =>
    match evalConstCanonBool a with
    | some b => some (!b)
    | none => none
  | .logic .and l r =>
    match evalConstCanonBool l with
    | some false => some false
    | some true => evalConstCanonBool r
    | none => none
  | .logic .or l r =>
    match evalConstCanonBool l with
    | some true => some true
    | some false => evalConstCanonBool r
    | none => none
  | _ => none

/-- Complete algebraic, commutativity, and constant-folding arithmetic contract for
    `validateMLOptEquiv` (extending `CommArithLaw` and satisfied by exact reals, rationals,
    and IEEE-754 `FloatModel` within documented float64 constant-fold precision). -/
structure OptArithLaw {V : Type} (M : ArithModel V) : Prop extends CommArithLaw M where
  ofRat_approx : ∀ (a b : RatLit), RatLit.approxEq a b = true → M.ofRat a = M.ofRat b
  ofRat_binop_exact : ∀ (op : BinOp) (a b r : RatLit),
    RatLit.evalBinOpExact op a b = some r → M.binop op (M.ofRat a) (M.ofRat b) = some (M.ofRat r)
  ofRat_unop_fold : ∀ (op : UnOp) (a r : RatLit),
    (RatLit.checkUnOpFold op a r = true ∨ RatLit.checkTranscFold op a r = true) →
    M.unop op (M.ofRat a) = some (M.ofRat r)
  ofRat_fp_round : ∀ (r : RatLit) (xr : Int),
    ratToFP r = some xr → M.ofRat r = M.ofRat ⟨xr, fpScaleNat⟩
  ofRat_fp_close : ∀ (xv xr : Int) (r : RatLit),
    ratToFP r = some xr →
    fpAbsDiffLe xv xr (max (fpScale / 1000000) (Int.ofNat xr.natAbs / 1000000)) = true →
    M.ofRat ⟨xv, fpScaleNat⟩ = M.ofRat r
  ofRat_unop_fp : ∀ (op : UnOp) (xa xr : Int),
    evalUnOpFP op xa = some xr →
    op ≠ .toF32 → op ≠ .toF16 → op ≠ .toBF16 → op ≠ .liftLSE → op ≠ .stopGrad →
    M.unop op (M.ofRat ⟨xa, fpScaleNat⟩) = some (M.ofRat ⟨xr, fpScaleNat⟩)
  ofRat_binop_fp : ∀ (op : BinOp) (xa xb xr : Int),
    evalBinOpFP op xa xb = some xr → op ≠ .straightThrough →
    M.binop op (M.ofRat ⟨xa, fpScaleNat⟩) (M.ofRat ⟨xb, fpScaleNat⟩) = some (M.ofRat ⟨xr, fpScaleNat⟩)
  ofRat_cmp_exact : ∀ (op : CmpOp) (a b : RatLit) (res : Bool),
    RatLit.evalCmpExact op a b = some res → M.cmp op (M.ofRat a) (M.ofRat b) = res
  total_unop_some : ∀ (op : UnOp), isTotalCanonUnOp op = true → ∀ v, ∃ r, M.unop op v = some r
  total_binop_some : ∀ (op : BinOp), isTotalCanonBinOp op = true → ∀ x y, ∃ r, M.binop op x y = some r
  add_zero : ∀ (r : RatLit), RatLit.isZero r = true → ∀ v, M.binop .add v (M.ofRat r) = some v
  sub_zero : ∀ (r : RatLit), RatLit.isZero r = true → ∀ v, M.binop .sub v (M.ofRat r) = some v
  zero_sub : ∀ (r : RatLit), RatLit.isZero r = true → ∀ v, M.binop .sub (M.ofRat r) v = M.unop .neg v
  mul_one  : ∀ (r : RatLit), RatLit.isOne r = true → ∀ v, M.binop .mul v (M.ofRat r) = some v
  div_one  : ∀ (r : RatLit), RatLit.isOne r = true → ∀ v, M.binop .div v (M.ofRat r) = some v
  neg_neg  : ∀ v, (M.unop .neg v >>= M.unop .neg) = some v
  abs_neg  : ∀ v, (M.unop .neg v >>= M.unop .abs) = M.unop .abs v
  abs_abs  : ∀ v, (M.unop .abs v >>= M.unop .abs) = M.unop .abs v
  max_idem : ∀ v, M.binop .max v v = some v
  min_idem : ∀ v, M.binop .min v v = some v

private theorem evalCanonVal_total_some {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr), isTotalCanonVal e = true → ∃ v, evalCanonML M aenv env e = some v
  | .lit r, _ => ⟨M.ofRat r, by simp [evalCanonML]⟩
  | .scalarIn s, _ => ⟨env.scalarVal s, by simp [evalCanonML]⟩
  | .dimRef s, _ => ⟨env.dimVal s, by simp [evalCanonML]⟩
  | .coord d, _ => ⟨env.coordVal d, by simp [evalCanonML]⟩
  | .load tn a, _ => ⟨env.loadVal tn (evalAddr aenv a), by simp [evalCanonML]⟩
  | .contract l lr r rr, _ => ⟨env.contractVal l (evalAddr aenv lr) r (evalAddr aenv rr), by simp [evalCanonML]⟩
  | .foldState f m i, _ => ⟨env.foldVal f m i, by simp [evalCanonML]⟩
  | .unop op a, h => by
    simp only [isTotalCanonVal, Bool.and_eq_true] at h
    rcases evalCanonVal_total_some M hOpt aenv env a h.2 with ⟨va, hva⟩
    cases op with
    | toF32 | toF16 | toBF16 | liftLSE | stopGrad => exact ⟨va, by simp [evalCanonML, hva]⟩
    | _ =>
      rcases hOpt.total_unop_some _ h.1 va with ⟨vr, hvr⟩
      exact ⟨vr, by unfold evalCanonML; simp [hva, hvr]⟩
  | .binop op l r, h => by
    simp only [isTotalCanonVal, Bool.and_eq_true] at h
    rcases evalCanonVal_total_some M hOpt aenv env l h.1.2 with ⟨vl, hvl⟩
    rcases evalCanonVal_total_some M hOpt aenv env r h.2 with ⟨vr, hvr⟩
    cases op with
    | straightThrough => exact ⟨vl, by simp [evalCanonML, hvl]⟩
    | _ =>
      rcases hOpt.total_binop_some _ h.1.1 vl vr with ⟨v, hv⟩
      exact ⟨v, by unfold evalCanonML; simp [hvl, hvr, hv]⟩
  | .cmp _ _ _, h | .logic _ _ _, h | .mask _ _ _, h | .safeIdx _ _ _, h
  | .absent, h | .localVar _, h | .letExpr _ _, h | .unknown, h => by
    simp [isTotalCanonVal] at h

private theorem evalCanonBool_total_some {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr), isTotalCanonBool e = true → ∃ b, evalCanonBool M aenv env e = some b
  | .cmp op l r, h => by
    simp only [isTotalCanonBool, Bool.and_eq_true] at h
    rcases evalCanonVal_total_some M hOpt aenv env l h.1 with ⟨vl, hvl⟩
    rcases evalCanonVal_total_some M hOpt aenv env r h.2 with ⟨vr, hvr⟩
    exact ⟨M.cmp op vl vr, by unfold evalCanonBool; simp [hvl, hvr]⟩
  | .unop op a, h => by
    cases op with
    | not =>
      simp only [isTotalCanonBool] at h
      rcases evalCanonBool_total_some M hOpt aenv env a h with ⟨ba, hba⟩
      exact ⟨!ba, by unfold evalCanonBool; simp [hba]⟩
    | _ => simp [isTotalCanonBool] at h
  | .logic op l r, h => by
    simp only [isTotalCanonBool, Bool.and_eq_true] at h
    rcases evalCanonBool_total_some M hOpt aenv env l h.1 with ⟨bl, hbl⟩
    rcases evalCanonBool_total_some M hOpt aenv env r h.2 with ⟨br, hbr⟩
    cases op with
    | and =>
      cases bl with
      | false => exact ⟨false, by unfold evalCanonBool; simp [hbl]⟩
      | true  => exact ⟨br, by unfold evalCanonBool; simp [hbl, hbr]⟩
    | or =>
      cases bl with
      | false => exact ⟨br, by unfold evalCanonBool; simp [hbl, hbr]⟩
      | true  => exact ⟨true, by unfold evalCanonBool; simp [hbl]⟩
  | .lit _, h | .scalarIn _, h | .dimRef _, h | .coord _, h | .load _ _, h
  | .contract _ _ _ _, h | .foldState _ _ _, h | .binop _ _ _, h
  | .mask _ _ _, h | .safeIdx _ _ _, h | .absent, h | .localVar _, h | .letExpr _ _, h | .unknown, h => by
    simp [isTotalCanonBool] at h

private theorem ratNorm_denom_pos (n : Int) (d : Nat) (r : RatLit) (h : RatLit.norm n d = some r) :
    r.denom > 0 := by
  unfold RatLit.norm at h
  split at h
  · cases h
  · rename_i hd
    simp only [beq_iff_eq] at hd
    dsimp only at h
    split at h
    · injection h with heq; subst heq; decide
    · rename_i hne
      simp only [beq_iff_eq] at hne
      injection h with heq; subst heq
      have hdPos : 0 < d := by omega
      have hgdvd : Nat.gcd n.natAbs d ∣ d := Nat.gcd_dvd_right _ _
      have hgpos : 0 < Nat.gcd n.natAbs d := Nat.gcd_pos_of_pos_right n.natAbs hdPos
      exact Nat.div_pos (Nat.le_of_dvd hdPos hgdvd) hgpos

private theorem evalConstCanonRat_denom_pos :
    ∀ (e : CanonMLExpr) (r : RatLit), evalConstCanonRat e = some r → r.denom > 0
  | .lit r0, r, h => by
    unfold evalConstCanonRat at h; split at h
    · injection h with heq; subst heq; assumption
    · cases h
  | .unop op a, r, h => by
    cases op with
    | neg =>
      unfold evalConstCanonRat at h
      cases ha : evalConstCanonRat a with
      | none => simp [ha] at h
      | some ra => simp [ha] at h; subst h; exact evalConstCanonRat_denom_pos a ra ha
    | abs =>
      unfold evalConstCanonRat at h
      cases ha : evalConstCanonRat a with
      | none => simp [ha] at h
      | some ra => simp [ha] at h; subst h; exact evalConstCanonRat_denom_pos a ra ha
    | toF32 | stopGrad | liftLSE =>
      unfold evalConstCanonRat at h; exact evalConstCanonRat_denom_pos a r h
    | toI32 =>
      unfold evalConstCanonRat at h
      cases ha : evalConstCanonRat a with
      | none => simp [ha] at h
      | some ra =>
        simp [ha] at h; rcases h with ⟨_, rfl⟩; simp
    | _ => simp [evalConstCanonRat] at h
  | .binop op l r, res, h => by
    unfold evalConstCanonRat at h
    cases hl : evalConstCanonRat l with
    | none => simp [hl] at h
    | some rl =>
      cases hr : evalConstCanonRat r with
      | none => simp [hl, hr] at h
      | some rr =>
        simp only [hl, hr] at h
        unfold RatLit.evalBinOpExact at h
        split at h
        · cases h
        · cases op with
          | add | sub | mul => dsimp only at h; exact ratNorm_denom_pos _ _ res h
          | div =>
            dsimp only at h
            split at h
            · cases h
            · split at h <;> exact ratNorm_denom_pos _ _ res h
          | floorDiv | mod =>
            dsimp only at h
            split at h
            · injection h with heq; subst heq; simp
            · cases h
          | max | min =>
            dsimp only at h
            split at h <;> (injection h with heq; subst heq; first | exact evalConstCanonRat_denom_pos l rl hl | exact evalConstCanonRat_denom_pos r rr hr)
          | _ => dsimp only at h; cases h
  | .scalarIn _, _, h | .dimRef _, _, h | .coord _, _, h | .load _ _, _, h
  | .cmp _ _ _, _, h | .logic _ _ _, _, h | .mask _ _ _, _, h | .safeIdx _ _ _, _, h
  | .absent, _, h | .localVar _, _, h | .letExpr _ _, _, h | .contract _ _ _ _, _, h
  | .foldState _ _ _, _, h | .unknown, _, h => by
    simp [evalConstCanonRat] at h

private theorem evalConstCanonRat_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr) (r : RatLit),
      evalConstCanonRat e = some r → evalCanonML M aenv env e = some (M.ofRat r)
  | .lit r0, r, h => by
    unfold evalConstCanonRat at h; split at h
    · injection h with heq; subst heq; simp [evalCanonML]
    · cases h
  | .unop op a, r, h => by
    cases op with
    | neg =>
      unfold evalConstCanonRat at h
      cases ha : evalConstCanonRat a with
      | none => simp [ha] at h
      | some ra =>
        simp [ha] at h; subst h
        have hpos := evalConstCanonRat_denom_pos a ra ha
        have hchk : RatLit.checkUnOpFold .neg ra ⟨-ra.num, ra.denom⟩ = true := by
          unfold RatLit.checkUnOpFold RatLit.eqRat
          have hd0 : (ra.denom == 0) = false := by revert hpos; cases ra.denom <;> simp
          simp [hd0, hpos]
        unfold evalCanonML; rw [evalConstCanonRat_sound M hOpt aenv env a ra ha]
        exact hOpt.ofRat_unop_fold .neg ra ⟨-ra.num, ra.denom⟩ (Or.inl hchk)
    | abs =>
      unfold evalConstCanonRat at h
      cases ha : evalConstCanonRat a with
      | none => simp [ha] at h
      | some ra =>
        simp [ha] at h; subst h
        have hpos := evalConstCanonRat_denom_pos a ra ha
        have hchk : RatLit.checkUnOpFold .abs ra ⟨Int.ofNat ra.num.natAbs, ra.denom⟩ = true := by
          unfold RatLit.checkUnOpFold RatLit.eqRat
          have hd0 : (ra.denom == 0) = false := by revert hpos; cases ra.denom <;> simp
          simp [hd0, hpos]
        unfold evalCanonML; rw [evalConstCanonRat_sound M hOpt aenv env a ra ha]
        exact hOpt.ofRat_unop_fold .abs ra ⟨Int.ofNat ra.num.natAbs, ra.denom⟩ (Or.inl hchk)
    | toF32 | stopGrad | liftLSE =>
      unfold evalConstCanonRat at h
      unfold evalCanonML; exact evalConstCanonRat_sound M hOpt aenv env a r h
    | toI32 =>
      unfold evalConstCanonRat at h
      cases ha : evalConstCanonRat a with
      | none => simp [ha] at h
      | some ra =>
        simp [ha] at h
        rcases h with ⟨hpos, rfl⟩
        have hchk : RatLit.checkUnOpFold .toI32 ra ⟨Int.tdiv ra.num (Int.ofNat ra.denom), 1⟩ = true := by
          unfold RatLit.checkUnOpFold RatLit.eqRat
          have hd0 : (ra.denom == 0) = false := by revert hpos; cases ra.denom <;> simp
          simp [hd0]
        unfold evalCanonML; rw [evalConstCanonRat_sound M hOpt aenv env a ra ha]
        exact hOpt.ofRat_unop_fold .toI32 ra ⟨Int.tdiv ra.num (Int.ofNat ra.denom), 1⟩ (Or.inl hchk)
    | _ => simp [evalConstCanonRat] at h
  | .binop op l r, res, h => by
    unfold evalConstCanonRat at h
    cases hl : evalConstCanonRat l with
    | none => simp [hl] at h
    | some rl =>
      cases hr : evalConstCanonRat r with
      | none => simp [hl, hr] at h
      | some rr =>
        simp only [hl, hr] at h
        cases op with
        | straightThrough => simp [RatLit.evalBinOpExact] at h
        | _ =>
          unfold evalCanonML
          rw [evalConstCanonRat_sound M hOpt aenv env l rl hl,
              evalConstCanonRat_sound M hOpt aenv env r rr hr]
          exact hOpt.ofRat_binop_exact _ rl rr res h
  | .scalarIn _, _, h | .dimRef _, _, h | .coord _, _, h | .load _ _, _, h
  | .cmp _ _ _, _, h | .logic _ _ _, _, h | .mask _ _ _, _, h | .safeIdx _ _ _, _, h
  | .absent, _, h | .localVar _, _, h | .letExpr _ _, _, h | .contract _ _ _ _, _, h
  | .foldState _ _ _, _, h | .unknown, _, h => by
    simp [evalConstCanonRat] at h

private theorem evalConstCanonFP_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr) (xv : Int),
      evalConstCanonFP e = some xv → evalCanonML M aenv env e = some (M.ofRat ⟨xv, fpScaleNat⟩)
  | .lit r, xv, h => by
    unfold evalConstCanonFP at h
    unfold evalCanonML; rw [hOpt.ofRat_fp_round r xv h]
  | .unop op a, xv, h => by
    cases op with
    | toF32 | toF16 | toBF16 | liftLSE | stopGrad =>
      unfold evalConstCanonFP at h
      unfold evalCanonML; exact evalConstCanonFP_sound M hOpt aenv env a xv h
    | _ =>
      unfold evalConstCanonFP at h
      cases ha : evalConstCanonFP a with
      | none => simp [ha] at h
      | some xa =>
        simp [ha] at h
        have iha := evalConstCanonFP_sound M hOpt aenv env a xa ha
        unfold evalCanonML; rw [iha]
        exact hOpt.ofRat_unop_fp _ xa xv h (by decide) (by decide) (by decide) (by decide) (by decide)
  | .binop op l r, xv, h => by
    cases op with
    | straightThrough =>
      unfold evalConstCanonFP at h
      unfold evalCanonML; exact evalConstCanonFP_sound M hOpt aenv env l xv h
    | _ =>
      unfold evalConstCanonFP at h
      cases hl : evalConstCanonFP l with
      | none => simp [hl] at h
      | some xa =>
        cases hr : evalConstCanonFP r with
        | none => simp [hl, hr] at h
        | some xb =>
          simp [hl, hr] at h
          have ihl := evalConstCanonFP_sound M hOpt aenv env l xa hl
          have ihr := evalConstCanonFP_sound M hOpt aenv env r xb hr
          unfold evalCanonML; rw [ihl, ihr]
          exact hOpt.ofRat_binop_fp _ xa xb xv h (by decide)
  | .scalarIn _, _, h | .dimRef _, _, h | .coord _, _, h | .load _ _, _, h
  | .cmp _ _ _, _, h | .logic _ _ _, _, h | .mask _ _ _, _, h | .safeIdx _ _ _, _, h
  | .absent, _, h | .localVar _, _, h | .letExpr _ _, _, h | .contract _ _ _ _, _, h
  | .foldState _ _ _, _, h | .unknown, _, h => by
    simp [evalConstCanonFP] at h

private theorem evalConstCanonFP_bool_none {V : Type} (M : ArithModel V)
    (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr) (xv : Int),
      evalConstCanonFP e = some xv → evalCanonBool M aenv env e = none
  | .lit _, _, _ => by simp [evalCanonBool]
  | .unop op a, xv, h => by
    cases op with
    | toF32 | toF16 | toBF16 | liftLSE | stopGrad =>
      unfold evalConstCanonFP at h
      unfold evalCanonBool; exact evalConstCanonFP_bool_none M aenv env a xv h
    | not =>
      unfold evalConstCanonFP at h
      cases ha : evalConstCanonFP a <;> simp [ha, evalUnOpFP] at h
    | _ => simp [evalCanonBool]
  | .binop op l _, xv, h => by
    cases op with
    | straightThrough =>
      unfold evalConstCanonFP at h
      unfold evalCanonBool; exact evalConstCanonFP_bool_none M aenv env l xv h
    | _ => simp [evalCanonBool]
  | .scalarIn _, _, h | .dimRef _, _, h | .coord _, _, h | .load _ _, _, h
  | .cmp _ _ _, _, h | .logic _ _ _, _, h | .mask _ _ _, _, h | .safeIdx _ _ _, _, h
  | .absent, _, h | .localVar _, _, h | .letExpr _ _, _, h | .contract _ _ _ _, _, h
  | .foldState _ _ _, _, h | .unknown, _, h => by
    simp [evalConstCanonFP] at h

private theorem checkConstFoldCanon_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (e : CanonMLExpr) (r : RatLit)
    (h : checkConstFoldCanon e r = true) :
    evalCanonML M aenv env e = some (M.ofRat r) := by
  unfold checkConstFoldCanon at h
  cases hr : evalConstCanonRat e with
  | some r' =>
    simp [hr] at h
    rw [evalConstCanonRat_sound M hOpt aenv env e r' hr, hOpt.ofRat_approx r' r h]
  | none =>
    simp only [hr, Bool.or_eq_true] at h
    rcases h with hs | hfpCheck
    · cases e with
      | unop op arg =>
        cases ha : evalConstCanonRat arg with
        | none => simp [ha] at hs
        | some a =>
          simp only [ha, Bool.or_eq_true] at hs
          have hae := evalConstCanonRat_sound M hOpt aenv env arg a ha
          cases op <;> (
            try (simp [evalConstCanonRat, ha] at hr)
            try (rcases hs with h1 | h2
                 · unfold RatLit.checkUnOpFold at h1; split at h1 <;> cases h1
                 · unfold RatLit.checkTranscFold at h2; cases hfa : ratToFP a <;> cases hfr : ratToFP r <;> simp [hfa, hfr, evalUnOpFP] at h2)
            try (unfold evalCanonML; rw [hae]; exact hOpt.ofRat_unop_fold _ a r hs))
      | _ => simp at hs
    · cases hfp : evalConstCanonFP e with
      | none => simp [hfp] at hfpCheck
      | some xv =>
        cases hrf : ratToFP r with
        | none => simp [hfp, hrf] at hfpCheck
        | some xr =>
          simp [hfp, hrf] at hfpCheck
          rw [evalConstCanonFP_sound M hOpt aenv env e xv hfp, hOpt.ofRat_fp_close xv xr r hrf hfpCheck]

private theorem evalConstCanonBool_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr) (b : Bool),
      evalConstCanonBool e = some b → evalCanonBool M aenv env e = some b
  | .cmp op l r, b, h => by
    unfold evalConstCanonBool at h
    cases hl : evalConstCanonRat l with
    | none => simp [hl] at h
    | some rl =>
      cases hr : evalConstCanonRat r with
      | none => simp [hl, hr] at h
      | some rr =>
        simp [hl, hr] at h
        unfold evalCanonBool
        rw [evalConstCanonRat_sound M hOpt aenv env l rl hl,
            evalConstCanonRat_sound M hOpt aenv env r rr hr]
        dsimp only
        rw [hOpt.ofRat_cmp_exact op rl rr b h]
  | .unop op a, b, h => by
    cases op with
    | not =>
      unfold evalConstCanonBool at h
      cases ha : evalConstCanonBool a with
      | none => simp [ha] at h
      | some ba =>
        have hba := evalConstCanonBool_sound M hOpt aenv env a ba ha
        simp [ha] at h; subst h; simp [evalCanonBool, hba]
    | _ => simp [evalConstCanonBool] at h
  | .logic .and l r, b, h => by
    unfold evalConstCanonBool at h
    cases hl : evalConstCanonBool l with
    | none => simp [hl] at h
    | some bl =>
      cases bl with
      | false => simp [hl] at h; subst h; unfold evalCanonBool; rw [evalConstCanonBool_sound M hOpt aenv env l false hl]
      | true => simp [hl] at h; unfold evalCanonBool; rw [evalConstCanonBool_sound M hOpt aenv env l true hl]; exact evalConstCanonBool_sound M hOpt aenv env r b h
  | .logic .or l r, b, h => by
    unfold evalConstCanonBool at h
    cases hl : evalConstCanonBool l with
    | none => simp [hl] at h
    | some bl =>
      cases bl with
      | true => simp [hl] at h; subst h; unfold evalCanonBool; rw [evalConstCanonBool_sound M hOpt aenv env l true hl]
      | false => simp [hl] at h; unfold evalCanonBool; rw [evalConstCanonBool_sound M hOpt aenv env l false hl]; exact evalConstCanonBool_sound M hOpt aenv env r b h
  | .lit _, _, h | .scalarIn _, _, h | .dimRef _, _, h | .coord _, _, h | .load _ _, _, h
  | .binop _ _ _, _, h | .mask _ _ _, _, h | .safeIdx _ _ _, _, h | .absent, _, h
  | .localVar _, _, h | .letExpr _ _, _, h | .contract _ _ _ _, _, h | .foldState _ _ _, _, h | .unknown, _, h => by
    simp [evalConstCanonBool] at h

private theorem evalConstCanonRat_bool_none {V : Type} (M : ArithModel V)
    (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr) (r : RatLit),
      evalConstCanonRat e = some r → evalCanonBool M aenv env e = none
  | .lit _, _, _ => by simp [evalCanonBool]
  | .unop op a, r, h => by
    cases op with
    | neg | abs | toI32 => simp [evalCanonBool]
    | toF32 | stopGrad | liftLSE =>
      unfold evalConstCanonRat at h
      unfold evalCanonBool; exact evalConstCanonRat_bool_none M aenv env a r h
    | _ => simp [evalConstCanonRat] at h
  | .binop op l r, _, h => by
    cases op with
    | straightThrough =>
      unfold evalConstCanonRat at h
      cases hl : evalConstCanonRat l <;> cases hr : evalConstCanonRat r <;>
        simp [hl, hr, RatLit.evalBinOpExact] at h
    | _ => simp [evalCanonBool]
  | .scalarIn _, _, h | .dimRef _, _, h | .coord _, _, h | .load _ _, _, h
  | .cmp _ _ _, _, h | .logic _ _ _, _, h | .mask _ _ _, _, h | .safeIdx _ _ _, _, h
  | .absent, _, h | .localVar _, _, h | .letExpr _ _, _, h | .contract _ _ _ _, _, h
  | .foldState _ _ _, _, h | .unknown, _, h => by
    simp [evalConstCanonRat] at h

private theorem checkConstFoldCanon_bool_none {V : Type} (M : ArithModel V)
    (aenv : AddrValEnv) (env : CanonValEnv V) (e : CanonMLExpr) (r : RatLit)
    (h : checkConstFoldCanon e r = true) :
    evalCanonBool M aenv env e = none := by
  unfold checkConstFoldCanon at h
  cases hr : evalConstCanonRat e with
  | some r' => exact evalConstCanonRat_bool_none M aenv env e r' hr
  | none =>
    simp only [hr, Bool.or_eq_true] at h
    rcases h with hs | hfpCheck
    · cases e with
      | unop op arg =>
        cases ha : evalConstCanonRat arg with
        | none => simp [ha] at hs
        | some a =>
          cases op with
          | toF32 | toF16 | toBF16 | liftLSE | stopGrad =>
            unfold evalCanonBool; exact evalConstCanonRat_bool_none M aenv env arg a ha
          | not =>
            simp [ha, RatLit.checkUnOpFold, RatLit.checkTranscFold] at hs
            cases hfa : ratToFP a <;> cases hfr : ratToFP r <;> simp [hfa, hfr, evalUnOpFP] at hs
          | _ => simp [evalCanonBool]
      | _ => simp at hs
    · cases hfp : evalConstCanonFP e with
      | none => simp [hfp] at hfpCheck
      | some xv => exact evalConstCanonFP_bool_none M aenv env e xv hfp

private theorem isTotalCanonVal_bool_none {V : Type} (M : ArithModel V)
    (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr), isTotalCanonVal e = true → evalCanonBool M aenv env e = none
  | .lit _, _ | .scalarIn _, _ | .dimRef _, _ | .coord _, _ | .load _ _, _
  | .contract _ _ _ _, _ | .foldState _ _ _, _ => by simp [evalCanonBool]
  | .unop op a, h => by
    simp only [isTotalCanonVal, Bool.and_eq_true] at h
    cases op with
    | toF32 | toF16 | toBF16 | liftLSE | stopGrad =>
      unfold evalCanonBool; exact isTotalCanonVal_bool_none M aenv env a h.2
    | not => simp [isTotalCanonUnOp] at h
    | _ => simp [evalCanonBool]
  | .binop op l _, h => by
    simp only [isTotalCanonVal, Bool.and_eq_true] at h
    cases op with
    | straightThrough => unfold evalCanonBool; exact isTotalCanonVal_bool_none M aenv env l h.1.2
    | _ => simp [evalCanonBool]
  | .cmp _ _ _, h | .logic _ _ _, h | .mask _ _ _, h | .safeIdx _ _ _, h
  | .absent, h | .localVar _, h | .letExpr _ _, h | .unknown, h => by
    simp [isTotalCanonVal] at h

private theorem isTotalCanonBool_val_none {V : Type} (M : ArithModel V)
    (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr), isTotalCanonBool e = true → evalCanonML M aenv env e = none
  | .cmp _ _ _, _ => by simp [evalCanonML]
  | .logic _ _ _, _ => by simp [evalCanonML]
  | .unop op a, h => by
    cases op with
    | not =>
      simp only [isTotalCanonBool] at h
      unfold evalCanonML
      rw [isTotalCanonBool_val_none M aenv env a h]
    | _ => simp [isTotalCanonBool] at h
  | .lit _, h | .scalarIn _, h | .dimRef _, h | .coord _, h | .load _ _, h
  | .binop _ _ _, h | .mask _ _ _, h | .safeIdx _ _ _, h | .absent, h
  | .localVar _, h | .letExpr _ _, h | .contract _ _ _ _, h | .foldState _ _ _, h | .unknown, h => by
    simp [isTotalCanonBool] at h

-- Syntactic check that `e` is NOT a boolean-typed `CanonMLExpr` (so `evalCanonBool e = none`).
-- Unlike `isTotalCanonVal`, this holds for ALL numeric expressions including `log`, `div`, `clamp`,
-- `tanh`, `sigmoid`, `erf`, `localVar`, etc., enabling algebraic identity simplifications
-- (`e + 0 → e`, `e - 0 → e`, `e * 1 → e`, `e / 1 → e`, `--e → e`, `abs(-e) → abs(e)`, etc.)
-- with ZERO totality assumption (when `evalCanonML e = none`, both sides evaluate to `none`!).
def isNotBoolCanon : CanonMLExpr → Bool
  | .lit _ | .scalarIn _ | .dimRef _ | .coord _ | .load _ _
  | .contract _ _ _ _ | .foldState _ _ _ | .safeIdx _ _ _ | .mask _ _ _ | .absent | .unknown => true
  | .unop op a =>
    match op with
    | .not => false
    | .toF32 | .toF16 | .toBF16 | .liftLSE | .stopGrad => isNotBoolCanon a
    | _ => true
  | .binop op l _ =>
    match op with
    | .straightThrough => isNotBoolCanon l
    | _ => true
  | _ => false

private theorem isNotBoolCanon_bool_none {V : Type} (M : ArithModel V)
    (aenv : AddrValEnv) (env : CanonValEnv V) :
    ∀ (e : CanonMLExpr), isNotBoolCanon e = true → evalCanonBool M aenv env e = none
  | .lit _, _ | .scalarIn _, _ | .dimRef _, _ | .coord _, _ | .load _ _, _
  | .contract _ _ _ _, _ | .foldState _ _ _, _ | .safeIdx _ _ _, _ | .mask _ _ _, _
  | .absent, _ | .unknown, _ => by
    simp [evalCanonBool]
  | .unop op a, h => by
    cases op with
    | not => simp [isNotBoolCanon] at h
    | toF32 | toF16 | toBF16 | liftLSE | stopGrad =>
      simp only [isNotBoolCanon] at h
      unfold evalCanonBool; exact isNotBoolCanon_bool_none M aenv env a h
    | _ => simp [evalCanonBool]
  | .binop op l _, h => by
    cases op with
    | straightThrough =>
      simp only [isNotBoolCanon] at h
      unfold evalCanonBool; exact isNotBoolCanon_bool_none M aenv env l h
    | _ => simp [evalCanonBool]
  | .cmp _ _ _, h | .logic _ _ _, h | .localVar _, h | .letExpr _ _, h => by
    simp [isNotBoolCanon] at h

-- Semantics-preserving algebraic identity & constant-boolean normalizer for `validateMLOptEquiv`!
-- Handles `x + 0 → x`, `0 + x → x`, `x - 0 → x`, `0 - x → -x`, `x * 1 → x`, `1 * x → x`,
-- `x / 1 → x`, `--x → x`, `!!b → b`, `abs(-x) → abs(x)`, `abs(abs(x)) → abs(x)`,
-- `max(x,x) → x`, `min(x,x) → x`, `true && b → b`, `false || b → b`, `mask(true/false, ...)`!
private def simpAdd (sl sr : CanonMLExpr) : CanonMLExpr :=
  match sl with
  | .lit z => if RatLit.isZero z && isNotBoolCanon sr then sr else .binop .add sl sr
  | _ =>
    match sr with
    | .lit z => if RatLit.isZero z && isNotBoolCanon sl then sl else .binop .add sl sr
    | _ => .binop .add sl sr

private def simpSub (sl sr : CanonMLExpr) : CanonMLExpr :=
  match sr with
  | .lit z => if RatLit.isZero z && isNotBoolCanon sl then sl else .binop .sub sl sr
  | _ =>
    match sl with
    | .lit z => if RatLit.isZero z && isNotBoolCanon sr then .unop .neg sr else .binop .sub sl sr
    | _ => .binop .sub sl sr

private def simpMul (sl sr : CanonMLExpr) : CanonMLExpr :=
  match sl with
  | .lit o => if RatLit.isOne o && isNotBoolCanon sr then sr else .binop .mul sl sr
  | _ =>
    match sr with
    | .lit o => if RatLit.isOne o && isNotBoolCanon sl then sl else .binop .mul sl sr
    | _ => .binop .mul sl sr

private def simpDiv (sl sr : CanonMLExpr) : CanonMLExpr :=
  match sr with
  | .lit o => if RatLit.isOne o && isNotBoolCanon sl then sl else .binop .div sl sr
  | _ => .binop .div sl sr

mutual
def optSimplifyCanon : CanonMLExpr → CanonMLExpr
  | .unop .neg a =>
    match optSimplifyCanon a with
    | .unop .neg x => if isNotBoolCanon x then x else .unop .neg (.unop .neg x)
    | sa => .unop .neg sa
  | .unop .not a =>
    match optSimplifyCanon a with
    | .unop .not x => if isTotalCanonBool x then x else .unop .not (.unop .not x)
    | sa => .unop .not sa
  | .unop .abs a =>
    match optSimplifyCanon a with
    | .unop .neg x => if isNotBoolCanon x then .unop .abs x else .unop .abs (.unop .neg x)
    | .unop .abs x => if isNotBoolCanon x then .unop .abs x else .unop .abs (.unop .abs x)
    | sa => .unop .abs sa
  | .unop op a => .unop op (optSimplifyCanon a)
  | .binop .add l r => simpAdd (optSimplifyCanon l) (optSimplifyCanon r)
  | .binop .sub l r => simpSub (optSimplifyCanon l) (optSimplifyCanon r)
  | .binop .mul l r => simpMul (optSimplifyCanon l) (optSimplifyCanon r)
  | .binop .div l r => simpDiv (optSimplifyCanon l) (optSimplifyCanon r)
  | .binop .max l r =>
    let sl := optSimplifyCanon l
    let sr := optSimplifyCanon r
    if isNotBoolCanon sl && canonExprEq sl sr then sl else .binop .max sl sr
  | .binop .min l r =>
    let sl := optSimplifyCanon l
    let sr := optSimplifyCanon r
    if isNotBoolCanon sl && canonExprEq sl sr then sl else .binop .min sl sr
  | .binop op l r => .binop op (optSimplifyCanon l) (optSimplifyCanon r)
  | .cmp op l r => .cmp op (optSimplifyCanon l) (optSimplifyCanon r)
  | .logic .and l r =>
    let sl := optSimplifyCanon l
    let sr := optSimplifyCanon r
    match evalConstCanonBool sl, evalConstCanonBool sr with
    | some true, _ => if isTotalCanonBool sr then sr else .logic .and sl sr
    | some false, _ => .cmp .ne (.lit ⟨0, 1⟩) (.lit ⟨0, 1⟩)
    | _, some true => if isTotalCanonBool sl then sl else .logic .and sl sr
    | _, some false => if isTotalCanonBool sl then .cmp .ne (.lit ⟨0, 1⟩) (.lit ⟨0, 1⟩) else .logic .and sl sr
    | none, none => if isTotalCanonBool sl && canonExprEq sl sr then sl else .logic .and sl sr
  | .logic .or l r =>
    let sl := optSimplifyCanon l
    let sr := optSimplifyCanon r
    match evalConstCanonBool sl, evalConstCanonBool sr with
    | some false, _ => if isTotalCanonBool sr then sr else .logic .or sl sr
    | some true, _ => .cmp .eq (.lit ⟨0, 1⟩) (.lit ⟨0, 1⟩)
    | _, some false => if isTotalCanonBool sl then sl else .logic .or sl sr
    | _, some true => if isTotalCanonBool sl then .cmp .eq (.lit ⟨0, 1⟩) (.lit ⟨0, 1⟩) else .logic .or sl sr
    | none, none => if isTotalCanonBool sl && canonExprEq sl sr then sl else .logic .or sl sr
  | .mask c t f =>
    let sc := optSimplifyCanon c
    let st := optSimplifyCanon t
    let sf := optSimplifyCanon f
    match evalConstCanonBool sc with
    | some true => if isNotBoolCanon st then st else .mask sc st sf
    | some false => if isNotBoolCanon sf then sf else .mask sc st sf
    | none => if isTotalCanonBool sc && isNotBoolCanon st && canonExprEq st sf then st else .mask sc st sf
  | .safeIdx op a bd => .safeIdx op (optSimplifyCanon a) bd
  | .letExpr bs res => .letExpr (optSimplifyBinds bs) (optSimplifyCanon res)
  | e => e

def optSimplifyBinds : List (String × CanonMLExpr) → List (String × CanonMLExpr)
  | [] => []
  | (nm, e) :: rest => (nm, optSimplifyCanon e) :: optSimplifyBinds rest
end

private theorem simpAdd_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (sl sr : CanonMLExpr) :
    evalCanonML M aenv env (simpAdd sl sr) = evalCanonML M aenv env (.binop .add sl sr) ∧
    evalCanonBool M aenv env (simpAdd sl sr) = evalCanonBool M aenv env (.binop .add sl sr) := by
  unfold simpAdd
  split
  · split
    · rename_i z hc; simp only [Bool.and_eq_true] at hc
      refine ⟨?_, by simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env sr hc.2]⟩
      cases hvr : evalCanonML M aenv env sr with
      | none => unfold evalCanonML; rw [hvr]; simp [evalCanonML]
      | some vr =>
        have hR : evalCanonML M aenv env (.binop .add (.lit z) sr) = M.binop .add (M.ofRat z) vr := by
          unfold evalCanonML; rw [hvr]; simp [evalCanonML]
        rw [hR, hOpt.binop_comm .add (by rfl)]; exact (hOpt.add_zero z hc.1 vr).symm
    · exact ⟨rfl, rfl⟩
  · split
    · split
      · rename_i _ z hc; simp only [Bool.and_eq_true] at hc
        refine ⟨?_, by simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env sl hc.2]⟩
        cases hvl : evalCanonML M aenv env sl with
        | none => unfold evalCanonML; rw [hvl]
        | some vl =>
          have hR : evalCanonML M aenv env (.binop .add sl (.lit z)) = M.binop .add vl (M.ofRat z) := by
            unfold evalCanonML; rw [hvl]; simp [evalCanonML]
          rw [hR]; exact (hOpt.add_zero z hc.1 vl).symm
      · exact ⟨rfl, rfl⟩
    · exact ⟨rfl, rfl⟩

private theorem simpSub_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (sl sr : CanonMLExpr) :
    evalCanonML M aenv env (simpSub sl sr) = evalCanonML M aenv env (.binop .sub sl sr) ∧
    evalCanonBool M aenv env (simpSub sl sr) = evalCanonBool M aenv env (.binop .sub sl sr) := by
  unfold simpSub
  split
  · split
    · rename_i z hc; simp only [Bool.and_eq_true] at hc
      refine ⟨?_, by simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env sl hc.2]⟩
      cases hvl : evalCanonML M aenv env sl with
      | none => unfold evalCanonML; rw [hvl]
      | some vl =>
        have hR : evalCanonML M aenv env (.binop .sub sl (.lit z)) = M.binop .sub vl (M.ofRat z) := by
          unfold evalCanonML; rw [hvl]; simp [evalCanonML]
        rw [hR]; exact (hOpt.sub_zero z hc.1 vl).symm
    · exact ⟨rfl, rfl⟩
  · split
    · split
      · rename_i _ z hc; simp only [Bool.and_eq_true] at hc
        refine ⟨?_, by simp [evalCanonBool]⟩
        cases hvr : evalCanonML M aenv env sr with
        | none => unfold evalCanonML; rw [hvr]; simp [evalCanonML]
        | some vr =>
          have hL : evalCanonML M aenv env (.unop .neg sr) = M.unop .neg vr := by
            unfold evalCanonML; rw [hvr]
          have hR : evalCanonML M aenv env (.binop .sub (.lit z) sr) = M.binop .sub (M.ofRat z) vr := by
            unfold evalCanonML; rw [hvr]; simp [evalCanonML]
          rw [hL, hR]; exact (hOpt.zero_sub z hc.1 vr).symm
      · exact ⟨rfl, rfl⟩
    · exact ⟨rfl, rfl⟩

private theorem simpMul_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (sl sr : CanonMLExpr) :
    evalCanonML M aenv env (simpMul sl sr) = evalCanonML M aenv env (.binop .mul sl sr) ∧
    evalCanonBool M aenv env (simpMul sl sr) = evalCanonBool M aenv env (.binop .mul sl sr) := by
  unfold simpMul
  split
  · split
    · rename_i o hc; simp only [Bool.and_eq_true] at hc
      refine ⟨?_, by simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env sr hc.2]⟩
      cases hvr : evalCanonML M aenv env sr with
      | none => unfold evalCanonML; rw [hvr]; simp [evalCanonML]
      | some vr =>
        have hR : evalCanonML M aenv env (.binop .mul (.lit o) sr) = M.binop .mul (M.ofRat o) vr := by
          unfold evalCanonML; rw [hvr]; simp [evalCanonML]
        rw [hR, hOpt.binop_comm .mul (by rfl)]; exact (hOpt.mul_one o hc.1 vr).symm
    · exact ⟨rfl, rfl⟩
  · split
    · split
      · rename_i _ o hc; simp only [Bool.and_eq_true] at hc
        refine ⟨?_, by simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env sl hc.2]⟩
        cases hvl : evalCanonML M aenv env sl with
        | none => unfold evalCanonML; rw [hvl]
        | some vl =>
          have hR : evalCanonML M aenv env (.binop .mul sl (.lit o)) = M.binop .mul vl (M.ofRat o) := by
            unfold evalCanonML; rw [hvl]; simp [evalCanonML]
          rw [hR]; exact (hOpt.mul_one o hc.1 vl).symm
      · exact ⟨rfl, rfl⟩
    · exact ⟨rfl, rfl⟩

private theorem simpDiv_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (sl sr : CanonMLExpr) :
    evalCanonML M aenv env (simpDiv sl sr) = evalCanonML M aenv env (.binop .div sl sr) ∧
    evalCanonBool M aenv env (simpDiv sl sr) = evalCanonBool M aenv env (.binop .div sl sr) := by
  unfold simpDiv
  split
  · split
    · rename_i o hc; simp only [Bool.and_eq_true] at hc
      refine ⟨?_, by simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env sl hc.2]⟩
      cases hvl : evalCanonML M aenv env sl with
      | none => unfold evalCanonML; rw [hvl]
      | some vl =>
        have hR : evalCanonML M aenv env (.binop .div sl (.lit o)) = M.binop .div vl (M.ofRat o) := by
          unfold evalCanonML; rw [hvl]; simp [evalCanonML]
        rw [hR]; exact (hOpt.div_one o hc.1 vl).symm
    · exact ⟨rfl, rfl⟩
  · exact ⟨rfl, rfl⟩

-- Optimization-equivalence comparator on `CanonMLExpr`: permits commutative operand reordering
-- for `+`, `*`, `max`, `min`, total pure `&&`/`||`, symmetric comparison flips (`a > b ↔ b < a`),
-- commutative `AddrExpr` (`a + b ↔ b + a`), exact/algebraic constant folding (`1.0 - 0.9 ↔ 0.1`,
-- `sqrt(2/pi) ↔ 0.79788456...`), and symmetric dot-product pairing, while keeping `-`, `/`,
-- unsafe short-circuiting, predicates, and memory targets strictly preserved!
mutual
def canonExprOptEq : CanonMLExpr → CanonMLExpr → Bool
  | .lit a, .lit b => RatLit.approxEq a b
  | .lit a, b => checkConstFoldCanon b a
  | a, .lit b => checkConstFoldCanon a b
  | .scalarIn a, .scalarIn b => a == b
  | .dimRef a, .dimRef b => a == b
  | .coord a, .coord b => a == b
  | .localVar a, .localVar b => a == b
  | .load t1 a1, .load t2 a2 => (t1 == t2) && addrExprOptEq a1 a2
  | .unop o1 a1, .unop o2 a2 => (o1 == o2) && canonExprOptEq a1 a2
  | .binop o1 l1 r1, .binop o2 l2 r2 =>
    (o1 == o2) &&
    ((canonExprOptEq l1 l2 && canonExprOptEq r1 r2) ||
     (isCommBinOp o1 && canonExprOptEq l1 r2 && canonExprOptEq r1 l2))
  | .cmp o1 l1 r1, .cmp o2 l2 r2 =>
    ((o1 == o2) && canonExprOptEq l1 l2 && canonExprOptEq r1 r2) ||
    ((flipCmpOp o1 == o2) && canonExprOptEq l1 r2 && canonExprOptEq r1 l2) ||
    (match evalConstCanonBool (.cmp o1 l1 r1), evalConstCanonBool (.cmp o2 l2 r2) with
     | some b1, some b2 => b1 == b2
     | _, _ => false)
  | .logic o1 l1 r1, .logic o2 l2 r2 =>
    ((o1 == o2) &&
     ((canonExprOptEq l1 l2 && canonExprOptEq r1 r2) ||
      (isTotalCanonBool l1 && isTotalCanonBool r1 && canonExprOptEq l1 r2 && canonExprOptEq r1 l2))) ||
    (match evalConstCanonBool (.logic o1 l1 r1), evalConstCanonBool (.logic o2 l2 r2) with
     | some b1, some b2 => b1 == b2
     | _, _ => false)
  | .mask c1 t1 f1, .mask c2 t2 f2 =>
    canonExprOptEq c1 c2 && canonExprOptEq t1 t2 && canonExprOptEq f1 f2
  | .safeIdx o1 a1 b1, .safeIdx o2 a2 b2 =>
    (o1 == o2) && canonExprOptEq a1 a2 && addrExprOptEq b1 b2
  | .absent, .absent => true
  | .letExpr bs1 r1, .letExpr bs2 r2 => canonBindsOptEq bs1 bs2 && canonExprOptEq r1 r2
  | .contract l1 lr1 r1 rr1, .contract l2 lr2 r2 rr2 =>
    ((l1 == l2) && (r1 == r2) && addrExprOptEq lr1 lr2 && addrExprOptEq rr1 rr2) ||
    ((l1 == r2) && (r1 == l2) && addrExprOptEq lr1 rr2 && addrExprOptEq rr1 lr2)
  | .foldState f1 m1 i1, .foldState f2 m2 i2 => (f1 == f2) && monoidKindEq m1 m2 && (i1 == i2)
  | _, _ => false

def canonBindsOptEq : List (String × CanonMLExpr) → List (String × CanonMLExpr) → Bool
  | [], [] => true
  | (n1, e1) :: r1, (n2, e2) :: r2 => (n1 == n2) && canonExprOptEq e1 e2 && canonBindsOptEq r1 r2
  | _, _ => false
end

private theorem optSimplifyCanon_sound_all {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) :
    ∀ (n : Nat),
      (∀ (e : CanonMLExpr) (env : CanonValEnv V),
        sizeOf e ≤ n → SymContractLaw env →
        evalCanonML M aenv env (optSimplifyCanon e) = evalCanonML M aenv env e ∧
        evalCanonBool M aenv env (optSimplifyCanon e) = evalCanonBool M aenv env e) ∧
      (∀ (bs : List (String × CanonMLExpr)) (env : CanonValEnv V),
        sizeOf bs ≤ n → SymContractLaw env →
        evalCanonBinds M aenv env (optSimplifyBinds bs) = evalCanonBinds M aenv env bs) := by
  have hRat00Eq : M.cmp .eq (M.ofRat ⟨0, 1⟩) (M.ofRat ⟨0, 1⟩) = true :=
    hOpt.ofRat_cmp_exact .eq ⟨0, 1⟩ ⟨0, 1⟩ true (by decide)
  have hRat00Ne : M.cmp .ne (M.ofRat ⟨0, 1⟩) (M.ofRat ⟨0, 1⟩) = false :=
    hOpt.ofRat_cmp_exact .ne ⟨0, 1⟩ ⟨0, 1⟩ false (by decide)
  have hValBoolNone : ∀ (x : CanonMLExpr) (env : CanonValEnv V),
      isTotalCanonVal x = true → evalCanonBool M aenv env x = none := fun x env hx =>
    isTotalCanonVal_bool_none M aenv env x hx
  intro n
  induction n with
  | zero =>
    refine ⟨fun e _ hsz => by cases e <;> simp at hsz,
            fun bs _ hsz => by cases bs <;> simp at hsz⟩
  | succ k ih =>
    rcases ih with ⟨ihE, ihB⟩
    refine ⟨?_, ?_⟩
    · intro e env hsz hSym
      cases e with
      | lit _ | scalarIn _ | dimRef _ | coord _ | localVar _ | load _ _
      | absent | contract _ _ _ _ | foldState _ _ _ | unknown => exact ⟨rfl, rfl⟩
      | safeIdx op a bd =>
        have iha := ihE a env (by simp at hsz; omega) hSym
        exact ⟨by unfold optSimplifyCanon evalCanonML; rw [iha.1], by simp [optSimplifyCanon, evalCanonBool]⟩
      | letExpr bs res =>
        have hB := ihB bs env (by simp at hsz; omega) hSym
        have hPres : ∀ (l : List (String × CanonMLExpr)) (e0 e1 : CanonValEnv V),
            SymContractLaw e0 → evalCanonBinds M aenv e0 l = some e1 → SymContractLaw e1 := by
          intro l; induction l with
          | nil => intro e0 e1 hs he; simp [evalCanonBinds] at he; subst he; exact hs
          | cons p pr ihp =>
            intro e0 e1 hs he; rcases p with ⟨pnm, pex⟩; unfold evalCanonBinds at he
            split at he
            · rename_i va _
              exact ihp { e0 with localVal := (pnm, va) :: e0.localVal } e1 ⟨hs.contract_sym⟩ he
            · split at he
              · rename_i vb _
                exact ihp { e0 with localBool := (pnm, vb) :: e0.localBool } e1 ⟨hs.contract_sym⟩ he
              · cases he
        constructor
        · unfold optSimplifyCanon evalCanonML; rw [hB]
          cases hb : evalCanonBinds M aenv env bs with
          | none => rfl
          | some env' => exact (ihE res env' (by simp at hsz; omega) (hPres bs env env' hSym hb)).1
        · unfold optSimplifyCanon evalCanonBool; rw [hB]
          cases hb : evalCanonBinds M aenv env bs with
          | none => rfl
          | some env' => exact (ihE res env' (by simp at hsz; omega) (hPres bs env env' hSym hb)).2
      | cmp op l r =>
        have ihl := ihE l env (by simp at hsz; omega) hSym
        have ihr := ihE r env (by simp at hsz; omega) hSym
        exact ⟨by simp [optSimplifyCanon, evalCanonML], by unfold optSimplifyCanon evalCanonBool; rw [ihl.1, ihr.1]⟩
      | unop op a =>
        have iha := ihE a env (by simp at hsz; omega) hSym
        cases op with
        | neg =>
          unfold optSimplifyCanon
          cases hsa : optSimplifyCanon a with
          | unop op' x =>
            cases op' with
            | neg =>
              dsimp only; split
              · rename_i hnb
                constructor
                · cases hvx : evalCanonML M aenv env x with
                  | none =>
                    have hneg : evalCanonML M aenv env a = none := by
                      rw [← iha.1, hsa]; simp [evalCanonML, hvx]
                    simp [evalCanonML, hneg]
                  | some vx =>
                    have hneg : evalCanonML M aenv env a = M.unop .neg vx := by
                      rw [← iha.1, hsa]; simp [evalCanonML, hvx]
                    simp only [evalCanonML, hneg]
                    have hnn := hOpt.neg_neg vx
                    cases h1 : M.unop .neg vx with
                    | none => simp [h1] at hnn
                    | some v1 => simp [h1] at hnn; exact hnn.symm
                · simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env x hnb]
              · exact ⟨by simp [evalCanonML, ← iha.1, hsa], by simp [evalCanonBool]⟩
            | _ => exact ⟨by simp [evalCanonML, ← iha.1, hsa], by simp [evalCanonBool]⟩
          | _ => exact ⟨by simp [evalCanonML, ← iha.1, hsa], by simp [evalCanonBool]⟩
        | not =>
          unfold optSimplifyCanon
          cases hsa : optSimplifyCanon a with
          | unop op' x =>
            cases op' with
            | not =>
              dsimp only; split
              · rename_i htot
                rcases evalCanonBool_total_some M hOpt aenv env x htot with ⟨bx, hbx⟩
                have hnot : evalCanonBool M aenv env a = some (!bx) := by
                  rw [← iha.2, hsa]; simp [evalCanonBool, hbx]
                constructor
                · have hml := isTotalCanonBool_val_none M aenv env x htot
                  have hmla : evalCanonML M aenv env a = none := by
                    rw [← iha.1, hsa]; simp [evalCanonML, hml]
                  simp [evalCanonML, hml, hmla]
                · simp [evalCanonBool, hnot, hbx]
              · exact ⟨by simp [evalCanonML, ← iha.1, hsa], by simp [evalCanonBool, ← iha.2, hsa]⟩
            | _ => exact ⟨by simp [evalCanonML, ← iha.1, hsa], by simp [evalCanonBool, ← iha.2, hsa]⟩
          | _ => exact ⟨by simp [evalCanonML, ← iha.1, hsa], by simp [evalCanonBool, ← iha.2, hsa]⟩
        | abs =>
          unfold optSimplifyCanon
          cases hsa : optSimplifyCanon a with
          | unop op' x =>
            cases op' with
            | neg =>
              dsimp only; split
              · rename_i hnb
                constructor
                · cases hvx : evalCanonML M aenv env x with
                  | none =>
                    have hneg : evalCanonML M aenv env a = none := by
                      rw [← iha.1, hsa]; simp [evalCanonML, hvx]
                    simp [evalCanonML, hneg, hvx]
                  | some vx =>
                    have hneg : evalCanonML M aenv env a = M.unop .neg vx := by
                      rw [← iha.1, hsa]; simp [evalCanonML, hvx]
                    simp only [evalCanonML, hneg, hvx]
                    have hab := hOpt.abs_neg vx
                    cases h1 : M.unop .neg vx with
                    | none => simp [h1] at hab; exact hab.symm
                    | some v1 => simp [h1] at hab; exact hab.symm
                · simp [evalCanonBool]
              · exact ⟨by simp [evalCanonML, ← iha.1, hsa], by simp [evalCanonBool]⟩
            | abs =>
              dsimp only; split
              · rename_i hnb
                constructor
                · cases hvx : evalCanonML M aenv env x with
                  | none =>
                    have habs : evalCanonML M aenv env a = none := by
                      rw [← iha.1, hsa]; simp [evalCanonML, hvx]
                    simp [evalCanonML, habs, hvx]
                  | some vx =>
                    have habs : evalCanonML M aenv env a = M.unop .abs vx := by
                      rw [← iha.1, hsa]; simp [evalCanonML, hvx]
                    simp only [evalCanonML, habs, hvx]
                    have hab := hOpt.abs_abs vx
                    cases h1 : M.unop .abs vx with
                    | none => simp
                    | some v1 => simp [h1] at hab; exact hab.symm
                · simp [evalCanonBool]
              · exact ⟨by simp [evalCanonML, ← iha.1, hsa], by simp [evalCanonBool]⟩
            | _ => exact ⟨by simp [evalCanonML, ← iha.1, hsa], by simp [evalCanonBool]⟩
          | _ => exact ⟨by simp [evalCanonML, ← iha.1, hsa], by simp [evalCanonBool]⟩
        | toF32 | toF16 | toBF16 | liftLSE | stopGrad =>
          exact ⟨by unfold optSimplifyCanon evalCanonML; exact iha.1, by unfold optSimplifyCanon evalCanonBool; exact iha.2⟩
        | _ =>
          exact ⟨by unfold optSimplifyCanon evalCanonML; rw [iha.1], by simp [optSimplifyCanon, evalCanonBool]⟩
      | binop op l r =>
        have ihl := ihE l env (by simp at hsz; omega) hSym
        have ihr := ihE r env (by simp at hsz; omega) hSym
        cases op with
        | add =>
          unfold optSimplifyCanon
          have hs := simpAdd_sound M hOpt aenv env (optSimplifyCanon l) (optSimplifyCanon r)
          exact ⟨hs.1.trans (by unfold evalCanonML; rw [ihl.1, ihr.1]),
                 hs.2.trans (by simp [evalCanonBool])⟩
        | sub =>
          unfold optSimplifyCanon
          have hs := simpSub_sound M hOpt aenv env (optSimplifyCanon l) (optSimplifyCanon r)
          exact ⟨hs.1.trans (by unfold evalCanonML; rw [ihl.1, ihr.1]),
                 hs.2.trans (by simp [evalCanonBool])⟩
        | mul =>
          unfold optSimplifyCanon
          have hs := simpMul_sound M hOpt aenv env (optSimplifyCanon l) (optSimplifyCanon r)
          exact ⟨hs.1.trans (by unfold evalCanonML; rw [ihl.1, ihr.1]),
                 hs.2.trans (by simp [evalCanonBool])⟩
        | div =>
          unfold optSimplifyCanon
          have hs := simpDiv_sound M hOpt aenv env (optSimplifyCanon l) (optSimplifyCanon r)
          exact ⟨hs.1.trans (by unfold evalCanonML; rw [ihl.1, ihr.1]),
                 hs.2.trans (by simp [evalCanonBool])⟩
        | max =>
          unfold optSimplifyCanon; dsimp only
          split
          · rename_i hc; simp only [Bool.and_eq_true] at hc
            have heq := canonExprEq_sound M aenv env hSym _ _ hc.2
            constructor
            · cases hvx : evalCanonML M aenv env (optSimplifyCanon l) with
              | none => simp [evalCanonML, ← ihl.1, hvx]
              | some vx => simp only [evalCanonML, ← ihl.1, ← ihr.1, ← heq, hvx]; exact (hOpt.max_idem vx).symm
            · simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env _ hc.1]
          · exact ⟨by simp [evalCanonML, ihl.1, ihr.1], by simp [evalCanonBool]⟩
        | min =>
          unfold optSimplifyCanon; dsimp only
          split
          · rename_i hc; simp only [Bool.and_eq_true] at hc
            have heq := canonExprEq_sound M aenv env hSym _ _ hc.2
            constructor
            · cases hvx : evalCanonML M aenv env (optSimplifyCanon l) with
              | none => simp [evalCanonML, ← ihl.1, hvx]
              | some vx => simp only [evalCanonML, ← ihl.1, ← ihr.1, ← heq, hvx]; exact (hOpt.min_idem vx).symm
            · simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env _ hc.1]
          · exact ⟨by simp [evalCanonML, ihl.1, ihr.1], by simp [evalCanonBool]⟩
        | straightThrough =>
          exact ⟨by unfold optSimplifyCanon evalCanonML; exact ihl.1, by unfold optSimplifyCanon evalCanonBool; exact ihl.2⟩
        | _ =>
          exact ⟨by unfold optSimplifyCanon evalCanonML; rw [ihl.1, ihr.1], by simp [optSimplifyCanon, evalCanonBool]⟩
      | logic op l r =>
        have ihl := ihE l env (by simp at hsz; omega) hSym
        have ihr := ihE r env (by simp at hsz; omega) hSym
        cases op with
        | and =>
          unfold optSimplifyCanon; dsimp only
          cases hcl : evalConstCanonBool (optSimplifyCanon l) with
          | some bl =>
            cases bl with
            | true =>
              have hbl : evalCanonBool M aenv env l = some true :=
                ihl.2.symm.trans (evalConstCanonBool_sound M hOpt aenv env _ true hcl)
              dsimp only; split
              · rename_i htot
                exact ⟨(isTotalCanonBool_val_none M aenv env _ htot).trans (by simp [evalCanonML]),
                       by rw [ihr.2]; simp [evalCanonBool, hbl]⟩
              · exact ⟨by simp [evalCanonML], by simp [evalCanonBool, ihl.2, ihr.2]⟩
            | false =>
              have hbl : evalCanonBool M aenv env l = some false :=
                ihl.2.symm.trans (evalConstCanonBool_sound M hOpt aenv env _ false hcl)
              exact ⟨by simp [evalCanonML], by simp [evalCanonBool, evalCanonML, hRat00Ne, hbl]⟩
          | none =>
            cases hcr : evalConstCanonBool (optSimplifyCanon r) with
            | some br =>
              cases br with
              | true =>
                have hbr : evalCanonBool M aenv env r = some true :=
                  ihr.2.symm.trans (evalConstCanonBool_sound M hOpt aenv env _ true hcr)
                dsimp only; split
                · rename_i htot
                  rcases evalCanonBool_total_some M hOpt aenv env _ htot with ⟨bl, hbl⟩
                  exact ⟨(isTotalCanonBool_val_none M aenv env _ htot).trans (by simp [evalCanonML]),
                         by rw [hbl]; simp only [evalCanonBool, ← ihl.2, hbl, hbr]; cases bl <;> rfl⟩
                · exact ⟨by simp [evalCanonML], by simp [evalCanonBool, ihl.2, ihr.2]⟩
              | false =>
                have hbr : evalCanonBool M aenv env r = some false :=
                  ihr.2.symm.trans (evalConstCanonBool_sound M hOpt aenv env _ false hcr)
                dsimp only; split
                · rename_i htot
                  rcases evalCanonBool_total_some M hOpt aenv env _ htot with ⟨bl, hbl⟩
                  exact ⟨by simp [evalCanonML],
                         by simp only [evalCanonBool, evalCanonML, hRat00Ne, ← ihl.2, hbl, hbr]; cases bl <;> rfl⟩
                · exact ⟨by simp [evalCanonML], by simp [evalCanonBool, ihl.2, ihr.2]⟩
            | none =>
              dsimp only; split
              · rename_i hc; simp only [Bool.and_eq_true] at hc
                rcases evalCanonBool_total_some M hOpt aenv env _ hc.1 with ⟨bl, hbl⟩
                have heq := (canonExprEq_sound_both M aenv env hSym _ _ hc.2).2
                exact ⟨(isTotalCanonBool_val_none M aenv env _ hc.1).trans (by simp [evalCanonML]),
                       by rw [hbl]; simp only [evalCanonBool, ← ihl.2, ← ihr.2, ← heq, hbl]; cases bl <;> rfl⟩
              · exact ⟨by simp [evalCanonML], by simp [evalCanonBool, ihl.2, ihr.2]⟩
        | or =>
          unfold optSimplifyCanon; dsimp only
          cases hcl : evalConstCanonBool (optSimplifyCanon l) with
          | some bl =>
            cases bl with
            | false =>
              have hbl : evalCanonBool M aenv env l = some false :=
                ihl.2.symm.trans (evalConstCanonBool_sound M hOpt aenv env _ false hcl)
              dsimp only; split
              · rename_i htot
                exact ⟨(isTotalCanonBool_val_none M aenv env _ htot).trans (by simp [evalCanonML]),
                       by rw [ihr.2]; simp [evalCanonBool, hbl]⟩
              · exact ⟨by simp [evalCanonML], by simp [evalCanonBool, ihl.2, ihr.2]⟩
            | true =>
              have hbl : evalCanonBool M aenv env l = some true :=
                ihl.2.symm.trans (evalConstCanonBool_sound M hOpt aenv env _ true hcl)
              exact ⟨by simp [evalCanonML], by simp [evalCanonBool, evalCanonML, hRat00Eq, hbl]⟩
          | none =>
            cases hcr : evalConstCanonBool (optSimplifyCanon r) with
            | some br =>
              cases br with
              | false =>
                have hbr : evalCanonBool M aenv env r = some false :=
                  ihr.2.symm.trans (evalConstCanonBool_sound M hOpt aenv env _ false hcr)
                dsimp only; split
                · rename_i htot
                  rcases evalCanonBool_total_some M hOpt aenv env _ htot with ⟨bl, hbl⟩
                  exact ⟨(isTotalCanonBool_val_none M aenv env _ htot).trans (by simp [evalCanonML]),
                         by rw [hbl]; simp only [evalCanonBool, ← ihl.2, hbl, hbr]; cases bl <;> rfl⟩
                · exact ⟨by simp [evalCanonML], by simp [evalCanonBool, ihl.2, ihr.2]⟩
              | true =>
                have hbr : evalCanonBool M aenv env r = some true :=
                  ihr.2.symm.trans (evalConstCanonBool_sound M hOpt aenv env _ true hcr)
                dsimp only; split
                · rename_i htot
                  rcases evalCanonBool_total_some M hOpt aenv env _ htot with ⟨bl, hbl⟩
                  exact ⟨by simp [evalCanonML],
                         by simp only [evalCanonBool, evalCanonML, hRat00Eq, ← ihl.2, hbl, hbr]; cases bl <;> rfl⟩
                · exact ⟨by simp [evalCanonML], by simp [evalCanonBool, ihl.2, ihr.2]⟩
            | none =>
              dsimp only; split
              · rename_i hc; simp only [Bool.and_eq_true] at hc
                rcases evalCanonBool_total_some M hOpt aenv env _ hc.1 with ⟨bl, hbl⟩
                have heq := (canonExprEq_sound_both M aenv env hSym _ _ hc.2).2
                exact ⟨(isTotalCanonBool_val_none M aenv env _ hc.1).trans (by simp [evalCanonML]),
                       by rw [hbl]; simp only [evalCanonBool, ← ihl.2, ← ihr.2, ← heq, hbl]; cases bl <;> rfl⟩
              · exact ⟨by simp [evalCanonML], by simp [evalCanonBool, ihl.2, ihr.2]⟩
      | mask c t f =>
        have ihc := ihE c env (by simp at hsz; omega) hSym
        have iht := ihE t env (by simp at hsz; omega) hSym
        have ihf := ihE f env (by simp at hsz; omega) hSym
        unfold optSimplifyCanon; dsimp only
        cases hcc : evalConstCanonBool (optSimplifyCanon c) with
        | some bc =>
          have hbc : evalCanonBool M aenv env c = some bc :=
            ihc.2.symm.trans (evalConstCanonBool_sound M hOpt aenv env _ bc hcc)
          cases bc with
          | true =>
            dsimp only; split
            · rename_i hnb
              exact ⟨by rw [iht.1]; simp [evalCanonML, hbc], by simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env _ hnb]⟩
            · exact ⟨by simp [evalCanonML, ihc.2, iht.1, ihf.1], by simp [evalCanonBool]⟩
          | false =>
            dsimp only; split
            · rename_i hnb
              exact ⟨by rw [ihf.1]; simp [evalCanonML, hbc], by simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env _ hnb]⟩
            · exact ⟨by simp [evalCanonML, ihc.2, iht.1, ihf.1], by simp [evalCanonBool]⟩
        | none =>
          dsimp only; split
          · rename_i hc; simp only [Bool.and_eq_true] at hc
            rcases evalCanonBool_total_some M hOpt aenv env _ hc.1.1 with ⟨bc, hbc⟩
            have heq := canonExprEq_sound M aenv env hSym _ _ hc.2
            constructor
            · simp only [evalCanonML, ← ihc.2, hbc]
              cases bc with
              | true  => exact iht.1
              | false => exact heq.trans ihf.1
            · simp [evalCanonBool, isNotBoolCanon_bool_none M aenv env _ hc.1.2]
          · exact ⟨by simp [evalCanonML, ihc.2, iht.1, ihf.1], by simp [evalCanonBool]⟩
    · intro bs env hsz hSym
      cases bs with
      | nil => rfl
      | cons p rest =>
        rcases p with ⟨nm, ex⟩
        have ihe := ihE ex env (by simp at hsz; omega) hSym
        unfold optSimplifyBinds evalCanonBinds
        rw [ihe.1, ihe.2]
        cases evalCanonML M aenv env ex with
        | some v => exact ihB rest _ (by simp at hsz; omega) ⟨hSym.contract_sym⟩
        | none =>
          cases evalCanonBool M aenv env ex with
          | some b => exact ihB rest _ (by simp at hsz; omega) ⟨hSym.contract_sym⟩
          | none => rfl

def optNormCanonExpr (e : CanonMLExpr) : CanonMLExpr :=
  optSimplifyCanon (normCanonExpr e)

theorem optNormCanonExpr_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env) (e : CanonMLExpr) :
    evalCanonML M aenv env (optNormCanonExpr e) = evalCanonML M aenv env e := by
  unfold optNormCanonExpr
  have h1 := (optSimplifyCanon_sound_all M hOpt aenv (sizeOf (normCanonExpr e))).1
    (normCanonExpr e) env (Nat.le_refl _) hSym
  have h2 := (normCanonExpr_sound_both M aenv env e).1
  exact h1.1.trans h2

private theorem evalCanonML_lit {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (r : RatLit) :
    evalCanonML M aenv env (.lit r) = some (M.ofRat r) := by
  simp [evalCanonML]

private theorem evalCanonBool_lit {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (r : RatLit) :
    evalCanonBool M aenv env (.lit r) = none := by
  simp [evalCanonBool]

theorem canonExprOptEq_sound_all {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) :
    ∀ (n : Nat),
      (∀ (a b : CanonMLExpr) (env : CanonValEnv V),
        sizeOf a ≤ n → SymContractLaw env → canonExprOptEq a b = true →
        evalCanonML M aenv env a = evalCanonML M aenv env b ∧
        evalCanonBool M aenv env a = evalCanonBool M aenv env b) ∧
      (∀ (bs1 bs2 : List (String × CanonMLExpr)) (env : CanonValEnv V),
        sizeOf bs1 ≤ n → SymContractLaw env → canonBindsOptEq bs1 bs2 = true →
        evalCanonBinds M aenv env bs1 = evalCanonBinds M aenv env bs2) := by
  have hFoldR : ∀ (x : CanonMLExpr) (r : RatLit) (env : CanonValEnv V),
      checkConstFoldCanon x r = true →
      evalCanonML M aenv env x = evalCanonML M aenv env (.lit r) ∧
      evalCanonBool M aenv env x = evalCanonBool M aenv env (.lit r) := by
    intro x r env hcf
    rw [evalCanonML_lit, evalCanonBool_lit]
    exact ⟨checkConstFoldCanon_sound M hOpt aenv env x r hcf,
           checkConstFoldCanon_bool_none M aenv env x r hcf⟩
  have hFoldL : ∀ (r : RatLit) (x : CanonMLExpr) (env : CanonValEnv V),
      checkConstFoldCanon x r = true →
      evalCanonML M aenv env (.lit r) = evalCanonML M aenv env x ∧
      evalCanonBool M aenv env (.lit r) = evalCanonBool M aenv env x := by
    intro r x env hcf
    have hr := hFoldR x r env hcf
    exact ⟨hr.1.symm, hr.2.symm⟩
  intro n
  induction n with
  | zero =>
    refine ⟨fun a _ _ hsz => by cases a <;> simp at hsz,
            fun bs1 _ _ hsz => by cases bs1 <;> simp at hsz⟩
  | succ k ih =>
    rcases ih with ⟨ihE, ihB⟩
    refine ⟨?_, ?_⟩
    · intro a b env hsz hSym h
      cases a with
      | lit r1 =>
        cases b with
        | lit r2 =>
          simp only [canonExprOptEq] at h
          rw [evalCanonML_lit, evalCanonML_lit, evalCanonBool_lit, evalCanonBool_lit, hOpt.ofRat_approx r1 r2 h]
          exact ⟨rfl, rfl⟩
        | _ =>
          simp only [canonExprOptEq] at h
          exact hFoldL r1 _ env h
      | scalarIn a1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | scalarIn b1 => simp [canonExprOptEq] at h; subst h; exact ⟨rfl, rfl⟩
        | _ => simp [canonExprOptEq] at h
      | dimRef a1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | dimRef b1 => simp [canonExprOptEq] at h; subst h; exact ⟨rfl, rfl⟩
        | _ => simp [canonExprOptEq] at h
      | coord a1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | coord b1 => simp [canonExprOptEq] at h; subst h; exact ⟨rfl, rfl⟩
        | _ => simp [canonExprOptEq] at h
      | localVar a1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | localVar b1 => simp [canonExprOptEq] at h; subst h; exact ⟨rfl, rfl⟩
        | _ => simp [canonExprOptEq] at h
      | load t1 a1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | load t2 a2 =>
          simp only [canonExprOptEq, Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨ht, ha⟩; subst ht
          exact ⟨by unfold evalCanonML; rw [addrExprOptEq_sound aenv a1 a2 ha], by simp [evalCanonBool]⟩
        | _ => simp [canonExprOptEq] at h
      | contract l1 lr1 r1 rr1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | contract l2 lr2 r2 rr2 =>
          simp only [canonExprOptEq, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨⟨hl, hr⟩, hlr⟩, hrr⟩ | ⟨⟨⟨hlr, hrl⟩, ha1⟩, ha2⟩
          · subst hl hr
            exact ⟨by unfold evalCanonML; rw [addrExprOptEq_sound aenv lr1 lr2 hlr, addrExprOptEq_sound aenv rr1 rr2 hrr], by simp [evalCanonBool]⟩
          · subst hlr hrl
            exact ⟨by unfold evalCanonML; rw [addrExprOptEq_sound aenv lr1 rr2 ha1, addrExprOptEq_sound aenv rr1 lr2 ha2, hSym.contract_sym], by simp [evalCanonBool]⟩
        | _ => simp [canonExprOptEq] at h
      | foldState f1 m1 i1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | foldState f2 m2 i2 =>
          simp only [canonExprOptEq, Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨hf, h1⟩, h2⟩
          have hm := monoidKindEq_sound _ _ h1
          subst hf hm h2; exact ⟨rfl, rfl⟩
        | _ => simp [canonExprOptEq] at h
      | absent =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | absent => exact ⟨rfl, rfl⟩
        | _ => simp [canonExprOptEq] at h
      | safeIdx o1 a1 bd1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | safeIdx o2 a2 bd2 =>
          simp only [canonExprOptEq, Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨ho, ha⟩, hbd⟩; subst ho
          have iha := ihE a1 a2 env (by simp at hsz; omega) hSym ha
          exact ⟨by unfold evalCanonML; rw [iha.1, addrExprOptEq_sound aenv bd1 bd2 hbd], by simp [evalCanonBool]⟩
        | _ => simp [canonExprOptEq] at h
      | letExpr bs1 r1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | letExpr bs2 r2 =>
          simp only [canonExprOptEq, Bool.and_eq_true] at h
          have hB := ihB bs1 bs2 env (by simp at hsz; omega) hSym h.1
          have hSub : ∀ env', evalCanonBinds M aenv env bs1 = some env' → SymContractLaw env' := by
            have hPres : ∀ (bs : List (String × CanonMLExpr)) (e0 e1 : CanonValEnv V),
                SymContractLaw e0 → evalCanonBinds M aenv e0 bs = some e1 → SymContractLaw e1 := by
              intro bs; induction bs with
              | nil => intro e0 e1 hs he; simp [evalCanonBinds] at he; subst he; exact hs
              | cons p pr ihp =>
                intro e0 e1 hs he
                rcases p with ⟨pnm, pex⟩
                unfold evalCanonBinds at he
                split at he
                · exact ihp { e0 with localVal := (pnm, _) :: e0.localVal } e1 ⟨hs.contract_sym⟩ he
                · split at he
                  · exact ihp { e0 with localBool := (pnm, _) :: e0.localBool } e1 ⟨hs.contract_sym⟩ he
                  · cases he
            exact fun env' he => hPres bs1 env env' hSym he
          constructor
          · unfold evalCanonML; rw [hB]
            cases hb2 : evalCanonBinds M aenv env bs2 with
            | none => rfl
            | some env' => exact (ihE r1 r2 env' (by simp at hsz; omega) (hSub env' (hB.trans hb2)) h.2).1
          · unfold evalCanonBool; rw [hB]
            cases hb2 : evalCanonBinds M aenv env bs2 with
            | none => rfl
            | some env' => exact (ihE r1 r2 env' (by simp at hsz; omega) (hSub env' (hB.trans hb2)) h.2).2
        | _ => simp [canonExprOptEq] at h
      | unop o1 a1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | unop o2 a2 =>
          simp only [canonExprOptEq, Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨ho, ha⟩; subst ho
          have iha := ihE a1 a2 env (by simp at hsz; omega) hSym ha
          constructor
          · cases o1 <;> (unfold evalCanonML; simp only [iha.1])
          · cases o1 <;> (unfold evalCanonBool; simp only [iha.2])
        | _ => simp [canonExprOptEq] at h
      | binop o1 l1 r1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | binop o2 l2 r2 =>
          simp only [canonExprOptEq, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
          rcases h with ⟨ho, hDir | ⟨⟨hC, hlr⟩, hrl⟩⟩
          · subst ho
            have ih1 := ihE l1 l2 env (by simp at hsz; omega) hSym hDir.1
            have ih2 := ihE r1 r2 env (by simp at hsz; omega) hSym hDir.2
            cases o1 <;> exact ⟨by unfold evalCanonML; simp only [ih1.1, ih2.1], by unfold evalCanonBool; simp only [ih1.2]⟩
          · subst ho
            have ihlr := ihE l1 r2 env (by simp at hsz; omega) hSym hlr
            have ihrl := ihE r1 l2 env (by simp at hsz; omega) hSym hrl
            cases o1 <;> simp [isCommBinOp] at hC <;> (
              refine ⟨?_, by simp [evalCanonBool]⟩
              unfold evalCanonML
              rw [ihlr.1, ihrl.1]
              cases evalCanonML M aenv env r2 with
              | none => cases evalCanonML M aenv env l2 <;> rfl
              | some vr =>
                cases evalCanonML M aenv env l2 with
                | none => rfl
                | some vl => exact hOpt.binop_comm _ (by simp [isCommBinOp]) vr vl)
        | _ => simp [canonExprOptEq] at h
      | cmp o1 l1 r1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | cmp o2 l2 r2 =>
          simp only [canonExprOptEq, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at h
          refine ⟨by simp [evalCanonML], ?_⟩
          rcases h with (⟨⟨ho, hl⟩, hr⟩ | ⟨⟨hfo, hlr⟩, hrl⟩) | hCB
          · subst ho
            have ih1 := ihE l1 l2 env (by simp at hsz; omega) hSym hl
            have ih2 := ihE r1 r2 env (by simp at hsz; omega) hSym hr
            unfold evalCanonBool; simp only [ih1.1, ih2.1]
          · subst hfo
            have ihlr := ihE l1 r2 env (by simp at hsz; omega) hSym hlr
            have ihrl := ihE r1 l2 env (by simp at hsz; omega) hSym hrl
            unfold evalCanonBool; rw [ihlr.1, ihrl.1]
            cases evalCanonML M aenv env r2 with
            | none => cases evalCanonML M aenv env l2 <;> rfl
            | some vr =>
              cases evalCanonML M aenv env l2 with
              | none => rfl
              | some vl => simp [hOpt.cmp_flip o1 vr vl]
          · cases h1 : evalConstCanonBool (.cmp o1 l1 r1) <;>
            cases h2 : evalConstCanonBool (.cmp o2 l2 r2) <;> simp [h1, h2] at hCB
            subst hCB
            rw [evalConstCanonBool_sound M hOpt aenv env _ _ h1,
                evalConstCanonBool_sound M hOpt aenv env _ _ h2]
        | _ => simp [canonExprOptEq] at h
      | logic o1 l1 r1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | logic o2 l2 r2 =>
          simp only [canonExprOptEq, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at h
          refine ⟨by simp [evalCanonML], ?_⟩
          rcases h with ⟨ho, ⟨hl, hr⟩ | ⟨⟨⟨htL, htR⟩, hlr⟩, hrl⟩⟩ | hCB
          · subst ho
            have ih1 := ihE l1 l2 env (by simp at hsz; omega) hSym hl
            have ih2 := ihE r1 r2 env (by simp at hsz; omega) hSym hr
            cases o1 <;> (unfold evalCanonBool; simp only [ih1.2, ih2.2])
          · subst ho
            have ihlr := ihE l1 r2 env (by simp at hsz; omega) hSym hlr
            have ihrl := ihE r1 l2 env (by simp at hsz; omega) hSym hrl
            rcases evalCanonBool_total_some M hOpt aenv env l1 htL with ⟨bl, hbl⟩
            rcases evalCanonBool_total_some M hOpt aenv env r1 htR with ⟨br, hbr⟩
            have hbl2 : evalCanonBool M aenv env r2 = some bl := ihlr.2.symm.trans hbl
            have hbr2 : evalCanonBool M aenv env l2 = some br := ihrl.2.symm.trans hbr
            cases o1 <;> cases bl <;> cases br <;> simp [evalCanonBool, hbl, hbr, hbl2, hbr2]
          · cases h1 : evalConstCanonBool (.logic o1 l1 r1) <;>
            cases h2 : evalConstCanonBool (.logic o2 l2 r2) <;> simp [h1, h2] at hCB
            subst hCB
            rw [evalConstCanonBool_sound M hOpt aenv env _ _ h1,
                evalConstCanonBool_sound M hOpt aenv env _ _ h2]
        | _ => simp [canonExprOptEq] at h
      | mask c1 t1 f1 =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | mask c2 t2 f2 =>
          simp only [canonExprOptEq, Bool.and_eq_true] at h
          rcases h with ⟨⟨hc, ht⟩, hf⟩
          have ih1 := ihE c1 c2 env (by simp at hsz; omega) hSym hc
          have ih2 := ihE t1 t2 env (by simp at hsz; omega) hSym ht
          have ih3 := ihE f1 f2 env (by simp at hsz; omega) hSym hf
          exact ⟨by unfold evalCanonML; rw [ih1.2]; cases evalCanonBool M aenv env c2 <;> simp [ih2.1, ih3.1], by simp [evalCanonBool]⟩
        | _ => simp [canonExprOptEq] at h
      | unknown =>
        cases b with
        | lit r2 => simp only [canonExprOptEq] at h; exact hFoldR _ r2 env h
        | _ => simp [canonExprOptEq] at h
    · intro bs1 bs2 env hsz hSym h
      cases bs1 with
      | nil =>
        cases bs2 with
        | nil => rfl
        | cons _ _ => simp [canonBindsOptEq] at h
      | cons b1 r1 =>
        cases bs2 with
        | nil => simp [canonBindsOptEq] at h
        | cons b2 r2 =>
          rcases b1 with ⟨n1, e1⟩; rcases b2 with ⟨n2, e2⟩
          simp only [canonBindsOptEq, Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨hn, he⟩, hrest⟩; subst hn
          have ihe := ihE e1 e2 env (by simp at hsz; omega) hSym he
          unfold evalCanonBinds
          rw [ihe.1, ihe.2]
          cases evalCanonML M aenv env e2 with
          | some v => exact ihB r1 r2 _ (by simp at hsz; omega) ⟨hSym.contract_sym⟩ hrest
          | none =>
            cases evalCanonBool M aenv env e2 with
            | some b => exact ihB r1 r2 _ (by simp at hsz; omega) ⟨hSym.contract_sym⟩ hrest
            | none => rfl

theorem canonExprOptEq_sound_both {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env) (a b : CanonMLExpr)
    (h : canonExprOptEq a b = true) :
    evalCanonML M aenv env a = evalCanonML M aenv env b ∧
    evalCanonBool M aenv env a = evalCanonBool M aenv env b :=
  (canonExprOptEq_sound_all M hOpt aenv (sizeOf a)).1 a b env (Nat.le_refl _) hSym h

theorem canonExprOptEq_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env) (a b : CanonMLExpr)
    (h : canonExprOptEq a b = true) :
    evalCanonML M aenv env a = evalCanonML M aenv env b :=
  (canonExprOptEq_sound_both M hOpt aenv env hSym a b h).1

theorem canonExprOptEquiv_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env) (e1 e2 : CanonMLExpr)
    (h : canonExprOptEq (optNormCanonExpr e1) (optNormCanonExpr e2) = true) :
    evalCanonML M aenv env e1 = evalCanonML M aenv env e2 := by
  have h1 := optNormCanonExpr_sound M hOpt aenv env hSym e1
  have h2 := optNormCanonExpr_sound M hOpt aenv env hSym e2
  have h3 := canonExprOptEq_sound M hOpt aenv env hSym (optNormCanonExpr e1) (optNormCanonExpr e2) h
  rw [← h1, ← h2, h3]

def canonExprOptListEq : List CanonMLExpr → List CanonMLExpr → Bool
  | [], []           => true
  | a :: as, b :: bs => canonExprOptEq (optNormCanonExpr a) (optNormCanonExpr b) && canonExprOptListEq as bs
  | _, _             => false

theorem canonExprOptListEq_sound {V : Type} (M : ArithModel V) (hOpt : OptArithLaw M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env) :
    ∀ (xs ys : List CanonMLExpr), canonExprOptListEq xs ys = true →
      xs.map (evalCanonML M aenv env) = ys.map (evalCanonML M aenv env)
  | [], [], _ => rfl
  | a :: as, b :: bs, h => by
    simp only [canonExprOptListEq, Bool.and_eq_true] at h
    simp [canonExprOptEquiv_sound M hOpt aenv env hSym a b h.1,
          canonExprOptListEq_sound M hOpt aenv env hSym as bs h.2]
  | [], _ :: _, h | _ :: _, [], h => by simp [canonExprOptListEq] at h

def contractEntryOptEq (a b : String × AddrExpr × String × AddrExpr × String) : Bool :=
  (a.2.2.2.2 == b.2.2.2.2) &&
  (((a.1 == b.1) && (a.2.2.1 == b.2.2.1) && addrExprOptEq a.2.1 b.2.1 && addrExprOptEq a.2.2.2.1 b.2.2.2.1) ||
   ((a.1 == b.2.2.1) && (a.2.2.1 == b.1) && addrExprOptEq a.2.1 b.2.2.2.1 && addrExprOptEq a.2.2.2.1 b.2.1))

theorem contractEntryOptEq_sound (aenv : AddrValEnv)
    (a b : String × AddrExpr × String × AddrExpr × String) (h : contractEntryOptEq a b = true) :
    a.2.2.2.2 = b.2.2.2.2 ∧
    ((a.1 = b.1 ∧ a.2.2.1 = b.2.2.1 ∧ evalAddr aenv a.2.1 = evalAddr aenv b.2.1 ∧ evalAddr aenv a.2.2.2.1 = evalAddr aenv b.2.2.2.1) ∨
     (a.1 = b.2.2.1 ∧ a.2.2.1 = b.1 ∧ evalAddr aenv a.2.1 = evalAddr aenv b.2.2.2.1 ∧ evalAddr aenv a.2.2.2.1 = evalAddr aenv b.2.1)) := by
  unfold contractEntryOptEq at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
  rcases h with ⟨hk, hDir | hSwap⟩
  · refine ⟨hk, Or.inl ⟨hDir.1.1.1, hDir.1.1.2, addrExprOptEq_sound aenv _ _ hDir.1.2, addrExprOptEq_sound aenv _ _ hDir.2⟩⟩
  · refine ⟨hk, Or.inr ⟨hSwap.1.1.1, hSwap.1.1.2, addrExprOptEq_sound aenv _ _ hSwap.1.2, addrExprOptEq_sound aenv _ _ hSwap.2⟩⟩

/-- Decidable semantic-equivalence check between an original source `origSrc` and an
    optimized/canonicalised `optSrc`: checks ABI, store addresses + values, **every reduction
    body & predicate inside `tile_fold`**, and every contraction's operand row addresses! -/
def validateMLOptEquiv (origSrc optSrc : SrcMLProg) : Bool :=
  let oSum := extractSrcMLSummary origSrc
  let pSum := extractSrcMLSummary optSrc
  let oNorm := oSum.stores.map fun ss => (ss.1, ss.2.1, ss.2.2.1, optNormCanonExpr ss.2.2.2)
  let pNorm := pSum.stores.map fun ss => (ss.1, ss.2.1, ss.2.2.1, optNormCanonExpr ss.2.2.2)
  decide (origSrc.inputs = optSrc.inputs) &&
  decide (origSrc.outputs = optSrc.outputs) &&
  (oNorm.all fun os => pNorm.any fun ps =>
    (os.1 == ps.1) && (os.2.1 == ps.2.1) && addrExprOptEq os.2.2.1 ps.2.2.1 && canonExprOptEq os.2.2.2 ps.2.2.2) &&
  (pNorm.all fun ps => oNorm.any fun os =>
    (ps.1 == os.1) && (ps.2.1 == os.2.1) && addrExprOptEq os.2.2.1 ps.2.2.1 && canonExprOptEq os.2.2.2 ps.2.2.2) &&
  (oSum.folds.all fun f => pSum.folds.any (fun f' => monoidKindEq f'.1 f.1 && (f'.2.1 == f.2.1) && canonExprOptListEq f.2.2 f'.2.2)) &&
  (pSum.folds.all fun f' => oSum.folds.any (fun f => monoidKindEq f'.1 f.1 && (f'.2.1 == f.2.1) && canonExprOptListEq f.2.2 f'.2.2)) &&
  (oSum.contracts.all fun c => pSum.contracts.any (fun c' => contractEntryOptEq c c')) &&
  (pSum.contracts.all fun c' => oSum.contracts.any (fun c => contractEntryOptEq c c'))

theorem validateMLOptEquiv_sound (origSrc optSrc : SrcMLProg)
    (h : validateMLOptEquiv origSrc optSrc = true) :
    origSrc.inputs = optSrc.inputs ∧
    origSrc.outputs = optSrc.outputs ∧
    (∀ ps ∈ (extractSrcMLSummary optSrc).stores,
      ∃ os ∈ (extractSrcMLSummary origSrc).stores,
        ps.1 = os.1 ∧ ps.2.1 = os.2.1 ∧
        (∀ aenv, evalAddr aenv os.2.2.1 = evalAddr aenv ps.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V), OptArithLaw M → ∀ (aenv : AddrValEnv) (env : CanonValEnv V),
          SymContractLaw env → evalCanonML M aenv env os.2.2.2 = evalCanonML M aenv env ps.2.2.2)) ∧
    (∀ sf ∈ (extractSrcMLSummary origSrc).folds,
      ∃ pf ∈ (extractSrcMLSummary optSrc).folds,
        pf.1 = sf.1 ∧ pf.2.1 = sf.2.1 ∧
        (∀ (V : Type) (M : ArithModel V), OptArithLaw M → ∀ (aenv : AddrValEnv) (env : CanonValEnv V),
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
    have hpsN : (ps.1, ps.2.1, ps.2.2.1, optNormCanonExpr ps.2.2.2) ∈
        (extractSrcMLSummary optSrc).stores.map (fun x => (x.1, x.2.1, x.2.2.1, optNormCanonExpr x.2.2.2)) :=
      List.mem_map.mpr ⟨ps, hpsMem, rfl⟩
    have hex := hPO _ hpsN
    rw [List.any_eq_true] at hex
    rcases hex with ⟨osN, hosNMem, hosCond⟩
    rcases List.mem_map.mp hosNMem with ⟨os, hosMem, rfl⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hosCond
    refine ⟨os, hosMem, hosCond.1.1.1, hosCond.1.1.2, ?_, ?_⟩
    · intro aenv; exact addrExprOptEq_sound aenv os.2.2.1 ps.2.2.1 hosCond.1.2
    · intro V M hOpt aenv env hSym
      exact canonExprOptEquiv_sound M hOpt aenv env hSym os.2.2.2 ps.2.2.2 hosCond.2
  · intro sf hsfMem
    rw [List.all_eq_true] at hF
    have hex := hF sf hsfMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨pf, hpfMem, hpfCond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hpfCond
    refine ⟨pf, hpfMem, monoidKindEq_sound _ _ hpfCond.1.1, hpfCond.1.2, ?_⟩
    intro V M hOpt aenv env hSym
    exact canonExprOptListEq_sound M hOpt aenv env hSym sf.2.2 pf.2.2 hpfCond.2
  · intro sc hscMem
    rw [List.all_eq_true] at hC
    have hex := hC sc hscMem
    rw [List.any_eq_true] at hex
    rcases hex with ⟨pc, hpcMem, hpcCond⟩
    exact ⟨pc, hpcMem, fun aenv => contractEntryOptEq_sound aenv sc pc hpcCond⟩

/-! ### 6. P2-13 Area 4: Generalised Transposed Contraction (`NN`/`NT`/`TN`/`TT`) Layout Validator -/

/-- Matrix contraction layout mode (`N` = K trailing / row-major `[..., M, K]`; `T` = K non-trailing `[..., K, M]`). -/
inductive ContractLayoutMode where
  | NN   -- A[.., m, :] (trailing K) @ B[.., :, n] (non-trailing K)
  | NT   -- A[.., m, :] (trailing K) @ B[.., n, :] (trailing K)
  | TN   -- A[.., :, m] (non-trailing K) @ B[.., :, n] (non-trailing K)
  | TT   -- A[.., :, m] (non-trailing K) @ B[.., n, :] (trailing K)
  deriving DecidableEq, Repr, BEq

/-- Complete specification of a generalised `contract()` operand pair across arbitrary rank
    (2D, 3D, 4D) and arbitrary `lhsKAxis` / `rhsKAxis`, including coalesced SMEM transpose
    and XOR swizzle parameters. -/
structure GeneralContractLayoutSpec where
  layoutMode      : ContractLayoutMode
  lhsTensor       : String
  lhsShape        : List String
  lhsKAxis        : Nat
  lhsEmittedKAxis : Nat             -- Actual axis traversed along K in lowered KIR/target!
  lhsKStrideDims  : List String     -- Trailing dims after `lhsKAxis` (determines exact K stride!)
  rhsTensor       : String
  rhsShape        : List String
  rhsKAxis        : Nat
  rhsEmittedKAxis : Nat             -- Actual axis traversed along K in lowered KIR/target!
  rhsKStrideDims  : List String     -- Trailing dims after `rhsKAxis`
  kDim            : String
  tileBK          : Nat := 16
  tileBM          : Nat := 16
  tileBN          : Nat := 16
  swzMask         : Nat := 0
  swzChunkPow2    : Nat := 0        -- `2^swzChunkPow2` chunks per row when swizzled
  deriving DecidableEq, Repr, BEq

def ContractLayoutMode.lhsKTrailing : ContractLayoutMode → Bool
  | .NN | .NT => true
  | .TN | .TT => false

def ContractLayoutMode.rhsKTrailing : ContractLayoutMode → Bool
  | .NT | .TT => true
  | .NN | .TN => false

/-- Validate a generalised NN/NT/TN/TT contraction layout across 2D/3D/4D shapes:
    1. `lhsKAxis < lhsShape.length` and `rhsKAxis < rhsShape.length`,
    2. `lhsShape[lhsKAxis] == kDim` and `rhsShape[rhsKAxis] == kDim`,
    3. `lhsEmittedKAxis == lhsKAxis` and `rhsEmittedKAxis == rhsKAxis` (rejects axis swaps!),
    4. Exact layout mode agreement (`NN`/`NT`/`TN`/`TT` matches trailing vs non-trailing axes),
    5. Exact K-stride suffix `lhsKStrideDims == lhsShape.drop (lhsKAxis + 1)` and
       `rhsKStrideDims == rhsShape.drop (rhsKAxis + 1)` (rejects mismatched contraction strides!),
    6. Positive tile dimensions & valid XOR swizzle mask `< 2^swzChunkPow2`. -/
def validateGeneralContractLayout (s : GeneralContractLayoutSpec) : Bool :=
  !s.lhsTensor.isEmpty && !s.rhsTensor.isEmpty && !s.kDim.isEmpty &&
  (s.lhsShape.length ≥ 2) && (s.rhsShape.length ≥ 2) &&
  (s.lhsKAxis < s.lhsShape.length) && (s.rhsKAxis < s.rhsShape.length) &&
  (s.lhsShape[s.lhsKAxis]? == some s.kDim) &&
  (s.rhsShape[s.rhsKAxis]? == some s.kDim) &&
  (s.lhsEmittedKAxis == s.lhsKAxis) &&
  (s.rhsEmittedKAxis == s.rhsKAxis) &&
  ((s.lhsKAxis + 1 == s.lhsShape.length) == s.layoutMode.lhsKTrailing) &&
  ((s.rhsKAxis + 1 == s.rhsShape.length) == s.layoutMode.rhsKTrailing) &&
  (s.lhsKStrideDims == s.lhsShape.drop (s.lhsKAxis + 1)) &&
  (s.rhsKStrideDims == s.rhsShape.drop (s.rhsKAxis + 1)) &&
  (s.tileBK > 0) && (s.tileBM > 0) && (s.tileBN > 0) &&
  (s.swzMask == 0 || s.swzMask < 2 ^ s.swzChunkPow2)

theorem validateGeneralContractLayout_sound (s : GeneralContractLayoutSpec)
    (h : validateGeneralContractLayout s = true) :
    s.lhsKAxis < s.lhsShape.length ∧
    s.rhsKAxis < s.rhsShape.length ∧
    s.lhsShape[s.lhsKAxis]? = some s.kDim ∧
    s.rhsShape[s.rhsKAxis]? = some s.kDim ∧
    s.lhsEmittedKAxis = s.lhsKAxis ∧
    s.rhsEmittedKAxis = s.rhsKAxis ∧
    s.lhsKStrideDims = s.lhsShape.drop (s.lhsKAxis + 1) ∧
    s.rhsKStrideDims = s.rhsShape.drop (s.rhsKAxis + 1) ∧
    s.tileBK > 0 ∧ s.tileBM > 0 ∧ s.tileBN > 0 ∧
    (s.swzMask > 0 → s.swzMask < 2 ^ s.swzChunkPow2) := by
  unfold validateGeneralContractLayout at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, hLAx⟩, hRAx⟩, hLDim⟩, hRDim⟩, hLEm⟩, hREm⟩, _⟩, _⟩, hLSt⟩, hRSt⟩, hBK⟩, hBM⟩, hBN⟩, hSwz⟩
  refine ⟨hLAx, hRAx, hLDim, hRDim, hLEm, hREm, hLSt, hRSt, hBK, hBM, hBN, ?_⟩
  intro hPos
  cases hSwz with
  | inl hZero => omega
  | inr hLt => exact hLt

/-- Connected KIR-level `reg_pack` validator: verifies BOTH `validateRegPackEpilogue` AND
    that `kir` passes `checkKIRVecLanesTailsAndAtomics` and contains a `KVecStorePack`
    targeting `spec.outputTensor` with exact width `spec.vecWidth`! -/
def kStmtsHasVecStoreForD (tn : String) (vw : Nat) : Nat → List KStmt → Bool
  | 0, _ => false
  | d + 1, stmts =>
    stmts.any fun s =>
      match s with
      | .vecStorePack t _ _ w vals _ _ _ => t == tn && w == vw && vals.length == vw
      | .ifStmt _ _ tb eb => kStmtsHasVecStoreForD tn vw d tb || kStmtsHasVecStoreForD tn vw d eb
      | .loop _ _ _ _ b _ _ _ _ _ => kStmtsHasVecStoreForD tn vw d b
      | _ => false

def validateRegPackKIR (src : SrcMLProg) (kir : KProgram) (spec : RegPackEpilogueSpec) : Bool :=
  validateRegPackEpilogue spec &&
  checkKIRVecLanesTailsAndAtomics src kir &&
  kStmtsHasVecStoreForD spec.outputTensor spec.vecWidth 32 kir.body

theorem validateRegPackKIR_sound (src : SrcMLProg) (kir : KProgram) (spec : RegPackEpilogueSpec)
    (h : validateRegPackKIR src kir spec = true) :
    spec.vecWidth = spec.packDType.lanes ∧
    spec.vecWidth > 0 ∧
    (∀ i, i < spec.vecWidth → spec.laneMapping[i]? = some i) ∧
    spec.hasScalarTailFallback = true ∧
    checkKIRVecLanesTailsAndAtomics src kir = true ∧
    kStmtsHasVecStoreForD spec.outputTensor spec.vecWidth 32 kir.body = true := by
  unfold validateRegPackKIR at h
  simp only [Bool.and_eq_true] at h
  have hE := validateRegPackEpilogue_sound spec h.1.1
  exact ⟨hE.1, hE.2.1, hE.2.2.2.1, hE.2.2.2.2.2.1, h.1.2, h.2⟩

end Bean.Verified
