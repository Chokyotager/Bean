import Bean.Layout
import Bean.Semantics
import Bean.Verified.Val
import Bean.Verified.FPRefinement
import Bean.Verified.SrcAST
import Bean.Verified.Bytecode
import Bean.Verified.AlgValidator

/-!
# Bean.Verified.KernelIR — Authoritative Executable KernelIR AST, Semantics & In-Lean Analyzers

Defines the authoritative Lean 4 representation of Bean's executable `KernelIR`
(`src/bean_kir.py`), **deliberately excluding** any self-attesting metadata such as
`output_ast_exprs` or manually asserted safety flags.

Provides:
1. Full executable `KernelIR` AST (`KExpr`, `KStmt`, `KLaunch`, `KProgram`).
2. Direct **in-Lean** static safety analyzers over `KProgram.body`, removing `src/bean_analyze.py`
   from the trusted computing base:
   - `deriveSyncFromKIR` + `checkDeadlockFreeKIR`
   - `derivePrecisionFromKIR` + `checkPrecisionKIR` + `checkPrecisionKIR_exact_no_nonexact`
   - `checkSmemSwizzleKIR` (SMEM decls, stage bounds, cooperative G2S, swizzle alignment)
   - `checkBoundsOwnershipKIR` (read-only input protection, vector widths, wave masks, ownership)
   - `checkLaunchKIR` (target hardware geometry, wave size, dynamic SMEM budget)
   - `checkKIRSafety` + `checkKIRSafety_sound`
3. Authoritative executable semantics for Algorithmic `KernelIR` (`evalAlgKIR`) parametric
   over any `ArithModel V`.
-/

namespace Bean.Verified

/-! ### 1. KernelIR Supporting Types -/

structure KSwizzle where
  B           : Nat
  M           : Nat
  S           : Nat
  slabElems   : Nat
  widthBytes  : Nat
  activeLanes : Nat
  rowStride   : Nat
  deriving DecidableEq, Repr

structure KOutputOwnership where
  kind         : String
  lanes        : Nat
  elemsPerLane : Nat
  tileM        : Nat
  tileN        : Nat
  isAtomic     : Bool := false
  deriving DecidableEq, Repr

structure KMonoid where
  name       : String
  components : List MonoidKind
  vecDim     : Option String := none
  inputArity : Nat := 1
  deriving DecidableEq, Repr

/-! ### 2. Executable KernelIR Expressions & Statements -/

inductive KExpr where
  | litF       (val : RatLit)
  | litI       (val : Int)
  | litB       (val : Bool)
  | var        (name : String)
  | arrayRef   (name : String) (idxs : List KExpr)
  | unop       (op : String) (arg : KExpr) (precTag : PrecisionTag)
  | binop      (op : String) (lhs rhs : KExpr) (precTag : PrecisionTag)
  | fma        (a b c : KExpr) (precTag : PrecisionTag)
  | select     (cond tVal fVal : KExpr)
  | loadGmem   (tensor : String) (offsetU64 : KExpr) (dtype : DType) (vecWidth laneIdx : Nat)
  | loadSmem   (bufName : String) (slot : Option KExpr) (idx : KExpr)
               (swz : Option KSwizzle) (widthBytes : Nat)
  | rand       (op : RandOp) (seed stream step : KExpr) (bound : Option KExpr)
  | safeIdx    (op : SafeIdxOp) (expr bound : KExpr)
  | popOp      (op : PopOp) (tensor : String) (len : KExpr) (arg : Option KExpr)
  | oracleCall (oracle tensor : String) (baseOff vecLen : KExpr) (dtype : DType)
  deriving Repr

-- Structural equality on `KExpr`
mutual
def kExprEq : KExpr → KExpr → Bool
  | .litF a, .litF b => a == b
  | .litI a, .litI b => a == b
  | .litB a, .litB b => a == b
  | .var a, .var b => a == b
  | .arrayRef n1 i1, .arrayRef n2 i2 => n1 == n2 && kExprListEq i1 i2
  | .unop o1 a1 p1, .unop o2 a2 p2 => o1 == o2 && p1 == p2 && kExprEq a1 a2
  | .binop o1 l1 r1 p1, .binop o2 l2 r2 p2 => o1 == o2 && p1 == p2 && kExprEq l1 l2 && kExprEq r1 r2
  | .fma a1 b1 c1 p1, .fma a2 b2 c2 p2 => p1 == p2 && kExprEq a1 a2 && kExprEq b1 b2 && kExprEq c1 c2
  | .select c1 t1 f1, .select c2 t2 f2 => kExprEq c1 c2 && kExprEq t1 t2 && kExprEq f1 f2
  | .loadGmem t1 o1 d1 w1 l1, .loadGmem t2 o2 d2 w2 l2 =>
    t1 == t2 && d1 == d2 && w1 == w2 && l1 == l2 && kExprEq o1 o2
  | .loadSmem b1 s1 i1 sw1 wb1, .loadSmem b2 s2 i2 sw2 wb2 =>
    b1 == b2 && sw1 == sw2 && wb1 == wb2 && kExprOptEq s1 s2 && kExprEq i1 i2
  | .rand o1 sd1 sm1 sp1 bd1, .rand o2 sd2 sm2 sp2 bd2 =>
    o1 == o2 && kExprEq sd1 sd2 && kExprEq sm1 sm2 && kExprEq sp1 sp2 && kExprOptEq bd1 bd2
  | .safeIdx o1 e1 b1, .safeIdx o2 e2 b2 =>
    o1 == o2 && kExprEq e1 e2 && kExprEq b1 b2
  | .popOp o1 t1 l1 a1, .popOp o2 t2 l2 a2 =>
    o1 == o2 && t1 == t2 && kExprEq l1 l2 && kExprOptEq a1 a2
  | .oracleCall o1 t1 b1 v1 d1, .oracleCall o2 t2 b2 v2 d2 =>
    o1 == o2 && t1 == t2 && d1 == d2 && kExprEq b1 b2 && kExprEq v1 v2
  | _, _ => false

def kExprListEq : List KExpr → List KExpr → Bool
  | [], [] => true
  | x :: xs, y :: ys => kExprEq x y && kExprListEq xs ys
  | _, _ => false

def kExprOptEq : Option KExpr → Option KExpr → Bool
  | none, none => true
  | some x, some y => kExprEq x y
  | _, _ => false
end

instance : BEq KExpr := ⟨kExprEq⟩

inductive KStmt where
  | declScalar    (name : String) (dtype : DType) (init : Option KExpr)
  | declArray     (name : String) (dtype : DType) (dims : List Nat) (initVal : Option KExpr)
  | declSmem      (name : String) (dtype : DType) (elemsPerStage stages : Nat)
                  (swz : Option KSwizzle) (dynamic : Bool)
  | assign        (lhs rhs : KExpr)
  | earlyReturn   (cond : KExpr) (uniformity : Bean.Uniformity)
  | ifStmt        (cond : KExpr) (uniformity : Bean.Uniformity)
                  (thenBody elseBody : List KStmt)
  | loop          (var : String) (start end_ step : KExpr) (body : List KStmt)
                  (unroll : Nat) (isOmp : Bool)
                  (foldMonoid : Option MonoidKind)
                  (foldChunk : Option Nat)
                  (dotKChunk : Option Nat)
  | storeGmem     (tensor : String) (offsetU64 val : KExpr) (dtype : DType)
                  (isAtomic : Bool) (vecWidth : Nat) (own : Option KOutputOwnership)
  | storeSmem     (bufName : String) (slot : Option KExpr) (idx val : KExpr)
                  (swz : Option KSwizzle) (coopThreads coopElems : Nat)
  | ctaBarrier
  | monoidInit    (monoid : KMonoid) (stateVars : List KExpr)
  | monoidCombine (monoid : KMonoid) (dstVars srcVars : List KExpr) (fastMath : Bool)
  | warpReduce    (monoid : KMonoid) (stateVars : List KExpr)
                  (activeMask : Nat) (fastMath : Bool) (warpSize : Nat)
  | blockReduce   (monoid : KMonoid) (stateVars : List KExpr)
                  (smemBuf : String) (blkSize : Nat) (reduceMode : String)
                  (fastMath : Bool) (warpSize : Nat)
  | vecLoadPack   (tensor : String) (baseOff vecIdx : KExpr) (vecWidth : Nat) (dstVars : List String)
  | vecStorePack  (tensor : String) (baseOff vecIdx : KExpr) (vecWidth : Nat) (vals : List KExpr)
                  (own : Option KOutputOwnership)
  | avx2DotAccum  (acc : KExpr) (lhsTensor : String) (lhsOff : KExpr)
                  (rhsTensor : String) (rhsOff : KExpr) (kLen : KExpr) (simdWidth : Nat)
                  (lhsDtype rhsDtype : DType)
  | tcMmaTile     (accVars : List String) (smemA smemB : String) (dtype : DType)
                  (bk : Nat) (warpMOff warpNOff : KExpr) (warpSize : Nat)
  deriving Repr

structure KLaunch where
  target           : TargetArch
  blockX           : Nat
  blockY           : Nat
  blockZ           : Nat
  dynamicSmemBytes : Nat
  threadsPerCta    : Nat
  usesAtomic       : Bool := false
  atomicOutputs    : List String := []
  warpSize         : Nat := 32
  deriving DecidableEq, Repr

/-- Executable KernelIR module — NO `output_ast_exprs` and NO self-attesting safety flags! -/
structure KProgram where
  name     : String
  inputs   : List ParamSpec
  states   : List ParamSpec
  outputs  : List ParamSpec
  dimArgs  : List String
  launch   : KLaunch
  body     : List KStmt
  deriving Repr

def KProgram.isInput (p : KProgram) (nm : String) : Bool :=
  p.inputs.any (fun d => d.name == nm)

def KProgram.isState (p : KProgram) (nm : String) : Bool :=
  p.states.any (fun d => d.name == nm)

def KProgram.isOutput (p : KProgram) (nm : String) : Bool :=
  p.outputs.any (fun d => d.name == nm)

def KProgram.tensorShapeSyms (p : KProgram) (nm : String) : Option (List String) :=
  match p.outputs.find? (fun d => d.name == nm) with
  | some d => some d.shape
  | none =>
    match p.states.find? (fun d => d.name == nm) with
    | some d => some d.shape
    | none =>
      match p.inputs.find? (fun d => d.name == nm) with
      | some d => some d.shape
      | none => none

/-! ### 3. Direct In-Lean Static Safety Analyzers (Eliminating `bean_analyze.py` from TCB!) -/

-- 3A. Synchronization & Deadlock Analyzer: derives `List Bean.SyncOp` directly from `KStmt`s!
mutual
def deriveSyncStmt : KStmt → List Bean.SyncOp
  | .earlyReturn _ u => [.earlyReturn u]
  | .ifStmt _ u tBody eBody =>
    let tOps := [.enterGuard u] ++ deriveSyncStmts tBody ++ [.exitGuard]
    if eBody.isEmpty then tOps
    else tOps ++ [.enterGuard u] ++ deriveSyncStmts eBody ++ [.exitGuard]
  | .loop _ _ _ _ body _ _ _ _ _ => deriveSyncStmts body
  | .ctaBarrier => [.ctaBarrier]
  | .warpReduce _ _ mask _ _ => [.warpShuffle mask]
  | .blockReduce _ _ _ _ mode _ ws =>
    let wmask := expectedWaveMask ws
    if mode == "warp_shfl" then
      [.warpShuffle wmask, .ctaBarrier, .enterGuard .laneVarying, .exitGuard, .ctaBarrier]
    else
      [.ctaBarrier, .ctaBarrier]
  | .tcMmaTile _ _ _ _ _ _ _ ws =>
    [.warpShuffle (expectedWaveMask ws)]
  | _ => []

def deriveSyncStmts : List KStmt → List Bean.SyncOp
  | [] => []
  | s :: rest => deriveSyncStmt s ++ deriveSyncStmts rest
end

def deriveSyncFromKIR (kir : KProgram) : List Bean.SyncOp :=
  deriveSyncStmts kir.body

def checkDeadlockFreeKIR (kir : KProgram) : Bool :=
  Bean.checkDeadlockFree (deriveSyncFromKIR kir)

-- 3B. Precision-Tag Analyzer: walks EVERY executable `KExpr` and `KStmt`!
mutual
def derivePrecExpr : KExpr → List PrecisionTag
  | .litF _ | .litI _ | .litB _ | .var _ => []
  | .arrayRef _ idxs => derivePrecExprs idxs
  | .unop op arg ptag =>
    let own :=
      if ptag != .exact then [ptag]
      else if op == "f16" then [.castF16]
      else if op == "bf16" then [.castBF16]
      else []
    own ++ derivePrecExpr arg
  | .binop _ l r ptag =>
    let own := if ptag != .exact then [ptag] else []
    own ++ derivePrecExpr l ++ derivePrecExpr r
  | .fma a b c ptag =>
    let own := if ptag != .exact then [ptag] else []
    own ++ derivePrecExpr a ++ derivePrecExpr b ++ derivePrecExpr c
  | .select c t f => derivePrecExpr c ++ derivePrecExpr t ++ derivePrecExpr f
  | .loadGmem _ off dt _ _ =>
    let own := match dt with | .f16 => [.loadF16] | .bf16 => [.loadBF16] | _ => []
    own ++ derivePrecExpr off
  | .loadSmem _ slot idx _ _ =>
    let sTags := match slot with | some se => derivePrecExpr se | none => []
    sTags ++ derivePrecExpr idx
  | .rand _ sd sm sp bd =>
    let bTags := match bd with | some be => derivePrecExpr be | none => []
    derivePrecExpr sd ++ derivePrecExpr sm ++ derivePrecExpr sp ++ bTags
  | .safeIdx _ e b => derivePrecExpr e ++ derivePrecExpr b
  | .popOp _ _ len arg =>
    let aTags := match arg with | some ae => derivePrecExpr ae | none => []
    derivePrecExpr len ++ aTags
  | .oracleCall _ _ bo vl _ => derivePrecExpr bo ++ derivePrecExpr vl

def derivePrecExprs : List KExpr → List PrecisionTag
  | [] => []
  | e :: es => derivePrecExpr e ++ derivePrecExprs es
end

mutual
def derivePrecStmt : KStmt → List PrecisionTag
  | .declScalar _ _ (some init) => derivePrecExpr init
  | .declScalar _ _ none => []
  | .declArray _ _ _ (some init) => derivePrecExpr init
  | .declArray _ _ _ none => []
  | .declSmem _ _ _ _ _ _ => []
  | .assign l r => derivePrecExpr l ++ derivePrecExpr r
  | .earlyReturn c _ => derivePrecExpr c
  | .ifStmt c _ tb eb => derivePrecExpr c ++ derivePrecStmts tb ++ derivePrecStmts eb
  | .loop _ st en sp body _ _ _ _ _ =>
    derivePrecExpr st ++ derivePrecExpr en ++ derivePrecExpr sp ++ derivePrecStmts body
  | .storeGmem _ off v dt isAt _ _ =>
    let dtTag := match dt with | .f16 => [.storeF16] | .bf16 => [.storeBF16] | _ => []
    let atTag := if isAt then [.atomicF32Add] else []
    dtTag ++ atTag ++ derivePrecExpr off ++ derivePrecExpr v
  | .storeSmem _ slot idx v _ _ _ =>
    let sTags := match slot with | some se => derivePrecExpr se | none => []
    sTags ++ derivePrecExpr idx ++ derivePrecExpr v
  | .ctaBarrier => []
  | .monoidInit _ sv => derivePrecExprs sv
  | .monoidCombine m dv sv fm =>
    let fmTag := if fm && m.components.any (· == .onlineLSE) then [.fastExp] else []
    fmTag ++ derivePrecExprs dv ++ derivePrecExprs sv
  | .warpReduce m sv _ fm _ =>
    let fmTag := if fm && m.components.any (· == .onlineLSE) then [.fastExp] else []
    fmTag ++ derivePrecExprs sv
  | .blockReduce m sv _ _ _ fm _ =>
    let fmTag := if fm && m.components.any (· == .onlineLSE) then [.fastExp] else []
    fmTag ++ derivePrecExprs sv
  | .vecLoadPack _ bo vi _ _ => derivePrecExpr bo ++ derivePrecExpr vi
  | .vecStorePack _ bo vi _ vals _ => derivePrecExpr bo ++ derivePrecExpr vi ++ derivePrecExprs vals
  | .avx2DotAccum acc _ lo _ ro kl _ ldt rdt =>
    let lTag := match ldt with | .f16 => [.dotMixedF16] | .bf16 => [.dotMixedBF16] | _ => []
    let rTag := match rdt with | .f16 => [.dotMixedF16] | .bf16 => [.dotMixedBF16] | _ => []
    lTag ++ rTag ++ derivePrecExpr acc ++ derivePrecExpr lo ++ derivePrecExpr ro ++ derivePrecExpr kl
  | .tcMmaTile _ _ _ dt _ wm wn _ =>
    let tcTag := match dt with | .f16 => [.tcMmaF16] | _ => [.tcMmaBF16]
    tcTag ++ derivePrecExpr wm ++ derivePrecExpr wn

def derivePrecStmts : List KStmt → List PrecisionTag
  | [] => []
  | s :: rest => derivePrecStmt s ++ derivePrecStmts rest
end

def derivePrecisionFromKIR (kir : KProgram) : List PrecisionTag :=
  derivePrecStmts kir.body

def checkPrecisionKIR (kir : KProgram) (fp : FPContract) : Bool :=
  fp.permitsAll (derivePrecisionFromKIR kir)

/-- Anti-loophole theorem on executable KernelIR: if `checkPrecisionKIR kir fp = true` under
    an `.exact` contract, then ZERO non-exact precision tags exist anywhere in `kir.body`! -/
theorem checkPrecisionKIR_exact_no_nonexact (kir : KProgram) (fp : FPContract)
    (hExact : fp.mode = .exact) (hOk : checkPrecisionKIR kir fp = true) :
    ∀ t ∈ derivePrecisionFromKIR kir, t = .exact :=
  FPContract.exact_forbids_non_exact fp (derivePrecisionFromKIR kir) hExact hOk

/-- 3C. SMEM & Swizzle Safety Analyzer directly from executable `KStmt`s! -/
def checkKSwizzleValid (sw : KSwizzle) : Bool :=
  sw.S ≥ sw.B &&
  sw.B ≤ 8 &&
  sw.M ≤ 8 &&
  (sw.widthBytes == 4 || sw.widthBytes == 8 || sw.widthBytes == 16) &&
  sw.slabElems > 0 &&
  sw.rowStride > 0 &&
  (sw.slabElems % (1 <<< (sw.M + sw.B)) == 0)

theorem checkKSwizzleValid_aligned (sw : KSwizzle) (h : checkKSwizzleValid sw = true) :
    sw.S ≥ sw.B ∧ sw.slabElems % (1 <<< (sw.M + sw.B)) = 0 := by
  unfold checkKSwizzleValid at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact ⟨h.1.1.1.1.1.1, h.2⟩

mutual
def collectSmemDeclStmt : KStmt → List (String × Nat × Nat × Option KSwizzle)
  | .declSmem nm _ eps stg sw _ => [(nm, eps, stg, sw)]
  | .ifStmt _ _ tb eb => collectSmemDecls tb ++ collectSmemDecls eb
  | .loop _ _ _ _ body _ _ _ _ _ => collectSmemDecls body
  | _ => []

def collectSmemDecls : List KStmt → List (String × Nat × Nat × Option KSwizzle)
  | [] => []
  | s :: rest => collectSmemDeclStmt s ++ collectSmemDecls rest
end

mutual
def checkSmemExpr (decls : List (String × Nat × Nat × Option KSwizzle)) : KExpr → Bool
  | .litF _ | .litI _ | .litB _ | .var _ => true
  | .arrayRef _ idxs => checkSmemExprs decls idxs
  | .unop _ a _ => checkSmemExpr decls a
  | .binop _ l r _ => checkSmemExpr decls l && checkSmemExpr decls r
  | .fma a b c _ => checkSmemExpr decls a && checkSmemExpr decls b && checkSmemExpr decls c
  | .select c t f => checkSmemExpr decls c && checkSmemExpr decls t && checkSmemExpr decls f
  | .loadGmem _ off _ _ _ => checkSmemExpr decls off
  | .loadSmem buf slot idx sw wb =>
    let hasDecl := decls.any (fun d => d.1 == buf && d.2.1 > 0 && d.2.2.1 ≥ 1)
    let swOk := match sw with | none => true | some s => checkKSwizzleValid s
    let wbOk := wb == 4 || wb == 8 || wb == 16
    let slOk := match slot with | none => true | some se => checkSmemExpr decls se
    hasDecl && swOk && wbOk && slOk && checkSmemExpr decls idx
  | .rand _ sd sm sp bd =>
    let bdOk := match bd with | none => true | some b => checkSmemExpr decls b
    checkSmemExpr decls sd && checkSmemExpr decls sm && checkSmemExpr decls sp && bdOk
  | .safeIdx _ e b => checkSmemExpr decls e && checkSmemExpr decls b
  | .popOp _ _ l a =>
    let aOk := match a with | none => true | some ae => checkSmemExpr decls ae
    checkSmemExpr decls l && aOk
  | .oracleCall _ _ bo vl _ => checkSmemExpr decls bo && checkSmemExpr decls vl

def checkSmemExprs (decls : List (String × Nat × Nat × Option KSwizzle)) : List KExpr → Bool
  | [] => true
  | e :: es => checkSmemExpr decls e && checkSmemExprs decls es
end

mutual
def checkSmemStmt (decls : List (String × Nat × Nat × Option KSwizzle)) : KStmt → Bool
  | .declScalar _ _ (some e) => checkSmemExpr decls e
  | .declScalar _ _ none => true
  | .declArray _ _ _ (some e) => checkSmemExpr decls e
  | .declArray _ _ _ none => true
  | .declSmem _ _ eps stg sw _ =>
    eps > 0 && stg ≥ 1 && match sw with | none => true | some s => checkKSwizzleValid s
  | .assign l r => checkSmemExpr decls l && checkSmemExpr decls r
  | .earlyReturn c _ => checkSmemExpr decls c
  | .ifStmt c _ tb eb => checkSmemExpr decls c && checkSmemStmts decls tb && checkSmemStmts decls eb
  | .loop _ st en sp body _ _ _ _ _ =>
    checkSmemExpr decls st && checkSmemExpr decls en && checkSmemExpr decls sp && checkSmemStmts decls body
  | .storeGmem _ off v _ _ _ _ => checkSmemExpr decls off && checkSmemExpr decls v
  | .storeSmem buf slot idx v sw ct ce =>
    let hasDecl := decls.any (fun d => d.1 == buf && d.2.1 > 0 && d.2.2.1 ≥ 1)
    let swOk := match sw with | none => true | some s => checkKSwizzleValid s
    let coopOk := (ct == 0 && ce == 0) || (ct > 0 && ce > 0)
    let slOk := match slot with | none => true | some se => checkSmemExpr decls se
    hasDecl && swOk && coopOk && slOk && checkSmemExpr decls idx && checkSmemExpr decls v
  | .ctaBarrier => true
  | .monoidInit _ sv => checkSmemExprs decls sv
  | .monoidCombine _ dv sv _ => checkSmemExprs decls dv && checkSmemExprs decls sv
  | .warpReduce _ sv _ _ _ => checkSmemExprs decls sv
  | .blockReduce _ sv buf blk _ _ _ =>
    let hasDecl := decls.any (fun d => d.1 == buf && d.2.1 > 0 && d.2.2.1 ≥ 1)
    hasDecl && blk > 0 && checkSmemExprs decls sv
  | .vecLoadPack _ bo vi _ _ => checkSmemExpr decls bo && checkSmemExpr decls vi
  | .vecStorePack _ bo vi _ vals _ => checkSmemExpr decls bo && checkSmemExpr decls vi && checkSmemExprs decls vals
  | .avx2DotAccum acc _ lo _ ro kl _ _ _ =>
    checkSmemExpr decls acc && checkSmemExpr decls lo && checkSmemExpr decls ro && checkSmemExpr decls kl
  | .tcMmaTile _ sA sB _ bk wm wn _ =>
    let okA := decls.any (fun d => d.1 == sA && d.2.1 > 0 && d.2.2.1 ≥ 1)
    let okB := decls.any (fun d => d.1 == sB && d.2.1 > 0 && d.2.2.1 ≥ 1)
    okA && okB && bk > 0 && bk % 16 == 0 && checkSmemExpr decls wm && checkSmemExpr decls wn

def checkSmemStmts (decls : List (String × Nat × Nat × Option KSwizzle)) : List KStmt → Bool
  | [] => true
  | s :: rest => checkSmemStmt decls s && checkSmemStmts decls rest
end

def checkSmemSwizzleKIR (kir : KProgram) (hw : HWContract) : Bool :=
  let decls := collectSmemDecls kir.body
  checkSmemStmts decls kir.body && kir.launch.dynamicSmemBytes ≤ hw.maxSmemBytes

/-- 3D. Bounds, Read-Only Input Protection, Vector Width, Ownership, Loop Bounds & Wave-Mask Checker! -/
def validVecWidth (w : Nat) : Bool := w == 1 || w == 2 || w == 4 || w == 8

def checkOwnershipValid (o : KOutputOwnership) : Bool :=
  o.lanes > 0 && o.elemsPerLane > 0 && o.tileM > 0 && o.tileN > 0

def checkOwnershipForLaunch (kir : KProgram) (hw : HWContract) (isAt : Bool) (o : KOutputOwnership) : Bool :=
  checkOwnershipValid o &&
  (o.isAtomic == isAt) &&
  (match hw.arch with
   | .cpu => true
   | _    =>
     o.lanes ≤ kir.launch.threadsPerCta &&
     (if isAt then true else o.lanes * o.elemsPerLane == o.tileM * o.tileN))

/-- Every executable `KLoop` must have a strictly positive step and a non-zero upper bound
    (rejects silently skipped loops such as `end = litI 0` or `step ≤ 0`!). -/
def checkKLoopStepPositive : KExpr → Bool
  | .litI k => k > 0
  | _       => false

def checkKLoopBoundNonZero : KExpr → Bool
  | .litI k => k > 0
  | .litF _ | .litB _ => false
  | _       => true

/-! ### 3E. Machine-Checked Loop Partition & Row-Major Address Bijection Theorems -/

/-- Exact row-major flat offset for multi-dimensional shape `ds` and coordinates `xs`. -/
def evalRowMajor : List Nat → List Nat → Nat
  | [], [] => 0
  | _ :: ds, x :: xs => x * (ds.foldl (· * ·) 1) + evalRowMajor ds xs
  | _, _ => 0

def shapeProd : List Nat → Nat
  | [] => 1
  | d :: ds => d * shapeProd ds

private theorem foldl_mul_eq (init : Nat) : ∀ (ds : List Nat),
    ds.foldl (· * ·) init = init * shapeProd ds
  | [] => by simp [shapeProd]
  | d :: ds => by
    simp only [List.foldl, shapeProd]
    rw [foldl_mul_eq (init * d) ds, Nat.mul_assoc]

private theorem foldl_mul_one (ds : List Nat) : ds.foldl (· * ·) 1 = shapeProd ds := by
  rw [foldl_mul_eq 1 ds, Nat.one_mul]

/-- **Row-Major Bounds Theorem**: every valid coordinate tuple `xs` with `∀ i, xs[i] < ds[i]`
    maps strictly inside `[0, shapeProd ds)`! -/
theorem evalRowMajor_lt_prod : ∀ (ds xs : List Nat),
    ds.length = xs.length →
    (∀ i (h1 : i < ds.length) (h2 : i < xs.length), xs[i]'h2 < ds[i]'h1) →
    evalRowMajor ds xs < shapeProd ds
  | [], [], _, _ => by simp [evalRowMajor, shapeProd]
  | d :: ds, x :: xs, hlen, hlt => by
    simp only [evalRowMajor, shapeProd, foldl_mul_one]
    have hx : x < d := hlt 0 (by simp) (by simp)
    have hrest : evalRowMajor ds xs < shapeProd ds :=
      evalRowMajor_lt_prod ds xs (by simpa using hlen) (fun i h1 h2 =>
        hlt (i + 1) (by simpa using Nat.succ_lt_succ h1) (by simpa using Nat.succ_lt_succ h2))
    have hprod_pos : 0 < shapeProd ds := Nat.lt_of_le_of_lt (Nat.zero_le _) hrest
    have hstep : (x + 1) * shapeProd ds ≤ d * shapeProd ds :=
      Nat.mul_le_mul_right (shapeProd ds) (Nat.succ_le_of_lt hx)
    rw [Nat.add_mul, Nat.one_mul] at hstep
    omega

/-- **Row-Major Injectivity Theorem (Disjoint Output Ownership)**:
    distinct in-bounds multi-dimensional coordinates ALWAYS map to distinct flat offsets
    (zero aliasing / zero overwrites for non-atomic output stores!). -/
theorem evalRowMajor_injective : ∀ (ds xs ys : List Nat),
    ds.length = xs.length →
    ds.length = ys.length →
    (∀ i (h1 : i < ds.length) (h2 : i < xs.length), xs[i]'h2 < ds[i]'h1) →
    (∀ i (h1 : i < ds.length) (h2 : i < ys.length), ys[i]'h2 < ds[i]'h1) →
    evalRowMajor ds xs = evalRowMajor ds ys →
    xs = ys
  | [], [], [], _, _, _, _, _ => rfl
  | d :: ds, x :: xs, y :: ys, hlenX, hlenY, hltX, hltY, heq => by
    simp only [evalRowMajor, foldl_mul_one] at heq
    have hrx : evalRowMajor ds xs < shapeProd ds :=
      evalRowMajor_lt_prod ds xs (by simpa using hlenX) (fun i h1 h2 =>
        hltX (i + 1) (by simpa using Nat.succ_lt_succ h1) (by simpa using Nat.succ_lt_succ h2))
    have hry : evalRowMajor ds ys < shapeProd ds :=
      evalRowMajor_lt_prod ds ys (by simpa using hlenY) (fun i h1 h2 =>
        hltY (i + 1) (by simpa using Nat.succ_lt_succ h1) (by simpa using Nat.succ_lt_succ h2))
    have hxy : x = y := by
      have hpos : 0 < shapeProd ds := Nat.lt_of_le_of_lt (Nat.zero_le _) hrx
      by_cases hlt : x < y
      · have : (x + 1) * shapeProd ds ≤ y * shapeProd ds :=
          Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hlt)
        rw [Nat.add_mul, Nat.one_mul] at this
        omega
      · by_cases hgt : y < x
        · have : (y + 1) * shapeProd ds ≤ x * shapeProd ds :=
            Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hgt)
          rw [Nat.add_mul, Nat.one_mul] at this
          omega
        · omega
    subst hxy
    have hremEq : evalRowMajor ds xs = evalRowMajor ds ys := Nat.add_left_cancel heq
    have htail := evalRowMajor_injective ds xs ys
      (by simpa using hlenX) (by simpa using hlenY)
      (fun i h1 h2 => hltX (i + 1) (by simpa using Nat.succ_lt_succ h1) (by simpa using Nat.succ_lt_succ h2))
      (fun i h1 h2 => hltY (i + 1) (by simpa using Nat.succ_lt_succ h1) (by simpa using Nat.succ_lt_succ h2))
      hremEq
    rw [htail]

/-- **Tiled Loop Partition Theorem**: for any tile size `B > 0` and dimension `D`, every index
    `i < D` is visited by unique tile base `k0 = (i / B) * B < D` and unique intra-tile offset
    `dk = i % B < min (k0 + B) D - k0` with `k0 + dk = i`! -/
theorem tiledPartition_bijective (B D i : Nat) (hB : 0 < B) (hi : i < D) :
    let k0 := (i / B) * B
    let dk := i % B
    k0 < D ∧ dk < min (k0 + B) D - k0 ∧ k0 + dk = i := by
  dsimp only
  have hdiv : B * (i / B) + i % B = i := Nat.div_add_mod i B
  have hmod : i % B < B := Nat.mod_lt i hB
  have hmul : (i / B) * B = B * (i / B) := Nat.mul_comm (i / B) B
  refine ⟨by omega, ?_, by omega⟩
  rw [Nat.min_def]
  split <;> omega

/-- **Strided CTA Loop Partition Theorem**: for any block size `T > 0` and dimension `D`,
    every `i < D` is uniquely assigned to thread `tid = i % T < T` at iteration `q = i / T`. -/
theorem stridedPartition_bijective (T D i : Nat) (hT : 0 < T) (hi : i < D) :
    i % T < T ∧ (i / T) * T + i % T = i ∧ (i / T) * T + i % T < D := by
  have hdiv := Nat.div_add_mod i T
  have hmod := Nat.mod_lt i hT
  have hmul := Nat.mul_comm (i / T) T
  exact ⟨hmod, by omega, by omega⟩

/-- **Vectorized Loop Partition Theorem**: when `W > 0` divides `D`, every `i < D` maps
    bijectively to vector index `vi = i / W < D / W` and lane `l = i % W < W`. -/
theorem vecPartition_bijective (W D i : Nat) (hW : 0 < W) (hdvd : D % W = 0) (hi : i < D) :
    i / W < D / W ∧ i % W < W ∧ (i / W) * W + i % W = i := by
  have hdiv := Nat.div_add_mod i W
  have hmod := Nat.mod_lt i hW
  have hmul := Nat.mul_comm (i / W) W
  have hDdiv := Nat.div_add_mod D W
  have hlt : i / W < D / W :=
    match Nat.lt_or_ge (i / W) (D / W) with
    | Or.inl h => h
    | Or.inr hge =>
      have h2 : W * (D / W) ≤ W * (i / W) := Nat.mul_le_mul_left W hge
      by omega
  exact ⟨hlt, hmod, by omega⟩

mutual
def checkBoundsStmt (kir : KProgram) (hw : HWContract) : KStmt → Bool
  | .ifStmt _ _ tb eb => checkBoundsStmts kir hw tb && checkBoundsStmts kir hw eb
  | .loop _ _ endE stepE body _ _ _ _ _ =>
    checkKLoopStepPositive stepE && checkKLoopBoundNonZero endE && checkBoundsStmts kir hw body
  | .storeGmem tn _ _ _ isAt vw own =>
    let writable := (kir.isOutput tn || kir.isState tn) && !kir.isInput tn
    let ownOk := match own with
      | none => (hw.arch == .cpu) || kir.isState tn
      | some o => checkOwnershipForLaunch kir hw isAt o
    writable && validVecWidth vw && ownOk
  | .vecLoadPack tn _ _ vw dsts =>
    let readable := kir.isInput tn || kir.isState tn
    readable && validVecWidth vw && dsts.length == vw
  | .vecStorePack tn _ _ vw vals own =>
    let writable := (kir.isOutput tn || kir.isState tn) && !kir.isInput tn
    let ownOk := match own with
      | none => false
      | some o => checkOwnershipForLaunch kir hw false o
    writable && validVecWidth vw && vals.length == vw && ownOk
  | .warpReduce _ _ mask _ ws =>
    (hw.arch == .cpu || hw.supportedWaveSizes.contains ws) && (mask == expectedWaveMask ws)
  | .blockReduce _ _ _ blk _ _ ws =>
    blk > 0 && blk ≤ hw.maxThreadsPerCta && (hw.arch == .cpu || hw.supportedWaveSizes.contains ws)
  | .tcMmaTile accs _ _ dt bk _ _ ws =>
    accs.length == 4 && (dt == .f16 || dt == .bf16) && bk > 0 && bk % 16 == 0 &&
    (hw.arch == .cpu || hw.supportedWaveSizes.contains ws)
  | _ => true

def checkBoundsStmts (kir : KProgram) (hw : HWContract) : List KStmt → Bool
  | [] => true
  | s :: rest => checkBoundsStmt kir hw s && checkBoundsStmts kir hw rest
end

def checkBoundsOwnershipKIR (kir : KProgram) (hw : HWContract) : Bool :=
  checkBoundsStmts kir hw kir.body

def checkLaunchKIR (kir : KProgram) (hw : HWContract) : Bool :=
  hw.checkLaunch kir.launch.target kir.launch.warpSize kir.launch.threadsPerCta kir.launch.dynamicSmemBytes

/-- Master IR-derived safety bundle (ALL 5 safety checks derived purely from executable `KProgram`). -/
def checkKIRSafety (kir : KProgram) (fp : FPContract) (hw : HWContract) : Bool :=
  checkDeadlockFreeKIR kir &&
  checkPrecisionKIR kir fp &&
  checkSmemSwizzleKIR kir hw &&
  checkBoundsOwnershipKIR kir hw &&
  checkLaunchKIR kir hw

/-- Soundness decomposition of `checkKIRSafety`: every single safety property holds
    directly on the executable `KProgram` (zero self-attesting metadata!). -/
theorem checkKIRSafety_sound (kir : KProgram) (fp : FPContract) (hw : HWContract)
    (h : checkKIRSafety kir fp hw = true) :
    Bean.checkDeadlockFree (deriveSyncFromKIR kir) = true ∧
    fp.permitsAll (derivePrecisionFromKIR kir) = true ∧
    checkSmemSwizzleKIR kir hw = true ∧
    checkBoundsOwnershipKIR kir hw = true ∧
    hw.checkLaunch kir.launch.target kir.launch.warpSize kir.launch.threadsPerCta kir.launch.dynamicSmemBytes = true := by
  unfold checkKIRSafety checkDeadlockFreeKIR checkPrecisionKIR checkLaunchKIR at h
  simp only [Bool.and_eq_true] at h
  exact ⟨h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩

/-! ### 4. Authoritative Executable Semantics for Algorithmic KernelIR (Pattern 5) -/

/-- Dynamic scalar value in Algorithmic KernelIR execution. -/
inductive KVal (V : Type) where
  | vF (x : V)
  | vI (x : Int)
  | vB (x : Bool)

structure AlgKIRState (V : Type) where
  dims         : DimEnv
  inputs       : TensorMem V
  states       : TensorMem V
  outputs      : TensorMem V
  oracles      : OracleEnv V
  env          : List (String × KVal V)
  budget       : Budget
  tensorShapes : List (String × List String)

def AlgKIRState.readTensor {V : Type} (st : AlgKIRState V) (nm : String) : Option (Array V) :=
  match st.states.get? nm with
  | some arr => some arr
  | none     => st.inputs.get? nm

def AlgKIRState.lookupVal {V : Type} (st : AlgKIRState V) (nm : String) : Option (KVal V) :=
  lookupAssoc st.env nm

def AlgInitEnv.toAlgKIRState {V : Type} (layout : VMLayout) (env : AlgInitEnv V) : AlgKIRState V :=
  let initEnv : List (String × KVal V) :=
    match layout.seedVar with
    | some sv => [(sv, .vI env.seedVal)]
    | none    => []
  { dims := env.dims, inputs := env.inputs, states := env.states, outputs := env.outputs,
    oracles := env.oracles, env := initEnv, budget := env.budget, tensorShapes := env.tensorShapes }

def parseKUnOp : String → Option UnOp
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
  | _            => none

def parseKBinOp : String → Option BinOp
  | "+"                => some .add
  | "-"                => some .sub
  | "*"                => some .mul
  | "/"                => some .div
  | "floordiv"         => some .floorDiv
  | "mod"              => some .mod
  | "max"              => some .max
  | "min"              => some .min
  | "pow"              => some .pow
  | "quant_i8"         => some .quantI8
  | "straight_through" => some .straightThrough
  | _                  => none

def parseKCmpOp : String → Option CmpOp
  | "<"  => some .lt
  | "<=" => some .le
  | ">"  => some .gt
  | ">=" => some .ge
  | "==" => some .eq
  | "!=" => some .ne
  | _    => none

/-- Authoritative executable evaluator for Algorithmic KernelIR expressions (parametric over `M`). -/
def evalAlgKExpr {V : Type} (M : ArithModel V) (st : AlgKIRState V) :
    KExpr → ExecResult (KVal V × Budget)
  | .litF r => .ok (.vF (M.ofRat r), st.budget)
  | .litI k => .ok (.vI k, st.budget)
  | .litB b => .ok (.vB b, st.budget)
  | .var nm =>
    match st.lookupVal nm with
    | some v => .ok (v, st.budget)
    | none => .ok (.vI (Int.ofNat (st.dims.lookup nm)), st.budget)
  | .unop op arg _ =>
    match evalAlgKExpr M st arg with
    | .fault k => .fault k
    | .ok (av, b1) =>
      if op == "!" then
        match av with
        | .vB bv => .ok (.vB (!bv), b1)
        | _ => .fault .domainFault
      else if op == "f32" then
        match av with
        | .vI iv => .ok (.vF (M.ofInt iv), b1)
        | .vF fv => .ok (.vF fv, b1)
        | _ => .fault .domainFault
      else if op == "i32" then
        match av with
        | .vF fv => .ok (.vI (M.toInt fv), b1)
        | .vI iv => .ok (.vI iv, b1)
        | _ => .fault .domainFault
      else
        match parseKUnOp op, av with
        | some uop, .vF fv =>
          match M.unop uop fv with
          | some r => .ok (.vF r, b1)
          | none   => .fault .domainFault
        | _, _ => .fault .domainFault
  | .binop op l r _ =>
    match evalAlgKExpr M st l with
    | .fault k => .fault k
    | .ok (lv, b1) =>
      match evalAlgKExpr M { st with budget := b1 } r with
      | .fault k => .fault k
      | .ok (rv, b2) =>
        if op == "&&" then
          match lv, rv with | .vB a, .vB b => .ok (.vB (a && b), b2) | _, _ => .fault .domainFault
        else if op == "||" then
          match lv, rv with | .vB a, .vB b => .ok (.vB (a || b), b2) | _, _ => .fault .domainFault
        else
          match parseKCmpOp op with
          | some cop =>
            match lv, rv with
            | .vF a, .vF b => .ok (.vB (M.cmp cop a b), b2)
            | _, _ => .fault .domainFault
          | none =>
            match parseKBinOp op with
            | some bop =>
              match lv, rv with
              | .vF a, .vF b =>
                match M.binop bop a b with
                | some res => .ok (.vF res, b2)
                | none     => .fault .domainFault
              | .vI a, .vI b =>
                match bop with
                | .add => .ok (.vI (a + b), b2)
                | .sub => .ok (.vI (a - b), b2)
                | .mul => .ok (.vI (a * b), b2)
                | .floorDiv => if b == 0 then .fault .domainFault else .ok (.vI (Int.fdiv a b), b2)
                | .mod => if b == 0 then .fault .domainFault else .ok (.vI (Int.fmod a b), b2)
                | _    => .fault .domainFault
              | _, _ => .fault .domainFault
            | none => .fault .domainFault
  | .select c t f =>
    match evalAlgKExpr M st c with
    | .fault k => .fault k
    | .ok (cv, b1) =>
      match evalAlgKExpr M { st with budget := b1 } t with
      | .fault k => .fault k
      | .ok (tv, b2) =>
        match evalAlgKExpr M { st with budget := b2 } f with
        | .fault k => .fault k
        | .ok (fv, b3) =>
          match cv with
          | .vB b => .ok (if b then tv else fv, b3)
          | _ => .fault .domainFault
  | .loadGmem tn off _ _ _ =>
    match evalAlgKExpr M st off with
    | .fault k => .fault k
    | .ok (ov, b1) =>
      match ov with
      | .vI idx =>
        if idx < 0 then .fault .boundsFault
        else
          match st.readTensor tn with
          | none => .fault .boundsFault
          | some arr =>
            match arr[idx.toNat]? with
            | some v => if M.isFinite v then .ok (.vF v, b1) else .fault .domainFault
            | none   => .fault .boundsFault
      | _ => .fault .domainFault
  | .rand op sd sm sp bdOpt =>
    match evalAlgKExpr M st sd with
    | .fault k => .fault k
    | .ok (.vI sdv, b1) =>
      match evalAlgKExpr M { st with budget := b1 } sm with
      | .fault k => .fault k
      | .ok (.vI smv, b2) =>
        match evalAlgKExpr M { st with budget := b2 } sp with
        | .fault k => .fault k
        | .ok (.vI spv, b3) =>
          match op with
          | .randU01 => .ok (.vF (M.ofU01 (prngMantissa24 sdv smv spv)), b3)
          | .randNorm =>
            .ok (.vF (M.ofNorm (prngMantissa24 sdv smv (spv * 2))
                               (prngMantissa24 sdv smv (spv * 2 + 1))), b3)
          | .randIdx =>
            match bdOpt with
            | none => .fault .domainFault
            | some bde =>
              match evalAlgKExpr M { st with budget := b3 } bde with
              | .fault k => .fault k
              | .ok (.vI bdv, b4) =>
                .ok (.vI (Int.ofNat (prngIdx sdv smv spv bdv.toNat)), b4)
              | .ok _ => .fault .domainFault
        | .ok _ => .fault .domainFault
      | .ok _ => .fault .domainFault
    | .ok _ => .fault .domainFault
  | .safeIdx op e bd =>
    match evalAlgKExpr M st e with
    | .fault k => .fault k
    | .ok (.vI ev, b1) =>
      match evalAlgKExpr M { st with budget := b1 } bd with
      | .fault k => .fault k
      | .ok (.vI bdv, b2) =>
        .ok (.vI (Int.ofNat (evalSafeIdx op ev bdv.toNat)), b2)
      | .ok _ => .fault .domainFault
    | .ok _ => .fault .domainFault
  | .popOp op tn _ argOpt =>
    match st.readTensor tn with
    | none => .fault .boundsFault
    | some arr =>
      match op with
      | .argmin => .ok (.vI (Int.ofNat (popArgmin M arr.toList)), st.budget)
      | .argmax => .ok (.vI (Int.ofNat (popArgmax M arr.toList)), st.budget)
      | .reduceMin =>
        match popReduceMin M arr.toList with
        | some v => .ok (.vF v, st.budget)
        | none   => .fault .domainFault
      | .reduceMax =>
        match popReduceMax M arr.toList with
        | some v => .ok (.vF v, st.budget)
        | none   => .fault .domainFault
      | .reduceSum =>
        match M.reduceSum arr.toList with
        | some v => .ok (.vF v, st.budget)
        | none   => .fault .domainFault
      | .reduceMean =>
        match M.reduceMean arr.toList with
        | some v => .ok (.vF v, st.budget)
        | none   => .fault .domainFault
      | .rankOf =>
        match argOpt with
        | none => .fault .domainFault
        | some ae =>
          match evalAlgKExpr M st ae with
          | .fault k => .fault k
          | .ok (.vI iv, b1) =>
            if iv < 0 then .fault .boundsFault
            else .ok (.vI (Int.ofNat (popRankOf M arr.toList iv.toNat)), b1)
          | .ok _ => .fault .domainFault
  | .oracleCall oname tn baseOff vecLen _ =>
    match st.budget.tickOracle with
    | .fault k => .fault k
    | .ok b1 =>
      match evalAlgKExpr M { st with budget := b1 } baseOff with
      | .fault k => .fault k
      | .ok (.vI bo, b2) =>
        match evalAlgKExpr M { st with budget := b2 } vecLen with
        | .fault k => .fault k
        | .ok (.vI vl, b3) =>
          if bo < 0 || vl < 0 then .fault .boundsFault
          else
            match st.readTensor tn with
            | none => .fault .boundsFault
            | some arr =>
              match sliceArrayRange arr bo.toNat vl.toNat M.zero with
              | none => .fault .boundsFault
              | some vec =>
                if !vec.all M.isFinite then .fault .domainFault
                else
                  match st.oracles oname vec with
                  | none => .fault .domainFault
                  | some res =>
                    if M.isFinite res then .ok (.vF res, b3)
                    else .fault .domainFault
        | .ok _ => .fault .domainFault
      | .ok _ => .fault .domainFault
  | _ => .fault .domainFault

-- Authoritative executable evaluator for Algorithmic KernelIR statements (Pattern 5).
mutual
def evalAlgKStmt {V : Type} (M : ArithModel V) (st : AlgKIRState V) (s : KStmt) :
    ExecResult (AlgKIRState V) :=
  match st.budget.tickStep with
  | .fault k => .fault k
  | .ok b1 =>
    let st1 := { st with budget := b1 }
    match s with
    | .declScalar nm _ (some rhs) =>
      match evalAlgKExpr M st1 rhs with
      | .fault k => .fault k
      | .ok (v, b2) => .ok ({ st1 with env := (nm, v) :: st1.env, budget := b2 })
    | .storeGmem tn off rhs _ isAtomic _ _ =>
      match evalAlgKExpr M st1 off with
      | .fault k => .fault k
      | .ok (.vI oi, b2) =>
        match evalAlgKExpr M { st1 with budget := b2 } rhs with
        | .fault k => .fault k
        | .ok (.vF v, b3) =>
          if oi < 0 then .fault .boundsFault
          else if !M.isFinite v then .fault .domainFault
          else
            let offNat := oi.toNat
            if (st.outputs.get? tn).isSome then
              match st.outputs.writeAt tn offNat v with
              | none => .fault .boundsFault
              | some om' => .ok { st with outputs := om', budget := b3 }
            else
              let newValOpt :=
                if isAtomic then
                  match st.states.readAt tn offNat with
                  | some oldV => M.binop .add oldV v
                  | none => none
                else some v
              match newValOpt with
              | none => .fault .domainFault
              | some nv =>
                if !M.isFinite nv then .fault .domainFault
                else
                  match st.states.writeAt tn offNat nv with
                  | none => .fault .boundsFault
                  | some sm' => .ok { st with states := sm', budget := b3 }
        | .ok _ => .fault .domainFault
      | .ok _ => .fault .domainFault
    | .ifStmt cond _ tBody eBody =>
      match evalAlgKExpr M st1 cond with
      | .fault k => .fault k
      | .ok (.vB cv, b2) =>
        let stC := { st1 with budget := b2 }
        match (if cv then evalAlgKStmts M stC tBody else evalAlgKStmts M stC eBody) with
        | .fault k => .fault k
        | .ok st2 => .ok { st2 with env := st.env }
      | .ok _ => .fault .domainFault
    | .loop iv _ endE _ body _ _ _ _ _ =>
      match evalAlgKExpr M st1 endE with
      | .fault k => .fault k
      | .ok (.vI boundI, b2) =>
        evalAlgKForIter M { st1 with budget := b2 } iv body 0 boundI.toNat
      | .ok _ => .fault .domainFault
    | _ => .fault .domainFault
termination_by (sizeOf s, 0)

def evalAlgKForIter {V : Type} (M : ArithModel V) (st : AlgKIRState V)
    (iv : String) (body : List KStmt) (i : Nat) : Nat → ExecResult (AlgKIRState V)
  | 0 => .ok st
  | rem + 1 =>
    match st.budget.tickStep with
    | .fault k => .fault k
    | .ok b1 =>
      let stIn := { st with env := (iv, .vI (Int.ofNat i)) :: st.env, budget := b1 }
      match evalAlgKStmts M stIn body with
      | .fault k => .fault k
      | .ok stAfter =>
        let stRestored := { stAfter with env := st.env }
        evalAlgKForIter M stRestored iv body (i + 1) rem
termination_by rem => (sizeOf body, rem + 1)

def evalAlgKStmts {V : Type} (M : ArithModel V) (st : AlgKIRState V) :
    List KStmt → ExecResult (AlgKIRState V)
  | [] => .ok st
  | s :: rest =>
    match evalAlgKStmt M st s with
    | .fault k => .fault k
    | .ok st1 => evalAlgKStmts M st1 rest
termination_by ss => (sizeOf ss, 0)
end

/-- Top-level executable Algorithmic KernelIR semantics returning `(states, outputs, budget)`. -/
def evalAlgKIR {V : Type} (M : ArithModel V) (layout : VMLayout) (kir : KProgram)
    (env : AlgInitEnv V) : ExecResult (TensorMem V × TensorMem V × Budget) :=
  match evalAlgKStmts M (env.toAlgKIRState layout) kir.body with
  | .fault k => .fault k
  | .ok st'  => .ok (st'.states, st'.outputs, st'.budget)

end Bean.Verified
