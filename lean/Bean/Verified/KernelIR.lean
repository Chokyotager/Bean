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
  | letExpr    (dtype : DType) (binds : List (String × DType × KExpr)) (res : KExpr)
  | loadGmem   (tensor : String) (offsetU64 : KExpr) (dtype : DType) (vecWidth laneIdx : Nat)
  | loadGmemRaw (tensor : String) (offsetExpr : KExpr) (rawMode : String) (dtype : DType) (useI32Off : Bool)
  | loadSmem   (bufName : String) (slot : Option KExpr) (idx : KExpr)
               (swz : Option KSwizzle) (widthBytes : Nat) (dtype : DType := .f32)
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
  | .letExpr d1 bs1 r1, .letExpr d2 bs2 r2 => d1 == d2 && kExprBindsEq bs1 bs2 && kExprEq r1 r2
  | .loadGmem t1 o1 d1 w1 l1, .loadGmem t2 o2 d2 w2 l2 =>
    t1 == t2 && d1 == d2 && w1 == w2 && l1 == l2 && kExprEq o1 o2
  | .loadGmemRaw t1 o1 rm1 d1 i32_1, .loadGmemRaw t2 o2 rm2 d2 i32_2 =>
    t1 == t2 && rm1 == rm2 && d1 == d2 && i32_1 == i32_2 && kExprEq o1 o2
  | .loadSmem b1 none i1 sw1 wb1 dt1, .loadSmem b2 none i2 sw2 wb2 dt2 =>
    b1 == b2 && sw1 == sw2 && wb1 == wb2 && dt1 == dt2 && kExprEq i1 i2
  | .loadSmem b1 (some s1) i1 sw1 wb1 dt1, .loadSmem b2 (some s2) i2 sw2 wb2 dt2 =>
    b1 == b2 && sw1 == sw2 && wb1 == wb2 && dt1 == dt2 && kExprEq s1 s2 && kExprEq i1 i2
  | .rand o1 sd1 sm1 sp1 none, .rand o2 sd2 sm2 sp2 none =>
    o1 == o2 && kExprEq sd1 sd2 && kExprEq sm1 sm2 && kExprEq sp1 sp2
  | .rand o1 sd1 sm1 sp1 (some bd1), .rand o2 sd2 sm2 sp2 (some bd2) =>
    o1 == o2 && kExprEq sd1 sd2 && kExprEq sm1 sm2 && kExprEq sp1 sp2 && kExprEq bd1 bd2
  | .safeIdx o1 e1 b1, .safeIdx o2 e2 b2 =>
    o1 == o2 && kExprEq e1 e2 && kExprEq b1 b2
  | .popOp o1 t1 l1 none, .popOp o2 t2 l2 none =>
    o1 == o2 && t1 == t2 && kExprEq l1 l2
  | .popOp o1 t1 l1 (some a1), .popOp o2 t2 l2 (some a2) =>
    o1 == o2 && t1 == t2 && kExprEq l1 l2 && kExprEq a1 a2
  | .oracleCall o1 t1 b1 v1 d1, .oracleCall o2 t2 b2 v2 d2 =>
    o1 == o2 && t1 == t2 && d1 == d2 && kExprEq b1 b2 && kExprEq v1 v2
  | _, _ => false

def kExprListEq : List KExpr → List KExpr → Bool
  | [], [] => true
  | x :: xs, y :: ys => kExprEq x y && kExprListEq xs ys
  | _, _ => false

def kExprBindsEq : List (String × DType × KExpr) → List (String × DType × KExpr) → Bool
  | [], [] => true
  | (n1, d1, e1) :: r1, (n2, d2, e2) :: r2 =>
    n1 == n2 && d1 == d2 && kExprEq e1 e2 && kExprBindsEq r1 r2
  | _, _ => false
end

instance : BEq KExpr := ⟨kExprEq⟩

inductive KStmt where
  | declScalar    (name : String) (dtype : DType) (init : Option KExpr)
  | declPtr       (name : String) (baseTensor : String) (offsetU64 : KExpr)
                  (dtype : DType) (isConst : Bool := true)
  | declArray     (name : String) (dtype : DType) (dims : List Nat) (initVal : Option KExpr)
  | declSmem      (name : String) (dtype : DType) (elemsPerStage stages : Nat)
                  (swz : Option KSwizzle) (dynamic : Bool) (aliasOffsetZero : Bool := false)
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
  | storeGmemPtr  (ptrName : String) (offsetI32 val : KExpr) (dtype : DType)
                  (isAtomic : Bool) (vecWidth : Nat) (own : Option KOutputOwnership)
  | storeSmem     (bufName : String) (slot : Option KExpr) (idx val : KExpr)
                  (swz : Option KSwizzle) (coopThreads coopElems : Nat)
                  (dtype : DType := .f32)
  | asyncCopyG2S  (bufName : String) (slot : Option KExpr) (row vecCol : KExpr)
                  (gmemTensor : String) (gmemOff rowValid colBase colBound : KExpr)
                  (dtype : DType) (rowStrideElems swzMask : Nat)
                  (alignedGuard : Option String) (coopThreads coopElems : Nat)
                  (unpredicated : Bool := false) (useI32Off : Bool := false)
                  (colPredicated : Bool := false)
  | asyncCommit
  | asyncWait     (waitGroups : Nat)
  | ctaBarrier
  | monoidInit    (monoid : KMonoid) (stateVars : List KExpr)
  | monoidCombine (monoid : KMonoid) (dstVars srcVars : List KExpr) (fastMath : Bool)
  | warpReduce    (monoid : KMonoid) (stateVars : List KExpr)
                  (activeMask : Nat) (fastMath : Bool) (warpSize : Nat)
                  (subwarpWidth : Nat := 0)
  | blockReduce   (monoid : KMonoid) (stateVars : List KExpr)
                  (smemBuf : String) (blkSize : Nat) (reduceMode : String)
                  (fastMath : Bool) (warpSize : Nat)
  | vecLoadPack   (tensor : String) (baseOff vecIdx : KExpr) (vecWidth : Nat)
                  (dstVars : List String) (dtype : DType := .f32)
  | vecStorePack  (tensor : String) (baseOff vecIdx : KExpr) (vecWidth : Nat) (vals : List KExpr)
                  (own : Option KOutputOwnership) (dtype : DType := .f32) (useI32Off : Bool := false)
  | avx2DotAccum  (acc : KExpr) (lhsTensor : String) (lhsOff : KExpr)
                  (rhsTensor : String) (rhsOff : KExpr) (kLen : KExpr) (simdWidth : Nat)
                  (lhsDtype rhsDtype : DType)
  | tcMmaTile     (accVars : List String) (smemA smemB : String) (dtype : DType)
                  (bk : Nat) (warpMOff warpNOff : KExpr) (warpSize : Nat)
  | tcMmaGrid     (accArray smemA smemB : String) (dtype smemDtype : DType)
                  (bm bn bk wmTiles wnTiles : Nat) (warpMOff warpNOff : KExpr)
                  (slotA slotB : Option KExpr) (mmaM mmaN mmaK swzMaskA swzMaskB : Nat)
                  (useLdmatrix : Bool) (fragReuse : String) (unrollK warpSize warpsM warpsN : Nat)
                  (regAArray : String := "") (transB : Bool := false) (dtypeB : Option DType := none)
                  (useLdmatrixX4PingPong : Bool := false) (regAFromF32Acc : String := "")
                  (extraB : List (String × String × Nat × Bool × Option DType) := [])
  deriving Repr

structure KAssumeClause where
  dim   : String
  op    : String
  value : Nat
  deriving DecidableEq, Repr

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
  gridXExpr        : String := "1"
  gridYExpr        : String := "1"
  gridZExpr        : String := "1"
  deriving DecidableEq, Repr

/-- Executable KernelIR module — NO `output_ast_exprs` and NO self-attesting safety flags! -/
structure KProgram where
  name        : String
  inputs      : List ParamSpec
  states      : List ParamSpec
  outputs     : List ParamSpec
  dimArgs     : List String
  launch      : KLaunch
  body        : List KStmt
  assumptions : List KAssumeClause := []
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

def KProgram.tensorDType (p : KProgram) (nm : String) : Option DType :=
  match p.outputs.find? (fun d => d.name == nm) with
  | some d => some d.dtype
  | none =>
    match p.states.find? (fun d => d.name == nm) with
    | some d => some d.dtype
    | none =>
      match p.inputs.find? (fun d => d.name == nm) with
      | some d => some d.dtype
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
  | .asyncCommit => [.ctaBarrier]
  | .asyncWait _ => [.ctaBarrier]
  | .warpReduce _ _ mask _ _ _ => [.warpShuffle mask]
  | .blockReduce _ _ _ _ mode _ ws =>
    let wmask := expectedWaveMask ws
    if mode == "warp_shfl" then
      [.warpShuffle wmask, .ctaBarrier, .enterGuard .laneVarying, .exitGuard, .ctaBarrier, .ctaBarrier]
    else
      [.ctaBarrier, .ctaBarrier, .ctaBarrier]
  | .tcMmaTile _ _ _ _ _ _ _ ws =>
    [.warpShuffle (expectedWaveMask ws)]
  | .tcMmaGrid _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ws _ _ _ _ _ _ _ _ =>
    [.warpShuffle (expectedWaveMask ws)]
  | _ => []

def deriveSyncStmts : List KStmt → List Bean.SyncOp
  | [] => []
  | s :: rest => deriveSyncStmt s ++ deriveSyncStmts rest
end

def deriveSyncFromKIR (kir : KProgram) : List Bean.SyncOp :=
  deriveSyncStmts kir.body

/-- 3-level transitive divergence lattice (direct inductive for zero-overhead kernel reduction):
    `unif` < `cta` (warp-uniform, CTA-varying) < `warp` (lane-varying within a warp). -/
inductive DivLv where
  | unif
  | cta
  | warp
  deriving DecidableEq, Repr

def DivLv.join : DivLv → DivLv → DivLv
  | .warp, _ | _, .warp => .warp
  | .cta, _  | _, .cta  => .cta
  | .unif, .unif        => .unif

/-- Pure kernel-reducible `(u64)` prefix stripper (zero `@[extern]` calls). -/
def stripU64PrefixK (s : String) : String :=
  match s.toList with
  | '(' :: 'u' :: '6' :: '4' :: ')' :: rest => String.ofList rest
  | _ => s

private def addUniqueStrK (nm : String) (xs : List String) : List String :=
  if xs.contains nm then xs else nm :: xs

private def mergeStrsK (dst src : List String) : List String :=
  src.foldl (fun acc x => addUniqueStrK x acc) dst

private def removeStrK (nm : String) (xs : List String) : List String :=
  if xs.contains nm then xs.filter (· != nm) else xs

private def isWarpUniformDivisorK (ws : Nat) (d : Int) : Bool :=
  if ws == 32 then d == 32 || d == 64 || (d > 0 && d % 32 == 0)
  else if ws == 64 then d == 64 || (d > 0 && d % 64 == 0)
  else ws > 0 && d >= Int.ofNat ws && d % Int.ofNat ws == 0

private def isWarpUniformShiftK (ws : Nat) (sh : Int) : Bool :=
  if ws == 32 then sh >= 5
  else if ws == 64 then sh >= 6
  else if ws == 16 then sh >= 4
  else if ws == 8 then sh >= 3
  else if ws == 4 then sh >= 2
  else if ws == 2 then sh >= 1
  else false

private def isTidAliasKExpr (tidAliases : List String) : KExpr → Bool
  | .var nm => tidAliases.contains nm || tidAliases.contains (stripU64PrefixK nm)
  | .unop "i32" (.var nm) _ => tidAliases.contains nm || tidAliases.contains (stripU64PrefixK nm)
  | _ => false

/-- Recognize warp-uniform linear thread-ID quotients (`tid / ws`, `tid >> log2(ws)`,
    `threadIdx.x / ws`, `threadIdx.x >> log2(ws)`, or multiples thereof): all lanes
    in a warp agree on the quotient, so it is CTA-divergent (`.cta`) but NOT warp-divergent (`.warp`). -/
def isWarpUniformQuotientK (ws : Nat) (tidAliases : List String) : KExpr → Bool
  | .binop "/" lhs (.litI d) _ | .binop "floordiv" lhs (.litI d) _ =>
    isTidAliasKExpr tidAliases lhs && isWarpUniformDivisorK ws d
  | .binop ">>" lhs (.litI sh) _ | .binop "shr" lhs (.litI sh) _ =>
    isTidAliasKExpr tidAliases lhs && isWarpUniformShiftK ws sh
  | _ => false

private def lookupDivVarK (warpDiv ctaOnly : List String) (nm : String) : DivLv :=
  if warpDiv.contains nm then .warp
  else if ctaOnly.contains nm then .cta
  else
    let clean := stripU64PrefixK nm
    if clean == nm then .unif
    else if warpDiv.contains clean then .warp
    else if ctaOnly.contains clean then .cta
    else .unif

/-- Single-pass 3-level transitive divergence lattice on `KExpr`.
    Short-circuits immediately at `.warp` and fails closed (`.warp`) on fuel exhaustion. -/
def kExprDivLevelD (ws : Nat) (tidAliases : List String) :
    Nat → List String → List String → KExpr → DivLv
  | 0, _, _, _ => .warp
  | d + 1, warpDiv, ctaOnly, e =>
    match e with
    | .litF _ | .litI _ | .litB _ => .unif
    | .var nm => lookupDivVarK warpDiv ctaOnly nm
    | .arrayRef arr ixs =>
      if warpDiv.contains arr then .warp
      else
        let baseLv := if ctaOnly.contains arr then DivLv.cta else .unif
        ixs.foldl (fun lv ix =>
          match lv with
          | .warp => .warp
          | _ => lv.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly ix)) baseLv
    | .unop _ a _ => kExprDivLevelD ws tidAliases d warpDiv ctaOnly a
    | .binop op l r _ =>
      if (op == "/" || op == "floordiv" || op == ">>" || op == "shr") &&
         isWarpUniformQuotientK ws tidAliases e then .cta
      else
        match kExprDivLevelD ws tidAliases d warpDiv ctaOnly l with
        | .warp => .warp
        | ll => ll.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly r)
    | .fma a b c _ =>
      match kExprDivLevelD ws tidAliases d warpDiv ctaOnly a with
      | .warp => .warp
      | la =>
        match la.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly b) with
        | .warp => .warp
        | lb => lb.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly c)
    | .select c t f =>
      match kExprDivLevelD ws tidAliases d warpDiv ctaOnly c with
      | .warp => .warp
      | lc =>
        match lc.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly t) with
        | .warp => .warp
        | lt => lt.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly f)
    | .letExpr _ bs res =>
      let (w', c') := bs.foldl (fun (w, c) b =>
        match kExprDivLevelD ws tidAliases d w c b.2.2 with
        | .warp => (addUniqueStrK b.1 w, c)
        | .cta  => (w, addUniqueStrK b.1 c)
        | .unif => (w, c)) (warpDiv, ctaOnly)
      kExprDivLevelD ws tidAliases d w' c' res
    | .loadGmem tn off _ _ _ | .loadGmemRaw tn off _ _ _ =>
      if warpDiv.contains tn then .warp
      else
        let baseLv := if ctaOnly.contains tn then DivLv.cta else .unif
        baseLv.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly off)
    | .loadSmem buf sl ix _ _ _ =>
      if warpDiv.contains buf then .warp
      else
        let b0 := if ctaOnly.contains buf then DivLv.cta else .unif
        let b1 := match sl with
          | some s => b0.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly s)
          | none => b0
        match b1 with
        | .warp => .warp
        | _ => b1.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly ix)
    | .rand _ sd sm sp bd =>
      match kExprDivLevelD ws tidAliases d warpDiv ctaOnly sd with
      | .warp => .warp
      | l1 =>
        match l1.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly sm) with
        | .warp => .warp
        | l2 =>
          match l2.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly sp) with
          | .warp => .warp
          | l3 => match bd with
            | some b => l3.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly b)
            | none => l3
    | .safeIdx _ a b =>
      match kExprDivLevelD ws tidAliases d warpDiv ctaOnly a with
      | .warp => .warp
      | la => la.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly b)
    | .popOp _ tn ln ag =>
      if warpDiv.contains tn then .warp
      else
        let b0 := if ctaOnly.contains tn then DivLv.cta else .unif
        match b0.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly ln) with
        | .warp => .warp
        | b1 => match ag with
          | some a => b1.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly a)
          | none => b1
    | .oracleCall _ tn bo vl _ =>
      if warpDiv.contains tn then .warp
      else
        let b0 := if ctaOnly.contains tn then DivLv.cta else .unif
        match b0.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly bo) with
        | .warp => .warp
        | b1 => b1.join (kExprDivLevelD ws tidAliases d warpDiv ctaOnly vl)

/-- Enforce uniform warp participation for full-mask collectives (`shfl_sync_full` and
    full-mask `KWarpReduce`): REJECTS any `shfl_sync_full` inside a `KSelect` branch,
    short-circuit `&&`/`||` RHS, or lane-varying `KIf`! -/
def kExprUniformCollectivesD : Nat → Bool → KExpr → Bool
  | 0, _, _ => false
  | d + 1, inDiv, e =>
    match e with
    | .litF _ | .litI _ | .litB _ | .var _ => true
    | .arrayRef _ ixs => ixs.all (kExprUniformCollectivesD d inDiv)
    | .unop _ a _ => kExprUniformCollectivesD d inDiv a
    | .binop op l r _ =>
      if op == "shfl_sync_full" then
        (!inDiv) && kExprUniformCollectivesD d false l && kExprUniformCollectivesD d false r
      else if op == "&&" || op == "||" then
        kExprUniformCollectivesD d inDiv l && kExprUniformCollectivesD d true r
      else
        kExprUniformCollectivesD d inDiv l && kExprUniformCollectivesD d inDiv r
    | .fma a b c _ =>
      kExprUniformCollectivesD d inDiv a && kExprUniformCollectivesD d inDiv b && kExprUniformCollectivesD d inDiv c
    | .select c t f =>
      -- Condition `c` runs in `inDiv`; BOTH ternary arms `t` and `f` are conditionally evaluated!
      kExprUniformCollectivesD d inDiv c &&
      kExprUniformCollectivesD d true t &&
      kExprUniformCollectivesD d true f
    | .letExpr _ bs res =>
      bs.all (fun b => kExprUniformCollectivesD d inDiv b.2.2) && kExprUniformCollectivesD d inDiv res
    | .loadGmem _ off _ _ _ | .loadGmemRaw _ off _ _ _ => kExprUniformCollectivesD d inDiv off
    | .loadSmem _ sl ix _ _ _ =>
      (match sl with | some s => kExprUniformCollectivesD d inDiv s | none => true) &&
      kExprUniformCollectivesD d inDiv ix
    | .rand _ sd sm sp bd =>
      kExprUniformCollectivesD d inDiv sd && kExprUniformCollectivesD d inDiv sm &&
      kExprUniformCollectivesD d inDiv sp &&
      (match bd with | some b => kExprUniformCollectivesD d inDiv b | none => true)
    | .safeIdx _ a b => kExprUniformCollectivesD d inDiv a && kExprUniformCollectivesD d inDiv b
    | .popOp _ _ ln ag =>
      kExprUniformCollectivesD d inDiv ln &&
      (match ag with | some a => kExprUniformCollectivesD d inDiv a | none => true)
    | .oracleCall _ _ bo vl _ => kExprUniformCollectivesD d inDiv bo && kExprUniformCollectivesD d inDiv vl

def kExprUniformCollectives (inDiv : Bool) (e : KExpr) : Bool :=
  kExprUniformCollectivesD 64 inDiv e

/-- Block-scoped state for fast transitive warp- and CTA-level divergence dataflow analysis on `KernelIR`.
    `warpDiv` holds lane-varying names (implicitly CTA-varying); `ctaOnly` holds warp-uniform CTA-varying
    names (`wid`, `_wseg_hi`, ...). `locals` tracks block-local declarations so dead temporaries are
    dropped on block exit while mutations (`assign`, `storeSmem`, `monoidCombine`) to outer variables
    are recorded in `mutW` / `mutC` and joined cleanly across branches and loop back-edges. -/
structure KDivState where
  warpDiv     : List String
  ctaOnly     : List String
  tidAliases  : List String
  locals      : List String := []
  mutW        : List String := []
  mutC        : List String := []
  inWarpDiv   : Bool := false
  inCtaDiv    : Bool := false
  hasEarlyRet : Bool := false
  ok          : Bool := true
  deriving Repr

def initKDivState : KDivState :=
  { warpDiv    := ["threadIdx.x", "threadIdx.y", "threadIdx.z", "tid", "lane", "mt", "mg"]
    ctaOnly    := ["wid", "warp_id", "warp_m", "warp_n"]
    tidAliases := ["threadIdx.x", "tid"] }

private def kRecordMut (st : KDivState) (nm : String) (lv : DivLv) : KDivState :=
  match lv with
  | .warp =>
    let w' := addUniqueStrK nm st.warpDiv
    let mw' := if st.locals.contains nm then st.mutW else addUniqueStrK nm st.mutW
    { st with warpDiv := w', mutW := mw' }
  | .cta =>
    if st.warpDiv.contains nm then st
    else
      let c' := addUniqueStrK nm st.ctaOnly
      let mc' := if st.locals.contains nm then st.mutC else addUniqueStrK nm st.mutC
      { st with ctaOnly := c', mutC := mc' }
  | .unif => st

private def kRecordDecl (st : KDivState) (nm : String) (lv : DivLv) (isTidA : Bool) : KDivState :=
  let ta' := if isTidA then addUniqueStrK nm st.tidAliases else removeStrK nm st.tidAliases
  let loc' := nm :: st.locals
  match lv with
  | .warp => { st with warpDiv := addUniqueStrK nm st.warpDiv, locals := loc', tidAliases := ta' }
  | .cta  => { st with ctaOnly := addUniqueStrK nm st.ctaOnly, locals := loc', tidAliases := ta' }
  | .unif => { st with locals := loc', tidAliases := ta' }

private def kApplyOuterMuts (st : KDivState) (mW mC : List String) : KDivState :=
  let st1 := mW.foldl (fun acc nm => kRecordMut acc nm .warp) st
  mC.foldl (fun acc nm => kRecordMut acc nm .cta) st1

private def kCurDivLv (st : KDivState) : DivLv :=
  if st.inWarpDiv then .warp else if st.inCtaDiv then .cta else .unif

private def kAlreadyTopMut (st : KDivState) (nm : String) : Bool :=
  st.warpDiv.contains nm && (st.locals.contains nm || st.mutW.contains nm)

private def kTaintAssign (ws : Nat) (st : KDivState) (lhs rhs : KExpr) : KDivState :=
  match lhs with
  | .var nm =>
    let clean := stripU64PrefixK nm
    if kAlreadyTopMut st clean && !st.tidAliases.contains clean then st
    else
      let baseLv := kCurDivLv st
      let rhsLv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly rhs)
      let isTidA := (!st.inWarpDiv) && (!st.inCtaDiv) && isTidAliasKExpr st.tidAliases rhs
      let st1 := kRecordMut st clean rhsLv
      { st1 with tidAliases := if isTidA then addUniqueStrK clean st1.tidAliases else removeStrK clean st1.tidAliases }
  | .arrayRef arr idxs =>
    if kAlreadyTopMut st arr then st
    else
      let baseLv := kCurDivLv st
      let rhsLv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly rhs)
      let lv : DivLv := match rhsLv with
        | .warp => .warp
        | _ => idxs.foldl (fun acc ix =>
            match acc with
            | .warp => .warp
            | _ => acc.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly ix)) rhsLv
      kRecordMut st arr lv
  | _ => st

def kStmtDivCheckD (ws : Nat) (rec : KDivState → List KStmt → KDivState)
    (st : KDivState) (stmt : KStmt) : KDivState :=
  if !st.ok then st
  else
    match stmt with
    | .declScalar nm _ (some e) =>
      let eOk := kExprUniformCollectives st.inWarpDiv e
      let clean := stripU64PrefixK nm
      let baseLv := kCurDivLv st
      let lv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly e)
      let isTidA := (!st.inWarpDiv) && (!st.inCtaDiv) && isTidAliasKExpr st.tidAliases e
      let st1 := kRecordDecl st clean lv isTidA
      { st1 with ok := st.ok && eOk }
    | .declScalar nm _ none =>
      kRecordDecl st (stripU64PrefixK nm) (kCurDivLv st) false
    | .declPtr nm base off _ _ =>
      let eOk := kExprUniformCollectives st.inWarpDiv off
      let baseLv : DivLv :=
        if st.inWarpDiv || st.warpDiv.contains base then .warp
        else if st.inCtaDiv || st.ctaOnly.contains base then .cta
        else .unif
      let lv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly off)
      let st1 := kRecordDecl st nm lv false
      { st1 with ok := st.ok && eOk }
    | .declArray nm _ _ (some e) =>
      let eOk := kExprUniformCollectives st.inWarpDiv e
      let baseLv := kCurDivLv st
      let lv : DivLv := match baseLv with
        | .warp => .warp
        | _ => baseLv.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly e)
      let st1 := kRecordDecl st nm lv false
      { st1 with ok := st.ok && eOk }
    | .declArray nm _ _ none =>
      kRecordDecl st nm (kCurDivLv st) false
    | .declSmem _ _ _ _ _ _ _ => st
    | .assign l r =>
      let eOk := kExprUniformCollectives st.inWarpDiv l && kExprUniformCollectives st.inWarpDiv r
      let st1 := kTaintAssign ws st l r
      { st1 with ok := st.ok && eOk }
    | .earlyReturn c u =>
      let eOk := kExprUniformCollectives st.inWarpDiv c
      let cLv := if st.inWarpDiv || (u == .laneVarying) then DivLv.warp
                 else kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly c
      let wDiv' := st.inWarpDiv || (u == .laneVarying) || (cLv == .warp)
      let cDiv' := st.inCtaDiv || wDiv' || (u == .warpUniform) || (cLv != .unif)
      { st with inWarpDiv := wDiv', inCtaDiv := cDiv', hasEarlyRet := true, ok := st.ok && eOk }
    | .ifStmt c u tb eb =>
      let condOk := kExprUniformCollectives st.inWarpDiv c
      let cLv := if st.inWarpDiv || (u == .laneVarying) then DivLv.warp
                 else kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly c
      let wDiv' := st.inWarpDiv || (u == .laneVarying) || (cLv == .warp)
      let cDiv' := st.inCtaDiv || wDiv' || (u == .warpUniform) || (cLv != .unif)
      let stIn : KDivState := {
        warpDiv     := st.warpDiv
        ctaOnly     := st.ctaOnly
        tidAliases  := st.tidAliases
        locals      := []
        mutW        := []
        mutC        := []
        inWarpDiv   := wDiv'
        inCtaDiv    := cDiv'
        hasEarlyRet := false
        ok          := st.ok && condOk }
      let stT := rec stIn tb
      if eb.isEmpty then
        let stOut := kApplyOuterMuts st stT.mutW stT.mutC
        { stOut with
          inWarpDiv   := st.inWarpDiv || (wDiv' && stT.hasEarlyRet)
          inCtaDiv    := st.inCtaDiv || (cDiv' && stT.hasEarlyRet)
          hasEarlyRet := st.hasEarlyRet || stT.hasEarlyRet
          ok          := stT.ok }
      else
        let stE := rec { stIn with ok := stT.ok } eb
        let anyRet := stT.hasEarlyRet || stE.hasEarlyRet
        let stOut := kApplyOuterMuts (kApplyOuterMuts st stT.mutW stT.mutC) stE.mutW stE.mutC
        { stOut with
          inWarpDiv   := st.inWarpDiv || (wDiv' && anyRet)
          inCtaDiv    := st.inCtaDiv || (cDiv' && anyRet)
          hasEarlyRet := st.hasEarlyRet || anyRet
          ok          := stE.ok }
    | .loop lvar s e stp body _ _ _ _ _ =>
      let hdrExprOk :=
        kExprUniformCollectives st.inWarpDiv s &&
        kExprUniformCollectives st.inWarpDiv e &&
        kExprUniformCollectives st.inWarpDiv stp
      let baseLv := kCurDivLv st
      let hdrLv : DivLv := match baseLv with
        | .warp => .warp
        | _ =>
          match baseLv.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly s) with
          | .warp => .warp
          | l1 =>
            match l1.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly e) with
            | .warp => .warp
            | l2 => l2.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly stp)
      let hdrW := hdrLv == .warp
      let hdrC := hdrLv != .unif
      let mkPass (w c : List String) (okIn : Bool) : KDivState := {
        warpDiv     := if hdrW then addUniqueStrK lvar w else w
        ctaOnly     := if !hdrW && hdrC then addUniqueStrK lvar c else c
        tidAliases  := removeStrK lvar st.tidAliases
        locals      := [lvar]
        mutW        := []
        mutC        := []
        inWarpDiv   := hdrW
        inCtaDiv    := hdrC
        hasEarlyRet := false
        ok          := okIn }
      let st1 := rec (mkPass st.warpDiv st.ctaOnly (st.ok && hdrExprOk)) body
      let w1 := mergeStrsK st.warpDiv st1.mutW
      let c1 := mergeStrsK st.ctaOnly st1.mutC
      let grew1 := w1.length != st.warpDiv.length || c1.length != st.ctaOnly.length
      let (w2, c2, ok2, mutW2, mutC2, grew2) :=
        if st1.ok && grew1 then
          let st2 := rec (mkPass w1 c1 true) body
          let wn := mergeStrsK w1 st2.mutW
          let cn := mergeStrsK c1 st2.mutC
          (wn, cn, st2.ok, mergeStrsK st1.mutW st2.mutW, mergeStrsK st1.mutC st2.mutC,
           wn.length != w1.length || cn.length != c1.length)
        else (w1, c1, st1.ok, st1.mutW, st1.mutC, false)
      let (ok3, mutW3, mutC3) :=
        if ok2 && grew2 then
          let st3 := rec (mkPass w2 c2 true) body
          (st3.ok, mergeStrsK mutW2 st3.mutW, mergeStrsK mutC2 st3.mutC)
        else (ok2, mutW2, mutC2)
      let stOut := kApplyOuterMuts st mutW3 mutC3
      { stOut with ok := ok3 }
    | .storeGmem _ off v _ _ _ _ | .storeGmemPtr _ off v _ _ _ _ =>
      { st with ok := st.ok && kExprUniformCollectives st.inWarpDiv off && kExprUniformCollectives st.inWarpDiv v }
    | .storeSmem buf sl ix v _ _ _ _ =>
      let eOk :=
        (match sl with | some s => kExprUniformCollectives st.inWarpDiv s | none => true) &&
        kExprUniformCollectives st.inWarpDiv ix && kExprUniformCollectives st.inWarpDiv v
      let st1 := if kAlreadyTopMut st buf then st else kRecordMut st buf (kCurDivLv st)
      { st1 with ok := st.ok && eOk }
    | .asyncCopyG2S buf sl r vc _ off rv cb cbd _ _ _ _ _ _ _ _ _ =>
      let eOk :=
        (match sl with | some s => kExprUniformCollectives st.inWarpDiv s | none => true) &&
        kExprUniformCollectives st.inWarpDiv r && kExprUniformCollectives st.inWarpDiv vc &&
        kExprUniformCollectives st.inWarpDiv off && kExprUniformCollectives st.inWarpDiv rv &&
        kExprUniformCollectives st.inWarpDiv cb && kExprUniformCollectives st.inWarpDiv cbd
      let st1 := if kAlreadyTopMut st buf then st else kRecordMut st buf (kCurDivLv st)
      { st1 with ok := st.ok && eOk }
    | .asyncCommit | .asyncWait _ | .ctaBarrier =>
      { st with ok := st.ok && !st.inCtaDiv }
    | .monoidInit _ sv =>
      { st with ok := st.ok && sv.all (kExprUniformCollectives st.inWarpDiv) }
    | .monoidCombine _ dv sv _ =>
      let eOk := dv.all (kExprUniformCollectives st.inWarpDiv) && sv.all (kExprUniformCollectives st.inWarpDiv)
      let baseLv := kCurDivLv st
      let srcLv : DivLv := match baseLv with
        | .warp => .warp
        | _ => sv.foldl (fun acc s =>
            match acc with
            | .warp => .warp
            | _ => acc.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly s)) baseLv
      let st1 := dv.foldl (fun acc d =>
        match d with
        | .var nm =>
          let clean := stripU64PrefixK nm
          let a1 := kRecordMut acc clean srcLv
          { a1 with tidAliases := removeStrK clean a1.tidAliases }
        | .arrayRef arr _ => kRecordMut acc arr srcLv
        | _ => acc) st
      { st1 with ok := st.ok && eOk }
    | .warpReduce _ sv activeMask _ rws _ =>
      let fullMask := activeMask == 0xFFFFFFFF || activeMask == expectedWaveMask rws || activeMask == expectedWaveMask ws
      { st with ok := st.ok && (!st.inWarpDiv || !fullMask) && sv.all (kExprUniformCollectives st.inWarpDiv) }
    | .blockReduce _ sv _ _ _ _ _ =>
      { st with ok := st.ok && !st.inCtaDiv && sv.all (kExprUniformCollectives st.inWarpDiv) }
    | .vecLoadPack tn bo vi _ dsts _ =>
      let eOk := kExprUniformCollectives st.inWarpDiv bo && kExprUniformCollectives st.inWarpDiv vi
      let baseLv : DivLv :=
        if st.inWarpDiv || st.warpDiv.contains tn then .warp
        else if st.inCtaDiv || st.ctaOnly.contains tn then .cta
        else .unif
      let lv : DivLv := match baseLv with
        | .warp => .warp
        | _ =>
          match baseLv.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly bo) with
          | .warp => .warp
          | l1 => l1.join (kExprDivLevelD ws st.tidAliases 32 st.warpDiv st.ctaOnly vi)
      let st1 := dsts.foldl (fun acc nm => kRecordDecl acc nm lv false) st
      { st1 with ok := st.ok && eOk }
    | .vecStorePack _ bo vi _ vals _ _ _ =>
      let eOk :=
        kExprUniformCollectives st.inWarpDiv bo && kExprUniformCollectives st.inWarpDiv vi &&
        vals.all (kExprUniformCollectives st.inWarpDiv)
      { st with ok := st.ok && eOk }
    | .avx2DotAccum acc _ lo _ ro kl _ _ _ =>
      let eOk :=
        kExprUniformCollectives st.inWarpDiv acc && kExprUniformCollectives st.inWarpDiv lo &&
        kExprUniformCollectives st.inWarpDiv ro && kExprUniformCollectives st.inWarpDiv kl
      { st with ok := st.ok && eOk }
    | .tcMmaTile _ _ _ _ _ wm wn _ =>
      let eOk :=
        (!st.inWarpDiv) &&
        kExprUniformCollectives st.inWarpDiv wm && kExprUniformCollectives st.inWarpDiv wn
      { st with ok := st.ok && eOk }
    | .tcMmaGrid _ _ _ _ _ _ _ _ _ _ wm wn sa sb _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
      let eOk :=
        (!st.inWarpDiv) &&
        kExprUniformCollectives st.inWarpDiv wm && kExprUniformCollectives st.inWarpDiv wn &&
        (match sa with | some s => kExprUniformCollectives st.inWarpDiv s | none => true) &&
        (match sb with | some s => kExprUniformCollectives st.inWarpDiv s | none => true)
      { st with ok := st.ok && eOk }

def kStmtsDivCheckD (ws : Nat) : Nat → KDivState → List KStmt → KDivState
  | 0, st, _ => { st with ok := false }
  | d + 1, st, stmts => stmts.foldl (kStmtDivCheckD ws (kStmtsDivCheckD ws d)) st

def checkUniformCollectivesKIR (kir : KProgram) : Bool :=
  match kir.launch.target with
  | .cpu => true
  | _    => (kStmtsDivCheckD kir.launch.warpSize 32 initKDivState kir.body).ok

def checkDeadlockFreeKIR (kir : KProgram) : Bool :=
  Bean.checkDeadlockFree (deriveSyncFromKIR kir) &&
  checkUniformCollectivesKIR kir

-- 3B. Precision-Tag Analyzer: walks EVERY executable `KExpr` and `KStmt`!
mutual
def derivePrecExpr : KExpr → List PrecisionTag
  | .litF _ | .litI _ | .litB _ | .var _ => []
  | .arrayRef _ idxs => derivePrecExprs idxs
  | .unop op arg ptag =>
    let own :=
      if ptag != .exact then [ptag]
      else if op == "exp2_fast" then [.fastExp]
      else if op == "f16" then [.castF16]
      else if op == "bf16" then [.castBF16]
      else if op == "f8e4m3" then [.castF8E4M3]
      else if op == "f8e5m2" then [.castF8E5M2]
      else if op == "i8" then [.castI8]
      else if op == "u8" then [.castU8]
      else if op == "e8m0_scale" then [.mxBlockScale]
      else if op == "unpack_i4_lo" || op == "unpack_i4_hi" then [.loadI4]
      else []
    own ++ derivePrecExpr arg
  | .binop op l r ptag =>
    let own :=
      if ptag != .exact then [ptag]
      else if op == "quant_f8e4m3" then [.castF8E4M3]
      else if op == "quant_f8e5m2" then [.castF8E5M2]
      else if op == "dequant" then [.dequantOp]
      else if op == "pack_i4x2" then [.storeI4]
      else []
    own ++ derivePrecExpr l ++ derivePrecExpr r
  | .fma a b c ptag =>
    let own := if ptag != .exact then [ptag] else []
    own ++ derivePrecExpr a ++ derivePrecExpr b ++ derivePrecExpr c
  | .select c t f => derivePrecExpr c ++ derivePrecExpr t ++ derivePrecExpr f
  | .letExpr _ binds res => derivePrecBinds binds ++ derivePrecExpr res
  | .loadGmem _ off dt _ _ =>
    let own := match dt with
      | .f16    => [.loadF16]
      | .bf16   => [.loadBF16]
      | .f8e4m3 => [.loadF8E4M3]
      | .f8e5m2 => [.loadF8E5M2]
      | .i8     => [.loadI8]
      | .u8     => [.loadU8]
      | .i4x2   => [.loadI4]
      | _       => []
    own ++ derivePrecExpr off
  | .loadGmemRaw _ off _ dt _ =>
    let own := match dt with
      | .f16    => [.loadF16]
      | .bf16   => [.loadBF16]
      | .f8e4m3 => [.loadF8E4M3]
      | .f8e5m2 => [.loadF8E5M2]
      | .i8     => [.loadI8]
      | .u8     => [.loadU8]
      | .i4x2   => [.loadI4]
      | _       => []
    own ++ derivePrecExpr off
  | .loadSmem _ slot idx _ _ _ =>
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

def derivePrecBinds : List (String × DType × KExpr) → List PrecisionTag
  | [] => []
  | (_, _, e) :: rest => derivePrecExpr e ++ derivePrecBinds rest
end

mutual
def derivePrecStmt : KStmt → List PrecisionTag
  | .declScalar _ _ (some init) => derivePrecExpr init
  | .declScalar _ _ none => []
  | .declPtr _ _ off _ _ => derivePrecExpr off
  | .declArray _ _ _ (some init) => derivePrecExpr init
  | .declArray _ _ _ none => []
  | .declSmem _ _ _ _ _ _ _ => []
  | .assign l r => derivePrecExpr l ++ derivePrecExpr r
  | .earlyReturn c _ => derivePrecExpr c
  | .ifStmt c _ tb eb => derivePrecExpr c ++ derivePrecStmts tb ++ derivePrecStmts eb
  | .loop _ st en sp body _ _ _ _ _ =>
    derivePrecExpr st ++ derivePrecExpr en ++ derivePrecExpr sp ++ derivePrecStmts body
  | .storeGmem _ off v dt isAt _ _
  | .storeGmemPtr _ off v dt isAt _ _ =>
    let dtTag := match dt with
      | .f16    => [.storeF16]
      | .bf16   => [.storeBF16]
      | .f8e4m3 => [.storeF8E4M3]
      | .f8e5m2 => [.storeF8E5M2]
      | .i8     => [.storeI8]
      | .u8     => [.storeU8]
      | .i4x2   => [.storeI4]
      | _       => []
    let atTag := if isAt then [.atomicF32Add] else []
    dtTag ++ atTag ++ derivePrecExpr off ++ derivePrecExpr v
  | .storeSmem _ slot idx v _ _ _ _ =>
    let sTags := match slot with | some se => derivePrecExpr se | none => []
    sTags ++ derivePrecExpr idx ++ derivePrecExpr v
  | .asyncCopyG2S _ slot row vc _ goff rv cb cbd dt _ _ _ _ _ _ _ _ =>
    let dtTag := match dt with
      | .f16    => [.loadF16]
      | .bf16   => [.loadBF16]
      | .f8e4m3 => [.loadF8E4M3]
      | .f8e5m2 => [.loadF8E5M2]
      | .i8     => [.loadI8]
      | .u8     => [.loadU8]
      | .i4x2   => [.loadI4]
      | _       => []
    let sTags := match slot with | some se => derivePrecExpr se | none => []
    dtTag ++ sTags ++ derivePrecExpr row ++ derivePrecExpr vc ++
      derivePrecExpr goff ++ derivePrecExpr rv ++ derivePrecExpr cb ++ derivePrecExpr cbd
  | .asyncCommit => []
  | .asyncWait _ => []
  | .ctaBarrier => []
  | .monoidInit _ sv => derivePrecExprs sv
  | .monoidCombine m dv sv fm =>
    let fmTag := if fm && m.components.any (· == .onlineLSE) then [.fastExp] else []
    fmTag ++ derivePrecExprs dv ++ derivePrecExprs sv
  | .warpReduce m sv _ fm _ _ =>
    let fmTag := if fm && m.components.any (· == .onlineLSE) then [.fastExp] else []
    fmTag ++ derivePrecExprs sv
  | .blockReduce m sv _ _ _ fm _ =>
    let fmTag := if fm && m.components.any (· == .onlineLSE) then [.fastExp] else []
    fmTag ++ derivePrecExprs sv
  | .vecLoadPack _ bo vi _ _ dt =>
    let dtTag := match dt with
      | .f16    => [.loadF16]
      | .bf16   => [.loadBF16]
      | .f8e4m3 => [.loadF8E4M3]
      | .f8e5m2 => [.loadF8E5M2]
      | .i8     => [.loadI8]
      | .u8     => [.loadU8]
      | .i4x2   => [.loadI4]
      | _       => []
    dtTag ++ derivePrecExpr bo ++ derivePrecExpr vi
  | .vecStorePack _ bo vi _ vals _ dt _ =>
    let dtTag := match dt with
      | .f16    => [.storeF16]
      | .bf16   => [.storeBF16]
      | .f8e4m3 => [.storeF8E4M3]
      | .f8e5m2 => [.storeF8E5M2]
      | .i8     => [.storeI8]
      | .u8     => [.storeU8]
      | .i4x2   => [.storeI4]
      | _       => []
    dtTag ++ derivePrecExpr bo ++ derivePrecExpr vi ++ derivePrecExprs vals
  | .avx2DotAccum acc _ lo _ ro kl _ ldt rdt =>
    let lTag := match ldt with
      | .f16 => [.dotMixedF16] | .bf16 => [.dotMixedBF16]
      | .f8e4m3 => [.loadF8E4M3] | .f8e5m2 => [.loadF8E5M2]
      | .i8 => [.loadI8] | .u8 => [.loadU8] | _ => []
    let rTag := match rdt with
      | .f16 => [.dotMixedF16] | .bf16 => [.dotMixedBF16]
      | .f8e4m3 => [.loadF8E4M3] | .f8e5m2 => [.loadF8E5M2]
      | .i8 => [.loadI8] | .u8 => [.loadU8] | _ => []
    lTag ++ rTag ++ derivePrecExpr acc ++ derivePrecExpr lo ++ derivePrecExpr ro ++ derivePrecExpr kl
  | .tcMmaTile _ _ _ dt _ wm wn _ =>
    let tcTag := match dt with | .f16 => [.tcMmaF16] | .bf16 => [.tcMmaBF16] | _ => []
    tcTag ++ derivePrecExpr wm ++ derivePrecExpr wn
  | .tcMmaGrid _ _ _ dt _ _ _ _ _ _ wm wn slA slB _ _ _ _ _ _ _ _ _ _ _ _ _ dtBOpt _ _ _ =>
    let dtTag (d : DType) : List PrecisionTag := match d with
      | .f16    => [.tcMmaF16]
      | .bf16   => [.tcMmaBF16]
      | .i8     => [.tcMmaI8]
      | .f8e4m3 => [.tcMmaF8E4M3]
      | .f8e5m2 => [.tcMmaF8E5M2]
      | _       => []
    let tcTag := dtTag dt ++ match dtBOpt with | some d2 => dtTag d2 | none => []
    let sATags := match slA with | some e => derivePrecExpr e | none => []
    let sBTags := match slB with | some e => derivePrecExpr e | none => []
    tcTag ++ derivePrecExpr wm ++ derivePrecExpr wn ++ sATags ++ sBTags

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

def collectSmemDeclStmtD (rec : List KStmt → List (String × Nat × Nat × Option KSwizzle)) :
    KStmt → List (String × Nat × Nat × Option KSwizzle)
  | .declSmem nm _ eps stg sw _ _ => [(nm, eps, stg, sw)]
  | .ifStmt _ _ tb eb => rec tb ++ rec eb
  | .loop _ _ _ _ body _ _ _ _ _ => rec body
  | _ => []

def collectSmemDeclsD : Nat → List KStmt → List (String × Nat × Nat × Option KSwizzle)
  | 0, _ => []
  | d + 1, stmts => stmts.foldl (fun acc s => acc ++ collectSmemDeclStmtD (collectSmemDeclsD d) s) []

def collectSmemDecls (stmts : List KStmt) : List (String × Nat × Nat × Option KSwizzle) :=
  collectSmemDeclsD 32 stmts

def checkSmemExprD (decls : List (String × Nat × Nat × Option KSwizzle)) : Nat → KExpr → Bool
  | 0, _ => false
  | d + 1, e =>
    match e with
    | .litF _ | .litI _ | .litB _ | .var _ => true
    | .arrayRef _ idxs => idxs.all (checkSmemExprD decls d)
    | .unop _ a _ => checkSmemExprD decls d a
    | .binop _ l r _ => checkSmemExprD decls d l && checkSmemExprD decls d r
    | .fma a b c _ => checkSmemExprD decls d a && checkSmemExprD decls d b && checkSmemExprD decls d c
    | .select c t f => checkSmemExprD decls d c && checkSmemExprD decls d t && checkSmemExprD decls d f
    | .letExpr _ binds res =>
      binds.all (fun b => checkSmemExprD decls d b.2.2) && checkSmemExprD decls d res
    | .loadGmem _ off _ _ _ => checkSmemExprD decls d off
    | .loadGmemRaw _ off _ _ _ => checkSmemExprD decls d off
    | .loadSmem buf slot idx sw wb _ =>
      let hasDecl := decls.any (fun dd => dd.1 == buf && dd.2.1 > 0 && dd.2.2.1 ≥ 1)
      let swOk := match sw with | none => true | some s => checkKSwizzleValid s
      let wbOk := wb == 4 || wb == 8 || wb == 16
      let slOk := match slot with | none => true | some se => checkSmemExprD decls d se
      hasDecl && swOk && wbOk && slOk && checkSmemExprD decls d idx
    | .rand _ sd sm sp bd =>
      let bdOk := match bd with | none => true | some b => checkSmemExprD decls d b
      checkSmemExprD decls d sd && checkSmemExprD decls d sm && checkSmemExprD decls d sp && bdOk
    | .safeIdx _ a b => checkSmemExprD decls d a && checkSmemExprD decls d b
    | .popOp _ _ l a =>
      let aOk := match a with | none => true | some ae => checkSmemExprD decls d ae
      checkSmemExprD decls d l && aOk
    | .oracleCall _ _ bo vl _ => checkSmemExprD decls d bo && checkSmemExprD decls d vl

def checkSmemExpr (decls : List (String × Nat × Nat × Option KSwizzle)) (e : KExpr) : Bool :=
  checkSmemExprD decls 64 e

def checkSmemStmtD (decls : List (String × Nat × Nat × Option KSwizzle))
    (rec : List KStmt → Bool) : KStmt → Bool
  | .declScalar _ _ (some e) => checkSmemExpr decls e
  | .declScalar _ _ none => true
  | .declPtr _ _ off _ _ => checkSmemExpr decls off
  | .declArray _ _ _ (some e) => checkSmemExpr decls e
  | .declArray _ _ _ none => true
  | .declSmem _ _ eps stg sw dyn alias0 =>
    eps > 0 && stg ≥ 1 && (!alias0 || dyn) && match sw with | none => true | some s => checkKSwizzleValid s
  | .assign l r => checkSmemExpr decls l && checkSmemExpr decls r
  | .earlyReturn c _ => checkSmemExpr decls c
  | .ifStmt c _ tb eb => checkSmemExpr decls c && rec tb && rec eb
  | .loop _ st en sp body _ _ _ _ _ =>
    checkSmemExpr decls st && checkSmemExpr decls en && checkSmemExpr decls sp && rec body
  | .storeGmem _ off v _ _ _ _ => checkSmemExpr decls off && checkSmemExpr decls v
  | .storeGmemPtr _ off v _ _ _ _ => checkSmemExpr decls off && checkSmemExpr decls v
  | .storeSmem buf slot idx v sw ct ce _ =>
    let hasDecl := decls.any (fun d => d.1 == buf && d.2.1 > 0 && d.2.2.1 ≥ 1)
    let swOk := match sw with | none => true | some s => checkKSwizzleValid s
    let coopOk := (ct == 0 && ce == 0) || (ct > 0 && ce > 0)
    let slOk := match slot with | none => true | some se => checkSmemExpr decls se
    hasDecl && swOk && coopOk && slOk && checkSmemExpr decls idx && checkSmemExpr decls v
  | .asyncCopyG2S buf slot row vc _ goff rv cb cbd dt stride swz _ ct ce _ _ _ =>
    let hasDecl := decls.any (fun d => d.1 == buf && d.2.1 > 0 && d.2.2.1 ≥ 1)
    let elems16 :=
      if dt == .f8e4m3 || dt == .f8e5m2 || dt == .i8 || dt == .u8 || dt == .i4x2 then 16
      else if dt == .f16 || dt == .bf16 then 8
      else 4
    let strideOk := stride > 0 && stride % elems16 == 0 && swz < stride / elems16
    let coopOk := (ct == 0 && ce == 0) || (ct > 0 && ce > 0)
    let slOk := match slot with | none => true | some se => checkSmemExpr decls se
    hasDecl && strideOk && coopOk && slOk &&
      checkSmemExpr decls row && checkSmemExpr decls vc &&
      checkSmemExpr decls goff && checkSmemExpr decls rv &&
      checkSmemExpr decls cb && checkSmemExpr decls cbd
  | .asyncCommit => true
  | .asyncWait _ => true
  | .ctaBarrier => true
  | .monoidInit _ sv => sv.all (checkSmemExpr decls)
  | .monoidCombine _ dv sv _ => dv.all (checkSmemExpr decls) && sv.all (checkSmemExpr decls)
  | .warpReduce _ sv _ _ _ _ => sv.all (checkSmemExpr decls)
  | .blockReduce _ sv buf blk _ _ _ =>
    let hasDecl := decls.any (fun d => d.1 == buf && d.2.1 > 0 && d.2.2.1 ≥ 1)
    hasDecl && blk > 0 && sv.all (checkSmemExpr decls)
  | .vecLoadPack _ bo vi _ _ _ => checkSmemExpr decls bo && checkSmemExpr decls vi
  | .vecStorePack _ bo vi _ vals _ _ _ => checkSmemExpr decls bo && checkSmemExpr decls vi && vals.all (checkSmemExpr decls)
  | .avx2DotAccum acc _ lo _ ro kl _ _ _ =>
    checkSmemExpr decls acc && checkSmemExpr decls lo && checkSmemExpr decls ro && checkSmemExpr decls kl
  | .tcMmaTile _ sA sB _ bk wm wn _ =>
    let okA := decls.any (fun d => d.1 == sA && d.2.1 > 0 && d.2.2.1 ≥ 1)
    let okB := decls.any (fun d => d.1 == sB && d.2.1 > 0 && d.2.2.1 ≥ 1)
    okA && okB && bk > 0 && bk % 16 == 0 && checkSmemExpr decls wm && checkSmemExpr decls wn
  | .tcMmaGrid _ sA sB dt _ bm bn bk _ _ wm wn slA slB _ _ mK swzA swzB _ _ _ _ _ _ regA transB _ _ regAF32 extraB =>
    let hasRegA := !regA.isEmpty || !regAF32.isEmpty
    let okA := if hasRegA then true
      else decls.any (fun d => d.1 == sA && d.2.1 ≥ bm * bk && d.2.2.1 ≥ 1)
    let is1B := dt == .i8 || dt == .f8e4m3 || dt == .f8e5m2
    let chunkElems := if is1B then 16 else 8
    let checkOneB (bufB : String) (swzBi : Nat) (trBi : Bool) : Bool :=
      let bMinE := if trBi then bk * bn else bn * bk
      let bLim := if trBi then bn / chunkElems else bk / chunkElems
      decls.any (fun d => d.1 == bufB && d.2.1 ≥ bMinE && d.2.2.1 ≥ 1) && (swzBi < bLim)
    let okB := checkOneB sB swzB transB && extraB.all (fun ex => checkOneB ex.2.1 ex.2.2.1 ex.2.2.2.1)
    let swzAOk := if hasRegA then swzA == 0 else swzA < bk / chunkElems
    let slAOk := match slA with | none => true | some e => checkSmemExpr decls e
    let slBOk := match slB with | none => true | some e => checkSmemExpr decls e
    okA && okB && bk > 0 && mK > 0 && bk % mK == 0 &&
      swzAOk &&
      slAOk && slBOk && checkSmemExpr decls wm && checkSmemExpr decls wn

def checkSmemStmtsD (decls : List (String × Nat × Nat × Option KSwizzle)) : Nat → List KStmt → Bool
  | 0, _ => false
  | d + 1, stmts => stmts.all (checkSmemStmtD decls (checkSmemStmtsD decls d))

def checkSmemStmts (decls : List (String × Nat × Nat × Option KSwizzle)) (stmts : List KStmt) : Bool :=
  checkSmemStmtsD decls 32 stmts

/-- Compute exact dynamic shared-memory byte footprint from top-level `KDeclSmem`s,
    matching both legacy `f32` (`4 * elems * stages`) and 16-byte aligned low-precision slabs. -/
def smemDTypeBytes : DType → Nat
  | .f16 | .bf16 => 2
  | .f8e4m3 | .f8e5m2 | .i8 | .u8 | .i4x2 => 1
  | _ => 4

def isSubWordDType : DType → Bool
  | .f16 | .bf16 | .f8e4m3 | .f8e5m2 | .i8 | .u8 | .i4x2 => true
  | _ => false

def computeDynSmemBytesKIR (stmts : List KStmt) : Nat :=
  let dynDecls := stmts.filterMap fun s =>
    match s with
    | .declSmem _ dt eps stg _ true alias0 => some (dt, eps, stg, alias0)
    | _ => none
  if dynDecls.isEmpty then 0
  else
    let usesTyped := dynDecls.any fun (dt, _, _, _) => isSubWordDType dt
    if !usesTyped then
      let seqF := dynDecls.foldl (fun acc (_, eps, stg, a0) => if a0 then acc else acc + eps * stg) 0
      let ovF  := dynDecls.foldl (fun acc (_, eps, stg, a0) => if a0 then max acc (eps * stg) else acc) 0
      max seqF ovF * 4
    else
      let (_, maxB) := dynDecls.foldl (fun (cur, maxB) (dt, eps, stg, a0) =>
        let slabB := eps * stg * smemDTypeBytes dt
        if a0 then
          (cur, max maxB slabB)
        else
          let aligned := ((cur + 15) / 16) * 16
          let nextCur := aligned + slabB
          (nextCur, max maxB nextCur)) (0, 0)
      maxB

/-! Direct in-Lean async pipeline lifetime, ordering & per-buffer/slot RAW/WAR barrier verifier!
    Tracks `(inFlight, condInFlight, dirtyBufs, readBufs)` across `asyncCopyG2S`, `asyncCommit`,
    `asyncWait N`, `ctaBarrier`, and `tcMmaGrid`:
      1. `asyncCommit` & `asyncWait` are forbidden under `.laneVarying` control flow.
      2. Every `asyncWait N` requires either `N == 0` (drain) or `inFlight > N` (valid in-flight depth).
      3. `tcMmaGrid` reading `(buf, slot)` after an unbarriered `asyncCopyG2S` to a conflicting
         `(buf, slot)` fails closed (RAW safety). Different SMEM buffers or distinct slots on a
         multi-stage (`stages ≥ 2`) buffer may safely overlap (`pipe_3slab`, `dbl_4slab`).
      4. Conditional CTA-uniform `if (cond)` prefetch (`asyncCommit`) MUST be matched by a
         draining `if (cond) { asyncWait 0; ctaBarrier }` on the exact same `cond` before loop exit.
      5. Every loop preserves `inFlight` and `condInFlight` invariantly AND separates `tcMmaGrid`
         from next-iteration overwrite by a `ctaBarrier` (WAR safety).
      6. At kernel exit, `inFlight == 0` and `condInFlight == []` (all committed groups drained). -/
abbrev SmemSlotRef := String × Option KExpr

structure AsyncPipeState where
  inFlight         : Nat := 0
  condInFlight     : List (KExpr × Nat × List SmemSlotRef) := []
  dirtyBufs        : List SmemSlotRef := []
  readBufs         : List SmemSlotRef := []
  waitNeedsBarrier : Bool := false
  copyBufs         : List String := []
  waitedBufs       : List String := []

def unionBufNames (a b : List String) : List String :=
  b.foldl (fun acc x => if acc.contains x then acc else x :: acc) a

def smemStages (decls : List (String × Nat × Nat × Option KSwizzle)) (buf : String) : Nat :=
  match decls.find? (fun d => d.1 == buf) with
  | some d => d.2.2.1
  | none   => 1

def smemSlotConflicts (decls : List (String × Nat × Nat × Option KSwizzle))
    (a b : SmemSlotRef) : Bool :=
  if a.1 != b.1 then false
  else if smemStages decls a.1 ≤ 1 then true
  else match a.2, b.2 with
    | some sa, some sb => kExprEq sa sb
    | _, _ => true

def smemRefListConflicts (decls : List (String × Nat × Nat × Option KSwizzle))
    (refs : List SmemSlotRef) (target : SmemSlotRef) : Bool :=
  refs.any (smemSlotConflicts decls target)

def smemRefEq (a b : SmemSlotRef) : Bool :=
  a.1 == b.1 && match a.2, b.2 with
  | none, none => true
  | some sa, some sb => kExprEq sa sb
  | _, _ => false

def dedupSmemRefs : List SmemSlotRef → List SmemSlotRef
  | [] => []
  | r :: rest =>
    let rest' := dedupSmemRefs rest
    if rest'.any (smemRefEq r) then rest' else r :: rest'

def wildcardDynSlot : SmemSlotRef → SmemSlotRef
  | (b, some (.litI n)) => (b, some (.litI n))
  | (b, _) => (b, none)

def wildcardDynSlots (refs : List SmemSlotRef) : List SmemSlotRef :=
  dedupSmemRefs (refs.map wildcardDynSlot)

def condInFlightEq : List (KExpr × Nat × List SmemSlotRef) → List (KExpr × Nat × List SmemSlotRef) → Bool
  | [], [] => true
  | (c1, n1, _) :: r1, (c2, n2, _) :: r2 => kExprEq c1 c2 && n1 == n2 && condInFlightEq r1 r2
  | _, _ => false

mutual
def kStmtHasAsyncOrMma : KStmt → Bool
  | .asyncCopyG2S _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => true
  | .asyncCommit | .asyncWait _ | .ctaBarrier => true
  | .tcMmaGrid _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => true
  | .ifStmt _ _ tb eb => kStmtsHasAsyncOrMma tb || kStmtsHasAsyncOrMma eb
  | .loop _ _ _ _ b _ _ _ _ _ => kStmtsHasAsyncOrMma b
  | _ => false

def kStmtsHasAsyncOrMma : List KStmt → Bool
  | [] => false
  | s :: rest => kStmtHasAsyncOrMma s || kStmtsHasAsyncOrMma rest
end

def checkAsyncPipeStmtD
    (decls : List (String × Nat × Nat × Option KSwizzle))
    (rec : Bool → AsyncPipeState → List KStmt → Option AsyncPipeState)
    (inLV : Bool) (st : AsyncPipeState) : KStmt → Option AsyncPipeState
  | .asyncCopyG2S buf slot _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
    if st.waitNeedsBarrier && st.waitedBufs.contains buf then none
    else
      let ref : SmemSlotRef := (buf, slot)
      if smemRefListConflicts decls st.readBufs ref then none
      else
        let cbufs' := if st.copyBufs.contains buf then st.copyBufs else buf :: st.copyBufs
        some { st with dirtyBufs := ref :: st.dirtyBufs, copyBufs := cbufs' }
  | .asyncCommit =>
    if inLV then none
    else some { st with inFlight := st.inFlight + 1 }
  | .asyncWait n =>
    if inLV then none
    else if n == 0 then
      some { st with inFlight := 0, waitNeedsBarrier := true, waitedBufs := unionBufNames st.waitedBufs st.copyBufs }
    else if st.inFlight > n then
      some { st with inFlight := n, waitNeedsBarrier := true, waitedBufs := unionBufNames st.waitedBufs st.copyBufs }
    else none
  | .ctaBarrier =>
    let cbufs' := if st.inFlight == 0 then [] else st.copyBufs
    some { st with dirtyBufs := [], readBufs := [], waitNeedsBarrier := false, copyBufs := cbufs', waitedBufs := [] }
  | .tcMmaGrid _ sA sB _ _ _ _ _ _ _ _ _ slA slB _ _ _ _ _ _ _ _ _ _ _ regA _ _ _ regAF32 extraB =>
    if st.waitNeedsBarrier then none
    else
      let hasRegA := !regA.isEmpty || !regAF32.isEmpty
      let allDirty := st.dirtyBufs ++ st.condInFlight.foldl (fun acc e => acc ++ e.2.2) []
      let aConflict := if hasRegA then false else smemRefListConflicts decls allDirty (sA, slA)
      let allSBs := sB :: extraB.map (fun ex => ex.2.1)
      let bConflict := allSBs.any (fun sbI => smemRefListConflicts decls allDirty (sbI, slB))
      if aConflict || bConflict then none
      else
        let bReads := allSBs.map (fun sbI => (sbI, slB))
        let reads' := bReads ++ (if hasRegA then st.readBufs else (sA, slA) :: st.readBufs)
        some { st with readBufs := reads' }
  | .ifStmt cond u tb eb =>
    if !kStmtsHasAsyncOrMma tb && !kStmtsHasAsyncOrMma eb then some st
    else
    let lv' := inLV || (u == .laneVarying)
    if eb.isEmpty then
      if lv' then
        match rec true st tb with
        | none => none
        | some stT =>
          if stT.inFlight == st.inFlight &&
             condInFlightEq stT.condInFlight st.condInFlight then
            some { st with
              dirtyBufs := stT.dirtyBufs,
              readBufs := stT.readBufs,
              waitNeedsBarrier := st.waitNeedsBarrier || stT.waitNeedsBarrier,
              copyBufs := unionBufNames st.copyBufs stT.copyBufs,
              waitedBufs := unionBufNames st.waitedBufs stT.waitedBufs }
          else none
      else
        -- CTA-uniform one-sided `if (cond)`: supports matched conditional prefetch/wait pairs!
        let matched := st.condInFlight.find? (fun e => kExprEq e.1 cond)
        let restConds := st.condInFlight.filter (fun e => !kExprEq e.1 cond)
        let stIn : AsyncPipeState := match matched with
          | some (_, cf, cDirty) =>
            { inFlight := st.inFlight + cf
              condInFlight := restConds
              dirtyBufs := st.dirtyBufs ++ cDirty
              readBufs := st.readBufs
              waitNeedsBarrier := st.waitNeedsBarrier
              copyBufs := st.copyBufs
              waitedBufs := st.waitedBufs }
          | none => st
        match rec false stIn tb with
        | none => none
        | some stT =>
          match matched with
          | some (_, cf, _) =>
            if stT.inFlight == st.inFlight &&
               condInFlightEq stT.condInFlight restConds then
              -- Conditional wait drained `cf` back to `st.inFlight`!
              let cleared := stT.dirtyBufs.isEmpty && stT.readBufs.isEmpty
              some { st with
                condInFlight := restConds
                dirtyBufs := if cleared then [] else stT.dirtyBufs
                readBufs  := if cleared then [] else stT.readBufs
                waitNeedsBarrier := st.waitNeedsBarrier || stT.waitNeedsBarrier
                copyBufs := if cleared && stT.inFlight == 0 then [] else unionBufNames st.copyBufs stT.copyBufs
                waitedBufs := if cleared then [] else unionBufNames st.waitedBufs stT.waitedBufs }
            else if stT.inFlight == st.inFlight + cf &&
                    condInFlightEq stT.condInFlight restConds then
              some { st with
                dirtyBufs := stT.dirtyBufs,
                readBufs := stT.readBufs,
                waitNeedsBarrier := st.waitNeedsBarrier || stT.waitNeedsBarrier,
                copyBufs := unionBufNames st.copyBufs stT.copyBufs,
                waitedBufs := unionBufNames st.waitedBufs stT.waitedBufs }
            else none
          | none =>
            if stT.inFlight == st.inFlight &&
               condInFlightEq stT.condInFlight st.condInFlight then
              some { st with
                dirtyBufs := stT.dirtyBufs,
                readBufs := stT.readBufs,
                waitNeedsBarrier := st.waitNeedsBarrier || stT.waitNeedsBarrier,
                copyBufs := unionBufNames st.copyBufs stT.copyBufs,
                waitedBufs := unionBufNames st.waitedBufs stT.waitedBufs }
            else if stT.inFlight > st.inFlight &&
                    condInFlightEq stT.condInFlight st.condInFlight then
              let delta := stT.inFlight - st.inFlight
              let newDirty := stT.dirtyBufs.take (stT.dirtyBufs.length - st.dirtyBufs.length)
              some { st with
                condInFlight := (cond, delta, newDirty) :: st.condInFlight
                readBufs := stT.readBufs
                waitNeedsBarrier := st.waitNeedsBarrier || stT.waitNeedsBarrier
                copyBufs := unionBufNames st.copyBufs stT.copyBufs
                waitedBufs := unionBufNames st.waitedBufs stT.waitedBufs }
            else none
    else
      match rec lv' st tb, rec lv' st eb with
      | some stT, some stE =>
        if stT.inFlight == stE.inFlight &&
           condInFlightEq stT.condInFlight stE.condInFlight then
          some { inFlight := stT.inFlight
                 condInFlight := stT.condInFlight
                 dirtyBufs := dedupSmemRefs (stT.dirtyBufs ++ stE.dirtyBufs)
                 readBufs := dedupSmemRefs (stT.readBufs ++ stE.readBufs)
                 waitNeedsBarrier := stT.waitNeedsBarrier || stE.waitNeedsBarrier
                 copyBufs := unionBufNames stT.copyBufs stE.copyBufs
                 waitedBufs := unionBufNames stT.waitedBufs stE.waitedBufs }
        else none
      | _, _ => none
  | .loop _ _ _ _ body _ _ _ _ _ =>
    if !kStmtsHasAsyncOrMma body then some st
    else
      match rec inLV st body with
      | none => none
      | some stB =>
        if stB.inFlight == st.inFlight &&
           condInFlightEq stB.condInFlight st.condInFlight then
          let stBack : AsyncPipeState :=
            { stB with
              dirtyBufs := wildcardDynSlots stB.dirtyBufs
              readBufs  := wildcardDynSlots stB.readBufs }
          match rec inLV stBack body with
          | none => none
          | some stB2 =>
            if stB2.inFlight == st.inFlight &&
               condInFlightEq stB2.condInFlight st.condInFlight then
              some { st with
                dirtyBufs := stB.dirtyBufs,
                readBufs := stB.readBufs,
                waitNeedsBarrier := st.waitNeedsBarrier || stB.waitNeedsBarrier,
                copyBufs := unionBufNames st.copyBufs stB.copyBufs,
                waitedBufs := unionBufNames st.waitedBufs stB.waitedBufs }
            else none
        else none
  | _ => some st

def checkAsyncPipeStmtsD (decls : List (String × Nat × Nat × Option KSwizzle)) :
    Nat → Bool → AsyncPipeState → List KStmt → Option AsyncPipeState
  | 0, _, _, _ => none
  | d + 1, inLV, st, stmts =>
    stmts.foldl (fun acc s =>
      match acc with
      | none => none
      | some st' => checkAsyncPipeStmtD decls (checkAsyncPipeStmtsD decls d) inLV st' s)
      (some st)

def checkAsyncPipelineKIR (decls : List (String × Nat × Nat × Option KSwizzle)) (kir : KProgram) : Bool :=
  match checkAsyncPipeStmtsD decls 32 false {} kir.body with
  | some st => st.inFlight == 0 && st.condInFlight.isEmpty
  | _ => false

/-! Direct in-Lean barrier-separation verifier for offset-0 aliased dynamic SMEM slabs
    (`KStmt.declSmem ... dynamic=true aliasOffsetZero=true`, e.g. `sEpi` reusing `sA`/`sB` SMEM).
    Enforces that any `aliasOffsetZero = true` dynamic slab is strictly separated by
    `KAsyncWait 0` (when async copies are in flight) + CTA-uniform `KCtaBarrier` from every
    access to any conflicting dynamic SMEM slab, including across loop back-edges (e.g. persistent CTAs). -/
mutual
def collectKExprSmemBufs : KExpr → List String
  | .litF _ | .litI _ | .litB _ | .var _ => []
  | .arrayRef _ idxs => collectKExprListSmemBufs idxs
  | .unop _ a _ => collectKExprSmemBufs a
  | .binop _ l r _ => collectKExprSmemBufs l ++ collectKExprSmemBufs r
  | .fma a b c _ => collectKExprSmemBufs a ++ collectKExprSmemBufs b ++ collectKExprSmemBufs c
  | .select c t f => collectKExprSmemBufs c ++ collectKExprSmemBufs t ++ collectKExprSmemBufs f
  | .letExpr _ bs r => collectKExprBindsSmemBufs bs ++ collectKExprSmemBufs r
  | .loadGmem _ o _ _ _ => collectKExprSmemBufs o
  | .loadGmemRaw _ o _ _ _ => collectKExprSmemBufs o
  | .loadSmem buf slot idx _ _ _ =>
    buf :: (match slot with | some s => collectKExprSmemBufs s | none => []) ++ collectKExprSmemBufs idx
  | .rand _ sd sm sp bd =>
    collectKExprSmemBufs sd ++ collectKExprSmemBufs sm ++ collectKExprSmemBufs sp ++
    (match bd with | some b => collectKExprSmemBufs b | none => [])
  | .safeIdx _ e b => collectKExprSmemBufs e ++ collectKExprSmemBufs b
  | .popOp _ _ l a =>
    collectKExprSmemBufs l ++ (match a with | some ae => collectKExprSmemBufs ae | none => [])
  | .oracleCall _ _ bo vl _ => collectKExprSmemBufs bo ++ collectKExprSmemBufs vl

def collectKExprListSmemBufs : List KExpr → List String
  | [] => []
  | e :: rest => collectKExprSmemBufs e ++ collectKExprListSmemBufs rest

def collectKExprBindsSmemBufs : List (String × DType × KExpr) → List String
  | [] => []
  | (_, _, e) :: rest => collectKExprSmemBufs e ++ collectKExprBindsSmemBufs rest
end

def collectDynSmemAliasInfoD : Nat → List KStmt → List (String × Bool)
  | 0, _ => []
  | d + 1, stmts => stmts.foldl (fun acc s =>
    match s with
    | .declSmem nm _ _ _ _ true a0 => acc ++ [(nm, a0)]
    | .ifStmt _ _ tb eb => acc ++ collectDynSmemAliasInfoD d tb ++ collectDynSmemAliasInfoD d eb
    | .loop _ _ _ _ b _ _ _ _ _ => acc ++ collectDynSmemAliasInfoD d b
    | _ => acc) []

structure AliasDynState where
  activeBufs       : List String := []
  asyncBufs        : List String := []
  inFlight         : Nat := 0
  waitNeedsBarrier : Bool := false
  deriving Repr

private def dynBufConflicts (dynInfo : List (String × Bool)) (a b : String) : Bool :=
  if a == b then false
  else
    let isDynA := dynInfo.any (fun p => p.1 == a)
    let isDynB := dynInfo.any (fun p => p.1 == b)
    if !isDynA || !isDynB then false
    else
      let isA0 := dynInfo.any (fun p => p.1 == a && p.2)
      let isB0 := dynInfo.any (fun p => p.1 == b && p.2)
      isA0 || isB0

private def aliasDynAccessOne (dynInfo : List (String × Bool)) (isAsyncWrite : Bool)
    (st : AliasDynState) (buf : String) : Option AliasDynState :=
  if !(dynInfo.any (fun p => p.1 == buf)) then some st
  else
    let isA0 := dynInfo.any (fun p => p.1 == buf && p.2)
    if isA0 && (st.inFlight > 0 || st.waitNeedsBarrier) then none
    else if st.activeBufs.any (dynBufConflicts dynInfo buf) ||
            st.asyncBufs.any (dynBufConflicts dynInfo buf) then none
    else
      let act' := addUniqueStrK buf st.activeBufs
      let asy' := if isAsyncWrite then addUniqueStrK buf st.asyncBufs else st.asyncBufs
      some { st with activeBufs := act', asyncBufs := asy' }

private def aliasDynAccessList (dynInfo : List (String × Bool))
    (st : AliasDynState) (bufs : List String) : Option AliasDynState :=
  bufs.foldl (fun acc b =>
    match acc with
    | none => none
    | some st' => aliasDynAccessOne dynInfo false st' b) (some st)

private def joinAliasDynState (a b : AliasDynState) : AliasDynState :=
  { activeBufs       := mergeStrsK a.activeBufs b.activeBufs
    asyncBufs        := mergeStrsK a.asyncBufs b.asyncBufs
    inFlight         := max a.inFlight b.inFlight
    waitNeedsBarrier := a.waitNeedsBarrier || b.waitNeedsBarrier }

def checkAliasDynStmtD
    (dynInfo : List (String × Bool))
    (rec : Bool → AliasDynState → List KStmt → Option AliasDynState)
    (inLV : Bool) (st : AliasDynState) : KStmt → Option AliasDynState
  | .declScalar _ _ (some e) => aliasDynAccessList dynInfo st (collectKExprSmemBufs e)
  | .declScalar _ _ none => some st
  | .declPtr _ _ off _ _ => aliasDynAccessList dynInfo st (collectKExprSmemBufs off)
  | .declArray _ _ _ (some e) => aliasDynAccessList dynInfo st (collectKExprSmemBufs e)
  | .declArray _ _ _ none => some st
  | .declSmem _ _ _ _ _ _ _ => some st
  | .assign l r => aliasDynAccessList dynInfo st (collectKExprSmemBufs l ++ collectKExprSmemBufs r)
  | .earlyReturn c _ => aliasDynAccessList dynInfo st (collectKExprSmemBufs c)
  | .storeGmem _ off v _ _ _ _ =>
    aliasDynAccessList dynInfo st (collectKExprSmemBufs off ++ collectKExprSmemBufs v)
  | .storeGmemPtr _ off v _ _ _ _ =>
    aliasDynAccessList dynInfo st (collectKExprSmemBufs off ++ collectKExprSmemBufs v)
  | .storeSmem buf slot idx v _ _ _ _ =>
    let bufs :=
      (match slot with | some se => collectKExprSmemBufs se | none => []) ++
      collectKExprSmemBufs idx ++ collectKExprSmemBufs v
    match aliasDynAccessList dynInfo st bufs with
    | none => none
    | some st1 => aliasDynAccessOne dynInfo false st1 buf
  | .asyncCopyG2S buf slot row vc _ goff rv cb cbd _ _ _ _ _ _ _ _ _ =>
    let bufs :=
      (match slot with | some se => collectKExprSmemBufs se | none => []) ++
      collectKExprSmemBufs row ++ collectKExprSmemBufs vc ++
      collectKExprSmemBufs goff ++ collectKExprSmemBufs rv ++
      collectKExprSmemBufs cb ++ collectKExprSmemBufs cbd
    match aliasDynAccessList dynInfo st bufs with
    | none => none
    | some st1 => aliasDynAccessOne dynInfo true st1 buf
  | .asyncCommit => some { st with inFlight := st.inFlight + 1 }
  | .asyncWait n =>
    if n == 0 then some { st with inFlight := 0, waitNeedsBarrier := true }
    else some { st with inFlight := min st.inFlight n, waitNeedsBarrier := true }
  | .ctaBarrier =>
    if inLV then some st
    else if st.inFlight == 0 then
      some { st with activeBufs := [], asyncBufs := [], waitNeedsBarrier := false }
    else
      some { st with activeBufs := st.asyncBufs, waitNeedsBarrier := false }
  | .monoidInit _ sv => aliasDynAccessList dynInfo st (collectKExprListSmemBufs sv)
  | .monoidCombine _ dv sv _ =>
    aliasDynAccessList dynInfo st (collectKExprListSmemBufs dv ++ collectKExprListSmemBufs sv)
  | .warpReduce _ sv _ _ _ _ => aliasDynAccessList dynInfo st (collectKExprListSmemBufs sv)
  | .blockReduce _ sv buf _ _ _ _ =>
    match aliasDynAccessList dynInfo st (collectKExprListSmemBufs sv) with
    | none => none
    | some st1 => aliasDynAccessOne dynInfo false st1 buf
  | .vecLoadPack _ bo vi _ _ _ =>
    aliasDynAccessList dynInfo st (collectKExprSmemBufs bo ++ collectKExprSmemBufs vi)
  | .vecStorePack _ bo vi _ vals _ _ _ =>
    aliasDynAccessList dynInfo st
      (collectKExprSmemBufs bo ++ collectKExprSmemBufs vi ++ collectKExprListSmemBufs vals)
  | .avx2DotAccum acc _ lo _ ro kl _ _ _ =>
    aliasDynAccessList dynInfo st
      (collectKExprSmemBufs acc ++ collectKExprSmemBufs lo ++
       collectKExprSmemBufs ro ++ collectKExprSmemBufs kl)
  | .tcMmaTile _ sA sB _ _ wm wn _ =>
    let bufs := collectKExprSmemBufs wm ++ collectKExprSmemBufs wn ++ [sA, sB]
    aliasDynAccessList dynInfo st bufs
  | .tcMmaGrid _ sA sB _ _ _ _ _ _ _ wm wn slA slB _ _ _ _ _ _ _ _ _ _ _ regA _ _ _ regAF32 extraB =>
    let hasRegA := !regA.isEmpty || !regAF32.isEmpty
    let exprBufs :=
      collectKExprSmemBufs wm ++ collectKExprSmemBufs wn ++
      (match slA with | some e => collectKExprSmemBufs e | none => []) ++
      (match slB with | some e => collectKExprSmemBufs e | none => [])
    let allSBs := sB :: extraB.map (fun ex => ex.2.1)
    let mmaBufs := if hasRegA then allSBs else sA :: allSBs
    aliasDynAccessList dynInfo st (exprBufs ++ mmaBufs)
  | .ifStmt cond u tb eb =>
    match aliasDynAccessList dynInfo st (collectKExprSmemBufs cond) with
    | none => none
    | some stC =>
      let lv' := inLV || (u == .laneVarying)
      if eb.isEmpty then
        match rec lv' stC tb with
        | none => none
        | some stT => some (joinAliasDynState stC stT)
      else
        match rec lv' stC tb, rec lv' stC eb with
        | some stT, some stE => some (joinAliasDynState stT stE)
        | _, _ => none
  | .loop _ s e sp body _ _ _ _ _ =>
    match aliasDynAccessList dynInfo st
            (collectKExprSmemBufs s ++ collectKExprSmemBufs e ++ collectKExprSmemBufs sp) with
    | none => none
    | some stH =>
      match rec inLV stH body with
      | none => none
      | some stB1 =>
        let stBack := joinAliasDynState stH stB1
        match rec inLV stBack body with
        | none => none
        | some stB2 => some (joinAliasDynState stBack stB2)

def checkAliasDynStmtsD (dynInfo : List (String × Bool)) :
    Nat → Bool → AliasDynState → List KStmt → Option AliasDynState
  | 0, _, _, _ => none
  | d + 1, inLV, st, stmts =>
    stmts.foldl (fun acc s =>
      match acc with
      | none => none
      | some st' => checkAliasDynStmtD dynInfo (checkAliasDynStmtsD dynInfo d) inLV st' s)
      (some st)

def checkAliasDynSmemKIR (kir : KProgram) : Bool :=
  let dynInfo := collectDynSmemAliasInfoD 32 kir.body
  if !(dynInfo.any (fun p => p.2)) then true
  else
    match checkAliasDynStmtsD dynInfo 32 false {} kir.body with
    | some _ => true
    | none   => false

def checkSmemSwizzleKIR (kir : KProgram) (hw : HWContract) : Bool :=
  let decls := collectSmemDecls kir.body
  checkSmemStmts decls kir.body &&
  checkAsyncPipelineKIR decls kir &&
  checkAliasDynSmemKIR kir &&
  (kir.launch.dynamicSmemBytes == computeDynSmemBytesKIR kir.body) &&
  kir.launch.dynamicSmemBytes ≤ hw.maxSmemBytes

/-- 3D. Bounds, Read-Only Input Protection, Vector Width, Ownership, Loop Bounds & Wave-Mask Checker! -/
def validVecWidth (w : Nat) : Bool := w == 1 || w == 2 || w == 4 || w == 8 || w == 16

def validVecWidthForDType (dt : DType) (w : Nat) : Bool :=
  match dt with
  | .f32  => w == 2 || w == 4
  | .f16  => w == 2 || w == 4 || w == 8
  | .bf16 => w == 2 || w == 4 || w == 8
  | .f8e4m3 | .f8e5m2 | .i8 | .u8 | .i4x2 => w == 4 || w == 8 || w == 16
  | _     => false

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
  | .var "gridDim.x" | .var "blockDim.x" | .var "_grid_stride" | .var "_gs_elem" => true
  | .binop "*" l r _ => checkKLoopStepPositive l && checkKLoopStepPositive r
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

/-- **1D Vectorised + Scalar Tail Bijection Theorem**: for ANY vector width `W > 0`,
    total length `N` (even arbitrary odd/prime `N`), and index `i < N`, EITHER:
    1. `i < (N / W) * W` and `i` maps bijectively to vector chunk `vi = i / W < N / W`
       and lane `l = i % W < W` with `vi * W + l = i`, OR
    2. `(N / W) * W ≤ i < N` and `i` is visited uniquely by the scalar tail loop!
    Establishes complete `[0, N)` coverage with zero overlap and zero out-of-bounds access. -/
theorem vecTailPartition_bijective (W N i : Nat) (hW : 0 < W) (hi : i < N) :
    (i < (N / W) * W ∧ i / W < N / W ∧ i % W < W ∧ (i / W) * W + i % W = i) ∨
    ((N / W) * W ≤ i ∧ i < N) := by
  by_cases h : i < (N / W) * W
  · left
    have hdiv := Nat.div_add_mod i W
    have hmod := Nat.mod_lt i hW
    have hmul := Nat.mul_comm (i / W) W
    have hlt : i / W < N / W :=
      match Nat.lt_or_ge (i / W) (N / W) with
      | Or.inl hlt => hlt
      | Or.inr hge =>
        have h2 : (N / W) * W ≤ (i / W) * W := Nat.mul_le_mul_right W hge
        by omega
    exact ⟨h, hlt, hmod, by omega⟩
  · right
    exact ⟨by omega, hi⟩

/-- **Multi-Warp Tensor Core Grid Coverage Bijection Theorem**:
    when `warpsM * wmT * 16 = bm` and `warpsN * wnT * 8 = bn`, the total owned fragment
    count `(warpsM * warpsN * 32) * (wmT * wnT * 4)` equals `bm * bn` identically! -/
theorem tcMmaGrid_bijective_coverage (warpsM warpsN wmT wnT bm bn : Nat)
    (hM : warpsM * wmT * 16 = bm) (hN : warpsN * wnT * 8 = bn) :
    (warpsM * warpsN * 32) * (wmT * wnT * 4) = bm * bn := by
  rw [← hM, ← hN]
  have h1 : (warpsM * warpsN * 32) * (wmT * wnT * 4) = (warpsM * wmT) * (warpsN * wnT) * 128 := by
    simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  have h2 : (warpsM * wmT * 16) * (warpsN * wnT * 8) = (warpsM * wmT) * (warpsN * wnT) * 128 := by
    simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  rw [h1, h2]

/-- **16-Byte Chunk XOR Swizzle Involution Theorem**:
    for any chunk index `k8`, row `r`, and mask `m`, applying `k8 ↦ k8 ^^^ (r &&& m)` twice
    recovers `k8` identically! -/
theorem xor_swizzle_chunk_involution (k8 r m : Nat) :
    ((k8 ^^^ (r &&& m)) ^^^ (r &&& m)) = k8 := by
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

abbrev PtrDeclEnv := List (String × String × DType × Bool)

def resolvePtrTensor (ptrs : PtrDeclEnv) (nm : String) : (String × Option (DType × Bool)) :=
  match ptrs.find? (fun p => p.1 == nm) with
  | some (_, base, dt, isC) => (base, some (dt, isC))
  | none => (nm, none)

def checkBoundsStmtD (kir : KProgram) (hw : HWContract)
    (rec : PtrDeclEnv → List KStmt → Option PtrDeclEnv)
    (ptrs : PtrDeclEnv) : KStmt → Option PtrDeclEnv
  | .declPtr nm base _ dt isC =>
    let baseOk := kir.tensorDType base == some dt
    let mutOk := isC || ((kir.isOutput base || kir.isState base) && !kir.isInput base)
    if baseOk && mutOk then some ((nm, base, dt, isC) :: ptrs) else none
  | .ifStmt _ _ tb eb =>
    match rec ptrs tb, rec ptrs eb with
    | some _, some _ => some ptrs
    | _, _ => none
  | .loop _ _ endE stepE body _ _ _ _ _ =>
    if checkKLoopStepPositive stepE && checkKLoopBoundNonZero endE then
      match rec ptrs body with
      | some _ => some ptrs
      | none => none
    else none
  | .storeGmem tn _ _ dt isAt vw own
  | .storeGmemPtr tn _ _ dt isAt vw own =>
    let (base, ptrInfo) := resolvePtrTensor ptrs tn
    let notConstPtr := match ptrInfo with | some (_, true) => false | _ => true
    let writable := (kir.isOutput base || kir.isState base) && !kir.isInput base && notConstPtr
    let dtOk := kir.tensorDType base == some dt
    let ownOk := match own with
      | none => (hw.arch == .cpu) || kir.isState base
      | some o => checkOwnershipForLaunch kir hw isAt o
    if writable && dtOk && validVecWidth vw && ownOk then some ptrs else none
  | .asyncCopyG2S _ _ _ _ tn _ _ _ _ dt _ _ _ ct ce _ _ _ =>
    let (base, _) := resolvePtrTensor ptrs tn
    let readable := kir.isInput base || kir.isState base
    let dtOk := kir.tensorDType base == some dt
    let coopOk := ct == 0 || (ct == kir.launch.threadsPerCta && ce > 0)
    if readable && dtOk && coopOk then some ptrs else none
  | .vecLoadPack tn _ _ vw dsts dt =>
    let (base, _) := resolvePtrTensor ptrs tn
    let readable := kir.isInput base || kir.isState base
    let dtOk := (kir.tensorDType base == some dt) && validVecWidthForDType dt vw
    if readable && dtOk && validVecWidth vw && dsts.length == vw then some ptrs else none
  | .vecStorePack tn _ _ vw vals own dt _ =>
    let (base, ptrInfo) := resolvePtrTensor ptrs tn
    let notConstPtr := match ptrInfo with | some (_, true) => false | _ => true
    let writable := (kir.isOutput base || kir.isState base) && !kir.isInput base && notConstPtr
    let dtOk := (kir.tensorDType base == some dt) && validVecWidthForDType dt vw
    let ownOk := match own with
      | none => false
      | some o => checkOwnershipForLaunch kir hw false o
    if writable && dtOk && validVecWidth vw && vals.length == vw && ownOk then some ptrs else none
  | .warpReduce _ _ mask _ ws subW =>
    let subWOk := subW == 0 || ((subW == 4 || subW == 8 || subW == 16 || subW == 32) && subW ≤ ws && ws % subW == 0)
    if subWOk &&
       (hw.arch == .cpu || ws == 4 || hw.supportedWaveSizes.contains ws) &&
       (mask == (if ws == 4 then 0xFFFFFFFF else expectedWaveMask ws))
    then some ptrs else none
  | .blockReduce _ _ _ blk _ _ ws =>
    if blk > 0 && blk ≤ hw.maxThreadsPerCta && (hw.arch == .cpu || hw.supportedWaveSizes.contains ws)
    then some ptrs else none
  | .tcMmaTile accs _ _ dt bk _ _ ws =>
    if accs.length == 4 && (dt == .f16 || dt == .bf16) && bk > 0 && bk % 16 == 0 &&
       (hw.arch == .cpu || hw.supportedWaveSizes.contains ws)
    then some ptrs else none
  | .tcMmaGrid _ _ _ dt sdt bm bn bk wmT wnT _ _ _ _ mM mN mK swzA swzB uLdm fragR _ ws wM wN regA transB dtBOpt useX4PP regAF32 extraB =>
    let is1B := dt == .i8 || dt == .f8e4m3 || dt == .f8e5m2
    let hasRegA := !regA.isEmpty || !regAF32.isEmpty
    let dtValid := dt == .f16 || dt == .bf16 || is1B
    let dtBCompat (optD : Option DType) : Bool := match optD with
      | none => true
      | some d2 => (dt == .f8e4m3 || dt == .f8e5m2) && (d2 == .f8e4m3 || d2 == .f8e5m2)
    let dtBValid := dtBCompat dtBOpt && extraB.all (fun ex => dtBCompat ex.2.2.2.2)
    let mKValid := if is1B then mK == 32 else (mK == 16 || mK == 8)
    let chunkElems := if is1B then 16 else 8
    let bSwzLim := if transB then bn / chunkElems else bk / chunkElems
    let swzAOk := if hasRegA then swzA == 0 else swzA < bk / chunkElems
    let swzBOk := (swzB < bSwzLim) && extraB.all (fun ex =>
      let limI := if ex.2.2.2.1 then bn / chunkElems else bk / chunkElems
      ex.2.2.1 < limI)
    let x4Ok := !useX4PP || ((wmT == 1 || wnT ≥ 8) && wnT ≥ 2 && wnT % 2 == 0 && mK == 16 && uLdm && (sdt == .bf16 || sdt == .f16))
    if dtValid && dtBValid &&
       (sdt == dt || sdt == .f32) &&
       mM == 16 && mN == 8 && mKValid &&
       bk > 0 && bk % mK == 0 &&
       wM > 0 && wN > 0 && wmT > 0 && wnT > 0 &&
       wM * wmT * mM == bm &&
       wN * wnT * mN == bn &&
       wM * wN * 32 == kir.launch.threadsPerCta &&
       swzAOk && swzBOk && x4Ok &&
       (fragR == "mn" || fragR == "nm") &&
       (ws == 32) &&
       (hw.arch == .cpu || hw.supportedWaveSizes.contains kir.launch.warpSize)
    then some ptrs else none
  | _ => some ptrs

def checkBoundsStmtsD (kir : KProgram) (hw : HWContract) : Nat → PtrDeclEnv → List KStmt → Option PtrDeclEnv
  | 0, _, _ => none
  | d + 1, ptrs, stmts =>
    stmts.foldl (fun acc s =>
      match acc with
      | none => none
      | some p' => checkBoundsStmtD kir hw (checkBoundsStmtsD kir hw d) p' s)
      (some ptrs)

def checkBoundsOwnershipKIR (kir : KProgram) (hw : HWContract) : Bool :=
  (checkBoundsStmtsD kir hw 32 [] kir.body).isSome

/-- Structured symbolic grid-dimension expression parsed directly from `KLaunch.grid*Expr`. -/
inductive GridExpr where
  | const   (n : Nat)
  | dim     (d : String)
  | ceilDiv (num : GridExpr) (addOff : Nat) (den : Nat)
  | mul     (a b : GridExpr)
  deriving DecidableEq, Repr, BEq

def gridTrimChars (cs : List Char) : List Char :=
  (cs.dropWhile (fun c => c == ' ' || c == '\t' || c == '\n')).reverse.dropWhile
    (fun c => c == ' ' || c == '\t' || c == '\n') |>.reverse

def parseNatChars (cs : List Char) : Option Nat :=
  if cs.isEmpty then none
  else cs.foldlM (fun acc c =>
    if '0' ≤ c && c ≤ '9' then some (acc * 10 + (c.toNat - '0'.toNat)) else none) 0

def isIdentChar (c : Char) : Bool :=
  ('a' ≤ c && c ≤ 'z') || ('A' ≤ c && c ≤ 'Z') || ('0' ≤ c && c ≤ '9') || c == '_'

def parseIdentChars (cs : List Char) : Option String :=
  match cs with
  | [] => none
  | c :: rest =>
    if (('a' ≤ c && c ≤ 'z') || ('A' ≤ c && c ≤ 'Z') || c == '_') && rest.all isIdentChar then
      some (String.ofList (c :: rest))
    else none

def splitTopLevelChar (sep : Char) (cs : List Char) : List (List Char) :=
  let rec go (depth : Nat) (cur : List Char) (acc : List (List Char)) : List Char → List (List Char)
    | [] => (cur.reverse :: acc).reverse
    | c :: rest =>
      if c == '(' then go (depth + 1) (c :: cur) acc rest
      else if c == ')' then go (depth - 1) (c :: cur) acc rest
      else if depth == 0 && c == sep then go 0 [] (cur.reverse :: acc) rest
      else go depth (c :: cur) acc rest
  go 0 [] [] cs

def stripOuterParens (cs : List Char) : List Char :=
  let t := gridTrimChars cs
  match t with
  | '(' :: rest =>
    match rest.reverse with
    | ')' :: midRev =>
      let mid := midRev.reverse
      let rec balanced (d : Nat) : List Char → Bool
        | [] => d == 0
        | c :: tl =>
          if c == '(' then balanced (d + 1) tl
          else if c == ')' then if d == 0 then false else balanced (d - 1) tl
          else balanced d tl
      if balanced 0 mid then gridTrimChars mid else t
    | _ => t
  | _ => t

/-- Pure kernel-reducible parser for launch grid expressions (`N`, `B * H`, `(N + 127) / 128`, `820`).
    Fails closed (`none`) on negative, malformed, or arbitrary expressions like `0 + 0` or `N - N`! -/
def parseGridExprFuel : Nat → List Char → Option GridExpr
  | 0, _ => none
  | fuel + 1, raw =>
    let cs := gridTrimChars raw
    if cs.isEmpty then none
    else
      -- 1. Top-level multiplication `a * b * ...`
      let mulParts := splitTopLevelChar '*' cs
      if mulParts.length > 1 then
        match mulParts.mapM (parseGridExprFuel fuel) with
        | some (hd :: tl) => some (tl.foldl GridExpr.mul hd)
        | _ => none
      else
        -- 2. Top-level division `num / den` (must be `(expr + k) / den` or `expr / den`)
        let divParts := splitTopLevelChar '/' cs
        if divParts.length == 2 then
          match divParts with
          | [numRaw, denRaw] =>
            match parseNatChars (stripOuterParens denRaw) with
            | none => none
            | some den =>
              let numInner := stripOuterParens numRaw
              let addParts := splitTopLevelChar '+' numInner
              if addParts.length == 2 then
                match addParts with
                | [lhsRaw, rhsRaw] =>
                  match parseGridExprFuel fuel lhsRaw, parseNatChars (stripOuterParens rhsRaw) with
                  | some lhsG, some k => some (.ceilDiv lhsG k den)
                  | _, _ => none
                | _ => none
              else if addParts.length == 1 then
                match parseGridExprFuel fuel numInner with
                | some lhsG => some (.ceilDiv lhsG 0 den)
                | none => none
              else none
          | _ => none
        else if divParts.length > 2 then none
        else
          -- 3. Parenthesized atom, Nat literal, or dimension identifier
          let inner := stripOuterParens cs
          if inner != cs then parseGridExprFuel fuel inner
          else
            match parseNatChars cs with
            | some n => some (.const n)
            | none =>
              match parseIdentChars cs with
              | some d => some (.dim d)
              | none => none

def parseGridExpr (s : String) : Option GridExpr :=
  parseGridExprFuel 16 s.toList

/-- Strict positivity check for all nonempty workloads (`∀ d ∈ dims, d ≥ 1`):
    rejects `0`, `0 + 0`, `N - N`, `N / 128` (`addOff = 0 < 127` → `0` when `N = 1`!),
    and `(N + 63) / 128` (`addOff = 63 < 127` → `0` when `N = 1`!). -/
def gridExprAlwaysPos (dims : List String) : GridExpr → Bool
  | .const n => n > 0
  | .dim d => dims.contains d
  | .ceilDiv num addOff den =>
    den > 0 && (addOff + 1 ≥ den) && gridExprAlwaysPos dims num
  | .mul a b => gridExprAlwaysPos dims a && gridExprAlwaysPos dims b

/-- Check whether `g` covers dimension `dimSym` with per-CTA tile size `tile` (`tile ≥ 1`):
    for every `dimSym ≥ 1`, `eval(g) * tile ≥ dimSym`!
    Rejects constant grids (like `grid_x = "1"`), wrong dimensions, and oversized divisors (`den > tile`). -/
def gridExprCoversDim (g : GridExpr) (dimSym : String) (tile : Nat) : Bool :=
  match g with
  | .const _ => false
  | .dim d => d == dimSym && tile ≥ 1
  | .ceilDiv num addOff den =>
    den > 0 && (addOff + 1 ≥ den) && (den ≤ tile) &&
    match num with
    | .dim d => d == dimSym
    | _ => false
  | .mul a b => gridExprCoversDim a dimSym tile || gridExprCoversDim b dimSym tile

/-- Check whether `g` covers the full Cartesian product of `reqDims` (e.g. `B * H` covers `[B, H]`). -/
def gridExprCoversProduct (g : GridExpr) (reqDims : List String) : Bool :=
  reqDims.all (fun d => gridExprCoversDim g d 1)

/-- Pure kernel-reducible check that a launch grid expression parses cleanly and is
    provably `≥ 1` for every nonempty workload (all `d ∈ dims` positive). -/
def checkGridExprPositiveDims (dims : List String) (s : String) : Bool :=
  match parseGridExpr s with
  | some g => gridExprAlwaysPos dims g
  | none => false

def gridExprSyntaxPos : GridExpr → Bool
  | .const n => n > 0
  | .dim _ => true
  | .ceilDiv num addOff den => den > 0 && addOff + 1 ≥ den && gridExprSyntaxPos num
  | .mul a b => gridExprSyntaxPos a && gridExprSyntaxPos b

/-- Backward-compatible alias checking strict syntax & non-zero literal without dim context. -/
def checkGridExprPositive (s : String) : Bool :=
  match parseGridExpr s with
  | some g => gridExprSyntaxPos g
  | none => false

/-- Flatten a pure dimension-product `GridExpr` (rejects constants like `2` or `ceilDiv`!). -/
def flattenGridMul : GridExpr → Option (List String)
  | .dim d => some [d]
  | .mul a b =>
    match flattenGridMul a, flattenGridMul b with
    | some la, some lb => some (la ++ lb)
    | _, _ => none
  | _ => none

/-- Exact dimension-product match: `g` equals the exact product of `reqDims` with NO missing
    dimensions and NO extra/redundant multiplicative factors (e.g. rejects `B * 2` for `[B]`
    and rejects `B` or `B * H * 2` for `[B, H]`). -/
def gridExprExactDims (g : GridExpr) (reqDims : List String) : Bool :=
  match flattenGridMul g with
  | some ds =>
    ds.length == reqDims.length &&
    reqDims.all (fun d => ds.count d == reqDims.count d)
  | none => false

/-- Strict non-product axis coverage check: covers `dimSym` with tile `tile ≥ 1` WITHOUT
    allowing arbitrary extra multiplicative factors (rejects `1`, `B * 2`, `(N + 2*BN - 1)/(2*BN)`). -/
def gridExprCoversDimExact (g : GridExpr) (dimSym : String) (tile : Nat) : Bool :=
  match g with
  | .const _ => false
  | .dim d => d == dimSym && tile ≥ 1
  | .ceilDiv num addOff den =>
    den > 0 && (addOff + 1 ≥ den) && (den ≤ tile) &&
    match num with
    | .dim d => d == dimSym
    | _ => false
  | .mul _ _ => false

def gridExprCoversDimProdExact (g : GridExpr) (reqDims : List String) (tile : Nat) : Bool :=
  if tile ≤ 1 then gridExprExactDims g reqDims
  else match g with
  | .ceilDiv num addOff den =>
    den > 0 && (addOff + 1 ≥ den) && (den ≤ tile) && gridExprExactDims num reqDims
  | _ => gridExprExactDims g reqDims

/-- Inspect thread/block coordinate usage and direct (non-grid-stride) axis bounds inside `kir.body`. -/
structure LaunchCoordUsage where
  usesThreadX       : Bool := false
  usesThreadY       : Bool := false
  usesThreadZ       : Bool := false
  usesBlockX        : Bool := false
  usesBlockY        : Bool := false
  usesBlockZ        : Bool := false
  inGridStrideX     : Bool := false
  inGridStrideY     : Bool := false
  inGridStrideZ     : Bool := false
  hasGridStrideX    : Bool := false
  hasGridStrideY    : Bool := false
  hasGridStrideZ    : Bool := false
  /-- Tracked `(varName, axis, tileScale)` for variables derived from `blockIdx.{x,y,z}` -/
  axisVars          : List (String × Nat × Nat) := []
  /-- Tracked thread-local / intra-CTA scalar variables (e.g. `tid`, `lm`, `ln`, `wid`, `lane`, `mg`, `mt`, `_er`, `_ec`) -/
  localVars         : List String := []
  /-- Tracked tile-count variables `(dim + B - 1) / B` for Split-K & CTA swizzle recognition -/
  tileCountVars     : List String := []
  /-- Tracked 2D CTA-swizzle linearized block vars (`_lin = blockIdx.y * gridDim.x + blockIdx.x`, `_grp_id`, `_first_n`, `_in_grp`) -/
  swizzleLinVars    : List String := []
  /-- Tracked 2D CTA-swizzle group-remainder vars (`_rem_n`, `_grp_n`) for valid `if (_grp_n <= 0) return;` -/
  swizzleGrpRemVars : List String := []
  /-- Tracked Split-K factor `sk > 1` on `blockIdx.z` -/
  splitKZ           : Option Nat := none
  /-- Extracted direct coverage requirements `(axis, dimSym, tileScale)` (axis: 0=x, 1=y, 2=z) -/
  axisReqs          : List (Nat × String × Nat) := []
  /-- Tracked single-dim aliases `(varName, dimSym)` e.g. `_total_rows = R` -/
  dimAliases        : List (String × String) := []
  /-- Extracted flat product vars `(varName, [dim1, dim2, ...])` and product bounds `(axis, dims, tileScale)` -/
  flatProdVars      : List (String × List String) := []
  prodReqs          : List (Nat × List String × Nat) := []
  /-- Tracked vector-chunk count vars `(varName, dimSym, vecWidth)` e.g. `_n_vecs = N >> 2` -/
  vecCountVars      : List (String × String × Nat) := []
  /-- Every `KEarlyReturn` encountered in `kir.body` is a proven-safe OOB coordinate guard -/
  earlyReturnOk     : Bool := true
  deriving Repr

mutual
def scanKExprCoords (u : LaunchCoordUsage) : KExpr → LaunchCoordUsage
  | .var nm =>
    { u with
      usesThreadX := u.usesThreadX || nm == "threadIdx.x"
      usesThreadY := u.usesThreadY || nm == "threadIdx.y"
      usesThreadZ := u.usesThreadZ || nm == "threadIdx.z"
      usesBlockX  := u.usesBlockX  || nm == "blockIdx.x"
      usesBlockY  := u.usesBlockY  || nm == "blockIdx.y"
      usesBlockZ  := u.usesBlockZ  || nm == "blockIdx.z" }
  | .unop _ a _ => scanKExprCoords u a
  | .binop _ l r _ => scanKExprCoords (scanKExprCoords u l) r
  | .fma a b c _ => scanKExprCoords (scanKExprCoords (scanKExprCoords u a) b) c
  | .select c t f => scanKExprCoords (scanKExprCoords (scanKExprCoords u c) t) f
  | .loadGmem _ off _ _ _ => scanKExprCoords u off
  | .loadGmemRaw _ off _ _ _ => scanKExprCoords u off
  | .loadSmem _ sl ix _ _ =>
    let u1 := match sl with | some s => scanKExprCoords u s | none => u
    scanKExprCoords u1 ix
  | .arrayRef _ ixs => scanKExprListCoords u ixs
  | .safeIdx _ a b => scanKExprCoords (scanKExprCoords u a) b
  | .rand _ s st sp b =>
    let u1 := scanKExprCoords (scanKExprCoords (scanKExprCoords u s) st) sp
    match b with | some be => scanKExprCoords u1 be | none => u1
  | .popOp _ _ ln ag =>
    let u1 := scanKExprCoords u ln
    match ag with | some ae => scanKExprCoords u1 ae | none => u1
  | .oracleCall _ _ off vl _ => scanKExprCoords (scanKExprCoords u off) vl
  | _ => u

def scanKExprListCoords (u : LaunchCoordUsage) : List KExpr → LaunchCoordUsage
  | [] => u
  | e :: es => scanKExprListCoords (scanKExprCoords u e) es
end

def evalConstScale (kir : KProgram) : KExpr → Option Nat
  | .litI n => if n > 0 then some n.toNat else none
  | .var "blockDim.x" => if kir.launch.blockX > 0 then some kir.launch.blockX else none
  | .var "blockDim.y" => if kir.launch.blockY > 0 then some kir.launch.blockY else none
  | .binop "*" a b _ =>
    match evalConstScale kir a, evalConstScale kir b with
    | some x, some y => some (x * y)
    | _, _ => none
  | _ => none

def isLocalThreadTerm (lvars : List String) : KExpr → Bool
  | .litI _ => true
  | .var nm =>
    nm == "threadIdx.x" || nm == "threadIdx.y" || nm == "threadIdx.z" ||
    nm == "tid" || nm == "lane" || nm == "wid" || nm == "mg" || nm == "mt" ||
    lvars.contains nm
  | .binop op l r _ =>
    (op == "+" || op == "-" || op == "*" || op == "/" || op == "%" || op == "&" || op == ">>" || op == "<<" || op == "|") &&
    isLocalThreadTerm lvars l && isLocalThreadTerm lvars r
  | _ => false

def isPureLocalExpr (lvars : List String) : KExpr → Bool
  | .var nm =>
    nm == "threadIdx.x" || nm == "threadIdx.y" || nm == "threadIdx.z" ||
    nm == "tid" || nm == "lane" || nm == "wid" || nm == "mg" || nm == "mt" ||
    lvars.contains nm
  | .binop op l r _ =>
    (op == "+" || op == "-" || op == "*" || op == "/" || op == "%" || op == "&" || op == ">>" || op == "<<" || op == "|") &&
    ((isPureLocalExpr lvars l && isLocalThreadTerm lvars r) || (isLocalThreadTerm lvars l && isPureLocalExpr lvars r))
  | _ => false

def inferAxisBinding (kir : KProgram) (avars : List (String × Nat × Nat))
    (lvars swzLin swzRem : List String) : KExpr → Option (Nat × Nat)
  | .var "blockIdx.x" => some (0, 1)
  | .var "blockIdx.y" => some (1, 1)
  | .var "blockIdx.z" => some (2, 1)
  | .var nm =>
    match avars.find? (fun p => p.1 == nm) with
    | some (_, ax, sc) => some (ax, sc)
    | none => none
  | .binop "-" (.binop "-" (.var "gridDim.x") (.litI 1) _) (.var "blockIdx.x") _ => some (0, 1)
  | .binop "-" (.binop "-" (.var "gridDim.y") (.litI 1) _) (.var "blockIdx.y") _ => some (1, 1)
  | .binop "*" (.binop "/" (.var ig) (.var gn) _) (.litI bm) _ =>
    if swzLin.contains ig && swzRem.contains gn && bm > 0 then some (1, bm.toNat) else none
  | .binop "*" (.binop "+" (.var fn) (.binop "%" (.var ig) (.var gn) _) _) (.litI bn) _ =>
    if swzLin.contains fn && swzLin.contains ig && swzRem.contains gn && bn > 0 then some (0, bn.toNat) else none
  | .binop "*" l r _ =>
    match inferAxisBinding kir avars lvars swzLin swzRem l, evalConstScale kir r with
    | some (ax, sc), some k => some (ax, sc * k)
    | _, _ =>
      match evalConstScale kir l, inferAxisBinding kir avars lvars swzLin swzRem r with
      | some k, some (ax, sc) => some (ax, sc * k)
      | _, _ => none
  | .binop "<<" l (.litI sh) _ =>
    if sh ≥ 0 && sh ≤ 10 then
      match inferAxisBinding kir avars lvars swzLin swzRem l with
      | some (ax, sc) => some (ax, sc * (1 <<< sh.toNat))
      | none => none
    else none
  | .binop "+" l r _ =>
    if isLocalThreadTerm lvars r then inferAxisBinding kir avars lvars swzLin swzRem l
    else if isLocalThreadTerm lvars l then inferAxisBinding kir avars lvars swzLin swzRem r
    else none
  | .select _ tVal (.litI (-1)) => inferAxisBinding kir avars lvars swzLin swzRem tVal
  | _ => none

def collectDimMulFactors (dims : List String) : KExpr → Option (List String)
  | .var d => if dims.contains d then some [d] else none
  | .binop "*" l r _ =>
    match collectDimMulFactors dims l, collectDimMulFactors dims r with
    | some dl, some dr => some (dl ++ dr)
    | _, _ => none
  | _ => none

def extractVecCountDim (dims : List String) : KExpr → Option (String × Nat)
  | .binop ">>" (.var d) (.litI sh) _ =>
    if dims.contains d && sh ≥ 0 && sh ≤ 6 then some (d, 1 <<< sh.toNat) else none
  | .binop "/" (.var d) (.litI w) _ =>
    if dims.contains d && w > 0 then some (d, w.toNat) else none
  | .binop "floordiv" (.var d) (.litI w) _ =>
    if dims.contains d && w > 0 then some (d, w.toNat) else none
  | _ => none

def resolveDimAlias (kir : KProgram) (aliases : List (String × String)) (d : String) : Option String :=
  if kir.dimArgs.contains d then some d
  else match aliases.find? (fun p => p.1 == d) with
    | some (_, d') => some d'
    | none => none

def recordBoundReq (kir : KProgram) (u : LaunchCoordUsage) (lhs rhs : KExpr) : LaunchCoordUsage :=
  match inferAxisBinding kir u.axisVars u.localVars u.swizzleLinVars u.swizzleGrpRemVars lhs with
  | none => u
  | some (ax, sc) =>
    let isGs := match ax with | 0 => u.inGridStrideX | 1 => u.inGridStrideY | _ => u.inGridStrideZ
    if isGs then u
    else match rhs with
    | .var d =>
      match resolveDimAlias kir u.dimAliases d with
      | some d' =>
        { u with axisReqs := (ax, d', sc) :: u.axisReqs }
      | none =>
        match u.vecCountVars.find? (fun p => p.1 == d) with
        | some (_, dimSym, vw) =>
          { u with axisReqs := (ax, dimSym, sc * vw) :: u.axisReqs }
        | none =>
          match u.flatProdVars.find? (fun p => p.1 == d) with
          | some (_, ds) => { u with prodReqs := (ax, ds, sc) :: u.prodReqs }
          | none => u
    | _ => u

/-- Verify that an early-return condition ONLY guards genuine out-of-bounds block/tile coordinates
    (`coord >= D`, `coord > D - 1`, `flat_bid >= total_blks`, swizzle `_grp_n <= 0`, or disjunctions
    thereof) — REJECTING `K >= 1`, `M >= 1`, `true`, `tid >= 1`, `m >= 1`, and ANY early return on CPU! -/
def isSafeEarlyReturnCondIR (kir : KProgram) (u : LaunchCoordUsage) : KExpr → Bool
  | .binop "||" l r _ => isSafeEarlyReturnCondIR kir u l && isSafeEarlyReturnCondIR kir u r
  | .binop ">=" l (.var d) _ =>
    match inferAxisBinding kir u.axisVars u.localVars u.swizzleLinVars u.swizzleGrpRemVars l with
    | none =>
      match l with
      | .var lb => lb == "_gqa_h_beg" && d == "_gqa_h_end" && u.usesBlockY
      | _ => false
    | some (_, _) =>
      (resolveDimAlias kir u.dimAliases d).isSome ||
      u.flatProdVars.any (fun p => p.1 == d)
  | .binop ">" l (.binop "-" (.var d) (.litI 1) _) _ =>
    match inferAxisBinding kir u.axisVars u.localVars u.swizzleLinVars u.swizzleGrpRemVars l with
    | none => false
    | some (_, _) =>
      (resolveDimAlias kir u.dimAliases d).isSome ||
      u.flatProdVars.any (fun p => p.1 == d)
  | .binop "<=" (.var v) (.litI 0) _ =>
    u.swizzleGrpRemVars.contains v
  | _ => false

def recordEarlyReturnReqs (kir : KProgram) (u : LaunchCoordUsage) : KExpr → LaunchCoordUsage
  | .binop "||" l r _ => recordEarlyReturnReqs kir (recordEarlyReturnReqs kir u l) r
  | .binop ">=" l r _ => recordBoundReq kir u l r
  | .binop ">" l (.binop "-" (.var d) (.litI 1) _) _ => recordBoundReq kir u l (.var d)
  | _ => u

def recordIfBoundReqs (kir : KProgram) (u : LaunchCoordUsage) : KExpr → LaunchCoordUsage
  | .binop "&&" l r _ => recordIfBoundReqs kir (recordIfBoundReqs kir u l) r
  | .binop "<" l r _ => recordBoundReq kir u l r
  | _ => u

def exprUsesVar (target : String) : KExpr → Bool
  | .var nm => nm == target
  | .unop _ a _ => exprUsesVar target a
  | .binop _ l r _ => exprUsesVar target l || exprUsesVar target r
  | .fma a b c _ => exprUsesVar target a || exprUsesVar target b || exprUsesVar target c
  | .select c t f => exprUsesVar target c || exprUsesVar target t || exprUsesVar target f
  | _ => false

def isTileCountExpr (dims : List String) : KExpr → Bool
  | .binop "/" (.binop "+" (.var d) (.litI pad) _) (.litI b) _ =>
    dims.contains d && b > 0 && pad == b - 1
  | .binop ">>" (.binop "+" (.var d) (.litI pad) _) (.litI sh) _ =>
    dims.contains d && sh ≥ 1 && sh ≤ 10 && pad == Int.ofNat ((1 <<< sh.toNat) - 1)
  | _ => false

def extractSplitKFactor (tcVars : List String) : KExpr → Option Nat
  | .binop "/" (.binop "+" (.var tv) (.litI pad) _) (.litI sk) _ =>
    if tcVars.contains tv && sk > 1 && pad == sk - 1 then some sk.toNat else none
  | _ => none

def isSwizzleLinExpr (swzLin : List String) : KExpr → Bool
  | .binop "+" (.binop "*" (.var "blockIdx.y") (.var "gridDim.x") _) (.var "blockIdx.x") _ => true
  | .binop "/" (.var lv) _ _ => swzLin.contains lv
  | .binop "*" (.var lv) (.litI _) _ => swzLin.contains lv
  | .binop "-" (.var lv) _ _ => swzLin.contains lv
  | _ => false

def isSwizzleGrpRemExpr (tcVars swzLin swzRem : List String) : KExpr → Bool
  | .binop "-" (.var gv) (.var fv) _ => tcVars.contains gv && swzLin.contains fv
  | .select (.binop "<" (.var rv) (.litI gw) _) (.var rv') (.litI gw') =>
    swzRem.contains rv && rv == rv' && gw > 0 && gw == gw'
  | _ => false

def scanKStmtCoords (kir : KProgram)
    (recStmts : LaunchCoordUsage → List KStmt → LaunchCoordUsage)
    (acc : LaunchCoordUsage) (st : KStmt) : LaunchCoordUsage :=
  match st with
  | .declScalar nm _ (some init) =>
    let u1 := scanKExprCoords acc init
    let av' := match inferAxisBinding kir u1.axisVars u1.localVars u1.swizzleLinVars u1.swizzleGrpRemVars init with
      | some (ax, sc) => (nm, ax, sc) :: u1.axisVars
      | none => u1.axisVars
    let lv' := if isPureLocalExpr u1.localVars init then nm :: u1.localVars else u1.localVars
    let tc' := if isTileCountExpr kir.dimArgs init then nm :: u1.tileCountVars else u1.tileCountVars
    let sl' := if isSwizzleLinExpr u1.swizzleLinVars init then nm :: u1.swizzleLinVars else u1.swizzleLinVars
    let sr' := if isSwizzleGrpRemExpr u1.tileCountVars u1.swizzleLinVars u1.swizzleGrpRemVars init
               then nm :: u1.swizzleGrpRemVars else u1.swizzleGrpRemVars
    let sk' := match extractSplitKFactor u1.tileCountVars init with
      | some sk => some sk
      | none => u1.splitKZ
    let da' := match init with
      | .var d =>
        match resolveDimAlias kir u1.dimAliases d with
        | some d' => (nm, d') :: u1.dimAliases
        | none => u1.dimAliases
      | _ => u1.dimAliases
    let fp' := match collectDimMulFactors kir.dimArgs init with
      | some ds => if ds.length ≥ 2 then (nm, ds) :: u1.flatProdVars else u1.flatProdVars
      | none => u1.flatProdVars
    let vc' := match extractVecCountDim kir.dimArgs init with
      | some (d, vw) => (nm, d, vw) :: u1.vecCountVars
      | none => u1.vecCountVars
    { u1 with
      axisVars := av', localVars := lv', tileCountVars := tc',
      swizzleLinVars := sl', swizzleGrpRemVars := sr', splitKZ := sk',
      dimAliases := da', flatProdVars := fp', vecCountVars := vc' }
  | .assign dst rhs =>
    let u1 := scanKExprCoords (scanKExprCoords acc dst) rhs
    match dst with
    | .var nm =>
      let av' := match inferAxisBinding kir u1.axisVars u1.localVars u1.swizzleLinVars u1.swizzleGrpRemVars rhs with
        | some (ax, sc) => (nm, ax, sc) :: u1.axisVars
        | none => u1.axisVars
      let lv' := if isPureLocalExpr u1.localVars rhs then nm :: u1.localVars else u1.localVars
      { u1 with axisVars := av', localVars := lv' }
    | _ => u1
  | .earlyReturn cond _ =>
    let u1 := scanKExprCoords acc cond
    let erOk := u1.earlyReturnOk && isSafeEarlyReturnCondIR kir u1 cond
    recordEarlyReturnReqs kir { u1 with earlyReturnOk := erOk } cond
  | .ifStmt cond _ tb eb =>
    let u1 := scanKExprCoords acc cond
    let u2 := recordIfBoundReqs kir u1 cond
    let uT := recStmts u2 tb
    recStmts { uT with axisVars := u2.axisVars, localVars := u2.localVars } eb
  | .loop lv s e stp body _ _ _ _ _ =>
    let u1 := scanKExprCoords (scanKExprCoords (scanKExprCoords acc s) e) stp
    -- Only suppress direct-axis requirement INSIDE a loop whose step advances by `gridDim.{x,y,z}`!
    let gsX := exprUsesVar "gridDim.x" stp
    let gsY := exprUsesVar "gridDim.y" stp
    let gsZ := exprUsesVar "gridDim.z" stp
    let lvIsLocal := match s, e with
      | .litI 0, .litI _ => true
      | _, .litI _ => isPureLocalExpr u1.localVars s
      | _, _ => false
    let uIn := { u1 with
      inGridStrideX  := u1.inGridStrideX  || gsX
      inGridStrideY  := u1.inGridStrideY  || gsY
      inGridStrideZ  := u1.inGridStrideZ  || gsZ
      hasGridStrideX := u1.hasGridStrideX || gsX
      hasGridStrideY := u1.hasGridStrideY || gsY
      hasGridStrideZ := u1.hasGridStrideZ || gsZ
      localVars      := if lvIsLocal then lv :: u1.localVars else u1.localVars }
    let uOut := recStmts uIn body
    { uOut with
      inGridStrideX := u1.inGridStrideX
      inGridStrideY := u1.inGridStrideY
      inGridStrideZ := u1.inGridStrideZ
      localVars     := u1.localVars }
  | .declPtr _ _ off _ _ => scanKExprCoords acc off
  | .storeGmem _ off val _ _ _ _ => scanKExprCoords (scanKExprCoords acc off) val
  | .storeGmemPtr _ off val _ _ _ _ => scanKExprCoords (scanKExprCoords acc off) val
  | .storeSmem _ sl ix val _ _ _ =>
    let u1 := match sl with | some s => scanKExprCoords acc s | none => acc
    scanKExprCoords (scanKExprCoords u1 ix) val
  | .asyncCopyG2S _ sl r vc _ off rv cb cbd _ _ _ _ _ _ _ _ _ =>
    let u1 := match sl with | some s => scanKExprCoords acc s | none => acc
    scanKExprCoords (scanKExprCoords (scanKExprCoords (scanKExprCoords (scanKExprCoords (scanKExprCoords u1 r) vc) off) rv) cb) cbd
  | .vecLoadPack _ b vi _ _ _ => scanKExprCoords (scanKExprCoords acc b) vi
  | .vecStorePack _ b vi _ vals _ _ _ =>
    scanKExprListCoords (scanKExprCoords (scanKExprCoords acc b) vi) vals
  | .tcMmaTile _ _ _ _ _ wm wn _ => scanKExprCoords (scanKExprCoords acc wm) wn
  | .tcMmaGrid _ _ _ _ _ _ _ _ _ _ wm wn sa sb _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
    let u1 := scanKExprCoords (scanKExprCoords acc wm) wn
    let u2 := match sa with | some s => scanKExprCoords u1 s | none => u1
    match sb with | some s => scanKExprCoords u2 s | none => u2
  | _ => acc

def scanKStmtsCoords (kir : KProgram) : Nat → LaunchCoordUsage → List KStmt → LaunchCoordUsage
  | 0, u, _ => u
  | fuel + 1, u, stmts => stmts.foldl (scanKStmtCoords kir (scanKStmtsCoords kir fuel)) u

/-- Verify GPU block geometry compatibility, safe early-return guards (all targets including CPU),
    complete multidimensional grid coverage (X/Y/Z), and absence of redundant `gridY`/`gridZ`! -/
def checkLaunchGeometryAndCoverageKIR (kir : KProgram) : Bool :=
  let u := scanKStmtsCoords kir 24 {} kir.body
  if !u.earlyReturnOk then false
  else if kir.launch.target == .cpu then true
  else
    -- 1. Block geometry compatibility: 1D threadIdx.x kernels MUST have blockX == threadsPerCta, blockY == 1, blockZ == 1!
    let blockGeomOk :=
      if !u.usesThreadY && !u.usesThreadZ then
        kir.launch.blockX == kir.launch.threadsPerCta && kir.launch.blockY == 1 && kir.launch.blockZ == 1
      else if !u.usesThreadZ then
        kir.launch.blockZ == 1
      else true
    -- 2. Per-axis grid coverage & non-redundancy for X (0), Y (1), and Z (2)!
    let checkAxis (ax : Nat) (used hasGs : Bool) (gridStr : String) : Bool :=
      match parseGridExpr gridStr with
      | none => false
      | some g =>
        if !used then
          -- Unused grid axis MUST be "1" (rejects redundant gridZ = 2 / gridZ = B / gridY = 2!)
          g == .const 1
        else
          let aReqs := u.axisReqs.filter (fun p => p.1 == ax)
          let pReqs := u.prodReqs.filter (fun p => p.1 == ax)
          if ax == 2 && aReqs.isEmpty && pReqs.isEmpty then
            -- Split-K on Z: gridZ MUST equal the exact Split-K factor `sk > 1`!
            match u.splitKZ with
            | some sk => sk > 1 && g == .const sk
            | none => false
          else
            let hasCoverage := !aReqs.isEmpty || !pReqs.isEmpty || hasGs
            let prodOk := pReqs.all (fun (_, ds, sc) => gridExprCoversDimProdExact g ds sc)
            let axisOk := aReqs.all (fun (_, d, sc) =>
              if pReqs.isEmpty then gridExprCoversDimExact g d sc
              else gridExprCoversDim g d sc)
            hasCoverage && prodOk && axisOk
    let gridXOk := checkAxis 0 u.usesBlockX u.hasGridStrideX kir.launch.gridXExpr
    let gridYOk := checkAxis 1 u.usesBlockY u.hasGridStrideY kir.launch.gridYExpr
    let gridZOk := checkAxis 2 u.usesBlockZ u.hasGridStrideZ kir.launch.gridZExpr
    blockGeomOk && gridXOk && gridYOk && gridZOk

def checkLaunchKIR (kir : KProgram) (hw : HWContract) : Bool :=
  hw.checkLaunch kir.launch.target kir.launch.warpSize kir.launch.threadsPerCta kir.launch.dynamicSmemBytes &&
  (kir.launch.blockX > 0 && kir.launch.blockY > 0 && kir.launch.blockZ > 0 &&
   (decide (kir.launch.target = .cpu) || kir.launch.blockX * kir.launch.blockY * kir.launch.blockZ == kir.launch.threadsPerCta)) &&
  checkGridExprPositiveDims kir.dimArgs kir.launch.gridXExpr &&
  checkGridExprPositiveDims kir.dimArgs kir.launch.gridYExpr &&
  checkGridExprPositiveDims kir.dimArgs kir.launch.gridZExpr &&
  checkLaunchGeometryAndCoverageKIR kir

theorem gridExprAlwaysPos_implies_syntaxPos (dims : List String) (g : GridExpr)
    (h : gridExprAlwaysPos dims g = true) :
    gridExprSyntaxPos g = true := by
  induction g with
  | const n => exact h
  | dim _ => rfl
  | ceilDiv num ao den ih =>
    simp only [gridExprAlwaysPos, gridExprSyntaxPos, Bool.and_eq_true] at h ⊢
    exact ⟨h.1, ih h.2⟩
  | mul a b iha ihb =>
    simp only [gridExprAlwaysPos, gridExprSyntaxPos, Bool.and_eq_true] at h ⊢
    exact ⟨iha h.1, ihb h.2⟩

theorem checkGridExprPositiveDims_implies_positive (dims : List String) (s : String)
    (h : checkGridExprPositiveDims dims s = true) :
    checkGridExprPositive s = true := by
  unfold checkGridExprPositiveDims at h
  unfold checkGridExprPositive
  cases hp : parseGridExpr s with
  | none => rw [hp] at h; exact Bool.noConfusion h
  | some g =>
    rw [hp] at h
    exact gridExprAlwaysPos_implies_syntaxPos dims g h

theorem checkLaunchKIR_sound (kir : KProgram) (hw : HWContract) (h : checkLaunchKIR kir hw = true) :
    hw.checkLaunch kir.launch.target kir.launch.warpSize kir.launch.threadsPerCta kir.launch.dynamicSmemBytes = true ∧
    kir.launch.blockX > 0 ∧ kir.launch.blockY > 0 ∧ kir.launch.blockZ > 0 ∧
    (kir.launch.target = .cpu ∨ kir.launch.blockX * kir.launch.blockY * kir.launch.blockZ = kir.launch.threadsPerCta) ∧
    checkGridExprPositive kir.launch.gridXExpr = true ∧
    checkGridExprPositive kir.launch.gridYExpr = true ∧
    checkGridExprPositive kir.launch.gridZExpr = true := by
  unfold checkLaunchKIR at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact ⟨h.1.1.1.1.1, h.1.1.1.1.2.1.1.1, h.1.1.1.1.2.1.1.2, h.1.1.1.1.2.1.2, h.1.1.1.1.2.2,
    checkGridExprPositiveDims_implies_positive kir.dimArgs _ h.1.1.1.2,
    checkGridExprPositiveDims_implies_positive kir.dimArgs _ h.1.1.2,
    checkGridExprPositiveDims_implies_positive kir.dimArgs _ h.1.2⟩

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
  unfold checkKIRSafety checkDeadlockFreeKIR checkPrecisionKIR at h
  simp only [Bool.and_eq_true] at h
  exact ⟨h.1.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, (checkLaunchKIR_sound kir hw h.2).1⟩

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
  | "f8e4m3"     => some .toF8E4M3
  | "f8e5m2"     => some .toF8E5M2
  | "i8"         => some .toI8
  | "u8"         => some .toU8
  | "e8m0_scale" => some .e8m0Scale
  | "unpack_i4_lo" => some .unpackI4Lo
  | "unpack_i4_hi" => some .unpackI4Hi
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
  | "quant_f8e4m3"     => some .quantF8E4M3
  | "quant_f8e5m2"     => some .quantF8E5M2
  | "dequant"          => some .dequant
  | "pack_i4x2"        => some .packI4x2
  | _                  => none

def parseKCmpOp : String → Option CmpOp
  | "<"  => some .lt
  | "<=" => some .le
  | ">"  => some .gt
  | ">=" => some .ge
  | "==" => some .eq
  | "!=" => some .ne
  | _    => none

/-- Exact integer comparison helper shared across `evalAlgKExpr` and `evalMLKExpr`. -/
def evalIntCmp (op : CmpOp) (a b : Int) : Bool :=
  match op with
  | .lt => a < b | .le => a ≤ b | .gt => a > b
  | .ge => a ≥ b | .eq => a == b | .ne => a != b

/-- Exact loop iteration count for `for (i = start; i < end_; i += step)` with `step > 0`. -/
def loopTripCount (startI endI stepI : Int) : Option Nat :=
  if stepI ≤ 0 then none
  else if endI ≤ startI then some 0
  else some (((endI - startI - 1) / stepI + 1).toNat)

-- Authoritative executable evaluator for Algorithmic KernelIR expressions (parametric over `M`,
-- with true lazy short-circuiting for `select`, `&&`, `||` and branch-local `letExpr`!).
mutual
def evalAlgKExpr {V : Type} (M : ArithModel V) (st : AlgKIRState V) (e : KExpr) :
    ExecResult (KVal V × Budget) :=
  match e with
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
        | some .neg, .vI iv => .ok (.vI (-iv), b1)
        | _, _ => .fault .domainFault
  | .binop op l r _ =>
    match evalAlgKExpr M st l with
    | .fault k => .fault k
    | .ok (lv, b1) =>
      if op == "&&" then
        match lv with
        | .vB false => .ok (.vB false, b1)
        | .vB true =>
          match evalAlgKExpr M { st with budget := b1 } r with
          | .fault k => .fault k
          | .ok (.vB b, b2) => .ok (.vB b, b2)
          | .ok _ => .fault .domainFault
        | _ => .fault .domainFault
      else if op == "||" then
        match lv with
        | .vB true => .ok (.vB true, b1)
        | .vB false =>
          match evalAlgKExpr M { st with budget := b1 } r with
          | .fault k => .fault k
          | .ok (.vB b, b2) => .ok (.vB b, b2)
          | .ok _ => .fault .domainFault
        | _ => .fault .domainFault
      else
        match evalAlgKExpr M { st with budget := b1 } r with
        | .fault k => .fault k
        | .ok (rv, b2) =>
          match parseKCmpOp op with
          | some cop =>
            match lv, rv with
            | .vF a, .vF b => .ok (.vB (M.cmp cop a b), b2)
            | .vI a, .vI b => .ok (.vB (evalIntCmp cop a b), b2)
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
    | .ok (.vB b, b1) =>
      if b then evalAlgKExpr M { st with budget := b1 } t
      else evalAlgKExpr M { st with budget := b1 } f
    | .ok _ => .fault .domainFault
  | .letExpr _ binds res =>
    match evalAlgKLetBinds M st binds with
    | .fault k => .fault k
    | .ok stLoc => evalAlgKExpr M stLoc res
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
termination_by sizeOf e

def evalAlgKLetBinds {V : Type} (M : ArithModel V) (st : AlgKIRState V)
    (binds : List (String × DType × KExpr)) : ExecResult (AlgKIRState V) :=
  match binds with
  | [] => .ok st
  | (nm, _, rhs) :: rest =>
    match evalAlgKExpr M st rhs with
    | .fault k => .fault k
    | .ok (v, b1) => evalAlgKLetBinds M { st with env := (nm, v) :: st.env, budget := b1 } rest
termination_by sizeOf binds
end

-- Authoritative executable evaluator for Algorithmic KernelIR statements (Pattern 5),
-- honoring EXACT loop `(start, end_, step)` semantics!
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
              let newValOpt :=
                if isAtomic then
                  match st.outputs.readAt tn offNat with
                  | some oldV => M.binop .add oldV v
                  | none => none
                else some v
              match newValOpt with
              | none => .fault .domainFault
              | some nv =>
                if !M.isFinite nv then .fault .domainFault
                else
                  match st.outputs.writeAt tn offNat nv with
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
    | .loop iv startE endE stepE body _ _ _ _ _ =>
      match evalAlgKExpr M st1 startE with
      | .fault k => .fault k
      | .ok (.vI startI, b2) =>
        match evalAlgKExpr M { st1 with budget := b2 } endE with
        | .fault k => .fault k
        | .ok (.vI endI, b3) =>
          match evalAlgKExpr M { st1 with budget := b3 } stepE with
          | .fault k => .fault k
          | .ok (.vI stepI, b4) =>
            match loopTripCount startI endI stepI with
            | none => .fault .domainFault
            | some trips =>
              evalAlgKForIter M { st1 with budget := b4 } iv body startI stepI trips
          | .ok _ => .fault .domainFault
        | .ok _ => .fault .domainFault
      | .ok _ => .fault .domainFault
    | _ => .fault .domainFault
termination_by (sizeOf s, 0)

def evalAlgKForIter {V : Type} (M : ArithModel V) (st : AlgKIRState V)
    (iv : String) (body : List KStmt) (cur step : Int) : Nat → ExecResult (AlgKIRState V)
  | 0 => .ok st
  | rem + 1 =>
    match st.budget.tickStep with
    | .fault k => .fault k
    | .ok b1 =>
      let stIn := { st with env := (iv, .vI cur) :: st.env, budget := b1 }
      match evalAlgKStmts M stIn body with
      | .fault k => .fault k
      | .ok stAfter =>
        let stRestored := { stAfter with env := st.env }
        evalAlgKForIter M stRestored iv body (cur + step) step rem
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

/-! ### 5. Authoritative Executable Semantics for ML KernelIR (`evalMLKIR`) -/

/-- Local register array storage for tiled ML KernelIR execution (`KDeclArray`, `KArrayRef`). -/
abbrev LocalArrMem (V : Type) := List (String × List Nat × Array (KVal V))

def LocalArrMem.get? {V : Type} (m : LocalArrMem V) (nm : String) :
    Option (List Nat × Array (KVal V)) :=
  match m.find? (fun p => p.1 == nm) with
  | some (_, dims, arr) => some (dims, arr)
  | none => none

def LocalArrMem.set {V : Type} (m : LocalArrMem V) (nm : String) (dims : List Nat)
    (arr : Array (KVal V)) : LocalArrMem V :=
  match m with
  | [] => [(nm, dims, arr)]
  | (k, d, v) :: rest =>
    if k == nm then (k, dims, arr) :: rest
    else (k, d, v) :: LocalArrMem.set rest nm dims arr

def LocalArrMem.readAt {V : Type} (m : LocalArrMem V) (nm : String) (idxs : List Nat) :
    Option (KVal V) :=
  match m.get? nm with
  | some (dims, arr) =>
    match computeFlatOffset dims idxs with
    | some off => arr[off]?
    | none => none
  | none => none

def LocalArrMem.writeAt {V : Type} (m : LocalArrMem V) (nm : String) (idxs : List Nat)
    (v : KVal V) : Option (LocalArrMem V) :=
  match m.get? nm with
  | some (dims, arr) =>
    match computeFlatOffset dims idxs with
    | some off =>
      if h : off < arr.size then some (m.set nm dims (arr.set off v h))
      else none
    | none => none
  | none => none

structure MLKIRState (V : Type) where
  dims         : DimEnv
  inputs       : TensorMem V
  outputs      : TensorMem V
  env          : List (String × KVal V)
  arrs         : LocalArrMem V := []
  tensorShapes : List (String × List String)
  returned     : Bool := false

def MLKIRState.setVar {V : Type} (st : MLKIRState V) (nm : String) (v : KVal V) : MLKIRState V :=
  { st with env := (nm, v) :: st.env }

def MLKIRState.updateVar {V : Type} (st : MLKIRState V) (nm : String) (v : KVal V) : MLKIRState V :=
  let rec upd : List (String × KVal V) → List (String × KVal V)
    | [] => [(nm, v)]
    | (k, old) :: rest => if k == nm then (k, v) :: rest else (k, old) :: upd rest
  { st with env := upd st.env }

-- Authoritative executable ML KernelIR expression evaluator (lazy `select`, `&&`, `||`,
-- branch-local `letExpr`, exact `floordiv`/`mod` faults, local arrays, global loads).
mutual
def evalMLKExpr {V : Type} (M : ArithModel V) (st : MLKIRState V) (e : KExpr) :
    ExecResult (KVal V) :=
  match e with
  | .litF r => .ok (.vF (M.ofRat r))
  | .litI k => .ok (.vI k)
  | .litB b => .ok (.vB b)
  | .var nm =>
    match lookupAssoc st.env nm with
    | some v => .ok v
    | none =>
      match st.inputs.readAt nm 0 with
      | some v => .ok (.vF v)
      | none => .ok (.vI (Int.ofNat (st.dims.lookup nm)))
  | .arrayRef nm idxs =>
    match evalMLKIdxList M st idxs with
    | .fault k => .fault k
    | .ok ixVals =>
      match st.arrs.readAt nm ixVals with
      | some v => .ok v
      | none => .fault .boundsFault
  | .unop op arg _ =>
    match evalMLKExpr M st arg with
    | .fault k => .fault k
    | .ok av =>
      if op == "!" then
        match av with | .vB bv => .ok (.vB (!bv)) | _ => .fault .domainFault
      else if op == "f32" then
        match av with | .vI iv => .ok (.vF (M.ofInt iv)) | .vF fv => .ok (.vF fv) | _ => .fault .domainFault
      else if op == "i32" then
        match av with | .vF fv => .ok (.vI (M.toInt fv)) | .vI iv => .ok (.vI iv) | _ => .fault .domainFault
      else if op == "f16" || op == "bf16" || op == "stop_grad" then
        .ok av
      else
        match parseKUnOp op, av with
        | some uop, .vF fv =>
          match M.unop uop fv with | some r => .ok (.vF r) | none => .fault .domainFault
        | some .neg, .vI iv => .ok (.vI (-iv))
        | _, _ => .fault .domainFault
  | .binop op l r _ =>
    match evalMLKExpr M st l with
    | .fault k => .fault k
    | .ok lv =>
      if op == "&&" then
        match lv with
        | .vB false => .ok (.vB false)
        | .vB true =>
          match evalMLKExpr M st r with
          | .fault k => .fault k
          | .ok (.vB b) => .ok (.vB b)
          | .ok _ => .fault .domainFault
        | _ => .fault .domainFault
      else if op == "||" then
        match lv with
        | .vB true => .ok (.vB true)
        | .vB false =>
          match evalMLKExpr M st r with
          | .fault k => .fault k
          | .ok (.vB b) => .ok (.vB b)
          | .ok _ => .fault .domainFault
        | _ => .fault .domainFault
      else
        match evalMLKExpr M st r with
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
                match M.binop bop a b with | some res => .ok (.vF res) | none => .fault .domainFault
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
  | .fma a b c _ =>
    match evalMLKExpr M st a, evalMLKExpr M st b, evalMLKExpr M st c with
    | .ok (.vF va), .ok (.vF vb), .ok (.vF vc) =>
      match M.binop .mul va vb with
      | some vp => match M.binop .add vp vc with | some vr => .ok (.vF vr) | none => .fault .domainFault
      | none => .fault .domainFault
    | .fault k, _, _ => .fault k
    | _, .fault k, _ => .fault k
    | _, _, .fault k => .fault k
    | _, _, _ => .fault .domainFault
  | .select c t f =>
    match evalMLKExpr M st c with
    | .fault k => .fault k
    | .ok (.vB b) => if b then evalMLKExpr M st t else evalMLKExpr M st f
    | .ok _ => .fault .domainFault
  | .letExpr _ binds res =>
    match evalMLKLetBinds M st binds with
    | .fault k => .fault k
    | .ok stLoc => evalMLKExpr M stLoc res
  | .loadGmem tn off _ _ _ =>
    match evalMLKExpr M st off with
    | .fault k => .fault k
    | .ok (.vI idx) =>
      if idx < 0 then .fault .boundsFault
      else
        match st.inputs.readAt tn idx.toNat with
        | some v => .ok (.vF v)
        | none => .fault .boundsFault
    | .ok _ => .fault .domainFault
  | .safeIdx op e bd =>
    match evalMLKExpr M st e with
    | .fault k => .fault k
    | .ok (.vI ev) =>
      match evalMLKExpr M st bd with
      | .fault k => .fault k
      | .ok (.vI bdv) => .ok (.vI (Int.ofNat (evalSafeIdx op ev bdv.toNat)))
      | .ok _ => .fault .domainFault
    | .ok _ => .fault .domainFault
  | _ => .fault .domainFault
termination_by sizeOf e

def evalMLKIdxList {V : Type} (M : ArithModel V) (st : MLKIRState V) (es : List KExpr) :
    ExecResult (List Nat) :=
  match es with
  | [] => .ok []
  | ix :: rest =>
    match evalMLKExpr M st ix with
    | .fault k => .fault k
    | .ok (.vI i) =>
      if i < 0 then .fault .boundsFault
      else
        match evalMLKIdxList M st rest with
        | .fault k => .fault k
        | .ok vs => .ok (i.toNat :: vs)
    | .ok _ => .fault .domainFault
termination_by sizeOf es

def evalMLKLetBinds {V : Type} (M : ArithModel V) (st : MLKIRState V)
    (binds : List (String × DType × KExpr)) : ExecResult (MLKIRState V) :=
  match binds with
  | [] => .ok st
  | (nm, _, rhs) :: rest =>
    match evalMLKExpr M st rhs with
    | .fault k => .fault k
    | .ok v => evalMLKLetBinds M (st.setVar nm v) rest
termination_by sizeOf binds
end

def writeMLKLhs {V : Type} (M : ArithModel V) (st : MLKIRState V) (lhs : KExpr) (v : KVal V) :
    ExecResult (MLKIRState V) :=
  match lhs with
  | .var nm => .ok (st.updateVar nm v)
  | .arrayRef nm idxs =>
    match evalMLKIdxList M st idxs with
    | .fault k => .fault k
    | .ok ixVals =>
      match st.arrs.writeAt nm ixVals v with
      | some a' => .ok { st with arrs := a' }
      | none => .fault .boundsFault
  | _ => .fault .domainFault

def applyMLKMonoidInit {V : Type} (M : ArithModel V) :
    MLKIRState V → List MonoidKind → List KExpr → ExecResult (MLKIRState V)
  | st, [], _ => .ok st
  | st, .sum :: rest, v :: vs =>
    match writeMLKLhs M st v (.vF M.zero) with
    | .ok st' => applyMLKMonoidInit M st' rest vs
    | .fault k => .fault k
  | st, .max :: rest, v :: vs =>
    match writeMLKLhs M st v (.vF (M.ofRat ⟨-1000000000000000000000000000000, 1⟩)) with
    | .ok st' => applyMLKMonoidInit M st' rest vs
    | .fault k => .fault k
  | st, .min :: rest, v :: vs =>
    match writeMLKLhs M st v (.vF (M.ofRat ⟨1000000000000000000000000000000, 1⟩)) with
    | .ok st' => applyMLKMonoidInit M st' rest vs
    | .fault k => .fault k
  | st, .onlineLSE :: rest, vm :: vl :: vs =>
    match writeMLKLhs M st vm (.vF (M.ofRat ⟨-1000000000000000000000000000000, 1⟩)) with
    | .ok st1 =>
      match writeMLKLhs M st1 vl (.vF M.zero) with
      | .ok st2 => applyMLKMonoidInit M st2 rest vs
      | .fault k => .fault k
    | .fault k => .fault k
  | _, _, _ => .fault .domainFault

def applyMLKMonoidCombine {V : Type} (M : ArithModel V) :
    MLKIRState V → List MonoidKind → List KExpr → List KExpr → ExecResult (MLKIRState V)
  | st, [], _, _ => .ok st
  | st, .sum :: rest, d :: ds, s :: ss =>
    match evalMLKExpr M st d, evalMLKExpr M st s with
    | .ok (.vF vd), .ok (.vF vs) =>
      match M.binop .add vd vs with
      | some vr =>
        match writeMLKLhs M st d (.vF vr) with
        | .ok st' => applyMLKMonoidCombine M st' rest ds ss
        | .fault k => .fault k
      | none => .fault .domainFault
    | .fault k, _ => .fault k
    | _, .fault k => .fault k
    | _, _ => .fault .domainFault
  | st, .max :: rest, d :: ds, s :: ss =>
    match evalMLKExpr M st d, evalMLKExpr M st s with
    | .ok (.vF vd), .ok (.vF vs) =>
      match M.binop .max vd vs with
      | some vr =>
        match writeMLKLhs M st d (.vF vr) with
        | .ok st' => applyMLKMonoidCombine M st' rest ds ss
        | .fault k => .fault k
      | none => .fault .domainFault
    | .fault k, _ => .fault k
    | _, .fault k => .fault k
    | _, _ => .fault .domainFault
  | st, .min :: rest, d :: ds, s :: ss =>
    match evalMLKExpr M st d, evalMLKExpr M st s with
    | .ok (.vF vd), .ok (.vF vs) =>
      match M.binop .min vd vs with
      | some vr =>
        match writeMLKLhs M st d (.vF vr) with
        | .ok st' => applyMLKMonoidCombine M st' rest ds ss
        | .fault k => .fault k
      | none => .fault .domainFault
    | .fault k, _ => .fault k
    | _, .fault k => .fault k
    | _, _ => .fault .domainFault
  | st, .onlineLSE :: rest, dm :: dl :: ds, sm :: sl :: ss =>
    match evalMLKExpr M st dm, evalMLKExpr M st dl, evalMLKExpr M st sm, evalMLKExpr M st sl with
    | .ok (.vF m1), .ok (.vF l1), .ok (.vF m2), .ok (.vF l2) =>
      if M.cmp .eq l2 M.zero then applyMLKMonoidCombine M st rest ds ss
      else if M.cmp .eq l1 M.zero then
        match writeMLKLhs M st dm (.vF m2) with
        | .ok st1 =>
          match writeMLKLhs M st1 dl (.vF l2) with
          | .ok st2 => applyMLKMonoidCombine M st2 rest ds ss
          | .fault k => .fault k
        | .fault k => .fault k
      else
        match M.binop .max m1 m2 with
        | none => .fault .domainFault
        | some mn =>
          match M.binop .sub m1 mn, M.binop .sub m2 mn with
          | some d1, some d2 =>
            match M.unop .exp d1, M.unop .exp d2 with
            | some e1, some e2 =>
              match M.binop .mul l1 e1, M.binop .mul l2 e2 with
              | some p1, some p2 =>
                match M.binop .add p1 p2 with
                | some l' =>
                  match writeMLKLhs M st dm (.vF mn) with
                  | .ok st1 =>
                    match writeMLKLhs M st1 dl (.vF l') with
                    | .ok st2 => applyMLKMonoidCombine M st2 rest ds ss
                    | .fault k => .fault k
                  | .fault k => .fault k
                | none => .fault .domainFault
              | _, _ => .fault .domainFault
            | _, _ => .fault .domainFault
          | _, _ => .fault .domainFault
    | .fault k, _, _, _ => .fault k
    | _, .fault k, _, _ => .fault k
    | _, _, .fault k, _ => .fault k
    | _, _, _, .fault k => .fault k
    | _, _, _, _ => .fault .domainFault
  | _, _, _, _ => .fault .domainFault

-- Authoritative executable evaluator for sequential/CPU ML KernelIR statements.
mutual
def evalMLKStmt {V : Type} (M : ArithModel V) (st : MLKIRState V) (s : KStmt) :
    ExecResult (MLKIRState V) :=
  if st.returned then .ok st
  else
  match s with
  | .declScalar nm dt initOpt =>
    match initOpt with
    | none =>
      let dft : KVal V := match dt with | .i32 | .u64 => .vI 0 | .bool => .vB false | _ => .vF M.zero
      .ok (st.setVar nm dft)
    | some rhs =>
      match evalMLKExpr M st rhs with
      | .fault k => .fault k
      | .ok v => .ok (st.setVar nm v)
  | .declArray nm dt dims initOpt =>
    let total := shapeProd dims
    let initRes : ExecResult (KVal V) := match initOpt with
      | none =>
        .ok (match dt with | .i32 | .u64 => .vI 0 | .bool => .vB false | _ => .vF M.zero)
      | some e => evalMLKExpr M st e
    match initRes with
    | .fault k => .fault k
    | .ok iv => .ok { st with arrs := st.arrs.set nm dims (Array.replicate total iv) }
  | .assign lhs rhs =>
    match evalMLKExpr M st rhs with
    | .fault k => .fault k
    | .ok v => writeMLKLhs M st lhs v
  | .earlyReturn cond _ =>
    match evalMLKExpr M st cond with
    | .fault k => .fault k
    | .ok (.vB true) => .ok { st with returned := true }
    | .ok (.vB false) => .ok st
    | .ok _ => .fault .domainFault
  | .ifStmt cond _ tBody eBody =>
    match evalMLKExpr M st cond with
    | .fault k => .fault k
    | .ok (.vB cv) =>
      match (if cv then evalMLKStmts M st tBody else evalMLKStmts M st eBody) with
      | .fault k => .fault k
      | .ok st2 => .ok { st2 with env := st.env }
    | .ok _ => .fault .domainFault
  | .loop iv startE endE stepE body _ _ _ _ _ =>
    match evalMLKExpr M st startE with
    | .fault k => .fault k
    | .ok (.vI startI) =>
      match evalMLKExpr M st endE with
      | .fault k => .fault k
      | .ok (.vI endI) =>
        match evalMLKExpr M st stepE with
        | .fault k => .fault k
        | .ok (.vI stepI) =>
          match loopTripCount startI endI stepI with
          | none => .fault .domainFault
          | some trips => evalMLKLoopIter M st iv body startI stepI trips
        | .ok _ => .fault .domainFault
      | .ok _ => .fault .domainFault
    | .ok _ => .fault .domainFault
  | .storeGmem tn off rhs _ isAtomic _ _ =>
    match evalMLKExpr M st off with
    | .fault k => .fault k
    | .ok (.vI oi) =>
      if oi < 0 then .fault .boundsFault
      else
        match evalMLKExpr M st rhs with
        | .fault k => .fault k
        | .ok (.vF v) =>
          let offNat := oi.toNat
          let newValOpt :=
            if isAtomic then
              match st.outputs.readAt tn offNat with
              | some oldV => M.binop .add oldV v
              | none => none
            else some v
          match newValOpt with
          | none => .fault .domainFault
          | some nv =>
            match st.outputs.writeAt tn offNat nv with
            | none => .fault .boundsFault
            | some out' => .ok { st with outputs := out' }
        | .ok _ => .fault .domainFault
    | .ok _ => .fault .domainFault
  | .monoidInit km svars => applyMLKMonoidInit M st km.components svars
  | .monoidCombine km dvars svars _ => applyMLKMonoidCombine M st km.components dvars svars
  | .avx2DotAccum acc ltn loff rtn roff kLen _ _ _ =>
    match evalMLKExpr M st acc, evalMLKExpr M st loff, evalMLKExpr M st roff, evalMLKExpr M st kLen with
    | .ok (.vF a0), .ok (.vI lo), .ok (.vI ro), .ok (.vI kl) =>
      if lo < 0 || ro < 0 || kl < 0 then .fault .boundsFault
      else
        match st.inputs.get? ltn, st.inputs.get? rtn with
        | some lArr, some rArr =>
          let lBase := lo.toNat
          let rBase := ro.toNat
          let len := kl.toNat
          if lBase + len ≤ lArr.size && rBase + len ≤ rArr.size then
            let dotRes := (List.range len).foldlM (fun s k =>
              match M.binop .mul (lArr.getD (lBase + k) M.zero) (rArr.getD (rBase + k) M.zero) with
              | some p => M.binop .add s p
              | none => none) M.zero
            match dotRes with
            | none => .fault .domainFault
            | some dv =>
              match M.binop .add a0 dv with
              | some nv => writeMLKLhs M st acc (.vF nv)
              | none => .fault .domainFault
          else .fault .boundsFault
        | _, _ => .fault .boundsFault
    | .fault k, _, _, _ => .fault k
    | _, .fault k, _, _ => .fault k
    | _, _, .fault k, _ => .fault k
    | _, _, _, .fault k => .fault k
    | _, _, _, _ => .fault .domainFault
  | .ctaBarrier => .ok st
  | _ => .fault .domainFault
termination_by (sizeOf s, 0)

def evalMLKLoopIter {V : Type} (M : ArithModel V) (st : MLKIRState V)
    (iv : String) (body : List KStmt) (cur step : Int) : Nat → ExecResult (MLKIRState V)
  | 0 => .ok st
  | rem + 1 =>
    if st.returned then .ok st
    else
      let stIn := st.setVar iv (.vI cur)
      match evalMLKStmts M stIn body with
      | .fault k => .fault k
      | .ok stAfter =>
        evalMLKLoopIter M { stAfter with env := st.env } iv body (cur + step) step rem
termination_by rem => (sizeOf body, rem + 1)

def evalMLKStmts {V : Type} (M : ArithModel V) (st : MLKIRState V) :
    List KStmt → ExecResult (MLKIRState V)
  | [] => .ok st
  | s :: rest =>
    match evalMLKStmt M st s with
    | .fault k => .fault k
    | .ok st1 => evalMLKStmts M st1 rest
termination_by ss => (sizeOf ss, 0)
end

/-- Top-level executable ML KernelIR semantics returning final output tensors. -/
def evalMLKIR {V : Type} (M : ArithModel V) (kir : KProgram) (st : MLKIRState V) :
    ExecResult (TensorMem V) :=
  match evalMLKStmts M st kir.body with
  | .fault k => .fault k
  | .ok st' => .ok st'.outputs

/-- **General Loop Trip-Count Equivalence**: `loopTripCount 0 (Int.ofNat n) 1 = some n`. -/
theorem loopTripCount_unit (n : Nat) : loopTripCount 0 (Int.ofNat n) 1 = some n := by
  unfold loopTripCount
  cases n with
  | zero => simp
  | succ m =>
    have h1 : ¬ ((1 : Int) ≤ 0) := by omega
    have h2 : ¬ ((Int.ofNat (m + 1) : Int) ≤ 0) := by
      change ¬ ((↑(m + 1) : Int) ≤ 0); omega
    simp only [h1, h2, ↓reduceIte, Int.sub_zero, Int.ediv_one]
    congr 1
    change (((↑(m + 1) : Int) - 1 + 1).toNat) = m + 1
    omega

/-- **General Tiled-Loop Iteration Equivalence Theorem**:
    Iterating a stateful step function `stepFn : σ → Nat → ExecResult σ` over `0 .. N` in
    contiguous tiles of ANY size `B > 0` (outer `base = 0, B, 2B, ...`, inner `r = 0 .. min(base+B, N) - base`)
    produces the EXACT SAME result as flat iteration `0 .. N` with stride 1! -/
def runRangeM {σ : Type} (f : σ → Nat → ExecResult σ) (st : σ) (start : Nat) :
    Nat → ExecResult σ
  | 0 => .ok st
  | k + 1 =>
    match f st start with
    | .fault e => .fault e
    | .ok st' => runRangeM f st' (start + 1) k

theorem runRangeM_add {σ : Type} (f : σ → Nat → ExecResult σ) :
    ∀ (a b start : Nat) (st : σ),
      runRangeM f st start (a + b) =
      match runRangeM f st start a with
      | .fault e => .fault e
      | .ok st' => runRangeM f st' (start + a) b
  | 0, b, start, st => by simp [runRangeM]
  | a + 1, b, start, st => by
    have hEq : a + 1 + b = (a + b) + 1 := by omega
    rw [hEq]
    dsimp only [runRangeM]
    cases hf : f st start with
    | fault e => rfl
    | ok st' =>
      dsimp only
      have ih := runRangeM_add f a b (start + 1) st'
      rw [ih]
      have hIdx : start + 1 + a = start + (a + 1) := by omega
      rw [hIdx]

def runTiledRangeM {σ : Type} (f : σ → Nat → ExecResult σ) (B N : Nat) (st : σ)
    (base : Nat) : Nat → ExecResult σ
  | 0 => .ok st
  | tiles + 1 =>
    match runRangeM f st base (min (base + B) N - base) with
    | .fault e => .fault e
    | .ok st' => runTiledRangeM f B N st' (base + B) tiles

theorem runTiledRangeM_eq_runRangeM {σ : Type} (f : σ → Nat → ExecResult σ) (B N : Nat)
    (hB : B > 0) :
    ∀ (tiles base : Nat) (st : σ),
      base ≤ N → N ≤ base + tiles * B →
      runTiledRangeM f B N st base tiles = runRangeM f st base (N - base)
  | 0, base, st, hLe, hCov => by
    have hEq : base = N := by omega
    subst hEq; simp [runTiledRangeM, runRangeM]
  | t + 1, base, st, hLe, hCov => by
    unfold runTiledRangeM
    by_cases hFull : base + B ≤ N
    · have hLen : min (base + B) N - base = B := by omega
      rw [hLen]
      have hSplit : N - base = B + (N - (base + B)) := by omega
      rw [hSplit, runRangeM_add]
      cases h1 : runRangeM f st base B with
      | fault e => rfl
      | ok st' =>
        dsimp only
        exact runTiledRangeM_eq_runRangeM f B N hB t (base + B) st' hFull (by
          have : (t + 1) * B = B + t * B := by rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
          omega)
    · have hLen : min (base + B) N - base = N - base := by omega
      rw [hLen]
      cases h1 : runRangeM f st base (N - base) with
      | fault e => rfl
      | ok st' =>
        dsimp only
        have hRemZero : ∀ (k bb : Nat) (s0 : σ), N ≤ bb → runTiledRangeM f B N s0 bb k = .ok s0 := by
          intro k
          induction k with
          | zero => intro bb s0 _; rfl
          | succ k' ihk =>
            intro bb s0 hge
            unfold runTiledRangeM
            have h0 : min (bb + B) N - bb = 0 := by omega
            rw [h0]; simp only [runRangeM]
            exact ihk (bb + B) s0 (by omega)
        exact hRemZero t (base + B) st' (by omega)

/-- **Split-K Disjoint Partition Coverage Theorem**:
    For any K-tile count `nk` and Split-K factor `sk > 0`, partitioning `[0, nk)` into
    `per = (nk + sk - 1) / sk` tiles per `blockIdx.z ∈ [0, sk)` assigns EVERY tile index
    `k < nk` to a UNIQUE Split-K partition `z < sk` (`beg ≤ k < min (beg + per) nk`).
    Establishes that summing partial dot products across `blockIdx.z` via `atomicAdd`
    covers every K-tile once and only once with zero duplicates and zero omissions! -/
theorem splitK_partition_disjoint_cover (nk sk : Nat) (hsk : sk > 0) (k : Nat) (hk : k < nk) :
    let per := (nk + sk - 1) / sk
    ∃ z : Nat,
      (z < sk ∧ z * per ≤ k ∧ k < min (z * per + per) nk) ∧
      (∀ z' : Nat, (z' < sk ∧ z' * per ≤ k ∧ k < min (z' * per + per) nk) → z' = z) := by
  dsimp only
  have hperPos : (nk + sk - 1) / sk > 0 := Nat.div_pos (by omega) hsk
  have hCover : nk ≤ sk * ((nk + sk - 1) / sk) := by
    have hmod := Nat.div_add_mod (nk + sk - 1) sk
    have hlt := Nat.mod_lt (nk + sk - 1) hsk
    omega
  generalize hperDef : (nk + sk - 1) / sk = per at hperPos hCover ⊢
  refine ⟨k / per, ?_, ?_⟩
  · refine ⟨?_, ?_, ?_⟩
    · exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)
    · have := Nat.div_add_mod k per
      rw [Nat.mul_comm] at this
      omega
    · have hlt := Nat.mod_lt k hperPos
      have := Nat.div_add_mod k per
      rw [Nat.mul_comm] at this
      omega
  · intro z ⟨_, hlo, hhi⟩
    have hhi' : k < z * per + per := by omega
    have hdiv := Nat.div_add_mod k per
    have hmod := Nat.mod_lt k hperPos
    rw [Nat.mul_comm] at hdiv
    have hq1 : z ≤ k / per := by
      apply Nat.le_of_not_lt; intro hlt
      have hle : k / per + 1 ≤ z := by omega
      have hmul : (k / per + 1) * per ≤ z * per := Nat.mul_le_mul_right per hle
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
    have hq2 : k / per ≤ z := by
      apply Nat.le_of_not_lt; intro hlt
      have hle : z + 1 ≤ k / per := by omega
      have hmul : (z + 1) * per ≤ (k / per) * per := Nat.mul_le_mul_right per hle
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
    omega

/-! ### 5. P2-13 Area 2: Register-Packed (`reg_pack`) & Vectorised Epilogue Formal Model -/

/-- Packed register-to-global-memory epilogue dtype & width families. -/
inductive RegPackDType where
  | bf16x2      -- 32-bit packed 2×BF16 (`bean_pack_bf16x2` / `reg_pack`)
  | f16x2       -- 32-bit packed 2×FP16 (`bean_pack_f16x2` / `reg_pack`)
  | f8e4m3x4    -- 32-bit packed 4×FP8 E4M3 (`uint32_t`)
  | f8e5m2x4    -- 32-bit packed 4×FP8 E5M2 (`uint32_t`)
  | f32x4       -- 128-bit coalesced 4×FP32 (`float4`)
  | bf16x8      -- 128-bit coalesced 8×BF16 (`uint4`)
  | f16x8       -- 128-bit coalesced 8×FP16 (`uint4`)
  | f8e4m3x16   -- 128-bit coalesced 16×FP8 E4M3 (`uint4`)
  | f8e5m2x16   -- 128-bit coalesced 16×FP8 E5M2 (`uint4`)
  deriving DecidableEq, Repr

def RegPackDType.lanes : RegPackDType → Nat
  | .bf16x2    => 2
  | .f16x2     => 2
  | .f8e4m3x4  => 4
  | .f8e5m2x4  => 4
  | .f32x4     => 4
  | .bf16x8    => 8
  | .f16x8     => 8
  | .f8e4m3x16 => 16
  | .f8e5m2x16 => 16

def RegPackDType.elemBits : RegPackDType → Nat
  | .bf16x2 | .f16x2 | .bf16x8 | .f16x8 => 16
  | .f8e4m3x4 | .f8e5m2x4 | .f8e4m3x16 | .f8e5m2x16 => 8
  | .f32x4 => 32

def RegPackDType.storeBits (d : RegPackDType) : Nat :=
  d.lanes * d.elemBits

/-- Formal specification of a register-packed / vectorised MMA epilogue extracted from
    `KProgram` & emitted target code. -/
structure RegPackEpilogueSpec where
  outputTensor           : String
  packDType              : RegPackDType
  laneMapping            : List Nat       -- Lane indices written to packed slots `[0, 1, ..., W-1]`
  vecWidth               : Nat
  storeWidthBits         : Nat            -- Must be 32 or 128 and equal `packDType.storeBits`
  hasAlignmentGuard      : Bool           -- Checks `ptr % (storeWidthBits/8) == 0 && N % W == 0`
  hasScalarTailFallback  : Bool           -- Scalar elementwise fallback for unaligned/odd tail columns
  mBoundGuarded          : Bool           -- `gm < M` check prevents vertical OOB
  nBoundGuarded          : Bool           -- `gn < N` check prevents horizontal OOB
  targetHasPackIntrinsic : Bool           -- Emitted target uses genuine packed store/cvt intrinsic
  deriving DecidableEq, Repr, BEq

/-- Exact identity lane-mapping check: `laneMapping` MUST be `[0, 1, ..., W - 1]`.
    Rejects swapped lanes (`[1, 0]`), duplicated lanes (`[0, 0]`), and truncated lanes! -/
def checkRegPackLaneIdentity (W : Nat) (laneMapping : List Nat) : Bool :=
  (W > 0) && (laneMapping == List.range W)

/-- **Register-Pack Lane Bijection Theorem**:
    Whenever `checkRegPackLaneIdentity W laneMapping = true`, `laneMapping` is an exact
    identity bijection on `[0, W)`: every logical lane `i < W` maps to slot `i`, no two
    distinct slots share a lane, and no lane is dropped or swapped! -/
theorem regPack_lane_bijection (W : Nat) (laneMapping : List Nat)
    (h : checkRegPackLaneIdentity W laneMapping = true) :
    W > 0 ∧
    laneMapping.length = W ∧
    (∀ i, i < W → laneMapping[i]? = some i) ∧
    (∀ i j, i < W → j < W → laneMapping[i]? = laneMapping[j]? → i = j) := by
  unfold checkRegPackLaneIdentity at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  rcases h with ⟨hW, hEq⟩
  subst hEq
  refine ⟨hW, List.length_range, ?_, ?_⟩
  · intro i hi
    simp [List.getElem?_range hi]
  · intro i j hi hj heq
    rw [List.getElem?_range hi, List.getElem?_range hj] at heq
    injection heq

/-- **Register-Pack Bounds Safety & Complete Store Coverage Theorem**:
    For any vector pack width `W > 0` and row length `N`, EVERY in-bounds column `col < N`
    is covered either by an aligned in-bounds vector pack (`vecIdx = col / W`, `lane = col % W`,
    `vecIdx * W + lane = col`, and `(vecIdx + 1) * W ≤ N` — strictly zero horizontal OOB!)
    OR by the scalar tail fallback (`(N / W) * W ≤ col < N`) — strictly zero dropped elements! -/
theorem regPack_store_bounds_and_coverage (W N col : Nat) (hW : W > 0) (hCol : col < N) :
    (col < (N / W) * W ∧
      (col / W) * W + (col % W) = col ∧
      (col / W) * W + W ≤ N ∧
      col % W < W) ∨
    ((N / W) * W ≤ col ∧ col < N) := by
  by_cases hInVec : col < (N / W) * W
  · left
    have hDivMod : (col / W) * W + col % W = col := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod col W
    have hMod : col % W < W := Nat.mod_lt col hW
    have hVecLt : col / W < N / W := by
      apply Nat.div_lt_of_lt_mul
      rw [Nat.mul_comm]
      exact hInVec
    have hStepLe : (col / W + 1) * W ≤ (N / W) * W :=
      Nat.mul_le_mul_right W (Nat.succ_le_of_lt hVecLt)
    have hMulLeN : (N / W) * W ≤ N := by
      rw [Nat.mul_comm]; exact Nat.mul_div_le N W
    rw [Nat.add_mul, Nat.one_mul] at hStepLe
    exact ⟨hInVec, hDivMod, Nat.le_trans hStepLe hMulLeN, hMod⟩
  · right
    exact ⟨Nat.le_of_not_lt hInVec, hCol⟩

/-- Decidable validator for register-packed / vectorised epilogues.
    Fails closed on swapped/duplicated lanes, mismatched vector/store bit width, missing
    alignment guard, dropped scalar tail fallback, missing M/N bounds guards, or missing
    target packing intrinsic! -/
def validateRegPackEpilogue (s : RegPackEpilogueSpec) : Bool :=
  !s.outputTensor.isEmpty &&
  (s.vecWidth == s.packDType.lanes) &&
  (s.storeWidthBits == s.packDType.storeBits) &&
  (s.storeWidthBits == 32 || s.storeWidthBits == 128) &&
  checkRegPackLaneIdentity s.vecWidth s.laneMapping &&
  s.hasAlignmentGuard &&
  s.hasScalarTailFallback &&
  s.mBoundGuarded &&
  s.nBoundGuarded &&
  s.targetHasPackIntrinsic

theorem validateRegPackEpilogue_sound (s : RegPackEpilogueSpec)
    (h : validateRegPackEpilogue s = true) :
    s.vecWidth = s.packDType.lanes ∧
    s.vecWidth > 0 ∧
    (s.storeWidthBits = 32 ∨ s.storeWidthBits = 128) ∧
    (∀ i, i < s.vecWidth → s.laneMapping[i]? = some i) ∧
    s.hasAlignmentGuard = true ∧
    s.hasScalarTailFallback = true ∧
    s.mBoundGuarded = true ∧
    s.nBoundGuarded = true ∧
    s.targetHasPackIntrinsic = true ∧
    (∀ N col, col < N →
      (col < (N / s.vecWidth) * s.vecWidth ∧
        (col / s.vecWidth) * s.vecWidth + (col % s.vecWidth) = col ∧
        (col / s.vecWidth) * s.vecWidth + s.vecWidth ≤ N ∧
        col % s.vecWidth < s.vecWidth) ∨
      ((N / s.vecWidth) * s.vecWidth ≤ col ∧ col < N)) := by
  unfold validateRegPackEpilogue at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hW⟩, _⟩, hBits⟩, hLanes⟩, hAl⟩, hTail⟩, hM⟩, hN⟩, hInt⟩
  have hBij := regPack_lane_bijection s.vecWidth s.laneMapping hLanes
  exact ⟨hW, hBij.1, hBits, hBij.2.2.1, hAl, hTail, hM, hN, hInt,
    fun N col hCol => regPack_store_bounds_and_coverage s.vecWidth N col hBij.1 hCol⟩

/-! ### 6. P2-13 Area 6: Explicit FP8 Numerical & ISA Contracts (`FP8Contract`) -/

/-- OCP FP8 format families (`E4M3FN`: max finite 448, no Inf; `E5M2`: max finite 57344, has Inf). -/
inductive FP8Format where
  | e4m3fn
  | e5m2
  deriving DecidableEq, Repr

def FP8Format.maxFiniteInt : FP8Format → Nat
  | .e4m3fn => 448
  | .e5m2   => 57344

def FP8Format.hasInf : FP8Format → Bool
  | .e4m3fn => false
  | .e5m2   => true

def FP8Format.expBits : FP8Format → Nat
  | .e4m3fn => 4
  | .e5m2   => 5

def FP8Format.mantBits : FP8Format → Nat
  | .e4m3fn => 3
  | .e5m2   => 2

def FP8Format.toDType : FP8Format → DType
  | .e4m3fn => .f8e4m3
  | .e5m2   => .f8e5m2

def FP8Format.toMmaPrecTag : FP8Format → PrecisionTag
  | .e4m3fn => .tcMmaF8E4M3
  | .e5m2   => .tcMmaF8E5M2

theorem fp8_format_e4m3fn_spec :
    FP8Format.e4m3fn.maxFiniteInt = 448 ∧
    FP8Format.e4m3fn.hasInf = false ∧
    FP8Format.e4m3fn.expBits = 4 ∧
    FP8Format.e4m3fn.mantBits = 3 := by
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem fp8_format_e5m2_spec :
    FP8Format.e5m2.maxFiniteInt = 57344 ∧
    FP8Format.e5m2.hasInf = true ∧
    FP8Format.e5m2.expBits = 5 ∧
    FP8Format.e5m2.mantBits = 2 := by
  exact ⟨rfl, rfl, rfl, rfl⟩

inductive FP8ScaleGranularity where
  | tensor
  | row
  | block_1x128
  | block_128x128
  deriving DecidableEq, Repr

inductive FP8RoundingMode where
  | rn_satfinite
  | rn_nonsat
  | rtz
  deriving DecidableEq, Repr

inductive FP8AccumDtype where
  | f32
  | f16
  | bf16
  deriving DecidableEq, Repr

/-- Scale validity policy: Bean FORBIDS silent clamping of `scale <= 0 / NaN / Inf`! -/
inductive InvalidScalePolicy where
  | reject_or_nan
  | silent_clamp
  deriving DecidableEq, Repr

structure FP8Contract where
  fmtA                   : FP8Format
  fmtB                   : FP8Format
  granularity            : FP8ScaleGranularity
  rounding               : FP8RoundingMode := .rn_satfinite
  accumDType             : FP8AccumDtype := .f32
  invalidScalePolicy     : InvalidScalePolicy := .reject_or_nan
  targetSmArch           : Nat := 89
  usesNativeM16N8K32     : Bool := true
  hasPortableLutFallback : Bool := true
  kBlockSize             : Nat := 128
  kDim                   : Nat := 128
  mDim                   : Nat := 128
  nDim                   : Nat := 128
  emittedPtxFmtA         : Option FP8Format := none
  emittedPtxFmtB         : Option FP8Format := none
  emittedSilentClamp     : Bool := false
  fpContract             : FPContract := FPContract.lowPrecStandard
  deriving DecidableEq, Repr, BEq

/-- **FP8 Block-Scale Partition Coverage Theorem**:
    For block size `kBlock > 0` (e.g. DeepSeek-style `kBlock = 128`) and any `K > 0`,
    every reduction coordinate `k < K` belongs to a UNIQUE block `b < (K + kBlock - 1) / kBlock`
    satisfying `b * kBlock ≤ k < min ((b + 1) * kBlock) K`. -/
theorem fp8_block_scale_cover (K kBlock k : Nat) (hB : kBlock > 0) (hk : k < K) :
    let nBlocks := (K + kBlock - 1) / kBlock
    ∃ b : Nat,
      (b < nBlocks ∧ b * kBlock ≤ k ∧ k < min ((b + 1) * kBlock) K) ∧
      (∀ b' : Nat, (b' < nBlocks ∧ b' * kBlock ≤ k ∧ k < min ((b' + 1) * kBlock) K) → b' = b) := by
  dsimp only
  have hCov : K ≤ ((K + kBlock - 1) / kBlock) * kBlock := by
    have h1 := Nat.div_add_mod (K + kBlock - 1) kBlock
    have h2 := Nat.mod_lt (K + kBlock - 1) hB
    rw [Nat.mul_comm] at h1
    omega
  refine ⟨k / kBlock, ?_, ?_⟩
  · refine ⟨?_, ?_, ?_⟩
    · exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)
    · have h1 := Nat.div_add_mod k kBlock; rw [Nat.mul_comm] at h1; omega
    · have h1 := Nat.div_add_mod k kBlock; have h2 := Nat.mod_lt k hB
      rw [Nat.mul_comm] at h1; rw [Nat.add_mul, Nat.one_mul]; omega
  · intro b' ⟨_, hlo, hhi⟩
    have hhi' : k < (b' + 1) * kBlock := by omega
    rw [Nat.add_mul, Nat.one_mul] at hhi'
    have hdiv := Nat.div_add_mod k kBlock
    have hmod := Nat.mod_lt k hB
    rw [Nat.mul_comm] at hdiv
    have h1 : b' ≤ k / kBlock := by
      apply Nat.le_of_not_lt; intro hlt
      have hm := Nat.mul_le_mul_right kBlock (Nat.succ_le_of_lt hlt)
      rw [Nat.succ_mul] at hm; omega
    have h2 : k / kBlock ≤ b' := by
      apply Nat.le_of_not_lt; intro hlt
      have hm := Nat.mul_le_mul_right kBlock (Nat.succ_le_of_lt hlt)
      rw [Nat.succ_mul] at hm; omega
    omega

/-- Fail-closed FP8 numerical & ISA contract validator.
    Enforces:
      1. FP32 accumulation (`accumDType == .f32`),
      2. OCP finite-saturating RNE (`rounding == .rn_satfinite`),
      3. Strict invalid-scale rejection / NaN propagation (`invalidScalePolicy == .reject_or_nan`
         and zero silent clamping in emitted code),
      4. Architecture/ISA legality (`m16n8k32` requires `sm_89+`; `<sm_89` requires portable LUT fallback),
      5. Exact dtype-pair correspondence between contract `(fmtA, fmtB)` and emitted PTX,
      6. Explicit `FPContract` permission for FP8 TC-MMA tags (rejects `.exact` / `.ieeeF32`),
      7. Positive dimensions & `kBlockSize == 128` for `block_1x128` / `block_128x128`! -/
def validateFP8Contract (c : FP8Contract) : Bool :=
  (c.accumDType == .f32) &&
  (c.rounding == .rn_satfinite) &&
  (c.invalidScalePolicy == .reject_or_nan) &&
  (!c.emittedSilentClamp) &&
  (!c.usesNativeM16N8K32 || c.targetSmArch ≥ 89) &&
  (c.targetSmArch ≥ 89 || c.hasPortableLutFallback) &&
  (match c.emittedPtxFmtA with | some fa => fa == c.fmtA | none => true) &&
  (match c.emittedPtxFmtB with | some fb => fb == c.fmtB | none => true) &&
  c.fpContract.permits c.fmtA.toMmaPrecTag &&
  c.fpContract.permits c.fmtB.toMmaPrecTag &&
  (c.mDim > 0) && (c.nDim > 0) && (c.kDim > 0) &&
  (match c.granularity with
   | .block_1x128 | .block_128x128 => c.kBlockSize == 128
   | .tensor | .row => c.kBlockSize > 0)

theorem validateFP8Contract_sound (c : FP8Contract) (h : validateFP8Contract c = true) :
    c.accumDType = .f32 ∧
    c.rounding = .rn_satfinite ∧
    c.invalidScalePolicy = .reject_or_nan ∧
    c.emittedSilentClamp = false ∧
    (c.usesNativeM16N8K32 = true → c.targetSmArch ≥ 89) ∧
    (c.targetSmArch < 89 → c.hasPortableLutFallback = true) ∧
    (∀ fa, c.emittedPtxFmtA = some fa → fa = c.fmtA) ∧
    (∀ fb, c.emittedPtxFmtB = some fb → fb = c.fmtB) ∧
    c.fpContract.permits c.fmtA.toMmaPrecTag = true ∧
    c.fpContract.permits c.fmtB.toMmaPrecTag = true ∧
    c.kDim > 0 ∧
    ((c.granularity = .block_1x128 ∨ c.granularity = .block_128x128) →
      c.kBlockSize = 128 ∧
      ∀ k, k < c.kDim →
        let nB := (c.kDim + 127) / 128
        ∃ b, (b < nB ∧ b * 128 ≤ k ∧ k < min ((b + 1) * 128) c.kDim) ∧
             (∀ b', (b' < nB ∧ b' * 128 ≤ k ∧ k < min ((b' + 1) * 128) c.kDim) → b' = b)) := by
  unfold validateFP8Contract at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hAcc, hRnd⟩, hPol⟩, hNoClamp⟩, hIsa⟩, hLut⟩, hFmtA⟩, hFmtB⟩, hFpA⟩, hFpB⟩, _⟩, _⟩, hKPos⟩, hBlk⟩
  refine ⟨beq_iff_eq.mp hAcc, beq_iff_eq.mp hRnd, beq_iff_eq.mp hPol, hNoClamp, ?_, ?_, ?_, ?_, hFpA, hFpB, hKPos, ?_⟩
  · intro hNat
    cases hIsa with
    | inl hF => rw [hNat] at hF; cases hF
    | inr hGe => exact hGe
  · intro hLt
    cases hLut with
    | inl hGe => omega
    | inr hOk => exact hOk
  · intro fa hEq
    rw [hEq] at hFmtA; exact beq_iff_eq.mp hFmtA
  · intro fb hEq
    rw [hEq] at hFmtB; exact beq_iff_eq.mp hFmtB
  · intro hGran
    have hKb : c.kBlockSize = 128 := by
      rcases hGran with h1 | h2
      · rw [h1] at hBlk; exact beq_iff_eq.mp hBlk
      · rw [h2] at hBlk; exact beq_iff_eq.mp hBlk
    refine ⟨hKb, fun k hk => ?_⟩
    exact fp8_block_scale_cover c.kDim 128 k (by omega) hk

/-! ### 7. P2-13 Area 1: Multi-Output 2-Contract Pattern-4 Attention Backward Formal Model -/

/-- A single contraction stage inside a Pattern-4 backward kernel (e.g. `S^T = K @ Q^T`,
    `dP^T = V @ dO^T`, `dV += P^T @ dO`, `dK += dS^T @ Q`). -/
structure P4BwdContractChain where
  tag       : String   -- e.g. "S_T", "dP_T", "dV_mma", "dK_mma"
  lhsTensor : String
  rhsTensor : String
  kDim      : String
  present   : Bool
  deriving DecidableEq, Repr, BEq

/-- Per-output specification in a multi-output Pattern-4 backward kernel (`dK`, `dV`, or `dQ`). -/
structure P4BwdOutputSpec where
  outputTensor     : String
  accZeroInit      : Bool     -- Accumulator array zero-initialized before reduction loop
  hasActiveStore   : Bool     -- Executable store writes to `outputTensor`
  isAtomic         : Bool     -- `false` when `gqa_group_fold` eliminates cross-head races
  mmaChainTag      : String   -- Producing MMA chain tag (`"dK_mma"` / `"dV_mma"` / `"dQ_mma"`)
  deriving DecidableEq, Repr, BEq

/-- Complete specification of a 1-output (`dQ`) or 2-output fused (`dK + dV`) 2-contract
    register-resident Pattern-4 attention backward kernel. -/
structure P4BwdMultiOutputSpec where
  kernelName        : String
  outputs           : List P4BwdOutputSpec       -- 1 for dQ; 2 distinct (`dK`, `dV`) for fused dKV
  scoreContracts    : List P4BwdContractChain    -- Must contain BOTH `S`/`S^T` and `dP`/`dP^T`!
  updateContracts   : List P4BwdContractChain    -- One per output (`dV_mma`, `dK_mma`, or `dQ_mma`)
  outerDim          : Nat                        -- `N` for dQ, `M` for dKV
  outerTile         : Nat                        -- `BR` for dQ, `BC` for dKV
  gridX             : Nat                        -- Number of CTAs along outer dim
  gqaGroupFolded    : Bool                       -- True when GQA heads are folded inside the CTA
  gqaGroupSize      : Nat := 1                   -- `Hq / Hkv` (must be ≥ 1)
  deriving DecidableEq, Repr, BEq

def listStringsPairwiseDistinct : List String → Bool
  | [] => true
  | x :: xs => !(xs.contains x) && listStringsPairwiseDistinct xs

theorem listStringsPairwiseDistinct_sound :
    ∀ (xs : List String), listStringsPairwiseDistinct xs = true → xs.Nodup
  | [], _ => List.nodup_nil
  | x :: xs, h => by
    unfold listStringsPairwiseDistinct at h
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
    refine List.nodup_cons.mpr ⟨?_, listStringsPairwiseDistinct_sound xs h.2⟩
    intro hMem
    have hc : xs.contains x = true := List.elem_eq_true_of_mem hMem
    rw [hc] at h; cases h.1

/-- Master decidable validator for multi-output 2-contract register-resident Pattern-4
    attention backward kernels (`gqa_bwd_dq`, fused `gqa_bwd_dkv`).
    Fails closed if:
      - Outputs are empty or share a duplicate tensor name (output disjointness violated),
      - Either output drops its store or accumulator zero-reset,
      - Fewer than 2 distinct score contractions (`S`/`S^T` and `dP`/`dP^T`) are present,
      - Any output lacks its corresponding present update MMA chain (`dV`/`dK`/`dQ`),
      - Outer tile grid `gridX * outerTile < outerDim` (incomplete tile coverage!),
      - GQA group fold claims non-atomic output with `gqaGroupSize == 0`. -/
def validateP4BwdMultiOutput (s : P4BwdMultiOutputSpec) : Bool :=
  !s.outputs.isEmpty &&
  listStringsPairwiseDistinct (s.outputs.map (·.outputTensor)) &&
  s.outputs.all (fun o =>
    !o.outputTensor.isEmpty &&
    o.accZeroInit &&
    o.hasActiveStore &&
    s.updateContracts.any (fun u => u.tag == o.mmaChainTag && u.present && !u.lhsTensor.isEmpty && !u.rhsTensor.isEmpty && !u.kDim.isEmpty)) &&
  (s.scoreContracts.length ≥ 2) &&
  listStringsPairwiseDistinct (s.scoreContracts.map (·.tag)) &&
  s.scoreContracts.all (fun sc => sc.present && !sc.lhsTensor.isEmpty && !sc.rhsTensor.isEmpty && !sc.kDim.isEmpty) &&
  (s.outerTile > 0) &&
  (s.outerDim > 0) &&
  (s.gridX * s.outerTile ≥ s.outerDim) &&
  (s.gqaGroupSize > 0) &&
  (!s.gqaGroupFolded || s.outputs.all (fun o => !o.isAtomic))

theorem validateP4BwdMultiOutput_sound (s : P4BwdMultiOutputSpec)
    (h : validateP4BwdMultiOutput s = true) :
    (s.outputs.map (·.outputTensor)).Nodup ∧
    (∀ o ∈ s.outputs,
      o.accZeroInit = true ∧
      o.hasActiveStore = true ∧
      ∃ u ∈ s.updateContracts, u.tag = o.mmaChainTag ∧ u.present = true) ∧
    (s.scoreContracts.length ≥ 2 ∧ (s.scoreContracts.map (·.tag)).Nodup ∧
      ∀ sc ∈ s.scoreContracts, sc.present = true) ∧
    (∀ idx, idx < s.outerDim →
      idx / s.outerTile < s.gridX ∧
      idx % s.outerTile < s.outerTile ∧
      (idx / s.outerTile) * s.outerTile + (idx % s.outerTile) = idx) := by
  unfold validateP4BwdMultiOutput at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hOutNodup⟩, hOuts⟩, hScLen⟩, hScNodup⟩, hScAll⟩, hTilePos⟩, _⟩, hCov⟩, _⟩, _⟩
  refine ⟨listStringsPairwiseDistinct_sound _ hOutNodup, ?_, ⟨hScLen, listStringsPairwiseDistinct_sound _ hScNodup, ?_⟩, ?_⟩
  · intro o ho
    have hO := List.all_eq_true.mp hOuts o ho
    simp only [Bool.and_eq_true] at hO
    rcases hO with ⟨⟨⟨_, hInit⟩, hSt⟩, hUpd⟩
    rcases List.any_eq_true.mp hUpd with ⟨u, huMem, huCond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at huCond
    exact ⟨hInit, hSt, u, huMem, huCond.1.1.1.1, huCond.1.1.1.2⟩
  · intro sc hsc
    have hS := List.all_eq_true.mp hScAll sc hsc
    simp only [Bool.and_eq_true] at hS
    exact hS.1.1.1
  · intro idx hIdx
    have hLtMul : idx < s.gridX * s.outerTile := Nat.lt_of_lt_of_le hIdx hCov
    refine ⟨Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hLtMul), Nat.mod_lt idx hTilePos, ?_⟩
    rw [Nat.mul_comm]; exact Nat.div_add_mod idx s.outerTile

end Bean.Verified
