import Bean.Verified.Val
import Bean.Verified.SrcAST
import Bean.Verified.Bytecode

/-!
# Bean.Verified.AlgValidator — Verified Translation Validator & Soundness Theorem for Algorithmic Bytecode

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero custom axioms).
Proves **machine-checked semantic equivalence** between ANY Bean Algorithmic AST
(`SrcAlgProg`) and ANY lowered compositional VM bytecode (`List VMInstr`):

  `theorem validateAlgBytecode_sound`:
    `validateAlgBytecode layout src vm = true →`
    `∀ M env, evalVM M layout vm (env.toVMState M layout) = evalSrcAlg M src env.toSrcState`

Covers ALL 16 opcodes (`OP_BINOP_F`, `OP_UNOP_F`, `OP_CMP_B`, `OP_LOGIC_MASK`, `OP_RAND_F`,
`OP_SAFE_IDX`, `OP_POP_OP`, `OP_GATHER`, `OP_SCATTER`, `OP_ORACLE_EVAL`, `OP_ENTER_FOR`,
`OP_ENTER_IF`, `OP_ELSE`, `OP_END_BLOCK`, `OP_CAST_CONST`, `OP_STORE_OUT`), exact
`VMRegFrame` lexical scoping, exact SplitMix32 PRNG, safe indexing, population ops,
read-only oracle isolation, unified logical step/oracle budgets, and domain faults!
-/

namespace Bean.Verified

/-! ### 1. Symbolic Register-to-AST Map (`RegMap`) -/

/-- Exact symbolic mapping from each VM register slot to its corresponding pure `AlgExpr`
    in the source AST. Every slot stores ONLY pure, budget-free, tensor-free expressions:
    literals, dimRefs, `clamp_idx(0, dim)`, or local variable references. -/
structure RegMap where
  fMap    : List AlgExpr   -- length = 32
  iMap    : List AlgExpr   -- length = 16
  bMap    : List AlgExpr   -- length = 8
  idxPMap : List AlgExpr   -- length = 8
  idxDMap : List AlgExpr   -- length = 8
  deriving Repr, BEq

def listGetD {α : Type} (xs : List α) (i : Nat) (dft : α) : α :=
  match xs[i]? with
  | some v => v
  | none   => dft

def listSetAt {α : Type} (xs : List α) (i : Nat) (v : α) : List α :=
  match xs, i with
  | [], _ => []
  | _ :: rest, 0 => v :: rest
  | x :: rest, n + 1 => x :: listSetAt rest n v

theorem listSetAt_length {α : Type} (xs : List α) (i : Nat) (v : α) :
    (listSetAt xs i v).length = xs.length := by
  induction xs generalizing i with
  | nil => rfl
  | cons x rest ih =>
    cases i with
    | zero => rfl
    | succ n => simp [listSetAt, ih]

theorem listGetD_listSetAt_eq {α : Type} (xs : List α) (i : Nat) (v dft : α)
    (h : i < xs.length) :
    listGetD (listSetAt xs i v) i dft = v := by
  induction xs generalizing i with
  | nil => simp at h
  | cons x rest ih =>
    cases i with
    | zero => rfl
    | succ n =>
      simp only [listSetAt, listGetD, List.getElem?_cons_succ]
      exact ih n (by simp at h; omega)

theorem listGetD_listSetAt_ne {α : Type} (xs : List α) (i j : Nat) (v dft : α)
    (hne : j ≠ i) :
    listGetD (listSetAt xs i v) j dft = listGetD xs j dft := by
  induction xs generalizing i j with
  | nil => rfl
  | cons x rest ih =>
    cases i with
    | zero =>
      cases j with
      | zero => exact absurd rfl hne
      | succ m => rfl
    | succ n =>
      cases j with
      | zero => rfl
      | succ m =>
        simp only [listSetAt, listGetD, List.getElem?_cons_succ]
        exact ih n m (by omega)

def RegMap.init (layout : VMLayout) : RegMap :=
  let seedE : AlgExpr := match layout.seedVar with
    | some sv => .varI sv
    | none    => .litI 1
  let f0 := INIT_F_RATS.map AlgExpr.litF ++ List.replicate (MAX_F_REGS - INIT_F_RATS.length) (.litF ⟨0, 1⟩)
  let i0 := [.litI 0, .litI 1, .dimRef layout.stepBound, seedE, .dimRef layout.popDim, .dimRef layout.vecDim]
            ++ List.replicate (MAX_I_REGS - 6) (.litI 0)
  let b0 := [.litB true, .litB false] ++ List.replicate (MAX_B_REGS - 2) (.litB true)
  let p0 := List.replicate MAX_IDX_REGS (.safeIdx .clampIdx (.litI 0) layout.popDim)
  let d0 := List.replicate MAX_IDX_REGS (.safeIdx .clampIdx (.litI 0) layout.vecDim)
  { fMap := f0, iMap := i0, bMap := b0, idxPMap := p0, idxDMap := d0 }

def RegMap.getF (rm : RegMap) (i : Nat) : AlgExpr := listGetD rm.fMap i (.litF ⟨0, 1⟩)
def RegMap.getI (rm : RegMap) (i : Nat) : AlgExpr := listGetD rm.iMap i (.litI 0)
def RegMap.getB (rm : RegMap) (i : Nat) : AlgExpr := listGetD rm.bMap i (.litB false)
def RegMap.getIdx (rm : RegMap) (dimId i : Nat) : AlgExpr :=
  if dimId == BOUND_P then listGetD rm.idxPMap i (.safeIdx .clampIdx (.litI 0) "")
  else listGetD rm.idxDMap i (.safeIdx .clampIdx (.litI 0) "")

def RegMap.setF (rm : RegMap) (i : Nat) (e : AlgExpr) : RegMap := { rm with fMap := listSetAt rm.fMap i e }
def RegMap.setI (rm : RegMap) (i : Nat) (e : AlgExpr) : RegMap := { rm with iMap := listSetAt rm.iMap i e }
def RegMap.setB (rm : RegMap) (i : Nat) (e : AlgExpr) : RegMap := { rm with bMap := listSetAt rm.bMap i e }
def RegMap.setIdx (rm : RegMap) (dimId i : Nat) (e : AlgExpr) : RegMap :=
  if dimId == BOUND_P then { rm with idxPMap := listSetAt rm.idxPMap i e }
  else { rm with idxDMap := listSetAt rm.idxDMap i e }

/-! ### 2. Purity & Non-Shadowing Predicates for `RegMap` -/

def isPureFExpr : AlgExpr → Bool
  | .litF _ => true
  | .varF _ => true
  | _       => false

def isPureIExpr : AlgExpr → Bool
  | .litI _   => true
  | .varI _   => true
  | .dimRef _ => true
  | _         => false

def isPureBExpr : AlgExpr → Bool
  | .litB _ => true
  | .varB _ => true
  | _       => false

def isPureIdxExpr : AlgExpr → Bool
  | .varIdx _                   => true
  | .safeIdx .clampIdx (.litI 0) _ => true
  | _                           => false

def exprFreeOfF (nm : String) : AlgExpr → Bool
  | .varF x => x != nm
  | _       => true

def exprFreeOfI (nm : String) : AlgExpr → Bool
  | .varI x => x != nm
  | _       => true

def exprFreeOfB (nm : String) : AlgExpr → Bool
  | .varB x => x != nm
  | _       => true

def exprFreeOfIdx (nm : String) : AlgExpr → Bool
  | .varIdx x => x != nm
  | _         => true

def RegMap.allFreeOfF (rm : RegMap) (nm : String) : Bool :=
  rm.fMap.all (exprFreeOfF nm)

def RegMap.allFreeOfI (rm : RegMap) (nm : String) : Bool :=
  rm.iMap.all (exprFreeOfI nm)

def RegMap.allFreeOfB (rm : RegMap) (nm : String) : Bool :=
  rm.bMap.all (exprFreeOfB nm)

def RegMap.allFreeOfIdx (rm : RegMap) (nm : String) : Bool :=
  rm.idxPMap.all (exprFreeOfIdx nm) && rm.idxDMap.all (exprFreeOfIdx nm)

def RegMap.isPure (rm : RegMap) : Bool :=
  rm.fMap.length == MAX_F_REGS &&
  rm.iMap.length == MAX_I_REGS &&
  rm.bMap.length == MAX_B_REGS &&
  rm.idxPMap.length == MAX_IDX_REGS &&
  rm.idxDMap.length == MAX_IDX_REGS &&
  rm.fMap.all isPureFExpr &&
  rm.iMap.all isPureIExpr &&
  rm.bMap.all isPureBExpr &&
  rm.idxPMap.all isPureIdxExpr &&
  rm.idxDMap.all isPureIdxExpr

/-! ### 3. Verified Translation Validator: `checkVMBlockMatchesStmt` -/

/-- Exact expected `AlgExpr` for the stream argument `(i[a] + salt)` in `OP_RAND_F` / `OP_SAFE_IDX`. -/
def expectedStreamExpr (rm : RegMap) (a : Nat) (c : Int) : AlgExpr :=
  if c == 0 then rm.getI a else .addI (rm.getI a) (.litI c)

/-- Exact expected index expressions for a canonical tensor slot `tslot`. -/
def expectedSlotIdxs (rm : RegMap) (tslot a b : Nat) : List AlgExpr :=
  if tslot == T_INIT_POP || tslot == T_POP then [rm.getIdx BOUND_P a, rm.getIdx BOUND_D b]
  else if tslot == T_FIT then [rm.getIdx BOUND_P a]
  else if tslot == T_TRIAL || tslot == T_BEST_X || tslot == T_OUT_X then [rm.getIdx BOUND_D a]
  else [.litI 0]

/-- Checks that ONE simple (non-control-flow) `VMInstr` matches ONE source `AlgStmt`
    EXACTLY (same operator, same comparison, same operands, same tensor/index, same atomic flag)
    and that any newly bound variable does not shadow live `RegMap` entries! -/
def checkSimpleMatch (layout : VMLayout) (rm : RegMap) (ins : VMInstr) (s : AlgStmt) : Option RegMap :=
  if ins.op == OP_BINOP_F then
    match decodeBinOp ins.subop, s with
    | some bop, .letFloat nm (.binopF bop' eA eB) =>
      if ins.dst < MAX_F_REGS && ins.a < MAX_F_REGS && ins.b < MAX_F_REGS &&
         bop == bop' && eA == rm.getF ins.a && eB == rm.getF ins.b &&
         rm.allFreeOfF nm then
        some (rm.setF ins.dst (.varF nm))
      else none
    | _, _ => none
  else if ins.op == OP_UNOP_F then
    match decodeUnOp ins.subop, s with
    | some uop, .letFloat nm (.unopF uop' eA) =>
      if ins.dst < MAX_F_REGS && ins.a < MAX_F_REGS &&
         uop == uop' && eA == rm.getF ins.a && rm.allFreeOfF nm then
        some (rm.setF ins.dst (.varF nm))
      else none
    | _, _ => none
  else if ins.op == OP_CMP_B then
    match decodeCmpOp ins.subop, s with
    | some cop, .letBool nm (.cmpB cop' eA eB) =>
      if ins.dst < MAX_B_REGS && ins.a < MAX_F_REGS && ins.b < MAX_F_REGS &&
         cop == cop' && eA == rm.getF ins.a && eB == rm.getF ins.b &&
         rm.allFreeOfB nm then
        some (rm.setB ins.dst (.varB nm))
      else none
    | _, _ => none
  else if ins.op == OP_LOGIC_MASK then
    if ins.subop == 0 then
      match s with
      | .letBool nm (.logicAnd eA eB) =>
        if ins.dst < MAX_B_REGS && ins.a < MAX_B_REGS && ins.b < MAX_B_REGS &&
           eA == rm.getB ins.a && eB == rm.getB ins.b && rm.allFreeOfB nm then
          some (rm.setB ins.dst (.varB nm))
        else none
      | _ => none
    else if ins.subop == 1 then
      match s with
      | .letBool nm (.logicOr eA eB) =>
        if ins.dst < MAX_B_REGS && ins.a < MAX_B_REGS && ins.b < MAX_B_REGS &&
           eA == rm.getB ins.a && eB == rm.getB ins.b && rm.allFreeOfB nm then
          some (rm.setB ins.dst (.varB nm))
        else none
      | _ => none
    else if ins.subop == 2 then
      match s with
      | .letBool nm (.logicNot eA) =>
        if ins.dst < MAX_B_REGS && ins.a < MAX_B_REGS &&
           eA == rm.getB ins.a && rm.allFreeOfB nm then
          some (rm.setB ins.dst (.varB nm))
        else none
      | _ => none
    else
      match s with
      | .letFloat nm (.maskF eC eT eF) =>
        if ins.dst < MAX_F_REGS && ins.a < MAX_B_REGS && ins.b < MAX_F_REGS &&
           0 ≤ ins.c && ins.c.toNat < MAX_F_REGS &&
           eC == rm.getB ins.a && eT == rm.getF ins.b && eF == rm.getF ins.c.toNat &&
           rm.allFreeOfF nm then
          some (rm.setF ins.dst (.varF nm))
        else none
      | _ => none
  else if ins.op == OP_RAND_F then
    let isNorm := ins.subop != 0
    match s with
    | .letFloat nm (.randF isNorm' eSd eSm eSp) =>
      if ins.dst < MAX_F_REGS && ins.a < MAX_I_REGS && ins.b < MAX_I_REGS &&
         isNorm == isNorm' && eSd == rm.getI 3 &&
         eSm == expectedStreamExpr rm ins.a ins.c && eSp == rm.getI ins.b &&
         rm.allFreeOfF nm then
        some (rm.setF ins.dst (.varF nm))
      else none
    | _ => none
  else if ins.op == OP_SAFE_IDX then
    let dimId := (ins.subop >>> 2) &&& 3
    let mode := ins.subop &&& 3
    let dsym := layout.boundSym dimId
    if (dimId == BOUND_P || dimId == BOUND_D) && ins.dst < MAX_IDX_REGS &&
       ins.a < MAX_I_REGS && ins.b < MAX_I_REGS then
      match s with
      | .letIdx nm dsym' rhs =>
        if dsym == dsym' && rm.allFreeOfIdx nm then
          if mode == 0 then
            if rhs == .safeIdx .clampIdx (.addI (rm.getI ins.a) (.litI ins.c)) dsym then
              some (rm.setIdx dimId ins.dst (.varIdx nm))
            else none
          else if mode == 1 then
            if rhs == .safeIdx .wrapIdx (.addI (rm.getI ins.a) (.litI ins.c)) dsym then
              some (rm.setIdx dimId ins.dst (.varIdx nm))
            else none
          else
            if rhs == .randIdx (rm.getI 3) (expectedStreamExpr rm ins.a ins.c) (rm.getI ins.b) dsym then
              some (rm.setIdx dimId ins.dst (.varIdx nm))
            else none
        else none
      | _ => none
    else none
  else if ins.op == OP_POP_OP then
    match layout.slotName ins.a, decodePopOp ins.subop with
    | some tname, some pop =>
      match pop, s with
      | .argmin, .letIdx nm _ (.popOp .argmin tn none) =>
        if tn == tname && (ins.b == BOUND_P || ins.b == BOUND_D) &&
           ins.dst < MAX_IDX_REGS && rm.allFreeOfIdx nm then
          some (rm.setIdx ins.b ins.dst (.varIdx nm))
        else none
      | .argmax, .letIdx nm _ (.popOp .argmax tn none) =>
        if tn == tname && (ins.b == BOUND_P || ins.b == BOUND_D) &&
           ins.dst < MAX_IDX_REGS && rm.allFreeOfIdx nm then
          some (rm.setIdx ins.b ins.dst (.varIdx nm))
        else none
      | .rankOf, .letInt nm (.popOp .rankOf tn (some argE)) =>
        if tn == tname && (ins.b == BOUND_P || ins.b == BOUND_D) &&
           ins.dst < MAX_I_REGS && 0 ≤ ins.c && ins.c.toNat < MAX_IDX_REGS &&
           argE == rm.getIdx ins.b ins.c.toNat && rm.allFreeOfI nm then
          some (rm.setI ins.dst (.varI nm))
        else none
      | .reduceMin, .letFloat nm (.popOp .reduceMin tn none) =>
        if tn == tname && ins.dst < MAX_F_REGS && rm.allFreeOfF nm then
          some (rm.setF ins.dst (.varF nm))
        else none
      | .reduceMax, .letFloat nm (.popOp .reduceMax tn none) =>
        if tn == tname && ins.dst < MAX_F_REGS && rm.allFreeOfF nm then
          some (rm.setF ins.dst (.varF nm))
        else none
      | .reduceMean, .letFloat nm (.popOp .reduceMean tn none) =>
        if tn == tname && ins.dst < MAX_F_REGS && rm.allFreeOfF nm then
          some (rm.setF ins.dst (.varF nm))
        else none
      | .reduceSum, .letFloat nm (.popOp .reduceSum tn none) =>
        if tn == tname && ins.dst < MAX_F_REGS && rm.allFreeOfF nm then
          some (rm.setF ins.dst (.varF nm))
        else none
      | _, _ => none
    | _, _ => none
  else if ins.op == OP_GATHER then
    let tslot := ins.subop
    match layout.slotName tslot, s with
    | some tname, .letFloat nm (.gather tn idxs) =>
      let idxOk :=
        (tslot != T_OUT_X) &&
        (if tslot == T_INIT_POP || tslot == T_POP then ins.a < MAX_IDX_REGS && ins.b < MAX_IDX_REGS
         else if tslot == T_FIT || tslot == T_TRIAL || tslot == T_BEST_X then ins.a < MAX_IDX_REGS
         else true)
      if tn == tname && ins.dst < MAX_F_REGS && idxOk &&
         idxs == expectedSlotIdxs rm tslot ins.a ins.b && rm.allFreeOfF nm then
        some (rm.setF ins.dst (.varF nm))
      else none
    | _, _ => none
  else if ins.op == OP_SCATTER then
    let isAdd := ((ins.subop >>> 4) &&& 1) == 1
    let tslot := ins.subop &&& 0x0F
    match layout.slotName tslot, s with
    | some tname, .store tn false isAdd' idxs rhs =>
      let idxOk :=
        (tslot != T_INIT_POP) && (tslot != T_OUT_X) &&
        (if tslot == T_POP then ins.a < MAX_IDX_REGS && ins.b < MAX_IDX_REGS
         else if tslot == T_FIT || tslot == T_TRIAL || tslot == T_BEST_X then ins.a < MAX_IDX_REGS
         else true)
      if tn == tname && isAdd == isAdd' && idxOk &&
         0 ≤ ins.c && ins.c.toNat < MAX_F_REGS &&
         idxs == expectedSlotIdxs rm tslot ins.a ins.b &&
         rhs == rm.getF ins.c.toNat then
        some rm
      else none
    | _, _ => none
  else if ins.op == OP_ORACLE_EVAL then
    let tslot := ins.subop
    let is2d := (tslot == T_POP || tslot == T_INIT_POP)
    match layout.oracleName, layout.slotName tslot, s with
    | some oname, some tname, .letFloat nm (.oracle oname' tn rowOpt) =>
      let expectedRow := if is2d then some (rm.getIdx BOUND_P ins.a) else none
      let idxOk := if is2d then ins.a < MAX_IDX_REGS else true
      if oname == oname' && tn == tname && ins.dst < MAX_F_REGS && idxOk &&
         rowOpt == expectedRow && rm.allFreeOfF nm then
        some (rm.setF ins.dst (.varF nm))
      else none
    | _, _, _ => none
  else if ins.op == OP_CAST_CONST then
    if ins.subop == 0 then
      match s with
      | .letFloat nm (.castItoF eA) =>
        if ins.dst < MAX_F_REGS && ins.a < MAX_I_REGS &&
           eA == rm.getI ins.a && rm.allFreeOfF nm then
          some (rm.setF ins.dst (.varF nm))
        else none
      | _ => none
    else if ins.subop == 1 then
      match s with
      | .letInt nm (.castFtoI eA) =>
        if ins.dst < MAX_I_REGS && ins.a < MAX_F_REGS &&
           eA == rm.getF ins.a && rm.allFreeOfI nm then
          some (rm.setI ins.dst (.varI nm))
        else none
      | _ => none
    else
      match s with
      | .letFloat nm (.litF r) =>
        if ins.dst < MAX_F_REGS && r == ins.immF && rm.allFreeOfF nm then
          some (rm.setF ins.dst (.varF nm))
        else none
      | _ => none
  else if ins.op == OP_STORE_OUT then
    let tslot := ins.subop
    match layout.slotName tslot, s with
    | some tname, .store tn true false idxs rhs =>
      let idxOk := (tslot == T_OUT_X && ins.a < MAX_IDX_REGS) || (tslot == T_OUT_F)
      if tn == tname && idxOk && 0 ≤ ins.c && ins.c.toNat < MAX_F_REGS &&
         idxs == expectedSlotIdxs rm tslot ins.a 0 && rhs == rm.getF ins.c.toNat then
        some rm
      else none
    | _, _ => none
  else
    none

mutual
def checkBlockMatch (layout : VMLayout) (rm : RegMap) (blk : VMBlock) (s : AlgStmt) : Option RegMap :=
  match blk, s with
  | .simple _ ins, _ => checkSimpleMatch layout rm ins s
  | .ifBlk _ _ _ ins tBody eBody, .ifStmt cond tSrc eSrc =>
    if ins.a < MAX_B_REGS && cond == rm.getB ins.a then
      match checkBlocksMatch layout rm tBody tSrc, checkBlocksMatch layout rm eBody eSrc with
      | some _, some _ => some rm  -- Lexical scope restores `rm` after `if`/`else`!
      | _, _           => none
    else none
  | .forBlk _ _ ins body, .forLoop ivName idxName boundSym srcBody =>
    let expectedBound := layout.boundSym ins.subop
    let hasIdx := (ins.subop == BOUND_P || ins.subop == BOUND_D)
    if boundSym == expectedBound && ins.dst < MAX_I_REGS && rm.allFreeOfI ivName then
      let rm1 := rm.setI ins.dst (.varI ivName)
      match hasIdx, idxName with
      | true, some xn =>
        if ins.a < MAX_IDX_REGS && rm1.allFreeOfIdx xn then
          let rm2 := rm1.setIdx ins.subop ins.a (.varIdx xn)
          match checkBlocksMatch layout rm2 body srcBody with
          | some _ => some rm
          | none   => none
        else none
      | false, none =>
        match checkBlocksMatch layout rm1 body srcBody with
        | some _ => some rm
        | none   => none
      | _, _ => none
    else none
  | _, _ => none

def checkBlocksMatch (layout : VMLayout) (rm : RegMap) (blks : List VMBlock) (ss : List AlgStmt) : Option RegMap :=
  match blks, ss with
  | [], [] => some rm
  | b :: bs, s :: sr =>
    match checkBlockMatch layout rm b s with
    | some rm' => checkBlocksMatch layout rm' bs sr
    | none     => none
  | _, _ => none
end

/-- Top-level verified translation validator: accepts `(layout, src, vm)` ONLY if:
    1. `parseVMBlocks vm = some blks` (all 32-bit `jump_pc` targets valid & well-bracketed)
    2. `checkBlocksMatch layout (RegMap.init layout) blks src.body` succeeds (every instruction,
       operator, comparison, operand, tensor slot, atomic flag, and lexical scope matches 1-to-1!). -/
def validateAlgBytecode (layout : VMLayout) (src : SrcAlgProg) (vm : List VMInstr) : Bool :=
  match parseVMBlocks vm with
  | none => false
  | some blks => (checkBlocksMatch layout (RegMap.init layout) blks src.body).isSome

/-! ### 4. Simulation Invariant & Machine-Checked Soundness Proof (`validateAlgBytecode_sound`) -/

def RegAgrees {V : Type} (M : ArithModel V) (st : AlgExecState V) (r : VMRegs V) (rm : RegMap) : Prop :=
  r.rf.size = MAX_F_REGS ∧ r.ri.size = MAX_I_REGS ∧ r.rb.size = MAX_B_REGS ∧
  r.rxP.size = MAX_IDX_REGS ∧ r.rxD.size = MAX_IDX_REGS ∧
  rm.isPure = true ∧
  (∀ i < MAX_F_REGS, evalAlgExprF M st (rm.getF i) = .ok (r.getF M i, st.budget)) ∧
  (∀ i < MAX_I_REGS, evalAlgExprI M st (rm.getI i) = .ok (r.getI i, st.budget)) ∧
  (∀ i < MAX_B_REGS, evalAlgExprB M st (rm.getB i) = .ok (r.getB i, st.budget)) ∧
  (∀ i < MAX_IDX_REGS, evalAlgExprIdx M st (rm.getIdx BOUND_P i) = .ok (r.getIdx BOUND_P i, st.budget)) ∧
  (∀ i < MAX_IDX_REGS, evalAlgExprIdx M st (rm.getIdx BOUND_D i) = .ok (r.getIdx BOUND_D i, st.budget)) ∧
  st.envSlice = []

def StatesRel {V : Type} (M : ArithModel V) (rm : RegMap) (st : AlgExecState V) (vmSt : VMExecState V) : Prop :=
  vmSt.dims = st.dims ∧
  vmSt.inputs = st.inputs ∧
  vmSt.states = st.states ∧
  vmSt.outputs = st.outputs ∧
  vmSt.oracles = st.oracles ∧
  vmSt.budget = st.budget ∧
  vmSt.tensorShapes = st.tensorShapes ∧
  RegAgrees M st vmSt.regs rm

/- Helper lemmas: pure expressions in `RegMap` are invariant under memory/budget changes and fresh bindings! -/

private theorem list_all_getD {α : Type} (xs : List α) (p : α → Bool) (i : Nat) (dft : α)
    (hall : xs.all p = true) (hdft : p dft = true) : p (listGetD xs i dft) = true := by
  unfold listGetD
  cases h : xs[i]? with
  | none => exact hdft
  | some v =>
    rw [List.all_eq_true] at hall
    exact hall v (List.mem_of_getElem? h)

private theorem evalPureF_frame {V : Type} (M : ArithModel V) (st1 st2 : AlgExecState V) (e : AlgExpr) (v : V)
    (hp : isPureFExpr e = true)
    (h1 : evalAlgExprF M st1 e = .ok (v, st1.budget))
    (hEnv : ∀ nm, e = .varF nm → lookupAssoc st2.envF nm = lookupAssoc st1.envF nm) :
    evalAlgExprF M st2 e = .ok (v, st2.budget) := by
  cases e with
  | litF r =>
    unfold evalAlgExprF at h1 ⊢
    injection h1 with hpair
    have hv : M.ofRat r = v := congrArg Prod.fst hpair
    rw [hv]
  | varF nm =>
    unfold evalAlgExprF at h1 ⊢
    rw [hEnv nm rfl]
    cases hl : lookupAssoc st1.envF nm with
    | none => simp [hl] at h1
    | some x =>
      simp only [hl] at h1 ⊢
      injection h1 with hpair
      have hv : x = v := congrArg Prod.fst hpair
      rw [hv]
  | _ => simp [isPureFExpr] at hp

private theorem evalPureI_frame {V : Type} (M : ArithModel V) (st1 st2 : AlgExecState V) (e : AlgExpr) (v : Int)
    (hp : isPureIExpr e = true)
    (hDims : st2.dims = st1.dims)
    (h1 : evalAlgExprI M st1 e = .ok (v, st1.budget))
    (hEnv : ∀ nm, e = .varI nm → lookupAssoc st2.envI nm = lookupAssoc st1.envI nm) :
    evalAlgExprI M st2 e = .ok (v, st2.budget) := by
  cases e with
  | litI n =>
    unfold evalAlgExprI at h1 ⊢
    injection h1 with hpair
    have hv : n = v := congrArg Prod.fst hpair
    rw [hv]
  | dimRef sym =>
    unfold evalAlgExprI at h1 ⊢
    rw [hDims]
    injection h1 with hpair
    have hv : Int.ofNat (st1.dims.lookup sym) = v := congrArg Prod.fst hpair
    rw [hv]
  | varI nm =>
    unfold evalAlgExprI at h1 ⊢
    rw [hEnv nm rfl]
    cases hl : lookupAssoc st1.envI nm with
    | none => simp [hl] at h1
    | some x =>
      simp only [hl] at h1 ⊢
      injection h1 with hpair
      have hv : x = v := congrArg Prod.fst hpair
      rw [hv]
  | _ => simp [isPureIExpr] at hp

private theorem evalPureB_frame {V : Type} (M : ArithModel V) (st1 st2 : AlgExecState V) (e : AlgExpr) (v : Bool)
    (hp : isPureBExpr e = true)
    (h1 : evalAlgExprB M st1 e = .ok (v, st1.budget))
    (hEnv : ∀ nm, e = .varB nm → lookupAssoc st2.envB nm = lookupAssoc st1.envB nm) :
    evalAlgExprB M st2 e = .ok (v, st2.budget) := by
  cases e with
  | litB b =>
    unfold evalAlgExprB at h1 ⊢
    injection h1 with hpair
    have hv : b = v := congrArg Prod.fst hpair
    rw [hv]
  | varB nm =>
    unfold evalAlgExprB at h1 ⊢
    rw [hEnv nm rfl]
    cases hl : lookupAssoc st1.envB nm with
    | none => simp [hl] at h1
    | some x =>
      simp only [hl] at h1 ⊢
      injection h1 with hpair
      have hv : x = v := congrArg Prod.fst hpair
      rw [hv]
  | _ => simp [isPureBExpr] at hp

private theorem evalPureIdx_frame {V : Type} (M : ArithModel V) (st1 st2 : AlgExecState V) (e : AlgExpr) (v : Nat)
    (hp : isPureIdxExpr e = true)
    (hDims : st2.dims = st1.dims)
    (h1 : evalAlgExprIdx M st1 e = .ok (v, st1.budget))
    (hEnv : ∀ nm, e = .varIdx nm → lookupAssoc st2.envIdx nm = lookupAssoc st1.envIdx nm) :
    evalAlgExprIdx M st2 e = .ok (v, st2.budget) := by
  cases e with
  | varIdx nm =>
    unfold evalAlgExprIdx at h1 ⊢
    rw [hEnv nm rfl]
    cases hl : lookupAssoc st1.envIdx nm with
    | none => simp [hl] at h1
    | some x =>
      simp only [hl] at h1 ⊢
      injection h1 with hpair
      have hv : x = v := congrArg Prod.fst hpair
      rw [hv]
  | safeIdx op a d =>
    cases op with
    | wrapIdx => simp [isPureIdxExpr] at hp
    | clampIdx =>
      cases a with
      | litI n =>
        cases n with
        | ofNat k =>
          cases k with
          | zero =>
            unfold evalAlgExprIdx at h1 ⊢
            simp only [evalAlgExprI, evalSafeIdx] at h1 ⊢
            rw [hDims]
            injection h1 with hpair
            have hv : clampIdx (Int.ofNat 0) (st1.dims.lookup d) = v := congrArg Prod.fst hpair
            rw [hv]
          | succ _ => dsimp [isPureIdxExpr] at hp; cases hp
        | negSucc _ => dsimp [isPureIdxExpr] at hp; cases hp
      | _ => dsimp [isPureIdxExpr] at hp; cases hp
  | _ => dsimp [isPureIdxExpr] at hp; cases hp

private theorem option_ite_some {α : Type} {c : Bool} {a b : α}
    (h : (if c = true then some a else none) = some b) : c = true ∧ a = b := by
  cases hc : c with
  | false => simp [hc] at h
  | true  => simp [hc] at h; exact ⟨rfl, h⟩

private theorem option_ite_some_opt {α : Type} {c : Bool} {a : Option α} {b : α}
    (h : (if c = true then a else none) = some b) : c = true ∧ a = some b := by
  cases hc : c with
  | false => simp [hc] at h
  | true  => simp [hc] at h; exact ⟨rfl, h⟩

private theorem VMRegs.setF_other {V : Type} (r : VMRegs V) (i : Nat) (v : V) :
    (r.setF i v).ri = r.ri ∧ (r.setF i v).rb = r.rb ∧
    (r.setF i v).rxP = r.rxP ∧ (r.setF i v).rxD = r.rxD := by
  unfold VMRegs.setF; split <;> exact ⟨rfl, rfl, rfl, rfl⟩

private theorem VMRegs.setI_other {V : Type} (r : VMRegs V) (i : Nat) (v : Int) :
    (r.setI i v).rf = r.rf ∧ (r.setI i v).rb = r.rb ∧
    (r.setI i v).rxP = r.rxP ∧ (r.setI i v).rxD = r.rxD := by
  unfold VMRegs.setI; split <;> exact ⟨rfl, rfl, rfl, rfl⟩

private theorem VMRegs.setB_other {V : Type} (r : VMRegs V) (i : Nat) (v : Bool) :
    (r.setB i v).rf = r.rf ∧ (r.setB i v).ri = r.ri ∧
    (r.setB i v).rxP = r.rxP ∧ (r.setB i v).rxD = r.rxD := by
  unfold VMRegs.setB; split <;> exact ⟨rfl, rfl, rfl, rfl⟩

private theorem VMRegs.setIdx_other {V : Type} (r : VMRegs V) (dimId i : Nat) (v : Nat) :
    (r.setIdx dimId i v).rf = r.rf ∧ (r.setIdx dimId i v).ri = r.ri ∧
    (r.setIdx dimId i v).rb = r.rb := by
  unfold VMRegs.setIdx; split <;> split <;> exact ⟨rfl, rfl, rfl⟩

private theorem list_all_setAt {α : Type} (xs : List α) (i : Nat) (v : α) (p : α → Bool)
    (hall : xs.all p = true) (hv : p v = true) : (listSetAt xs i v).all p = true := by
  induction xs generalizing i with
  | nil => simp [listSetAt]
  | cons x rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hall
    cases i with
    | zero => simp [listSetAt, hv, hall.2]
    | succ n => simp [listSetAt, hall.1, ih n hall.2]

private theorem regAgrees_frame {V : Type} (M : ArithModel V) (st1 st2 : AlgExecState V)
    (r : VMRegs V) (rm : RegMap) (hAg : RegAgrees M st1 r rm)
    (hDims : st2.dims = st1.dims)
    (hF : st2.envF = st1.envF) (hI : st2.envI = st1.envI)
    (hB : st2.envB = st1.envB) (hX : st2.envIdx = st1.envIdx)
    (hSlEq : st2.envSlice = st1.envSlice := by rfl) :
    RegAgrees M st2 r rm := by
  rcases hAg with ⟨hszF, hszI, hszB, hszP, hszD, hPure, heF, heI, heB, heP, heD, hSl⟩
  have hp := hPure
  unfold RegMap.isPure at hp
  simp only [Bool.and_eq_true, beq_iff_eq] at hp
  rcases hp with ⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, hpF⟩, hpI⟩, hpB⟩, hpP⟩, hpD⟩
  refine ⟨hszF, hszI, hszB, hszP, hszD, hPure, ?_, ?_, ?_, ?_, ?_, hSlEq.trans hSl⟩
  · intro i hi
    exact evalPureF_frame M st1 st2 (rm.getF i) _ (list_all_getD _ _ _ _ hpF rfl) (heF i hi) (fun _ _ => by rw [hF])
  · intro i hi
    exact evalPureI_frame M st1 st2 (rm.getI i) _ (list_all_getD _ _ _ _ hpI rfl) hDims (heI i hi) (fun _ _ => by rw [hI])
  · intro i hi
    exact evalPureB_frame M st1 st2 (rm.getB i) _ (list_all_getD _ _ _ _ hpB rfl) (heB i hi) (fun _ _ => by rw [hB])
  · intro i hi
    exact evalPureIdx_frame M st1 st2 (rm.getIdx BOUND_P i) _
      (by unfold RegMap.getIdx; simp [BOUND_P]; exact list_all_getD _ _ _ _ hpP rfl)
      hDims (heP i hi) (fun _ _ => by rw [hX])
  · intro i hi
    exact evalPureIdx_frame M st1 st2 (rm.getIdx BOUND_D i) _
      (by unfold RegMap.getIdx; simp [BOUND_D, BOUND_P]; exact list_all_getD _ _ _ _ hpD rfl)
      hDims (heD i hi) (fun _ _ => by rw [hX])

private theorem lookupAssoc_cons_ne {α : Type} (xs : List (String × α)) (k nm : String) (v : α)
    (hne : (k != nm) = true) :
    lookupAssoc ((nm, v) :: xs) k = lookupAssoc xs k := by
  unfold lookupAssoc
  have hbeq : (nm == k) = false := by
    cases h : (nm == k) with
    | false => rfl
    | true =>
      have heq : nm = k := beq_iff_eq.mp h
      subst heq
      simp at hne
  simp [List.find?, hbeq]

private theorem lookupAssoc_cons_eq {α : Type} (xs : List (String × α)) (nm : String) (v : α) :
    lookupAssoc ((nm, v) :: xs) nm = some v := by
  unfold lookupAssoc
  simp [List.find?]

private theorem array_getD_set_eq {α : Type} (arr : Array α) (i : Nat) (v dft : α) (h : i < arr.size) :
    (arr.set i v h).getD i dft = v := by
  simp [Array.getD, h]

private theorem array_getD_set_ne {α : Type} (arr : Array α) (i j : Nat) (v dft : α)
    (h : i < arr.size) (hne : j ≠ i) :
    (arr.set i v h).getD j dft = arr.getD j dft := by
  simp only [Array.getD, Array.size_set]
  split
  · exact Array.getElem_set_ne h _ (Ne.symm hne)
  · rfl

private theorem regAgrees_bindF {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (r : VMRegs V) (rm : RegMap) (dst : Nat) (nm : String) (v : V) (b2 : Budget)
    (hAg : RegAgrees M st r rm) (hdst : dst < MAX_F_REGS) (hFree : rm.allFreeOfF nm = true) :
    RegAgrees M { st with envF := (nm, v) :: st.envF, budget := b2 } (r.setF dst v) (rm.setF dst (.varF nm)) := by
  rcases hAg with ⟨hszF, hszI, hszB, hszP, hszD, hPure, heF, heI, heB, heP, heD, hSl⟩
  have hp := hPure
  unfold RegMap.isPure at hp
  simp only [Bool.and_eq_true, beq_iff_eq] at hp
  rcases hp with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hlF, hlI⟩, hlB⟩, hlP⟩, hlD⟩, hpF⟩, hpI⟩, hpB⟩, hpP⟩, hpD⟩
  have hdstArr : dst < r.rf.size := by omega
  have hSetF : (r.setF dst v).rf = r.rf.set dst v hdstArr := by unfold VMRegs.setF; simp [hdstArr]
  obtain ⟨hO_i, hO_b, hO_p, hO_d⟩ := VMRegs.setF_other r dst v
  have hPure' : (rm.setF dst (.varF nm)).isPure = true := by
    unfold RegMap.isPure RegMap.setF
    simp only [listSetAt_length, hlF, hlI, hlB, hlP, hlD, beq_self_eq_true, Bool.true_and,
               hpI, hpB, hpP, hpD, Bool.and_true]
    exact list_all_setAt rm.fMap dst (.varF nm) isPureFExpr hpF rfl
  refine ⟨by rw [hSetF]; simp [hszF], by rw [hO_i]; exact hszI, by rw [hO_b]; exact hszB,
          by rw [hO_p]; exact hszP, by rw [hO_d]; exact hszD, hPure', ?_, ?_, ?_, ?_, ?_, hSl⟩
  · intro i hi
    by_cases heq : i = dst
    · subst heq
      have hrm : (rm.setF i (.varF nm)).getF i = .varF nm := by
        unfold RegMap.getF RegMap.setF; exact listGetD_listSetAt_eq rm.fMap i (.varF nm) _ (by omega)
      have hvg : (r.setF i v).getF M i = v := by
        unfold VMRegs.getF; rw [hSetF]; exact array_getD_set_eq r.rf i v M.zero hdstArr
      rw [hrm, hvg]
      unfold evalAlgExprF
      simp [lookupAssoc_cons_eq]
    · have hrm : (rm.setF dst (.varF nm)).getF i = rm.getF i := by
        unfold RegMap.getF RegMap.setF; exact listGetD_listSetAt_ne rm.fMap dst i (.varF nm) _ heq
      have hvg : (r.setF dst v).getF M i = r.getF M i := by
        unfold VMRegs.getF; rw [hSetF]; exact array_getD_set_ne r.rf dst i v M.zero hdstArr heq
      rw [hrm, hvg]
      have hfr := list_all_getD rm.fMap (exprFreeOfF nm) i (.litF ⟨0, 1⟩) hFree rfl
      exact evalPureF_frame M st _ (rm.getF i) _ (list_all_getD _ _ _ _ hpF rfl) (heF i hi) (fun x hx => by
        unfold RegMap.getF at hx; rw [hx] at hfr; exact lookupAssoc_cons_ne st.envF x nm v hfr)
  · intro i hi
    have hvg : (r.setF dst v).getI i = r.getI i := by unfold VMRegs.getI; rw [hO_i]
    rw [hvg]; exact evalPureI_frame M st _ (rm.getI i) _ (list_all_getD _ _ _ _ hpI rfl) rfl (heI i hi) (fun _ _ => rfl)
  · intro i hi
    have hvg : (r.setF dst v).getB i = r.getB i := by unfold VMRegs.getB; rw [hO_b]
    rw [hvg]; exact evalPureB_frame M st _ (rm.getB i) _ (list_all_getD _ _ _ _ hpB rfl) (heB i hi) (fun _ _ => rfl)
  · intro i hi
    have hvg : (r.setF dst v).getIdx BOUND_P i = r.getIdx BOUND_P i := by unfold VMRegs.getIdx; simp [BOUND_P, hO_p]
    rw [hvg]; exact evalPureIdx_frame M st _ (rm.getIdx BOUND_P i) _
      (by unfold RegMap.getIdx; simp [BOUND_P]; exact list_all_getD _ _ _ _ hpP rfl)
      rfl (heP i hi) (fun _ _ => rfl)
  · intro i hi
    have hvg : (r.setF dst v).getIdx BOUND_D i = r.getIdx BOUND_D i := by unfold VMRegs.getIdx; simp [BOUND_D, BOUND_P, hO_d]
    rw [hvg]; exact evalPureIdx_frame M st _ (rm.getIdx BOUND_D i) _
      (by unfold RegMap.getIdx; simp [BOUND_D, BOUND_P]; exact list_all_getD _ _ _ _ hpD rfl)
      rfl (heD i hi) (fun _ _ => rfl)

private theorem regAgrees_bindI {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (r : VMRegs V) (rm : RegMap) (dst : Nat) (nm : String) (v : Int) (b2 : Budget)
    (hAg : RegAgrees M st r rm) (hdst : dst < MAX_I_REGS) (hFree : rm.allFreeOfI nm = true) :
    RegAgrees M { st with envI := (nm, v) :: st.envI, budget := b2 } (r.setI dst v) (rm.setI dst (.varI nm)) := by
  rcases hAg with ⟨hszF, hszI, hszB, hszP, hszD, hPure, heF, heI, heB, heP, heD, hSl⟩
  have hp := hPure
  unfold RegMap.isPure at hp
  simp only [Bool.and_eq_true, beq_iff_eq] at hp
  rcases hp with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hlF, hlI⟩, hlB⟩, hlP⟩, hlD⟩, hpF⟩, hpI⟩, hpB⟩, hpP⟩, hpD⟩
  have hdstArr : dst < r.ri.size := by omega
  have hSetI : (r.setI dst v).ri = r.ri.set dst v hdstArr := by unfold VMRegs.setI; simp [hdstArr]
  obtain ⟨hO_f, hO_b, hO_p, hO_d⟩ := VMRegs.setI_other r dst v
  have hPure' : (rm.setI dst (.varI nm)).isPure = true := by
    unfold RegMap.isPure RegMap.setI
    simp only [listSetAt_length, hlF, hlI, hlB, hlP, hlD, beq_self_eq_true, Bool.true_and,
               hpF, hpB, hpP, hpD, Bool.and_true]
    exact list_all_setAt rm.iMap dst (.varI nm) isPureIExpr hpI rfl
  refine ⟨by rw [hO_f]; exact hszF, by rw [hSetI]; simp [hszI], by rw [hO_b]; exact hszB,
          by rw [hO_p]; exact hszP, by rw [hO_d]; exact hszD, hPure', ?_, ?_, ?_, ?_, ?_, hSl⟩
  · intro i hi
    have hvg : (r.setI dst v).getF M i = r.getF M i := by unfold VMRegs.getF; rw [hO_f]
    rw [hvg]; exact evalPureF_frame M st _ (rm.getF i) _ (list_all_getD _ _ _ _ hpF rfl) (heF i hi) (fun _ _ => rfl)
  · intro i hi
    by_cases heq : i = dst
    · subst heq
      have hrm : (rm.setI i (.varI nm)).getI i = .varI nm := by
        unfold RegMap.getI RegMap.setI; exact listGetD_listSetAt_eq rm.iMap i (.varI nm) _ (by omega)
      have hvg : (r.setI i v).getI i = v := by
        unfold VMRegs.getI; rw [hSetI]; exact array_getD_set_eq r.ri i v 0 hdstArr
      rw [hrm, hvg]
      unfold evalAlgExprI
      simp [lookupAssoc_cons_eq]
    · have hrm : (rm.setI dst (.varI nm)).getI i = rm.getI i := by
        unfold RegMap.getI RegMap.setI; exact listGetD_listSetAt_ne rm.iMap dst i (.varI nm) _ heq
      have hvg : (r.setI dst v).getI i = r.getI i := by
        unfold VMRegs.getI; rw [hSetI]; exact array_getD_set_ne r.ri dst i v 0 hdstArr heq
      rw [hrm, hvg]
      have hfr := list_all_getD rm.iMap (exprFreeOfI nm) i (.litI 0) hFree rfl
      exact evalPureI_frame M st _ (rm.getI i) _ (list_all_getD _ _ _ _ hpI rfl) rfl (heI i hi) (fun x hx => by
        unfold RegMap.getI at hx; rw [hx] at hfr; exact lookupAssoc_cons_ne st.envI x nm v hfr)
  · intro i hi
    have hvg : (r.setI dst v).getB i = r.getB i := by unfold VMRegs.getB; rw [hO_b]
    rw [hvg]; exact evalPureB_frame M st _ (rm.getB i) _ (list_all_getD _ _ _ _ hpB rfl) (heB i hi) (fun _ _ => rfl)
  · intro i hi
    have hvg : (r.setI dst v).getIdx BOUND_P i = r.getIdx BOUND_P i := by unfold VMRegs.getIdx; simp [BOUND_P, hO_p]
    rw [hvg]; exact evalPureIdx_frame M st _ (rm.getIdx BOUND_P i) _
      (by unfold RegMap.getIdx; simp [BOUND_P]; exact list_all_getD _ _ _ _ hpP rfl)
      rfl (heP i hi) (fun _ _ => rfl)
  · intro i hi
    have hvg : (r.setI dst v).getIdx BOUND_D i = r.getIdx BOUND_D i := by unfold VMRegs.getIdx; simp [BOUND_D, BOUND_P, hO_d]
    rw [hvg]; exact evalPureIdx_frame M st _ (rm.getIdx BOUND_D i) _
      (by unfold RegMap.getIdx; simp [BOUND_D, BOUND_P]; exact list_all_getD _ _ _ _ hpD rfl)
      rfl (heD i hi) (fun _ _ => rfl)

private theorem regAgrees_bindB {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (r : VMRegs V) (rm : RegMap) (dst : Nat) (nm : String) (v : Bool) (b2 : Budget)
    (hAg : RegAgrees M st r rm) (hdst : dst < MAX_B_REGS) (hFree : rm.allFreeOfB nm = true) :
    RegAgrees M { st with envB := (nm, v) :: st.envB, budget := b2 } (r.setB dst v) (rm.setB dst (.varB nm)) := by
  rcases hAg with ⟨hszF, hszI, hszB, hszP, hszD, hPure, heF, heI, heB, heP, heD, hSl⟩
  have hp := hPure
  unfold RegMap.isPure at hp
  simp only [Bool.and_eq_true, beq_iff_eq] at hp
  rcases hp with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hlF, hlI⟩, hlB⟩, hlP⟩, hlD⟩, hpF⟩, hpI⟩, hpB⟩, hpP⟩, hpD⟩
  have hdstArr : dst < r.rb.size := by omega
  have hSetB : (r.setB dst v).rb = r.rb.set dst v hdstArr := by unfold VMRegs.setB; simp [hdstArr]
  obtain ⟨hO_f, hO_i, hO_p, hO_d⟩ := VMRegs.setB_other r dst v
  have hPure' : (rm.setB dst (.varB nm)).isPure = true := by
    unfold RegMap.isPure RegMap.setB
    simp only [listSetAt_length, hlF, hlI, hlB, hlP, hlD, beq_self_eq_true, Bool.true_and,
               hpF, hpI, hpP, hpD, Bool.and_true]
    exact list_all_setAt rm.bMap dst (.varB nm) isPureBExpr hpB rfl
  refine ⟨by rw [hO_f]; exact hszF, by rw [hO_i]; exact hszI, by rw [hSetB]; simp [hszB],
          by rw [hO_p]; exact hszP, by rw [hO_d]; exact hszD, hPure', ?_, ?_, ?_, ?_, ?_, hSl⟩
  · intro i hi
    have hvg : (r.setB dst v).getF M i = r.getF M i := by unfold VMRegs.getF; rw [hO_f]
    rw [hvg]; exact evalPureF_frame M st _ (rm.getF i) _ (list_all_getD _ _ _ _ hpF rfl) (heF i hi) (fun _ _ => rfl)
  · intro i hi
    have hvg : (r.setB dst v).getI i = r.getI i := by unfold VMRegs.getI; rw [hO_i]
    rw [hvg]; exact evalPureI_frame M st _ (rm.getI i) _ (list_all_getD _ _ _ _ hpI rfl) rfl (heI i hi) (fun _ _ => rfl)
  · intro i hi
    by_cases heq : i = dst
    · subst heq
      have hrm : (rm.setB i (.varB nm)).getB i = .varB nm := by
        unfold RegMap.getB RegMap.setB; exact listGetD_listSetAt_eq rm.bMap i (.varB nm) _ (by omega)
      have hvg : (r.setB i v).getB i = v := by
        unfold VMRegs.getB; rw [hSetB]; exact array_getD_set_eq r.rb i v false hdstArr
      rw [hrm, hvg]
      unfold evalAlgExprB
      simp [lookupAssoc_cons_eq]
    · have hrm : (rm.setB dst (.varB nm)).getB i = rm.getB i := by
        unfold RegMap.getB RegMap.setB; exact listGetD_listSetAt_ne rm.bMap dst i (.varB nm) _ heq
      have hvg : (r.setB dst v).getB i = r.getB i := by
        unfold VMRegs.getB; rw [hSetB]; exact array_getD_set_ne r.rb dst i v false hdstArr heq
      rw [hrm, hvg]
      have hfr := list_all_getD rm.bMap (exprFreeOfB nm) i (.litB false) hFree rfl
      exact evalPureB_frame M st _ (rm.getB i) _ (list_all_getD _ _ _ _ hpB rfl) (heB i hi) (fun x hx => by
        unfold RegMap.getB at hx; rw [hx] at hfr; exact lookupAssoc_cons_ne st.envB x nm v hfr)
  · intro i hi
    have hvg : (r.setB dst v).getIdx BOUND_P i = r.getIdx BOUND_P i := by unfold VMRegs.getIdx; simp [BOUND_P, hO_p]
    rw [hvg]; exact evalPureIdx_frame M st _ (rm.getIdx BOUND_P i) _
      (by unfold RegMap.getIdx; simp [BOUND_P]; exact list_all_getD _ _ _ _ hpP rfl)
      rfl (heP i hi) (fun _ _ => rfl)
  · intro i hi
    have hvg : (r.setB dst v).getIdx BOUND_D i = r.getIdx BOUND_D i := by unfold VMRegs.getIdx; simp [BOUND_D, BOUND_P, hO_d]
    rw [hvg]; exact evalPureIdx_frame M st _ (rm.getIdx BOUND_D i) _
      (by unfold RegMap.getIdx; simp [BOUND_D, BOUND_P]; exact list_all_getD _ _ _ _ hpD rfl)
      rfl (heD i hi) (fun _ _ => rfl)

private theorem regAgrees_bindIdx {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (r : VMRegs V) (rm : RegMap) (dimId dst : Nat) (nm : String) (v : Nat) (b2 : Budget)
    (hAg : RegAgrees M st r rm) (hDim : dimId = BOUND_P ∨ dimId = BOUND_D)
    (hdst : dst < MAX_IDX_REGS) (hFree : rm.allFreeOfIdx nm = true) :
    RegAgrees M { st with envIdx := (nm, v) :: st.envIdx, budget := b2 }
      (r.setIdx dimId dst v) (rm.setIdx dimId dst (.varIdx nm)) := by
  rcases hAg with ⟨hszF, hszI, hszB, hszP, hszD, hPure, heF, heI, heB, heP, heD, hSl⟩
  have hp := hPure
  unfold RegMap.isPure at hp
  simp only [Bool.and_eq_true, beq_iff_eq] at hp
  rcases hp with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hlF, hlI⟩, hlB⟩, hlP⟩, hlD⟩, hpF⟩, hpI⟩, hpB⟩, hpP⟩, hpD⟩
  unfold RegMap.allFreeOfIdx at hFree
  simp only [Bool.and_eq_true] at hFree
  rcases hFree with ⟨hFreeP, hFreeD⟩
  obtain ⟨hO_f, hO_i, hO_b⟩ := VMRegs.setIdx_other r dimId dst v
  rcases hDim with hP | hD
  · subst hP
    have hdstArr : dst < r.rxP.size := by omega
    have hSetP : (r.setIdx BOUND_P dst v).rxP = r.rxP.set dst v hdstArr := by
      unfold VMRegs.setIdx; simp [BOUND_P, hdstArr]
    have hSetD : (r.setIdx BOUND_P dst v).rxD = r.rxD := by
      unfold VMRegs.setIdx; simp [BOUND_P, hdstArr]
    have hPure' : (rm.setIdx BOUND_P dst (.varIdx nm)).isPure = true := by
      unfold RegMap.isPure RegMap.setIdx
      simp only [BOUND_P, beq_self_eq_true, ↓reduceIte, listSetAt_length, hlF, hlI, hlB, hlP, hlD,
                 Bool.true_and, hpF, hpI, hpB, hpD, Bool.and_true]
      exact list_all_setAt rm.idxPMap dst (.varIdx nm) isPureIdxExpr hpP rfl
    refine ⟨by rw [hO_f]; exact hszF, by rw [hO_i]; exact hszI, by rw [hO_b]; exact hszB,
            by rw [hSetP]; simp [hszP], by rw [hSetD]; exact hszD, hPure', ?_, ?_, ?_, ?_, ?_, hSl⟩
    · intro i hi
      have hvg : (r.setIdx BOUND_P dst v).getF M i = r.getF M i := by unfold VMRegs.getF; rw [hO_f]
      rw [hvg]; exact evalPureF_frame M st _ (rm.getF i) _ (list_all_getD _ _ _ _ hpF rfl) (heF i hi) (fun _ _ => rfl)
    · intro i hi
      have hvg : (r.setIdx BOUND_P dst v).getI i = r.getI i := by unfold VMRegs.getI; rw [hO_i]
      rw [hvg]; exact evalPureI_frame M st _ (rm.getI i) _ (list_all_getD _ _ _ _ hpI rfl) rfl (heI i hi) (fun _ _ => rfl)
    · intro i hi
      have hvg : (r.setIdx BOUND_P dst v).getB i = r.getB i := by unfold VMRegs.getB; rw [hO_b]
      rw [hvg]; exact evalPureB_frame M st _ (rm.getB i) _ (list_all_getD _ _ _ _ hpB rfl) (heB i hi) (fun _ _ => rfl)
    · intro i hi
      by_cases heq : i = dst
      · subst heq
        have hrm : (rm.setIdx BOUND_P i (.varIdx nm)).getIdx BOUND_P i = .varIdx nm := by
          unfold RegMap.getIdx RegMap.setIdx; simp [BOUND_P]
          exact listGetD_listSetAt_eq rm.idxPMap i (.varIdx nm) _ (by omega)
        have hvg : (r.setIdx BOUND_P i v).getIdx BOUND_P i = v := by
          unfold VMRegs.getIdx; simp only [beq_self_eq_true, ↓reduceIte]
          rw [hSetP]; exact array_getD_set_eq r.rxP i v 0 hdstArr
        rw [hrm, hvg]
        unfold evalAlgExprIdx
        simp [lookupAssoc_cons_eq]
      · have hrm : (rm.setIdx BOUND_P dst (.varIdx nm)).getIdx BOUND_P i = rm.getIdx BOUND_P i := by
          unfold RegMap.getIdx RegMap.setIdx; simp [BOUND_P]
          exact listGetD_listSetAt_ne rm.idxPMap dst i (.varIdx nm) _ heq
        have hvg : (r.setIdx BOUND_P dst v).getIdx BOUND_P i = r.getIdx BOUND_P i := by
          unfold VMRegs.getIdx; simp only [beq_self_eq_true, ↓reduceIte]
          rw [hSetP]; exact array_getD_set_ne r.rxP dst i v 0 hdstArr heq
        rw [hrm, hvg]
        have hfr := list_all_getD rm.idxPMap (exprFreeOfIdx nm) i (.safeIdx .clampIdx (.litI 0) "") hFreeP rfl
        exact evalPureIdx_frame M st _ (rm.getIdx BOUND_P i) _
          (by unfold RegMap.getIdx; simp [BOUND_P]; exact list_all_getD _ _ _ _ hpP rfl)
          rfl (heP i hi) (fun x hx => by
            unfold RegMap.getIdx at hx; simp [BOUND_P] at hx
            rw [hx] at hfr; exact lookupAssoc_cons_ne st.envIdx x nm v hfr)
    · intro i hi
      have hrm : (rm.setIdx BOUND_P dst (.varIdx nm)).getIdx BOUND_D i = rm.getIdx BOUND_D i := by
        unfold RegMap.getIdx RegMap.setIdx; simp [BOUND_P, BOUND_D]
      have hvg : (r.setIdx BOUND_P dst v).getIdx BOUND_D i = r.getIdx BOUND_D i := by
        unfold VMRegs.getIdx; simp only [show (BOUND_D == BOUND_P) = false from rfl, Bool.false_eq_true, ↓reduceIte]; rw [hSetD]
      rw [hrm, hvg]
      have hfr := list_all_getD rm.idxDMap (exprFreeOfIdx nm) i (.safeIdx .clampIdx (.litI 0) "") hFreeD rfl
      exact evalPureIdx_frame M st _ (rm.getIdx BOUND_D i) _
        (by unfold RegMap.getIdx; simp [BOUND_D, BOUND_P]; exact list_all_getD _ _ _ _ hpD rfl)
        rfl (heD i hi) (fun x hx => by
          unfold RegMap.getIdx at hx; simp [BOUND_D, BOUND_P] at hx
          rw [hx] at hfr; exact lookupAssoc_cons_ne st.envIdx x nm v hfr)
  · subst hD
    have hdstArr : dst < r.rxD.size := by omega
    have hSetD : (r.setIdx BOUND_D dst v).rxD = r.rxD.set dst v hdstArr := by
      unfold VMRegs.setIdx; simp [BOUND_D, BOUND_P, hdstArr]
    have hSetP : (r.setIdx BOUND_D dst v).rxP = r.rxP := by
      unfold VMRegs.setIdx; simp [BOUND_D, BOUND_P, hdstArr]
    have hPure' : (rm.setIdx BOUND_D dst (.varIdx nm)).isPure = true := by
      unfold RegMap.isPure RegMap.setIdx
      simp only [BOUND_D, BOUND_P, Nat.reduceBEq, Bool.false_eq_true, ↓reduceIte, listSetAt_length,
                 hlF, hlI, hlB, hlP, hlD, beq_self_eq_true, Bool.true_and, hpF, hpI, hpB, hpP, Bool.and_true]
      exact list_all_setAt rm.idxDMap dst (.varIdx nm) isPureIdxExpr hpD rfl
    refine ⟨by rw [hO_f]; exact hszF, by rw [hO_i]; exact hszI, by rw [hO_b]; exact hszB,
            by rw [hSetP]; exact hszP, by rw [hSetD]; simp [hszD], hPure', ?_, ?_, ?_, ?_, ?_, hSl⟩
    · intro i hi
      have hvg : (r.setIdx BOUND_D dst v).getF M i = r.getF M i := by unfold VMRegs.getF; rw [hO_f]
      rw [hvg]; exact evalPureF_frame M st _ (rm.getF i) _ (list_all_getD _ _ _ _ hpF rfl) (heF i hi) (fun _ _ => rfl)
    · intro i hi
      have hvg : (r.setIdx BOUND_D dst v).getI i = r.getI i := by unfold VMRegs.getI; rw [hO_i]
      rw [hvg]; exact evalPureI_frame M st _ (rm.getI i) _ (list_all_getD _ _ _ _ hpI rfl) rfl (heI i hi) (fun _ _ => rfl)
    · intro i hi
      have hvg : (r.setIdx BOUND_D dst v).getB i = r.getB i := by unfold VMRegs.getB; rw [hO_b]
      rw [hvg]; exact evalPureB_frame M st _ (rm.getB i) _ (list_all_getD _ _ _ _ hpB rfl) (heB i hi) (fun _ _ => rfl)
    · intro i hi
      have hrm : (rm.setIdx BOUND_D dst (.varIdx nm)).getIdx BOUND_P i = rm.getIdx BOUND_P i := by
        unfold RegMap.getIdx RegMap.setIdx; simp [BOUND_P, BOUND_D]
      have hvg : (r.setIdx BOUND_D dst v).getIdx BOUND_P i = r.getIdx BOUND_P i := by
        unfold VMRegs.getIdx; simp only [beq_self_eq_true, ↓reduceIte]; rw [hSetP]
      rw [hrm, hvg]
      have hfr := list_all_getD rm.idxPMap (exprFreeOfIdx nm) i (.safeIdx .clampIdx (.litI 0) "") hFreeP rfl
      exact evalPureIdx_frame M st _ (rm.getIdx BOUND_P i) _
        (by unfold RegMap.getIdx; simp [BOUND_P]; exact list_all_getD _ _ _ _ hpP rfl)
        rfl (heP i hi) (fun x hx => by
          unfold RegMap.getIdx at hx; simp [BOUND_P] at hx
          rw [hx] at hfr; exact lookupAssoc_cons_ne st.envIdx x nm v hfr)
    · intro i hi
      by_cases heq : i = dst
      · subst heq
        have hrm : (rm.setIdx BOUND_D i (.varIdx nm)).getIdx BOUND_D i = .varIdx nm := by
          unfold RegMap.getIdx RegMap.setIdx; simp [BOUND_D, BOUND_P]
          exact listGetD_listSetAt_eq rm.idxDMap i (.varIdx nm) _ (by omega)
        have hvg : (r.setIdx BOUND_D i v).getIdx BOUND_D i = v := by
          unfold VMRegs.getIdx; simp only [show (BOUND_D == BOUND_P) = false from rfl, Bool.false_eq_true, ↓reduceIte]
          rw [hSetD]; exact array_getD_set_eq r.rxD i v 0 hdstArr
        rw [hrm, hvg]
        unfold evalAlgExprIdx
        simp [lookupAssoc_cons_eq]
      · have hrm : (rm.setIdx BOUND_D dst (.varIdx nm)).getIdx BOUND_D i = rm.getIdx BOUND_D i := by
          unfold RegMap.getIdx RegMap.setIdx; simp [BOUND_D, BOUND_P]
          exact listGetD_listSetAt_ne rm.idxDMap dst i (.varIdx nm) _ heq
        have hvg : (r.setIdx BOUND_D dst v).getIdx BOUND_D i = r.getIdx BOUND_D i := by
          unfold VMRegs.getIdx; simp only [show (BOUND_D == BOUND_P) = false from rfl, Bool.false_eq_true, ↓reduceIte]
          rw [hSetD]; exact array_getD_set_ne r.rxD dst i v 0 hdstArr heq
        rw [hrm, hvg]
        have hfr := list_all_getD rm.idxDMap (exprFreeOfIdx nm) i (.safeIdx .clampIdx (.litI 0) "") hFreeD rfl
        exact evalPureIdx_frame M st _ (rm.getIdx BOUND_D i) _
          (by unfold RegMap.getIdx; simp [BOUND_D, BOUND_P]; exact list_all_getD _ _ _ _ hpD rfl)
          rfl (heD i hi) (fun x hx => by
            unfold RegMap.getIdx at hx; simp [BOUND_D, BOUND_P] at hx
            rw [hx] at hfr; exact lookupAssoc_cons_ne st.envIdx x nm v hfr)

private theorem eval_expectedStream {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (r : VMRegs V) (rm : RegMap) (a : Nat) (c : Int)
    (hAg : RegAgrees M st r rm) (ha : a < MAX_I_REGS) :
    evalAlgExprI M st (expectedStreamExpr rm a c) = .ok (r.getI a + c, st.budget) := by
  have heI := hAg.2.2.2.2.2.2.2.1 a ha
  unfold expectedStreamExpr
  by_cases hc : c == 0
  · simp only [hc, ↓reduceIte]
    have hc0 : c = 0 := beq_iff_eq.mp hc
    subst hc0
    simpa [Int.add_zero] using heI
  · simp only [hc, Bool.false_eq_true, ↓reduceIte]
    unfold evalAlgExprI
    rw [heI]
    dsimp only
    unfold evalAlgExprI
    rfl

private theorem eval_expectedSlotIdxs {V : Type} (M : ArithModel V) (st : AlgExecState V)
    (r : VMRegs V) (rm : RegMap) (tslot a b : Nat)
    (hAg : RegAgrees M st r rm)
    (hOk : (if tslot == T_INIT_POP || tslot == T_POP then a < MAX_IDX_REGS && b < MAX_IDX_REGS
            else if tslot == T_FIT || tslot == T_TRIAL || tslot == T_BEST_X || tslot == T_OUT_X then a < MAX_IDX_REGS
            else true) = true) :
    evalAlgIdxList M st (expectedSlotIdxs rm tslot a b) =
      .ok ((if tslot == T_INIT_POP || tslot == T_POP then [r.getIdx BOUND_P a, r.getIdx BOUND_D b]
            else if tslot == T_FIT then [r.getIdx BOUND_P a]
            else if tslot == T_TRIAL || tslot == T_BEST_X || tslot == T_OUT_X then [r.getIdx BOUND_D a]
            else [0]), st.budget) := by
  have heP := hAg.2.2.2.2.2.2.2.2.2.1
  have heD := hAg.2.2.2.2.2.2.2.2.2.2.1
  unfold expectedSlotIdxs
  by_cases h2 : (tslot == T_INIT_POP || tslot == T_POP) = true
  · simp only [h2, ↓reduceIte] at hOk ⊢
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hOk
    unfold evalAlgIdxList
    rw [heP a hOk.1]
    dsimp only
    unfold evalAlgIdxList
    rw [heD b hOk.2]
    dsimp only
    unfold evalAlgIdxList
    rfl
  · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hOk ⊢
    by_cases hf : (tslot == T_FIT) = true
    · simp only [hf, Bool.true_or, ↓reduceIte, decide_eq_true_eq] at hOk ⊢
      unfold evalAlgIdxList
      rw [heP a hOk]
      dsimp only
      unfold evalAlgIdxList
      rfl
    · simp only [hf, Bool.false_or, Bool.false_eq_true, ↓reduceIte] at hOk ⊢
      by_cases h1 : (tslot == T_TRIAL || tslot == T_BEST_X || tslot == T_OUT_X) = true
      · simp only [h1, ↓reduceIte, decide_eq_true_eq] at hOk ⊢
        unfold evalAlgIdxList
        rw [heD a hOk]
        dsimp only
        unfold evalAlgIdxList
        rfl
      · simp only [h1, Bool.false_eq_true, ↓reduceIte]
        simp [evalAlgIdxList, evalAlgExprIdx]

/-- Simulation step lemma for ALL 12 non-control-flow opcodes:
    if `checkSimpleMatch layout rm ins s = some rm'`, then `evalVMSimple` and `evalAlgStmt`
    either BOTH produce the exact same `FaultKind`, or BOTH succeed with `StatesRel M rm' st' vmSt'`! -/
theorem checkSimpleMatch_sound {V : Type} (M : ArithModel V) (layout : VMLayout)
    (rm rm' : RegMap) (ins : VMInstr) (s : AlgStmt)
    (st : AlgExecState V) (vmSt : VMExecState V)
    (hRel : StatesRel M rm st vmSt)
    (hChk : checkSimpleMatch layout rm ins s = some rm') :
    match evalAlgStmt M st s, evalVMSimple M layout vmSt ins with
    | .fault k1, .fault k2 => k1 = k2
    | .ok st', .ok vmSt'   => StatesRel M rm' st' vmSt'
    | _, _                 => False := by
  rcases hRel with ⟨hDims, hIn, hSt, hOut, hOr, hBud, hSh, hAg⟩
  unfold evalAlgStmt evalVMSimple
  rw [hBud]
  cases hTick : st.budget.tickStep with
  | fault k => simp
  | ok b1 =>
    simp only
    have hAg1 : RegAgrees M { st with budget := b1 } vmSt.regs rm :=
      regAgrees_frame M st { st with budget := b1 } vmSt.regs rm hAg rfl rfl rfl rfl rfl
    have heF1 := hAg1.2.2.2.2.2.2.1
    have heI1 := hAg1.2.2.2.2.2.2.2.1
    have heB1 := hAg1.2.2.2.2.2.2.2.2.1
    have heP1 := hAg1.2.2.2.2.2.2.2.2.2.1
    have heD1 := hAg1.2.2.2.2.2.2.2.2.2.2.1
    have hSlNil : ∀ tn, lookupAssoc st.envSlice tn = none := fun tn => by
      rw [hAg1.2.2.2.2.2.2.2.2.2.2.2]; rfl
    have hReadEqAll : ∀ tn, ({ vmSt with budget := b1 } : VMExecState V).readTensor tn = ({ st with budget := b1 } : AlgExecState V).readTensor tn := by
      intro tn; dsimp only [VMExecState.readTensor, AlgExecState.readTensor]; rw [hSt, hIn]
      rfl
    have hShEqAll : ∀ tn, ({ vmSt with budget := b1 } : VMExecState V).tensorShape tn = ({ st with budget := b1 } : AlgExecState V).tensorShape tn := by
      intro tn; dsimp only [VMExecState.tensorShape, AlgExecState.tensorShape]; rw [hSh, hDims]
      rfl
    unfold checkSimpleMatch at hChk
    -- Case-split on the 12 non-control-flow opcodes
    by_cases h0 : (ins.op == OP_BINOP_F) = true
    · simp only [h0, ↓reduceIte] at hChk ⊢
      split at hChk <;> try cases hChk
      rename_i bop nm bop' eA eB hdec
      obtain ⟨hcond, hrm⟩ := option_ite_some hChk
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
      rcases hcond with ⟨⟨⟨⟨⟨⟨hdst, ha⟩, hb⟩, hbop⟩, heA⟩, heB⟩, hFree⟩
      subst hbop heA heB hrm
      dsimp only
      simp only [hdec, evalAlgExprF, heF1 ins.a ha, heF1 ins.b hb]
      cases hm : M.binop bop (vmSt.regs.getF M ins.a) (vmSt.regs.getF M ins.b) with
      | none => simp
      | some v =>
        dsimp only
        exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm v b1 hAg1 hdst hFree⟩
    · simp only [h0, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
      by_cases h1 : (ins.op == OP_UNOP_F) = true
      · simp only [h1, ↓reduceIte] at hChk ⊢
        split at hChk <;> try cases hChk
        rename_i uop nm uop' eA hdec
        obtain ⟨hcond, hrm⟩ := option_ite_some hChk
        simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
        rcases hcond with ⟨⟨⟨⟨hdst, ha⟩, huop⟩, heA⟩, hFree⟩
        subst huop heA hrm
        dsimp only
        simp only [hdec, evalAlgExprF, heF1 ins.a ha]
        cases hm : M.unop uop (vmSt.regs.getF M ins.a) with
        | none => simp
        | some v =>
          dsimp only
          exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm v b1 hAg1 hdst hFree⟩
      · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
        by_cases h2 : (ins.op == OP_CMP_B) = true
        · simp only [h2, ↓reduceIte] at hChk ⊢
          split at hChk <;> try cases hChk
          rename_i cop nm cop' eA eB hdec
          obtain ⟨hcond, hrm⟩ := option_ite_some hChk
          simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
          rcases hcond with ⟨⟨⟨⟨⟨⟨hdst, ha⟩, hb⟩, hcop⟩, heA⟩, heB⟩, hFree⟩
          subst hcop heA heB hrm
          dsimp only
          simp only [hdec, evalAlgExprB, heF1 ins.a ha, heF1 ins.b hb]
          exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindB M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm _ b1 hAg1 hdst hFree⟩
        · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
          by_cases h3 : (ins.op == OP_LOGIC_MASK) = true
          · simp only [h3, ↓reduceIte] at hChk ⊢
            by_cases hs0 : (ins.subop == 0) = true
            · simp only [hs0, ↓reduceIte] at hChk ⊢
              split at hChk <;> try cases hChk
              rename_i nm eA eB
              obtain ⟨hcond, hrm⟩ := option_ite_some hChk
              simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
              rcases hcond with ⟨⟨⟨⟨⟨hdst, ha⟩, hb⟩, heA⟩, heB⟩, hFree⟩
              subst heA heB hrm
              dsimp only
              simp only [evalAlgExprB, heB1 ins.a ha, heB1 ins.b hb]
              cases vmSt.regs.getB ins.a <;>
                simp only [Bool.false_and, Bool.true_and, Bool.false_eq_true, ↓reduceIte] <;>
                exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindB M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm _ b1 hAg1 hdst hFree⟩
            · simp only [hs0, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
              by_cases hs1 : (ins.subop == 1) = true
              · simp only [hs1, ↓reduceIte] at hChk ⊢
                split at hChk <;> try cases hChk
                rename_i nm eA eB
                obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                rcases hcond with ⟨⟨⟨⟨⟨hdst, ha⟩, hb⟩, heA⟩, heB⟩, hFree⟩
                subst heA heB hrm
                dsimp only
                simp only [evalAlgExprB, heB1 ins.a ha, heB1 ins.b hb]
                cases vmSt.regs.getB ins.a <;>
                  simp only [Bool.false_or, Bool.true_or, Bool.false_eq_true, ↓reduceIte] <;>
                  exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindB M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm _ b1 hAg1 hdst hFree⟩
              · simp only [hs1, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
                by_cases hs2 : (ins.subop == 2) = true
                · simp only [hs2, ↓reduceIte] at hChk ⊢
                  split at hChk <;> try cases hChk
                  rename_i nm eA
                  obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                  rcases hcond with ⟨⟨⟨hdst, ha⟩, heA⟩, hFree⟩
                  subst heA hrm
                  dsimp only
                  simp only [evalAlgExprB, heB1 ins.a ha]
                  exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindB M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm _ b1 hAg1 hdst hFree⟩
                · simp only [hs2, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
                  split at hChk <;> try cases hChk
                  rename_i nm eC eT eF
                  obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                  rcases hcond with ⟨⟨⟨⟨⟨⟨⟨⟨hdst, ha⟩, hb⟩, _⟩, hc⟩, heC⟩, heT⟩, heF⟩, hFree⟩
                  subst heC heT heF hrm
                  dsimp only
                  simp only [evalAlgExprF, heB1 ins.a ha, heF1 ins.b hb, heF1 ins.c.toNat hc]
                  cases vmSt.regs.getB ins.a <;>
                    simp only [Bool.false_eq_true, ↓reduceIte] <;>
                    exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm _ b1 hAg1 hdst hFree⟩
          · simp only [h3, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
            by_cases h4 : (ins.op == OP_RAND_F) = true
            · simp only [h4, ↓reduceIte] at hChk ⊢
              split at hChk <;> try cases hChk
              rename_i nm isNorm' eSd eSm eSp
              obtain ⟨hcond, hrm⟩ := option_ite_some hChk
              simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
              rcases hcond with ⟨⟨⟨⟨⟨⟨⟨hdst, ha⟩, hb⟩, hisN⟩, heSd⟩, heSm⟩, heSp⟩, hFree⟩
              subst hisN heSd heSm heSp hrm
              have hStr := eval_expectedStream M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.a ins.c hAg1 ha
              dsimp only
              simp only [evalAlgExprF, heI1 3 (by decide), hStr, heI1 ins.b hb]
              cases hs0 : (ins.subop == 0) <;>
                simp only [bne, hs0, Bool.not_true, Bool.not_false, Bool.false_eq_true, ↓reduceIte] <;>
                exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm _ b1 hAg1 hdst hFree⟩
            · simp only [h4, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
              by_cases h5 : (ins.op == OP_SAFE_IDX) = true
              · simp only [h5, ↓reduceIte] at hChk ⊢
                obtain ⟨hpre, hChk1⟩ := option_ite_some_opt hChk
                simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at hpre
                rcases hpre with ⟨⟨⟨hDimOK, hdst⟩, ha⟩, hb⟩
                cases s with
                | letIdx nm dsym' rhs =>
                  dsimp only at hChk1
                  obtain ⟨hOk2, hChk2⟩ := option_ite_some_opt hChk1
                  simp only [Bool.and_eq_true, beq_iff_eq] at hOk2
                  rcases hOk2 with ⟨hdsym, hFreeT⟩
                  subst dsym'
                  by_cases hm0 : ((ins.subop &&& 3) == 0) = true
                  · simp only [hm0, ↓reduceIte] at hChk2 ⊢
                    obtain ⟨hrhs, hrm⟩ := option_ite_some hChk2
                    rw [beq_iff_eq] at hrhs; subst hrhs hrm
                    simp only [evalAlgExprIdx, evalAlgExprI, heI1 ins.a ha, evalSafeIdx, hDims]
                    exact ⟨rfl, hIn, hSt, hOut, hOr, rfl, hSh,
                           regAgrees_bindIdx M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm _ ins.dst nm _ b1 hAg1 hDimOK hdst hFreeT⟩
                  · simp only [hm0, Bool.false_eq_true, ↓reduceIte] at hChk2 ⊢
                    by_cases hm1 : ((ins.subop &&& 3) == 1) = true
                    · simp only [hm1, ↓reduceIte] at hChk2 ⊢
                      obtain ⟨hrhs, hrm⟩ := option_ite_some hChk2
                      rw [beq_iff_eq] at hrhs; subst hrhs hrm
                      simp only [evalAlgExprIdx, evalAlgExprI, heI1 ins.a ha, evalSafeIdx, hDims]
                      exact ⟨rfl, hIn, hSt, hOut, hOr, rfl, hSh,
                             regAgrees_bindIdx M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm _ ins.dst nm _ b1 hAg1 hDimOK hdst hFreeT⟩
                    · simp only [hm1, Bool.false_eq_true, ↓reduceIte] at hChk2 ⊢
                      obtain ⟨hrhs, hrm⟩ := option_ite_some hChk2
                      rw [beq_iff_eq] at hrhs; subst hrhs hrm
                      have hStr := eval_expectedStream M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.a ins.c hAg1 ha
                      simp only [evalAlgExprIdx, heI1 3 (by decide), hStr, heI1 ins.b hb, hDims]
                      exact ⟨rfl, hIn, hSt, hOut, hOr, rfl, hSh,
                             regAgrees_bindIdx M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm _ ins.dst nm _ b1 hAg1 hDimOK hdst hFreeT⟩
                | _ => cases hChk1
              · simp only [h5, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
                by_cases h6 : (ins.op == OP_POP_OP) = true
                · simp only [h6, ↓reduceIte] at hChk ⊢
                  split at hChk <;> try cases hChk
                  rename_i tname pop hSlot hPop
                  simp only [hSlot, hPop, hReadEqAll]
                  split at hChk <;> try cases hChk
                  · -- argmin
                    rename_i nm _ tn
                    obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                    simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                    rcases hcond with ⟨⟨⟨htn, hdim⟩, hdst⟩, hFree⟩; subst tn hrm
                    dsimp only
                    cases hr : ({ st with budget := b1 } : AlgExecState V).readTensor tname with
                    | none => simp [evalAlgExprIdx, hr]
                    | some arr =>
                      simp only [evalAlgExprIdx, hr]
                      exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindIdx M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.b ins.dst nm _ b1 hAg1 hdim hdst hFree⟩
                  · -- argmax
                    rename_i nm _ tn
                    obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                    simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                    rcases hcond with ⟨⟨⟨htn, hdim⟩, hdst⟩, hFree⟩; subst tn hrm
                    dsimp only
                    cases hr : ({ st with budget := b1 } : AlgExecState V).readTensor tname with
                    | none => simp [evalAlgExprIdx, hr]
                    | some arr =>
                      simp only [evalAlgExprIdx, hr]
                      exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindIdx M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.b ins.dst nm _ b1 hAg1 hdim hdst hFree⟩
                  · -- rankOf
                    rename_i nm tn argE
                    obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                    simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                    rcases hcond with ⟨⟨⟨⟨⟨⟨htn, hdim⟩, hdst⟩, _⟩, hc⟩, harg⟩, hFree⟩; subst tn harg hrm
                    have heIx : evalAlgExprIdx M ({ st with budget := b1 } : AlgExecState V) (rm.getIdx ins.b ins.c.toNat) = .ok (vmSt.regs.getIdx ins.b ins.c.toNat, b1) := by
                      rcases hdim with hp | hd
                      · rw [hp]; exact heP1 ins.c.toNat hc
                      · rw [hd]; exact heD1 ins.c.toNat hc
                    dsimp only
                    cases hr : ({ st with budget := b1 } : AlgExecState V).readTensor tname with
                    | none => simp [evalAlgExprI, heIx, hr]
                    | some arr =>
                      simp only [evalAlgExprI, heIx, hr]
                      exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindI M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm _ b1 hAg1 hdst hFree⟩
                  · -- reduceMin
                    rename_i nm tn
                    obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                    rcases hcond with ⟨⟨htn, hdst⟩, hFree⟩; subst tn hrm
                    dsimp only
                    cases hr : ({ st with budget := b1 } : AlgExecState V).readTensor tname with
                    | none => simp [evalAlgExprF, hr]
                    | some arr =>
                      simp only [evalAlgExprF, hr]
                      cases hred : popReduceMin M arr.toList with
                      | none => dsimp only
                      | some v =>
                        dsimp only
                        exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm v b1 hAg1 hdst hFree⟩
                  · -- reduceMax
                    rename_i nm tn
                    obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                    rcases hcond with ⟨⟨htn, hdst⟩, hFree⟩; subst tn hrm
                    dsimp only
                    cases hr : ({ st with budget := b1 } : AlgExecState V).readTensor tname with
                    | none => simp [evalAlgExprF, hr]
                    | some arr =>
                      simp only [evalAlgExprF, hr]
                      cases hred : popReduceMax M arr.toList with
                      | none => dsimp only
                      | some v =>
                        dsimp only
                        exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm v b1 hAg1 hdst hFree⟩
                  · -- reduceMean
                    rename_i nm tn
                    obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                    rcases hcond with ⟨⟨htn, hdst⟩, hFree⟩; subst tn hrm
                    dsimp only
                    cases hr : ({ st with budget := b1 } : AlgExecState V).readTensor tname with
                    | none => simp [evalAlgExprF, hr]
                    | some arr =>
                      simp only [evalAlgExprF, hr]
                      cases hred : M.reduceMean arr.toList with
                      | none => dsimp only
                      | some v =>
                        dsimp only
                        exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm v b1 hAg1 hdst hFree⟩
                  · -- reduceSum
                    rename_i nm tn
                    obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                    rcases hcond with ⟨⟨htn, hdst⟩, hFree⟩; subst tn hrm
                    dsimp only
                    cases hr : ({ st with budget := b1 } : AlgExecState V).readTensor tname with
                    | none => simp [evalAlgExprF, hr]
                    | some arr =>
                      simp only [evalAlgExprF, hr]
                      cases hred : M.reduceSum arr.toList with
                      | none => dsimp only
                      | some v =>
                        dsimp only
                        exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm v b1 hAg1 hdst hFree⟩
                · simp only [h6, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
                  by_cases h7 : (ins.op == OP_GATHER) = true
                  · simp only [h7, ↓reduceIte] at hChk ⊢
                    split at hChk <;> try cases hChk
                    rename_i tname nm tn idxs hSlot
                    obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                    rcases hcond with ⟨⟨⟨⟨htn, hdst⟩, ⟨hNeOut, hidxOk⟩⟩, hidxs⟩, hFree⟩
                    subst tn hidxs hrm
                    have hNotOut : (ins.subop == T_OUT_X) = false := by
                      cases hx : (ins.subop == T_OUT_X) <;> simp_all
                    have hIdxOk2 : (if ins.subop == T_INIT_POP || ins.subop == T_POP then ins.a < MAX_IDX_REGS && ins.b < MAX_IDX_REGS
                                    else if ins.subop == T_FIT || ins.subop == T_TRIAL || ins.subop == T_BEST_X || ins.subop == T_OUT_X then ins.a < MAX_IDX_REGS
                                    else true) = true := by
                      simp only [hNotOut, Bool.or_false]; exact hidxOk
                    have hEvalIx := eval_expectedSlotIdxs M { st with budget := b1 } vmSt.regs rm ins.subop ins.a ins.b hAg1 hIdxOk2
                    simp only [hNotOut, Bool.or_false] at hEvalIx
                    dsimp only
                    simp only [hSlot, evalAlgExprF, hEvalIx, hSlNil, hShEqAll, hReadEqAll]
                    cases hco : computeFlatOffset (({ st with budget := b1 } : AlgExecState V).tensorShape tname) _ with
                    | none => dsimp only
                    | some off =>
                      cases hrt : ({ st with budget := b1 } : AlgExecState V).readTensor tname with
                      | none => dsimp only
                      | some arr =>
                        dsimp only
                        cases hae : arr[off]? with
                        | none => dsimp only
                        | some v =>
                          dsimp only
                          by_cases hfin : M.isFinite v = true
                          · simp only [hfin, ↓reduceIte]
                            exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm v b1 hAg1 hdst hFree⟩
                          · simp [hfin]
                  · simp only [h7, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
                    by_cases h8 : (ins.op == OP_SCATTER) = true
                    · simp only [h8, ↓reduceIte] at hChk ⊢
                      split at hChk <;> try cases hChk
                      rename_i tname tn isAdd' idxs rhs hSlot
                      obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                      rcases hcond with ⟨⟨⟨⟨⟨⟨htn, hisAdd⟩, ⟨⟨hNeIn, hNeOut⟩, hidxOk⟩⟩, _⟩, hcLt⟩, hidxs⟩, hrhs⟩
                      subst tn isAdd' hidxs hrhs hrm
                      have hNotIn : ((ins.subop &&& 0x0F) == T_INIT_POP) = false := by
                        cases hx : ((ins.subop &&& 0x0F) == T_INIT_POP) <;> simp_all
                      have hNotOut : ((ins.subop &&& 0x0F) == T_OUT_X) = false := by
                        cases hx : ((ins.subop &&& 0x0F) == T_OUT_X) <;> simp_all
                      have hIdxOk2 : (if (ins.subop &&& 0x0F) == T_INIT_POP || (ins.subop &&& 0x0F) == T_POP then ins.a < MAX_IDX_REGS && ins.b < MAX_IDX_REGS
                                      else if (ins.subop &&& 0x0F) == T_FIT || (ins.subop &&& 0x0F) == T_TRIAL || (ins.subop &&& 0x0F) == T_BEST_X || (ins.subop &&& 0x0F) == T_OUT_X then ins.a < MAX_IDX_REGS
                                      else true) = true := by
                        simp only [hNotIn, Bool.false_or, hNotOut, Bool.or_false, beq_iff_eq]; exact hidxOk
                      have hEvalIx := eval_expectedSlotIdxs M { st with budget := b1 } vmSt.regs rm (ins.subop &&& 0x0F) ins.a ins.b hAg1 hIdxOk2
                      simp only [hNotIn, Bool.false_or, hNotOut, Bool.or_false] at hEvalIx
                      dsimp only
                      simp only [hSlot, hEvalIx, heF1 ins.c.toNat hcLt, VMExecState.tensorShape, AlgExecState.tensorShape, hSh, hDims, hSt, Bool.false_eq_true, ↓reduceIte]
                      by_cases hfin : (!M.isFinite (vmSt.regs.getF M ins.c.toNat)) = true
                      · simp [hfin]
                      · simp only [hfin, Bool.false_eq_true, ↓reduceIte]
                        generalize hco : computeFlatOffset (match lookupAssoc st.tensorShapes tname with | some syms => List.map st.dims.lookup syms | none => [])
                            (if ((ins.subop &&& 0x0F) == T_POP) = true then [vmSt.regs.getIdx BOUND_P ins.a, vmSt.regs.getIdx BOUND_D ins.b]
                             else if ((ins.subop &&& 0x0F) == T_FIT) = true then [vmSt.regs.getIdx BOUND_P ins.a]
                             else if ((ins.subop &&& 0x0F) == T_TRIAL || (ins.subop &&& 0x0F) == T_BEST_X) = true then [vmSt.regs.getIdx BOUND_D ins.a]
                             else [0]) = offOpt
                        cases offOpt with
                        | none => rfl
                        | some off =>
                          dsimp only
                          generalize hnv : (if ((ins.subop >>> 4) &&& 1) == 1 then match st.states.readAt tname off with | some oldV => M.binop .add oldV (vmSt.regs.getF M ins.c.toNat) | none => none else some (vmSt.regs.getF M ins.c.toNat)) = nvOpt
                          cases nvOpt with
                          | none => rfl
                          | some nv =>
                            dsimp only
                            by_cases hfin2 : (!M.isFinite nv) = true
                            · simp [hfin2]
                            · simp only [hfin2, Bool.false_eq_true, ↓reduceIte]
                              generalize hw : st.states.writeAt tname off nv = smOpt
                              cases smOpt with
                              | none => rfl
                              | some sm' =>
                                dsimp only
                                exact ⟨rfl, hIn, rfl, hOut, hOr, rfl, rfl, regAgrees_frame M ({ st with budget := b1 } : AlgExecState V) _ vmSt.regs rm hAg1 rfl rfl rfl rfl rfl⟩
                    · simp only [h8, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
                      by_cases h9 : (ins.op == OP_ORACLE_EVAL) = true
                      · simp only [h9, ↓reduceIte] at hChk ⊢
                        split at hChk <;> try cases hChk
                        rename_i oname tname nm oname' tn rowOpt hOrN hSlot
                        obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                        simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                        rcases hcond with ⟨⟨⟨⟨⟨hon, htn⟩, hdst⟩, hidxOk⟩, hrow⟩, hFree⟩
                        subst oname' tn rowOpt hrm
                        dsimp only
                        simp only [hOrN, hSlot, evalAlgExprF]
                        cases hTO : b1.tickOracle with
                        | fault k => dsimp only
                        | ok b2 =>
                          dsimp only
                          by_cases h2d : (ins.subop == T_POP || ins.subop == T_INIT_POP) = true
                          · simp only [h2d, ↓reduceIte, Bool.not_true, Bool.false_eq_true] at hidxOk ⊢
                            have heP2 : evalAlgExprIdx M { st with budget := b2 } (rm.getIdx BOUND_P ins.a) = .ok (vmSt.regs.getIdx BOUND_P ins.a, b2) :=
                              (regAgrees_frame M { st with budget := b1 } { st with budget := b2 } vmSt.regs rm hAg1 rfl rfl rfl rfl rfl).2.2.2.2.2.2.2.2.2.1 ins.a hidxOk
                            simp only [heP2, hShEqAll, hReadEqAll]
                            cases hts : ({ st with budget := b1 } : AlgExecState V).tensorShape tname with
                            | nil => dsimp only
                            | cons rows r1 =>
                              cases r1 with
                              | nil => dsimp only
                              | cons cols r2 =>
                                cases r2 with
                                | cons _ _ => dsimp only
                                | nil =>
                                  cases hrt : ({ st with budget := b1 } : AlgExecState V).readTensor tname with
                                  | none => dsimp only
                                  | some arr =>
                                    dsimp only
                                    by_cases hlt : vmSt.regs.getIdx BOUND_P ins.a < rows
                                    · simp only [hlt, ↓reduceIte]
                                      cases hsl : sliceArrayRange arr (vmSt.regs.getIdx BOUND_P ins.a * cols) cols M.zero with
                                      | none => dsimp only
                                      | some vec =>
                                        dsimp only
                                        by_cases hallF : (!vec.all M.isFinite) = true
                                        · simp [hallF]
                                        · simp only [hallF, Bool.false_eq_true, ↓reduceIte, hOr]
                                          cases hor : st.oracles oname vec with
                                          | none => dsimp only
                                          | some res =>
                                            dsimp only
                                            by_cases hrf : M.isFinite res = true
                                            · simp only [hrf, ↓reduceIte]
                                              exact ⟨hDims, hIn, hSt, hOut, rfl, rfl, hSh, regAgrees_bindF M { st with budget := b1 } vmSt.regs rm ins.dst nm res b2 hAg1 hdst hFree⟩
                                            · simp only [hrf, Bool.false_eq_true, ↓reduceIte]
                                    · simp only [hlt, ↓reduceIte]
                          · simp only [h2d, Bool.false_eq_true, ↓reduceIte, Bool.not_false, hSlNil, hReadEqAll]
                            cases hrt : ({ st with budget := b1 } : AlgExecState V).readTensor tname with
                            | none => dsimp only
                            | some arr =>
                              dsimp only
                              by_cases hallF : (!arr.toList.all M.isFinite) = true
                              · simp only [hallF, ↓reduceIte]
                              · simp only [hallF, Bool.false_eq_true, ↓reduceIte, hOr]
                                cases hor : st.oracles oname arr.toList with
                                | none => dsimp only
                                | some res =>
                                  dsimp only
                                  by_cases hrf : M.isFinite res = true
                                  · simp only [hrf, ↓reduceIte]
                                    exact ⟨hDims, hIn, hSt, hOut, rfl, rfl, hSh, regAgrees_bindF M { st with budget := b1 } vmSt.regs rm ins.dst nm res b2 hAg1 hdst hFree⟩
                                  · simp only [hrf, Bool.false_eq_true, ↓reduceIte]
                      · simp only [h9, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
                        by_cases h14 : (ins.op == OP_CAST_CONST) = true
                        · simp only [h14, ↓reduceIte] at hChk ⊢
                          by_cases hs0 : (ins.subop == 0) = true
                          · simp only [hs0, ↓reduceIte] at hChk ⊢
                            split at hChk <;> try cases hChk
                            rename_i nm eA
                            obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                            simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                            rcases hcond with ⟨⟨⟨hdst, ha⟩, heA⟩, hFree⟩
                            subst heA hrm
                            dsimp only
                            simp only [evalAlgExprF, heI1 ins.a ha]
                            exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm _ b1 hAg1 hdst hFree⟩
                          · simp only [hs0, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
                            by_cases hs1 : (ins.subop == 1) = true
                            · simp only [hs1, ↓reduceIte] at hChk ⊢
                              split at hChk <;> try cases hChk
                              rename_i nm eA
                              obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                              simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                              rcases hcond with ⟨⟨⟨hdst, ha⟩, heA⟩, hFree⟩
                              subst heA hrm
                              dsimp only
                              simp only [evalAlgExprI, heF1 ins.a ha]
                              exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindI M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm _ b1 hAg1 hdst hFree⟩
                            · simp only [hs1, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
                              split at hChk <;> try cases hChk
                              rename_i nm r
                              obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                              simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                              rcases hcond with ⟨⟨hdst, hr⟩, hFree⟩
                              subst hr hrm
                              dsimp only
                              simp only [evalAlgExprF]
                              exact ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, regAgrees_bindF M ({ st with budget := b1 } : AlgExecState V) vmSt.regs rm ins.dst nm _ b1 hAg1 hdst hFree⟩
                        · simp only [h14, Bool.false_eq_true, ↓reduceIte] at hChk ⊢
                          by_cases h15 : (ins.op == OP_STORE_OUT) = true
                          · simp only [h15, ↓reduceIte] at hChk ⊢
                            split at hChk <;> try cases hChk
                            rename_i tname tn idxs rhs hSlot
                            obtain ⟨hcond, hrm⟩ := option_ite_some hChk
                            simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
                            rcases hcond with ⟨⟨⟨⟨⟨htn, hidxOk⟩, _⟩, hcLt⟩, hidxs⟩, hrhs⟩
                            subst tn hidxs hrhs hrm
                            have hEvalIx : evalAlgIdxList M { st with budget := b1 } (expectedSlotIdxs rm ins.subop ins.a 0) =
                                .ok ((if ins.subop == T_OUT_X then [vmSt.regs.getIdx BOUND_D ins.a] else [0]), b1) := by
                              rcases hidxOk with ⟨hX, ha⟩ | hF
                              · rw [hX]
                                unfold expectedSlotIdxs
                                simp only [T_OUT_X, T_INIT_POP, T_POP, T_FIT, T_TRIAL, T_BEST_X,
                                           Nat.reduceBEq, Bool.or_false, Bool.or_true, ↓reduceIte, Bool.false_eq_true]
                                unfold evalAlgIdxList
                                rw [heD1 ins.a ha]; dsimp only; unfold evalAlgIdxList; rfl
                              · rw [hF]
                                unfold expectedSlotIdxs
                                simp only [T_OUT_F, T_OUT_X, T_INIT_POP, T_POP, T_FIT, T_TRIAL, T_BEST_X,
                                           Nat.reduceBEq, Bool.or_false, Bool.false_eq_true, ↓reduceIte]
                                unfold evalAlgIdxList evalAlgExprIdx; dsimp only; unfold evalAlgIdxList; rfl
                            dsimp only
                            simp only [hSlot, hEvalIx, heF1 ins.c.toNat hcLt, VMExecState.tensorShape, AlgExecState.tensorShape, hSh, hDims, hOut, Bool.false_eq_true, ↓reduceIte]
                            by_cases hfin : (!M.isFinite (vmSt.regs.getF M ins.c.toNat)) = true
                            · simp [hfin]
                            · simp only [hfin, Bool.false_eq_true, ↓reduceIte]
                              generalize hco : computeFlatOffset (match lookupAssoc st.tensorShapes tname with | some syms => List.map st.dims.lookup syms | none => [])
                                  (if (ins.subop == T_OUT_X) = true then [vmSt.regs.getIdx BOUND_D ins.a] else [0]) = offOpt
                              cases offOpt with
                              | none => rfl
                              | some off =>
                                dsimp only
                                generalize hw : st.outputs.writeAt tname off (vmSt.regs.getF M ins.c.toNat) = omOpt
                                cases omOpt with
                                | none => rfl
                                | some om' =>
                                  dsimp only
                                  exact ⟨rfl, hIn, hSt, rfl, hOr, rfl, rfl, regAgrees_frame M ({ st with budget := b1 } : AlgExecState V) _ vmSt.regs rm hAg1 rfl rfl rfl rfl rfl⟩
                          · simp only [h15, Bool.false_eq_true, ↓reduceIte] at hChk
                            cases hChk

private theorem evalAlgStmts_dims_eq {V : Type} (M : ArithModel V) :
    ∀ (st st' : AlgExecState V) (ss : List AlgStmt),
      evalAlgStmts M st ss = .ok st' → st'.dims = st.dims := by
  have hAll : ∀ (n : Nat),
      (∀ (s : AlgStmt) (st st' : AlgExecState V), sizeOf s ≤ n →
        evalAlgStmt M st s = .ok st' → st'.dims = st.dims) ∧
      (∀ (ss : List AlgStmt) (st st' : AlgExecState V), sizeOf ss ≤ n →
        evalAlgStmts M st ss = .ok st' → st'.dims = st.dims) := by
    intro n
    induction n with
    | zero =>
      refine ⟨fun s _ _ hsz _ => by cases s <;> simp at hsz,
              fun ss _ _ hsz _ => by cases ss <;> simp at hsz⟩
    | succ k ih =>
      rcases ih with ⟨ihS, ihL⟩
      have hStmt : ∀ (s : AlgStmt) (st st' : AlgExecState V), sizeOf s ≤ k + 1 →
          evalAlgStmt M st s = .ok st' → st'.dims = st.dims := by
        intro s st st' hsz h
        cases s with
        | letFloat nm rhs =>
          unfold evalAlgStmt at h
          cases hT : st.budget.tickStep with
          | fault _ => simp [hT] at h
          | ok b1 =>
            simp only [hT] at h
            cases hE : evalAlgExprF M { st with budget := b1 } rhs with
            | fault _ => simp [hE] at h
            | ok p => simp only [hE] at h; cases h; rfl
        | letInt nm rhs =>
          unfold evalAlgStmt at h
          cases hT : st.budget.tickStep with
          | fault _ => simp [hT] at h
          | ok b1 =>
            simp only [hT] at h
            cases hE : evalAlgExprI M { st with budget := b1 } rhs with
            | fault _ => simp [hE] at h
            | ok p => simp only [hE] at h; cases h; rfl
        | letBool nm rhs =>
          unfold evalAlgStmt at h
          cases hT : st.budget.tickStep with
          | fault _ => simp [hT] at h
          | ok b1 =>
            simp only [hT] at h
            cases hE : evalAlgExprB M { st with budget := b1 } rhs with
            | fault _ => simp [hE] at h
            | ok p => simp only [hE] at h; cases h; rfl
        | letIdx nm dsym rhs =>
          unfold evalAlgStmt at h
          cases hT : st.budget.tickStep with
          | fault _ => simp [hT] at h
          | ok b1 =>
            simp only [hT] at h
            cases hE : evalAlgExprIdx M { st with budget := b1 } rhs with
            | fault _ => simp [hE] at h
            | ok p => simp only [hE] at h; cases h; rfl
        | letSlice nm tn rowOpt =>
          unfold evalAlgStmt at h
          cases hT : st.budget.tickStep with
          | fault _ => simp [hT] at h
          | ok b1 =>
            simp only [hT] at h
            cases rowOpt with
            | none => cases h; rfl
            | some rE =>
              cases hE : evalAlgExprIdx M { st with budget := b1 } rE with
              | fault _ => simp [hE] at h
              | ok p => simp only [hE] at h; cases h; rfl
        | store tn isOut isAdd idxs rhs =>
          unfold evalAlgStmt at h
          cases hT : st.budget.tickStep with
          | fault _ => simp [hT] at h
          | ok b1 =>
            simp only [hT] at h
            cases hI : evalAlgIdxList M { st with budget := b1 } idxs with
            | fault _ => simp [hI] at h
            | ok p1 =>
              simp only [hI] at h
              cases hV : evalAlgExprF M { st with budget := p1.2 } rhs with
              | fault _ => simp [hV] at h
              | ok p2 =>
                simp only [hV] at h
                split at h
                · cases h
                · split at h
                  · cases h
                  · split at h
                    · cases h
                    · split at h
                      · cases h
                      · split at h
                        · cases h
                        · split at h <;> (cases h; rfl)
        | ifStmt cond tBody eBody =>
          unfold evalAlgStmt at h
          cases hT : st.budget.tickStep with
          | fault _ => simp [hT] at h
          | ok b1 =>
            simp only [hT] at h
            cases hC : evalAlgExprB M { st with budget := b1 } cond with
            | fault _ => simp [hC] at h
            | ok p =>
              simp only [hC] at h
              cases hcv : p.1 with
              | true =>
                simp only [hcv, ↓reduceIte] at h
                cases hB : evalAlgStmts M { st with budget := p.2 } tBody with
                | fault _ => simp [hB] at h
                | ok st2 =>
                  simp only [hB] at h; cases h
                  exact ihL tBody { st with budget := p.2 } st2 (by simp at hsz; omega) hB
              | false =>
                simp only [hcv, Bool.false_eq_true, ↓reduceIte] at h
                cases hB : evalAlgStmts M { st with budget := p.2 } eBody with
                | fault _ => simp [hB] at h
                | ok st2 =>
                  simp only [hB] at h; cases h
                  exact ihL eBody { st with budget := p.2 } st2 (by simp at hsz; omega) hB
        | forLoop iv idxOpt bSym body =>
          unfold evalAlgStmt at h
          cases hT : st.budget.tickStep with
          | fault _ => simp [hT] at h
          | ok b1 =>
            simp only [hT] at h
            have hIter : ∀ (rem i : Nat) (s0 s1 : AlgExecState V),
                evalAlgForIter M s0 iv idxOpt body i rem = .ok s1 → s1.dims = s0.dims := by
              intro rem
              induction rem with
              | zero => intro i s0 s1 hi; unfold evalAlgForIter at hi; cases hi; rfl
              | succ r ihr =>
                intro i s0 s1 hi
                unfold evalAlgForIter at hi
                cases hTk : s0.budget.tickStep with
                | fault _ => simp [hTk] at hi
                | ok bt =>
                  simp only [hTk] at hi
                  split at hi
                  · cases hi
                  · rename_i stAfter hB
                    have h1 := ihL body _ stAfter (by simp at hsz; omega) hB
                    have h2 := ihr (i + 1) _ s1 hi
                    exact h2.trans h1
            exact hIter (st.dims.lookup bSym) 0 { st with budget := b1 } st' h
      refine ⟨hStmt, ?_⟩
      intro ss st st' hsz h
      cases ss with
      | nil => unfold evalAlgStmts at h; cases h; rfl
      | cons s sr =>
        unfold evalAlgStmts at h
        cases h1 : evalAlgStmt M st s <;> simp [h1] at h
        exact (ihL sr _ st' (by simp at hsz; omega) h).trans (hStmt s st _ (by simp at hsz; omega) h1)
  intro st st' ss h
  exact (hAll (sizeOf ss)).2 ss st st' (Nat.le_refl _) h

/-- Block & block-list simulation theorem covering ALL control flow (`if`/`else`, `for`),
    lexical `VMRegFrame` scope restoration, and sequential composition! -/
theorem checkBlocksMatch_sound {V : Type} (M : ArithModel V) (layout : VMLayout) :
    ∀ (n : Nat),
      (∀ (blk : VMBlock) (s : AlgStmt) (rm rm' : RegMap) (st : AlgExecState V) (vmSt : VMExecState V),
        sizeOf blk ≤ n → StatesRel M rm st vmSt → checkBlockMatch layout rm blk s = some rm' →
        match evalAlgStmt M st s, evalVMBlock M layout vmSt blk with
        | .fault k1, .fault k2 => k1 = k2
        | .ok st', .ok vmSt'   => StatesRel M rm' st' vmSt'
        | _, _                 => False) ∧
      (∀ (blks : List VMBlock) (ss : List AlgStmt) (rm rm' : RegMap) (st : AlgExecState V) (vmSt : VMExecState V),
        sizeOf blks ≤ n → StatesRel M rm st vmSt → checkBlocksMatch layout rm blks ss = some rm' →
        match evalAlgStmts M st ss, evalVMBlocks M layout vmSt blks with
        | .fault k1, .fault k2 => k1 = k2
        | .ok st', .ok vmSt'   => StatesRel M rm' st' vmSt'
        | _, _                 => False) := by
  intro n
  induction n with
  | zero =>
    refine ⟨fun blk _ _ _ _ _ hsz _ _ => by cases blk <;> simp at hsz,
            fun blks _ _ _ _ _ hsz _ _ => by cases blks <;> simp at hsz⟩
  | succ k ih =>
    obtain ⟨ihB, ihL⟩ := ih
    have hBlk : ∀ (blk : VMBlock) (s : AlgStmt) (rm rm' : RegMap) (st : AlgExecState V) (vmSt : VMExecState V),
        sizeOf blk ≤ k + 1 → StatesRel M rm st vmSt → checkBlockMatch layout rm blk s = some rm' →
        match evalAlgStmt M st s, evalVMBlock M layout vmSt blk with
        | .fault k1, .fault k2 => k1 = k2
        | .ok st', .ok vmSt'   => StatesRel M rm' st' vmSt'
        | _, _                 => False := by
      intro blk s rm rm' st vmSt hsz hRel hChk
      cases blk with
      | simple _ ins =>
        unfold checkBlockMatch at hChk
        unfold evalVMBlock
        exact checkSimpleMatch_sound M layout rm rm' ins s st vmSt hRel hChk
      | ifBlk _ _ _ ins tBody eBody =>
        cases s with
        | ifStmt cond tSrc eSrc =>
          unfold checkBlockMatch at hChk
          obtain ⟨hcond, hChk1⟩ := option_ite_some_opt hChk
          simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
          rcases hcond with ⟨ha, hceq⟩
          subst hceq
          cases htChk : checkBlocksMatch layout rm tBody tSrc with
          | none => simp [htChk] at hChk1
          | some rmt =>
            cases heChk : checkBlocksMatch layout rm eBody eSrc with
            | none => simp [htChk, heChk] at hChk1
            | some rme =>
              rw [htChk, heChk] at hChk1; cases hChk1
              rcases hRel with ⟨hDims, hIn, hSt, hOut, hOr, hBud, hSh, hAg⟩
              unfold evalAlgStmt evalVMBlock
              rw [hBud]
              cases hTick : st.budget.tickStep with
              | fault fk => simp
              | ok b1 =>
                let st1 := { st with budget := b1 }
                let vm1 := { vmSt with budget := b1 }
                have hAg1 := regAgrees_frame M st st1 vmSt.regs rm hAg rfl rfl rfl rfl rfl
                have hRel1 : StatesRel M rm st1 vm1 := ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, hAg1⟩
                have heB := hAg1.2.2.2.2.2.2.2.2.1 ins.a ha
                dsimp only
                rw [heB]
                dsimp only
                have hszT : sizeOf tBody ≤ k := by simp at hsz; omega
                have hszE : sizeOf eBody ≤ k := by simp at hsz; omega
                cases hcv : vmSt.regs.getB ins.a with
                | true =>
                  simp only [↓reduceIte]
                  have hStep := ihL tBody tSrc rm rmt st1 vm1 hszT hRel1 htChk
                  cases hs2 : evalAlgStmts M st1 tSrc with
                  | fault k1 =>
                    cases hv2 : evalVMBlocks M layout vm1 tBody with
                    | fault k2 => simp only [hs2, hv2] at hStep ⊢; exact hStep
                    | ok _     => simp only [hs2, hv2] at hStep
                  | ok st2 =>
                    cases hv2 : evalVMBlocks M layout vm1 tBody with
                    | fault _  => simp only [hs2, hv2] at hStep
                    | ok vm2   =>
                      simp only [hs2, hv2] at hStep ⊢
                      have hD2s := evalAlgStmts_dims_eq M st1 st2 tSrc hs2
                      rcases hStep with ⟨hD2, hI2, hS2, hO2, hOr2, hB2, hSh2, _⟩
                      exact ⟨hD2, hI2, hS2, hO2, hOr2, hB2, hSh2,
                             regAgrees_frame M st1 _ vmSt.regs rm hAg1 hD2s rfl rfl rfl rfl⟩
                | false =>
                  simp only [Bool.false_eq_true, ↓reduceIte]
                  have hStep := ihL eBody eSrc rm rme st1 vm1 hszE hRel1 heChk
                  cases hs2 : evalAlgStmts M st1 eSrc with
                  | fault k1 =>
                    cases hv2 : evalVMBlocks M layout vm1 eBody with
                    | fault k2 => simp only [hs2, hv2] at hStep ⊢; exact hStep
                    | ok _     => simp only [hs2, hv2] at hStep
                  | ok st2 =>
                    cases hv2 : evalVMBlocks M layout vm1 eBody with
                    | fault _  => simp only [hs2, hv2] at hStep
                    | ok vm2   =>
                      simp only [hs2, hv2] at hStep ⊢
                      have hD2s := evalAlgStmts_dims_eq M st1 st2 eSrc hs2
                      rcases hStep with ⟨hD2, hI2, hS2, hO2, hOr2, hB2, hSh2, _⟩
                      exact ⟨hD2, hI2, hS2, hO2, hOr2, hB2, hSh2,
                             regAgrees_frame M st1 _ vmSt.regs rm hAg1 hD2s rfl rfl rfl rfl⟩
        | _ => unfold checkBlockMatch at hChk; cases hChk
      | forBlk _ _ ins body =>
        cases s with
        | forLoop ivName idxName boundSym srcBody =>
          unfold checkBlockMatch at hChk
          obtain ⟨hpre, hChk1⟩ := option_ite_some_opt hChk
          simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hpre
          rcases hpre with ⟨⟨hBnd, hdst⟩, hFreeI⟩
          subst hBnd
          rcases hRel with ⟨hDims, hIn, hSt, hOut, hOr, hBud, hSh, hAg⟩
          unfold evalAlgStmt evalVMBlock
          rw [hBud]
          cases hTick : st.budget.tickStep with
          | fault fk => simp
          | ok b1 =>
            have hBndEq : vmSt.dims.lookup (layout.boundSym ins.subop) = st.dims.lookup (layout.boundSym ins.subop) := by
              rw [hDims]
            dsimp only
            rw [hBndEq]
            let st1 := { st with budget := b1 }
            let vm1 := { vmSt with budget := b1 }
            have hAg1 := regAgrees_frame M st st1 vmSt.regs rm hAg rfl rfl rfl rfl rfl
            have hRel1 : StatesRel M rm st1 vm1 := ⟨hDims, hIn, hSt, hOut, hOr, rfl, hSh, hAg1⟩
            have hszB : sizeOf body ≤ k := by simp at hsz; omega
            by_cases hHasIdx : (ins.subop == BOUND_P || ins.subop == BOUND_D) = true
            · cases idxName with
              | none => simp [hHasIdx] at hChk1
              | some xn =>
                simp only [hHasIdx] at hChk1
                obtain ⟨hpre2, hChk2⟩ := option_ite_some_opt hChk1
                simp only [Bool.and_eq_true, decide_eq_true_eq] at hpre2
                rcases hpre2 with ⟨haLt, hFreeX⟩
                cases hBodyChk : checkBlocksMatch layout ((rm.setI ins.dst (.varI ivName)).setIdx ins.subop ins.a (.varIdx xn)) body srcBody with
                | none => simp [hBodyChk] at hChk2
                | some rmBody =>
                  rw [hBodyChk] at hChk2; cases hChk2
                  have hDimOK : ins.subop = BOUND_P ∨ ins.subop = BOUND_D := by
                    simp only [Bool.or_eq_true, beq_iff_eq] at hHasIdx; exact hHasIdx
                  have hIter : ∀ (rem i : Nat) (s0 : AlgExecState V) (v0 : VMExecState V),
                      StatesRel M rm s0 v0 →
                      match evalAlgForIter M s0 ivName (some xn) srcBody i rem,
                            evalVMForIter M layout v0 ins body i rem with
                      | .fault k1, .fault k2 => k1 = k2
                      | .ok s', .ok v'       => StatesRel M rm s' v'
                      | _, _                 => False := by
                    intro rem
                    induction rem with
                    | zero =>
                      intro i s0 v0 hr0; unfold evalAlgForIter evalVMForIter; exact hr0
                    | succ r ihr =>
                      intro i s0 v0 hr0
                      rcases hr0 with ⟨hD0, hI0, hS0, hO0, hOr0, hB0, hSh0, hAg0⟩
                      unfold evalAlgForIter evalVMForIter
                      rw [hB0]
                      cases hT0 : s0.budget.tickStep with
                      | fault fk => simp
                      | ok bt =>
                        simp only [hHasIdx, ↓reduceIte]
                        have hAgI := regAgrees_bindI M s0 v0.regs rm ins.dst ivName (Int.ofNat i) bt hAg0 hdst hFreeI
                        have hAgIX := regAgrees_bindIdx M { s0 with envI := (ivName, Int.ofNat i) :: s0.envI, budget := bt }
                          (v0.regs.setI ins.dst (Int.ofNat i)) (rm.setI ins.dst (.varI ivName))
                          ins.subop ins.a xn i bt hAgI hDimOK haLt hFreeX
                        let sIter : AlgExecState V := { s0 with envI := (ivName, Int.ofNat i) :: s0.envI, envIdx := (xn, i) :: s0.envIdx, budget := bt }
                        let vIter : VMExecState V := { v0 with regs := (v0.regs.setI ins.dst (Int.ofNat i)).setIdx ins.subop ins.a i, budget := bt }
                        have hRelIter : StatesRel M ((rm.setI ins.dst (.varI ivName)).setIdx ins.subop ins.a (.varIdx xn)) sIter vIter :=
                          ⟨hD0, hI0, hS0, hO0, hOr0, rfl, hSh0, hAgIX⟩
                        have hBody := ihL body srcBody _ rmBody sIter vIter hszB hRelIter hBodyChk
                        cases hsA : evalAlgStmts M sIter srcBody with
                        | fault k1 =>
                          cases hvA : evalVMBlocks M layout vIter body with
                          | fault k2 => simp only [hsA, hvA] at hBody ⊢; exact hBody
                          | ok _     => simp only [hsA, hvA] at hBody
                        | ok stA =>
                          cases hvA : evalVMBlocks M layout vIter body with
                          | fault _  => simp only [hsA, hvA] at hBody
                          | ok vmA   =>
                            simp only [hsA, hvA] at hBody ⊢
                            have hDAs := evalAlgStmts_dims_eq M sIter stA srcBody hsA
                            rcases hBody with ⟨hDA, hIA, hSA, hOA, hOrA, hBA, hShA, _⟩
                            have hRelNext : StatesRel M rm
                                { stA with envF := s0.envF, envI := s0.envI, envB := s0.envB, envIdx := s0.envIdx, envSlice := s0.envSlice }
                                { vmA with regs := v0.regs } :=
                              ⟨hDA, hIA, hSA, hOA, hOrA, hBA, hShA,
                               regAgrees_frame M s0 _ v0.regs rm hAg0 hDAs rfl rfl rfl rfl⟩
                            exact ihr (i + 1) _ _ hRelNext
                  exact hIter _ 0 st1 vm1 hRel1
            · cases idxName with
              | some _ => simp [hHasIdx] at hChk1
              | none =>
                simp only [hHasIdx] at hChk1
                cases hBodyChk : checkBlocksMatch layout (rm.setI ins.dst (.varI ivName)) body srcBody with
                | none => simp [hBodyChk] at hChk1
                | some rmBody =>
                  rw [hBodyChk] at hChk1; cases hChk1
                  have hIter : ∀ (rem i : Nat) (s0 : AlgExecState V) (v0 : VMExecState V),
                      StatesRel M rm s0 v0 →
                      match evalAlgForIter M s0 ivName none srcBody i rem,
                            evalVMForIter M layout v0 ins body i rem with
                      | .fault k1, .fault k2 => k1 = k2
                      | .ok s', .ok v'       => StatesRel M rm s' v'
                      | _, _                 => False := by
                    intro rem
                    induction rem with
                    | zero =>
                      intro i s0 v0 hr0; unfold evalAlgForIter evalVMForIter; exact hr0
                    | succ r ihr =>
                      intro i s0 v0 hr0
                      rcases hr0 with ⟨hD0, hI0, hS0, hO0, hOr0, hB0, hSh0, hAg0⟩
                      unfold evalAlgForIter evalVMForIter
                      rw [hB0]
                      cases hT0 : s0.budget.tickStep with
                      | fault fk => simp
                      | ok bt =>
                        simp only [hHasIdx, Bool.false_eq_true, ↓reduceIte]
                        have hAgI := regAgrees_bindI M s0 v0.regs rm ins.dst ivName (Int.ofNat i) bt hAg0 hdst hFreeI
                        let sIter : AlgExecState V := { s0 with envI := (ivName, Int.ofNat i) :: s0.envI, budget := bt }
                        let vIter : VMExecState V := { v0 with regs := v0.regs.setI ins.dst (Int.ofNat i), budget := bt }
                        have hRelIter : StatesRel M (rm.setI ins.dst (.varI ivName)) sIter vIter :=
                          ⟨hD0, hI0, hS0, hO0, hOr0, rfl, hSh0, hAgI⟩
                        have hBody := ihL body srcBody _ rmBody sIter vIter hszB hRelIter hBodyChk
                        cases hsA : evalAlgStmts M sIter srcBody with
                        | fault k1 =>
                          cases hvA : evalVMBlocks M layout vIter body with
                          | fault k2 => simp only [hsA, hvA] at hBody ⊢; exact hBody
                          | ok _     => simp only [hsA, hvA] at hBody
                        | ok stA =>
                          cases hvA : evalVMBlocks M layout vIter body with
                          | fault _  => simp only [hsA, hvA] at hBody
                          | ok vmA   =>
                            simp only [hsA, hvA] at hBody ⊢
                            have hDAs := evalAlgStmts_dims_eq M sIter stA srcBody hsA
                            rcases hBody with ⟨hDA, hIA, hSA, hOA, hOrA, hBA, hShA, _⟩
                            have hRelNext : StatesRel M rm
                                { stA with envF := s0.envF, envI := s0.envI, envB := s0.envB, envIdx := s0.envIdx, envSlice := s0.envSlice }
                                { vmA with regs := v0.regs } :=
                              ⟨hDA, hIA, hSA, hOA, hOrA, hBA, hShA,
                               regAgrees_frame M s0 _ v0.regs rm hAg0 hDAs rfl rfl rfl rfl⟩
                            exact ihr (i + 1) _ _ hRelNext
                  exact hIter _ 0 st1 vm1 hRel1
        | _ => unfold checkBlockMatch at hChk; cases hChk
    refine ⟨hBlk, ?_⟩
    intro blks ss rm rm' st vmSt hsz hRel hChk
    cases blks with
    | nil =>
      cases ss with
      | nil =>
        unfold checkBlocksMatch at hChk; injection hChk with hrm; subst hrm
        unfold evalAlgStmts evalVMBlocks; exact hRel
      | cons _ _ => unfold checkBlocksMatch at hChk; cases hChk
    | cons b bs =>
      cases ss with
      | nil => unfold checkBlocksMatch at hChk; cases hChk
      | cons s sr =>
        unfold checkBlocksMatch at hChk
        split at hChk <;> try cases hChk
        rename_i rm1 hbChk
        have hsz1 : sizeOf b ≤ k := by simp at hsz; omega
        have hsz2 : sizeOf bs ≤ k := by simp at hsz; omega
        unfold evalAlgStmts evalVMBlocks
        have h1 := ihB b s rm rm1 st vmSt hsz1 hRel hbChk
        cases hs1 : evalAlgStmt M st s <;> cases hv1 : evalVMBlock M layout vmSt b <;>
          simp [hs1, hv1] at h1 ⊢
        · exact ihL bs sr rm1 rm' _ _ hsz2 h1 hChk
        · exact h1

/-! ### 5. Master End-to-End Algorithmic Bytecode Soundness Theorem -/

/-- Canonical initial environment shared between `evalSrcAlg` and `evalVM`. -/
structure AlgInitEnv (V : Type) where
  dims         : DimEnv
  seedVal      : Int
  inputs       : TensorMem V
  states       : TensorMem V
  outputs      : TensorMem V
  oracles      : OracleEnv V
  budget       : Budget
  tensorShapes : List (String × List String)

def AlgInitEnv.toSrcState {V : Type} (layout : VMLayout) (env : AlgInitEnv V) : AlgExecState V :=
  let initEnvI := match layout.seedVar with
    | some sv => [(sv, env.seedVal)]
    | none    => []
  { dims := env.dims, inputs := env.inputs, states := env.states, outputs := env.outputs,
    oracles := env.oracles, envF := [], envI := initEnvI, envB := [], envIdx := [],
    budget := env.budget, tensorShapes := env.tensorShapes }

def AlgInitEnv.toVMState {V : Type} (M : ArithModel V) (layout : VMLayout) (env : AlgInitEnv V) : VMExecState V :=
  let stepsV : Int := Int.ofNat (env.dims.lookup layout.stepBound)
  let seedV  : Int := match layout.seedVar with | some _ => env.seedVal | none => 1
  let pV     : Int := Int.ofNat (env.dims.lookup layout.popDim)
  let dV     : Int := Int.ofNat (env.dims.lookup layout.vecDim)
  { dims := env.dims, inputs := env.inputs, states := env.states, outputs := env.outputs,
    oracles := env.oracles, regs := VMRegs.init M stepsV seedV pV dV,
    budget := env.budget, tensorShapes := env.tensorShapes }

def evalSrcAlg {V : Type} (M : ArithModel V) (layout : VMLayout) (src : SrcAlgProg)
    (env : AlgInitEnv V) : ExecResult (TensorMem V × TensorMem V × Budget) :=
  match evalAlgStmts M (env.toSrcState layout) src.body with
  | .fault k => .fault k
  | .ok st'  => .ok (st'.states, st'.outputs, st'.budget)

private theorem listGetD_append_replicate {α : Type} (xs : List α) (n : Nat) (x d : α) (i : Nat)
    (h1 : xs.length ≤ i) (h2 : i - xs.length < n) :
    listGetD (xs ++ List.replicate n x) i d = x := by
  unfold listGetD
  rw [List.getElem?_append_right h1, List.getElem?_replicate]
  simp [h2]

private theorem arrayGetD_append_replicate {α : Type} (xs : Array α) (n : Nat) (x d : α) (i : Nat)
    (h1 : xs.size ≤ i) (h2 : i - xs.size < n) :
    (xs ++ Array.replicate n x).getD i d = x := by
  have hlt : i < (xs ++ Array.replicate n x).size := by
    rw [Array.size_append, Array.size_replicate]; omega
  simp only [Array.getD, hlt, ↓reduceDIte]
  change (xs ++ Array.replicate n x)[i]'hlt = x
  rw [Array.getElem_append_right h1]
  simp

private theorem init_statesRel {V : Type} (M : ArithModel V) (layout : VMLayout) (env : AlgInitEnv V) :
    StatesRel M (RegMap.init layout) (env.toSrcState layout) (env.toVMState M layout) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩
  refine ⟨by simp [AlgInitEnv.toVMState, VMRegs.init, INIT_F_RATS, MAX_F_REGS],
          by simp [AlgInitEnv.toVMState, VMRegs.init, MAX_I_REGS],
          by simp [AlgInitEnv.toVMState, VMRegs.init, MAX_B_REGS],
          by simp [AlgInitEnv.toVMState, VMRegs.init, MAX_IDX_REGS],
          by simp [AlgInitEnv.toVMState, VMRegs.init, MAX_IDX_REGS], ?_, ?_, ?_, ?_, ?_, ?_, rfl⟩
  · unfold RegMap.isPure RegMap.init INIT_F_RATS MAX_F_REGS MAX_I_REGS MAX_B_REGS MAX_IDX_REGS
    cases layout.seedVar <;> simp [isPureFExpr, isPureIExpr, isPureBExpr, isPureIdxExpr]
  · intro i hi
    unfold AlgInitEnv.toSrcState AlgInitEnv.toVMState RegMap.init RegMap.getF VMRegs.init VMRegs.getF MAX_F_REGS at *
    dsimp only at *
    by_cases hlt8 : i < 8
    · match i with
      | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 =>
        simp [INIT_F_RATS, listGetD, Array.getD, evalAlgExprF]
      | _ + 8 => omega
    · have hlenL : (List.map AlgExpr.litF INIT_F_RATS).length = 8 := rfl
      have hlenA : (List.map M.ofRat INIT_F_RATS).toArray.size = 8 := by simp [INIT_F_RATS]
      have hlenI : INIT_F_RATS.length = 8 := rfl
      rw [listGetD_append_replicate _ _ _ _ i (by omega) (by omega)]
      rw [arrayGetD_append_replicate _ _ _ _ i (by omega) (by omega)]
      unfold evalAlgExprF; rfl
  · intro i hi
    unfold AlgInitEnv.toSrcState AlgInitEnv.toVMState RegMap.init RegMap.getI VMRegs.init VMRegs.getI MAX_I_REGS at *
    dsimp only at *
    by_cases hlt6 : i < 6
    · match i with
      | 0 | 1 | 2 | 4 | 5 => simp [listGetD, Array.getD, evalAlgExprI]
      | 3 =>
        cases hsd : layout.seedVar with
        | none    => simp [evalAlgExprI, listGetD, Array.getD]
        | some sv => simp [evalAlgExprI, listGetD, Array.getD, lookupAssoc]
      | _ + 6 => omega
    · rw [listGetD_append_replicate _ _ _ _ i (by simp; omega) (by simp; omega)]
      rw [arrayGetD_append_replicate _ _ _ _ i (by simp; omega) (by simp; omega)]
      unfold evalAlgExprI; rfl
  · intro i hi
    unfold AlgInitEnv.toSrcState AlgInitEnv.toVMState RegMap.init RegMap.getB VMRegs.init VMRegs.getB MAX_B_REGS at *
    dsimp only at *
    by_cases hlt2 : i < 2
    · match i with
      | 0 | 1 => simp [listGetD, Array.getD, evalAlgExprB]
      | _ + 2 => omega
    · rw [listGetD_append_replicate _ _ _ _ i (by simp; omega) (by simp; omega)]
      rw [arrayGetD_append_replicate _ _ _ _ i (by simp; omega) (by simp; omega)]
      unfold evalAlgExprB; rfl
  · intro i hi
    unfold AlgInitEnv.toSrcState AlgInitEnv.toVMState RegMap.init RegMap.getIdx VMRegs.init VMRegs.getIdx BOUND_P MAX_IDX_REGS at *
    have hk : i < 8 := hi
    simp only [beq_self_eq_true, ↓reduceIte, listGetD, List.getElem?_replicate, hk, ↓reduceIte,
               evalAlgExprIdx, evalAlgExprI, evalSafeIdx, clampIdx]
    have h2 : (Array.replicate 8 (0 : Nat)).getD i 0 = 0 := by simp [Array.getD, hk]
    rw [h2]
    split
    · rfl
    · simp [Nat.zero_lt_of_ne_zero ‹_›]
  · intro i hi
    unfold AlgInitEnv.toSrcState AlgInitEnv.toVMState RegMap.init RegMap.getIdx VMRegs.init VMRegs.getIdx BOUND_D BOUND_P MAX_IDX_REGS at *
    have hk : i < 8 := hi
    simp only [Nat.reduceBEq, Bool.false_eq_true, ↓reduceIte, listGetD, List.getElem?_replicate, hk, ↓reduceIte,
               evalAlgExprIdx, evalAlgExprI, evalSafeIdx, clampIdx]
    have h2 : (Array.replicate 8 (0 : Nat)).getD i 0 = 0 := by simp [Array.getD, hk]
    rw [h2]
    split
    · rfl
    · simp [Nat.zero_lt_of_ne_zero ‹_›]

/-- **MACHINE-CHECKED ALGORITHMIC BYTECODE SOUNDNESS THEOREM (0 sorry, standard axioms only)**:
    For ANY arithmetic model `M` (IEEE-754 float, exact reals, rationals, etc.), ANY inputs,
    ANY mutable state, ANY read-only external oracles, ANY dimensions, and ANY resource budgets:
    whenever `validateAlgBytecode layout src vm = true`, executing the algorithmic VM bytecode `vm`
    produces the **EXACT SAME** final state tensors, output tensors, step/oracle budget accounting,
    and fault status as executing the authoritative source Bean AST `src`! -/
theorem validateAlgBytecode_sound
    {V : Type} (M : ArithModel V) (layout : VMLayout)
    (src : SrcAlgProg) (vm : List VMInstr)
    (hValid : validateAlgBytecode layout src vm = true) :
    ∀ (env : AlgInitEnv V),
      evalVM M layout vm (env.toVMState M layout) =
      evalSrcAlg M layout src env := by
  intro env
  unfold validateAlgBytecode at hValid
  cases hp : parseVMBlocks vm with
  | none => simp [hp] at hValid
  | some blks =>
    simp only [hp, Option.isSome_iff_exists] at hValid
    rcases hValid with ⟨rmFinal, hChk⟩
    unfold evalVM evalSrcAlg
    rw [hp]
    have hRel0 := init_statesRel M layout env
    have hSim := (checkBlocksMatch_sound M layout (sizeOf blks)).2
      blks src.body (RegMap.init layout) rmFinal (env.toSrcState layout) (env.toVMState M layout)
      (Nat.le_refl _) hRel0 hChk
    cases hs : evalAlgStmts M (env.toSrcState layout) src.body <;>
      cases hv : evalVMBlocks M layout (env.toVMState M layout) blks <;>
      simp [hs, hv] at hSim ⊢
    · rcases hSim with ⟨_, _, hSt, hOut, _, hBud, _, _⟩
      exact ⟨hSt, hOut, hBud⟩
    · exact hSim.symm

end Bean.Verified
