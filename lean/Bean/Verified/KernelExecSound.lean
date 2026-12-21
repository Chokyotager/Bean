import Bean.Verified.Val
import Bean.Verified.SrcAST
import Bean.Verified.KernelIR
import Bean.Verified.KernelValidator

/-!
# Bean.Verified.KernelExecSound — Machine-Checked Big-Step Operational Simulation (Source AST ↔ Executable KernelIR)

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero custom axioms).

Proves **genuine big-step operational semantic preservation** directly between the
authoritative source AST evaluators (`evalMLProg`, `evalAlgStmts`) and the authoritative
executable KernelIR evaluators (`evalMLKIR`, `evalAlgKStmts`):

1. **Direct ML KernelIR Operational Soundness (`validateMLDirectKIR_exec_sound`)**:
   Whenever `validateMLDirectKIR src kir = true`, for EVERY `ArithModel V` and EVERY
   well-formed state pair `MLKIRStateRel M kir st kst`:
     `evalMLProg M src st = .ok outMem → evalMLKIR M kir kst = .ok outMem`
   Covers nested `par` loops (unit-stride; paired with `runTiledRangeM_eq_runRangeM` for tiled loops),
   `letVal`, normal & atomic `store` (1D/2D/3D/4D row-major addressing), global loads (1D–4D),
   lazy `mask`, short-circuit `&&`/`||`, branch-local `letExpr`, `floordiv`/`mod`,
   `safeIdx`, casts, `unop`, `binop`, and `cmp`!

2. **Algorithmic KernelIR Operational Soundness (`validateAlgDirectKIR_exec_sound`)**:
   Whenever `validateAlgDirectKIR src kir = true`, for EVERY `ArithModel V` and EVERY
   well-formed initial state pair `AlgIdEnvRel M kir initBound st kst`:
     `evalAlgStmts M st src.body = .ok st' →`
     `∃ kst', evalAlgKStmts M kst kir.body = .ok kst' ∧`
     `        kst'.states = st'.states ∧ kst'.outputs = st'.outputs ∧ kst'.budget = st'.budget`
   Covers `letFloat`/`letInt`/`letBool`/`letIdx`, `store` (normal & atomic, 1D/2D),
   `ifStmt`, `forLoop` (exact `start = 0`, `end = bound`, `step = 1` via `loopTripCount_unit`),
   lazy `maskF`/`logicAnd`/`logicOr`, `randF`/`randIdx`, `safeIdx`, `gather`, `popOp`,
   and isolated `oracle` calls!
-/

namespace Bean.Verified

/-! ### 1. Exact Row-Major Offset Arithmetic & Read-Only Input Lemmas -/

private theorem ofNat_add (a b : Nat) : Int.ofNat (a + b) = Int.ofNat a + Int.ofNat b := rfl
private theorem ofNat_mul (a b : Nat) : Int.ofNat (a * b) = Int.ofNat a * Int.ofNat b := rfl
private theorem toNat_ofNat (n : Nat) : (Int.ofNat n).toNat = n := rfl
private theorem ofNat_not_neg (n : Nat) : ¬ (Int.ofNat n < 0) := by
  intro h; rw [Int.ofNat_eq_natCast] at h; omega

private theorem evalMLKExpr_add_int {V : Type} (M : ArithModel V) (kst : MLKIRState V)
    (a b : KExpr) (pt : PrecisionTag) (ia ib : Int)
    (ha : evalMLKExpr M kst a = .ok (.vI ia)) (hb : evalMLKExpr M kst b = .ok (.vI ib)) :
    evalMLKExpr M kst (.binop "+" a b pt) = .ok (.vI (ia + ib)) := by
  unfold evalMLKExpr; rw [ha, hb]; simp [parseKCmpOp, parseKBinOp]

private theorem evalMLKExpr_mul_int {V : Type} (M : ArithModel V) (kst : MLKIRState V)
    (a b : KExpr) (pt : PrecisionTag) (ia ib : Int)
    (ha : evalMLKExpr M kst a = .ok (.vI ia)) (hb : evalMLKExpr M kst b = .ok (.vI ib)) :
    evalMLKExpr M kst (.binop "*" a b pt) = .ok (.vI (ia * ib)) := by
  unfold evalMLKExpr; rw [ha, hb]; simp [parseKCmpOp, parseKBinOp]

private theorem evalAlgKExpr_add_int {V : Type} (M : ArithModel V) (kst : AlgKIRState V)
    (a b : KExpr) (pt : PrecisionTag) (ia ib : Int) (b1 b2 : Budget)
    (ha : evalAlgKExpr M kst a = .ok (.vI ia, b1))
    (hb : evalAlgKExpr M { kst with budget := b1 } b = .ok (.vI ib, b2)) :
    evalAlgKExpr M kst (.binop "+" a b pt) = .ok (.vI (ia + ib), b2) := by
  unfold evalAlgKExpr; rw [ha]; simp [hb, parseKCmpOp, parseKBinOp]

private theorem evalAlgKExpr_mul_int {V : Type} (M : ArithModel V) (kst : AlgKIRState V)
    (a b : KExpr) (pt : PrecisionTag) (ia ib : Int) (b1 b2 : Budget)
    (ha : evalAlgKExpr M kst a = .ok (.vI ia, b1))
    (hb : evalAlgKExpr M { kst with budget := b1 } b = .ok (.vI ib, b2)) :
    evalAlgKExpr M kst (.binop "*" a b pt) = .ok (.vI (ia * ib), b2) := by
  unfold evalAlgKExpr; rw [ha]; simp [hb, parseKCmpOp, parseKBinOp]

private theorem rowMajor1_inv (d0 i0 off : Nat)
    (h : computeFlatOffset [d0] [i0] = some off) :
    i0 < d0 ∧ off = i0 := by
  unfold computeFlatOffset at h
  split at h
  · injection h with hEq; exact ⟨‹_›, hEq.symm⟩
  · cases h

private theorem rowMajor2_inv (d0 d1 i0 i1 off : Nat)
    (h : computeFlatOffset [d0, d1] [i0, i1] = some off) :
    i0 < d0 ∧ i1 < d1 ∧ off = i0 * d1 + i1 := by
  unfold computeFlatOffset at h
  split at h
  · rename_i hCond
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hCond
    injection h with hEq
    exact ⟨hCond.1, hCond.2, hEq.symm⟩
  · cases h

private theorem rowMajor3_inv (d0 d1 d2 i0 i1 i2 off : Nat)
    (h : computeFlatOffset [d0, d1, d2] [i0, i1, i2] = some off) :
    i0 < d0 ∧ i1 < d1 ∧ i2 < d2 ∧ off = (i0 * d1 + i1) * d2 + i2 := by
  unfold computeFlatOffset at h
  split at h
  · rename_i h0
    simp only [List.foldl, Nat.one_mul] at h
    cases h23 : computeFlatOffset [d1, d2] [i1, i2] with
    | none => simp [h23] at h
    | some rest =>
      simp only [h23] at h
      injection h with hEq
      obtain ⟨h1, h2, hr⟩ := rowMajor2_inv d1 d2 i1 i2 rest h23
      refine ⟨h0, h1, h2, ?_⟩
      rw [← hEq, hr, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
  · cases h

private theorem rowMajor4_inv (d0 d1 d2 d3 i0 i1 i2 i3 off : Nat)
    (h : computeFlatOffset [d0, d1, d2, d3] [i0, i1, i2, i3] = some off) :
    i0 < d0 ∧ i1 < d1 ∧ i2 < d2 ∧ i3 < d3 ∧ off = ((i0 * d1 + i1) * d2 + i2) * d3 + i3 := by
  unfold computeFlatOffset at h
  split at h
  · rename_i h0
    simp only [List.foldl, Nat.one_mul] at h
    cases h234 : computeFlatOffset [d1, d2, d3] [i1, i2, i3] with
    | none => simp [h234] at h
    | some rest =>
      simp only [h234] at h
      injection h with hEq
      obtain ⟨h1, h2, h3, hr⟩ := rowMajor3_inv d1 d2 d3 i1 i2 i3 rest h234
      refine ⟨h0, h1, h2, h3, ?_⟩
      rw [← hEq, hr]
      simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
  · cases h

/-- ML execution NEVER mutates read-only `st.inputs`! -/
theorem evalMLStmts_preserves_inputs {V : Type} (M : ArithModel V) :
    ∀ (n : Nat),
      (∀ (s : SrcMLStmt) (st st' : MLExecState V), sizeOf s ≤ n →
        evalMLStmt M st s = .ok st' → st'.inputs = st.inputs) ∧
      (∀ (ss : List SrcMLStmt) (st st' : MLExecState V), sizeOf ss ≤ n →
        evalMLStmts M st ss = .ok st' → st'.inputs = st.inputs) := by
  intro n
  induction n with
  | zero =>
    refine ⟨fun s _ _ hsz _ => by cases s <;> simp at hsz,
            fun ss _ _ hsz _ => by cases ss <;> simp at hsz⟩
  | succ k ih =>
    rcases ih with ⟨ihS, ihL⟩
    have hStmt : ∀ (s : SrcMLStmt) (st st' : MLExecState V), sizeOf s ≤ k + 1 →
        evalMLStmt M st s = .ok st' → st'.inputs = st.inputs := by
      intro s st st' hsz h
      cases s with
      | letVal _ rhs =>
        unfold evalMLStmt at h
        cases hr : evalMLExpr M st rhs with
        | fault _ => simp [hr] at h
        | ok _ => simp only [hr] at h; injection h with heq; rw [← heq]
      | tileFold targets var bound monoid body result =>
        unfold evalMLStmt at h
        dsimp only at h
        cases hf : evalMLFoldIter M st var monoid body result none 0 (st.dims.lookup bound) with
        | fault _ => rw [hf] at h; cases h
        | ok accOpt =>
          rw [hf] at h; dsimp only at h
          cases accOpt with
          | some vs =>
            dsimp only at h
            by_cases hlen : (targets.length != vs.length) = true
            · simp [hlen] at h
            · simp only [hlen, Bool.false_eq_true, ↓reduceIte] at h; injection h with heq; rw [← heq]
          | none =>
            dsimp only at h
            by_cases hlen : (targets.length != (evalMLMonoidEmpty M st.dims monoid).length) = true
            · simp [hlen] at h
            · simp only [hlen, Bool.false_eq_true, ↓reduceIte] at h; injection h with heq; rw [← heq]
      | store tn isAt idxs rhs =>
        unfold evalMLStmt at h
        cases h1 : evalMLIdxList M st idxs with
        | fault _ => simp [h1] at h
        | ok ixVals =>
          cases h2 : evalMLExpr M st rhs with
          | fault _ => simp [h1, h2] at h
          | ok mv =>
            cases mv with
            | scalar v =>
              simp only [h1, h2] at h
              cases h3 : lookupAssoc st.tensorShapes tn with
              | none => simp [h3] at h
              | some sh =>
                simp only [h3] at h
                cases h4 : computeFlatOffset (sh.map st.dims.lookup) ixVals with
                | none => simp [h4] at h
                | some off =>
                  simp only [h4] at h
                  by_cases hIs : isAt = true
                  · simp only [hIs, ↓reduceIte] at h
                    cases hRd : st.outputs.readAt tn off with
                    | none => simp [hRd] at h
                    | some oldV =>
                      simp only [hRd] at h
                      cases hAdd : M.binop BinOp.add oldV v with
                      | none => simp [hAdd] at h
                      | some nv =>
                        simp only [hAdd] at h
                        cases h6 : st.outputs.writeAt tn off nv with
                        | none => simp [h6] at h
                        | some out' => simp only [h6] at h; injection h with heq; rw [← heq]
                  · simp only [hIs, Bool.false_eq_true, ↓reduceIte] at h
                    cases h6 : st.outputs.writeAt tn off v with
                    | none => simp [h6] at h
                    | some out' => simp only [h6] at h; injection h with heq; rw [← heq]
            | _ => simp [h1, h2] at h
      | parLoop pv pb body =>
        unfold evalMLStmt at h
        have hszB : sizeOf body ≤ k := by simp at hsz; omega
        have hPar : ∀ (rem i : Nat) (s0 s1 : MLExecState V),
            evalMLParIter M s0 pv body i rem = .ok s1 → s1.inputs = s0.inputs := by
          intro rem
          induction rem with
          | zero => intro i s0 s1 hp; unfold evalMLParIter at hp; injection hp with heq; rw [← heq]
          | succ r ihr =>
            intro i s0 s1 hp; unfold evalMLParIter at hp
            dsimp only at hp
            cases hB : evalMLStmts M { s0 with locals := (pv, .intVal (Int.ofNat i)) :: s0.locals } body with
            | fault _ => rw [hB] at hp; cases hp
            | ok sA =>
              rw [hB] at hp; dsimp only at hp
              have h1 := ihL body { s0 with locals := (pv, .intVal (Int.ofNat i)) :: s0.locals } sA hszB hB
              exact (ihr (i + 1) _ s1 hp).trans h1
        exact hPar (st.dims.lookup pb) 0 st st' h
    refine ⟨hStmt, ?_⟩
    intro ss st st' hsz h
    cases ss with
    | nil => unfold evalMLStmts at h; injection h with heq; rw [← heq]
    | cons s0 rest =>
      unfold evalMLStmts at h
      cases hs0 : evalMLStmt M st s0 <;> simp [hs0] at h
      exact (ihL rest _ st' (by simp at hsz; omega) h).trans (ihS s0 st _ (by simp at hsz; omega) hs0)

/-! ### 2. Part A: Direct ML AST ↔ Executable ML KernelIR Big-Step Operational Equivalence -/

def mlValEqKVal {V : Type} : MLVal V → KVal V → Prop
  | .scalar v, .vF kv => v = kv
  | .intVal i, .vI ki => i = ki
  | .boolVal b, .vB kb => b = kb
  | _, _ => False

/-- Strict dimension-expression matching (rejects numeric names as variables). -/
def checkDirectDim (kir : KProgram) (sym : String) : KExpr → Bool
  | .litI k =>
    match parseDimNat? sym with
    | some n => k == Int.ofNat n
    | none   => false
  | .var s => s == sym && (parseDimNat? sym).isNone && kir.dimArgs.contains s
  | _ => false

structure MLKIRStateRel {V : Type} (M : ArithModel V) (kir : KProgram)
    (st : MLExecState V) (kst : MLKIRState V) : Prop where
  dims_eq      : st.dims = kst.dims
  inputs_eq    : st.inputs = kst.inputs
  outputs_eq   : st.outputs = kst.outputs
  shapes_eq    : st.tensorShapes = kst.tensorShapes
  not_ret      : kst.returned = false
  kir_shapes   : ∀ tn sh, kir.tensorShapeSyms tn = some sh → lookupAssoc st.tensorShapes tn = some sh
  locals_agree : ∀ nm mv, lookupAssoc st.locals nm = some mv →
    ∃ kv, lookupAssoc kst.env nm = some kv ∧ mlValEqKVal mv kv
  unshadowed   : ∀ nm, lookupAssoc st.locals nm = none → lookupAssoc kst.env nm = none
  dims_clean   : ∀ d, kir.dimArgs.contains d = true →
    lookupAssoc kst.env d = none ∧ st.inputs.readAt d 0 = none

private theorem mlkirStateRel_bind {V : Type} (M : ArithModel V) (kir : KProgram)
    (st : MLExecState V) (kst : MLKIRState V) (hRel : MLKIRStateRel M kir st kst)
    (nm : String) (mv : MLVal V) (kv : KVal V) (hEq : mlValEqKVal mv kv)
    (hNotDim : kir.dimArgs.contains nm = false) :
    MLKIRStateRel M kir { st with locals := (nm, mv) :: st.locals } (kst.setVar nm kv) where
  dims_eq := hRel.dims_eq
  inputs_eq := hRel.inputs_eq
  outputs_eq := hRel.outputs_eq
  shapes_eq := hRel.shapes_eq
  not_ret := hRel.not_ret
  kir_shapes := hRel.kir_shapes
  locals_agree := by
    intro x mx hx
    unfold lookupAssoc at hx ⊢
    simp only [MLKIRState.setVar, List.find?] at hx ⊢
    cases hnm : (nm == x)
    · simp only [hnm] at hx
      exact hRel.locals_agree x mx hx
    · simp only [hnm] at hx
      injection hx with hmx; subst hmx
      exact ⟨kv, rfl, hEq⟩
  unshadowed := by
    intro x hx
    unfold lookupAssoc at hx ⊢
    simp only [MLKIRState.setVar, List.find?] at hx ⊢
    cases hnm : (nm == x)
    · simp only [hnm] at hx
      exact hRel.unshadowed x hx
    · simp only [hnm] at hx; cases hx
  dims_clean := by
    intro d hd
    have hne : (nm == d) = false := by
      cases h : (nm == d)
      · rfl
      · rw [beq_iff_eq] at h; subst h; rw [hNotDim] at hd; cases hd
    have hOld := hRel.dims_clean d hd
    refine ⟨?_, hOld.2⟩
    unfold lookupAssoc
    simp only [MLKIRState.setVar, List.find?, hne]
    exact hOld.1

private theorem checkDirectDim_eval {V : Type} (M : ArithModel V) (kir : KProgram)
    (st : MLExecState V) (kst : MLKIRState V) (hRel : MLKIRStateRel M kir st kst)
    (sym : String) (ke : KExpr) (h : checkDirectDim kir sym ke = true) :
    evalMLKExpr M kst ke = .ok (.vI (Int.ofNat (st.dims.lookup sym))) := by
  unfold checkDirectDim at h
  cases ke with
  | litI k =>
    cases hNat : parseDimNat? sym with
    | none => simp [hNat] at h
    | some n =>
      simp only [hNat, beq_iff_eq] at h; subst h
      unfold evalMLKExpr DimEnv.lookup; rw [hNat]
  | var s =>
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨hs, _⟩, hInDim⟩; subst hs
    have hClean := hRel.dims_clean s hInDim
    unfold evalMLKExpr
    rw [hClean.1, ← hRel.inputs_eq, hClean.2, ← hRel.dims_eq]
  | _ => simp at h

def extractAllOptIdx : List (Option SrcMLExpr) → Option (List SrcMLExpr)
  | [] => some []
  | some x :: rest => (extractAllOptIdx rest).map (x :: ·)
  | none :: _ => none

def checkMLDirectRowMajor (kir : KProgram) (chkE : SrcMLExpr → KExpr → Bool)
    (sh : List String) (idxs : List SrcMLExpr) (off : KExpr) : Bool :=
  match sh, idxs with
  | [_], [i0] => chkE i0 off
  | [_, d1], [i0, i1] =>
    match off with
    | .binop "+" (.binop "*" k0 kd1 _) k1 _ =>
      checkDirectDim kir d1 kd1 && chkE i0 k0 && chkE i1 k1
    | _ => false
  | [_, d1, d2], [i0, i1, i2] =>
    match off with
    | .binop "+" (.binop "*" (.binop "+" (.binop "*" k0 kd1 _) k1 _) kd2 _) k2 _ =>
      checkDirectDim kir d1 kd1 && checkDirectDim kir d2 kd2 &&
      chkE i0 k0 && chkE i1 k1 && chkE i2 k2
    | _ => false
  | [_, d1, d2, d3], [i0, i1, i2, i3] =>
    match off with
    | .binop "+" (.binop "*" (.binop "+" (.binop "*" (.binop "+" (.binop "*" k0 kd1 _) k1 _) kd2 _) k2 _) kd3 _) k3 _ =>
      checkDirectDim kir d1 kd1 && checkDirectDim kir d2 kd2 && checkDirectDim kir d3 kd3 &&
      chkE i0 k0 && chkE i1 k1 && chkE i2 k2 && chkE i3 k3
    | _ => false
  | _, _ => false

def checkMLDirectBinds (kir : KProgram) (chkE : SrcMLExpr → KExpr → Bool)
    (res : SrcMLExpr) (kres : KExpr) :
    List (String × SrcMLExpr) → List (String × DType × KExpr) → Bool
  | [], [] => chkE res kres
  | (nm, rhs) :: bs, (nm', _, rhs') :: kbs =>
    (nm == nm') && !(kir.dimArgs.contains nm) &&
    chkE rhs rhs' && checkMLDirectBinds kir chkE res kres bs kbs
  | _, _ => false

def checkMLDirectExprFuel (kir : KProgram) : Nat → SrcMLExpr → KExpr → Bool
  | 0, _, _ => false
  | f + 1, e, ke =>
    match e, ke with
    | .lit r, .litF r' => r == r'
    | .dimRef s, ke => checkDirectDim kir s ke
    | .var nm, .var nm' => nm == nm' && !(kir.dimArgs.contains nm)
    | .unop op a, .unop op' a' _ =>
      (unOpToKStr op == op') &&
      (op != .liftLSE) && (op != .toF16) && (op != .toBF16) &&
      checkMLDirectExprFuel kir f a a'
    | .binop op l r, .binop op' l' r' _ =>
      (binOpToKStr op == op') && (op != .scale) &&
      (op != .bitAnd) && (op != .bitOr) && (op != .bitXor) && (op != .shl) && (op != .shr) &&
      checkMLDirectExprFuel kir f l l' &&
      checkMLDirectExprFuel kir f r r'
    | .cmp op l r, .binop op' l' r' _ =>
      (cmpOpToKStr op == op') &&
      checkMLDirectExprFuel kir f l l' &&
      checkMLDirectExprFuel kir f r r'
    | .logic .and l r, .binop "&&" l' r' _ =>
      checkMLDirectExprFuel kir f l l' && checkMLDirectExprFuel kir f r r'
    | .logic .or l r, .binop "||" l' r' _ =>
      checkMLDirectExprFuel kir f l l' && checkMLDirectExprFuel kir f r r'
    | .mask c t fe, .select c' t' f' =>
      checkMLDirectExprFuel kir f c c' &&
      checkMLDirectExprFuel kir f t t' &&
      checkMLDirectExprFuel kir f fe f'
    | .safeIdx op a bdim, .safeIdx op' a' bde =>
      (op == op') && checkDirectDim kir bdim bde &&
      checkMLDirectExprFuel kir f a a'
    | .letExpr binds res, .letExpr _ kbinds kres =>
      checkMLDirectBinds kir (checkMLDirectExprFuel kir f) res kres binds kbinds
    | .load tn optIdxs, .loadGmem tn' off' _ _ _ =>
      if tn != tn' then false else
      match kir.tensorShapeSyms tn with
      | none => false
      | some sh =>
        match extractAllOptIdx optIdxs with
        | some idxs => checkMLDirectRowMajor kir (checkMLDirectExprFuel kir f) sh idxs off'
        | none => false
    | _, _ => false

def checkMLDirectExpr (kir : KProgram) (e : SrcMLExpr) (ke : KExpr) : Bool :=
  checkMLDirectExprFuel kir 64 e ke

def checkMLDirectOffset (kir : KProgram) (sh : List String) (idxs : List SrcMLExpr) (off : KExpr) : Bool :=
  checkMLDirectRowMajor kir (checkMLDirectExprFuel kir 64) sh idxs off

private theorem checkMLDirectRowMajor_eval {V : Type} (M : ArithModel V) (kir : KProgram)
    (chkE : SrcMLExpr → KExpr → Bool)
    (st : MLExecState V) (kst : MLKIRState V) (hRel : MLKIRStateRel M kir st kst)
    (ihE : ∀ e ke mv, chkE e ke = true →
      evalMLExpr M st e = .ok mv → ∃ kv, evalMLKExpr M kst ke = .ok kv ∧ mlValEqKVal mv kv)
    (sh : List String) (idxs : List SrcMLExpr) (ixVals : List Nat) (off : Nat) (kOff : KExpr)
    (hIdx : evalMLIdxList M st idxs = .ok ixVals)
    (hOff : computeFlatOffset (sh.map st.dims.lookup) ixVals = some off)
    (hMatch : checkMLDirectRowMajor kir chkE sh idxs kOff = true) :
    evalMLKExpr M kst kOff = .ok (.vI (Int.ofNat off)) := by
  have evalIdx1 : ∀ (ie : SrcMLExpr) (ke : KExpr) (n : Nat),
      chkE ie ke = true →
      evalMLExpr M st ie = .ok (.intVal (Int.ofNat n)) →
      evalMLKExpr M kst ke = .ok (.vI (Int.ofNat n)) := by
    intro ie ke n hc he
    rcases ihE ie ke (.intVal (Int.ofNat n)) hc he with ⟨kv, hkv, heq⟩
    cases kv <;> simp [mlValEqKVal] at heq
    subst heq; exact hkv
  have evalIdxListInv : ∀ (e : SrcMLExpr) (rest : List SrcMLExpr) (vs : List Nat),
      evalMLIdxList M st (e :: rest) = .ok vs →
      ∃ (n : Nat) (rs : List Nat), vs = n :: rs ∧
        evalMLExpr M st e = .ok (.intVal (Int.ofNat n)) ∧
        evalMLIdxList M st rest = .ok rs := by
    intro e rest vs he
    unfold evalMLIdxList at he
    cases h1 : evalMLExpr M st e with
    | fault _ => simp [h1] at he
    | ok mv =>
      cases mv with
      | intVal iv =>
        simp only [h1] at he
        split at he
        · rename_i hge
          cases h2 : evalMLIdxList M st rest with
          | fault _ => rw [h2] at he; cases he
          | ok rs =>
            rw [h2] at he; injection he with hvs; subst hvs
            have hEqI : Int.ofNat iv.toNat = iv := by
              rw [Int.ofNat_eq_natCast]; exact Int.toNat_of_nonneg (by omega)
            exact ⟨iv.toNat, rs, rfl, by rw [hEqI], rfl⟩
        · cases he
      | _ => simp [h1] at he
  match sh, idxs with
  | [d0], [i0] =>
    rcases evalIdxListInv i0 [] ixVals hIdx with ⟨n0, rs0, hvs, he0, hnil⟩
    unfold evalMLIdxList at hnil; injection hnil with hr0; subst hr0; subst hvs
    simp only [List.map] at hOff
    obtain ⟨_, hoffEq⟩ := rowMajor1_inv (st.dims.lookup d0) n0 off hOff
    rw [hoffEq]
    exact evalIdx1 i0 kOff n0 hMatch he0
  | [d0, d1], [i0, i1] =>
    rcases evalIdxListInv i0 [i1] ixVals hIdx with ⟨n0, rs1, hvs, he0, h1⟩
    rcases evalIdxListInv i1 [] rs1 h1 with ⟨n1, rs2, hvs1, he1, hnil⟩
    unfold evalMLIdxList at hnil; injection hnil with hr2; subst hr2; subst hvs1; subst hvs
    simp only [List.map] at hOff
    obtain ⟨_, _, hoffEq⟩ := rowMajor2_inv (st.dims.lookup d0) (st.dims.lookup d1) n0 n1 off hOff
    rw [hoffEq]
    dsimp only [checkMLDirectRowMajor] at hMatch
    split at hMatch
    · rename_i k0 kd1 pt1 k1 pt2
      simp only [Bool.and_eq_true] at hMatch
      rcases hMatch with ⟨⟨hd1, hk0⟩, hk1⟩
      have hv0 := evalIdx1 i0 k0 n0 hk0 he0
      have hv1 := evalIdx1 i1 k1 n1 hk1 he1
      have hvd1 := checkDirectDim_eval M kir st kst hRel d1 kd1 hd1
      have hm1 := evalMLKExpr_mul_int M kst k0 kd1 pt1 _ _ hv0 hvd1
      have ha1 := evalMLKExpr_add_int M kst _ k1 pt2 _ _ hm1 hv1
      simpa only [ofNat_add, ofNat_mul] using ha1
    · cases hMatch
  | [d0, d1, d2], [i0, i1, i2] =>
    rcases evalIdxListInv i0 [i1, i2] ixVals hIdx with ⟨n0, rs1, hvs, he0, h1⟩
    rcases evalIdxListInv i1 [i2] rs1 h1 with ⟨n1, rs2, hvs1, he1, h2⟩
    rcases evalIdxListInv i2 [] rs2 h2 with ⟨n2, rs3, hvs2, he2, hnil⟩
    unfold evalMLIdxList at hnil; injection hnil with hr3; subst hr3; subst hvs2; subst hvs1; subst hvs
    simp only [List.map] at hOff
    obtain ⟨_, _, _, hoffEq⟩ := rowMajor3_inv (st.dims.lookup d0) (st.dims.lookup d1) (st.dims.lookup d2) n0 n1 n2 off hOff
    rw [hoffEq]
    dsimp only [checkMLDirectRowMajor] at hMatch
    split at hMatch
    · rename_i k0 kd1 pt1 k1 pt2 kd2 pt3 k2 pt4
      simp only [Bool.and_eq_true] at hMatch
      rcases hMatch with ⟨⟨⟨⟨hd1, hd2⟩, hk0⟩, hk1⟩, hk2⟩
      have hv0 := evalIdx1 i0 k0 n0 hk0 he0
      have hv1 := evalIdx1 i1 k1 n1 hk1 he1
      have hv2 := evalIdx1 i2 k2 n2 hk2 he2
      have hvd1 := checkDirectDim_eval M kir st kst hRel d1 kd1 hd1
      have hvd2 := checkDirectDim_eval M kir st kst hRel d2 kd2 hd2
      have hm1 := evalMLKExpr_mul_int M kst k0 kd1 pt1 _ _ hv0 hvd1
      have ha1 := evalMLKExpr_add_int M kst _ k1 pt2 _ _ hm1 hv1
      have hm2 := evalMLKExpr_mul_int M kst _ kd2 pt3 _ _ ha1 hvd2
      have ha2 := evalMLKExpr_add_int M kst _ k2 pt4 _ _ hm2 hv2
      simpa only [ofNat_add, ofNat_mul] using ha2
    · cases hMatch
  | [d0, d1, d2, d3], [i0, i1, i2, i3] =>
    rcases evalIdxListInv i0 [i1, i2, i3] ixVals hIdx with ⟨n0, rs1, hvs, he0, h1⟩
    rcases evalIdxListInv i1 [i2, i3] rs1 h1 with ⟨n1, rs2, hvs1, he1, h2⟩
    rcases evalIdxListInv i2 [i3] rs2 h2 with ⟨n2, rs3, hvs2, he2, h3⟩
    rcases evalIdxListInv i3 [] rs3 h3 with ⟨n3, rs4, hvs3, he3, hnil⟩
    unfold evalMLIdxList at hnil; injection hnil with hr4; subst hr4; subst hvs3; subst hvs2; subst hvs1; subst hvs
    simp only [List.map] at hOff
    obtain ⟨_, _, _, _, hoffEq⟩ := rowMajor4_inv (st.dims.lookup d0) (st.dims.lookup d1) (st.dims.lookup d2) (st.dims.lookup d3) n0 n1 n2 n3 off hOff
    rw [hoffEq]
    dsimp only [checkMLDirectRowMajor] at hMatch
    split at hMatch
    · rename_i k0 kd1 pt1 k1 pt2 kd2 pt3 k2 pt4 kd3 pt5 k3 pt6
      simp only [Bool.and_eq_true] at hMatch
      rcases hMatch with ⟨⟨⟨⟨⟨⟨hd1, hd2⟩, hd3⟩, hk0⟩, hk1⟩, hk2⟩, hk3⟩
      have hv0 := evalIdx1 i0 k0 n0 hk0 he0
      have hv1 := evalIdx1 i1 k1 n1 hk1 he1
      have hv2 := evalIdx1 i2 k2 n2 hk2 he2
      have hv3 := evalIdx1 i3 k3 n3 hk3 he3
      have hvd1 := checkDirectDim_eval M kir st kst hRel d1 kd1 hd1
      have hvd2 := checkDirectDim_eval M kir st kst hRel d2 kd2 hd2
      have hvd3 := checkDirectDim_eval M kir st kst hRel d3 kd3 hd3
      have hm1 := evalMLKExpr_mul_int M kst k0 kd1 pt1 _ _ hv0 hvd1
      have ha1 := evalMLKExpr_add_int M kst _ k1 pt2 _ _ hm1 hv1
      have hm2 := evalMLKExpr_mul_int M kst _ kd2 pt3 _ _ ha1 hvd2
      have ha2 := evalMLKExpr_add_int M kst _ k2 pt4 _ _ hm2 hv2
      have hm3 := evalMLKExpr_mul_int M kst _ kd3 pt5 _ _ ha2 hvd3
      have ha3 := evalMLKExpr_add_int M kst _ k3 pt6 _ _ hm3 hv3
      simpa only [ofNat_add, ofNat_mul] using ha3
    · cases hMatch
  | [], _ | _ :: _, [] | [_], _ :: _ :: _ | [_, _], [_] | [_, _], _ :: _ :: _ :: _
  | [_, _, _], [_] | [_, _, _], [_, _] | [_, _, _], _ :: _ :: _ :: _ :: _
  | [_, _, _, _], [_] | [_, _, _, _], [_, _] | [_, _, _, _], [_, _, _] | [_, _, _, _], _ :: _ :: _ :: _ :: _ :: _
  | _ :: _ :: _ :: _ :: _ :: _, _ => simp [checkMLDirectRowMajor] at hMatch

private theorem extractAll_optIdxList {V : Type} (M : ArithModel V) (st : MLExecState V) :
    ∀ (optIdxs : List (Option SrcMLExpr)) (idxs : List SrcMLExpr) (ixVals : List Nat) (hasSlice : Bool),
      extractAllOptIdx optIdxs = some idxs →
      evalMLOptIdxList M st optIdxs = .ok (ixVals, hasSlice) →
      hasSlice = false ∧ evalMLIdxList M st idxs = .ok ixVals
  | [], idxs, ixVals, hasSlice, hExt, hEval => by
    simp only [extractAllOptIdx, Option.some.injEq] at hExt; subst hExt
    unfold evalMLOptIdxList at hEval; injection hEval with hp
    cases hp; exact ⟨rfl, by unfold evalMLIdxList; rfl⟩
  | none :: _, _, _, _, hExt, _ => by cases hExt
  | some x :: rest, idxs, ixVals, hasSlice, hExt, hEval => by
    simp only [extractAllOptIdx] at hExt
    cases hR : extractAllOptIdx rest with
    | none => simp [hR] at hExt
    | some rs =>
      simp only [hR, Option.map_some, Option.some.injEq] at hExt
      subst hExt
      unfold evalMLOptIdxList at hEval
      unfold evalMLIdxList
      cases hx : evalMLExpr M st x with
      | fault _ => simp [hx] at hEval
      | ok mv =>
        cases mv with
        | intVal iv =>
          simp only [hx] at hEval
          split at hEval
          · rename_i hge
            simp only [hge, ↓reduceIte]
            cases hRest : evalMLOptIdxList M st rest with
            | fault _ => simp [hRest] at hEval
            | ok p =>
              simp only [hRest] at hEval; injection hEval with hp
              cases hp
              obtain ⟨hSl, hIx⟩ := extractAll_optIdxList M st rest rs p.1 p.2 hR hRest
              exact ⟨hSl, by rw [hIx]⟩
          · cases hEval
        | _ => simp [hx] at hEval

private theorem checkMLDirectExprFuel_sound {V : Type} (M : ArithModel V) (kir : KProgram) :
    ∀ (f : Nat) (e : SrcMLExpr) (ke : KExpr) (st : MLExecState V) (kst : MLKIRState V) (mv : MLVal V),
      MLKIRStateRel M kir st kst →
      checkMLDirectExprFuel kir f e ke = true →
      evalMLExpr M st e = .ok mv →
      (∃ kv, evalMLKExpr M kst ke = .ok kv ∧ mlValEqKVal mv kv) := by
  intro f
  induction f with
  | zero => intro _ _ _ _ _ _ h; simp [checkMLDirectExprFuel] at h
  | succ f ih =>
    intro e ke st kst mv hRel hChk hEval
    cases e with
    | lit r =>
      cases ke <;> simp [checkMLDirectExprFuel] at hChk
      subst hChk
      unfold evalMLExpr at hEval; injection hEval with hm; subst hm
      exact ⟨.vF (M.ofRat r), by unfold evalMLKExpr; rfl, rfl⟩
    | dimRef s =>
      simp only [checkMLDirectExprFuel] at hChk
      unfold evalMLExpr at hEval; injection hEval with hm; subst hm
      exact ⟨.vI (Int.ofNat (st.dims.lookup s)), checkDirectDim_eval M kir st kst hRel s ke hChk, rfl⟩
    | var nm =>
      cases ke <;> simp [checkMLDirectExprFuel] at hChk
      rcases hChk with ⟨hnm, _⟩; subst hnm
      unfold evalMLExpr at hEval
      cases hl : lookupAssoc st.locals nm with
      | some v =>
        simp only [hl] at hEval; injection hEval with hm; subst hm
        rcases hRel.locals_agree nm v hl with ⟨kv, hkv, heq⟩
        exact ⟨kv, by unfold evalMLKExpr; rw [hkv], heq⟩
      | none =>
        simp only [hl] at hEval
        cases hr : st.inputs.readAt nm 0 with
        | none => simp [hr] at hEval
        | some v =>
          simp only [hr] at hEval; injection hEval with hm; subst hm
          have hun := hRel.unshadowed nm hl
          exact ⟨.vF v, by unfold evalMLKExpr; rw [hun, ← hRel.inputs_eq, hr], rfl⟩
    | unop op a =>
      cases ke with
      | unop op' a' _ =>
        simp only [checkMLDirectExprFuel, Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at hChk
        rcases hChk with ⟨⟨⟨⟨hop, hL⟩, hF16⟩, hBF16⟩, ha⟩; subst hop
        unfold evalMLExpr at hEval
        cases hEa : evalMLExpr M st a with
        | fault k => simp [hEa] at hEval
        | ok va =>
          simp only [hEa] at hEval
          rcases ih a a' st kst va hRel ha hEa with ⟨kva, hKva, hEqA⟩
          cases va with
          | scalar fv =>
            cases kva with
            | vF kfv =>
              simp only [mlValEqKVal] at hEqA; subst hEqA
              cases op with
              | toI32 =>
                simp only at hEval; injection hEval with hm; subst hm
                exact ⟨.vI (M.toInt fv), by unfold evalMLKExpr; rw [hKva]; simp [unOpToKStr], rfl⟩
              | toF32 | stopGrad =>
                simp only at hEval; injection hEval with hm; subst hm
                exact ⟨.vF fv, by unfold evalMLKExpr; rw [hKva]; simp [unOpToKStr], rfl⟩
              | not => simp at hEval
              | toF16 => exact absurd rfl hF16
              | toBF16 => exact absurd rfl hBF16
              | liftLSE => exact absurd rfl hL
              | neg | exp | log | log1p | expm1 | sqrt | rsqrt | tanh
              | sigmoid | softplus | logsigmoid | abs | sin | cos | erf
              | floor | ceil | round | trunc
              | toF8E4M3 | toF8E5M2 | toI8 | toU8 | e8m0Scale | unpackI4Lo | unpackI4Hi =>
                dsimp only at hEval
                split at hEval
                · rename_i vr hU
                  injection hEval with hm; subst hm
                  exact ⟨.vF vr, by unfold evalMLKExpr; rw [hKva]; simp [unOpToKStr, parseKUnOp, hU], rfl⟩
                · cases hEval
            | _ => exact False.elim hEqA
          | intVal iv =>
            cases kva with
            | vI kiv =>
              simp only [mlValEqKVal] at hEqA; subst hEqA
              cases op with
              | toF32 =>
                simp only at hEval; injection hEval with hm; subst hm
                exact ⟨.vF (M.ofInt iv), by unfold evalMLKExpr; rw [hKva]; simp [unOpToKStr], rfl⟩
              | neg =>
                simp only at hEval; injection hEval with hm; subst hm
                exact ⟨.vI (-iv), by unfold evalMLKExpr; rw [hKva]; simp [unOpToKStr, parseKUnOp], rfl⟩
              | _ => simp at hEval
            | _ => exact False.elim hEqA
          | boolVal bv =>
            cases kva with
            | vB kbv =>
              simp only [mlValEqKVal] at hEqA; subst hEqA
              cases op with
              | not =>
                simp only at hEval; injection hEval with hm; subst hm
                exact ⟨.vB (!bv), by unfold evalMLKExpr; rw [hKva]; simp [unOpToKStr], rfl⟩
              | _ => simp at hEval
            | _ => exact False.elim hEqA
          | vecVal _ | tupleVal _ | absentVal => simp at hEval
      | _ => simp [checkMLDirectExprFuel] at hChk
    | binop op l r =>
      cases ke with
      | binop op' l' r' _ =>
        simp only [checkMLDirectExprFuel, Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at hChk
        rcases hChk with ⟨⟨⟨⟨⟨⟨⟨⟨hop, hSc⟩, hBA⟩, hBO⟩, hBX⟩, hSL⟩, hSR⟩, hl⟩, hr⟩; subst hop
        unfold evalMLExpr at hEval
        cases hEl : evalMLExpr M st l with
        | fault k => simp [hEl] at hEval
        | ok vl =>
          cases hEr : evalMLExpr M st r with
          | fault k => simp [hEl, hEr] at hEval
          | ok vr =>
            simp only [hEl, hEr] at hEval
            rcases ih l l' st kst vl hRel hl hEl with ⟨kvl, hKvl, hEqL⟩
            rcases ih r r' st kst vr hRel hr hEr with ⟨kvr, hKvr, hEqR⟩
            cases vl with
            | scalar fl =>
              cases vr with
              | scalar fr =>
                cases kvl <;> simp [mlValEqKVal] at hEqL; subst hEqL
                cases kvr <;> simp [mlValEqKVal] at hEqR; subst hEqR
                cases hB : M.binop op fl fr with
                | none => simp [hB] at hEval
                | some res =>
                  simp only [hB] at hEval; injection hEval with hm; subst hm
                  cases op with
                  | scale => exact absurd rfl hSc
                  | bitAnd => exact absurd rfl hBA
                  | bitOr => exact absurd rfl hBO
                  | bitXor => exact absurd rfl hBX
                  | shl => exact absurd rfl hSL
                  | shr => exact absurd rfl hSR
                  | add | sub | mul | div | floorDiv | mod | max | min | pow | quantI8 | straightThrough
                  | quantF8E4M3 | quantF8E5M2 | dequant | packI4x2 =>
                    exact ⟨.vF res, by unfold evalMLKExpr; rw [hKvl, hKvr]; simp [binOpToKStr, parseKCmpOp, parseKBinOp, hB], rfl⟩
              | vecVal _ => cases kvr <;> simp [mlValEqKVal] at hEqR
              | _ => simp at hEval
            | intVal il =>
              cases vr with
              | intVal ir =>
                cases kvl <;> simp [mlValEqKVal] at hEqL; subst hEqL
                cases kvr <;> simp [mlValEqKVal] at hEqR; subst hEqR
                cases op with
                | add | sub | mul =>
                  simp only at hEval; injection hEval with hm; subst hm
                  exact ⟨.vI _, by unfold evalMLKExpr; rw [hKvl, hKvr]; simp [binOpToKStr, parseKCmpOp, parseKBinOp], rfl⟩
                | div | floorDiv | mod =>
                  dsimp only at hEval
                  split at hEval
                  · cases hEval
                  · injection hEval with hm; subst hm
                    exact ⟨.vI _, by unfold evalMLKExpr; rw [hKvl, hKvr]; simp [binOpToKStr, parseKCmpOp, parseKBinOp, ‹_›], rfl⟩
                | _ => simp at hEval
              | _ => simp at hEval
            | _ => simp at hEval
      | _ => simp [checkMLDirectExprFuel] at hChk
    | cmp op l r =>
      cases ke with
      | binop op' l' r' _ =>
        simp only [checkMLDirectExprFuel, Bool.and_eq_true, beq_iff_eq] at hChk
        rcases hChk with ⟨⟨hop, hl⟩, hr⟩; subst hop
        unfold evalMLExpr at hEval
        cases hEl : evalMLExpr M st l with
        | fault k => simp [hEl] at hEval
        | ok vl =>
          cases hEr : evalMLExpr M st r with
          | fault k => simp [hEl, hEr] at hEval
          | ok vr =>
            simp only [hEl, hEr] at hEval
            rcases ih l l' st kst vl hRel hl hEl with ⟨kvl, hKvl, hEqL⟩
            rcases ih r r' st kst vr hRel hr hEr with ⟨kvr, hKvr, hEqR⟩
            cases vl with
            | scalar fl =>
              cases vr with
              | scalar fr =>
                cases kvl <;> simp [mlValEqKVal] at hEqL; subst hEqL
                cases kvr <;> simp [mlValEqKVal] at hEqR; subst hEqR
                injection hEval with hm; subst hm
                cases op <;> exact ⟨.vB _, by unfold evalMLKExpr; rw [hKvl, hKvr]; simp [cmpOpToKStr, parseKCmpOp], rfl⟩
              | _ => simp at hEval
            | intVal il =>
              cases vr with
              | intVal ir =>
                cases kvl <;> simp [mlValEqKVal] at hEqL; subst hEqL
                cases kvr <;> simp [mlValEqKVal] at hEqR; subst hEqR
                injection hEval with hm; subst hm
                cases op <;> exact ⟨.vB _, by unfold evalMLKExpr; rw [hKvl, hKvr]; simp [cmpOpToKStr, parseKCmpOp, evalIntCmp], rfl⟩
              | _ => simp at hEval
            | _ => simp at hEval
      | _ => simp [checkMLDirectExprFuel] at hChk
    | logic op l r =>
      cases op with
      | and =>
        cases ke with
        | binop op' l' r' pt =>
          by_cases hop : op' = "&&"
          · subst hop
            simp only [checkMLDirectExprFuel, Bool.and_eq_true] at hChk
            unfold evalMLExpr at hEval
            cases hEl : evalMLExpr M st l with
            | fault k => simp [hEl] at hEval
            | ok vl =>
              cases vl with
              | boolVal bl =>
                simp only [hEl] at hEval
                rcases ih l l' st kst (.boolVal bl) hRel hChk.1 hEl with ⟨kvl, hKvl, hEqL⟩
                cases kvl <;> simp [mlValEqKVal] at hEqL; subst hEqL
                cases bl with
                | false =>
                  simp only [Bool.false_eq_true, ↓reduceIte] at hEval
                  injection hEval with hm; subst hm
                  exact ⟨.vB false, by unfold evalMLKExpr; rw [hKvl]; simp, rfl⟩
                | true =>
                  simp only [↓reduceIte] at hEval
                  cases hEr : evalMLExpr M st r with
                  | fault _ => rw [hEr] at hEval; cases hEval
                  | ok vr =>
                    cases vr with
                    | boolVal br =>
                      rw [hEr] at hEval; injection hEval with hm; subst hm
                      rcases ih r r' st kst (.boolVal br) hRel hChk.2 hEr with ⟨kvr, hKvr, hEqR⟩
                      cases kvr <;> simp [mlValEqKVal] at hEqR; subst hEqR
                      exact ⟨.vB br, by unfold evalMLKExpr; rw [hKvl]; simp [hKvr], rfl⟩
                    | _ => rw [hEr] at hEval; cases hEval
              | _ => simp [hEl] at hEval
          · have hFalse : checkMLDirectExprFuel kir (f + 1) (.logic .and l r) (.binop op' l' r' pt) = false := by
              unfold checkMLDirectExprFuel; split <;> simp_all
            rw [hFalse] at hChk; cases hChk
        | _ => simp [checkMLDirectExprFuel] at hChk
      | or =>
        cases ke with
        | binop op' l' r' pt =>
          by_cases hop : op' = "||"
          · subst hop
            simp only [checkMLDirectExprFuel, Bool.and_eq_true] at hChk
            unfold evalMLExpr at hEval
            cases hEl : evalMLExpr M st l with
            | fault k => simp [hEl] at hEval
            | ok vl =>
              cases vl with
              | boolVal bl =>
                simp only [hEl] at hEval
                rcases ih l l' st kst (.boolVal bl) hRel hChk.1 hEl with ⟨kvl, hKvl, hEqL⟩
                cases kvl <;> simp [mlValEqKVal] at hEqL; subst hEqL
                cases bl with
                | true =>
                  simp only [↓reduceIte] at hEval
                  injection hEval with hm; subst hm
                  exact ⟨.vB true, by unfold evalMLKExpr; rw [hKvl]; simp, rfl⟩
                | false =>
                  simp only [Bool.false_eq_true, ↓reduceIte] at hEval
                  cases hEr : evalMLExpr M st r with
                  | fault _ => rw [hEr] at hEval; cases hEval
                  | ok vr =>
                    cases vr with
                    | boolVal br =>
                      rw [hEr] at hEval; injection hEval with hm; subst hm
                      rcases ih r r' st kst (.boolVal br) hRel hChk.2 hEr with ⟨kvr, hKvr, hEqR⟩
                      cases kvr <;> simp [mlValEqKVal] at hEqR; subst hEqR
                      exact ⟨.vB br, by unfold evalMLKExpr; rw [hKvl]; simp [hKvr], rfl⟩
                    | _ => rw [hEr] at hEval; cases hEval
              | _ => simp [hEl] at hEval
          · have hFalse : checkMLDirectExprFuel kir (f + 1) (.logic .or l r) (.binop op' l' r' pt) = false := by
              unfold checkMLDirectExprFuel; split <;> simp_all
            rw [hFalse] at hChk; cases hChk
        | _ => simp [checkMLDirectExprFuel] at hChk
    | mask c t fe =>
      cases ke with
      | select c' t' f' =>
        simp only [checkMLDirectExprFuel, Bool.and_eq_true] at hChk
        rcases hChk with ⟨⟨hc, ht⟩, hf⟩
        unfold evalMLExpr at hEval
        cases hEc : evalMLExpr M st c with
        | fault k => simp [hEc] at hEval
        | ok vc =>
          cases vc with
          | boolVal bc =>
            simp only [hEc] at hEval
            rcases ih c c' st kst (.boolVal bc) hRel hc hEc with ⟨kvc, hKvc, hEqC⟩
            cases kvc <;> simp [mlValEqKVal] at hEqC; subst hEqC
            cases bc with
            | true =>
              simp only [↓reduceIte] at hEval
              rcases ih t t' st kst mv hRel ht hEval with ⟨kvt, hKvt, hEqT⟩
              exact ⟨kvt, by unfold evalMLKExpr; rw [hKvc]; simp [hKvt], hEqT⟩
            | false =>
              simp only [Bool.false_eq_true, ↓reduceIte] at hEval
              rcases ih fe f' st kst mv hRel hf hEval with ⟨kvf, hKvf, hEqF⟩
              exact ⟨kvf, by unfold evalMLKExpr; rw [hKvc]; simp [hKvf], hEqF⟩
          | _ => simp [hEc] at hEval
      | _ => simp [checkMLDirectExprFuel] at hChk
    | safeIdx op a bdim =>
      cases ke with
      | safeIdx op' a' bde =>
        simp only [checkMLDirectExprFuel, Bool.and_eq_true, beq_iff_eq] at hChk
        rcases hChk with ⟨⟨hop, hbd⟩, ha⟩; subst hop
        unfold evalMLExpr at hEval
        cases hEa : evalMLExpr M st a with
        | fault k => simp [hEa] at hEval
        | ok va =>
          cases va with
          | intVal iv =>
            simp only [hEa] at hEval; injection hEval with hm; subst hm
            rcases ih a a' st kst (.intVal iv) hRel ha hEa with ⟨kva, hKva, hEqA⟩
            cases kva <;> simp [mlValEqKVal] at hEqA; subst hEqA
            have hBd := checkDirectDim_eval M kir st kst hRel bdim bde hbd
            cases op <;>
              exact ⟨.vI _, by unfold evalMLKExpr; rw [hKva, hBd]; simp [evalSafeIdx], rfl⟩
          | _ => simp [hEa] at hEval
      | _ => simp [checkMLDirectExprFuel] at hChk
    | letExpr binds res =>
      cases ke with
      | letExpr _ kbinds kres =>
        simp only [checkMLDirectExprFuel] at hChk
        unfold evalMLExpr at hEval
        cases hLB : evalMLLetBinds M st binds with
        | fault k => simp [hLB] at hEval
        | ok stLoc =>
          simp only [hLB] at hEval
          have hBinds : ∀ (bs : List (String × SrcMLExpr)) (kbs : List (String × DType × KExpr))
              (s0 s1 : MLExecState V) (ks0 : MLKIRState V),
              MLKIRStateRel M kir s0 ks0 →
              checkMLDirectBinds kir (checkMLDirectExprFuel kir f) res kres bs kbs = true →
              evalMLLetBinds M s0 bs = .ok s1 →
              ∃ ks1, evalMLKLetBinds M ks0 kbs = .ok ks1 ∧
                MLKIRStateRel M kir s1 ks1 ∧
                checkMLDirectExprFuel kir f res kres = true := by
            intro bs
            induction bs with
            | nil =>
              intro kbs s0 s1 ks0 hR hGo hEv
              cases kbs with
              | nil =>
                unfold evalMLLetBinds at hEv; injection hEv with hEq; subst hEq
                exact ⟨ks0, by unfold evalMLKLetBinds; rfl, hR, hGo⟩
              | cons _ _ => simp [checkMLDirectBinds] at hGo
            | cons b0 br ihb =>
              intro kbs s0 s1 ks0 hR hGo hEv
              cases kbs with
              | nil => rcases b0 with ⟨_, _⟩; simp [checkMLDirectBinds] at hGo
              | cons kb0 kbr =>
                rcases b0 with ⟨nm, rhs⟩; rcases kb0 with ⟨nm', dt', rhs'⟩
                simp only [checkMLDirectBinds, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at hGo
                rcases hGo with ⟨⟨⟨hnm, hNotD⟩, hRhs⟩, hRest⟩; subst hnm
                unfold evalMLLetBinds at hEv
                cases hEr : evalMLExpr M s0 rhs with
                | fault _ => simp [hEr] at hEv
                | ok v =>
                  simp only [hEr] at hEv
                  rcases ih rhs rhs' s0 ks0 v hR hRhs hEr with ⟨kv, hKv, hEqV⟩
                  have hR' := mlkirStateRel_bind M kir s0 ks0 hR nm v kv hEqV hNotD
                  rcases ihb kbr _ s1 (ks0.setVar nm kv) hR' hRest hEv with ⟨ks1, hKs1, hR1, hResC⟩
                  exact ⟨ks1, by unfold evalMLKLetBinds; rw [hKv]; exact hKs1, hR1, hResC⟩
          rcases hBinds binds kbinds st stLoc kst hRel hChk hLB with ⟨kstLoc, hKLoc, hRelLoc, hResChk⟩
          rcases ih res kres stLoc kstLoc mv hRelLoc hResChk hEval with ⟨kv, hKv, hEq⟩
          exact ⟨kv, by unfold evalMLKExpr; rw [hKLoc]; exact hKv, hEq⟩
      | _ => simp [checkMLDirectExprFuel] at hChk
    | load tn optIdxs =>
      cases ke with
      | loadGmem tn' off' _ _ _ =>
        simp only [checkMLDirectExprFuel] at hChk
        by_cases htn : tn = tn'
        · subst htn
          simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at hChk
          cases hSh : kir.tensorShapeSyms tn with
          | none => simp [hSh] at hChk
          | some sh =>
            simp only [hSh] at hChk
            cases hExt : extractAllOptIdx optIdxs with
            | none => simp [hExt] at hChk
            | some idxs =>
              simp only [hExt] at hChk
              unfold evalMLExpr at hEval
              have hNotVec : ∀ vs, lookupAssoc st.locals tn ≠ some (.vecVal vs) := by
                intro vs hlv
                rcases hRel.locals_agree tn (.vecVal vs) hlv with ⟨_, _, hF⟩
                exact hF
              have hLoadFallback :
                  (match evalMLOptIdxList M st optIdxs, lookupAssoc st.tensorShapes tn, st.inputs.get? tn with
                  | ExecResult.fault k, _, _ => ExecResult.fault k
                  | ExecResult.ok (ixVals, hasSlice), some syms, some arr =>
                    let sh0 := syms.map st.dims.lookup
                    if hasSlice then
                      match sh0.getLast? with
                      | none => ExecResult.fault FaultKind.boundsFault
                      | some lastD =>
                        match computeFlatOffset sh0.dropLast ixVals with
                        | none => ExecResult.fault FaultKind.boundsFault
                        | some rowOff =>
                          match sliceArrayRange arr (rowOff * lastD) lastD M.zero with
                          | some vs => ExecResult.ok (MLVal.vecVal vs.toArray)
                          | none => ExecResult.fault FaultKind.boundsFault
                    else
                      match computeFlatOffset sh0 ixVals with
                      | none => ExecResult.fault FaultKind.boundsFault
                      | some off =>
                        match arr[off]? with
                        | some v => ExecResult.ok (MLVal.scalar v)
                        | none => ExecResult.fault FaultKind.boundsFault
                  | _, _, _ => ExecResult.fault FaultKind.boundsFault) = ExecResult.ok mv := by
                cases hLoc : lookupAssoc st.locals tn with
                | none => rw [hLoc] at hEval; exact hEval
                | some lv =>
                  cases lv with
                  | vecVal vs => exact absurd hLoc (hNotVec vs)
                  | scalar _ | intVal _ | boolVal _ | tupleVal _ | absentVal =>
                    rw [hLoc] at hEval; exact hEval
              have hShSt := hRel.kir_shapes tn sh hSh
              cases hOpt : evalMLOptIdxList M st optIdxs with
              | fault _ => simp [hOpt] at hLoadFallback
              | ok p =>
                obtain ⟨hSl, hIx⟩ := extractAll_optIdxList M st optIdxs idxs p.1 p.2 hExt hOpt
                cases hArr : st.inputs.get? tn with
                | none => simp [hOpt, hShSt, hArr] at hLoadFallback
                | some arr =>
                  simp only [hOpt, hShSt, hArr, hSl, Bool.false_eq_true, ↓reduceIte] at hLoadFallback
                  cases hOff : computeFlatOffset (sh.map st.dims.lookup) p.1 with
                  | none => simp [hOff] at hLoadFallback
                  | some off =>
                    simp only [hOff] at hLoadFallback
                    cases hEl : arr[off]? with
                    | none => simp [hEl] at hLoadFallback
                    | some v =>
                      simp only [hEl] at hLoadFallback; injection hLoadFallback with hm; subst hm
                      have hKOff := checkMLDirectRowMajor_eval M kir (checkMLDirectExprFuel kir f) st kst hRel
                        (fun e0 ke0 mv0 hc0 he0 => ih e0 ke0 st kst mv0 hRel hc0 he0)
                        sh idxs p.1 off off' hIx hOff hChk
                      refine ⟨.vF v, ?_, rfl⟩
                      unfold evalMLKExpr; rw [hKOff]
                      have hNonNeg : ¬ (Int.ofNat off < 0) := ofNat_not_neg off
                      simp only [hNonNeg, ↓reduceIte, toNat_ofNat]
                      unfold TensorMem.readAt
                      rw [← hRel.inputs_eq, hArr]; simp only [hEl]
        · have hne : (tn != tn') = true := bne_iff_ne.mpr htn
          simp [hne] at hChk
      | _ => simp [checkMLDirectExprFuel] at hChk
    | absent => simp [checkMLDirectExprFuel] at hChk
    | contract _ _ _ _ _ => simp [checkMLDirectExprFuel] at hChk
    | tuple _ => simp [checkMLDirectExprFuel] at hChk

def checkMLDirectStmtsList (kir : KProgram)
    (sub : List SrcMLStmt → List KStmt → Bool) :
    List SrcMLStmt → List KStmt → Bool
  | [], [] => true
  | .letVal nm rhs :: sRest, .declScalar nm' _ (some rhs') :: kRest =>
    (nm == nm') && !(kir.dimArgs.contains nm) && checkMLDirectExpr kir rhs rhs' &&
    checkMLDirectStmtsList kir sub sRest kRest
  | .store tn isAt idxs rhs :: sRest, .storeGmem tn' off' rhs' _ isAt' _ _ :: kRest =>
    if tn != tn' || isAt != isAt' then false else
    match kir.tensorShapeSyms tn with
    | none => false
    | some sh =>
      checkMLDirectOffset kir sh idxs off' &&
      checkMLDirectExpr kir rhs rhs' &&
      checkMLDirectStmtsList kir sub sRest kRest
  | .parLoop pv pb body :: sRest, .loop kv (.litI 0) endE (.litI 1) kbody _ _ _ _ _ :: kRest =>
    (pv == kv) && !(kir.dimArgs.contains pv) && checkDirectDim kir pb endE &&
    sub body kbody &&
    checkMLDirectStmtsList kir sub sRest kRest
  | _, _ => false

def checkMLDirectStmtsDepth (kir : KProgram) : Nat → List SrcMLStmt → List KStmt → Bool
  | 0, _, _ => false
  | d + 1, ss, ks => checkMLDirectStmtsList kir (checkMLDirectStmtsDepth kir d) ss ks

def validateMLDirectKIR (src : SrcMLProg) (kir : KProgram) : Bool :=
  decide (src.inputs = kir.inputs) &&
  decide (src.outputs = kir.outputs) &&
  checkMLDirectStmtsDepth kir 32 src.body kir.body

private theorem checkMLDirectStmts_sound {V : Type} (M : ArithModel V) (kir : KProgram) :
    ∀ (d : Nat) (ss : List SrcMLStmt) (ks : List KStmt)
      (st st' : MLExecState V) (kst : MLKIRState V),
      MLKIRStateRel M kir st kst →
      checkMLDirectStmtsDepth kir d ss ks = true →
      evalMLStmts M st ss = .ok st' →
      ∃ kst', evalMLKStmts M kst ks = .ok kst' ∧ MLKIRStateRel M kir st' kst' := by
  intro d
  induction d with
  | zero => intro _ _ _ _ _ _ h; simp [checkMLDirectStmtsDepth] at h
  | succ d ihd =>
    intro ss
    induction ss with
    | nil =>
      intro ks st st' kst hRel hChk hEv
      cases ks with
      | nil =>
        unfold evalMLStmts at hEv; injection hEv with hEq; subst hEq
        exact ⟨kst, by unfold evalMLKStmts; rfl, hRel⟩
      | cons _ _ => simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk
    | cons s sRest ihs =>
      intro ks st st' kst hRel hChk hEv
      unfold evalMLStmts at hEv
      cases hS1 : evalMLStmt M st s with
      | fault _ => simp [hS1] at hEv
      | ok st1 =>
        simp only [hS1] at hEv
        cases s with
        | letVal nm rhs =>
          cases ks with
          | cons k kRest =>
            cases k with
            | declScalar nm' dt' initOpt =>
              cases initOpt with
              | none => simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk
              | some rhs' =>
                simp only [checkMLDirectStmtsDepth, checkMLDirectStmtsList, Bool.and_eq_true,
                  beq_iff_eq, Bool.not_eq_true'] at hChk
                rcases hChk with ⟨⟨⟨hnm, hNotD⟩, hRhs⟩, hRest⟩; subst hnm
                unfold evalMLStmt at hS1
                cases hEr : evalMLExpr M st rhs with
                | fault _ => simp [hEr] at hS1
                | ok v =>
                  simp only [hEr] at hS1; injection hS1 with hSt1; subst hSt1
                  rcases checkMLDirectExprFuel_sound M kir 64 rhs rhs' st kst v hRel hRhs hEr with ⟨kv, hKv, hEqV⟩
                  have hRel1 := mlkirStateRel_bind M kir st kst hRel nm v kv hEqV hNotD
                  rcases ihs kRest _ st' (kst.setVar nm kv) hRel1 hRest hEv with ⟨kst', hK', hRel'⟩
                  refine ⟨kst', ?_, hRel'⟩
                  unfold evalMLKStmts evalMLKStmt
                  simp only [hRel.not_ret, Bool.false_eq_true, ↓reduceIte, hKv]
                  exact hK'
            | _ => simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk
          | nil => simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk
        | store tn isAt idxs rhs =>
          cases ks with
          | cons k kRest =>
            cases k with
            | storeGmem tn' off' rhs' dt' isAt' vw' own' =>
              simp only [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk
              by_cases hHead : tn = tn' ∧ isAt = isAt'
              · rcases hHead with ⟨rfl, rfl⟩
                simp only [bne_self_eq_false, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at hChk
                cases hSh : kir.tensorShapeSyms tn with
                | none => simp [hSh] at hChk
                | some sh =>
                  simp only [hSh, Bool.and_eq_true] at hChk
                  rcases hChk with ⟨⟨hOffChk, hRhsChk⟩, hRest⟩
                  unfold evalMLStmt at hS1
                  cases hIx : evalMLIdxList M st idxs with
                  | fault _ => simp [hIx] at hS1
                  | ok ixVals =>
                    cases hEr : evalMLExpr M st rhs with
                    | fault _ => simp [hIx, hEr] at hS1
                    | ok mv =>
                      cases mv with
                      | scalar v =>
                        have hShSt := hRel.kir_shapes tn sh hSh
                        simp only [hIx, hEr, hShSt] at hS1
                        cases hOff : computeFlatOffset (sh.map st.dims.lookup) ixVals with
                        | none => simp [hOff] at hS1
                        | some off =>
                          simp only [hOff] at hS1
                          have hKOff := checkMLDirectRowMajor_eval M kir (checkMLDirectExprFuel kir 64) st kst hRel
                            (fun e0 ke0 mv0 hc0 he0 => checkMLDirectExprFuel_sound M kir 64 e0 ke0 st kst mv0 hRel hc0 he0)
                            sh idxs ixVals off off' hIx hOff hOffChk
                          rcases checkMLDirectExprFuel_sound M kir 64 rhs rhs' st kst (.scalar v) hRel hRhsChk hEr with ⟨kv, hKv, hEqV⟩
                          cases kv <;> simp [mlValEqKVal] at hEqV; subst hEqV
                          have hFinishStore : ∀ (nv : V)
                              (hNvEq : (if isAt then
                                match st.outputs.readAt tn off with
                                | some oldV => M.binop BinOp.add oldV v
                                | none => none
                              else some v) = some nv)
                              (hWrSt : (match st.outputs.writeAt tn off nv with
                                | none => ExecResult.fault FaultKind.boundsFault
                                | some out' => ExecResult.ok { st with outputs := out' }) = .ok st1),
                              ∃ kst', evalMLKStmts M kst (KStmt.storeGmem tn off' rhs' dt' isAt vw' own' :: kRest) = .ok kst' ∧
                                MLKIRStateRel M kir st' kst' := by
                            intro nv hNvEq hWrSt
                            cases hWr : st.outputs.writeAt tn off nv with
                            | none => rw [hWr] at hWrSt; cases hWrSt
                            | some out' =>
                              rw [hWr] at hWrSt; injection hWrSt with hSt1; subst hSt1
                              have hRel1 : MLKIRStateRel M kir { st with outputs := out' } { kst with outputs := out' } :=
                                { dims_eq := hRel.dims_eq, inputs_eq := hRel.inputs_eq, outputs_eq := rfl,
                                  shapes_eq := hRel.shapes_eq, not_ret := hRel.not_ret, kir_shapes := hRel.kir_shapes,
                                  locals_agree := hRel.locals_agree, unshadowed := hRel.unshadowed, dims_clean := hRel.dims_clean }
                              rcases ihs kRest _ st' { kst with outputs := out' } hRel1 hRest hEv with ⟨kst', hK', hRel'⟩
                              refine ⟨kst', ?_, hRel'⟩
                              unfold evalMLKStmts evalMLKStmt
                              have hNonNeg : ¬ (Int.ofNat off < 0) := ofNat_not_neg off
                              rw [← hRel.outputs_eq]
                              simp only [hRel.not_ret, Bool.false_eq_true, ↓reduceIte, hKOff, hNonNeg,
                                toNat_ofNat, hKv]
                              have hNvSwap : (if isAt = true then
                                match st.outputs.readAt tn off with
                                | some oldV => M.binop BinOp.add oldV v
                                | none => none
                              else some v) = some nv := hNvEq
                              cases isAt with
                              | false =>
                                simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hNvSwap ⊢
                                subst hNvSwap; simp only [hWr]; simpa [hRel.not_ret] using hK'
                              | true =>
                                simp only [↓reduceIte] at hNvSwap ⊢
                                cases hRd0 : st.outputs.readAt tn off with
                                | none => rw [hRd0] at hNvSwap; cases hNvSwap
                                | some ov0 =>
                                  rw [hRd0] at hNvSwap
                                  have hAddEq : M.binop BinOp.add ov0 v = some nv := hNvSwap
                                  simp [hAddEq, hWr]; simpa [hRel.not_ret] using hK'
                          cases isAt with
                          | false =>
                            simp only [Bool.false_eq_true, ↓reduceIte] at hS1
                            exact hFinishStore v (by simp) hS1
                          | true =>
                            simp only [↓reduceIte] at hS1
                            cases hRd : st.outputs.readAt tn off with
                            | none => simp [hRd] at hS1
                            | some oldV =>
                              simp only [hRd] at hS1
                              cases hAdd : M.binop BinOp.add oldV v with
                              | none => simp [hAdd] at hS1
                              | some nv =>
                                simp only [hAdd] at hS1
                                exact hFinishStore nv (by simp [hRd, hAdd]) hS1
                      | _ => simp [hIx, hEr] at hS1
              · have hOr : (tn != tn' || isAt != isAt') = true := by
                  by_cases h1 : tn = tn'
                  · have h2 : isAt ≠ isAt' := fun h => hHead ⟨h1, h⟩
                    simp [bne_iff_ne.mpr h2]
                  · simp [bne_iff_ne.mpr h1]
                simp [hOr] at hChk
            | _ => simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk
          | nil => simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk
        | parLoop pv pb body =>
          cases ks with
          | cons k kRest =>
            cases k with
            | loop kv startE endE stepE kbody ur omp fm fc dc =>
              cases startE <;> try (simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk; done)
              cases stepE <;> try (simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk; done)
              rename_i s0 stp0
              by_cases hS0 : s0 = 0 ∧ stp0 = 1
              · rcases hS0 with ⟨rfl, rfl⟩
                simp only [checkMLDirectStmtsDepth, checkMLDirectStmtsList, Bool.and_eq_true,
                  beq_iff_eq, Bool.not_eq_true'] at hChk
                rcases hChk with ⟨⟨⟨⟨hpv, hNotD⟩, hEnd⟩, hBody⟩, hRest⟩; subst hpv
                unfold evalMLStmt at hS1
                have hEndEv := checkDirectDim_eval M kir st kst hRel pb endE hEnd
                have hLoopSim : ∀ (rem i : Nat) (s0 s1 : MLExecState V) (ks0 : MLKIRState V),
                    MLKIRStateRel M kir s0 ks0 →
                    evalMLParIter M s0 pv body i rem = .ok s1 →
                    ∃ ks1, evalMLKLoopIter M ks0 pv kbody (Int.ofNat i) 1 rem = .ok ks1 ∧
                      MLKIRStateRel M kir s1 ks1 := by
                  intro rem
                  induction rem with
                  | zero =>
                    intro i s0 s1 ks0 hR hP
                    unfold evalMLParIter at hP; injection hP with hEq; subst hEq
                    exact ⟨ks0, by unfold evalMLKLoopIter; rfl, hR⟩
                  | succ r ihr =>
                    intro i s0 s1 ks0 hR hP
                    unfold evalMLParIter at hP; dsimp only at hP
                    cases hB : evalMLStmts M { s0 with locals := (pv, .intVal (Int.ofNat i)) :: s0.locals } body with
                    | fault _ => rw [hB] at hP; cases hP
                    | ok sAfter =>
                      rw [hB] at hP; dsimp only at hP
                      have hInPres := (evalMLStmts_preserves_inputs M (sizeOf body)).2 body _ sAfter (Nat.le_refl _) hB
                      have hRIn := mlkirStateRel_bind M kir s0 ks0 hR pv (.intVal (Int.ofNat i)) (.vI (Int.ofNat i)) rfl hNotD
                      rcases ihd body kbody _ sAfter (ks0.setVar pv (.vI (Int.ofNat i))) hRIn hBody hB with ⟨ksAfter, hKsA, hRA⟩
                      have hRNext : MLKIRStateRel M kir { sAfter with locals := s0.locals } { ksAfter with env := ks0.env } :=
                        { dims_eq := hRA.dims_eq, inputs_eq := hRA.inputs_eq, outputs_eq := hRA.outputs_eq,
                          shapes_eq := hRA.shapes_eq, not_ret := hRA.not_ret, kir_shapes := hRA.kir_shapes,
                          locals_agree := hR.locals_agree, unshadowed := hR.unshadowed,
                          dims_clean := fun dm hdm => ⟨(hR.dims_clean dm hdm).1, by rw [hInPres]; exact (hR.dims_clean dm hdm).2⟩ }
                      rcases ihr (i + 1) _ s1 { ksAfter with env := ks0.env } hRNext hP with ⟨ks1, hKs1, hR1⟩
                      refine ⟨ks1, ?_, hR1⟩
                      unfold evalMLKLoopIter
                      simp only [hR.not_ret, Bool.false_eq_true, ↓reduceIte, hKsA]
                      have hStep : Int.ofNat i + 1 = Int.ofNat (i + 1) := rfl
                      rw [hStep]; exact hKs1
                rcases hLoopSim (st.dims.lookup pb) 0 st st1 kst hRel hS1 with ⟨kst1, hK1, hRel1⟩
                rcases ihs kRest st1 st' kst1 hRel1 hRest hEv with ⟨kst', hK', hRel'⟩
                refine ⟨kst', ?_, hRel'⟩
                unfold evalMLKStmts evalMLKStmt
                simp only [hRel.not_ret, Bool.false_eq_true, ↓reduceIte, evalMLKExpr, hEndEv, loopTripCount_unit]
                exact hK1.symm ▸ hK'
              · have hFalse : checkMLDirectStmtsDepth kir (d + 1)
                    (SrcMLStmt.parLoop pv pb body :: sRest)
                    (KStmt.loop kv (KExpr.litI s0) endE (KExpr.litI stp0) kbody ur omp fm fc dc :: kRest) = false := by
                  cases s0 with
                  | ofNat n0 =>
                    cases n0 with
                    | zero =>
                      cases stp0 with
                      | ofNat m0 =>
                        cases m0 with
                        | zero => rfl
                        | succ m1 =>
                          cases m1 with
                          | zero => exact absurd ⟨rfl, rfl⟩ hS0
                          | succ _ => rfl
                      | negSucc _ => rfl
                    | succ _ => rfl
                  | negSucc _ => rfl
                rw [hFalse] at hChk; cases hChk
            | _ => simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk
          | nil => simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk
        | tileFold _ _ _ _ _ _ => simp [checkMLDirectStmtsDepth, checkMLDirectStmtsList] at hChk

/-- **Master Direct ML KernelIR Operational Soundness Theorem**:
    Every accepted direct ML `KProgram` produces the EXACT SAME output tensor memory
    when executed via `evalMLKIR` as the source `SrcMLProg` executed via `evalMLProg`! -/
theorem validateMLDirectKIR_exec_sound
    (src : SrcMLProg) (kir : KProgram)
    (hValid : validateMLDirectKIR src kir = true) :
    ∀ (V : Type) (M : ArithModel V) (st : MLExecState V) (kst : MLKIRState V) (outMem : TensorMem V),
      MLKIRStateRel M kir st kst →
      evalMLProg M src st = .ok outMem →
      evalMLKIR M kir kst = .ok outMem := by
  unfold validateMLDirectKIR at hValid
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hValid
  intro V M st kst outMem hRel hEval
  unfold evalMLProg at hEval
  cases hSt : evalMLStmts M st src.body with
  | fault _ => simp [hSt] at hEval
  | ok st' =>
    simp only [hSt] at hEval; injection hEval with hOut; subst hOut
    rcases checkMLDirectStmts_sound M kir 32 src.body kir.body st st' kst hRel hValid.2 hSt with ⟨kst', hK', hRel'⟩
    unfold evalMLKIR
    rw [hK']; simp only [hRel'.outputs_eq]

/-! ### 3. Part B: Algorithmic AST ↔ Executable Algorithmic KernelIR Big-Step Operational Equivalence -/

def checkAlgDirectRowMajor (kir : KProgram) (chkE : AlgExpr → KExpr → Bool)
    (sh : List String) (idxs : List AlgExpr) (off : KExpr) : Bool :=
  match sh, idxs with
  | [_], [i0] => chkE i0 off
  | [_, d1], [i0, i1] =>
    match off with
    | .binop "+" (.binop "*" k0 kd1 _) k1 _ =>
      checkDirectDim kir d1 kd1 && chkE i0 k0 && chkE i1 k1
    | _ => false
  | _, _ => false

def checkAlgDirectExprFuel (kir : KProgram) : Nat → AlgExpr → KExpr → Bool
  | 0, _, _ => false
  | f + 1, e, ke =>
    match e, ke with
    | .litF r, .litF r' => r == r'
    | .litI n, .litI n' => n == n'
    | .litB b, .litB b' => b == b'
    | .varF nm, .var nm' => nm == nm'
    | .varI nm, .var nm' => nm == nm'
    | .varB nm, .var nm' => nm == nm'
    | .varIdx nm, .var nm' => nm == nm'
    | .dimRef sym, ke => checkDirectDim kir sym ke
    | .unopF op a, .unop op' a' _ =>
      (unOpToKStr op == op') &&
      (op != .not) && (op != .toF32) && (op != .toI32) &&
      (op != .toF16) && (op != .toBF16) && (op != .liftLSE) &&
      checkAlgDirectExprFuel kir f a a'
    | .binopF op l r, .binop op' l' r' _ =>
      (binOpToKStr op == op') && (op != .scale) &&
      (op != .bitAnd) && (op != .bitOr) && (op != .bitXor) && (op != .shl) && (op != .shr) &&
      checkAlgDirectExprFuel kir f l l' && checkAlgDirectExprFuel kir f r r'
    | .cmpB op l r, .binop op' l' r' _ =>
      (cmpOpToKStr op == op') &&
      checkAlgDirectExprFuel kir f l l' && checkAlgDirectExprFuel kir f r r'
    | .logicAnd l r, .binop "&&" l' r' _ =>
      checkAlgDirectExprFuel kir f l l' && checkAlgDirectExprFuel kir f r r'
    | .logicOr l r, .binop "||" l' r' _ =>
      checkAlgDirectExprFuel kir f l l' && checkAlgDirectExprFuel kir f r r'
    | .logicNot a, .unop "!" a' _ => checkAlgDirectExprFuel kir f a a'
    | .maskF c t fe, .select c' t' f' =>
      checkAlgDirectExprFuel kir f c c' &&
      checkAlgDirectExprFuel kir f t t' &&
      checkAlgDirectExprFuel kir f fe f'
    | .castItoF a, .unop "f32" a' _ => checkAlgDirectExprFuel kir f a a'
    | .castFtoI a, .unop "i32" a' _ => checkAlgDirectExprFuel kir f a a'
    | .addI l r, .binop "+" l' r' _ =>
      checkAlgDirectExprFuel kir f l l' && checkAlgDirectExprFuel kir f r r'
    | .randF isN sd sm sp, .rand op' sd' sm' sp' none =>
      (op' == (if isN then .randNorm else .randU01)) &&
      checkAlgDirectExprFuel kir f sd sd' &&
      checkAlgDirectExprFuel kir f sm sm' &&
      checkAlgDirectExprFuel kir f sp sp'
    | .randIdx sd sm sp dsym, .rand .randIdx sd' sm' sp' (some bde) =>
      checkDirectDim kir dsym bde &&
      checkAlgDirectExprFuel kir f sd sd' &&
      checkAlgDirectExprFuel kir f sm sm' &&
      checkAlgDirectExprFuel kir f sp sp'
    | .safeIdx op a dsym, .safeIdx op' a' bde =>
      (op == op') && checkDirectDim kir dsym bde && checkAlgDirectExprFuel kir f a a'
    | .popOp op tn none, .popOp op' tn' _ none => (op == op') && (tn == tn')
    | .popOp op tn (some ae), .popOp op' tn' _ (some ae') =>
      (op == op') && (tn == tn') && checkAlgDirectExprFuel kir f ae ae'
    | .gather tn idxs, .loadGmem tn' off' _ _ _ =>
      if tn != tn' then false else
      match kir.tensorShapeSyms tn with
      | none => false
      | some sh => checkAlgDirectRowMajor kir (checkAlgDirectExprFuel kir f) sh idxs off'
    | .oracle oname tn (some rowE), .oracleCall oname' tn' off' vlen' _ =>
      if oname != oname' || tn != tn' then false else
      match kir.tensorShapeSyms tn, off' with
      | some [_, d1], .binop "+" (.binop "*" k0 kd1 _) (.litI 0) _ =>
        checkDirectDim kir d1 kd1 && checkDirectDim kir d1 vlen' &&
        checkAlgDirectExprFuel kir f rowE k0
      | some [_, d1], .binop "*" k0 kd1 _ =>
        checkDirectDim kir d1 kd1 && checkDirectDim kir d1 vlen' &&
        checkAlgDirectExprFuel kir f rowE k0
      | _, _ => false
    | _, _ => false

def checkAlgDirectExpr (kir : KProgram) (e : AlgExpr) (ke : KExpr) : Bool :=
  checkAlgDirectExprFuel kir 48 e ke

def checkAlgDirectOffset (kir : KProgram) (sh : List String) (idxs : List AlgExpr) (off : KExpr) : Bool :=
  checkAlgDirectRowMajor kir (checkAlgDirectExprFuel kir 48) sh idxs off

/-- Scope-checked direct algorithmic KIR matcher tracking live bound names `live` so
    variable shadowing across distinct typed banks (`envF`/`envI`/`envB`/`envIdx`) is
    statically impossible! -/
def checkAlgDirectStmtsList (kir : KProgram)
    (sub : List String → List AlgStmt → List KStmt → Bool)
    (live : List String) : List AlgStmt → List KStmt → Bool
  | [], [] => true
  | .letFloat nm rhs :: sRest, .declScalar nm' _ (some rhs') :: kRest =>
    (nm == nm') && !(kir.dimArgs.contains nm) && !(live.contains nm) &&
    checkAlgDirectExpr kir rhs rhs' &&
    checkAlgDirectStmtsList kir sub (nm :: live) sRest kRest
  | .letInt nm rhs :: sRest, .declScalar nm' _ (some rhs') :: kRest =>
    (nm == nm') && !(kir.dimArgs.contains nm) && !(live.contains nm) &&
    checkAlgDirectExpr kir rhs rhs' &&
    checkAlgDirectStmtsList kir sub (nm :: live) sRest kRest
  | .letBool nm rhs :: sRest, .declScalar nm' _ (some rhs') :: kRest =>
    (nm == nm') && !(kir.dimArgs.contains nm) && !(live.contains nm) &&
    checkAlgDirectExpr kir rhs rhs' &&
    checkAlgDirectStmtsList kir sub (nm :: live) sRest kRest
  | .letIdx nm _ rhs :: sRest, .declScalar nm' _ (some rhs') :: kRest =>
    (nm == nm') && !(kir.dimArgs.contains nm) && !(live.contains nm) &&
    checkAlgDirectExpr kir rhs rhs' &&
    checkAlgDirectStmtsList kir sub (nm :: live) sRest kRest
  | .store tn isOut isAdd idxs rhs :: sRest, .storeGmem tn' off' rhs' _ isAt' _ _ :: kRest =>
    if tn != tn' || isAdd != isAt' || (isOut != kir.isOutput tn) then false else
    match kir.tensorShapeSyms tn with
    | none => false
    | some sh =>
      checkAlgDirectOffset kir sh idxs off' &&
      checkAlgDirectExpr kir rhs rhs' &&
      checkAlgDirectStmtsList kir sub live sRest kRest
  | .ifStmt c tb eb :: sRest, .ifStmt c' _ tb' eb' :: kRest =>
    checkAlgDirectExpr kir c c' && sub live tb tb' && sub live eb eb' &&
    checkAlgDirectStmtsList kir sub live sRest kRest
  | .forLoop iv idxOpt bsym body :: sRest, .loop iv' (.litI 0) endE (.litI 1) body' _ _ _ _ _ :: kRest =>
    (iv == iv') && !(kir.dimArgs.contains iv) && !(live.contains iv) &&
    (match idxOpt with | none => true | some x => x == iv) &&
    checkDirectDim kir bsym endE &&
    sub (iv :: live) body body' &&
    checkAlgDirectStmtsList kir sub live sRest kRest
  | _, _ => false

def checkAlgDirectStmtsDepth (kir : KProgram) : Nat → List String → List AlgStmt → List KStmt → Bool
  | 0, _, _, _ => false
  | d + 1, live, ss, ks => checkAlgDirectStmtsList kir (checkAlgDirectStmtsDepth kir d) live ss ks

def algInitLiveNames (src : SrcAlgProg) : List String :=
  (src.inputs.filter (fun p => p.shape.isEmpty)).map (·.name)

def validateAlgDirectKIR (src : SrcAlgProg) (kir : KProgram) : Bool :=
  checkAlgSignatureMatch src kir &&
  checkAlgDirectStmtsDepth kir 32 (algInitLiveNames src) src.body kir.body

structure AlgIdEnvRel {V : Type} (M : ArithModel V) (kir : KProgram)
    (live : List String) (st : AlgExecState V) (kst : AlgKIRState V) : Prop where
  dims_eq      : st.dims = kst.dims
  inputs_eq    : st.inputs = kst.inputs
  states_eq    : st.states = kst.states
  outputs_eq   : st.outputs = kst.outputs
  oracles_eq   : st.oracles = kst.oracles
  budget_eq    : st.budget = kst.budget
  shapes_eq    : st.tensorShapes = kst.tensorShapes
  kir_shapes   : ∀ tn sh, kir.tensorShapeSyms tn = some sh → lookupAssoc st.tensorShapes tn = some sh
  out_match    : ∀ tn, kir.isOutput tn = true → (st.outputs.get? tn).isSome = true
  state_match  : ∀ tn, kir.isOutput tn = false → (st.outputs.get? tn) = none
  envF_in_live : ∀ nm v, lookupAssoc st.envF nm = some v → live.contains nm = true
  envI_in_live : ∀ nm v, lookupAssoc st.envI nm = some v → live.contains nm = true
  envB_in_live : ∀ nm v, lookupAssoc st.envB nm = some v → live.contains nm = true
  envX_in_live : ∀ nm v, lookupAssoc st.envIdx nm = some v → live.contains nm = true
  envF_agree   : ∀ nm v, lookupAssoc st.envF nm = some v → kst.lookupVal nm = some (.vF v)
  envI_agree   : ∀ nm v, lookupAssoc st.envI nm = some v → kst.lookupVal nm = some (.vI v)
  envB_agree   : ∀ nm v, lookupAssoc st.envB nm = some v → kst.lookupVal nm = some (.vB v)
  envIdx_agree : ∀ nm v, lookupAssoc st.envIdx nm = some v → kst.lookupVal nm = some (.vI (Int.ofNat v))
  dims_clean   : ∀ d, kir.dimArgs.contains d = true → kst.lookupVal d = none
  no_slices    : st.envSlice = []

private theorem contains_cons_of_eq (nm x : String) (xs : List String) :
    (nm == x) = true → (nm :: xs).contains x = true := by
  intro h; simp at h ⊢; exact Or.inl h.symm

private theorem contains_cons_of_tail (nm x : String) (xs : List String) :
    xs.contains x = true → (nm :: xs).contains x = true := by
  intro h; simp at h ⊢; exact Or.inr h

private theorem algIdEnvRel_bindF {V : Type} (M : ArithModel V) (kir : KProgram) (live : List String)
    (st : AlgExecState V) (kst : AlgKIRState V) (hR : AlgIdEnvRel M kir live st kst)
    (nm : String) (v : V) (b : Budget)
    (hNotD : kir.dimArgs.contains nm = false) (hFresh : live.contains nm = false) :
    AlgIdEnvRel M kir (nm :: live)
      { st with envF := (nm, v) :: st.envF, budget := b }
      { kst with env := (nm, .vF v) :: kst.env, budget := b } where
  dims_eq := hR.dims_eq; inputs_eq := hR.inputs_eq; states_eq := hR.states_eq
  outputs_eq := hR.outputs_eq; oracles_eq := hR.oracles_eq; budget_eq := rfl
  shapes_eq := hR.shapes_eq; kir_shapes := hR.kir_shapes
  out_match := hR.out_match; state_match := hR.state_match; no_slices := hR.no_slices
  envF_in_live := by
    intro x vx hx; unfold lookupAssoc at hx; simp only [List.find?] at hx
    cases hnm : (nm == x)
    · simp only [hnm] at hx; exact contains_cons_of_tail nm x live (hR.envF_in_live x vx hx)
    · exact contains_cons_of_eq nm x live hnm
  envI_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envI_in_live x vx hx)
  envB_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envB_in_live x vx hx)
  envX_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envX_in_live x vx hx)
  envF_agree := by
    intro x vx hx; unfold lookupAssoc at hx; simp only [List.find?] at hx
    unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · simp only [hnm] at hx; exact hR.envF_agree x vx hx
    · simp only [hnm] at hx; injection hx with hv; subst hv; rfl
  envI_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envI_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envI_in_live nm vx hx; rw [hFresh] at this; cases this
  envB_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envB_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envB_in_live nm vx hx; rw [hFresh] at this; cases this
  envIdx_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envIdx_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envX_in_live nm vx hx; rw [hFresh] at this; cases this
  dims_clean := by
    intro d hd
    have hne : (nm == d) = false := by
      cases h : (nm == d)
      · rfl
      · rw [beq_iff_eq] at h; subst h; rw [hNotD] at hd; cases hd
    unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?, hne]; exact hR.dims_clean d hd

private theorem algIdEnvRel_bindI {V : Type} (M : ArithModel V) (kir : KProgram) (live : List String)
    (st : AlgExecState V) (kst : AlgKIRState V) (hR : AlgIdEnvRel M kir live st kst)
    (nm : String) (v : Int) (b : Budget)
    (hNotD : kir.dimArgs.contains nm = false) (hFresh : live.contains nm = false) :
    AlgIdEnvRel M kir (nm :: live)
      { st with envI := (nm, v) :: st.envI, budget := b }
      { kst with env := (nm, .vI v) :: kst.env, budget := b } where
  dims_eq := hR.dims_eq; inputs_eq := hR.inputs_eq; states_eq := hR.states_eq
  outputs_eq := hR.outputs_eq; oracles_eq := hR.oracles_eq; budget_eq := rfl
  shapes_eq := hR.shapes_eq; kir_shapes := hR.kir_shapes
  out_match := hR.out_match; state_match := hR.state_match; no_slices := hR.no_slices
  envF_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envF_in_live x vx hx)
  envI_in_live := by
    intro x vx hx; unfold lookupAssoc at hx; simp only [List.find?] at hx
    cases hnm : (nm == x)
    · simp only [hnm] at hx; exact contains_cons_of_tail nm x live (hR.envI_in_live x vx hx)
    · exact contains_cons_of_eq nm x live hnm
  envB_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envB_in_live x vx hx)
  envX_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envX_in_live x vx hx)
  envF_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envF_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envF_in_live nm vx hx; rw [hFresh] at this; cases this
  envI_agree := by
    intro x vx hx; unfold lookupAssoc at hx; simp only [List.find?] at hx
    unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · simp only [hnm] at hx; exact hR.envI_agree x vx hx
    · simp only [hnm] at hx; injection hx with hv; subst hv; rfl
  envB_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envB_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envB_in_live nm vx hx; rw [hFresh] at this; cases this
  envIdx_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envIdx_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envX_in_live nm vx hx; rw [hFresh] at this; cases this
  dims_clean := by
    intro d hd
    have hne : (nm == d) = false := by
      cases h : (nm == d)
      · rfl
      · rw [beq_iff_eq] at h; subst h; rw [hNotD] at hd; cases hd
    unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?, hne]; exact hR.dims_clean d hd

private theorem algIdEnvRel_bindB {V : Type} (M : ArithModel V) (kir : KProgram) (live : List String)
    (st : AlgExecState V) (kst : AlgKIRState V) (hR : AlgIdEnvRel M kir live st kst)
    (nm : String) (v : Bool) (b : Budget)
    (hNotD : kir.dimArgs.contains nm = false) (hFresh : live.contains nm = false) :
    AlgIdEnvRel M kir (nm :: live)
      { st with envB := (nm, v) :: st.envB, budget := b }
      { kst with env := (nm, .vB v) :: kst.env, budget := b } where
  dims_eq := hR.dims_eq; inputs_eq := hR.inputs_eq; states_eq := hR.states_eq
  outputs_eq := hR.outputs_eq; oracles_eq := hR.oracles_eq; budget_eq := rfl
  shapes_eq := hR.shapes_eq; kir_shapes := hR.kir_shapes
  out_match := hR.out_match; state_match := hR.state_match; no_slices := hR.no_slices
  envF_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envF_in_live x vx hx)
  envI_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envI_in_live x vx hx)
  envB_in_live := by
    intro x vx hx; unfold lookupAssoc at hx; simp only [List.find?] at hx
    cases hnm : (nm == x)
    · simp only [hnm] at hx; exact contains_cons_of_tail nm x live (hR.envB_in_live x vx hx)
    · exact contains_cons_of_eq nm x live hnm
  envX_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envX_in_live x vx hx)
  envF_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envF_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envF_in_live nm vx hx; rw [hFresh] at this; cases this
  envI_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envI_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envI_in_live nm vx hx; rw [hFresh] at this; cases this
  envB_agree := by
    intro x vx hx; unfold lookupAssoc at hx; simp only [List.find?] at hx
    unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · simp only [hnm] at hx; exact hR.envB_agree x vx hx
    · simp only [hnm] at hx; injection hx with hv; subst hv; rfl
  envIdx_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envIdx_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envX_in_live nm vx hx; rw [hFresh] at this; cases this
  dims_clean := by
    intro d hd
    have hne : (nm == d) = false := by
      cases h : (nm == d)
      · rfl
      · rw [beq_iff_eq] at h; subst h; rw [hNotD] at hd; cases hd
    unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?, hne]; exact hR.dims_clean d hd

private theorem algIdEnvRel_bindIdx {V : Type} (M : ArithModel V) (kir : KProgram) (live : List String)
    (st : AlgExecState V) (kst : AlgKIRState V) (hR : AlgIdEnvRel M kir live st kst)
    (nm : String) (v : Nat) (b : Budget)
    (hNotD : kir.dimArgs.contains nm = false) (hFresh : live.contains nm = false) :
    AlgIdEnvRel M kir (nm :: live)
      { st with envIdx := (nm, v) :: st.envIdx, budget := b }
      { kst with env := (nm, .vI (Int.ofNat v)) :: kst.env, budget := b } where
  dims_eq := hR.dims_eq; inputs_eq := hR.inputs_eq; states_eq := hR.states_eq
  outputs_eq := hR.outputs_eq; oracles_eq := hR.oracles_eq; budget_eq := rfl
  shapes_eq := hR.shapes_eq; kir_shapes := hR.kir_shapes
  out_match := hR.out_match; state_match := hR.state_match; no_slices := hR.no_slices
  envF_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envF_in_live x vx hx)
  envI_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envI_in_live x vx hx)
  envB_in_live := fun x vx hx => contains_cons_of_tail nm x live (hR.envB_in_live x vx hx)
  envX_in_live := by
    intro x vx hx; unfold lookupAssoc at hx; simp only [List.find?] at hx
    cases hnm : (nm == x)
    · simp only [hnm] at hx; exact contains_cons_of_tail nm x live (hR.envX_in_live x vx hx)
    · exact contains_cons_of_eq nm x live hnm
  envF_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envF_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envF_in_live nm vx hx; rw [hFresh] at this; cases this
  envI_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envI_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envI_in_live nm vx hx; rw [hFresh] at this; cases this
  envB_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · exact hR.envB_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envB_in_live nm vx hx; rw [hFresh] at this; cases this
  envIdx_agree := by
    intro x vx hx; unfold lookupAssoc at hx; simp only [List.find?] at hx
    unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (nm == x)
    · simp only [hnm] at hx; exact hR.envIdx_agree x vx hx
    · simp only [hnm] at hx; injection hx with hv; subst hv; rfl
  dims_clean := by
    intro d hd
    have hne : (nm == d) = false := by
      cases h : (nm == d)
      · rfl
      · rw [beq_iff_eq] at h; subst h; rw [hNotD] at hd; cases hd
    unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?, hne]; exact hR.dims_clean d hd

private theorem algIdEnvRel_bindLoop {V : Type} (M : ArithModel V) (kir : KProgram) (live : List String)
    (st : AlgExecState V) (kst : AlgKIRState V) (hR : AlgIdEnvRel M kir live st kst)
    (iv : String) (idxOpt : Option String) (i : Nat) (b : Budget)
    (hNotD : kir.dimArgs.contains iv = false) (hFresh : live.contains iv = false)
    (hIdxMatch : (match idxOpt with | none => true | some x => x == iv) = true) :
    AlgIdEnvRel M kir (iv :: live)
      { st with envI := (iv, Int.ofNat i) :: st.envI,
                envIdx := match idxOpt with | some xn => (xn, i) :: st.envIdx | none => st.envIdx,
                budget := b }
      { kst with env := (iv, .vI (Int.ofNat i)) :: kst.env, budget := b } where
  dims_eq := hR.dims_eq; inputs_eq := hR.inputs_eq; states_eq := hR.states_eq
  outputs_eq := hR.outputs_eq; oracles_eq := hR.oracles_eq; budget_eq := rfl
  shapes_eq := hR.shapes_eq; kir_shapes := hR.kir_shapes
  out_match := hR.out_match; state_match := hR.state_match; no_slices := hR.no_slices
  envF_in_live := fun x vx hx => contains_cons_of_tail iv x live (hR.envF_in_live x vx hx)
  envI_in_live := by
    intro x vx hx; unfold lookupAssoc at hx; simp only [List.find?] at hx
    cases hnm : (iv == x)
    · simp only [hnm] at hx; exact contains_cons_of_tail iv x live (hR.envI_in_live x vx hx)
    · exact contains_cons_of_eq iv x live hnm
  envB_in_live := fun x vx hx => contains_cons_of_tail iv x live (hR.envB_in_live x vx hx)
  envX_in_live := by
    intro x vx hx
    cases idxOpt with
    | none => exact contains_cons_of_tail iv x live (hR.envX_in_live x vx hx)
    | some xn =>
      simp only [beq_iff_eq] at hIdxMatch; subst hIdxMatch
      unfold lookupAssoc at hx; simp only [List.find?] at hx
      cases hnm : (xn == x)
      · simp only [hnm] at hx; exact contains_cons_of_tail xn x live (hR.envX_in_live x vx hx)
      · exact contains_cons_of_eq xn x live hnm
  envF_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (iv == x)
    · exact hR.envF_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envF_in_live iv vx hx; rw [hFresh] at this; cases this
  envI_agree := by
    intro x vx hx; unfold lookupAssoc at hx; simp only [List.find?] at hx
    unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (iv == x)
    · simp only [hnm] at hx; exact hR.envI_agree x vx hx
    · simp only [hnm] at hx; injection hx with hv; subst hv; rfl
  envB_agree := by
    intro x vx hx; unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
    cases hnm : (iv == x)
    · exact hR.envB_agree x vx hx
    · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envB_in_live iv vx hx; rw [hFresh] at this; cases this
  envIdx_agree := by
    intro x vx hx
    cases idxOpt with
    | none =>
      unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
      cases hnm : (iv == x)
      · exact hR.envIdx_agree x vx hx
      · rw [beq_iff_eq] at hnm; subst hnm; have := hR.envX_in_live iv vx hx; rw [hFresh] at this; cases this
    | some xn =>
      simp only [beq_iff_eq] at hIdxMatch; subst hIdxMatch
      unfold lookupAssoc at hx; simp only [List.find?] at hx
      unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?]
      cases hnm : (xn == x)
      · simp only [hnm] at hx; exact hR.envIdx_agree x vx hx
      · simp only [hnm] at hx; injection hx with hv; subst hv; rfl
  dims_clean := by
    intro d hd
    have hne : (iv == d) = false := by
      cases h : (iv == d)
      · rfl
      · rw [beq_iff_eq] at h; subst h; rw [hNotD] at hd; cases hd
    unfold AlgKIRState.lookupVal lookupAssoc; simp only [List.find?, hne]; exact hR.dims_clean d hd

private theorem checkDirectDim_algEval {V : Type} (M : ArithModel V) (kir : KProgram)
    (live : List String) (st : AlgExecState V) (kst : AlgKIRState V) (hR : AlgIdEnvRel M kir live st kst)
    (sym : String) (ke : KExpr) (h : checkDirectDim kir sym ke = true) :
    evalAlgKExpr M kst ke = .ok (.vI (Int.ofNat (st.dims.lookup sym)), st.budget) := by
  unfold checkDirectDim at h
  cases ke with
  | litI k =>
    cases hNat : parseDimNat? sym with
    | none => simp [hNat] at h
    | some n =>
      simp only [hNat, beq_iff_eq] at h; subst h
      unfold evalAlgKExpr DimEnv.lookup; rw [hNat, hR.budget_eq]
  | var s =>
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨hs, _⟩, hInDim⟩; subst hs
    have hClean := hR.dims_clean s hInDim
    unfold evalAlgKExpr
    rw [hClean, ← hR.dims_eq, hR.budget_eq]
  | _ => simp at h

private theorem algDirectOffset_eval {V : Type} (M : ArithModel V) (kir : KProgram)
    (chkE : AlgExpr → KExpr → Bool)
    (live : List String) (st : AlgExecState V) (kst : AlgKIRState V) (hR : AlgIdEnvRel M kir live st kst)
    (ihIdx : ∀ e ke s0 ks0 v b, AlgIdEnvRel M kir live s0 ks0 →
      chkE e ke = true →
      evalAlgExprIdx M s0 e = .ok (v, b) → evalAlgKExpr M ks0 ke = .ok (.vI (Int.ofNat v), b))
    (sh : List String) (idxs : List AlgExpr) (ixVals : List Nat) (bEnd : Budget) (off : Nat) (kOff : KExpr)
    (hIdx : evalAlgIdxList M st idxs = .ok (ixVals, bEnd))
    (hOff : computeFlatOffset (sh.map st.dims.lookup) ixVals = some off)
    (hMatch : checkAlgDirectRowMajor kir chkE sh idxs kOff = true) :
    evalAlgKExpr M kst kOff = .ok (.vI (Int.ofNat off), bEnd) := by
  have hWithB : ∀ b, AlgIdEnvRel M kir live { st with budget := b } { kst with budget := b } := fun b =>
    { dims_eq := hR.dims_eq, inputs_eq := hR.inputs_eq, states_eq := hR.states_eq,
      outputs_eq := hR.outputs_eq, oracles_eq := hR.oracles_eq, budget_eq := rfl,
      shapes_eq := hR.shapes_eq, kir_shapes := hR.kir_shapes, out_match := hR.out_match,
      state_match := hR.state_match, envF_in_live := hR.envF_in_live, envI_in_live := hR.envI_in_live,
      envB_in_live := hR.envB_in_live, envX_in_live := hR.envX_in_live, envF_agree := hR.envF_agree,
      envI_agree := hR.envI_agree, envB_agree := hR.envB_agree, envIdx_agree := hR.envIdx_agree,
      dims_clean := hR.dims_clean, no_slices := hR.no_slices }
  match sh, idxs with
  | [d0], [i0] =>
    unfold evalAlgIdxList at hIdx
    cases h0 : evalAlgExprIdx M st i0 with
    | fault _ => simp [h0] at hIdx
    | ok p0 =>
      simp only [h0, evalAlgIdxList] at hIdx; injection hIdx with hp; cases hp
      simp only [List.map] at hOff
      obtain ⟨_, hoffEq⟩ := rowMajor1_inv (st.dims.lookup d0) p0.1 off hOff
      subst hoffEq
      exact ihIdx i0 kOff st kst p0.1 p0.2 hR hMatch h0
  | [d0, d1], [i0, i1] =>
    unfold evalAlgIdxList at hIdx
    cases h0 : evalAlgExprIdx M st i0 with
    | fault _ => simp [h0] at hIdx
    | ok p0 =>
      simp only [h0] at hIdx
      unfold evalAlgIdxList at hIdx
      cases h1 : evalAlgExprIdx M { st with budget := p0.2 } i1 with
      | fault _ => simp [h1] at hIdx
      | ok p1 =>
        simp only [h1, evalAlgIdxList] at hIdx; injection hIdx with hp; cases hp
        simp only [List.map] at hOff
        obtain ⟨_, _, hoffEq⟩ := rowMajor2_inv (st.dims.lookup d0) (st.dims.lookup d1) p0.1 p1.1 off hOff
        rw [hoffEq]
        dsimp only [checkAlgDirectRowMajor] at hMatch
        split at hMatch
        · rename_i k0 kd1 pt1 k1 pt2
          simp only [Bool.and_eq_true] at hMatch
          rcases hMatch with ⟨⟨hd1, hk0⟩, hk1⟩
          have hv0 := ihIdx i0 k0 st kst p0.1 p0.2 hR hk0 h0
          have hvd1 := checkDirectDim_algEval M kir live { st with budget := p0.2 } { kst with budget := p0.2 } (hWithB p0.2) d1 kd1 hd1
          have hv1 := ihIdx i1 k1 { st with budget := p0.2 } { kst with budget := p0.2 } p1.1 p1.2 (hWithB p0.2) hk1 h1
          have hm1 := evalAlgKExpr_mul_int M kst k0 kd1 pt1 _ _ p0.2 p0.2 hv0 hvd1
          have ha1 := evalAlgKExpr_add_int M kst _ k1 pt2 _ _ p0.2 p1.2 hm1 hv1
          simpa only [ofNat_add, ofNat_mul] using ha1
        · cases hMatch
  | [], _ | _ :: _, [] | [_], _ :: _ :: _ | [_, _], [_] | [_, _], _ :: _ :: _ :: _
  | _ :: _ :: _ :: _, _ => simp [checkAlgDirectRowMajor] at hMatch

private theorem checkAlgDirectExprFuel_sound {V : Type} (M : ArithModel V) (kir : KProgram) (live : List String) :
    ∀ (f : Nat) (e : AlgExpr) (ke : KExpr) (st : AlgExecState V) (kst : AlgKIRState V),
      AlgIdEnvRel M kir live st kst →
      checkAlgDirectExprFuel kir f e ke = true →
      (∀ v b, evalAlgExprF M st e = .ok (v, b) → evalAlgKExpr M kst ke = .ok (.vF v, b)) ∧
      (∀ v b, evalAlgExprI M st e = .ok (v, b) → evalAlgKExpr M kst ke = .ok (.vI v, b)) ∧
      (∀ v b, evalAlgExprB M st e = .ok (v, b) → evalAlgKExpr M kst ke = .ok (.vB v, b)) ∧
      (∀ v b, evalAlgExprIdx M st e = .ok (v, b) → evalAlgKExpr M kst ke = .ok (.vI (Int.ofNat v), b)) := by
  intro f
  induction f with
  | zero => intro _ _ _ _ _ h; simp [checkAlgDirectExprFuel] at h
  | succ f ih =>
    intro e ke st kst hR hChk
    have hReadEq : ∀ tn, st.readTensor tn = kst.readTensor tn := by
      intro tn; unfold AlgExecState.readTensor AlgKIRState.readTensor; rw [hR.states_eq, hR.inputs_eq]; rfl
    have hWithB : ∀ b, AlgIdEnvRel M kir live { st with budget := b } { kst with budget := b } := fun b =>
      { dims_eq := hR.dims_eq, inputs_eq := hR.inputs_eq, states_eq := hR.states_eq,
        outputs_eq := hR.outputs_eq, oracles_eq := hR.oracles_eq, budget_eq := rfl,
        shapes_eq := hR.shapes_eq, kir_shapes := hR.kir_shapes, out_match := hR.out_match,
        state_match := hR.state_match, envF_in_live := hR.envF_in_live, envI_in_live := hR.envI_in_live,
        envB_in_live := hR.envB_in_live, envX_in_live := hR.envX_in_live, envF_agree := hR.envF_agree,
        envI_agree := hR.envI_agree, envB_agree := hR.envB_agree, envIdx_agree := hR.envIdx_agree,
        dims_clean := hR.dims_clean, no_slices := hR.no_slices }
    cases e with
    | litF r =>
      cases ke <;> simp [checkAlgDirectExprFuel] at hChk; subst hChk
      exact ⟨fun v b h => (by unfold evalAlgExprF at h; injection h with hp; cases hp; unfold evalAlgKExpr; rw [hR.budget_eq]),
             fun _ _ h => (by unfold evalAlgExprI at h; cases h),
             fun _ _ h => (by unfold evalAlgExprB at h; cases h),
             fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
    | litI n =>
      cases ke <;> simp [checkAlgDirectExprFuel] at hChk; subst hChk
      refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h),
              fun v b h => (by unfold evalAlgExprI at h; injection h with hp; cases hp; unfold evalAlgKExpr; rw [hR.budget_eq]),
              fun _ _ h => (by unfold evalAlgExprB at h; cases h),
              fun v b h => (by
                unfold evalAlgExprIdx at h; split at h
                · cases h
                · injection h with hp; cases hp
                  have hNonNeg : 0 ≤ n := by omega
                  have hEq : Int.ofNat n.toNat = n := by
                    rw [Int.ofNat_eq_natCast]; exact Int.toNat_of_nonneg hNonNeg
                  unfold evalAlgKExpr; rw [hEq, hR.budget_eq])⟩
    | litB bv =>
      cases ke <;> simp [checkAlgDirectExprFuel] at hChk; subst hChk
      exact ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h),
             fun _ _ h => (by unfold evalAlgExprI at h; cases h),
             fun v b h => (by unfold evalAlgExprB at h; injection h with hp; cases hp; unfold evalAlgKExpr; rw [hR.budget_eq]),
             fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
    | varF nm =>
      cases ke <;> simp [checkAlgDirectExprFuel] at hChk; subst hChk
      refine ⟨fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprI at h; cases h),
              fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
      unfold evalAlgExprF at h
      cases hl : lookupAssoc st.envF nm with
      | none => simp [hl] at h
      | some fv =>
        simp only [hl] at h; injection h with hp; cases hp
        unfold evalAlgKExpr; rw [hR.envF_agree nm v hl, hR.budget_eq]
    | varI nm =>
      cases ke <;> simp [checkAlgDirectExprFuel] at hChk; subst hChk
      refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun v b h => ?_,
              fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
      unfold evalAlgExprI at h
      cases hl : lookupAssoc st.envI nm with
      | none => simp [hl] at h
      | some iv =>
        simp only [hl] at h; injection h with hp; cases hp
        unfold evalAlgKExpr; rw [hR.envI_agree nm v hl, hR.budget_eq]
    | varB nm =>
      cases ke <;> simp [checkAlgDirectExprFuel] at hChk; subst hChk
      refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun _ _ h => (by unfold evalAlgExprI at h; cases h),
              fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
      unfold evalAlgExprB at h
      cases hl : lookupAssoc st.envB nm with
      | none => simp [hl] at h
      | some bv =>
        simp only [hl] at h; injection h with hp; cases hp
        unfold evalAlgKExpr; rw [hR.envB_agree nm v hl, hR.budget_eq]
    | varIdx nm =>
      cases ke <;> simp [checkAlgDirectExprFuel] at hChk; subst hChk
      refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun v b h => ?_,
              fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun v b h => ?_⟩
      · unfold evalAlgExprI at h
        cases hl : lookupAssoc st.envIdx nm with
        | none => simp [hl] at h
        | some xv =>
          simp only [hl] at h; injection h with hp; cases hp
          unfold evalAlgKExpr; rw [hR.envIdx_agree nm xv hl, hR.budget_eq]
      · unfold evalAlgExprIdx at h
        cases hl : lookupAssoc st.envIdx nm with
        | none => simp [hl] at h
        | some xv =>
          simp only [hl] at h; injection h with hp; cases hp
          unfold evalAlgKExpr; rw [hR.envIdx_agree nm v hl, hR.budget_eq]
    | dimRef sym =>
      simp only [checkAlgDirectExprFuel] at hChk
      refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun v b h => ?_,
              fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
      unfold evalAlgExprI at h; injection h with hp; cases hp
      exact checkDirectDim_algEval M kir live st kst hR sym ke hChk
    | unopF op a =>
      cases ke with
      | unop op' a' _ =>
        simp only [checkAlgDirectExprFuel, Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at hChk
        rcases hChk with ⟨⟨⟨⟨⟨⟨⟨hop, hNot⟩, hF32⟩, hI32⟩, hF16⟩, hBF16⟩, hLSE⟩, ha⟩; subst hop
        refine ⟨fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
        unfold evalAlgExprF at h
        cases hea : evalAlgExprF M st a with
        | fault _ => simp [hea] at h
        | ok pa =>
          simp only [hea] at h
          have hka := (ih a a' st kst hR ha).1 pa.1 pa.2 hea
          cases hU : M.unop op pa.1 with
          | none => simp [hU] at h
          | some vr =>
            simp only [hU] at h; injection h with hp; cases hp
            cases op with
            | not => exact absurd rfl hNot
            | toF32 => exact absurd rfl hF32
            | toI32 => exact absurd rfl hI32
            | toF16 => exact absurd rfl hF16
            | toBF16 => exact absurd rfl hBF16
            | liftLSE => exact absurd rfl hLSE
            | neg | exp | log | log1p | expm1 | sqrt | rsqrt | tanh | sigmoid | softplus
            | logsigmoid | abs | sin | cos | erf | floor | ceil | round | trunc | stopGrad
            | toF8E4M3 | toF8E5M2 | toI8 | toU8 | e8m0Scale | unpackI4Lo | unpackI4Hi =>
              unfold evalAlgKExpr; rw [hka]; simp [unOpToKStr, parseKUnOp, hU]
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | binopF op l r =>
      cases ke with
      | binop op' l' r' _ =>
        simp only [checkAlgDirectExprFuel, Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at hChk
        rcases hChk with ⟨⟨⟨⟨⟨⟨⟨⟨hop, hSc⟩, hBA⟩, hBO⟩, hBX⟩, hSL⟩, hSR⟩, hl⟩, hr⟩; subst hop
        refine ⟨fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
        unfold evalAlgExprF at h
        cases hel : evalAlgExprF M st l with
        | fault _ => simp [hel] at h
        | ok pl =>
          simp only [hel] at h
          cases her : evalAlgExprF M { st with budget := pl.2 } r with
          | fault _ => simp [her] at h
          | ok pr =>
            simp only [her] at h
            have hkl := (ih l l' st kst hR hl).1 pl.1 pl.2 hel
            have hkr := (ih r r' { st with budget := pl.2 } { kst with budget := pl.2 } (hWithB pl.2) hr).1 pr.1 pr.2 her
            cases hB : M.binop op pl.1 pr.1 with
            | none => simp [hB] at h
            | some vr =>
              simp only [hB] at h; injection h with hp; cases hp
              cases op with
              | scale => exact absurd rfl hSc
              | bitAnd => exact absurd rfl hBA
              | bitOr => exact absurd rfl hBO
              | bitXor => exact absurd rfl hBX
              | shl => exact absurd rfl hSL
              | shr => exact absurd rfl hSR
              | add | sub | mul | div | floorDiv | mod | max | min | pow | quantI8 | straightThrough
                  | quantF8E4M3 | quantF8E5M2 | dequant | packI4x2 =>
                unfold evalAlgKExpr; rw [hkl]; simp [hkr, binOpToKStr, parseKCmpOp, parseKBinOp, hB]
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | cmpB op l r =>
      cases ke with
      | binop op' l' r' _ =>
        simp only [checkAlgDirectExprFuel, Bool.and_eq_true, beq_iff_eq] at hChk
        rcases hChk with ⟨⟨hop, hl⟩, hr⟩; subst hop
        refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
        unfold evalAlgExprB at h
        cases hel : evalAlgExprF M st l with
        | fault _ => simp [hel] at h
        | ok pl =>
          simp only [hel] at h
          cases her : evalAlgExprF M { st with budget := pl.2 } r with
          | fault _ => simp [her] at h
          | ok pr =>
            simp only [her] at h; injection h with hp; cases hp
            have hkl := (ih l l' st kst hR hl).1 pl.1 pl.2 hel
            have hkr := (ih r r' { st with budget := pl.2 } { kst with budget := pl.2 } (hWithB pl.2) hr).1 pr.1 pr.2 her
            cases op <;> (unfold evalAlgKExpr; rw [hkl]; simp [hkr, cmpOpToKStr, parseKCmpOp])
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | logicAnd l r =>
      cases ke with
      | binop op' l' r' pt =>
        by_cases hop : op' = "&&"
        · subst hop
          simp only [checkAlgDirectExprFuel, Bool.and_eq_true] at hChk
          refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                  fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
          unfold evalAlgExprB at h
          cases hel : evalAlgExprB M st l with
          | fault _ => simp [hel] at h
          | ok pl =>
            simp only [hel] at h
            have hkl := (ih l l' st kst hR hChk.1).2.2.1 pl.1 pl.2 hel
            cases hpl : pl.1 with
            | false =>
              simp only [hpl, Bool.false_eq_true, ↓reduceIte] at h; injection h with hp; cases hp
              unfold evalAlgKExpr; rw [hkl]; simp [hpl]
            | true =>
              simp only [hpl, ↓reduceIte] at h
              have hkr := (ih r r' { st with budget := pl.2 } { kst with budget := pl.2 } (hWithB pl.2) hChk.2).2.2.1 v b h
              unfold evalAlgKExpr; rw [hkl]; simp [hpl, hkr]
        · have hF : checkAlgDirectExprFuel kir (f + 1) (.logicAnd l r) (.binop op' l' r' pt) = false := by
            cases hEq : (op' == "&&")
            · unfold checkAlgDirectExprFuel; simp [hop]
            · exact absurd (beq_iff_eq.mp hEq) hop
          rw [hF] at hChk; cases hChk
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | logicOr l r =>
      cases ke with
      | binop op' l' r' pt =>
        by_cases hop : op' = "||"
        · subst hop
          simp only [checkAlgDirectExprFuel, Bool.and_eq_true] at hChk
          refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                  fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
          unfold evalAlgExprB at h
          cases hel : evalAlgExprB M st l with
          | fault _ => simp [hel] at h
          | ok pl =>
            simp only [hel] at h
            have hkl := (ih l l' st kst hR hChk.1).2.2.1 pl.1 pl.2 hel
            cases hpl : pl.1 with
            | true =>
              simp only [hpl, ↓reduceIte] at h; injection h with hp; cases hp
              unfold evalAlgKExpr; rw [hkl]; simp [hpl]
            | false =>
              simp only [hpl, Bool.false_eq_true, ↓reduceIte] at h
              have hkr := (ih r r' { st with budget := pl.2 } { kst with budget := pl.2 } (hWithB pl.2) hChk.2).2.2.1 v b h
              unfold evalAlgKExpr; rw [hkl]; simp [hpl, hkr]
        · have hF : checkAlgDirectExprFuel kir (f + 1) (.logicOr l r) (.binop op' l' r' pt) = false := by
            unfold checkAlgDirectExprFuel; simp [hop]
          rw [hF] at hChk; cases hChk
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | logicNot a =>
      cases ke with
      | unop op' a' pt =>
        by_cases hop : op' = "!"
        · subst hop
          simp only [checkAlgDirectExprFuel] at hChk
          refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                  fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
          unfold evalAlgExprB at h
          cases hea : evalAlgExprB M st a with
          | fault _ => simp [hea] at h
          | ok pa =>
            simp only [hea] at h; injection h with hp; cases hp
            have hka := (ih a a' st kst hR hChk).2.2.1 pa.1 pa.2 hea
            unfold evalAlgKExpr; rw [hka]; simp
        · have hF : checkAlgDirectExprFuel kir (f + 1) (.logicNot a) (.unop op' a' pt) = false := by
            unfold checkAlgDirectExprFuel; simp [hop]
          rw [hF] at hChk; cases hChk
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | maskF c t fe =>
      cases ke with
      | select c' t' f' =>
        simp only [checkAlgDirectExprFuel, Bool.and_eq_true] at hChk
        rcases hChk with ⟨⟨hc, ht⟩, hf⟩
        refine ⟨fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
        unfold evalAlgExprF at h
        cases hec : evalAlgExprB M st c with
        | fault _ => simp [hec] at h
        | ok pc =>
          simp only [hec] at h
          have hkc := (ih c c' st kst hR hc).2.2.1 pc.1 pc.2 hec
          cases hpc : pc.1 with
          | true =>
            simp only [hpc, ↓reduceIte] at h
            have hkt := (ih t t' { st with budget := pc.2 } { kst with budget := pc.2 } (hWithB pc.2) ht).1 v b h
            unfold evalAlgKExpr; rw [hkc]; simp [hpc, hkt]
          | false =>
            simp only [hpc, Bool.false_eq_true, ↓reduceIte] at h
            have hkf := (ih fe f' { st with budget := pc.2 } { kst with budget := pc.2 } (hWithB pc.2) hf).1 v b h
            unfold evalAlgKExpr; rw [hkc]; simp [hpc, hkf]
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | castItoF a =>
      cases ke with
      | unop op' a' pt =>
        by_cases hop : op' = "f32"
        · subst hop
          simp only [checkAlgDirectExprFuel] at hChk
          refine ⟨fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                  fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
          unfold evalAlgExprF at h
          cases hea : evalAlgExprI M st a with
          | fault _ => simp [hea] at h
          | ok pa =>
            simp only [hea] at h; injection h with hp; cases hp
            have hka := (ih a a' st kst hR hChk).2.1 pa.1 pa.2 hea
            unfold evalAlgKExpr; rw [hka]; simp
        · have hF : checkAlgDirectExprFuel kir (f + 1) (.castItoF a) (.unop op' a' pt) = false := by
            unfold checkAlgDirectExprFuel; simp [hop]
          rw [hF] at hChk; cases hChk
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | castFtoI a =>
      cases ke with
      | unop op' a' pt =>
        by_cases hop : op' = "i32"
        · subst hop
          simp only [checkAlgDirectExprFuel] at hChk
          refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun v b h => ?_,
                  fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
          unfold evalAlgExprI at h
          cases hea : evalAlgExprF M st a with
          | fault _ => simp [hea] at h
          | ok pa =>
            simp only [hea] at h; injection h with hp; cases hp
            have hka := (ih a a' st kst hR hChk).1 pa.1 pa.2 hea
            unfold evalAlgKExpr; rw [hka]; simp
        · have hF : checkAlgDirectExprFuel kir (f + 1) (.castFtoI a) (.unop op' a' pt) = false := by
            unfold checkAlgDirectExprFuel; simp [hop]
          rw [hF] at hChk; cases hChk
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | addI l r =>
      cases ke with
      | binop op' l' r' pt =>
        by_cases hop : op' = "+"
        · subst hop
          simp only [checkAlgDirectExprFuel, Bool.and_eq_true] at hChk
          refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun v b h => ?_,
                  fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
          unfold evalAlgExprI at h
          cases hel : evalAlgExprI M st l with
          | fault _ => simp [hel] at h
          | ok pl =>
            simp only [hel] at h
            cases her : evalAlgExprI M { st with budget := pl.2 } r with
            | fault _ => simp [her] at h
            | ok pr =>
              simp only [her] at h; injection h with hp; cases hp
              have hkl := (ih l l' st kst hR hChk.1).2.1 pl.1 pl.2 hel
              have hkr := (ih r r' { st with budget := pl.2 } { kst with budget := pl.2 } (hWithB pl.2) hChk.2).2.1 pr.1 pr.2 her
              unfold evalAlgKExpr; rw [hkl]; simp [hkr, parseKCmpOp, parseKBinOp]
        · have hF : checkAlgDirectExprFuel kir (f + 1) (.addI l r) (.binop op' l' r' pt) = false := by
            unfold checkAlgDirectExprFuel; simp [hop]
          rw [hF] at hChk; cases hChk
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | randF isN sd sm sp =>
      cases ke with
      | rand op' sd' sm' sp' bdOpt =>
        cases bdOpt with
        | some _ => simp [checkAlgDirectExprFuel] at hChk
        | none =>
          simp only [checkAlgDirectExprFuel, Bool.and_eq_true, beq_iff_eq] at hChk
          rcases hChk with ⟨⟨⟨hop, hsd⟩, hsm⟩, hsp⟩; subst hop
          refine ⟨fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                  fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
          unfold evalAlgExprF at h
          cases h1 : evalAlgExprI M st sd with
          | fault _ => simp [h1] at h
          | ok p1 =>
            simp only [h1] at h
            cases h2 : evalAlgExprI M { st with budget := p1.2 } sm with
            | fault _ => simp [h2] at h
            | ok p2 =>
              simp only [h2] at h
              cases h3 : evalAlgExprI M { st with budget := p2.2 } sp with
              | fault _ => simp [h3] at h
              | ok p3 =>
                simp only [h3] at h
                have hk1 := (ih sd sd' st kst hR hsd).2.1 p1.1 p1.2 h1
                have hk2 := (ih sm sm' { st with budget := p1.2 } { kst with budget := p1.2 } (hWithB p1.2) hsm).2.1 p2.1 p2.2 h2
                have hk3 := (ih sp sp' { st with budget := p2.2 } { kst with budget := p2.2 } (hWithB p2.2) hsp).2.1 p3.1 p3.2 h3
                cases isN <;> (injection h with hp; cases hp; unfold evalAlgKExpr; rw [hk1]; simp [hk2, hk3])
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | randIdx sd sm sp dsym =>
      cases ke with
      | rand op' sd' sm' sp' bdOpt =>
        cases op' <;> try (simp [checkAlgDirectExprFuel] at hChk)
        cases bdOpt with
        | none => simp at hChk
        | some bde =>
          simp only [Bool.and_eq_true] at hChk
          rcases hChk with ⟨⟨⟨hbd, hsd⟩, hsm⟩, hsp⟩
          refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                  fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun v b h => ?_⟩
          unfold evalAlgExprIdx at h
          cases h1 : evalAlgExprI M st sd with
          | fault _ => simp [h1] at h
          | ok p1 =>
            simp only [h1] at h
            cases h2 : evalAlgExprI M { st with budget := p1.2 } sm with
            | fault _ => simp [h2] at h
            | ok p2 =>
              simp only [h2] at h
              cases h3 : evalAlgExprI M { st with budget := p2.2 } sp with
              | fault _ => simp [h3] at h
              | ok p3 =>
                simp only [h3] at h; injection h with hp; cases hp
                have hk1 := (ih sd sd' st kst hR hsd).2.1 p1.1 p1.2 h1
                have hk2 := (ih sm sm' { st with budget := p1.2 } { kst with budget := p1.2 } (hWithB p1.2) hsm).2.1 p2.1 p2.2 h2
                have hk3 := (ih sp sp' { st with budget := p2.2 } { kst with budget := p2.2 } (hWithB p2.2) hsp).2.1 p3.1 p3.2 h3
                have hkb := checkDirectDim_algEval M kir live { st with budget := p3.2 } { kst with budget := p3.2 } (hWithB p3.2) dsym bde hbd
                unfold evalAlgKExpr; rw [hk1]; simp [hk2, hk3, hkb]
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | safeIdx op a dsym =>
      cases ke with
      | safeIdx op' a' bde =>
        simp only [checkAlgDirectExprFuel, Bool.and_eq_true, beq_iff_eq] at hChk
        rcases hChk with ⟨⟨hop, hbd⟩, ha⟩; subst hop
        refine ⟨fun _ _ h => (by unfold evalAlgExprF at h; cases h), fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun v b h => ?_⟩
        unfold evalAlgExprIdx at h
        cases hea : evalAlgExprI M st a with
        | fault _ => simp [hea] at h
        | ok pa =>
          simp only [hea] at h; injection h with hp; cases hp
          have hka := (ih a a' st kst hR ha).2.1 pa.1 pa.2 hea
          have hkb := checkDirectDim_algEval M kir live { st with budget := pa.2 } { kst with budget := pa.2 } (hWithB pa.2) dsym bde hbd
          unfold evalAlgKExpr; rw [hka]; simp [hkb]
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | popOp op tn argOpt =>
      cases ke with
      | popOp op' tn' _ argOpt' =>
        cases argOpt with
        | none =>
          cases argOpt' with
          | some _ => simp [checkAlgDirectExprFuel] at hChk
          | none =>
            simp only [checkAlgDirectExprFuel, Bool.and_eq_true, beq_iff_eq] at hChk
            rcases hChk with ⟨hop, htn⟩; subst hop htn
            refine ⟨fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprI at h; cases op <;> cases h),
                    fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun v b h => ?_⟩
            · unfold evalAlgExprF at h
              cases hA : st.readTensor tn with
              | none => simp [hA] at h
              | some arr =>
                simp only [hA] at h
                cases op with
                | argmin | argmax | rankOf => simp at h
                | reduceMin | reduceMax | reduceSum | reduceMean =>
                  dsimp only at h
                  split at h
                  · rename_i vr hPop
                    injection h with hp; cases hp
                    unfold evalAlgKExpr; rw [← hReadEq tn, hA, hR.budget_eq]; simp [hPop]
                  · cases h
            · unfold evalAlgExprIdx at h
              cases op <;> try simp at h
              · cases hA : st.readTensor tn with
                | none => simp [hA] at h
                | some arr =>
                  simp only [hA] at h; injection h with hp; cases hp
                  unfold evalAlgKExpr; rw [← hReadEq tn, hA, hR.budget_eq]
              · cases hA : st.readTensor tn with
                | none => simp [hA] at h
                | some arr =>
                  simp only [hA] at h; injection h with hp; cases hp
                  unfold evalAlgKExpr; rw [← hReadEq tn, hA, hR.budget_eq]
        | some ae =>
          cases argOpt' with
          | none => simp [checkAlgDirectExprFuel] at hChk
          | some ae' =>
            simp only [checkAlgDirectExprFuel, Bool.and_eq_true, beq_iff_eq] at hChk
            rcases hChk with ⟨⟨hop, htn⟩, hae⟩; subst hop htn
            refine ⟨fun v b h => ?_, fun v b h => ?_,
                    fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases op <;> cases h)⟩
            · unfold evalAlgExprF at h
              cases hA : st.readTensor tn with
              | none => simp [hA] at h
              | some arr =>
                simp only [hA] at h
                cases op with
                | argmin | argmax | rankOf => simp at h
                | reduceMin | reduceMax | reduceSum | reduceMean =>
                  dsimp only at h
                  split at h
                  · rename_i vr hPop
                    injection h with hp; cases hp
                    unfold evalAlgKExpr; rw [← hReadEq tn, hA, hR.budget_eq]; simp [hPop]
                  · cases h
            · unfold evalAlgExprI at h
              cases op <;> try simp at h
              cases hIx : evalAlgExprIdx M st ae with
              | fault _ => simp [hIx] at h
              | ok px =>
                simp only [hIx] at h
                cases hA : st.readTensor tn with
                | none => simp [hA] at h
                | some arr =>
                  simp only [hA] at h; injection h with hp; cases hp
                  have hkx := (ih ae ae' st kst hR hae).2.2.2 px.1 px.2 hIx
                  unfold evalAlgKExpr; rw [← hReadEq tn, hA]; dsimp only; rw [hkx]
                  simp
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | gather tn idxs =>
      cases ke with
      | loadGmem tn' off' _ _ _ =>
        simp only [checkAlgDirectExprFuel] at hChk
        by_cases htn : tn = tn'
        · subst htn
          simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at hChk
          cases hSh : kir.tensorShapeSyms tn with
          | none => simp [hSh] at hChk
          | some sh =>
            simp only [hSh] at hChk
            refine ⟨fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                    fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
            unfold evalAlgExprF at h
            cases hIx : evalAlgIdxList M st idxs with
            | fault _ => simp [hIx] at h
            | ok px =>
              simp only [hIx, hR.no_slices, lookupAssoc, List.find?] at h
              have hShSt : st.tensorShape tn = sh.map st.dims.lookup := by
                unfold AlgExecState.tensorShape; rw [hR.kir_shapes tn sh hSh]
              rw [hShSt] at h
              cases hOff : computeFlatOffset (sh.map st.dims.lookup) px.1 with
              | none => simp [hOff] at h
              | some off =>
                cases hArr : st.readTensor tn with
                | none => simp [hOff, hArr] at h
                | some arr =>
                  simp only [hOff, hArr] at h
                  cases hEl : arr[off]? with
                  | none => simp [hEl] at h
                  | some val =>
                    simp only [hEl] at h
                    split at h
                    · rename_i hFin
                      injection h with hp; cases hp
                      have hKOff := algDirectOffset_eval M kir (checkAlgDirectExprFuel kir f) live st kst hR
                        (fun e0 ke0 s0 ks0 v0 b0 hr0 hc0 he0 => (ih e0 ke0 s0 ks0 hr0 hc0).2.2.2 v0 b0 he0)
                        sh idxs px.1 px.2 off off' hIx hOff hChk
                      unfold evalAlgKExpr; rw [hKOff]
                      have hNonNeg : ¬ (Int.ofNat off < 0) := ofNat_not_neg off
                      simp only [hNonNeg, ↓reduceIte, toNat_ofNat, ← hReadEq tn, hArr, hEl, hFin]
                    · cases h
        · have hne : (tn != tn') = true := bne_iff_ne.mpr htn
          simp [hne] at hChk
      | _ => simp [checkAlgDirectExprFuel] at hChk
    | oracle oname tn rowOpt =>
      cases rowOpt with
      | none => simp [checkAlgDirectExprFuel] at hChk
      | some rowE =>
        cases ke with
        | oracleCall oname' tn' off' vlen' _ =>
          simp only [checkAlgDirectExprFuel] at hChk
          by_cases hH : oname = oname' ∧ tn = tn'
          · rcases hH with ⟨rfl, rfl⟩
            simp only [bne_self_eq_false, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at hChk
            cases hSh : kir.tensorShapeSyms tn with
            | none => simp [hSh] at hChk
            | some sh =>
              cases sh with
              | cons d0 rest =>
                cases rest with
                | cons d1 tail =>
                  cases tail with
                  | cons _ _ => simp [hSh] at hChk
                  | nil =>
                    simp only [hSh] at hChk
                    refine ⟨fun v b h => ?_, fun _ _ h => (by unfold evalAlgExprI at h; cases h),
                            fun _ _ h => (by unfold evalAlgExprB at h; cases h), fun _ _ h => (by unfold evalAlgExprIdx at h; cases h)⟩
                    unfold evalAlgExprF at h
                    cases hTk : st.budget.tickOracle with
                    | fault _ => simp [hTk] at h
                    | ok b1 =>
                      simp only [hTk] at h
                      cases hRow : evalAlgExprIdx M { st with budget := b1 } rowE with
                      | fault _ => simp [hRow] at h
                      | ok pr =>
                        simp only [hRow] at h
                        have hShSt : st.tensorShape tn = [st.dims.lookup d0, st.dims.lookup d1] := by
                          unfold AlgExecState.tensorShape; rw [hR.kir_shapes tn [d0, d1] hSh]; rfl
                        rw [hShSt] at h
                        cases hArr : st.readTensor tn with
                        | none => simp [hArr] at h
                        | some arr =>
                          simp only [hArr] at h
                          split at h <;> try cases h
                          cases hSl : sliceArrayRange arr (pr.1 * st.dims.lookup d1) (st.dims.lookup d1) M.zero with
                          | none => simp [hSl] at h
                          | some vec =>
                            simp only [hSl] at h
                            split at h
                            · cases h
                            · rename_i hAllFin
                              cases hOrc : st.oracles oname vec with
                              | none => simp [hOrc] at h
                              | some res =>
                                simp only [hOrc] at h
                                split at h
                                · rename_i hResFin
                                  injection h with hp; cases hp
                                  have hKOff : evalAlgKExpr M { kst with budget := b1 } off' =
                                      .ok (.vI (Int.ofNat (pr.1 * st.dims.lookup d1)), pr.2) ∧
                                      checkDirectDim kir d1 vlen' = true := by
                                    cases off' with
                                    | binop opo lo ro pto =>
                                      by_cases hOpMul : opo = "*"
                                      · subst hOpMul
                                        simp only [Bool.and_eq_true] at hChk
                                        rcases hChk with ⟨⟨hd1, hvl⟩, hr0⟩
                                        have hk0 := (ih rowE lo { st with budget := b1 } { kst with budget := b1 } (hWithB b1) hr0).2.2.2 pr.1 pr.2 hRow
                                        have hkd1 := checkDirectDim_algEval M kir live { st with budget := pr.2 } { kst with budget := pr.2 } (hWithB pr.2) d1 ro hd1
                                        have hm1 := evalAlgKExpr_mul_int M { kst with budget := b1 } lo ro pto _ _ pr.2 pr.2 hk0 hkd1
                                        refine ⟨?_, hvl⟩
                                        simpa only [ofNat_mul] using hm1
                                      · by_cases hOpAdd : opo = "+"
                                        · subst hOpAdd
                                          cases lo with
                                          | binop opm k0 kd1 pt1 =>
                                            by_cases hM : opm = "*"
                                            · subst hM
                                              cases ro with
                                              | litI z0 =>
                                                by_cases hZ : z0 = 0
                                                · subst hZ
                                                  simp only [Bool.and_eq_true] at hChk
                                                  rcases hChk with ⟨⟨hd1, hvl⟩, hr0⟩
                                                  have hk0 := (ih rowE k0 { st with budget := b1 } { kst with budget := b1 } (hWithB b1) hr0).2.2.2 pr.1 pr.2 hRow
                                                  have hkd1 := checkDirectDim_algEval M kir live { st with budget := pr.2 } { kst with budget := pr.2 } (hWithB pr.2) d1 kd1 hd1
                                                  have hm1 := evalAlgKExpr_mul_int M { kst with budget := b1 } k0 kd1 pt1 _ _ pr.2 pr.2 hk0 hkd1
                                                  have h0l : evalAlgKExpr M { kst with budget := pr.2 } (.litI 0) = .ok (.vI 0, pr.2) := by
                                                    unfold evalAlgKExpr; rfl
                                                  have ha1 := evalAlgKExpr_add_int M { kst with budget := b1 } _ (.litI 0) pto _ _ pr.2 pr.2 hm1 h0l
                                                  refine ⟨?_, hvl⟩
                                                  simpa only [ofNat_mul, Int.add_zero] using ha1
                                                · cases z0 with
                                                  | ofNat zn => cases zn with | zero => exact absurd rfl hZ | succ _ => cases hChk
                                                  | negSucc _ => cases hChk
                                              | _ => simp at hChk
                                            · split at hChk <;> simp_all
                                          | _ => simp at hChk
                                        · split at hChk <;> simp_all
                                    | _ => simp at hChk
                                  have hKvl := checkDirectDim_algEval M kir live { st with budget := pr.2 } { kst with budget := pr.2 } (hWithB pr.2) d1 vlen' hKOff.2
                                  unfold evalAlgKExpr
                                  rw [← hR.budget_eq, hTk]; dsimp only
                                  rw [hKOff.1]; dsimp only; rw [hKvl]
                                  have hNN1 := ofNat_not_neg (pr.1 * st.dims.lookup d1)
                                  have hNN2 := ofNat_not_neg (st.dims.lookup d1)
                                  simp only [hNN1, hNN2, decide_false, Bool.or_self, Bool.false_eq_true, ↓reduceIte, toNat_ofNat,
                                    ← hReadEq tn, hArr, hSl, hAllFin, ← hR.oracles_eq, hOrc, hResFin]
                                · cases h
                | nil => simp [hSh] at hChk
              | nil => simp [hSh] at hChk
          · have hOr : (oname != oname' || tn != tn') = true := by
              by_cases h1 : oname = oname'
              · have h2 : tn ≠ tn' := fun h => hH ⟨h1, h⟩; simp [bne_iff_ne.mpr h2]
              · simp [bne_iff_ne.mpr h1]
            simp [hOr] at hChk
        | _ => simp [checkAlgDirectExprFuel] at hChk
    | letExpr _ _ => simp [checkAlgDirectExprFuel] at hChk

private theorem tensorMem_writeAt_isSome {V : Type} (m m' : TensorMem V) (tn : String) (off : Nat) (v : V)
    (hWr : m.writeAt tn off v = some m') :
    ∀ tn2, (m'.get? tn2).isSome = (m.get? tn2).isSome := by
  intro tn2
  unfold TensorMem.writeAt at hWr
  cases hg : m.get? tn with
  | none => simp [hg] at hWr
  | some arr =>
    simp only [hg] at hWr
    by_cases hlt : off < arr.size
    · simp only [hlt] at hWr
      injection hWr with hOm; subst hOm
      have hSetGet : ∀ (m0 : TensorMem V) (k1 k2 : String) (a : Array V),
          (m0.get? k1).isSome = true →
          ((m0.set k1 a).get? k2).isSome = (m0.get? k2).isSome := by
        intro m0; induction m0 with
        | nil => intro k1 _ _ hm; simp [TensorMem.get?] at hm
        | cons p rest ihm =>
          intro k1 k2 a hm
          rcases p with ⟨pk, pv0⟩
          unfold TensorMem.set
          unfold TensorMem.get? at hm ⊢
          by_cases hpk : pk = k1
          · subst hpk; simp only [beq_self_eq_true, ↓reduceIte, List.find?]
            cases (pk == k2) <;> rfl
          · have hbe : (pk == k1) = false := beq_false_of_ne hpk
            simp only [hbe, Bool.false_eq_true, ↓reduceIte, List.find?] at hm ⊢
            cases (pk == k2)
            · exact ihm k1 k2 a hm
            · rfl
      exact hSetGet m tn tn2 _ (by rw [hg]; rfl)
    · simp only [hlt] at hWr; cases hWr

private theorem checkAlgDirectStmts_sound {V : Type} (M : ArithModel V) (kir : KProgram) :
    ∀ (d : Nat) (live : List String) (ss : List AlgStmt) (ks : List KStmt)
      (st st' : AlgExecState V) (kst : AlgKIRState V),
      AlgIdEnvRel M kir live st kst →
      checkAlgDirectStmtsDepth kir d live ss ks = true →
      evalAlgStmts M st ss = .ok st' →
      ∃ kst', evalAlgKStmts M kst ks = .ok kst' ∧
        kst'.states = st'.states ∧ kst'.outputs = st'.outputs ∧ kst'.budget = st'.budget ∧
        st'.dims = st.dims ∧ st'.inputs = st.inputs ∧ st'.oracles = st.oracles ∧
        st'.tensorShapes = st.tensorShapes ∧
        kst'.dims = st'.dims ∧ kst'.inputs = st'.inputs ∧ kst'.oracles = st'.oracles ∧
        kst'.tensorShapes = st'.tensorShapes ∧
        (∀ tn, (st'.outputs.get? tn).isSome = (st.outputs.get? tn).isSome) := by
  intro d
  induction d with
  | zero => intro _ _ _ _ _ _ _ h; simp [checkAlgDirectStmtsDepth] at h
  | succ d ihd =>
    intro live ss
    induction ss generalizing live with
    | nil =>
      intro ks st st' kst hR hChk hEv
      cases ks with
      | nil =>
        unfold evalAlgStmts at hEv; injection hEv with hEq; subst hEq
        exact ⟨kst, by unfold evalAlgKStmts; rfl, hR.states_eq.symm, hR.outputs_eq.symm, hR.budget_eq.symm,
               rfl, rfl, rfl, rfl,
               hR.dims_eq.symm, hR.inputs_eq.symm, hR.oracles_eq.symm, hR.shapes_eq.symm,
               fun _ => rfl⟩
      | cons _ _ => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
    | cons s sRest ihs =>
      intro ks st st' kst hR hChk hEv
      unfold evalAlgStmts at hEv
      cases hS1 : evalAlgStmt M st s with
      | fault _ => simp [hS1] at hEv
      | ok st1 =>
        simp only [hS1] at hEv
        have hWithB : ∀ b1,
            AlgIdEnvRel M kir live { st with budget := b1 } { kst with budget := b1 } := fun b1 =>
          { dims_eq := hR.dims_eq, inputs_eq := hR.inputs_eq, states_eq := hR.states_eq,
            outputs_eq := hR.outputs_eq, oracles_eq := hR.oracles_eq, budget_eq := rfl,
            shapes_eq := hR.shapes_eq, kir_shapes := hR.kir_shapes, out_match := hR.out_match,
            state_match := hR.state_match, envF_in_live := hR.envF_in_live, envI_in_live := hR.envI_in_live,
            envB_in_live := hR.envB_in_live, envX_in_live := hR.envX_in_live, envF_agree := hR.envF_agree,
            envI_agree := hR.envI_agree, envB_agree := hR.envB_agree, envIdx_agree := hR.envIdx_agree,
            dims_clean := hR.dims_clean, no_slices := hR.no_slices }
        have hTick : ∀ b1, st.budget.tickStep = .ok b1 →
            AlgIdEnvRel M kir live { st with budget := b1 } { kst with budget := b1 } := fun b1 _ => hWithB b1
        cases s with
        | letFloat nm rhs =>
          cases ks with
          | cons k kRest =>
            cases k with
            | declScalar nm' dt' initOpt =>
              cases initOpt with
              | none => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
              | some rhs' =>
                simp only [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList, Bool.and_eq_true,
                  beq_iff_eq, Bool.not_eq_true'] at hChk
                rcases hChk with ⟨⟨⟨⟨hnm, hNotD⟩, hFr⟩, hRhs⟩, hRest⟩; subst hnm
                unfold evalAlgStmt at hS1
                cases hTk : st.budget.tickStep with
                | fault _ => rw [hTk] at hS1; cases hS1
                | ok b1 =>
                  rw [hTk] at hS1; dsimp only at hS1
                  cases hEr : evalAlgExprF M { st with budget := b1 } rhs with
                  | fault _ => simp [hEr] at hS1
                  | ok pr =>
                    simp only [hEr] at hS1; injection hS1 with hSt1; subst hSt1
                    have hkr := (checkAlgDirectExprFuel_sound M kir live 48 rhs rhs' _ _ (hTick b1 hTk) hRhs).1 pr.1 pr.2 hEr
                    have hR1 := algIdEnvRel_bindF M kir live { st with budget := b1 } { kst with budget := b1 } (hTick b1 hTk) nm pr.1 pr.2 hNotD hFr
                    rcases ihs (nm :: live) kRest _ st' _ hR1 hRest hEv with ⟨kst', hK', hObs⟩
                    refine ⟨kst', ?_, hObs⟩
                    unfold evalAlgKStmts evalAlgKStmt
                    rw [← hR.budget_eq, hTk]; dsimp only; rw [hkr]; exact hK'
            | _ => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
          | nil => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
        | letInt nm rhs =>
          cases ks with
          | cons k kRest =>
            cases k with
            | declScalar nm' dt' initOpt =>
              cases initOpt with
              | none => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
              | some rhs' =>
                simp only [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList, Bool.and_eq_true,
                  beq_iff_eq, Bool.not_eq_true'] at hChk
                rcases hChk with ⟨⟨⟨⟨hnm, hNotD⟩, hFr⟩, hRhs⟩, hRest⟩; subst hnm
                unfold evalAlgStmt at hS1
                cases hTk : st.budget.tickStep with
                | fault _ => rw [hTk] at hS1; cases hS1
                | ok b1 =>
                  rw [hTk] at hS1; dsimp only at hS1
                  cases hEr : evalAlgExprI M { st with budget := b1 } rhs with
                  | fault _ => simp [hEr] at hS1
                  | ok pr =>
                    simp only [hEr] at hS1; injection hS1 with hSt1; subst hSt1
                    have hkr := (checkAlgDirectExprFuel_sound M kir live 48 rhs rhs' _ _ (hTick b1 hTk) hRhs).2.1 pr.1 pr.2 hEr
                    have hR1 := algIdEnvRel_bindI M kir live { st with budget := b1 } { kst with budget := b1 } (hTick b1 hTk) nm pr.1 pr.2 hNotD hFr
                    rcases ihs (nm :: live) kRest _ st' _ hR1 hRest hEv with ⟨kst', hK', hObs⟩
                    refine ⟨kst', ?_, hObs⟩
                    unfold evalAlgKStmts evalAlgKStmt
                    rw [← hR.budget_eq, hTk]; dsimp only; rw [hkr]; exact hK'
            | _ => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
          | nil => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
        | letBool nm rhs =>
          cases ks with
          | cons k kRest =>
            cases k with
            | declScalar nm' dt' initOpt =>
              cases initOpt with
              | none => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
              | some rhs' =>
                simp only [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList, Bool.and_eq_true,
                  beq_iff_eq, Bool.not_eq_true'] at hChk
                rcases hChk with ⟨⟨⟨⟨hnm, hNotD⟩, hFr⟩, hRhs⟩, hRest⟩; subst hnm
                unfold evalAlgStmt at hS1
                cases hTk : st.budget.tickStep with
                | fault _ => rw [hTk] at hS1; cases hS1
                | ok b1 =>
                  rw [hTk] at hS1; dsimp only at hS1
                  cases hEr : evalAlgExprB M { st with budget := b1 } rhs with
                  | fault _ => simp [hEr] at hS1
                  | ok pr =>
                    simp only [hEr] at hS1; injection hS1 with hSt1; subst hSt1
                    have hkr := (checkAlgDirectExprFuel_sound M kir live 48 rhs rhs' _ _ (hTick b1 hTk) hRhs).2.2.1 pr.1 pr.2 hEr
                    have hR1 := algIdEnvRel_bindB M kir live { st with budget := b1 } { kst with budget := b1 } (hTick b1 hTk) nm pr.1 pr.2 hNotD hFr
                    rcases ihs (nm :: live) kRest _ st' _ hR1 hRest hEv with ⟨kst', hK', hObs⟩
                    refine ⟨kst', ?_, hObs⟩
                    unfold evalAlgKStmts evalAlgKStmt
                    rw [← hR.budget_eq, hTk]; dsimp only; rw [hkr]; exact hK'
            | _ => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
          | nil => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
        | letIdx nm _ rhs =>
          cases ks with
          | cons k kRest =>
            cases k with
            | declScalar nm' dt' initOpt =>
              cases initOpt with
              | none => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
              | some rhs' =>
                simp only [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList, Bool.and_eq_true,
                  beq_iff_eq, Bool.not_eq_true'] at hChk
                rcases hChk with ⟨⟨⟨⟨hnm, hNotD⟩, hFr⟩, hRhs⟩, hRest⟩; subst hnm
                unfold evalAlgStmt at hS1
                cases hTk : st.budget.tickStep with
                | fault _ => rw [hTk] at hS1; cases hS1
                | ok b1 =>
                  rw [hTk] at hS1; dsimp only at hS1
                  cases hEr : evalAlgExprIdx M { st with budget := b1 } rhs with
                  | fault _ => simp [hEr] at hS1
                  | ok pr =>
                    simp only [hEr] at hS1; injection hS1 with hSt1; subst hSt1
                    have hkr := (checkAlgDirectExprFuel_sound M kir live 48 rhs rhs' _ _ (hTick b1 hTk) hRhs).2.2.2 pr.1 pr.2 hEr
                    have hR1 := algIdEnvRel_bindIdx M kir live { st with budget := b1 } { kst with budget := b1 } (hTick b1 hTk) nm pr.1 pr.2 hNotD hFr
                    rcases ihs (nm :: live) kRest _ st' _ hR1 hRest hEv with ⟨kst', hK', hObs⟩
                    refine ⟨kst', ?_, hObs⟩
                    unfold evalAlgKStmts evalAlgKStmt
                    rw [← hR.budget_eq, hTk]; dsimp only; rw [hkr]; exact hK'
            | _ => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
          | nil => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
        | letSlice _ _ _ => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
        | store tn isOut isAdd idxs rhs =>
          cases ks with
          | cons k kRest =>
            cases k with
            | storeGmem tn' off' rhs' dt' isAt' vw' own' =>
              simp only [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
              by_cases hH : tn = tn' ∧ isAdd = isAt' ∧ isOut = kir.isOutput tn
              · rcases hH with ⟨rfl, rfl, hOutEq⟩
                simp only [hOutEq, bne_self_eq_false, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at hChk
                cases hSh : kir.tensorShapeSyms tn with
                | none => simp [hSh] at hChk
                | some sh =>
                  simp only [hSh, Bool.and_eq_true] at hChk
                  rcases hChk with ⟨⟨hOffC, hRhsC⟩, hRest⟩
                  unfold evalAlgStmt at hS1
                  cases hTk : st.budget.tickStep with
                  | fault _ => simp [hTk] at hS1
                  | ok b1 =>
                    simp only [hTk] at hS1
                    cases hIx : evalAlgIdxList M { st with budget := b1 } idxs with
                    | fault _ => simp [hIx] at hS1
                    | ok px =>
                      simp only [hIx] at hS1
                      cases hEr : evalAlgExprF M { st with budget := px.2 } rhs with
                      | fault _ => simp [hEr] at hS1
                      | ok pv =>
                        simp only [hEr] at hS1
                        split at hS1
                        · cases hS1
                        · rename_i hFin
                          have hShSt : ({ st with budget := b1 } : AlgExecState V).tensorShape tn = sh.map st.dims.lookup := by
                            unfold AlgExecState.tensorShape; rw [hR.kir_shapes tn sh hSh]
                          rw [hShSt] at hS1
                          cases hOff : computeFlatOffset (sh.map st.dims.lookup) px.1 with
                          | none => simp [hOff] at hS1
                          | some off =>
                            simp only [hOff] at hS1
                            have hKOff := algDirectOffset_eval M kir (checkAlgDirectExprFuel kir 48) live { st with budget := b1 } { kst with budget := b1 }
                              (hWithB b1)
                              (fun e0 ke0 s0 ks0 v0 b0 hr0 hc0 he0 => (checkAlgDirectExprFuel_sound M kir live 48 e0 ke0 s0 ks0 hr0 hc0).2.2.2 v0 b0 he0)
                              sh idxs px.1 px.2 off off' hIx hOff hOffC
                            have hKRhs := (checkAlgDirectExprFuel_sound M kir live 48 rhs rhs' { st with budget := px.2 } { kst with budget := px.2 }
                              (hWithB px.2) hRhsC).1 pv.1 pv.2 hEr
                            have hNonNeg : ¬ (Int.ofNat off < 0) := ofNat_not_neg off
                            cases hIsOut : kir.isOutput tn with
                            | true =>
                              rw [hIsOut] at hOutEq; subst hOutEq
                              simp only [↓reduceIte] at hS1
                              have hOutSome := hR.out_match tn hIsOut
                              have hFinOut : ∀ (nv : V)
                                  (hNvEq : (if isAdd then
                                    match st.outputs.readAt tn off with
                                    | some oldV => M.binop BinOp.add oldV pv.1
                                    | none => none
                                  else some pv.1) = some nv)
                                  (hWrSt : (if (!M.isFinite nv) = true then ExecResult.fault FaultKind.domainFault
                                    else match st.outputs.writeAt tn off nv with
                                    | none => ExecResult.fault FaultKind.boundsFault
                                    | some mem' => ExecResult.ok { st with outputs := mem', budget := pv.2 }) = .ok st1),
                                  ∃ kst', evalAlgKStmts M kst (KStmt.storeGmem tn off' rhs' dt' isAdd vw' own' :: kRest) = .ok kst' ∧
                                    kst'.states = st'.states ∧ kst'.outputs = st'.outputs ∧ kst'.budget = st'.budget ∧
                                    st'.dims = st.dims ∧ st'.inputs = st.inputs ∧ st'.oracles = st.oracles ∧
                                    st'.tensorShapes = st.tensorShapes ∧
                                    kst'.dims = st'.dims ∧ kst'.inputs = st'.inputs ∧ kst'.oracles = st'.oracles ∧
                                    kst'.tensorShapes = st'.tensorShapes ∧
                                    (∀ t2, (st'.outputs.get? t2).isSome = (st.outputs.get? t2).isSome) := by
                                intro nv hNvEq hWrSt
                                split at hWrSt
                                · cases hWrSt
                                · rename_i hNvFin
                                  cases hWr : st.outputs.writeAt tn off nv with
                                  | none => rw [hWr] at hWrSt; cases hWrSt
                                  | some om' =>
                                    rw [hWr] at hWrSt; injection hWrSt with hSt1; subst hSt1
                                    have hWrSome := tensorMem_writeAt_isSome st.outputs om' tn off nv hWr
                                    have hR1 : AlgIdEnvRel M kir live { st with outputs := om', budget := pv.2 } { kst with outputs := om', budget := pv.2 } :=
                                      { dims_eq := hR.dims_eq, inputs_eq := hR.inputs_eq, states_eq := hR.states_eq,
                                        outputs_eq := rfl, oracles_eq := hR.oracles_eq, budget_eq := rfl,
                                        shapes_eq := hR.shapes_eq, kir_shapes := hR.kir_shapes,
                                        out_match := fun t2 ht2 => by rw [hWrSome t2]; exact hR.out_match t2 ht2,
                                        state_match := fun t2 ht2 => by
                                          have hN := hR.state_match t2 ht2
                                          have hS := hWrSome t2; rw [hN] at hS
                                          cases hG2 : om'.get? t2 <;> simp [hG2] at hS ⊢,
                                        envF_in_live := hR.envF_in_live, envI_in_live := hR.envI_in_live,
                                        envB_in_live := hR.envB_in_live, envX_in_live := hR.envX_in_live,
                                        envF_agree := hR.envF_agree, envI_agree := hR.envI_agree,
                                        envB_agree := hR.envB_agree, envIdx_agree := hR.envIdx_agree,
                                        dims_clean := hR.dims_clean, no_slices := hR.no_slices }
                                    rcases ihs live kRest _ st' _ hR1 hRest hEv with
                                      ⟨kst', hK', hs1, ho1, hb1, hd1, hi1, hor1, hsh1, hkd1, hki1, hkor1, hksh1, hOutDom⟩
                                    refine ⟨kst', ?_, hs1, ho1, hb1, hd1, hi1, hor1, hsh1, hkd1, hki1, hkor1, hksh1,
                                      fun t2 => (hOutDom t2).trans (hWrSome t2)⟩
                                    unfold evalAlgKStmts evalAlgKStmt
                                    rw [← hR.budget_eq, hTk]; dsimp only
                                    rw [hKOff]; dsimp only; rw [hKRhs, ← hR.outputs_eq]
                                    simp only [hNonNeg, Bool.false_eq_true, ↓reduceIte, hFin, toNat_ofNat, hOutSome]
                                    cases isAdd with
                                    | false =>
                                      simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hNvEq ⊢
                                      subst hNvEq; simp only [hNvFin, Bool.false_eq_true, ↓reduceIte, hWr]; exact hK'
                                    | true =>
                                      simp only [↓reduceIte] at hNvEq ⊢
                                      cases hRd0 : st.outputs.readAt tn off with
                                      | none => rw [hRd0] at hNvEq; cases hNvEq
                                      | some ov0 =>
                                        rw [hRd0] at hNvEq
                                        have hAddEq : M.binop BinOp.add ov0 pv.1 = some nv := hNvEq
                                        simp [hAddEq, hNvFin, hWr, hK']
                              cases isAdd with
                              | false =>
                                simp only [Bool.false_eq_true, ↓reduceIte] at hS1
                                exact hFinOut pv.1 (by simp) hS1
                              | true =>
                                simp only [↓reduceIte] at hS1
                                cases hRd : st.outputs.readAt tn off with
                                | none => simp [hRd] at hS1
                                | some oldV =>
                                  simp only [hRd] at hS1
                                  cases hAdd : M.binop BinOp.add oldV pv.1 with
                                  | none => simp [hAdd] at hS1
                                  | some nv =>
                                    simp only [hAdd] at hS1
                                    exact hFinOut nv (by simp [hRd, hAdd]) hS1
                            | false =>
                              rw [hIsOut] at hOutEq; subst hOutEq
                              simp only [Bool.false_eq_true, ↓reduceIte] at hS1
                              have hOutNone := hR.state_match tn hIsOut
                              have hFinSt : ∀ (nv : V)
                                  (hNvEq : (if isAdd then
                                    match st.states.readAt tn off with
                                    | some oldV => M.binop BinOp.add oldV pv.1
                                    | none => none
                                  else some pv.1) = some nv)
                                  (hWrSt : (if (!M.isFinite nv) = true then ExecResult.fault FaultKind.domainFault
                                    else match st.states.writeAt tn off nv with
                                    | none => ExecResult.fault FaultKind.boundsFault
                                    | some mem' => ExecResult.ok { st with states := mem', budget := pv.2 }) = .ok st1),
                                  ∃ kst', evalAlgKStmts M kst (KStmt.storeGmem tn off' rhs' dt' isAdd vw' own' :: kRest) = .ok kst' ∧
                                    kst'.states = st'.states ∧ kst'.outputs = st'.outputs ∧ kst'.budget = st'.budget ∧
                                    st'.dims = st.dims ∧ st'.inputs = st.inputs ∧ st'.oracles = st.oracles ∧
                                    st'.tensorShapes = st.tensorShapes ∧
                                    kst'.dims = st'.dims ∧ kst'.inputs = st'.inputs ∧ kst'.oracles = st'.oracles ∧
                                    kst'.tensorShapes = st'.tensorShapes ∧
                                    (∀ t2, (st'.outputs.get? t2).isSome = (st.outputs.get? t2).isSome) := by
                                intro nv hNvEq hWrSt
                                split at hWrSt
                                · cases hWrSt
                                · rename_i hNvFin
                                  cases hWr : st.states.writeAt tn off nv with
                                  | none => rw [hWr] at hWrSt; cases hWrSt
                                  | some sm' =>
                                    rw [hWr] at hWrSt; injection hWrSt with hSt1; subst hSt1
                                    have hR1 : AlgIdEnvRel M kir live { st with states := sm', budget := pv.2 } { kst with states := sm', budget := pv.2 } :=
                                      { dims_eq := hR.dims_eq, inputs_eq := hR.inputs_eq, states_eq := rfl,
                                        outputs_eq := hR.outputs_eq, oracles_eq := hR.oracles_eq, budget_eq := rfl,
                                        shapes_eq := hR.shapes_eq, kir_shapes := hR.kir_shapes,
                                        out_match := hR.out_match, state_match := hR.state_match,
                                        envF_in_live := hR.envF_in_live, envI_in_live := hR.envI_in_live,
                                        envB_in_live := hR.envB_in_live, envX_in_live := hR.envX_in_live,
                                        envF_agree := hR.envF_agree, envI_agree := hR.envI_agree,
                                        envB_agree := hR.envB_agree, envIdx_agree := hR.envIdx_agree,
                                        dims_clean := hR.dims_clean, no_slices := hR.no_slices }
                                    rcases ihs live kRest _ st' _ hR1 hRest hEv with ⟨kst', hK', hObs⟩
                                    refine ⟨kst', ?_, hObs⟩
                                    unfold evalAlgKStmts evalAlgKStmt
                                    rw [← hR.budget_eq, hTk]; dsimp only
                                    rw [hKOff]; dsimp only; rw [hKRhs, ← hR.outputs_eq, ← hR.states_eq]
                                    simp only [hNonNeg, Bool.false_eq_true, ↓reduceIte, hFin, toNat_ofNat,
                                      hOutNone, Option.isSome_none]
                                    cases isAdd with
                                    | false =>
                                      simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hNvEq ⊢
                                      subst hNvEq; simp only [hNvFin, Bool.false_eq_true, ↓reduceIte, hWr, hR.outputs_eq]; exact hK'
                                    | true =>
                                      simp only [↓reduceIte] at hNvEq ⊢
                                      cases hRd0 : st.states.readAt tn off with
                                      | none => rw [hRd0] at hNvEq; cases hNvEq
                                      | some ov0 =>
                                        rw [hRd0] at hNvEq
                                        have hAddEq : M.binop BinOp.add ov0 pv.1 = some nv := hNvEq
                                        simp [hAddEq, hNvFin, hWr, hR.outputs_eq, hK']
                              cases isAdd with
                              | false =>
                                simp only [Bool.false_eq_true, ↓reduceIte] at hS1
                                exact hFinSt pv.1 (by simp) hS1
                              | true =>
                                simp only [↓reduceIte] at hS1
                                cases hRd : st.states.readAt tn off with
                                | none => simp [hRd] at hS1
                                | some oldV =>
                                  simp only [hRd] at hS1
                                  cases hAdd : M.binop BinOp.add oldV pv.1 with
                                  | none => simp [hAdd] at hS1
                                  | some nv =>
                                    simp only [hAdd] at hS1
                                    exact hFinSt nv (by simp [hRd, hAdd]) hS1
              · have hOr : (tn != tn' || isAdd != isAt' || isOut != kir.isOutput tn) = true := by
                  by_cases h1 : tn = tn'
                  · by_cases h2 : isAdd = isAt'
                    · have h3 : isOut ≠ kir.isOutput tn := fun h => hH ⟨h1, h2, h⟩
                      simp [bne_iff_ne.mpr h3]
                    · simp [bne_iff_ne.mpr h2]
                  · simp [bne_iff_ne.mpr h1]
                simp [hOr] at hChk
            | _ => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
          | nil => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
        | ifStmt c tb eb =>
          cases ks with
          | cons k kRest =>
            cases k with
            | ifStmt c' _ tb' eb' =>
              simp only [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList, Bool.and_eq_true] at hChk
              rcases hChk with ⟨⟨⟨hC, hTb⟩, hEb⟩, hRest⟩
              unfold evalAlgStmt at hS1
              cases hTk : st.budget.tickStep with
              | fault _ => simp [hTk] at hS1
              | ok b1 =>
                simp only [hTk] at hS1
                cases hEc : evalAlgExprB M { st with budget := b1 } c with
                | fault _ => simp [hEc] at hS1
                | ok pc =>
                  simp only [hEc] at hS1
                  have hkc := (checkAlgDirectExprFuel_sound M kir live 48 c c' _ _ (hTick b1 hTk) hC).2.2.1 pc.1 pc.2 hEc
                  have hBr : ∀ (sBr : List AlgStmt) (kBr : List KStmt),
                      checkAlgDirectStmtsDepth kir d live sBr kBr = true →
                      (match evalAlgStmts M { st with budget := pc.2 } sBr with
                       | ExecResult.fault k => ExecResult.fault k
                       | ExecResult.ok st2 => ExecResult.ok { st2 with envF := st.envF, envI := st.envI, envB := st.envB, envIdx := st.envIdx, envSlice := st.envSlice }) = ExecResult.ok st1 →
                      ∃ kst2, evalAlgKStmts M { kst with budget := pc.2 } kBr = .ok kst2 ∧
                        AlgIdEnvRel M kir live st1 { kst2 with env := kst.env } ∧
                        st1.dims = st.dims ∧ st1.inputs = st.inputs ∧ st1.oracles = st.oracles ∧
                        st1.tensorShapes = st.tensorShapes ∧
                        (∀ tn, (st1.outputs.get? tn).isSome = (st.outputs.get? tn).isSome) := by
                    intro sBr kBr hBrChk hBrEv
                    cases hEvalBr : evalAlgStmts M { st with budget := pc.2 } sBr with
                    | fault _ => simp [hEvalBr] at hBrEv
                    | ok st2 =>
                      simp only [hEvalBr] at hBrEv; injection hBrEv with hEq1; subst hEq1
                      rcases ihd live sBr kBr { st with budget := pc.2 } st2 { kst with budget := pc.2 }
                        (hWithB pc.2) hBrChk hEvalBr with
                        ⟨kst2, hK2, hs2, ho2, hb2, hd2, hi2, hor2, hsh2, hkd2, hki2, hkor2, hksh2, hOutDom2⟩
                      refine ⟨kst2, hK2, ?_, hd2, hi2, hor2, hsh2, hOutDom2⟩
                      exact {
                        dims_eq := hkd2.symm, inputs_eq := hki2.symm, states_eq := hs2.symm,
                        outputs_eq := ho2.symm, oracles_eq := hkor2.symm, budget_eq := hb2.symm,
                        shapes_eq := hksh2.symm,
                        kir_shapes := fun tn sh hsh => by rw [hsh2]; exact hR.kir_shapes tn sh hsh,
                        out_match := fun tn htn => by rw [hOutDom2 tn]; exact hR.out_match tn htn,
                        state_match := fun tn htn => by
                          have hN := hR.state_match tn htn
                          have hS := hOutDom2 tn; rw [hN] at hS
                          cases hG : st2.outputs.get? tn <;> simp [hG] at hS ⊢,
                        envF_in_live := hR.envF_in_live, envI_in_live := hR.envI_in_live,
                        envB_in_live := hR.envB_in_live, envX_in_live := hR.envX_in_live,
                        envF_agree := hR.envF_agree, envI_agree := hR.envI_agree,
                        envB_agree := hR.envB_agree, envIdx_agree := hR.envIdx_agree,
                        dims_clean := hR.dims_clean, no_slices := hR.no_slices }
                  cases hpc : pc.1 with
                  | true =>
                    simp only [hpc, ↓reduceIte] at hS1
                    rcases hBr tb tb' hTb hS1 with ⟨kst2, hK2, hR1, hd1, hi1, hor1, hsh1, hOut1⟩
                    rcases ihs live kRest st1 st' { kst2 with env := kst.env } hR1 hRest hEv with
                      ⟨kst', hK', hs', ho', hb', hd', hi', hor', hsh', hkd', hki', hkor', hksh', hOut'⟩
                    refine ⟨kst', ?_, hs', ho', hb', hd'.trans hd1, hi'.trans hi1, hor'.trans hor1, hsh'.trans hsh1,
                      hkd', hki', hkor', hksh', fun t2 => (hOut' t2).trans (hOut1 t2)⟩
                    unfold evalAlgKStmts evalAlgKStmt
                    rw [← hR.budget_eq, hTk]; dsimp only
                    rw [hkc]; simp only [hpc, ↓reduceIte, hK2]; exact hK'
                  | false =>
                    simp only [hpc, Bool.false_eq_true, ↓reduceIte] at hS1
                    rcases hBr eb eb' hEb hS1 with ⟨kst2, hK2, hR1, hd1, hi1, hor1, hsh1, hOut1⟩
                    rcases ihs live kRest st1 st' { kst2 with env := kst.env } hR1 hRest hEv with
                      ⟨kst', hK', hs', ho', hb', hd', hi', hor', hsh', hkd', hki', hkor', hksh', hOut'⟩
                    refine ⟨kst', ?_, hs', ho', hb', hd'.trans hd1, hi'.trans hi1, hor'.trans hor1, hsh'.trans hsh1,
                      hkd', hki', hkor', hksh', fun t2 => (hOut' t2).trans (hOut1 t2)⟩
                    unfold evalAlgKStmts evalAlgKStmt
                    rw [← hR.budget_eq, hTk]; dsimp only
                    rw [hkc]; simp only [hpc, Bool.false_eq_true, ↓reduceIte, hK2]; exact hK'
            | _ => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
          | nil => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
        | forLoop iv idxOpt bsym body =>
          cases ks with
          | cons k kRest =>
            cases k with
            | loop iv' startE endE stepE body' ur omp fm fc dc =>
              cases startE <;> try (simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk; done)
              cases stepE <;> try (simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk; done)
              rename_i s0 stp0
              by_cases hS0 : s0 = 0 ∧ stp0 = 1
              · rcases hS0 with ⟨rfl, rfl⟩
                unfold checkAlgDirectStmtsDepth checkAlgDirectStmtsList at hChk
                simp only [Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at hChk
                rcases hChk with ⟨⟨⟨⟨⟨⟨hiv, hNotD⟩, hFr⟩, hIdxM⟩, hEnd⟩, hBody⟩, hRest⟩; subst hiv
                unfold evalAlgStmt at hS1
                cases hTk : st.budget.tickStep with
                | fault _ => rw [hTk] at hS1; cases hS1
                | ok b1 =>
                  rw [hTk] at hS1; dsimp only at hS1
                  have hEndEv := checkDirectDim_algEval M kir live { st with budget := b1 } { kst with budget := b1 } (hWithB b1) bsym endE hEnd
                  have hForSim : ∀ (rem i : Nat) (s0 s1 : AlgExecState V) (ks0 : AlgKIRState V),
                      AlgIdEnvRel M kir live s0 ks0 →
                      evalAlgForIter M s0 iv idxOpt body i rem = .ok s1 →
                      ∃ ks1, evalAlgKForIter M ks0 iv body' (Int.ofNat i) 1 rem = .ok ks1 ∧
                        AlgIdEnvRel M kir live s1 ks1 ∧
                        s1.dims = s0.dims ∧ s1.inputs = s0.inputs ∧ s1.oracles = s0.oracles ∧
                        s1.tensorShapes = s0.tensorShapes ∧
                        (∀ tn, (s1.outputs.get? tn).isSome = (s0.outputs.get? tn).isSome) := by
                    intro rem
                    induction rem with
                    | zero =>
                      intro i s0 s1 ks0 hR0 hF
                      unfold evalAlgForIter at hF; injection hF with hEq; subst hEq
                      exact ⟨ks0, by unfold evalAlgKForIter; rfl, hR0, rfl, rfl, rfl, rfl, fun _ => rfl⟩
                    | succ r ihr =>
                      intro i s0 s1 ks0 hR0 hF
                      unfold evalAlgForIter at hF
                      cases hTkI : s0.budget.tickStep with
                      | fault _ => simp [hTkI] at hF
                      | ok bi =>
                        rw [hTkI] at hF; dsimp only at hF
                        split at hF
                        · cases hF
                        · rename_i sAfter hBodyEv
                          have hBodyRes : ∃ ksA, evalAlgKStmts M
                              { ks0 with env := (iv, .vI (Int.ofNat i)) :: ks0.env, budget := bi } body' = .ok ksA ∧
                              ksA.states = sAfter.states ∧ ksA.outputs = sAfter.outputs ∧ ksA.budget = sAfter.budget ∧
                              sAfter.dims = s0.dims ∧ sAfter.inputs = s0.inputs ∧ sAfter.oracles = s0.oracles ∧
                              sAfter.tensorShapes = s0.tensorShapes ∧
                              ksA.dims = sAfter.dims ∧ ksA.inputs = sAfter.inputs ∧ ksA.oracles = sAfter.oracles ∧
                              ksA.tensorShapes = sAfter.tensorShapes ∧
                              (∀ tn, (sAfter.outputs.get? tn).isSome = (s0.outputs.get? tn).isSome) := by
                            cases idxOpt with
                            | none =>
                              exact ihd (iv :: live) body body'
                                { s0 with envI := (iv, Int.ofNat i) :: s0.envI, budget := bi } sAfter _
                                (algIdEnvRel_bindLoop M kir live s0 ks0 hR0 iv none i bi hNotD hFr rfl) hBody hBodyEv
                            | some xn =>
                              exact ihd (iv :: live) body body'
                                { s0 with envI := (iv, Int.ofNat i) :: s0.envI, envIdx := (xn, i) :: s0.envIdx, budget := bi } sAfter _
                                (algIdEnvRel_bindLoop M kir live s0 ks0 hR0 iv (some xn) i bi hNotD hFr hIdxM) hBody hBodyEv
                          rcases hBodyRes with
                            ⟨ksA, hKsA, hsA, hoA, hbA, hdA, hiA, horA, hshA, hkdA, hkiA, hkorA, hkshA, hOutA⟩
                          have hRNext : AlgIdEnvRel M kir live
                              { sAfter with envF := s0.envF, envI := s0.envI, envB := s0.envB, envIdx := s0.envIdx, envSlice := s0.envSlice }
                              { ksA with env := ks0.env } :=
                            { dims_eq := hkdA.symm, inputs_eq := hkiA.symm, states_eq := hsA.symm,
                              outputs_eq := hoA.symm, oracles_eq := hkorA.symm, budget_eq := hbA.symm,
                              shapes_eq := hkshA.symm,
                              kir_shapes := fun tn sh hsh => by rw [hshA]; exact hR0.kir_shapes tn sh hsh,
                              out_match := fun tn htn => by rw [hOutA tn]; exact hR0.out_match tn htn,
                              state_match := fun tn htn => by
                                have hN := hR0.state_match tn htn
                                have hS := hOutA tn; rw [hN] at hS
                                cases hG : sAfter.outputs.get? tn <;> simp [hG] at hS ⊢,
                              envF_in_live := hR0.envF_in_live, envI_in_live := hR0.envI_in_live,
                              envB_in_live := hR0.envB_in_live, envX_in_live := hR0.envX_in_live,
                              envF_agree := hR0.envF_agree, envI_agree := hR0.envI_agree,
                              envB_agree := hR0.envB_agree, envIdx_agree := hR0.envIdx_agree,
                              dims_clean := hR0.dims_clean, no_slices := hR0.no_slices }
                          rcases ihr (i + 1) _ s1 { ksA with env := ks0.env } hRNext hF with
                            ⟨ks1, hKs1, hR1, hd1, hi1, hor1, hsh1, hOut1⟩
                          refine ⟨ks1, ?_, hR1, hd1.trans hdA, hi1.trans hiA, hor1.trans horA, hsh1.trans hshA,
                            fun t2 => (hOut1 t2).trans (hOutA t2)⟩
                          unfold evalAlgKForIter
                          rw [← hR0.budget_eq, hTkI]; dsimp only
                          rw [hKsA]; dsimp only
                          have hStep : Int.ofNat i + 1 = Int.ofNat (i + 1) := rfl
                          rw [hStep]; exact hKs1
                  rcases hForSim (st.dims.lookup bsym) 0 { st with budget := b1 } st1 { kst with budget := b1 }
                    (hTick b1 hTk) hS1 with ⟨kst1, hK1, hR1, hd1, hi1, hor1, hsh1, hOut1⟩
                  rcases ihs live kRest st1 st' kst1 hR1 hRest hEv with
                    ⟨kst', hK', hs', ho', hb', hd', hi', hor', hsh', hkd', hki', hkor', hksh', hOut'⟩
                  refine ⟨kst', ?_, hs', ho', hb', hd'.trans hd1, hi'.trans hi1, hor'.trans hor1, hsh'.trans hsh1,
                    hkd', hki', hkor', hksh', fun t2 => (hOut' t2).trans (hOut1 t2)⟩
                  unfold evalAlgKStmts evalAlgKStmt
                  rw [← hR.budget_eq, hTk]; dsimp only
                  simp only [evalAlgKExpr, hEndEv, loopTripCount_unit]
                  rw [show (0 : Int) = Int.ofNat 0 from rfl, hK1]
                  exact hK'
              · have hFalse : checkAlgDirectStmtsDepth kir (d + 1) live
                    (AlgStmt.forLoop iv idxOpt bsym body :: sRest)
                    (KStmt.loop iv' (KExpr.litI s0) endE (KExpr.litI stp0) body' ur omp fm fc dc :: kRest) = false := by
                  cases s0 with
                  | ofNat n0 =>
                    cases n0 with
                    | zero =>
                      cases stp0 with
                      | ofNat m0 =>
                        cases m0 with
                        | zero => rfl
                        | succ m1 =>
                          cases m1 with
                          | zero => exact absurd ⟨rfl, rfl⟩ hS0
                          | succ _ => rfl
                      | negSucc _ => rfl
                    | succ _ => rfl
                  | negSucc _ => rfl
                rw [hFalse] at hChk; cases hChk
            | _ => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk
          | nil => simp [checkAlgDirectStmtsDepth, checkAlgDirectStmtsList] at hChk

/-- **Master Algorithmic KernelIR Operational Soundness Theorem**:
    Every accepted algorithmic `KProgram` produces IDENTICAL state tensors, output tensors,
    and unified step/oracle budgets when executed via `evalAlgKStmts` as `evalAlgStmts`! -/
theorem validateAlgDirectKIR_exec_sound
    (src : SrcAlgProg) (kir : KProgram)
    (hValid : validateAlgDirectKIR src kir = true) :
    ∀ (V : Type) (M : ArithModel V) (st st' : AlgExecState V) (kst : AlgKIRState V),
      AlgIdEnvRel M kir (algInitLiveNames src) st kst →
      evalAlgStmts M st src.body = .ok st' →
      ∃ kst', evalAlgKStmts M kst kir.body = .ok kst' ∧
        kst'.states = st'.states ∧ kst'.outputs = st'.outputs ∧ kst'.budget = st'.budget := by
  unfold validateAlgDirectKIR at hValid
  simp only [Bool.and_eq_true] at hValid
  intro V M st st' kst hR hEv
  rcases checkAlgDirectStmts_sound M kir 32 (algInitLiveNames src) src.body kir.body st st' kst hR hValid.2 hEv with
    ⟨kst', hK', hs, ho, hb, _⟩
  exact ⟨kst', hK', hs, ho, hb⟩

end Bean.Verified
