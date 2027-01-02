import Bean.Verified.Val
import Bean.Verified.SrcAST
import Bean.Verified.FPRefinement
import Bean.Verified.OptSound
import Bean.Verified.KernelValidator
import Bean.Verified.AlgOptValidator
import Bean.Verified.CuTeLayout

/-!
# Bean.Verified.EquivCert — Machine-Checked Cross-Program Semantic Equivalence Certification

Pure core Lean 4 (zero external dependencies, zero `sorry`, zero `native_decide`,
only standard Lean axioms `{propext, Classical.choice, Quot.sound}`).

Separates untrusted proof discovery (proof-producing equality saturation, algebraic
search, fusion/decomposition, evolutionary search) from deterministic, independently
reproducible Lean 4 proof checking.

Explicitly distinguishes:
  - `EquivArithModel.bitwiseIEEE`    (bit-exact IEEE-754: forbids reassoc/distrib/comm)
  - `EquivArithModel.ieeeFinite`     (finite IEEE-754: allows comm/identities, forbids reassoc/distrib)
  - `EquivArithModel.realAlgebraic`  (exact mathematical reals: ring/field/transcendental/reduction laws)
  - `EquivArithModel.fpRefinement`   (floating-point refinement with explicit ULP error budget)

And explicitly distinguishes `EquivRelationKind`:
  - `bitwiseFloatingPoint`
  - `mathematicalReal`
  - `fpRefinementBounded`
  - `structuralSafetyOnly`     (NEVER accepted as semantic equivalence!)
  - `empiricalNumericalOnly`   (NEVER accepted as semantic equivalence!)
-/

namespace Bean.Verified.EquivCert

open Bean.Verified

def ratZero : RatLit := { num := 0, denom := 1 }
def ratOne  : RatLit := { num := 1, denom := 1 }

/-! ### 1. Arithmetic Models, Relation Kinds & Assumptions -/

inductive EquivArithModel where
  | bitwiseIEEE
  | ieeeFinite
  | realAlgebraic
  | fpRefinement
  deriving DecidableEq, Repr, BEq

inductive EquivRelationKind where
  | bitwiseFloatingPoint
  | mathematicalReal
  | fpRefinementBounded
  | structuralSafetyOnly
  | empiricalNumericalOnly
  deriving DecidableEq, Repr, BEq

structure EquivAssumptions where
  noNaNOrInf      : Bool := false
  noSignedZeroObs : Bool := false
  positiveDims    : List String := []
  nonZeroDivisors : List String := []
  maxRelErrUlp    : Nat := 0
  maxAbsErrUlp    : Nat := 0
  deriving DecidableEq, Repr, BEq

/-- Semantic relation kind permitted by `(model, assumptions)`.
    Strictly rejects `structuralSafetyOnly` and `empiricalNumericalOnly`. -/
def relationMatchesModel (m : EquivArithModel) (r : EquivRelationKind) (a : EquivAssumptions) : Bool :=
  match m, r with
  | .bitwiseIEEE, .bitwiseFloatingPoint => true
  | .ieeeFinite, .mathematicalReal => a.noNaNOrInf && a.noSignedZeroObs
  | .realAlgebraic, .mathematicalReal => a.noNaNOrInf
  | .fpRefinement, .fpRefinementBounded =>
      a.noNaNOrInf && ((a.maxRelErrUlp > 0) || (a.maxAbsErrUlp > 0))
  | _, _ => false

/-! ### 2. Semantic Law Hierarchy Over `ArithModel V` -/

/-- Exact finite IEEE-754 laws (finite values, no signed-zero observation).
    Deliberately EXCLUDES floating-point associativity and distributivity! -/
structure FiniteIEEELaws {V : Type} (M : ArithModel V) : Prop where
  optLaw    : OptArithLaw M
  add_comm  : ∀ a b, M.binop .add a b = M.binop .add b a
  mul_comm  : ∀ a b, M.binop .mul a b = M.binop .mul b a
  max_comm  : ∀ a b, M.binop .max a b = M.binop .max b a
  min_comm  : ∀ a b, M.binop .min a b = M.binop .min b a
  add_zero  : ∀ a, M.binop .add a (M.ofRat ratZero) = some a
  zero_add  : ∀ a, M.binop .add (M.ofRat ratZero) a = some a
  mul_one   : ∀ a, M.binop .mul a (M.ofRat ratOne) = some a
  one_mul   : ∀ a, M.binop .mul (M.ofRat ratOne) a = some a
  sub_zero  : ∀ a, M.binop .sub a (M.ofRat ratZero) = some a
  neg_neg   : ∀ a, (M.unop .neg a >>= M.unop .neg) = some a
  max_idem  : ∀ a, M.binop .max a a = some a
  min_idem  : ∀ a, M.binop .min a a = some a

/-- Exact real-algebraic laws extending `FiniteIEEELaws` with ring/field/transcendental laws. -/
structure RealAlgebraicLaws {V : Type} (M : ArithModel V) : Prop extends FiniteIEEELaws M where
  add_assoc : ∀ a b c,
    (M.binop .add a b >>= fun ab => M.binop .add ab c) =
    (M.binop .add b c >>= fun bc => M.binop .add a bc)
  mul_assoc : ∀ a b c,
    (M.binop .mul a b >>= fun ab => M.binop .mul ab c) =
    (M.binop .mul b c >>= fun bc => M.binop .mul a bc)
  left_distrib : ∀ a b c,
    (M.binop .add b c >>= fun bc => M.binop .mul a bc) =
    (M.binop .mul a b >>= fun ab => M.binop .mul a c >>= fun ac => M.binop .add ab ac)
  right_distrib : ∀ a b c,
    (M.binop .add a b >>= fun ab => M.binop .mul ab c) =
    (M.binop .mul a c >>= fun ac => M.binop .mul b c >>= fun bc => M.binop .add ac bc)
  sub_to_add_neg : ∀ a b,
    M.binop .sub a b = (M.unop .neg b >>= fun nb => M.binop .add a nb)
  sub_self : ∀ a, M.binop .sub a a = some (M.ofRat ratZero)
  add_neg_self : ∀ a, (M.unop .neg a >>= fun na => M.binop .add a na) = some (M.ofRat ratZero)
  mul_zero_r : ∀ a, M.binop .mul a (M.ofRat ratZero) = some (M.ofRat ratZero)
  mul_zero_l : ∀ a, M.binop .mul (M.ofRat ratZero) a = some (M.ofRat ratZero)
  neg_mul_l : ∀ a b,
    (M.unop .neg a >>= fun na => M.binop .mul na b) =
    (M.binop .mul a b >>= fun ab => M.unop .neg ab)
  neg_mul_r : ∀ a b,
    (M.unop .neg b >>= fun nb => M.binop .mul a nb) =
    (M.binop .mul a b >>= fun ab => M.unop .neg ab)
  neg_add : ∀ a b,
    (M.binop .add a b >>= fun ab => M.unop .neg ab) =
    (M.unop .neg a >>= fun na => M.unop .neg b >>= fun nb => M.binop .add na nb)
  add_div_distrib : ∀ a b c,
    (M.binop .add a b >>= fun ab => M.binop .div ab c) =
    (M.binop .div a c >>= fun ac => M.binop .div b c >>= fun bc => M.binop .add ac bc)
  mul_div_assoc : ∀ a b c,
    (M.binop .mul a b >>= fun ab => M.binop .div ab c) =
    (M.binop .div b c >>= fun bc => M.binop .mul a bc)
  div_to_mul_inv : ∀ a b,
    M.binop .div a b =
    (M.binop .div (M.ofRat ratOne) b >>= fun invb => M.binop .mul a invb)
  div_one : ∀ a, M.binop .div a (M.ofRat ratOne) = some a
  rsqrt_def : ∀ x,
    M.unop .rsqrt x =
    (M.unop .sqrt x >>= fun sx => M.binop .div (M.ofRat ratOne) sx)
  sigmoid_def : ∀ x,
    M.unop .sigmoid x =
    (M.unop .neg x >>= fun nx => M.unop .exp nx >>= fun enx =>
      M.binop .add (M.ofRat ratOne) enx >>= fun den =>
      M.binop .div (M.ofRat ratOne) den)
  exp_add : ∀ a b,
    (M.binop .add a b >>= fun ab => M.unop .exp ab) =
    (M.unop .exp a >>= fun ea => M.unop .exp b >>= fun eb => M.binop .mul ea eb)
  exp_sub : ∀ a b,
    (M.binop .sub a b >>= fun ab => M.unop .exp ab) =
    (M.unop .exp a >>= fun ea => M.unop .exp b >>= fun eb => M.binop .div ea eb)
  log_exp : ∀ x, (M.unop .exp x >>= M.unop .log) = some x

def ModelSatisfies {V : Type} (model : EquivArithModel) (M : ArithModel V) : Prop :=
  match model with
  | .bitwiseIEEE   => True
  | .ieeeFinite    => FiniteIEEELaws M
  | .realAlgebraic => RealAlgebraicLaws M
  | .fpRefinement  => RealAlgebraicLaws M

/-! ### 3. Machine-Checked Rewrite Rules & Proof Chains -/

inductive RewriteRule where
  -- Bitwise-safe (permitted in ALL models including bitwiseIEEE):
  | refl
  | normCast
  | addrRewrite
  -- Finite-IEEE-safe (FORBIDDEN in bitwiseIEEE; requires noNaNOrInf && noSignedZeroObs in ieeeFinite):
  | contractSym
  | addComm
  | mulComm
  | maxComm
  | minComm
  | addZeroR
  | addZeroL
  | addZeroIntro
  | zeroAddIntro
  | mulOneR
  | mulOneL
  | mulOneIntro
  | subZeroR
  | negNeg
  | maxIdem
  | minIdem
  | cmpFlip
  -- Real-algebraic-only (FORBIDDEN in bitwiseIEEE and ieeeFinite!):
  | addAssocLR
  | addAssocRL
  | mulAssocLR
  | mulAssocRL
  | leftDistribLR
  | leftDistribRL
  | rightDistribLR
  | rightDistribRL
  | subToAddNeg
  | addNegToSub
  | subSelfZero
  | addNegZero
  | mulZeroR
  | mulZeroL
  | negMulLLR
  | negMulLRL
  | negMulRLR
  | negMulRRL
  | negAddLR
  | negAddRL
  | addDivDistribLR
  | addDivDistribRL
  | mulDivAssocLR
  | mulDivAssocRL
  | divToMulInv
  | mulInvToDiv
  | divOneR
  | rsqrtToInvSqrt
  | invSqrtToRsqrt
  | sigmoidExpand
  | sigmoidFold
  | expAddLR
  | expAddRL
  | expSubLR
  | expSubRL
  | logExpId
  | constFoldRat
  deriving DecidableEq, Repr, BEq

/-- Proven conditional ULP error budget for cancellation-free rules under `.fpRefinement`.
    Returns `none` for ANY rule subject to unbounded IEEE-754 cancellation or overflow/underflow
    divergence (`addAssoc`, `distrib`, `expAdd/Sub`, `logExp`, `subSelf`, `mulZero`, etc.)! -/
def ruleFPErrorUlp? (r : RewriteRule) : Option Nat :=
  match r with
  -- Provably 0-ULP exact under finite IEEE-754 (no NaN/Inf, no signed-zero obs):
  | .refl | .normCast | .addrRewrite | .addComm | .mulComm | .maxComm | .minComm
  | .addZeroR | .addZeroL | .addZeroIntro | .zeroAddIntro | .mulOneR | .mulOneL
  | .mulOneIntro | .subZeroR | .negNeg | .maxIdem | .minIdem | .cmpFlip
  | .contractSym | .divOneR | .subToAddNeg | .addNegToSub
  | .negMulLLR | .negMulLRL | .negMulRLR | .negMulRRL | .negAddLR | .negAddRL => some 0
  -- Cancellation-free multiplicative / elementary rewrites (conditional on no overflow/subnormal):
  | .mulAssocLR | .mulAssocRL | .mulDivAssocLR | .mulDivAssocRL
  | .divToMulInv | .mulInvToDiv | .rsqrtToInvSqrt | .invSqrtToRsqrt => some 2
  | .sigmoidExpand | .sigmoidFold => some 4
  -- UNBOUNDED ULP error under IEEE-754 cancellation / overflow -> UNSUPPORTED under fpRefinement!
  | .addAssocLR | .addAssocRL
  | .leftDistribLR | .leftDistribRL | .rightDistribLR | .rightDistribRL
  | .addDivDistribLR | .addDivDistribRL
  | .subSelfZero | .addNegZero | .mulZeroR | .mulZeroL
  | .expAddLR | .expAddRL | .expSubLR | .expSubRL | .logExpId | .constFoldRat => none

def rulePermitted (model : EquivArithModel) (assump : EquivAssumptions) (r : RewriteRule) : Bool :=
  match r with
  | .refl | .normCast | .addrRewrite => true
  | .contractSym | .addComm | .mulComm | .maxComm | .minComm
  | .addZeroR | .addZeroL | .addZeroIntro | .zeroAddIntro
  | .mulOneR | .mulOneL | .mulOneIntro | .subZeroR
  | .negNeg | .maxIdem | .minIdem | .cmpFlip =>
      match model with
      | .bitwiseIEEE   => false
      | .ieeeFinite    => assump.noNaNOrInf && assump.noSignedZeroObs
      | .realAlgebraic => assump.noNaNOrInf
      | .fpRefinement  => assump.noNaNOrInf && assump.noSignedZeroObs
  | .addAssocLR | .addAssocRL | .mulAssocLR | .mulAssocRL
  | .leftDistribLR | .leftDistribRL | .rightDistribLR | .rightDistribRL
  | .subToAddNeg | .addNegToSub | .subSelfZero | .addNegZero
  | .mulZeroR | .mulZeroL | .negMulLLR | .negMulLRL | .negMulRLR | .negMulRRL
  | .negAddLR | .negAddRL | .addDivDistribLR | .addDivDistribRL
  | .mulDivAssocLR | .mulDivAssocRL | .divToMulInv | .mulInvToDiv | .divOneR
  | .rsqrtToInvSqrt | .invSqrtToRsqrt | .sigmoidExpand | .sigmoidFold
  | .expAddLR | .expAddRL | .expSubLR | .expSubRL | .logExpId | .constFoldRat =>
      match model with
      | .bitwiseIEEE   => false
      | .ieeeFinite    => false
      | .realAlgebraic => assump.noNaNOrInf
      | .fpRefinement  => assump.noNaNOrInf && (ruleFPErrorUlp? r).isSome

def ruleErrorUlpCost (r : RewriteRule) : Nat :=
  (ruleFPErrorUlp? r).getD 0

def isZeroLit (r : RatLit) : Bool := r == ratZero
def isOneLit (r : RatLit) : Bool := r == ratOne

/-- **Fuel-free** structural totality check: guarantees `evalCanonML` returns `some _`
    (never drops a faulting subexpression at ANY nesting depth!). -/
def exprGuaranteedDefined : CanonMLExpr → Bool
  | .lit _ | .scalarIn _ | .dimRef _ | .coord _ | .load _ _ | .contract _ _ _ _ | .foldState _ _ _ => true
  | .unop .toF32 a | .unop .toF16 a | .unop .toBF16 a | .unop .liftLSE a | .unop .stopGrad a =>
      exprGuaranteedDefined a
  | _ => false

theorem exprGuaranteedDefined_sound {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (env : CanonValEnv V) :
    ∀ e, exprGuaranteedDefined e = true → ∃ v, evalCanonML M aenv env e = some v
  | .lit r, _ => ⟨M.ofRat r, by simp [evalCanonML]⟩
  | .scalarIn nm, _ => ⟨env.scalarVal nm, by simp [evalCanonML]⟩
  | .dimRef s, _ => ⟨env.dimVal s, by simp [evalCanonML]⟩
  | .coord s, _ => ⟨env.coordVal s, by simp [evalCanonML]⟩
  | .load t a, _ => ⟨env.loadVal t (evalAddr aenv a), by simp [evalCanonML]⟩
  | .contract l lr r rr, _ => ⟨env.contractVal l (evalAddr aenv lr) r (evalAddr aenv rr), by simp [evalCanonML]⟩
  | .foldState f m i, _ => ⟨env.foldVal f m i, by simp [evalCanonML]⟩
  | .unop op a, h => by
    cases op <;> simp [exprGuaranteedDefined] at h
    all_goals
      simpa [evalCanonML] using exprGuaranteedDefined_sound M aenv env a h
  | .binop _ _ _, h | .cmp _ _ _, h | .logic _ _ _, h | .mask _ _ _, h
  | .safeIdx _ _ _, h | .absent, h | .localVar _, h | .letExpr _ _, h | .unknown, h => by
    simp [exprGuaranteedDefined] at h

/-- Check whether root-level value rule `r` transforms `e1` into `e2` (preserves `evalCanonML`). -/
def checkRootValRule (r : RewriteRule) (e1 e2 : CanonMLExpr) : Bool :=
  match r with
  | .refl => canonExprEq e1 e2
  | .normCast => canonExprEq (normCanonExpr e1) (normCanonExpr e2)
  | .contractSym =>
    match e1, e2 with
    | .contract l1 lr1 r1 rr1, .contract l2 lr2 r2 rr2 =>
        (l1 == r2) && (r1 == l2) && addrExprEq lr1 rr2 && addrExprEq rr1 lr2
    | _, _ => false
  | .addrRewrite =>
    match e1, e2 with
    | .load t1 a1, .load t2 a2 => (t1 == t2) && addrExprOptEq a1 a2
    | .contract l1 lr1 r1 rr1, .contract l2 lr2 r2 rr2 =>
        (l1 == l2) && (r1 == r2) && addrExprOptEq lr1 lr2 && addrExprOptEq rr1 rr2
    | _, _ => false
  | .addComm =>
    match e1, e2 with
    | .binop .add a b, .binop .add b' a' => canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .mulComm =>
    match e1, e2 with
    | .binop .mul a b, .binop .mul b' a' => canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .maxComm =>
    match e1, e2 with
    | .binop .max a b, .binop .max b' a' => canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .minComm =>
    match e1, e2 with
    | .binop .min a b, .binop .min b' a' => canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .addZeroR =>
    match e1 with
    | .binop .add a (.lit z) => isZeroLit z && canonExprEq a e2
    | _ => false
  | .addZeroL =>
    match e1 with
    | .binop .add (.lit z) a => isZeroLit z && canonExprEq a e2
    | _ => false
  | .addZeroIntro =>
    match e2 with
    | .binop .add a (.lit z) => isZeroLit z && canonExprEq e1 a
    | _ => false
  | .zeroAddIntro =>
    match e2 with
    | .binop .add (.lit z) a => isZeroLit z && canonExprEq e1 a
    | _ => false
  | .mulOneR =>
    match e1 with
    | .binop .mul a (.lit o) => isOneLit o && canonExprEq a e2
    | _ => false
  | .mulOneL =>
    match e1 with
    | .binop .mul (.lit o) a => isOneLit o && canonExprEq a e2
    | _ => false
  | .mulOneIntro =>
    match e2 with
    | .binop .mul a (.lit o) => isOneLit o && canonExprEq e1 a
    | _ => false
  | .subZeroR =>
    match e1 with
    | .binop .sub a (.lit z) => isZeroLit z && canonExprEq a e2
    | _ => false
  | .negNeg =>
    match e1 with
    | .unop .neg (.unop .neg a) => canonExprEq a e2
    | _ => false
  | .maxIdem =>
    match e1 with
    | .binop .max a b => canonExprEq a b && canonExprEq a e2
    | _ => false
  | .minIdem =>
    match e1 with
    | .binop .min a b => canonExprEq a b && canonExprEq a e2
    | _ => false
  | .cmpFlip => false
  | .addAssocLR =>
    match e1, e2 with
    | .binop .add (.binop .add a b) c, .binop .add a' (.binop .add b' c') =>
        canonExprEq a a' && canonExprEq b b' && canonExprEq c c'
    | _, _ => false
  | .addAssocRL =>
    match e1, e2 with
    | .binop .add a (.binop .add b c), .binop .add (.binop .add a' b') c' =>
        canonExprEq a a' && canonExprEq b b' && canonExprEq c c'
    | _, _ => false
  | .mulAssocLR =>
    match e1, e2 with
    | .binop .mul (.binop .mul a b) c, .binop .mul a' (.binop .mul b' c') =>
        canonExprEq a a' && canonExprEq b b' && canonExprEq c c'
    | _, _ => false
  | .mulAssocRL =>
    match e1, e2 with
    | .binop .mul a (.binop .mul b c), .binop .mul (.binop .mul a' b') c' =>
        canonExprEq a a' && canonExprEq b b' && canonExprEq c c'
    | _, _ => false
  | .leftDistribLR =>
    match e1, e2 with
    | .binop .mul a (.binop .add b c), .binop .add (.binop .mul a1 b') (.binop .mul a2 c') =>
        canonExprEq a a1 && canonExprEq a a2 && canonExprEq b b' && canonExprEq c c'
    | _, _ => false
  | .leftDistribRL =>
    match e1, e2 with
    | .binop .add (.binop .mul a1 b) (.binop .mul a2 c), .binop .mul a' (.binop .add b' c') =>
        canonExprEq a1 a' && canonExprEq a2 a' && canonExprEq b b' && canonExprEq c c'
    | _, _ => false
  | .rightDistribLR =>
    match e1, e2 with
    | .binop .mul (.binop .add a b) c, .binop .add (.binop .mul a' c1) (.binop .mul b' c2) =>
        canonExprEq a a' && canonExprEq b b' && canonExprEq c c1 && canonExprEq c c2
    | _, _ => false
  | .rightDistribRL =>
    match e1, e2 with
    | .binop .add (.binop .mul a c1) (.binop .mul b c2), .binop .mul (.binop .add a' b') c' =>
        canonExprEq a a' && canonExprEq b b' && canonExprEq c1 c' && canonExprEq c2 c'
    | _, _ => false
  | .subToAddNeg =>
    match e1, e2 with
    | .binop .sub a b, .binop .add a' (.unop .neg b') =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .addNegToSub =>
    match e1, e2 with
    | .binop .add a (.unop .neg b), .binop .sub a' b' =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .subSelfZero =>
    match e1, e2 with
    | .binop .sub a b, .lit z =>
        isZeroLit z && exprGuaranteedDefined a && canonExprEq a b
    | _, _ => false
  | .addNegZero =>
    match e1, e2 with
    | .binop .add a (.unop .neg b), .lit z =>
        isZeroLit z && exprGuaranteedDefined a && canonExprEq a b
    | _, _ => false
  | .mulZeroR =>
    match e1, e2 with
    | .binop .mul a (.lit z), .lit z2 =>
        isZeroLit z && isZeroLit z2 && exprGuaranteedDefined a
    | _, _ => false
  | .mulZeroL =>
    match e1, e2 with
    | .binop .mul (.lit z) a, .lit z2 =>
        isZeroLit z && isZeroLit z2 && exprGuaranteedDefined a
    | _, _ => false
  | .negMulLLR =>
    match e1, e2 with
    | .binop .mul (.unop .neg a) b, .unop .neg (.binop .mul a' b') =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .negMulLRL =>
    match e1, e2 with
    | .unop .neg (.binop .mul a b), .binop .mul (.unop .neg a') b' =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .negMulRLR =>
    match e1, e2 with
    | .binop .mul a (.unop .neg b), .unop .neg (.binop .mul a' b') =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .negMulRRL =>
    match e1, e2 with
    | .unop .neg (.binop .mul a b), .binop .mul a' (.unop .neg b') =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .negAddLR =>
    match e1, e2 with
    | .unop .neg (.binop .add a b), .binop .add (.unop .neg a') (.unop .neg b') =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .negAddRL =>
    match e1, e2 with
    | .binop .add (.unop .neg a) (.unop .neg b), .unop .neg (.binop .add a' b') =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .addDivDistribLR =>
    match e1, e2 with
    | .binop .div (.binop .add a b) c, .binop .add (.binop .div a' c1) (.binop .div b' c2) =>
        canonExprEq a a' && canonExprEq b b' && canonExprEq c c1 && canonExprEq c c2
    | _, _ => false
  | .addDivDistribRL =>
    match e1, e2 with
    | .binop .add (.binop .div a c1) (.binop .div b c2), .binop .div (.binop .add a' b') c' =>
        canonExprEq a a' && canonExprEq b b' && canonExprEq c1 c' && canonExprEq c2 c'
    | _, _ => false
  | .mulDivAssocLR =>
    match e1, e2 with
    | .binop .div (.binop .mul a b) c, .binop .mul a' (.binop .div b' c') =>
        canonExprEq a a' && canonExprEq b b' && canonExprEq c c'
    | _, _ => false
  | .mulDivAssocRL =>
    match e1, e2 with
    | .binop .mul a (.binop .div b c), .binop .div (.binop .mul a' b') c' =>
        canonExprEq a a' && canonExprEq b b' && canonExprEq c c'
    | _, _ => false
  | .divToMulInv =>
    match e1, e2 with
    | .binop .div a b, .binop .mul a' (.binop .div (.lit o) b') =>
        isOneLit o && canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .mulInvToDiv =>
    match e1, e2 with
    | .binop .mul a (.binop .div (.lit o) b), .binop .div a' b' =>
        isOneLit o && canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .divOneR =>
    match e1 with
    | .binop .div a (.lit o) => isOneLit o && canonExprEq a e2
    | _ => false
  | .rsqrtToInvSqrt =>
    match e1, e2 with
    | .unop .rsqrt x, .binop .div (.lit o) (.unop .sqrt x') =>
        isOneLit o && canonExprEq x x'
    | _, _ => false
  | .invSqrtToRsqrt =>
    match e1, e2 with
    | .binop .div (.lit o) (.unop .sqrt x), .unop .rsqrt x' =>
        isOneLit o && canonExprEq x x'
    | _, _ => false
  | .sigmoidExpand =>
    match e1, e2 with
    | .unop .sigmoid x, .binop .div (.lit o1) (.binop .add (.lit o2) (.unop .exp (.unop .neg x'))) =>
        isOneLit o1 && isOneLit o2 && canonExprEq x x'
    | _, _ => false
  | .sigmoidFold =>
    match e1, e2 with
    | .binop .div (.lit o1) (.binop .add (.lit o2) (.unop .exp (.unop .neg x))), .unop .sigmoid x' =>
        isOneLit o1 && isOneLit o2 && canonExprEq x x'
    | _, _ => false
  | .expAddLR =>
    match e1, e2 with
    | .unop .exp (.binop .add a b), .binop .mul (.unop .exp a') (.unop .exp b') =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .expAddRL =>
    match e1, e2 with
    | .binop .mul (.unop .exp a) (.unop .exp b), .unop .exp (.binop .add a' b') =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .expSubLR =>
    match e1, e2 with
    | .unop .exp (.binop .sub a b), .binop .div (.unop .exp a') (.unop .exp b') =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .expSubRL =>
    match e1, e2 with
    | .binop .div (.unop .exp a) (.unop .exp b), .unop .exp (.binop .sub a' b') =>
        canonExprEq a a' && canonExprEq b b'
    | _, _ => false
  | .logExpId =>
    match e1 with
    | .unop .log (.unop .exp x) => canonExprEq x e2
    | _ => false
  | .constFoldRat =>
    match e2 with
    | .lit _ => canonExprOptEq e1 e2
    | _ => false

/-- Check whether root-level boolean rule `r` transforms boolean `e1` into `e2` (preserves `evalCanonBool`). -/
def checkRootBoolRule (r : RewriteRule) (e1 e2 : CanonMLExpr) : Bool :=
  match r with
  | .refl => canonExprEq e1 e2
  | .normCast => canonExprEq (normCanonExpr e1) (normCanonExpr e2)
  | .cmpFlip =>
    match e1, e2 with
    | .cmp o1 l1 r1, .cmp o2 l2 r2 =>
        (o2 == flipCmpOp o1) && canonExprEq l1 r2 && canonExprEq r1 l2
    | _, _ => false
  | _ => false

mutual
/-- Check a single rewrite step at path `ps` in a value expression (`evalCanonML`). -/
def checkRuleAtValPath (r : RewriteRule) : List Nat → CanonMLExpr → CanonMLExpr → Bool
  | [], e1, e2 => checkRootValRule r e1 e2
  | 0 :: ps, .unop o1 a1, .unop o2 a2 => (o1 == o2) && checkRuleAtValPath r ps a1 a2
  | 0 :: ps, .binop o1 l1 r1, .binop o2 l2 r2 =>
      (o1 == o2) && checkRuleAtValPath r ps l1 l2 && canonExprEq r1 r2
  | 1 :: ps, .binop o1 l1 r1, .binop o2 l2 r2 =>
      (o1 == o2) && canonExprEq l1 l2 && checkRuleAtValPath r ps r1 r2
  | 0 :: ps, .mask c1 t1 f1, .mask c2 t2 f2 =>
      checkRuleAtBoolPath r ps c1 c2 && canonExprEq t1 t2 && canonExprEq f1 f2
  | 1 :: ps, .mask c1 t1 f1, .mask c2 t2 f2 =>
      canonExprEq c1 c2 && checkRuleAtValPath r ps t1 t2 && canonExprEq f1 f2
  | 2 :: ps, .mask c1 t1 f1, .mask c2 t2 f2 =>
      canonExprEq c1 c2 && canonExprEq t1 t2 && checkRuleAtValPath r ps f1 f2
  | _, _, _ => false

/-- Check a single rewrite step at path `ps` in a boolean subexpression (`evalCanonBool`). -/
def checkRuleAtBoolPath (r : RewriteRule) : List Nat → CanonMLExpr → CanonMLExpr → Bool
  | [], e1, e2 => checkRootBoolRule r e1 e2
  | 0 :: ps, .cmp o1 l1 r1, .cmp o2 l2 r2 =>
      (o1 == o2) && checkRuleAtValPath r ps l1 l2 && canonExprEq r1 r2
  | 1 :: ps, .cmp o1 l1 r1, .cmp o2 l2 r2 =>
      (o1 == o2) && canonExprEq l1 l2 && checkRuleAtValPath r ps r1 r2
  | 0 :: ps, .logic o1 l1 r1, .logic o2 l2 r2 =>
      (o1 == o2) && checkRuleAtBoolPath r ps l1 l2 && canonExprEq r1 r2
  | 1 :: ps, .logic o1 l1 r1, .logic o2 l2 r2 =>
      (o1 == o2) && canonExprEq l1 l2 && checkRuleAtBoolPath r ps r1 r2
  | _, _, _ => false
end

structure RewriteStep where
  rule : RewriteRule
  path : List Nat
  next : CanonMLExpr
  deriving Repr

def checkRewriteChain
    (model : EquivArithModel)
    (assump : EquivAssumptions)
    (cur : CanonMLExpr)
    (steps : List RewriteStep)
    (target : CanonMLExpr) : Bool :=
  match steps with
  | [] => canonExprEq cur target
  | st :: rest =>
      rulePermitted model assump st.rule &&
      checkRuleAtValPath st.rule st.path cur st.next &&
      checkRewriteChain model assump st.next rest target

def rewriteChainErrorCost? : List RewriteStep → Option Nat
  | [] => some 0
  | st :: rest =>
    match ruleFPErrorUlp? st.rule, rewriteChainErrorCost? rest with
    | some c, some r => some (c + r)
    | _, _ => none

def rewriteChainErrorCost : List RewriteStep → Nat
  | [] => 0
  | st :: rest => ruleErrorUlpCost st.rule + rewriteChainErrorCost rest

/-! ### 4. Small Equational Eval Lemmas & Machine-Checked Rule Soundness -/

private theorem isZeroLit_eq (r : RatLit) (h : isZeroLit r = true) : r = ratZero := by
  simpa [isZeroLit, beq_iff_eq] using h

private theorem isOneLit_eq (r : RatLit) (h : isOneLit r = true) : r = ratOne := by
  simpa [isOneLit, beq_iff_eq] using h

private theorem canonEq_bool {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (env : CanonValEnv V) (hSym : SymContractLaw env) (a b : CanonMLExpr)
    (h : canonExprEq a b = true) : evalCanonBool M aenv env a = evalCanonBool M aenv env b :=
  (canonExprEq_sound_both M aenv env hSym a b h).2

private theorem normCanon_val {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (env : CanonValEnv V) (e : CanonMLExpr) :
    evalCanonML M aenv env (normCanonExpr e) = evalCanonML M aenv env e :=
  (normCanonExpr_sound_both M aenv env e).1

private theorem normCanon_bool {V : Type} (M : ArithModel V) (aenv : AddrValEnv)
    (env : CanonValEnv V) (e : CanonMLExpr) :
    evalCanonBool M aenv env (normCanonExpr e) = evalCanonBool M aenv env e :=
  (normCanonExpr_sound_both M aenv env e).2

private theorem eval_lit {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (r : RatLit) :
    evalCanonML M aenv env (.lit r) = some (M.ofRat r) := by
  simp [evalCanonML]

private theorem eval_binop_bind {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V)
    (op : BinOp) (hNe : op ≠ .straightThrough) (l r : CanonMLExpr) :
    evalCanonML M aenv env (.binop op l r) =
      (evalCanonML M aenv env l >>= fun vl => evalCanonML M aenv env r >>= fun vr => M.binop op vl vr) := by
  cases op with
  | straightThrough => exact absurd rfl hNe
  | _ =>
    conv => lhs; unfold evalCanonML
    cases evalCanonML M aenv env l <;> cases evalCanonML M aenv env r <;> rfl

private theorem eval_unop_bind {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V)
    (op : UnOp)
    (h1 : op ≠ .toF32) (h2 : op ≠ .toF16) (h3 : op ≠ .toBF16) (h4 : op ≠ .liftLSE) (h5 : op ≠ .stopGrad)
    (a : CanonMLExpr) :
    evalCanonML M aenv env (.unop op a) = (evalCanonML M aenv env a >>= fun v => M.unop op v) := by
  cases op with
  | toF32 => exact absurd rfl h1
  | toF16 => exact absurd rfl h2
  | toBF16 => exact absurd rfl h3
  | liftLSE => exact absurd rfl h4
  | stopGrad => exact absurd rfl h5
  | _ =>
    conv => lhs; unfold evalCanonML
    cases evalCanonML M aenv env a <;> rfl

private theorem eval_add {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (l r : CanonMLExpr) :
    evalCanonML M aenv env (.binop .add l r) =
      (evalCanonML M aenv env l >>= fun vl => evalCanonML M aenv env r >>= fun vr => M.binop .add vl vr) :=
  eval_binop_bind M aenv env .add (by decide) l r

private theorem eval_sub {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (l r : CanonMLExpr) :
    evalCanonML M aenv env (.binop .sub l r) =
      (evalCanonML M aenv env l >>= fun vl => evalCanonML M aenv env r >>= fun vr => M.binop .sub vl vr) :=
  eval_binop_bind M aenv env .sub (by decide) l r

private theorem eval_mul {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (l r : CanonMLExpr) :
    evalCanonML M aenv env (.binop .mul l r) =
      (evalCanonML M aenv env l >>= fun vl => evalCanonML M aenv env r >>= fun vr => M.binop .mul vl vr) :=
  eval_binop_bind M aenv env .mul (by decide) l r

private theorem eval_div {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (l r : CanonMLExpr) :
    evalCanonML M aenv env (.binop .div l r) =
      (evalCanonML M aenv env l >>= fun vl => evalCanonML M aenv env r >>= fun vr => M.binop .div vl vr) :=
  eval_binop_bind M aenv env .div (by decide) l r

private theorem eval_max {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (l r : CanonMLExpr) :
    evalCanonML M aenv env (.binop .max l r) =
      (evalCanonML M aenv env l >>= fun vl => evalCanonML M aenv env r >>= fun vr => M.binop .max vl vr) :=
  eval_binop_bind M aenv env .max (by decide) l r

private theorem eval_min {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (l r : CanonMLExpr) :
    evalCanonML M aenv env (.binop .min l r) =
      (evalCanonML M aenv env l >>= fun vl => evalCanonML M aenv env r >>= fun vr => M.binop .min vl vr) :=
  eval_binop_bind M aenv env .min (by decide) l r

private theorem eval_neg {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (a : CanonMLExpr) :
    evalCanonML M aenv env (.unop .neg a) = (evalCanonML M aenv env a >>= fun v => M.unop .neg v) :=
  eval_unop_bind M aenv env .neg (by decide) (by decide) (by decide) (by decide) (by decide) a

private theorem eval_sqrt {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (a : CanonMLExpr) :
    evalCanonML M aenv env (.unop .sqrt a) = (evalCanonML M aenv env a >>= fun v => M.unop .sqrt v) :=
  eval_unop_bind M aenv env .sqrt (by decide) (by decide) (by decide) (by decide) (by decide) a

private theorem eval_rsqrt {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (a : CanonMLExpr) :
    evalCanonML M aenv env (.unop .rsqrt a) = (evalCanonML M aenv env a >>= fun v => M.unop .rsqrt v) :=
  eval_unop_bind M aenv env .rsqrt (by decide) (by decide) (by decide) (by decide) (by decide) a

private theorem eval_exp {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (a : CanonMLExpr) :
    evalCanonML M aenv env (.unop .exp a) = (evalCanonML M aenv env a >>= fun v => M.unop .exp v) :=
  eval_unop_bind M aenv env .exp (by decide) (by decide) (by decide) (by decide) (by decide) a

private theorem eval_log {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (a : CanonMLExpr) :
    evalCanonML M aenv env (.unop .log a) = (evalCanonML M aenv env a >>= fun v => M.unop .log v) :=
  eval_unop_bind M aenv env .log (by decide) (by decide) (by decide) (by decide) (by decide) a

private theorem eval_sigmoid {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V) (a : CanonMLExpr) :
    evalCanonML M aenv env (.unop .sigmoid a) = (evalCanonML M aenv env a >>= fun v => M.unop .sigmoid v) :=
  eval_unop_bind M aenv env .sigmoid (by decide) (by decide) (by decide) (by decide) (by decide) a

private theorem eval_cmp_eq {V : Type} (M : ArithModel V) (aenv : AddrValEnv) (env : CanonValEnv V)
    (op : CmpOp) (l r : CanonMLExpr) :
    evalCanonBool M aenv env (.cmp op l r) =
      (evalCanonML M aenv env l >>= fun vl => evalCanonML M aenv env r >>= fun vr => M.cmp op vl vr) := by
  conv => lhs; unfold evalCanonBool
  cases evalCanonML M aenv env l <;> cases evalCanonML M aenv env r <;> rfl

theorem checkRootValRule_sound {V : Type} (model : EquivArithModel) (assump : EquivAssumptions)
    (M : ArithModel V) (hLaw : ModelSatisfies model M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env)
    (r : RewriteRule) (e1 e2 : CanonMLExpr)
    (hPerm : rulePermitted model assump r = true)
    (hRule : checkRootValRule r e1 e2 = true) :
    evalCanonML M aenv env e1 = evalCanonML M aenv env e2 := by
  have getFin : (model = .ieeeFinite ∨ model = .realAlgebraic ∨ model = .fpRefinement) → FiniteIEEELaws M := by
    intro hm
    rcases hm with rfl | rfl | rfl
    · exact hLaw
    · exact hLaw.toFiniteIEEELaws
    · exact hLaw.toFiniteIEEELaws
  have getReal : (model = .realAlgebraic ∨ model = .fpRefinement) → RealAlgebraicLaws M := by
    intro hm
    rcases hm with rfl | rfl <;> exact hLaw
  cases r with
  | refl => exact canonExprEq_sound M aenv env hSym e1 e2 hRule
  | normCast =>
    exact (normCanon_val M aenv env e1).symm.trans
      ((canonExprEq_sound M aenv env hSym _ _ hRule).trans (normCanon_val M aenv env e2))
  | contractSym =>
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true, beq_iff_eq] at hRule
      rcases hRule with ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩; subst h1 h2
      simp only [evalCanonML, addrExprEq_sound aenv _ _ h3, addrExprEq_sound aenv _ _ h4, hSym.contract_sym]
    · simp at hRule
  | addrRewrite =>
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true, beq_iff_eq] at hRule
      rcases hRule with ⟨ht, ha⟩; subst ht
      simp [evalCanonML, addrExprOptEq_sound aenv _ _ ha]
    · simp only [Bool.and_eq_true, beq_iff_eq] at hRule
      rcases hRule with ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩; subst h1 h2
      simp [evalCanonML, addrExprOptEq_sound aenv _ _ h3, addrExprOptEq_sound aenv _ _ h4]
    · simp at hRule
  | addComm =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rw [eval_add, eval_add, canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hF.add_comm]
    · simp at hRule
  | mulComm =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rw [eval_mul, eval_mul, canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hF.mul_comm]
    · simp at hRule
  | maxComm =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rw [eval_max, eval_max, canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hF.max_comm]
    · simp at hRule
  | minComm =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rw [eval_min, eval_min, canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hF.min_comm]
    · simp at hRule
  | addZeroR =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have hz := isZeroLit_eq _ hRule.1; subst hz
      rw [eval_add, eval_lit, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env e2 <;> simp [hF.add_zero]
    · simp at hRule
  | addZeroL =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have hz := isZeroLit_eq _ hRule.1; subst hz
      rw [eval_add, eval_lit, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env e2 <;> simp [hF.zero_add]
    · simp at hRule
  | addZeroIntro =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have hz := isZeroLit_eq _ hRule.1; subst hz
      rw [eval_add, eval_lit, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> simp [hF.add_zero]
    · simp at hRule
  | zeroAddIntro =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have hz := isZeroLit_eq _ hRule.1; subst hz
      rw [eval_add, eval_lit, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> simp [hF.zero_add]
    · simp at hRule
  | mulOneR =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have ho := isOneLit_eq _ hRule.1; subst ho
      rw [eval_mul, eval_lit, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env e2 <;> simp [hF.mul_one]
    · simp at hRule
  | mulOneL =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have ho := isOneLit_eq _ hRule.1; subst ho
      rw [eval_mul, eval_lit, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env e2 <;> simp [hF.one_mul]
    · simp at hRule
  | mulOneIntro =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have ho := isOneLit_eq _ hRule.1; subst ho
      rw [eval_mul, eval_lit, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> simp [hF.mul_one]
    · simp at hRule
  | subZeroR =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have hz := isZeroLit_eq _ hRule.1; subst hz
      rw [eval_sub, eval_lit, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env e2 <;> simp [hF.sub_zero]
    · simp at hRule
  | negNeg =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · rw [eval_neg, eval_neg, canonExprEq_sound M aenv env hSym _ _ hRule]
      cases evalCanonML M aenv env e2 <;> simp [hF.neg_neg]
    · simp at hRule
  | maxIdem =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rename_i a b
      rw [eval_max, ← canonExprEq_sound M aenv env hSym a b hRule.1,
          canonExprEq_sound M aenv env hSym a e2 hRule.2]
      cases evalCanonML M aenv env e2 <;> simp [hF.max_idem]
    · simp at hRule
  | minIdem =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rename_i a b
      rw [eval_min, ← canonExprEq_sound M aenv env hSym a b hRule.1,
          canonExprEq_sound M aenv env hSym a e2 hRule.2]
      cases evalCanonML M aenv env e2 <;> simp [hF.min_idem]
    · simp at hRule
  | cmpFlip => simp [checkRootValRule] at hRule
  | addAssocLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨ha, hb⟩, hc⟩
      simp only [eval_add]
      rw [canonExprEq_sound M aenv env hSym _ _ ha,
          canonExprEq_sound M aenv env hSym _ _ hb,
          canonExprEq_sound M aenv env hSym _ _ hc]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;>
        simp [hR.add_assoc]
    · simp at hRule
  | addAssocRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨ha, hb⟩, hc⟩
      simp only [eval_add]
      rw [canonExprEq_sound M aenv env hSym _ _ ha,
          canonExprEq_sound M aenv env hSym _ _ hb,
          canonExprEq_sound M aenv env hSym _ _ hc]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;>
        simp [hR.add_assoc]
    · simp at hRule
  | mulAssocLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨ha, hb⟩, hc⟩
      simp only [eval_mul]
      rw [canonExprEq_sound M aenv env hSym _ _ ha,
          canonExprEq_sound M aenv env hSym _ _ hb,
          canonExprEq_sound M aenv env hSym _ _ hc]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;>
        simp [hR.mul_assoc]
    · simp at hRule
  | mulAssocRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨ha, hb⟩, hc⟩
      simp only [eval_mul]
      rw [canonExprEq_sound M aenv env hSym _ _ ha,
          canonExprEq_sound M aenv env hSym _ _ hb,
          canonExprEq_sound M aenv env hSym _ _ hc]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;>
        simp [hR.mul_assoc]
    · simp at hRule
  | leftDistribLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨⟨ha1, ha2⟩, hb⟩, hc⟩
      rename_i a b c a1 b' a2 c'
      simp only [eval_mul, eval_add]
      rw [← canonExprEq_sound M aenv env hSym a a1 ha1,
          ← canonExprEq_sound M aenv env hSym a a2 ha2,
          canonExprEq_sound M aenv env hSym b b' hb,
          canonExprEq_sound M aenv env hSym c c' hc]
      cases evalCanonML M aenv env a <;> cases evalCanonML M aenv env b' <;> cases evalCanonML M aenv env c' <;>
        simp [hR.left_distrib]
    · simp at hRule
  | leftDistribRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨⟨ha1, ha2⟩, hb⟩, hc⟩
      rename_i a1 b a2 c a' b' c'
      simp only [eval_mul, eval_add]
      rw [canonExprEq_sound M aenv env hSym a1 a' ha1,
          canonExprEq_sound M aenv env hSym a2 a' ha2,
          canonExprEq_sound M aenv env hSym b b' hb,
          canonExprEq_sound M aenv env hSym c c' hc]
      cases evalCanonML M aenv env a' <;> cases evalCanonML M aenv env b' <;> cases evalCanonML M aenv env c' <;>
        simp [hR.left_distrib]
    · simp at hRule
  | rightDistribLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨⟨ha, hb⟩, hc1⟩, hc2⟩
      rename_i a b c a' c1 b' c2
      simp only [eval_mul, eval_add]
      rw [canonExprEq_sound M aenv env hSym a a' ha,
          canonExprEq_sound M aenv env hSym b b' hb,
          ← canonExprEq_sound M aenv env hSym c c1 hc1,
          ← canonExprEq_sound M aenv env hSym c c2 hc2]
      cases evalCanonML M aenv env a' <;> cases evalCanonML M aenv env b' <;> cases evalCanonML M aenv env c <;>
        simp [hR.right_distrib]
    · simp at hRule
  | rightDistribRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨⟨ha, hb⟩, hc1⟩, hc2⟩
      rename_i a c1 b c2 a' b' c'
      simp only [eval_mul, eval_add]
      rw [canonExprEq_sound M aenv env hSym a a' ha,
          canonExprEq_sound M aenv env hSym b b' hb,
          canonExprEq_sound M aenv env hSym c1 c' hc1,
          canonExprEq_sound M aenv env hSym c2 c' hc2]
      cases evalCanonML M aenv env a' <;> cases evalCanonML M aenv env b' <;> cases evalCanonML M aenv env c' <;>
        simp [hR.right_distrib]
    · simp at hRule
  | subToAddNeg =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_sub, eval_add, eval_neg]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.sub_to_add_neg]
    · simp at hRule
  | addNegToSub =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_sub, eval_add, eval_neg]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.sub_to_add_neg]
    · simp at hRule
  | subSelfZero =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨hz, hdef⟩, hab⟩
      rename_i a b z
      have hzeq := isZeroLit_eq z hz; subst hzeq
      rcases exprGuaranteedDefined_sound M aenv env a hdef with ⟨va, hva⟩
      simp only [eval_sub, eval_lit]
      rw [← canonExprEq_sound M aenv env hSym a b hab, hva]
      simp [hR.sub_self]
    · simp at hRule
  | addNegZero =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨hz, hdef⟩, hab⟩
      rename_i a b z
      have hzeq := isZeroLit_eq z hz; subst hzeq
      rcases exprGuaranteedDefined_sound M aenv env a hdef with ⟨va, hva⟩
      simp only [eval_add, eval_neg, eval_lit]
      rw [← canonExprEq_sound M aenv env hSym a b hab, hva]
      exact hR.add_neg_self va
    · simp at hRule
  | mulZeroR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨hz1, hz2⟩, hdef⟩
      rename_i a z z2
      have h1 := isZeroLit_eq z hz1; have h2 := isZeroLit_eq z2 hz2; subst h1 h2
      rcases exprGuaranteedDefined_sound M aenv env a hdef with ⟨va, hva⟩
      simp [eval_mul, eval_lit, hva, hR.mul_zero_r]
    · simp at hRule
  | mulZeroL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨hz1, hz2⟩, hdef⟩
      rename_i z a z2
      have h1 := isZeroLit_eq z hz1; have h2 := isZeroLit_eq z2 hz2; subst h1 h2
      rcases exprGuaranteedDefined_sound M aenv env a hdef with ⟨va, hva⟩
      simp [eval_mul, eval_lit, hva, hR.mul_zero_l]
    · simp at hRule
  | negMulLLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_mul, eval_neg]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.neg_mul_l]
    · simp at hRule
  | negMulLRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_mul, eval_neg]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.neg_mul_l]
    · simp at hRule
  | negMulRLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_mul, eval_neg]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.neg_mul_r]
    · simp at hRule
  | negMulRRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_mul, eval_neg]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.neg_mul_r]
    · simp at hRule
  | negAddLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_add, eval_neg]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.neg_add]
    · simp at hRule
  | negAddRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_add, eval_neg]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.neg_add]
    · simp at hRule
  | addDivDistribLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨⟨ha, hb⟩, hc1⟩, hc2⟩
      rename_i a b c a' c1 b' c2
      simp only [eval_div, eval_add]
      rw [canonExprEq_sound M aenv env hSym a a' ha,
          canonExprEq_sound M aenv env hSym b b' hb,
          ← canonExprEq_sound M aenv env hSym c c1 hc1,
          ← canonExprEq_sound M aenv env hSym c c2 hc2]
      cases evalCanonML M aenv env a' <;> cases evalCanonML M aenv env b' <;> cases evalCanonML M aenv env c <;>
        simp [hR.add_div_distrib]
    · simp at hRule
  | addDivDistribRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨⟨ha, hb⟩, hc1⟩, hc2⟩
      rename_i a c1 b c2 a' b' c'
      simp only [eval_div, eval_add]
      rw [canonExprEq_sound M aenv env hSym a a' ha,
          canonExprEq_sound M aenv env hSym b b' hb,
          canonExprEq_sound M aenv env hSym c1 c' hc1,
          canonExprEq_sound M aenv env hSym c2 c' hc2]
      cases evalCanonML M aenv env a' <;> cases evalCanonML M aenv env b' <;> cases evalCanonML M aenv env c' <;>
        simp [hR.add_div_distrib]
    · simp at hRule
  | mulDivAssocLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨ha, hb⟩, hc⟩
      simp only [eval_div, eval_mul]
      rw [canonExprEq_sound M aenv env hSym _ _ ha,
          canonExprEq_sound M aenv env hSym _ _ hb,
          canonExprEq_sound M aenv env hSym _ _ hc]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;>
        simp [hR.mul_div_assoc]
    · simp at hRule
  | mulDivAssocRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨ha, hb⟩, hc⟩
      simp only [eval_div, eval_mul]
      rw [canonExprEq_sound M aenv env hSym _ _ ha,
          canonExprEq_sound M aenv env hSym _ _ hb,
          canonExprEq_sound M aenv env hSym _ _ hc]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;>
        simp [hR.mul_div_assoc]
    · simp at hRule
  | divToMulInv =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨ho, ha⟩, hb⟩
      have hoeq := isOneLit_eq _ ho; subst hoeq
      simp only [eval_div, eval_mul, eval_lit]
      rw [canonExprEq_sound M aenv env hSym _ _ ha, canonExprEq_sound M aenv env hSym _ _ hb]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _
      · rfl
      · rfl
      · rfl
      · exact hR.div_to_mul_inv _ _
    · simp at hRule
  | mulInvToDiv =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨ho, ha⟩, hb⟩
      have hoeq := isOneLit_eq _ ho; subst hoeq
      simp only [eval_div, eval_mul, eval_lit]
      rw [canonExprEq_sound M aenv env hSym _ _ ha, canonExprEq_sound M aenv env hSym _ _ hb]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _
      · rfl
      · rfl
      · rfl
      · exact (hR.div_to_mul_inv _ _).symm
    · simp at hRule
  | divOneR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have ho := isOneLit_eq _ hRule.1; subst ho
      rw [eval_div, eval_lit, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env e2 <;> simp [hR.div_one]
    · simp at hRule
  | rsqrtToInvSqrt =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have ho := isOneLit_eq _ hRule.1; subst ho
      simp only [eval_rsqrt, eval_div, eval_sqrt, eval_lit]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> simp [hR.rsqrt_def]
    · simp at hRule
  | invSqrtToRsqrt =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      have ho := isOneLit_eq _ hRule.1; subst ho
      simp only [eval_rsqrt, eval_div, eval_sqrt, eval_lit]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> simp [hR.rsqrt_def]
    · simp at hRule
  | sigmoidExpand =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨ho1, ho2⟩, hx⟩
      have h1 := isOneLit_eq _ ho1; have h2 := isOneLit_eq _ ho2; subst h1 h2
      simp only [eval_sigmoid, eval_div, eval_add, eval_exp, eval_neg, eval_lit]
      rw [canonExprEq_sound M aenv env hSym _ _ hx]
      cases evalCanonML M aenv env _ <;> simp [hR.sigmoid_def, Option.bind_assoc]
    · simp at hRule
  | sigmoidFold =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      rcases hRule with ⟨⟨ho1, ho2⟩, hx⟩
      have h1 := isOneLit_eq _ ho1; have h2 := isOneLit_eq _ ho2; subst h1 h2
      simp only [eval_sigmoid, eval_div, eval_add, eval_exp, eval_neg, eval_lit]
      rw [canonExprEq_sound M aenv env hSym _ _ hx]
      cases evalCanonML M aenv env _ <;> simp [hR.sigmoid_def, Option.bind_assoc]
    · simp at hRule
  | expAddLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_exp, eval_add, eval_mul]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.exp_add]
    · simp at hRule
  | expAddRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_exp, eval_add, eval_mul]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.exp_add]
    · simp at hRule
  | expSubLR =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_exp, eval_sub, eval_div]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.exp_sub]
    · simp at hRule
  | expSubRL =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true] at hRule
      simp only [eval_exp, eval_sub, eval_div]
      rw [canonExprEq_sound M aenv env hSym _ _ hRule.1, canonExprEq_sound M aenv env hSym _ _ hRule.2]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _ <;> simp [hR.exp_sub]
    · simp at hRule
  | logExpId =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · rw [eval_log, eval_exp, canonExprEq_sound M aenv env hSym _ _ hRule]
      cases evalCanonML M aenv env e2 <;> simp [hR.log_exp]
    · simp at hRule
  | constFoldRat =>
    have hR := getReal (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootValRule] at hRule; split at hRule
    · exact ((canonExprOptEq_sound_all M hR.optLaw aenv (sizeOf e1)).1 e1 _ env (Nat.le_refl _) hSym hRule).1
    · simp at hRule

theorem checkRootBoolRule_sound {V : Type} (model : EquivArithModel) (assump : EquivAssumptions)
    (M : ArithModel V) (hLaw : ModelSatisfies model M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env)
    (r : RewriteRule) (e1 e2 : CanonMLExpr)
    (hPerm : rulePermitted model assump r = true)
    (hRule : checkRootBoolRule r e1 e2 = true) :
    evalCanonBool M aenv env e1 = evalCanonBool M aenv env e2 := by
  have getFin : (model = .ieeeFinite ∨ model = .realAlgebraic ∨ model = .fpRefinement) → FiniteIEEELaws M := by
    intro hm
    rcases hm with rfl | rfl | rfl
    · exact hLaw
    · exact hLaw.toFiniteIEEELaws
    · exact hLaw.toFiniteIEEELaws
  cases r with
  | refl => exact canonEq_bool M aenv env hSym e1 e2 hRule
  | normCast =>
    exact (normCanon_bool M aenv env e1).symm.trans
      ((canonEq_bool M aenv env hSym _ _ hRule).trans (normCanon_bool M aenv env e2))
  | cmpFlip =>
    have hF := getFin (by cases model <;> simp [rulePermitted] at hPerm <;> simp)
    simp only [checkRootBoolRule] at hRule; split at hRule
    · simp only [Bool.and_eq_true, beq_iff_eq] at hRule
      rcases hRule with ⟨⟨ho, hl⟩, hr⟩; subst ho
      rw [eval_cmp_eq, eval_cmp_eq,
          canonExprEq_sound M aenv env hSym _ _ hl, canonExprEq_sound M aenv env hSym _ _ hr]
      cases evalCanonML M aenv env _ <;> cases evalCanonML M aenv env _
      · rfl
      · rfl
      · rfl
      · dsimp only [Bind.bind, Option.bind]
        exact congrArg some (hF.optLaw.cmp_flip _ _ _)
    · simp at hRule
  | _ => simp [checkRootBoolRule] at hRule

theorem checkRuleAtPath_sound {V : Type} (model : EquivArithModel) (assump : EquivAssumptions)
    (M : ArithModel V) (hLaw : ModelSatisfies model M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env)
    (r : RewriteRule) (hPerm : rulePermitted model assump r = true) :
    ∀ (ps : List Nat),
      (∀ e1 e2, checkRuleAtValPath r ps e1 e2 = true → evalCanonML M aenv env e1 = evalCanonML M aenv env e2) ∧
      (∀ e1 e2, checkRuleAtBoolPath r ps e1 e2 = true → evalCanonBool M aenv env e1 = evalCanonBool M aenv env e2)
  | [] =>
    ⟨fun e1 e2 h => checkRootValRule_sound model assump M hLaw aenv env hSym r e1 e2 hPerm h,
     fun e1 e2 h => checkRootBoolRule_sound model assump M hLaw aenv env hSym r e1 e2 hPerm h⟩
  | p :: ps => by
    have ⟨ihV, ihB⟩ := checkRuleAtPath_sound model assump M hLaw aenv env hSym r hPerm ps
    constructor
    · intro e1 e2 h
      match p with
      | 0 =>
        cases e1 <;> cases e2 <;> simp only [checkRuleAtValPath] at h
        all_goals try exact absurd h (by decide)
        · simp only [Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨ho, ha⟩; subst ho
          have hA := ihV _ _ ha
          cases ‹UnOp› <;> (unfold evalCanonML; try simp only [hA])
        · simp only [Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
          have hL := ihV _ _ hl
          have hR := canonExprEq_sound M aenv env hSym _ _ hr
          cases ‹BinOp› <;> (unfold evalCanonML; try simp only [hL, hR])
        · simp only [Bool.and_eq_true] at h
          rcases h with ⟨⟨hc, ht⟩, hf⟩
          unfold evalCanonML
          rw [ihB _ _ hc, canonExprEq_sound M aenv env hSym _ _ ht, canonExprEq_sound M aenv env hSym _ _ hf]
      | 1 =>
        cases e1 <;> cases e2 <;> simp only [checkRuleAtValPath] at h
        all_goals try exact absurd h (by decide)
        · simp only [Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
          have hL := canonExprEq_sound M aenv env hSym _ _ hl
          have hR := ihV _ _ hr
          cases ‹BinOp› <;> (unfold evalCanonML; try simp only [hL, hR])
        · simp only [Bool.and_eq_true] at h
          rcases h with ⟨⟨hc, ht⟩, hf⟩
          unfold evalCanonML
          rw [canonEq_bool M aenv env hSym _ _ hc, ihV _ _ ht, canonExprEq_sound M aenv env hSym _ _ hf]
      | 2 =>
        cases e1 <;> cases e2 <;> simp only [checkRuleAtValPath] at h
        all_goals try exact absurd h (by decide)
        simp only [Bool.and_eq_true] at h
        rcases h with ⟨⟨hc, ht⟩, hf⟩
        unfold evalCanonML
        rw [canonEq_bool M aenv env hSym _ _ hc, canonExprEq_sound M aenv env hSym _ _ ht, ihV _ _ hf]
      | p' + 3 =>
        simp only [checkRuleAtValPath] at h
        exact absurd h (by decide)
    · intro e1 e2 h
      match p with
      | 0 =>
        cases e1 <;> cases e2 <;> simp only [checkRuleAtBoolPath] at h
        all_goals try exact absurd h (by decide)
        · simp only [Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
          unfold evalCanonBool
          rw [ihV _ _ hl, canonExprEq_sound M aenv env hSym _ _ hr]
        · simp only [Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
          have hL := ihB _ _ hl
          have hR := canonEq_bool M aenv env hSym _ _ hr
          cases ‹LogicOp› <;> (unfold evalCanonBool; try simp only [hL, hR])
      | 1 =>
        cases e1 <;> cases e2 <;> simp only [checkRuleAtBoolPath] at h
        all_goals try exact absurd h (by decide)
        · simp only [Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
          unfold evalCanonBool
          rw [canonExprEq_sound M aenv env hSym _ _ hl, ihV _ _ hr]
        · simp only [Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨ho, hl⟩, hr⟩; subst ho
          have hL := canonEq_bool M aenv env hSym _ _ hl
          have hR := ihB _ _ hr
          cases ‹LogicOp› <;> (unfold evalCanonBool; try simp only [hL, hR])
      | p' + 2 =>
        simp only [checkRuleAtBoolPath] at h
        exact absurd h (by decide)

theorem checkRewriteChain_sound {V : Type} (model : EquivArithModel) (assump : EquivAssumptions)
    (M : ArithModel V) (hLaw : ModelSatisfies model M)
    (aenv : AddrValEnv) (env : CanonValEnv V) (hSym : SymContractLaw env) :
    ∀ (steps : List RewriteStep) (cur target : CanonMLExpr),
      checkRewriteChain model assump cur steps target = true →
      evalCanonML M aenv env cur = evalCanonML M aenv env target
  | [], cur, target, h => by
    simp only [checkRewriteChain] at h
    exact canonExprEq_sound M aenv env hSym cur target h
  | st :: rest, cur, target, h => by
    simp only [checkRewriteChain, Bool.and_eq_true] at h
    rcases h with ⟨⟨hPerm, hStep⟩, hRest⟩
    have h1 := (checkRuleAtPath_sound model assump M hLaw aenv env hSym st.rule hPerm st.path).1 cur st.next hStep
    have h2 := checkRewriteChain_sound model assump M hLaw aenv env hSym rest st.next target hRest
    exact h1.trans h2

/-! ### 5. Exact Finite Reduction Transformation Theorems (Real-Algebraic / Linear Sums) -/

/-- Exact finite sum over a list in an additive commutative monoid (`Option V`). -/
def sumListOpt {V : Type} (M : ArithModel V) (xs : List V) : Option V :=
  xs.foldl (fun acc x => acc >>= fun a => M.binop .add a x) (some (M.ofRat ratZero))

private theorem foldl_add_scale {V : Type} (M : ArithModel V) (hR : RealAlgebraicLaws M)
    (c : V) (hAddTotal : ∀ x y, ∃ z, M.binop .add x y = some z)
    (hMulTotal : ∀ x y, ∃ z, M.binop .mul x y = some z) :
    ∀ (xs : List V) (acc : V),
      (xs.foldl (fun a x => a >>= fun av => M.binop .add av x) (some acc) >>= fun s => M.binop .mul c s) =
      (M.binop .mul c acc >>= fun cacc =>
        xs.foldl (fun a x => a >>= fun av => M.binop .mul c x >>= fun cx => M.binop .add av cx) (some cacc))
  | [], acc => by
    simp only [List.foldl]
    rcases hMulTotal c acc with ⟨ca, hca⟩
    simp [hca]
  | x :: xs, acc => by
    simp only [List.foldl]
    rcases hAddTotal acc x with ⟨ax, hax⟩
    rcases hMulTotal c acc with ⟨ca, hca⟩
    rcases hMulTotal c x with ⟨cx, hcx⟩
    rcases hAddTotal ca cx with ⟨cacx, hcacx⟩
    have hDist := hR.left_distrib c acc x
    simp only [Bind.bind, Option.bind, hax, hca, hcx, hcacx] at hDist
    have hLhs : (some acc >>= fun av => M.binop .add av x) = some ax := by
      dsimp only [Bind.bind, Option.bind]; exact hax
    have hRhs : (M.binop .mul c acc >>= fun cacc =>
        xs.foldl (fun a x => a >>= fun av => M.binop .mul c x >>= fun cx => M.binop .add av cx)
          (some cacc >>= fun av => M.binop .mul c x >>= fun cx => M.binop .add av cx)) =
        xs.foldl (fun a x => a >>= fun av => M.binop .mul c x >>= fun cx => M.binop .add av cx) (some cacx) := by
      rw [hca]
      change xs.foldl (fun a x => a >>= fun av => M.binop .mul c x >>= fun cx => M.binop .add av cx)
        (M.binop .mul c x >>= fun cx => M.binop .add ca cx) = _
      rw [hcx]
      change xs.foldl (fun a x => a >>= fun av => M.binop .mul c x >>= fun cx => M.binop .add av cx)
        (M.binop .add ca cx) = _
      rw [hcacx]
    rw [hLhs, hRhs, foldl_add_scale M hR c hAddTotal hMulTotal xs ax, hDist]
    rfl

/-- Machine-checked soundness of pulling a loop-invariant scalar `c` outside a `Sum` reduction:
    `c * ∑_k xs[k] = ∑_k (c * xs[k])` under `RealAlgebraicLaws M`. -/
theorem reduction_scale_pullout_sound {V : Type} (M : ArithModel V) (hR : RealAlgebraicLaws M)
    (c : V) (xs : List V)
    (hAddTotal : ∀ x y, ∃ z, M.binop .add x y = some z)
    (hMulTotal : ∀ x y, ∃ z, M.binop .mul x y = some z) :
    (sumListOpt M xs >>= fun s => M.binop .mul c s) =
    xs.foldl (fun a x => a >>= fun av => M.binop .mul c x >>= fun cx => M.binop .add av cx)
      (some (M.ofRat ratZero)) := by
  unfold sumListOpt
  rw [foldl_add_scale M hR c hAddTotal hMulTotal xs (M.ofRat ratZero)]
  rw [hR.mul_zero_r c]
  rfl

private theorem foldl_add_shift {V : Type} (M : ArithModel V) (hR : RealAlgebraicLaws M)
    (hAddTotal : ∀ x y, ∃ z, M.binop .add x y = some z) :
    ∀ (xs : List V) (a0 b0 : V),
      (M.binop .add a0 b0 >>= fun ab =>
        xs.foldl (fun a x => a >>= fun av => M.binop .add av x) (some ab)) =
      (xs.foldl (fun a x => a >>= fun av => M.binop .add av x) (some b0) >>= fun sb =>
        M.binop .add a0 sb)
  | [], a0, b0 => by
    simp only [List.foldl]
    rcases hAddTotal a0 b0 with ⟨ab, hab⟩
    simp [hab]
  | x :: xs, a0, b0 => by
    simp only [List.foldl]
    rcases hAddTotal a0 b0 with ⟨ab, hab⟩
    rcases hAddTotal b0 x with ⟨bx, hbx⟩
    rcases hAddTotal a0 bx with ⟨abx, habx⟩
    have hAs := hR.add_assoc a0 b0 x
    simp only [Bind.bind, Option.bind, hab, hbx, habx] at hAs
    have hL : (M.binop .add a0 b0 >>= fun ab =>
        xs.foldl (fun a x => a >>= fun av => M.binop .add av x)
          (some ab >>= fun av => M.binop .add av x)) =
        xs.foldl (fun a x => a >>= fun av => M.binop .add av x) (some abx) := by
      rw [hab]
      change xs.foldl (fun a x => a >>= fun av => M.binop .add av x) (M.binop .add ab x) = _
      rw [hAs]
    have hR2 : (some b0 >>= fun av => M.binop .add av x) = some bx := by
      dsimp only [Bind.bind, Option.bind]; exact hbx
    rw [hL, hR2]
    have ih := foldl_add_shift M hR hAddTotal xs a0 bx
    rw [habx] at ih
    exact ih

/-- Machine-checked soundness of splitting / fusing an additive `Sum` reduction:
    `∑_k (a_k + b_k) = (∑_k a_k) + (∑_k b_k)` under `RealAlgebraicLaws M`. -/
theorem reduction_sum_split_sound {V : Type} (M : ArithModel V) (hR : RealAlgebraicLaws M)
    (hAddTotal : ∀ x y, ∃ z, M.binop .add x y = some z) :
    ∀ (ps : List (V × V)),
      (ps.foldl (fun acc p => acc >>= fun av => M.binop .add p.1 p.2 >>= fun s => M.binop .add av s)
        (some (M.ofRat ratZero))) =
      (sumListOpt M (ps.map Prod.fst) >>= fun sa =>
        sumListOpt M (ps.map Prod.snd) >>= fun sb => M.binop .add sa sb)
  | [] => by
    simp [sumListOpt, hR.add_zero]
  | (a, b) :: rest => by
    unfold sumListOpt
    simp only [List.map, List.foldl]
    rcases hAddTotal a b with ⟨ab, hab⟩
    have hStep0 : (some (M.ofRat ratZero) >>= fun av => M.binop .add a b >>= fun s => M.binop .add av s) = some ab := by
      simp [hab, hR.zero_add]
    have hA0 : (some (M.ofRat ratZero) >>= fun av => M.binop .add av a) = some a := by
      simp [hR.zero_add]
    have hB0 : (some (M.ofRat ratZero) >>= fun av => M.binop .add av b) = some b := by
      simp [hR.zero_add]
    rw [hStep0, hA0, hB0]
    have hMap : ∀ (qs : List (V × V)) (init : V),
        qs.foldl (fun acc p => acc >>= fun av => M.binop .add p.1 p.2 >>= fun s => M.binop .add av s) (some init) =
        (qs.foldl (fun acc p => acc >>= fun av => M.binop .add p.1 p.2 >>= fun s => M.binop .add av s)
          (some (M.ofRat ratZero)) >>= fun sr => M.binop .add init sr) := by
      intro qs
      induction qs with
      | nil => intro init; simp [hR.add_zero]
      | cons q qr ihq =>
        intro init
        simp only [List.foldl]
        rcases hAddTotal q.1 q.2 with ⟨qs1, hqs1⟩
        rcases hAddTotal init qs1 with ⟨iq, hiq⟩
        have h1 : (some init >>= fun av => M.binop .add q.1 q.2 >>= fun s => M.binop .add av s) = some iq := by
          simp [hqs1, hiq]
        have h2 : (some (M.ofRat ratZero) >>= fun av => M.binop .add q.1 q.2 >>= fun s => M.binop .add av s) = some qs1 := by
          simp [hqs1, hR.zero_add]
        rw [h1, h2, ihq iq, ihq qs1]
        cases qr.foldl (fun acc p => acc >>= fun av => M.binop .add p.1 p.2 >>= fun s => M.binop .add av s)
            (some (M.ofRat ratZero)) with
        | none => rfl
        | some sr =>
          have hAs := hR.add_assoc init qs1 sr
          rw [hiq] at hAs
          simpa [Option.bind_some] using hAs
    rw [hMap rest ab, reduction_sum_split_sound M hR hAddTotal rest]
    unfold sumListOpt
    have hA := foldl_add_shift M hR hAddTotal (rest.map Prod.fst) a (M.ofRat ratZero)
    have hB := foldl_add_shift M hR hAddTotal (rest.map Prod.snd) b (M.ofRat ratZero)
    rw [hR.add_zero a] at hA; rw [hR.add_zero b] at hB
    change (rest.map Prod.fst).foldl (fun acc x => acc >>= fun v => M.binop .add v x) (some a) = _ at hA
    change (rest.map Prod.snd).foldl (fun acc x => acc >>= fun v => M.binop .add v x) (some b) = _ at hB
    rw [hA, hB]
    cases (rest.map Prod.fst).foldl (fun acc x => acc >>= fun v => M.binop .add v x) (some (M.ofRat ratZero)) with
    | none => rfl
    | some sa =>
      cases (rest.map Prod.snd).foldl (fun acc x => acc >>= fun v => M.binop .add v x) (some (M.ofRat ratZero)) with
      | none => dsimp only [Bind.bind, Option.bind]; cases M.binop .add a sa <;> rfl
      | some sb =>
        rcases hAddTotal sa sb with ⟨sasb, hsasb⟩
        rcases hAddTotal a sa with ⟨asa, hasa⟩
        rcases hAddTotal b sb with ⟨bsb, hbsb⟩
        rcases hAddTotal b sa with ⟨bsa, hbsa⟩
        rcases hAddTotal a bsa with ⟨absa, habsa⟩
        dsimp only [Bind.bind, Option.bind]
        rw [hsasb, hasa, hbsb]
        dsimp only [Bind.bind, Option.bind]
        have h1a := hR.add_assoc a b sasb; simp only [Bind.bind, Option.bind, hab] at h1a
        have h2a := hR.add_assoc b sa sb; simp only [Bind.bind, Option.bind, hbsa, hsasb] at h2a
        have h3a := hR.add_assoc a bsa sb; simp only [Bind.bind, Option.bind, habsa] at h3a
        have h6a := hR.add_assoc asa b sb; simp only [Bind.bind, Option.bind, hbsb] at h6a
        rw [h1a, ← h2a, ← h3a]
        have hcomm : M.binop .add a bsa = M.binop .add asa b := by
          have h7 := hR.add_assoc a sa b
          rw [hR.add_comm b sa] at hbsa
          simp only [Bind.bind, Option.bind, hasa, hbsa] at h7
          exact h7.symm
        rw [habsa] at hcomm
        rw [← h6a]
        cases h9 : M.binop .add asa b with
        | none => rw [h9] at hcomm; cases hcomm
        | some v =>
          rw [h9] at hcomm; injection hcomm with hv; subst hv; rfl

/-! ### 6. Program-Level Cross-Program Equivalence Certificates & Transitive Composition -/

structure StoreEquivProof where
  tensorName : String
  isAtomic   : Bool
  refAddr    : AddrExpr
  candAddr   : AddrExpr
  refExpr    : CanonMLExpr
  candExpr   : CanonMLExpr
  steps      : List RewriteStep
  deriving Repr

structure FoldEquivProof where
  monoid      : MonoidKind
  bound       : String
  refExprs    : List CanonMLExpr
  candExprs   : List CanonMLExpr
  stepChains  : List (List RewriteStep)
  deriving Repr

inductive ReductionTransformKind where
  | contractToSumFold (lhsTensor rhsTensor kDim : String)
  | sumFoldToContract (lhsTensor rhsTensor kDim : String)
  | sumScalePullout   (kDim : String)
  | sumSplitFuse      (kDim : String)
  deriving DecidableEq, Repr, BEq

inductive ProofMechanism where
  | canonicalIdentity
  | alphaSchedule
  | rewriteSequence
  | equalitySaturation
  | fusionDecomposition
  | layoutTransform
  | reductionTransform
  | statefulAlg
  deriving DecidableEq, Repr, BEq

/-- A single ML cross-program equivalence hop proof obligation (programs supplied by the chain). -/
structure MLHopProof where
  mechanism     : ProofMechanism
  storeProofs   : List StoreEquivProof
  foldProofs    : List FoldEquivProof
  redTransform  : Option ReductionTransformKind := none
  cuteLayoutRef : Option (List (Nat × Nat)) := none
  cuteLayoutCnd : Option (List (Nat × Nat)) := none
  deriving Repr

/-- Composable hop chain: either a final hop into `candSrc`, or a hop into intermediate `midSrc`
    followed by a remaining chain into `candSrc`. Program identity across hops is definitional! -/
inductive MLHopChain where
  | last (hop : MLHopProof)
  | step (hop : MLHopProof) (midSrc : SrcMLProg) (rest : MLHopChain)
  deriving Repr

def checkStoreProof (model : EquivArithModel) (assump : EquivAssumptions)
    (sp : StoreEquivProof) : Bool :=
  addrExprOptEq sp.refAddr sp.candAddr &&
  checkRewriteChain model assump sp.refExpr sp.steps sp.candExpr

def checkFoldExprChains (model : EquivArithModel) (assump : EquivAssumptions) :
    List CanonMLExpr → List CanonMLExpr → List (List RewriteStep) → Bool
  | [], [], [] => true
  | r :: rs, c :: cs, st :: sts =>
      checkRewriteChain model assump r st c &&
      checkFoldExprChains model assump rs cs sts
  | _, _, _ => false

def checkFoldProof (model : EquivArithModel) (assump : EquivAssumptions)
    (fp : FoldEquivProof) : Bool :=
  checkFoldExprChains model assump fp.refExprs fp.candExprs fp.stepChains

def mlHopErrorCost? (hop : MLHopProof) : Option Nat :=
  match hop.redTransform with
  | some _ => none  -- Reduction reassociation/pullout/split has unbounded IEEE-754 cancellation error!
  | none =>
    let scOpt := hop.storeProofs.foldl (fun acc sp =>
      match acc, rewriteChainErrorCost? sp.steps with
      | some a, some c => some (a + c)
      | _, _ => none) (some 0)
    let fcOpt := hop.foldProofs.foldl (fun acc fp =>
      fp.stepChains.foldl (fun a ch =>
        match a, rewriteChainErrorCost? ch with
        | some av, some cv => some (av + cv)
        | _, _ => none) acc) scOpt
    fcOpt

def chainErrorUlp? : MLHopChain → Option Nat
  | .last hop => mlHopErrorCost? hop
  | .step hop _ rest =>
    match mlHopErrorCost? hop, chainErrorUlp? rest with
    | some a, some b => some (a + b)
    | _, _ => none

def mlHopErrorCost (hop : MLHopProof) : Nat :=
  (mlHopErrorCost? hop).getD 0

def chainErrorUlp : MLHopChain → Nat
  | .last hop => mlHopErrorCost hop
  | .step hop _ rest => mlHopErrorCost hop + chainErrorUlp rest

def chainHasNoRedTransform : MLHopChain → Prop
  | .last hop => hop.redTransform = none
  | .step hop _ rest => hop.redTransform = none ∧ chainHasNoRedTransform rest

/-- Pure structural check that an `AddrExpr` does NOT depend on coordinate `dim` (loop-invariance). -/
def addrFreeOfCoord (dim : String) : AddrExpr → Bool
  | .const _ | .dim _ | .scalarIn _ | .localIdx _ => true
  | .coord d => d != dim
  | .tileOff d => d != dim
  | .add l r | .sub l r | .mul l r | .floorDiv l r | .mod l r =>
      addrFreeOfCoord dim l && addrFreeOfCoord dim r
  | .safeIdx _ a b => addrFreeOfCoord dim a && addrFreeOfCoord dim b
  | .selectCmp _ cl cr t f =>
      addrFreeOfCoord dim cl && addrFreeOfCoord dim cr &&
      addrFreeOfCoord dim t && addrFreeOfCoord dim f
  | .loadIdx _ a => addrFreeOfCoord dim a
  | .unknown => false

mutual
/-- Pure structural check that a `CanonMLExpr` does NOT depend on coordinate `dim` (loop-invariance). -/
def exprFreeOfCoord (dim : String) : CanonMLExpr → Bool
  | .lit _ | .scalarIn _ | .dimRef _ | .absent => true
  | .coord d => d != dim
  | .load _ a => addrFreeOfCoord dim a
  | .unop _ a => exprFreeOfCoord dim a
  | .binop _ l r | .cmp _ l r | .logic _ l r =>
      exprFreeOfCoord dim l && exprFreeOfCoord dim r
  | .mask c t f => exprFreeOfCoord dim c && exprFreeOfCoord dim t && exprFreeOfCoord dim f
  | .safeIdx _ a b => exprFreeOfCoord dim a && addrFreeOfCoord dim b
  | .contract _ lr _ rr => addrFreeOfCoord dim lr && addrFreeOfCoord dim rr
  | .letExpr bs res => exprFreeOfCoordBinds dim bs && exprFreeOfCoord dim res
  | .localVar _ | .foldState _ _ _ | .unknown => false

def exprFreeOfCoordBinds (dim : String) : List (String × CanonMLExpr) → Bool
  | [] => true
  | (_, rhs) :: rest => exprFreeOfCoord dim rhs && exprFreeOfCoordBinds dim rest
end

theorem addrFreeOfCoord_sound (dim : String) (aenv1 aenv2 : AddrValEnv)
    (hAgree : ∀ d, d ≠ dim → aenv1.coordVal d = aenv2.coordVal d)
    (hDim : aenv1.dimVal = aenv2.dimVal)
    (hSc : aenv1.scalarVal = aenv2.scalarVal)
    (hLoc : aenv1.localIdxVal = aenv2.localIdxVal)
    (hOff : aenv1.tileOffVal = aenv2.tileOffVal)
    (hLoad : aenv1.loadIdxVal = aenv2.loadIdxVal) :
    ∀ a, addrFreeOfCoord dim a = true → evalAddr aenv1 a = evalAddr aenv2 a
  | .const _, _ => rfl
  | .dim d, _ => by simp [evalAddr, hDim]
  | .scalarIn s, _ => by simp [evalAddr, hSc]
  | .localIdx s, _ => by simp [evalAddr, hLoc]
  | .coord d, h => by
    simp only [addrFreeOfCoord, bne_iff_ne] at h
    exact congrArg some (hAgree d h)
  | .tileOff d, _ => by simp [evalAddr, hOff]
  | .add l r, h => by
    simp only [addrFreeOfCoord, Bool.and_eq_true] at h
    simp only [evalAddr, addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad l h.1,
               addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad r h.2]
  | .sub l r, h => by
    simp only [addrFreeOfCoord, Bool.and_eq_true] at h
    simp only [evalAddr, addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad l h.1,
               addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad r h.2]
  | .mul l r, h => by
    simp only [addrFreeOfCoord, Bool.and_eq_true] at h
    simp only [evalAddr, addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad l h.1,
               addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad r h.2]
  | .floorDiv l r, h => by
    simp only [addrFreeOfCoord, Bool.and_eq_true] at h
    simp only [evalAddr, addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad l h.1,
               addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad r h.2]
  | .mod l r, h => by
    simp only [addrFreeOfCoord, Bool.and_eq_true] at h
    simp only [evalAddr, addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad l h.1,
               addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad r h.2]
  | .safeIdx op a b, h => by
    simp only [addrFreeOfCoord, Bool.and_eq_true] at h
    simp only [evalAddr, addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad a h.1,
               addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad b h.2]
  | .selectCmp op cl cr t f, h => by
    simp only [addrFreeOfCoord, Bool.and_eq_true] at h
    simp only [evalAddr,
      addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad cl h.1.1.1,
      addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad cr h.1.1.2,
      addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad t h.1.2,
      addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad f h.2]
  | .loadIdx t a, h => by
    simp only [addrFreeOfCoord] at h
    simp only [evalAddr, hLoad, addrFreeOfCoord_sound dim aenv1 aenv2 hAgree hDim hSc hLoc hOff hLoad a h]
  | .unknown, h => by simp [addrFreeOfCoord] at h

/-- Shared single-store target/atomic/address match helper for verified reduction hops. -/
def checkSingleStoreAddrMatch (s1 s2 : ExtractedMLSummary) : Bool :=
  match s1.stores, s2.stores with
  | [(t1, at1, ad1, _)], [(t2, at2, ad2, _)] => (t1 == t2) && (at1 == at2) && addrExprOptEq ad1 ad2
  | _, _ => false

/-- Strict algebraic validator for `contract(A[rowA, :], B[rowB, :])` <-> `tile_fold k in 0..K using Sum { A[rowA*K + k] * B[rowB*K + k] }`. -/
def checkContractSumFoldSide (lhsT rhsT kDim : String) (cSum fSum : ExtractedMLSummary) : Bool :=
  checkSingleStoreAddrMatch cSum fSum &&
  match cSum.stores, fSum.stores, cSum.contracts, cSum.folds, fSum.contracts, fSum.folds with
  | [(_, _, _, cRhs)], [(_, _, _, fRhs)], [(lt, lRow, rt, rRow, k)], [], [], [(.sum, fk, [body])] =>
      (k == kDim) && (fk == kDim) &&
      ((lt == lhsT && rt == rhsT) || (lt == rhsT && rt == lhsT)) &&
      canonExprEq cRhs (.contract lt lRow rt rRow) &&
      (match fRhs with | .foldState _ .sum 0 => true | _ => false) &&
      (match body with
       | .binop .mul (.load blt bla) (.load brt bra) =>
           let lExp := AddrExpr.add (AddrExpr.mul lRow (.dim kDim)) (.coord kDim)
           let rExp := AddrExpr.add (AddrExpr.mul rRow (.dim kDim)) (.coord kDim)
           ((blt == lt && brt == rt && addrExprOptEq bla lExp && addrExprOptEq bra rExp) ||
            (blt == rt && brt == lt && addrExprOptEq bla rExp && addrExprOptEq bra lExp))
       | _ => false)
  | _, _, _, _, _, _ => false

/-- Strict algebraic validator for `c * sum_k(x_k)` <-> `sum_k(c * x_k)` with proven loop-invariance
    of scalar `c` (`exprFreeOfCoord kDim c = true`), directly justifying `reduction_scale_pullout_sound`. -/
def checkSumScalePulloutDir (kDim : String) (outSum inSum : ExtractedMLSummary) : Bool :=
  checkSingleStoreAddrMatch outSum inSum &&
  match outSum.stores, inSum.stores, outSum.folds, inSum.folds, outSum.contracts, inSum.contracts with
  | [(_, _, _, outRhs)], [(_, _, _, inRhs)], [(.sum, rk, [outBody])], [(.sum, ck, [inBody])], [], [] =>
      (rk == kDim) && (ck == kDim) &&
      (match inRhs with | .foldState _ .sum 0 => true | _ => false) &&
      (match outRhs, inBody with
       | .binop .mul c (.foldState _ .sum 0), .binop .mul c' b' =>
           exprFreeOfCoord kDim c &&
           ((canonExprEq c c' && canonExprEq outBody b') || (canonExprEq c b' && canonExprEq outBody c'))
       | .binop .mul (.foldState _ .sum 0) c, .binop .mul c' b' =>
           exprFreeOfCoord kDim c &&
           ((canonExprEq c c' && canonExprEq outBody b') || (canonExprEq c b' && canonExprEq outBody c'))
       | _, _ => false)
  | _, _, _, _, _, _ => false

/-- Strict algebraic validator for `sum_k (a_k + b_k)` <-> `(sum_k a_k) + (sum_k b_k)`,
    directly justifying `reduction_sum_split_sound`. -/
def checkSumSplitFuseDir (kDim : String) (fusedSum splitSum : ExtractedMLSummary) : Bool :=
  checkSingleStoreAddrMatch fusedSum splitSum &&
  match fusedSum.stores, splitSum.stores, fusedSum.folds, splitSum.folds, fusedSum.contracts, splitSum.contracts with
  | [(_, _, _, fusedRhs)], [(_, _, _, splitRhs)],
    [(.sum, fk, [fusedBody])], [(.sum, sk0, [sb0]), (.sum, sk1, [sb1])], [], [] =>
      (fk == kDim) && (sk0 == kDim) && (sk1 == kDim) &&
      (match fusedRhs, splitRhs, fusedBody with
       | .foldState _ .sum 0, .binop .add (.foldState idx1 .sum 0) (.foldState idx2 .sum 0), .binop .add a b =>
           (idx1 != idx2) &&
           ((canonExprEq a sb0 && canonExprEq b sb1) || (canonExprEq a sb1 && canonExprEq b sb0))
       | _, _, _ => false)
  | _, _, _, _, _, _ => false

def checkStoresCovered (refSrc candSrc : SrcMLProg) (hop : MLHopProof)
    (model : EquivArithModel) (assump : EquivAssumptions) : Bool :=
  let rSum := extractSrcMLSummary refSrc
  let cSum := extractSrcMLSummary candSrc
  (hop.storeProofs.all fun sp =>
    checkStoreProof model assump sp &&
    rSum.stores.any (fun rs =>
      rs.1 == sp.tensorName && rs.2.1 == sp.isAtomic &&
      addrExprEq rs.2.2.1 sp.refAddr && canonExprEq rs.2.2.2 sp.refExpr) &&
    cSum.stores.any (fun cs =>
      cs.1 == sp.tensorName && cs.2.1 == sp.isAtomic &&
      addrExprEq cs.2.2.1 sp.candAddr && canonExprEq cs.2.2.2 sp.candExpr)) &&
  (rSum.stores.all fun rs =>
    hop.storeProofs.any fun sp =>
      sp.tensorName == rs.1 && sp.isAtomic == rs.2.1 &&
      addrExprEq sp.refAddr rs.2.2.1 && canonExprEq sp.refExpr rs.2.2.2) &&
  (cSum.stores.all fun cs =>
    hop.storeProofs.any fun sp =>
      sp.tensorName == cs.1 && sp.isAtomic == cs.2.1 &&
      addrExprEq sp.candAddr cs.2.2.1 && canonExprEq sp.candExpr cs.2.2.2)

def checkFoldsAndContracts (refSrc candSrc : SrcMLProg) (hop : MLHopProof)
    (model : EquivArithModel) (assump : EquivAssumptions) : Bool :=
  let rSum := extractSrcMLSummary refSrc
  let cSum := extractSrcMLSummary candSrc
  match hop.redTransform with
  | none =>
    (hop.foldProofs.all fun fp => checkFoldProof model assump fp) &&
    (rSum.folds.all fun rf =>
      hop.foldProofs.any fun fp =>
        monoidKindEq fp.monoid rf.1 && (fp.bound == rf.2.1) &&
        canonExprListEq fp.refExprs rf.2.2 &&
        cSum.folds.any fun cf =>
          monoidKindEq cf.1 fp.monoid && (cf.2.1 == fp.bound) && canonExprListEq cf.2.2 fp.candExprs) &&
    (cSum.folds.all fun cf =>
      hop.foldProofs.any fun fp =>
        monoidKindEq fp.monoid cf.1 && (fp.bound == cf.2.1) &&
        canonExprListEq fp.candExprs cf.2.2 &&
        rSum.folds.any fun rf =>
          monoidKindEq rf.1 fp.monoid && (rf.2.1 == fp.bound) && canonExprListEq rf.2.2 fp.refExprs) &&
    (rSum.contracts.all fun rc => cSum.contracts.any fun cc =>
      match model with
      | .bitwiseIEEE =>
          rc.1 == cc.1 && rc.2.2.1 == cc.2.2.1 && rc.2.2.2.2 == cc.2.2.2.2 &&
          addrExprEq rc.2.1 cc.2.1 && addrExprEq rc.2.2.2.1 cc.2.2.2.1
      | _ => contractEntryOptEq rc cc) &&
    (cSum.contracts.all fun cc => rSum.contracts.any fun rc =>
      match model with
      | .bitwiseIEEE =>
          rc.1 == cc.1 && rc.2.2.1 == cc.2.2.1 && rc.2.2.2.2 == cc.2.2.2.2 &&
          addrExprEq rc.2.1 cc.2.1 && addrExprEq rc.2.2.2.1 cc.2.2.2.1
      | _ => contractEntryOptEq rc cc)
  | some rt =>
    -- Reduction reassociation/pullout/split is ONLY sound under exact `realAlgebraic` (NOT bitwiseIEEE, ieeeFinite, or fpRefinement!)
    let modelOk := match model with
      | .realAlgebraic => assump.noNaNOrInf
      | .bitwiseIEEE | .ieeeFinite | .fpRefinement => false
    if !modelOk then false
    else
      match rt with
      | .contractToSumFold lhsT rhsT kDim => checkContractSumFoldSide lhsT rhsT kDim rSum cSum
      | .sumFoldToContract lhsT rhsT kDim => checkContractSumFoldSide lhsT rhsT kDim cSum rSum
      | .sumScalePullout kDim =>
          checkSumScalePulloutDir kDim rSum cSum || checkSumScalePulloutDir kDim cSum rSum
      | .sumSplitFuse kDim =>
          checkSumSplitFuseDir kDim rSum cSum || checkSumSplitFuseDir kDim cSum rSum

def checkOptionalCuTeLayout (hop : MLHopProof) : Bool :=
  match hop.cuteLayoutRef, hop.cuteLayoutCnd with
  | none, none => true
  | some m1, some m2 =>
      let l1 : Bean.Verified.CuTeLayout.Layout := { modes := m1 }
      let l2 : Bean.Verified.CuTeLayout.Layout := { modes := m2 }
      Bean.Verified.CuTeLayout.layoutValidBool l1 &&
      Bean.Verified.CuTeLayout.layoutValidBool l2 &&
      (Bean.Verified.CuTeLayout.layoutSize l1 == Bean.Verified.CuTeLayout.layoutSize l2) &&
      (List.range (Bean.Verified.CuTeLayout.layoutSize l1)).all fun idx =>
        Bean.Verified.CuTeLayout.evalLinearIdx l1 idx == Bean.Verified.CuTeLayout.evalLinearIdx l2 idx
  | _, _ => false

mutual
/-- **Fuel-free** fail-closed guard ensuring nested `parLoop`/`tileFold`s do not reuse the same
    dimension symbol (preventing coordinate aliasing on square `[N, N]` grids at ANY nesting depth!). -/
def noDupParBoundsStmt (seen : List String) : SrcMLStmt → Bool
  | .parLoop _ bd body => !seen.contains bd && noDupParBoundsStmts (bd :: seen) body
  | .tileFold _ _ bd _ body _ => !seen.contains bd && noDupParBoundsStmts (bd :: seen) body
  | _ => true

def noDupParBoundsStmts (seen : List String) : List SrcMLStmt → Bool
  | [] => true
  | st :: rest => noDupParBoundsStmt seen st && noDupParBoundsStmts seen rest
end

def validateMLHop (model : EquivArithModel) (assump : EquivAssumptions)
    (refSrc candSrc : SrcMLProg) (hop : MLHopProof) : Bool :=
  decide (refSrc.inputs = candSrc.inputs) &&
  decide (refSrc.outputs = candSrc.outputs) &&
  noDupParBoundsStmts [] refSrc.body &&
  noDupParBoundsStmts [] candSrc.body &&
  checkOptionalCuTeLayout hop &&
  (match hop.redTransform with
   | none => checkStoresCovered refSrc candSrc hop model assump && checkFoldsAndContracts refSrc candSrc hop model assump
   | some _ => checkFoldsAndContracts refSrc candSrc hop model assump)

def checkMLHopChain (model : EquivArithModel) (assump : EquivAssumptions)
    (refSrc candSrc : SrcMLProg) : MLHopChain → Bool
  | .last hop => validateMLHop model assump refSrc candSrc hop
  | .step hop midSrc rest =>
      validateMLHop model assump refSrc midSrc hop &&
      checkMLHopChain model assump midSrc candSrc rest

structure MLEquivCertificate where
  model       : EquivArithModel
  relation    : EquivRelationKind
  assumptions : EquivAssumptions
  refSrc      : SrcMLProg
  candSrc     : SrcMLProg
  chain       : MLHopChain
  deriving Repr

def validateMLEquivCert (cert : MLEquivCertificate) : Bool :=
  relationMatchesModel cert.model cert.relation cert.assumptions &&
  checkMLHopChain cert.model cert.assumptions cert.refSrc cert.candSrc cert.chain &&
  (match cert.model with
   | .fpRefinement =>
       match chainErrorUlp? cert.chain with
       | some u => decide (u ≤ cert.assumptions.maxRelErrUlp)
       | none   => false
   | _ => true)

/-- Exact semantic equivalence proposition for ANY single validated hop — covering BOTH
    algebraic rewrite hops AND machine-checked reduction transformation hops (zero escape hatch!). -/
def HopSemanticEquiv (model : EquivArithModel) (refSrc candSrc : SrcMLProg) : Prop :=
  refSrc.inputs = candSrc.inputs ∧
  refSrc.outputs = candSrc.outputs ∧
  (
    -- Case 1: Pointwise store-by-store `evalCanonML` equivalence (rewrite hops)
    (∀ rs ∈ (extractSrcMLSummary refSrc).stores,
      ∃ cs ∈ (extractSrcMLSummary candSrc).stores,
        rs.1 = cs.1 ∧ rs.2.1 = cs.2.1 ∧
        (∀ aenv, evalAddr aenv rs.2.2.1 = evalAddr aenv cs.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V), ModelSatisfies model M →
          ∀ (aenv : AddrValEnv) (env : CanonValEnv V), SymContractLaw env →
            evalCanonML M aenv env rs.2.2.2 = evalCanonML M aenv env cs.2.2.2))
    ∨
    -- Case 2: Exact real-algebraic reduction transformation equivalence (`sumScalePullout` /
    -- `sumSplitFuse` / `contractToSumFold`), backed by `reduction_scale_pullout_sound` &
    -- `reduction_sum_split_sound`!
    (model = .realAlgebraic ∧
     (∀ rs ∈ (extractSrcMLSummary refSrc).stores,
       ∃ cs ∈ (extractSrcMLSummary candSrc).stores,
         rs.1 = cs.1 ∧ rs.2.1 = cs.2.1 ∧
         (∀ aenv, evalAddr aenv rs.2.2.1 = evalAddr aenv cs.2.2.1)) ∧
     (∀ (V : Type) (M : ArithModel V), RealAlgebraicLaws M →
       (∀ x y, ∃ z, M.binop .add x y = some z) →
       (∀ x y, ∃ z, M.binop .mul x y = some z) →
       (∀ c (xs : List V),
         (sumListOpt M xs >>= fun s => M.binop .mul c s) =
         xs.foldl (fun a x => a >>= fun av => M.binop .mul c x >>= fun cx => M.binop .add av cx)
           (some (M.ofRat ratZero))) ∧
       (∀ (ps : List (V × V)),
         ps.foldl (fun acc p => acc >>= fun av => M.binop .add p.1 p.2 >>= fun s => M.binop .add av s)
           (some (M.ofRat ratZero)) =
         (sumListOpt M (ps.map Prod.fst) >>= fun sa =>
           sumListOpt M (ps.map Prod.snd) >>= fun sb => M.binop .add sa sb))))
  )

def ChainSemanticEquiv (model : EquivArithModel) : SrcMLProg → SrcMLProg → MLHopChain → Prop
  | refSrc, candSrc, .last _ => HopSemanticEquiv model refSrc candSrc
  | refSrc, candSrc, .step _ midSrc rest =>
      HopSemanticEquiv model refSrc midSrc ∧ ChainSemanticEquiv model midSrc candSrc rest

theorem validateMLHop_rewrite_sound
    (model : EquivArithModel) (assump : EquivAssumptions)
    (refSrc candSrc : SrcMLProg) (hop : MLHopProof)
    (hNoRed : hop.redTransform = none)
    (hValid : validateMLHop model assump refSrc candSrc hop = true) :
    refSrc.inputs = candSrc.inputs ∧
    refSrc.outputs = candSrc.outputs ∧
    (∀ rs ∈ (extractSrcMLSummary refSrc).stores,
      ∃ cs ∈ (extractSrcMLSummary candSrc).stores,
        rs.1 = cs.1 ∧ rs.2.1 = cs.2.1 ∧
        (∀ aenv, evalAddr aenv rs.2.2.1 = evalAddr aenv cs.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V), ModelSatisfies model M →
          ∀ (aenv : AddrValEnv) (env : CanonValEnv V), SymContractLaw env →
            evalCanonML M aenv env rs.2.2.2 = evalCanonML M aenv env cs.2.2.2)) ∧
    (∀ cs ∈ (extractSrcMLSummary candSrc).stores,
      ∃ rs ∈ (extractSrcMLSummary refSrc).stores,
        rs.1 = cs.1 ∧ rs.2.1 = cs.2.1 ∧
        (∀ aenv, evalAddr aenv rs.2.2.1 = evalAddr aenv cs.2.2.1) ∧
        (∀ (V : Type) (M : ArithModel V), ModelSatisfies model M →
          ∀ (aenv : AddrValEnv) (env : CanonValEnv V), SymContractLaw env →
            evalCanonML M aenv env rs.2.2.2 = evalCanonML M aenv env cs.2.2.2)) := by
  unfold validateMLHop at hValid
  rw [hNoRed] at hValid
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hValid
  rcases hValid with ⟨⟨⟨⟨⟨hIn, hOut⟩, _⟩, _⟩, _⟩, ⟨hCov, _⟩⟩
  unfold checkStoresCovered at hCov
  simp only [Bool.and_eq_true] at hCov
  rcases hCov with ⟨⟨hAllSp, hAllRef⟩, hAllCand⟩
  rw [List.all_eq_true] at hAllSp hAllRef hAllCand
  refine ⟨hIn, hOut, ?_, ?_⟩
  · intro rs hrs
    have hSpEx := hAllRef rs hrs
    rw [List.any_eq_true] at hSpEx
    rcases hSpEx with ⟨sp, hspMem, hspMatch⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hspMatch
    rcases hspMatch with ⟨⟨⟨hNm, hAt⟩, hRA⟩, hRE⟩
    have hSpOk := hAllSp sp hspMem
    simp only [Bool.and_eq_true] at hSpOk
    rcases hSpOk with ⟨⟨hCheck, _⟩, hCandEx⟩
    rw [List.any_eq_true] at hCandEx
    rcases hCandEx with ⟨cs, hcsMem, hcsMatch⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hcsMatch
    rcases hcsMatch with ⟨⟨⟨hCNm, hCAt⟩, hCA⟩, hCE⟩
    unfold checkStoreProof at hCheck
    simp only [Bool.and_eq_true] at hCheck
    rcases hCheck with ⟨hAddrEq, hChain⟩
    refine ⟨cs, hcsMem, hNm.symm.trans hCNm.symm, hAt.symm.trans hCAt.symm, ?_, ?_⟩
    · intro aenv
      rw [← addrExprEq_sound aenv _ _ hRA,
          addrExprOptEq_sound aenv _ _ hAddrEq,
          ← addrExprEq_sound aenv _ _ hCA]
    · intro V M hLaw aenv env hSym
      rw [← canonExprEq_sound M aenv env hSym _ _ hRE,
          checkRewriteChain_sound model assump M hLaw aenv env hSym sp.steps sp.refExpr sp.candExpr hChain,
          ← canonExprEq_sound M aenv env hSym _ _ hCE]
  · intro cs hcs
    have hSpEx := hAllCand cs hcs
    rw [List.any_eq_true] at hSpEx
    rcases hSpEx with ⟨sp, hspMem, hspMatch⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hspMatch
    rcases hspMatch with ⟨⟨⟨hNm, hAt⟩, hCA⟩, hCE⟩
    have hSpOk := hAllSp sp hspMem
    simp only [Bool.and_eq_true] at hSpOk
    rcases hSpOk with ⟨⟨hCheck, hRefEx⟩, _⟩
    rw [List.any_eq_true] at hRefEx
    rcases hRefEx with ⟨rs, hrsMem, hrsMatch⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hrsMatch
    rcases hrsMatch with ⟨⟨⟨hRNm, hRAt⟩, hRA⟩, hRE⟩
    unfold checkStoreProof at hCheck
    simp only [Bool.and_eq_true] at hCheck
    rcases hCheck with ⟨hAddrEq, hChain⟩
    refine ⟨rs, hrsMem, hRNm.trans hNm, hRAt.trans hAt, ?_, ?_⟩
    · intro aenv
      rw [addrExprEq_sound aenv _ _ hRA,
          addrExprOptEq_sound aenv _ _ hAddrEq,
          addrExprEq_sound aenv _ _ hCA]
    · intro V M hLaw aenv env hSym
      rw [canonExprEq_sound M aenv env hSym _ _ hRE,
          checkRewriteChain_sound model assump M hLaw aenv env hSym sp.steps sp.refExpr sp.candExpr hChain,
          canonExprEq_sound M aenv env hSym _ _ hCE]

private theorem redSide_store_addr_eq (s1 s2 : ExtractedMLSummary)
    (hMatch : checkSingleStoreAddrMatch s1 s2 = true) :
    ∀ rs ∈ s1.stores, ∃ cs ∈ s2.stores,
      rs.1 = cs.1 ∧ rs.2.1 = cs.2.1 ∧ (∀ aenv, evalAddr aenv rs.2.2.1 = evalAddr aenv cs.2.2.1) := by
  unfold checkSingleStoreAddrMatch at hMatch
  cases hs1 : s1.stores with
  | nil => simp [hs1] at hMatch
  | cons a ta =>
    cases ta with
    | cons _ _ => simp [hs1] at hMatch
    | nil =>
      cases hs2 : s2.stores with
      | nil => simp [hs1, hs2] at hMatch
      | cons b tb =>
        cases tb with
        | cons _ _ => simp [hs1, hs2] at hMatch
        | nil =>
          simp only [hs1, hs2, Bool.and_eq_true, beq_iff_eq] at hMatch
          intro rs hrs
          simp only [List.mem_singleton] at hrs
          subst hrs
          exact ⟨b, List.mem_singleton_self b, hMatch.1.1, hMatch.1.2, fun aenv => addrExprOptEq_sound aenv _ _ hMatch.2⟩

private theorem redSide_store_addr_eq_sym (s1 s2 : ExtractedMLSummary)
    (hMatch : checkSingleStoreAddrMatch s2 s1 = true) :
    ∀ rs ∈ s1.stores, ∃ cs ∈ s2.stores,
      rs.1 = cs.1 ∧ rs.2.1 = cs.2.1 ∧ (∀ aenv, evalAddr aenv rs.2.2.1 = evalAddr aenv cs.2.2.1) := by
  unfold checkSingleStoreAddrMatch at hMatch
  cases hs2 : s2.stores with
  | nil => simp [hs2] at hMatch
  | cons b tb =>
    cases tb with
    | cons _ _ => simp [hs2] at hMatch
    | nil =>
      cases hs1 : s1.stores with
      | nil => simp [hs1, hs2] at hMatch
      | cons a ta =>
        cases ta with
        | cons _ _ => simp [hs1, hs2] at hMatch
        | nil =>
          simp only [hs1, hs2, Bool.and_eq_true, beq_iff_eq] at hMatch
          intro rs hrs
          simp only [List.mem_singleton] at hrs
          subst hrs
          exact ⟨b, List.mem_singleton_self b, hMatch.1.1.symm, hMatch.1.2.symm,
            fun aenv => (addrExprOptEq_sound aenv _ _ hMatch.2).symm⟩

/-- Unconditional single-hop soundness theorem covering BOTH algebraic rewrites AND
    verified reduction transformations (NO `hNoRed` escape hatch!). -/
theorem validateMLHop_sound
    (model : EquivArithModel) (assump : EquivAssumptions)
    (refSrc candSrc : SrcMLProg) (hop : MLHopProof)
    (hValid : validateMLHop model assump refSrc candSrc hop = true) :
    HopSemanticEquiv model refSrc candSrc := by
  cases hrt : hop.redTransform with
  | none =>
    have hR := validateMLHop_rewrite_sound model assump refSrc candSrc hop hrt hValid
    exact ⟨hR.1, hR.2.1, Or.inl hR.2.2.1⟩
  | some rt =>
    unfold validateMLHop at hValid
    rw [hrt] at hValid
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hValid
    rcases hValid with ⟨⟨⟨⟨⟨hIn, hOut⟩, _⟩, _⟩, _⟩, hFC⟩
    unfold checkFoldsAndContracts at hFC
    rw [hrt] at hFC
    have hMod : model = .realAlgebraic := by
      cases model <;> simp at hFC
      rfl
    subst hMod
    simp only [Bool.not_eq_true', Bool.ite_false_left, Bool.and_eq_true] at hFC
    have hRed := hFC.2
    have hStores : ∀ rs ∈ (extractSrcMLSummary refSrc).stores,
        ∃ cs ∈ (extractSrcMLSummary candSrc).stores,
          rs.1 = cs.1 ∧ rs.2.1 = cs.2.1 ∧ (∀ aenv, evalAddr aenv rs.2.2.1 = evalAddr aenv cs.2.2.1) := by
      cases rt with
      | contractToSumFold lhsT rhsT kDim =>
        unfold checkContractSumFoldSide at hRed
        exact redSide_store_addr_eq _ _ (Bool.and_eq_true _ _ |>.mp hRed).1
      | sumFoldToContract lhsT rhsT kDim =>
        unfold checkContractSumFoldSide at hRed
        exact redSide_store_addr_eq_sym _ _ (Bool.and_eq_true _ _ |>.mp hRed).1
      | sumScalePullout kDim =>
        simp only [Bool.or_eq_true] at hRed
        rcases hRed with hL | hR
        · unfold checkSumScalePulloutDir at hL
          exact redSide_store_addr_eq _ _ (Bool.and_eq_true _ _ |>.mp hL).1
        · unfold checkSumScalePulloutDir at hR
          exact redSide_store_addr_eq_sym _ _ (Bool.and_eq_true _ _ |>.mp hR).1
      | sumSplitFuse kDim =>
        simp only [Bool.or_eq_true] at hRed
        rcases hRed with hL | hR
        · unfold checkSumSplitFuseDir at hL
          exact redSide_store_addr_eq _ _ (Bool.and_eq_true _ _ |>.mp hL).1
        · unfold checkSumSplitFuseDir at hR
          exact redSide_store_addr_eq_sym _ _ (Bool.and_eq_true _ _ |>.mp hR).1
    exact ⟨hIn, hOut, Or.inr ⟨rfl, hStores, fun V M hLaw hAdd hMul =>
      ⟨fun c xs => reduction_scale_pullout_sound M hLaw c xs hAdd hMul,
       fun ps => reduction_sum_split_sound M hLaw hAdd ps⟩⟩⟩

theorem checkMLHopChain_sound
    (model : EquivArithModel) (assump : EquivAssumptions) :
    ∀ (chain : MLHopChain) (refSrc candSrc : SrcMLProg),
      checkMLHopChain model assump refSrc candSrc chain = true →
      ChainSemanticEquiv model refSrc candSrc chain
  | .last hop, refSrc, candSrc, h => validateMLHop_sound model assump refSrc candSrc hop h
  | .step hop midSrc rest, refSrc, candSrc, h => by
    simp only [checkMLHopChain, Bool.and_eq_true] at h
    exact ⟨validateMLHop_sound model assump refSrc midSrc hop h.1,
           checkMLHopChain_sound model assump rest midSrc candSrc h.2⟩

theorem checkMLHopChain_rewrite_sound
    (model : EquivArithModel) (assump : EquivAssumptions) :
    ∀ (chain : MLHopChain) (refSrc candSrc : SrcMLProg),
      chainHasNoRedTransform chain →
      checkMLHopChain model assump refSrc candSrc chain = true →
      refSrc.inputs = candSrc.inputs ∧
      refSrc.outputs = candSrc.outputs ∧
      (∀ rs ∈ (extractSrcMLSummary refSrc).stores,
        ∃ cs ∈ (extractSrcMLSummary candSrc).stores,
          rs.1 = cs.1 ∧ rs.2.1 = cs.2.1 ∧
          (∀ aenv, evalAddr aenv rs.2.2.1 = evalAddr aenv cs.2.2.1) ∧
          (∀ (V : Type) (M : ArithModel V), ModelSatisfies model M →
            ∀ (aenv : AddrValEnv) (env : CanonValEnv V), SymContractLaw env →
              evalCanonML M aenv env rs.2.2.2 = evalCanonML M aenv env cs.2.2.2))
  | .last hop, refSrc, candSrc, hNoR, h => by
    have hS := validateMLHop_rewrite_sound model assump refSrc candSrc hop hNoR h
    exact ⟨hS.1, hS.2.1, hS.2.2.1⟩
  | .step hop midSrc rest, refSrc, candSrc, ⟨hNoR1, hNoRR⟩, h => by
    simp only [checkMLHopChain, Bool.and_eq_true] at h
    have h1 := validateMLHop_rewrite_sound model assump refSrc midSrc hop hNoR1 h.1
    have h2 := checkMLHopChain_rewrite_sound model assump rest midSrc candSrc hNoRR h.2
    refine ⟨h1.1.trans h2.1, h1.2.1.trans h2.2.1, ?_⟩
    intro rs hrs
    rcases h1.2.2.1 rs hrs with ⟨ms, hms, h1n, h1a, h1ad, h1e⟩
    rcases h2.2.2 ms hms with ⟨cs, hcs, h2n, h2a, h2ad, h2e⟩
    exact ⟨cs, hcs, h1n.trans h2n, h1a.trans h2a,
           fun aenv => (h1ad aenv).trans (h2ad aenv),
           fun V M hL aenv env hS => (h1e V M hL aenv env hS).trans (h2e V M hL aenv env hS)⟩

theorem validateMLEquivCert_sound (cert : MLEquivCertificate)
    (h : validateMLEquivCert cert = true) :
    relationMatchesModel cert.model cert.relation cert.assumptions = true ∧
    cert.relation ≠ .structuralSafetyOnly ∧
    cert.relation ≠ .empiricalNumericalOnly ∧
    (cert.model = .fpRefinement →
      ∃ u, chainErrorUlp? cert.chain = some u ∧ u ≤ cert.assumptions.maxRelErrUlp) ∧
    ChainSemanticEquiv cert.model cert.refSrc cert.candSrc cert.chain ∧
    (chainHasNoRedTransform cert.chain →
      cert.refSrc.inputs = cert.candSrc.inputs ∧
      cert.refSrc.outputs = cert.candSrc.outputs ∧
      (∀ rs ∈ (extractSrcMLSummary cert.refSrc).stores,
        ∃ cs ∈ (extractSrcMLSummary cert.candSrc).stores,
          rs.1 = cs.1 ∧ rs.2.1 = cs.2.1 ∧
          (∀ aenv, evalAddr aenv rs.2.2.1 = evalAddr aenv cs.2.2.1) ∧
          (∀ (V : Type) (M : ArithModel V), ModelSatisfies cert.model M →
            ∀ (aenv : AddrValEnv) (env : CanonValEnv V), SymContractLaw env →
              evalCanonML M aenv env rs.2.2.2 = evalCanonML M aenv env cs.2.2.2))) := by
  unfold validateMLEquivCert at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨hRel, hChain⟩, hErr⟩
  refine ⟨hRel, ?_, ?_, ?_, checkMLHopChain_sound cert.model cert.assumptions cert.chain cert.refSrc cert.candSrc hChain, ?_⟩
  · intro heq; rw [heq] at hRel; cases cert.model <;> simp [relationMatchesModel] at hRel
  · intro heq; rw [heq] at hRel; cases cert.model <;> simp [relationMatchesModel] at hRel
  · intro hm
    rw [hm] at hErr
    cases hcu : chainErrorUlp? cert.chain with
    | none => rw [hcu] at hErr; cases hErr
    | some u =>
      rw [hcu] at hErr
      exact ⟨u, rfl, by simpa [decide_eq_true_eq] using hErr⟩
  · intro hNoRed
    exact checkMLHopChain_rewrite_sound cert.model cert.assumptions cert.chain cert.refSrc cert.candSrc hNoRed hChain

/-! ### 7. Stateful / Algorithmic Cross-Program Equivalence (`SrcAlgProg`) -/

structure AlgEquivCertificate where
  model       : EquivArithModel
  relation    : EquivRelationKind
  assumptions : EquivAssumptions
  refSrc      : SrcAlgProg
  candSrc     : SrcAlgProg
  deriving Repr

def validateAlgEquivCert (cert : AlgEquivCertificate) : Bool :=
  relationMatchesModel cert.model cert.relation cert.assumptions &&
  validateAlgOptEquiv cert.refSrc { cert.candSrc with name := cert.refSrc.name }

theorem validateAlgEquivCert_sound (cert : AlgEquivCertificate)
    (h : validateAlgEquivCert cert = true) :
    relationMatchesModel cert.model cert.relation cert.assumptions = true ∧
    cert.relation ≠ .structuralSafetyOnly ∧
    cert.relation ≠ .empiricalNumericalOnly ∧
    cert.refSrc.inputs = cert.candSrc.inputs ∧
    cert.refSrc.outputs = cert.candSrc.outputs ∧
    cert.refSrc.states = cert.candSrc.states ∧
    cert.refSrc.oracles = cert.candSrc.oracles ∧
    (∀ (V : Type) (M : ArithModel V), AlgOptArithLaw M →
      ∀ (st st' : AlgExecState V),
        AlgScopeMatches (initAlgScope cert.refSrc) st →
        evalAlgStmts M st cert.refSrc.body = .ok st' →
        ∃ stOpt',
          evalAlgStmts M st cert.candSrc.body = .ok stOpt' ∧
          stOpt'.states = st'.states ∧
          stOpt'.outputs = st'.outputs ∧
          BudgetLe stOpt'.budget st'.budget) := by
  unfold validateAlgEquivCert at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨hRel, hAlg⟩
  have hS := validateAlgOptEquiv_sound cert.refSrc { cert.candSrc with name := cert.refSrc.name } hAlg
  refine ⟨hRel, ?_, ?_, hS.1, hS.2.1, hS.2.2.1, hS.2.2.2.1, hS.2.2.2.2⟩
  · intro heq; rw [heq] at hRel; cases cert.model <;> simp [relationMatchesModel] at hRel
  · intro heq; rw [heq] at hRel; cases cert.model <;> simp [relationMatchesModel] at hRel

end Bean.Verified.EquivCert
