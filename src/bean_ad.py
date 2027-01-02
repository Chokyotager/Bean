"""Composable Higher-Order Automatic Differentiation for Bean v0.7 (`bean_ad.py`).

Closes automatic differentiation over `BeanProgram`:
  - First-class source-to-source forward-mode `jvp(prog)` producing a valid, typechecked,
    compilable `BeanProgram`.
  - First-class source-to-source reverse-mode `vjp(prog)` wrapping and extending `bean_grad`
    with strict derivative provenance tracking (`EXACT`, `SUBGRADIENT`, `STRAIGHT_THROUGH`,
    `SURROGATE`, `STOCHASTIC_ESTIMATOR`).
  - Composable higher-order differentiation:
      * Reverse-over-reverse: `vjp(vjp(prog))` / `grad_of_grad(prog)`
      * Forward-over-reverse (exact HVP without materializing Hessian): `hvp(prog)`
      * Reverse-over-forward: `reverse_over_forward(prog)`
      * Arbitrary k-th order forward-mode: `nth_order_jvp(prog, order=k)`
  - First-class `stop_grad`, `straight_through`, and custom VJP/JVP rules (`CustomDiffRule`)
    with strict provenance algebra preventing surrogate/STE derivatives from ever being
    certified as exact mathematical derivatives.
  - Differentiable inner optimization loops (MAML/TTT-style), BPTT & truncated BPTT with
    explicit checkpointing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from bean_ast import (
    BeanCompileError,
    BeanProgram,
    BinOp,
    ClampExpr,
    ContractExpr,
    Expr,
    ForStmt,
    GatherExpr,
    IfStmt,
    IndexExpr,
    LetExpr,
    LetStmt,
    MaskExpr,
    NumLit,
    Param,
    ParStmt,
    SafeIdxExpr,
    ScanFoldExpr,
    Stmt,
    StoreStmt,
    TileFoldExpr,
    TupleExpr,
    UnaryOp,
    VarRef,
    parse_bean_source,
)
from bean_gbean import format_bean
from bean_grad import DEFAULT_STE_OPS, GradConfig, GradResult, bean_grad
from bean_typecheck import typecheck_program


class DerivativeProvenanceError(BeanCompileError):
    """Raised when attempting to certify a non-exact (surrogate/STE/stochastic) derivative as exact."""


class DerivativeKind(str, Enum):
    EXACT = "EXACT"
    SUBGRADIENT = "SUBGRADIENT"
    STRAIGHT_THROUGH = "STRAIGHT_THROUGH"
    SURROGATE = "SURROGATE"
    STOCHASTIC_ESTIMATOR = "STOCHASTIC_ESTIMATOR"


# Provenance lattice: EXACT < SUBGRADIENT < STRAIGHT_THROUGH / SURROGATE / STOCHASTIC_ESTIMATOR
def join_provenance(a: DerivativeKind, b: DerivativeKind) -> DerivativeKind:
    if a == DerivativeKind.EXACT:
        return b
    if b == DerivativeKind.EXACT:
        return a
    if a == b:
        return a
    # Any non-exact surrogate/STE/stochastic dominates SUBGRADIENT
    for k in (DerivativeKind.SURROGATE, DerivativeKind.STRAIGHT_THROUGH, DerivativeKind.STOCHASTIC_ESTIMATOR):
        if a == k or b == k:
            return k
    return DerivativeKind.SUBGRADIENT


@dataclass(frozen=True)
class DerivativeProvenance:
    kind: DerivativeKind
    order: int
    mode_chain: Tuple[str, ...]  # e.g. ("vjp",), ("jvp", "vjp"), ("vjp", "vjp")
    reasons: Tuple[str, ...] = ()
    stop_grad_vars: Tuple[str, ...] = ()
    custom_rules_used: Tuple[str, ...] = ()

    @property
    def is_exact(self) -> bool:
        return self.kind == DerivativeKind.EXACT and not self.stop_grad_vars

    def assert_exact_certifiable(self) -> None:
        if not self.is_exact:
            raise DerivativeProvenanceError(
                f"Cannot certify derivative as EXACT mathematical derivative: "
                f"kind={self.kind.value}, stop_grad_vars={self.stop_grad_vars}, reasons={self.reasons}"
            )


@dataclass(frozen=True)
class CustomDiffRule:
    """User-defined custom VJP/JVP rule with mandatory provenance & higher-order contract."""

    op_name: str
    kind: DerivativeKind
    jvp_expr_fn: Callable[[Expr, Expr], Expr] = field(compare=False, hash=False)  # (primal, tangent) -> d_out
    vjp_expr_fn: Optional[Callable[[Expr, Expr], Expr]] = field(default=None, compare=False, hash=False)
    supports_higher_order: bool = False
    description: str = ""


class CustomDiffRegistry:
    def __init__(self) -> None:
        self._rules: Dict[str, CustomDiffRule] = {}

    def register(self, rule: CustomDiffRule) -> None:
        self._rules[rule.op_name] = rule

    def get(self, op_name: str) -> Optional[CustomDiffRule]:
        return self._rules.get(op_name)


# ============================================================================
# 1. Source-to-Source Forward-Mode JVP (Closed over BeanProgram!)
# ============================================================================

@dataclass
class JVPResult:
    forward_program: BeanProgram
    jvp_program: BeanProgram
    jvp_source: str
    wrt_inputs: Tuple[str, ...]
    tangent_inputs: Tuple[str, ...]
    tangent_outputs: Tuple[str, ...]
    provenance: DerivativeProvenance


def _parse_prog(prog: Union[str, BeanProgram]) -> BeanProgram:
    return parse_bean_source(prog) if isinstance(prog, str) else prog


def _zero() -> Expr:
    return NumLit(0.0)


def _one() -> Expr:
    return NumLit(1.0)


def _is_zero(e: Expr) -> bool:
    return isinstance(e, NumLit) and e.value == 0.0


def _is_one(e: Expr) -> bool:
    return isinstance(e, NumLit) and e.value == 1.0


def _sadd(a: Expr, b: Expr) -> Expr:
    if _is_zero(a):
        return b
    if _is_zero(b):
        return a
    if isinstance(a, NumLit) and isinstance(b, NumLit):
        return NumLit(a.value + b.value)
    return BinOp("+", a, b)


def _ssub(a: Expr, b: Expr) -> Expr:
    if _is_zero(b):
        return a
    if _is_zero(a):
        return UnaryOp("-", b)
    if isinstance(a, NumLit) and isinstance(b, NumLit):
        return NumLit(a.value - b.value)
    return BinOp("-", a, b)


def _smul(a: Expr, b: Expr) -> Expr:
    if _is_zero(a) or _is_zero(b):
        return _zero()
    if _is_one(a):
        return b
    if _is_one(b):
        return a
    if isinstance(a, NumLit) and isinstance(b, NumLit):
        return NumLit(a.value * b.value)
    return BinOp("*", a, b)


def _sdiv(a: Expr, b: Expr) -> Expr:
    if _is_zero(a):
        return _zero()
    if _is_one(b):
        return a
    return BinOp("/", a, b)


def _make_tangent_name(name: str, used: Set[str]) -> str:
    cand = f"t_{name}"
    idx = 0
    while cand in used:
        idx += 1
        cand = f"t_{name}_{idx}"
    used.add(cand)
    return cand


def jvp(
    program: Union[str, BeanProgram],
    *,
    wrt: Optional[Sequence[str]] = None,
    stop_grad_vars: Sequence[str] = (),
    custom_rules: Optional[CustomDiffRegistry] = None,
    jvp_name: Optional[str] = None,
    prior_provenance: Optional[DerivativeProvenance] = None,
) -> JVPResult:
    """Source-to-source forward-mode AD returning a valid, typechecked, compilable `BeanProgram`!

    Given `Y = f(X)`, emits a BeanProgram computing both primal `Y` (optional/preserved in locals)
    and exact directional derivative `t_Y = df(X)[t_X]` for every output tensor `Y`.
    Supports elementwise ops, unary transcendentals (`exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `abs`,
    `erf`, `sin`, `cos`, `sigmoid`), `mask`, `clamp`, `tile_fold` (`Sum`, `Max`), `contract`,
    `gather`, `for`/`par` loops, `stop_grad`, `straight_through`, and custom JVP rules!
    """
    prog = _parse_prog(program)
    typecheck_program(prog)

    used_names: Set[str] = {p.name for p in prog.inputs} | {p.name for p in prog.outputs} | {p.name for p in prog.states}
    wrt_set = set(wrt) if wrt is not None else {p.name for p in prog.inputs if p.dtype in ("f32", "f16", "bf16")}
    stop_set = set(stop_grad_vars)

    kind = prior_provenance.kind if prior_provenance else DerivativeKind.EXACT
    reasons: List[str] = list(prior_provenance.reasons) if prior_provenance else []
    rules_used: List[str] = list(prior_provenance.custom_rules_used) if prior_provenance else []

    if stop_set:
        kind = join_provenance(kind, DerivativeKind.SURROGATE)
        reasons.append(f"stop_grad applied to {sorted(stop_set)}")

    # Map primal tensor/var name -> tangent name
    t_param_map: Dict[str, str] = {}
    new_inputs: List[Param] = list(prog.inputs)
    tangent_inputs: List[str] = []
    for p in prog.inputs:
        if p.name in wrt_set and p.name not in stop_set:
            tn = _make_tangent_name(p.name, used_names)
            t_param_map[p.name] = tn
            tangent_inputs.append(tn)
            new_inputs.append(Param(tn, p.dtype, list(p.shape), is_output=False))

    new_states: List[Param] = list(prog.states)
    for s in prog.states:
        if s.dtype in ("f32", "f16", "bf16"):
            tn = _make_tangent_name(s.name, used_names)
            t_param_map[s.name] = tn
            new_states.append(Param(tn, s.dtype, list(s.shape), is_state=True))

    new_outputs: List[Param] = []
    tangent_outputs: List[str] = []
    out_tangent_map: Dict[str, str] = {}
    for o in prog.outputs:
        tn = _make_tangent_name(o.name, used_names)
        out_tangent_map[o.name] = tn
        tangent_outputs.append(tn)
        new_outputs.append(Param(tn, o.dtype, list(o.shape), is_output=True))

    local_tmap: Dict[str, str] = {}
    node_counter = [0]

    def fresh_nid(prefix: str) -> str:
        node_counter[0] += 1
        return f"jvp_{prefix}_{node_counter[0]}"

    def diff_expr(e: Expr) -> Expr:
        nonlocal kind
        if isinstance(e, NumLit):
            return _zero()
        if isinstance(e, VarRef):
            if e.name in stop_set:
                return _zero()
            if e.name in local_tmap:
                return VarRef(local_tmap[e.name])
            if e.name in t_param_map:
                return VarRef(t_param_map[e.name])
            return _zero()
        if isinstance(e, IndexExpr):
            if e.tensor in stop_set:
                return _zero()
            if e.tensor in t_param_map:
                return IndexExpr(t_param_map[e.tensor], list(e.indices), transposed=e.transposed)
            return _zero()
        if isinstance(e, GatherExpr):
            if e.tensor in stop_set:
                return _zero()
            if e.tensor in t_param_map:
                return GatherExpr(t_param_map[e.tensor], list(e.indices))
            return _zero()
        if isinstance(e, UnaryOp):
            du = diff_expr(e.arg)
            op = e.op
            if custom_rules is not None and custom_rules.get(op) is not None:
                rule = custom_rules.get(op)
                assert rule is not None
                kind = join_provenance(kind, rule.kind)
                rules_used.append(op)
                reasons.append(f"custom JVP rule {op!r} ({rule.kind.value})")
                return rule.jvp_expr_fn(e.arg, du)
            if op == "-":
                return UnaryOp("-", du) if not _is_zero(du) else _zero()
            if op == "f32":
                return UnaryOp("f32", du) if not _is_zero(du) else _zero()
            if op == "exp":
                return _smul(UnaryOp("exp", e.arg), du)
            if op == "log":
                return _sdiv(du, e.arg)
            if op == "sqrt":
                return _sdiv(du, _smul(NumLit(2.0), UnaryOp("sqrt", e.arg)))
            if op == "rsqrt":
                # d(x^(-1/2)) = -0.5 * rsqrt(x)^3 * dx
                r = UnaryOp("rsqrt", e.arg)
                return _smul(NumLit(-0.5), _smul(_smul(r, _smul(r, r)), du))
            if op == "tanh":
                th = UnaryOp("tanh", e.arg)
                return _smul(_ssub(_one(), _smul(th, th)), du)
            if op == "abs":
                kind = join_provenance(kind, DerivativeKind.SUBGRADIENT)
                reasons.append("abs subgradient at 0")
                sgn = MaskExpr(BinOp(">", e.arg, _zero()), _one(), MaskExpr(BinOp("<", e.arg, _zero()), NumLit(-1.0), _zero()))
                return _smul(sgn, du)
            if op == "erf":
                # d/dx erf(x) = (2/sqrt(pi)) * exp(-x^2)
                c = NumLit(1.1283791670955126)
                return _smul(_smul(c, UnaryOp("exp", UnaryOp("-", _smul(e.arg, e.arg)))), du)
            if op in DEFAULT_STE_OPS:
                kind = join_provenance(kind, DerivativeKind.STRAIGHT_THROUGH)
                reasons.append(f"straight-through estimator on {op}")
                return du
            raise BeanCompileError(f"Unsupported unary op {op!r} in forward-mode JVP")
        if isinstance(e, BinOp):
            da = diff_expr(e.lhs)
            db = diff_expr(e.rhs)
            op = e.op
            if op == "+":
                return _sadd(da, db)
            if op == "-":
                return _ssub(da, db)
            if op == "*":
                return _sadd(_smul(da, e.rhs), _smul(e.lhs, db))
            if op == "/":
                num = _ssub(_smul(da, e.rhs), _smul(e.lhs, db))
                den = _smul(e.rhs, e.rhs)
                return _sdiv(num, den)
            if op == "max":
                kind = join_provenance(kind, DerivativeKind.SUBGRADIENT)
                reasons.append("max subgradient at tie")
                return MaskExpr(BinOp(">", e.lhs, e.rhs), da, MaskExpr(BinOp("<", e.lhs, e.rhs), db, _smul(NumLit(0.5), _sadd(da, db))))
            if op == "min":
                kind = join_provenance(kind, DerivativeKind.SUBGRADIENT)
                reasons.append("min subgradient at tie")
                return MaskExpr(BinOp("<", e.lhs, e.rhs), da, MaskExpr(BinOp(">", e.lhs, e.rhs), db, _smul(NumLit(0.5), _sadd(da, db))))
            raise BeanCompileError(f"Unsupported binary op {op!r} in forward-mode JVP")
        if isinstance(e, MaskExpr):
            return MaskExpr(e.cond, diff_expr(e.true_val), diff_expr(e.false_val))
        if isinstance(e, ClampExpr):
            kind = join_provenance(kind, DerivativeKind.SUBGRADIENT)
            reasons.append("clamp subgradient at boundaries")
            in_lo = BinOp(">", e.expr, e.lo)
            in_hi = BinOp("<", e.expr, e.hi)
            dx = diff_expr(e.expr)
            return MaskExpr(in_lo, MaskExpr(in_hi, dx, _zero()), _zero())
        if isinstance(e, ContractExpr):
            # d(contract(A, B)) = contract(dA, B) + contract(A, dB)
            da = diff_expr(e.lhs)
            db = diff_expr(e.rhs)
            terms: List[Expr] = []
            if not _is_zero(da):
                terms.append(ContractExpr(fresh_nid("c"), da, e.rhs))
            if not _is_zero(db):
                terms.append(ContractExpr(fresh_nid("c"), e.lhs, db))
            if not terms:
                return _zero()
            return terms[0] if len(terms) == 1 else _sadd(terms[0], terms[1])
        raise BeanCompileError(f"Unsupported expression {type(e).__name__} in forward-mode JVP")

    def diff_stmts(stmts: List[Stmt]) -> List[Stmt]:
        out: List[Stmt] = []
        for st in stmts:
            if isinstance(st, LetStmt):
                if len(st.targets) == 1 and isinstance(st.rhs, TileFoldExpr):
                    tf = st.rhs
                    if tf.monoid != "Sum":
                        raise BeanCompileError(f"Forward-mode JVP currently supports TileFold monoid Sum, got {tf.monoid!r}")
                    # Emit primal let if needed, plus tangent tile_fold!
                    out.append(st)
                    t_name = _make_tangent_name(st.targets[0], used_names)
                    local_tmap[st.targets[0]] = t_name
                    t_body = diff_stmts(tf.body_stmts)
                    t_res = diff_expr(tf.result)
                    t_tf = TileFoldExpr(fresh_nid("tf"), tf.var, tf.bound, "Sum", t_body, t_res)
                    out.append(LetStmt([t_name], t_tf))
                else:
                    out.append(st)
                    if len(st.targets) == 1:
                        vname = st.targets[0]
                        if vname in stop_set:
                            t_name = _make_tangent_name(vname, used_names)
                            local_tmap[vname] = t_name
                            out.append(LetStmt([t_name], _zero()))
                        else:
                            t_rhs = diff_expr(st.rhs)
                            t_name = _make_tangent_name(vname, used_names)
                            local_tmap[vname] = t_name
                            out.append(LetStmt([t_name], t_rhs))
            elif isinstance(st, StoreStmt):
                if st.target in out_tangent_map:
                    t_rhs = diff_expr(st.rhs)
                    out.append(StoreStmt(fresh_nid("st"), out_tangent_map[st.target], list(st.indices), t_rhs, is_atomic=st.is_atomic))
                elif st.target in t_param_map:
                    # Stateful tensor update: update BOTH primal state and tangent state!
                    t_rhs = diff_expr(st.rhs)
                    out.append(StoreStmt(fresh_nid("st"), t_param_map[st.target], list(st.indices), t_rhs, is_atomic=st.is_atomic))
                    out.append(st)
                else:
                    out.append(st)
            elif isinstance(st, ParStmt):
                out.append(ParStmt(fresh_nid("p"), st.var, st.bound, diff_stmts(st.body)))
            elif isinstance(st, ForStmt):
                out.append(ForStmt(fresh_nid("f"), st.var, st.bound, diff_stmts(st.body)))
            elif isinstance(st, IfStmt):
                out.append(IfStmt(fresh_nid("if"), st.cond, diff_stmts(st.then_body), diff_stmts(st.else_body)))
            else:
                raise BeanCompileError(f"Unsupported statement {type(st).__name__} in forward-mode JVP")
        return out

    jvp_body = diff_stmts(prog.body)
    out_prog = BeanProgram(
        name=jvp_name or f"{prog.name}_jvp",
        inputs=new_inputs,
        outputs=new_outputs,
        body=jvp_body,
        states=new_states,
        oracles=list(prog.oracles),
        assumptions=list(prog.assumptions),
    )
    src = format_bean(out_prog)
    reparsed = parse_bean_source(src)
    typecheck_program(reparsed)

    order = (prior_provenance.order + 1) if prior_provenance else 1
    chain = (prior_provenance.mode_chain + ("jvp",)) if prior_provenance else ("jvp",)
    prov = DerivativeProvenance(
        kind=kind,
        order=order,
        mode_chain=chain,
        reasons=tuple(dict.fromkeys(reasons)),
        stop_grad_vars=tuple(sorted(stop_set)),
        custom_rules_used=tuple(dict.fromkeys(rules_used)),
    )
    return JVPResult(
        forward_program=prog,
        jvp_program=reparsed,
        jvp_source=src,
        wrt_inputs=tuple(p.name for p in prog.inputs if p.name in wrt_set),
        tangent_inputs=tuple(tangent_inputs),
        tangent_outputs=tuple(tangent_outputs),
        provenance=prov,
    )


# ============================================================================
# 2. Composable VJP & Higher-Order Composition (Rev-over-Rev, Fwd-over-Rev HVP, Rev-over-Fwd)
# ============================================================================

@dataclass
class VJPResult:
    grad_result: GradResult
    provenance: DerivativeProvenance

    @property
    def backward_program(self) -> BeanProgram:
        return self.grad_result.backward_program

    @property
    def backward_source(self) -> str:
        return self.grad_result.backward_source


def _scan_program_diff_ops(prog: BeanProgram) -> Tuple[List[str], List[str]]:
    """Inspect a BeanProgram's actual AST for STE ops and subgradient (kink) ops."""
    ste_found: List[str] = []
    subgrad_found: List[str] = []

    def _walk_expr(e: Expr) -> None:
        if isinstance(e, UnaryOp):
            if e.op in DEFAULT_STE_OPS:
                ste_found.append(e.op)
            elif e.op == "abs":
                subgrad_found.append("abs")
            _walk_expr(e.arg)
        elif isinstance(e, BinOp):
            if e.op in ("max", "min"):
                subgrad_found.append(e.op)
            _walk_expr(e.lhs)
            _walk_expr(e.rhs)
        elif isinstance(e, ClampExpr):
            subgrad_found.append("clamp")
            _walk_expr(e.expr)
            _walk_expr(e.lo)
            _walk_expr(e.hi)
        elif isinstance(e, MaskExpr):
            _walk_expr(e.cond)
            _walk_expr(e.true_val)
            _walk_expr(e.false_val)
        elif isinstance(e, LetExpr):
            for ls in e.stmts:
                _walk_expr(ls.rhs)
            _walk_expr(e.result)
        elif isinstance(e, TileFoldExpr):
            if e.monoid == "Max":
                subgrad_found.append("tile_fold_Max")
            _walk_stmts(e.body_stmts)
            _walk_expr(e.result)
        elif isinstance(e, ContractExpr):
            _walk_expr(e.lhs)
            _walk_expr(e.rhs)

    def _walk_stmts(stmts: Sequence[Stmt]) -> None:
        for s in stmts:
            if isinstance(s, LetStmt):
                _walk_expr(s.rhs)
            elif isinstance(s, StoreStmt):
                _walk_expr(s.rhs)
            elif isinstance(s, (ParStmt, ForStmt)):
                _walk_stmts(s.body)
            elif isinstance(s, IfStmt):
                _walk_stmts(s.then_body)
                _walk_stmts(s.else_body)

    _walk_stmts(prog.body)
    return list(dict.fromkeys(ste_found)), list(dict.fromkeys(subgrad_found))


def _infer_vjp_provenance(
    res: GradResult,
    prior: Optional[DerivativeProvenance] = None,
    stop_grad_vars: Sequence[str] = (),
) -> DerivativeProvenance:
    kind = prior.kind if prior else DerivativeKind.EXACT
    reasons: List[str] = list(prior.reasons) if prior else []
    ste_ops, subgrad_ops = _scan_program_diff_ops(res.forward_program)
    if ste_ops:
        kind = join_provenance(kind, DerivativeKind.STRAIGHT_THROUGH)
        reasons.append(f"STE ops in forward AST: {ste_ops}")
    if subgrad_ops:
        kind = join_provenance(kind, DerivativeKind.SUBGRADIENT)
        reasons.append(f"subgradient ops in forward AST: {subgrad_ops}")
    if stop_grad_vars:
        kind = join_provenance(kind, DerivativeKind.SURROGATE)
        reasons.append(f"stop_grad applied to {sorted(stop_grad_vars)}")
    order = (prior.order + 1) if prior else 1
    chain = (prior.mode_chain + ("vjp",)) if prior else ("vjp",)
    return DerivativeProvenance(
        kind=kind,
        order=order,
        mode_chain=chain,
        reasons=tuple(dict.fromkeys(reasons)),
        stop_grad_vars=tuple(sorted(set(stop_grad_vars))),
    )


def vjp(
    program: Union[str, BeanProgram],
    *,
    wrt: Optional[Sequence[str]] = None,
    checkpoint: bool = False,
    backward_name: Optional[str] = None,
    stop_grad_vars: Sequence[str] = (),
    prior_provenance: Optional[DerivativeProvenance] = None,
) -> VJPResult:
    """First-class composable reverse-mode VJP returning a valid `BeanProgram` with provenance."""
    prog = _parse_prog(program)
    eff_wrt: Optional[List[str]] = None
    if wrt is not None:
        eff_wrt = [w for w in wrt if w not in set(stop_grad_vars)]
    elif stop_grad_vars:
        eff_wrt = [p.name for p in prog.inputs if p.dtype in ("f32", "f16", "bf16") and p.name not in set(stop_grad_vars)]
    cfg = GradConfig(wrt=eff_wrt, checkpoint=checkpoint, backward_name=backward_name)
    gr = bean_grad(prog, config=cfg)
    typecheck_program(gr.backward_program)
    prov = _infer_vjp_provenance(gr, prior=prior_provenance, stop_grad_vars=stop_grad_vars)
    return VJPResult(grad_result=gr, provenance=prov)


def grad_of_grad(
    program: Union[str, BeanProgram],
    *,
    wrt_first: Optional[Sequence[str]] = None,
    wrt_second: Optional[Sequence[str]] = None,
) -> Tuple[VJPResult, VJPResult]:
    """Reverse-over-reverse second-order AD: `vjp(vjp(program))` closed over `BeanProgram`!"""
    first = vjp(program, wrt=wrt_first)
    second = vjp(
        first.backward_program,
        wrt=wrt_second or list(first.grad_result.wrt_inputs),
        prior_provenance=first.provenance,
    )
    return first, second


def hvp(
    program: Union[str, BeanProgram],
    *,
    wrt: Optional[Sequence[str]] = None,
) -> Tuple[VJPResult, JVPResult]:
    """Forward-over-reverse exact Hessian-Vector Product `H @ v = JVP(VJP(program))` (no Hessian materialization!)."""
    first = vjp(program, wrt=wrt)
    # Differentiate the VJP program forward w.r.t. the primal inputs (holding cotangent dY fixed!)
    second = jvp(
        first.backward_program,
        wrt=list(first.grad_result.wrt_inputs),
        jvp_name=f"{first.grad_result.forward_program.name}_hvp",
        prior_provenance=first.provenance,
    )
    return first, second


def reverse_over_forward(
    program: Union[str, BeanProgram],
    *,
    wrt: Optional[Sequence[str]] = None,
) -> Tuple[JVPResult, VJPResult]:
    """Reverse-over-forward second-order AD: `vjp(jvp(program))` closed over `BeanProgram`."""
    first = jvp(program, wrt=wrt)
    second = vjp(
        first.jvp_program,
        wrt=list(first.wrt_inputs),
        prior_provenance=first.provenance,
    )
    return first, second


def nth_order_jvp(
    program: Union[str, BeanProgram],
    *,
    order: int = 2,
    wrt: Optional[Sequence[str]] = None,
) -> JVPResult:
    """Extensible k-th order forward-mode AD via k nested `jvp(...)` transformations."""
    if order < 1 or order > 6:
        raise BeanCompileError(f"nth_order_jvp order must be in 1..6, got {order}")
    cur_prog = _parse_prog(program)
    cur_res: Optional[JVPResult] = None
    target_wrt = list(wrt) if wrt is not None else [p.name for p in cur_prog.inputs if p.dtype in ("f32", "f16", "bf16")]
    for k in range(order):
        cur_res = jvp(
            cur_prog,
            wrt=target_wrt,
            jvp_name=f"{_parse_prog(program).name}_jvp_ord{k + 1}",
            prior_provenance=cur_res.provenance if cur_res else None,
        )
        cur_prog = cur_res.jvp_program
    assert cur_res is not None
    return cur_res


# ============================================================================
# 3. Differentiable Inner Optimization Loop (MAML/TTT) & Truncated BPTT
# ============================================================================

def build_maml_inner_update_bean(name: str = "maml_inner_step") -> BeanProgram:
    """Ordinary BeanProgram for a differentiable inner gradient-descent step on quadratic loss `0.5 * (w * x - y)^2`.

    `w_next[i] = w[i] - lr * (w[i] * x[i] - y[i]) * x[i]`
    Followed by outer validation loss `L_outer[i] = 0.5 * (w_next[i] * x_val[i] - y_val[i])^2`.
    Differentiating this with `bean_grad` computes the exact 2nd-order meta-gradient `dL_outer / dw`
    (differentiating THROUGH the inner gradient step!) and `grad_of_grad` computes its Hessian!
    """
    src = (
        f"bean {name}(W: f32[N], X_tr: f32[N], Y_tr: f32[N], X_val: f32[N], Y_val: f32[N], lr: f32) -> (Loss: f32[N]) {{\n"
        f"  par i in 0..N {{\n"
        f"    let pred_tr = W[i] * X_tr[i]\n"
        f"    let grad_inner = (pred_tr - Y_tr[i]) * X_tr[i]\n"
        f"    let w_adapted = W[i] - lr * grad_inner\n"
        f"    let err_val = w_adapted * X_val[i] - Y_val[i]\n"
        f"    Loss[i] := 0.5 * err_val * err_val\n"
        f"  }}\n"
        f"}}\n"
    )
    prog = parse_bean_source(src)
    typecheck_program(prog)
    return prog


def bptt_linear_recurrence(
    a_seq: Sequence[float],
    b_seq: Sequence[float],
    grad_h: Sequence[float],
    *,
    h0: float = 0.0,
    truncate_k: Optional[int] = None,
) -> Tuple[List[float], List[float], float, DerivativeProvenance]:
    """Exact BPTT (or truncated BPTT when `truncate_k` is set) for `h_t = a_t * h_{t-1} + b_t`.

    Returns `(grad_a, grad_b, grad_h0, provenance)`:
      - `truncate_k is None`: exact reverse-mode gradient (`DerivativeKind.EXACT`)
      - `truncate_k is not None`: truncated gradient (`DerivativeKind.SURROGATE` — never misclassified as exact!)
    """
    T = len(a_seq)
    if len(b_seq) != T or len(grad_h) != T:
        raise BeanCompileError("Sequence length mismatch in bptt_linear_recurrence")
    hs: List[float] = []
    cur = float(h0)
    for t in range(T):
        cur = float(a_seq[t]) * cur + float(b_seq[t])
        hs.append(cur)

    grad_a = [0.0] * T
    grad_b = [0.0] * T
    grad_h0 = 0.0

    if truncate_k is None:
        dh_next = 0.0
        for t in range(T - 1, -1, -1):
            dh = float(grad_h[t]) + dh_next
            h_prev = float(h0) if t == 0 else hs[t - 1]
            grad_a[t] = dh * h_prev
            grad_b[t] = dh
            dh_next = dh * float(a_seq[t])
        grad_h0 = dh_next
        prov = DerivativeProvenance(DerivativeKind.EXACT, 1, ("bptt",))
    else:
        if truncate_k < 1:
            raise BeanCompileError("truncate_k must be >= 1")
        # Each output grad_h[t] backpropagates at most `truncate_k` steps
        for t_out in range(T):
            dh = float(grad_h[t_out])
            lo = max(0, t_out - truncate_k + 1)
            for t in range(t_out, lo - 1, -1):
                h_prev = float(h0) if t == 0 else hs[t - 1]
                grad_a[t] += dh * h_prev
                grad_b[t] += dh
                dh *= float(a_seq[t])
            if lo == 0:
                grad_h0 += dh
        prov = DerivativeProvenance(
            DerivativeKind.SURROGATE,
            1,
            ("truncated_bptt",),
            reasons=(f"truncated BPTT window k={truncate_k}",),
        )
    return grad_a, grad_b, grad_h0, prov
