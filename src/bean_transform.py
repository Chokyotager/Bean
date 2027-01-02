"""Bean v0.6 — Proof-Producing Bidirectional Semantic Transformation Framework (`bean_transform.py`).

Extends Bean's `bean_equiv`, `bean_opt`, `bean_cost`, and `Lean.Bean.Verified.EquivCert`
infrastructure into a reusable, bidirectional, composable semantic transformation API.

Core design principles:
  - Pure language/compiler primitive (ZERO hardcoded search strategies or campaigns).
  - Bidirectional & reversible: supports BOTH cost-decreasing optimizations AND
    cost-increasing expansions (e.g. `left_expand`, `right_expand`, `intro_add_zero`,
    `intro_mul_one`, `reduction_sum_split`, `reduction_scale_pushin`, `insert_identity_subgraph`)
    so external evolutionary systems can traverse locally more expensive intermediates
    that unlock globally cheaper discoveries.
  - Explicit contracts: every transformation declares its preconditions, supported
    `ArithmeticModel`s, effects, cost delta hint, reversibility, and Lean verification status.
  - Sound arithmetic separation: NEVER assumes `REAL_ALGEBRAIC` implies `BITWISE_IEEE` or
    `IEEE_FINITE`; unsupported transformations remain explicitly classified.
  - Machine-checkable proof evidence via `bean_equiv.prove_equivalence`,
    `bean_equiv.compose_equivalence_certificates`, and `bean_equiv.verify_equivalence_certificate`.

Stable Public API:
  - `enumerate_transformations(program, contract)`
  - `apply_transformation(program, transformation, ...)`
  - `compose_transformations(transformations)`
  - `apply_composed_transformation(program, composed, ...)`
  - `verify_transformation(reference, candidate, certificate)`
  - `sample_equivalent_mutation(program, contract, seed)`

Zero external dependencies (100% Python stdlib core).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import bean_ast as ast
import bean_cost as cost
import bean_equiv as eq
from bean_gbean import format_bean
from bean_typecheck import typecheck_program


# ---------------------------------------------------------------------------
# 1. Contracts, Transformation Descriptors & Result Records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TransformContract:
    """Contract governing which semantic transformations are legal to enumerate/apply."""

    arithmetic_model: eq.ArithmeticModel = eq.ArithmeticModel.REAL_ALGEBRAIC
    assumptions: Optional[eq.EquivalenceAssumptions] = None
    allow_cost_increasing: bool = True
    require_lean_verifiable: bool = True
    allowed_kinds: Optional[Tuple[str, ...]] = None

    def effective_assumptions(self) -> eq.EquivalenceAssumptions:
        return (
            self.assumptions
            if self.assumptions is not None
            else eq._default_assumptions_for_model(self.arithmetic_model)
        )


@dataclass(frozen=True)
class SemanticTransformation:
    """Self-describing, serializable, reversible semantic transformation descriptor."""

    transform_id: str
    kind: str
    name: str
    description: str
    stmt_path: Tuple[int, ...]
    expr_path: Tuple[int, ...]
    preconditions: Tuple[str, ...]
    supported_models: Tuple[eq.ArithmeticModel, ...]
    effects: Tuple[str, ...]
    cost_delta_hint: int            # -1 (cheaper), 0 (neutral), +1 (more expensive)
    reversible: bool
    inverse_kind: Optional[str]
    verifiable_in_lean: bool
    params: Tuple[Tuple[str, Any], ...] = ()

    def param_dict(self) -> Dict[str, Any]:
        return dict(self.params)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transform_id": self.transform_id,
            "kind": self.kind,
            "name": self.name,
            "description": self.description,
            "stmt_path": list(self.stmt_path),
            "expr_path": list(self.expr_path),
            "preconditions": list(self.preconditions),
            "supported_models": [m.value for m in self.supported_models],
            "effects": list(self.effects),
            "cost_delta_hint": self.cost_delta_hint,
            "reversible": self.reversible,
            "inverse_kind": self.inverse_kind,
            "verifiable_in_lean": self.verifiable_in_lean,
            "params": {k: v for k, v in self.params},
        }


@dataclass(frozen=True)
class ComposedTransformation:
    """Ordered composition of multiple `SemanticTransformation`s."""

    steps: Tuple[SemanticTransformation, ...]
    name: str
    supported_models: Tuple[eq.ArithmeticModel, ...]
    all_reversible: bool
    all_lean_verifiable: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "supported_models": [m.value for m in self.supported_models],
            "all_reversible": self.all_reversible,
            "all_lean_verifiable": self.all_lean_verifiable,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass(frozen=True)
class TransformationResult:
    """Result of applying one or more semantic transformations."""

    program: ast.BeanProgram
    bean_source: str
    transformation: Union[SemanticTransformation, ComposedTransformation]
    cost_before: cost.SymbolicCostReport
    cost_after: cost.SymbolicCostReport
    certificate: Optional[eq.EquivalenceCertificate] = None
    equiv_result: Optional[eq.EquivalenceResult] = None
    step_programs: Tuple[ast.BeanProgram, ...] = ()
    step_costs: Tuple[cost.SymbolicCostReport, ...] = ()
    step_certificates: Tuple[eq.EquivalenceCertificate, ...] = ()


# ---------------------------------------------------------------------------
# 2. Internal AST Structural Helpers
# ---------------------------------------------------------------------------

def _as_prog(program: Union[str, ast.BeanProgram]) -> ast.BeanProgram:
    return ast.parse_bean_source(program) if isinstance(program, str) else program


def _expr_key(e: ast.Expr) -> str:
    if isinstance(e, ast.NumLit):
        return f"N({repr(e.value)})"
    if isinstance(e, ast.VarRef):
        return f"V({e.name})"
    if isinstance(e, ast.IndexExpr):
        ixs = ",".join("None" if x is None else _expr_key(x) for x in e.indices)
        return f"I({e.tensor}[{ixs}],{e.transposed})"
    if isinstance(e, ast.UnaryOp):
        return f"U({e.op},{_expr_key(e.arg)})"
    if isinstance(e, ast.BinOp):
        return f"B({e.op},{_expr_key(e.lhs)},{_expr_key(e.rhs)})"
    if isinstance(e, ast.MaskExpr):
        return f"M({_expr_key(e.cond)},{_expr_key(e.true_val)},{_expr_key(e.false_val)})"
    if isinstance(e, ast.SafeIdxExpr):
        return f"S({e.op},{_expr_key(e.expr)},{e.bound_dim})"
    return f"O({type(e).__name__}:{repr(e)})"


def _expr_eq(a: ast.Expr, b: ast.Expr) -> bool:
    return _expr_key(a) == _expr_key(b)


def _is_lit(e: ast.Expr, val: float) -> bool:
    return isinstance(e, ast.NumLit) and isinstance(e.value, (int, float)) and float(e.value) == float(val)


def _expr_mentions_var(e: ast.Expr, var: str) -> bool:
    if isinstance(e, ast.VarRef):
        return e.name == var
    if isinstance(e, ast.IndexExpr):
        return any(ix is not None and _expr_mentions_var(ix, var) for ix in e.indices)
    if isinstance(e, ast.UnaryOp):
        return _expr_mentions_var(e.arg, var)
    if isinstance(e, ast.BinOp):
        return _expr_mentions_var(e.lhs, var) or _expr_mentions_var(e.rhs, var)
    if isinstance(e, ast.MaskExpr):
        return (
            _expr_mentions_var(e.cond, var)
            or _expr_mentions_var(e.true_val, var)
            or _expr_mentions_var(e.false_val, var)
        )
    if isinstance(e, ast.SafeIdxExpr):
        return _expr_mentions_var(e.expr, var)
    return False


def _expr_is_guaranteed_defined(e: ast.Expr) -> bool:
    """Matches Lean `EquivCert.exprGuaranteedDefined` for safe cancellation rules (`e - e -> 0`)."""
    return isinstance(e, (ast.NumLit, ast.VarRef, ast.IndexExpr))


def _expr_is_nontrivial(e: ast.Expr) -> bool:
    return isinstance(e, (ast.UnaryOp, ast.BinOp, ast.MaskExpr))


def _collect_expr_nodes(e: ast.Expr, path: Tuple[int, ...] = ()) -> List[Tuple[Tuple[int, ...], ast.Expr]]:
    out = [(path, e)]
    if isinstance(e, ast.UnaryOp):
        out.extend(_collect_expr_nodes(e.arg, path + (0,)))
    elif isinstance(e, ast.BinOp):
        out.extend(_collect_expr_nodes(e.lhs, path + (0,)))
        out.extend(_collect_expr_nodes(e.rhs, path + (1,)))
    elif isinstance(e, ast.MaskExpr):
        out.extend(_collect_expr_nodes(e.cond, path + (0,)))
        out.extend(_collect_expr_nodes(e.true_val, path + (1,)))
        out.extend(_collect_expr_nodes(e.false_val, path + (2,)))
    elif isinstance(e, ast.IndexExpr):
        for i, ix in enumerate(e.indices):
            if ix is not None:
                out.extend(_collect_expr_nodes(ix, path + (100 + i,)))
    return out


def _get_expr_at(e: ast.Expr, path: Tuple[int, ...]) -> Optional[ast.Expr]:
    cur: Optional[ast.Expr] = e
    for step in path:
        if cur is None:
            return None
        if isinstance(cur, ast.UnaryOp) and step == 0:
            cur = cur.arg
        elif isinstance(cur, ast.BinOp) and step in (0, 1):
            cur = cur.lhs if step == 0 else cur.rhs
        elif isinstance(cur, ast.MaskExpr) and step in (0, 1, 2):
            cur = cur.cond if step == 0 else (cur.true_val if step == 1 else cur.false_val)
        elif isinstance(cur, ast.IndexExpr) and step >= 100:
            idx = step - 100
            cur = cur.indices[idx] if idx < len(cur.indices) else None
        else:
            return None
    return cur


def _replace_expr_at(e: ast.Expr, path: Tuple[int, ...], new_sub: ast.Expr) -> ast.Expr:
    if not path:
        return new_sub
    step, rest = path[0], path[1:]
    if isinstance(e, ast.UnaryOp) and step == 0:
        return ast.UnaryOp(op=e.op, arg=_replace_expr_at(e.arg, rest, new_sub))
    if isinstance(e, ast.BinOp) and step == 0:
        return ast.BinOp(op=e.op, lhs=_replace_expr_at(e.lhs, rest, new_sub), rhs=e.rhs)
    if isinstance(e, ast.BinOp) and step == 1:
        return ast.BinOp(op=e.op, lhs=e.lhs, rhs=_replace_expr_at(e.rhs, rest, new_sub))
    if isinstance(e, ast.MaskExpr):
        if step == 0:
            return ast.MaskExpr(cond=_replace_expr_at(e.cond, rest, new_sub), true_val=e.true_val, false_val=e.false_val)
        if step == 1:
            return ast.MaskExpr(cond=e.cond, true_val=_replace_expr_at(e.true_val, rest, new_sub), false_val=e.false_val)
        if step == 2:
            return ast.MaskExpr(cond=e.cond, true_val=e.true_val, false_val=_replace_expr_at(e.false_val, rest, new_sub))
    if isinstance(e, ast.IndexExpr) and step >= 100:
        idx = step - 100
        new_ixs = list(e.indices)
        if idx < len(new_ixs) and new_ixs[idx] is not None:
            new_ixs[idx] = _replace_expr_at(new_ixs[idx], rest, new_sub)
        return ast.IndexExpr(tensor=e.tensor, indices=new_ixs, transposed=e.transposed)
    return e


def _subst_var_in_expr(e: ast.Expr, var: str, repl: ast.Expr) -> ast.Expr:
    if isinstance(e, ast.VarRef):
        return repl if e.name == var else e
    if isinstance(e, ast.UnaryOp):
        return ast.UnaryOp(op=e.op, arg=_subst_var_in_expr(e.arg, var, repl))
    if isinstance(e, ast.BinOp):
        return ast.BinOp(op=e.op, lhs=_subst_var_in_expr(e.lhs, var, repl), rhs=_subst_var_in_expr(e.rhs, var, repl))
    if isinstance(e, ast.MaskExpr):
        return ast.MaskExpr(
            cond=_subst_var_in_expr(e.cond, var, repl),
            true_val=_subst_var_in_expr(e.true_val, var, repl),
            false_val=_subst_var_in_expr(e.false_val, var, repl),
        )
    if isinstance(e, ast.IndexExpr):
        return ast.IndexExpr(
            tensor=e.tensor,
            indices=[None if ix is None else _subst_var_in_expr(ix, var, repl) for ix in e.indices],
            transposed=e.transposed,
        )
    return e


def _replace_matching_subexpr(e: ast.Expr, target_key: str, repl: ast.Expr) -> Tuple[ast.Expr, int]:
    if _expr_key(e) == target_key:
        return repl, 1
    if isinstance(e, ast.UnaryOp):
        na, c = _replace_matching_subexpr(e.arg, target_key, repl)
        return ast.UnaryOp(op=e.op, arg=na), c
    if isinstance(e, ast.BinOp):
        nl, c1 = _replace_matching_subexpr(e.lhs, target_key, repl)
        nr, c2 = _replace_matching_subexpr(e.rhs, target_key, repl)
        return ast.BinOp(op=e.op, lhs=nl, rhs=nr), c1 + c2
    if isinstance(e, ast.MaskExpr):
        nc, c0 = _replace_matching_subexpr(e.cond, target_key, repl)
        nt, c1 = _replace_matching_subexpr(e.true_val, target_key, repl)
        nf, c2 = _replace_matching_subexpr(e.false_val, target_key, repl)
        return ast.MaskExpr(cond=nc, true_val=nt, false_val=nf), c0 + c1 + c2
    return e, 0


def _collect_stmts_with_paths(
    stmts: Sequence[ast.Stmt], prefix: Tuple[int, ...] = ()
) -> List[Tuple[Tuple[int, ...], ast.Stmt]]:
    out: List[Tuple[Tuple[int, ...], ast.Stmt]] = []
    for i, st in enumerate(stmts):
        p = prefix + (i,)
        out.append((p, st))
        if isinstance(st, ast.ParStmt):
            out.extend(_collect_stmts_with_paths(st.body, p))
        elif isinstance(st, ast.ForStmt):
            out.extend(_collect_stmts_with_paths(st.body, p))
    return out


def _get_stmt_list_and_idx(
    body: List[ast.Stmt], path: Tuple[int, ...]
) -> Tuple[List[ast.Stmt], int]:
    cur = body
    for idx in path[:-1]:
        st = cur[idx]
        if isinstance(st, (ast.ParStmt, ast.ForStmt)):
            cur = st.body
        else:
            raise ValueError(f"Invalid statement container at path {path}")
    return cur, path[-1]


def _clone_prog(prog: ast.BeanProgram) -> ast.BeanProgram:
    return ast.parse_bean_source(format_bean(prog))


def _make_tid(kind: str, spath: Tuple[int, ...], epath: Tuple[int, ...], params: Tuple[Tuple[str, Any], ...] = ()) -> str:
    h = hashlib.sha256(
        json.dumps([kind, list(spath), list(epath), list(params)], sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    return f"{kind}:{h}"


def _model_permits(
    supported: Tuple[eq.ArithmeticModel, ...],
    contract: TransformContract,
) -> bool:
    am = contract.arithmetic_model
    if am not in supported:
        return False
    assump = contract.effective_assumptions()
    if am == eq.ArithmeticModel.IEEE_FINITE:
        return assump.no_nan_or_inf and assump.no_signed_zero_obs
    if am == eq.ArithmeticModel.REAL_ALGEBRAIC:
        return assump.no_nan_or_inf
    if am == eq.ArithmeticModel.FP_REFINEMENT:
        return assump.no_nan_or_inf and (assump.max_rel_err_ulp > 0 or assump.max_abs_err_ulp > 0)
    return True


_ALL_MODELS = (
    eq.ArithmeticModel.BITWISE_IEEE,
    eq.ArithmeticModel.IEEE_FINITE,
    eq.ArithmeticModel.REAL_ALGEBRAIC,
    eq.ArithmeticModel.FP_REFINEMENT,
)
_FINITE_AND_REAL = (
    eq.ArithmeticModel.IEEE_FINITE,
    eq.ArithmeticModel.REAL_ALGEBRAIC,
    eq.ArithmeticModel.FP_REFINEMENT,
)
_REAL_AND_FP_COND = (
    eq.ArithmeticModel.REAL_ALGEBRAIC,
    eq.ArithmeticModel.FP_REFINEMENT,
)
_REAL_ONLY = (eq.ArithmeticModel.REAL_ALGEBRAIC,)


# ---------------------------------------------------------------------------
# 3. Enumeration of Valid Bidirectional Semantic Transformations
# ---------------------------------------------------------------------------

def enumerate_transformations(
    program: Union[str, ast.BeanProgram],
    contract: Optional[TransformContract] = None,
) -> List[SemanticTransformation]:
    """Deterministically enumerate all mathematically valid semantic transformations
    applicable to `program` under `contract`."""
    prog = _as_prog(program)
    typecheck_program(prog)
    c = contract or TransformContract()
    found: List[SemanticTransformation] = []

    def _emit(t: SemanticTransformation) -> None:
        if not _model_permits(t.supported_models, c):
            return
        if not c.allow_cost_increasing and t.cost_delta_hint > 0:
            return
        if c.require_lean_verifiable and not t.verifiable_in_lean:
            return
        if c.allowed_kinds is not None and t.kind not in c.allowed_kinds:
            return
        found.append(t)

    # --- A. Expression-level transformations across all StoreStmt & LetStmt ---
    for spath, st in _collect_stmts_with_paths(prog.body):
        root_expr: Optional[ast.Expr] = None
        if isinstance(st, ast.StoreStmt):
            root_expr = st.rhs
        elif isinstance(st, ast.LetStmt) and not isinstance(st.rhs, (ast.TileFoldExpr, ast.ScanFoldExpr)):
            root_expr = st.rhs

        if root_expr is not None:
            for epath, e in _collect_expr_nodes(root_expr):
                # 1. Algebraic factorisation & expansion (REAL_ALGEBRAIC ONLY!)
                if isinstance(e, ast.BinOp) and e.op == "+" and isinstance(e.lhs, ast.BinOp) and isinstance(e.rhs, ast.BinOp):
                    if e.lhs.op == "*" and e.rhs.op == "*":
                        if _expr_eq(e.lhs.lhs, e.rhs.lhs):
                            _emit(SemanticTransformation(
                                transform_id=_make_tid("left_factor", spath, epath),
                                kind="left_factor",
                                name="Left Algebraic Factorisation",
                                description="Factor a*b + a*c -> a*(b + c)",
                                stmt_path=spath, expr_path=epath,
                                preconditions=("no_nan_or_inf", "real_algebraic_distributivity"),
                                supported_models=_REAL_ONLY,
                                effects=("reduces_mul_count_by_1",),
                                cost_delta_hint=-1, reversible=True, inverse_kind="left_expand",
                                verifiable_in_lean=True,
                            ))
                        if _expr_eq(e.lhs.rhs, e.rhs.rhs):
                            _emit(SemanticTransformation(
                                transform_id=_make_tid("right_factor", spath, epath),
                                kind="right_factor",
                                name="Right Algebraic Factorisation",
                                description="Factor a*c + b*c -> (a + b)*c",
                                stmt_path=spath, expr_path=epath,
                                preconditions=("no_nan_or_inf", "real_algebraic_distributivity"),
                                supported_models=_REAL_ONLY,
                                effects=("reduces_mul_count_by_1",),
                                cost_delta_hint=-1, reversible=True, inverse_kind="right_expand",
                                verifiable_in_lean=True,
                            ))
                if isinstance(e, ast.BinOp) and e.op == "*":
                    if isinstance(e.rhs, ast.BinOp) and e.rhs.op == "+":
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("left_expand", spath, epath),
                            kind="left_expand",
                            name="Left Algebraic Expansion (Cost-Increasing)",
                            description="Expand a*(b + c) -> a*b + a*c",
                            stmt_path=spath, expr_path=epath,
                            preconditions=("no_nan_or_inf", "real_algebraic_distributivity"),
                            supported_models=_REAL_ONLY,
                            effects=("increases_mul_count_by_1", "exposes_additive_terms"),
                            cost_delta_hint=+1, reversible=True, inverse_kind="left_factor",
                            verifiable_in_lean=True,
                        ))
                    if isinstance(e.lhs, ast.BinOp) and e.lhs.op == "+":
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("right_expand", spath, epath),
                            kind="right_expand",
                            name="Right Algebraic Expansion (Cost-Increasing)",
                            description="Expand (a + b)*c -> a*c + b*c",
                            stmt_path=spath, expr_path=epath,
                            preconditions=("no_nan_or_inf", "real_algebraic_distributivity"),
                            supported_models=_REAL_ONLY,
                            effects=("increases_mul_count_by_1", "exposes_additive_terms"),
                            cost_delta_hint=+1, reversible=True, inverse_kind="right_factor",
                            verifiable_in_lean=True,
                        ))

                # 2. Commutation & Reassociation
                if isinstance(e, ast.BinOp) and e.op in ("+", "*", "max", "min") and not _expr_eq(e.lhs, e.rhs):
                    k_comm = {"+": "commute_add", "*": "commute_mul", "max": "commute_max", "min": "commute_min"}[e.op]
                    _emit(SemanticTransformation(
                        transform_id=_make_tid(k_comm, spath, epath),
                        kind=k_comm,
                        name=f"Commute `{e.op}`",
                        description=f"Swap operands of `{e.op}`",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf", "no_signed_zero_obs"),
                        supported_models=_FINITE_AND_REAL,
                        effects=("operand_order_swap",),
                        cost_delta_hint=0, reversible=True, inverse_kind=k_comm,
                        verifiable_in_lean=True,
                    ))
                if isinstance(e, ast.BinOp) and e.op == "+":
                    if isinstance(e.lhs, ast.BinOp) and e.lhs.op == "+":
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("reassoc_add_lr", spath, epath),
                            kind="reassoc_add_lr",
                            name="Reassociate Addition Left-to-Right",
                            description="(a + b) + c -> a + (b + c)",
                            stmt_path=spath, expr_path=epath,
                            preconditions=("no_nan_or_inf", "real_algebraic_associativity"),
                            supported_models=_REAL_ONLY,
                            effects=("changes_reduction_tree",),
                            cost_delta_hint=0, reversible=True, inverse_kind="reassoc_add_rl",
                            verifiable_in_lean=True,
                        ))
                    if isinstance(e.rhs, ast.BinOp) and e.rhs.op == "+":
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("reassoc_add_rl", spath, epath),
                            kind="reassoc_add_rl",
                            name="Reassociate Addition Right-to-Left",
                            description="a + (b + c) -> (a + b) + c",
                            stmt_path=spath, expr_path=epath,
                            preconditions=("no_nan_or_inf", "real_algebraic_associativity"),
                            supported_models=_REAL_ONLY,
                            effects=("changes_reduction_tree",),
                            cost_delta_hint=0, reversible=True, inverse_kind="reassoc_add_lr",
                            verifiable_in_lean=True,
                        ))
                if isinstance(e, ast.BinOp) and e.op == "*":
                    if isinstance(e.lhs, ast.BinOp) and e.lhs.op == "*":
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("reassoc_mul_lr", spath, epath),
                            kind="reassoc_mul_lr",
                            name="Reassociate Multiplication Left-to-Right",
                            description="(a * b) * c -> a * (b * c)",
                            stmt_path=spath, expr_path=epath,
                            preconditions=("no_nan_or_inf", "no_overflow_or_subnormal_for_fp"),
                            supported_models=_REAL_AND_FP_COND,
                            effects=("changes_mul_tree",),
                            cost_delta_hint=0, reversible=True, inverse_kind="reassoc_mul_rl",
                            verifiable_in_lean=True,
                        ))
                    if isinstance(e.rhs, ast.BinOp) and e.rhs.op == "*":
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("reassoc_mul_rl", spath, epath),
                            kind="reassoc_mul_rl",
                            name="Reassociate Multiplication Right-to-Left",
                            description="a * (b * c) -> (a * b) * c",
                            stmt_path=spath, expr_path=epath,
                            preconditions=("no_nan_or_inf", "no_overflow_or_subnormal_for_fp"),
                            supported_models=_REAL_AND_FP_COND,
                            effects=("changes_mul_tree",),
                            cost_delta_hint=0, reversible=True, inverse_kind="reassoc_mul_lr",
                            verifiable_in_lean=True,
                        ))

                # 3. Subtraction / Cancellation & Identity Elimination / Introduction
                if isinstance(e, ast.BinOp) and e.op == "-":
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("sub_to_add_neg", spath, epath),
                        kind="sub_to_add_neg",
                        name="Convert Subtraction to Add-Neg",
                        description="a - b -> a + (-b)",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf",),
                        supported_models=_REAL_AND_FP_COND,
                        effects=("exposes_additive_assoc",),
                        cost_delta_hint=+1, reversible=True, inverse_kind="add_neg_to_sub",
                        verifiable_in_lean=True,
                    ))
                    if _expr_eq(e.lhs, e.rhs) and _expr_is_guaranteed_defined(e.lhs):
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("elim_sub_self", spath, epath),
                            kind="elim_sub_self",
                            name="Eliminate Self-Subtraction",
                            description="a - a -> 0.0",
                            stmt_path=spath, expr_path=epath,
                            preconditions=("no_nan_or_inf", "expr_guaranteed_defined"),
                            supported_models=_REAL_ONLY,
                            effects=("cancels_redundant_terms",),
                            cost_delta_hint=-1, reversible=False, inverse_kind=None,
                            verifiable_in_lean=True,
                        ))
                if isinstance(e, ast.BinOp) and e.op == "+" and isinstance(e.rhs, ast.UnaryOp) and e.rhs.op == "-":
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("add_neg_to_sub", spath, epath),
                        kind="add_neg_to_sub",
                        name="Fold Add-Neg to Subtraction",
                        description="a + (-b) -> a - b",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf",),
                        supported_models=_REAL_AND_FP_COND,
                        effects=("eliminates_unary_neg",),
                        cost_delta_hint=-1, reversible=True, inverse_kind="sub_to_add_neg",
                        verifiable_in_lean=True,
                    ))
                    if _expr_eq(e.lhs, e.rhs.arg) and _expr_is_guaranteed_defined(e.lhs):
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("elim_add_neg_self", spath, epath),
                            kind="elim_add_neg_self",
                            name="Eliminate Additive Inverse Pair",
                            description="a + (-a) -> 0.0",
                            stmt_path=spath, expr_path=epath,
                            preconditions=("no_nan_or_inf", "expr_guaranteed_defined"),
                            supported_models=_REAL_ONLY,
                            effects=("cancels_additive_inverse",),
                            cost_delta_hint=-1, reversible=False, inverse_kind=None,
                            verifiable_in_lean=True,
                        ))
                if isinstance(e, ast.BinOp) and e.op == "+" and (_is_lit(e.rhs, 0.0) or _is_lit(e.lhs, 0.0)):
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("elim_add_zero", spath, epath),
                        kind="elim_add_zero",
                        name="Eliminate Additive Identity",
                        description="e + 0.0 -> e",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf", "no_signed_zero_obs"),
                        supported_models=_FINITE_AND_REAL,
                        effects=("reduces_add_count_by_1",),
                        cost_delta_hint=-1, reversible=True, inverse_kind="intro_add_zero",
                        verifiable_in_lean=True,
                    ))
                if isinstance(e, ast.BinOp) and e.op == "*" and (_is_lit(e.rhs, 1.0) or _is_lit(e.lhs, 1.0)):
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("elim_mul_one", spath, epath),
                        kind="elim_mul_one",
                        name="Eliminate Multiplicative Identity",
                        description="e * 1.0 -> e",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf", "no_signed_zero_obs"),
                        supported_models=_FINITE_AND_REAL,
                        effects=("reduces_mul_count_by_1",),
                        cost_delta_hint=-1, reversible=True, inverse_kind="intro_mul_one",
                        verifiable_in_lean=True,
                    ))
                if isinstance(e, ast.UnaryOp) and e.op == "-" and isinstance(e.arg, ast.UnaryOp) and e.arg.op == "-":
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("elim_double_neg", spath, epath),
                        kind="elim_double_neg",
                        name="Eliminate Double Negation",
                        description="-(-e) -> e",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf", "no_signed_zero_obs"),
                        supported_models=_FINITE_AND_REAL,
                        effects=("reduces_neg_count_by_2",),
                        cost_delta_hint=-1, reversible=True, inverse_kind="intro_double_neg",
                        verifiable_in_lean=True,
                    ))

                # 4. Strength Reduction & Expansion
                if isinstance(e, ast.BinOp) and e.op == "/":
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("div_to_mul_inv", spath, epath),
                        kind="div_to_mul_inv",
                        name="Strength-Reduce Division to Reciprocal Multiply",
                        description="a / b -> a * (1.0 / b)",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf", "nonzero_divisor"),
                        supported_models=_REAL_AND_FP_COND,
                        effects=("enables_reciprocal_hoisting",),
                        cost_delta_hint=+1, reversible=True, inverse_kind="mul_inv_to_div",
                        verifiable_in_lean=True,
                    ))
                    if isinstance(e.rhs, ast.UnaryOp) and e.rhs.op == "sqrt" and _is_lit(e.lhs, 1.0):
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("inv_sqrt_to_rsqrt", spath, epath),
                            kind="inv_sqrt_to_rsqrt",
                            name="Fuse 1/sqrt(x) to rsqrt(x)",
                            description="1.0 / sqrt(x) -> rsqrt(x)",
                            stmt_path=spath, expr_path=epath,
                            preconditions=("no_nan_or_inf", "positive_sqrt_domain"),
                            supported_models=_REAL_AND_FP_COND,
                            effects=("reduces_div_sqrt_to_rsqrt",),
                            cost_delta_hint=-1, reversible=True, inverse_kind="rsqrt_to_inv_sqrt",
                            verifiable_in_lean=True,
                        ))
                if isinstance(e, ast.BinOp) and e.op == "*" and isinstance(e.rhs, ast.BinOp) and e.rhs.op == "/" and _is_lit(e.rhs.lhs, 1.0):
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("mul_inv_to_div", spath, epath),
                        kind="mul_inv_to_div",
                        name="Fold Reciprocal Multiply to Division",
                        description="a * (1.0 / b) -> a / b",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf", "nonzero_divisor"),
                        supported_models=_REAL_AND_FP_COND,
                        effects=("reduces_mul_count_by_1",),
                        cost_delta_hint=-1, reversible=True, inverse_kind="div_to_mul_inv",
                        verifiable_in_lean=True,
                    ))
                if isinstance(e, ast.UnaryOp) and e.op == "rsqrt":
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("rsqrt_to_inv_sqrt", spath, epath),
                        kind="rsqrt_to_inv_sqrt",
                        name="Expand rsqrt(x) to 1.0 / sqrt(x)",
                        description="rsqrt(x) -> 1.0 / sqrt(x)",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf", "positive_sqrt_domain"),
                        supported_models=_REAL_AND_FP_COND,
                        effects=("exposes_explicit_sqrt_div",),
                        cost_delta_hint=+1, reversible=True, inverse_kind="inv_sqrt_to_rsqrt",
                        verifiable_in_lean=True,
                    ))
                if isinstance(e, ast.UnaryOp) and e.op == "sigmoid":
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("sigmoid_expand", spath, epath),
                        kind="sigmoid_expand",
                        name="Expand sigmoid(x)",
                        description="sigmoid(x) -> 1.0 / (1.0 + exp(-x))",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf",),
                        supported_models=_REAL_AND_FP_COND,
                        effects=("exposes_exp_substructure",),
                        cost_delta_hint=+1, reversible=True, inverse_kind="sigmoid_fold",
                        verifiable_in_lean=True,
                    ))
                if (
                    isinstance(e, ast.BinOp) and e.op == "/" and _is_lit(e.lhs, 1.0)
                    and isinstance(e.rhs, ast.BinOp) and e.rhs.op == "+" and _is_lit(e.rhs.lhs, 1.0)
                    and isinstance(e.rhs.rhs, ast.UnaryOp) and e.rhs.rhs.op == "exp"
                    and isinstance(e.rhs.rhs.arg, ast.UnaryOp) and e.rhs.rhs.arg.op == "-"
                ):
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("sigmoid_fold", spath, epath),
                        kind="sigmoid_fold",
                        name="Fold 1/(1+exp(-x)) to sigmoid(x)",
                        description="1.0 / (1.0 + exp(-x)) -> sigmoid(x)",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf",),
                        supported_models=_REAL_AND_FP_COND,
                        effects=("fuses_sigmoid_activation",),
                        cost_delta_hint=-1, reversible=True, inverse_kind="sigmoid_expand",
                        verifiable_in_lean=True,
                    ))

                # 5. Cost-increasing identity / redundant-subgraph introductions at root store expr
                if epath == () and isinstance(st, ast.StoreStmt):
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("intro_add_zero", spath, epath),
                        kind="intro_add_zero",
                        name="Introduce Additive Identity (Cost-Increasing)",
                        description="e -> e + 0.0",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf", "no_signed_zero_obs"),
                        supported_models=_FINITE_AND_REAL,
                        effects=("increases_add_count_by_1",),
                        cost_delta_hint=+1, reversible=True, inverse_kind="elim_add_zero",
                        verifiable_in_lean=True,
                    ))
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("intro_mul_one", spath, epath),
                        kind="intro_mul_one",
                        name="Introduce Multiplicative Identity (Cost-Increasing)",
                        description="e -> e * 1.0",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf", "no_signed_zero_obs"),
                        supported_models=_FINITE_AND_REAL,
                        effects=("increases_mul_count_by_1",),
                        cost_delta_hint=+1, reversible=True, inverse_kind="elim_mul_one",
                        verifiable_in_lean=True,
                    ))
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("insert_identity_subgraph", spath, epath),
                        kind="insert_identity_subgraph",
                        name="Insert Identity-Preserving Subgraph (Cost-Increasing)",
                        description="e -> (e * 1.0) + 0.0",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("no_nan_or_inf", "no_signed_zero_obs"),
                        supported_models=_FINITE_AND_REAL,
                        effects=("inserts_neutral_affine_subgraph",),
                        cost_delta_hint=+1, reversible=True, inverse_kind="elim_add_zero",
                        verifiable_in_lean=True,
                    ))

                # 6. Intermediate variable introduction (`let_introduce`) on nontrivial subexpressions
                if epath != () and _expr_is_nontrivial(e) and isinstance(st, ast.StoreStmt):
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("let_introduce", spath, epath),
                        kind="let_introduce",
                        name="Introduce Intermediate Variable (`let`)",
                        description="Extract subexpression into a named `let` binding (BITWISE safe!)",
                        stmt_path=spath, expr_path=epath,
                        preconditions=("pure_subexpression",),
                        supported_models=_ALL_MODELS,
                        effects=("introduces_local_binding",),
                        cost_delta_hint=0, reversible=True, inverse_kind="let_eliminate",
                        verifiable_in_lean=True,
                    ))

            # 7. Common Subexpression Extraction (`cse_extract`) on repeated nontrivial subexprs
            if isinstance(st, ast.StoreStmt):
                seen_counts: Dict[str, Tuple[int, Tuple[int, ...]]] = {}
                for ep, sub in _collect_expr_nodes(root_expr):
                    if ep != () and _expr_is_nontrivial(sub):
                        k = _expr_key(sub)
                        cnt, first_p = seen_counts.get(k, (0, ep))
                        seen_counts[k] = (cnt + 1, first_p)
                for k, (cnt, first_p) in sorted(seen_counts.items()):
                    if cnt >= 2:
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("cse_extract", spath, first_p, (("key", k),)),
                            kind="cse_extract",
                            name="Common Subexpression Extraction (CSE)",
                            description=f"Extract {cnt}x repeated subexpression into a single `let` binding",
                            stmt_path=spath, expr_path=first_p,
                            preconditions=("pure_repeated_subexpression",),
                            supported_models=_ALL_MODELS,
                            effects=("eliminates_duplicate_subexpr_evals",),
                            cost_delta_hint=-1, reversible=True, inverse_kind="let_eliminate",
                            verifiable_in_lean=True,
                            params=(("target_key", k), ("occurrences", cnt)),
                        ))

        # 8. Intermediate variable elimination (`let_eliminate`) for scalar `LetStmt`
        if isinstance(st, ast.LetStmt) and len(st.targets) == 1 and not isinstance(st.rhs, (ast.TileFoldExpr, ast.ScanFoldExpr)):
            _emit(SemanticTransformation(
                transform_id=_make_tid("let_eliminate", spath, (), (("var", st.targets[0]),)),
                kind="let_eliminate",
                name=f"Eliminate/Inline Intermediate Variable `{st.targets[0]}`",
                description=f"Inline `let {st.targets[0]} = ...` into subsequent uses (BITWISE safe!)",
                stmt_path=spath, expr_path=(),
                preconditions=("scalar_pure_let",),
                supported_models=_ALL_MODELS,
                effects=("inlines_local_binding",),
                cost_delta_hint=0, reversible=True, inverse_kind="let_introduce",
                verifiable_in_lean=True,
                params=(("var", st.targets[0]),),
            ))

        # 9. Loop interchange (`par_interchange`) on nested pure `par` loops with distinct bounds
        if (
            isinstance(st, ast.ParStmt)
            and len(st.body) == 1
            and isinstance(st.body[0], ast.ParStmt)
            and str(st.bound) != str(st.body[0].bound)
        ):
            inner = st.body[0]
            _emit(SemanticTransformation(
                transform_id=_make_tid("par_interchange", spath, ()),
                kind="par_interchange",
                name=f"Parallel Loop Interchange ({st.var} <-> {inner.var})",
                description=f"Swap nested independent parallel loops `par {st.var}` and `par {inner.var}`",
                stmt_path=spath, expr_path=(),
                preconditions=("independent_parallel_loops", "distinct_dim_bounds"),
                supported_models=_ALL_MODELS,
                effects=("changes_iteration_order_schedule",),
                cost_delta_hint=0, reversible=True, inverse_kind="par_interchange",
                verifiable_in_lean=True,
            ))

        # 10. Reduction decomposition & recomposition (`reduction_scale_pullout/pushin`, `reduction_sum_split/fuse`)
        if isinstance(st, ast.ParStmt) and len(st.body) == 2:
            s0, s1 = st.body[0], st.body[1]
            if isinstance(s0, ast.LetStmt) and isinstance(s0.rhs, ast.TileFoldExpr) and s0.rhs.monoid == "Sum" and isinstance(s1, ast.StoreStmt):
                tf = s0.rhs
                fv = s0.targets[0]
                # Pullout: fold { c * body }, store fv -> fold { body }, store c * fv
                if (
                    isinstance(s1.rhs, ast.VarRef) and s1.rhs.name == fv
                    and isinstance(tf.result, ast.BinOp) and tf.result.op == "*"
                    and not tf.body_stmts
                ):
                    if not _expr_mentions_var(tf.result.lhs, tf.var):
                        _emit(SemanticTransformation(
                            transform_id=_make_tid("reduction_scale_pullout", spath, ()),
                            kind="reduction_scale_pullout",
                            name="Reduction Scalar Pull-Out",
                            description="Pull loop-invariant multiplier outside Sum tile_fold",
                            stmt_path=spath, expr_path=(),
                            preconditions=("no_nan_or_inf", "loop_invariant_scalar", "real_algebraic"),
                            supported_models=_REAL_ONLY,
                            effects=("reduces_muls_from_K_to_1",),
                            cost_delta_hint=-1, reversible=True, inverse_kind="reduction_scale_pushin",
                            verifiable_in_lean=True,
                        ))
                # Pushin (cost-increasing!): fold { body }, store c * fv -> fold { c * body }, store fv
                if (
                    isinstance(s1.rhs, ast.BinOp) and s1.rhs.op == "*"
                    and isinstance(s1.rhs.rhs, ast.VarRef) and s1.rhs.rhs.name == fv
                    and not _expr_mentions_var(s1.rhs.lhs, tf.var)
                    and not tf.body_stmts
                ):
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("reduction_scale_pushin", spath, ()),
                        kind="reduction_scale_pushin",
                        name="Reduction Scalar Push-In (Cost-Increasing)",
                        description="Push loop-invariant multiplier inside Sum tile_fold",
                        stmt_path=spath, expr_path=(),
                        preconditions=("no_nan_or_inf", "loop_invariant_scalar", "real_algebraic"),
                        supported_models=_REAL_ONLY,
                        effects=("increases_muls_from_1_to_K",),
                        cost_delta_hint=+1, reversible=True, inverse_kind="reduction_scale_pullout",
                        verifiable_in_lean=True,
                    ))
                # Sum split (cost-increasing!): fold { a + b }, store fv -> fold { a } + fold { b }
                if (
                    isinstance(s1.rhs, ast.VarRef) and s1.rhs.name == fv
                    and isinstance(tf.result, ast.BinOp) and tf.result.op == "+"
                    and not tf.body_stmts
                ):
                    _emit(SemanticTransformation(
                        transform_id=_make_tid("reduction_sum_split", spath, ()),
                        kind="reduction_sum_split",
                        name="Reduction Sum Split (Cost-Increasing)",
                        description="Split sum_k(a + b) -> sum_k(a) + sum_k(b)",
                        stmt_path=spath, expr_path=(),
                        preconditions=("no_nan_or_inf", "real_algebraic"),
                        supported_models=_REAL_ONLY,
                        effects=("splits_single_reduction_into_two",),
                        cost_delta_hint=+1, reversible=True, inverse_kind="reduction_sum_fuse",
                        verifiable_in_lean=True,
                    ))

        if isinstance(st, ast.ParStmt) and len(st.body) == 3:
            s0, s1, s2 = st.body[0], st.body[1], st.body[2]
            if (
                isinstance(s0, ast.LetStmt) and isinstance(s0.rhs, ast.TileFoldExpr) and s0.rhs.monoid == "Sum"
                and isinstance(s1, ast.LetStmt) and isinstance(s1.rhs, ast.TileFoldExpr) and s1.rhs.monoid == "Sum"
                and s0.rhs.bound == s1.rhs.bound and s0.rhs.var == s1.rhs.var
                and not s0.rhs.body_stmts and not s1.rhs.body_stmts
                and isinstance(s2, ast.StoreStmt) and isinstance(s2.rhs, ast.BinOp) and s2.rhs.op == "+"
                and isinstance(s2.rhs.lhs, ast.VarRef) and isinstance(s2.rhs.rhs, ast.VarRef)
                and {s2.rhs.lhs.name, s2.rhs.rhs.name} == {s0.targets[0], s1.targets[0]}
            ):
                _emit(SemanticTransformation(
                    transform_id=_make_tid("reduction_sum_fuse", spath, ()),
                    kind="reduction_sum_fuse",
                    name="Reduction Sum Fusion",
                    description="Fuse sum_k(a) + sum_k(b) -> sum_k(a + b)",
                    stmt_path=spath, expr_path=(),
                    preconditions=("no_nan_or_inf", "real_algebraic"),
                    supported_models=_REAL_ONLY,
                    effects=("fuses_two_reductions_into_one",),
                    cost_delta_hint=-1, reversible=True, inverse_kind="reduction_sum_split",
                    verifiable_in_lean=True,
                ))

        # 11. Loop distribution (`par_distribute`) on multi-store `par` with disjoint writes
        if isinstance(st, ast.ParStmt) and len(st.body) >= 2 and all(isinstance(x, ast.StoreStmt) for x in st.body):
            targets = [x.target for x in st.body if isinstance(x, ast.StoreStmt)]
            if len(set(targets)) == len(targets):
                _emit(SemanticTransformation(
                    transform_id=_make_tid("par_distribute", spath, ()),
                    kind="par_distribute",
                    name="Parallel Loop Distribution",
                    description="Distribute multi-output `par` loop into separate `par` loops",
                    stmt_path=spath, expr_path=(),
                    preconditions=("disjoint_store_targets", "no_cross_store_reads"),
                    supported_models=_ALL_MODELS,
                    effects=("separates_independent_output_loops",),
                    cost_delta_hint=0, reversible=True, inverse_kind="par_fuse",
                    verifiable_in_lean=True,
                ))

    # 12. Top-level loop fusion (`par_fuse`) for adjacent identical-bound independent `par` loops
    for i in range(len(prog.body) - 1):
        a, b = prog.body[i], prog.body[i + 1]
        if (
            isinstance(a, ast.ParStmt) and isinstance(b, ast.ParStmt)
            and str(a.bound) == str(b.bound) and a.var == b.var
            and all(isinstance(x, ast.StoreStmt) for x in a.body)
            and all(isinstance(x, ast.StoreStmt) for x in b.body)
        ):
            wa = {x.target for x in a.body if isinstance(x, ast.StoreStmt)}
            wb = {x.target for x in b.body if isinstance(x, ast.StoreStmt)}
            if not (wa & wb):
                _emit(SemanticTransformation(
                    transform_id=_make_tid("par_fuse", (i,), ()),
                    kind="par_fuse",
                    name=f"Parallel Loop Fusion (stages {i} + {i+1})",
                    description="Fuse adjacent same-bound independent `par` loops",
                    stmt_path=(i,), expr_path=(),
                    preconditions=("identical_bounds", "disjoint_store_targets"),
                    supported_models=_ALL_MODELS,
                    effects=("reduces_loop_launch_overhead",),
                    cost_delta_hint=0, reversible=True, inverse_kind="par_distribute",
                    verifiable_in_lean=True,
                ))

    return found


# ---------------------------------------------------------------------------
# 4. Application, Composition, Independent Verification & Seeded Sampling
# ---------------------------------------------------------------------------

def _apply_expr_transform(kind: str, e: ast.Expr) -> ast.Expr:
    if kind == "left_factor":
        assert isinstance(e, ast.BinOp) and isinstance(e.lhs, ast.BinOp) and isinstance(e.rhs, ast.BinOp)
        return ast.BinOp("*", e.lhs.lhs, ast.BinOp("+", e.lhs.rhs, e.rhs.rhs))
    if kind == "right_factor":
        assert isinstance(e, ast.BinOp) and isinstance(e.lhs, ast.BinOp) and isinstance(e.rhs, ast.BinOp)
        return ast.BinOp("*", ast.BinOp("+", e.lhs.lhs, e.rhs.lhs), e.lhs.rhs)
    if kind == "left_expand":
        assert isinstance(e, ast.BinOp) and isinstance(e.rhs, ast.BinOp)
        return ast.BinOp("+", ast.BinOp("*", e.lhs, e.rhs.lhs), ast.BinOp("*", e.lhs, e.rhs.rhs))
    if kind == "right_expand":
        assert isinstance(e, ast.BinOp) and isinstance(e.lhs, ast.BinOp)
        return ast.BinOp("+", ast.BinOp("*", e.lhs.lhs, e.rhs), ast.BinOp("*", e.lhs.rhs, e.rhs))
    if kind in ("commute_add", "commute_mul", "commute_max", "commute_min"):
        assert isinstance(e, ast.BinOp)
        return ast.BinOp(e.op, e.rhs, e.lhs)
    if kind == "reassoc_add_lr":
        assert isinstance(e, ast.BinOp) and isinstance(e.lhs, ast.BinOp)
        return ast.BinOp("+", e.lhs.lhs, ast.BinOp("+", e.lhs.rhs, e.rhs))
    if kind == "reassoc_add_rl":
        assert isinstance(e, ast.BinOp) and isinstance(e.rhs, ast.BinOp)
        return ast.BinOp("+", ast.BinOp("+", e.lhs, e.rhs.lhs), e.rhs.rhs)
    if kind == "reassoc_mul_lr":
        assert isinstance(e, ast.BinOp) and isinstance(e.lhs, ast.BinOp)
        return ast.BinOp("*", e.lhs.lhs, ast.BinOp("*", e.lhs.rhs, e.rhs))
    if kind == "reassoc_mul_rl":
        assert isinstance(e, ast.BinOp) and isinstance(e.rhs, ast.BinOp)
        return ast.BinOp("*", ast.BinOp("*", e.lhs, e.rhs.lhs), e.rhs.rhs)
    if kind == "sub_to_add_neg":
        assert isinstance(e, ast.BinOp)
        return ast.BinOp("+", e.lhs, ast.UnaryOp("-", e.rhs))
    if kind == "add_neg_to_sub":
        assert isinstance(e, ast.BinOp) and isinstance(e.rhs, ast.UnaryOp)
        return ast.BinOp("-", e.lhs, e.rhs.arg)
    if kind in ("elim_sub_self", "elim_add_neg_self"):
        return ast.NumLit(0.0)
    if kind == "elim_add_zero":
        assert isinstance(e, ast.BinOp)
        return e.lhs if _is_lit(e.rhs, 0.0) else e.rhs
    if kind == "elim_mul_one":
        assert isinstance(e, ast.BinOp)
        return e.lhs if _is_lit(e.rhs, 1.0) else e.rhs
    if kind == "elim_double_neg":
        assert isinstance(e, ast.UnaryOp) and isinstance(e.arg, ast.UnaryOp)
        return e.arg.arg
    if kind == "intro_add_zero":
        return ast.BinOp("+", e, ast.NumLit(0.0))
    if kind == "intro_mul_one":
        return ast.BinOp("*", e, ast.NumLit(1.0))
    if kind == "intro_double_neg":
        return ast.UnaryOp("-", ast.UnaryOp("-", e))
    if kind == "insert_identity_subgraph":
        return ast.BinOp("+", ast.BinOp("*", e, ast.NumLit(1.0)), ast.NumLit(0.0))
    if kind == "div_to_mul_inv":
        assert isinstance(e, ast.BinOp)
        return ast.BinOp("*", e.lhs, ast.BinOp("/", ast.NumLit(1.0), e.rhs))
    if kind == "mul_inv_to_div":
        assert isinstance(e, ast.BinOp) and isinstance(e.rhs, ast.BinOp)
        return ast.BinOp("/", e.lhs, e.rhs.rhs)
    if kind == "rsqrt_to_inv_sqrt":
        assert isinstance(e, ast.UnaryOp)
        return ast.BinOp("/", ast.NumLit(1.0), ast.UnaryOp("sqrt", e.arg))
    if kind == "inv_sqrt_to_rsqrt":
        assert isinstance(e, ast.BinOp) and isinstance(e.rhs, ast.UnaryOp)
        return ast.UnaryOp("rsqrt", e.rhs.arg)
    if kind == "sigmoid_expand":
        assert isinstance(e, ast.UnaryOp)
        return ast.BinOp("/", ast.NumLit(1.0), ast.BinOp("+", ast.NumLit(1.0), ast.UnaryOp("exp", ast.UnaryOp("-", e.arg))))
    if kind == "sigmoid_fold":
        assert isinstance(e, ast.BinOp) and isinstance(e.rhs, ast.BinOp) and isinstance(e.rhs.rhs, ast.UnaryOp) and isinstance(e.rhs.rhs.arg, ast.UnaryOp)
        return ast.UnaryOp("sigmoid", e.rhs.rhs.arg.arg)
    raise ValueError(f"Unsupported expression transformation kind: {kind!r}")


def apply_transformation(
    program: Union[str, ast.BeanProgram],
    transformation: SemanticTransformation,
    *,
    contract: Optional[TransformContract] = None,
    certify: bool = False,
    lean_dir: Optional[str] = None,
) -> TransformationResult:
    """Apply a single `SemanticTransformation`, typecheck the result, compute before/after
    symbolic costs, and optionally produce a Lean-4-checked `EquivalenceCertificate`."""
    ref_prog = _as_prog(program)
    cost_before = cost.analyze_program_cost(ref_prog)
    cand_prog = _clone_prog(ref_prog)
    k = transformation.kind
    spath = transformation.stmt_path
    epath = transformation.expr_path

    if k == "par_fuse":
        idx = spath[0]
        p_a, p_b = cand_prog.body[idx], cand_prog.body[idx + 1]
        assert isinstance(p_a, ast.ParStmt) and isinstance(p_b, ast.ParStmt)
        fused = replace(p_a, body=list(p_a.body) + list(p_b.body))
        cand_prog.body = cand_prog.body[:idx] + [fused] + cand_prog.body[idx + 2:]
    elif k == "par_distribute":
        parent_list, idx = _get_stmt_list_and_idx(cand_prog.body, spath)
        p_st = parent_list[idx]
        assert isinstance(p_st, ast.ParStmt)
        split_pars = [
            ast.ParStmt(node_id=f"{p_st.node_id}_d{j}", var=p_st.var, bound=p_st.bound, body=[sub])
            for j, sub in enumerate(p_st.body)
        ]
        parent_list[idx:idx + 1] = split_pars
    elif k == "par_interchange":
        parent_list, idx = _get_stmt_list_and_idx(cand_prog.body, spath)
        outer = parent_list[idx]
        assert isinstance(outer, ast.ParStmt) and len(outer.body) == 1 and isinstance(outer.body[0], ast.ParStmt)
        inner = outer.body[0]
        new_inner = replace(outer, body=list(inner.body))
        new_outer = replace(inner, body=[new_inner])
        parent_list[idx] = new_outer
    elif k == "reduction_scale_pullout":
        parent_list, idx = _get_stmt_list_and_idx(cand_prog.body, spath)
        p_st = parent_list[idx]
        assert isinstance(p_st, ast.ParStmt)
        s0, s1 = p_st.body[0], p_st.body[1]
        assert isinstance(s0, ast.LetStmt) and isinstance(s0.rhs, ast.TileFoldExpr) and isinstance(s1, ast.StoreStmt)
        assert isinstance(s0.rhs.result, ast.BinOp) and s0.rhs.result.op == "*"
        c_expr, body_expr = s0.rhs.result.lhs, s0.rhs.result.rhs
        new_tf = replace(s0.rhs, result=body_expr)
        p_st.body[0] = replace(s0, rhs=new_tf)
        p_st.body[1] = replace(s1, rhs=ast.BinOp("*", c_expr, ast.VarRef(s0.targets[0])))
    elif k == "reduction_scale_pushin":
        parent_list, idx = _get_stmt_list_and_idx(cand_prog.body, spath)
        p_st = parent_list[idx]
        assert isinstance(p_st, ast.ParStmt)
        s0, s1 = p_st.body[0], p_st.body[1]
        assert isinstance(s0, ast.LetStmt) and isinstance(s0.rhs, ast.TileFoldExpr) and isinstance(s1, ast.StoreStmt)
        assert isinstance(s1.rhs, ast.BinOp) and s1.rhs.op == "*"
        c_expr = s1.rhs.lhs
        new_tf = replace(s0.rhs, result=ast.BinOp("*", c_expr, s0.rhs.result))
        p_st.body[0] = replace(s0, rhs=new_tf)
        p_st.body[1] = replace(s1, rhs=ast.VarRef(s0.targets[0]))
    elif k == "reduction_sum_split":
        parent_list, idx = _get_stmt_list_and_idx(cand_prog.body, spath)
        p_st = parent_list[idx]
        assert isinstance(p_st, ast.ParStmt)
        s0, s1 = p_st.body[0], p_st.body[1]
        assert isinstance(s0, ast.LetStmt) and isinstance(s0.rhs, ast.TileFoldExpr) and isinstance(s1, ast.StoreStmt)
        assert isinstance(s0.rhs.result, ast.BinOp) and s0.rhs.result.op == "+"
        a_e, b_e = s0.rhs.result.lhs, s0.rhs.result.rhs
        v0 = f"{s0.targets[0]}_a"
        v1 = f"{s0.targets[0]}_b"
        tf0 = replace(s0.rhs, node_id=f"{s0.rhs.node_id}_a", result=a_e)
        tf1 = replace(s0.rhs, node_id=f"{s0.rhs.node_id}_b", result=b_e)
        p_st.body = [
            ast.LetStmt(targets=[v0], rhs=tf0),
            ast.LetStmt(targets=[v1], rhs=tf1),
            replace(s1, rhs=ast.BinOp("+", ast.VarRef(v0), ast.VarRef(v1))),
        ]
    elif k == "reduction_sum_fuse":
        parent_list, idx = _get_stmt_list_and_idx(cand_prog.body, spath)
        p_st = parent_list[idx]
        assert isinstance(p_st, ast.ParStmt)
        s0, s1, s2 = p_st.body[0], p_st.body[1], p_st.body[2]
        assert isinstance(s0, ast.LetStmt) and isinstance(s0.rhs, ast.TileFoldExpr)
        assert isinstance(s1, ast.LetStmt) and isinstance(s1.rhs, ast.TileFoldExpr)
        assert isinstance(s2, ast.StoreStmt)
        fused_tf = replace(s0.rhs, result=ast.BinOp("+", s0.rhs.result, s1.rhs.result))
        p_st.body = [
            ast.LetStmt(targets=[s0.targets[0]], rhs=fused_tf),
            replace(s2, rhs=ast.VarRef(s0.targets[0])),
        ]
    elif k == "let_introduce":
        parent_list, idx = _get_stmt_list_and_idx(cand_prog.body, spath)
        st = parent_list[idx]
        assert isinstance(st, ast.StoreStmt)
        sub = _get_expr_at(st.rhs, epath)
        assert sub is not None
        vname = f"_t_{transformation.transform_id.split(':')[-1][:6]}"
        new_rhs = _replace_expr_at(st.rhs, epath, ast.VarRef(vname))
        parent_list[idx:idx + 1] = [ast.LetStmt(targets=[vname], rhs=sub), replace(st, rhs=new_rhs)]
    elif k == "cse_extract":
        parent_list, idx = _get_stmt_list_and_idx(cand_prog.body, spath)
        st = parent_list[idx]
        assert isinstance(st, ast.StoreStmt)
        sub = _get_expr_at(st.rhs, epath)
        assert sub is not None
        tkey = transformation.param_dict()["target_key"]
        vname = f"_cse_{transformation.transform_id.split(':')[-1][:6]}"
        new_rhs, _ = _replace_matching_subexpr(st.rhs, tkey, ast.VarRef(vname))
        parent_list[idx:idx + 1] = [ast.LetStmt(targets=[vname], rhs=sub), replace(st, rhs=new_rhs)]
    elif k == "let_eliminate":
        parent_list, idx = _get_stmt_list_and_idx(cand_prog.body, spath)
        st = parent_list[idx]
        assert isinstance(st, ast.LetStmt) and len(st.targets) == 1
        vname, rhs_val = st.targets[0], st.rhs
        for j in range(idx + 1, len(parent_list)):
            nxt = parent_list[j]
            if isinstance(nxt, ast.LetStmt) and not isinstance(nxt.rhs, (ast.TileFoldExpr, ast.ScanFoldExpr)):
                parent_list[j] = replace(nxt, rhs=_subst_var_in_expr(nxt.rhs, vname, rhs_val))
            elif isinstance(nxt, ast.StoreStmt):
                parent_list[j] = replace(nxt, rhs=_subst_var_in_expr(nxt.rhs, vname, rhs_val))
        parent_list.pop(idx)
    else:
        parent_list, idx = _get_stmt_list_and_idx(cand_prog.body, spath)
        st = parent_list[idx]
        if isinstance(st, ast.StoreStmt):
            sub = _get_expr_at(st.rhs, epath)
            assert sub is not None
            new_rhs = _replace_expr_at(st.rhs, epath, _apply_expr_transform(k, sub))
            parent_list[idx] = replace(st, rhs=new_rhs)
        elif isinstance(st, ast.LetStmt):
            sub = _get_expr_at(st.rhs, epath)
            assert sub is not None
            new_rhs = _replace_expr_at(st.rhs, epath, _apply_expr_transform(k, sub))
            parent_list[idx] = replace(st, rhs=new_rhs)
        else:
            raise ValueError(f"Unsupported target statement for {k!r}: {type(st).__name__}")

    typecheck_program(cand_prog)
    cost_after = cost.analyze_program_cost(cand_prog)

    cert: Optional[eq.EquivalenceCertificate] = None
    eq_res: Optional[eq.EquivalenceResult] = None
    if certify:
        c = contract or TransformContract(arithmetic_model=transformation.supported_models[0])
        eq_res = eq.prove_equivalence(
            ref_prog,
            cand_prog,
            arithmetic_model=c.arithmetic_model,
            assumptions=c.effective_assumptions(),
            lean_dir=lean_dir,
        )
        cert = eq_res.certificate

    return TransformationResult(
        program=cand_prog,
        bean_source=format_bean(cand_prog),
        transformation=transformation,
        cost_before=cost_before,
        cost_after=cost_after,
        certificate=cert,
        equiv_result=eq_res,
    )


def compose_transformations(
    transformations: Sequence[SemanticTransformation],
    *,
    name: str = "composed_transform",
) -> ComposedTransformation:
    """Compose a sequence of `SemanticTransformation`s into a single reusable descriptor."""
    if not transformations:
        raise ValueError("Cannot compose an empty transformation list")
    common_models = set(transformations[0].supported_models)
    for t in transformations[1:]:
        common_models &= set(t.supported_models)
    ordered_models = tuple(m for m in _ALL_MODELS if m in common_models)
    return ComposedTransformation(
        steps=tuple(transformations),
        name=name,
        supported_models=ordered_models,
        all_reversible=all(t.reversible for t in transformations),
        all_lean_verifiable=all(t.verifiable_in_lean for t in transformations),
    )


def apply_composed_transformation(
    program: Union[str, ast.BeanProgram],
    composed: ComposedTransformation,
    *,
    contract: Optional[TransformContract] = None,
    certify: bool = True,
    lean_dir: Optional[str] = None,
) -> TransformationResult:
    """Apply every step of `composed` sequentially, optionally certifying each hop AND
    transitively composing the certificates in Lean 4 via `compose_equivalence_certificates`!"""
    ref_prog = _as_prog(program)
    cost_before = cost.analyze_program_cost(ref_prog)
    cur = ref_prog
    step_progs: List[ast.BeanProgram] = [cur]
    step_costs: List[cost.SymbolicCostReport] = [cost_before]
    step_certs: List[eq.EquivalenceCertificate] = []

    c = contract or TransformContract(
        arithmetic_model=composed.supported_models[0] if composed.supported_models else eq.ArithmeticModel.REAL_ALGEBRAIC
    )
    for st in composed.steps:
        res = apply_transformation(cur, st, contract=c, certify=certify, lean_dir=lean_dir)
        cur = res.program
        step_progs.append(cur)
        step_costs.append(res.cost_after)
        if certify:
            if res.certificate is None or not (res.equiv_result and res.equiv_result.ok):
                return TransformationResult(
                    program=cur,
                    bean_source=format_bean(cur),
                    transformation=composed,
                    cost_before=cost_before,
                    cost_after=res.cost_after,
                    certificate=None,
                    equiv_result=res.equiv_result,
                    step_programs=tuple(step_progs),
                    step_costs=tuple(step_costs),
                    step_certificates=tuple(step_certs),
                )
            step_certs.append(res.certificate)

    final_cert: Optional[eq.EquivalenceCertificate] = None
    final_eq: Optional[eq.EquivalenceResult] = None
    if certify and step_certs:
        acc_cert = step_certs[0]
        acc_res = eq.verify_equivalence_certificate(step_progs[0], step_progs[1], acc_cert, lean_dir=lean_dir)
        for i in range(1, len(step_certs)):
            comp_res = eq.compose_equivalence_certificates(
                acc_cert, step_certs[i],
                step_progs[0], step_progs[i], step_progs[i + 1],
                lean_dir=lean_dir,
            )
            acc_res = comp_res
            if not comp_res.ok or comp_res.certificate is None:
                acc_cert = None
                break
            acc_cert = comp_res.certificate
        final_cert = acc_cert
        final_eq = acc_res

    return TransformationResult(
        program=cur,
        bean_source=format_bean(cur),
        transformation=composed,
        cost_before=cost_before,
        cost_after=step_costs[-1],
        certificate=final_cert,
        equiv_result=final_eq,
        step_programs=tuple(step_progs),
        step_costs=tuple(step_costs),
        step_certificates=tuple(step_certs),
    )


def verify_transformation(
    reference: Union[str, ast.BeanProgram],
    candidate: Union[str, ast.BeanProgram],
    certificate: eq.EquivalenceCertificate,
    *,
    lean_dir: Optional[str] = None,
) -> eq.EquivalenceResult:
    """Independently machine-check a transformation's `EquivalenceCertificate` in Lean 4."""
    return eq.verify_equivalence_certificate(reference, candidate, certificate, lean_dir=lean_dir)


def sample_equivalent_mutation(
    program: Union[str, ast.BeanProgram],
    contract: Optional[TransformContract] = None,
    seed: int = 0,
    *,
    certify: bool = False,
    lean_dir: Optional[str] = None,
) -> Optional[TransformationResult]:
    """Deterministically sample and apply one valid semantic transformation under `contract`."""
    cands = enumerate_transformations(program, contract)
    if not cands:
        return None
    rng = random.Random(int(seed))
    chosen = rng.choice(cands)
    return apply_transformation(program, chosen, contract=contract, certify=certify, lean_dir=lean_dir)


__all__ = [
    "TransformContract",
    "SemanticTransformation",
    "ComposedTransformation",
    "TransformationResult",
    "enumerate_transformations",
    "apply_transformation",
    "compose_transformations",
    "apply_composed_transformation",
    "verify_transformation",
    "sample_equivalent_mutation",
]
