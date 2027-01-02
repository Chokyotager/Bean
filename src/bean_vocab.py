"""Bean v0.6 Part 5 — Automatic Vocabulary Expansion & Reusable Capsule Synthesis (`bean_vocab.py`).

Extends Bean's `.gbean v2`, `.cbean`, `bean_equiv`, and `bean_cost` infrastructure to support
automatic discovery, generalisation, semantic deduplication, pruning, transplantation,
inlining/extraction, and hierarchical evolutionary reuse of computational abstractions.

Core capabilities:
  1. Repeated subgraph identification across populations of Bean programs / `.gbean v2` genomes.
  2. Structural canonicalisation & alpha-equivalence (`canonicalize_expr` -> positional `$0, $1, ...`).
  3. Automatic parameter extraction, type inference & creation of typed reusable `VocabCapsule`s
     (standing as valid typechecked `BeanProgram`s with explicit I/O & state ownership,
     bounded execution, `.gbean v2` round-trip encoding, and `.cbean`-compatible metadata).
  4. Genome-local vocabularies (`LocalVocabulary`) with stable IDs and JSON serialization.
  5. Cross-genome and cross-problem transplantation (`transplant_vocabulary`).
  6. Semantic deduplication certified by Lean 4 (`bean_equiv.prove_equivalence`), retaining
     the lower-cost representative (`bean_cost.analyze_program_cost`) and attaching the proof!
  7. Capsule extraction (`extract_capsule_occurrences`) and exact inlining (`inline_capsule`).
  8. Hierarchical mutation (`mutate_program_with_vocab`) & crossover (`crossover_programs_with_vocab`),
     making discovered subgraphs first-class reusable mutation primitives in subsequent evolution.
  9. Complexity-aware MDL / utility pruning (`prune_vocabulary`).

Zero external dependencies (100% Python stdlib core).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import random
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import bean_ast as ast
import bean_cost as cost
import bean_equiv as eq
from bean_gbean import format_bean
from bean_gbean_v2 import decode_gbean_v2, encode_bean_to_gbean_v2
from bean_typecheck import TypedProgram, typecheck_program


# ---------------------------------------------------------------------------
# 1. AST Utilities: Node Counting, Deep Substitution, Canonicalisation
# ---------------------------------------------------------------------------

def expr_op_count(e: ast.Expr) -> int:
    """Count operator nodes in an expression AST."""
    if isinstance(e, (ast.NumLit, ast.VarRef, ast.AbsentExpr)):
        return 0
    if isinstance(e, (ast.IndexExpr, ast.GatherExpr)):
        return sum(expr_op_count(ix) for ix in e.indices if ix is not None)
    if isinstance(e, ast.UnaryOp):
        return 1 + expr_op_count(e.arg)
    if isinstance(e, ast.BinOp):
        return 1 + expr_op_count(e.lhs) + expr_op_count(e.rhs)
    if isinstance(e, ast.MaskExpr):
        return 1 + expr_op_count(e.cond) + expr_op_count(e.true_val) + expr_op_count(e.false_val)
    if isinstance(e, ast.SafeIdxExpr):
        return 1 + expr_op_count(e.expr)
    if isinstance(e, ast.BitOpExpr):
        return 1 + sum(expr_op_count(a) for a in e.args)
    if isinstance(e, ast.ClampExpr):
        return 1 + expr_op_count(e.arg) + expr_op_count(e.lo) + expr_op_count(e.hi)
    if isinstance(e, ast.TupleExpr):
        return sum(expr_op_count(el) for el in e.elems)
    if isinstance(e, ast.LetExpr):
        return sum(expr_op_count(rhs) for _, rhs in e.bindings) + expr_op_count(e.result)
    return 1


def expr_depth(e: ast.Expr) -> int:
    if isinstance(e, (ast.NumLit, ast.VarRef, ast.AbsentExpr, ast.IndexExpr, ast.GatherExpr)):
        return 1
    if isinstance(e, ast.UnaryOp):
        return 1 + expr_depth(e.arg)
    if isinstance(e, ast.BinOp):
        return 1 + max(expr_depth(e.lhs), expr_depth(e.rhs))
    if isinstance(e, ast.MaskExpr):
        return 1 + max(expr_depth(e.cond), expr_depth(e.true_val), expr_depth(e.false_val))
    if isinstance(e, ast.ClampExpr):
        return 1 + max(expr_depth(e.arg), expr_depth(e.lo), expr_depth(e.hi))
    if isinstance(e, ast.BitOpExpr):
        return 1 + max((expr_depth(a) for a in e.args), default=0)
    return 1


def _atom_key(e: ast.Expr) -> Optional[str]:
    """Return a deterministic key for a leaf input atom (`VarRef` or `IndexExpr` on simple vars)."""
    if isinstance(e, ast.VarRef):
        return f"var:{e.name}"
    if isinstance(e, ast.IndexExpr) and all(isinstance(ix, (ast.VarRef, ast.NumLit)) for ix in e.indices):
        ix_s = ",".join(ix.name if isinstance(ix, ast.VarRef) else str(ix.value) for ix in e.indices)
        return f"idx:{e.tensor}[{ix_s}]"
    return None


@dataclass(frozen=True)
class CanonicalSubgraph:
    """Alpha-canonicalised expression subgraph with positional parameter slots `$0, $1, ...`."""

    canonical_expr: ast.Expr
    canonical_sexpr: str
    structural_hash: str
    arity: int
    op_count: int
    arg_bindings: Tuple[ast.Expr, ...]  # Original leaf expressions mapped to $0, $1, ...


def _expr_to_sexpr(e: ast.Expr) -> str:
    if isinstance(e, ast.NumLit):
        if isinstance(e.value, float):
            return f"(f {e.value:.8g})"
        return f"(i {e.value})"
    if isinstance(e, ast.VarRef):
        return e.name
    if isinstance(e, ast.UnaryOp):
        return f"({e.op} {_expr_to_sexpr(e.arg)})"
    if isinstance(e, ast.BinOp):
        return f"({e.op} {_expr_to_sexpr(e.lhs)} {_expr_to_sexpr(e.rhs)})"
    if isinstance(e, ast.MaskExpr):
        return f"(mask {_expr_to_sexpr(e.cond)} {_expr_to_sexpr(e.true_val)} {_expr_to_sexpr(e.false_val)})"
    if isinstance(e, ast.ClampExpr):
        return f"(clamp {_expr_to_sexpr(e.arg)} {_expr_to_sexpr(e.lo)} {_expr_to_sexpr(e.hi)})"
    if isinstance(e, ast.SafeIdxExpr):
        return f"({e.op} {_expr_to_sexpr(e.expr)} {e.bound})"
    if isinstance(e, ast.BitOpExpr):
        return f"({e.op} " + " ".join(_expr_to_sexpr(a) for a in e.args) + ")"
    if isinstance(e, ast.IndexExpr):
        ixs = " ".join(_expr_to_sexpr(ix) for ix in e.indices)
        return f"(idx {e.tensor} {ixs})"
    return f"(other {type(e).__name__})"


def canonicalize_expr(expr: ast.Expr) -> CanonicalSubgraph:
    """Alpha-canonicalise an expression subgraph into positional parameter slots `$0, $1, ...`.

    Identical structural patterns with different variable or tensor names
    (e.g., `X[i] * sigmoid(X[i])` vs `a * sigmoid(a)` vs `Y[j] * sigmoid(Y[j])`)
    canonicalise to the EXACT SAME `canonical_sexpr` and `structural_hash`.
    """
    slot_map: Dict[str, str] = {}
    bindings: List[ast.Expr] = []

    def _rec(e: ast.Expr) -> ast.Expr:
        ak = _atom_key(e)
        if ak is not None:
            if ak not in slot_map:
                slot = f"${len(bindings)}"
                slot_map[ak] = slot
                bindings.append(e)
            return ast.VarRef(name=slot_map[ak])
        if isinstance(e, ast.NumLit):
            return e
        if isinstance(e, ast.UnaryOp):
            return ast.UnaryOp(op=e.op, arg=_rec(e.arg))
        if isinstance(e, ast.BinOp):
            return ast.BinOp(op=e.op, lhs=_rec(e.lhs), rhs=_rec(e.rhs))
        if isinstance(e, ast.MaskExpr):
            return ast.MaskExpr(cond=_rec(e.cond), true_val=_rec(e.true_val), false_val=_rec(e.false_val))
        if isinstance(e, ast.ClampExpr):
            return ast.ClampExpr(arg=_rec(e.arg), lo=_rec(e.lo), hi=_rec(e.hi))
        if isinstance(e, ast.SafeIdxExpr):
            return ast.SafeIdxExpr(op=e.op, expr=_rec(e.expr), bound=e.bound)
        if isinstance(e, ast.BitOpExpr):
            return ast.BitOpExpr(op=e.op, args=[_rec(a) for a in e.args])
        # Unsupported complex leaf: abstract as an opaque positional input slot
        okey = f"expr:{_expr_to_sexpr(e)}"
        if okey not in slot_map:
            slot = f"${len(bindings)}"
            slot_map[okey] = slot
            bindings.append(e)
        return ast.VarRef(name=slot_map[okey])

    c_expr = _rec(expr)
    sexpr = _expr_to_sexpr(c_expr)
    h = hashlib.sha256(sexpr.encode("utf-8")).hexdigest()[:24]
    return CanonicalSubgraph(
        canonical_expr=c_expr,
        canonical_sexpr=sexpr,
        structural_hash=h,
        arity=len(bindings),
        op_count=expr_op_count(c_expr),
        arg_bindings=tuple(bindings),
    )


def substitute_expr(expr: ast.Expr, mapping: Mapping[str, ast.Expr]) -> ast.Expr:
    """Substitute variable names (including `$0, $1, ...`) with concrete AST expressions."""
    if isinstance(expr, ast.VarRef):
        return mapping.get(expr.name, expr)
    if isinstance(expr, ast.NumLit):
        return expr
    if isinstance(expr, ast.UnaryOp):
        return ast.UnaryOp(op=expr.op, arg=substitute_expr(expr.arg, mapping))
    if isinstance(expr, ast.BinOp):
        return ast.BinOp(op=expr.op, lhs=substitute_expr(expr.lhs, mapping), rhs=substitute_expr(expr.rhs, mapping))
    if isinstance(expr, ast.MaskExpr):
        return ast.MaskExpr(
            cond=substitute_expr(expr.cond, mapping),
            true_val=substitute_expr(expr.true_val, mapping),
            false_val=substitute_expr(expr.false_val, mapping),
        )
    if isinstance(expr, ast.ClampExpr):
        return ast.ClampExpr(
            arg=substitute_expr(expr.arg, mapping),
            lo=substitute_expr(expr.lo, mapping),
            hi=substitute_expr(expr.hi, mapping),
        )
    if isinstance(expr, ast.SafeIdxExpr):
        return ast.SafeIdxExpr(op=expr.op, expr=substitute_expr(expr.expr, mapping), bound=expr.bound)
    if isinstance(expr, ast.BitOpExpr):
        return ast.BitOpExpr(op=expr.op, args=[substitute_expr(a, mapping) for a in expr.args])
    if isinstance(expr, ast.IndexExpr):
        return ast.IndexExpr(
            tensor=expr.tensor,
            indices=[substitute_expr(ix, mapping) for ix in expr.indices],
            transposed=expr.transposed,
        )
    return expr


def _inline_lets_in_expr(expr: ast.Expr, let_env: Mapping[str, ast.Expr]) -> ast.Expr:
    """Expand scalar `let` bindings so expression subgraphs across statements are visible to mining."""
    if isinstance(expr, ast.VarRef) and expr.name in let_env:
        return let_env[expr.name]
    if isinstance(expr, ast.UnaryOp):
        return ast.UnaryOp(op=expr.op, arg=_inline_lets_in_expr(expr.arg, let_env))
    if isinstance(expr, ast.BinOp):
        return ast.BinOp(
            op=expr.op,
            lhs=_inline_lets_in_expr(expr.lhs, let_env),
            rhs=_inline_lets_in_expr(expr.rhs, let_env),
        )
    if isinstance(expr, ast.MaskExpr):
        return ast.MaskExpr(
            cond=_inline_lets_in_expr(expr.cond, let_env),
            true_val=_inline_lets_in_expr(expr.true_val, let_env),
            false_val=_inline_lets_in_expr(expr.false_val, let_env),
        )
    if isinstance(expr, ast.ClampExpr):
        return ast.ClampExpr(
            arg=_inline_lets_in_expr(expr.arg, let_env),
            lo=_inline_lets_in_expr(expr.lo, let_env),
            hi=_inline_lets_in_expr(expr.hi, let_env),
        )
    return expr


def _collect_all_subexprs(e: ast.Expr, out: List[ast.Expr]) -> None:
    out.append(e)
    if isinstance(e, ast.UnaryOp):
        _collect_all_subexprs(e.arg, out)
    elif isinstance(e, ast.BinOp):
        _collect_all_subexprs(e.lhs, out)
        _collect_all_subexprs(e.rhs, out)
    elif isinstance(e, ast.MaskExpr):
        _collect_all_subexprs(e.cond, out)
        _collect_all_subexprs(e.true_val, out)
        _collect_all_subexprs(e.false_val, out)
    elif isinstance(e, ast.ClampExpr):
        _collect_all_subexprs(e.arg, out)
        _collect_all_subexprs(e.lo, out)
        _collect_all_subexprs(e.hi, out)
    elif isinstance(e, ast.BitOpExpr):
        for a in e.args:
            _collect_all_subexprs(a, out)


def extract_program_subexprs(prog: ast.BeanProgram, expand_lets: bool = True) -> List[ast.Expr]:
    """Collect all subexpressions from a BeanProgram (optionally expanding local scalar `let`s)."""
    collected: List[ast.Expr] = []

    def _walk(stmts: Sequence[ast.Stmt], env: Dict[str, ast.Expr]) -> None:
        local_env = dict(env)
        for st in stmts:
            if isinstance(st, ast.ParStmt):
                _walk(st.body, local_env)
            elif isinstance(st, ast.ForStmt):
                _walk(st.body, local_env)
            elif isinstance(st, ast.IfStmt):
                _collect_all_subexprs(_inline_lets_in_expr(st.cond, local_env) if expand_lets else st.cond, collected)
                _walk(st.then_body, local_env)
                _walk(st.else_body, local_env)
            elif isinstance(st, ast.LetStmt):
                if isinstance(st.rhs, (ast.TileFoldExpr, ast.ScanFoldExpr)):
                    _walk(st.rhs.body_stmts, local_env)
                    res_e = _inline_lets_in_expr(st.rhs.result, local_env) if expand_lets else st.rhs.result
                    _collect_all_subexprs(res_e, collected)
                else:
                    rhs = _inline_lets_in_expr(st.rhs, local_env) if expand_lets else st.rhs
                    _collect_all_subexprs(rhs, collected)
                    if len(st.targets) == 1:
                        local_env[st.targets[0]] = rhs
            elif isinstance(st, ast.StoreStmt):
                rhs = _inline_lets_in_expr(st.rhs, local_env) if expand_lets else st.rhs
                _collect_all_subexprs(rhs, collected)

    _walk(prog.body, {})
    return collected


# ---------------------------------------------------------------------------
# 2. Typed Reusable Vocabulary Capsule (`VocabCapsule`)
# ---------------------------------------------------------------------------

def _materialize_capsule_program(
    name: str,
    canonical_expr: ast.Expr,
    arity: int,
    param_dtypes: Sequence[str],
    output_dtype: str = "f32",
) -> ast.BeanProgram:
    """Wrap a canonicalised expression into a standalone, typechecked, bounded `BeanProgram`
    with explicit inputs (`P0..P{k-1}`), zero hidden state, and single output `OUT`."""
    inputs = [
        ast.Param(name=f"P{i}", dtype=param_dtypes[i], shape=["N"])
        for i in range(arity)
    ]
    if not inputs:
        inputs = [ast.Param(name="P0", dtype="f32", shape=["N"])]
    outputs = [ast.Param(name="OUT", dtype=output_dtype, shape=["N"])]
    sub_map = {f"${i}": ast.IndexExpr(tensor=f"P{i}", indices=[ast.VarRef(name="i")]) for i in range(arity)}
    body_expr = substitute_expr(canonical_expr, sub_map)
    prog = ast.BeanProgram(
        name=name,
        inputs=inputs,
        outputs=outputs,
        states=[],
        body=[
            ast.ParStmt(
                node_id="par_cap_0",
                var="i",
                bound="N",
                body=[
                    ast.StoreStmt(
                        node_id="st_cap_0",
                        target="OUT",
                        indices=[ast.VarRef(name="i")],
                        rhs=body_expr,
                        is_atomic=False,
                    )
                ],
            )
        ],
    )
    # Guarantee total type soundness on construction!
    typecheck_program(prog)
    return prog


@dataclass
class VocabCapsule:
    """A typed, bounded, reusable computational abstraction automatically mined from programs."""

    vocab_id: int
    name: str
    canonical_expr: ast.Expr
    canonical_sexpr: str
    structural_hash: str
    arity: int
    param_dtypes: Tuple[str, ...]
    output_dtype: str
    op_count: int
    bean_program: ast.BeanProgram
    frequency: int = 1
    active: bool = True
    weight: float = 1.0
    source_task: str = ""
    cost_report: Optional[cost.SymbolicCostReport] = None
    dedup_equiv_certs: List[Dict[str, Any]] = field(default_factory=list)
    state_ownership: Tuple[str, ...] = ()  # Pure functional capsules own zero persistent state

    @property
    def utility_score(self) -> float:
        """MDL-inspired complexity-aware utility score:
        savings = frequency * (op_count - 1) - 0.5 * arity."""
        return float(self.frequency) * float(max(0, self.op_count - 1)) - 0.5 * float(self.arity)

    def to_bean_source(self) -> str:
        return format_bean(self.bean_program)

    def to_gbean_v2(self) -> Dict[str, Any]:
        """Encode capsule losslessly into a self-contained `.gbean v2` genome dict."""
        gb = dict(encode_bean_to_gbean_v2(self.bean_program))
        gb["name"] = self.bean_program.name
        gb["inputs"] = list(self.bean_program.inputs)
        gb["outputs"] = list(self.bean_program.outputs)
        gb["states"] = list(self.bean_program.states)
        gb["oracles"] = list(self.bean_program.oracles)
        return gb

    @staticmethod
    def decode_gbean_v2_dict(gb: Mapping[str, Any]) -> ast.BeanProgram:
        """Decode a `.gbean v2` genome dict produced by `to_gbean_v2()`."""
        return decode_gbean_v2(
            gb["name"],
            gb["inputs"],
            gb["outputs"],
            gb["genes"],
            isa_dict=gb.get("isa_dict"),
            const_pool=gb.get("const_pool"),
            int_const_pool=gb.get("int_const_pool"),
            states=gb.get("states"),
            oracles=gb.get("oracles"),
            reg_banks=gb.get("reg_banks"),
            assumptions=gb.get("assumptions"),
        )

    def to_cbean_metadata(self) -> Dict[str, Any]:
        """Export `.cbean`-compatible capsule descriptor with explicit I/O, state, and bounds."""
        return {
            "format": "bean_vocab_capsule_v1",
            "vocab_id": self.vocab_id,
            "name": self.name,
            "io_sig": {
                "inputs": [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in self.bean_program.inputs],
                "outputs": [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in self.bean_program.outputs],
            },
            "state_sig": list(self.state_ownership),
            "bounded_execution": True,
            "terminating": True,
            "canonical_sexpr": self.canonical_sexpr,
            "structural_hash": self.structural_hash,
            "arity": self.arity,
            "op_count": self.op_count,
            "frequency": self.frequency,
            "utility_score": self.utility_score,
            "cost": self.cost_report.to_dict() if self.cost_report is not None else None,
            "dedup_equiv_certs": list(self.dedup_equiv_certs),
            "bean_source": self.to_bean_source(),
        }

    def inline(self, arg_exprs: Sequence[ast.Expr]) -> ast.Expr:
        """Inline this capsule into a caller AST by substituting concrete argument expressions."""
        if len(arg_exprs) != self.arity:
            raise ValueError(
                f"Capsule {self.name!r} expects {self.arity} arguments, got {len(arg_exprs)}"
            )
        mapping = {f"${i}": arg_exprs[i] for i in range(self.arity)}
        return substitute_expr(self.canonical_expr, mapping)


# ---------------------------------------------------------------------------
# 3. Capsule Extraction & Inlining (Round-Trip Semantics Preserved)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapsuleCallMatch:
    capsule_name: str
    vocab_id: int
    arg_exprs: Tuple[ast.Expr, ...]


def match_capsule(expr: ast.Expr, capsule: VocabCapsule) -> Optional[Tuple[ast.Expr, ...]]:
    """Pattern-match `expr` against `capsule.canonical_expr` up to alpha-renaming.
    Returns the matched argument expressions `($0, $1, ...)` if matched, else `None`."""
    bound: Dict[str, ast.Expr] = {}

    def _m(pat: ast.Expr, tgt: ast.Expr) -> bool:
        if isinstance(pat, ast.VarRef) and pat.name.startswith("$"):
            if pat.name in bound:
                return _expr_to_sexpr(bound[pat.name]) == _expr_to_sexpr(tgt)
            bound[pat.name] = tgt
            return True
        if type(pat) is not type(tgt):
            return False
        if isinstance(pat, ast.NumLit) and isinstance(tgt, ast.NumLit):
            return pat.value == tgt.value
        if isinstance(pat, ast.UnaryOp) and isinstance(tgt, ast.UnaryOp):
            return pat.op == tgt.op and _m(pat.arg, tgt.arg)
        if isinstance(pat, ast.BinOp) and isinstance(tgt, ast.BinOp):
            return pat.op == tgt.op and _m(pat.lhs, tgt.lhs) and _m(pat.rhs, tgt.rhs)
        if isinstance(pat, ast.MaskExpr) and isinstance(tgt, ast.MaskExpr):
            return _m(pat.cond, tgt.cond) and _m(pat.true_val, tgt.true_val) and _m(pat.false_val, tgt.false_val)
        if isinstance(pat, ast.ClampExpr) and isinstance(tgt, ast.ClampExpr):
            return _m(pat.arg, tgt.arg) and _m(pat.lo, tgt.lo) and _m(pat.hi, tgt.hi)
        if isinstance(pat, ast.BitOpExpr) and isinstance(tgt, ast.BitOpExpr):
            return pat.op == tgt.op and len(pat.args) == len(tgt.args) and all(
                _m(a, b) for a, b in zip(pat.args, tgt.args)
            )
        return False

    if not _m(capsule.canonical_expr, expr):
        return None
    if len(bound) != capsule.arity:
        return None
    return tuple(bound[f"${i}"] for i in range(capsule.arity))


def extract_capsule_from_program(
    prog: ast.BeanProgram,
    capsule: VocabCapsule,
) -> Tuple[ast.BeanProgram, List[CapsuleCallMatch]]:
    """Extract all occurrences of `capsule` in `prog`, introducing explicit `let _cap_<id>_<k>`
    bindings (preserving valid executable Bean syntax!) and recording all matched calls."""
    matches: List[CapsuleCallMatch] = []

    def _rewrite_expr(e: ast.Expr, hoisted: List[ast.LetStmt]) -> ast.Expr:
        m = match_capsule(e, capsule)
        if m is not None:
            # First recursively rewrite arguments so nested calls also extract cleanly
            rewritten_args = tuple(_rewrite_expr(a, hoisted) for a in m)
            matches.append(CapsuleCallMatch(capsule.name, capsule.vocab_id, rewritten_args))
            var_name = f"_cap{capsule.vocab_id}_{len(matches) - 1}"
            hoisted.append(ast.LetStmt(targets=[var_name], rhs=capsule.inline(rewritten_args)))
            return ast.VarRef(name=var_name)
        if isinstance(e, ast.UnaryOp):
            return ast.UnaryOp(op=e.op, arg=_rewrite_expr(e.arg, hoisted))
        if isinstance(e, ast.BinOp):
            return ast.BinOp(op=e.op, lhs=_rewrite_expr(e.lhs, hoisted), rhs=_rewrite_expr(e.rhs, hoisted))
        if isinstance(e, ast.MaskExpr):
            return ast.MaskExpr(
                cond=_rewrite_expr(e.cond, hoisted),
                true_val=_rewrite_expr(e.true_val, hoisted),
                false_val=_rewrite_expr(e.false_val, hoisted),
            )
        if isinstance(e, ast.ClampExpr):
            return ast.ClampExpr(
                arg=_rewrite_expr(e.arg, hoisted),
                lo=_rewrite_expr(e.lo, hoisted),
                hi=_rewrite_expr(e.hi, hoisted),
            )
        return e

    def _rewrite_stmts(stmts: Sequence[ast.Stmt]) -> List[ast.Stmt]:
        out: List[ast.Stmt] = []
        for st in stmts:
            if isinstance(st, ast.ParStmt):
                out.append(replace(st, body=_rewrite_stmts(st.body)))
            elif isinstance(st, ast.ForStmt):
                out.append(replace(st, body=_rewrite_stmts(st.body)))
            elif isinstance(st, ast.IfStmt):
                hoisted: List[ast.LetStmt] = []
                new_cond = _rewrite_expr(st.cond, hoisted)
                out.extend(hoisted)
                out.append(replace(st, cond=new_cond, then_body=_rewrite_stmts(st.then_body), else_body=_rewrite_stmts(st.else_body)))
            elif isinstance(st, ast.LetStmt):
                if isinstance(st.rhs, (ast.TileFoldExpr, ast.ScanFoldExpr)):
                    out.append(st)
                else:
                    hoisted = []
                    new_rhs = _rewrite_expr(st.rhs, hoisted)
                    out.extend(hoisted)
                    out.append(replace(st, rhs=new_rhs))
            elif isinstance(st, ast.StoreStmt):
                hoisted = []
                new_rhs = _rewrite_expr(st.rhs, hoisted)
                out.extend(hoisted)
                out.append(replace(st, rhs=new_rhs))
            else:
                out.append(st)
        return out

    new_prog = replace(prog, body=_rewrite_stmts(prog.body))
    typecheck_program(new_prog)
    return new_prog, matches


def inline_capsule_lets(prog: ast.BeanProgram) -> ast.BeanProgram:
    """Inline all extracted `_cap*` let-bindings back into expressions (inverse of extraction)."""

    def _rw_stmts(stmts: Sequence[ast.Stmt], env: Dict[str, ast.Expr]) -> List[ast.Stmt]:
        local_env = dict(env)
        out: List[ast.Stmt] = []
        for st in stmts:
            if isinstance(st, ast.ParStmt):
                out.append(replace(st, body=_rw_stmts(st.body, local_env)))
            elif isinstance(st, ast.ForStmt):
                out.append(replace(st, body=_rw_stmts(st.body, local_env)))
            elif isinstance(st, ast.LetStmt) and len(st.targets) == 1 and st.targets[0].startswith("_cap"):
                local_env[st.targets[0]] = _inline_lets_in_expr(st.rhs, local_env)
            elif isinstance(st, ast.LetStmt):
                if isinstance(st.rhs, (ast.TileFoldExpr, ast.ScanFoldExpr)):
                    out.append(st)
                else:
                    out.append(replace(st, rhs=_inline_lets_in_expr(st.rhs, local_env)))
            elif isinstance(st, ast.StoreStmt):
                out.append(replace(st, rhs=_inline_lets_in_expr(st.rhs, local_env)))
            else:
                out.append(st)
        return out

    res = replace(prog, body=_rw_stmts(prog.body, {}))
    typecheck_program(res)
    return res


# ---------------------------------------------------------------------------
# 4. Genome-Local Vocabulary (`LocalVocabulary`), Mining, Semantic Dedup, Pruning
# ---------------------------------------------------------------------------

class LocalVocabulary:
    """Genome-local or population-level registry of discovered `VocabCapsule`s with
    stable IDs, Lean-certified semantic deduplication, complexity-aware pruning,
    and cross-problem transplantation."""

    def __init__(self, name: str = "default_vocab") -> None:
        self.name = name
        self._next_id: int = 0
        self.capsules: Dict[int, VocabCapsule] = {}
        self._hash_index: Dict[str, int] = {}

    def active_capsules(self) -> List[VocabCapsule]:
        return [c for c in self.capsules.values() if c.active]

    def register_canonical(
        self,
        canon: CanonicalSubgraph,
        *,
        name: Optional[str] = None,
        param_dtypes: Optional[Sequence[str]] = None,
        output_dtype: str = "f32",
        frequency: int = 1,
        source_task: str = "",
        semantic_dedup: bool = True,
        lean_dir: Optional[str] = None,
    ) -> Tuple[VocabCapsule, str]:
        """Register a canonical subgraph as a typed `VocabCapsule`.

        Returns `(capsule, status)` where status is one of:
          - `'merged_exact'`: identical structural hash already in vocabulary
          - `'merged_semantic_kept_existing'`: Lean-certified equivalent to existing cheaper capsule
          - `'merged_semantic_replaced_cheaper'`: Lean-certified equivalent & strictly cheaper!
          - `'added'`: new distinct capsule added with fresh stable `vocab_id`
        """
        if canon.structural_hash in self._hash_index:
            cid = self._hash_index[canon.structural_hash]
            cap = self.capsules[cid]
            cap.frequency += frequency
            return cap, "merged_exact"

        dtypes = tuple(param_dtypes) if param_dtypes is not None else tuple(["f32"] * canon.arity)
        cap_id = self._next_id
        cap_name = name or f"cap_{cap_id}_{canon.structural_hash[:6]}"
        prog = _materialize_capsule_program(cap_name, canon.canonical_expr, canon.arity, dtypes, output_dtype)
        c_rep = cost.analyze_program_cost(prog)

        # Optional Lean-4-certified semantic deduplication against existing capsules of equal arity!
        if semantic_dedup:
            for eid, existing in list(self.capsules.items()):
                if not existing.active or existing.arity != canon.arity or existing.param_dtypes != dtypes:
                    continue
                eq_res = eq.prove_equivalence(
                    existing.bean_program,
                    prog,
                    arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC,
                    lean_dir=lean_dir,
                )
                if eq_res.ok and eq_res.certificate is not None:
                    cert_summary = {
                        "cert_sha256": eq_res.certificate.certificate_sha256,
                        "status": eq_res.status.value,
                        "merged_sexpr": canon.canonical_sexpr,
                        "axioms": list(eq_res.axioms),
                    }
                    # Keep the strictly cheaper representative!
                    existing_ops = existing.cost_report.total_arith_ops if existing.cost_report else cost.SymCost.const(existing.op_count)
                    new_ops = c_rep.total_arith_ops
                    if new_ops.dominates_lt(existing_ops):
                        # Replace existing's implementation with the strictly cheaper equivalent!
                        old_hash = existing.structural_hash
                        self._hash_index.pop(old_hash, None)
                        existing.canonical_expr = canon.canonical_expr
                        existing.canonical_sexpr = canon.canonical_sexpr
                        existing.structural_hash = canon.structural_hash
                        existing.op_count = canon.op_count
                        existing.bean_program = prog
                        existing.cost_report = c_rep
                        existing.frequency += frequency
                        existing.dedup_equiv_certs.append(cert_summary)
                        self._hash_index[canon.structural_hash] = eid
                        return existing, "merged_semantic_replaced_cheaper"
                    else:
                        existing.frequency += frequency
                        existing.dedup_equiv_certs.append(cert_summary)
                        return existing, "merged_semantic_kept_existing"

        cap = VocabCapsule(
            vocab_id=cap_id,
            name=cap_name,
            canonical_expr=canon.canonical_expr,
            canonical_sexpr=canon.canonical_sexpr,
            structural_hash=canon.structural_hash,
            arity=canon.arity,
            param_dtypes=dtypes,
            output_dtype=output_dtype,
            op_count=canon.op_count,
            bean_program=prog,
            frequency=frequency,
            active=True,
            weight=1.0,
            source_task=source_task,
            cost_report=c_rep,
        )
        self._next_id += 1
        self.capsules[cap_id] = cap
        self._hash_index[canon.structural_hash] = cap_id
        return cap, "added"

    def mine_from_programs(
        self,
        programs: Sequence[Union[str, ast.BeanProgram]],
        *,
        min_ops: int = 2,
        max_ops: int = 8,
        min_arity: int = 1,
        max_arity: int = 3,
        min_frequency: int = 2,
        max_new_capsules: int = 8,
        source_task: str = "",
        semantic_dedup: bool = True,
        lean_dir: Optional[str] = None,
    ) -> List[VocabCapsule]:
        """Identify repeated subgraphs across a population, canonicalise them, and
        automatically synthesize typed reusable `VocabCapsule`s."""
        counts: Dict[str, int] = {}
        exemplars: Dict[str, CanonicalSubgraph] = {}
        for p in programs:
            prog = ast.parse_bean_source(p) if isinstance(p, str) else p
            seen_in_prog: Set[str] = set()
            for sub in extract_program_subexprs(prog, expand_lets=True):
                ops = expr_op_count(sub)
                if ops < min_ops or ops > max_ops:
                    continue
                canon = canonicalize_expr(sub)
                if canon.arity < min_arity or canon.arity > max_arity:
                    continue
                counts[canon.structural_hash] = counts.get(canon.structural_hash, 0) + 1
                seen_in_prog.add(canon.structural_hash)
                if canon.structural_hash not in exemplars:
                    exemplars[canon.structural_hash] = canon

        ranked = sorted(
            (
                (h, cnt, exemplars[h])
                for h, cnt in counts.items()
                if cnt >= min_frequency
            ),
            key=lambda x: (x[1] * (x[2].op_count - 1) - 0.5 * x[2].arity, x[2].op_count, x[0]),
            reverse=True,
        )

        added: List[VocabCapsule] = []
        for h, cnt, canon in ranked[:max_new_capsules]:
            try:
                cap, status = self.register_canonical(
                    canon,
                    frequency=cnt,
                    source_task=source_task,
                    semantic_dedup=semantic_dedup,
                    lean_dir=lean_dir,
                )
                if status in ("added", "merged_semantic_replaced_cheaper"):
                    added.append(cap)
            except Exception:
                # Skip any subgraph that fails strict typechecking (e.g., mixed bool/f32 slot)
                continue
        return added

    def prune(
        self,
        *,
        max_active: int = 12,
        min_utility: float = 0.0,
        max_ops: int = 10,
    ) -> List[int]:
        """Complexity-aware vocabulary pruning: deactivates low-utility or overly complex capsules
        without breaking stable `vocab_id`s."""
        deactivated: List[int] = []
        candidates: List[VocabCapsule] = []
        for cap in self.capsules.values():
            if not cap.active:
                continue
            if cap.op_count > max_ops or cap.utility_score < min_utility:
                cap.active = False
                deactivated.append(cap.vocab_id)
            else:
                candidates.append(cap)
        candidates.sort(key=lambda c: (c.utility_score, c.frequency, -c.op_count), reverse=True)
        for cap in candidates[max_active:]:
            cap.active = False
            deactivated.append(cap.vocab_id)
        return deactivated

    def to_json(self) -> str:
        payload = {
            "format": "bean_local_vocab_v1",
            "name": self.name,
            "capsules": [c.to_cbean_metadata() for c in self.capsules.values()],
        }
        return json.dumps(payload, indent=2)


def transplant_vocabulary(
    source: LocalVocabulary,
    target: LocalVocabulary,
    *,
    max_capsules: Optional[int] = None,
    semantic_dedup: bool = True,
    lean_dir: Optional[str] = None,
) -> List[Tuple[VocabCapsule, str]]:
    """Transplant top active capsules from `source` (Problem A) into `target` (Problem B)."""
    active = sorted(source.active_capsules(), key=lambda c: (c.utility_score, c.frequency), reverse=True)
    if max_capsules is not None:
        active = active[:max_capsules]
    results: List[Tuple[VocabCapsule, str]] = []
    for cap in active:
        canon = CanonicalSubgraph(
            canonical_expr=cap.canonical_expr,
            canonical_sexpr=cap.canonical_sexpr,
            structural_hash=cap.structural_hash,
            arity=cap.arity,
            op_count=cap.op_count,
            arg_bindings=(),
        )
        new_cap, status = target.register_canonical(
            canon,
            name=f"xplant_{cap.name}",
            param_dtypes=cap.param_dtypes,
            output_dtype=cap.output_dtype,
            frequency=cap.frequency,
            source_task=cap.source_task or source.name,
            semantic_dedup=semantic_dedup,
            lean_dir=lean_dir,
        )
        results.append((new_cap, status))
    return results


# ---------------------------------------------------------------------------
# 5. Hierarchical Vocabulary-Aware Mutation & Crossover (Bounded, Total)
# ---------------------------------------------------------------------------

_PRIM_UNOPS: Tuple[str, ...] = ("-", "sigmoid", "exp", "tanh", "abs")
_PRIM_BINOPS: Tuple[str, ...] = ("+", "-", "*")
_PRIM_CONSTS: Tuple[float, ...] = (0.0, 0.5, 1.0, -1.0, 2.0)


def _program_input_atoms(prog: ast.BeanProgram, loop_var: str = "i") -> List[ast.Expr]:
    atoms: List[ast.Expr] = []
    for p in prog.inputs:
        if len(p.shape) == 1:
            atoms.append(ast.IndexExpr(tensor=p.name, indices=[ast.VarRef(name=loop_var)]))
    return atoms


def _collect_subexpr_paths(e: ast.Expr, path: Tuple[int, ...] = ()) -> List[Tuple[Tuple[int, ...], ast.Expr]]:
    out = [(path, e)]
    if isinstance(e, ast.UnaryOp):
        out.extend(_collect_subexpr_paths(e.arg, path + (0,)))
    elif isinstance(e, ast.BinOp):
        out.extend(_collect_subexpr_paths(e.lhs, path + (0,)))
        out.extend(_collect_subexpr_paths(e.rhs, path + (1,)))
    return out


def _replace_at_path(e: ast.Expr, path: Tuple[int, ...], new_sub: ast.Expr) -> ast.Expr:
    if not path:
        return new_sub
    idx, rest = path[0], path[1:]
    if isinstance(e, ast.UnaryOp) and idx == 0:
        return ast.UnaryOp(op=e.op, arg=_replace_at_path(e.arg, rest, new_sub))
    if isinstance(e, ast.BinOp):
        if idx == 0:
            return ast.BinOp(op=e.op, lhs=_replace_at_path(e.lhs, rest, new_sub), rhs=e.rhs)
        if idx == 1:
            return ast.BinOp(op=e.op, lhs=e.lhs, rhs=_replace_at_path(e.rhs, rest, new_sub))
    return e


def _mutate_expr_primitive(
    e: ast.Expr,
    atoms: Sequence[ast.Expr],
    rng: random.Random,
    max_depth: int = 7,
) -> ast.Expr:
    paths = _collect_subexpr_paths(e)
    path, target = rng.choice(paths)
    move = rng.choice(["wrap_unary", "wrap_binary", "replace_atom", "swap_op", "simplify"])

    if move == "wrap_unary" and expr_depth(e) < max_depth:
        new_sub: ast.Expr = ast.UnaryOp(op=rng.choice(_PRIM_UNOPS), arg=target)
    elif move == "wrap_binary" and expr_depth(e) < max_depth:
        rhs = rng.choice(atoms) if (atoms and rng.random() < 0.8) else ast.NumLit(value=rng.choice(_PRIM_CONSTS))
        if rng.random() < 0.5:
            new_sub = ast.BinOp(op=rng.choice(_PRIM_BINOPS), lhs=target, rhs=rhs)
        else:
            new_sub = ast.BinOp(op=rng.choice(_PRIM_BINOPS), lhs=rhs, rhs=target)
    elif move == "swap_op" and isinstance(target, ast.BinOp):
        new_sub = ast.BinOp(op=rng.choice(_PRIM_BINOPS), lhs=target.lhs, rhs=target.rhs)
    elif move == "swap_op" and isinstance(target, ast.UnaryOp):
        new_sub = ast.UnaryOp(op=rng.choice(_PRIM_UNOPS), arg=target.arg)
    elif move == "simplify" and isinstance(target, ast.BinOp):
        new_sub = target.lhs if rng.random() < 0.5 else target.rhs
    elif move == "simplify" and isinstance(target, ast.UnaryOp):
        new_sub = target.arg
    else:
        new_sub = rng.choice(atoms) if atoms else ast.NumLit(value=rng.choice(_PRIM_CONSTS))

    cand = _replace_at_path(e, path, new_sub)
    if expr_depth(cand) > max_depth or expr_op_count(cand) > 24:
        return e
    return cand


def _mutate_expr_with_capsule(
    e: ast.Expr,
    atoms: Sequence[ast.Expr],
    vocab: LocalVocabulary,
    rng: random.Random,
    max_depth: int = 7,
) -> Optional[ast.Expr]:
    """Instantiate a discovered `VocabCapsule` as a single atomic hierarchical mutation step!"""
    active = vocab.active_capsules()
    if not active:
        return None
    weights = [max(0.1, c.weight * (1.0 + max(0.0, c.utility_score))) for c in active]
    cap = rng.choices(active, weights=weights, k=1)[0]

    paths = _collect_subexpr_paths(e)
    path, target = rng.choice(paths)

    # Bind capsule slots $0..${arity-1}: use current subtree or input atoms!
    pool = list(atoms) + [target]
    if not pool:
        pool = [ast.NumLit(value=1.0)]
    args: List[ast.Expr] = []
    for k in range(cap.arity):
        if k == 0 and rng.random() < 0.65:
            args.append(target)
        else:
            args.append(rng.choice(pool))
    inlined = cap.inline(args)

    # Either replace `target` directly OR combine with `target` via a binary op
    if rng.random() < 0.7:
        cand = _replace_at_path(e, path, inlined)
    else:
        comb = ast.BinOp(op=rng.choice(_PRIM_BINOPS), lhs=target, rhs=inlined)
        cand = _replace_at_path(e, path, comb)

    if expr_depth(cand) > max_depth + 2 or expr_op_count(cand) > 28:
        return None
    return cand


def mutate_program_with_vocab(
    prog: ast.BeanProgram,
    vocab: Optional[LocalVocabulary],
    rng: random.Random,
    *,
    vocab_prob: float = 0.45,
    max_depth: int = 7,
    forced_capsule_id: Optional[int] = None,
) -> Tuple[ast.BeanProgram, str]:
    """Apply either a hierarchical vocabulary-capsule mutation or a primitive AST mutation.
    Always preserves type soundness, bounded execution, and termination.
    If `forced_capsule_id` is provided (`-1` for primitive, or a capsule `vocab_id`),
    uses that exact arm (enabling bandit/credit-assignment controllers)."""
    if not prog.body or not isinstance(prog.body[0], ast.ParStmt):
        return prog, "noop"
    par = prog.body[0]
    if not par.body or not isinstance(par.body[-1], ast.StoreStmt):
        return prog, "noop"

    atoms = _program_input_atoms(prog, loop_var=par.var)
    store = par.body[-1]
    mode = "primitive"
    new_rhs: Optional[ast.Expr] = None

    if forced_capsule_id is not None:
        if forced_capsule_id >= 0 and vocab is not None:
            cap = vocab.capsules.get(forced_capsule_id)
            if cap is not None and cap.active:
                paths = _collect_subexpr_paths(store.rhs)
                path, target = rng.choice(paths)
                pool = list(atoms) + [target]
                if not pool:
                    pool = [ast.NumLit(value=1.0)]
                args = [target if (k == 0 and rng.random() < 0.65) else rng.choice(pool) for k in range(cap.arity)]
                inlined = cap.inline(args)
                cand = _replace_at_path(store.rhs, path, inlined) if rng.random() < 0.7 else _replace_at_path(
                    store.rhs, path, ast.BinOp(op=rng.choice(_PRIM_BINOPS), lhs=target, rhs=inlined)
                )
                if expr_depth(cand) <= max_depth + 2 and expr_op_count(cand) <= 28:
                    new_rhs = cand
                    mode = f"vocab_capsule:{cap.vocab_id}"
    else:
        use_vocab = vocab is not None and len(vocab.active_capsules()) > 0 and rng.random() < vocab_prob
        if use_vocab and vocab is not None:
            new_rhs = _mutate_expr_with_capsule(store.rhs, atoms, vocab, rng, max_depth=max_depth)
            if new_rhs is not None:
                mode = "vocab_capsule"
    if new_rhs is None:
        new_rhs = _mutate_expr_primitive(store.rhs, atoms, rng, max_depth=max_depth)
        mode = "primitive"

    new_store = replace(store, rhs=new_rhs)
    new_par = replace(par, body=list(par.body[:-1]) + [new_store])
    cand_prog = replace(prog, body=[new_par] + list(prog.body[1:]))
    try:
        typecheck_program(cand_prog)
        return cand_prog, mode
    except Exception:
        return prog, "fallback_noop"


class AdaptiveVocabController:
    """Domain-agnostic online credit assignment, per-capsule proposal weighting,
    and negative-transfer pruning controller (EXP3 / discounted multiplicative weights).

    Arm `-1` represents primitive AST mutations; each non-negative arm `cid` corresponds
    to capsule `vocab.capsules[cid]`. When a capsule fails to yield fitness improvements
    relative to primitive edits (negative transfer), its weight decays automatically and
    it can be deactivated for the current search without hardcoding any domain motifs."""

    PRIMITIVE_ARM = -1

    def __init__(
        self,
        vocab: Optional[LocalVocabulary],
        *,
        init_vocab_share: float = 0.35,
        learning_rate: float = 0.6,
        decay: float = 0.92,
        min_arm_prob: float = 0.03,
        prune_after_trials: int = 35,
    ) -> None:
        self.vocab = vocab
        self.learning_rate = float(learning_rate)
        self.decay = float(decay)
        self.min_arm_prob = float(min_arm_prob)
        self.prune_after_trials = int(prune_after_trials)

        active_ids = [c.vocab_id for c in vocab.active_capsules()] if vocab is not None else []
        self.active_arms: List[int] = [self.PRIMITIVE_ARM] + active_ids
        self.weights: Dict[int, float] = {}
        if not active_ids:
            self.weights[self.PRIMITIVE_ARM] = 1.0
        else:
            self.weights[self.PRIMITIVE_ARM] = max(0.1, 1.0 - init_vocab_share)
            per_cap = init_vocab_share / len(active_ids)
            for cid in active_ids:
                self.weights[cid] = max(0.02, per_cap)
        self.trials: Dict[int, int] = {a: 0 for a in self.active_arms}
        self.wins: Dict[int, int] = {a: 0 for a in self.active_arms}
        self.ema_reward: Dict[int, float] = {a: 0.0 for a in self.active_arms}
        self.pruned_capsules: List[int] = []

    def arm_probabilities(self) -> Dict[int, float]:
        tot = sum(self.weights[a] for a in self.active_arms)
        if tot <= 0.0:
            return {self.PRIMITIVE_ARM: 1.0}
        return {a: self.weights[a] / tot for a in self.active_arms}

    def choose_arm(self, rng: random.Random) -> int:
        if len(self.active_arms) == 1:
            return self.PRIMITIVE_ARM
        ws = [self.weights[a] for a in self.active_arms]
        return rng.choices(self.active_arms, weights=ws, k=1)[0]

    def mutate(
        self,
        prog: ast.BeanProgram,
        rng: random.Random,
        *,
        max_depth: int = 7,
    ) -> Tuple[ast.BeanProgram, int, str]:
        arm = self.choose_arm(rng)
        cand, mode = mutate_program_with_vocab(
            prog, self.vocab, rng, max_depth=max_depth, forced_capsule_id=arm
        )
        return cand, arm, mode

    def record_outcome(self, arm: int, parent_loss: float, child_loss: float) -> None:
        if arm not in self.weights:
            return
        self.trials[arm] += 1
        improved = child_loss < parent_loss - 1e-12
        if improved:
            self.wins[arm] += 1
            denom = max(abs(parent_loss), 1e-6)
            reward = min(1.0, (parent_loss - child_loss) / denom)
        elif child_loss > parent_loss * 1.25 + 1e-6:
            # Penalize mutations that severely worsen fitness (negative transfer signal)
            reward = -0.25
        else:
            reward = -0.05

        self.ema_reward[arm] = self.decay * self.ema_reward[arm] + (1.0 - self.decay) * reward
        factor = math.exp(self.learning_rate * reward)
        self.weights[arm] = max(0.01, min(20.0, self.weights[arm] * factor))

        # Keep primitive arm from starving below 25% share
        tot = sum(self.weights[a] for a in self.active_arms)
        if self.weights[self.PRIMITIVE_ARM] < 0.25 * tot:
            self.weights[self.PRIMITIVE_ARM] = 0.25 * tot

        # Online pruning of persistently unhelpful capsules (negative-transfer protection)
        if (
            arm != self.PRIMITIVE_ARM
            and self.trials[arm] >= self.prune_after_trials
            and self.trials[self.PRIMITIVE_ARM] >= 15
        ):
            cap_rate = self.wins[arm] / max(1, self.trials[arm])
            prim_rate = self.wins[self.PRIMITIVE_ARM] / max(1, self.trials[self.PRIMITIVE_ARM])
            if cap_rate < 0.35 * prim_rate and self.ema_reward[arm] < -0.02:
                self.active_arms = [a for a in self.active_arms if a != arm]
                self.weights.pop(arm, None)
                self.pruned_capsules.append(arm)

    def summary(self) -> Dict[str, Any]:
        return {
            "probs": {str(k): round(v, 4) for k, v in self.arm_probabilities().items()},
            "trials": {str(k): v for k, v in self.trials.items()},
            "wins": {str(k): v for k, v in self.wins.items()},
            "pruned_capsules": list(self.pruned_capsules),
        }


def crossover_programs_with_vocab(
    parent_a: ast.BeanProgram,
    parent_b: ast.BeanProgram,
    rng: random.Random,
    *,
    max_depth: int = 8,
) -> ast.BeanProgram:
    """Hierarchical subtree crossover between two compatible Bean programs."""
    if (
        not parent_a.body or not parent_b.body
        or not isinstance(parent_a.body[0], ast.ParStmt)
        or not isinstance(parent_b.body[0], ast.ParStmt)
        or not parent_a.body[0].body or not parent_b.body[0].body
        or not isinstance(parent_a.body[0].body[-1], ast.StoreStmt)
        or not isinstance(parent_b.body[0].body[-1], ast.StoreStmt)
    ):
        return parent_a

    sa = parent_a.body[0].body[-1]
    sb = parent_b.body[0].body[-1]
    pa = _collect_subexpr_paths(sa.rhs)
    pb = _collect_subexpr_paths(sb.rhs)
    path_a, _ = rng.choice(pa)
    _, sub_b = rng.choice(pb)
    new_rhs = _replace_at_path(sa.rhs, path_a, sub_b)
    if expr_depth(new_rhs) > max_depth or expr_op_count(new_rhs) > 28:
        return parent_a
    new_store = replace(sa, rhs=new_rhs)
    new_par = replace(parent_a.body[0], body=list(parent_a.body[0].body[:-1]) + [new_store])
    child = replace(parent_a, body=[new_par] + list(parent_a.body[1:]))
    try:
        typecheck_program(child)
        return child
    except Exception:
        return parent_a


__all__ = [
    "expr_op_count",
    "expr_depth",
    "CanonicalSubgraph",
    "canonicalize_expr",
    "substitute_expr",
    "extract_program_subexprs",
    "VocabCapsule",
    "CapsuleCallMatch",
    "match_capsule",
    "extract_capsule_from_program",
    "inline_capsule_lets",
    "LocalVocabulary",
    "transplant_vocabulary",
    "mutate_program_with_vocab",
    "AdaptiveVocabController",
    "crossover_programs_with_vocab",
]
