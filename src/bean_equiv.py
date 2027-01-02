"""
Bean Formal Cross-Program Semantic Equivalence Certification (`bean_equiv`).

Provides independently checkable, Lean-4-verified semantic equivalence certificates
between two distinct Bean programs (`reference` and `candidate`), designed for
autonomous algorithm discovery where evolved candidates may differ fundamentally
in computational structure while computing the same mathematical function.

Architecture:
  1. Untrusted Proof Discovery (`prove_equivalence`):
     - Normalizes `.bean` sources, `BeanProgram`, `GBeanFile`, `.cbean` (`CBeanCapsule`),
       and compositional `MegaGraph` inputs.
     - Distinguishes signature/numerical counterexamples (`DISPROVED`), unsupported
       constructs (`UNSUPPORTED`), inconclusive proof search (`UNKNOWN`), and
       Lean-certified equivalence (`PROVED`).
     - Supports progressively expressive proof mechanisms:
       * Canonical mathematical AST identity
       * Alpha-renaming and schedule transformations
       * Certified algebraic rewrite sequences
       * Proof-producing equality saturation (e-graph with explanation extraction)
       * Operator fusion and decomposition (including `MegaGraph` / `.cbean` pipelines)
       * Index and layout transformations (including `CuTeLayout` linear-index proofs)
       * Reduction transformations under valid arithmetic assumptions
       * Transitive composition of independently certified transformations
       * Stateful algorithmic program equivalence (`SrcAlgProg`)
  2. Deterministic Independent Proof Checker (`verify_equivalence_certificate`):
     - Re-validates all SHA-256 cryptographic bindings against caller-provided
       `reference`, `candidate`, `assumptions`, `arithmetic_model`, `relation_kind`,
       compiler semantics version, and verifier version.
     - Re-serializes BOTH `reference` and `candidate` from scratch (never trusting
       embedded ASTs or cached verdicts inside the certificate).
     - Machine-checks the proof in the real Lean 4 kernel (`Bean.Verified.EquivCert`)
       and audits `#print axioms` to guarantee zero `sorry` and only standard Lean
       core axioms (`propext`, `Classical.choice`, `Quot.sound`).

Minimal TCB: Python proof discovery is completely untrusted. Only the Lean 4 kernel,
`Bean.Verified.EquivCert`, and the deterministic SHA-256 binding check are trusted.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import deque
from dataclasses import dataclass, field, replace as dc_replace
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import bean_ast as ast
from bean_cbean import CBeanCapsule, parse_cbean_file, parse_cbean_text
from bean_gbean import GBeanFile, parse_gbean_any
from bean_interp import interpret_bean_safe
from bean_mega_ir import MegaExternNode, MegaGraph, MegaNode
from bean_typecheck import BeanTypeError, TypedProgram, typecheck_program as typecheck
from bean_verify_strict import (
    ALLOWED_LEAN_AXIOMS,
    STRICT_VERIFIER_VERSION,
    _binop_to_lean,
    _check_ml_v052_unsupported,
    _cmpop_to_lean,
    _collect_dim_syms,
    _float_to_ratlit,
    _lean_int,
    _lean_list,
    _lean_opt,
    _lean_str,
    _monoid_str_to_lean,
    _run_lean_certificate,
    _unop_to_lean,
    serialize_src_alg_prog,
    serialize_src_ml_prog,
)

EQUIV_VERIFIER_VERSION = "bean_equiv_v1"
COMPILER_SEMANTICS_VERSION = f"bean_semantics_{STRICT_VERIFIER_VERSION}"


# ---------------------------------------------------------------------------
# 1. Public Enums, Data Models & Cryptographic Bindings
# ---------------------------------------------------------------------------

class EquivalenceStatus(str, Enum):
    PROVED = "PROVED"
    DISPROVED = "DISPROVED"
    UNKNOWN = "UNKNOWN"
    UNSUPPORTED = "UNSUPPORTED"


class ArithmeticModel(str, Enum):
    BITWISE_IEEE = "bitwise_ieee"
    IEEE_FINITE = "ieee_finite"
    REAL_ALGEBRAIC = "real_algebraic"
    FP_REFINEMENT = "fp_refinement"

    def to_lean(self) -> str:
        return {
            ArithmeticModel.BITWISE_IEEE: "EquivArithModel.bitwiseIEEE",
            ArithmeticModel.IEEE_FINITE: "EquivArithModel.ieeeFinite",
            ArithmeticModel.REAL_ALGEBRAIC: "EquivArithModel.realAlgebraic",
            ArithmeticModel.FP_REFINEMENT: "EquivArithModel.fpRefinement",
        }[self]


class RelationKind(str, Enum):
    BITWISE_FP_EQUIVALENCE = "bitwise_fp_equivalence"
    MATHEMATICAL_EQUIVALENCE = "mathematical_equivalence"
    FP_REFINEMENT_BOUNDED = "fp_refinement_bounded"
    STRUCTURAL_SAFETY_ONLY = "structural_safety_only"
    EMPIRICAL_NUMERICAL_ONLY = "empirical_numerical_only"

    def to_lean(self) -> str:
        return {
            RelationKind.BITWISE_FP_EQUIVALENCE: "EquivRelationKind.bitwiseFloatingPoint",
            RelationKind.MATHEMATICAL_EQUIVALENCE: "EquivRelationKind.mathematicalReal",
            RelationKind.FP_REFINEMENT_BOUNDED: "EquivRelationKind.fpRefinementBounded",
            RelationKind.STRUCTURAL_SAFETY_ONLY: "EquivRelationKind.structuralSafetyOnly",
            RelationKind.EMPIRICAL_NUMERICAL_ONLY: "EquivRelationKind.empiricalNumericalOnly",
        }[self]


class ProofMechanism(str, Enum):
    CANONICAL_IDENTITY = "canonical_identity"
    ALPHA_SCHEDULE = "alpha_schedule"
    REWRITE_SEQUENCE = "rewrite_sequence"
    EQUALITY_SATURATION = "equality_saturation"
    FUSION_DECOMPOSITION = "fusion_decomposition"
    LAYOUT_TRANSFORM = "layout_transform"
    REDUCTION_TRANSFORM = "reduction_transform"
    COMPOSED_CHAIN = "composed_chain"
    STATEFUL_ALG = "stateful_alg"

    def to_lean(self) -> str:
        return {
            ProofMechanism.CANONICAL_IDENTITY: "ProofMechanism.canonicalIdentity",
            ProofMechanism.ALPHA_SCHEDULE: "ProofMechanism.alphaSchedule",
            ProofMechanism.REWRITE_SEQUENCE: "ProofMechanism.rewriteSequence",
            ProofMechanism.EQUALITY_SATURATION: "ProofMechanism.equalitySaturation",
            ProofMechanism.FUSION_DECOMPOSITION: "ProofMechanism.fusionDecomposition",
            ProofMechanism.LAYOUT_TRANSFORM: "ProofMechanism.layoutTransform",
            ProofMechanism.REDUCTION_TRANSFORM: "ProofMechanism.reductionTransform",
            ProofMechanism.COMPOSED_CHAIN: "ProofMechanism.rewriteSequence",
            ProofMechanism.STATEFUL_ALG: "ProofMechanism.statefulAlg",
        }[self]


@dataclass(frozen=True)
class EquivalenceAssumptions:
    no_nan_or_inf: bool = False
    no_signed_zero_obs: bool = False
    positive_dims: Tuple[str, ...] = ()
    non_zero_divisors: Tuple[str, ...] = ()
    max_rel_err_ulp: int = 0
    max_abs_err_ulp: int = 0
    cute_layout_ref: Optional[Tuple[Tuple[int, int], ...]] = None
    cute_layout_cand: Optional[Tuple[Tuple[int, int], ...]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "no_nan_or_inf": bool(self.no_nan_or_inf),
            "no_signed_zero_obs": bool(self.no_signed_zero_obs),
            "positive_dims": list(self.positive_dims),
            "non_zero_divisors": list(self.non_zero_divisors),
            "max_rel_err_ulp": int(self.max_rel_err_ulp),
            "max_abs_err_ulp": int(self.max_abs_err_ulp),
            "cute_layout_ref": [list(p) for p in self.cute_layout_ref] if self.cute_layout_ref is not None else None,
            "cute_layout_cand": [list(p) for p in self.cute_layout_cand] if self.cute_layout_cand is not None else None,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EquivalenceAssumptions":
        cl_ref = d.get("cute_layout_ref")
        cl_cnd = d.get("cute_layout_cand")
        return cls(
            no_nan_or_inf=bool(d.get("no_nan_or_inf", False)),
            no_signed_zero_obs=bool(d.get("no_signed_zero_obs", False)),
            positive_dims=tuple(str(x) for x in d.get("positive_dims", ())),
            non_zero_divisors=tuple(str(x) for x in d.get("non_zero_divisors", ())),
            max_rel_err_ulp=int(d.get("max_rel_err_ulp", 0)),
            max_abs_err_ulp=int(d.get("max_abs_err_ulp", 0)),
            cute_layout_ref=tuple((int(p[0]), int(p[1])) for p in cl_ref) if cl_ref is not None else None,
            cute_layout_cand=tuple((int(p[0]), int(p[1])) for p in cl_cnd) if cl_cnd is not None else None,
        )

    def to_lean(self) -> str:
        pdims = _lean_list([_lean_str(d) for d in self.positive_dims])
        nz = _lean_list([_lean_str(d) for d in self.non_zero_divisors])
        return (
            f"{{ noNaNOrInf := {'true' if self.no_nan_or_inf else 'false'}, "
            f"noSignedZeroObs := {'true' if self.no_signed_zero_obs else 'false'}, "
            f"positiveDims := {pdims}, nonZeroDivisors := {nz}, "
            f"maxRelErrUlp := {int(self.max_rel_err_ulp)}, "
            f"maxAbsErrUlp := {int(self.max_abs_err_ulp)} }}"
        )


@dataclass(frozen=True)
class CounterexampleWitness:
    kind: str  # "signature_mismatch" | "numerical" | "domain_fault" | "ieee_nonassoc" | "exceptional_value"
    dims: Dict[str, int] = field(default_factory=dict)
    inputs: Dict[str, Any] = field(default_factory=dict)
    ref_outputs: Dict[str, Any] = field(default_factory=dict)
    cand_outputs: Dict[str, Any] = field(default_factory=dict)
    max_abs_diff: float = 0.0
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "dims": dict(self.dims),
            "inputs": self.inputs,
            "ref_outputs": self.ref_outputs,
            "cand_outputs": self.cand_outputs,
            "max_abs_diff": self.max_abs_diff,
            "detail": self.detail,
        }


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _coerce_arithmetic_model(model: Union[ArithmeticModel, str]) -> ArithmeticModel:
    if isinstance(model, ArithmeticModel):
        return model
    s = str(model).strip().lower()
    for m in ArithmeticModel:
        if m.value == s or m.name.lower() == s:
            return m
    raise ValueError(
        f"Unknown arithmetic_model {model!r}; expected one of {[m.value for m in ArithmeticModel]}"
    )


def _default_assumptions_for_model(model: ArithmeticModel) -> EquivalenceAssumptions:
    if model == ArithmeticModel.BITWISE_IEEE:
        return EquivalenceAssumptions(no_nan_or_inf=False, no_signed_zero_obs=False)
    if model == ArithmeticModel.IEEE_FINITE:
        return EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=True)
    if model == ArithmeticModel.REAL_ALGEBRAIC:
        return EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=True)
    if model == ArithmeticModel.FP_REFINEMENT:
        return EquivalenceAssumptions(no_nan_or_inf=True, no_signed_zero_obs=True, max_rel_err_ulp=16)
    return EquivalenceAssumptions()


def _relation_for_model(model: ArithmeticModel) -> RelationKind:
    if model == ArithmeticModel.BITWISE_IEEE:
        return RelationKind.BITWISE_FP_EQUIVALENCE
    if model in (ArithmeticModel.IEEE_FINITE, ArithmeticModel.REAL_ALGEBRAIC):
        return RelationKind.MATHEMATICAL_EQUIVALENCE
    if model == ArithmeticModel.FP_REFINEMENT:
        return RelationKind.FP_REFINEMENT_BOUNDED
    return RelationKind.STRUCTURAL_SAFETY_ONLY


def _relation_matches_model(
    model: ArithmeticModel, relation: RelationKind, assumptions: EquivalenceAssumptions
) -> bool:
    if relation in (RelationKind.STRUCTURAL_SAFETY_ONLY, RelationKind.EMPIRICAL_NUMERICAL_ONLY):
        return False
    if model == ArithmeticModel.BITWISE_IEEE:
        return relation == RelationKind.BITWISE_FP_EQUIVALENCE
    if model == ArithmeticModel.IEEE_FINITE:
        return (
            relation == RelationKind.MATHEMATICAL_EQUIVALENCE
            and assumptions.no_nan_or_inf
            and assumptions.no_signed_zero_obs
        )
    if model == ArithmeticModel.REAL_ALGEBRAIC:
        return relation == RelationKind.MATHEMATICAL_EQUIVALENCE and assumptions.no_nan_or_inf
    if model == ArithmeticModel.FP_REFINEMENT:
        return (
            relation == RelationKind.FP_REFINEMENT_BOUNDED
            and assumptions.no_nan_or_inf
            and (assumptions.max_rel_err_ulp > 0 or assumptions.max_abs_err_ulp > 0)
        )
    return False


@dataclass
class EquivalenceCertificate:
    """Self-contained, cryptographically bound, JSON-serializable equivalence certificate."""

    verifier_version: str
    compiler_semantics_version: str
    program_domain: str  # "ml" | "alg"
    arithmetic_model: ArithmeticModel
    relation_kind: RelationKind
    assumptions: EquivalenceAssumptions
    mechanism: ProofMechanism
    reference_sha256: str
    candidate_sha256: str
    assumptions_sha256: str
    proof_witness_sha256: str
    certificate_sha256: str
    proof_witness: Dict[str, Any]
    proven_error_ulp: int = 0
    provenance: Dict[str, Any] = field(default_factory=dict)
    lean_theorem: str = ""
    lean_axioms: List[str] = field(default_factory=list)

    def binding_payload(self) -> Dict[str, Any]:
        return {
            "verifier_version": self.verifier_version,
            "compiler_semantics_version": self.compiler_semantics_version,
            "program_domain": self.program_domain,
            "arithmetic_model": self.arithmetic_model.value,
            "relation_kind": self.relation_kind.value,
            "assumptions": self.assumptions.to_dict(),
            "mechanism": self.mechanism.value,
            "reference_sha256": self.reference_sha256,
            "candidate_sha256": self.candidate_sha256,
            "assumptions_sha256": self.assumptions_sha256,
            "proof_witness_sha256": self.proof_witness_sha256,
            "proven_error_ulp": int(self.proven_error_ulp),
        }

    def compute_digest(self) -> str:
        return _sha256_text(_canonical_json(self.binding_payload()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verifier_version": self.verifier_version,
            "compiler_semantics_version": self.compiler_semantics_version,
            "program_domain": self.program_domain,
            "arithmetic_model": self.arithmetic_model.value,
            "relation_kind": self.relation_kind.value,
            "assumptions": self.assumptions.to_dict(),
            "mechanism": self.mechanism.value,
            "reference_sha256": self.reference_sha256,
            "candidate_sha256": self.candidate_sha256,
            "assumptions_sha256": self.assumptions_sha256,
            "proof_witness_sha256": self.proof_witness_sha256,
            "certificate_sha256": self.certificate_sha256,
            "proof_witness": copy.deepcopy(self.proof_witness),
            "proven_error_ulp": int(self.proven_error_ulp),
            "provenance": copy.deepcopy(self.provenance),
            "lean_theorem": self.lean_theorem,
            "lean_axioms": list(self.lean_axioms),
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EquivalenceCertificate":
        return cls(
            verifier_version=str(d["verifier_version"]),
            compiler_semantics_version=str(d["compiler_semantics_version"]),
            program_domain=str(d["program_domain"]),
            arithmetic_model=ArithmeticModel(str(d["arithmetic_model"])),
            relation_kind=RelationKind(str(d["relation_kind"])),
            assumptions=EquivalenceAssumptions.from_dict(d["assumptions"]),
            mechanism=ProofMechanism(str(d["mechanism"])),
            reference_sha256=str(d["reference_sha256"]),
            candidate_sha256=str(d["candidate_sha256"]),
            assumptions_sha256=str(d["assumptions_sha256"]),
            proof_witness_sha256=str(d["proof_witness_sha256"]),
            certificate_sha256=str(d["certificate_sha256"]),
            proof_witness=copy.deepcopy(dict(d["proof_witness"])),
            proven_error_ulp=int(d.get("proven_error_ulp", 0)),
            provenance=copy.deepcopy(dict(d.get("provenance", {}))),
            lean_theorem=str(d.get("lean_theorem", "")),
            lean_axioms=[str(x) for x in d.get("lean_axioms", [])],
        )

    @classmethod
    def from_json(cls, text: str) -> "EquivalenceCertificate":
        return cls.from_dict(json.loads(text))


@dataclass
class EquivalenceResult:
    status: EquivalenceStatus
    verified: bool
    arithmetic_model: ArithmeticModel
    relation_kind: RelationKind
    mechanism: Optional[ProofMechanism] = None
    certificate: Optional[EquivalenceCertificate] = None
    counterexample: Optional[CounterexampleWitness] = None
    axioms: List[str] = field(default_factory=list)
    error: str = ""
    diagnostics: List[str] = field(default_factory=list)
    lean_source: str = ""

    @property
    def ok(self) -> bool:
        return self.status == EquivalenceStatus.PROVED and self.verified


ProgramInput = Union[str, Path, ast.BeanProgram, GBeanFile, CBeanCapsule, MegaGraph]


# ---------------------------------------------------------------------------
# 2. Input Normalization (`.bean`, `.gbean`, `.cbean`, `MegaGraph`)
# ---------------------------------------------------------------------------

@dataclass
class _NormalizedProgram:
    prog: ast.BeanProgram
    typed: TypedProgram
    domain: str  # "ml" | "alg"
    lean_src: str
    digest: str
    source_kind: str  # "bean" | "gbean" | "cbean" | "megagraph"
    cute_layout_modes: Optional[Tuple[Tuple[int, int], ...]] = None
    unsupported_reason: Optional[str] = None
    provenance_note: str = ""


def _subst_ast_expr(
    e: ast.Expr,
    buf_name: str,
    prod_index_vars: Sequence[str],
    prod_rhs: ast.Expr,
    var_rename: Mapping[str, str],
) -> ast.Expr:
    """Substitute loads of intermediate buffer `buf_name[idxs]` with `prod_rhs`
    (with producer loop indices mapped to the consumer's index expressions)."""

    def _subst_vars(ex: ast.Expr, env: Mapping[str, ast.Expr]) -> ast.Expr:
        if isinstance(ex, ast.NumLit) or isinstance(ex, ast.AbsentExpr):
            return copy.deepcopy(ex)
        if isinstance(ex, ast.VarRef):
            if ex.name in env:
                return copy.deepcopy(env[ex.name])
            return ast.VarRef(var_rename.get(ex.name, ex.name))
        if isinstance(ex, ast.UnaryOp):
            return ast.UnaryOp(ex.op, _subst_vars(ex.arg, env))
        if isinstance(ex, ast.BinOp):
            return ast.BinOp(ex.op, _subst_vars(ex.lhs, env), _subst_vars(ex.rhs, env))
        if isinstance(ex, ast.ClampExpr):
            return ast.ClampExpr(
                _subst_vars(ex.expr, env), _subst_vars(ex.lo, env), _subst_vars(ex.hi, env)
            )
        if isinstance(ex, ast.MaskExpr):
            return ast.MaskExpr(
                _subst_vars(ex.cond, env),
                _subst_vars(ex.true_val, env),
                _subst_vars(ex.false_val, env),
            )
        if isinstance(ex, ast.SafeIdxExpr):
            return ast.SafeIdxExpr(ex.op, _subst_vars(ex.expr, env), ex.bound_dim)
        if isinstance(ex, ast.IndexExpr):
            tn = var_rename.get(ex.tensor, ex.tensor)
            return ast.IndexExpr(
                tn, [None if ix is None else _subst_vars(ix, env) for ix in ex.indices]
            )
        if isinstance(ex, ast.GatherExpr):
            tn = var_rename.get(ex.tensor, ex.tensor)
            return ast.GatherExpr(tn, [_subst_vars(ix, env) for ix in ex.indices])
        if isinstance(ex, ast.ContractExpr):
            return ast.ContractExpr(_subst_vars(ex.lhs, env), _subst_vars(ex.rhs, env))
        if isinstance(ex, ast.TupleExpr):
            return ast.TupleExpr([_subst_vars(x, env) for x in ex.elems])
        return copy.deepcopy(ex)

    if isinstance(e, ast.IndexExpr) and e.tensor == buf_name:
        if len(e.indices) == len(prod_index_vars) and all(ix is not None for ix in e.indices):
            idx_env = {pv: ix for pv, ix in zip(prod_index_vars, e.indices) if ix is not None}
            return _subst_vars(prod_rhs, idx_env)
    if isinstance(e, ast.UnaryOp):
        return ast.UnaryOp(
            e.op, _subst_ast_expr(e.arg, buf_name, prod_index_vars, prod_rhs, var_rename)
        )
    if isinstance(e, ast.BinOp):
        return ast.BinOp(
            e.op,
            _subst_ast_expr(e.lhs, buf_name, prod_index_vars, prod_rhs, var_rename),
            _subst_ast_expr(e.rhs, buf_name, prod_index_vars, prod_rhs, var_rename),
        )
    if isinstance(e, ast.ClampExpr):
        return ast.ClampExpr(
            _subst_ast_expr(e.expr, buf_name, prod_index_vars, prod_rhs, var_rename),
            _subst_ast_expr(e.lo, buf_name, prod_index_vars, prod_rhs, var_rename),
            _subst_ast_expr(e.hi, buf_name, prod_index_vars, prod_rhs, var_rename),
        )
    if isinstance(e, ast.MaskExpr):
        return ast.MaskExpr(
            _subst_ast_expr(e.cond, buf_name, prod_index_vars, prod_rhs, var_rename),
            _subst_ast_expr(e.true_val, buf_name, prod_index_vars, prod_rhs, var_rename),
            _subst_ast_expr(e.false_val, buf_name, prod_index_vars, prod_rhs, var_rename),
        )
    if isinstance(e, ast.SafeIdxExpr):
        return ast.SafeIdxExpr(
            e.op,
            _subst_ast_expr(e.expr, buf_name, prod_index_vars, prod_rhs, var_rename),
            e.bound_dim,
        )
    if isinstance(e, ast.TupleExpr):
        return ast.TupleExpr(
            [_subst_ast_expr(x, buf_name, prod_index_vars, prod_rhs, var_rename) for x in e.elems]
        )
    if isinstance(e, ast.ContractExpr):
        return ast.ContractExpr(
            _subst_ast_expr(e.lhs, buf_name, prod_index_vars, prod_rhs, var_rename),
            _subst_ast_expr(e.rhs, buf_name, prod_index_vars, prod_rhs, var_rename),
        )
    if isinstance(e, ast.TileFoldExpr):
        new_body = _subst_ast_stmts(
            e.body_stmts, buf_name, prod_index_vars, prod_rhs, var_rename
        )
        new_res = _subst_ast_expr(e.result, buf_name, prod_index_vars, prod_rhs, var_rename)
        return ast.TileFoldExpr(e.var, e.bound, e.monoid, new_body, new_res)
    return copy.deepcopy(e)


def _subst_ast_stmts(
    stmts: Sequence[ast.Stmt],
    buf_name: str,
    prod_index_vars: Sequence[str],
    prod_rhs: ast.Expr,
    var_rename: Mapping[str, str],
) -> List[ast.Stmt]:
    out: List[ast.Stmt] = []
    for st in stmts:
        if isinstance(st, ast.ParStmt):
            out.append(
                dc_replace(
                    st,
                    body=_subst_ast_stmts(st.body, buf_name, prod_index_vars, prod_rhs, var_rename),
                )
            )
        elif isinstance(st, ast.LetStmt):
            out.append(
                dc_replace(
                    st,
                    rhs=_subst_ast_expr(st.rhs, buf_name, prod_index_vars, prod_rhs, var_rename),
                )
            )
        elif isinstance(st, ast.StoreStmt):
            out.append(
                dc_replace(
                    st,
                    indices=[
                        _subst_ast_expr(ix, buf_name, prod_index_vars, prod_rhs, var_rename)
                        for ix in st.indices
                    ],
                    rhs=_subst_ast_expr(st.rhs, buf_name, prod_index_vars, prod_rhs, var_rename),
                )
            )
        else:
            out.append(copy.deepcopy(st))
    return out


def _extract_single_pointwise_producer(
    prog: ast.BeanProgram,
) -> Optional[Tuple[str, List[str], ast.Expr]]:
    """If `prog` is a pure pointwise producer writing a single output tensor
    `OUT[i0, i1, ...] = expr(i0, i1, ...)` (with optional `let` bindings inlined),
    return `(out_name, [i0, i1, ...], inlined_rhs)`."""
    stmts = prog.body
    env: Dict[str, ast.Expr] = {}

    def _inline_lets(ex: ast.Expr, cur_env: Mapping[str, ast.Expr]) -> ast.Expr:
        if isinstance(ex, ast.VarRef) and ex.name in cur_env:
            return copy.deepcopy(cur_env[ex.name])
        if isinstance(ex, ast.UnaryOp):
            return ast.UnaryOp(ex.op, _inline_lets(ex.arg, cur_env))
        if isinstance(ex, ast.BinOp):
            return ast.BinOp(ex.op, _inline_lets(ex.lhs, cur_env), _inline_lets(ex.rhs, cur_env))
        if isinstance(ex, ast.ClampExpr):
            return ast.ClampExpr(
                _inline_lets(ex.expr, cur_env),
                _inline_lets(ex.lo, cur_env),
                _inline_lets(ex.hi, cur_env),
            )
        if isinstance(ex, ast.MaskExpr):
            return ast.MaskExpr(
                _inline_lets(ex.cond, cur_env),
                _inline_lets(ex.true_val, cur_env),
                _inline_lets(ex.false_val, cur_env),
            )
        if isinstance(ex, ast.IndexExpr):
            return ast.IndexExpr(
                ex.tensor, [None if ix is None else _inline_lets(ix, cur_env) for ix in ex.indices]
            )
        if isinstance(ex, ast.ContractExpr):
            return ast.ContractExpr(_inline_lets(ex.lhs, cur_env), _inline_lets(ex.rhs, cur_env))
        return copy.deepcopy(ex)

    stores: List[Tuple[str, List[str], ast.Expr]] = []

    def _walk(ss: Sequence[ast.Stmt], cur_env: Dict[str, ast.Expr]) -> bool:
        for s in ss:
            if isinstance(s, ast.ParStmt):
                if not _walk(s.body, dict(cur_env)):
                    return False
            elif isinstance(s, ast.LetStmt):
                if len(s.targets) != 1 or isinstance(s.rhs, ast.TileFoldExpr):
                    return False
                cur_env[s.targets[0]] = _inline_lets(s.rhs, cur_env)
            elif isinstance(s, ast.StoreStmt):
                if s.is_atomic or not all(isinstance(ix, ast.VarRef) for ix in s.indices):
                    return False
                ivars = [ix.name for ix in s.indices if isinstance(ix, ast.VarRef)]
                stores.append((s.target, ivars, _inline_lets(s.rhs, cur_env)))
            else:
                return False
        return True

    if not _walk(stmts, env) or len(stores) != 1:
        return None
    return stores[0]


def _rename_program_tensors(
    prog: ast.BeanProgram,
    in_map: Mapping[str, str],
    out_map: Mapping[str, str],
    dim_map: Mapping[str, str],
) -> ast.BeanProgram:
    """Rename tensor parameters and references inside a BeanProgram according to binding maps."""
    tmap: Dict[str, str] = {}
    tmap.update(in_map)
    tmap.update(out_map)

    def _rn_shape(sh: Sequence[Union[int, str]]) -> List[Union[int, str]]:
        return [dim_map.get(s, s) if isinstance(s, str) else s for s in sh]

    def _rn_expr(e: ast.Expr) -> ast.Expr:
        if isinstance(e, ast.NumLit) or isinstance(e, ast.AbsentExpr):
            return copy.deepcopy(e)
        if isinstance(e, ast.VarRef):
            if e.name in dim_map:
                return ast.VarRef(dim_map[e.name])
            if e.name in tmap:
                return ast.VarRef(tmap[e.name])
            return copy.deepcopy(e)
        if isinstance(e, ast.IndexExpr):
            return ast.IndexExpr(
                tmap.get(e.tensor, e.tensor),
                [None if ix is None else _rn_expr(ix) for ix in e.indices],
            )
        if isinstance(e, ast.GatherExpr):
            return ast.GatherExpr(tmap.get(e.tensor, e.tensor), [_rn_expr(ix) for ix in e.indices])
        if isinstance(e, ast.UnaryOp):
            return ast.UnaryOp(e.op, _rn_expr(e.arg))
        if isinstance(e, ast.BinOp):
            return ast.BinOp(e.op, _rn_expr(e.lhs), _rn_expr(e.rhs))
        if isinstance(e, ast.ClampExpr):
            return ast.ClampExpr(_rn_expr(e.expr), _rn_expr(e.lo), _rn_expr(e.hi))
        if isinstance(e, ast.MaskExpr):
            return ast.MaskExpr(_rn_expr(e.cond), _rn_expr(e.true_val), _rn_expr(e.false_val))
        if isinstance(e, ast.SafeIdxExpr):
            bd = dim_map.get(e.bound_dim, e.bound_dim) if isinstance(e.bound_dim, str) else e.bound_dim
            return ast.SafeIdxExpr(e.op, _rn_expr(e.expr), bd)
        if isinstance(e, ast.ContractExpr):
            return ast.ContractExpr(_rn_expr(e.lhs), _rn_expr(e.rhs))
        if isinstance(e, ast.TupleExpr):
            return ast.TupleExpr([_rn_expr(x) for x in e.elems])
        if isinstance(e, ast.TileFoldExpr):
            bd = dim_map.get(e.bound, e.bound) if isinstance(e.bound, str) else e.bound
            return ast.TileFoldExpr(e.var, bd, e.monoid, _rn_stmts(e.body_stmts), _rn_expr(e.result))
        return copy.deepcopy(e)

    def _rn_stmts(ss: Sequence[ast.Stmt]) -> List[ast.Stmt]:
        res: List[ast.Stmt] = []
        for s in ss:
            if isinstance(s, ast.ParStmt):
                bd = dim_map.get(s.bound, s.bound) if isinstance(s.bound, str) else s.bound
                res.append(dc_replace(s, bound=bd, body=_rn_stmts(s.body)))
            elif isinstance(s, ast.LetStmt):
                res.append(dc_replace(s, rhs=_rn_expr(s.rhs)))
            elif isinstance(s, ast.StoreStmt):
                res.append(
                    dc_replace(
                        s,
                        target=tmap.get(s.target, s.target),
                        indices=[_rn_expr(ix) for ix in s.indices],
                        rhs=_rn_expr(s.rhs),
                    )
                )
            else:
                res.append(copy.deepcopy(s))
        return res

    new_ins = [
        ast.Param(in_map.get(p.name, p.name), p.dtype, _rn_shape(p.shape), is_output=False) for p in prog.inputs
    ]
    new_outs = [
        ast.Param(out_map.get(p.name, p.name), p.dtype, _rn_shape(p.shape), is_output=True) for p in prog.outputs
    ]
    return ast.BeanProgram(
        name=prog.name,
        inputs=new_ins,
        outputs=new_outs,
        body=_rn_stmts(prog.body),
        states=list(prog.states),
        oracles=list(prog.oracles),
        assumptions=list(prog.assumptions),
    )


def _compose_stage_programs(
    name: str,
    graph_inputs: Sequence[ast.Param],
    graph_outputs: Sequence[ast.Param],
    stage_progs: Sequence[ast.BeanProgram],
    intermediate_names: Set[str],
) -> Tuple[Optional[ast.BeanProgram], Optional[str]]:
    """Symbolically compose a DAG of pointwise producer -> consumer BeanPrograms by
    substituting intermediate buffer definitions into downstream consumers."""
    if not stage_progs:
        return None, "Empty stage list cannot be composed"
    if len(stage_progs) == 1:
        p0 = stage_progs[0]
        return (
            ast.BeanProgram(
                name=name,
                inputs=list(graph_inputs),
                outputs=list(graph_outputs),
                body=list(p0.body),
                states=list(p0.states),
                oracles=list(p0.oracles),
            ),
            None,
        )

    producers: Dict[str, Tuple[List[str], ast.Expr]] = {}
    final_bodies: List[ast.Stmt] = []
    for sp in stage_progs:
        # Substitute any already-known intermediate producers into this stage first
        cur_body = list(sp.body)
        for inter_buf, (pvars, prhs) in producers.items():
            cur_body = _subst_ast_stmts(cur_body, inter_buf, pvars, prhs, {})
        cur_prog = ast.BeanProgram(
            name=sp.name, inputs=list(sp.inputs), outputs=list(sp.outputs), body=cur_body
        )
        out_names = {p.name for p in sp.outputs}
        if out_names and out_names.issubset(intermediate_names):
            extracted = _extract_single_pointwise_producer(cur_prog)
            if extracted is None:
                return (
                    None,
                    f"Multi-stage producer {sp.name!r} is non-pointwise (e.g. stateful/reduction); "
                    "symbolic stage composition currently supports pointwise producer stages",
                )
            out_nm, pvars, prhs = extracted
            producers[out_nm] = (pvars, prhs)
        else:
            final_bodies.extend(cur_body)

    if not final_bodies:
        return None, "No output-producing stage found in composed pipeline"

    composed = ast.BeanProgram(
        name=name,
        inputs=list(graph_inputs),
        outputs=list(graph_outputs),
        body=final_bodies,
    )
    return composed, None


def _lower_megagraph_to_program(mg: MegaGraph) -> Tuple[Optional[ast.BeanProgram], Optional[str]]:
    if mg.has_extern_nodes():
        return (
            None,
            "MegaGraph contains opaque MegaExternNode(s) without verifiable Bean semantics (UNSUPPORTED)",
        )
    if mg.layer_loops or mg.param_table_loops:
        return (
            None,
            "MegaGraph layer_loops / param_table_loops cross-program equivalence is not yet supported",
        )
    buf_map = mg.buffer_map()
    graph_inputs = [
        ast.Param(b.name, b.dtype, list(b.shape), is_output=False)
        for b in mg.buffers
        if getattr(b, "kind", "") in ("input", "weight")
    ]
    graph_outputs = [
        ast.Param(b.name, b.dtype, list(b.shape), is_output=True)
        for b in mg.buffers
        if getattr(b, "kind", "") == "output"
    ]
    inter_names = {
        b.name for b in mg.buffers if getattr(b, "kind", "") not in ("input", "weight", "output")
    }
    stage_progs: List[ast.BeanProgram] = []
    for node in mg.all_bean_nodes():
        if node.bean_source:
            prog = ast.parse_bean_source(node.bean_source)
        elif node.bean_path:
            p = Path(node.bean_path)
            raw = p.read_text(encoding="utf-8")
            prog = parse_gbean_any(raw).program if p.suffix == ".gbean" else ast.parse_bean_source(raw)
        else:
            return None, f"MegaNode {node.node_id!r} has neither bean_source nor bean_path"
        in_map = {k: v.buffer for k, v in node.input_bindings.items()}
        out_map = {k: v.buffer for k, v in node.output_bindings.items()}
        dim_map = {k: str(v) for k, v in node.dim_bindings.items()}
        renamed = _rename_program_tensors(prog, in_map, out_map, dim_map)
        stage_progs.append(renamed)
    if not graph_inputs and stage_progs:
        # Infer from buffers not produced by any stage
        produced = {p.name for sp in stage_progs for p in sp.outputs}
        seen_in: Set[str] = set()
        for sp in stage_progs:
            for p in sp.inputs:
                if p.name not in produced and p.name not in seen_in:
                    graph_inputs.append(p)
                    seen_in.add(p.name)
    if not graph_outputs and stage_progs:
        graph_outputs = list(stage_progs[-1].outputs)
    return _compose_stage_programs(mg.name, graph_inputs, graph_outputs, stage_progs, inter_names)


def _lower_cbean_to_program(
    cap: CBeanCapsule,
) -> Tuple[Optional[ast.BeanProgram], Optional[Tuple[Tuple[int, int], ...]], Optional[str]]:
    cute_modes: Optional[Tuple[Tuple[int, int], ...]] = None
    graph_inputs = [
        ast.Param(p.name, p.dtype, list(p.shape), is_output=False) for p in cap.io_sig.inputs
    ] + [
        ast.Param(p.name, p.dtype, list(p.shape), is_output=False) for p in cap.state_sig
    ]
    graph_outputs = [ast.Param(p.name, p.dtype, list(p.shape), is_output=True) for p in cap.io_sig.outputs]
    inter_names = {b.name for b in cap.fwd_dag.intermediates}
    stage_progs: List[ast.BeanProgram] = []
    for st in cap.fwd_dag.stages:
        if st.cute_layouts and cute_modes is None:
            ly = st.cute_layouts[0]
            if len(ly.shape) == len(ly.stride) and all(
                isinstance(s, int) and isinstance(t, int) for s, t in zip(ly.shape, ly.stride)
            ):
                cute_modes = tuple((int(s), int(t)) for s, t in zip(ly.shape, ly.stride))
        if st.kind == "gbean_v2" and st.gbean_v2 is not None:
            prog = st.gbean_v2.program
        elif st.kind == "extern":
            if not st.fallback_bean_spec:
                return (
                    None,
                    cute_modes,
                    f"CBeanCapsule stage {st.stage_id!r} is an opaque extern ({st.extern_kind}) "
                    "without fallback_bean_spec (UNSUPPORTED)",
                )
            prog = ast.parse_bean_source(st.fallback_bean_spec)
        else:
            return None, cute_modes, f"Unsupported CBeanCapsule stage kind: {st.kind!r}"
        dim_map = {k: str(v) for k, v in st.dim_bindings.items()}
        renamed = _rename_program_tensors(prog, st.inputs, st.outputs, dim_map)
        stage_progs.append(renamed)
    composed, err = _compose_stage_programs(
        cap.name, graph_inputs, graph_outputs, stage_progs, inter_names
    )
    return composed, cute_modes, err


def _scan_unsupported_ml_ast(prog: ast.BeanProgram) -> Optional[str]:
    """Fail-closed detection of ML constructs not yet formally modeled in `EquivCert`."""

    def _scan_expr(e: Optional[ast.Expr]) -> Optional[str]:
        if e is None:
            return None
        if isinstance(e, ast.ContractSp24Expr):
            return "ContractSp24Expr (`contract_sp24`) is not yet modeled in EquivCert"
        if isinstance(e, ast.BlockScaleExpr):
            return "BlockScaleExpr (`block_scale`) is not yet modeled in EquivCert"
        if isinstance(e, ast.SliceRange):
            return "SliceRange sub-K slice is not yet modeled in EquivCert"
        if isinstance(e, ast.BitOpExpr):
            return "BitOpExpr is not yet modeled in EquivCert"
        if isinstance(e, ast.ContractExpr):
            if not isinstance(e.lhs, ast.IndexExpr) or not isinstance(e.rhs, ast.IndexExpr):
                return f"Contraction operand view ({type(e.lhs).__name__}, {type(e.rhs).__name__}) is not yet modeled"
            for ix in list(e.lhs.indices) + list(e.rhs.indices):
                if isinstance(ix, ast.SliceRange) or ast._is_k_gather_slice(ix):
                    return "Sub-K SliceRange or k_gather contraction is not yet modeled"
            return _scan_expr(e.lhs) or _scan_expr(e.rhs)
        if isinstance(e, ast.IndexExpr):
            for ix in e.indices:
                if ast._is_k_gather_slice(ix):
                    return "k_gather slice is not yet modeled"
                err = _scan_expr(ix)
                if err:
                    return err
            return None
        if isinstance(e, ast.UnaryOp):
            return _scan_expr(e.arg)
        if isinstance(e, ast.BinOp):
            return _scan_expr(e.lhs) or _scan_expr(e.rhs)
        if isinstance(e, ast.ClampExpr):
            return _scan_expr(e.expr) or _scan_expr(e.lo) or _scan_expr(e.hi)
        if isinstance(e, ast.MaskExpr):
            return _scan_expr(e.cond) or _scan_expr(e.true_val) or _scan_expr(e.false_val)
        if isinstance(e, ast.SafeIdxExpr):
            return _scan_expr(e.expr)
        if isinstance(e, ast.TupleExpr):
            for x in e.elems:
                err = _scan_expr(x)
                if err:
                    return err
            return None
        if isinstance(e, ast.TileFoldExpr):
            for s in e.body_stmts:
                err = _scan_stmt(s)
                if err:
                    return err
            return _scan_expr(e.result)
        if isinstance(e, ast.LetExpr):
            for s in e.stmts:
                err = _scan_stmt(s)
                if err:
                    return err
            return _scan_expr(e.result)
        return None

    def _scan_stmt(s: ast.Stmt) -> Optional[str]:
        if isinstance(s, ast.ParStmt):
            for b in s.body:
                err = _scan_stmt(b)
                if err:
                    return err
            return None
        if isinstance(s, ast.LetStmt):
            return _scan_expr(s.rhs)
        if isinstance(s, ast.StoreStmt):
            for ix in s.indices:
                err = _scan_expr(ix)
                if err:
                    return err
            return _scan_expr(s.rhs)
        if isinstance(s, (ast.IfStmt, ast.ForStmt)):
            return None  # Handled in alg domain
        return f"Unsupported statement {type(s).__name__}"

    for s in prog.body:
        err = _scan_stmt(s)
        if err:
            return err
    return None


def _is_alg_program(prog: ast.BeanProgram) -> bool:
    if prog.states or prog.oracles:
        return True

    def _has_alg(ss: Sequence[ast.Stmt]) -> bool:
        for s in ss:
            if isinstance(s, (ast.IfStmt, ast.ForStmt)):
                return True
            if isinstance(s, ast.ParStmt) and _has_alg(s.body):
                return True
        return False

    return _has_alg(prog.body)


def _normalize_input(obj: ProgramInput) -> _NormalizedProgram:
    source_kind = "bean"
    cute_modes: Optional[Tuple[Tuple[int, int], ...]] = None
    provenance_note = ""
    prog: Optional[ast.BeanProgram] = None

    if isinstance(obj, Path):
        raw = obj.read_text(encoding="utf-8")
        if obj.suffix == ".gbean":
            source_kind = "gbean"
            prog = parse_gbean_any(raw).program
        elif obj.suffix == ".cbean":
            source_kind = "cbean"
            cap = parse_cbean_file(obj)
            prog, cute_modes, err = _lower_cbean_to_program(cap)
            if err or prog is None:
                return _NormalizedProgram(
                    prog=ast.BeanProgram(name=cap.name, inputs=[], outputs=[], body=[]),
                    typed=TypedProgram(ast.BeanProgram(name=cap.name, inputs=[], outputs=[], body=[]), {}, {}, {}, {}),
                    domain="ml",
                    lean_src="",
                    digest=_sha256_text(f"unsupported:cbean:{cap.name}:{err}"),
                    source_kind="cbean",
                    cute_layout_modes=cute_modes,
                    unsupported_reason=err or "Failed to lower CBeanCapsule",
                )
            provenance_note = f"cbean:{cap.name}({len(cap.fwd_dag.stages)} stages)"
        else:
            prog = ast.parse_bean_source(raw)
    elif isinstance(obj, str):
        s = obj.strip()
        if s.startswith("cbean ") or "\nfwd_dag" in s or "capsule " in s[:64]:
            source_kind = "cbean"
            cap = parse_cbean_text(obj)
            prog, cute_modes, err = _lower_cbean_to_program(cap)
            if err or prog is None:
                return _NormalizedProgram(
                    prog=ast.BeanProgram(name=cap.name, inputs=[], outputs=[], body=[]),
                    typed=TypedProgram(ast.BeanProgram(name=cap.name, inputs=[], outputs=[], body=[]), {}, {}, {}, {}),
                    domain="ml",
                    lean_src="",
                    digest=_sha256_text(f"unsupported:cbean:{cap.name}:{err}"),
                    source_kind="cbean",
                    cute_layout_modes=cute_modes,
                    unsupported_reason=err or "Failed to lower CBeanCapsule",
                )
            provenance_note = f"cbean:{cap.name}({len(cap.fwd_dag.stages)} stages)"
        elif s.startswith("gbean_version") or s.startswith("genome "):
            source_kind = "gbean"
            prog = parse_gbean_any(obj).program
        else:
            prog = ast.parse_bean_source(obj)
    elif isinstance(obj, ast.BeanProgram):
        prog = obj
    elif isinstance(obj, GBeanFile):
        source_kind = "gbean"
        prog = obj.program
    elif isinstance(obj, CBeanCapsule):
        source_kind = "cbean"
        prog, cute_modes, err = _lower_cbean_to_program(obj)
        if err or prog is None:
            return _NormalizedProgram(
                prog=ast.BeanProgram(name=obj.name, inputs=[], outputs=[], body=[]),
                typed=TypedProgram(ast.BeanProgram(name=obj.name, inputs=[], outputs=[], body=[]), {}, {}, {}, {}),
                domain="ml",
                lean_src="",
                digest=_sha256_text(f"unsupported:cbean:{obj.name}:{err}"),
                source_kind="cbean",
                cute_layout_modes=cute_modes,
                unsupported_reason=err or "Failed to lower CBeanCapsule",
            )
        provenance_note = f"cbean:{obj.name}({len(obj.fwd_dag.stages)} stages)"
    elif isinstance(obj, MegaGraph):
        source_kind = "megagraph"
        prog, err = _lower_megagraph_to_program(obj)
        if err or prog is None:
            return _NormalizedProgram(
                prog=ast.BeanProgram(name=obj.name, inputs=[], outputs=[], body=[]),
                typed=TypedProgram(ast.BeanProgram(name=obj.name, inputs=[], outputs=[], body=[]), {}, {}, {}, {}),
                domain="ml",
                lean_src="",
                digest=_sha256_text(f"unsupported:megagraph:{obj.name}:{err}"),
                source_kind="megagraph",
                unsupported_reason=err or "Failed to lower MegaGraph",
            )
        provenance_note = f"megagraph:{obj.name}({len(obj.all_bean_nodes())} nodes)"
    else:
        raise TypeError(f"Unsupported program input type: {type(obj).__name__}")

    tp = typecheck(prog)
    domain = "alg" if _is_alg_program(prog) else "ml"

    if domain == "ml":
        unsup = _scan_unsupported_ml_ast(prog)
        if unsup is not None:
            return _NormalizedProgram(
                prog=prog,
                typed=tp,
                domain="ml",
                lean_src="",
                digest=_sha256_text(f"unsupported:ml:{prog.name}:{unsup}"),
                source_kind=source_kind,
                cute_layout_modes=cute_modes,
                unsupported_reason=unsup,
                provenance_note=provenance_note,
            )
        try:
            lean_src = serialize_src_ml_prog(prog)
        except Exception as exc:
            return _NormalizedProgram(
                prog=prog,
                typed=tp,
                domain="ml",
                lean_src="",
                digest=_sha256_text(f"unsupported:ml_ser:{prog.name}:{exc}"),
                source_kind=source_kind,
                cute_layout_modes=cute_modes,
                unsupported_reason=f"Cannot serialize ML program to Lean SrcMLProg: {exc}",
                provenance_note=provenance_note,
            )
    else:
        try:
            lean_src = serialize_src_alg_prog(prog)
        except Exception as exc:
            return _NormalizedProgram(
                prog=prog,
                typed=tp,
                domain="alg",
                lean_src="",
                digest=_sha256_text(f"unsupported:alg_ser:{prog.name}:{exc}"),
                source_kind=source_kind,
                cute_layout_modes=cute_modes,
                unsupported_reason=f"Cannot serialize Alg program to Lean SrcAlgProg: {exc}",
                provenance_note=provenance_note,
            )

    digest = _sha256_text(f"{domain}:{lean_src}")
    return _NormalizedProgram(
        prog=prog,
        typed=tp,
        domain=domain,
        lean_src=lean_src,
        digest=digest,
        source_kind=source_kind,
        cute_layout_modes=cute_modes,
        provenance_note=provenance_note,
    )


# ---------------------------------------------------------------------------
# 3. Exact Python Mirror of Lean `AddrExpr` & `CanonMLExpr`
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PyAddrExpr:
    kind: str
    args: Tuple[Any, ...] = ()

    def to_lean(self) -> str:
        k = self.kind
        a = self.args
        if k == "const":
            return f"(AddrExpr.const {_lean_int(a[0])})"
        if k == "coord":
            return f"(AddrExpr.coord {_lean_str(a[0])})"
        if k == "dim":
            return f"(AddrExpr.dim {_lean_str(a[0])})"
        if k == "scalarIn":
            return f"(AddrExpr.scalarIn {_lean_str(a[0])})"
        if k == "tileOff":
            return f"(AddrExpr.tileOff {_lean_str(a[0])})"
        if k == "localIdx":
            return f"(AddrExpr.localIdx {_lean_str(a[0])})"
        if k in ("add", "sub", "mul", "floorDiv", "mod"):
            return f"(AddrExpr.{k} {a[0].to_lean()} {a[1].to_lean()})"
        if k == "safeIdx":
            return f"(AddrExpr.safeIdx {a[0]} {a[1].to_lean()} {a[2].to_lean()})"
        if k == "selectCmp":
            return f"(AddrExpr.selectCmp {a[0]} {a[1].to_lean()} {a[2].to_lean()} {a[3].to_lean()} {a[4].to_lean()})"
        if k == "loadIdx":
            return f"(AddrExpr.loadIdx {_lean_str(a[0])} {a[1].to_lean()})"
        return "AddrExpr.unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "args": [x.to_dict() if isinstance(x, PyAddrExpr) else x for x in self.args],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PyAddrExpr":
        return cls(
            kind=str(d["kind"]),
            args=tuple(
                cls.from_dict(x) if isinstance(x, dict) and "kind" in x else x for x in d["args"]
            ),
        )


@dataclass(frozen=True)
class PyRatLit:
    num: int
    denom: int = 1

    def to_lean(self) -> str:
        return f"⟨{_lean_int(self.num)}, {int(self.denom)}⟩"

    def is_zero(self) -> bool:
        return self.num == 0 and self.denom > 0

    def is_one(self) -> bool:
        return self.num == self.denom and self.denom > 0

    def as_fraction(self) -> Fraction:
        return Fraction(self.num, self.denom)

    def to_dict(self) -> Dict[str, int]:
        return {"num": int(self.num), "denom": int(self.denom)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PyRatLit":
        return cls(num=int(d["num"]), denom=int(d["denom"]))


RAT_ZERO = PyRatLit(0, 1)
RAT_ONE = PyRatLit(1, 1)


def _float_to_py_ratlit(v: float) -> PyRatLit:
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite float literal: {v!r}")
    fr = Fraction(repr(fv))
    return PyRatLit(fr.numerator, fr.denominator)


@dataclass(frozen=True)
class PyCanonExpr:
    kind: str
    args: Tuple[Any, ...] = ()

    def to_lean(self) -> str:
        k = self.kind
        a = self.args
        if k == "lit":
            return f"(CanonMLExpr.lit {a[0].to_lean()})"
        if k == "scalarIn":
            return f"(CanonMLExpr.scalarIn {_lean_str(a[0])})"
        if k == "dimRef":
            return f"(CanonMLExpr.dimRef {_lean_str(a[0])})"
        if k == "coord":
            return f"(CanonMLExpr.coord {_lean_str(a[0])})"
        if k == "load":
            return f"(CanonMLExpr.load {_lean_str(a[0])} {a[1].to_lean()})"
        if k == "unop":
            return f"(CanonMLExpr.unop {a[0]} {a[1].to_lean()})"
        if k == "binop":
            return f"(CanonMLExpr.binop {a[0]} {a[1].to_lean()} {a[2].to_lean()})"
        if k == "cmp":
            return f"(CanonMLExpr.cmp {a[0]} {a[1].to_lean()} {a[2].to_lean()})"
        if k == "logic":
            return f"(CanonMLExpr.logic {a[0]} {a[1].to_lean()} {a[2].to_lean()})"
        if k == "mask":
            return f"(CanonMLExpr.mask {a[0].to_lean()} {a[1].to_lean()} {a[2].to_lean()})"
        if k == "safeIdx":
            return f"(CanonMLExpr.safeIdx {a[0]} {a[1].to_lean()} {a[2].to_lean()})"
        if k == "absent":
            return "CanonMLExpr.absent"
        if k == "localVar":
            return f"(CanonMLExpr.localVar {_lean_str(a[0])})"
        if k == "letExpr":
            bs = _lean_list([f"({_lean_str(nm)}, {ex.to_lean()})" for nm, ex in a[0]])
            return f"(CanonMLExpr.letExpr {bs} {a[1].to_lean()})"
        if k == "contract":
            return f"(CanonMLExpr.contract {_lean_str(a[0])} {a[1].to_lean()} {_lean_str(a[2])} {a[3].to_lean()})"
        if k == "foldState":
            return f"(CanonMLExpr.foldState {int(a[0])} {a[1]} {int(a[2])})"
        return "CanonMLExpr.unknown"

    def to_dict(self) -> Dict[str, Any]:
        def _enc(x: Any) -> Any:
            if isinstance(x, PyCanonExpr):
                return {"__ce__": x.to_dict()}
            if isinstance(x, PyAddrExpr):
                return {"__ae__": x.to_dict()}
            if isinstance(x, PyRatLit):
                return {"__rl__": x.to_dict()}
            if isinstance(x, tuple):
                return {"__tup__": [_enc(y) for y in x]}
            return x

        return {"kind": self.kind, "args": [_enc(x) for x in self.args]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PyCanonExpr":
        def _dec(x: Any) -> Any:
            if isinstance(x, dict):
                if "__ce__" in x:
                    return cls.from_dict(x["__ce__"])
                if "__ae__" in x:
                    return PyAddrExpr.from_dict(x["__ae__"])
                if "__rl__" in x:
                    return PyRatLit.from_dict(x["__rl__"])
                if "__tup__" in x:
                    return tuple(_dec(y) for y in x["__tup__"])
            return x

        return cls(kind=str(d["kind"]), args=tuple(_dec(x) for x in d["args"]))


def _dim_sym_to_addr(s: Union[int, str]) -> PyAddrExpr:
    st = str(s)
    if st.isdigit() or (st.startswith("-") and st[1:].isdigit()):
        return PyAddrExpr("const", (int(st),))
    return PyAddrExpr("dim", (st,))


def _compute_row_major_addr(shape: Sequence[Union[int, str]], idxs: Sequence[PyAddrExpr]) -> PyAddrExpr:
    """Exact mirror of Lean `KernelValidator.computeRowMajorAddr`."""
    if len(shape) != len(idxs):
        return PyAddrExpr("unknown")
    if not shape:
        return PyAddrExpr("const", (0,))
    acc: Optional[PyAddrExpr] = None
    for d, ix in zip(shape, idxs):
        if ix.kind == "unknown":
            return PyAddrExpr("unknown")
        if acc is None:
            acc = ix
        else:
            acc = PyAddrExpr("add", (PyAddrExpr("mul", (acc, _dim_sym_to_addr(d))), ix))
    return acc if acc is not None else PyAddrExpr("const", (0,))


@dataclass
class _PyMLSummary:
    stores: List[Tuple[str, bool, PyAddrExpr, PyCanonExpr]]
    folds: List[Tuple[str, str, List[PyCanonExpr]]]  # (monoid_lean, bound, body_exprs)
    contracts: List[Tuple[str, PyAddrExpr, str, PyAddrExpr, str]]


def _extract_py_ml_summary(prog: ast.BeanProgram) -> _PyMLSummary:
    """Exact Python mirror of `Bean.Verified.extractSrcMLSummary`."""
    dim_syms = _collect_dim_syms(prog)
    in_shapes = {p.name: [str(s) for s in p.shape] for p in prog.inputs}
    out_shapes = {p.name: [str(s) for s in p.shape] for p in prog.outputs}
    scalar_ins = {p.name for p in prog.inputs if len(p.shape) == 0}

    def _ex_addr(
        e: ast.Expr,
        par_coords: Mapping[str, str],
        addr_env: Mapping[str, PyAddrExpr],
    ) -> PyAddrExpr:
        if isinstance(e, ast.NumLit):
            r = _float_to_py_ratlit(e.value)
            if r.denom == 1:
                return PyAddrExpr("const", (r.num,))
            return PyAddrExpr("unknown")
        if isinstance(e, ast.VarRef):
            if e.name in dim_syms:
                return _dim_sym_to_addr(e.name)
            if e.name in addr_env:
                return addr_env[e.name]
            if e.name in par_coords:
                return PyAddrExpr("coord", (par_coords[e.name],))
            if e.name in scalar_ins:
                return PyAddrExpr("scalarIn", (e.name,))
            return PyAddrExpr("unknown")
        if isinstance(e, ast.IndexExpr):
            if e.tensor in in_shapes:
                la = _ex_load_addr(e.tensor, e.indices, par_coords, addr_env)
                if la.kind != "unknown":
                    return PyAddrExpr("loadIdx", (e.tensor, la))
            return PyAddrExpr("unknown")
        if isinstance(e, ast.UnaryOp):
            if e.op == "i32":
                return _ex_addr(e.arg, par_coords, addr_env)
            return PyAddrExpr("unknown")
        if isinstance(e, ast.BinOp):
            al = _ex_addr(e.lhs, par_coords, addr_env)
            ar = _ex_addr(e.rhs, par_coords, addr_env)
            if al.kind == "unknown" or ar.kind == "unknown":
                return PyAddrExpr("unknown")
            op_map = {"+": "add", "-": "sub", "*": "mul", "/": "floorDiv", "%": "mod"}
            if e.op in op_map:
                return PyAddrExpr(op_map[e.op], (al, ar))
            return PyAddrExpr("unknown")
        if isinstance(e, ast.SafeIdxExpr):
            aa = _ex_addr(e.expr, par_coords, addr_env)
            if aa.kind == "unknown":
                return PyAddrExpr("unknown")
            sop = "SafeIdxOp.clampIdx" if e.op == "clamp_idx" else "SafeIdxOp.wrapIdx"
            return PyAddrExpr("safeIdx", (sop, aa, _dim_sym_to_addr(e.bound_dim)))
        if isinstance(e, ast.MaskExpr) and isinstance(e.cond, ast.BinOp) and e.cond.op in ("<", "<=", ">", ">=", "==", "!="):
            acl = _ex_addr(e.cond.lhs, par_coords, addr_env)
            acr = _ex_addr(e.cond.rhs, par_coords, addr_env)
            at_ = _ex_addr(e.true_val, par_coords, addr_env)
            af = _ex_addr(e.false_val, par_coords, addr_env)
            if "unknown" in (acl.kind, acr.kind, at_.kind, af.kind):
                return PyAddrExpr("unknown")
            return PyAddrExpr("selectCmp", (_cmpop_to_lean(e.cond.op), acl, acr, at_, af))
        return PyAddrExpr("unknown")

    def _ex_load_addr(
        tn: str,
        idxs: Sequence[Optional[ast.Expr]],
        par_coords: Mapping[str, str],
        addr_env: Mapping[str, PyAddrExpr],
    ) -> PyAddrExpr:
        if tn not in in_shapes:
            return PyAddrExpr("unknown")
        sh = in_shapes[tn]
        if len(idxs) == len(sh):
            aidxs = [
                PyAddrExpr("coord", (d,)) if ix is None else _ex_addr(ix, par_coords, addr_env)
                for d, ix in zip(sh, idxs)
            ]
            return _compute_row_major_addr(sh, aidxs)
        if len(idxs) + 1 == len(sh):
            aidxs = [
                PyAddrExpr("unknown") if ix is None else _ex_addr(ix, par_coords, addr_env)
                for ix in idxs
            ]
            return _compute_row_major_addr(sh, aidxs + [PyAddrExpr("coord", (sh[-1],))])
        return PyAddrExpr("unknown")

    def _ex_contract_row_addr(
        tn: str,
        idxs: Sequence[Optional[ast.Expr]],
        k_dim: str,
        par_coords: Mapping[str, str],
        addr_env: Mapping[str, PyAddrExpr],
    ) -> PyAddrExpr:
        if tn not in in_shapes:
            return PyAddrExpr("unknown")
        sh = in_shapes[tn]
        k_axis = next((i for i, ix in enumerate(idxs) if ix is None), len(idxs) - 1)
        if k_axis == len(idxs) - 1:
            non_none = [ix for ix in idxs if ix is not None]
            return _compute_row_major_addr(
                sh[:-1], [_ex_addr(ix, par_coords, addr_env) for ix in non_none]
            )
        if len(idxs) == len(sh):
            aidxs = [
                PyAddrExpr("coord", (d,)) if ix is None else _ex_addr(ix, par_coords, addr_env)
                for d, ix in zip(sh, idxs)
            ]
            return _compute_row_major_addr(sh, aidxs)
        return PyAddrExpr("unknown")

    def _ex_expr(
        e: ast.Expr,
        par_coords: Mapping[str, str],
        addr_env: Mapping[str, PyAddrExpr],
        env: Mapping[str, PyCanonExpr],
        contracts_out: List[Tuple[str, PyAddrExpr, str, PyAddrExpr, str]],
    ) -> PyCanonExpr:
        if isinstance(e, ast.NumLit):
            return PyCanonExpr("lit", (_float_to_py_ratlit(e.value),))
        if isinstance(e, ast.VarRef):
            if e.name in dim_syms:
                return PyCanonExpr("dimRef", (e.name,))
            if e.name in env:
                return env[e.name]
            if e.name in par_coords:
                return PyCanonExpr("coord", (par_coords[e.name],))
            if e.name in scalar_ins:
                return PyCanonExpr("scalarIn", (e.name,))
            return PyCanonExpr("unknown")
        if isinstance(e, (ast.IndexExpr, ast.GatherExpr)):
            if e.tensor in env:
                return env[e.tensor]
            idxs: Sequence[Optional[ast.Expr]] = e.indices
            return PyCanonExpr("load", (e.tensor, _ex_load_addr(e.tensor, idxs, par_coords, addr_env)))
        if isinstance(e, ast.UnaryOp):
            if e.op == "i32" and isinstance(e.arg, ast.NumLit):
                r = _float_to_py_ratlit(e.arg.value)
                if r.denom == 1:
                    return PyCanonExpr("lit", (r,))
            return PyCanonExpr(
                "unop", (_unop_to_lean(e.op), _ex_expr(e.arg, par_coords, addr_env, env, contracts_out))
            )
        if isinstance(e, ast.ClampExpr):
            lx = _ex_expr(e.expr, par_coords, addr_env, env, contracts_out)
            llo = _ex_expr(e.lo, par_coords, addr_env, env, contracts_out)
            lhi = _ex_expr(e.hi, par_coords, addr_env, env, contracts_out)
            return PyCanonExpr("binop", ("BinOp.min", PyCanonExpr("binop", ("BinOp.max", lx, llo)), lhi))
        if isinstance(e, ast.BinOp):
            l = _ex_expr(e.lhs, par_coords, addr_env, env, contracts_out)
            r = _ex_expr(e.rhs, par_coords, addr_env, env, contracts_out)
            if e.op in ("<", "<=", ">", ">=", "==", "!="):
                return PyCanonExpr("cmp", (_cmpop_to_lean(e.op), l, r))
            if e.op == "&&":
                return PyCanonExpr("logic", ("LogicOp.and", l, r))
            if e.op == "||":
                return PyCanonExpr("logic", ("LogicOp.or", l, r))
            return PyCanonExpr("binop", (_binop_to_lean(e.op), l, r))
        if isinstance(e, ast.MaskExpr):
            return PyCanonExpr(
                "mask",
                (
                    _ex_expr(e.cond, par_coords, addr_env, env, contracts_out),
                    _ex_expr(e.true_val, par_coords, addr_env, env, contracts_out),
                    _ex_expr(e.false_val, par_coords, addr_env, env, contracts_out),
                ),
            )
        if isinstance(e, ast.SafeIdxExpr):
            sop = "SafeIdxOp.clampIdx" if e.op == "clamp_idx" else "SafeIdxOp.wrapIdx"
            return PyCanonExpr(
                "safeIdx",
                (sop, _ex_expr(e.expr, par_coords, addr_env, env, contracts_out), _dim_sym_to_addr(e.bound_dim)),
            )
        if isinstance(e, ast.AbsentExpr):
            return PyCanonExpr("absent")
        if isinstance(e, ast.LetExpr):
            cur_env = dict(env)
            cbs: List[Tuple[str, PyCanonExpr]] = []
            for s in e.stmts:
                if isinstance(s, ast.LetStmt) and len(s.targets) == 1:
                    nm = s.targets[0]
                    ce = _ex_expr(s.rhs, par_coords, addr_env, cur_env, contracts_out)
                    cbs.append((nm, ce))
                    cur_env[nm] = PyCanonExpr("localVar", (nm,))
            res = _ex_expr(e.result, par_coords, addr_env, cur_env, contracts_out)
            return PyCanonExpr("letExpr", (tuple(cbs), res))
        if isinstance(e, ast.ContractExpr) and isinstance(e.lhs, ast.IndexExpr) and isinstance(e.rhs, ast.IndexExpr):
            l_shape = in_shapes.get(e.lhs.tensor, [])
            k_dim = ""
            for axis_i, ix in enumerate(e.lhs.indices):
                if ix is None and axis_i < len(l_shape):
                    k_dim = str(l_shape[axis_i])
                    break
            if not k_dim and l_shape:
                k_dim = str(l_shape[-1])
            lr = _ex_contract_row_addr(e.lhs.tensor, e.lhs.indices, k_dim, par_coords, addr_env)
            rr = _ex_contract_row_addr(e.rhs.tensor, e.rhs.indices, k_dim, par_coords, addr_env)
            contracts_out.append((e.lhs.tensor, lr, e.rhs.tensor, rr, k_dim))
            return PyCanonExpr("contract", (e.lhs.tensor, lr, e.rhs.tensor, rr))
        return PyCanonExpr("unknown")

    stores: List[Tuple[str, bool, PyAddrExpr, PyCanonExpr]] = []
    folds: List[Tuple[str, str, List[PyCanonExpr]]] = []
    contracts: List[Tuple[str, PyAddrExpr, str, PyAddrExpr, str]] = []
    fold_idx = [0]

    def _walk(
        stmts: Sequence[ast.Stmt],
        par_coords: Dict[str, str],
        addr_env: Dict[str, PyAddrExpr],
        env: Dict[str, PyCanonExpr],
    ) -> Tuple[Dict[str, PyAddrExpr], Dict[str, PyCanonExpr]]:
        cur_addr = dict(addr_env)
        cur_env = dict(env)
        for st in stmts:
            if isinstance(st, ast.ParStmt):
                sub_par = dict(par_coords)
                sub_par[st.var] = str(st.bound)
                _walk(st.body, sub_par, cur_addr, cur_env)
            elif isinstance(st, ast.LetStmt):
                if isinstance(st.rhs, ast.TileFoldExpr):
                    tf = st.rhs
                    ml = _monoid_str_to_lean(tf.monoid)
                    fi = fold_idx[0]
                    fold_idx[0] += 1
                    f_par = dict(par_coords)
                    f_par[tf.var] = str(tf.bound)
                    f_addr, f_env = _walk(tf.body_stmts, f_par, cur_addr, cur_env)
                    if isinstance(tf.result, ast.TupleExpr):
                        b_exprs = [
                            _ex_expr(el, f_par, f_addr, f_env, contracts) for el in tf.result.elems
                        ]
                    elif isinstance(tf.result, ast.MaskExpr) and isinstance(tf.result.true_val, ast.TupleExpr) and isinstance(tf.result.false_val, ast.AbsentExpr):
                        cc = _ex_expr(tf.result.cond, f_par, f_addr, f_env, contracts)
                        b_exprs = [
                            PyCanonExpr("mask", (cc, _ex_expr(el, f_par, f_addr, f_env, contracts), PyCanonExpr("absent")))
                            for el in tf.result.true_val.elems
                        ]
                    else:
                        b_exprs = [_ex_expr(tf.result, f_par, f_addr, f_env, contracts)]
                    folds.append((ml, str(tf.bound), b_exprs))
                    for ci, tgt in enumerate(st.targets):
                        cur_env[tgt] = PyCanonExpr("foldState", (fi, ml, ci))
                else:
                    nm = st.targets[0]
                    ce = _ex_expr(st.rhs, par_coords, cur_addr, cur_env, contracts)
                    ae = _ex_addr(st.rhs, par_coords, cur_addr)
                    cur_env[nm] = ce
                    if ae.kind != "unknown":
                        cur_addr[nm] = ae
            elif isinstance(st, ast.StoreStmt):
                ce = _ex_expr(st.rhs, par_coords, cur_addr, cur_env, contracts)
                sh = out_shapes.get(st.target)
                addr = (
                    _compute_row_major_addr(sh, [_ex_addr(ix, par_coords, cur_addr) for ix in st.indices])
                    if sh is not None
                    else PyAddrExpr("unknown")
                )
                stores.append((st.target, bool(st.is_atomic), addr, ce))
        return cur_addr, cur_env

    _walk(prog.body, {}, {}, {})
    return _PyMLSummary(stores=stores, folds=folds, contracts=contracts)


# ---------------------------------------------------------------------------
# 4. Proof-Producing Equality Saturation (E-Graph) & Certified Rewrite Engine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PyRewriteStep:
    rule: str
    path: Tuple[int, ...]
    next_expr: PyCanonExpr

    def to_lean(self) -> str:
        ps = _lean_list([str(p) for p in self.path])
        return f"{{ rule := RewriteRule.{self.rule}, path := {ps}, next := {self.next_expr.to_lean()} }}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule": self.rule,
            "path": list(self.path),
            "next_expr": self.next_expr.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PyRewriteStep":
        return cls(
            rule=str(d["rule"]),
            path=tuple(int(x) for x in d["path"]),
            next_expr=PyCanonExpr.from_dict(d["next_expr"]),
        )


# Exact mirror of Lean `ruleErrorUlpCost`
_RULE_ULP_COST: Dict[str, int] = {
    "refl": 0, "normCast": 0, "addrRewrite": 0, "contractSym": 0,
    "addComm": 0, "mulComm": 0, "maxComm": 0, "minComm": 0,
    "addZeroR": 0, "addZeroL": 0, "addZeroIntro": 0, "zeroAddIntro": 0,
    "mulOneR": 0, "mulOneL": 0, "mulOneIntro": 0, "subZeroR": 0,
    "negNeg": 0, "maxIdem": 0, "minIdem": 0, "cmpFlip": 0,
    "negMulLLR": 0, "negMulLRL": 0, "negMulRLR": 0, "negMulRRL": 0,
    "negAddLR": 0, "negAddRL": 0, "subToAddNeg": 0, "addNegToSub": 0,
    "divOneR": 0,
    "addAssocLR": 1, "addAssocRL": 1, "mulAssocLR": 1, "mulAssocRL": 1,
    "subSelfZero": 1, "addNegZero": 1, "mulZeroR": 1, "mulZeroL": 1,
    "constFoldRat": 1,
    "leftDistribLR": 2, "leftDistribRL": 2, "rightDistribLR": 2, "rightDistribRL": 2,
    "addDivDistribLR": 2, "addDivDistribRL": 2, "mulDivAssocLR": 2, "mulDivAssocRL": 2,
    "divToMulInv": 2, "mulInvToDiv": 2,
    "rsqrtToInvSqrt": 2, "invSqrtToRsqrt": 2,
    "sigmoidExpand": 3, "sigmoidFold": 3,
    "expAddLR": 3, "expAddRL": 3, "expSubLR": 3, "expSubRL": 3,
    "logExpId": 3,
}

_BITWISE_RULES: Set[str] = {"refl", "normCast", "addrRewrite"}

_FINITE_IEEE_RULES: Set[str] = {
    "contractSym", "addComm", "mulComm", "maxComm", "minComm",
    "addZeroR", "addZeroL", "addZeroIntro", "zeroAddIntro",
    "mulOneR", "mulOneL", "mulOneIntro", "subZeroR",
    "negNeg", "maxIdem", "minIdem", "cmpFlip",
}

_REAL_ALGEBRAIC_RULES: Set[str] = {
    "addAssocLR", "addAssocRL", "mulAssocLR", "mulAssocRL",
    "leftDistribLR", "leftDistribRL", "rightDistribLR", "rightDistribRL",
    "subToAddNeg", "addNegToSub", "subSelfZero", "addNegZero",
    "mulZeroR", "mulZeroL",
    "negMulLLR", "negMulLRL", "negMulRLR", "negMulRRL",
    "negAddLR", "negAddRL",
    "addDivDistribLR", "addDivDistribRL", "mulDivAssocLR", "mulDivAssocRL",
    "divToMulInv", "mulInvToDiv", "divOneR",
    "rsqrtToInvSqrt", "invSqrtToRsqrt",
    "sigmoidExpand", "sigmoidFold",
    "expAddLR", "expAddRL", "expSubLR", "expSubRL",
    "logExpId", "constFoldRat",
}

# Exact inverse rule pairs for proof-producing e-graph explanation extraction
_INVERSE_RULE: Dict[str, Optional[str]] = {
    "refl": "refl",
    "normCast": "normCast",
    "addrRewrite": "addrRewrite",
    "contractSym": "contractSym",
    "addComm": "addComm",
    "mulComm": "mulComm",
    "maxComm": "maxComm",
    "minComm": "minComm",
    "addZeroR": "addZeroIntro",
    "addZeroIntro": "addZeroR",
    "addZeroL": "zeroAddIntro",
    "zeroAddIntro": "addZeroL",
    "mulOneR": "mulOneIntro",
    "mulOneIntro": "mulOneR",
    "mulOneL": None,
    "subZeroR": None,
    "negNeg": None,
    "maxIdem": None,
    "minIdem": None,
    "cmpFlip": "cmpFlip",
    "addAssocLR": "addAssocRL",
    "addAssocRL": "addAssocLR",
    "mulAssocLR": "mulAssocRL",
    "mulAssocRL": "mulAssocLR",
    "leftDistribLR": "leftDistribRL",
    "leftDistribRL": "leftDistribLR",
    "rightDistribLR": "rightDistribRL",
    "rightDistribRL": "rightDistribLR",
    "subToAddNeg": "addNegToSub",
    "addNegToSub": "subToAddNeg",
    "subSelfZero": None,
    "addNegZero": None,
    "mulZeroR": None,
    "mulZeroL": None,
    "negMulLLR": "negMulLRL",
    "negMulLRL": "negMulLLR",
    "negMulRLR": "negMulRRL",
    "negMulRRL": "negMulRLR",
    "negAddLR": "negAddRL",
    "negAddRL": "negAddLR",
    "addDivDistribLR": "addDivDistribRL",
    "addDivDistribRL": "addDivDistribLR",
    "mulDivAssocLR": "mulDivAssocRL",
    "mulDivAssocRL": "mulDivAssocLR",
    "divToMulInv": "mulInvToDiv",
    "mulInvToDiv": "divToMulInv",
    "divOneR": None,
    "rsqrtToInvSqrt": "invSqrtToRsqrt",
    "invSqrtToRsqrt": "rsqrtToInvSqrt",
    "sigmoidExpand": "sigmoidFold",
    "sigmoidFold": "sigmoidExpand",
    "expAddLR": "expAddRL",
    "expAddRL": "expAddLR",
    "expSubLR": "expSubRL",
    "expSubRL": "expSubLR",
    "logExpId": None,
    "constFoldRat": "constFoldRat",
}


_FP_REFINEMENT_ALLOWED_REAL_RULES: Set[str] = {
    "subToAddNeg", "addNegToSub", "negMulLLR", "negMulLRL", "negMulRLR", "negMulRRL",
    "negAddLR", "negAddRL", "divOneR",
    "mulAssocLR", "mulAssocRL", "mulDivAssocLR", "mulDivAssocRL",
    "divToMulInv", "mulInvToDiv", "rsqrtToInvSqrt", "invSqrtToRsqrt",
    "sigmoidExpand", "sigmoidFold",
}


def _permitted_rules(model: ArithmeticModel, assumptions: EquivalenceAssumptions) -> Set[str]:
    allowed = set(_BITWISE_RULES)
    if model == ArithmeticModel.IEEE_FINITE and assumptions.no_nan_or_inf and assumptions.no_signed_zero_obs:
        allowed |= _FINITE_IEEE_RULES
    elif model == ArithmeticModel.REAL_ALGEBRAIC and assumptions.no_nan_or_inf:
        allowed |= _FINITE_IEEE_RULES
        allowed |= _REAL_ALGEBRAIC_RULES
    elif model == ArithmeticModel.FP_REFINEMENT and assumptions.no_nan_or_inf:
        # Strictly forbid unbounded-cancellation / overflow-divergent rules (`addAssoc`, `distrib`,
        # `expAdd/Sub`, `logExp`, `subSelf`, `mulZero`) under FP_REFINEMENT!
        if assumptions.no_signed_zero_obs:
            allowed |= _FINITE_IEEE_RULES
        allowed |= _FP_REFINEMENT_ALLOWED_REAL_RULES
    return allowed


def _expr_guaranteed_defined(e: PyCanonExpr) -> bool:
    """Exact mirror of Lean `EquivCert.exprGuaranteedDefined`."""
    if e.kind in ("lit", "scalarIn", "dimRef", "coord", "load", "contract"):
        return True
    if e.kind == "unop":
        return e.args[0] in ("UnOp.neg", "UnOp.exp", "UnOp.sigmoid") and _expr_guaranteed_defined(e.args[1])
    if e.kind == "binop":
        return (
            e.args[0] in ("BinOp.add", "BinOp.sub", "BinOp.mul", "BinOp.max", "BinOp.min")
            and _expr_guaranteed_defined(e.args[1])
            and _expr_guaranteed_defined(e.args[2])
        )
    return False


def _addr_poly(a: PyAddrExpr) -> Optional[Dict[Tuple[str, ...], int]]:
    """Expand an affine/polynomial `PyAddrExpr` to canonical monomial -> coefficient map
    to decide whether Lean's `addrExprOptEq` will accept two `AddrExpr`s as equal."""
    if a.kind == "const":
        return {(): int(a.args[0])} if a.args[0] != 0 else {}
    if a.kind in ("coord", "dim", "scalarIn", "tileOff", "localIdx"):
        return {(f"{a.kind}:{a.args[0]}",): 1}
    if a.kind == "add":
        p1, p2 = _addr_poly(a.args[0]), _addr_poly(a.args[1])
        if p1 is None or p2 is None:
            return None
        out = dict(p1)
        for k, v in p2.items():
            nv = out.get(k, 0) + v
            if nv == 0:
                out.pop(k, None)
            else:
                out[k] = nv
        return out
    if a.kind == "sub":
        p1, p2 = _addr_poly(a.args[0]), _addr_poly(a.args[1])
        if p1 is None or p2 is None:
            return None
        out = dict(p1)
        for k, v in p2.items():
            nv = out.get(k, 0) - v
            if nv == 0:
                out.pop(k, None)
            else:
                out[k] = nv
        return out
    if a.kind == "mul":
        p1, p2 = _addr_poly(a.args[0]), _addr_poly(a.args[1])
        if p1 is None or p2 is None:
            return None
        out: Dict[Tuple[str, ...], int] = {}
        for k1, v1 in p1.items():
            for k2, v2 in p2.items():
                mk = tuple(sorted(k1 + k2))
                nv = out.get(mk, 0) + v1 * v2
                if nv == 0:
                    out.pop(mk, None)
                else:
                    out[mk] = nv
        return out
    return None


def _addr_opt_eq(a: PyAddrExpr, b: PyAddrExpr) -> bool:
    if a.kind == "unknown" or b.kind == "unknown":
        return False
    if a == b:
        return True
    pa, pb = _addr_poly(a), _addr_poly(b)
    if pa is not None and pb is not None:
        return pa == pb
    if a.kind == b.kind:
        if a.kind in ("add", "sub", "mul", "floorDiv", "mod"):
            if _addr_opt_eq(a.args[0], b.args[0]) and _addr_opt_eq(a.args[1], b.args[1]):
                return True
            if a.kind in ("add", "mul") and _addr_opt_eq(a.args[0], b.args[1]) and _addr_opt_eq(a.args[1], b.args[0]):
                return True
        elif a.kind == "safeIdx":
            return a.args[0] == b.args[0] and _addr_opt_eq(a.args[1], b.args[1]) and _addr_opt_eq(a.args[2], b.args[2])
        elif a.kind == "selectCmp":
            return (
                a.args[0] == b.args[0]
                and _addr_opt_eq(a.args[1], b.args[1])
                and _addr_opt_eq(a.args[2], b.args[2])
                and _addr_opt_eq(a.args[3], b.args[3])
                and _addr_opt_eq(a.args[4], b.args[4])
            )
        elif a.kind == "loadIdx":
            return a.args[0] == b.args[0] and _addr_opt_eq(a.args[1], b.args[1])
    return False


def _norm_cast(e: PyCanonExpr) -> PyCanonExpr:
    if e.kind == "unop":
        op, arg = e.args
        narg = _norm_cast(arg)
        if op == "UnOp.toF32":
            return narg
        return PyCanonExpr("unop", (op, narg))
    if e.kind == "binop":
        return PyCanonExpr("binop", (e.args[0], _norm_cast(e.args[1]), _norm_cast(e.args[2])))
    if e.kind == "cmp":
        return PyCanonExpr("cmp", (e.args[0], _norm_cast(e.args[1]), _norm_cast(e.args[2])))
    if e.kind == "logic":
        return PyCanonExpr("logic", (e.args[0], _norm_cast(e.args[1]), _norm_cast(e.args[2])))
    if e.kind == "mask":
        return PyCanonExpr("mask", (_norm_cast(e.args[0]), _norm_cast(e.args[1]), _norm_cast(e.args[2])))
    return e


def _flip_cmp(op: str) -> str:
    return {
        "CmpOp.lt": "CmpOp.gt",
        "CmpOp.le": "CmpOp.ge",
        "CmpOp.gt": "CmpOp.lt",
        "CmpOp.ge": "CmpOp.le",
        "CmpOp.eq": "CmpOp.eq",
        "CmpOp.ne": "CmpOp.ne",
    }[op]


def _const_fold_root(e: PyCanonExpr) -> Optional[PyCanonExpr]:
    if e.kind == "unop" and e.args[0] == "UnOp.neg" and e.args[1].kind == "lit":
        r: PyRatLit = e.args[1].args[0]
        return PyCanonExpr("lit", (PyRatLit(-r.num, r.denom),))
    if e.kind == "binop" and e.args[1].kind == "lit" and e.args[2].kind == "lit":
        op = e.args[0]
        r1: PyRatLit = e.args[1].args[0]
        r2: PyRatLit = e.args[2].args[0]
        f1, f2 = r1.as_fraction(), r2.as_fraction()
        res: Optional[Fraction] = None
        if op == "BinOp.add":
            res = f1 + f2
        elif op == "BinOp.sub":
            res = f1 - f2
        elif op == "BinOp.mul":
            res = f1 * f2
        elif op == "BinOp.div" and f2 != 0:
            res = f1 / f2
        if res is not None:
            return PyCanonExpr("lit", (PyRatLit(res.numerator, res.denominator),))
    return None


def _root_rewrites(e: PyCanonExpr, allowed: Set[str]) -> List[Tuple[str, PyCanonExpr]]:
    """Generate all valid root-level `(rule_name, rewritten_expr)` transitions for `e`
    strictly matching Lean's `EquivCert.checkRootValRule` / `checkRootBoolRule`."""
    out: List[Tuple[str, PyCanonExpr]] = []

    if "normCast" in allowed:
        nc = _norm_cast(e)
        if nc != e:
            out.append(("normCast", nc))

    if e.kind == "contract" and "contractSym" in allowed:
        lt, la, rt, ra = e.args
        swapped = PyCanonExpr("contract", (rt, ra, lt, la))
        if swapped != e:
            out.append(("contractSym", swapped))

    if e.kind == "cmp" and "cmpFlip" in allowed:
        op, l, r = e.args
        out.append(("cmpFlip", PyCanonExpr("cmp", (_flip_cmp(op), r, l))))

    if e.kind == "unop":
        op, a = e.args
        if op == "UnOp.neg":
            if "negNeg" in allowed and a.kind == "unop" and a.args[0] == "UnOp.neg":
                out.append(("negNeg", a.args[1]))
            if "negMulLRL" in allowed and a.kind == "binop" and a.args[0] == "BinOp.mul":
                out.append(("negMulLRL", PyCanonExpr("binop", ("BinOp.mul", PyCanonExpr("unop", ("UnOp.neg", a.args[1])), a.args[2]))))
            if "negMulRRL" in allowed and a.kind == "binop" and a.args[0] == "BinOp.mul":
                out.append(("negMulRRL", PyCanonExpr("binop", ("BinOp.mul", a.args[1], PyCanonExpr("unop", ("UnOp.neg", a.args[2]))))))
            if "negAddLR" in allowed and a.kind == "binop" and a.args[0] == "BinOp.add":
                out.append((
                    "negAddLR",
                    PyCanonExpr(
                        "binop",
                        (
                            "BinOp.add",
                            PyCanonExpr("unop", ("UnOp.neg", a.args[1])),
                            PyCanonExpr("unop", ("UnOp.neg", a.args[2])),
                        ),
                    ),
                ))
        elif op == "UnOp.rsqrt" and "rsqrtToInvSqrt" in allowed:
            out.append((
                "rsqrtToInvSqrt",
                PyCanonExpr("binop", ("BinOp.div", PyCanonExpr("lit", (RAT_ONE,)), PyCanonExpr("unop", ("UnOp.sqrt", a)))),
            ))
        elif op == "UnOp.sigmoid" and "sigmoidExpand" in allowed:
            out.append((
                "sigmoidExpand",
                PyCanonExpr(
                    "binop",
                    (
                        "BinOp.div",
                        PyCanonExpr("lit", (RAT_ONE,)),
                        PyCanonExpr(
                            "binop",
                            (
                                "BinOp.add",
                                PyCanonExpr("lit", (RAT_ONE,)),
                                PyCanonExpr("unop", ("UnOp.exp", PyCanonExpr("unop", ("UnOp.neg", a)))),
                            ),
                        ),
                    ),
                ),
            ))
        elif op == "UnOp.exp":
            if "expAddLR" in allowed and a.kind == "binop" and a.args[0] == "BinOp.add":
                out.append((
                    "expAddLR",
                    PyCanonExpr(
                        "binop",
                        (
                            "BinOp.mul",
                            PyCanonExpr("unop", ("UnOp.exp", a.args[1])),
                            PyCanonExpr("unop", ("UnOp.exp", a.args[2])),
                        ),
                    ),
                ))
            if "expSubLR" in allowed and a.kind == "binop" and a.args[0] == "BinOp.sub":
                out.append((
                    "expSubLR",
                    PyCanonExpr(
                        "binop",
                        (
                            "BinOp.div",
                            PyCanonExpr("unop", ("UnOp.exp", a.args[1])),
                            PyCanonExpr("unop", ("UnOp.exp", a.args[2])),
                        ),
                    ),
                ))
        elif op == "UnOp.log" and "logExpId" in allowed:
            if a.kind == "unop" and a.args[0] == "UnOp.exp":
                out.append(("logExpId", a.args[1]))

    if e.kind == "binop":
        op, l, r = e.args
        if op == "BinOp.add":
            if "addComm" in allowed and l != r:
                out.append(("addComm", PyCanonExpr("binop", ("BinOp.add", r, l))))
            if "addZeroR" in allowed and r.kind == "lit" and r.args[0].is_zero():
                out.append(("addZeroR", l))
            if "addZeroL" in allowed and l.kind == "lit" and l.args[0].is_zero():
                out.append(("addZeroL", r))
            if "addAssocLR" in allowed and l.kind == "binop" and l.args[0] == "BinOp.add":
                a, b = l.args[1], l.args[2]
                out.append(("addAssocLR", PyCanonExpr("binop", ("BinOp.add", a, PyCanonExpr("binop", ("BinOp.add", b, r))))))
            if "addAssocRL" in allowed and r.kind == "binop" and r.args[0] == "BinOp.add":
                b, c = r.args[1], r.args[2]
                out.append(("addAssocRL", PyCanonExpr("binop", ("BinOp.add", PyCanonExpr("binop", ("BinOp.add", l, b)), c))))
            if "leftDistribRL" in allowed and l.kind == "binop" and l.args[0] == "BinOp.mul" and r.kind == "binop" and r.args[0] == "BinOp.mul":
                if l.args[1] == r.args[1]:
                    out.append(("leftDistribRL", PyCanonExpr("binop", ("BinOp.mul", l.args[1], PyCanonExpr("binop", ("BinOp.add", l.args[2], r.args[2]))))))
            if "rightDistribRL" in allowed and l.kind == "binop" and l.args[0] == "BinOp.mul" and r.kind == "binop" and r.args[0] == "BinOp.mul":
                if l.args[2] == r.args[2]:
                    out.append(("rightDistribRL", PyCanonExpr("binop", ("BinOp.mul", PyCanonExpr("binop", ("BinOp.add", l.args[1], r.args[1])), l.args[2]))))
            if "addNegToSub" in allowed and r.kind == "unop" and r.args[0] == "UnOp.neg":
                out.append(("addNegToSub", PyCanonExpr("binop", ("BinOp.sub", l, r.args[1]))))
            if "addNegZero" in allowed and r.kind == "unop" and r.args[0] == "UnOp.neg" and l == r.args[1] and _expr_guaranteed_defined(l):
                out.append(("addNegZero", PyCanonExpr("lit", (RAT_ZERO,))))
            if "negAddRL" in allowed and l.kind == "unop" and l.args[0] == "UnOp.neg" and r.kind == "unop" and r.args[0] == "UnOp.neg":
                out.append(("negAddRL", PyCanonExpr("unop", ("UnOp.neg", PyCanonExpr("binop", ("BinOp.add", l.args[1], r.args[1]))))))
            if "addDivDistribRL" in allowed and l.kind == "binop" and l.args[0] == "BinOp.div" and r.kind == "binop" and r.args[0] == "BinOp.div":
                if l.args[2] == r.args[2]:
                    out.append(("addDivDistribRL", PyCanonExpr("binop", ("BinOp.div", PyCanonExpr("binop", ("BinOp.add", l.args[1], r.args[1])), l.args[2]))))
        elif op == "BinOp.sub":
            if "subZeroR" in allowed and r.kind == "lit" and r.args[0].is_zero():
                out.append(("subZeroR", l))
            if "subToAddNeg" in allowed:
                out.append(("subToAddNeg", PyCanonExpr("binop", ("BinOp.add", l, PyCanonExpr("unop", ("UnOp.neg", r))))))
            if "subSelfZero" in allowed and l == r and _expr_guaranteed_defined(l):
                out.append(("subSelfZero", PyCanonExpr("lit", (RAT_ZERO,))))
        elif op == "BinOp.mul":
            if "mulComm" in allowed and l != r:
                out.append(("mulComm", PyCanonExpr("binop", ("BinOp.mul", r, l))))
            if "mulOneR" in allowed and r.kind == "lit" and r.args[0].is_one():
                out.append(("mulOneR", l))
            if "mulOneL" in allowed and l.kind == "lit" and l.args[0].is_one():
                out.append(("mulOneL", r))
            if "mulZeroR" in allowed and r.kind == "lit" and r.args[0].is_zero() and _expr_guaranteed_defined(l):
                out.append(("mulZeroR", PyCanonExpr("lit", (RAT_ZERO,))))
            if "mulZeroL" in allowed and l.kind == "lit" and l.args[0].is_zero() and _expr_guaranteed_defined(r):
                out.append(("mulZeroL", PyCanonExpr("lit", (RAT_ZERO,))))
            if "mulAssocLR" in allowed and l.kind == "binop" and l.args[0] == "BinOp.mul":
                a, b = l.args[1], l.args[2]
                out.append(("mulAssocLR", PyCanonExpr("binop", ("BinOp.mul", a, PyCanonExpr("binop", ("BinOp.mul", b, r))))))
            if "mulAssocRL" in allowed and r.kind == "binop" and r.args[0] == "BinOp.mul":
                b, c = r.args[1], r.args[2]
                out.append(("mulAssocRL", PyCanonExpr("binop", ("BinOp.mul", PyCanonExpr("binop", ("BinOp.mul", l, b)), c))))
            if "leftDistribLR" in allowed and r.kind == "binop" and r.args[0] == "BinOp.add":
                b, c = r.args[1], r.args[2]
                out.append(("leftDistribLR", PyCanonExpr("binop", ("BinOp.add", PyCanonExpr("binop", ("BinOp.mul", l, b)), PyCanonExpr("binop", ("BinOp.mul", l, c))))))
            if "rightDistribLR" in allowed and l.kind == "binop" and l.args[0] == "BinOp.add":
                a, b = l.args[1], l.args[2]
                out.append(("rightDistribLR", PyCanonExpr("binop", ("BinOp.add", PyCanonExpr("binop", ("BinOp.mul", a, r)), PyCanonExpr("binop", ("BinOp.mul", b, r))))))
            if "negMulLLR" in allowed and l.kind == "unop" and l.args[0] == "UnOp.neg":
                out.append(("negMulLLR", PyCanonExpr("unop", ("UnOp.neg", PyCanonExpr("binop", ("BinOp.mul", l.args[1], r))))))
            if "negMulRLR" in allowed and r.kind == "unop" and r.args[0] == "UnOp.neg":
                out.append(("negMulRLR", PyCanonExpr("unop", ("UnOp.neg", PyCanonExpr("binop", ("BinOp.mul", l, r.args[1]))))))
            if "mulDivAssocRL" in allowed and r.kind == "binop" and r.args[0] == "BinOp.div":
                b, c = r.args[1], r.args[2]
                out.append(("mulDivAssocRL", PyCanonExpr("binop", ("BinOp.div", PyCanonExpr("binop", ("BinOp.mul", l, b)), c))))
            if "mulInvToDiv" in allowed and r.kind == "binop" and r.args[0] == "BinOp.div" and r.args[1].kind == "lit" and r.args[1].args[0].is_one():
                out.append(("mulInvToDiv", PyCanonExpr("binop", ("BinOp.div", l, r.args[2]))))
            if "expAddRL" in allowed and l.kind == "unop" and l.args[0] == "UnOp.exp" and r.kind == "unop" and r.args[0] == "UnOp.exp":
                out.append(("expAddRL", PyCanonExpr("unop", ("UnOp.exp", PyCanonExpr("binop", ("BinOp.add", l.args[1], r.args[1]))))))
        elif op == "BinOp.div":
            if "divOneR" in allowed and r.kind == "lit" and r.args[0].is_one():
                out.append(("divOneR", l))
            if "addDivDistribLR" in allowed and l.kind == "binop" and l.args[0] == "BinOp.add":
                a, b = l.args[1], l.args[2]
                out.append(("addDivDistribLR", PyCanonExpr("binop", ("BinOp.add", PyCanonExpr("binop", ("BinOp.div", a, r)), PyCanonExpr("binop", ("BinOp.div", b, r))))))
            if "mulDivAssocLR" in allowed and l.kind == "binop" and l.args[0] == "BinOp.mul":
                a, b = l.args[1], l.args[2]
                out.append(("mulDivAssocLR", PyCanonExpr("binop", ("BinOp.mul", a, PyCanonExpr("binop", ("BinOp.div", b, r))))))
            if "divToMulInv" in allowed:
                out.append(("divToMulInv", PyCanonExpr("binop", ("BinOp.mul", l, PyCanonExpr("binop", ("BinOp.div", PyCanonExpr("lit", (RAT_ONE,)), r))))))
            if "invSqrtToRsqrt" in allowed and l.kind == "lit" and l.args[0].is_one() and r.kind == "unop" and r.args[0] == "UnOp.sqrt":
                out.append(("invSqrtToRsqrt", PyCanonExpr("unop", ("UnOp.rsqrt", r.args[1]))))
            if (
                "sigmoidFold" in allowed
                and l.kind == "lit"
                and l.args[0].is_one()
                and r.kind == "binop"
                and r.args[0] == "BinOp.add"
                and r.args[1].kind == "lit"
                and r.args[1].args[0].is_one()
                and r.args[2].kind == "unop"
                and r.args[2].args[0] == "UnOp.exp"
                and r.args[2].args[1].kind == "unop"
                and r.args[2].args[1].args[0] == "UnOp.neg"
            ):
                out.append(("sigmoidFold", PyCanonExpr("unop", ("UnOp.sigmoid", r.args[2].args[1].args[1]))))
            if "expSubRL" in allowed and l.kind == "unop" and l.args[0] == "UnOp.exp" and r.kind == "unop" and r.args[0] == "UnOp.exp":
                out.append(("expSubRL", PyCanonExpr("unop", ("UnOp.exp", PyCanonExpr("binop", ("BinOp.sub", l.args[1], r.args[1]))))))
        elif op == "BinOp.max":
            if "maxComm" in allowed and l != r:
                out.append(("maxComm", PyCanonExpr("binop", ("BinOp.max", r, l))))
            if "maxIdem" in allowed and l == r:
                out.append(("maxIdem", l))
        elif op == "BinOp.min":
            if "minComm" in allowed and l != r:
                out.append(("minComm", PyCanonExpr("binop", ("BinOp.min", r, l))))
            if "minIdem" in allowed and l == r:
                out.append(("minIdem", l))

    if "constFoldRat" in allowed:
        cf = _const_fold_root(e)
        if cf is not None and cf != e:
            out.append(("constFoldRat", cf))

    return out


def _all_one_step_rewrites(
    e: PyCanonExpr,
    allowed: Set[str],
    target_loads: Mapping[str, List[PyAddrExpr]],
    path_prefix: Tuple[int, ...] = (),
) -> List[Tuple[str, Tuple[int, ...], PyCanonExpr]]:
    """All valid single-step rewrites anywhere inside `e`, each producing a complete
    top-level expression verified by Lean's `checkRuleAtValPath`."""
    results: List[Tuple[str, Tuple[int, ...], PyCanonExpr]] = []
    for r, nxt in _root_rewrites(e, allowed):
        results.append((r, path_prefix, nxt))

    # Index/address rewrite on loads whose address matches a target load modulo affine algebra
    if e.kind == "load" and "addrRewrite" in allowed:
        tn, addr = e.args
        for taddr in target_loads.get(tn, ()):
            if taddr != addr and _addr_opt_eq(addr, taddr):
                results.append(("addrRewrite", path_prefix, PyCanonExpr("load", (tn, taddr))))

    if e.kind == "unop":
        op, arg = e.args
        for r, p, narg in _all_one_step_rewrites(arg, allowed, target_loads, path_prefix + (0,)):
            results.append((r, p, PyCanonExpr("unop", (op, narg))))
    elif e.kind == "binop":
        op, l, r_e = e.args
        for r, p, nl in _all_one_step_rewrites(l, allowed, target_loads, path_prefix + (0,)):
            results.append((r, p, PyCanonExpr("binop", (op, nl, r_e))))
        for r, p, nr in _all_one_step_rewrites(r_e, allowed, target_loads, path_prefix + (1,)):
            results.append((r, p, PyCanonExpr("binop", (op, l, nr))))
    elif e.kind == "cmp":
        op, l, r_e = e.args
        for r, p, nl in _all_one_step_rewrites(l, allowed, target_loads, path_prefix + (0,)):
            results.append((r, p, PyCanonExpr("cmp", (op, nl, r_e))))
        for r, p, nr in _all_one_step_rewrites(r_e, allowed, target_loads, path_prefix + (1,)):
            results.append((r, p, PyCanonExpr("cmp", (op, l, nr))))
    elif e.kind == "logic":
        op, l, r_e = e.args
        for r, p, nl in _all_one_step_rewrites(l, allowed, target_loads, path_prefix + (0,)):
            results.append((r, p, PyCanonExpr("logic", (op, nl, r_e))))
        for r, p, nr in _all_one_step_rewrites(r_e, allowed, target_loads, path_prefix + (1,)):
            results.append((r, p, PyCanonExpr("logic", (op, l, nr))))
    elif e.kind == "mask":
        c, t, f = e.args
        for r, p, nc in _all_one_step_rewrites(c, allowed, target_loads, path_prefix + (0,)):
            results.append((r, p, PyCanonExpr("mask", (nc, t, f))))
        for r, p, nt in _all_one_step_rewrites(t, allowed, target_loads, path_prefix + (1,)):
            results.append((r, p, PyCanonExpr("mask", (c, nt, f))))
        for r, p, nf in _all_one_step_rewrites(f, allowed, target_loads, path_prefix + (2,)):
            results.append((r, p, PyCanonExpr("mask", (c, t, nf))))
    return results


def _collect_loads(e: PyCanonExpr, out: Dict[str, List[PyAddrExpr]]) -> None:
    if e.kind == "load":
        tn, addr = e.args
        lst = out.setdefault(tn, [])
        if addr not in lst:
            lst.append(addr)
        return
    for a in e.args:
        if isinstance(a, PyCanonExpr):
            _collect_loads(a, out)
        elif isinstance(a, tuple):
            for x in a:
                if isinstance(x, PyCanonExpr):
                    _collect_loads(x, out)
                elif isinstance(x, tuple):
                    for y in x:
                        if isinstance(y, PyCanonExpr):
                            _collect_loads(y, out)


def _expr_size(e: PyCanonExpr) -> int:
    s = 1
    for a in e.args:
        if isinstance(a, PyCanonExpr):
            s += _expr_size(a)
    return s


class _ProofProducingEGraph:
    """Proof-producing equality saturation engine with Nieuwenhuis-Oliveras
    explanation tracking + bidirectional frontier search.

    Guarantees that whenever `ref_expr` and `cand_expr` are merged into the same
    equivalence class via permitted rules, `extract_steps()` returns a concrete,
    valid `List[PyRewriteStep]` that Lean's `checkRewriteChain` verifies.
    """

    def __init__(self, allowed_rules: Set[str], max_nodes: int = 1200) -> None:
        self.allowed = set(allowed_rules)
        self.max_nodes = max_nodes
        self.parent: Dict[PyCanonExpr, PyCanonExpr] = {}
        # Directed proof graph: adj[u] = list of (v, rule, path) where Lean accepts u --(rule, path)--> v
        self.adj: Dict[PyCanonExpr, List[Tuple[PyCanonExpr, str, Tuple[int, ...]]]] = {}
        self.rev_adj: Dict[PyCanonExpr, List[Tuple[PyCanonExpr, str, Tuple[int, ...]]]] = {}
        self.classes: Dict[PyCanonExpr, Set[PyCanonExpr]] = {}

    def _add(self, e: PyCanonExpr) -> None:
        if e not in self.parent:
            self.parent[e] = e
            self.adj[e] = []
            self.rev_adj[e] = []
            self.classes[e] = {e}

    def find(self, e: PyCanonExpr) -> PyCanonExpr:
        self._add(e)
        root = e
        while self.parent[root] != root:
            root = self.parent[root]
        cur = e
        while self.parent[cur] != root:
            nxt = self.parent[cur]
            self.parent[cur] = root
            cur = nxt
        return root

    def add_edge(self, src: PyCanonExpr, dst: PyCanonExpr, rule: str, path: Tuple[int, ...]) -> bool:
        if src == dst or rule not in self.allowed:
            return False
        if len(self.parent) >= self.max_nodes and (src not in self.parent or dst not in self.parent):
            return False
        self._add(src)
        self._add(dst)
        self.adj[src].append((dst, rule, path))
        self.rev_adj[dst].append((src, rule, path))
        inv = _INVERSE_RULE.get(rule)
        if inv is not None and inv in self.allowed:
            self.adj[dst].append((src, inv, path))
            self.rev_adj[src].append((dst, inv, path))
        r1, r2 = self.find(src), self.find(dst)
        if r1 != r2:
            if len(self.classes[r1]) < len(self.classes[r2]):
                r1, r2 = r2, r1
            self.parent[r2] = r1
            self.classes[r1] |= self.classes[r2]
            del self.classes[r2]
            return True
        return False

    def saturate_and_prove(
        self,
        src: PyCanonExpr,
        dst: PyCanonExpr,
        max_iters: int = 6,
    ) -> Optional[List[PyRewriteStep]]:
        if src == dst:
            return []

        self._add(src)
        self._add(dst)

        # Collect all load addresses from both expressions for `addrRewrite`
        all_loads: Dict[str, List[PyAddrExpr]] = {}
        _collect_loads(src, all_loads)
        _collect_loads(dst, all_loads)

        max_expr_sz = max(_expr_size(src), _expr_size(dst)) * 2 + 12

        # Fast-path direct single-rule check (e.g. normCast / addrRewrite / contractSym / root rule)
        for r, p, nxt in _all_one_step_rewrites(src, self.allowed, all_loads):
            if nxt == dst:
                return [PyRewriteStep(r, p, dst)]

        # Saturate both forward from `src` and backward/invertible from `dst`
        frontier: List[PyCanonExpr] = [src, dst]
        expanded: Set[PyCanonExpr] = set()

        for _ in range(max_iters):
            next_frontier: List[PyCanonExpr] = []
            for expr in frontier:
                if expr in expanded:
                    continue
                expanded.add(expr)
                for r, p, nxt in _all_one_step_rewrites(expr, self.allowed, all_loads):
                    if _expr_size(nxt) > max_expr_sz:
                        continue
                    is_new = nxt not in self.parent
                    self.add_edge(expr, nxt, r, p)
                    if is_new and len(self.parent) < self.max_nodes:
                        next_frontier.append(nxt)
                # Check if a directed path src -> ... -> dst now exists
                if self.find(src) == self.find(dst):
                    path_steps = self._extract_directed_path(src, dst)
                    if path_steps is not None:
                        return path_steps
            if not next_frontier or len(self.parent) >= self.max_nodes:
                break
            # Prefer smaller expressions first for faster algebraic convergence
            next_frontier.sort(key=_expr_size)
            frontier = next_frontier[:256]

        if self.find(src) == self.find(dst):
            return self._extract_directed_path(src, dst)
        return None

    def _extract_directed_path(
        self, src: PyCanonExpr, dst: PyCanonExpr
    ) -> Optional[List[PyRewriteStep]]:
        """Shortest-path BFS over directed Lean-valid edges `src ->* dst`."""
        if src == dst:
            return []
        visited: Set[PyCanonExpr] = {src}
        prev: Dict[PyCanonExpr, Tuple[PyCanonExpr, str, Tuple[int, ...]]] = {}
        q: deque[PyCanonExpr] = deque([src])
        while q:
            cur = q.popleft()
            for nxt, rule, path in self.adj.get(cur, ()):
                if nxt in visited:
                    continue
                visited.add(nxt)
                prev[nxt] = (cur, rule, path)
                if nxt == dst:
                    steps: List[PyRewriteStep] = []
                    node = dst
                    while node != src:
                        par, r, p = prev[node]
                        steps.append(PyRewriteStep(r, p, node))
                        node = par
                    steps.reverse()
                    return steps
                q.append(nxt)
        return None


# ---------------------------------------------------------------------------
# 5. Counterexample Falsification Engine (Distinguishes DISPROVED vs UNKNOWN)
# ---------------------------------------------------------------------------

def _check_signatures(ref: _NormalizedProgram, cand: _NormalizedProgram) -> Optional[CounterexampleWitness]:
    if ref.domain != cand.domain:
        return CounterexampleWitness(
            kind="signature_mismatch",
            detail=f"Program domain mismatch: reference is {ref.domain!r}, candidate is {cand.domain!r}",
        )
    r_in = [(p.name, p.dtype, [str(s) for s in p.shape]) for p in ref.prog.inputs]
    c_in = [(p.name, p.dtype, [str(s) for s in p.shape]) for p in cand.prog.inputs]
    if r_in != c_in:
        return CounterexampleWitness(
            kind="signature_mismatch",
            detail=f"Input signature mismatch: reference={r_in} vs candidate={c_in}",
        )
    r_out = [(p.name, p.dtype, [str(s) for s in p.shape]) for p in ref.prog.outputs]
    c_out = [(p.name, p.dtype, [str(s) for s in p.shape]) for p in cand.prog.outputs]
    if r_out != c_out:
        return CounterexampleWitness(
            kind="signature_mismatch",
            detail=f"Output signature mismatch: reference={r_out} vs candidate={c_out}",
        )
    if ref.domain == "alg":
        r_st = [(p.name, p.dtype, [str(s) for s in p.shape]) for p in ref.prog.states]
        c_st = [(p.name, p.dtype, [str(s) for s in p.shape]) for p in cand.prog.states]
        if r_st != c_st:
            return CounterexampleWitness(
                kind="signature_mismatch",
                detail=f"State signature mismatch: reference={r_st} vs candidate={c_st}",
            )
    return None


def _make_sample_dims(prog: ast.BeanProgram) -> Dict[str, int]:
    dims: Dict[str, int] = {}
    for idx, d in enumerate(sorted(_collect_dim_syms(prog))):
        # Small prime-ish distinct dims so transpose/index swaps are immediately caught!
        dims[d] = 3 + (idx % 3)
    return dims


def _prod(xs: Sequence[int]) -> int:
    p = 1
    for x in xs:
        p *= x
    return p


def _find_counterexample(
    ref: _NormalizedProgram,
    cand: _NormalizedProgram,
    model: ArithmeticModel,
    assumptions: EquivalenceAssumptions,
    *,
    num_trials: int = 8,
) -> Optional[CounterexampleWitness]:
    """Run deterministic adversarial + boundary + seeded inputs through `interpret_bean_safe`
    to exhibit a concrete counterexample when programs disagree."""
    if ref.domain != "ml":
        return None
    dims = _make_sample_dims(ref.prog)

    def _shape_sizes(p: ast.Param) -> List[int]:
        return [int(s) if isinstance(s, int) or str(s).isdigit() else dims[str(s)] for s in p.shape]

    rng = random.Random(20260417)
    trial_generators: List[Tuple[str, Any]] = [
        ("distinct_positive", lambda i, n: 0.75 + 0.37 * ((i % 11) + 1) + 0.13 * ((i // 3) % 7)),
        ("signed_mixed", lambda i, n: ((-1.0) ** i) * (0.5 + 0.41 * ((i % 9) + 1))),
        ("near_zero_and_ones", lambda i, n: [0.0, 1.0, -1.0, 0.5, 2.0, -0.25, 3.0][i % 7]),
        ("ieee_nonassoc_stress_1", lambda i, n, p_idx=0: [1e20, -1e20, 1.0][(p_idx + i) % 3]),
        ("ieee_nonassoc_stress_2", lambda i, n, p_idx=0: [1.0, 1e20, -1e20][(p_idx + i) % 3]),
    ]
    for t in range(num_trials - len(trial_generators)):
        seed_offset = t
        trial_generators.append(
            (f"seeded_{seed_offset}", lambda i, n, _r=random.Random(1000 + seed_offset): _r.uniform(-3.0, 3.0))
        )

    tol = 0.0 if model == ArithmeticModel.BITWISE_IEEE else (1e-12 if model == ArithmeticModel.IEEE_FINITE else 1e-6)

    for trial_name, gen in trial_generators:
        if trial_name.startswith("ieee_nonassoc_stress") and model in (ArithmeticModel.REAL_ALGEBRAIC, ArithmeticModel.FP_REFINEMENT):
            # In real arithmetic, (1e20 + -1e20) + 1.0 == 1e20 + (-1e20 + 1.0) == 1.0 exactly!
            continue
        inputs: Dict[str, Any] = {}
        for p_idx, p in enumerate(ref.prog.inputs):
            sh = _shape_sizes(p)
            if not sh:
                val = gen(p_idx, 1) if not trial_name.startswith("ieee_nonassoc_stress") else gen(0, 1, p_idx)
                inputs[p.name] = int(round(abs(val) + 1)) if p.dtype in ("i32", "u32", "u64") else float(val)
            else:
                n = _prod(sh)
                if p.dtype in ("i32", "u32", "u64"):
                    inputs[p.name] = [int(i % 5) for i in range(n)]
                else:
                    if trial_name.startswith("ieee_nonassoc_stress"):
                        inputs[p.name] = [float(gen(i, n, p_idx)) for i in range(n)]
                    else:
                        inputs[p.name] = [float(gen(i + 17 * p_idx, n)) for i in range(n)]

        try:
            r_out = interpret_bean_safe(ref.typed, inputs, dims)
            c_out = interpret_bean_safe(cand.typed, inputs, dims)
        except Exception:
            continue

        if r_out.ok != c_out.ok:
            return CounterexampleWitness(
                kind="domain_fault",
                dims=dims,
                inputs={k: (v[:8] if isinstance(v, list) else v) for k, v in inputs.items()},
                ref_outputs={"ok": r_out.ok, "fault": r_out.domain_fault, "detail": r_out.detail},
                cand_outputs={"ok": c_out.ok, "fault": c_out.domain_fault, "detail": c_out.detail},
                detail=(
                    f"Domain behavior mismatch on trial {trial_name!r}: "
                    f"reference ok={r_out.ok} ({r_out.domain_fault}), candidate ok={c_out.ok} ({c_out.domain_fault})"
                ),
            )
        if not r_out.ok:
            continue

        max_diff = 0.0
        for p in ref.prog.outputs:
            rv = r_out.outputs.get(p.name, [])
            cv = c_out.outputs.get(p.name, [])
            if len(rv) != len(cv):
                return CounterexampleWitness(
                    kind="numerical",
                    dims=dims,
                    detail=f"Output length mismatch on {p.name}: {len(rv)} vs {len(cv)}",
                )
            for a, b in zip(rv, cv):
                diff = abs(float(a) - float(b))
                scale = max(1.0, abs(float(a)), abs(float(b)))
                if diff > max_diff:
                    max_diff = diff
                if model == ArithmeticModel.BITWISE_IEEE:
                    if float(a) != float(b) or math.copysign(1.0, float(a)) != math.copysign(1.0, float(b)):
                        kind = "ieee_nonassoc" if trial_name.startswith("ieee_nonassoc_stress") else "numerical"
                        return CounterexampleWitness(
                            kind=kind,
                            dims=dims,
                            inputs={k: (v[:8] if isinstance(v, list) else v) for k, v in inputs.items()},
                            ref_outputs={p.name: rv[:8]},
                            cand_outputs={p.name: cv[:8]},
                            max_abs_diff=diff,
                            detail=f"Bitwise mismatch on {p.name} ({trial_name}): ref={a!r} vs cand={b!r}",
                        )
                else:
                    if diff > tol * scale:
                        kind = "ieee_nonassoc" if trial_name.startswith("ieee_nonassoc_stress") else "numerical"
                        return CounterexampleWitness(
                            kind=kind,
                            dims=dims,
                            inputs={k: (v[:8] if isinstance(v, list) else v) for k, v in inputs.items()},
                            ref_outputs={p.name: rv[:8]},
                            cand_outputs={p.name: cv[:8]},
                            max_abs_diff=diff,
                            detail=f"Numerical counterexample on {p.name} ({trial_name}): max_abs_diff={diff:.6g} (ref={a!r}, cand={b!r})",
                        )
    return None


# ---------------------------------------------------------------------------
# 6. ML Hop Witness Construction & Lean 4 Certificate Generation / Checking
# ---------------------------------------------------------------------------

def _detect_reduction_transform(
    ref_sum: _PyMLSummary,
    cand_sum: _PyMLSummary,
    model: ArithmeticModel,
    assumptions: EquivalenceAssumptions,
) -> Optional[Dict[str, Any]]:
    # Reduction reassociation/pullout/split has unbounded IEEE-754 cancellation error -> REAL_ALGEBRAIC ONLY!
    if model != ArithmeticModel.REAL_ALGEBRAIC or not assumptions.no_nan_or_inf:
        return None
    # Case 1: contract(A[i,:], B[j,:]) -> tile_fold k in 0..K using Sum { A[i,k] * B[j,k] }
    if ref_sum.contracts and not cand_sum.contracts and cand_sum.folds:
        rc = ref_sum.contracts[0]
        lhs_t, _, rhs_t, _, k_dim = rc
        for m_lean, bd, exprs in cand_sum.folds:
            if m_lean == "MonoidKind.sum" and bd == k_dim:
                for ex in exprs:
                    if (
                        ex.kind == "binop"
                        and ex.args[0] == "BinOp.mul"
                        and ex.args[1].kind == "load"
                        and ex.args[2].kind == "load"
                    ):
                        t1, t2 = ex.args[1].args[0], ex.args[2].args[0]
                        if (t1 == lhs_t and t2 == rhs_t) or (t1 == rhs_t and t2 == lhs_t):
                            return {
                                "kind": "contractToSumFold",
                                "lhsTensor": lhs_t,
                                "rhsTensor": rhs_t,
                                "kDim": k_dim,
                            }
    # Case 2: tile_fold Sum { A[i,k] * B[j,k] } -> contract(A[i,:], B[j,:])
    if cand_sum.contracts and not ref_sum.contracts and ref_sum.folds:
        cc = cand_sum.contracts[0]
        lhs_t, _, rhs_t, _, k_dim = cc
        for m_lean, bd, exprs in ref_sum.folds:
            if m_lean == "MonoidKind.sum" and bd == k_dim:
                for ex in exprs:
                    if (
                        ex.kind == "binop"
                        and ex.args[0] == "BinOp.mul"
                        and ex.args[1].kind == "load"
                        and ex.args[2].kind == "load"
                    ):
                        t1, t2 = ex.args[1].args[0], ex.args[2].args[0]
                        if (t1 == lhs_t and t2 == rhs_t) or (t1 == rhs_t and t2 == lhs_t):
                            return {
                                "kind": "sumFoldToContract",
                                "lhsTensor": lhs_t,
                                "rhsTensor": rhs_t,
                                "kDim": k_dim,
                            }
    # Case 3: Sum scalar pullout: c * sum_k(x_k) <-> sum_k(c * x_k)
    if len(ref_sum.folds) == 1 and len(cand_sum.folds) == 1 and len(ref_sum.stores) == 1 and len(cand_sum.stores) == 1:
        rm, rbd, rexprs = ref_sum.folds[0]
        cm, cbd, cexprs = cand_sum.folds[0]
        if rm == "MonoidKind.sum" and cm == "MonoidKind.sum" and rbd == cbd and len(rexprs) == 1 and len(cexprs) == 1:
            rs_expr = ref_sum.stores[0][3]
            cs_expr = cand_sum.stores[0][3]
            rf_body = rexprs[0]
            cf_body = cexprs[0]
            # Pattern A: ref stores `c * foldState`, cand folds `c * body` and stores `foldState`
            if (
                rs_expr.kind == "binop"
                and rs_expr.args[0] == "BinOp.mul"
                and cs_expr.kind == "foldState"
                and cf_body.kind == "binop"
                and cf_body.args[0] == "BinOp.mul"
            ):
                fs_ref = rs_expr.args[2] if rs_expr.args[2].kind == "foldState" else rs_expr.args[1]
                c_ref = rs_expr.args[1] if rs_expr.args[2].kind == "foldState" else rs_expr.args[2]
                if fs_ref.kind == "foldState" and (
                    (cf_body.args[1] == c_ref and cf_body.args[2] == rf_body)
                    or (cf_body.args[2] == c_ref and cf_body.args[1] == rf_body)
                ):
                    return {"kind": "sumScalePullout", "kDim": rbd}
            # Pattern B: symmetric (ref folds `c * body`, cand stores `c * foldState`)
            if (
                cs_expr.kind == "binop"
                and cs_expr.args[0] == "BinOp.mul"
                and rs_expr.kind == "foldState"
                and rf_body.kind == "binop"
                and rf_body.args[0] == "BinOp.mul"
            ):
                fs_cnd = cs_expr.args[2] if cs_expr.args[2].kind == "foldState" else cs_expr.args[1]
                c_cnd = cs_expr.args[1] if cs_expr.args[2].kind == "foldState" else cs_expr.args[2]
                if fs_cnd.kind == "foldState" and (
                    (rf_body.args[1] == c_cnd and rf_body.args[2] == cf_body)
                    or (rf_body.args[2] == c_cnd and rf_body.args[1] == cf_body)
                ):
                    return {"kind": "sumScalePullout", "kDim": rbd}
    # Case 4: Sum split/fuse: sum_k (a_k + b_k) <-> (sum_k a_k) + (sum_k b_k)
    if (
        len(ref_sum.folds) == 1
        and len(cand_sum.folds) == 2
        and len(ref_sum.stores) == 1
        and len(cand_sum.stores) == 1
    ):
        rm, rbd, rexprs = ref_sum.folds[0]
        cm0, cbd0, cexprs0 = cand_sum.folds[0]
        cm1, cbd1, cexprs1 = cand_sum.folds[1]
        if (
            rm == cm0 == cm1 == "MonoidKind.sum"
            and rbd == cbd0 == cbd1
            and len(rexprs) == 1
            and len(cexprs0) == 1
            and len(cexprs1) == 1
            and rexprs[0].kind == "binop"
            and rexprs[0].args[0] == "BinOp.add"
            and cand_sum.stores[0][3].kind == "binop"
            and cand_sum.stores[0][3].args[0] == "BinOp.add"
        ):
            a_k, b_k = rexprs[0].args[1], rexprs[0].args[2]
            if (a_k == cexprs0[0] and b_k == cexprs1[0]) or (a_k == cexprs1[0] and b_k == cexprs0[0]):
                return {"kind": "sumSplitFuse", "kDim": rbd}
    if (
        len(cand_sum.folds) == 1
        and len(ref_sum.folds) == 2
        and len(ref_sum.stores) == 1
        and len(cand_sum.stores) == 1
    ):
        cm, cbd, cexprs = cand_sum.folds[0]
        rm0, rbd0, rexprs0 = ref_sum.folds[0]
        rm1, rbd1, rexprs1 = ref_sum.folds[1]
        if (
            cm == rm0 == rm1 == "MonoidKind.sum"
            and cbd == rbd0 == rbd1
            and len(cexprs) == 1
            and len(rexprs0) == 1
            and len(rexprs1) == 1
            and cexprs[0].kind == "binop"
            and cexprs[0].args[0] == "BinOp.add"
            and ref_sum.stores[0][3].kind == "binop"
            and ref_sum.stores[0][3].args[0] == "BinOp.add"
        ):
            a_k, b_k = cexprs[0].args[1], cexprs[0].args[2]
            if (a_k == rexprs0[0] and b_k == rexprs1[0]) or (a_k == rexprs1[0] and b_k == rexprs0[0]):
                return {"kind": "sumSplitFuse", "kDim": cbd}
    return None


def _red_transform_to_lean(rt: Optional[Mapping[str, Any]]) -> str:
    if rt is None:
        return "none"
    k = rt["kind"]
    if k == "contractToSumFold":
        return f"(some (ReductionTransformKind.contractToSumFold {_lean_str(rt['lhsTensor'])} {_lean_str(rt['rhsTensor'])} {_lean_str(rt['kDim'])}))"
    if k == "sumFoldToContract":
        return f"(some (ReductionTransformKind.sumFoldToContract {_lean_str(rt['lhsTensor'])} {_lean_str(rt['rhsTensor'])} {_lean_str(rt['kDim'])}))"
    if k == "sumScalePullout":
        return f"(some (ReductionTransformKind.sumScalePullout {_lean_str(rt['kDim'])}))"
    if k == "sumSplitFuse":
        return f"(some (ReductionTransformKind.sumSplitFuse {_lean_str(rt['kDim'])}))"
    raise ValueError(f"Unknown ReductionTransformKind: {k!r}")


def _cute_modes_to_lean(modes: Optional[Sequence[Sequence[int]]]) -> str:
    if modes is None:
        return "none"
    return f"(some {_lean_list([f'({int(s)}, {int(t)})' for s, t in modes])})"


def _hop_dict_to_lean(hop: Mapping[str, Any]) -> str:
    mech = ProofMechanism(str(hop["mechanism"])).to_lean()
    sp_lean: List[str] = []
    for sp in hop.get("store_proofs", []):
        ra = PyAddrExpr.from_dict(sp["ref_addr"]).to_lean()
        ca = PyAddrExpr.from_dict(sp["cand_addr"]).to_lean()
        re_ = PyCanonExpr.from_dict(sp["ref_expr"]).to_lean()
        ce_ = PyCanonExpr.from_dict(sp["cand_expr"]).to_lean()
        steps = _lean_list([PyRewriteStep.from_dict(st).to_lean() for st in sp["steps"]])
        sp_lean.append(
            f"{{ tensorName := {_lean_str(sp['tensor_name'])}, "
            f"isAtomic := {'true' if sp['is_atomic'] else 'false'}, "
            f"refAddr := {ra}, candAddr := {ca}, refExpr := {re_}, candExpr := {ce_}, steps := {steps} }}"
        )
    fp_lean: List[str] = []
    for fp in hop.get("fold_proofs", []):
        rex = _lean_list([PyCanonExpr.from_dict(x).to_lean() for x in fp["ref_exprs"]])
        cex = _lean_list([PyCanonExpr.from_dict(x).to_lean() for x in fp["cand_exprs"]])
        chs = _lean_list([
            _lean_list([PyRewriteStep.from_dict(st).to_lean() for st in ch])
            for ch in fp["step_chains"]
        ])
        fp_lean.append(
            f"{{ monoid := {fp['monoid']}, bound := {_lean_str(fp['bound'])}, "
            f"refExprs := {rex}, candExprs := {cex}, stepChains := {chs} }}"
        )
    rt = _red_transform_to_lean(hop.get("red_transform"))
    cl_r = _cute_modes_to_lean(hop.get("cute_layout_ref"))
    cl_c = _cute_modes_to_lean(hop.get("cute_layout_cand"))
    return (
        f"{{ mechanism := {mech}, storeProofs := {_lean_list(sp_lean)}, "
        f"foldProofs := {_lean_list(fp_lean)}, redTransform := {rt}, "
        f"cuteLayoutRef := {cl_r}, cuteLayoutCnd := {cl_c} }}"
    )


def _build_chain_lean(hops: Sequence[Mapping[str, Any]], mid_lean_srcs: Sequence[str]) -> str:
    if len(hops) != len(mid_lean_srcs) + 1:
        raise ValueError("Invalid hop chain: len(hops) must equal len(mid_lean_srcs) + 1")
    cur = f"(MLHopChain.last {_hop_dict_to_lean(hops[-1])})"
    for i in range(len(hops) - 2, -1, -1):
        cur = f"(MLHopChain.step {_hop_dict_to_lean(hops[i])} ({mid_lean_srcs[i]}) {cur})"
    return cur


def _compute_hop_ulp_cost(hop: Mapping[str, Any]) -> int:
    total = 0
    for sp in hop.get("store_proofs", []):
        for st in sp.get("steps", []):
            total += _RULE_ULP_COST.get(str(st["rule"]), 4)
    for fp in hop.get("fold_proofs", []):
        for ch in fp.get("step_chains", []):
            for st in ch:
                total += _RULE_ULP_COST.get(str(st["rule"]), 4)
    if hop.get("red_transform") is not None:
        total += 4
    return total


def _has_dup_par_bounds(stmts: Sequence[ast.Stmt], seen: Set[str]) -> bool:
    for st in stmts:
        if isinstance(st, ast.ParStmt):
            bd = str(st.bound)
            if bd in seen:
                return True
            if _has_dup_par_bounds(st.body, seen | {bd}):
                return True
        elif isinstance(st, ast.LetStmt) and isinstance(st.rhs, ast.TileFoldExpr):
            bd = str(st.rhs.bound)
            if bd in seen:
                return True
            if _has_dup_par_bounds(st.rhs.body_stmts, seen | {bd}):
                return True
    return False


def _discover_ml_hop(
    ref: _NormalizedProgram,
    cand: _NormalizedProgram,
    model: ArithmeticModel,
    assumptions: EquivalenceAssumptions,
    *,
    max_egraph_iters: int = 6,
) -> Tuple[Optional[Dict[str, Any]], Optional[ProofMechanism], List[str]]:
    """Untrusted proof discovery for a single ML hop (`ref -> cand`)."""
    diags: List[str] = []
    if _has_dup_par_bounds(ref.prog.body, set()) or _has_dup_par_bounds(cand.prog.body, set()):
        diags.append(
            "Nested parallel/fold loops reuse the same dimension symbol; "
            "dim-keyed summary extraction is fail-closed to prevent coordinate aliasing"
        )
        return None, None, diags
    ref_sum = _extract_py_ml_summary(ref.prog)
    cand_sum = _extract_py_ml_summary(cand.prog)
    allowed = _permitted_rules(model, assumptions)

    cute_ref = assumptions.cute_layout_ref or ref.cute_layout_modes
    cute_cnd = assumptions.cute_layout_cand or cand.cute_layout_modes
    has_cute = cute_ref is not None and cute_cnd is not None

    # Check reduction transformation first when store expressions differ in contract/fold structure
    red_t = _detect_reduction_transform(ref_sum, cand_sum, model, assumptions)
    if red_t is not None:
        # Ensure all store targets and addresses match
        if len(ref_sum.stores) == len(cand_sum.stores) and all(
            rs[0] == cs[0] and rs[1] == cs[1] and _addr_opt_eq(rs[2], cs[2])
            for rs, cs in zip(ref_sum.stores, cand_sum.stores)
        ):
            hop = {
                "mechanism": ProofMechanism.REDUCTION_TRANSFORM.value,
                "store_proofs": [],
                "fold_proofs": [],
                "red_transform": red_t,
                "cute_layout_ref": [list(p) for p in cute_ref] if has_cute else None,
                "cute_layout_cand": [list(p) for p in cute_cnd] if has_cute else None,
            }
            return hop, ProofMechanism.REDUCTION_TRANSFORM, [f"Discovered reduction transform: {red_t['kind']}"]

    if len(ref_sum.stores) != len(cand_sum.stores):
        diags.append(f"Store count mismatch: ref={len(ref_sum.stores)} vs cand={len(cand_sum.stores)}")
        return None, None, diags
    if len(ref_sum.folds) != len(cand_sum.folds):
        diags.append(f"Fold count mismatch: ref={len(ref_sum.folds)} vs cand={len(cand_sum.folds)}")
        return None, None, diags

    store_proofs: List[Dict[str, Any]] = []
    used_cand_stores: Set[int] = set()
    any_rewrite = False
    any_multi_step = False
    any_addr_diff = False

    for r_tn, r_at, r_addr, r_expr in ref_sum.stores:
        matched = False
        for c_idx, (c_tn, c_at, c_addr, c_expr) in enumerate(cand_sum.stores):
            if c_idx in used_cand_stores:
                continue
            if r_tn != c_tn or r_at != c_at:
                continue
            if not _addr_opt_eq(r_addr, c_addr):
                continue
            if r_addr != c_addr:
                any_addr_diff = True
            eg = _ProofProducingEGraph(allowed_rules=allowed)
            steps = eg.saturate_and_prove(r_expr, c_expr, max_iters=max_egraph_iters)
            if steps is not None:
                if steps:
                    any_rewrite = True
                if len(steps) > 1:
                    any_multi_step = True
                if any(st.rule == "addrRewrite" for st in steps):
                    any_addr_diff = True
                store_proofs.append({
                    "tensor_name": r_tn,
                    "is_atomic": r_at,
                    "ref_addr": r_addr.to_dict(),
                    "cand_addr": c_addr.to_dict(),
                    "ref_expr": r_expr.to_dict(),
                    "cand_expr": c_expr.to_dict(),
                    "steps": [st.to_dict() for st in steps],
                })
                used_cand_stores.add(c_idx)
                matched = True
                break
        if not matched:
            diags.append(f"Could not prove store equivalence for tensor {r_tn!r} under {model.value}")
            return None, None, diags

    fold_proofs: List[Dict[str, Any]] = []
    used_cand_folds: Set[int] = set()
    for r_mon, r_bd, r_exprs in ref_sum.folds:
        matched = False
        for c_idx, (c_mon, c_bd, c_exprs) in enumerate(cand_sum.folds):
            if c_idx in used_cand_folds:
                continue
            if r_mon != c_mon or r_bd != c_bd or len(r_exprs) != len(c_exprs):
                continue
            chains: List[List[Dict[str, Any]]] = []
            ok_all = True
            for re_, ce_ in zip(r_exprs, c_exprs):
                eg = _ProofProducingEGraph(allowed_rules=allowed)
                sts = eg.saturate_and_prove(re_, ce_, max_iters=max_egraph_iters)
                if sts is None:
                    ok_all = False
                    break
                if sts:
                    any_rewrite = True
                if len(sts) > 1:
                    any_multi_step = True
                chains.append([st.to_dict() for st in sts])
            if ok_all:
                fold_proofs.append({
                    "monoid": r_mon,
                    "bound": r_bd,
                    "ref_exprs": [x.to_dict() for x in r_exprs],
                    "cand_exprs": [x.to_dict() for x in c_exprs],
                    "step_chains": chains,
                })
                used_cand_folds.add(c_idx)
                matched = True
                break
        if not matched:
            diags.append(f"Could not prove tile_fold equivalence for bound {r_bd!r} ({r_mon})")
            return None, None, diags

    # Classify the proof mechanism accurately
    if has_cute or any_addr_diff:
        mech = ProofMechanism.LAYOUT_TRANSFORM
    elif ref.source_kind in ("megagraph", "cbean") or cand.source_kind in ("megagraph", "cbean"):
        mech = ProofMechanism.FUSION_DECOMPOSITION
    elif any_multi_step:
        mech = ProofMechanism.EQUALITY_SATURATION
    elif any_rewrite:
        mech = ProofMechanism.REWRITE_SEQUENCE
    elif ref.lean_src == cand.lean_src:
        mech = ProofMechanism.CANONICAL_IDENTITY
    else:
        mech = ProofMechanism.ALPHA_SCHEDULE

    hop = {
        "mechanism": mech.value,
        "store_proofs": store_proofs,
        "fold_proofs": fold_proofs,
        "red_transform": None,
        "cute_layout_ref": [list(p) for p in cute_ref] if has_cute else None,
        "cute_layout_cand": [list(p) for p in cute_cnd] if has_cute else None,
    }
    return hop, mech, diags


def _render_ml_equiv_lean(
    model: ArithmeticModel,
    relation: RelationKind,
    assumptions: EquivalenceAssumptions,
    ref_lean_src: str,
    cand_lean_src: str,
    hops: Sequence[Mapping[str, Any]],
    mid_lean_srcs: Sequence[str],
    theorem_name: str = "bean_equiv_cert_sound",
) -> str:
    chain_lean = _build_chain_lean(hops, mid_lean_srcs)
    return "\n".join([
        "import Bean.Verified.EquivCert",
        "open Bean.Verified",
        "open Bean.Verified.EquivCert",
        "",
        f"def equivRefSrc : SrcMLProg := {ref_lean_src}",
        f"def equivCandSrc : SrcMLProg := {cand_lean_src}",
        f"def equivCert : MLEquivCertificate := {{",
        f"  model := {model.to_lean()},",
        f"  relation := {relation.to_lean()},",
        f"  assumptions := {assumptions.to_lean()},",
        f"  refSrc := equivRefSrc,",
        f"  candSrc := equivCandSrc,",
        f"  chain := {chain_lean}",
        "}",
        "",
        "theorem equivCert_valid : validateMLEquivCert equivCert = true := by decide",
        "",
        f"def {theorem_name} :=",
        "  validateMLEquivCert_sound equivCert equivCert_valid",
        "",
        f"#print axioms {theorem_name}",
        "",
    ])


def _render_alg_equiv_lean(
    model: ArithmeticModel,
    relation: RelationKind,
    assumptions: EquivalenceAssumptions,
    ref_lean_src: str,
    cand_lean_src: str,
    theorem_name: str = "bean_alg_equiv_cert_sound",
) -> str:
    return "\n".join([
        "import Bean.Verified.EquivCert",
        "open Bean.Verified",
        "open Bean.Verified.EquivCert",
        "",
        f"def equivRefAlg : SrcAlgProg := {ref_lean_src}",
        f"def equivCandAlg : SrcAlgProg := {cand_lean_src}",
        f"def equivAlgCert : AlgEquivCertificate := {{",
        f"  model := {model.to_lean()},",
        f"  relation := {relation.to_lean()},",
        f"  assumptions := {assumptions.to_lean()},",
        f"  refSrc := equivRefAlg,",
        f"  candSrc := equivCandAlg",
        "}",
        "",
        "theorem equivAlgCert_valid : validateAlgEquivCert equivAlgCert = true := by decide",
        "",
        f"def {theorem_name} :=",
        "  validateAlgEquivCert_sound equivAlgCert equivAlgCert_valid",
        "",
        f"#print axioms {theorem_name}",
        "",
    ])


# ---------------------------------------------------------------------------
# 7. Public APIs: `prove_equivalence`, `verify_equivalence_certificate`,
#                 `compose_equivalence_certificates`
# ---------------------------------------------------------------------------

def prove_equivalence(
    reference: ProgramInput,
    candidate: ProgramInput,
    arithmetic_model: Union[ArithmeticModel, str] = ArithmeticModel.REAL_ALGEBRAIC,
    assumptions: Optional[EquivalenceAssumptions] = None,
    *,
    lean_dir: Optional[Union[str, Path]] = None,
    timeout_s: int = 90,
    max_egraph_iters: int = 6,
    check_counterexamples: bool = True,
) -> EquivalenceResult:
    """Attempt to discover and Lean-4-certify semantic equivalence between two Bean programs.

    Separates untrusted proof discovery from deterministic Lean 4 proof checking.
    Never infers equivalence from compilation, signature matching, structural safety,
    or empirical sampling alone.
    """
    model = _coerce_arithmetic_model(arithmetic_model)
    eff_assumptions = assumptions if assumptions is not None else _default_assumptions_for_model(model)
    relation = _relation_for_model(model)

    try:
        ref_norm = _normalize_input(reference)
        cand_norm = _normalize_input(candidate)
    except (ast.BeanCompileError, BeanTypeError, ValueError, SyntaxError) as exc:
        return EquivalenceResult(
            status=EquivalenceStatus.UNSUPPORTED,
            verified=False,
            arithmetic_model=model,
            relation_kind=relation,
            error=f"Failed to parse or typecheck input program: {exc}",
        )

    if ref_norm.unsupported_reason or cand_norm.unsupported_reason:
        reasons = [r for r in (ref_norm.unsupported_reason, cand_norm.unsupported_reason) if r]
        return EquivalenceResult(
            status=EquivalenceStatus.UNSUPPORTED,
            verified=False,
            arithmetic_model=model,
            relation_kind=relation,
            error="; ".join(reasons),
            diagnostics=reasons,
        )

    sig_ce = _check_signatures(ref_norm, cand_norm)
    if sig_ce is not None:
        return EquivalenceResult(
            status=EquivalenceStatus.DISPROVED,
            verified=False,
            arithmetic_model=model,
            relation_kind=relation,
            counterexample=sig_ce,
            error=sig_ce.detail,
        )

    if not _relation_matches_model(model, relation, eff_assumptions):
        # Assumptions do not permit the requested model (e.g. real_algebraic with no_nan_or_inf=False)
        ce = None
        if check_counterexamples:
            ce = _find_counterexample(ref_norm, cand_norm, model, eff_assumptions)
            if ce is None and not eff_assumptions.no_nan_or_inf and ref_norm.lean_src != cand_norm.lean_src:
                ce = CounterexampleWitness(
                    kind="exceptional_value",
                    detail=(
                        f"Arithmetic model {model.value!r} requires no_nan_or_inf=True "
                        "(exceptional NaN/Inf inputs can violate algebraic identities such as x*0=0 or x-x=0)"
                    ),
                )
        return EquivalenceResult(
            status=EquivalenceStatus.DISPROVED if ce is not None else EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=model,
            relation_kind=relation,
            counterexample=ce,
            error=(
                f"Assumptions {eff_assumptions.to_dict()} do not satisfy required preconditions "
                f"for {model.value!r}"
            ),
        )

    # Stateful / Algorithmic programs (`SrcAlgProg`)
    if ref_norm.domain == "alg":
        theorem_name = "bean_alg_equiv_cert_sound"
        lean_src = _render_alg_equiv_lean(
            model, relation, eff_assumptions, ref_norm.lean_src, cand_norm.lean_src, theorem_name
        )
        ok, axioms, err = _run_lean_certificate(lean_src, theorem_name, timeout_s=timeout_s, lean_dir=lean_dir)
        if not ok:
            return EquivalenceResult(
                status=EquivalenceStatus.UNKNOWN,
                verified=False,
                arithmetic_model=model,
                relation_kind=relation,
                error=f"Lean could not certify stateful algorithmic equivalence: {err}",
                lean_source=lean_src,
            )
        witness = {"kind": "alg_opt_equiv"}
        assump_sha = _sha256_text(_canonical_json(eff_assumptions.to_dict()))
        wit_sha = _sha256_text(_canonical_json(witness))
        cert = EquivalenceCertificate(
            verifier_version=EQUIV_VERIFIER_VERSION,
            compiler_semantics_version=COMPILER_SEMANTICS_VERSION,
            program_domain="alg",
            arithmetic_model=model,
            relation_kind=relation,
            assumptions=eff_assumptions,
            mechanism=ProofMechanism.STATEFUL_ALG,
            reference_sha256=ref_norm.digest,
            candidate_sha256=cand_norm.digest,
            assumptions_sha256=assump_sha,
            proof_witness_sha256=wit_sha,
            certificate_sha256="",
            proof_witness=witness,
            proven_error_ulp=0,
            provenance={"ref_source": ref_norm.source_kind, "cand_source": cand_norm.source_kind},
            lean_theorem=theorem_name,
            lean_axioms=axioms,
        )
        cert.certificate_sha256 = cert.compute_digest()
        return EquivalenceResult(
            status=EquivalenceStatus.PROVED,
            verified=True,
            arithmetic_model=model,
            relation_kind=relation,
            mechanism=ProofMechanism.STATEFUL_ALG,
            certificate=cert,
            axioms=axioms,
            lean_source=lean_src,
        )

    # ML programs (`SrcMLProg`)
    hop, mech, diags = _discover_ml_hop(
        ref_norm, cand_norm, model, eff_assumptions, max_egraph_iters=max_egraph_iters
    )
    if hop is None or mech is None:
        ce = _find_counterexample(ref_norm, cand_norm, model, eff_assumptions) if check_counterexamples else None
        if ce is not None:
            return EquivalenceResult(
                status=EquivalenceStatus.DISPROVED,
                verified=False,
                arithmetic_model=model,
                relation_kind=relation,
                counterexample=ce,
                error=ce.detail,
                diagnostics=diags,
            )
        return EquivalenceResult(
            status=EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=model,
            relation_kind=relation,
            error="Proof search did not establish equivalence and no counterexample was found",
            diagnostics=diags,
        )

    ulp_cost = _compute_hop_ulp_cost(hop)
    if model == ArithmeticModel.FP_REFINEMENT and ulp_cost > eff_assumptions.max_rel_err_ulp:
        return EquivalenceResult(
            status=EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=model,
            relation_kind=relation,
            error=(
                f"Discovered derivation ULP bound ({ulp_cost}) exceeds requested "
                f"max_rel_err_ulp ({eff_assumptions.max_rel_err_ulp})"
            ),
            diagnostics=diags,
        )

    theorem_name = "bean_equiv_cert_sound"
    lean_src = _render_ml_equiv_lean(
        model, relation, eff_assumptions, ref_norm.lean_src, cand_norm.lean_src, [hop], [], theorem_name
    )
    ok, axioms, err = _run_lean_certificate(lean_src, theorem_name, timeout_s=timeout_s, lean_dir=lean_dir)
    if not ok:
        ce = _find_counterexample(ref_norm, cand_norm, model, eff_assumptions) if check_counterexamples else None
        return EquivalenceResult(
            status=EquivalenceStatus.DISPROVED if ce is not None else EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=model,
            relation_kind=relation,
            counterexample=ce,
            error=f"Lean kernel rejected candidate proof: {err}",
            diagnostics=diags,
            lean_source=lean_src,
        )

    witness = {"kind": "ml_hop_chain", "hops": [hop], "mid_lean_srcs": []}
    assump_sha = _sha256_text(_canonical_json(eff_assumptions.to_dict()))
    wit_sha = _sha256_text(_canonical_json(witness))
    cert = EquivalenceCertificate(
        verifier_version=EQUIV_VERIFIER_VERSION,
        compiler_semantics_version=COMPILER_SEMANTICS_VERSION,
        program_domain="ml",
        arithmetic_model=model,
        relation_kind=relation,
        assumptions=eff_assumptions,
        mechanism=mech,
        reference_sha256=ref_norm.digest,
        candidate_sha256=cand_norm.digest,
        assumptions_sha256=assump_sha,
        proof_witness_sha256=wit_sha,
        certificate_sha256="",
        proof_witness=witness,
        proven_error_ulp=ulp_cost,
        provenance={
            "ref_source": ref_norm.source_kind,
            "cand_source": cand_norm.source_kind,
            "ref_note": ref_norm.provenance_note,
            "cand_note": cand_norm.provenance_note,
        },
        lean_theorem=theorem_name,
        lean_axioms=axioms,
    )
    cert.certificate_sha256 = cert.compute_digest()
    return EquivalenceResult(
        status=EquivalenceStatus.PROVED,
        verified=True,
        arithmetic_model=model,
        relation_kind=relation,
        mechanism=mech,
        certificate=cert,
        axioms=axioms,
        diagnostics=diags,
        lean_source=lean_src,
    )


def verify_equivalence_certificate(
    reference: ProgramInput,
    candidate: ProgramInput,
    certificate: Union[EquivalenceCertificate, Mapping[str, Any], str],
    *,
    lean_dir: Optional[Union[str, Path]] = None,
    timeout_s: int = 90,
) -> EquivalenceResult:
    """Deterministically and independently verify a semantic equivalence certificate
    against caller-provided `reference` and `candidate` programs in the Lean 4 kernel.

    Never trusts cached verdicts or embedded program sources. Rejects any tampering
    with programs, assumptions, arithmetic model, relation kind, witness, or digests.
    """
    try:
        if isinstance(certificate, str):
            cert = EquivalenceCertificate.from_json(certificate)
        elif isinstance(certificate, Mapping):
            cert = EquivalenceCertificate.from_dict(certificate)
        elif isinstance(certificate, EquivalenceCertificate):
            cert = certificate
        else:
            raise TypeError(f"Unsupported certificate type: {type(certificate).__name__}")
    except Exception as exc:
        return EquivalenceResult(
            status=EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=ArithmeticModel.BITWISE_IEEE,
            relation_kind=RelationKind.STRUCTURAL_SAFETY_ONLY,
            error=f"Malformed certificate: {exc}",
        )

    def _fail(msg: str, lean_src: str = "") -> EquivalenceResult:
        return EquivalenceResult(
            status=EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=cert.arithmetic_model,
            relation_kind=cert.relation_kind,
            mechanism=cert.mechanism,
            certificate=cert,
            error=msg,
            lean_source=lean_src,
        )

    # 1. Version & relation-kind checks (NEVER accept structural safety or empirical sampling!)
    if cert.verifier_version != EQUIV_VERIFIER_VERSION:
        return _fail(
            f"Verifier version mismatch: certificate has {cert.verifier_version!r}, expected {EQUIV_VERIFIER_VERSION!r}"
        )
    if cert.compiler_semantics_version != COMPILER_SEMANTICS_VERSION:
        return _fail(
            f"Compiler semantics version mismatch: certificate has {cert.compiler_semantics_version!r}, "
            f"expected {COMPILER_SEMANTICS_VERSION!r}"
        )
    if cert.relation_kind in (RelationKind.STRUCTURAL_SAFETY_ONLY, RelationKind.EMPIRICAL_NUMERICAL_ONLY):
        return _fail(
            f"Certificate relation_kind {cert.relation_kind.value!r} is NOT a formal semantic equivalence relation"
        )

    # 2. Cryptographic digest integrity checks (catches altered assumptions or corrupted witness)
    expected_assump_sha = _sha256_text(_canonical_json(cert.assumptions.to_dict()))
    if cert.assumptions_sha256 != expected_assump_sha:
        return _fail("Certificate assumptions SHA-256 mismatch (assumptions altered)")

    expected_wit_sha = _sha256_text(_canonical_json(cert.proof_witness))
    if cert.proof_witness_sha256 != expected_wit_sha:
        return _fail("Certificate proof_witness SHA-256 mismatch (proof witness tampered)")

    expected_cert_sha = cert.compute_digest()
    if cert.certificate_sha256 != expected_cert_sha:
        return _fail("Certificate envelope SHA-256 mismatch (certificate corrupted or altered)")

    if not _relation_matches_model(cert.arithmetic_model, cert.relation_kind, cert.assumptions):
        return _fail(
            f"Certificate relation_kind {cert.relation_kind.value!r} does not match "
            f"arithmetic_model {cert.arithmetic_model.value!r} under assumptions {cert.assumptions.to_dict()}"
        )

    # 3. Re-normalize BOTH caller-supplied programs from scratch (prevents certificate replay!)
    try:
        ref_norm = _normalize_input(reference)
        cand_norm = _normalize_input(candidate)
    except Exception as exc:
        return _fail(f"Failed to parse or typecheck caller program during verification: {exc}")

    if ref_norm.unsupported_reason or cand_norm.unsupported_reason:
        return _fail(
            f"Unsupported program construct: {ref_norm.unsupported_reason or cand_norm.unsupported_reason}"
        )
    if ref_norm.domain != cert.program_domain or cand_norm.domain != cert.program_domain:
        return _fail(
            f"Program domain mismatch: cert={cert.program_domain!r}, ref={ref_norm.domain!r}, cand={cand_norm.domain!r}"
        )
    if ref_norm.digest != cert.reference_sha256:
        return _fail(
            "Reference program SHA-256 mismatch (certificate replay against a different reference program rejected)"
        )
    if cand_norm.digest != cert.candidate_sha256:
        return _fail(
            "Candidate program SHA-256 mismatch (certificate replay against a different candidate program rejected)"
        )

    # 4. Reconstruct & machine-check the Lean 4 certificate using the caller's re-serialized programs
    theorem_name = "bean_equiv_recheck_sound"
    try:
        if cert.program_domain == "alg":
            lean_src = _render_alg_equiv_lean(
                cert.arithmetic_model,
                cert.relation_kind,
                cert.assumptions,
                ref_norm.lean_src,
                cand_norm.lean_src,
                theorem_name,
            )
        else:
            if cert.proof_witness.get("kind") != "ml_hop_chain":
                return _fail(f"Unsupported ML proof witness kind: {cert.proof_witness.get('kind')!r}")
            hops = cert.proof_witness.get("hops", [])
            mids = cert.proof_witness.get("mid_lean_srcs", [])
            if not hops or len(hops) != len(mids) + 1:
                return _fail("Corrupted ML hop chain in proof witness")
            lean_src = _render_ml_equiv_lean(
                cert.arithmetic_model,
                cert.relation_kind,
                cert.assumptions,
                ref_norm.lean_src,
                cand_norm.lean_src,
                hops,
                mids,
                theorem_name,
            )
    except Exception as exc:
        return _fail(f"Failed to reconstruct Lean 4 proof from certificate witness: {exc}")

    ok, axioms, err = _run_lean_certificate(lean_src, theorem_name, timeout_s=timeout_s, lean_dir=lean_dir)
    if not ok:
        return _fail(f"Lean 4 kernel rejected equivalence certificate: {err}", lean_src=lean_src)

    return EquivalenceResult(
        status=EquivalenceStatus.PROVED,
        verified=True,
        arithmetic_model=cert.arithmetic_model,
        relation_kind=cert.relation_kind,
        mechanism=cert.mechanism,
        certificate=cert,
        axioms=axioms,
        lean_source=lean_src,
    )


def compose_equivalence_certificates(
    cert1: EquivalenceCertificate,
    cert2: EquivalenceCertificate,
    reference: ProgramInput,
    intermediate: ProgramInput,
    candidate: ProgramInput,
    *,
    lean_dir: Optional[Union[str, Path]] = None,
    timeout_s: int = 90,
) -> EquivalenceResult:
    """Transitively compose two independently certified ML equivalence certificates
    (`reference ≡ intermediate` and `intermediate ≡ candidate`) into a single
    Lean-4-checked certificate (`reference ≡ candidate`) via `MLHopChain.step`."""
    if cert1.program_domain != "ml" or cert2.program_domain != "ml":
        return EquivalenceResult(
            status=EquivalenceStatus.UNSUPPORTED,
            verified=False,
            arithmetic_model=cert1.arithmetic_model,
            relation_kind=cert1.relation_kind,
            error="Transitive hop-chain composition is currently supported for ML certificates",
        )
    if (
        cert1.arithmetic_model != cert2.arithmetic_model
        or cert1.relation_kind != cert2.relation_kind
        or cert1.assumptions != cert2.assumptions
    ):
        return EquivalenceResult(
            status=EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=cert1.arithmetic_model,
            relation_kind=cert1.relation_kind,
            error="Cannot compose certificates with different arithmetic models, relation kinds, or assumptions",
        )

    # First verify both constituent certificates independently!
    v1 = verify_equivalence_certificate(reference, intermediate, cert1, lean_dir=lean_dir, timeout_s=timeout_s)
    if not v1.ok:
        return EquivalenceResult(
            status=EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=cert1.arithmetic_model,
            relation_kind=cert1.relation_kind,
            error=f"First certificate failed verification: {v1.error}",
        )
    v2 = verify_equivalence_certificate(intermediate, candidate, cert2, lean_dir=lean_dir, timeout_s=timeout_s)
    if not v2.ok:
        return EquivalenceResult(
            status=EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=cert1.arithmetic_model,
            relation_kind=cert1.relation_kind,
            error=f"Second certificate failed verification: {v2.error}",
        )

    ref_norm = _normalize_input(reference)
    mid_norm = _normalize_input(intermediate)
    cand_norm = _normalize_input(candidate)

    hops = list(cert1.proof_witness["hops"]) + list(cert2.proof_witness["hops"])
    mids = list(cert1.proof_witness["mid_lean_srcs"]) + [mid_norm.lean_src] + list(cert2.proof_witness["mid_lean_srcs"])
    total_ulp = sum(_compute_hop_ulp_cost(h) for h in hops)

    eff_assumptions = cert1.assumptions
    if cert1.arithmetic_model == ArithmeticModel.FP_REFINEMENT and total_ulp > eff_assumptions.max_rel_err_ulp:
        return EquivalenceResult(
            status=EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=cert1.arithmetic_model,
            relation_kind=cert1.relation_kind,
            error=(
                f"Composed ULP bound ({total_ulp}) exceeds max_rel_err_ulp ({eff_assumptions.max_rel_err_ulp})"
            ),
        )

    theorem_name = "bean_equiv_composed_sound"
    lean_src = _render_ml_equiv_lean(
        cert1.arithmetic_model,
        cert1.relation_kind,
        eff_assumptions,
        ref_norm.lean_src,
        cand_norm.lean_src,
        hops,
        mids,
        theorem_name,
    )
    ok, axioms, err = _run_lean_certificate(lean_src, theorem_name, timeout_s=timeout_s, lean_dir=lean_dir)
    if not ok:
        return EquivalenceResult(
            status=EquivalenceStatus.UNKNOWN,
            verified=False,
            arithmetic_model=cert1.arithmetic_model,
            relation_kind=cert1.relation_kind,
            error=f"Lean 4 rejected composed certificate: {err}",
            lean_source=lean_src,
        )

    witness = {"kind": "ml_hop_chain", "hops": hops, "mid_lean_srcs": mids}
    assump_sha = _sha256_text(_canonical_json(eff_assumptions.to_dict()))
    wit_sha = _sha256_text(_canonical_json(witness))
    composed = EquivalenceCertificate(
        verifier_version=EQUIV_VERIFIER_VERSION,
        compiler_semantics_version=COMPILER_SEMANTICS_VERSION,
        program_domain="ml",
        arithmetic_model=cert1.arithmetic_model,
        relation_kind=cert1.relation_kind,
        assumptions=eff_assumptions,
        mechanism=ProofMechanism.COMPOSED_CHAIN,
        reference_sha256=ref_norm.digest,
        candidate_sha256=cand_norm.digest,
        assumptions_sha256=assump_sha,
        proof_witness_sha256=wit_sha,
        certificate_sha256="",
        proof_witness=witness,
        proven_error_ulp=total_ulp,
        provenance={
            "composed_from": [cert1.certificate_sha256, cert2.certificate_sha256],
            "intermediate_sha256": mid_norm.digest,
            "num_hops": len(hops),
        },
        lean_theorem=theorem_name,
        lean_axioms=axioms,
    )
    composed.certificate_sha256 = composed.compute_digest()
    return EquivalenceResult(
        status=EquivalenceStatus.PROVED,
        verified=True,
        arithmetic_model=cert1.arithmetic_model,
        relation_kind=cert1.relation_kind,
        mechanism=ProofMechanism.COMPOSED_CHAIN,
        certificate=composed,
        axioms=axioms,
        lean_source=lean_src,
    )


__all__ = [
    "EQUIV_VERIFIER_VERSION",
    "COMPILER_SEMANTICS_VERSION",
    "EquivalenceStatus",
    "ArithmeticModel",
    "RelationKind",
    "ProofMechanism",
    "EquivalenceAssumptions",
    "CounterexampleWitness",
    "EquivalenceCertificate",
    "EquivalenceResult",
    "prove_equivalence",
    "verify_equivalence_certificate",
    "compose_equivalence_certificates",
]
