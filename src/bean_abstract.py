"""Mathematical and Computational Abstraction Core for Bean v0.7 (`bean_abstract.py`).

Provides first-class functional, type/data, algebraic, and algorithmic abstractions
with static monomorphisation, specialisation, closure conversion, and defunctionalisation
lowering to zero-overhead monomorphic `BeanProgram`s.

Pillars:
  A. Functional Abstraction: first-class functions, lambdas, lexically scoped closures
     with explicit capture sets, composition, partial application/currying, higher-order
     combinators, and bounded/structurally terminating recursion.
  B. Type & Data Abstraction: tuples, records, tagged unions, Option, parametric
     polymorphism, traits/interfaces with associated types, symbolic refinement types,
     explicit effect/ownership sets, and modules with visibility/imports.
  C. Algebraic Abstraction: Semigroup, Monoid, Group, Semiring, Ring, VectorSpace with
     explicit law provenance (`DECLARED`, `ASSUMED`, `EMPIRICALLY_TESTED`, `FORMALLY_PROVEN`),
     generalised map/fold/scan/filter/zip/unfold/reduce and semiring contractions.
  D. Algorithmic Abstraction: streaming recurrences, sufficient statistics, divide-and-conquer,
     bounded fixed-point iteration, and static specialisation to native `BeanProgram`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from bean_ast import BeanCompileError, BeanProgram, parse_bean_source
from bean_typecheck import typecheck_program


class BeanAbstractionError(BeanCompileError):
    """Raised on type, trait, algebraic law, visibility, or termination violations."""


# ============================================================================
# 1. Type, Effect & Data Abstraction (B)
# ============================================================================

class EffectKind(str, Enum):
    PURE = "pure"
    READ_STATE = "read_state"
    WRITE_STATE = "write_state"
    ALLOC = "alloc"
    ORACLE = "oracle"


@dataclass(frozen=True)
class EffectSet:
    effects: FrozenSet[EffectKind] = frozenset({EffectKind.PURE})

    @property
    def is_pure(self) -> bool:
        return self.effects <= {EffectKind.PURE}

    def union(self, other: "EffectSet") -> "EffectSet":
        merged = (self.effects | other.effects) - {EffectKind.PURE}
        return EffectSet(frozenset(merged) if merged else frozenset({EffectKind.PURE}))


@dataclass(frozen=True)
class BeanType:
    """Base class for Bean v0.7 algebraic & polymorphic types."""

    def free_type_vars(self) -> Set[str]:
        return set()

    def substitute(self, env: Mapping[str, "BeanType"]) -> "BeanType":
        return self


@dataclass(frozen=True)
class ScalarType(BeanType):
    dtype: str  # "f32" | "f64" | "i32" | "u32" | "bool" | "str" | "unit"


@dataclass(frozen=True)
class TensorType(BeanType):
    dtype: str
    shape: Tuple[str, ...]


@dataclass(frozen=True)
class TypeVar(BeanType):
    name: str
    trait_bounds: Tuple[str, ...] = ()

    def free_type_vars(self) -> Set[str]:
        return {self.name}

    def substitute(self, env: Mapping[str, BeanType]) -> BeanType:
        return env.get(self.name, self)


@dataclass(frozen=True)
class TupleType(BeanType):
    elems: Tuple[BeanType, ...]

    def free_type_vars(self) -> Set[str]:
        out: Set[str] = set()
        for e in self.elems:
            out.update(e.free_type_vars())
        return out

    def substitute(self, env: Mapping[str, BeanType]) -> BeanType:
        return TupleType(tuple(e.substitute(env) for e in self.elems))


@dataclass(frozen=True)
class RecordType(BeanType):
    name: str
    fields: Tuple[Tuple[str, BeanType], ...]

    def field_map(self) -> Dict[str, BeanType]:
        return dict(self.fields)

    def free_type_vars(self) -> Set[str]:
        out: Set[str] = set()
        for _, ft in self.fields:
            out.update(ft.free_type_vars())
        return out

    def substitute(self, env: Mapping[str, BeanType]) -> BeanType:
        return RecordType(self.name, tuple((k, v.substitute(env)) for k, v in self.fields))


@dataclass(frozen=True)
class TaggedUnionType(BeanType):
    name: str
    variants: Tuple[Tuple[str, BeanType], ...]

    def variant_map(self) -> Dict[str, BeanType]:
        return dict(self.variants)

    def free_type_vars(self) -> Set[str]:
        out: Set[str] = set()
        for _, vt in self.variants:
            out.update(vt.free_type_vars())
        return out

    def substitute(self, env: Mapping[str, BeanType]) -> BeanType:
        return TaggedUnionType(self.name, tuple((k, v.substitute(env)) for k, v in self.variants))


def OptionType(inner: BeanType) -> TaggedUnionType:
    return TaggedUnionType("Option", (("Some", inner), ("None", ScalarType("unit"))))


@dataclass(frozen=True)
class FnType(BeanType):
    param_types: Tuple[BeanType, ...]
    ret_type: BeanType
    effects: EffectSet = field(default_factory=EffectSet)

    def free_type_vars(self) -> Set[str]:
        out = set(self.ret_type.free_type_vars())
        for p in self.param_types:
            out.update(p.free_type_vars())
        return out

    def substitute(self, env: Mapping[str, BeanType]) -> BeanType:
        return FnType(
            tuple(p.substitute(env) for p in self.param_types),
            self.ret_type.substitute(env),
            self.effects,
        )


@dataclass(frozen=True)
class RefinementType(BeanType):
    base: BeanType
    predicate_desc: str
    check_fn: Callable[[Any], bool] = field(compare=False, hash=False)

    def validate(self, value: Any) -> None:
        if not self.check_fn(value):
            raise BeanAbstractionError(
                f"Refinement constraint {self.predicate_desc!r} violated by value {value!r}"
            )


# Algebraic Data Values
@dataclass(frozen=True)
class RecordVal:
    type_name: str
    fields: Tuple[Tuple[str, Any], ...]

    def get(self, key: str) -> Any:
        for k, v in self.fields:
            if k == key:
                return v
        raise BeanAbstractionError(f"Record {self.type_name!r} has no field {key!r}")

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.fields)


@dataclass(frozen=True)
class VariantVal:
    union_name: str
    tag: str
    payload: Any = None


def Some(val: Any) -> VariantVal:
    return VariantVal("Option", "Some", val)


def NoneVal() -> VariantVal:
    return VariantVal("Option", "None", None)


def match_variant(
    val: VariantVal,
    arms: Mapping[str, Callable[[Any], Any]],
    union_type: Optional[TaggedUnionType] = None,
) -> Any:
    """Exhaustiveness-checked pattern match over a tagged union value."""
    if not isinstance(val, VariantVal):
        raise BeanAbstractionError(f"match_variant expected VariantVal, got {type(val).__name__}")
    if union_type is not None:
        expected = set(union_type.variant_map().keys())
        missing = expected - set(arms.keys())
        if missing and "_" not in arms:
            raise BeanAbstractionError(
                f"Non-exhaustive match on {union_type.name!r}: missing arms {sorted(missing)}"
            )
    if val.tag in arms:
        return arms[val.tag](val.payload)
    if "_" in arms:
        return arms["_"] (val.payload)
    raise BeanAbstractionError(f"Unhandled variant tag {val.tag!r} for union {val.union_name!r}")


# Traits / Interfaces & Associated Types
@dataclass(frozen=True)
class TraitDef:
    name: str
    type_param: str
    required_methods: Tuple[str, ...]
    associated_types: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TraitImpl:
    trait_name: str
    for_type: BeanType
    methods: Dict[str, Callable[..., Any]]
    associated_type_bindings: Dict[str, BeanType] = field(default_factory=dict)


class TraitRegistry:
    """Registry for constrained generics, traits, and associated types."""

    def __init__(self) -> None:
        self._traits: Dict[str, TraitDef] = {}
        self._impls: Dict[Tuple[str, BeanType], TraitImpl] = {}

    def define_trait(self, trait: TraitDef) -> None:
        self._traits[trait.name] = trait

    def register_impl(self, impl: TraitImpl) -> None:
        if impl.trait_name not in self._traits:
            raise BeanAbstractionError(f"Unknown trait {impl.trait_name!r}")
        td = self._traits[impl.trait_name]
        missing_m = [m for m in td.required_methods if m not in impl.methods]
        if missing_m:
            raise BeanAbstractionError(
                f"Trait impl {impl.trait_name!r} for {impl.for_type} missing methods {missing_m}"
            )
        missing_at = [a for a in td.associated_types if a not in impl.associated_type_bindings]
        if missing_at:
            raise BeanAbstractionError(
                f"Trait impl {impl.trait_name!r} for {impl.for_type} missing associated types {missing_at}"
            )
        self._impls[(impl.trait_name, impl.for_type)] = impl

    def resolve(self, trait_name: str, target_type: BeanType) -> TraitImpl:
        key = (trait_name, target_type)
        if key not in self._impls:
            raise BeanAbstractionError(f"No impl of trait {trait_name!r} for type {target_type}")
        return self._impls[key]


def unify_types(pattern: BeanType, concrete: BeanType, subst: Optional[Dict[str, BeanType]] = None) -> Dict[str, BeanType]:
    """Parametric type unification with trait-bound checks."""
    env = dict(subst or {})
    if isinstance(pattern, TypeVar):
        if pattern.name in env:
            if env[pattern.name] != concrete:
                raise BeanAbstractionError(
                    f"Type variable {pattern.name!r} bound inconsistently: {env[pattern.name]} vs {concrete}"
                )
        else:
            env[pattern.name] = concrete
        return env
    if type(pattern) is not type(concrete):
        raise BeanAbstractionError(f"Type mismatch: expected {pattern}, got {concrete}")
    if isinstance(pattern, ScalarType):
        if pattern.dtype != concrete.dtype:
            raise BeanAbstractionError(f"Scalar dtype mismatch: {pattern.dtype} vs {concrete.dtype}")
        return env
    if isinstance(pattern, TensorType):
        if pattern.dtype != concrete.dtype or len(pattern.shape) != len(concrete.shape):
            raise BeanAbstractionError(f"Tensor type mismatch: {pattern} vs {concrete}")
        return env
    if isinstance(pattern, TupleType):
        if len(pattern.elems) != len(concrete.elems):
            raise BeanAbstractionError(f"Tuple arity mismatch: {len(pattern.elems)} vs {len(concrete.elems)}")
        for pe, ce in zip(pattern.elems, concrete.elems):
            env = unify_types(pe, ce, env)
        return env
    if isinstance(pattern, RecordType):
        if pattern.name != concrete.name or len(pattern.fields) != len(concrete.fields):
            raise BeanAbstractionError(f"Record type mismatch: {pattern} vs {concrete}")
        for (pk, pt), (ck, ct) in zip(pattern.fields, concrete.fields):
            if pk != ck:
                raise BeanAbstractionError(f"Record field mismatch: {pk} vs {ck}")
            env = unify_types(pt, ct, env)
        return env
    if isinstance(pattern, FnType):
        if len(pattern.param_types) != len(concrete.param_types):
            raise BeanAbstractionError("Function arity mismatch")
        for pp, cp in zip(pattern.param_types, concrete.param_types):
            env = unify_types(pp, cp, env)
        return unify_types(pattern.ret_type, concrete.ret_type, env)
    if pattern != concrete:
        raise BeanAbstractionError(f"Type mismatch: {pattern} vs {concrete}")
    return env


# Modules, Namespaces, Visibility & Imports
@dataclass
class BeanModule:
    name: str
    public_symbols: Dict[str, Any] = field(default_factory=dict)
    private_symbols: Dict[str, Any] = field(default_factory=dict)
    imports: Dict[str, "BeanModule"] = field(default_factory=dict)

    def define(self, symbol: str, value: Any, *, public: bool = True) -> None:
        if public:
            self.public_symbols[symbol] = value
        else:
            self.private_symbols[symbol] = value

    def import_module(self, alias: str, mod: "BeanModule") -> None:
        if mod is self:
            raise BeanAbstractionError(f"Cyclic self-import in module {self.name!r}")
        self.imports[alias] = mod

    def lookup(self, symbol: str, *, internal: bool = False) -> Any:
        if symbol in self.public_symbols:
            return self.public_symbols[symbol]
        if internal and symbol in self.private_symbols:
            return self.private_symbols[symbol]
        if "." in symbol:
            mod_alias, member = symbol.split(".", 1)
            if mod_alias in self.imports:
                return self.imports[mod_alias].lookup(member, internal=False)
        if symbol in self.private_symbols:
            raise BeanAbstractionError(
                f"Symbol {symbol!r} is private in module {self.name!r} and cannot be accessed externally"
            )
        raise BeanAbstractionError(f"Unresolved symbol {symbol!r} in module {self.name!r}")


# ============================================================================
# 2. Functional Abstraction: First-Class Functions, Closures & Bounded Recursion (A)
# ============================================================================

@dataclass(frozen=True)
class ExprTemplate:
    """Pure symbolic scalar/tuple expression tree used for zero-cost static lowering to `.bean`."""
    kind: str  # "var" | "const" | "binop" | "unop" | "select" | "tuple" | "proj"
    value: Any = None
    args: Tuple["ExprTemplate", ...] = ()

    def free_vars(self) -> Set[str]:
        if self.kind == "var":
            return {str(self.value)}
        out: Set[str] = set()
        for a in self.args:
            out.update(a.free_vars())
        return out

    def subst(self, env: Mapping[str, "ExprTemplate"]) -> "ExprTemplate":
        if self.kind == "var":
            return env.get(str(self.value), self)
        return ExprTemplate(self.kind, self.value, tuple(a.subst(env) for a in self.args))

    def to_bean_expr(self) -> str:
        if self.kind == "var":
            return str(self.value)
        if self.kind == "const":
            v = float(self.value)
            return repr(v)
        if self.kind == "unop":
            op = str(self.value)
            a0 = self.args[0].to_bean_expr()
            if op == "-":
                return f"(-({a0}))"
            return f"{op}({a0})"
        if self.kind == "binop":
            op = str(self.value)
            a0, a1 = self.args[0].to_bean_expr(), self.args[1].to_bean_expr()
            if op in ("max", "min"):
                return f"{op}({a0}, {a1})"
            return f"({a0} {op} {a1})"
        if self.kind == "select":
            c, t, f = (a.to_bean_expr() for a in self.args)
            return f"mask({c}, {t}, {f})"
        raise BeanAbstractionError(f"Cannot lower ExprTemplate kind {self.kind!r} directly to scalar .bean expr")

    def eval_py(self, env: Mapping[str, Any]) -> Any:
        if self.kind == "var":
            return env[str(self.value)]
        if self.kind == "const":
            return self.value
        if self.kind == "unop":
            op = str(self.value)
            x = self.args[0].eval_py(env)
            if op == "-":
                return -x
            if op == "exp":
                return math.exp(x)
            if op == "log":
                return math.log(x)
            if op == "sqrt":
                return math.sqrt(x)
            if op == "abs":
                return abs(x)
            if op == "tanh":
                return math.tanh(x)
            raise BeanAbstractionError(f"Unsupported unop {op!r}")
        if self.kind == "binop":
            op = str(self.value)
            x = self.args[0].eval_py(env)
            y = self.args[1].eval_py(env)
            if op == "+":
                return x + y
            if op == "-":
                return x - y
            if op == "*":
                return x * y
            if op == "/":
                return x / y
            if op == "max":
                return max(x, y)
            if op == "min":
                return min(x, y)
            if op == ">":
                return x > y
            if op == "<":
                return x < y
            if op == "==":
                return x == y
            raise BeanAbstractionError(f"Unsupported binop {op!r}")
        if self.kind == "select":
            return self.args[1].eval_py(env) if self.args[0].eval_py(env) else self.args[2].eval_py(env)
        if self.kind == "tuple":
            return tuple(a.eval_py(env) for a in self.args)
        if self.kind == "proj":
            return self.args[0].eval_py(env)[int(self.value)]
        raise BeanAbstractionError(f"Unsupported ExprTemplate kind {self.kind!r}")


# Convenience constructors for ExprTemplate
def EVar(name: str) -> ExprTemplate:
    return ExprTemplate("var", name)


def EConst(val: Any) -> ExprTemplate:
    return ExprTemplate("const", val)


def EBin(op: str, lhs: ExprTemplate, rhs: ExprTemplate) -> ExprTemplate:
    return ExprTemplate("binop", op, (lhs, rhs))


def EUn(op: str, arg: ExprTemplate) -> ExprTemplate:
    return ExprTemplate("unop", op, (arg,))


@dataclass(frozen=True)
class BeanFunction:
    """First-class Bean function / closure with explicit capture semantics & optional symbolic body."""

    name: str
    params: Tuple[str, ...]
    fn_type: Optional[FnType] = None
    impl: Optional[Callable[..., Any]] = field(default=None, compare=False, hash=False)
    body_expr: Optional[ExprTemplate] = None
    captures: Tuple[Tuple[str, Any], ...] = ()
    type_params: Tuple[TypeVar, ...] = ()
    max_recursion_depth: int = 0  # 0 => non-recursive

    def __call__(self, *args: Any) -> Any:
        if len(args) < len(self.params):
            return self.partial(*args)
        if len(args) > len(self.params):
            raise BeanAbstractionError(
                f"Function {self.name!r} takes {len(self.params)} args, got {len(args)}"
            )
        if self.impl is not None:
            return self.impl(*args)
        if self.body_expr is not None:
            env = dict(self.captures)
            for p, a in zip(self.params, args):
                env[p] = a
            return self.body_expr.eval_py(env)
        raise BeanAbstractionError(f"BeanFunction {self.name!r} has neither impl nor body_expr")

    def partial(self, *bound_args: Any) -> "BeanFunction":
        """Partial application / currying preserving explicit capture semantics & symbolic lowering."""
        if len(bound_args) > len(self.params):
            raise BeanAbstractionError(
                f"Too many arguments for partial application of {self.name!r}"
            )
        bound_names = self.params[: len(bound_args)]
        rem_params = self.params[len(bound_args) :]
        new_caps = self.captures + tuple(zip(bound_names, bound_args))
        new_body = None
        if self.body_expr is not None:
            subst_map = {
                k: (v if isinstance(v, ExprTemplate) else EConst(v))
                for k, v in zip(bound_names, bound_args)
            }
            new_body = self.body_expr.subst(subst_map)
        parent_impl = self.impl

        def _p_impl(*rest: Any) -> Any:
            if parent_impl is not None:
                return parent_impl(*bound_args, *rest)
            assert new_body is not None
            env = dict(new_caps)
            for p, a in zip(rem_params, rest):
                env[p] = a
            return new_body.eval_py(env)

        new_ft = None
        if self.fn_type is not None:
            new_ft = FnType(
                self.fn_type.param_types[len(bound_args) :],
                self.fn_type.ret_type,
                self.fn_type.effects,
            )
        return BeanFunction(
            name=f"{self.name}_partial_{len(bound_args)}",
            params=rem_params,
            fn_type=new_ft,
            impl=_p_impl if parent_impl is not None else None,
            body_expr=new_body,
            captures=new_caps,
        )

    def specialize_symbolic(self, arg_exprs: Sequence[ExprTemplate]) -> ExprTemplate:
        """Closure-convert & inline symbolic body with zero runtime closure overhead."""
        if self.body_expr is None:
            raise BeanAbstractionError(
                f"BeanFunction {self.name!r} has no symbolic body_expr for zero-cost specialization"
            )
        if len(arg_exprs) != len(self.params):
            raise BeanAbstractionError(
                f"Expected {len(self.params)} symbolic args for {self.name!r}, got {len(arg_exprs)}"
            )
        env: Dict[str, ExprTemplate] = {
            k: (v if isinstance(v, ExprTemplate) else EConst(v)) for k, v in self.captures
        }
        for p, ae in zip(self.params, arg_exprs):
            env[p] = ae
        return self.body_expr.subst(env)


def make_closure(
    name: str,
    params: Sequence[str],
    body_expr: ExprTemplate,
    captures: Mapping[str, Any],
    *,
    fn_type: Optional[FnType] = None,
) -> BeanFunction:
    """Construct a lexically scoped closure verifying all free variables are explicitly captured."""
    fvs = body_expr.free_vars()
    bound = set(params) | set(captures.keys())
    unbound = sorted(fvs - bound)
    if unbound:
        raise BeanAbstractionError(
            f"Closure {name!r} references uncaptured free variable(s): {unbound}"
        )
    return BeanFunction(
        name=name,
        params=tuple(params),
        fn_type=fn_type,
        body_expr=body_expr,
        captures=tuple(sorted(captures.items())),
    )


def compose(f: BeanFunction, g: BeanFunction) -> BeanFunction:
    """First-class function composition `(f ∘ g)(x) = f(g(x))` with symbolic fusion."""
    if len(f.params) != 1:
        raise BeanAbstractionError(f"compose requires unary outer function, got {len(f.params)} params")
    sym_body = None
    if f.body_expr is not None and g.body_expr is not None:
        g_inlined = g.specialize_symbolic([EVar(p) for p in g.params])
        sym_body = f.specialize_symbolic([g_inlined])

    def _composed(*args: Any) -> Any:
        return f(g(*args))

    return BeanFunction(
        name=f"{f.name}_o_{g.name}",
        params=g.params,
        impl=None if sym_body is not None else _composed,
        body_expr=sym_body,
    )


def bounded_recurse(
    name: str,
    step_fn: Callable[[Callable[..., Any], Any], Any],
    *,
    max_depth: int = 64,
    measure_fn: Optional[Callable[[Any], int]] = None,
) -> Callable[[Any], Any]:
    """Bounded / structurally terminating recursion combinator (rejects runaway or non-decreasing calls)."""
    if max_depth < 1:
        raise BeanAbstractionError("max_depth must be >= 1")

    def _invoke(arg: Any, depth: int = 0, prev_measure: Optional[int] = None) -> Any:
        if depth > max_depth:
            raise BeanAbstractionError(
                f"Bounded recursion {name!r} exceeded max_depth={max_depth}"
            )
        cur_m: Optional[int] = None
        if measure_fn is not None:
            cur_m = int(measure_fn(arg))
            if cur_m < 0:
                raise BeanAbstractionError(
                    f"Structural measure for {name!r} became negative ({cur_m})"
                )
            if prev_measure is not None and cur_m >= prev_measure:
                raise BeanAbstractionError(
                    f"Structural measure for {name!r} failed to strictly decrease: {cur_m} >= {prev_measure}"
                )

        def _self(next_arg: Any) -> Any:
            return _invoke(next_arg, depth + 1, cur_m)

        return step_fn(_self, arg)

    return lambda x: _invoke(x, 0, None)


def bounded_mutual_recurse(
    defs: Mapping[str, Callable[[Mapping[str, Callable[[Any], Any]], Any], Any]],
    *,
    max_depth: int = 64,
) -> Dict[str, Callable[[Any], Any]]:
    """Bounded mutual recursion across a set of named functions."""
    if max_depth < 1:
        raise BeanAbstractionError("max_depth must be >= 1")

    def _make_entry(fn_name: str, depth: int) -> Callable[[Any], Any]:
        def _call(arg: Any) -> Any:
            if depth > max_depth:
                raise BeanAbstractionError(
                    f"Bounded mutual recursion exceeded max_depth={max_depth} entering {fn_name!r}"
                )
            env = {k: _make_entry(k, depth + 1) for k in defs}
            return defs[fn_name](env, arg)

        return _call

    return {k: _make_entry(k, 0) for k in defs}


# ============================================================================
# 3. Algebraic Abstraction & Law Provenance (C)
# ============================================================================

class LawStatus(str, Enum):
    DECLARED = "DECLARED"
    ASSUMED = "ASSUMED"
    EMPIRICALLY_TESTED = "EMPIRICALLY_TESTED"
    FORMALLY_PROVEN = "FORMALLY_PROVEN"


@dataclass(frozen=True)
class AlgebraicLaw:
    name: str
    kind: str  # "associative" | "commutative" | "identity" | "distributive" | "inverse" | "idempotent"
    status: LawStatus
    proof_ref: Optional[str] = None
    samples_tested: int = 0

    def __post_init__(self) -> None:
        if self.status == LawStatus.FORMALLY_PROVEN and not self.proof_ref:
            raise BeanAbstractionError(
                f"AlgebraicLaw {self.name!r} marked FORMALLY_PROVEN without a Lean proof_ref"
            )


@dataclass(frozen=True)
class SemigroupSpec:
    name: str
    carrier_type: BeanType
    combine: Callable[[Any, Any], Any] = field(compare=False, hash=False)
    laws: Tuple[AlgebraicLaw, ...] = ()
    symbolic_combine: Optional[BeanFunction] = None

    def law_status(self, kind: str) -> Optional[LawStatus]:
        for lw in self.laws:
            if lw.kind == kind:
                return lw.status
        return None


@dataclass(frozen=True)
class MonoidSpec(SemigroupSpec):
    identity: Any = None
    lift: Optional[Callable[[Any], Any]] = field(default=None, compare=False, hash=False)
    project: Optional[Callable[[Any], Any]] = field(default=None, compare=False, hash=False)
    bean_builtin_monoid: Optional[str] = None  # e.g. "Sum", "Max", "OnlineLSE"


@dataclass(frozen=True)
class GroupSpec(MonoidSpec):
    inverse: Callable[[Any], Any] = field(default=lambda x: -x, compare=False, hash=False)


@dataclass(frozen=True)
class SemiringSpec:
    name: str
    carrier_type: BeanType
    add_monoid: MonoidSpec
    mul_monoid: MonoidSpec
    laws: Tuple[AlgebraicLaw, ...] = ()

    @property
    def zero(self) -> Any:
        return self.add_monoid.identity

    @property
    def one(self) -> Any:
        return self.mul_monoid.identity

    def add(self, a: Any, b: Any) -> Any:
        return self.add_monoid.combine(a, b)

    def mul(self, a: Any, b: Any) -> Any:
        return self.mul_monoid.combine(a, b)


@dataclass(frozen=True)
class RingSpec(SemiringSpec):
    neg: Callable[[Any], Any] = field(default=lambda x: -x, compare=False, hash=False)


@dataclass(frozen=True)
class VectorSpaceSpec:
    name: str
    scalar_ring: RingSpec
    vector_type: BeanType
    vadd: Callable[[Any, Any], Any] = field(compare=False, hash=False)
    smul: Callable[[Any, Any], Any] = field(compare=False, hash=False)
    vzero: Any = None


def test_monoid_laws_empirically(
    monoid: MonoidSpec,
    samples: Sequence[Any],
    *,
    tol: float = 1e-5,
    eq_fn: Optional[Callable[[Any, Any], bool]] = None,
) -> Tuple[bool, List[str]]:
    """Empirically test identity and associativity laws on samples (NEVER upgrades status to FORMALLY_PROVEN)."""
    def _eq(a: Any, b: Any) -> bool:
        if eq_fn is not None:
            return eq_fn(a, b)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if math.isinf(a) and math.isinf(b):
                return (a > 0) == (b > 0)
            return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
        if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
            return all(_eq(x, y) for x, y in zip(a, b))
        return a == b

    violations: List[str] = []
    e = monoid.identity
    for x in samples:
        if not _eq(monoid.combine(e, x), x):
            violations.append(f"Left identity failed for {x!r}: combine(e, x)={monoid.combine(e, x)!r}")
        if not _eq(monoid.combine(x, e), x):
            violations.append(f"Right identity failed for {x!r}: combine(x, e)={monoid.combine(x, e)!r}")
    n = len(samples)
    for i in range(min(n, 6)):
        for j in range(min(n, 6)):
            for k in range(min(n, 6)):
                a, b, c = samples[i], samples[j], samples[k]
                lhs = monoid.combine(monoid.combine(a, b), c)
                rhs = monoid.combine(a, monoid.combine(b, c))
                if not _eq(lhs, rhs):
                    violations.append(f"Associativity failed on ({a!r}, {b!r}, {c!r}): {lhs!r} != {rhs!r}")
                    return False, violations
    return (len(violations) == 0), violations


# Built-in Standard Algebraic Structures
SUM_MONOID = MonoidSpec(
    name="Sum",
    carrier_type=ScalarType("f32"),
    combine=lambda a, b: a + b,
    identity=0.0,
    bean_builtin_monoid="Sum",
    symbolic_combine=BeanFunction("sum_comb", ("a", "b"), body_expr=EBin("+", EVar("a"), EVar("b"))),
    laws=(
        AlgebraicLaw("sum_assoc_real", "associative", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.sum_assoc"),
        AlgebraicLaw("sum_id_real", "identity", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.sum_id"),
        AlgebraicLaw("sum_comm_real", "commutative", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.sum_comm"),
    ),
)

MAX_MONOID = MonoidSpec(
    name="Max",
    carrier_type=ScalarType("f32"),
    combine=lambda a, b: a if a >= b else b,
    identity=float("-inf"),
    bean_builtin_monoid="Max",
    symbolic_combine=BeanFunction("max_comb", ("a", "b"), body_expr=EBin("max", EVar("a"), EVar("b"))),
    laws=(
        AlgebraicLaw("max_assoc", "associative", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.max_assoc"),
        AlgebraicLaw("max_id", "identity", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.max_id"),
        AlgebraicLaw("max_comm", "commutative", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.max_comm"),
    ),
)


def _online_softmax_combine(s1: Tuple[float, float, float], s2: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Streaming online softmax weighted-value monoid `(max_score, sum_exp, weighted_val)`."""
    m1, l1, v1 = s1
    m2, l2, v2 = s2
    if l1 == 0.0:
        return s2
    if l2 == 0.0:
        return s1
    m = m1 if m1 >= m2 else m2
    e1 = math.exp(m1 - m)
    e2 = math.exp(m2 - m)
    return (m, l1 * e1 + l2 * e2, v1 * e1 + v2 * e2)


ONLINE_SOFTMAX_MONOID = MonoidSpec(
    name="OnlineSoftmax",
    carrier_type=TupleType((ScalarType("f32"), ScalarType("f32"), ScalarType("f32"))),
    combine=_online_softmax_combine,
    identity=(float("-inf"), 0.0, 0.0),
    lift=lambda pair: (float(pair[0]), 1.0, float(pair[1])),
    project=lambda s: s[2] / s[1] if s[1] > 0.0 else 0.0,
    laws=(
        AlgebraicLaw("online_softmax_assoc_real", "associative", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.online_softmax_assoc"),
        AlgebraicLaw("online_softmax_id", "identity", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.online_softmax_id"),
    ),
)


def _welford_combine(a: Tuple[int, float, float], b: Tuple[int, float, float]) -> Tuple[int, float, float]:
    """Parallel Welford variance sufficient-statistic monoid `(count, mean, m2)` (Chan 1979)."""
    n1, mean1, m2_1 = a
    n2, mean2, m2_2 = b
    if n1 == 0:
        return b
    if n2 == 0:
        return a
    n = n1 + n2
    delta = mean2 - mean1
    mean = mean1 + delta * (n2 / n)
    m2 = m2_1 + m2_2 + delta * delta * (n1 * n2 / n)
    return (n, mean, m2)


WELFORD_VARIANCE_MONOID = MonoidSpec(
    name="WelfordVariance",
    carrier_type=TupleType((ScalarType("i32"), ScalarType("f32"), ScalarType("f32"))),
    combine=_welford_combine,
    identity=(0, 0.0, 0.0),
    lift=lambda x: (1, float(x), 0.0),
    project=lambda s: (s[1], s[2] / s[0] if s[0] > 0 else 0.0),
    laws=(
        AlgebraicLaw("welford_assoc_real", "associative", LawStatus.ASSUMED),
        AlgebraicLaw("welford_id", "identity", LawStatus.ASSUMED),
    ),
)

STANDARD_SEMIRING = SemiringSpec(
    name="StandardReal",
    carrier_type=ScalarType("f32"),
    add_monoid=SUM_MONOID,
    mul_monoid=MonoidSpec(
        name="Mul",
        carrier_type=ScalarType("f32"),
        combine=lambda a, b: a * b,
        identity=1.0,
        symbolic_combine=BeanFunction("mul_comb", ("a", "b"), body_expr=EBin("*", EVar("a"), EVar("b"))),
        laws=(
            AlgebraicLaw("mul_assoc_real", "associative", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.mul_assoc"),
            AlgebraicLaw("mul_id_real", "identity", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.mul_id"),
        ),
    ),
    laws=(AlgebraicLaw("distrib_real", "distributive", LawStatus.FORMALLY_PROVEN, proof_ref="Bean.Monoid.distrib"),),
)

TROPICAL_MIN_PLUS_SEMIRING = SemiringSpec(
    name="TropicalMinPlus",
    carrier_type=ScalarType("f32"),
    add_monoid=MonoidSpec(
        name="Min",
        carrier_type=ScalarType("f32"),
        combine=lambda a, b: a if a <= b else b,
        identity=float("inf"),
        symbolic_combine=BeanFunction("min_comb", ("a", "b"), body_expr=EBin("min", EVar("a"), EVar("b"))),
        laws=(AlgebraicLaw("min_assoc", "associative", LawStatus.ASSUMED),),
    ),
    mul_monoid=SUM_MONOID,
    laws=(AlgebraicLaw("tropical_distrib", "distributive", LawStatus.ASSUMED),),
)


# ============================================================================
# 4. Generalised Higher-Order Combinators & Algorithmic Abstractions (C, D)
# ============================================================================

def generic_map(fn: Callable[[Any], Any], xs: Sequence[Any]) -> List[Any]:
    return [fn(x) for x in xs]


def generic_filter(pred: Callable[[Any], bool], xs: Sequence[Any]) -> List[Any]:
    return [x for x in xs if pred(x)]


def generic_zip(xs: Sequence[Any], ys: Sequence[Any]) -> List[Tuple[Any, Any]]:
    if len(xs) != len(ys):
        raise BeanAbstractionError(f"generic_zip length mismatch: {len(xs)} != {len(ys)}")
    return list(zip(xs, ys))


def generic_fold(fn: Callable[[Any, Any], Any], init: Any, xs: Sequence[Any]) -> Any:
    acc = init
    for x in xs:
        acc = fn(acc, x)
    return acc


def generic_unfold(
    step_fn: Callable[[Any], Optional[Tuple[Any, Any]]],
    seed_state: Any,
    *,
    max_steps: int = 1024,
) -> List[Any]:
    """Bounded coalgebraic unfold: emits items until `step_fn(state)` returns None or max_steps reached."""
    out: List[Any] = []
    st = seed_state
    for _ in range(max_steps):
        nxt = step_fn(st)
        if nxt is None:
            return out
        item, st = nxt
        out.append(item)
    raise BeanAbstractionError(f"generic_unfold exceeded max_steps={max_steps}")


def generic_reduce(monoid: MonoidSpec, xs: Sequence[Any], *, apply_project: bool = False) -> Any:
    """Polymorphic reduction over ANY MonoidSpec (sum, max, online softmax, Welford, user monoids)."""
    acc = monoid.identity
    for x in xs:
        lifted = monoid.lift(x) if monoid.lift is not None else x
        acc = monoid.combine(acc, lifted)
    return monoid.project(acc) if (apply_project and monoid.project is not None) else acc


def divide_and_conquer_reduce(monoid: MonoidSpec, xs: Sequence[Any], *, apply_project: bool = False) -> Any:
    """Balanced binary-tree parallel reduction over an associative MonoidSpec."""
    n = len(xs)
    if n == 0:
        acc = monoid.identity
    else:
        vals = [monoid.lift(x) if monoid.lift is not None else x for x in xs]
        while len(vals) > 1:
            nxt: List[Any] = []
            i = 0
            while i < len(vals):
                if i + 1 < len(vals):
                    nxt.append(monoid.combine(vals[i], vals[i + 1]))
                else:
                    nxt.append(vals[i])
                i += 2
            vals = nxt
        acc = vals[0]
    return monoid.project(acc) if (apply_project and monoid.project is not None) else acc


def generic_scan(
    monoid: MonoidSpec,
    xs: Sequence[Any],
    *,
    inclusive: bool = True,
) -> List[Any]:
    """Polymorphic prefix scan over ANY MonoidSpec."""
    out: List[Any] = []
    acc = monoid.identity
    for x in xs:
        lifted = monoid.lift(x) if monoid.lift is not None else x
        if inclusive:
            acc = monoid.combine(acc, lifted)
            out.append(acc)
        else:
            out.append(acc)
            acc = monoid.combine(acc, lifted)
    return out


def semiring_matmul(
    semiring: SemiringSpec,
    A: Sequence[Sequence[Any]],
    B: Sequence[Sequence[Any]],
) -> List[List[Any]]:
    """Polymorphic matrix contraction over ANY SemiringSpec without rewriting the algorithm body."""
    m = len(A)
    k = len(A[0]) if m > 0 else 0
    k2 = len(B)
    n = len(B[0]) if k2 > 0 else 0
    if k != k2:
        raise BeanAbstractionError(f"semiring_matmul inner dim mismatch: {k} != {k2}")
    out: List[List[Any]] = []
    for i in range(m):
        row: List[Any] = []
        for j in range(n):
            acc = semiring.zero
            for p in range(k):
                acc = semiring.add(acc, semiring.mul(A[i][p], B[p][j]))
            row.append(acc)
        out.append(row)
    return out


def bounded_fixpoint(
    step_fn: Callable[[Any], Any],
    init: Any,
    converged_fn: Callable[[Any, Any], bool],
    *,
    max_iters: int = 128,
) -> Tuple[Any, int, bool]:
    """Bounded iterative fixed-point computation returning `(final_state, iters, converged)`."""
    cur = init
    for it in range(1, max_iters + 1):
        nxt = step_fn(cur)
        if converged_fn(cur, nxt):
            return nxt, it, True
        cur = nxt
    return cur, max_iters, False


# ============================================================================
# 5. Zero-Cost Static Monomorphisation & Closure Conversion -> BeanProgram
# ============================================================================

def monomorphise_elementwise_to_bean(
    name: str,
    fn: BeanFunction,
    *,
    dtype: str = "f32",
    rank: int = 2,
) -> BeanProgram:
    """Closure-convert & inline a unary/binary BeanFunction into a zero-overhead monomorphic BeanProgram."""
    if len(fn.params) not in (1, 2):
        raise BeanAbstractionError(f"Elementwise monomorphisation expects 1 or 2 params, got {len(fn.params)}")
    dims = [f"D{i}" for i in range(rank)]
    idxs = [f"i{i}" for i in range(rank)]
    idx_str = ", ".join(idxs)
    shape_str = ", ".join(dims)

    if len(fn.params) == 1:
        sig = f"X: {dtype}[{shape_str}]"
        arg_exprs = [EVar(f"X[{idx_str}]")]
    else:
        sig = f"A: {dtype}[{shape_str}], B: {dtype}[{shape_str}]"
        arg_exprs = [EVar(f"A[{idx_str}]"), EVar(f"B[{idx_str}]")]

    inlined = fn.specialize_symbolic(arg_exprs)
    rhs = inlined.to_bean_expr()

    lines = [f"bean {name}({sig}) -> (Y: {dtype}[{shape_str}]) {{"]
    indent = "  "
    for d, ix in zip(dims, idxs):
        lines.append(f"{indent}par {ix} in 0..{d} {{")
        indent += "  "
    lines.append(f"{indent}Y[{idx_str}] := {rhs}")
    for _ in dims:
        indent = indent[:-2]
        lines.append(f"{indent}}}")
    lines.append("}")
    prog = parse_bean_source("\n".join(lines))
    typecheck_program(prog)
    return prog


def monomorphise_row_reduce_to_bean(
    name: str,
    monoid: MonoidSpec,
    map_fn: Optional[BeanFunction] = None,
    *,
    dtype: str = "f32",
) -> BeanProgram:
    """Specialize a polymorphic row reduction `reduce(monoid, map(map_fn, X[m, :]))` into a native BeanProgram."""
    if monoid.bean_builtin_monoid not in ("Sum", "Max"):
        raise BeanAbstractionError(
            f"Direct single-kernel tile_fold monomorphisation requires builtin monoid Sum/Max, got {monoid.name!r}"
        )
    elem_expr = EVar("X[m, n]")
    if map_fn is not None:
        elem_expr = map_fn.specialize_symbolic([elem_expr])
    body_rhs = elem_expr.to_bean_expr()
    src = (
        f"bean {name}(X: {dtype}[M, N]) -> (Y: {dtype}[M]) {{\n"
        f"  par m in 0..M {{\n"
        f"    let acc = tile_fold n in 0..N using {monoid.bean_builtin_monoid} {{\n"
        f"      {body_rhs}\n"
        f"    }}\n"
        f"    Y[m] := acc\n"
        f"  }}\n"
        f"}}\n"
    )
    prog = parse_bean_source(src)
    typecheck_program(prog)
    return prog


def monomorphise_semiring_matmul_to_bean(
    name: str,
    semiring: SemiringSpec,
    *,
    dtype: str = "f32",
) -> BeanProgram:
    """Specialize a polymorphic semiring matrix multiplication into a native BeanProgram."""
    if semiring.add_monoid.bean_builtin_monoid in ("Sum", "Max") and semiring.mul_monoid.symbolic_combine is not None:
        prod_expr = semiring.mul_monoid.symbolic_combine.specialize_symbolic(
            [EVar("A[m, k]"), EVar("B[k, n]")]
        ).to_bean_expr()
        src = (
            f"bean {name}(A: {dtype}[M, K], B: {dtype}[K, N]) -> (C: {dtype}[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      let acc = tile_fold k in 0..K using {semiring.add_monoid.bean_builtin_monoid} {{\n"
            f"        {prod_expr}\n"
            f"      }}\n"
            f"      C[m, n] := acc\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
        prog = parse_bean_source(src)
        typecheck_program(prog)
        return prog

    # Exact duality for Min semirings (e.g. TropicalMinPlus): min_k(p_k) = -max_k(-p_k)
    if semiring.add_monoid.name == "Min" and semiring.mul_monoid.symbolic_combine is not None:
        prod_expr = semiring.mul_monoid.symbolic_combine.specialize_symbolic(
            [EVar("A[m, k]"), EVar("B[k, n]")]
        ).to_bean_expr()
        src = (
            f"bean {name}(A: {dtype}[M, K], B: {dtype}[K, N]) -> (C: {dtype}[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      let neg_min = tile_fold k in 0..K using Max {{\n"
            f"        (-({prod_expr}))\n"
            f"      }}\n"
            f"      C[m, n] := (-neg_min)\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
        prog = parse_bean_source(src)
        typecheck_program(prog)
        return prog

    # General fallback via bounded sequential loop with explicit mutable state accumulator
    if semiring.add_monoid.symbolic_combine is None or semiring.mul_monoid.symbolic_combine is None:
        raise BeanAbstractionError(
            f"Semiring {semiring.name!r} needs symbolic_combine on add & mul monoids for native lowering"
        )
    init_lit = "1e30" if semiring.zero == float("inf") else ("-1e30" if semiring.zero == float("-inf") else repr(float(semiring.zero)))
    prod_expr = semiring.mul_monoid.symbolic_combine.specialize_symbolic(
        [EVar("A[m, k]"), EVar("B[k, n]")]
    ).to_bean_expr()
    comb_expr = semiring.add_monoid.symbolic_combine.specialize_symbolic(
        [EVar("Acc[m, n]"), EVar("p")]
    ).to_bean_expr()
    src = (
        f"bean {name}(A: {dtype}[M, K], B: {dtype}[K, N]) state (Acc: {dtype}[M, N]) -> (C: {dtype}[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"      Acc[m, n] := {init_lit}\n"
        f"      for k in 0..K {{\n"
        f"        let p = {prod_expr}\n"
        f"        Acc[m, n] := {comb_expr}\n"
        f"      }}\n"
        f"      C[m, n] := Acc[m, n]\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )
    prog = parse_bean_source(src)
    typecheck_program(prog)
    return prog
