"""Generalised computational lifetimes, dependency-aware reuse, hoisting, and
amortised symbolic cost analysis for Bean v0.6.

Application-agnostic execution scope hierarchy (no domain-specific serving/KV-cache semantics):
  COMPILE_TIME (0) < STATIC_PREP (1) < PERSISTENT_IMMUTABLE (2) < PERSISTENT_MUTABLE (3)
  < SESSION (4) < INVOCATION (5) < ITERATION (6) < TILE_WORKSPACE (7)

Plus user-definable custom sub-scopes attached to a parent scope rank.

Core guarantees:
  1. Every binding declares explicit scope, ownership, mutation permission, aliasing
     group, invalidation dependencies, and purity.
  2. Illegal mutation of immutable scopes (`COMPILE_TIME`, `STATIC_PREP`,
     `PERSISTENT_IMMUTABLE`) is statically rejected.
  3. Missing dependencies, cycles, conflicting mutable alias groups, and invalid
     hoisting (e.g. hoisting an invocation-dependent or mutable-dependent computation
     into `STATIC_PREP`) are rejected both statically and by Lean 4
     (`Bean.Verified.Lifetime.checkHoistLegal_sound`).
  4. `LifetimeRuntime` binds cached values to a strict SHA-256 fingerprint over ALL
     dependency values, shapes, dtypes, layouts, state versions, and assumptions —
     guaranteeing zero stale reuse whenever any dependency changes.
  5. Integrates with `bean_cost.analyze_program_cost` to measure one-time preparation
     ops, persistent storage bytes, per-invocation ops, and amortised break-even!
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import bean_cost as cost
from bean_ast import parse_bean_source
from bean_interp import interpret_bean
from bean_lean_runner import run_lean
from bean_typecheck import typecheck_program


class LifetimeScope(str, Enum):
    COMPILE_TIME = "compile_time"
    STATIC_PREP = "static_prep"
    PERSISTENT_IMMUTABLE = "persistent_immutable"
    PERSISTENT_MUTABLE = "persistent_mutable"
    SESSION = "session"
    INVOCATION = "invocation"
    ITERATION = "iteration"
    TILE_WORKSPACE = "tile_workspace"

    @property
    def rank(self) -> int:
        return _SCOPE_RANK[self]

    @property
    def allows_mutation(self) -> bool:
        return self.rank >= 3

    @property
    def is_persistent(self) -> bool:
        return self.rank <= 4

    def outlives(self, other: "LifetimeScope") -> bool:
        return self.rank <= other.rank

    def to_lean(self) -> str:
        return _SCOPE_TO_LEAN[self]


_SCOPE_RANK: Dict[LifetimeScope, int] = {
    LifetimeScope.COMPILE_TIME: 0,
    LifetimeScope.STATIC_PREP: 1,
    LifetimeScope.PERSISTENT_IMMUTABLE: 2,
    LifetimeScope.PERSISTENT_MUTABLE: 3,
    LifetimeScope.SESSION: 4,
    LifetimeScope.INVOCATION: 5,
    LifetimeScope.ITERATION: 6,
    LifetimeScope.TILE_WORKSPACE: 7,
}

_SCOPE_TO_LEAN: Dict[LifetimeScope, str] = {
    LifetimeScope.COMPILE_TIME: "LifetimeScope.compileTime",
    LifetimeScope.STATIC_PREP: "LifetimeScope.staticPrep",
    LifetimeScope.PERSISTENT_IMMUTABLE: "LifetimeScope.persistentImmutable",
    LifetimeScope.PERSISTENT_MUTABLE: "LifetimeScope.persistentMutable",
    LifetimeScope.SESSION: "LifetimeScope.session",
    LifetimeScope.INVOCATION: "LifetimeScope.invocation",
    LifetimeScope.ITERATION: "LifetimeScope.iteration",
    LifetimeScope.TILE_WORKSPACE: "LifetimeScope.tileWorkspace",
}


@dataclass(frozen=True)
class CustomScope:
    """User-definable execution scope anchored to a base `LifetimeScope`."""

    name: str
    base_scope: LifetimeScope
    sub_rank: int = 0

    @property
    def rank_tuple(self) -> Tuple[int, int]:
        return (self.base_scope.rank, self.sub_rank)

    def outlives(self, other: Union[LifetimeScope, "CustomScope"]) -> bool:
        if isinstance(other, CustomScope):
            return self.rank_tuple <= other.rank_tuple
        return self.base_scope.rank <= other.rank


class MutationPermission(str, Enum):
    READ_ONLY = "read_only"
    WRITE_ONCE = "write_once"
    READ_WRITE = "read_write"

    def to_lean(self) -> str:
        return {
            MutationPermission.READ_ONLY: "LifetimePerm.readOnly",
            MutationPermission.WRITE_ONCE: "LifetimePerm.writeOnce",
            MutationPermission.READ_WRITE: "LifetimePerm.readWrite",
        }[self]


class StateOwnership(str, Enum):
    OWNED = "owned"
    SHARED_IMMUTABLE = "shared_immutable"
    BORROWED_MUT = "borrowed_mut"


class LifetimeValidationError(ValueError):
    """Raised when a lifetime graph or transformation violates scope, permission,
    dependency, or aliasing invariants."""


def _canonical_fingerprint(obj: Any) -> str:
    def _norm(v: Any) -> Any:
        if isinstance(v, float):
            return {"f": v.hex()}
        if isinstance(v, (list, tuple)):
            return [_norm(x) for x in v]
        if isinstance(v, dict):
            return {str(k): _norm(val) for k, val in sorted(v.items())}
        if isinstance(v, Enum):
            return v.value
        return v

    raw = json.dumps(_norm(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class LifetimeBinding:
    """Explicit lifetime, ownership, permission, dependency, and execution specification
    for a value or stateful buffer in a `LifetimeGraph`."""

    name: str
    scope: LifetimeScope
    permission: MutationPermission = MutationPermission.WRITE_ONCE
    ownership: StateOwnership = StateOwnership.OWNED
    dependencies: Tuple[str, ...] = ()
    is_pure: bool = True
    alias_group: Optional[str] = None
    storage_bytes: int = 0
    bean_source: Optional[str] = None
    custom_scope: Optional[CustomScope] = None
    reversible: bool = False
    assumptions: Tuple[str, ...] = ()

    def effective_base_scope(self) -> LifetimeScope:
        return self.custom_scope.base_scope if self.custom_scope is not None else self.scope


@dataclass(frozen=True)
class LifetimeGraph:
    """Directed acyclic lifetime dependency graph with explicit scopes & permissions."""

    name: str
    bindings: Tuple[LifetimeBinding, ...]

    def by_name(self) -> Dict[str, LifetimeBinding]:
        return {b.name: b for b in self.bindings}

    def get(self, name: str) -> LifetimeBinding:
        m = self.by_name()
        if name not in m:
            raise KeyError(f"Unknown lifetime binding: {name!r}")
        return m[name]

    def digest(self) -> str:
        payload = [
            {
                "name": b.name,
                "scope": b.scope.value,
                "perm": b.permission.value,
                "own": b.ownership.value,
                "deps": list(b.dependencies),
                "pure": b.is_pure,
                "alias": b.alias_group,
                "bytes": b.storage_bytes,
                "src_sha": hashlib.sha256((b.bean_source or "").encode("utf-8")).hexdigest(),
                "assumptions": list(b.assumptions),
            }
            for b in self.bindings
        ]
        return _canonical_fingerprint({"name": self.name, "bindings": payload})


def validate_lifetime_graph(graph: LifetimeGraph) -> None:
    """Validate all scope permissions, dependencies, cycles, and mutable alias conflicts.

    Raises `LifetimeValidationError` on any violation.
    """
    seen: Dict[str, LifetimeBinding] = {}
    for b in graph.bindings:
        if b.name in seen:
            raise LifetimeValidationError(f"Duplicate lifetime binding {b.name!r}.")
        seen[b.name] = b

    # 1. Permission legality: immutable scopes forbid READ_WRITE
    for b in graph.bindings:
        base = b.effective_base_scope()
        if b.permission == MutationPermission.READ_WRITE and not base.allows_mutation:
            raise LifetimeValidationError(
                f"Illegal mutation: binding {b.name!r} in immutable scope {base.value!r} "
                f"cannot have READ_WRITE permission."
            )
        if b.ownership == StateOwnership.SHARED_IMMUTABLE and b.permission == MutationPermission.READ_WRITE:
            raise LifetimeValidationError(
                f"Illegal ownership/permission: {b.name!r} is SHARED_IMMUTABLE but READ_WRITE."
            )

    # 2. Missing dependencies & outliving rule (every dep must outlive its consumer)
    for b in graph.bindings:
        for dep_name in b.dependencies:
            if dep_name not in seen:
                raise LifetimeValidationError(
                    f"Missing dependency: binding {b.name!r} depends on undeclared {dep_name!r}."
                )
            dep = seen[dep_name]
            if not dep.effective_base_scope().outlives(b.effective_base_scope()):
                raise LifetimeValidationError(
                    f"Invalid lifetime dependency: binding {b.name!r} (scope {b.scope.value}) "
                    f"cannot depend on shorter-lived {dep.name!r} (scope {dep.scope.value})."
                )

    # 3. Alias conflict check: at most one READ_WRITE binding per alias_group
    alias_writers: Dict[str, List[str]] = {}
    for b in graph.bindings:
        if b.alias_group is not None and b.permission == MutationPermission.READ_WRITE:
            alias_writers.setdefault(b.alias_group, []).append(b.name)
    for grp, writers in alias_writers.items():
        if len(writers) > 1:
            raise LifetimeValidationError(
                f"Conflicting mutable alias group {grp!r}: multiple READ_WRITE bindings {writers}."
            )

    # 4. Acyclicity check (DFS)
    state: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def _dfs(u: str) -> None:
        st = state.get(u, 0)
        if st == 1:
            raise LifetimeValidationError(f"Cyclic lifetime dependency involving {u!r}.")
        if st == 2:
            return
        state[u] = 1
        for d in seen[u].dependencies:
            _dfs(d)
        state[u] = 2

    for b in graph.bindings:
        _dfs(b.name)


def hoist_binding(
    graph: LifetimeGraph,
    binding_name: str,
    target_scope: LifetimeScope,
) -> LifetimeGraph:
    """Hoist a pure binding to a longer-lived `target_scope` iff every dependency
    outlives `target_scope` and is non-mutable (`permission != READ_WRITE`).

    Raises `LifetimeValidationError` if hoisting is illegal.
    """
    validate_lifetime_graph(graph)
    by_name = graph.by_name()
    if binding_name not in by_name:
        raise LifetimeValidationError(f"Cannot hoist unknown binding {binding_name!r}.")
    b = by_name[binding_name]
    if not b.is_pure:
        raise LifetimeValidationError(f"Cannot hoist impure/stateful binding {b.name!r}.")
    if not target_scope.outlives(b.effective_base_scope()):
        raise LifetimeValidationError(
            f"Target scope {target_scope.value!r} does not outlive current scope {b.scope.value!r}."
        )
    for dname in b.dependencies:
        dep = by_name[dname]
        if not dep.effective_base_scope().outlives(target_scope):
            raise LifetimeValidationError(
                f"Invalid hoist of {b.name!r} to {target_scope.value!r}: "
                f"dependency {dep.name!r} lives in shorter scope {dep.scope.value!r}."
            )
        if dep.permission == MutationPermission.READ_WRITE:
            raise LifetimeValidationError(
                f"Invalid hoist of {b.name!r} to {target_scope.value!r}: "
                f"dependency {dep.name!r} is mutable (READ_WRITE)."
            )

    new_perm = (
        MutationPermission.WRITE_ONCE
        if not target_scope.allows_mutation and b.permission == MutationPermission.READ_WRITE
        else b.permission
    )
    new_bindings = tuple(
        LifetimeBinding(
            name=x.name,
            scope=target_scope if x.name == binding_name else x.scope,
            permission=new_perm if x.name == binding_name else x.permission,
            ownership=x.ownership,
            dependencies=x.dependencies,
            is_pure=x.is_pure,
            alias_group=x.alias_group,
            storage_bytes=x.storage_bytes,
            bean_source=x.bean_source,
            custom_scope=None if x.name == binding_name else x.custom_scope,
            reversible=x.reversible,
            assumptions=x.assumptions,
        )
        for x in graph.bindings
    )
    out = LifetimeGraph(name=f"{graph.name}_hoisted_{binding_name}", bindings=new_bindings)
    validate_lifetime_graph(out)
    return out


@dataclass(frozen=True)
class LifetimeHoistCert:
    ok: bool
    binding_name: str
    target_scope: LifetimeScope
    lean_verified: bool
    reason: str


def certify_lifetime_hoist_lean(
    graph: LifetimeGraph,
    binding_name: str,
    target_scope: LifetimeScope,
    *,
    lean_dir: Optional[Path] = None,
) -> LifetimeHoistCert:
    """Independently check hoisting legality in Lean 4 via
    `Bean.Verified.Lifetime.checkLifetimeGraph` + `checkHoistLegal_sound`."""
    # Emit bindings in topological order when acyclic (preserves cycles so Lean rejects them!)
    by_name: Dict[str, LifetimeBinding] = {}
    ordered_bindings: List[LifetimeBinding] = []
    has_dup = False
    for b in graph.bindings:
        if b.name in by_name:
            has_dup = True
        by_name[b.name] = b
    if has_dup:
        ordered_bindings = list(graph.bindings)
    else:
        visited: Dict[str, int] = {}
        cyclic = False

        def _visit(nm: str) -> None:
            nonlocal cyclic
            st = visited.get(nm, 0)
            if st == 1:
                cyclic = True
                return
            if st == 2 or nm not in by_name:
                return
            visited[nm] = 1
            for d in by_name[nm].dependencies:
                _visit(d)
            visited[nm] = 2
            ordered_bindings.append(by_name[nm])

        for b in graph.bindings:
            _visit(b.name)
        if cyclic:
            ordered_bindings = list(graph.bindings)

    name_to_id = {b.name: idx + 1 for idx, b in enumerate(ordered_bindings)}
    if binding_name not in name_to_id:
        return LifetimeHoistCert(False, binding_name, target_scope, False, "Unknown binding.")

    alias_map: Dict[Optional[str], int] = {None: 0}
    env_items: List[str] = []
    target_item = ""
    for idx, b in enumerate(ordered_bindings):
        bid = idx + 1 if has_dup else name_to_id[b.name]
        if b.alias_group not in alias_map:
            alias_map[b.alias_group] = len(alias_map)
        deps_str = "[" + ", ".join(str(name_to_id.get(d, 999999)) for d in b.dependencies) + "]"
        item = (
            f"(BindingSpec.mk {bid} {b.effective_base_scope().to_lean()} "
            f"{b.permission.to_lean()} {deps_str} {'true' if b.is_pure else 'false'} "
            f"{alias_map[b.alias_group]})"
        )
        env_items.append(item)
        if b.name == binding_name:
            target_item = item

    lean_src = (
        "import Bean.Verified.Lifetime\n"
        "open Bean.Verified.Lifetime\n\n"
        f"def envSpec : List BindingSpec := [{', '.join(env_items)}]\n"
        f"def bSpec : BindingSpec := {target_item}\n\n"
        f"theorem graph_ok : checkLifetimeGraph envSpec = true := by decide\n"
        f"theorem hoist_ok : checkHoistLegal bSpec {target_scope.to_lean()} envSpec = true := by decide\n"
    )
    pr = run_lean(["--stdin"], lean_dir=lean_dir, input_text=lean_src, timeout_s=90.0)
    if pr.returncode == 0:
        return LifetimeHoistCert(
            True,
            binding_name,
            target_scope,
            True,
            "Lean 4 verified checkLifetimeGraph & checkHoistLegal_sound.",
        )
    return LifetimeHoistCert(
        False,
        binding_name,
        target_scope,
        False,
        f"Lean 4 rejected hoist: {(pr.stderr or pr.stdout)[:400]}",
    )


# ---------------------------------------------------------------------------
# Dependency-Aware Lifetime Runtime (Zero Stale Reuse, Explicit Reset & Rollback)
# ---------------------------------------------------------------------------


@dataclass
class _CacheEntry:
    value: Any
    dep_fingerprint: str
    scope: LifetimeScope
    version: int
    recompute_count: int = 0


class LifetimeRuntime:
    """Executes a `LifetimeGraph` with strict dependency-fingerprinted caching,
    explicit scope reset, partial invalidation, and reversible state checkpoints."""

    def __init__(self, graph: LifetimeGraph) -> None:
        validate_lifetime_graph(graph)
        self.graph = graph
        self._by_name = graph.by_name()
        self._entries: Dict[str, _CacheEntry] = {}
        self._versions: Dict[str, int] = {}
        self._recompute_counts: Dict[str, int] = {b.name: 0 for b in graph.bindings}
        self._cache_hits: Dict[str, int] = {b.name: 0 for b in graph.bindings}
        self._metadata: Dict[str, Any] = {}  # shapes, layouts, assumptions

    def set_context_metadata(
        self,
        *,
        shapes: Optional[Mapping[str, Any]] = None,
        layouts: Optional[Mapping[str, Any]] = None,
        assumptions: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if shapes is not None:
            self._metadata["shapes"] = dict(shapes)
        if layouts is not None:
            self._metadata["layouts"] = dict(layouts)
        if assumptions is not None:
            self._metadata["assumptions"] = dict(assumptions)

    def _compute_dep_fingerprint(self, b: LifetimeBinding) -> str:
        dep_states = {}
        for d in b.dependencies:
            if d not in self._entries:
                raise LifetimeValidationError(
                    f"Dependency {d!r} of {b.name!r} has not been initialized."
                )
            dep_states[d] = {
                "val": self._entries[d].value,
                "ver": self._versions.get(d, 0),
                "fp": self._entries[d].dep_fingerprint,
            }
        return _canonical_fingerprint(
            {
                "binding": b.name,
                "scope": b.scope.value,
                "assumptions": list(b.assumptions),
                "metadata": self._metadata,
                "deps": dep_states,
            }
        )

    def set_value(self, name: str, value: Any) -> None:
        """Initialize or update a binding value. Forbids mutating immutable scopes after init."""
        b = self._by_name[name]
        already_set = name in self._entries
        if already_set and b.permission != MutationPermission.READ_WRITE:
            if not b.effective_base_scope().allows_mutation:
                raise LifetimeValidationError(
                    f"Illegal mutation of immutable binding {name!r} (scope {b.scope.value}, perm {b.permission.value})."
                )
            if b.permission == MutationPermission.READ_ONLY:
                raise LifetimeValidationError(
                    f"Illegal mutation of READ_ONLY binding {name!r}."
                )
        fp = self._compute_dep_fingerprint(b) if b.dependencies else _canonical_fingerprint(
            {"input": name, "val": value, "metadata": self._metadata}
        )
        ver = self._versions.get(name, 0) + 1
        self._versions[name] = ver
        self._entries[name] = _CacheEntry(
            value=copy.deepcopy(value),
            dep_fingerprint=fp,
            scope=b.effective_base_scope(),
            version=ver,
            recompute_count=self._recompute_counts[name] + 1,
        )
        self._recompute_counts[name] += 1

    def get_or_compute(self, name: str, compute_fn: Callable[[Dict[str, Any]], Any]) -> Any:
        """Return cached value ONLY if every dependency value, version, shape, layout,
        and assumption matches; otherwise recompute and refresh."""
        b = self._by_name[name]
        fp = self._compute_dep_fingerprint(b)
        ent = self._entries.get(name)
        if ent is not None and ent.dep_fingerprint == fp and b.effective_base_scope().is_persistent:
            self._cache_hits[name] += 1
            return copy.deepcopy(ent.value)

        dep_vals = {d: copy.deepcopy(self._entries[d].value) for d in b.dependencies}
        val = compute_fn(dep_vals)
        ver = self._versions.get(name, 0) + 1
        self._versions[name] = ver
        self._recompute_counts[name] += 1
        self._entries[name] = _CacheEntry(
            value=copy.deepcopy(val),
            dep_fingerprint=fp,
            scope=b.effective_base_scope(),
            version=ver,
            recompute_count=self._recompute_counts[name],
        )
        return copy.deepcopy(val)

    def get_value(self, name: str) -> Any:
        if name not in self._entries:
            raise KeyError(f"Binding {name!r} has no initialized value.")
        return copy.deepcopy(self._entries[name].value)

    def invalidate(self, name: str) -> List[str]:
        """Invalidate `name` and transitively all downstream bindings depending on it."""
        to_drop = {name}
        changed = True
        while changed:
            changed = False
            for b in self.graph.bindings:
                if b.name not in to_drop and any(d in to_drop for d in b.dependencies):
                    to_drop.add(b.name)
                    changed = True
        dropped = []
        for k in list(self._entries.keys()):
            if k in to_drop:
                del self._entries[k]
                dropped.append(k)
        return sorted(dropped)

    def begin_invocation(self) -> List[str]:
        """Begin a fresh invocation by clearing INVOCATION, ITERATION, and TILE_WORKSPACE bindings."""
        return self.reset_scope(LifetimeScope.INVOCATION)

    def reset_scope(self, scope: LifetimeScope) -> List[str]:
        """Explicitly clear all bindings at `scope` or shorter-lived scopes."""
        dropped: List[str] = []
        for b in self.graph.bindings:
            if scope.outlives(b.effective_base_scope()) and b.name in self._entries:
                del self._entries[b.name]
                dropped.append(b.name)
        return sorted(dropped)

    def checkpoint(self) -> Dict[str, Any]:
        """Snapshot reversible mutable state for deterministic rollback."""
        return {
            "entries": copy.deepcopy(self._entries),
            "versions": dict(self._versions),
            "metadata": copy.deepcopy(self._metadata),
        }

    def rollback(self, snap: Dict[str, Any]) -> None:
        self._entries = copy.deepcopy(snap["entries"])
        self._versions = dict(snap["versions"])
        self._metadata = copy.deepcopy(snap["metadata"])

    def recompute_count(self, name: str) -> int:
        return self._recompute_counts[name]

    def cache_hits(self, name: str) -> int:
        return self._cache_hits[name]


# ---------------------------------------------------------------------------
# Lifetime-Aware Symbolic Cost & Amortisation Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LifetimeCostReport:
    graph_name: str
    one_time_prep_ops: cost.SymCost
    per_invocation_ops: cost.SymCost
    persistent_storage_bytes: int
    transient_storage_bytes: int
    evaluated_dims: Dict[str, int]
    prep_ops_concrete: int
    per_inv_ops_concrete: int
    invocations: int
    total_ops_concrete: int
    amortized_ops_per_invocation: float


def analyze_lifetime_cost(
    graph: LifetimeGraph,
    *,
    dims: Mapping[str, int],
    invocations: int = 100,
) -> LifetimeCostReport:
    """Measure one-time preparation ops, persistent storage bytes, and per-invocation
    ops separately using `bean_cost.analyze_program_cost`."""
    validate_lifetime_graph(graph)
    if invocations < 1:
        raise ValueError("invocations must be >= 1")

    prep_cost = cost.ZERO_COST
    inv_cost = cost.ZERO_COST
    pers_bytes = 0
    trans_bytes = 0

    for b in graph.bindings:
        base = b.effective_base_scope()
        if base.is_persistent:
            pers_bytes += int(b.storage_bytes)
        else:
            trans_bytes += int(b.storage_bytes)

        if b.bean_source:
            rep = cost.analyze_program_cost(b.bean_source)
            op_sym = (
                rep.fp_add_sub
                + rep.fp_mul
                + rep.fp_div
                + rep.fp_special
                + rep.int_arith
                + rep.bit_ops
                + rep.comparisons
            )
            if base in (
                LifetimeScope.COMPILE_TIME,
                LifetimeScope.STATIC_PREP,
                LifetimeScope.PERSISTENT_IMMUTABLE,
            ):
                prep_cost = prep_cost + op_sym
            else:
                inv_cost = inv_cost + op_sym

    dim_map = {str(k): int(v) for k, v in dims.items()}
    prep_c = int(prep_cost.eval(dim_map))
    inv_c = int(inv_cost.eval(dim_map))
    total_c = prep_c + invocations * inv_c
    return LifetimeCostReport(
        graph_name=graph.name,
        one_time_prep_ops=prep_cost,
        per_invocation_ops=inv_cost,
        persistent_storage_bytes=pers_bytes,
        transient_storage_bytes=trans_bytes,
        evaluated_dims=dim_map,
        prep_ops_concrete=prep_c,
        per_inv_ops_concrete=inv_c,
        invocations=invocations,
        total_ops_concrete=total_c,
        amortized_ops_per_invocation=float(total_c) / float(invocations),
    )


# ---------------------------------------------------------------------------
# Helper: Execute a .bean Source Program via Bean's Typed Interpreter
# ---------------------------------------------------------------------------


def run_bean_stage(
    source: str,
    tensors: Mapping[str, Any],
    dims: Mapping[str, int],
) -> Dict[str, Any]:
    prog = parse_bean_source(source)
    typed = typecheck_program(prog)
    return interpret_bean(typed, dict(tensors), dict(dims))


__all__ = [
    "LifetimeScope",
    "CustomScope",
    "MutationPermission",
    "StateOwnership",
    "LifetimeValidationError",
    "LifetimeBinding",
    "LifetimeGraph",
    "validate_lifetime_graph",
    "hoist_binding",
    "LifetimeHoistCert",
    "certify_lifetime_hoist_lean",
    "LifetimeRuntime",
    "LifetimeCostReport",
    "analyze_lifetime_cost",
    "run_bean_stage",
]
