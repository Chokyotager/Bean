"""Compiler Extensibility Framework for Bean v0.7 (`bean_ext.py`).

Allows external users and libraries to extend Bean WITHOUT modifying host compiler source:
  - User-defined operators & intrinsics (`CustomOpSpec`) with type/shape/AD/lowering rules.
  - User-defined types & numerical representations (`CustomTypeSpec`).
  - User-defined algebraic structures (`MonoidSpec` / `SemiringSpec`).
  - User-defined hygienic macros (`HygienicMacro`).
  - User-defined compiler passes (`CompilerPassSpec`) — including Bean-written `BeanMetaprogram`
    passes — with explicit dependency ordering, legality conditions, and cycle rejection.
  - Custom lowering strategies with mandatory portable fallback (`CustomLoweringSpec`).
  - Versioned `ExtensionManifest` with reproducible bundle serialization & loading.
  - Strict trust-boundary isolation: extensions CANNOT modify trusted Lean verification rules,
    immutable reference specifications, or claim `LEAN_CERTIFIED` without independent proof!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from bean_abstract import MonoidSpec, SemiringSpec
from bean_ad import CustomDiffRule
from bean_ast import BeanCompileError, BeanProgram, Expr, parse_bean_source
from bean_gbean import format_bean
from bean_reflect import BeanMetaprogram, HygienicMacro, MetaprogramEvalResult, eval_metaprogram
from bean_typecheck import typecheck_program


EXT_API_VERSION = "bean_ext_v1"

# Reserved trusted boundary namespaces that extensions may NEVER override or register!
TRUSTED_BOUNDARY_NAMES = frozenset({
    "lean_verifier",
    "lean_axiom_audit",
    "equiv_cert",
    "reference_spec",
    "objective_oracle",
    "authoritative_cache",
    "bean_verify_strict",
})


class ExtensionError(BeanCompileError):
    """Raised on extension registration, dependency, version, or pass execution failures."""


class ExtensionTrustError(ExtensionError):
    """Raised when an extension attempts to breach the verification trust boundary."""


class ExtensionVerificationStatus(str, Enum):
    UNVERIFIED_EXPERIMENTAL = "UNVERIFIED_EXPERIMENTAL"
    EMPIRICALLY_TESTED = "EMPIRICALLY_TESTED"
    LEAN_CERTIFIED = "LEAN_CERTIFIED"


@dataclass(frozen=True)
class ExtensionManifest:
    name: str
    version: str
    api_version: str = EXT_API_VERSION
    dependencies: Tuple[str, ...] = ()
    supported_targets: Tuple[str, ...] = ("cpu", "cuda")
    effects: Tuple[str, ...] = ("pure",)
    verification_status: ExtensionVerificationStatus = ExtensionVerificationStatus.UNVERIFIED_EXPERIMENTAL
    lean_proof_ref: Optional[str] = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.name in TRUSTED_BOUNDARY_NAMES:
            raise ExtensionTrustError(
                f"Extension name {self.name!r} collides with reserved trusted verification boundary"
            )
        if self.api_version != EXT_API_VERSION:
            raise ExtensionError(
                f"Incompatible extension api_version {self.api_version!r}; expected {EXT_API_VERSION!r}"
            )
        if self.verification_status == ExtensionVerificationStatus.LEAN_CERTIFIED and not self.lean_proof_ref:
            raise ExtensionTrustError(
                f"Extension {self.name!r} cannot claim LEAN_CERTIFIED without an explicit Lean proof reference"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "api_version": self.api_version,
            "dependencies": list(self.dependencies),
            "supported_targets": list(self.supported_targets),
            "effects": list(self.effects),
            "verification_status": self.verification_status.value,
            "lean_proof_ref": self.lean_proof_ref,
            "description": self.description,
        }


@dataclass(frozen=True)
class CustomOpSpec:
    """User-defined operator/intrinsic with semantic fallback, lowering template, and optional AD rule."""

    name: str
    arity: int
    dtype_rule: Callable[[Sequence[str]], str] = field(compare=False, hash=False)
    eval_fallback: Callable[..., float] = field(compare=False, hash=False)
    bean_lowering_fn: Callable[[Sequence[Expr]], Expr] = field(compare=False, hash=False)
    diff_rule: Optional[CustomDiffRule] = None
    verification_status: ExtensionVerificationStatus = ExtensionVerificationStatus.UNVERIFIED_EXPERIMENTAL


@dataclass(frozen=True)
class CustomTypeSpec:
    """User-defined numerical type or storage representation registered through extension API."""

    name: str
    bit_width: int
    storage_dtype: str  # e.g. "u8" | "u16" | "u32"
    encode_fn: Callable[[float], int] = field(compare=False, hash=False)
    decode_fn: Callable[[int], float] = field(compare=False, hash=False)
    description: str = ""


@dataclass(frozen=True)
class CustomLoweringSpec:
    """Target-specific lowering extension with mandatory portable fallback."""

    name: str
    target: str
    supports_fn: Callable[[BeanProgram], bool] = field(compare=False, hash=False)
    lower_fn: Callable[[BeanProgram], str] = field(compare=False, hash=False)
    portable_fallback_fn: Callable[[BeanProgram], BeanProgram] = field(compare=False, hash=False)


@dataclass(frozen=True)
class CompilerPassSpec:
    """Extensible compiler pass — either a Bean-written `BeanMetaprogram` or a custom transform."""

    name: str
    phase: str = "opt"  # "pre_opt" | "opt" | "schedule" | "lowering"
    depends_on: Tuple[str, ...] = ()
    metaprogram: Optional[BeanMetaprogram] = None
    transform_fn: Optional[Callable[[BeanProgram], BeanProgram]] = field(default=None, compare=False, hash=False)
    verification_status: ExtensionVerificationStatus = ExtensionVerificationStatus.UNVERIFIED_EXPERIMENTAL
    arithmetic_model: str = "real_algebraic"

    def __post_init__(self) -> None:
        if self.name in TRUSTED_BOUNDARY_NAMES:
            raise ExtensionTrustError(f"Pass name {self.name!r} collides with trusted verification boundary")
        if self.phase not in ("pre_opt", "opt", "schedule", "lowering"):
            raise ExtensionError(f"Invalid pass phase {self.phase!r}")
        if self.metaprogram is None and self.transform_fn is None:
            raise ExtensionError(f"CompilerPassSpec {self.name!r} requires metaprogram or transform_fn")


@dataclass(frozen=True)
class PassPipelineReport:
    input_program: BeanProgram
    output_program: BeanProgram
    executed_passes: Tuple[str, ...]
    per_pass_changed: Tuple[Tuple[str, bool], ...]
    unverified_passes_run: Tuple[str, ...]
    lean_verified_end_to_end: bool
    verification_detail: str


class ExtensionRegistry:
    """Isolated, versioned compiler extension registry preserving an independent verification boundary."""

    def __init__(self) -> None:
        self._manifests: Dict[str, ExtensionManifest] = {}
        self._ops: Dict[str, CustomOpSpec] = {}
        self._types: Dict[str, CustomTypeSpec] = {}
        self._monoids: Dict[str, MonoidSpec] = {}
        self._semirings: Dict[str, SemiringSpec] = {}
        self._macros: Dict[str, HygienicMacro] = {}
        self._passes: Dict[str, CompilerPassSpec] = {}
        self._lowerings: Dict[Tuple[str, str], CustomLoweringSpec] = {}
        # Immutable frozen reference specs that extensions can NEVER overwrite
        self._frozen_refs: Dict[str, str] = {}

    def register_frozen_reference(self, ref_id: str, canonical_bean_src: str) -> None:
        if ref_id in self._frozen_refs:
            raise ExtensionTrustError(f"Immutable reference specification {ref_id!r} cannot be modified")
        self._frozen_refs[ref_id] = hashlib.sha256(canonical_bean_src.encode("utf-8")).hexdigest()

    def verify_reference_intact(self, ref_id: str, candidate_ref_src: str) -> bool:
        if ref_id not in self._frozen_refs:
            return False
        return hashlib.sha256(candidate_ref_src.encode("utf-8")).hexdigest() == self._frozen_refs[ref_id]

    def register_extension(self, manifest: ExtensionManifest) -> None:
        for dep in manifest.dependencies:
            if dep not in self._manifests:
                raise ExtensionError(
                    f"Extension {manifest.name!r} missing required dependency {dep!r}"
                )
        self._manifests[manifest.name] = manifest

    def register_op(self, op: CustomOpSpec) -> None:
        if op.name in TRUSTED_BOUNDARY_NAMES:
            raise ExtensionTrustError(f"Cannot register op under trusted name {op.name!r}")
        self._ops[op.name] = op

    def register_type(self, typ: CustomTypeSpec) -> None:
        self._types[typ.name] = typ

    def register_monoid(self, m: MonoidSpec) -> None:
        self._monoids[m.name] = m

    def register_semiring(self, sr: SemiringSpec) -> None:
        self._semirings[sr.name] = sr

    def register_macro(self, macro: HygienicMacro) -> None:
        self._macros[macro.name] = macro

    def register_pass(self, p: CompilerPassSpec) -> None:
        self._passes[p.name] = p

    def register_lowering(self, low: CustomLoweringSpec) -> None:
        self._lowerings[(low.target, low.name)] = low

    def get_op(self, name: str) -> CustomOpSpec:
        if name not in self._ops:
            raise ExtensionError(f"Unknown extension op {name!r}")
        return self._ops[name]

    def get_type(self, name: str) -> CustomTypeSpec:
        if name not in self._types:
            raise ExtensionError(f"Unknown extension type {name!r}")
        return self._types[name]

    def get_macro(self, name: str) -> HygienicMacro:
        if name not in self._macros:
            raise ExtensionError(f"Unknown extension macro {name!r}")
        return self._macros[name]

    def resolve_pass_order(self, pass_names: Optional[Sequence[str]] = None) -> List[CompilerPassSpec]:
        """Topologically order requested compiler passes, rejecting missing deps and cycles."""
        selected = list(pass_names) if pass_names is not None else sorted(self._passes.keys())
        for pn in selected:
            if pn not in self._passes:
                raise ExtensionError(f"Unknown compiler pass {pn!r}")

        # Expand transitive dependencies
        needed: Set[str] = set()

        def _collect(pn: str) -> None:
            if pn in needed:
                return
            if pn not in self._passes:
                raise ExtensionError(f"Missing pass dependency {pn!r}")
            needed.add(pn)
            for dep in self._passes[pn].depends_on:
                _collect(dep)

        for pn in selected:
            _collect(pn)

        # Kahn's topological sort with deterministic alphabetical tie-breaking
        phase_rank = {"pre_opt": 0, "opt": 1, "schedule": 2, "lowering": 3}
        in_deg: Dict[str, int] = {n: 0 for n in needed}
        children: Dict[str, List[str]] = {n: [] for n in needed}
        for n in needed:
            for dep in self._passes[n].depends_on:
                in_deg[n] += 1
                children[dep].append(n)

        ready = sorted([n for n, d in in_deg.items() if d == 0], key=lambda x: (phase_rank[self._passes[x].phase], x))
        order: List[CompilerPassSpec] = []
        while ready:
            cur = ready.pop(0)
            order.append(self._passes[cur])
            for ch in children[cur]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    ready.append(ch)
                    ready.sort(key=lambda x: (phase_rank[self._passes[x].phase], x))

        if len(order) != len(needed):
            raise ExtensionError("Cyclic dependency detected among registered compiler passes")
        return order

    def run_pass_pipeline(
        self,
        program: Union[str, BeanProgram],
        pass_names: Optional[Sequence[str]] = None,
        *,
        certify_lean: bool = False,
        arithmetic_model: str = "real_algebraic",
    ) -> PassPipelineReport:
        """Execute ordered extension passes on a BeanProgram with optional independent Lean 4 certification!"""
        in_prog = parse_bean_source(program) if isinstance(program, str) else program
        typecheck_program(in_prog)
        ordered = self.resolve_pass_order(pass_names)

        cur = in_prog
        executed: List[str] = []
        per_changed: List[Tuple[str, bool]] = []
        unverified: List[str] = []

        for pspec in ordered:
            before_src = format_bean(cur)
            if pspec.metaprogram is not None:
                res = eval_metaprogram(pspec.metaprogram, cur)
                cur = res.output_program
                ch = res.changed
            else:
                assert pspec.transform_fn is not None
                cur = pspec.transform_fn(cur)
                typecheck_program(cur)
                ch = format_bean(cur) != before_src
            executed.append(pspec.name)
            per_changed.append((pspec.name, ch))
            if pspec.verification_status != ExtensionVerificationStatus.LEAN_CERTIFIED:
                unverified.append(pspec.name)

        lean_ok = False
        v_detail = "Not certified in Lean (certify_lean=False); registration alone never confers formal proof"
        if certify_lean:
            import bean_equiv
            eq = bean_equiv.prove_equivalence(
                in_prog,
                cur,
                arithmetic_model=arithmetic_model,
            )
            lean_ok = bool(eq.verified)
            v_detail = f"Independent Lean 4 verifier status={eq.status.value}, verified={eq.verified}"

        return PassPipelineReport(
            input_program=in_prog,
            output_program=cur,
            executed_passes=tuple(executed),
            per_pass_changed=tuple(per_changed),
            unverified_passes_run=tuple(unverified),
            lean_verified_end_to_end=lean_ok,
            verification_detail=v_detail,
        )

    def export_metaprogram_bundle(self) -> str:
        """Reproducibly serialize manifests and Bean-written metaprogram passes with SHA-256 integrity."""
        body = {
            "api_version": EXT_API_VERSION,
            "manifests": {k: v.to_dict() for k, v in sorted(self._manifests.items())},
            "metaprogram_passes": {
                k: {
                    "phase": v.phase,
                    "depends_on": list(v.depends_on),
                    "metaprogram": json.loads(v.metaprogram.to_json()),
                }
                for k, v in sorted(self._passes.items())
                if v.metaprogram is not None
            },
        }
        sha = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
        return json.dumps({"bundle": body, "sha256": sha}, sort_keys=True, indent=2)

    @staticmethod
    def load_metaprogram_bundle(bundle_json: str) -> "ExtensionRegistry":
        raw = json.loads(bundle_json)
        body = raw["bundle"]
        expected = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
        if raw.get("sha256") != expected:
            raise ExtensionTrustError("Corrupted extension bundle: SHA-256 mismatch")
        if body.get("api_version") != EXT_API_VERSION:
            raise ExtensionError(f"Unsupported bundle api_version {body.get('api_version')!r}")

        reg = ExtensionRegistry()
        # Load manifests in dependency order
        pending = dict(body.get("manifests", {}))
        while pending:
            progressed = False
            for name in sorted(list(pending.keys())):
                md = pending[name]
                if all(d in reg._manifests for d in md.get("dependencies", [])):
                    reg.register_extension(
                        ExtensionManifest(
                            name=md["name"],
                            version=md["version"],
                            api_version=md["api_version"],
                            dependencies=tuple(md.get("dependencies", [])),
                            supported_targets=tuple(md.get("supported_targets", ["cpu"])),
                            effects=tuple(md.get("effects", ["pure"])),
                            verification_status=ExtensionVerificationStatus(md["verification_status"]),
                            lean_proof_ref=md.get("lean_proof_ref"),
                            description=md.get("description", ""),
                        )
                    )
                    del pending[name]
                    progressed = True
            if not progressed:
                raise ExtensionError(f"Unresolvable extension dependencies: {sorted(pending.keys())}")

        for pname, pd in body.get("metaprogram_passes", {}).items():
            mp = BeanMetaprogram.from_json(json.dumps(pd["metaprogram"]))
            reg.register_pass(
                CompilerPassSpec(
                    name=pname,
                    phase=pd["phase"],
                    depends_on=tuple(pd.get("depends_on", [])),
                    metaprogram=mp,
                )
            )
        return reg
