"""Composable algorithm and schedule transformation interfaces for Bean v0.6.

Provides a unified, orthogonal public API allowing external users and external
optimisation systems to independently or jointly manipulate:
  - Mathematical computation (`BeanProgram`)
  - Computational graph structure (`graph_stages`)
  - Numerical representation (`NumReprSpec`)
  - Precision / approximation contracts (`ApproxContract`)
  - Memory layout descriptors (`layout_spec`)
  - Sparsity & routing configurations (`sparsity_spec`)
  - Computational lifetimes (`LifetimeGraph`)
  - Execution schedules (`ScheduleSchema` + semantic knob map)
  - Target-specific lowering decisions (`target`, `lowering_options`)

Zero hardcoded evolutionary search, population strategy, scheduler, or fitness
function. Every primitive is deterministic, seedable, and exposes independent
mathematical and execution identities (`IdentitySpectrum`).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import bean_approx as ap
import bean_ast as ast
import bean_cost as cost
import bean_emit as emit
import bean_introspect as intro
import bean_lifetime as lt
import bean_lower as lower
import bean_numrepr as nr
import bean_sched as sched_mod
from bean_typecheck import TypedProgram, typecheck_program


def _to_program(prog_or_src: Union[str, ast.BeanProgram]) -> ast.BeanProgram:
    if isinstance(prog_or_src, str):
        return ast.parse_bean_source(prog_or_src)
    return prog_or_src


def _node_role_prefix(node_id: str) -> str:
    m = re.match(r"^([a-zA-Z_]+)", node_id)
    return m.group(1) if m else "node"


def _schema_knob_key(knob: Any) -> str:
    return f"{knob.node_id}.{knob.field}"


# ---------------------------------------------------------------------------
# 1. Unified Composable Artifact
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputationalArtifact:
    """Unified, immutable-by-default composition of mathematical computation,
    graph structure, numerical representation, precision contract, memory layout,
    sparsity, computational lifetimes, execution schedule, and target lowering."""

    program: ast.BeanProgram
    target: str = "cuda"
    schedule: Dict[str, Any] = field(default_factory=dict)
    graph_stages: Tuple[str, ...] = ()
    numrepr: Optional[nr.NumReprSpec] = None
    approx_contract: Optional[ap.ApproxContract] = None
    layout_spec: Dict[str, Any] = field(default_factory=dict)
    sparsity_spec: Dict[str, Any] = field(default_factory=dict)
    lifetime_graph: Optional[lt.LifetimeGraph] = None
    lowering_options: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_source(
        cls,
        source: str,
        *,
        target: str = "cuda",
        schedule: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> "ComputationalArtifact":
        prog = ast.parse_bean_source(source)
        typed = typecheck_program(prog)
        schema = sched_mod.derive_schedule_schema(typed, target)
        default_sched = schema.unpack(schema.default_vector())
        if schedule:
            default_sched.update(dict(schedule))
        return cls(
            program=prog,
            target=target,
            schedule=default_sched,
            graph_stages=kwargs.pop("graph_stages", (prog.name,)),
            **kwargs,
        )

    def typed(self) -> TypedProgram:
        return typecheck_program(self.program)

    def schema(self) -> sched_mod.ScheduleSchema:
        return sched_mod.derive_schedule_schema(self.typed(), self.target)

    def schedule_vector(self) -> List[int]:
        sc = self.schema()
        vec = list(sc.default_vector())
        for idx, k in enumerate(sc.knobs):
            key = _schema_knob_key(k)
            if key in self.schedule and self.schedule[key] in k.values:
                vec[idx] = k.values.index(self.schedule[key])
        return sc.normalize_vector(vec)

    # Orthogonal functional updaters
    def with_program(self, program: Union[str, ast.BeanProgram]) -> "ComputationalArtifact":
        return replace(self, program=_to_program(program))

    def with_schedule(self, schedule: Mapping[str, Any]) -> "ComputationalArtifact":
        return replace(self, schedule=dict(schedule))

    def with_target(self, target: str) -> "ComputationalArtifact":
        typed = self.typed()
        sc = sched_mod.derive_schedule_schema(typed, target)
        return replace(self, target=target, schedule=sc.unpack(sc.default_vector()))

    def with_numrepr(self, spec: Optional[nr.NumReprSpec]) -> "ComputationalArtifact":
        return replace(self, numrepr=spec)

    def with_approx_contract(self, contract: Optional[ap.ApproxContract]) -> "ComputationalArtifact":
        return replace(self, approx_contract=contract)

    def with_layout(self, layout_spec: Mapping[str, Any]) -> "ComputationalArtifact":
        return replace(self, layout_spec=dict(layout_spec))

    def with_sparsity(self, sparsity_spec: Mapping[str, Any]) -> "ComputationalArtifact":
        return replace(self, sparsity_spec=dict(sparsity_spec))

    def with_lifetime(self, lifetime_graph: Optional[lt.LifetimeGraph]) -> "ComputationalArtifact":
        return replace(self, lifetime_graph=lifetime_graph)

    def with_lowering_options(self, options: Mapping[str, Any]) -> "ComputationalArtifact":
        return replace(self, lowering_options=dict(options))

    def full_spectrum(self, *, compile_cuda: bool = False, cuda_arch: Optional[str] = None) -> intro.IdentitySpectrum:
        rep = intro.introspect_bean(
            self.program,
            target=self.target,
            schedule_vec=self.schedule_vector(),
            compile_cuda=compile_cuda,
            cuda_arch=cuda_arch,
        )
        return rep.identities

    def math_identity(self) -> str:
        return intro.canonicalize_program_ast(self.program)["canonical_ast_sha256"]

    def execution_identity(self, *, compile_cuda: bool = False, cuda_arch: Optional[str] = None) -> str:
        spec = self.full_spectrum(compile_cuda=compile_cuda, cuda_arch=cuda_arch)
        return spec.compiled_exec_sha256 or spec.backend_source_sha256 or spec.schedule_sha256


# ---------------------------------------------------------------------------
# 2. Schedule Introspection, Legal Enumeration & Hardware Requirements
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduleDimensionInfo:
    key: str
    node_id: str
    role: str
    field: str
    legal_values: Tuple[Any, ...]
    default_value: Any
    current_value: Any
    scope: str
    is_active: bool
    conditional_valid: bool
    conditional_note: str
    hardware_requirement: str


def _knob_hardware_requirement(knob: Any, value: Any) -> Tuple[bool, str, str]:
    """Return `(conditional_valid, conditional_note, hardware_requirement)`."""
    fld = str(knob.field)
    if "tma" in fld or "wgmma" in fld:
        return True, "Requires Hopper+ TMA/WGMMA hardware when enabled.", "sm_90+"
    if "tc" in fld or "mma" in fld:
        return True, "Tensor Core MMA schedule knob.", "sm_80+"
    if fld == "subwarp_threads":
        if value not in (0, 4, 8, 16, 32):
            return False, f"subwarp_threads={value} must be 0 or power-of-2 <= 32.", "warp_size=32"
        return True, "Valid sub-warp partition width.", "sm_70+ (warp=32)"
    if fld == "block_size":
        if isinstance(value, int) and (value < 32 or value > 1024):
            return False, f"block_size={value} outside [32, 1024].", "max_threads_per_block<=1024"
        return True, "Valid CTA thread block size.", "cuda_cta (<=1024 threads)"
    if fld == "reduce_mode" and value == "smem_tree":
        return True, "Uses shared-memory reduction tree.", "smem >= block_size * 4B"
    return True, "Always valid on target.", str(knob.scope)


def enumerate_schedule_dimensions(
    artifact_or_prog: Union[ComputationalArtifact, ast.BeanProgram, str],
    *,
    target: str = "cuda",
) -> List[ScheduleDimensionInfo]:
    """Enumerate all legal schedule dimensions, active status, conditional validity,
    and hardware requirements."""
    if isinstance(artifact_or_prog, ComputationalArtifact):
        art = artifact_or_prog
    else:
        art = ComputationalArtifact.from_source(
            artifact_or_prog if isinstance(artifact_or_prog, str) else repr(artifact_or_prog),
            target=target,
        ) if isinstance(artifact_or_prog, str) else ComputationalArtifact(
            program=artifact_or_prog,
            target=target,
            schedule=sched_mod.derive_schedule_schema(typecheck_program(artifact_or_prog), target).unpack(
                sched_mod.derive_schedule_schema(typecheck_program(artifact_or_prog), target).default_vector()
            ),
        )

    sc = art.schema()
    vec = art.schedule_vector()
    cur = sc.unpack(vec)
    rep = intro.introspect_bean(art.program, target=art.target, schedule_vec=vec)
    inactive = set(rep.inactive_schedule_knobs)

    dims: List[ScheduleDimensionInfo] = []
    for k in sc.knobs:
        key = _schema_knob_key(k)
        val = cur.get(key, k.values[k.default_idx])
        cvalid, cnote, hwreq = _knob_hardware_requirement(k, val)
        dims.append(
            ScheduleDimensionInfo(
                key=key,
                node_id=k.node_id,
                role=_node_role_prefix(k.node_id),
                field=k.field,
                legal_values=tuple(k.values),
                default_value=k.values[k.default_idx],
                current_value=val,
                scope=str(k.scope),
                is_active=(key not in inactive),
                conditional_valid=cvalid,
                conditional_note=cnote,
                hardware_requirement=hwreq,
            )
        )
    return dims


# ---------------------------------------------------------------------------
# 3. Schedule Extraction, Replacement, Deterministic Mutation & Transplantation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractedSchedule:
    target: str
    exact_knobs: Dict[str, Any]
    semantic_knobs: Dict[Tuple[str, int, str], Any]  # (role, role_ordinal, field) -> value
    source_program_name: str

    def digest(self) -> str:
        payload = {
            "target": self.target,
            "exact": self.exact_knobs,
            "semantic": [[r, o, f, v] for (r, o, f), v in sorted(self.semantic_knobs.items())],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def extract_schedule(artifact: ComputationalArtifact) -> ExtractedSchedule:
    """Extract both exact node-ID schedule bindings and node-ID-independent semantic
    role bindings `(role, ordinal, field) -> value` for cross-program transplantation."""
    sc = artifact.schema()
    cur = sc.unpack(artifact.schedule_vector())
    role_ordinals: Dict[str, Dict[str, int]] = {}
    semantic: Dict[Tuple[str, int, str], Any] = {}
    for k in sc.knobs:
        role = _node_role_prefix(k.node_id)
        rmap = role_ordinals.setdefault(role, {})
        if k.node_id not in rmap:
            rmap[k.node_id] = len(rmap)
        ordinal = rmap[k.node_id]
        key = _schema_knob_key(k)
        semantic[(role, ordinal, k.field)] = cur[key]
    return ExtractedSchedule(
        target=artifact.target,
        exact_knobs=dict(cur),
        semantic_knobs=semantic,
        source_program_name=artifact.program.name,
    )


def replace_schedule(
    artifact: ComputationalArtifact,
    new_schedule: Union[Mapping[str, Any], Sequence[int], ExtractedSchedule],
) -> ComputationalArtifact:
    """Replace an artifact's schedule with a validated, normalized schedule."""
    sc = artifact.schema()
    if isinstance(new_schedule, ExtractedSchedule):
        knobs = new_schedule.exact_knobs
    elif isinstance(new_schedule, Mapping):
        knobs = dict(new_schedule)
    else:
        vec = sc.normalize_vector(list(new_schedule))
        return artifact.with_schedule(sc.unpack(vec))

    base = sc.unpack(sc.default_vector())
    for k in sc.knobs:
        key = _schema_knob_key(k)
        if key in knobs:
            if knobs[key] not in k.values:
                raise ValueError(
                    f"Illegal schedule value {knobs[key]!r} for knob {key!r}; legal values: {k.values}"
                )
            base[key] = knobs[key]
    return artifact.with_schedule(base)


def mutate_schedule_deterministic(
    artifact: ComputationalArtifact,
    *,
    seed: int,
    n_knobs: int = 1,
) -> Tuple[ComputationalArtifact, Dict[str, Any]]:
    """Deterministically mutate `n_knobs` legal schedule dimensions using `seed`."""
    rng = random.Random(seed)
    sc = artifact.schema()
    cur = sc.unpack(artifact.schedule_vector())
    mutable_knobs = [k for k in sc.knobs if len(k.values) > 1]
    if not mutable_knobs:
        return artifact, {"changed": {}}

    chosen = rng.sample(mutable_knobs, k=min(max(1, n_knobs), len(mutable_knobs)))
    new_sched = dict(cur)
    changed: Dict[str, Tuple[Any, Any]] = {}
    for k in chosen:
        key = _schema_knob_key(k)
        old_val = new_sched[key]
        alts = [v for v in k.values if v != old_val]
        new_val = rng.choice(alts)
        new_sched[key] = new_val
        changed[key] = (old_val, new_val)

    return artifact.with_schedule(new_sched), {"seed": seed, "changed": changed}


@dataclass(frozen=True)
class ScheduleDiagnostic:
    knob: str
    status: str  # "transferred_exact" | "remapped_semantic" | "repaired_clamped" | "dropped_incompatible" | "defaulted_new"
    old_value: Any
    new_value: Any
    reason: str


@dataclass(frozen=True)
class ScheduleCompatibilityReport:
    source_program: str
    target_program: str
    target: str
    fully_compatible: bool
    repaired: bool
    compatible_fraction: float
    transferred_count: int
    remapped_count: int
    repaired_count: int
    dropped_count: int
    defaulted_count: int
    diagnostics: Tuple[ScheduleDiagnostic, ...]
    hardware_requirements: Tuple[str, ...]


def _nearest_legal_value(val: Any, legal: Sequence[Any]) -> Tuple[Any, bool]:
    if val in legal:
        return val, False
    if isinstance(val, (int, float)) and all(isinstance(v, (int, float)) for v in legal):
        nearest = min(legal, key=lambda v: abs(v - val))
        return nearest, True
    return legal[0], True


def transplant_schedule(
    source: Union[ComputationalArtifact, ExtractedSchedule],
    target_program: Union[str, ast.BeanProgram, ComputationalArtifact],
    *,
    target: Optional[str] = None,
    allow_repair: bool = True,
) -> Tuple[ComputationalArtifact, ScheduleCompatibilityReport]:
    """Transplant a schedule from `source` onto `target_program` with semantic role
    remapping, automatic repair of out-of-range values, and structured diagnostics
    for incompatible or newly introduced schedule dimensions."""
    ext = source if isinstance(source, ExtractedSchedule) else extract_schedule(source)
    tgt_name = target or ext.target
    if isinstance(target_program, ComputationalArtifact):
        tgt_prog = target_program.program
        tgt_name = target or target_program.target
    else:
        tgt_prog = _to_program(target_program)

    typed = typecheck_program(tgt_prog)
    sc = sched_mod.derive_schedule_schema(typed, tgt_name)
    new_sched: Dict[str, Any] = {}
    diagnostics: List[ScheduleDiagnostic] = []
    hw_reqs: List[str] = []

    used_source_exact: set[str] = set()
    used_source_sem: set[Tuple[str, int, str]] = set()

    role_ordinals: Dict[str, Dict[str, int]] = {}
    transferred = remapped = repaired = defaulted = 0

    for k in sc.knobs:
        key = _schema_knob_key(k)
        role = _node_role_prefix(k.node_id)
        rmap = role_ordinals.setdefault(role, {})
        if k.node_id not in rmap:
            rmap[k.node_id] = len(rmap)
        sem_key = (role, rmap[k.node_id], k.field)
        default_val = k.values[k.default_idx]

        src_val = None
        match_mode = None
        if key in ext.exact_knobs:
            src_val = ext.exact_knobs[key]
            used_source_exact.add(key)
            used_source_sem.add(sem_key)
            match_mode = "exact"
        elif sem_key in ext.semantic_knobs:
            src_val = ext.semantic_knobs[sem_key]
            used_source_sem.add(sem_key)
            match_mode = "semantic"
        else:
            # Fallback: match same (role, field) from ordinal 0 if unique
            alt_sem = (role, 0, k.field)
            if alt_sem in ext.semantic_knobs:
                src_val = ext.semantic_knobs[alt_sem]
                used_source_sem.add(alt_sem)
                match_mode = "semantic"

        if match_mode is None:
            new_sched[key] = default_val
            defaulted += 1
            diagnostics.append(
                ScheduleDiagnostic(
                    knob=key,
                    status="defaulted_new",
                    old_value=None,
                    new_value=default_val,
                    reason=f"New schedule dimension in {tgt_prog.name} not present in {ext.source_program_name}.",
                )
            )
        else:
            if src_val in k.values:
                new_sched[key] = src_val
                if match_mode == "exact":
                    transferred += 1
                    diagnostics.append(
                        ScheduleDiagnostic(
                            knob=key,
                            status="transferred_exact",
                            old_value=src_val,
                            new_value=src_val,
                            reason="Exact node-ID and value match.",
                        )
                    )
                else:
                    remapped += 1
                    diagnostics.append(
                        ScheduleDiagnostic(
                            knob=key,
                            status="remapped_semantic",
                            old_value=src_val,
                            new_value=src_val,
                            reason=f"Remapped via semantic role {sem_key}.",
                        )
                    )
            elif allow_repair:
                fixed_val, _ = _nearest_legal_value(src_val, k.values)
                new_sched[key] = fixed_val
                repaired += 1
                diagnostics.append(
                    ScheduleDiagnostic(
                        knob=key,
                        status="repaired_clamped",
                        old_value=src_val,
                        new_value=fixed_val,
                        reason=f"Value {src_val!r} illegal in target schema {k.values}; repaired to {fixed_val!r}.",
                    )
                )
            else:
                new_sched[key] = default_val
                diagnostics.append(
                    ScheduleDiagnostic(
                        knob=key,
                        status="dropped_incompatible",
                        old_value=src_val,
                        new_value=default_val,
                        reason=f"Value {src_val!r} illegal in target schema {k.values} and allow_repair=False.",
                    )
                )

        _, _, hwr = _knob_hardware_requirement(k, new_sched[key])
        if hwr not in hw_reqs:
            hw_reqs.append(hwr)

    # Record dropped source knobs that had no target counterpart (e.g., fold/reduction knobs)
    dropped = 0
    for sem_key, sval in ext.semantic_knobs.items():
        if sem_key not in used_source_sem:
            dropped += 1
            diagnostics.append(
                ScheduleDiagnostic(
                    knob=f"{sem_key[0]}[{sem_key[1]}].{sem_key[2]}",
                    status="dropped_incompatible",
                    old_value=sval,
                    new_value=None,
                    reason=f"Source knob role {sem_key} does not exist in target program {tgt_prog.name}.",
                )
            )

    total_src = max(1, len(ext.semantic_knobs))
    compat_frac = float(transferred + remapped) / float(total_src)
    fully_ok = (dropped == 0 and repaired == 0 and defaulted == 0)

    out_art = (
        target_program.with_target(tgt_name).with_schedule(new_sched)
        if isinstance(target_program, ComputationalArtifact)
        else ComputationalArtifact(
            program=tgt_prog,
            target=tgt_name,
            schedule=new_sched,
            graph_stages=(tgt_prog.name,),
        )
    )
    report = ScheduleCompatibilityReport(
        source_program=ext.source_program_name,
        target_program=tgt_prog.name,
        target=tgt_name,
        fully_compatible=fully_ok,
        repaired=(repaired > 0 or remapped > 0),
        compatible_fraction=compat_frac,
        transferred_count=transferred,
        remapped_count=remapped,
        repaired_count=repaired,
        dropped_count=dropped,
        defaulted_count=defaulted,
        diagnostics=tuple(diagnostics),
        hardware_requirements=tuple(hw_reqs),
    )
    return out_art, report


# ---------------------------------------------------------------------------
# 4. Multi-Schedule & Cross-Program Comparable Compilation Interfaces
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledVariant:
    program_name: str
    target: str
    schedule: Dict[str, Any]
    math_sha256: str
    schedule_sha256: str
    exec_sha256: str
    backend_source: Optional[str]
    lowered_ok: bool
    hardware_requirements: Tuple[str, ...]
    cost_summary: Dict[str, str]
    error: str = ""


def compile_multi_schedule(
    program_or_artifact: Union[str, ast.BeanProgram, ComputationalArtifact],
    schedules: Sequence[Union[Mapping[str, Any], Sequence[int]]],
    *,
    target: str = "cuda",
    compile_nvrtc: bool = False,
    cuda_arch: Optional[str] = None,
) -> List[CompiledVariant]:
    """Compile ONE mathematical program across multiple distinct execution schedules,
    returning independent mathematical and execution identities for each variant."""
    base = (
        program_or_artifact
        if isinstance(program_or_artifact, ComputationalArtifact)
        else ComputationalArtifact.from_source(program_or_artifact, target=target)
        if isinstance(program_or_artifact, str)
        else ComputationalArtifact(program=program_or_artifact, target=target)
    )
    base = base.with_target(target) if base.target != target else base
    math_sha = base.math_identity()
    cost_rep = cost.analyze_program_cost(base.program)
    cost_sum = {
        "fp_add_sub": cost_rep.fp_add_sub.format(),
        "fp_mul": cost_rep.fp_mul.format(),
        "gmem_reads": cost_rep.gmem_reads.format(),
        "gmem_writes": cost_rep.gmem_writes.format(),
    }

    variants: List[CompiledVariant] = []
    for sch in schedules:
        try:
            art = replace_schedule(base, sch)
            dims = enumerate_schedule_dimensions(art)
            hw_reqs = tuple(sorted({d.hardware_requirement for d in dims}))
            rep = intro.introspect_bean(
                art.program,
                target=target,
                schedule_vec=art.schedule_vector(),
                compile_cuda=(compile_nvrtc and target == "cuda"),
                cuda_arch=cuda_arch,
            )
            variants.append(
                CompiledVariant(
                    program_name=art.program.name,
                    target=target,
                    schedule=dict(art.schedule),
                    math_sha256=math_sha,
                    schedule_sha256=rep.identities.schedule_sha256,
                    exec_sha256=rep.identities.compiled_exec_sha256 or rep.identities.backend_source_sha256 or "",
                    backend_source=rep.backend_source,
                    lowered_ok=(rep.backend_source is not None),
                    hardware_requirements=hw_reqs,
                    cost_summary=cost_sum,
                )
            )
        except Exception as exc:
            variants.append(
                CompiledVariant(
                    program_name=base.program.name,
                    target=target,
                    schedule=dict(sch) if isinstance(sch, Mapping) else {},
                    math_sha256=math_sha,
                    schedule_sha256="",
                    exec_sha256="",
                    backend_source=None,
                    lowered_ok=False,
                    hardware_requirements=(),
                    cost_summary=cost_sum,
                    error=str(exc),
                )
            )
    return variants


def compile_programs_under_schedule_budget(
    programs: Sequence[Union[str, ast.BeanProgram, ComputationalArtifact]],
    *,
    target: str = "cuda",
    schedules_per_program: int = 4,
    seed: int = 0,
    compile_nvrtc: bool = False,
    cuda_arch: Optional[str] = None,
) -> Dict[str, List[CompiledVariant]]:
    """Explore multiple mathematical programs under an equal, deterministic schedule
    compilation budget (default + deterministic legal schedule mutations)."""
    out: Dict[str, List[CompiledVariant]] = {}
    for idx, p in enumerate(programs):
        art = (
            p.with_target(target)
            if isinstance(p, ComputationalArtifact)
            else ComputationalArtifact.from_source(p, target=target)
            if isinstance(p, str)
            else ComputationalArtifact(program=p, target=target).with_target(target)
        )
        scheds: List[Dict[str, Any]] = [dict(art.schedule)]
        seen_keys = {json.dumps(art.schedule, sort_keys=True)}
        for k in range(1, schedules_per_program * 4):
            if len(scheds) >= schedules_per_program:
                break
            mut_art, _ = mutate_schedule_deterministic(art, seed=seed * 1009 + idx * 97 + k, n_knobs=1)
            sk = json.dumps(mut_art.schedule, sort_keys=True)
            if sk not in seen_keys:
                seen_keys.add(sk)
                scheds.append(dict(mut_art.schedule))
        out[art.program.name] = compile_multi_schedule(
            art, scheds, target=target, compile_nvrtc=compile_nvrtc, cuda_arch=cuda_arch
        )
    return out


__all__ = [
    "ComputationalArtifact",
    "ScheduleDimensionInfo",
    "ExtractedSchedule",
    "ScheduleDiagnostic",
    "ScheduleCompatibilityReport",
    "CompiledVariant",
    "enumerate_schedule_dimensions",
    "extract_schedule",
    "replace_schedule",
    "mutate_schedule_deterministic",
    "transplant_schedule",
    "compile_multi_schedule",
    "compile_programs_under_schedule_budget",
]
