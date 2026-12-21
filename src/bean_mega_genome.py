"""Bean v0.4 Hierarchical Evolvable Megakernel Genomes (`bean_mega_genome.py`).

Compact, bounded, versioned, deterministic, serialisable genome & schema
spanning:
  - per-tile schedules (referencing each op's `ScheduleSchema`),
  - fusion groups (`independent` | `partial_fusion` | `full_mega`) and per-edge
    `tile_local` vs `tile_dep` fusion toggles,
  - resource envelopes (`block_threads`, `max_regs`, `max_smem_bytes`, `zero_spill`),
  - task ordering, worker CTA allocation, and scheduling policy
    (`static` | `dynamic_ready` | `work_steal`),
  - buffer reuse (`arena_best_fit` | `arena_first_fit` | `unaliased`),
    L2 residency preference, synchronisation strategy, layer-loop policy, and
    recomputation flags.

Design invariants:
  - Separates mathematical semantics (in `MegaGraph`) from hardware execution
    decisions (in `MegaGenome`).
  - Canonicalisation zeroes conditionally inactive coordinates so equivalent
    execution plans share an identical deterministic `canonical_fingerprint`.
  - Pre-compilation legality validation returns structured rejection reasons
    mapped directly to affected genome coordinate indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from bean_mega_ir import MegaEdge, MegaGraph


MEGA_GENOME_VERSION: int = 1

PARTITION_MODES: Tuple[str, ...] = ("full_mega", "partial_fusion", "independent")
SCHEDULING_POLICIES: Tuple[str, ...] = ("static", "dynamic_ready", "work_steal")
TASK_ORDERINGS: Tuple[str, ...] = ("topological", "critical_path", "stage_grouped")
NUM_CTA_MODES: Tuple[str, ...] = ("auto_1x_sm", "auto_2x_sm", "half_sm", "fixed_16", "fixed_32", "fixed_64")
MEMORY_STRATEGIES: Tuple[str, ...] = ("arena_best_fit", "arena_first_fit", "unaliased")
SYNC_STRATEGIES: Tuple[str, ...] = ("gpu_acquire_release", "fallback_multikernel")
RECOMPUTE_POLICIES: Tuple[str, ...] = ("none", "large_activations")
ENVELOPE_THREADS: Tuple[int, ...] = (128, 256, 512)
ENVELOPE_MAX_REGS: Tuple[int, ...] = (64, 96, 128, 168, 255)
ENVELOPE_MAX_SMEM: Tuple[int, ...] = (32768, 49152, 65536, 98304)


@dataclass(frozen=True)
class MegaKnobSpec:
    """Single bounded discrete coordinate in a `MegaGenomeSchema`."""

    index: int
    name: str
    category: str                               # 'partition' | 'envelope' | 'scheduler' | 'memory' | 'edge' | 'tile' | 'layer'
    choices: Tuple[Any, ...]
    op_name: Optional[str] = None
    edge_id: Optional[str] = None
    description: str = ""

    @property
    def cardinality(self) -> int:
        return len(self.choices)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "category": self.category,
            "choices": list(self.choices),
            "op_name": self.op_name,
            "edge_id": self.edge_id,
            "description": self.description,
        }


@dataclass(frozen=True)
class LegalityRejection:
    """Structured legality rejection mapped back to affected genome coordinates."""

    code: str
    message: str
    affected_coords: Tuple[int, ...]
    affected_knobs: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "affected_coords": list(self.affected_coords),
            "affected_knobs": list(self.affected_knobs),
        }


@dataclass(frozen=True)
class LegalityReport:
    legal: bool
    rejections: Tuple[LegalityRejection, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "legal": self.legal,
            "rejections": [r.to_dict() for r in self.rejections],
        }


@dataclass(frozen=True)
class MegaGenomeConfig:
    """Decoded, strongly typed megakernel execution configuration."""

    partition_mode: str                         # 'full_mega' | 'partial_fusion' | 'independent'
    block_threads: int
    max_regs: int
    max_smem_bytes: int
    zero_spill: bool
    scheduling_policy: str                      # 'static' | 'dynamic_ready' | 'work_steal'
    task_ordering: str                          # 'topological' | 'critical_path' | 'stage_grouped'
    num_cta_mode: str                           # NUM_CTA_MODES
    memory_strategy: str                        # MEMORY_STRATEGIES
    l2_persist_weights: bool
    sync_strategy: str                          # SYNC_STRATEGIES
    recompute_policy: str                       # RECOMPUTE_POLICIES
    layer_sync_per_layer: bool
    edge_kinds: Dict[str, str]                  # edge_id -> 'tile_local' | 'tile_dep'
    tile_schedules: Dict[str, Tuple[int, ...]]  # op_name -> per-tile schedule vector
    version: int = MEGA_GENOME_VERSION

    def resolve_num_ctas(self, sm_count: int) -> int:
        sm = max(1, int(sm_count))
        if self.num_cta_mode == "auto_1x_sm":
            return sm
        if self.num_cta_mode == "auto_2x_sm":
            return sm * 2
        if self.num_cta_mode == "half_sm":
            return max(1, sm // 2)
        if self.num_cta_mode == "fixed_16":
            return min(16, sm * 2)
        if self.num_cta_mode == "fixed_32":
            return min(32, sm * 2)
        if self.num_cta_mode == "fixed_64":
            return min(64, sm * 2)
        return sm

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "partition_mode": self.partition_mode,
            "block_threads": self.block_threads,
            "max_regs": self.max_regs,
            "max_smem_bytes": self.max_smem_bytes,
            "zero_spill": self.zero_spill,
            "scheduling_policy": self.scheduling_policy,
            "task_ordering": self.task_ordering,
            "num_cta_mode": self.num_cta_mode,
            "memory_strategy": self.memory_strategy,
            "l2_persist_weights": self.l2_persist_weights,
            "sync_strategy": self.sync_strategy,
            "recompute_policy": self.recompute_policy,
            "layer_sync_per_layer": self.layer_sync_per_layer,
            "edge_kinds": dict(sorted(self.edge_kinds.items())),
            "tile_schedules": {k: list(v) for k, v in sorted(self.tile_schedules.items())},
        }


@dataclass(frozen=True)
class MegaGenome:
    """Versioned, serialisable megakernel genome vector."""

    graph_name: str
    q: Tuple[int, ...]
    version: int = MEGA_GENOME_VERSION
    schema_fingerprint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "graph_name": self.graph_name,
            "schema_fingerprint": self.schema_fingerprint,
            "q": list(self.q),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MegaGenome":
        v = int(d.get("version", MEGA_GENOME_VERSION))
        if v != MEGA_GENOME_VERSION:
            raise ValueError(f"Unsupported MegaGenome version {v}")
        return cls(
            graph_name=str(d["graph_name"]),
            q=tuple(int(x) for x in d["q"]),
            version=v,
            schema_fingerprint=str(d.get("schema_fingerprint", "")),
        )

    @classmethod
    def from_json(cls, text: str) -> "MegaGenome":
        return cls.from_dict(json.loads(text))


class MegaGenomeSchema:
    """Hierarchical schema for constructing, canonicalising, checking, and decoding `MegaGenome`s."""

    def __init__(
        self,
        graph_name: str,
        knobs: Sequence[MegaKnobSpec],
        *,
        tile_knob_slices: Dict[str, Tuple[int, int]],
        edge_knob_indices: Dict[str, int],
        edge_grid_compatible: Dict[str, bool],
        has_layer_loops: bool,
    ) -> None:
        self.graph_name = graph_name
        self.knobs: Tuple[MegaKnobSpec, ...] = tuple(knobs)
        self._by_name: Dict[str, MegaKnobSpec] = {k.name: k for k in self.knobs}
        self.tile_knob_slices = dict(tile_knob_slices)
        self.edge_knob_indices = dict(edge_knob_indices)
        self.edge_grid_compatible = dict(edge_grid_compatible)
        self.has_layer_loops = has_layer_loops

    @property
    def num_coords(self) -> int:
        return len(self.knobs)

    @property
    def bounds(self) -> Tuple[int, ...]:
        return tuple(k.cardinality for k in self.knobs)

    def schema_fingerprint(self) -> str:
        payload = {
            "version": MEGA_GENOME_VERSION,
            "graph_name": self.graph_name,
            "knobs": [k.to_dict() for k in self.knobs],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]

    @classmethod
    def derive(
        cls,
        graph: MegaGraph,
        *,
        op_schedule_bounds: Optional[Dict[str, Sequence[Sequence[Any]]]] = None,
        max_smem_hw: int = 98304,
    ) -> "MegaGenomeSchema":
        """Derive a bounded hierarchical `MegaGenomeSchema` from a `MegaGraph`.

        `op_schedule_bounds`: optional mapping `op_name -> list of choice tuples`
        for each op's per-tile schedule coordinates (derived from `ScheduleSchema`).
        """
        graph.validate()
        nmap = graph.node_map()
        smem_choices = tuple(x for x in ENVELOPE_MAX_SMEM if x <= max(max_smem_hw, 49152))
        if not smem_choices:
            smem_choices = (49152,)

        knobs: List[MegaKnobSpec] = []

        def _add(name: str, cat: str, choices: Sequence[Any], *, op_name: Optional[str] = None,
                 edge_id: Optional[str] = None, desc: str = "") -> int:
            idx = len(knobs)
            knobs.append(
                MegaKnobSpec(
                    index=idx,
                    name=name,
                    category=cat,
                    choices=tuple(choices),
                    op_name=op_name,
                    edge_id=edge_id,
                    description=desc,
                )
            )
            return idx

        _add("partition_mode", "partition", PARTITION_MODES, desc="Full mega, partial fusion, or independent kernels")
        _add("envelope.block_threads", "envelope", ENVELOPE_THREADS, desc="Uniform CTA thread count")
        _add("envelope.max_regs", "envelope", ENVELOPE_MAX_REGS, desc="Target register budget per thread")
        _add("envelope.max_smem_bytes", "envelope", smem_choices, desc="Dynamic SMEM budget per CTA")
        _add("envelope.zero_spill", "envelope", (True, False), desc="Require zero local-memory spills")
        _add("sched.policy", "scheduler", SCHEDULING_POLICIES, desc="Persistent worker scheduling strategy")
        _add("sched.task_ordering", "scheduler", TASK_ORDERINGS, desc="Static task table ordering heuristic")
        _add("sched.num_cta_mode", "scheduler", NUM_CTA_MODES, desc="Persistent CTA allocation")
        _add("mem.strategy", "memory", MEMORY_STRATEGIES, desc="Scratch arena packing strategy")
        _add("mem.l2_persist_weights", "memory", (False, True), desc="Advisory L2 residency hint for weights")
        _add("sync.strategy", "scheduler", SYNC_STRATEGIES, desc="Cross-CTA synchronisation mode")
        _add("mem.recompute_policy", "memory", RECOMPUTE_POLICIES, desc="Optional activation recomputation")
        _add("layer.sync_per_layer", "layer", (True, False), desc="Cross-layer barrier policy")

        edge_knob_indices: Dict[str, int] = {}
        edge_grid_compat: Dict[str, bool] = {}
        for e in sorted(graph.edges, key=lambda x: x.edge_id):
            compat = (nmap[e.src_node].grid_dims == nmap[e.dst_node].grid_dims)
            edge_grid_compat[e.edge_id] = compat
            default_choices = ("tile_local", "tile_dep") if e.kind == "tile_local" else ("tile_dep", "tile_local")
            edge_knob_indices[e.edge_id] = _add(
                f"edge.{e.edge_id}.kind",
                "edge",
                default_choices,
                edge_id=e.edge_id,
                desc=f"Fusion kind for edge {e.src_node}->{e.dst_node}",
            )

        tile_slices: Dict[str, Tuple[int, int]] = {}
        unique_ops = graph.unique_op_nodes()
        op_bounds = op_schedule_bounds or {}
        for op_name in sorted(unique_ops.keys()):
            start = len(knobs)
            per_op = op_bounds.get(op_name, ())
            for k_i, ch in enumerate(per_op):
                _add(
                    f"tile.{op_name}.q{k_i}",
                    "tile",
                    tuple(ch),
                    op_name=op_name,
                    desc=f"Per-tile schedule knob {k_i} for {op_name}",
                )
            end = len(knobs)
            tile_slices[op_name] = (start, end)

        return cls(
            graph_name=graph.name,
            knobs=knobs,
            tile_knob_slices=tile_slices,
            edge_knob_indices=edge_knob_indices,
            edge_grid_compatible=edge_grid_compat,
            has_layer_loops=bool(graph.layer_loops),
        )

    def default_vector(self) -> Tuple[int, ...]:
        return tuple(0 for _ in self.knobs)

    def default_genome(self) -> MegaGenome:
        return MegaGenome(
            graph_name=self.graph_name,
            q=self.default_vector(),
            schema_fingerprint=self.schema_fingerprint(),
        )

    def _val(self, q: Sequence[int], name: str) -> Any:
        k = self._by_name[name]
        idx = int(q[k.index])
        if idx < 0 or idx >= k.cardinality:
            raise ValueError(f"Coordinate {k.index} ({name}) out of bounds: {idx} not in [0, {k.cardinality})")
        return k.choices[idx]

    def active_coord_mask(self, q: Sequence[int]) -> Tuple[bool, ...]:
        """Return boolean mask of conditionally active coordinates for genome `q`."""
        if len(q) != self.num_coords:
            raise ValueError(f"Expected {self.num_coords} coordinates, got {len(q)}")
        part = self._val(q, "partition_mode")
        sync_s = self._val(q, "sync.strategy")
        is_mega = (part != "independent") and (sync_s != "fallback_multikernel")
        sched_pol = self._val(q, "sched.policy") if is_mega else "static"

        active: List[bool] = [True] * self.num_coords
        for k in self.knobs:
            if k.name in ("sched.policy", "sched.num_cta_mode", "sync.strategy"):
                active[k.index] = (part != "independent")
            elif k.name == "sched.task_ordering":
                active[k.index] = is_mega and (sched_pol in ("static", "dynamic_ready"))
            elif k.name in ("envelope.block_threads", "envelope.max_regs", "envelope.max_smem_bytes", "envelope.zero_spill"):
                active[k.index] = (part != "independent")
            elif k.name == "layer.sync_per_layer":
                active[k.index] = self.has_layer_loops and is_mega
            elif k.category == "edge":
                assert k.edge_id is not None
                # Only grid-compatible edges under non-independent mode can toggle tile_local vs tile_dep
                active[k.index] = (part != "independent") and self.edge_grid_compatible.get(k.edge_id, False)
        return tuple(active)

    def canonicalise(self, q: Sequence[int]) -> Tuple[int, ...]:
        """Zero out conditionally inactive coordinates to guarantee unique canonical vectors."""
        if len(q) != self.num_coords:
            raise ValueError(f"Expected {self.num_coords} coordinates, got {len(q)}")
        # Clamp/validate first
        out = [int(x) for x in q]
        for k in self.knobs:
            if out[k.index] < 0 or out[k.index] >= k.cardinality:
                raise ValueError(f"Coordinate {k.index} ({k.name}) value {out[k.index]} out of [0, {k.cardinality})")
        mask = self.active_coord_mask(out)
        for i, is_act in enumerate(mask):
            if not is_act:
                out[i] = 0
        # Second pass in case resetting sync.strategy changed downstream activity
        mask2 = self.active_coord_mask(out)
        for i, is_act in enumerate(mask2):
            if not is_act:
                out[i] = 0
        return tuple(out)

    def canonical_fingerprint(self, q: Sequence[int]) -> str:
        """Deterministic fingerprint over canonicalised genome + schema."""
        cq = self.canonicalise(q)
        payload = {
            "version": MEGA_GENOME_VERSION,
            "schema": self.schema_fingerprint(),
            "q": list(cq),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def decode(self, q: Sequence[int]) -> MegaGenomeConfig:
        cq = self.canonicalise(q)
        edge_kinds: Dict[str, str] = {}
        for eid, idx in self.edge_knob_indices.items():
            edge_kinds[eid] = str(self.knobs[idx].choices[cq[idx]])
        tile_scheds: Dict[str, Tuple[int, ...]] = {}
        for op_name, (lo, hi) in self.tile_knob_slices.items():
            tile_scheds[op_name] = tuple(int(cq[i]) for i in range(lo, hi))
        return MegaGenomeConfig(
            partition_mode=str(self._val(cq, "partition_mode")),
            block_threads=int(self._val(cq, "envelope.block_threads")),
            max_regs=int(self._val(cq, "envelope.max_regs")),
            max_smem_bytes=int(self._val(cq, "envelope.max_smem_bytes")),
            zero_spill=bool(self._val(cq, "envelope.zero_spill")),
            scheduling_policy=str(self._val(cq, "sched.policy")),
            task_ordering=str(self._val(cq, "sched.task_ordering")),
            num_cta_mode=str(self._val(cq, "sched.num_cta_mode")),
            memory_strategy=str(self._val(cq, "mem.strategy")),
            l2_persist_weights=bool(self._val(cq, "mem.l2_persist_weights")),
            sync_strategy=str(self._val(cq, "sync.strategy")),
            recompute_policy=str(self._val(cq, "mem.recompute_policy")),
            layer_sync_per_layer=bool(self._val(cq, "layer.sync_per_layer")),
            edge_kinds=edge_kinds,
            tile_schedules=tile_scheds,
        )

    def check_legality(
        self,
        q: Sequence[int],
        *,
        max_smem_per_block_hw: int = 101376,
        max_regs_per_block_hw: int = 65536,
        max_threads_per_cta_hw: int = 1024,
        sm_count_hw: int = 82,
        max_blocks_per_sm_hw: int = 16,
    ) -> LegalityReport:
        """Validate genome coordinates & hardware feasibility with structured coordinate mapping."""
        rejections: List[LegalityRejection] = []
        if len(q) != self.num_coords:
            return LegalityReport(
                legal=False,
                rejections=(
                    LegalityRejection(
                        code="WRONG_LENGTH",
                        message=f"Expected {self.num_coords} coordinates, got {len(q)}",
                        affected_coords=(),
                        affected_knobs=(),
                    ),
                ),
            )
        for k in self.knobs:
            v = int(q[k.index])
            if v < 0 or v >= k.cardinality:
                rejections.append(
                    LegalityRejection(
                        code="OUT_OF_RANGE",
                        message=f"Knob {k.name} value {v} not in [0, {k.cardinality})",
                        affected_coords=(k.index,),
                        affected_knobs=(k.name,),
                    )
                )
        if rejections:
            return LegalityReport(legal=False, rejections=tuple(rejections))

        cfg = self.decode(q)
        k_thr = self._by_name["envelope.block_threads"]
        k_reg = self._by_name["envelope.max_regs"]
        k_smem = self._by_name["envelope.max_smem_bytes"]
        k_cta = self._by_name["sched.num_cta_mode"]
        k_pol = self._by_name["sched.policy"]

        if cfg.partition_mode != "independent":
            if cfg.block_threads > max_threads_per_cta_hw:
                rejections.append(
                    LegalityRejection(
                        code="THREADS_EXCEED_HW",
                        message=f"block_threads={cfg.block_threads} > hw max {max_threads_per_cta_hw}",
                        affected_coords=(k_thr.index,),
                        affected_knobs=(k_thr.name,),
                    )
                )
            if cfg.block_threads * cfg.max_regs > max_regs_per_block_hw:
                rejections.append(
                    LegalityRejection(
                        code="REG_FILE_EXCEED_BLOCK",
                        message=f"block_threads({cfg.block_threads}) * max_regs({cfg.max_regs}) > {max_regs_per_block_hw}",
                        affected_coords=(k_thr.index, k_reg.index),
                        affected_knobs=(k_thr.name, k_reg.name),
                    )
                )
            if cfg.max_smem_bytes > max_smem_per_block_hw:
                rejections.append(
                    LegalityRejection(
                        code="SMEM_EXCEED_HW",
                        message=f"max_smem_bytes={cfg.max_smem_bytes} > hw opt-in {max_smem_per_block_hw}",
                        affected_coords=(k_smem.index,),
                        affected_knobs=(k_smem.name,),
                    )
                )
            # Check persistent cooperative residency upper bound for static cross-CTA schedules
            req_ctas = cfg.resolve_num_ctas(sm_count_hw)
            max_res_by_regs = max(1, max_regs_per_block_hw // max(1, cfg.block_threads * cfg.max_regs))
            max_res_by_smem = max(1, max_smem_per_block_hw // max(1, cfg.max_smem_bytes))
            max_blks_sm = min(max_blocks_per_sm_hw, max_res_by_regs, max_res_by_smem)
            max_resident_grid = max_blks_sm * max(1, sm_count_hw)
            if cfg.sync_strategy == "gpu_acquire_release" and cfg.scheduling_policy == "static" and req_ctas > max_resident_grid:
                rejections.append(
                    LegalityRejection(
                        code="STATIC_RESIDENCY_OVERCOMMIT",
                        message=(
                            f"Static persistent schedule requests {req_ctas} CTAs > estimated max resident "
                            f"{max_resident_grid} ({max_blks_sm}/SM * {sm_count_hw} SMs)"
                        ),
                        affected_coords=(k_cta.index, k_pol.index, k_thr.index, k_reg.index, k_smem.index),
                        affected_knobs=(k_cta.name, k_pol.name, k_thr.name, k_reg.name, k_smem.name),
                    )
                )
            # Validate edge tile_local requests against grid compatibility
            for eid, ekind in cfg.edge_kinds.items():
                if ekind == "tile_local" and not self.edge_grid_compatible.get(eid, False):
                    ek = self.knobs[self.edge_knob_indices[eid]]
                    rejections.append(
                        LegalityRejection(
                            code="TILE_LOCAL_GRID_MISMATCH",
                            message=f"Edge {eid!r} requests tile_local fusion across mismatched logical grids",
                            affected_coords=(ek.index,),
                            affected_knobs=(ek.name,),
                        )
                    )

        return LegalityReport(legal=(len(rejections) == 0), rejections=tuple(rejections))

    def mutate(
        self,
        q: Sequence[int],
        rng: random.Random,
        *,
        num_edits: int = 1,
        active_only: bool = True,
    ) -> Tuple[int, ...]:
        """Apply `num_edits` bounded discrete mutations (respecting active knobs when requested)."""
        cur = list(self.canonicalise(q))
        for _ in range(max(1, num_edits)):
            mask = self.active_coord_mask(cur)
            candidates = [
                k.index for k in self.knobs
                if k.cardinality > 1 and (not active_only or mask[k.index])
            ]
            if not candidates:
                break
            idx = rng.choice(candidates)
            card = self.knobs[idx].cardinality
            old = cur[idx]
            choices = [c for c in range(card) if c != old]
            cur[idx] = rng.choice(choices)
        return self.canonicalise(cur)
