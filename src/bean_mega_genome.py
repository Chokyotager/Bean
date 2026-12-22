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

from dataclasses import dataclass, field, replace
import hashlib
import json
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from bean_mega_ir import MegaEdge, MegaGraph


MEGA_GENOME_VERSION: int = 2
MEGA_GENOME_SUPPORTED_VERSIONS: Tuple[int, ...] = (1, 2)
MEGA_GENOME_CAPABILITIES: Tuple[str, ...] = (
    "split_k_workspace",
    "smem_handoff",
    "two_phase_causal",
    "pair_bias_smem",
    "multigpu_collective",
    "resource_aware_proposals",
)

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
# Bean v0.4 megakernel-level optimisation knob domains
SPLIT_K_MODES: Tuple[str, ...] = ("workspace", "atomic")
SPLIT_K_FACTORS: Tuple[int, ...] = (1, 2, 4, 8)
SMEM_HANDOFF_POLICIES: Tuple[str, ...] = ("auto", "compact_2d", "flat", "disabled")
MULTIGPU_COLLECTIVE_ALGOS: Tuple[str, ...] = ("auto", "ring", "tree", "direct_p2p", "host_staged")
MULTIGPU_OVERLAP_CHUNKS: Tuple[int, ...] = (1, 2, 4, 8)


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
    # Bean v0.4 megakernel-level optimisation fields (backward-compatible defaults)
    split_k_mode: str = "workspace"             # 'workspace' | 'atomic'
    split_k_factors: Dict[str, int] = field(default_factory=dict)  # node_id -> 1|2|4|8
    smem_handoff_policy: str = "auto"           # 'auto' | 'compact_2d' | 'flat' | 'disabled'
    two_phase_causal: bool = False
    pair_bias_smem: bool = False
    multigpu_collective_algo: str = "auto"      # 'auto' | 'ring' | 'tree' | 'direct_p2p' | 'host_staged'
    multigpu_overlap_chunks: int = 1
    capabilities: Tuple[str, ...] = MEGA_GENOME_CAPABILITIES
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
            "capabilities": list(self.capabilities),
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
            "split_k_mode": self.split_k_mode,
            "split_k_factors": dict(sorted(self.split_k_factors.items())),
            "smem_handoff_policy": self.smem_handoff_policy,
            "two_phase_causal": self.two_phase_causal,
            "pair_bias_smem": self.pair_bias_smem,
            "multigpu_collective_algo": self.multigpu_collective_algo,
            "multigpu_overlap_chunks": self.multigpu_overlap_chunks,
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
        if v not in MEGA_GENOME_SUPPORTED_VERSIONS:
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


def _inspect_graph_v04_capabilities(graph: MegaGraph) -> Dict[str, Any]:
    """Generically inspect `MegaGraph` node ASTs for v0.4 conditional knob eligibility.

    Zero node-name hardcoding: inspects each node's parsed + typechecked Bean AST.
    """
    from bean_ast import LetStmt, ParStmt, TileFoldExpr, parse_bean_file, parse_bean_source
    from bean_p4_attn_opt import analyze_pair_bias_and_causal_ast
    from bean_typecheck import typecheck_program

    split_k_nodes: List[str] = []
    split_k_atomic_ok: Dict[str, bool] = {}
    has_causal_attn = False
    has_pair_bias_attn = False
    has_fp8_nodes = False
    fp8_dts = {"f8e4m3", "f8e5m2"}

    for node in graph.nodes:
        prog = None
        try:
            if node.bean_source:
                prog = parse_bean_source(node.bean_source)
            elif node.bean_path:
                prog = parse_bean_file(node.bean_path)
            if prog is not None and node.dtype_map:
                new_ins = [replace(p, dtype=node.dtype_map[p.name]) if p.name in node.dtype_map else p for p in prog.inputs]
                new_outs = [replace(p, dtype=node.dtype_map[p.name]) if p.name in node.dtype_map else p for p in prog.outputs]
                prog = replace(prog, inputs=new_ins, outputs=new_outs)
            if prog is None:
                continue
            tp = typecheck_program(prog)
        except Exception:
            continue

        all_p_dts = {p.dtype for p in prog.all_params()} | set(node.dtype_map.values())
        if all_p_dts & fp8_dts:
            has_fp8_nodes = True

        # Check Split-K eligibility: single contract() OR 2D par with Sum tile_fold
        is_sk_eligible = False
        if len(tp.contracts) == 1:
            is_sk_eligible = True
        else:
            # Check for 2D nested par containing a Sum tile_fold (e.g. dW training GEMM)
            body = prog.body
            if body and isinstance(body[-1], ParStmt):
                p = body[-1]
                depth = 1
                while len(p.body) == 1 and isinstance(p.body[0], ParStmt):
                    p = p.body[0]
                    depth += 1
                if depth >= 2:
                    sum_folds = [
                        st for st in p.body
                        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and st.rhs.monoid == "Sum"
                    ]
                    if len(sum_folds) == 1:
                        is_sk_eligible = True

        if is_sk_eligible:
            split_k_nodes.append(node.node_id)
            # Atomic Split-K only valid when all outputs are f32
            split_k_atomic_ok[node.node_id] = all(o.dtype == "f32" for o in prog.outputs)

        # Check Pattern-4 causal / window / PairBias AST patterns
        has_vec_fold = any(m.vec_dim is not None for m in tp.monoids.values())
        if has_vec_fold:
            try:
                p4 = analyze_pair_bias_and_causal_ast(tp)
                if p4.can_use_two_phase:
                    has_causal_attn = True
                has_true_pb = any(
                    bt.kind in ("additive_bias", "bool_mask")
                    and bt.kv_axis is not None
                    and (bt.q_axis is not None or bt.kind == "bool_mask")
                    for bt in p4.pair_bias_terms
                )
                if p4.can_use_tiled_pairbias_smem and has_true_pb:
                    has_pair_bias_attn = True
            except Exception:
                pass

    device_ids = {int(n.device_id) for n in graph.nodes}
    return {
        "split_k_eligible_nodes": tuple(sorted(split_k_nodes)),
        "split_k_atomic_ok": split_k_atomic_ok,
        "has_causal_attn": has_causal_attn,
        "has_pair_bias_attn": has_pair_bias_attn,
        "has_fp8_nodes": has_fp8_nodes,
        "inferred_num_gpus": max(1, len(device_ids)),
    }


def _resolve_hw_limits_from_spec(
    hw_spec: Optional[Any],
    *,
    max_smem_per_block_hw: int,
    max_regs_per_block_hw: int,
    max_threads_per_cta_hw: int,
    sm_count_hw: int,
    max_blocks_per_sm_hw: int,
) -> Dict[str, Any]:
    """Extract unified hardware resource & capability limits from `HardwareSpec`, `GpuHardwareInfo`, or arch string."""
    info = None
    if isinstance(hw_spec, str):
        from bean_hw import get_hardware_profile
        info = get_hardware_profile(hw_spec)
    elif hw_spec is not None:
        info = hw_spec

    if info is None:
        return {
            "arch": "unknown",
            "max_smem_per_block_hw": int(max_smem_per_block_hw),
            "max_regs_per_block_hw": int(max_regs_per_block_hw),
            "max_threads_per_cta_hw": int(max_threads_per_cta_hw),
            "sm_count_hw": int(sm_count_hw),
            "max_blocks_per_sm_hw": int(max_blocks_per_sm_hw),
            "supports_fp8_mma": True,
            "supports_tma": True,
            "supports_wgmma": True,
            "supports_nvfp4_mma": True,
            "compute_cap": 90,
        }

    return {
        "arch": str(getattr(info, "arch", "unknown")),
        "max_smem_per_block_hw": int(getattr(info, "max_smem_per_block_optin", max_smem_per_block_hw)),
        "max_regs_per_block_hw": int(getattr(info, "max_regs_per_block", max_regs_per_block_hw)),
        "max_threads_per_cta_hw": int(getattr(info, "max_threads_per_cta", max_threads_per_cta_hw)),
        "sm_count_hw": max(1, int(getattr(info, "sm_count", sm_count_hw))),
        "max_blocks_per_sm_hw": max(1, int(getattr(info, "max_blocks_per_sm", max_blocks_per_sm_hw))),
        "supports_fp8_mma": bool(getattr(info, "supports_fp8_mma", False)),
        "supports_tma": bool(getattr(info, "supports_tma", False)),
        "supports_wgmma": bool(getattr(info, "supports_wgmma", int(getattr(info, "compute_cap", 0)) >= 90)),
        "supports_nvfp4_mma": bool(getattr(info, "supports_nvfp4_mma", False)),
        "compute_cap": int(getattr(info, "compute_cap", 0)),
    }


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
        split_k_factor_indices: Optional[Dict[str, int]] = None,
        split_k_atomic_ok: Optional[Dict[str, bool]] = None,
        has_causal_attn: bool = False,
        has_pair_bias_attn: bool = False,
        has_fp8_nodes: bool = False,
        num_gpus: int = 1,
        capabilities: Tuple[str, ...] = MEGA_GENOME_CAPABILITIES,
    ) -> None:
        self.graph_name = graph_name
        self.knobs: Tuple[MegaKnobSpec, ...] = tuple(knobs)
        self._by_name: Dict[str, MegaKnobSpec] = {k.name: k for k in self.knobs}
        self.tile_knob_slices = dict(tile_knob_slices)
        self.edge_knob_indices = dict(edge_knob_indices)
        self.edge_grid_compatible = dict(edge_grid_compatible)
        self.has_layer_loops = has_layer_loops
        self.split_k_factor_indices: Dict[str, int] = dict(split_k_factor_indices or {})
        self.split_k_atomic_ok: Dict[str, bool] = dict(split_k_atomic_ok or {})
        self.has_causal_attn = bool(has_causal_attn)
        self.has_pair_bias_attn = bool(has_pair_bias_attn)
        self.has_fp8_nodes = bool(has_fp8_nodes)
        self.num_gpus = max(1, int(num_gpus))
        self.capabilities: Tuple[str, ...] = tuple(capabilities)

    @property
    def num_coords(self) -> int:
        return len(self.knobs)

    @property
    def bounds(self) -> Tuple[int, ...]:
        return tuple(k.cardinality for k in self.knobs)

    def schema_fingerprint(self) -> str:
        payload = {
            "version": MEGA_GENOME_VERSION,
            "capabilities": list(self.capabilities),
            "graph_name": self.graph_name,
            "num_gpus": self.num_gpus,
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
        num_gpus: int = 1,
    ) -> "MegaGenomeSchema":
        """Derive a bounded hierarchical `MegaGenomeSchema` from a `MegaGraph`.

        `op_schedule_bounds`: optional mapping `op_name -> list of choice tuples`
        for each op's per-tile schedule coordinates (derived from `ScheduleSchema`).
        """
        graph.validate()
        nmap = graph.node_map()
        v04_caps = _inspect_graph_v04_capabilities(graph)
        eff_num_gpus = max(int(num_gpus), int(v04_caps["inferred_num_gpus"]))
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

        # Bean v0.4 megakernel-level optimisation knobs (conditionally activated & canonicalised)
        _add("splitk.mode", "split_k", SPLIT_K_MODES, desc="Deterministic workspace vs atomic Split-K mode")
        _add("mem.smem_handoff_policy", "memory", SMEM_HANDOFF_POLICIES, desc="Cross-GEMM tile-local SMEM handoff packing policy")
        _add("attn.two_phase_causal", "attention", (False, True), desc="Pattern-4 two-phase causal/window partition")
        _add("attn.pair_bias_smem", "attention", (False, True), desc="Pattern-4 tiled 2D PairBias SMEM prefetch")
        _add("multigpu.collective_algo", "multigpu", MULTIGPU_COLLECTIVE_ALGOS, desc="Multi-GPU collective algorithm")
        _add("multigpu.overlap_chunks", "multigpu", MULTIGPU_OVERLAP_CHUNKS, desc="Multi-GPU comm-compute overlap chunks")

        split_k_factor_indices: Dict[str, int] = {}
        for nid in v04_caps["split_k_eligible_nodes"]:
            split_k_factor_indices[nid] = _add(
                f"splitk.{nid}.factor",
                "split_k",
                SPLIT_K_FACTORS,
                op_name=nmap[nid].op_name,
                desc=f"Per-GEMM Split-K factor for node {nid}",
            )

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
            split_k_factor_indices=split_k_factor_indices,
            split_k_atomic_ok=v04_caps["split_k_atomic_ok"],
            has_causal_attn=bool(v04_caps["has_causal_attn"]),
            has_pair_bias_attn=bool(v04_caps["has_pair_bias_attn"]),
            has_fp8_nodes=bool(v04_caps["has_fp8_nodes"]),
            num_gpus=eff_num_gpus,
            capabilities=MEGA_GENOME_CAPABILITIES,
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

        # Determine whether any tile-local compatible edge is active as tile_local
        any_tile_local = False
        if part != "independent":
            for eid, idx in self.edge_knob_indices.items():
                if self.edge_grid_compatible.get(eid, False):
                    ekind = str(self.knobs[idx].choices[int(q[idx])])
                    if ekind == "tile_local":
                        any_tile_local = True
                        break

        # Determine whether any eligible GEMM node activates Split-K > 1
        any_split_k = False
        if part != "independent":
            for _nid, idx in self.split_k_factor_indices.items():
                if int(self.knobs[idx].choices[int(q[idx])]) > 1:
                    any_split_k = True
                    break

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
            elif k.name == "splitk.mode":
                active[k.index] = (part != "independent") and any_split_k
            elif k.category == "split_k" and k.name.startswith("splitk.") and k.name.endswith(".factor"):
                active[k.index] = (part != "independent")
            elif k.name == "mem.smem_handoff_policy":
                active[k.index] = (part != "independent") and any_tile_local
            elif k.name == "attn.two_phase_causal":
                active[k.index] = self.has_causal_attn
            elif k.name == "attn.pair_bias_smem":
                active[k.index] = self.has_pair_bias_attn
            elif k.name in ("multigpu.collective_algo", "multigpu.overlap_chunks"):
                active[k.index] = (self.num_gpus > 1)
            elif k.category == "edge":
                assert k.edge_id is not None
                # Only grid-compatible edges under non-independent mode can toggle tile_local vs tile_dep
                active[k.index] = (part != "independent") and self.edge_grid_compatible.get(k.edge_id, False)
        return tuple(active)

    def canonicalise(self, q: Sequence[int]) -> Tuple[int, ...]:
        """Zero out conditionally inactive coordinates to guarantee unique idempotent canonical vectors."""
        if len(q) != self.num_coords:
            raise ValueError(f"Expected {self.num_coords} coordinates, got {len(q)}")
        out = [int(x) for x in q]
        for k in self.knobs:
            if out[k.index] < 0 or out[k.index] >= k.cardinality:
                raise ValueError(f"Coordinate {k.index} ({k.name}) value {out[k.index]} out of [0, {k.cardinality})")
        for _ in range(3):
            mask = self.active_coord_mask(out)
            changed = False
            for i, is_act in enumerate(mask):
                if not is_act and out[i] != 0:
                    out[i] = 0
                    changed = True
            if not changed:
                break
        return tuple(out)

    # US-spelling alias matching `ScheduleSchema.canonicalize`
    canonicalize = canonicalise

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
        sk_factors: Dict[str, int] = {}
        for nid, idx in self.split_k_factor_indices.items():
            sk_factors[nid] = int(self.knobs[idx].choices[cq[idx]])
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
            split_k_mode=str(self._val(cq, "splitk.mode")),
            split_k_factors=sk_factors,
            smem_handoff_policy=str(self._val(cq, "mem.smem_handoff_policy")),
            two_phase_causal=bool(self._val(cq, "attn.two_phase_causal")),
            pair_bias_smem=bool(self._val(cq, "attn.pair_bias_smem")),
            multigpu_collective_algo=str(self._val(cq, "multigpu.collective_algo")),
            multigpu_overlap_chunks=int(self._val(cq, "multigpu.overlap_chunks")),
            capabilities=self.capabilities,
        )

    def check_legality(
        self,
        q: Sequence[int],
        *,
        hw_spec: Optional[Any] = None,
        max_smem_per_block_hw: int = 101376,
        max_regs_per_block_hw: int = 65536,
        max_threads_per_cta_hw: int = 1024,
        sm_count_hw: int = 82,
        max_blocks_per_sm_hw: int = 16,
        problem_dims: Optional[Dict[str, int]] = None,
        require_deterministic: bool = False,
        require_native_fp8: bool = False,
        p2p_capable: bool = True,
        wide_handoff_dim: Optional[int] = None,
    ) -> LegalityReport:
        """Validate genome coordinates, hardware capability & SMEM/register feasibility with exact coord mapping."""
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

        hw = _resolve_hw_limits_from_spec(
            hw_spec,
            max_smem_per_block_hw=max_smem_per_block_hw,
            max_regs_per_block_hw=max_regs_per_block_hw,
            max_threads_per_cta_hw=max_threads_per_cta_hw,
            sm_count_hw=sm_count_hw,
            max_blocks_per_sm_hw=max_blocks_per_sm_hw,
        )
        eff_max_smem_hw = hw["max_smem_per_block_hw"]
        eff_max_regs_hw = hw["max_regs_per_block_hw"]
        eff_max_thr_hw = hw["max_threads_per_cta_hw"]
        eff_sm_cnt = hw["sm_count_hw"]
        eff_max_blks_sm = hw["max_blocks_per_sm_hw"]

        cfg = self.decode(q)
        k_part = self._by_name["partition_mode"]
        k_thr = self._by_name["envelope.block_threads"]
        k_reg = self._by_name["envelope.max_regs"]
        k_smem = self._by_name["envelope.max_smem_bytes"]
        k_cta = self._by_name["sched.num_cta_mode"]
        k_pol = self._by_name["sched.policy"]
        k_skm = self._by_name["splitk.mode"]
        k_hoff = self._by_name["mem.smem_handoff_policy"]
        k_pb = self._by_name["attn.pair_bias_smem"]
        k_mg_algo = self._by_name["multigpu.collective_algo"]

        # Hardware FP8 capability check
        if self.has_fp8_nodes and require_native_fp8 and not hw["supports_fp8_mma"]:
            rejections.append(
                LegalityRejection(
                    code="UNSUPPORTED_FP8_HW",
                    message=f"Graph requires native FP8 Tensor Cores unsupported on {hw['arch']}",
                    affected_coords=(k_part.index,),
                    affected_knobs=(k_part.name,),
                )
            )

        # PairBias 2D SMEM staging budget (3-slab KV + 2-stage [64, 68] f32 bias = 62,464 B)
        if cfg.pair_bias_smem:
            pb_required_smem = 3 * 64 * (64 + 8) * 2 + 2 * 64 * (64 + 4) * 4  # 62,464 B
            smem_cap = min(cfg.max_smem_bytes, eff_max_smem_hw) if cfg.partition_mode != "independent" else eff_max_smem_hw
            if pb_required_smem > smem_cap:
                coords = (k_pb.index, k_smem.index) if cfg.partition_mode != "independent" else (k_pb.index,)
                knobs_nm = (k_pb.name, k_smem.name) if cfg.partition_mode != "independent" else (k_pb.name,)
                rejections.append(
                    LegalityRejection(
                        code="PAIR_BIAS_SMEM_EXCEEDED",
                        message=f"PairBias 2D SMEM staging requires {pb_required_smem} B > budget {smem_cap} B ({hw['arch']})",
                        affected_coords=coords,
                        affected_knobs=knobs_nm,
                    )
                )

        # Multi-GPU collective algorithm topology check
        if self.num_gpus > 1 and not p2p_capable and cfg.multigpu_collective_algo in ("direct_p2p", "ring", "tree"):
            rejections.append(
                LegalityRejection(
                    code="UNSUPPORTED_P2P_COLLECTIVE",
                    message=f"Collective algorithm {cfg.multigpu_collective_algo!r} requires P2P links (topology has p2p_capable=False)",
                    affected_coords=(k_mg_algo.index,),
                    affected_knobs=(k_mg_algo.name,),
                )
            )

        if cfg.partition_mode != "independent":
            if cfg.block_threads > eff_max_thr_hw:
                rejections.append(
                    LegalityRejection(
                        code="THREADS_EXCEED_HW",
                        message=f"block_threads={cfg.block_threads} > hw max {eff_max_thr_hw}",
                        affected_coords=(k_thr.index,),
                        affected_knobs=(k_thr.name,),
                    )
                )
            if cfg.block_threads * cfg.max_regs > eff_max_regs_hw:
                rejections.append(
                    LegalityRejection(
                        code="REG_FILE_EXCEED_BLOCK",
                        message=f"block_threads({cfg.block_threads}) * max_regs({cfg.max_regs}) > {eff_max_regs_hw}",
                        affected_coords=(k_thr.index, k_reg.index),
                        affected_knobs=(k_thr.name, k_reg.name),
                    )
                )
            if cfg.max_smem_bytes > eff_max_smem_hw:
                rejections.append(
                    LegalityRejection(
                        code="SMEM_EXCEED_HW",
                        message=f"max_smem_bytes={cfg.max_smem_bytes} > hw opt-in {eff_max_smem_hw}",
                        affected_coords=(k_smem.index,),
                        affected_knobs=(k_smem.name,),
                    )
                )

            # Split-K workspace & determinism checks
            active_sk = [(nid, fac) for nid, fac in cfg.split_k_factors.items() if fac > 1]
            if active_sk:
                sk_coords = tuple(self.split_k_factor_indices[nid] for nid, _ in active_sk)
                sk_names = tuple(self.knobs[i].name for i in sk_coords)
                if cfg.split_k_mode == "atomic":
                    if require_deterministic:
                        rejections.append(
                            LegalityRejection(
                                code="SPLIT_K_ATOMIC_NON_DETERMINISTIC",
                                message="split_k_mode='atomic' forbidden when require_deterministic=True (use 'workspace')",
                                affected_coords=(k_skm.index,) + sk_coords,
                                affected_knobs=(k_skm.name,) + sk_names,
                            )
                        )
                    bad_atomic = [nid for nid, _ in active_sk if not self.split_k_atomic_ok.get(nid, True)]
                    if bad_atomic:
                        b_coords = tuple(self.split_k_factor_indices[nid] for nid in bad_atomic)
                        b_names = tuple(self.knobs[i].name for i in b_coords)
                        rejections.append(
                            LegalityRejection(
                                code="SPLIT_K_ATOMIC_UNSUPPORTED_DTYPE",
                                message=f"Atomic Split-K unsupported on non-f32 outputs for nodes {bad_atomic}",
                                affected_coords=(k_skm.index,) + b_coords,
                                affected_knobs=(k_skm.name,) + b_names,
                            )
                        )
                if problem_dims and "K" in problem_dims:
                    k_val = int(problem_dims["K"])
                    too_big = [(nid, fac) for nid, fac in active_sk if fac * 32 > k_val]
                    if too_big:
                        tb_coords = tuple(self.split_k_factor_indices[nid] for nid, _ in too_big)
                        tb_names = tuple(self.knobs[i].name for i in tb_coords)
                        rejections.append(
                            LegalityRejection(
                                code="SPLIT_K_EXCEEDS_K_DIM",
                                message=f"Split-K factors {too_big} exceed minimum K-tile budget for K={k_val}",
                                affected_coords=tb_coords,
                                affected_knobs=tb_names,
                            )
                        )

            # Cross-GEMM SMEM handoff budget (flat vs compact_2d)
            any_tl_active = any(
                ek == "tile_local" and self.edge_grid_compatible.get(eid, False)
                for eid, ek in cfg.edge_kinds.items()
            )
            if any_tl_active and cfg.smem_handoff_policy == "flat":
                inferred_wide = wide_handoff_dim
                if inferred_wide is None and problem_dims:
                    cand_dims = [int(problem_dims[k]) for k in ("N", "I", "D", "H") if k in problem_dims]
                    inferred_wide = max(cand_dims) if cand_dims else None
                if inferred_wide is not None and inferred_wide > 0:
                    # 16-row GEMM sub-tile flat linear slice: ((16 - 1) * wide_n + 16) * 4B + 16 KiB GEMM tile SMEM
                    est_flat_smem = ((15 * int(inferred_wide) + 16) * 4) + 16384
                    smem_cap = min(cfg.max_smem_bytes, eff_max_smem_hw)
                    if est_flat_smem > smem_cap:
                        rejections.append(
                            LegalityRejection(
                                code="HANDOFF_FLAT_SMEM_EXCEEDED",
                                message=(
                                    f"Flat 1D SMEM handoff on wide dim={inferred_wide} requires ~{est_flat_smem} B "
                                    f"> budget {smem_cap} B (use 'compact_2d')"
                                ),
                                affected_coords=(k_hoff.index, k_smem.index),
                                affected_knobs=(k_hoff.name, k_smem.name),
                            )
                        )

            # Check persistent cooperative residency upper bound for static cross-CTA schedules
            req_ctas = cfg.resolve_num_ctas(eff_sm_cnt)
            max_res_by_regs = max(1, eff_max_regs_hw // max(1, cfg.block_threads * cfg.max_regs))
            max_res_by_smem = max(1, eff_max_smem_hw // max(1, cfg.max_smem_bytes))
            max_blks_sm = min(eff_max_blks_sm, max_res_by_regs, max_res_by_smem)
            max_resident_grid = max_blks_sm * max(1, eff_sm_cnt)
            if cfg.sync_strategy == "gpu_acquire_release" and cfg.scheduling_policy == "static" and req_ctas > max_resident_grid:
                rejections.append(
                    LegalityRejection(
                        code="STATIC_RESIDENCY_OVERCOMMIT",
                        message=(
                            f"Static persistent schedule requests {req_ctas} CTAs > estimated max resident "
                            f"{max_resident_grid} ({max_blks_sm}/SM * {eff_sm_cnt} SMs)"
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

    def _repair_vector_for_hw(
        self,
        q: Sequence[int],
        hw: Dict[str, Any],
        rng: random.Random,
        **legality_kwargs: Any,
    ) -> Tuple[int, ...]:
        """Targeted coordinate repair guided by structured `LegalityRejection.affected_coords`."""
        cur = list(self.canonicalise(q))
        for _ in range(12):
            rep = self.check_legality(cur, **legality_kwargs)
            if rep.legal:
                return self.canonicalise(cur)
            for rej in rep.rejections:
                code = rej.code
                if code == "THREADS_EXCEED_HW":
                    k = self._by_name["envelope.block_threads"]
                    feas = [i for i, v in enumerate(k.choices) if int(v) <= hw["max_threads_per_cta_hw"]]
                    cur[k.index] = rng.choice(feas) if feas else 0
                elif code == "REG_FILE_EXCEED_BLOCK":
                    kt = self._by_name["envelope.block_threads"]
                    kr = self._by_name["envelope.max_regs"]
                    thr = int(kt.choices[cur[kt.index]])
                    feas_r = [i for i, r in enumerate(kr.choices) if thr * int(r) <= hw["max_regs_per_block_hw"]]
                    if feas_r:
                        cur[kr.index] = rng.choice(feas_r)
                    else:
                        cur[kt.index] = 0
                        cur[kr.index] = 0
                elif code == "SMEM_EXCEED_HW":
                    ks = self._by_name["envelope.max_smem_bytes"]
                    feas_s = [i for i, s in enumerate(ks.choices) if int(s) <= hw["max_smem_per_block_hw"]]
                    cur[ks.index] = rng.choice(feas_s) if feas_s else 0
                elif code == "PAIR_BIAS_SMEM_EXCEEDED":
                    ks = self._by_name["envelope.max_smem_bytes"]
                    kpb = self._by_name["attn.pair_bias_smem"]
                    feas_s = [i for i, s in enumerate(ks.choices) if 62464 <= int(s) <= hw["max_smem_per_block_hw"]]
                    if feas_s and rng.random() < 0.5:
                        cur[ks.index] = rng.choice(feas_s)
                    else:
                        cur[kpb.index] = 0
                elif code == "HANDOFF_FLAT_SMEM_EXCEEDED":
                    kh = self._by_name["mem.smem_handoff_policy"]
                    cur[kh.index] = kh.choices.index("compact_2d") if "compact_2d" in kh.choices else 0
                elif code in ("SPLIT_K_ATOMIC_NON_DETERMINISTIC", "SPLIT_K_ATOMIC_UNSUPPORTED_DTYPE"):
                    ksk = self._by_name["splitk.mode"]
                    cur[ksk.index] = ksk.choices.index("workspace")
                elif code == "SPLIT_K_EXCEEDS_K_DIM":
                    for ci in rej.affected_coords:
                        cur[ci] = 0
                elif code == "UNSUPPORTED_P2P_COLLECTIVE":
                    km = self._by_name["multigpu.collective_algo"]
                    cur[km.index] = km.choices.index("host_staged")
                elif code == "STATIC_RESIDENCY_OVERCOMMIT":
                    kpol = self._by_name["sched.policy"]
                    kcta = self._by_name["sched.num_cta_mode"]
                    if rng.random() < 0.5:
                        cur[kpol.index] = kpol.choices.index("dynamic_ready")
                    else:
                        cur[kcta.index] = kcta.choices.index("auto_1x_sm")
                elif code == "TILE_LOCAL_GRID_MISMATCH":
                    for ci in rej.affected_coords:
                        ek = self.knobs[ci]
                        if "tile_dep" in ek.choices:
                            cur[ci] = ek.choices.index("tile_dep")
            cur = list(self.canonicalise(cur))
        return self.canonicalise(cur)

    def sample_legal_genome(
        self,
        hw_spec: Optional[Any] = None,
        rng: Optional[random.Random] = None,
        *,
        max_attempts: int = 64,
        **legality_kwargs: Any,
    ) -> MegaGenome:
        """Sample a hardware-feasible, canonical `MegaGenome` using resource-aware domain priors."""
        r = rng or random.Random()
        leg_kw = dict(legality_kwargs)
        leg_kw["hw_spec"] = hw_spec
        hw = _resolve_hw_limits_from_spec(
            hw_spec,
            max_smem_per_block_hw=int(leg_kw.get("max_smem_per_block_hw", 101376)),
            max_regs_per_block_hw=int(leg_kw.get("max_regs_per_block_hw", 65536)),
            max_threads_per_cta_hw=int(leg_kw.get("max_threads_per_cta_hw", 1024)),
            sm_count_hw=int(leg_kw.get("sm_count_hw", 82)),
            max_blocks_per_sm_hw=int(leg_kw.get("max_blocks_per_sm_hw", 16)),
        )
        for _ in range(max(1, max_attempts)):
            q = [0] * self.num_coords
            for k in self.knobs:
                if k.name == "envelope.block_threads":
                    feas = [i for i, v in enumerate(k.choices) if int(v) <= hw["max_threads_per_cta_hw"]]
                    q[k.index] = r.choice(feas) if feas else 0
                elif k.name == "envelope.max_regs":
                    kt = self._by_name["envelope.block_threads"]
                    thr = int(kt.choices[q[kt.index]])
                    feas = [i for i, v in enumerate(k.choices) if thr * int(v) <= hw["max_regs_per_block_hw"]]
                    q[k.index] = r.choice(feas) if feas else 0
                elif k.name == "envelope.max_smem_bytes":
                    feas = [i for i, v in enumerate(k.choices) if int(v) <= hw["max_smem_per_block_hw"]]
                    q[k.index] = r.choice(feas) if feas else 0
                elif k.name == "multigpu.collective_algo" and not leg_kw.get("p2p_capable", True):
                    q[k.index] = r.choice([k.choices.index("auto"), k.choices.index("host_staged")])
                else:
                    q[k.index] = r.randrange(k.cardinality)
            cq = self._repair_vector_for_hw(q, hw, r, **leg_kw)
            if self.check_legality(cq, **leg_kw).legal:
                return MegaGenome(
                    graph_name=self.graph_name,
                    q=cq,
                    schema_fingerprint=self.schema_fingerprint(),
                )
        # Guaranteed safe fallback: repaired default genome
        cq_def = self._repair_vector_for_hw(self.default_vector(), hw, r, **leg_kw)
        return MegaGenome(
            graph_name=self.graph_name,
            q=cq_def,
            schema_fingerprint=self.schema_fingerprint(),
        )

    def propose_resource_aware_mutation(
        self,
        q: Sequence[int],
        hw_spec: Optional[Any] = None,
        rng: Optional[random.Random] = None,
        *,
        num_edits: int = 1,
        max_attempts: int = 32,
        allow_unrestricted_prob: float = 0.0,
        **legality_kwargs: Any,
    ) -> Tuple[int, ...]:
        """Propose a hardware-feasible evolutionary mutation while optionally permitting raw exploration."""
        r = rng or random.Random()
        if allow_unrestricted_prob > 0.0 and r.random() < allow_unrestricted_prob:
            return self.mutate(q, r, num_edits=num_edits, active_only=False)

        leg_kw = dict(legality_kwargs)
        leg_kw["hw_spec"] = hw_spec
        hw = _resolve_hw_limits_from_spec(
            hw_spec,
            max_smem_per_block_hw=int(leg_kw.get("max_smem_per_block_hw", 101376)),
            max_regs_per_block_hw=int(leg_kw.get("max_regs_per_block_hw", 65536)),
            max_threads_per_cta_hw=int(leg_kw.get("max_threads_per_cta_hw", 1024)),
            sm_count_hw=int(leg_kw.get("sm_count_hw", 82)),
            max_blocks_per_sm_hw=int(leg_kw.get("max_blocks_per_sm_hw", 16)),
        )
        base_cq = self.canonicalise(q)
        for _ in range(max(1, max_attempts)):
            cand = self.mutate(base_cq, r, num_edits=num_edits, active_only=True)
            repaired = self._repair_vector_for_hw(cand, hw, r, **leg_kw)
            if self.check_legality(repaired, **leg_kw).legal:
                return repaired
        return self._repair_vector_for_hw(base_cq, hw, r, **leg_kw)


def check_mega_genome_legality(
    schema: MegaGenomeSchema,
    genome_or_q: Union[MegaGenome, Sequence[int]],
    hw_spec: Optional[Any] = None,
    **kwargs: Any,
) -> LegalityReport:
    """Validate a `MegaGenome` or raw coordinate vector against hardware capabilities & budgets."""
    q = genome_or_q.q if isinstance(genome_or_q, MegaGenome) else genome_or_q
    return schema.check_legality(q, hw_spec=hw_spec, **kwargs)


def sample_legal_genome(
    schema: MegaGenomeSchema,
    hw_spec: Optional[Any] = None,
    rng: Optional[random.Random] = None,
    *,
    max_attempts: int = 64,
    **legality_kwargs: Any,
) -> MegaGenome:
    """Sample a legal, hardware-feasible `MegaGenome` for `schema`."""
    return schema.sample_legal_genome(
        hw_spec=hw_spec, rng=rng, max_attempts=max_attempts, **legality_kwargs
    )


def propose_resource_aware_mutation(
    schema: MegaGenomeSchema,
    genome_or_q: Union[MegaGenome, Sequence[int]],
    hw_spec: Optional[Any] = None,
    rng: Optional[random.Random] = None,
    *,
    num_edits: int = 1,
    max_attempts: int = 32,
    allow_unrestricted_prob: float = 0.0,
    **legality_kwargs: Any,
) -> Union[MegaGenome, Tuple[int, ...]]:
    """Propose a resource-aware legal mutation for a `MegaGenome` or raw vector `q`."""
    is_genome = isinstance(genome_or_q, MegaGenome)
    q = genome_or_q.q if is_genome else genome_or_q
    mut_q = schema.propose_resource_aware_mutation(
        q,
        hw_spec=hw_spec,
        rng=rng,
        num_edits=num_edits,
        max_attempts=max_attempts,
        allow_unrestricted_prob=allow_unrestricted_prob,
        **legality_kwargs,
    )
    if is_genome:
        return MegaGenome(
            graph_name=schema.graph_name,
            q=mut_q,
            schema_fingerprint=schema.schema_fingerprint(),
        )
    return mut_q
