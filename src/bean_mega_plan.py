"""Bean v0.4 Lifetime-Aware Megakernel Memory Planner (`bean_mega_plan.py`).

Computes exact live intervals for megakernel-owned scratch and intermediate
activation buffers, packs non-overlapping buffers into a 128-byte aligned
scratch arena, verifies exhaustive byte-range disjointness, and applies the
resulting aliasing plan directly back into `MegaGraph` so both `bean_mega_emit`
and Lean 4 (`MegaSound.lean`) can independently check lifetime separation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Set, Tuple

from bean_mega_ir import MegaBuffer, MegaGraph, MegaIRValidationError, MegaLayerLoop


def _align_up(n: int, align: int) -> int:
    if align <= 1:
        return n
    return (n + align - 1) & ~(align - 1)


@dataclass(frozen=True)
class BufferSlot:
    """Allocated byte slice within a shared scratch arena."""

    buffer_name: str
    arena_name: str
    byte_offset: int
    size_bytes: int
    alignment_bytes: int
    lifetime: Tuple[int, int]  # Inclusive (start_step, end_step)

    @property
    def byte_end(self) -> int:
        return self.byte_offset + self.size_bytes

    def to_dict(self) -> Dict[str, object]:
        return {
            "buffer_name": self.buffer_name,
            "arena_name": self.arena_name,
            "byte_offset": self.byte_offset,
            "size_bytes": self.size_bytes,
            "alignment_bytes": self.alignment_bytes,
            "lifetime": list(self.lifetime),
        }


@dataclass(frozen=True)
class RecomputationCandidate:
    """Optional recomputation opportunity trading compute for lower peak scratch."""

    node_id: str
    buffer_name: str
    saved_bytes: int
    reason: str


@dataclass
class MemoryPlan:
    """Complete lifetime-aware scratch allocation plan for a `MegaGraph`."""

    arena_name: str
    total_unaliased_bytes: int
    peak_arena_bytes: int
    assignments: Dict[str, BufferSlot]
    disjointness_verified: bool
    strategy: str = "best_fit"
    recompute_candidates: List[RecomputationCandidate] = field(default_factory=list)
    l2_persist_buffers: List[str] = field(default_factory=list)
    expanded_graph: Optional[MegaGraph] = field(default=None, repr=False)

    @property
    def savings_bytes(self) -> int:
        return max(0, self.total_unaliased_bytes - self.peak_arena_bytes)

    @property
    def savings_ratio(self) -> float:
        if self.total_unaliased_bytes <= 0:
            return 0.0
        return self.savings_bytes / float(self.total_unaliased_bytes)

    def to_dict(self) -> Dict[str, object]:
        return {
            "arena_name": self.arena_name,
            "total_unaliased_bytes": self.total_unaliased_bytes,
            "peak_arena_bytes": self.peak_arena_bytes,
            "savings_bytes": self.savings_bytes,
            "savings_ratio": round(self.savings_ratio, 6),
            "disjointness_verified": self.disjointness_verified,
            "strategy": self.strategy,
            "assignments": {k: v.to_dict() for k, v in sorted(self.assignments.items())},
            "l2_persist_buffers": list(self.l2_persist_buffers),
            "recompute_candidates": [
                {
                    "node_id": rc.node_id,
                    "buffer_name": rc.buffer_name,
                    "saved_bytes": rc.saved_bytes,
                    "reason": rc.reason,
                }
                for rc in self.recompute_candidates
            ],
        }

    def apply_to_graph(self, graph: MegaGraph) -> MegaGraph:
        """Return a new `MegaGraph` with arena buffer and explicit alias offsets/lifetimes."""
        target_graph = graph
        if self.expanded_graph is not None:
            # If planning auto-expanded Split-K nodes and caller passed the pre-expansion graph,
            # apply the arena layout directly to the expanded graph so workspace buffers are aliased.
            g_bufs = {b.name for b in graph.buffers}
            if any(bname not in g_bufs for bname in self.assignments):
                target_graph = self.expanded_graph
        if not self.assignments:
            return target_graph
        new_bufs: List[MegaBuffer] = []
        has_arena = any(b.name == self.arena_name for b in target_graph.buffers)
        if not has_arena:
            new_bufs.append(
                MegaBuffer(
                    name=self.arena_name,
                    dtype="u8",
                    shape=(max(1, self.peak_arena_bytes),),
                    kind="scratch",
                    layout="row_major",
                    owner="megakernel",
                    alignment_bytes=128,
                )
            )
        for b in target_graph.buffers:
            if b.name in self.assignments:
                slot = self.assignments[b.name]
                new_bufs.append(
                    replace(
                        b,
                        alias_of=slot.arena_name,
                        alias_byte_offset=slot.byte_offset,
                        lifetime=slot.lifetime,
                    )
                )
            else:
                new_bufs.append(b)
        out = MegaGraph(
            name=target_graph.name,
            buffers=new_bufs,
            nodes=list(target_graph.nodes),
            edges=list(target_graph.edges),
            dim_args=target_graph.dim_args,
            layer_loops=list(target_graph.layer_loops),
            param_table_loops=list(target_graph.param_table_loops),
            version=target_graph.version,
            metadata={
                **target_graph.metadata,
                "memory_plan": {
                    "arena_name": self.arena_name,
                    "peak_arena_bytes": self.peak_arena_bytes,
                    "total_unaliased_bytes": self.total_unaliased_bytes,
                    "strategy": self.strategy,
                },
            },
        )
        out.validate()
        return out


def compute_buffer_lifetimes(
    graph: MegaGraph,
    topo_order: Optional[Sequence[str]] = None,
) -> Dict[str, Tuple[int, int]]:
    """Compute inclusive topological live intervals `(start_step, end_step)` for every buffer.

    Accounts for `MegaLayerLoop` carried buffers (kept live across the full loop span)
    and caller-owned inputs/outputs/weights/KV caches.
    """
    topo = list(topo_order) if topo_order is not None else graph.validate()
    step_of = {nid: idx for idx, nid in enumerate(topo)}
    nmap = graph.node_map()
    bmap = graph.buffer_map()

    first_use: Dict[str, int] = {}
    last_use: Dict[str, int] = {}

    def _touch(buf: str, step: int) -> None:
        if buf not in first_use or step < first_use[buf]:
            first_use[buf] = step
        if buf not in last_use or step > last_use[buf]:
            last_use[buf] = step

    for nid in topo:
        st = step_of[nid]
        node = nmap[nid]
        for bind in node.input_bindings.values():
            _touch(bind.buffer, st)
        for bind in node.output_bindings.values():
            _touch(bind.buffer, st)

    # Extend carried buffers across the full layer loop span so they cannot be
    # clobbered by transient scratch inside the loop body.
    for lp in graph.layer_loops:
        steps = [step_of[nid] for nid in lp.body_node_ids if nid in step_of]
        if not steps:
            continue
        lo, hi = min(steps), max(steps)
        for cname in (lp.carried_in_buffer, lp.carried_out_buffer):
            if cname is not None:
                _touch(cname, lo)
                _touch(cname, hi)
        # Any buffer read before written inside the loop must persist across iterations
        for bname in lp.layer_state_buffers:
            _touch(bname, lo)
            _touch(bname, hi)

    lifetimes: Dict[str, Tuple[int, int]] = {}
    for bname, buf in bmap.items():
        if buf.lifetime is not None:
            lifetimes[bname] = buf.lifetime
        elif bname in first_use:
            lifetimes[bname] = (first_use[bname], last_use[bname])
        else:
            lifetimes[bname] = (0, max(0, len(topo) - 1))
    return lifetimes


def _intervals_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def verify_slot_disjointness(assignments: Dict[str, BufferSlot]) -> bool:
    """Exhaustive O(N^2) verification that no two overlapping lifetimes share any byte."""
    slots = list(assignments.values())
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            a, b = slots[i], slots[j]
            if a.arena_name != b.arena_name:
                continue
            if _intervals_overlap(a.lifetime, b.lifetime):
                if not (a.byte_end <= b.byte_offset or b.byte_end <= a.byte_offset):
                    return False
    return True


def _compute_dag_reachability(graph: MegaGraph, topo: Sequence[str]) -> Dict[str, Set[str]]:
    """Compute transitive DAG reachability `reach[u] = {v : u ->+ v}`."""
    adj: Dict[str, List[str]] = {nid: [] for nid in topo}
    for e in graph.edges:
        if e.src_node in adj and e.dst_node in adj:
            adj[e.src_node].append(e.dst_node)
    reach: Dict[str, Set[str]] = {nid: set() for nid in topo}
    for u in reversed(topo):
        ru = reach[u]
        for v in adj[u]:
            ru.add(v)
            ru.update(reach[v])
    return reach


def _compute_buffer_users(graph: MegaGraph) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Return `(writers_of, readers_of)` mapping buffer name -> sets of node IDs."""
    writers: Dict[str, Set[str]] = {}
    readers: Dict[str, Set[str]] = {}
    for n in graph.nodes:
        for bind in n.output_bindings.values():
            writers.setdefault(bind.buffer, set()).add(n.node_id)
        for bind in n.input_bindings.values():
            readers.setdefault(bind.buffer, set()).add(n.node_id)
    return writers, readers


def _buffers_ordered_in_dag(
    buf_a: str,
    buf_b: str,
    writers: Dict[str, Set[str]],
    readers: Dict[str, Set[str]],
    reach: Dict[str, Set[str]],
) -> bool:
    """True iff every access to `buf_a` strictly happens-before every access to `buf_b`
    (or vice versa) in the DAG — guaranteeing zero WAR/WAW/RAW races even under
    concurrent persistent multi-CTA execution!"""
    acc_a = writers.get(buf_a, set()) | readers.get(buf_a, set())
    acc_b = writers.get(buf_b, set()) | readers.get(buf_b, set())
    if not acc_a or not acc_b:
        return True
    if acc_a & acc_b:
        return False
    a_before_b = all(b in reach.get(a, set()) for a in acc_a for b in acc_b)
    if a_before_b:
        return True
    b_before_a = all(a in reach.get(b, set()) for b in acc_b for a in acc_a)
    return b_before_a


def plan_megakernel_memory(
    graph: MegaGraph,
    dims: Dict[str, int],
    *,
    arena_name: str = "__mega_scratch_arena",
    strategy: str = "best_fit",
    min_align: int = 128,
    include_kinds: Tuple[str, ...] = ("scratch", "activation"),
    recompute_threshold_bytes: int = 1 << 20,
    auto_expand_split_k: bool = True,
) -> MemoryPlan:
    """Plan lifetime-aware 128B-aligned scratch buffer reuse for `graph` under concrete `dims`.

    Only reallocates buffers whose `kind in include_kinds` AND `owner == "megakernel"`
    (never aliases caller-owned inputs, outputs, weights, or KV caches).
    Two buffers may share overlapping arena bytes ONLY when every access to one
    strictly happens-before every access to the other in the DAG (preventing WAR/WAW
    races in concurrent persistent megakernels).
    """
    if strategy not in ("first_fit", "best_fit"):
        raise MegaIRValidationError(f"Unsupported allocation strategy {strategy!r}")

    expanded_g: Optional[MegaGraph] = None
    if auto_expand_split_k:
        from bean_mega_splitk import expand_mega_split_k, graph_has_expandable_split_k
        if graph_has_expandable_split_k(graph):
            graph = expand_mega_split_k(graph, dims)
            expanded_g = graph

    topo = graph.validate()
    lifetimes = compute_buffer_lifetimes(graph, topo)
    reach = _compute_dag_reachability(graph, topo)
    writers, readers = _compute_buffer_users(graph)
    bmap = graph.buffer_map()

    # Collect loop-carried buffers (must remain distinct from transient scratch inside loop)
    carried: Set[str] = set()
    for lp in graph.layer_loops:
        if lp.carried_in_buffer:
            carried.add(lp.carried_in_buffer)
        if lp.carried_out_buffer:
            carried.add(lp.carried_out_buffer)

    pool_bufs: List[Tuple[MegaBuffer, int, Tuple[int, int]]] = []
    for b in graph.buffers:
        if b.name == arena_name:
            continue
        if b.owner != "megakernel":
            continue
        if b.kind not in include_kinds:
            continue
        if b.is_layer_array:
            continue
        sz = max(1, b.num_bytes_concrete(dims))
        lt = lifetimes[b.name]
        # Carried buffers stay live over the entire schedule to prevent cross-iteration aliasing
        if b.name in carried:
            lt = (0, max(0, len(topo) - 1))
        pool_bufs.append((b, sz, lt))

    total_unaliased = sum(sz for _, sz, _ in pool_bufs)

    # Sort descending by size (ties by start step, then name) for tightest packing
    pool_bufs.sort(key=lambda item: (-item[1], item[2][0], item[0].name))

    assignments: Dict[str, BufferSlot] = {}
    placed: List[BufferSlot] = []
    peak_bytes = 0

    for buf, sz, lt in pool_bufs:
        align = max(min_align, buf.alignment_bytes)
        aligned_sz = _align_up(sz, align)

        # Find all occupied byte ranges among already-placed buffers that either have
        # overlapping lifetimes OR are not strictly DAG-ordered (preventing concurrent WAR/WAW!)
        occupied: List[Tuple[int, int]] = []
        for s in placed:
            if _intervals_overlap(s.lifetime, lt) or not _buffers_ordered_in_dag(
                s.buffer_name, buf.name, writers, readers, reach
            ):
                occupied.append((s.byte_offset, s.byte_end))
        occupied.sort()

        # Merge overlapping occupied intervals
        merged: List[Tuple[int, int]] = []
        for lo, hi in occupied:
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))

        # Enumerate candidate free gaps
        candidates: List[Tuple[int, int]] = []  # (gap_waste, aligned_offset)
        cursor = 0
        for lo, hi in merged:
            cand = _align_up(cursor, align)
            if cand + aligned_sz <= lo:
                candidates.append((lo - (cand + aligned_sz), cand))
            cursor = max(cursor, hi)
        tail_cand = _align_up(cursor, align)

        if candidates:
            if strategy == "first_fit":
                chosen_off = candidates[0][1]
            else:
                # Best fit: smallest slack gap, tie-break by lowest offset
                candidates.sort(key=lambda x: (x[0], x[1]))
                chosen_off = candidates[0][1]
        else:
            chosen_off = tail_cand

        slot = BufferSlot(
            buffer_name=buf.name,
            arena_name=arena_name,
            byte_offset=chosen_off,
            size_bytes=aligned_sz,
            alignment_bytes=align,
            lifetime=lt,
        )
        assignments[buf.name] = slot
        placed.append(slot)
        peak_bytes = max(peak_bytes, slot.byte_end)

    disjoint_ok = verify_slot_disjointness(assignments)
    if not disjoint_ok:
        raise MegaIRValidationError("Internal memory planner error: overlapping byte ranges detected")

    # Identify optional recomputation candidates (single-writer, pure elementwise-sized large activations)
    recomp: List[RecomputationCandidate] = []
    for n in graph.nodes:
        for bind in n.output_bindings.values():
            if bind.buffer in assignments and not bind.is_atomic:
                slot = assignments[bind.buffer]
                if slot.size_bytes >= recompute_threshold_bytes:
                    recomp.append(
                        RecomputationCandidate(
                            node_id=n.node_id,
                            buffer_name=bind.buffer,
                            saved_bytes=slot.size_bytes,
                            reason=f"Buffer {bind.buffer} ({slot.size_bytes} B) exceeds recompute threshold",
                        )
                    )

    l2_bufs = sorted(b.name for b in graph.buffers if b.l2_persist)

    return MemoryPlan(
        arena_name=arena_name,
        total_unaliased_bytes=total_unaliased,
        peak_arena_bytes=peak_bytes,
        assignments=assignments,
        disjointness_verified=disjoint_ok,
        strategy=strategy,
        recompute_candidates=recomp,
        l2_persist_buffers=l2_bufs,
        expanded_graph=expanded_g,
    )
