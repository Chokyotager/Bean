"""Bean v0.4 Lifetime-Aware Megakernel Memory Planner (`bean_mega_plan.py`).

Computes exact live intervals for megakernel-owned scratch and intermediate
activation buffers, packs non-overlapping buffers into a 128-byte aligned
scratch arena, verifies exhaustive byte-range disjointness, and applies the
resulting aliasing plan directly back into `MegaGraph` so both `bean_mega_emit`
and Lean 4 (`MegaSound.lean`) can independently check lifetime separation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

from bean_mega_ir import (
    MegaBuffer,
    MegaExternNode,
    MegaGraph,
    MegaIRValidationError,
    MegaLayerLoop,
    MegaNode,
)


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


# ============================================================================
# P3-10: Hybrid MegaExternNode & Unified-Arena CUDA-Graph Subgraph Planner
# ============================================================================

HYBRID_ARENA_ALIGNMENT_BYTES: int = 256


@dataclass
class MegaHybridSegment:
    """Single step in a hybrid Bean + Extern CUDA-Graph execution plan."""

    segment_id: str
    kind: Literal["bean_segment", "extern"]
    node_ids: Tuple[str, ...]
    extern_node: Optional[MegaExternNode] = None
    inputs: Tuple[str, ...] = ()
    outputs: Tuple[str, ...] = ()
    workspace_offset: Optional[int] = None
    workspace_bytes: int = 0
    hoisted_node_ids: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "kind": self.kind,
            "node_ids": list(self.node_ids),
            "extern_node": self.extern_node.to_dict() if self.extern_node is not None else None,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "workspace_offset": self.workspace_offset,
            "workspace_bytes": int(self.workspace_bytes),
            "hoisted_node_ids": list(self.hoisted_node_ids),
        }


@dataclass
class MegaHybridExecutionPlan:
    """Complete hybrid Bean + Extern segment schedule and 256B-aligned unified HBM arena plan."""

    graph_name: str
    segments: Tuple[MegaHybridSegment, ...]
    buffer_offsets: Dict[str, int]
    buffer_sizes: Dict[str, int]
    buffer_liveness: Dict[str, Tuple[int, int]]
    workspace_offsets: Dict[str, int]
    total_arena_bytes: int
    alignment_bytes: int = HYBRID_ARENA_ALIGNMENT_BYTES
    hoisted_nodes: Tuple[str, ...] = ()
    extern_node_names: Tuple[str, ...] = ()
    cut_optimality_cert: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "graph_name": self.graph_name,
            "segments": [s.to_dict() for s in self.segments],
            "buffer_offsets": dict(sorted(self.buffer_offsets.items())),
            "buffer_sizes": dict(sorted(self.buffer_sizes.items())),
            "buffer_liveness": {k: list(v) for k, v in sorted(self.buffer_liveness.items())},
            "workspace_offsets": dict(sorted(self.workspace_offsets.items())),
            "total_arena_bytes": int(self.total_arena_bytes),
            "alignment_bytes": int(self.alignment_bytes),
            "hoisted_nodes": list(self.hoisted_nodes),
            "extern_node_names": list(self.extern_node_names),
        }
        if self.cut_optimality_cert is not None:
            d["cut_optimality_cert"] = dict(self.cut_optimality_cert)
        return d


def _node_read_write_buffers(
    node: Union[MegaNode, MegaExternNode],
) -> Tuple[List[str], List[str], Dict[str, Set[int]], Dict[str, Set[int]]]:
    """Return `(reads_ordered, writes_ordered, read_vers, write_vers)` for a Bean or Extern node."""
    reads: List[str] = []
    writes: List[str] = []
    read_vers: Dict[str, Set[int]] = {}
    write_vers: Dict[str, Set[int]] = {}
    if isinstance(node, MegaExternNode):
        for b in node.inputs:
            if b not in reads:
                reads.append(b)
        for bind in node.input_bindings.values():
            if bind.buffer not in reads:
                reads.append(bind.buffer)
            read_vers.setdefault(bind.buffer, set()).add(int(bind.version))
        for b in node.outputs:
            if b not in writes:
                writes.append(b)
        for bind in node.output_bindings.values():
            if bind.buffer not in writes:
                writes.append(bind.buffer)
            write_vers.setdefault(bind.buffer, set()).add(int(bind.version))
    else:
        for bind in node.input_bindings.values():
            if bind.buffer not in reads:
                reads.append(bind.buffer)
            read_vers.setdefault(bind.buffer, set()).add(int(bind.version))
        for bind in node.output_bindings.values():
            if bind.buffer not in writes:
                writes.append(bind.buffer)
            write_vers.setdefault(bind.buffer, set()).add(int(bind.version))
    return reads, writes, read_vers, write_vers


def build_hybrid_dependency_dag(
    graph: MegaGraph,
) -> Tuple[List[str], Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, int]]:
    """Build the full DAG over all `MegaNode` + `MegaExternNode` nodes from BOTH explicit
    `graph.edges` AND implicit producer-output -> consumer-input buffer links.

    Returns `(topo_order, adj, preds, decl_idx)`. Raises `MegaIRValidationError` on any cycle.
    """
    all_nodes = graph.all_nodes()
    decl_idx: Dict[str, int] = {n.node_id: i for i, n in enumerate(all_nodes)}
    adj: Dict[str, Set[str]] = {n.node_id: set() for n in all_nodes}
    preds: Dict[str, Set[str]] = {n.node_id: set() for n in all_nodes}

    def _add_dep(u: str, v: str) -> None:
        if u == v:
            return
        if v not in adj[u]:
            adj[u].add(v)
            preds[v].add(u)

    # 1. Explicit graph edges
    for e in graph.edges:
        if e.src_node not in adj or e.dst_node not in adj:
            raise MegaIRValidationError(
                f"Edge {e.edge_id!r} references unknown node ({e.src_node!r} -> {e.dst_node!r})"
            )
        _add_dep(e.src_node, e.dst_node)

    # Map loop-carried buffers to avoid turning loop wrap-around into a false intra-iteration cycle
    loop_pos: Dict[str, Tuple[str, int]] = {}
    loop_carried: Dict[str, Set[str]] = {}
    for lp in graph.layer_loops:
        cbufs = {b for b in (lp.carried_in_buffer, lp.carried_out_buffer) if b}
        loop_carried[lp.loop_id] = cbufs
        for idx_b, nid in enumerate(lp.body_node_ids):
            loop_pos[nid] = (lp.loop_id, idx_b)

    # 2. Implicit producer-output -> consumer-input buffer dependencies
    reads_by_node: Dict[str, List[str]] = {}
    writes_by_node: Dict[str, List[str]] = {}
    rvers_by_node: Dict[str, Dict[str, Set[int]]] = {}
    wvers_by_node: Dict[str, Dict[str, Set[int]]] = {}
    writers_of_buf: Dict[str, List[str]] = {}
    readers_of_buf: Dict[str, List[str]] = {}

    for n in all_nodes:
        rs, ws, rv, wv = _node_read_write_buffers(n)
        reads_by_node[n.node_id] = rs
        writes_by_node[n.node_id] = ws
        rvers_by_node[n.node_id] = rv
        wvers_by_node[n.node_id] = wv
        for b in ws:
            writers_of_buf.setdefault(b, []).append(n.node_id)
        for b in rs:
            readers_of_buf.setdefault(b, []).append(n.node_id)

    for bname, wlist in writers_of_buf.items():
        rlist = readers_of_buf.get(bname, [])
        if not rlist:
            continue
        for u in wlist:
            for v in rlist:
                if u == v:
                    continue
                # Check loop-carried wrap-around (reader precedes writer in same loop body)
                lu = loop_pos.get(u)
                lv = loop_pos.get(v)
                if lu is not None and lv is not None and lu[0] == lv[0] and bname in loop_carried.get(lu[0], set()):
                    if lv[1] < lu[1]:
                        _add_dep(v, u)  # WAR within loop body
                        continue
                u_wv = wvers_by_node[u].get(bname, set())
                v_rv = rvers_by_node[v].get(bname, set())
                if u_wv and v_rv:
                    if u_wv & v_rv:
                        _add_dep(u, v)
                    elif all(rv < wv for rv in v_rv for wv in u_wv):
                        _add_dep(v, u)
                else:
                    # At least one endpoint is an unversioned MegaExternNode buffer reference
                    if len(wlist) == 1:
                        _add_dep(u, v)
                    else:
                        # Multiple writers to same buffer: link latest writer preceding v (RAW)
                        # and link v before subsequent writers (WAR)
                        if decl_idx[u] < decl_idx[v]:
                            _add_dep(u, v)
                        else:
                            _add_dep(v, u)

    # 3. Deterministic Kahn topological sort (ties broken by declaration order)
    indeg: Dict[str, int] = {n.node_id: len(preds[n.node_id]) for n in all_nodes}
    ready = sorted([nid for nid, d in indeg.items() if d == 0], key=lambda x: decl_idx[x])
    topo: List[str] = []
    while ready:
        cur = ready.pop(0)
        topo.append(cur)
        for nxt in sorted(adj[cur], key=lambda x: decl_idx[x]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda x: decl_idx[x])

    if len(topo) != len(all_nodes):
        raise MegaIRValidationError(
            "Hybrid Megakernel DAG contains a dependency cycle across explicit edges and buffer links"
        )
    return topo, adj, preds, decl_idx


def _is_hybrid_arena_buffer(buf: MegaBuffer) -> bool:
    """Return True iff `buf` is an internal temporary/intermediate buffer allocated in the unified HBM arena."""
    if buf.is_layer_array or buf.is_param_table:
        return False
    if buf.name in ("__mega_scratch_arena", "__mega_hybrid_arena"):
        return False
    if buf.kind not in ("scratch", "activation"):
        return False
    return (buf.owner == "megakernel") or (buf.kind == "scratch")


def plan_mega_hybrid_graph(
    graph: MegaGraph,
    dims: Dict[str, int],
    envelope: Optional[Any] = None,
    *,
    certify_optimal_cuts: bool = False,
    arch: str = "sm_90",
    verify_in_lean: bool = True,
    max_cert_nodes: int = 2048,
) -> MegaHybridExecutionPlan:
    """Partition a hybrid `MegaGraph` (Bean + `MegaExternNode`) into convex fused Bean segments
    around `MegaExternNode` barriers, hoist independent Bean nodes into existing segments to
    minimize kernel launches and peak arena bytes, and allocate ALL intermediate buffers +
    extern workspaces in a single 256-byte aligned unified HBM arena.
    """
    # Validate structural IR invariants first
    graph.validate()

    topo, adj, preds, decl_idx = build_hybrid_dependency_dag(graph)
    nmap = graph.node_map()
    bmap = graph.buffer_map()

    # Transitive reachability (descendants) and ancestors over full hybrid DAG
    reach: Dict[str, Set[str]] = {nid: set() for nid in topo}
    for u in reversed(topo):
        ru = reach[u]
        for v in adj[u]:
            ru.add(v)
            ru.update(reach[v])
    anc: Dict[str, Set[str]] = {nid: set() for nid in topo}
    for u in topo:
        for v in reach[u]:
            anc[v].add(u)

    extern_order: List[str] = [nid for nid in topo if isinstance(nmap[nid], MegaExternNode)]
    bean_order: List[str] = [nid for nid in topo if isinstance(nmap[nid], MegaNode)]
    bean_set: Set[str] = set(bean_order)
    k = len(extern_order)
    ext_idx: Dict[str, int] = {eid: i for i, eid in enumerate(extern_order)}

    # Precompute buffer read/write sets and concrete sizes for arena-eligible buffers
    arena_bufs: Dict[str, MegaBuffer] = {b.name: b for b in graph.buffers if _is_hybrid_arena_buffer(b)}
    arena_buf_sizes: Dict[str, int] = {
        bname: max(1, buf.num_bytes_concrete(dims)) for bname, buf in arena_bufs.items()
    }
    node_reads: Dict[str, List[str]] = {}
    node_writes: Dict[str, List[str]] = {}
    buf_touchers: Dict[str, Set[str]] = {}
    for nid in topo:
        rs, ws, _, _ = _node_read_write_buffers(nmap[nid])
        node_reads[nid] = rs
        node_writes[nid] = ws
        for b in rs:
            buf_touchers.setdefault(b, set()).add(nid)
        for b in ws:
            buf_touchers.setdefault(b, set()).add(nid)

    # Compute slot assignment (slots 0..k live between extern barriers E_0..E_{k-1})
    slot_of: Dict[str, int] = {}
    hoisted_set: Set[str] = set()

    if k == 0:
        for nid in bean_order:
            slot_of[nid] = 0
    else:
        # 1. Compute valid convex slot window [earliest_slot, latest_slot] for each Bean node
        earliest_slot: Dict[str, int] = {}
        latest_slot: Dict[str, int] = {}
        for nid in bean_order:
            earliest_slot[nid] = max((ext_idx[e] + 1 for e in extern_order if e in anc[nid]), default=0)
            latest_slot[nid] = min((ext_idx[e] for e in extern_order if e in reach[nid]), default=k)
        # Tighten across Bean-to-Bean dependencies
        for nid in topo:
            if nid in bean_set:
                for p in preds[nid]:
                    if p in bean_set and earliest_slot[p] > earliest_slot[nid]:
                        earliest_slot[nid] = earliest_slot[p]
        for nid in reversed(topo):
            if nid in bean_set:
                for c in adj[nid]:
                    if c in bean_set and latest_slot[c] < latest_slot[nid]:
                        latest_slot[nid] = latest_slot[c]

        # Sanity check: convexity window must be non-empty for every Bean node
        for nid in bean_order:
            if earliest_slot[nid] > latest_slot[nid]:
                raise MegaIRValidationError(
                    f"Cannot find convex segment slot for node {nid!r} "
                    f"(earliest={earliest_slot[nid]} > latest={latest_slot[nid]})",
                    node_id=nid,
                )

        # 2. Compute baseline naive slot from declaration-order topo scan
        naive_slot: Dict[str, int] = {}
        seen_ext = 0
        for nid in topo:
            if nid in ext_idx:
                seen_ext += 1
            else:
                naive_slot[nid] = seen_ext

        # 3. Choose minimal active Bean-segment slots (mandatory pinned slots + greedy hitting set)
        active_slots: Set[int] = {
            earliest_slot[nid] for nid in bean_order if earliest_slot[nid] == latest_slot[nid]
        }
        uncovered = [
            nid
            for nid in bean_order
            if not any(earliest_slot[nid] <= s <= latest_slot[nid] for s in active_slots)
        ]
        uncovered.sort(key=lambda u: (latest_slot[u], earliest_slot[u], decl_idx[u]))
        while uncovered:
            chosen_s = latest_slot[uncovered[0]]
            active_slots.add(chosen_s)
            uncovered = [
                u for u in uncovered if not (earliest_slot[u] <= chosen_s <= latest_slot[u])
            ]
        sorted_active = sorted(active_slots)

        # 4. Initial monotone feasible slot assignment for all Bean nodes
        for nid in topo:
            if nid not in bean_set:
                continue
            lo = max([earliest_slot[nid]] + [slot_of[p] for p in preds[nid] if p in bean_set])
            hi = latest_slot[nid]
            cands = [s for s in sorted_active if lo <= s <= hi]
            if not cands:
                # Fallback to any integer slot in [lo, hi] if Bean chain tightened beyond active_slots
                cands = list(range(lo, hi + 1))
                active_slots.add(cands[0])
                sorted_active = sorted(active_slots)
            slot_of[nid] = cands[0]

        # 5. Refine flexible Bean-node slots to minimize intermediate arena bytes crossing extern barriers
        def _crossing_cost(smap: Dict[str, int]) -> int:
            cost = 0
            for bname, sz in arena_buf_sizes.items():
                users = buf_touchers.get(bname)
                if not users or len(users) <= 1:
                    continue
                positions = [
                    (2 * smap[u]) if u in smap else (2 * ext_idx[u] + 1)
                    for u in users
                ]
                p_min, p_max = min(positions), max(positions)
                # Count extern barriers spanned by this buffer's lifetime
                crossed = 0
                for ei in range(k):
                    epos = 2 * ei + 1
                    if p_min <= epos <= p_max:
                        crossed += 1
                cost += sz * crossed
            return cost

        flex_nodes = [nid for nid in bean_order if earliest_slot[nid] < latest_slot[nid]]
        if flex_nodes:
            cur_cost = _crossing_cost(slot_of)
            changed = True
            iters = 0
            max_iters = max(4, len(flex_nodes) * 3)
            while changed and iters < max_iters:
                changed = False
                iters += 1
                # Single-node moves (iterate both reverse-topo and topo to pull toward consumers/producers)
                for order_seq in (list(reversed(flex_nodes)), list(flex_nodes)):
                    for u in order_seq:
                        lo = max([earliest_slot[u]] + [slot_of[p] for p in preds[u] if p in bean_set])
                        hi = min([latest_slot[u]] + [slot_of[c] for c in adj[u] if c in bean_set])
                        cands = [s for s in sorted_active if lo <= s <= hi]
                        best_s = slot_of[u]
                        best_c = cur_cost
                        for s in cands:
                            if s == slot_of[u]:
                                continue
                            old_s = slot_of[u]
                            slot_of[u] = s
                            c_try = _crossing_cost(slot_of)
                            if c_try < best_c:
                                best_c = c_try
                                best_s = s
                            slot_of[u] = old_s
                        if best_s != slot_of[u]:
                            slot_of[u] = best_s
                            cur_cost = best_c
                            changed = True

                # Connected flexible-component group moves (handles chains u1 -> u2 -> pinned_consumer)
                visited_fc: Set[str] = set()
                flex_set = set(flex_nodes)
                for u in flex_nodes:
                    if u in visited_fc:
                        continue
                    comp: List[str] = []
                    stack = [u]
                    visited_fc.add(u)
                    while stack:
                        cur = stack.pop()
                        comp.append(cur)
                        for nb in (adj[cur] | preds[cur]):
                            if nb in flex_set and nb not in visited_fc:
                                visited_fc.add(nb)
                                stack.append(nb)
                    if len(comp) <= 1:
                        continue
                    comp_set = set(comp)
                    lo_c = max(
                        max(earliest_slot[x] for x in comp),
                        max((slot_of[p] for x in comp for p in preds[x] if p in bean_set and p not in comp_set), default=0),
                    )
                    hi_c = min(
                        min(latest_slot[x] for x in comp),
                        min((slot_of[c] for x in comp for c in adj[x] if c in bean_set and c not in comp_set), default=k),
                    )
                    cands_c = [s for s in sorted_active if lo_c <= s <= hi_c]
                    for s in cands_c:
                        saved = {x: slot_of[x] for x in comp}
                        for x in comp:
                            slot_of[x] = s
                        c_try = _crossing_cost(slot_of)
                        if c_try < cur_cost:
                            cur_cost = c_try
                            changed = True
                            break
                        else:
                            for x, ov in saved.items():
                                slot_of[x] = ov

        # 6. Record hoisted independent nodes (extern-independent Bean nodes folded into an existing segment)
        for u in bean_order:
            if earliest_slot[u] < latest_slot[u]:
                hoisted_set.add(u)

    # Build ordered segments: Bean_slot_0 -> Extern_0 -> Bean_slot_1 -> ... -> Bean_slot_k
    raw_segments: List[MegaHybridSegment] = []
    bean_seg_idx = 0
    for s_idx in range(k + 1):
        seg_nids = [nid for nid in topo if nid in bean_set and slot_of[nid] == s_idx]
        if seg_nids:
            seg_set = set(seg_nids)
            # Compute segment external inputs & outputs
            seg_inputs: List[str] = []
            seg_outputs: List[str] = []
            written_so_far: Set[str] = set()
            for nid in seg_nids:
                for b in node_reads[nid]:
                    if b not in written_so_far and b not in seg_inputs:
                        seg_inputs.append(b)
                for b in node_writes[nid]:
                    written_so_far.add(b)
            for nid in seg_nids:
                for b in node_writes[nid]:
                    # Output if caller-visible or consumed outside this segment
                    outside_users = buf_touchers.get(b, set()) - seg_set
                    is_caller_vis = (bmap[b].kind == "output") or (bmap[b].owner == "caller" and bmap[b].kind != "scratch")
                    if (outside_users or is_caller_vis) and b not in seg_outputs:
                        seg_outputs.append(b)
            seg_hoisted = tuple(nid for nid in seg_nids if nid in hoisted_set)
            raw_segments.append(
                MegaHybridSegment(
                    segment_id=f"{graph.name}_seg_{bean_seg_idx}",
                    kind="bean_segment",
                    node_ids=tuple(seg_nids),
                    extern_node=None,
                    inputs=tuple(seg_inputs),
                    outputs=tuple(seg_outputs),
                    workspace_offset=None,
                    workspace_bytes=0,
                    hoisted_node_ids=seg_hoisted,
                )
            )
            bean_seg_idx += 1

        if s_idx < k:
            en: MegaExternNode = nmap[extern_order[s_idx]]
            raw_segments.append(
                MegaHybridSegment(
                    segment_id=en.name,
                    kind="extern",
                    node_ids=(en.name,),
                    extern_node=en,
                    inputs=tuple(en.all_read_buffers()),
                    outputs=tuple(en.all_write_buffers()),
                    workspace_offset=None,
                    workspace_bytes=int(en.workspace_bytes),
                    hoisted_node_ids=(),
                )
            )

    # Map each node to its segment step index
    node_to_seg_step: Dict[str, int] = {}
    for seg_i, seg in enumerate(raw_segments):
        for nid in seg.node_ids:
            node_to_seg_step[nid] = seg_i

    # Compute unified cross-segment liveness intervals (first_step, last_step) for ALL buffers
    first_step: Dict[str, int] = {}
    last_step: Dict[str, int] = {}

    def _touch_step(bname: str, step: int) -> None:
        if bname not in first_step or step < first_step[bname]:
            first_step[bname] = step
        if bname not in last_step or step > last_step[bname]:
            last_step[bname] = step

    for seg_i, seg in enumerate(raw_segments):
        for nid in seg.node_ids:
            for b in node_reads[nid]:
                _touch_step(b, seg_i)
            for b in node_writes[nid]:
                _touch_step(b, seg_i)

    # Extend liveness across MegaLayerLoop iterations for carried & state buffers
    for lp in graph.layer_loops:
        lp_steps = [node_to_seg_step[nid] for nid in lp.body_node_ids if nid in node_to_seg_step]
        if not lp_steps:
            continue
        lo_lp, hi_lp = min(lp_steps), max(lp_steps)
        for cname in (lp.carried_in_buffer, lp.carried_out_buffer):
            if cname is not None:
                _touch_step(cname, lo_lp)
                _touch_step(cname, hi_lp)
        for sname in lp.layer_state_buffers:
            _touch_step(sname, lo_lp)
            _touch_step(sname, hi_lp)
        # Any arena buffer read before written in loop body persists across iterations
        lp_written: Set[str] = set()
        for seg_i in range(lo_lp, hi_lp + 1):
            for nid in raw_segments[seg_i].node_ids:
                if nid not in set(lp.body_node_ids):
                    continue
                for b in node_reads[nid]:
                    if b in arena_bufs and b not in lp_written:
                        _touch_step(b, lo_lp)
                        _touch_step(b, hi_lp)
                for b in node_writes[nid]:
                    lp_written.add(b)

    buffer_liveness: Dict[str, Tuple[int, int]] = {}
    max_step = max(0, len(raw_segments) - 1)
    for b in graph.buffers:
        if b.name in first_step:
            buffer_liveness[b.name] = (first_step[b.name], last_step[b.name])
        elif b.name in arena_bufs:
            buffer_liveness[b.name] = (0, max_step)

    # Unified 256-byte aligned HBM arena allocation across ALL arena buffers AND extern workspaces
    align_req = HYBRID_ARENA_ALIGNMENT_BYTES
    # Items: (item_kind, item_name, raw_size, aligned_size, align, lifetime)
    alloc_items: List[Tuple[str, str, int, int, int, Tuple[int, int]]] = []
    for bname, buf in arena_bufs.items():
        sz = arena_buf_sizes[bname]
        al = max(align_req, int(buf.alignment_bytes))
        asz = _align_up(sz, al)
        lt = buffer_liveness.get(bname, (0, max_step))
        alloc_items.append(("buffer", bname, sz, asz, al, lt))

    for seg_i, seg in enumerate(raw_segments):
        if seg.kind == "extern" and seg.workspace_bytes > 0:
            ws_sz = int(seg.workspace_bytes)
            ws_asz = _align_up(ws_sz, align_req)
            alloc_items.append(("workspace", seg.segment_id, ws_sz, ws_asz, align_req, (seg_i, seg_i)))

    # Sort descending by aligned size, tie-breaking by start step then name
    alloc_items.sort(key=lambda it: (-it[3], it[5][0], it[0], it[1]))

    placed_items: List[Tuple[str, str, int, int, Tuple[int, int]]] = []  # (kind, name, off, end, lt)
    buffer_offsets: Dict[str, int] = {}
    workspace_offsets: Dict[str, int] = {}
    peak_bytes = 0

    for item_kind, item_name, raw_sz, aligned_sz, al, lt in alloc_items:
        occupied: List[Tuple[int, int]] = []
        for _pk, _pn, poff, pend, plt in placed_items:
            if _intervals_overlap(plt, lt):
                occupied.append((poff, pend))
        occupied.sort()

        merged: List[Tuple[int, int]] = []
        for lo_b, hi_b in occupied:
            if merged and lo_b <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi_b))
            else:
                merged.append((lo_b, hi_b))

        candidates: List[Tuple[int, int]] = []  # (slack, aligned_offset)
        cursor = 0
        for lo_b, hi_b in merged:
            cand = _align_up(cursor, al)
            if cand + aligned_sz <= lo_b:
                candidates.append((lo_b - (cand + aligned_sz), cand))
            cursor = max(cursor, hi_b)
        tail_cand = _align_up(cursor, al)

        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1]))
            chosen_off = candidates[0][1]
        else:
            chosen_off = tail_cand

        chosen_end = chosen_off + aligned_sz
        placed_items.append((item_kind, item_name, chosen_off, chosen_end, lt))
        if item_kind == "buffer":
            buffer_offsets[item_name] = chosen_off
        else:
            workspace_offsets[item_name] = chosen_off
        peak_bytes = max(peak_bytes, chosen_end)

    total_arena_bytes = _align_up(peak_bytes, align_req) if peak_bytes > 0 else 0

    # Independent internal verification of 256B alignment and zero live-interval aliasing
    for i in range(len(placed_items)):
        ik, iname, ioff, iend, ilt = placed_items[i]
        if (ioff % align_req) != 0:
            raise MegaIRValidationError(f"Hybrid arena misalignment on {ik} {iname!r}: offset {ioff}")
        for j in range(i + 1, len(placed_items)):
            jk, jname, joff, jend, jlt = placed_items[j]
            if _intervals_overlap(ilt, jlt):
                if ioff < jend and joff < iend:
                    raise MegaIRValidationError(
                        f"Internal hybrid arena aliasing error between {ik}:{iname} [{ioff},{iend}) "
                        f"and {jk}:{jname} [{joff},{jend}) with overlapping lifetimes {ilt} and {jlt}"
                    )

    # Attach workspace offsets back onto extern segments
    final_segments: List[MegaHybridSegment] = []
    for seg in raw_segments:
        if seg.kind == "extern" and seg.segment_id in workspace_offsets:
            final_segments.append(replace(seg, workspace_offset=workspace_offsets[seg.segment_id]))
        else:
            final_segments.append(seg)

    hoisted_ordered = tuple(nid for nid in topo if nid in hoisted_set)

    cut_opt_cert: Optional[Dict[str, Any]] = None
    if certify_optimal_cuts:
        from bean_cert_opt import certify_mega_plan_optimality

        cert_raw = certify_mega_plan_optimality(
            graph,
            dims=dims,
            arch=arch,
            verify_in_lean=verify_in_lean,
            max_cert_nodes=max_cert_nodes,
            envelope=envelope,
        )
        bp = cert_raw.get("best_partition")
        cut_opt_cert = {
            "status": cert_raw.get("status"),
            "certified": bool(cert_raw.get("certified", False)),
            "lean_verified": cert_raw.get("lean_verified"),
            "lean_elapsed_s": cert_raw.get("lean_elapsed_s"),
            "best_cost": cert_raw.get("best_cost"),
            "lower_bound": cert_raw.get("lower_bound"),
            "achieved_ratio": cert_raw.get("achieved_ratio"),
            "tree_nodes": cert_raw.get("tree_nodes"),
            "best_partition": (
                {"seg_of": list(bp.seg_of), "num_segs": int(bp.num_segs)} if bp is not None else None
            ),
            "topo_node_ids": list(cert_raw.get("topo_node_ids", ())),
            "model_optimality": cert_raw.get("model_optimality"),
        }

    return MegaHybridExecutionPlan(
        graph_name=graph.name,
        segments=tuple(final_segments),
        buffer_offsets=buffer_offsets,
        buffer_sizes=arena_buf_sizes,
        buffer_liveness=buffer_liveness,
        workspace_offsets=workspace_offsets,
        total_arena_bytes=total_arena_bytes,
        alignment_bytes=align_req,
        hoisted_nodes=hoisted_ordered,
        extern_node_names=tuple(extern_order),
        cut_optimality_cert=cut_opt_cert,
    )


def plan_mega_graph(
    graph: MegaGraph,
    dims: Dict[str, int],
    envelope: Optional[Any] = None,
    *,
    certify_optimal_cuts: bool = False,
    arch: str = "sm_90",
    verify_in_lean: bool = True,
    max_cert_nodes: int = 2048,
) -> MegaHybridExecutionPlan:
    """Unified Megakernel DAG planner supporting pure-Bean and hybrid Extern graphs,
    with optional exact `1.00x` Lean-certified fusion-cut optimality (`certify_optimal_cuts=True`)."""
    return plan_mega_hybrid_graph(
        graph,
        dims,
        envelope=envelope,
        certify_optimal_cuts=certify_optimal_cuts,
        arch=arch,
        verify_in_lean=verify_in_lean,
        max_cert_nodes=max_cert_nodes,
    )
