"""Multi-GPU Compositional Execution Engine for Bean v0.4 (P3-16).

Provides:
  1. First-class multi-GPU compositional IR & verification:
     - `CommTileSpec` (`all_reduce` sum/max/min, `reduce_scatter`, `all_gather`),
     - `MultiGpuNode`, `MultiGpuEdge`, `BufferOwnership`, `DeviceTopology`, `MultiGpuMegaGraph`,
     - Explicit device ownership, interconnect topology (`nvlink` / `pcie` / `host_staged`),
       buffer lifetimes, collective ordering & parameter matching across all participating ranks,
       cross-device race detection, global topological rank witness for deadlock freedom,
       and Lean 4 `Bean.Verified.MultiGPU.MultiGpuCert` export.
  2. NVLink / PCIe-aware scheduling & communication-computation overlap:
     - Analytical alpha-beta cost model selecting among `ring`, `tree`, `direct_p2p`, and
       `host_staged` collective algorithms,
     - Chunked pipelining (`num_chunks`) overlapping collective chunks on dedicated communication
       streams (`stream 1`) with independent GEMM tiles on compute streams (`stream 0`) via
       explicit CUDA events.
  3. Multi-backend execution (`MultiGpuExecutor`):
     - `nccl` (`torch.distributed` when initialized and all ranks support PyTorch kernels),
     - `cuda_p2p` (direct `cudaMemcpyPeerAsync` on multi-stream CUDA events when P2P enabled),
     - `cuda_host_staged` (native multi-arch CUDA C++ runtime compiled for ALL detected host GPUs,
       e.g., heterogeneous RTX 3090 `sm_86` + GTX 1070 Ti `sm_61` where P2P is disabled and
       PyTorch lacks `sm_61` kernels),
     - `cpu_sim` (deterministic multi-rank CPU simulation for CPU-only CI).
  4. End-to-end Megatron-style Tensor-Parallel (column-parallel + row-parallel) MLP
     (forward + backward, plus sequence-parallel `all_gather`/`reduce_scatter` variant) and
     Tensor-Parallel Multi-Head Attention (forward + backward), plus comm-compute overlap
     benchmarking.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - optional numerical runtime dependency
    np = None  # type: ignore

from bean_hw import detect_all_cuda_devices, detect_toolchain

# ============================================================================
# 1. Exceptions & Constants
# ============================================================================

VALID_COMM_OPS = ("all_reduce", "reduce_scatter", "all_gather")
VALID_REDUCE_OPS = ("sum", "max", "min")
VALID_ALGORITHMS = ("auto", "ring", "tree", "direct_p2p", "host_staged")
VALID_LINK_KINDS = ("nvlink", "pcie", "host_staged", "local_cpu")

_DTYPE_NBYTES = {
    "f32": 4,
    "f16": 2,
    "bf16": 2,
    "fp8": 1,
    "fp4": 1,
}

_REDUCE_OP_CODE = {
    "sum": 0,
    "max": 1,
    "min": 2,
}


class MultiGpuGraphError(ValueError):
    """Raised when a `MultiGpuMegaGraph` violates ownership, lifetime, race, or deadlock rules."""


class CollectiveMismatchError(MultiGpuGraphError):
    """Raised when collective participants, op, dtype, or elem_count mismatch across ranks."""


class CollectiveDeadlockError(MultiGpuGraphError):
    """Raised when collective ordering diverges across ranks or the wait-for graph has a cycle."""


# ============================================================================
# 2. Device Topology & NVLink / PCIe-Aware Collective Cost Model
# ============================================================================

@dataclass(frozen=True)
class DeviceInfo:
    rank: int
    physical_device_id: int
    name: str
    arch: str
    compute_cap: int
    memory_bytes: int
    backend: str  # "cuda" | "cpu"


@dataclass(frozen=True)
class LinkSpec:
    src_rank: int
    dst_rank: int
    link_kind: str        # "nvlink" | "pcie" | "host_staged" | "local_cpu"
    bandwidth_gbps: float # Unidirectional GB/s
    latency_us: float     # Base transfer latency in microseconds
    p2p_capable: bool


@dataclass
class DeviceTopology:
    devices: Tuple[DeviceInfo, ...]
    links: Dict[Tuple[int, int], LinkSpec]

    @property
    def world_size(self) -> int:
        return len(self.devices)

    @property
    def has_nvlink(self) -> bool:
        return any(l.link_kind == "nvlink" for l in self.links.values())

    @property
    def has_p2p(self) -> bool:
        return bool(self.links) and all(l.p2p_capable for l in self.links.values())

    @property
    def min_interconnect_bw_gbps(self) -> float:
        if not self.links:
            return 0.0
        return min(l.bandwidth_gbps for l in self.links.values())

    def link_between(self, src: int, dst: int) -> LinkSpec:
        if src == dst:
            return LinkSpec(src, dst, "local_cpu", 1000.0, 0.1, True)
        if (src, dst) in self.links:
            return self.links[(src, dst)]
        return LinkSpec(src, dst, "host_staged", 12.0, 25.0, False)

    def select_collective_algorithm(
        self,
        comm_op: str,
        payload_bytes: int,
        participants: Sequence[int],
    ) -> str:
        """Select optimal collective algorithm given physical link topology & payload size."""
        if comm_op not in VALID_COMM_OPS:
            raise ValueError(f"Unsupported comm_op {comm_op!r}")
        p = len(participants)
        if p <= 1:
            return "direct_p2p"

        # Check pair links among participants
        pair_links = [
            self.link_between(a, b)
            for a in participants for b in participants if a != b
        ]
        if not all(l.p2p_capable for l in pair_links):
            return "host_staged"

        if p == 2:
            return "direct_p2p"

        # Latency vs bandwidth crossover for >= 4 ranks on NVLink/PCIe P2P:
        # Tree wins for small latency-bound AllReduce; Ring is bandwidth-optimal for large payloads.
        has_nvl = all(l.link_kind == "nvlink" for l in pair_links)
        tree_threshold = 256 * 1024 if has_nvl else 64 * 1024
        if comm_op == "all_reduce" and payload_bytes <= tree_threshold:
            return "tree"
        return "ring"

    def estimate_collective_time_us(
        self,
        comm_op: str,
        payload_bytes: int,
        participants: Sequence[int],
        algorithm: str = "auto",
        num_chunks: int = 1,
    ) -> float:
        """Analytical Hockney alpha-beta collective latency/bandwidth model (microseconds)."""
        p = len(participants)
        if p <= 1:
            return 0.0
        algo = (
            self.select_collective_algorithm(comm_op, payload_bytes, participants)
            if algorithm == "auto"
            else algorithm
        )
        pair_links = [
            self.link_between(a, b)
            for a in participants for b in participants if a != b
        ]
        bw_gbps = max(1e-3, min(l.bandwidth_gbps for l in pair_links))
        alpha_us = max(l.latency_us for l in pair_links)
        # Convert bytes / (GB/s) -> microseconds: bytes / (bw_gbps * 1e3)
        bytes_per_us = bw_gbps * 1000.0
        n_chunks = max(1, int(num_chunks))

        if algo == "host_staged":
            # D2H from all ranks + host reduce + H2D back (or shard H2D)
            if comm_op == "all_reduce":
                vol = 2.0 * payload_bytes
            else:
                vol = (1.0 + 1.0 / p) * payload_bytes
            return n_chunks * 2.0 * alpha_us + vol / bytes_per_us

        if algo == "direct_p2p":
            if comm_op == "all_reduce":
                vol = float(payload_bytes)
                steps = 2
            else:
                vol = float(payload_bytes) * (p - 1) / p
                steps = 1
            return n_chunks * steps * alpha_us + vol / bytes_per_us

        if algo == "tree":
            depth = math.ceil(math.log2(p))
            steps = 2 * depth if comm_op == "all_reduce" else depth
            vol = (2.0 if comm_op == "all_reduce" else 1.0) * payload_bytes
            return steps * alpha_us + vol / bytes_per_us

        # Bandwidth-optimal Ring algorithm
        if comm_op == "all_reduce":
            steps = 2 * (p - 1)
            vol = 2.0 * ((p - 1) / p) * payload_bytes
        else:
            steps = p - 1
            vol = ((p - 1) / p) * payload_bytes
        return (steps + (n_chunks - 1)) * alpha_us + vol / bytes_per_us

    @classmethod
    def synthetic_topology(
        cls,
        world_size: int = 2,
        link_kind: str = "nvlink",
        bw_gbps: Optional[float] = None,
        latency_us: Optional[float] = None,
        arch: str = "sm_90a",
        device_name: str = "Simulated GPU",
    ) -> "DeviceTopology":
        """Construct a deterministic synthetic topology (NVLink / PCIe / host_staged / CPU)."""
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}")
        if link_kind not in VALID_LINK_KINDS:
            raise ValueError(f"Unsupported link_kind {link_kind!r}")
        defaults = {
            "nvlink": (300.0, 2.5, True),
            "pcie": (24.0, 10.0, True),
            "host_staged": (12.0, 28.0, False),
            "local_cpu": (50.0, 1.0, True),
        }
        def_bw, def_lat, p2p = defaults[link_kind]
        bw = float(def_bw if bw_gbps is None else bw_gbps)
        lat = float(def_lat if latency_us is None else latency_us)
        cc_map = {"sm_61": 61, "sm_80": 80, "sm_86": 86, "sm_89": 89, "sm_90a": 90, "sm_100a": 100, "sm_120a": 120}
        cc = cc_map.get(arch, 86)
        devices = tuple(
            DeviceInfo(
                rank=r,
                physical_device_id=r,
                name=f"{device_name} #{r}",
                arch=arch,
                compute_cap=cc,
                memory_bytes=24 * 1024**3,
                backend="cpu" if link_kind == "local_cpu" else "cuda",
            )
            for r in range(world_size)
        )
        links: Dict[Tuple[int, int], LinkSpec] = {}
        for i in range(world_size):
            for j in range(world_size):
                if i != j:
                    links[(i, j)] = LinkSpec(i, j, link_kind, bw, lat, p2p)
        return cls(devices=devices, links=links)

    @classmethod
    def probe_host_topology(cls) -> "DeviceTopology":
        """Probe physical host CUDA GPUs and pairwise P2P capability honestly.

        Uses `CUDA_DEVICE_ORDER=PCI_BUS_ID` consistent with `nvidia-smi` and `bean_hw`.
        """
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        hw_devs = [d for d in detect_all_cuda_devices() if d.available]
        if not hw_devs:
            return cls.synthetic_topology(world_size=1, link_kind="local_cpu", arch="cpu", device_name="CPU")

        devices = tuple(
            DeviceInfo(
                rank=idx,
                physical_device_id=idx,
                name=d.device_name or f"CUDA Device {idx}",
                arch=d.arch or f"sm_{d.compute_cap}",
                compute_cap=int(d.compute_cap),
                memory_bytes=int(getattr(d, "memory_bytes", 0) or (24 * 1024**3 if d.compute_cap >= 86 else 8 * 1024**3)),
                backend="cuda",
            )
            for idx, d in enumerate(hw_devs)
        )

        # Probe P2P directly via libcudart (independent of PyTorch's arch support list!)
        p2p_matrix: Dict[Tuple[int, int], bool] = {}
        cudart = _load_libcudart()
        for i in range(len(devices)):
            for j in range(len(devices)):
                if i == j:
                    continue
                can_p2p = False
                if cudart is not None:
                    flag = ct.c_int(0)
                    rc = cudart.cudaDeviceCanAccessPeer(ct.byref(flag), ct.c_int(i), ct.c_int(j))
                    can_p2p = (rc == 0 and flag.value != 0)
                p2p_matrix[(i, j)] = can_p2p

        links: Dict[Tuple[int, int], LinkSpec] = {}
        for (i, j), can_p2p in p2p_matrix.items():
            if can_p2p:
                # Distinguish datacenter NVLink vs PCIe P2P conservatively
                same_dc = (devices[i].compute_cap >= 90 and devices[j].compute_cap >= 90)
                kind = "nvlink" if same_dc else "pcie"
                bw = 300.0 if same_dc else 24.0
                lat = 2.5 if same_dc else 10.0
                links[(i, j)] = LinkSpec(i, j, kind, bw, lat, True)
            else:
                links[(i, j)] = LinkSpec(i, j, "host_staged", 12.0, 28.0, False)
        return cls(devices=devices, links=links)


def _load_libcudart() -> Optional[ct.CDLL]:
    for cand in ("libcudart.so", "libcudart.so.12", "/usr/local/cuda/lib64/libcudart.so"):
        try:
            lib = ct.CDLL(cand)
            lib.cudaDeviceCanAccessPeer.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.c_int]
            lib.cudaDeviceCanAccessPeer.restype = ct.c_int
            return lib
        except OSError:
            continue
    return None


# ============================================================================
# 3. Compositional Multi-GPU IR & Static Verification (`MultiGpuMegaGraph`)
# ============================================================================

@dataclass(frozen=True)
class BufferOwnership:
    buf_id: int
    name: str
    owner_rank: int
    shape: Tuple[int, ...]
    dtype: str
    nbytes: int
    alloc_order: int = 0
    free_order: int = 0
    is_replicated: bool = False
    shard_dim: Optional[int] = None


@dataclass(frozen=True)
class CommTileSpec:
    comm_id: int
    comm_op: str                         # "all_reduce" | "reduce_scatter" | "all_gather"
    reduce_op: str = "sum"               # "sum" | "max" | "min"
    participants: Tuple[int, ...] = (0, 1)
    elem_count: int = 0
    dtype: str = "f32"
    group_id: int = 0
    num_chunks: int = 1
    algorithm: str = "auto"              # "auto" | "ring" | "tree" | "direct_p2p" | "host_staged"
    stream_id: int = 1

    def canonical_signature(self) -> Tuple[Any, ...]:
        return (
            self.comm_id,
            self.comm_op,
            self.reduce_op,
            self.group_id,
            tuple(self.participants),
            self.elem_count,
            self.dtype,
        )

    @property
    def payload_bytes(self) -> int:
        return self.elem_count * _DTYPE_NBYTES.get(self.dtype, 4)


@dataclass
class MultiGpuNode:
    node_id: int
    rank: int
    kind: str                            # "compute" | "collective" | "p2p_send" | "p2p_recv"
    op_name: str
    local_order: int
    stream_id: int = 0
    read_bufs: Tuple[int, ...] = ()
    write_bufs: Tuple[int, ...] = ()
    comm_spec: Optional[CommTileSpec] = None
    peer_rank: Optional[int] = None
    transfer_id: int = 0
    chunk_idx: int = 0
    num_chunks: int = 1
    est_compute_us: float = 0.0
    est_comm_us: float = 0.0


@dataclass(frozen=True)
class MultiGpuEdge:
    src_node: int
    dst_node: int
    kind: str                            # "local_dep" | "collective_sync" | "p2p_event" | "stream_event"
    buf_id: int = -1
    comm_id: Optional[int] = None
    event_id: int = 0


@dataclass
class MultiGpuValidationReport:
    valid: bool
    collective_matching_ok: bool
    buffer_lifetimes_ok: bool
    cross_device_race_free: bool
    deadlock_free: bool
    rank_witness: List[int]
    hb_pairs: List[Tuple[int, int]]
    errors: List[str] = field(default_factory=list)


@dataclass
class OverlapScheduleReport:
    num_chunks: int
    algorithm: str
    sequential_us: float
    overlapped_us: float
    overlap_speedup: float
    hidden_comm_fraction: float
    events_inserted: int


@dataclass
class MultiGpuMegaGraph:
    name: str
    topology: DeviceTopology
    buffers: Dict[Tuple[int, int], BufferOwnership] = field(default_factory=dict)  # (buf_id, owner_rank) -> BufferOwnership
    nodes: List[MultiGpuNode] = field(default_factory=list)
    edges: List[MultiGpuEdge] = field(default_factory=list)

    def add_buffer(self, buf: BufferOwnership) -> None:
        self.buffers[(buf.buf_id, buf.owner_rank)] = buf

    def add_node(self, node: MultiGpuNode) -> int:
        if node.node_id != len(self.nodes):
            raise ValueError(f"Expected contiguous node_id={len(self.nodes)}, got {node.node_id}")
        self.nodes.append(node)
        return node.node_id

    def add_edge(self, edge: MultiGpuEdge) -> None:
        self.edges.append(edge)

    def validate(self, raise_on_error: bool = False) -> MultiGpuValidationReport:
        """Formally validate ownership, lifetimes, collective matching, race freedom & deadlock freedom."""
        errors: List[str] = []
        ws = self.topology.world_size
        n_nodes = len(self.nodes)

        # 1. Node & topology basic checks
        if ws <= 0 or n_nodes == 0:
            errors.append("Empty topology or graph")
        for idx, nd in enumerate(self.nodes):
            if nd.node_id != idx:
                errors.append(f"Non-contiguous node_id {nd.node_id} at index {idx}")
            if nd.rank < 0 or nd.rank >= ws:
                errors.append(f"Node {nd.node_id} has invalid rank {nd.rank} (world_size={ws})")

        # 2. Buffer ownership & lifetimes
        lifetimes_ok = True
        for (bid, owner), buf in self.buffers.items():
            if owner < 0 or owner >= ws:
                errors.append(f"Buffer {bid} invalid owner_rank {owner}")
                lifetimes_ok = False
            if buf.alloc_order > buf.free_order or buf.nbytes <= 0:
                errors.append(f"Buffer {bid} on rank {owner} invalid lifetime [{buf.alloc_order}, {buf.free_order}]")
                lifetimes_ok = False

        for nd in self.nodes:
            for bid in list(nd.read_bufs) + list(nd.write_bufs):
                buf = self.buffers.get((bid, nd.rank))
                if buf is None:
                    errors.append(
                        f"Ownership violation: node {nd.node_id} (rank {nd.rank}) accesses buffer {bid} "
                        f"not owned by rank {nd.rank}"
                    )
                    lifetimes_ok = False
                elif not (buf.alloc_order <= nd.local_order <= buf.free_order):
                    errors.append(
                        f"Lifetime violation: node {nd.node_id} (order {nd.local_order}) accesses "
                        f"buffer {bid} outside [{buf.alloc_order}, {buf.free_order}]"
                    )
                    lifetimes_ok = False

        # 3. Collective matching & rank-order consistency
        collective_ok = True
        coll_by_rank_cid: Dict[Tuple[int, int], MultiGpuNode] = {}
        coll_nodes_by_cid: Dict[int, List[MultiGpuNode]] = {}
        for nd in self.nodes:
            if nd.kind == "collective":
                if nd.comm_spec is None:
                    errors.append(f"Collective node {nd.node_id} missing comm_spec")
                    collective_ok = False
                    continue
                cs = nd.comm_spec
                if cs.comm_op not in VALID_COMM_OPS:
                    errors.append(f"Invalid comm_op {cs.comm_op!r} on node {nd.node_id}")
                    collective_ok = False
                if cs.reduce_op not in VALID_REDUCE_OPS:
                    errors.append(f"Invalid reduce_op {cs.reduce_op!r} on node {nd.node_id}")
                    collective_ok = False
                parts = list(cs.participants)
                if not parts or parts != sorted(set(parts)) or any(r < 0 or r >= ws for r in parts):
                    errors.append(f"Invalid participants {parts} on comm_id={cs.comm_id}")
                    collective_ok = False
                if nd.rank not in parts:
                    errors.append(f"Node {nd.node_id} rank {nd.rank} not in participants {parts}")
                    collective_ok = False
                if cs.elem_count <= 0:
                    errors.append(f"Collective comm_id={cs.comm_id} has non-positive elem_count")
                    collective_ok = False
                if cs.comm_op in ("reduce_scatter", "all_gather") and parts and (cs.elem_count % len(parts) != 0):
                    errors.append(
                        f"{cs.comm_op} comm_id={cs.comm_id} elem_count={cs.elem_count} "
                        f"not divisible by {len(parts)} participants"
                    )
                    collective_ok = False
                key = (nd.rank, cs.comm_id)
                if key in coll_by_rank_cid:
                    errors.append(f"Duplicate comm_id={cs.comm_id} on rank {nd.rank}")
                    collective_ok = False
                coll_by_rank_cid[key] = nd
                coll_nodes_by_cid.setdefault(cs.comm_id, []).append(nd)

        for cid, cnodes in coll_nodes_by_cid.items():
            ref_spec = cnodes[0].comm_spec
            assert ref_spec is not None
            for r in ref_spec.participants:
                peer = coll_by_rank_cid.get((r, cid))
                if peer is None:
                    errors.append(f"Collective mismatch: comm_id={cid} missing participant rank {r}")
                    collective_ok = False
                elif peer.comm_spec is None or peer.comm_spec.canonical_signature() != ref_spec.canonical_signature():
                    errors.append(
                        f"Collective parameter mismatch for comm_id={cid} on rank {r}: "
                        f"{peer.comm_spec.canonical_signature() if peer.comm_spec else None} "
                        f"!= {ref_spec.canonical_signature()}"
                    )
                    collective_ok = False

        # Verify collective ordering matches identically across all shared participants
        for r1 in range(ws):
            r1_colls = sorted(
                [nd for nd in self.nodes if nd.rank == r1 and nd.kind == "collective" and nd.comm_spec is not None],
                key=lambda x: x.local_order,
            )
            for i in range(len(r1_colls)):
                for j in range(i + 1, len(r1_colls)):
                    c1 = r1_colls[i].comm_spec
                    c2 = r1_colls[j].comm_spec
                    assert c1 is not None and c2 is not None
                    shared = set(c1.participants).intersection(c2.participants)
                    for r2 in shared:
                        p1 = coll_by_rank_cid.get((r2, c1.comm_id))
                        p2 = coll_by_rank_cid.get((r2, c2.comm_id))
                        if p1 is None or p2 is None or not (p1.local_order < p2.local_order):
                            errors.append(
                                f"Collective rank-order deadlock: rank {r1} executes "
                                f"comm {c1.comm_id} -> comm {c2.comm_id}, while rank {r2} does not"
                            )
                            collective_ok = False

        # 4. Global topological rank witness for deadlock freedom
        # Collapse participants of the same comm_id into one equivalence class (equal barrier rank)
        parent = list(range(n_nodes))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for cnodes in coll_nodes_by_cid.values():
            for nd in cnodes[1:]:
                union(cnodes[0].node_id, nd.node_id)

        adj: Dict[int, set] = {find(i): set() for i in range(n_nodes)}
        indeg: Dict[int, int] = {find(i): 0 for i in range(n_nodes)}

        def add_wait_arc(u: int, v: int, reason: str) -> None:
            ru, rv = find(u), find(v)
            if ru == rv:
                errors.append(f"Self-cycle in wait-for graph via {reason}: node {u} -> node {v}")
                return
            if rv not in adj[ru]:
                adj[ru].add(rv)
                indeg[rv] = indeg.get(rv, 0) + 1

        # Explicit edges
        for e in self.edges:
            if not (0 <= e.src_node < n_nodes and 0 <= e.dst_node < n_nodes):
                errors.append(f"Edge ({e.src_node} -> {e.dst_node}) out of range")
                continue
            add_wait_arc(e.src_node, e.dst_node, f"edge:{e.kind}")

        # Same-device, same-stream local ordering
        by_dev_stream: Dict[Tuple[int, int], List[MultiGpuNode]] = {}
        for nd in self.nodes:
            by_dev_stream.setdefault((nd.rank, nd.stream_id), []).append(nd)
        for (_, _), group in by_dev_stream.items():
            group.sort(key=lambda x: x.local_order)
            for i in range(len(group) - 1):
                if group[i].local_order < group[i + 1].local_order:
                    add_wait_arc(group[i].node_id, group[i + 1].node_id, "stream_order")

        # Kahn's topological layering gives a strict integer rank witness
        q = [c for c, deg in indeg.items() if deg == 0]
        comp_rank: Dict[int, int] = {c: 0 for c in q}
        visited = 0
        head = 0
        while head < len(q):
            u = q[head]
            head += 1
            visited += 1
            for v in adj.get(u, ()):
                comp_rank[v] = max(comp_rank.get(v, 0), comp_rank[u] + 1)
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)

        deadlock_free = (visited == len(indeg)) and not any("Self-cycle" in e for e in errors)
        if not deadlock_free:
            errors.append("Deadlock detected: combined local + collective wait-for graph contains a cycle")
            rank_witness = [0] * n_nodes
        else:
            rank_witness = [comp_rank[find(i)] for i in range(n_nodes)]

        # 5. Compute transitive happens-before closure over explicit edges
        direct_adj: Dict[int, List[int]] = {i: [] for i in range(n_nodes)}
        for e in self.edges:
            if 0 <= e.src_node < n_nodes and 0 <= e.dst_node < n_nodes:
                direct_adj[e.src_node].append(e.dst_node)

        hb_set: set[Tuple[int, int]] = set()
        for src in range(n_nodes):
            stack = list(direct_adj[src])
            seen = set()
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                hb_set.add((src, cur))
                stack.extend(direct_adj[cur])
        hb_pairs = sorted(hb_set)

        # 6. Cross-device & same-device race check
        race_free = True
        sync_ids = {
            nd.node_id for nd in self.nodes
            if nd.kind in ("collective", "p2p_send", "p2p_recv")
        }

        def has_cross_sync(u: int, v: int) -> bool:
            if (u, v) not in hb_set:
                return False
            for s in sync_ids:
                if (s == u or (u, s) in hb_set) and (s == v or (s, v) in hb_set):
                    return True
            return False

        # Gather all (node_id, rank, buf_id, is_write)
        access_records: List[Tuple[int, int, int, bool]] = []
        for nd in self.nodes:
            for b in nd.read_bufs:
                access_records.append((nd.node_id, nd.rank, b, False))
            for b in nd.write_bufs:
                access_records.append((nd.node_id, nd.rank, b, True))

        for i in range(len(access_records)):
            u, dev_u, bu, wu = access_records[i]
            for j in range(i + 1, len(access_records)):
                v, dev_v, bv, wv = access_records[j]
                if u == v or bu != bv or not (wu or wv):
                    continue
                if dev_u == dev_v:
                    ordered = (u, v) in hb_set or (v, u) in hb_set
                    if not ordered:
                        # Also allow same-stream sequential order
                        nu, nv = self.nodes[u], self.nodes[v]
                        ordered = (nu.stream_id == nv.stream_id and nu.local_order != nv.local_order)
                    if not ordered:
                        errors.append(
                            f"Same-device race on rank {dev_u} buf {bu} between nodes {u} and {v}"
                        )
                        race_free = False
                else:
                    if not (has_cross_sync(u, v) or has_cross_sync(v, u)):
                        errors.append(
                            f"Cross-device race on buf {bu} between node {u} (rank {dev_u}) "
                            f"and node {v} (rank {dev_v}): missing matched collective/P2P sync"
                        )
                        race_free = False

        valid = collective_ok and lifetimes_ok and race_free and deadlock_free and (len(errors) == 0)
        report = MultiGpuValidationReport(
            valid=valid,
            collective_matching_ok=collective_ok,
            buffer_lifetimes_ok=lifetimes_ok,
            cross_device_race_free=race_free,
            deadlock_free=deadlock_free,
            rank_witness=rank_witness,
            hb_pairs=hb_pairs,
            errors=errors,
        )
        if raise_on_error and not valid:
            if not deadlock_free or any("deadlock" in e.lower() for e in errors):
                raise CollectiveDeadlockError("; ".join(errors))
            if not collective_ok:
                raise CollectiveMismatchError("; ".join(errors))
            raise MultiGpuGraphError("; ".join(errors))
        return report

    def schedule_comm_compute_overlap(
        self,
        total_compute_us: float,
        comm_op: str,
        payload_bytes: int,
        participants: Optional[Sequence[int]] = None,
        num_chunks: int = 2,
        algorithm: str = "auto",
    ) -> OverlapScheduleReport:
        """Model & schedule chunked GEMM-compute + collective communication overlap on 2 CUDA streams."""
        parts = tuple(range(self.topology.world_size)) if participants is None else tuple(participants)
        n_chunks = max(1, int(num_chunks))
        algo = (
            self.topology.select_collective_algorithm(comm_op, payload_bytes, parts)
            if algorithm == "auto"
            else algorithm
        )
        seq_comm_us = self.topology.estimate_collective_time_us(
            comm_op, payload_bytes, parts, algorithm=algo, num_chunks=1
        )
        seq_total = total_compute_us + seq_comm_us

        chunk_comp = total_compute_us / n_chunks
        chunk_bytes = max(1, payload_bytes // n_chunks)
        chunk_comm = self.topology.estimate_collective_time_us(
            comm_op, chunk_bytes, parts, algorithm=algo, num_chunks=1
        )

        # Two-stage pipeline (stream 0 compute, stream 1 comm, synced per chunk via CUDA events):
        # chunk c finishes compute at (c + 1) * chunk_comp, starts comm at max(comp_end[c], comm_end[c-1])
        comm_end = 0.0
        for c in range(n_chunks):
            comp_end = (c + 1) * chunk_comp
            comm_start = max(comp_end, comm_end)
            comm_end = comm_start + chunk_comm
        overlapped_total = max(total_compute_us, comm_end)
        speedup = seq_total / max(overlapped_total, 1e-9)
        hidden = max(0.0, (seq_total - overlapped_total) / max(seq_comm_us, 1e-9))
        return OverlapScheduleReport(
            num_chunks=n_chunks,
            algorithm=algo,
            sequential_us=seq_total,
            overlapped_us=overlapped_total,
            overlap_speedup=speedup,
            hidden_comm_fraction=min(1.0, hidden),
            events_inserted=n_chunks * len(parts),
        )

    def to_lean_cert(self, cert_name: str = "exportedMultiGpuCert") -> str:
        """Export this graph as a Lean 4 `Bean.Verified.MultiGPU.MultiGpuCert` definition."""
        rep = self.validate(raise_on_error=False)

        def lean_link_kind(k: str) -> str:
            return {"nvlink": ".nvlink", "pcie": ".pcie", "host_staged": ".hostStaged"}.get(k, ".hostStaged")

        def lean_comm_op(op: str) -> str:
            return {"all_reduce": ".allReduce", "reduce_scatter": ".reduceScatter", "all_gather": ".allGather"}[op]

        def lean_red(r: str) -> str:
            return {"sum": ".sum", "max": ".max", "min": ".min"}[r]

        def lean_dtype(dt: str) -> str:
            return {"f32": ".f32", "f16": ".f16", "bf16": ".bf16", "fp8": ".fp8", "fp4": ".fp4"}.get(dt, ".f32")

        topo_items = [
            f"{{ src := {l.src_rank}, dst := {l.dst_rank}, kind := {lean_link_kind(l.link_kind)}, bwGbps := {max(1, int(round(l.bandwidth_gbps)))} }}"
            for l in self.topology.links.values()
        ]
        groups_seen: Dict[int, Tuple[int, ...]] = {}
        stage_items = []
        for nd in self.nodes:
            if nd.kind == "collective" and nd.comm_spec is not None:
                cs = nd.comm_spec
                groups_seen[cs.group_id] = cs.participants
                parts_s = "[" + ", ".join(str(r) for r in cs.participants) + "]"
                kind_s = (
                    f".collective {{ commId := {cs.comm_id}, commOp := {lean_comm_op(cs.comm_op)}, "
                    f"reduceKind := {lean_red(cs.reduce_op)}, groupId := {cs.group_id}, "
                    f"participants := {parts_s}, elemCount := {cs.elem_count}, dtype := {lean_dtype(cs.dtype)} }}"
                )
            elif nd.kind == "p2p_send" and nd.peer_rank is not None:
                kind_s = f".p2pSend {nd.peer_rank} {nd.transfer_id}"
            elif nd.kind == "p2p_recv" and nd.peer_rank is not None:
                kind_s = f".p2pRecv {nd.peer_rank} {nd.transfer_id}"
            else:
                kind_s = ".compute"
            stage_items.append(
                f"{{ stageId := {nd.node_id}, device := {nd.rank}, localOrder := {nd.local_order}, "
                f"streamId := {nd.stream_id}, kind := {kind_s} }}"
            )

        group_items = [
            f"{{ groupId := {gid}, participants := [" + ", ".join(str(r) for r in parts) + "] }"
            for gid, parts in sorted(groups_seen.items())
        ]
        edge_items = []
        for e in self.edges:
            if e.kind == "collective_sync":
                ek = f".collectiveSync {e.comm_id or 0}"
            elif e.kind == "p2p_event":
                ek = f".p2pEvent {e.event_id}"
            elif e.kind == "stream_event":
                ek = f".streamEvent {e.event_id}"
            else:
                ek = ".localDep"
            edge_items.append(f"{{ src := {e.src_node}, dst := {e.dst_node}, kind := {ek} }}")

        lt_items = [
            f"{{ bufId := {b.buf_id}, ownerDevice := {b.owner_rank}, allocOrder := {b.alloc_order}, "
            f"freeOrder := {b.free_order}, sizeBytes := {b.nbytes} }}"
            for _, b in sorted(self.buffers.items())
        ]
        acc_items = []
        for nd in self.nodes:
            for bid in nd.write_bufs:
                nb = self.buffers[(bid, nd.rank)].nbytes if (bid, nd.rank) in self.buffers else 4
                acc_items.append(
                    f"{{ stageId := {nd.node_id}, device := {nd.rank}, bufId := {bid}, "
                    f"isWrite := true, byteStart := 0, byteEnd := {nb} }}"
                )
            for bid in nd.read_bufs:
                nb = self.buffers[(bid, nd.rank)].nbytes if (bid, nd.rank) in self.buffers else 4
                acc_items.append(
                    f"{{ stageId := {nd.node_id}, device := {nd.rank}, bufId := {bid}, "
                    f"isWrite := false, byteStart := 0, byteEnd := {nb} }}"
                )

        ranks_s = "[" + ", ".join(str(r) for r in rep.rank_witness) + "]"
        hb_s = "[" + ", ".join(f"({u}, {v})" for u, v in rep.hb_pairs) + "]"

        return (
            f"def {cert_name} : Bean.Verified.MultiGPU.MultiGpuCert :=\n"
            f"  {{ worldSize := {self.topology.world_size}\n"
            f"    topology := [{', '.join(topo_items)}]\n"
            f"    groups := [{', '.join(group_items)}]\n"
            f"    stages := [\n      " + ",\n      ".join(stage_items) + "\n    ]\n"
            f"    edges := [{', '.join(edge_items)}]\n"
            f"    lifetimes := [{', '.join(lt_items)}]\n"
            f"    accesses := [{', '.join(acc_items)}]\n"
            f"    ranks := {ranks_s}\n"
            f"    hbPairs := {hb_s}\n"
            f"  }}\n"
        )


# ============================================================================
# 4. Native Multi-Arch CUDA Runtime (Works on Heterogeneous sm_86 + sm_61 GPUs!)
# ============================================================================

_NATIVE_MULTIGPU_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>

#define MAX_RANKS 16
#define MAX_EVENTS 32

struct RankCtx {
    int dev_id;
    cudaStream_t stream_comp;
    cudaStream_t stream_comm;
    cudaEvent_t comp_events[MAX_EVENTS];
    cudaEvent_t comm_events[MAX_EVENTS];
    float* h_stage;
    size_t h_stage_elems;
};

static int g_num_ranks = 0;
static RankCtx g_ranks[MAX_RANKS];
static int g_p2p_matrix[MAX_RANKS][MAX_RANKS];

static int ensure_host_stage(int r, size_t elems) {
    if (g_ranks[r].h_stage_elems >= elems && g_ranks[r].h_stage != nullptr) return 0;
    if (g_ranks[r].h_stage != nullptr) {
        cudaFreeHost(g_ranks[r].h_stage);
        g_ranks[r].h_stage = nullptr;
        g_ranks[r].h_stage_elems = 0;
    }
    size_t cap = elems < 1024 ? 1024 : elems;
    cudaError_t err = cudaHostAlloc((void**)&g_ranks[r].h_stage, cap * sizeof(float), cudaHostAllocPortable);
    if (err != cudaSuccess) return (int)err;
    g_ranks[r].h_stage_elems = cap;
    return 0;
}

// Tiled 16x16 SGEMM supporting NN, NT, TN, TT on ALL CUDA architectures (sm_61..sm_90a)
__global__ void bean_mgpu_gemm_f32_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    int transA, int transB,
    float alpha, float beta)
{
    __shared__ float sA[16][16];
    __shared__ float sB[16][16];

    const int row = blockIdx.y * 16 + threadIdx.y;
    const int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < (K + 15) / 16; ++t) {
        const int a_k = t * 16 + threadIdx.x;
        const int b_k = t * 16 + threadIdx.y;
        float va = 0.0f;
        if (row < M && a_k < K) {
            va = transA ? A[(size_t)a_k * M + row] : A[(size_t)row * K + a_k];
        }
        float vb = 0.0f;
        if (b_k < K && col < N) {
            vb = transB ? B[(size_t)col * K + b_k] : B[(size_t)b_k * N + col];
        }
        sA[threadIdx.y][threadIdx.x] = va;
        sB[threadIdx.y][threadIdx.x] = vb;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(sA[threadIdx.y][i], sB[i][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        size_t idx = (size_t)row * N + col;
        C[idx] = (beta == 0.0f) ? (alpha * acc) : (alpha * acc + beta * C[idx]);
    }
}

__global__ void bean_mgpu_add_bias_f32_kernel(float* __restrict__ X, const float* __restrict__ b, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        X[idx] += b[idx % N];
    }
}

__global__ void bean_mgpu_gelu_fwd_f32_kernel(const float* __restrict__ X, float* __restrict__ Y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = X[idx];
        // Exact erf-based GELU matching PyTorch F.gelu(approximate='none')
        Y[idx] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    }
}

__global__ void bean_mgpu_gelu_bwd_f32_kernel(
    const float* __restrict__ X, const float* __restrict__ dY, float* __restrict__ dX, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = X[idx];
        float cdf = 0.5f * (1.0f + erff(x * 0.7071067811865475f));
        float pdf = 0.3989422804014327f * expf(-0.5f * x * x);
        dX[idx] = dY[idx] * (cdf + x * pdf);
    }
}

__global__ void bean_mgpu_reduce_inplace_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int n, int op) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float a = dst[idx];
        float b = src[idx];
        if (op == 0) dst[idx] = a + b;
        else if (op == 1) dst[idx] = fmaxf(a, b);
        else dst[idx] = fminf(a, b);
    }
}

extern "C" int mgpu_init(int num_ranks, const int* dev_ids) {
    if (num_ranks <= 0 || num_ranks > MAX_RANKS) return -1;
    // Clean up any previous init
    for (int r = 0; r < g_num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        for (int e = 0; e < MAX_EVENTS; ++e) {
            cudaEventDestroy(g_ranks[r].comp_events[e]);
            cudaEventDestroy(g_ranks[r].comm_events[e]);
        }
        cudaStreamDestroy(g_ranks[r].stream_comp);
        cudaStreamDestroy(g_ranks[r].stream_comm);
        if (g_ranks[r].h_stage != nullptr) cudaFreeHost(g_ranks[r].h_stage);
    }
    memset(g_ranks, 0, sizeof(g_ranks));
    memset(g_p2p_matrix, 0, sizeof(g_p2p_matrix));
    g_num_ranks = num_ranks;

    for (int r = 0; r < num_ranks; ++r) {
        int dev = dev_ids[r];
        g_ranks[r].dev_id = dev;
        cudaError_t err = cudaSetDevice(dev);
        if (err != cudaSuccess) return (int)err;
        if ((err = cudaStreamCreateWithFlags(&g_ranks[r].stream_comp, cudaStreamNonBlocking)) != cudaSuccess) return (int)err;
        if ((err = cudaStreamCreateWithFlags(&g_ranks[r].stream_comm, cudaStreamNonBlocking)) != cudaSuccess) return (int)err;
        for (int e = 0; e < MAX_EVENTS; ++e) {
            if ((err = cudaEventCreate(&g_ranks[r].comp_events[e])) != cudaSuccess) return (int)err;
            if ((err = cudaEventCreate(&g_ranks[r].comm_events[e])) != cudaSuccess) return (int)err;
        }
    }
    for (int i = 0; i < num_ranks; ++i) {
        for (int j = 0; j < num_ranks; ++j) {
            if (i == j) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, g_ranks[i].dev_id, g_ranks[j].dev_id);
            g_p2p_matrix[i][j] = can;
            if (can) {
                cudaSetDevice(g_ranks[i].dev_id);
                cudaError_t err = cudaDeviceEnablePeerAccess(g_ranks[j].dev_id, 0);
                if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            }
        }
    }
    return 0;
}

extern "C" uint64_t mgpu_alloc_f32(int rank, size_t elems) {
    if (rank < 0 || rank >= g_num_ranks) return 0;
    if (cudaSetDevice(g_ranks[rank].dev_id) != cudaSuccess) return 0;
    float* ptr = nullptr;
    if (cudaMalloc(&ptr, elems * sizeof(float)) != cudaSuccess) return 0;
    return (uint64_t)(uintptr_t)ptr;
}

extern "C" int mgpu_free(int rank, uint64_t ptr_u64) {
    if (rank < 0 || rank >= g_num_ranks || ptr_u64 == 0) return 0;
    cudaSetDevice(g_ranks[rank].dev_id);
    return (int)cudaFree((void*)(uintptr_t)ptr_u64);
}

extern "C" int mgpu_h2d_f32(int rank, uint64_t dst_u64, const float* src, size_t elems) {
    cudaSetDevice(g_ranks[rank].dev_id);
    return (int)cudaMemcpy((void*)(uintptr_t)dst_u64, src, elems * sizeof(float), cudaMemcpyHostToDevice);
}

extern "C" int mgpu_d2h_f32(int rank, float* dst, uint64_t src_u64, size_t elems) {
    cudaSetDevice(g_ranks[rank].dev_id);
    return (int)cudaMemcpy(dst, (const void*)(uintptr_t)src_u64, elems * sizeof(float), cudaMemcpyDeviceToHost);
}

extern "C" int mgpu_sync_all() {
    for (int r = 0; r < g_num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

extern "C" int mgpu_gemm_f32(
    int rank, uint64_t dA, uint64_t dB, uint64_t dC,
    int M, int N, int K, int transA, int transB, float alpha, float beta)
{
    cudaSetDevice(g_ranks[rank].dev_id);
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    bean_mgpu_gemm_f32_kernel<<<grid, block, 0, g_ranks[rank].stream_comp>>>(
        (const float*)(uintptr_t)dA, (const float*)(uintptr_t)dB, (float*)(uintptr_t)dC,
        M, N, K, transA, transB, alpha, beta
    );
    return (int)cudaGetLastError();
}

extern "C" int mgpu_add_bias_f32(int rank, uint64_t dX, uint64_t dBias, int M, int N) {
    cudaSetDevice(g_ranks[rank].dev_id);
    int total = M * N;
    int block = 256;
    int grid = (total + block - 1) / block;
    bean_mgpu_add_bias_f32_kernel<<<grid, block, 0, g_ranks[rank].stream_comp>>>(
        (float*)(uintptr_t)dX, (const float*)(uintptr_t)dBias, M, N
    );
    return (int)cudaGetLastError();
}

extern "C" int mgpu_gelu_fwd_f32(int rank, uint64_t dX, uint64_t dY, int n) {
    cudaSetDevice(g_ranks[rank].dev_id);
    int block = 256;
    int grid = (n + block - 1) / block;
    bean_mgpu_gelu_fwd_f32_kernel<<<grid, block, 0, g_ranks[rank].stream_comp>>>(
        (const float*)(uintptr_t)dX, (float*)(uintptr_t)dY, n
    );
    return (int)cudaGetLastError();
}

extern "C" int mgpu_gelu_bwd_f32(int rank, uint64_t dX_in, uint64_t dY, uint64_t dX_out, int n) {
    cudaSetDevice(g_ranks[rank].dev_id);
    int block = 256;
    int grid = (n + block - 1) / block;
    bean_mgpu_gelu_bwd_f32_kernel<<<grid, block, 0, g_ranks[rank].stream_comp>>>(
        (const float*)(uintptr_t)dX_in, (const float*)(uintptr_t)dY, (float*)(uintptr_t)dX_out, n
    );
    return (int)cudaGetLastError();
}

static inline float reduce_scalar(float a, float b, int op) {
    if (op == 0) return a + b;
    if (op == 1) return a > b ? a : b;
    return a < b ? a : b;
}

// Physical multi-GPU AllReduce with chunked stream/event pipelining (P2P or pinned host-staged)
extern "C" int mgpu_all_reduce_f32(
    int num_ranks, const uint64_t* d_in, const uint64_t* d_out,
    size_t n_elems, int reduce_op, int num_chunks, int use_p2p)
{
    if (num_ranks <= 0 || num_ranks > g_num_ranks) return -1;
    if (num_chunks < 1) num_chunks = 1;
    if (num_chunks > MAX_EVENTS) num_chunks = MAX_EVENTS;

    // Ensure compute streams finish producing input before comm streams read
    for (int r = 0; r < num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        cudaEventRecord(g_ranks[r].comp_events[0], g_ranks[r].stream_comp);
        cudaStreamWaitEvent(g_ranks[r].stream_comm, g_ranks[r].comp_events[0], 0);
    }

    int all_p2p = use_p2p;
    for (int i = 0; i < num_ranks && all_p2p; ++i)
        for (int j = 0; j < num_ranks && all_p2p; ++j)
            if (i != j && !g_p2p_matrix[i][j]) all_p2p = 0;

    if (all_p2p && num_ranks >= 2) {
        // Direct P2P: copy into rank 0 staging, reduce on rank 0 GPU, broadcast via cudaMemcpyPeerAsync
        cudaSetDevice(g_ranks[0].dev_id);
        float* d_tmp = nullptr;
        cudaError_t err = cudaMalloc(&d_tmp, n_elems * sizeof(float));
        if (err != cudaSuccess) return (int)err;
        if (d_in[0] != d_out[0]) {
            cudaMemcpyAsync((void*)(uintptr_t)d_out[0], (const void*)(uintptr_t)d_in[0],
                            n_elems * sizeof(float), cudaMemcpyDeviceToDevice, g_ranks[0].stream_comm);
        }
        int block = 256;
        int grid = (int)((n_elems + block - 1) / block);
        for (int r = 1; r < num_ranks; ++r) {
            cudaMemcpyPeerAsync(d_tmp, g_ranks[0].dev_id,
                                (const void*)(uintptr_t)d_in[r], g_ranks[r].dev_id,
                                n_elems * sizeof(float), g_ranks[0].stream_comm);
            bean_mgpu_reduce_inplace_f32_kernel<<<grid, block, 0, g_ranks[0].stream_comm>>>(
                (float*)(uintptr_t)d_out[0], d_tmp, (int)n_elems, reduce_op
            );
        }
        for (int r = 1; r < num_ranks; ++r) {
            cudaMemcpyPeerAsync((void*)(uintptr_t)d_out[r], g_ranks[r].dev_id,
                                (const void*)(uintptr_t)d_out[0], g_ranks[0].dev_id,
                                n_elems * sizeof(float), g_ranks[0].stream_comm);
        }
        cudaStreamSynchronize(g_ranks[0].stream_comm);
        cudaFree(d_tmp);
        return 0;
    }

    // Pinned host-staged chunked AllReduce (works on ANY multi-GPU host including sm_86 + sm_61!)
    for (int r = 0; r < num_ranks; ++r) {
        int rc = ensure_host_stage(r, n_elems);
        if (rc != 0) return rc;
    }
    size_t chunk_sz = (n_elems + num_chunks - 1) / num_chunks;
    for (int c = 0; c < num_chunks; ++c) {
        size_t off = (size_t)c * chunk_sz;
        if (off >= n_elems) break;
        size_t cnt = std::min(chunk_sz, n_elems - off);
        for (int r = 0; r < num_ranks; ++r) {
            cudaSetDevice(g_ranks[r].dev_id);
            cudaMemcpyAsync(g_ranks[r].h_stage + off,
                            ((const float*)(uintptr_t)d_in[r]) + off,
                            cnt * sizeof(float), cudaMemcpyDeviceToHost, g_ranks[r].stream_comm);
        }
        for (int r = 0; r < num_ranks; ++r) {
            cudaSetDevice(g_ranks[r].dev_id);
            cudaStreamSynchronize(g_ranks[r].stream_comm);
        }
        float* acc = g_ranks[0].h_stage + off;
        for (int r = 1; r < num_ranks; ++r) {
            const float* src = g_ranks[r].h_stage + off;
            for (size_t i = 0; i < cnt; ++i) {
                acc[i] = reduce_scalar(acc[i], src[i], reduce_op);
            }
        }
        for (int r = 0; r < num_ranks; ++r) {
            cudaSetDevice(g_ranks[r].dev_id);
            cudaMemcpyAsync(((float*)(uintptr_t)d_out[r]) + off,
                            acc, cnt * sizeof(float), cudaMemcpyHostToDevice, g_ranks[r].stream_comm);
        }
    }
    for (int r = 0; r < num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        cudaEventRecord(g_ranks[r].comm_events[0], g_ranks[r].stream_comm);
        cudaStreamWaitEvent(g_ranks[r].stream_comp, g_ranks[r].comm_events[0], 0);
        cudaStreamSynchronize(g_ranks[r].stream_comm);
    }
    return 0;
}

extern "C" int mgpu_reduce_scatter_f32(
    int num_ranks, const uint64_t* d_in, const uint64_t* d_out,
    size_t total_elems, int reduce_op, int num_chunks)
{
    if (num_ranks <= 0 || num_ranks > g_num_ranks || (total_elems % num_ranks) != 0) return -1;
    (void)num_chunks;
    size_t shard = total_elems / (size_t)num_ranks;
    for (int r = 0; r < num_ranks; ++r) {
        int rc = ensure_host_stage(r, total_elems);
        if (rc != 0) return rc;
        cudaSetDevice(g_ranks[r].dev_id);
        cudaEventRecord(g_ranks[r].comp_events[0], g_ranks[r].stream_comp);
        cudaStreamWaitEvent(g_ranks[r].stream_comm, g_ranks[r].comp_events[0], 0);
        cudaMemcpyAsync(g_ranks[r].h_stage, (const void*)(uintptr_t)d_in[r],
                        total_elems * sizeof(float), cudaMemcpyDeviceToHost, g_ranks[r].stream_comm);
    }
    for (int r = 0; r < num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        cudaStreamSynchronize(g_ranks[r].stream_comm);
    }
    float* acc = g_ranks[0].h_stage;
    for (int r = 1; r < num_ranks; ++r) {
        const float* src = g_ranks[r].h_stage;
        for (size_t i = 0; i < total_elems; ++i) {
            acc[i] = reduce_scalar(acc[i], src[i], reduce_op);
        }
    }
    for (int r = 0; r < num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        cudaMemcpyAsync((void*)(uintptr_t)d_out[r], acc + (size_t)r * shard,
                        shard * sizeof(float), cudaMemcpyHostToDevice, g_ranks[r].stream_comm);
    }
    for (int r = 0; r < num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        cudaEventRecord(g_ranks[r].comm_events[0], g_ranks[r].stream_comm);
        cudaStreamWaitEvent(g_ranks[r].stream_comp, g_ranks[r].comm_events[0], 0);
        cudaStreamSynchronize(g_ranks[r].stream_comm);
    }
    return 0;
}

extern "C" int mgpu_all_gather_f32(
    int num_ranks, const uint64_t* d_in, const uint64_t* d_out,
    size_t total_elems, int num_chunks)
{
    if (num_ranks <= 0 || num_ranks > g_num_ranks || (total_elems % num_ranks) != 0) return -1;
    (void)num_chunks;
    size_t shard = total_elems / (size_t)num_ranks;
    int rc0 = ensure_host_stage(0, total_elems);
    if (rc0 != 0) return rc0;
    for (int r = 0; r < num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        cudaEventRecord(g_ranks[r].comp_events[0], g_ranks[r].stream_comp);
        cudaStreamWaitEvent(g_ranks[r].stream_comm, g_ranks[r].comp_events[0], 0);
        cudaMemcpyAsync(g_ranks[0].h_stage + (size_t)r * shard,
                        (const void*)(uintptr_t)d_in[r],
                        shard * sizeof(float), cudaMemcpyDeviceToHost, g_ranks[r].stream_comm);
    }
    for (int r = 0; r < num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        cudaStreamSynchronize(g_ranks[r].stream_comm);
    }
    for (int r = 0; r < num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        cudaMemcpyAsync((void*)(uintptr_t)d_out[r], g_ranks[0].h_stage,
                        total_elems * sizeof(float), cudaMemcpyHostToDevice, g_ranks[r].stream_comm);
    }
    for (int r = 0; r < num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        cudaEventRecord(g_ranks[r].comm_events[0], g_ranks[r].stream_comm);
        cudaStreamWaitEvent(g_ranks[r].stream_comp, g_ranks[r].comm_events[0], 0);
        cudaStreamSynchronize(g_ranks[r].stream_comm);
    }
    return 0;
}

// Physical multi-GPU chunked GEMM + AllReduce overlap benchmark on separate CUDA streams + CUDA events!
extern "C" int mgpu_gemm_allreduce_overlap_bench(
    int num_ranks,
    const uint64_t* dA,
    const uint64_t* dB,
    const uint64_t* dC_partial,
    const uint64_t* dC_seq,
    const uint64_t* dC_ovl,
    int M, int N, int K,
    int num_chunks,
    float* out_seq_ms,
    float* out_ovl_ms)
{
    if (num_ranks <= 0 || num_ranks > g_num_ranks || num_chunks < 1 || num_chunks > MAX_EVENTS) return -1;
    if ((M % num_chunks) != 0) return -2;
    size_t total_elems = (size_t)M * (size_t)N;
    for (int r = 0; r < num_ranks; ++r) {
        int rc = ensure_host_stage(r, total_elems);
        if (rc != 0) return rc;
    }

    int chunk_m = M / num_chunks;
    size_t chunk_elems = (size_t)chunk_m * (size_t)N;
    dim3 block(16, 16);

    // ---- 1. Sequential baseline: compute ALL GEMM rows -> sync -> AllReduce ALL rows ----
    mgpu_sync_all();
    cudaSetDevice(g_ranks[0].dev_id);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0, 0);

    dim3 grid_full((N + 15) / 16, (M + 15) / 16);
    for (int r = 0; r < num_ranks; ++r) {
        cudaSetDevice(g_ranks[r].dev_id);
        bean_mgpu_gemm_f32_kernel<<<grid_full, block, 0, g_ranks[r].stream_comp>>>(
            (const float*)(uintptr_t)dA[r], (const float*)(uintptr_t)dB[r],
            (float*)(uintptr_t)dC_partial[r], M, N, K, 0, 1, 1.0f, 0.0f
        );
    }
    mgpu_all_reduce_f32(num_ranks, dC_partial, dC_seq, total_elems, 0, 1, 0);
    mgpu_sync_all();

    cudaSetDevice(g_ranks[0].dev_id);
    cudaEventRecord(t1, 0);
    cudaEventSynchronize(t1);
    float seq_ms = 0.0f;
    cudaEventElapsedTime(&seq_ms, t0, t1);

    // ---- 2. Overlapped chunked pipeline: stream_comp computes chunk c+1 while stream_comm transfers chunk c ----
    mgpu_sync_all();
    cudaSetDevice(g_ranks[0].dev_id);
    cudaEventRecord(t0, 0);

    dim3 grid_chunk((N + 15) / 16, (chunk_m + 15) / 16);
    // Launch ALL compute chunks asynchronously on stream_comp, recording per-chunk CUDA events!
    for (int c = 0; c < num_chunks; ++c) {
        size_t a_off = (size_t)c * (size_t)chunk_m * (size_t)K;
        size_t c_off = (size_t)c * chunk_elems;
        for (int r = 0; r < num_ranks; ++r) {
            cudaSetDevice(g_ranks[r].dev_id);
            bean_mgpu_gemm_f32_kernel<<<grid_chunk, block, 0, g_ranks[r].stream_comp>>>(
                ((const float*)(uintptr_t)dA[r]) + a_off,
                (const float*)(uintptr_t)dB[r],
                ((float*)(uintptr_t)dC_partial[r]) + c_off,
                chunk_m, N, K, 0, 1, 1.0f, 0.0f
            );
            cudaEventRecord(g_ranks[r].comp_events[c], g_ranks[r].stream_comp);
        }
    }

    // Pipeline D2H + reduce + H2D per chunk on stream_comm concurrently with remaining stream_comp chunks!
    for (int c = 0; c < num_chunks; ++c) {
        size_t c_off = (size_t)c * chunk_elems;
        for (int r = 0; r < num_ranks; ++r) {
            cudaSetDevice(g_ranks[r].dev_id);
            cudaStreamWaitEvent(g_ranks[r].stream_comm, g_ranks[r].comp_events[c], 0);
            cudaMemcpyAsync(g_ranks[r].h_stage + c_off,
                            ((const float*)(uintptr_t)dC_partial[r]) + c_off,
                            chunk_elems * sizeof(float), cudaMemcpyDeviceToHost, g_ranks[r].stream_comm);
        }
        for (int r = 0; r < num_ranks; ++r) {
            cudaSetDevice(g_ranks[r].dev_id);
            cudaStreamSynchronize(g_ranks[r].stream_comm);
        }
        float* acc = g_ranks[0].h_stage + c_off;
        for (int r = 1; r < num_ranks; ++r) {
            const float* src = g_ranks[r].h_stage + c_off;
            for (size_t i = 0; i < chunk_elems; ++i) acc[i] += src[i];
        }
        for (int r = 0; r < num_ranks; ++r) {
            cudaSetDevice(g_ranks[r].dev_id);
            cudaMemcpyAsync(((float*)(uintptr_t)dC_ovl[r]) + c_off,
                            acc, chunk_elems * sizeof(float), cudaMemcpyHostToDevice, g_ranks[r].stream_comm);
        }
    }
    mgpu_sync_all();

    cudaSetDevice(g_ranks[0].dev_id);
    cudaEventRecord(t1, 0);
    cudaEventSynchronize(t1);
    float ovl_ms = 0.0f;
    cudaEventElapsedTime(&ovl_ms, t0, t1);

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    if (out_seq_ms) *out_seq_ms = seq_ms;
    if (out_ovl_ms) *out_ovl_ms = ovl_ms;
    return 0;
}
"""

_CACHED_CUDA_RT: Optional[ct.CDLL] = None
_CACHED_CUDA_RT_KEY: Optional[Tuple[int, ...]] = None


def _get_native_multigpu_cuda_rt(topology: DeviceTopology) -> ct.CDLL:
    """Compile (once, cached) and initialize the native multi-arch CUDA runtime for all host GPUs."""
    global _CACHED_CUDA_RT, _CACHED_CUDA_RT_KEY
    tc = detect_toolchain(probe_python_pkgs=False)
    if not tc.nvcc_path:
        raise RuntimeError("nvcc not found in PATH; cannot compile native multi-GPU CUDA runtime")

    arches = sorted({d.compute_cap for d in topology.devices if d.backend == "cuda" and d.compute_cap > 0})
    dev_ids = tuple(d.physical_device_id for d in topology.devices)
    if not arches:
        raise RuntimeError("No CUDA devices present in topology")

    if _CACHED_CUDA_RT is not None and _CACHED_CUDA_RT_KEY == dev_ids:
        return _CACHED_CUDA_RT

    src_hash = hashlib.sha256(_NATIVE_MULTIGPU_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    arch_tag = "_".join(f"sm{cc}" for cc in arches)
    cache_dir = Path(tempfile.gettempdir()) / "bean_multigpu_rt"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libbean_mgpu_{arch_tag}_{src_hash}.so"

    if not so_path.exists():
        cu_path = cache_dir / f"bean_mgpu_{arch_tag}_{src_hash}.cu"
        cu_path.write_text(_NATIVE_MULTIGPU_CUDA_SRC, encoding="utf-8")
        gencode_flags: List[str] = []
        for cc in arches:
            if tc.supports_cuda_arch(f"sm_{cc}"):
                gencode_flags.extend(["-gencode", f"arch=compute_{cc},code=sm_{cc}"])
        if not gencode_flags:
            raise RuntimeError(f"nvcc {tc.nvcc_version} does not support host arches {arches}")
        cmd = [
            tc.nvcc_path,
            "-O3",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            *gencode_flags,
            str(cu_path),
            "-o",
            str(so_path),
        ]
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if pr.returncode != 0 or not so_path.exists():
            raise RuntimeError(f"Failed compiling multi-GPU CUDA runtime:\n{pr.stdout}\n{pr.stderr}")

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    lib = ct.CDLL(str(so_path))
    lib.mgpu_init.argtypes = [ct.c_int, ct.POINTER(ct.c_int)]
    lib.mgpu_init.restype = ct.c_int
    lib.mgpu_alloc_f32.argtypes = [ct.c_int, ct.c_size_t]
    lib.mgpu_alloc_f32.restype = ct.c_uint64
    lib.mgpu_free.argtypes = [ct.c_int, ct.c_uint64]
    lib.mgpu_free.restype = ct.c_int
    lib.mgpu_h2d_f32.argtypes = [ct.c_int, ct.c_uint64, ct.POINTER(ct.c_float), ct.c_size_t]
    lib.mgpu_h2d_f32.restype = ct.c_int
    lib.mgpu_d2h_f32.argtypes = [ct.c_int, ct.POINTER(ct.c_float), ct.c_uint64, ct.c_size_t]
    lib.mgpu_d2h_f32.restype = ct.c_int
    lib.mgpu_sync_all.argtypes = []
    lib.mgpu_sync_all.restype = ct.c_int
    lib.mgpu_gemm_f32.argtypes = [
        ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_uint64,
        ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_float, ct.c_float,
    ]
    lib.mgpu_gemm_f32.restype = ct.c_int
    lib.mgpu_add_bias_f32.argtypes = [ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_int, ct.c_int]
    lib.mgpu_add_bias_f32.restype = ct.c_int
    lib.mgpu_gelu_fwd_f32.argtypes = [ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_int]
    lib.mgpu_gelu_fwd_f32.restype = ct.c_int
    lib.mgpu_gelu_bwd_f32.argtypes = [ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_int]
    lib.mgpu_gelu_bwd_f32.restype = ct.c_int
    lib.mgpu_all_reduce_f32.argtypes = [
        ct.c_int, ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
        ct.c_size_t, ct.c_int, ct.c_int, ct.c_int,
    ]
    lib.mgpu_all_reduce_f32.restype = ct.c_int
    lib.mgpu_reduce_scatter_f32.argtypes = [
        ct.c_int, ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
        ct.c_size_t, ct.c_int, ct.c_int,
    ]
    lib.mgpu_reduce_scatter_f32.restype = ct.c_int
    lib.mgpu_all_gather_f32.argtypes = [
        ct.c_int, ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
        ct.c_size_t, ct.c_int,
    ]
    lib.mgpu_all_gather_f32.restype = ct.c_int
    lib.mgpu_gemm_allreduce_overlap_bench.argtypes = [
        ct.c_int,
        ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
        ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
        ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        ct.POINTER(ct.c_float), ct.POINTER(ct.c_float),
    ]
    lib.mgpu_gemm_allreduce_overlap_bench.restype = ct.c_int

    c_devs = (ct.c_int * len(dev_ids))(*dev_ids)
    rc = lib.mgpu_init(len(dev_ids), c_devs)
    if rc != 0:
        raise RuntimeError(f"mgpu_init failed with CUDA error {rc}")
    _CACHED_CUDA_RT = lib
    _CACHED_CUDA_RT_KEY = dev_ids
    return lib


# ============================================================================
# 5. Multi-Backend Compositional Executor (`MultiGpuExecutor`)
# ============================================================================

def _gelu_exact_np(x: np.ndarray) -> np.ndarray:
    from math import erf
    vec_erf = np.vectorize(erf, otypes=[np.float32])
    x32 = np.asarray(x, dtype=np.float32)
    return (0.5 * x32 * (1.0 + vec_erf(x32 * np.float32(0.7071067811865475)))).astype(np.float32)


def _gelu_bwd_exact_np(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    from math import erf
    vec_erf = np.vectorize(erf, otypes=[np.float32])
    x32 = np.asarray(x, dtype=np.float32)
    dy32 = np.asarray(dy, dtype=np.float32)
    cdf = 0.5 * (1.0 + vec_erf(x32 * np.float32(0.7071067811865475)))
    pdf = np.float32(0.3989422804014327) * np.exp(-0.5 * x32 * x32)
    return (dy32 * (cdf + x32 * pdf)).astype(np.float32)


def _softmax_fwd_np(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    m = np.max(x32, axis=-1, keepdims=True)
    e = np.exp(x32 - m)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def _softmax_bwd_np(p: np.ndarray, dp: np.ndarray) -> np.ndarray:
    dot = np.sum(p * dp, axis=-1, keepdims=True)
    return (p * (dp - dot)).astype(np.float32)


class MultiGpuExecutor:
    """Compositional Multi-GPU Executor supporting `nccl`, `cuda_p2p`, `cuda_host_staged`, and `cpu_sim`."""

    def __init__(
        self,
        world_size: Optional[int] = None,
        backend: str = "auto",
        topology: Optional[DeviceTopology] = None,
    ) -> None:
        req = (backend or "auto").strip().lower()
        if req not in ("auto", "nccl", "cuda_p2p", "cuda_host_staged", "cpu_sim"):
            raise ValueError(f"Unsupported backend {backend!r}")

        if topology is not None:
            self.topology = topology
        elif req == "cpu_sim":
            ws = 2 if world_size is None else int(world_size)
            self.topology = DeviceTopology.synthetic_topology(world_size=ws, link_kind="local_cpu", arch="cpu", device_name="CPU Sim Rank")
        else:
            probed = DeviceTopology.probe_host_topology()
            if world_size is not None and world_size < probed.world_size:
                devs = probed.devices[:world_size]
                links = {k: v for k, v in probed.links.items() if k[0] < world_size and k[1] < world_size}
                self.topology = DeviceTopology(devices=devs, links=links)
            else:
                self.topology = probed

        self.world_size = self.topology.world_size
        self._cuda_rt: Optional[ct.CDLL] = None
        self.execution_trace: List[Dict[str, Any]] = []

        # Resolve effective backend honestly
        if req == "cpu_sim":
            self.backend = "cpu_sim"
        elif req == "nccl":
            import torch
            import torch.distributed as dist
            if not (dist.is_available() and dist.is_initialized() and dist.get_backend() == "nccl"):
                raise RuntimeError("backend='nccl' requested, but torch.distributed NCCL process group is not initialized")
            self.backend = "nccl"
        elif req == "cuda_p2p":
            if self.world_size < 2 or not self.topology.has_p2p:
                raise RuntimeError(
                    f"backend='cuda_p2p' requested, but host topology has world_size={self.world_size}, "
                    f"has_p2p={self.topology.has_p2p}"
                )
            self._cuda_rt = _get_native_multigpu_cuda_rt(self.topology)
            self.backend = "cuda_p2p"
        elif req == "cuda_host_staged":
            if self.world_size < 1 or any(d.backend != "cuda" for d in self.topology.devices):
                raise RuntimeError("backend='cuda_host_staged' requires physical CUDA devices")
            self._cuda_rt = _get_native_multigpu_cuda_rt(self.topology)
            self.backend = "cuda_host_staged"
        else:
            # auto selection
            cuda_devs = [d for d in self.topology.devices if d.backend == "cuda"]
            tc = detect_toolchain(probe_python_pkgs=False)
            if len(cuda_devs) >= 2 and tc.nvcc_path:
                self._cuda_rt = _get_native_multigpu_cuda_rt(self.topology)
                self.backend = "cuda_p2p" if self.topology.has_p2p else "cuda_host_staged"
            else:
                self.backend = "cpu_sim"

    @property
    def is_physical_cuda(self) -> bool:
        return self.backend in ("cuda_p2p", "cuda_host_staged", "nccl")

    # ---- Collective Primitives ----

    def all_reduce(
        self,
        rank_tensors: Sequence[np.ndarray],
        reduce_op: str = "sum",
        num_chunks: int = 1,
        algorithm: str = "auto",
    ) -> List[np.ndarray]:
        """Execute compositional `all_reduce` (`sum` / `max` / `min`) across all ranks."""
        if reduce_op not in VALID_REDUCE_OPS:
            raise ValueError(f"Unsupported reduce_op {reduce_op!r}")
        if len(rank_tensors) != self.world_size:
            raise CollectiveMismatchError(
                f"all_reduce expected {self.world_size} rank tensors, got {len(rank_tensors)}"
            )
        arrs = [np.ascontiguousarray(t, dtype=np.float32) for t in rank_tensors]
        ref_shape = arrs[0].shape
        for r, a in enumerate(arrs):
            if a.shape != ref_shape:
                raise CollectiveMismatchError(
                    f"all_reduce shape mismatch on rank {r}: {a.shape} != {ref_shape}"
                )

        algo = (
            self.topology.select_collective_algorithm("all_reduce", arrs[0].nbytes, range(self.world_size))
            if algorithm == "auto"
            else algorithm
        )

        if self._cuda_rt is not None:
            rt = self._cuda_rt
            n_elems = arrs[0].size
            d_in = (ct.c_uint64 * self.world_size)()
            d_out = (ct.c_uint64 * self.world_size)()
            try:
                for r in range(self.world_size):
                    d_in[r] = rt.mgpu_alloc_f32(r, n_elems)
                    d_out[r] = rt.mgpu_alloc_f32(r, n_elems)
                    if not d_in[r] or not d_out[r]:
                        raise RuntimeError(f"CUDA allocation failed on rank {r}")
                    rc = rt.mgpu_h2d_f32(r, d_in[r], arrs[r].ctypes.data_as(ct.POINTER(ct.c_float)), n_elems)
                    if rc != 0:
                        raise RuntimeError(f"mgpu_h2d_f32 failed on rank {r}: {rc}")
                rc = rt.mgpu_all_reduce_f32(
                    self.world_size, d_in, d_out, n_elems,
                    _REDUCE_OP_CODE[reduce_op], int(num_chunks),
                    1 if self.backend == "cuda_p2p" else 0,
                )
                if rc != 0:
                    raise RuntimeError(f"mgpu_all_reduce_f32 failed: {rc}")
                outs: List[np.ndarray] = []
                for r in range(self.world_size):
                    buf = np.empty(ref_shape, dtype=np.float32)
                    rc = rt.mgpu_d2h_f32(r, buf.ctypes.data_as(ct.POINTER(ct.c_float)), d_out[r], n_elems)
                    if rc != 0:
                        raise RuntimeError(f"mgpu_d2h_f32 failed on rank {r}: {rc}")
                    outs.append(buf)
            finally:
                for r in range(self.world_size):
                    if d_in[r]:
                        rt.mgpu_free(r, d_in[r])
                    if d_out[r]:
                        rt.mgpu_free(r, d_out[r])
        else:
            # Deterministic multi-rank CPU simulation
            acc = arrs[0].copy()
            for r in range(1, self.world_size):
                if reduce_op == "sum":
                    acc = acc + arrs[r]
                elif reduce_op == "max":
                    acc = np.maximum(acc, arrs[r])
                else:
                    acc = np.minimum(acc, arrs[r])
            outs = [acc.copy() for _ in range(self.world_size)]

        self.execution_trace.append({
            "op": "all_reduce",
            "reduce_op": reduce_op,
            "backend": self.backend,
            "algorithm": algo,
            "num_chunks": int(num_chunks),
            "shape": ref_shape,
        })
        return outs

    def reduce_scatter(
        self,
        rank_tensors: Sequence[np.ndarray],
        reduce_op: str = "sum",
        num_chunks: int = 1,
        algorithm: str = "auto",
    ) -> List[np.ndarray]:
        """Execute compositional `reduce_scatter` along axis 0 across all ranks."""
        if reduce_op not in VALID_REDUCE_OPS:
            raise ValueError(f"Unsupported reduce_op {reduce_op!r}")
        if len(rank_tensors) != self.world_size:
            raise CollectiveMismatchError(
                f"reduce_scatter expected {self.world_size} rank tensors, got {len(rank_tensors)}"
            )
        arrs = [np.ascontiguousarray(t, dtype=np.float32) for t in rank_tensors]
        ref_shape = arrs[0].shape
        for r, a in enumerate(arrs):
            if a.shape != ref_shape:
                raise CollectiveMismatchError(f"reduce_scatter shape mismatch on rank {r}: {a.shape} != {ref_shape}")
        if ref_shape[0] % self.world_size != 0:
            raise CollectiveMismatchError(
                f"reduce_scatter axis 0 ({ref_shape[0]}) not divisible by world_size={self.world_size}"
            )
        shard_shape = (ref_shape[0] // self.world_size, *ref_shape[1:])
        algo = (
            self.topology.select_collective_algorithm("reduce_scatter", arrs[0].nbytes, range(self.world_size))
            if algorithm == "auto"
            else algorithm
        )

        if self._cuda_rt is not None:
            rt = self._cuda_rt
            total_elems = arrs[0].size
            shard_elems = total_elems // self.world_size
            d_in = (ct.c_uint64 * self.world_size)()
            d_out = (ct.c_uint64 * self.world_size)()
            try:
                for r in range(self.world_size):
                    d_in[r] = rt.mgpu_alloc_f32(r, total_elems)
                    d_out[r] = rt.mgpu_alloc_f32(r, shard_elems)
                    rt.mgpu_h2d_f32(r, d_in[r], arrs[r].ctypes.data_as(ct.POINTER(ct.c_float)), total_elems)
                rc = rt.mgpu_reduce_scatter_f32(
                    self.world_size, d_in, d_out, total_elems, _REDUCE_OP_CODE[reduce_op], int(num_chunks)
                )
                if rc != 0:
                    raise RuntimeError(f"mgpu_reduce_scatter_f32 failed: {rc}")
                outs: List[np.ndarray] = []
                for r in range(self.world_size):
                    buf = np.empty(shard_shape, dtype=np.float32)
                    rt.mgpu_d2h_f32(r, buf.ctypes.data_as(ct.POINTER(ct.c_float)), d_out[r], shard_elems)
                    outs.append(buf)
            finally:
                for r in range(self.world_size):
                    if d_in[r]:
                        rt.mgpu_free(r, d_in[r])
                    if d_out[r]:
                        rt.mgpu_free(r, d_out[r])
        else:
            acc = arrs[0].copy()
            for r in range(1, self.world_size):
                if reduce_op == "sum":
                    acc = acc + arrs[r]
                elif reduce_op == "max":
                    acc = np.maximum(acc, arrs[r])
                else:
                    acc = np.minimum(acc, arrs[r])
            s0 = shard_shape[0]
            outs = [acc[r * s0:(r + 1) * s0].copy() for r in range(self.world_size)]

        self.execution_trace.append({
            "op": "reduce_scatter",
            "reduce_op": reduce_op,
            "backend": self.backend,
            "algorithm": algo,
            "num_chunks": int(num_chunks),
            "shard_shape": shard_shape,
        })
        return outs

    def all_gather(
        self,
        rank_shards: Sequence[np.ndarray],
        num_chunks: int = 1,
        algorithm: str = "auto",
    ) -> List[np.ndarray]:
        """Execute compositional `all_gather` along axis 0 across all ranks."""
        if len(rank_shards) != self.world_size:
            raise CollectiveMismatchError(
                f"all_gather expected {self.world_size} rank shards, got {len(rank_shards)}"
            )
        arrs = [np.ascontiguousarray(t, dtype=np.float32) for t in rank_shards]
        shard_shape = arrs[0].shape
        for r, a in enumerate(arrs):
            if a.shape != shard_shape:
                raise CollectiveMismatchError(f"all_gather shard mismatch on rank {r}: {a.shape} != {shard_shape}")
        full_shape = (shard_shape[0] * self.world_size, *shard_shape[1:])
        algo = (
            self.topology.select_collective_algorithm("all_gather", arrs[0].nbytes * self.world_size, range(self.world_size))
            if algorithm == "auto"
            else algorithm
        )

        if self._cuda_rt is not None:
            rt = self._cuda_rt
            shard_elems = arrs[0].size
            total_elems = shard_elems * self.world_size
            d_in = (ct.c_uint64 * self.world_size)()
            d_out = (ct.c_uint64 * self.world_size)()
            try:
                for r in range(self.world_size):
                    d_in[r] = rt.mgpu_alloc_f32(r, shard_elems)
                    d_out[r] = rt.mgpu_alloc_f32(r, total_elems)
                    rt.mgpu_h2d_f32(r, d_in[r], arrs[r].ctypes.data_as(ct.POINTER(ct.c_float)), shard_elems)
                rc = rt.mgpu_all_gather_f32(self.world_size, d_in, d_out, total_elems, int(num_chunks))
                if rc != 0:
                    raise RuntimeError(f"mgpu_all_gather_f32 failed: {rc}")
                outs: List[np.ndarray] = []
                for r in range(self.world_size):
                    buf = np.empty(full_shape, dtype=np.float32)
                    rt.mgpu_d2h_f32(r, buf.ctypes.data_as(ct.POINTER(ct.c_float)), d_out[r], total_elems)
                    outs.append(buf)
            finally:
                for r in range(self.world_size):
                    if d_in[r]:
                        rt.mgpu_free(r, d_in[r])
                    if d_out[r]:
                        rt.mgpu_free(r, d_out[r])
        else:
            gathered = np.concatenate(arrs, axis=0)
            outs = [gathered.copy() for _ in range(self.world_size)]

        self.execution_trace.append({
            "op": "all_gather",
            "backend": self.backend,
            "algorithm": algo,
            "num_chunks": int(num_chunks),
            "full_shape": full_shape,
        })
        return outs

    # ---- Communication-Computation Overlap Execution & Benchmarking ----

    def gemm_allreduce_overlap_benchmark(
        self,
        A_ranks: Sequence[np.ndarray],
        B_ranks: Sequence[np.ndarray],
        num_chunks: int = 4,
    ) -> Dict[str, Any]:
        """Execute `C = sum_r (A_r @ B_r^T)` sequentially vs chunked overlapped on separate
        CUDA streams (`stream_comp` + `stream_comm`) synchronized via per-chunk CUDA events.
        """
        if len(A_ranks) != self.world_size or len(B_ranks) != self.world_size:
            raise ValueError("A_ranks and B_ranks must match world_size")
        As = [np.ascontiguousarray(a, dtype=np.float32) for a in A_ranks]
        Bs = [np.ascontiguousarray(b, dtype=np.float32) for b in B_ranks]
        M, K = As[0].shape
        N, K2 = Bs[0].shape
        if K != K2:
            raise ValueError(f"GEMM K mismatch: {K} != {K2}")
        if M % num_chunks != 0:
            raise ValueError(f"M={M} must be divisible by num_chunks={num_chunks}")

        if self._cuda_rt is not None:
            rt = self._cuda_rt
            dA = (ct.c_uint64 * self.world_size)()
            dB = (ct.c_uint64 * self.world_size)()
            dCp = (ct.c_uint64 * self.world_size)()
            dC_seq = (ct.c_uint64 * self.world_size)()
            dC_ovl = (ct.c_uint64 * self.world_size)()
            try:
                for r in range(self.world_size):
                    dA[r] = rt.mgpu_alloc_f32(r, M * K)
                    dB[r] = rt.mgpu_alloc_f32(r, N * K)
                    dCp[r] = rt.mgpu_alloc_f32(r, M * N)
                    dC_seq[r] = rt.mgpu_alloc_f32(r, M * N)
                    dC_ovl[r] = rt.mgpu_alloc_f32(r, M * N)
                    rt.mgpu_h2d_f32(r, dA[r], As[r].ctypes.data_as(ct.POINTER(ct.c_float)), M * K)
                    rt.mgpu_h2d_f32(r, dB[r], Bs[r].ctypes.data_as(ct.POINTER(ct.c_float)), N * K)
                seq_ms = ct.c_float(0.0)
                ovl_ms = ct.c_float(0.0)
                rc = rt.mgpu_gemm_allreduce_overlap_bench(
                    self.world_size, dA, dB, dCp, dC_seq, dC_ovl,
                    M, N, K, int(num_chunks), ct.byref(seq_ms), ct.byref(ovl_ms),
                )
                if rc != 0:
                    raise RuntimeError(f"mgpu_gemm_allreduce_overlap_bench failed: {rc}")
                out_seq = []
                out_ovl = []
                for r in range(self.world_size):
                    cs = np.empty((M, N), dtype=np.float32)
                    co = np.empty((M, N), dtype=np.float32)
                    rt.mgpu_d2h_f32(r, cs.ctypes.data_as(ct.POINTER(ct.c_float)), dC_seq[r], M * N)
                    rt.mgpu_d2h_f32(r, co.ctypes.data_as(ct.POINTER(ct.c_float)), dC_ovl[r], M * N)
                    out_seq.append(cs)
                    out_ovl.append(co)
                seq_ms_v = float(seq_ms.value)
                ovl_ms_v = float(ovl_ms.value)
            finally:
                for r in range(self.world_size):
                    for arr_p in (dA, dB, dCp, dC_seq, dC_ovl):
                        if arr_p[r]:
                            rt.mgpu_free(r, arr_p[r])
        else:
            t0 = time.perf_counter()
            partials = [As[r] @ Bs[r].T for r in range(self.world_size)]
            out_seq = self.all_reduce(partials, reduce_op="sum", num_chunks=1)
            seq_ms_v = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            cm = M // num_chunks
            chunks_out = [[] for _ in range(self.world_size)]
            for c in range(num_chunks):
                p_c = [As[r][c * cm:(c + 1) * cm] @ Bs[r].T for r in range(self.world_size)]
                r_c = self.all_reduce(p_c, reduce_op="sum", num_chunks=1)
                for r in range(self.world_size):
                    chunks_out[r].append(r_c[r])
            out_ovl = [np.concatenate(chunks_out[r], axis=0) for r in range(self.world_size)]
            ovl_ms_v = (time.perf_counter() - t0) * 1000.0

        max_diff = max(float(np.max(np.abs(out_seq[r] - out_ovl[r]))) for r in range(self.world_size))
        return {
            "backend": self.backend,
            "physical_cuda": self.is_physical_cuda,
            "num_chunks": int(num_chunks),
            "shape": (M, N, K),
            "seq_ms": seq_ms_v,
            "ovl_ms": ovl_ms_v,
            "max_seq_vs_ovl_diff": max_diff,
            "outputs_seq": out_seq,
            "outputs_ovl": out_ovl,
        }

    # ---- Helper: Per-Rank GEMM (uses physical GPU when CUDA runtime is active) ----

    def _rank_gemm(
        self,
        rank: int,
        A: np.ndarray,
        B: np.ndarray,
        trans_a: bool = False,
        trans_b: bool = False,
        alpha: float = 1.0,
    ) -> np.ndarray:
        A32 = np.ascontiguousarray(A, dtype=np.float32)
        B32 = np.ascontiguousarray(B, dtype=np.float32)
        M = A32.shape[1] if trans_a else A32.shape[0]
        K = A32.shape[0] if trans_a else A32.shape[1]
        N = B32.shape[0] if trans_b else B32.shape[1]
        if self._cuda_rt is not None:
            rt = self._cuda_rt
            dA = rt.mgpu_alloc_f32(rank, A32.size)
            dB = rt.mgpu_alloc_f32(rank, B32.size)
            dC = rt.mgpu_alloc_f32(rank, M * N)
            try:
                rt.mgpu_h2d_f32(rank, dA, A32.ctypes.data_as(ct.POINTER(ct.c_float)), A32.size)
                rt.mgpu_h2d_f32(rank, dB, B32.ctypes.data_as(ct.POINTER(ct.c_float)), B32.size)
                rc = rt.mgpu_gemm_f32(
                    rank, dA, dB, dC, M, N, K,
                    1 if trans_a else 0, 1 if trans_b else 0,
                    float(alpha), 0.0,
                )
                if rc != 0:
                    raise RuntimeError(f"mgpu_gemm_f32 failed on rank {rank}: {rc}")
                rt.mgpu_sync_all()
                out = np.empty((M, N), dtype=np.float32)
                rt.mgpu_d2h_f32(rank, out.ctypes.data_as(ct.POINTER(ct.c_float)), dC, M * N)
                return out
            finally:
                if dA:
                    rt.mgpu_free(rank, dA)
                if dB:
                    rt.mgpu_free(rank, dB)
                if dC:
                    rt.mgpu_free(rank, dC)
        opA = A32.T if trans_a else A32
        opB = B32.T if trans_b else B32
        res = (opA @ opB).astype(np.float32)
        return (res * np.float32(alpha)) if alpha != 1.0 else res

    def _rank_gelu_fwd(self, rank: int, X: np.ndarray) -> np.ndarray:
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        if self._cuda_rt is not None:
            rt = self._cuda_rt
            dX = rt.mgpu_alloc_f32(rank, X32.size)
            dY = rt.mgpu_alloc_f32(rank, X32.size)
            try:
                rt.mgpu_h2d_f32(rank, dX, X32.ctypes.data_as(ct.POINTER(ct.c_float)), X32.size)
                rc = rt.mgpu_gelu_fwd_f32(rank, dX, dY, X32.size)
                if rc != 0:
                    raise RuntimeError(f"mgpu_gelu_fwd_f32 failed on rank {rank}: {rc}")
                rt.mgpu_sync_all()
                out = np.empty_like(X32)
                rt.mgpu_d2h_f32(rank, out.ctypes.data_as(ct.POINTER(ct.c_float)), dY, X32.size)
                return out
            finally:
                if dX:
                    rt.mgpu_free(rank, dX)
                if dY:
                    rt.mgpu_free(rank, dY)
        return _gelu_exact_np(X32)

    def _rank_gelu_bwd(self, rank: int, X: np.ndarray, dY: np.ndarray) -> np.ndarray:
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        dY32 = np.ascontiguousarray(dY, dtype=np.float32)
        if self._cuda_rt is not None:
            rt = self._cuda_rt
            dX = rt.mgpu_alloc_f32(rank, X32.size)
            ddY = rt.mgpu_alloc_f32(rank, dY32.size)
            ddX = rt.mgpu_alloc_f32(rank, X32.size)
            try:
                rt.mgpu_h2d_f32(rank, dX, X32.ctypes.data_as(ct.POINTER(ct.c_float)), X32.size)
                rt.mgpu_h2d_f32(rank, ddY, dY32.ctypes.data_as(ct.POINTER(ct.c_float)), dY32.size)
                rc = rt.mgpu_gelu_bwd_f32(rank, dX, ddY, ddX, X32.size)
                if rc != 0:
                    raise RuntimeError(f"mgpu_gelu_bwd_f32 failed on rank {rank}: {rc}")
                rt.mgpu_sync_all()
                out = np.empty_like(X32)
                rt.mgpu_d2h_f32(rank, out.ctypes.data_as(ct.POINTER(ct.c_float)), ddX, X32.size)
                return out
            finally:
                for p in (dX, ddY, ddX):
                    if p:
                        rt.mgpu_free(rank, p)
        return _gelu_bwd_exact_np(X32, dY32)

    # ---- Megatron Tensor-Parallel MLP (Forward + Backward + Graph Verification) ----

    def build_tp_mlp_graph(
        self,
        batch_seq: int,
        d_model: int,
        d_ff: int,
        include_backward: bool = True,
        sequence_parallel: bool = False,
        num_chunks: int = 1,
    ) -> MultiGpuMegaGraph:
        """Build & validate the compositional `MultiGpuMegaGraph` for Megatron Tensor-Parallel MLP."""
        P = self.world_size
        if d_ff % P != 0:
            raise ValueError(f"d_ff={d_ff} must be divisible by world_size={P}")
        if sequence_parallel and (batch_seq % P != 0):
            raise ValueError(f"sequence_parallel requires batch_seq={batch_seq} divisible by {P}")
        parts = tuple(range(P))
        g = MultiGpuMegaGraph(name=f"tp_mlp_p{P}", topology=self.topology)

        # Register explicit per-rank owned buffers + cross-device collective exchange buffers
        max_ord = 6 if include_backward else 3
        for r in range(P):
            base = 100 * (r + 1)
            g.add_buffer(BufferOwnership(base + 0, f"X_r{r}", r, (batch_seq, d_model), "f32", batch_seq * d_model * 4, 0, max_ord, True))
            g.add_buffer(BufferOwnership(base + 1, f"H_local_r{r}", r, (batch_seq, d_ff // P), "f32", batch_seq * (d_ff // P) * 4, 0, max_ord, False, 1))
            g.add_buffer(BufferOwnership(base + 2, f"Y_partial_r{r}", r, (batch_seq, d_model), "f32", batch_seq * d_model * 4, 0, max_ord, False))
            g.add_buffer(BufferOwnership(base + 3, f"Y_out_r{r}", r, (batch_seq, d_model), "f32", batch_seq * d_model * 4, 0, max_ord, True))
            # Shared logical buffer 0 tracks cross-device visibility across fwd collective 0
            g.add_buffer(BufferOwnership(0, "fwd_collective_payload", r, (batch_seq, d_model), "f32", batch_seq * d_model * 4, 0, max_ord, True))
            if include_backward:
                g.add_buffer(BufferOwnership(base + 4, f"dX_partial_r{r}", r, (batch_seq, d_model), "f32", batch_seq * d_model * 4, 0, max_ord, False))
                g.add_buffer(BufferOwnership(base + 5, f"dX_out_r{r}", r, (batch_seq, d_model), "f32", batch_seq * d_model * 4, 0, max_ord, True))
                g.add_buffer(BufferOwnership(1, "bwd_collective_payload", r, (batch_seq, d_model), "f32", batch_seq * d_model * 4, 0, max_ord, True))

        # Forward: Col-Parallel GEMM + GELU + Row-Parallel GEMM -> AllReduce/ReduceScatter
        fwd_comp_ids: List[int] = []
        for r in range(P):
            base = 100 * (r + 1)
            wbufs = (base + 1, base + 2, 0) if r == 0 else (base + 1, base + 2)
            nid = g.add_node(MultiGpuNode(
                node_id=len(g.nodes), rank=r, kind="compute",
                op_name="tp_mlp_fwd_col_gelu_row", local_order=0, stream_id=0,
                read_bufs=(base + 0,), write_bufs=wbufs,
            ))
            fwd_comp_ids.append(nid)

        fwd_comm_op = "reduce_scatter" if sequence_parallel else "all_reduce"
        fwd_spec = CommTileSpec(
            comm_id=0, comm_op=fwd_comm_op, reduce_op="sum",
            participants=parts, elem_count=batch_seq * d_model, dtype="f32",
            num_chunks=num_chunks,
            algorithm=self.topology.select_collective_algorithm(fwd_comm_op, batch_seq * d_model * 4, parts),
        )
        fwd_comm_ids: List[int] = []
        for r in range(P):
            base = 100 * (r + 1)
            cid = g.add_node(MultiGpuNode(
                node_id=len(g.nodes), rank=r, kind="collective",
                op_name=f"fwd_{fwd_comm_op}", local_order=1, stream_id=1,
                read_bufs=(base + 2,), write_bufs=(base + 3,), comm_spec=fwd_spec,
            ))
            fwd_comm_ids.append(cid)
            g.add_edge(MultiGpuEdge(fwd_comp_ids[r], cid, "stream_event", buf_id=base + 2, event_id=r))

        if include_backward:
            bwd_comp_ids: List[int] = []
            for r in range(P):
                base = 100 * (r + 1)
                rbufs = (base + 0, base + 1, base + 3, 0) if r > 0 else (base + 0, base + 1, base + 3)
                wbufs = (base + 4, 1) if r == 0 else (base + 4,)
                bid = g.add_node(MultiGpuNode(
                    node_id=len(g.nodes), rank=r, kind="compute",
                    op_name="tp_mlp_bwd_row_gelu_col", local_order=2, stream_id=0,
                    read_bufs=rbufs, write_bufs=wbufs,
                ))
                bwd_comp_ids.append(bid)
                g.add_edge(MultiGpuEdge(fwd_comp_ids[r], bid, "local_dep", buf_id=base + 1))
                for src_r in range(P):
                    g.add_edge(MultiGpuEdge(fwd_comm_ids[src_r], bid, "collective_sync", buf_id=0, comm_id=0))

            bwd_spec = CommTileSpec(
                comm_id=1, comm_op="all_reduce", reduce_op="sum",
                participants=parts, elem_count=batch_seq * d_model, dtype="f32",
                num_chunks=num_chunks,
                algorithm=self.topology.select_collective_algorithm("all_reduce", batch_seq * d_model * 4, parts),
            )
            bwd_comm_ids: List[int] = []
            for r in range(P):
                base = 100 * (r + 1)
                cid = g.add_node(MultiGpuNode(
                    node_id=len(g.nodes), rank=r, kind="collective",
                    op_name="bwd_all_reduce_dX", local_order=3, stream_id=1,
                    read_bufs=(base + 4,), write_bufs=(base + 5,), comm_spec=bwd_spec,
                ))
                bwd_comm_ids.append(cid)
                g.add_edge(MultiGpuEdge(bwd_comp_ids[r], cid, "stream_event", buf_id=base + 4, event_id=P + r))

            for r in range(P):
                base = 100 * (r + 1)
                rbufs = (base + 5, 1) if r > 0 else (base + 5,)
                fin_id = g.add_node(MultiGpuNode(
                    node_id=len(g.nodes), rank=r, kind="compute",
                    op_name="tp_mlp_bwd_finalize", local_order=4, stream_id=0,
                    read_bufs=rbufs, write_bufs=(),
                ))
                for src_r in range(P):
                    g.add_edge(MultiGpuEdge(bwd_comm_ids[src_r], fin_id, "collective_sync", buf_id=1, comm_id=1))

        return g

    def run_tp_mlp(
        self,
        X: np.ndarray,
        W1: np.ndarray,
        b1: np.ndarray,
        W2: np.ndarray,
        b2: np.ndarray,
        dY: Optional[np.ndarray] = None,
        sequence_parallel: bool = False,
        num_chunks: int = 1,
    ) -> Dict[str, Any]:
        """Execute Megatron-style Tensor-Parallel MLP forward (+ optional backward).

        Weight conventions:
          - `X`:  `[B, D]`
          - `W1`: `[H, D]` (sharded column-parallel along `H` into `[H // P, D]` per rank)
          - `b1`: `[H]`    (sharded along `H` into `[H // P]` per rank)
          - `W2`: `[D, H]` (sharded row-parallel along `H` into `[D, H // P]` per rank)
          - `b2`: `[D]`    (added after `all_reduce` / `reduce_scatter`)
        """
        P = self.world_size
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        W1_32 = np.ascontiguousarray(W1, dtype=np.float32)
        b1_32 = np.ascontiguousarray(b1, dtype=np.float32)
        W2_32 = np.ascontiguousarray(W2, dtype=np.float32)
        b2_32 = np.ascontiguousarray(b2, dtype=np.float32)
        B, D = X32.shape
        H, D1 = W1_32.shape
        D2, H2 = W2_32.shape
        if D1 != D or D2 != D or H2 != H or H % P != 0:
            raise ValueError(f"Invalid TP-MLP shapes: X={X32.shape}, W1={W1_32.shape}, W2={W2_32.shape}, P={P}")
        h_shard = H // P

        graph = self.build_tp_mlp_graph(
            B, D, H,
            include_backward=(dY is not None),
            sequence_parallel=sequence_parallel,
            num_chunks=num_chunks,
        )
        val_report = graph.validate(raise_on_error=True)

        # Shard weights across ranks
        W1_shards = [W1_32[r * h_shard:(r + 1) * h_shard].copy() for r in range(P)]
        b1_shards = [b1_32[r * h_shard:(r + 1) * h_shard].copy() for r in range(P)]
        W2_shards = [W2_32[:, r * h_shard:(r + 1) * h_shard].copy() for r in range(P)]

        # Optional Sequence-Parallel input AllGather from sharded X
        if sequence_parallel:
            if B % P != 0:
                raise ValueError(f"sequence_parallel requires B={B} divisible by P={P}")
            b_shard = B // P
            X_shards = [X32[r * b_shard:(r + 1) * b_shard].copy() for r in range(P)]
            X_ranks = self.all_gather(X_shards, num_chunks=num_chunks)
        else:
            X_ranks = [X32.copy() for _ in range(P)]

        # Forward: Column-parallel linear -> Local GELU -> Row-parallel linear
        H_locals: List[np.ndarray] = []
        A_locals: List[np.ndarray] = []
        Y_partials: List[np.ndarray] = []
        for r in range(P):
            h_loc = self._rank_gemm(r, X_ranks[r], W1_shards[r], trans_a=False, trans_b=True) + b1_shards[r]
            a_loc = self._rank_gelu_fwd(r, h_loc)
            y_part = self._rank_gemm(r, a_loc, W2_shards[r], trans_a=False, trans_b=True)
            H_locals.append(h_loc)
            A_locals.append(a_loc)
            Y_partials.append(y_part)

        if sequence_parallel:
            Y_sharded = self.reduce_scatter(Y_partials, reduce_op="sum", num_chunks=num_chunks)
            Y_sharded = [ys + b2_32 for ys in Y_sharded]
            Y_full = np.concatenate(Y_sharded, axis=0)
        else:
            Y_reduced = self.all_reduce(Y_partials, reduce_op="sum", num_chunks=num_chunks)
            Y_ranks = [yr + b2_32 for yr in Y_reduced]
            Y_full = Y_ranks[0]

        result: Dict[str, Any] = {
            "backend": self.backend,
            "physical_cuda": self.is_physical_cuda,
            "Y": Y_full,
            "graph": graph,
            "validation": val_report,
        }

        if dY is not None:
            dY32 = np.ascontiguousarray(dY, dtype=np.float32)
            dW2_shards: List[np.ndarray] = []
            dW1_shards: List[np.ndarray] = []
            db1_shards: List[np.ndarray] = []
            dX_partials: List[np.ndarray] = []
            for r in range(P):
                # dW2_r = dY^T @ A_local -> [D, H//P]
                dW2_r = self._rank_gemm(r, dY32, A_locals[r], trans_a=True, trans_b=False)
                # dA_local = dY @ W2_r -> [B, H//P]
                dA_loc = self._rank_gemm(r, dY32, W2_shards[r], trans_a=False, trans_b=False)
                dH_loc = self._rank_gelu_bwd(r, H_locals[r], dA_loc)
                # dW1_r = dH_local^T @ X -> [H//P, D]
                dW1_r = self._rank_gemm(r, dH_loc, X_ranks[r], trans_a=True, trans_b=False)
                db1_r = np.sum(dH_loc, axis=0, dtype=np.float32)
                # dX_partial_r = dH_local @ W1_r -> [B, D]
                dX_part = self._rank_gemm(r, dH_loc, W1_shards[r], trans_a=False, trans_b=False)
                dW2_shards.append(dW2_r)
                dW1_shards.append(dW1_r)
                db1_shards.append(db1_r)
                dX_partials.append(dX_part)

            dX_reduced = self.all_reduce(dX_partials, reduce_op="sum", num_chunks=num_chunks)
            result.update({
                "dX": dX_reduced[0],
                "dW1": np.concatenate(dW1_shards, axis=0),
                "db1": np.concatenate(db1_shards, axis=0),
                "dW2": np.concatenate(dW2_shards, axis=1),
                "db2": np.sum(dY32, axis=0, dtype=np.float32),
            })
        return result

    # ---- Megatron Tensor-Parallel Multi-Head Attention (Forward + Backward) ----

    def build_tp_attention_graph(
        self,
        seq_len: int,
        d_model: int,
        num_heads: int,
        include_backward: bool = True,
        num_chunks: int = 1,
    ) -> MultiGpuMegaGraph:
        """Build & validate the compositional `MultiGpuMegaGraph` for Tensor-Parallel Attention."""
        P = self.world_size
        if num_heads % P != 0 or d_model % num_heads != 0:
            raise ValueError(f"num_heads={num_heads} must be divisible by P={P} and divide d_model={d_model}")
        parts = tuple(range(P))
        g = MultiGpuMegaGraph(name=f"tp_attn_p{P}", topology=self.topology)
        max_ord = 5 if include_backward else 2
        for r in range(P):
            base = 100 * (r + 1)
            g.add_buffer(BufferOwnership(base + 0, f"X_r{r}", r, (seq_len, d_model), "f32", seq_len * d_model * 4, 0, max_ord, True))
            g.add_buffer(BufferOwnership(base + 1, f"O_partial_r{r}", r, (seq_len, d_model), "f32", seq_len * d_model * 4, 0, max_ord, False))
            g.add_buffer(BufferOwnership(base + 2, f"O_out_r{r}", r, (seq_len, d_model), "f32", seq_len * d_model * 4, 0, max_ord, True))
            g.add_buffer(BufferOwnership(0, "attn_fwd_payload", r, (seq_len, d_model), "f32", seq_len * d_model * 4, 0, max_ord, True))
            if include_backward:
                g.add_buffer(BufferOwnership(base + 3, f"dX_partial_r{r}", r, (seq_len, d_model), "f32", seq_len * d_model * 4, 0, max_ord, False))
                g.add_buffer(BufferOwnership(base + 4, f"dX_out_r{r}", r, (seq_len, d_model), "f32", seq_len * d_model * 4, 0, max_ord, True))
                g.add_buffer(BufferOwnership(1, "attn_bwd_payload", r, (seq_len, d_model), "f32", seq_len * d_model * 4, 0, max_ord, True))

        fwd_comp = [
            g.add_node(MultiGpuNode(
                node_id=len(g.nodes), rank=r, kind="compute",
                op_name="tp_attn_qkv_sdpa_outproj", local_order=0, stream_id=0,
                read_bufs=(100 * (r + 1) + 0,),
                write_bufs=(100 * (r + 1) + 1, 0) if r == 0 else (100 * (r + 1) + 1,),
            ))
            for r in range(P)
        ]
        fwd_spec = CommTileSpec(
            comm_id=0, comm_op="all_reduce", reduce_op="sum",
            participants=parts, elem_count=seq_len * d_model, dtype="f32",
            num_chunks=num_chunks,
            algorithm=self.topology.select_collective_algorithm("all_reduce", seq_len * d_model * 4, parts),
        )
        fwd_comm = []
        for r in range(P):
            base = 100 * (r + 1)
            cid = g.add_node(MultiGpuNode(
                node_id=len(g.nodes), rank=r, kind="collective",
                op_name="fwd_attn_all_reduce", local_order=1, stream_id=1,
                read_bufs=(base + 1,), write_bufs=(base + 2,), comm_spec=fwd_spec,
            ))
            fwd_comm.append(cid)
            g.add_edge(MultiGpuEdge(fwd_comp[r], cid, "stream_event", buf_id=base + 1, event_id=r))

        if include_backward:
            bwd_comp = []
            for r in range(P):
                base = 100 * (r + 1)
                rbufs = (base + 0, base + 2, 0) if r > 0 else (base + 0, base + 2)
                wbufs = (base + 3, 1) if r == 0 else (base + 3,)
                bid = g.add_node(MultiGpuNode(
                    node_id=len(g.nodes), rank=r, kind="compute",
                    op_name="tp_attn_bwd_sdpa_qkv", local_order=2, stream_id=0,
                    read_bufs=rbufs, write_bufs=wbufs,
                ))
                bwd_comp.append(bid)
                for sr in range(P):
                    g.add_edge(MultiGpuEdge(fwd_comm[sr], bid, "collective_sync", buf_id=0, comm_id=0))

            bwd_spec = CommTileSpec(
                comm_id=1, comm_op="all_reduce", reduce_op="sum",
                participants=parts, elem_count=seq_len * d_model, dtype="f32",
                num_chunks=num_chunks,
                algorithm=self.topology.select_collective_algorithm("all_reduce", seq_len * d_model * 4, parts),
            )
            bwd_comm = []
            for r in range(P):
                base = 100 * (r + 1)
                cid = g.add_node(MultiGpuNode(
                    node_id=len(g.nodes), rank=r, kind="collective",
                    op_name="bwd_attn_all_reduce_dX", local_order=3, stream_id=1,
                    read_bufs=(base + 3,), write_bufs=(base + 4,), comm_spec=bwd_spec,
                ))
                bwd_comm.append(cid)
                g.add_edge(MultiGpuEdge(bwd_comp[r], cid, "stream_event", buf_id=base + 3, event_id=P + r))

            for r in range(P):
                base = 100 * (r + 1)
                rbufs = (base + 4, 1) if r > 0 else (base + 4,)
                fin = g.add_node(MultiGpuNode(
                    node_id=len(g.nodes), rank=r, kind="compute",
                    op_name="tp_attn_bwd_done", local_order=4, stream_id=0,
                    read_bufs=rbufs, write_bufs=(),
                ))
                for sr in range(P):
                    g.add_edge(MultiGpuEdge(bwd_comm[sr], fin, "collective_sync", buf_id=1, comm_id=1))
        return g

    def run_tp_attention(
        self,
        X: np.ndarray,
        Wq: np.ndarray,
        Wk: np.ndarray,
        Wv: np.ndarray,
        Wo: np.ndarray,
        num_heads: int,
        dO: Optional[np.ndarray] = None,
        num_chunks: int = 1,
    ) -> Dict[str, Any]:
        """Execute Megatron-style Tensor-Parallel Multi-Head Attention forward (+ optional backward).

        Weight conventions (`X`: `[S, D]`, `Wq/Wk/Wv/Wo`: `[D, D]`):
          - `Wq/Wk/Wv` sharded column-parallel along output head channels `[D // P, D]` per rank.
          - Each rank owns `num_heads // P` complete attention heads and computes local SDPA with ZERO comm.
          - `Wo` sharded row-parallel `[D, D // P]` per rank -> `all_reduce(sum)` produces `O`.
        """
        P = self.world_size
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        Wq32 = np.ascontiguousarray(Wq, dtype=np.float32)
        Wk32 = np.ascontiguousarray(Wk, dtype=np.float32)
        Wv32 = np.ascontiguousarray(Wv, dtype=np.float32)
        Wo32 = np.ascontiguousarray(Wo, dtype=np.float32)
        S, D = X32.shape
        if num_heads % P != 0 or D % num_heads != 0:
            raise ValueError(f"Invalid TP-Attention config: S={S}, D={D}, num_heads={num_heads}, P={P}")
        heads_per_rank = num_heads // P
        d_head = D // num_heads
        d_shard = heads_per_rank * d_head
        scale = float(1.0 / math.sqrt(d_head))

        graph = self.build_tp_attention_graph(S, D, num_heads, include_backward=(dO is not None), num_chunks=num_chunks)
        val_report = graph.validate(raise_on_error=True)

        Wq_s = [Wq32[r * d_shard:(r + 1) * d_shard].copy() for r in range(P)]
        Wk_s = [Wk32[r * d_shard:(r + 1) * d_shard].copy() for r in range(P)]
        Wv_s = [Wv32[r * d_shard:(r + 1) * d_shard].copy() for r in range(P)]
        Wo_s = [Wo32[:, r * d_shard:(r + 1) * d_shard].copy() for r in range(P)]

        saved: List[Dict[str, Any]] = []
        O_partials: List[np.ndarray] = []

        for r in range(P):
            Q_r = self._rank_gemm(r, X32, Wq_s[r], trans_a=False, trans_b=True)  # [S, d_shard]
            K_r = self._rank_gemm(r, X32, Wk_s[r], trans_a=False, trans_b=True)
            V_r = self._rank_gemm(r, X32, Wv_s[r], trans_a=False, trans_b=True)

            ctx_heads: List[np.ndarray] = []
            probs_heads: List[np.ndarray] = []
            for h in range(heads_per_rank):
                c0, c1 = h * d_head, (h + 1) * d_head
                qh = Q_r[:, c0:c1]
                kh = K_r[:, c0:c1]
                vh = V_r[:, c0:c1]
                scores = self._rank_gemm(r, qh, kh, trans_a=False, trans_b=True, alpha=scale)
                probs = _softmax_fwd_np(scores)
                ctx_h = self._rank_gemm(r, probs, vh, trans_a=False, trans_b=False)
                probs_heads.append(probs)
                ctx_heads.append(ctx_h)
            ctx_r = np.concatenate(ctx_heads, axis=1)  # [S, d_shard]
            O_part = self._rank_gemm(r, ctx_r, Wo_s[r], trans_a=False, trans_b=True)
            O_partials.append(O_part)
            saved.append({"Q": Q_r, "K": K_r, "V": V_r, "probs": probs_heads, "ctx": ctx_r})

        O_reduced = self.all_reduce(O_partials, reduce_op="sum", num_chunks=num_chunks)
        result: Dict[str, Any] = {
            "backend": self.backend,
            "physical_cuda": self.is_physical_cuda,
            "O": O_reduced[0],
            "graph": graph,
            "validation": val_report,
        }

        if dO is not None:
            dO32 = np.ascontiguousarray(dO, dtype=np.float32)
            dWq_s, dWk_s, dWv_s, dWo_s, dX_parts = [], [], [], [], []
            for r in range(P):
                st = saved[r]
                dWo_r = self._rank_gemm(r, dO32, st["ctx"], trans_a=True, trans_b=False)
                dCtx_r = self._rank_gemm(r, dO32, Wo_s[r], trans_a=False, trans_b=False)
                dQ_heads, dK_heads, dV_heads = [], [], []
                for h in range(heads_per_rank):
                    c0, c1 = h * d_head, (h + 1) * d_head
                    qh = st["Q"][:, c0:c1]
                    kh = st["K"][:, c0:c1]
                    vh = st["V"][:, c0:c1]
                    ph = st["probs"][h]
                    dct = dCtx_r[:, c0:c1]
                    dV_h = self._rank_gemm(r, ph, dct, trans_a=True, trans_b=False)
                    dP_h = self._rank_gemm(r, dct, vh, trans_a=False, trans_b=True)
                    dS_h = _softmax_bwd_np(ph, dP_h) * np.float32(scale)
                    dQ_h = self._rank_gemm(r, dS_h, kh, trans_a=False, trans_b=False)
                    dK_h = self._rank_gemm(r, dS_h, qh, trans_a=True, trans_b=False)
                    dQ_heads.append(dQ_h)
                    dK_heads.append(dK_h)
                    dV_heads.append(dV_h)
                dQ_r = np.concatenate(dQ_heads, axis=1)
                dK_r = np.concatenate(dK_heads, axis=1)
                dV_r = np.concatenate(dV_heads, axis=1)
                dWq_r = self._rank_gemm(r, dQ_r, X32, trans_a=True, trans_b=False)
                dWk_r = self._rank_gemm(r, dK_r, X32, trans_a=True, trans_b=False)
                dWv_r = self._rank_gemm(r, dV_r, X32, trans_a=True, trans_b=False)
                dX_part = (
                    self._rank_gemm(r, dQ_r, Wq_s[r], trans_a=False, trans_b=False)
                    + self._rank_gemm(r, dK_r, Wk_s[r], trans_a=False, trans_b=False)
                    + self._rank_gemm(r, dV_r, Wv_s[r], trans_a=False, trans_b=False)
                )
                dWo_s.append(dWo_r)
                dWq_s.append(dWq_r)
                dWk_s.append(dWk_r)
                dWv_s.append(dWv_r)
                dX_parts.append(dX_part)

            dX_reduced = self.all_reduce(dX_parts, reduce_op="sum", num_chunks=num_chunks)
            result.update({
                "dX": dX_reduced[0],
                "dWq": np.concatenate(dWq_s, axis=0),
                "dWk": np.concatenate(dWk_s, axis=0),
                "dWv": np.concatenate(dWv_s, axis=0),
                "dWo": np.concatenate(dWo_s, axis=1),
            })
        return result
