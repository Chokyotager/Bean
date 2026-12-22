"""Bean v0.4 Compositional Megakernel DAG IR (`bean_mega_ir.py`).

Compact, versioned, deterministic, JSON-serialisable DAG representation for
composing independently verified Bean kernels into persistent multi-tile GPU
megakernels (including bounded layer loops over weight-pointer arrays without
proportional code duplication).

Design invariants:
  - Separates mathematical semantics (referenced `.bean` / `.gbean` specs) from
    hardware scheduling (`sched_q`, `grid_dims`, `MegaEnvelope`, `l2_persist`).
  - Explicit buffer lifetimes, ownership, aliasing, versioning, and layouts
    (including optional non-contiguous strides).
  - Distinguishes `tile_local` (same-CTA fusion) from `tile_dep` (cross-CTA
    producer-consumer synchronisation) with exact producer-set cardinality.
  - Reserves extensible multi-device placement (`device_id`) and communication
    (`comm_hint`, `comm_op`) metadata without adding runtime overhead today.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union


MEGA_IR_VERSION: int = 1

VALID_BUFFER_KINDS: Tuple[str, ...] = (
    "input",
    "output",
    "weight",
    "kv_cache",
    "activation",
    "scratch",
    "counter",
)
VALID_BUFFER_OWNERS: Tuple[str, ...] = ("caller", "megakernel", "layer_array")
VALID_BUFFER_LAYOUTS: Tuple[str, ...] = ("row_major", "col_major", "strided", "swizzled")
VALID_EDGE_KINDS: Tuple[str, ...] = ("tile_local", "tile_dep")
VALID_HANDOFF_MODES: Tuple[str, ...] = ("auto", "gmem", "smem")
VALID_REGION_KINDS: Tuple[str, ...] = ("all", "same_tile", "row_group", "col_group", "slice", "exact_count")
VALID_COMM_OPS: Tuple[str, ...] = ("none", "allreduce", "allgather", "reduce_scatter", "p2p")
VALID_FP_CONTRACTS: Tuple[str, ...] = ("strict_ieee", "fast_math_standard", "relaxed_reassoc")
VALID_INLINE_POLICIES: Tuple[str, ...] = ("noinline", "forceinline", "default")

DimVal = Union[int, str]


class MegaIRValidationError(ValueError):
    """Structured validation error for malformed Megakernel DAG IR."""

    def __init__(self, message: str, *, node_id: Optional[str] = None, field_name: Optional[str] = None):
        self.node_id = node_id
        self.field_name = field_name
        prefix = f"[{node_id}] " if node_id else ""
        super().__init__(f"{prefix}{message}")


@dataclass(frozen=True)
class TileRegion:
    """Symbolic description of the producer or consumer tile set on a DAG edge."""

    kind: str = "all"                           # 'all' | 'same_tile' | 'row_group' | 'col_group' | 'slice' | 'exact_count'
    count_expr: Optional[str] = None            # Symbolic producer count expression (e.g. 'gx * gy * gz' or '1')
    axis_map: Tuple[str, ...] = ()              # Optional tile axis mapping (e.g. ('tx', 'ty'))
    slice_desc: str = ""                        # Optional human/verifier-readable slice descriptor

    def __post_init__(self) -> None:
        if self.kind not in VALID_REGION_KINDS:
            raise MegaIRValidationError(f"Unsupported TileRegion kind {self.kind!r}", field_name="kind")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "count_expr": self.count_expr,
            "axis_map": list(self.axis_map),
            "slice_desc": self.slice_desc,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TileRegion":
        return cls(
            kind=str(d.get("kind", "all")),
            count_expr=d.get("count_expr"),
            axis_map=tuple(str(x) for x in d.get("axis_map", ())),
            slice_desc=str(d.get("slice_desc", "")),
        )


@dataclass(frozen=True)
class BufferBinding:
    """Binds a kernel parameter to a `MegaBuffer` with version and access region."""

    buffer: str
    version: int = 0
    region: str = "full"                        # Symbolic read/write region descriptor (e.g. 'full', 'tile_row', 'layer[l]')
    is_atomic: bool = False
    byte_offset_expr: str = "0"                 # Optional symbolic byte offset inside the bound buffer

    def __post_init__(self) -> None:
        if not self.buffer:
            raise MegaIRValidationError("BufferBinding.buffer must be non-empty", field_name="buffer")
        if self.version < 0:
            raise MegaIRValidationError("BufferBinding.version must be >= 0", field_name="version")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "buffer": self.buffer,
            "version": self.version,
            "region": self.region,
            "is_atomic": self.is_atomic,
            "byte_offset_expr": self.byte_offset_expr,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BufferBinding":
        return cls(
            buffer=str(d["buffer"]),
            version=int(d.get("version", 0)),
            region=str(d.get("region", "full")),
            is_atomic=bool(d.get("is_atomic", False)),
            byte_offset_expr=str(d.get("byte_offset_expr", "0")),
        )


@dataclass(frozen=True)
class MegaBuffer:
    """Typed memory buffer in a Megakernel DAG with explicit lifetime, layout, and ownership."""

    name: str
    dtype: str                                  # 'f32' | 'bf16' | 'f16' | 'f8e4m3' | 'f8e5m2' | 'i8' | 'i4x2' | 'f4e2m1x2' | 'i32'
    shape: Tuple[DimVal, ...]
    kind: str = "activation"                    # VALID_BUFFER_KINDS
    strides: Optional[Tuple[DimVal, ...]] = None
    layout: str = "row_major"                   # VALID_BUFFER_LAYOUTS
    owner: str = "caller"                       # 'caller' | 'megakernel' | 'layer_array'
    lifetime: Optional[Tuple[int, int]] = None  # Inclusive (start_step, end_step) in topological schedule
    alias_of: Optional[str] = None              # Parent scratch arena buffer name if aliased
    alias_byte_offset: int = 0                  # Byte offset within `alias_of` (128B aligned recommended)
    alignment_bytes: int = 128
    is_layer_array: bool = False                # True => pointer array `const T* const*` / `T* const*` indexed by layer
    l2_persist: bool = False                    # Advisory L2 cache residency preference (not a correctness guarantee)
    # Extensible future multi-device placement metadata (zero runtime overhead in single-GPU v0.4)
    device_id: int = 0
    comm_hint: str = "none"

    def __post_init__(self) -> None:
        if not self.name:
            raise MegaIRValidationError("MegaBuffer.name must be non-empty", field_name="name")
        if self.kind not in VALID_BUFFER_KINDS:
            raise MegaIRValidationError(f"Unsupported MegaBuffer kind {self.kind!r}", field_name="kind")
        if self.layout not in VALID_BUFFER_LAYOUTS:
            raise MegaIRValidationError(f"Unsupported MegaBuffer layout {self.layout!r}", field_name="layout")
        if self.owner not in VALID_BUFFER_OWNERS:
            raise MegaIRValidationError(f"Unsupported MegaBuffer owner {self.owner!r}", field_name="owner")
        if self.comm_hint not in VALID_COMM_OPS:
            raise MegaIRValidationError(f"Unsupported MegaBuffer comm_hint {self.comm_hint!r}", field_name="comm_hint")
        if self.strides is not None and len(self.strides) != len(self.shape):
            raise MegaIRValidationError(
                f"Buffer {self.name!r}: strides rank {len(self.strides)} != shape rank {len(self.shape)}",
                field_name="strides",
            )
        if self.lifetime is not None:
            s0, s1 = self.lifetime
            if s0 < 0 or s1 < s0:
                raise MegaIRValidationError(
                    f"Buffer {self.name!r}: invalid lifetime {self.lifetime}",
                    field_name="lifetime",
                )
        if self.alias_byte_offset < 0:
            raise MegaIRValidationError(
                f"Buffer {self.name!r}: alias_byte_offset must be >= 0",
                field_name="alias_byte_offset",
            )
        if self.alignment_bytes <= 0 or (self.alignment_bytes & (self.alignment_bytes - 1)) != 0:
            raise MegaIRValidationError(
                f"Buffer {self.name!r}: alignment_bytes must be a positive power of two",
                field_name="alignment_bytes",
            )

    @property
    def elem_bytes(self) -> int:
        dt = self.dtype
        if dt in ("f32", "i32", "u32"):
            return 4
        if dt in ("bf16", "f16", "u16"):
            return 2
        if dt in ("f8e4m3", "f8e5m2", "i8", "u8", "i4x2", "f4e2m1x2"):
            return 1
        if dt in ("f64", "i64", "u64"):
            return 8
        return 4

    def num_bytes_concrete(self, dims: Dict[str, int]) -> int:
        """Evaluate concrete byte footprint under `dims`."""
        total = 1
        for d in self.shape:
            if isinstance(d, int):
                total *= d
            else:
                if d not in dims:
                    raise MegaIRValidationError(f"Missing dimension {d!r} for buffer {self.name!r}")
                total *= int(dims[d])
        return total * self.elem_bytes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "kind": self.kind,
            "strides": list(self.strides) if self.strides is not None else None,
            "layout": self.layout,
            "owner": self.owner,
            "lifetime": list(self.lifetime) if self.lifetime is not None else None,
            "alias_of": self.alias_of,
            "alias_byte_offset": self.alias_byte_offset,
            "alignment_bytes": self.alignment_bytes,
            "is_layer_array": self.is_layer_array,
            "l2_persist": self.l2_persist,
            "device_id": self.device_id,
            "comm_hint": self.comm_hint,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MegaBuffer":
        strides = d.get("strides")
        lifetime = d.get("lifetime")
        return cls(
            name=str(d["name"]),
            dtype=str(d["dtype"]),
            shape=tuple(d["shape"]),
            kind=str(d.get("kind", "activation")),
            strides=tuple(strides) if strides is not None else None,
            layout=str(d.get("layout", "row_major")),
            owner=str(d.get("owner", "caller")),
            lifetime=(int(lifetime[0]), int(lifetime[1])) if lifetime is not None else None,
            alias_of=d.get("alias_of"),
            alias_byte_offset=int(d.get("alias_byte_offset", 0)),
            alignment_bytes=int(d.get("alignment_bytes", 128)),
            is_layer_array=bool(d.get("is_layer_array", False)),
            l2_persist=bool(d.get("l2_persist", False)),
            device_id=int(d.get("device_id", 0)),
            comm_hint=str(d.get("comm_hint", "none")),
        )


@dataclass(frozen=True)
class MegaNode:
    """Single tileable kernel invocation in a Megakernel DAG."""

    node_id: str
    op_name: str                                # Shared device tile identifier `<op_name>_tile`
    bean_source: str = ""                       # Inline `.bean` source (or empty when `bean_path` is set)
    bean_path: Optional[str] = None             # Optional filesystem path to `.bean` or `.gbean` spec
    dtype_map: Dict[str, str] = field(default_factory=dict)
    sched_q: Optional[Tuple[int, ...]] = None   # Optional schedule vector
    sched_overrides: Dict[str, Any] = field(default_factory=dict)
    grid_dims: Tuple[DimVal, DimVal, DimVal] = (1, 1, 1)  # Symbolic or concrete logical grid (gx, gy, gz)
    input_bindings: Dict[str, BufferBinding] = field(default_factory=dict)
    output_bindings: Dict[str, BufferBinding] = field(default_factory=dict)
    scalar_bindings: Dict[str, DimVal] = field(default_factory=dict)  # Scalar kernel params (i32/f32)
    dim_bindings: Dict[str, DimVal] = field(default_factory=dict)     # Kernel dim symbol -> graph dim or int
    stage: int = 0
    fp_contract: str = "fast_math_standard"
    inline_policy: str = "noinline"
    layer_scoped: bool = False
    device_id: int = 0

    def __post_init__(self) -> None:
        if not self.node_id:
            raise MegaIRValidationError("MegaNode.node_id must be non-empty", field_name="node_id")
        if not self.op_name:
            raise MegaIRValidationError("MegaNode.op_name must be non-empty", node_id=self.node_id, field_name="op_name")
        if not self.bean_source and not self.bean_path:
            raise MegaIRValidationError(
                "MegaNode requires either bean_source or bean_path",
                node_id=self.node_id,
                field_name="bean_source",
            )
        if len(self.grid_dims) != 3:
            raise MegaIRValidationError(
                "MegaNode.grid_dims must have exactly 3 entries (gx, gy, gz)",
                node_id=self.node_id,
                field_name="grid_dims",
            )
        if self.fp_contract not in VALID_FP_CONTRACTS:
            raise MegaIRValidationError(
                f"Unsupported fp_contract {self.fp_contract!r}",
                node_id=self.node_id,
                field_name="fp_contract",
            )
        if self.inline_policy not in VALID_INLINE_POLICIES:
            raise MegaIRValidationError(
                f"Unsupported inline_policy {self.inline_policy!r}",
                node_id=self.node_id,
                field_name="inline_policy",
            )

    def spec_fingerprint(self) -> str:
        """Deterministic content hash of the node's mathematical spec + schedule + dtype_map."""
        payload = {
            "op_name": self.op_name,
            "bean_source": self.bean_source,
            "bean_path": self.bean_path,
            "dtype_map": dict(sorted(self.dtype_map.items())),
            "sched_q": list(self.sched_q) if self.sched_q is not None else None,
            "sched_overrides": dict(sorted(self.sched_overrides.items())),
            "fp_contract": self.fp_contract,
            "inline_policy": self.inline_policy,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "op_name": self.op_name,
            "bean_source": self.bean_source,
            "bean_path": self.bean_path,
            "dtype_map": dict(sorted(self.dtype_map.items())),
            "sched_q": list(self.sched_q) if self.sched_q is not None else None,
            "sched_overrides": dict(sorted(self.sched_overrides.items())),
            "grid_dims": list(self.grid_dims),
            "input_bindings": {k: v.to_dict() for k, v in sorted(self.input_bindings.items())},
            "output_bindings": {k: v.to_dict() for k, v in sorted(self.output_bindings.items())},
            "scalar_bindings": dict(sorted(self.scalar_bindings.items())),
            "dim_bindings": dict(sorted(self.dim_bindings.items())),
            "stage": self.stage,
            "fp_contract": self.fp_contract,
            "inline_policy": self.inline_policy,
            "layer_scoped": self.layer_scoped,
            "device_id": self.device_id,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MegaNode":
        sq = d.get("sched_q")
        gd = d.get("grid_dims", [1, 1, 1])
        return cls(
            node_id=str(d["node_id"]),
            op_name=str(d["op_name"]),
            bean_source=str(d.get("bean_source", "")),
            bean_path=d.get("bean_path"),
            dtype_map=dict(d.get("dtype_map", {})),
            sched_q=tuple(int(x) for x in sq) if sq is not None else None,
            sched_overrides=dict(d.get("sched_overrides", {})),
            grid_dims=(gd[0], gd[1], gd[2]),
            input_bindings={k: BufferBinding.from_dict(v) for k, v in d.get("input_bindings", {}).items()},
            output_bindings={k: BufferBinding.from_dict(v) for k, v in d.get("output_bindings", {}).items()},
            scalar_bindings=dict(d.get("scalar_bindings", {})),
            dim_bindings=dict(d.get("dim_bindings", {})),
            stage=int(d.get("stage", 0)),
            fp_contract=str(d.get("fp_contract", "fast_math_standard")),
            inline_policy=str(d.get("inline_policy", "noinline")),
            layer_scoped=bool(d.get("layer_scoped", False)),
            device_id=int(d.get("device_id", 0)),
        )


@dataclass(frozen=True)
class MegaEdge:
    """Directed dependency edge between producer `src_node` and consumer `dst_node`."""

    edge_id: str
    src_node: str
    dst_node: str
    kind: str                                   # 'tile_local' (same-CTA fusion) | 'tile_dep' (cross-CTA barrier/counter)
    buffer: str
    version: int = 0
    producer_tiles: TileRegion = field(default_factory=lambda: TileRegion(kind="all"))
    consumer_tiles: TileRegion = field(default_factory=lambda: TileRegion(kind="all"))
    comm_op: str = "none"                       # Reserved for multi-device communication
    handoff_mode: str = "auto"                  # 'auto' | 'gmem' | 'smem' (for tile_local edges)

    def __post_init__(self) -> None:
        if not self.edge_id:
            raise MegaIRValidationError("MegaEdge.edge_id must be non-empty", field_name="edge_id")
        if self.src_node == self.dst_node:
            raise MegaIRValidationError(f"Self-loop edge {self.edge_id!r} on {self.src_node!r}", field_name="dst_node")
        if self.kind not in VALID_EDGE_KINDS:
            raise MegaIRValidationError(f"Unsupported MegaEdge kind {self.kind!r}", field_name="kind")
        if self.comm_op not in VALID_COMM_OPS:
            raise MegaIRValidationError(f"Unsupported MegaEdge comm_op {self.comm_op!r}", field_name="comm_op")
        if self.handoff_mode not in VALID_HANDOFF_MODES:
            raise MegaIRValidationError(
                f"Unsupported MegaEdge handoff_mode {self.handoff_mode!r}", field_name="handoff_mode"
            )
        if self.version < 0:
            raise MegaIRValidationError("MegaEdge.version must be >= 0", field_name="version")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "src_node": self.src_node,
            "dst_node": self.dst_node,
            "kind": self.kind,
            "buffer": self.buffer,
            "version": self.version,
            "producer_tiles": self.producer_tiles.to_dict(),
            "consumer_tiles": self.consumer_tiles.to_dict(),
            "comm_op": self.comm_op,
            "handoff_mode": self.handoff_mode,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MegaEdge":
        return cls(
            edge_id=str(d["edge_id"]),
            src_node=str(d["src_node"]),
            dst_node=str(d["dst_node"]),
            kind=str(d["kind"]),
            buffer=str(d["buffer"]),
            version=int(d.get("version", 0)),
            producer_tiles=TileRegion.from_dict(d.get("producer_tiles", {})),
            consumer_tiles=TileRegion.from_dict(d.get("consumer_tiles", {})),
            comm_op=str(d.get("comm_op", "none")),
            handoff_mode=str(d.get("handoff_mode", "auto")),
        )


@dataclass(frozen=True)
class MegaLayerLoop:
    """Bounded layer loop (`for layer in 0..num_layers`) over weight-pointer arrays.

    Allows a single compiled set of tile definitions to execute an arbitrary
    number of homogeneous layers (e.g., 32 Transformer decoder layers) without
    duplicating device code.
    """

    loop_id: str
    num_layers_dim: DimVal                      # Symbolic dim name (e.g. 'NUM_LAYERS') or positive int
    body_node_ids: Tuple[str, ...]              # Ordered node IDs executed each layer iteration
    layer_var: str = "layer"
    layer_weight_buffers: Tuple[str, ...] = ()  # Buffers passed as `const T* const*` indexed by `layer`
    layer_state_buffers: Tuple[str, ...] = ()   # Mutable per-layer buffers (e.g. KV caches `T* const*`)
    carried_in_buffer: Optional[str] = None     # Residual stream input buffer
    carried_out_buffer: Optional[str] = None    # Residual stream output buffer (may equal carried_in_buffer)

    def __post_init__(self) -> None:
        if not self.loop_id:
            raise MegaIRValidationError("MegaLayerLoop.loop_id must be non-empty", field_name="loop_id")
        if not self.body_node_ids:
            raise MegaIRValidationError("MegaLayerLoop.body_node_ids must be non-empty", field_name="body_node_ids")
        if isinstance(self.num_layers_dim, int) and self.num_layers_dim <= 0:
            raise MegaIRValidationError("MegaLayerLoop.num_layers_dim must be > 0", field_name="num_layers_dim")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "loop_id": self.loop_id,
            "num_layers_dim": self.num_layers_dim,
            "body_node_ids": list(self.body_node_ids),
            "layer_var": self.layer_var,
            "layer_weight_buffers": list(self.layer_weight_buffers),
            "layer_state_buffers": list(self.layer_state_buffers),
            "carried_in_buffer": self.carried_in_buffer,
            "carried_out_buffer": self.carried_out_buffer,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MegaLayerLoop":
        return cls(
            loop_id=str(d["loop_id"]),
            num_layers_dim=d["num_layers_dim"],
            body_node_ids=tuple(str(x) for x in d["body_node_ids"]),
            layer_var=str(d.get("layer_var", "layer")),
            layer_weight_buffers=tuple(str(x) for x in d.get("layer_weight_buffers", ())),
            layer_state_buffers=tuple(str(x) for x in d.get("layer_state_buffers", ())),
            carried_in_buffer=d.get("carried_in_buffer"),
            carried_out_buffer=d.get("carried_out_buffer"),
        )


@dataclass
class MegaGraph:
    """Top-level compositional Megakernel DAG IR."""

    name: str
    buffers: List[MegaBuffer]
    nodes: List[MegaNode]
    edges: List[MegaEdge] = field(default_factory=list)
    dim_args: Tuple[str, ...] = ()              # Runtime integer dimension parameters in ABI order
    layer_loops: List[MegaLayerLoop] = field(default_factory=list)
    version: int = MEGA_IR_VERSION
    metadata: Dict[str, Any] = field(default_factory=dict)

    def buffer_map(self) -> Dict[str, MegaBuffer]:
        return {b.name: b for b in self.buffers}

    def node_map(self) -> Dict[str, MegaNode]:
        return {n.node_id: n for n in self.nodes}

    def topological_order(self) -> List[str]:
        """Deterministic Kahn topological sort (ties broken by declaration order)."""
        order_idx = {n.node_id: i for i, n in enumerate(self.nodes)}
        indeg: Dict[str, int] = {n.node_id: 0 for n in self.nodes}
        adj: Dict[str, List[str]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges:
            if e.src_node not in adj or e.dst_node not in adj:
                raise MegaIRValidationError(
                    f"Edge {e.edge_id!r} references unknown node ({e.src_node!r} -> {e.dst_node!r})"
                )
            adj[e.src_node].append(e.dst_node)
            indeg[e.dst_node] += 1

        ready = sorted([nid for nid, d in indeg.items() if d == 0], key=lambda x: order_idx[x])
        result: List[str] = []
        while ready:
            cur = ready.pop(0)
            result.append(cur)
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
                    ready.sort(key=lambda x: order_idx[x])
        if len(result) != len(self.nodes):
            raise MegaIRValidationError("Megakernel DAG contains a cycle")
        return result

    def validate(self) -> List[str]:
        """Validate all structural, versioning, lifetime, and loop invariants.

        Returns deterministic topological node order if valid, else raises
        `MegaIRValidationError`.
        """
        if self.version != MEGA_IR_VERSION:
            raise MegaIRValidationError(f"Unsupported MegaGraph version {self.version} (expected {MEGA_IR_VERSION})")
        if not self.name:
            raise MegaIRValidationError("MegaGraph.name must be non-empty")
        if not self.nodes:
            raise MegaIRValidationError("MegaGraph must contain at least one node")

        bmap: Dict[str, MegaBuffer] = {}
        for b in self.buffers:
            if b.name in bmap:
                raise MegaIRValidationError(f"Duplicate buffer name {b.name!r}")
            bmap[b.name] = b

        # Validate alias chains (no cycles, target exists)
        for b in self.buffers:
            if b.alias_of is not None:
                if b.alias_of not in bmap:
                    raise MegaIRValidationError(f"Buffer {b.name!r} aliases unknown buffer {b.alias_of!r}")
                seen: Set[str] = {b.name}
                cur: Optional[str] = b.alias_of
                while cur is not None:
                    if cur in seen:
                        raise MegaIRValidationError(f"Buffer alias cycle involving {b.name!r}")
                    seen.add(cur)
                    cur = bmap[cur].alias_of

        nmap: Dict[str, MegaNode] = {}
        for n in self.nodes:
            if n.node_id in nmap:
                raise MegaIRValidationError(f"Duplicate node_id {n.node_id!r}", node_id=n.node_id)
            nmap[n.node_id] = n
            for pname, bind in n.input_bindings.items():
                if bind.buffer not in bmap:
                    raise MegaIRValidationError(
                        f"Input param {pname!r} references unknown buffer {bind.buffer!r}",
                        node_id=n.node_id,
                    )
            for pname, bind in n.output_bindings.items():
                if bind.buffer not in bmap:
                    raise MegaIRValidationError(
                        f"Output param {pname!r} references unknown buffer {bind.buffer!r}",
                        node_id=n.node_id,
                    )

        edge_ids: Set[str] = set()
        for e in self.edges:
            if e.edge_id in edge_ids:
                raise MegaIRValidationError(f"Duplicate edge_id {e.edge_id!r}")
            edge_ids.add(e.edge_id)
            if e.src_node not in nmap:
                raise MegaIRValidationError(f"Edge {e.edge_id!r} unknown src_node {e.src_node!r}")
            if e.dst_node not in nmap:
                raise MegaIRValidationError(f"Edge {e.edge_id!r} unknown dst_node {e.dst_node!r}")
            if e.buffer not in bmap:
                raise MegaIRValidationError(f"Edge {e.edge_id!r} unknown buffer {e.buffer!r}")
            # Verify producer actually writes (buffer, version) and consumer reads it
            src_writes = {
                (b.buffer, b.version) for b in nmap[e.src_node].output_bindings.values()
            }
            dst_reads = {
                (b.buffer, b.version) for b in nmap[e.dst_node].input_bindings.values()
            }
            if (e.buffer, e.version) not in src_writes:
                raise MegaIRValidationError(
                    f"Edge {e.edge_id!r}: src {e.src_node!r} does not write ({e.buffer!r}, v{e.version})"
                )
            if (e.buffer, e.version) not in dst_reads:
                raise MegaIRValidationError(
                    f"Edge {e.edge_id!r}: dst {e.dst_node!r} does not read ({e.buffer!r}, v{e.version})"
                )
            if e.kind == "tile_local":
                if nmap[e.src_node].grid_dims != nmap[e.dst_node].grid_dims:
                    raise MegaIRValidationError(
                        f"tile_local edge {e.edge_id!r} requires matching logical grid_dims: "
                        f"{nmap[e.src_node].grid_dims} != {nmap[e.dst_node].grid_dims}"
                    )

        # Acyclicity + topological order
        topo = self.topological_order()

        # Reachability check for write-write exclusivity on non-atomic (buffer, version)
        writers: Dict[Tuple[str, int], List[Tuple[str, bool]]] = {}
        for n in self.nodes:
            for bind in n.output_bindings.values():
                writers.setdefault((bind.buffer, bind.version), []).append((n.node_id, bind.is_atomic))
        for (buf_name, ver), wlist in writers.items():
            if len(wlist) > 1 and not all(is_at for _, is_at in wlist):
                raise MegaIRValidationError(
                    f"Multiple non-atomic writers to ({buf_name!r}, v{ver}): {[w[0] for w in wlist]}"
                )

        # Validate aliased buffer lifetimes do not overlap if both have explicit lifetimes
        # and share overlapping byte ranges (when sizes are concrete or offset == offset)
        by_parent: Dict[str, List[MegaBuffer]] = {}
        for b in self.buffers:
            if b.alias_of is not None:
                by_parent.setdefault(b.alias_of, []).append(b)
        for parent, children in by_parent.items():
            for i in range(len(children)):
                for j in range(i + 1, len(children)):
                    a, c = children[i], children[j]
                    if a.lifetime is not None and c.lifetime is not None:
                        if not (a.lifetime[1] < c.lifetime[0] or c.lifetime[1] < a.lifetime[0]):
                            if a.alias_byte_offset == c.alias_byte_offset:
                                raise MegaIRValidationError(
                                    f"Aliased buffers {a.name!r} and {c.name!r} share offset "
                                    f"{a.alias_byte_offset} in {parent!r} with overlapping lifetimes "
                                    f"{a.lifetime} and {c.lifetime}"
                                )

        # Validate layer loops
        seen_loops: Set[str] = set()
        seen_loop_nodes: Set[str] = set()
        for lp in self.layer_loops:
            if lp.loop_id in seen_loops:
                raise MegaIRValidationError(f"Duplicate layer loop_id {lp.loop_id!r}")
            seen_loops.add(lp.loop_id)
            if isinstance(lp.num_layers_dim, str) and lp.num_layers_dim not in self.dim_args:
                raise MegaIRValidationError(
                    f"Layer loop {lp.loop_id!r} references undeclared dim {lp.num_layers_dim!r}"
                )
            for nid in lp.body_node_ids:
                if nid not in nmap:
                    raise MegaIRValidationError(f"Layer loop {lp.loop_id!r} references unknown node {nid!r}")
                if nid in seen_loop_nodes:
                    raise MegaIRValidationError(f"Node {nid!r} appears in multiple layer loops")
                seen_loop_nodes.add(nid)
            for bname in lp.layer_weight_buffers + lp.layer_state_buffers:
                if bname not in bmap:
                    raise MegaIRValidationError(
                        f"Layer loop {lp.loop_id!r} references unknown layer buffer {bname!r}"
                    )
                if not bmap[bname].is_layer_array:
                    raise MegaIRValidationError(
                        f"Layer loop {lp.loop_id!r}: buffer {bname!r} must have is_layer_array=True"
                    )
            for bname in (lp.carried_in_buffer, lp.carried_out_buffer):
                if bname is not None and bname not in bmap:
                    raise MegaIRValidationError(
                        f"Layer loop {lp.loop_id!r} references unknown carried buffer {bname!r}"
                    )

        return topo

    def unique_op_nodes(self) -> Dict[str, MegaNode]:
        """Map unique `op_name` -> representative `MegaNode` (deduplicating tile codegen)."""
        out: Dict[str, MegaNode] = {}
        for n in self.nodes:
            if n.op_name not in out:
                out[n.op_name] = n
            else:
                if out[n.op_name].spec_fingerprint() != n.spec_fingerprint():
                    raise MegaIRValidationError(
                        f"Conflicting definitions for shared op_name {n.op_name!r} between "
                        f"{out[n.op_name].node_id!r} and {n.node_id!r}",
                        node_id=n.node_id,
                    )
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "name": self.name,
            "dim_args": list(self.dim_args),
            "buffers": [b.to_dict() for b in self.buffers],
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "layer_loops": [lp.to_dict() for lp in self.layer_loops],
            "metadata": dict(sorted(self.metadata.items())),
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    def canonical_fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint of the complete canonicalised graph."""
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MegaGraph":
        return cls(
            name=str(d["name"]),
            buffers=[MegaBuffer.from_dict(b) for b in d.get("buffers", [])],
            nodes=[MegaNode.from_dict(n) for n in d.get("nodes", [])],
            edges=[MegaEdge.from_dict(e) for e in d.get("edges", [])],
            dim_args=tuple(str(x) for x in d.get("dim_args", ())),
            layer_loops=[MegaLayerLoop.from_dict(lp) for lp in d.get("layer_loops", [])],
            version=int(d.get("version", MEGA_IR_VERSION)),
            metadata=dict(d.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, text: str) -> "MegaGraph":
        return cls.from_dict(json.loads(text))
