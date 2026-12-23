"""Bean `.gbean v3` Minimal Operator Capsule IR, Multi-Stage MegaGraph Lowering,
Lean 4 Verification Bridge, Evolutionary Mutation, and Host `prepare(B, A_cal=None)`.

Built cleanly on top of Bean's existing `MegaGraph` (`bean_mega_ir`, `bean_mega_plan`,
`bean_mega_emit`), `.gbean v2` leaf kernels (`bean_gbean_v2`), `CuTeLayout` tuples
(`bean_emit_cute`), full physically legal `ScheduleIR` (`bean_sched_ir`), and
`Bean.Verified.GBeanV3` — WITHOUT bloating single-kernel `.gbean v2` or rewriting
existing `TargetValidator.lean` proofs.

Four Core Properties:
  1. **Signatures & Persistent State**:
     - Fixed external `io_sig` (`inputs -> outputs`, e.g., `A -> C`) immutable during evolution.
     - Evolvable `state_sig` (arbitrary parameter/metadata tensor counts, shapes, mixed dtypes).
     - Optional persistent 256B-aligned arena-backed `mut_state` slots disjoint from
       transient per-call scratch memory.
  2. **Multi-Stage & Independent Backward DAGs**:
     - `fwd_dag` and optional decoupled `bwd_dag` as `1..N`-node `MegaGraph`s composing
       `.gbean v2` leaf kernels (with multi-contract SMEM reuse / compact 2D SMEM handoffs
       when consecutive stages fuse in-tile) and vendor `MegaExternNode`s
       (`cublaslt_gemm`, `cusparselt_matmul`, `cute_kernel`, `flash_attn_ext`, `custom_c_abi`).
  3. **Bitter-Lesson Machine Atoms (Zero Format-Specific Opcodes or Heuristic Clamps)**:
     - Universal `u32` bit-slice/pack (`bfe`, `bfi`, `fshl`, `fshr`, `popc`, `bit_xor`),
       warp-register `__shfl_sync` LUTs (`warp_lut`), `CuTeLayout` tuples, fuel-bounded
       `if_tile`/`while_tile` (`max_iters`-verified in Lean for termination & SMEM safety),
       and the full physically legal `ScheduleIR` space.
  4. **Host `prepare(B, A_cal=None)` Outside Lean TCB**:
     - Lazy-imported PyTorch host hook combining primitive tensor initialization with
       generic gradient calibration (`argmin_P ||fwd_dag(A_cal, P) - A_cal @ B^T||_2^2`
       via STE / continuous relaxations), keeping Lean strictly focused on runtime
       memory, layout, bounds, termination, and schedule soundness.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

from bean_ast import AssumeClause, BeanCompileError, BeanProgram, Param
from bean_emit_cute import CuteLayoutSpec
from bean_gbean import GBeanFile, format_gbean_file, parse_gbean_source
from bean_gbean_v2 import mutate_v2_genome
from bean_mega_ir import (
    BufferBinding,
    MegaBuffer,
    MegaEdge,
    MegaExternNode,
    MegaGraph,
    MegaNode,
)
from bean_mega_plan import HYBRID_ARENA_ALIGNMENT_BYTES, plan_mega_hybrid_graph
from bean_sched_ir import (
    HardwareSpec,
    ScheduleIR,
    check_schedule_ir_legality,
    discover_hardware_spec,
    enumerate_physically_legal_schedules,
    estimate_schedule_smem_bytes,
)


PERSISTENT_ARENA_ALIGNMENT_BYTES: int = 256
VALID_CAPSULE_EXTERN_KINDS: Tuple[str, ...] = (
    "cublaslt_gemm",
    "cusparselt_matmul",
    "cute_kernel",
    "flash_attn_ext",
    "custom_c_abi",
)
VALID_STATE_INITS: Tuple[str, ...] = (
    "copy_weight",
    "zeros",
    "ones",
    "svd_lowrank",
    "absmax_quant",
    "pack_u32_lut",
    "nm_prune_2_4",
    "scale_ones",
    "custom",
)


def _align_up(n: int, align: int) -> int:
    if align <= 1:
        return int(n)
    return ((int(n) + align - 1) // align) * align


def _dtype_bytes(dtype: str) -> int:
    return {
        "f32": 4,
        "f16": 2,
        "bf16": 2,
        "i32": 4,
        "u32": 4,
        "f8e4m3": 1,
        "f8e5m2": 1,
        "i8": 1,
        "u8": 1,
        "i4x2": 1,
        "f4e2m1x2": 1,
    }.get(dtype, 4)


def _concrete_numel(shape: Sequence[Union[int, str]], dims: Dict[str, int]) -> int:
    n = 1
    for s in shape:
        if isinstance(s, int):
            v = s
        elif str(s).isdigit():
            v = int(s)
        elif str(s) in dims:
            v = int(dims[str(s)])
        else:
            raise BeanCompileError(f"Unresolved symbolic capsule dimension {s!r} (available: {sorted(dims)})")
        if v < 0:
            raise BeanCompileError(f"Negative capsule dimension {s}={v}")
        n *= v
    return n


# ============================================================================
# 1. Signatures, Persistent `mut_state`, and Fuel-Bounded Tile Control Nodes
# ============================================================================

@dataclass(frozen=True)
class CapsuleIOSig:
    """Fixed external operator signature (e.g. `A -> C`), immutable under capsule evolution."""

    inputs: Tuple[Param, ...]
    outputs: Tuple[Param, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inputs": [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in self.inputs],
            "outputs": [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in self.outputs],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CapsuleIOSig":
        return cls(
            inputs=tuple(Param(p["name"], p["dtype"], list(p["shape"]), is_output=False) for p in d["inputs"]),
            outputs=tuple(Param(p["name"], p["dtype"], list(p["shape"]), is_output=True) for p in d["outputs"]),
        )

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class CapsuleStateParam:
    """Single evolvable parameter or metadata tensor in `state_sig` (mixed dtype, arbitrary shape)."""

    name: str
    dtype: str
    shape: Tuple[str, ...]
    init_kind: str = "copy_weight"
    init_meta: Dict[str, Any] = field(default_factory=dict)
    trainable_in_prepare: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise BeanCompileError("CapsuleStateParam.name must be non-empty")
        if self.init_kind not in VALID_STATE_INITS:
            raise BeanCompileError(f"Unsupported init_kind {self.init_kind!r}; expected one of {VALID_STATE_INITS}")

    def to_param(self) -> Param:
        return Param(self.name, self.dtype, list(self.shape), is_output=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "init_kind": self.init_kind,
            "init_meta": dict(self.init_meta),
            "trainable_in_prepare": bool(self.trainable_in_prepare),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CapsuleStateParam":
        return cls(
            name=str(d["name"]),
            dtype=str(d["dtype"]),
            shape=tuple(str(s) for s in d["shape"]),
            init_kind=str(d.get("init_kind", "copy_weight")),
            init_meta=dict(d.get("init_meta", {})),
            trainable_in_prepare=bool(d.get("trainable_in_prepare", True)),
        )


@dataclass(frozen=True)
class PersistentStateSlot:
    """Optional persistent 256B-aligned arena-backed mutable state slot (`mut_state`)."""

    name: str
    dtype: str
    shape: Tuple[str, ...]
    alignment_bytes: int = PERSISTENT_ARENA_ALIGNMENT_BYTES
    zero_init: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise BeanCompileError("PersistentStateSlot.name must be non-empty")
        if self.alignment_bytes < PERSISTENT_ARENA_ALIGNMENT_BYTES or (self.alignment_bytes % 256) != 0:
            raise BeanCompileError(
                f"PersistentStateSlot alignment_bytes must be a multiple of 256 (>=256), got {self.alignment_bytes}"
            )

    def num_bytes(self, dims: Dict[str, int]) -> int:
        return max(1, _concrete_numel(self.shape, dims) * _dtype_bytes(self.dtype))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "alignment_bytes": int(self.alignment_bytes),
            "zero_init": bool(self.zero_init),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PersistentStateSlot":
        return cls(
            name=str(d["name"]),
            dtype=str(d["dtype"]),
            shape=tuple(str(s) for s in d["shape"]),
            alignment_bytes=int(d.get("alignment_bytes", PERSISTENT_ARENA_ALIGNMENT_BYTES)),
            zero_init=bool(d.get("zero_init", True)),
        )


@dataclass(frozen=True)
class TileControlNode:
    """Structured fuel-bounded tile control AST mirroring `Bean.Verified.GBeanV3.TileControlOp`."""

    kind: Literal["noop", "smem_use", "seq", "if_tile", "while_tile"]
    smem_bytes: int = 0
    cond_id: int = 0
    max_iters: int = 1
    first: Optional["TileControlNode"] = None
    second: Optional["TileControlNode"] = None

    def __post_init__(self) -> None:
        if self.kind == "while_tile" and self.max_iters < 1:
            raise BeanCompileError(f"Fuel-bounded while_tile requires max_iters >= 1, got {self.max_iters}")
        if self.smem_bytes < 0:
            raise BeanCompileError(f"TileControlNode smem_bytes must be >= 0, got {self.smem_bytes}")

    def to_lean(self) -> str:
        if self.kind == "noop":
            return "TileControlOp.noop"
        if self.kind == "smem_use":
            return f"(TileControlOp.smemUse {int(self.smem_bytes)})"
        if self.kind == "seq":
            a = self.first.to_lean() if self.first is not None else "TileControlOp.noop"
            b = self.second.to_lean() if self.second is not None else "TileControlOp.noop"
            return f"(TileControlOp.seq {a} {b})"
        if self.kind == "if_tile":
            t = self.first.to_lean() if self.first is not None else "TileControlOp.noop"
            e = self.second.to_lean() if self.second is not None else "TileControlOp.noop"
            return f"(TileControlOp.ifTile {int(self.cond_id)} {t} {e})"
        if self.kind == "while_tile":
            b = self.first.to_lean() if self.first is not None else "TileControlOp.noop"
            return f"(TileControlOp.whileTile {int(self.max_iters)} {int(self.cond_id)} {b})"
        raise BeanCompileError(f"Unknown TileControlNode kind {self.kind!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "smem_bytes": int(self.smem_bytes),
            "cond_id": int(self.cond_id),
            "max_iters": int(self.max_iters),
            "first": self.first.to_dict() if self.first is not None else None,
            "second": self.second.to_dict() if self.second is not None else None,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TileControlNode":
        return cls(
            kind=d["kind"],
            smem_bytes=int(d.get("smem_bytes", 0)),
            cond_id=int(d.get("cond_id", 0)),
            max_iters=int(d.get("max_iters", 1)),
            first=cls.from_dict(d["first"]) if d.get("first") is not None else None,
            second=cls.from_dict(d["second"]) if d.get("second") is not None else None,
        )


def tile_control_noop() -> TileControlNode:
    return TileControlNode(kind="noop")


def tile_control_smem(smem_bytes: int) -> TileControlNode:
    return TileControlNode(kind="smem_use", smem_bytes=int(smem_bytes))


def tile_control_seq(a: TileControlNode, b: TileControlNode) -> TileControlNode:
    return TileControlNode(kind="seq", first=a, second=b)


def tile_control_if(cond_id: int, then_op: TileControlNode, else_op: TileControlNode) -> TileControlNode:
    return TileControlNode(kind="if_tile", cond_id=int(cond_id), first=then_op, second=else_op)


def tile_control_while(max_iters: int, cond_id: int, body: TileControlNode) -> TileControlNode:
    return TileControlNode(kind="while_tile", max_iters=int(max_iters), cond_id=int(cond_id), first=body)


def tile_control_step_bound(ctrl: TileControlNode) -> int:
    """Mirror `Bean.Verified.GBeanV3.tileControlStepBound` exactly."""
    if ctrl.kind in ("noop", "smem_use"):
        return 1
    if ctrl.kind == "seq":
        a = tile_control_step_bound(ctrl.first) if ctrl.first is not None else 1
        b = tile_control_step_bound(ctrl.second) if ctrl.second is not None else 1
        return a + b
    if ctrl.kind == "if_tile":
        t = tile_control_step_bound(ctrl.first) if ctrl.first is not None else 1
        e = tile_control_step_bound(ctrl.second) if ctrl.second is not None else 1
        return 1 + max(t, e)
    if ctrl.kind == "while_tile":
        b = tile_control_step_bound(ctrl.first) if ctrl.first is not None else 1
        return 1 + int(ctrl.max_iters) * (1 + b)
    return 1


def tile_control_peak_smem_bound(ctrl: TileControlNode) -> int:
    """Mirror `Bean.Verified.GBeanV3.tileControlPeakSmemBound` exactly."""
    if ctrl.kind == "noop":
        return 0
    if ctrl.kind == "smem_use":
        return int(ctrl.smem_bytes)
    if ctrl.kind == "seq":
        a = tile_control_peak_smem_bound(ctrl.first) if ctrl.first is not None else 0
        b = tile_control_peak_smem_bound(ctrl.second) if ctrl.second is not None else 0
        return max(a, b)
    if ctrl.kind == "if_tile":
        t = tile_control_peak_smem_bound(ctrl.first) if ctrl.first is not None else 0
        e = tile_control_peak_smem_bound(ctrl.second) if ctrl.second is not None else 0
        return max(t, e)
    if ctrl.kind == "while_tile":
        if int(ctrl.max_iters) <= 0:
            return 0
        return tile_control_peak_smem_bound(ctrl.first) if ctrl.first is not None else 0
    return 0


def extract_tile_control_from_program(prog: BeanProgram, smem_bytes: int = 0) -> TileControlNode:
    """Auto-extract a sound `TileControlNode` from a leaf `.bean` / `.gbean v2` `BeanProgram`.

    Walks `ParStmt`, `ForStmt`, `IfStmt` (-> `tile_control_if`), `WhileTileStmt`
    (-> `tile_control_while(st.max_iters, ...)`), and leaf compute/contracts
    (-> `tile_control_smem(smem_bytes)`).
    """
    from bean_ast import ForStmt, IfStmt, ParStmt, WhileTileStmt

    cond_counter = [0]
    eff_smem = max(0, int(smem_bytes))

    def _seq_nodes(nodes: List[TileControlNode]) -> TileControlNode:
        non_noop = [n for n in nodes if n.kind != "noop"]
        if not non_noop:
            return tile_control_smem(eff_smem) if eff_smem > 0 else tile_control_noop()
        cur = non_noop[0]
        for nxt in non_noop[1:]:
            cur = tile_control_seq(cur, nxt)
        return cur

    def _walk_stmts(stmts: Sequence[Any]) -> TileControlNode:
        parts: List[TileControlNode] = []
        has_leaf_compute = False
        for st in stmts:
            if isinstance(st, ParStmt):
                parts.append(_walk_stmts(st.body))
            elif isinstance(st, ForStmt):
                parts.append(_walk_stmts(st.body))
            elif isinstance(st, IfStmt):
                cid = cond_counter[0]
                cond_counter[0] += 1
                then_c = _walk_stmts(st.then_body) if st.then_body else tile_control_noop()
                else_c = _walk_stmts(st.else_body) if st.else_body else tile_control_noop()
                parts.append(tile_control_if(cid, then_c, else_c))
            elif isinstance(st, WhileTileStmt):
                cid = cond_counter[0]
                cond_counter[0] += 1
                body_c = _walk_stmts(st.body)
                if eff_smem > 0 and tile_control_peak_smem_bound(body_c) < eff_smem:
                    body_c = tile_control_seq(tile_control_smem(eff_smem), body_c) if body_c.kind != "noop" else tile_control_smem(eff_smem)
                parts.append(tile_control_while(max(1, int(st.max_iters)), cid, body_c))
            else:
                has_leaf_compute = True
        if has_leaf_compute and eff_smem > 0:
            parts.insert(0, tile_control_smem(eff_smem))
        return _seq_nodes(parts)

    res = _walk_stmts(prog.body)
    if eff_smem > 0 and tile_control_peak_smem_bound(res) < eff_smem:
        res = tile_control_seq(tile_control_smem(eff_smem), res) if res.kind != "noop" else tile_control_smem(eff_smem)
    return res


# ============================================================================
# 2. Capsule Stages, Multi-Stage DAGs & `.gbean v3` Capsule Dataclass
# ============================================================================

@dataclass(frozen=True)
class CapsuleStage:
    """Single stage in a `.gbean v3` `fwd_dag` or `bwd_dag`: either a `.gbean v2` leaf
    kernel or a vendor `MegaExternNode` (`cublaslt_gemm`, `cusparselt_matmul`, etc.)."""

    stage_id: str
    kind: Literal["gbean_v2", "extern"]
    inputs: Dict[str, str]
    outputs: Dict[str, str]
    # For kind == "gbean_v2":
    gbean_v2: Optional[GBeanFile] = None
    schedule_ir: Optional[ScheduleIR] = None
    smem_fuse_group: Optional[str] = None
    # For kind == "extern":
    extern_kind: Optional[str] = None
    extern_desc: Dict[str, Any] = field(default_factory=dict)
    workspace_bytes: int = 0
    fallback_bean_spec: Optional[str] = None
    # Bitter-lesson machine metadata (verified by Bean.Verified.GBeanV3 + CuTeLayout):
    cute_layouts: Tuple[CuteLayoutSpec, ...] = ()
    control: TileControlNode = field(default_factory=tile_control_noop)
    regs_per_thread_est: int = 64
    smem_bytes_override: Optional[int] = None
    dim_bindings: Dict[str, Union[int, str]] = field(default_factory=dict)
    grid_dims: Tuple[Union[int, str], Union[int, str], Union[int, str]] = ("auto", "auto", "auto")

    def __post_init__(self) -> None:
        if not self.stage_id:
            raise BeanCompileError("CapsuleStage.stage_id must be non-empty")
        if self.kind == "gbean_v2":
            if self.gbean_v2 is None:
                raise BeanCompileError(f"CapsuleStage {self.stage_id!r} (gbean_v2) requires a GBeanFile")
            if self.gbean_v2.version != 2:
                raise BeanCompileError(
                    f"CapsuleStage {self.stage_id!r} leaf kernel must be .gbean v2, got v{self.gbean_v2.version}"
                )
        elif self.kind == "extern":
            if self.extern_kind not in VALID_CAPSULE_EXTERN_KINDS:
                raise BeanCompileError(
                    f"CapsuleStage {self.stage_id!r} unsupported extern_kind {self.extern_kind!r}; "
                    f"expected one of {VALID_CAPSULE_EXTERN_KINDS}"
                )
        else:
            raise BeanCompileError(f"Unsupported CapsuleStage kind {self.kind!r}")

    def effective_smem_bytes(self, dims: Optional[Dict[str, int]] = None) -> int:
        if self.smem_bytes_override is not None:
            return int(self.smem_bytes_override)
        if self.schedule_ir is not None:
            return int(estimate_schedule_smem_bytes(self.schedule_ir, problem_dims=dims))
        return 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "kind": self.kind,
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs),
            "gbean_v2_text": format_gbean_file(self.gbean_v2) if self.gbean_v2 is not None else None,
            "schedule_ir": self.schedule_ir.to_dict() if self.schedule_ir is not None else None,
            "smem_fuse_group": self.smem_fuse_group,
            "extern_kind": self.extern_kind,
            "extern_desc": dict(self.extern_desc),
            "workspace_bytes": int(self.workspace_bytes),
            "fallback_bean_spec": self.fallback_bean_spec,
            "cute_layouts": [
                {
                    "name": ly.name,
                    "shape": list(ly.shape),
                    "stride": list(ly.stride),
                    "buf_len": int(ly.buf_len),
                }
                for ly in self.cute_layouts
            ],
            "control": self.control.to_dict(),
            "regs_per_thread_est": int(self.regs_per_thread_est),
            "smem_bytes_override": self.smem_bytes_override,
            "dim_bindings": dict(self.dim_bindings),
            "grid_dims": list(self.grid_dims),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CapsuleStage":
        gb_text = d.get("gbean_v2_text")
        gb = parse_gbean_source(gb_text) if gb_text is not None else None
        sir_d = d.get("schedule_ir")
        sir = ScheduleIR.from_dict(sir_d) if sir_d is not None else None
        layouts = tuple(
            CuteLayoutSpec(
                name=str(ly["name"]),
                shape=tuple(int(x) for x in ly["shape"]),
                stride=tuple(int(x) for x in ly["stride"]),
                buf_len=int(ly["buf_len"]),
            )
            for ly in d.get("cute_layouts", ())
        )
        ctrl = TileControlNode.from_dict(d["control"]) if d.get("control") is not None else tile_control_noop()
        gd = d.get("grid_dims", ["auto", "auto", "auto"])
        return cls(
            stage_id=str(d["stage_id"]),
            kind=d["kind"],
            inputs=dict(d.get("inputs", {})),
            outputs=dict(d.get("outputs", {})),
            gbean_v2=gb,
            schedule_ir=sir,
            smem_fuse_group=d.get("smem_fuse_group"),
            extern_kind=d.get("extern_kind"),
            extern_desc=dict(d.get("extern_desc", {})),
            workspace_bytes=int(d.get("workspace_bytes", 0)),
            fallback_bean_spec=d.get("fallback_bean_spec"),
            cute_layouts=layouts,
            control=ctrl,
            regs_per_thread_est=int(d.get("regs_per_thread_est", 64)),
            smem_bytes_override=d.get("smem_bytes_override"),
            dim_bindings=dict(d.get("dim_bindings", {})),
            grid_dims=(gd[0], gd[1], gd[2]),
        )


@dataclass(frozen=True)
class CapsuleDagSpec:
    """Multi-stage `1..N`-node DAG for either `fwd_dag` or decoupled `bwd_dag`."""

    name: str
    stages: Tuple[CapsuleStage, ...]
    intermediates: Tuple[MegaBuffer, ...] = ()
    # Optional explicit extra edges: (src_stage_id, dst_stage_id, buffer_name)
    explicit_edges: Tuple[Tuple[str, str, str], ...] = ()
    extra_io_inputs: Tuple[Param, ...] = ()
    extra_io_outputs: Tuple[Param, ...] = ()

    def __post_init__(self) -> None:
        if not self.stages:
            raise BeanCompileError(f"CapsuleDagSpec {self.name!r} must have at least 1 stage")
        seen = set()
        for st in self.stages:
            if st.stage_id in seen:
                raise BeanCompileError(f"Duplicate stage_id {st.stage_id!r} in CapsuleDagSpec {self.name!r}")
            seen.add(st.stage_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "stages": [st.to_dict() for st in self.stages],
            "intermediates": [b.to_dict() for b in self.intermediates],
            "explicit_edges": [list(e) for e in self.explicit_edges],
            "extra_io_inputs": [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in self.extra_io_inputs],
            "extra_io_outputs": [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in self.extra_io_outputs],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CapsuleDagSpec":
        return cls(
            name=str(d["name"]),
            stages=tuple(CapsuleStage.from_dict(s) for s in d["stages"]),
            intermediates=tuple(MegaBuffer.from_dict(b) for b in d.get("intermediates", ())),
            explicit_edges=tuple((str(e[0]), str(e[1]), str(e[2])) for e in d.get("explicit_edges", ())),
            extra_io_inputs=tuple(
                Param(p["name"], p["dtype"], list(p["shape"]), is_output=False)
                for p in d.get("extra_io_inputs", ())
            ),
            extra_io_outputs=tuple(
                Param(p["name"], p["dtype"], list(p["shape"]), is_output=True)
                for p in d.get("extra_io_outputs", ())
            ),
        )


@dataclass(frozen=True)
class CapsuleArenaPlan:
    """256B-aligned persistent `mut_state` layout + disjoint transient per-call scratch arena."""

    direction: str
    persistent_offsets: Dict[str, int]
    persistent_sizes: Dict[str, int]
    persistent_total_bytes: int
    scratch_base_offset: int
    scratch_total_bytes: int
    total_combined_bytes: int
    hybrid_plan: Any


@dataclass(frozen=True)
class GBeanV3Capsule:
    """Minimal `.gbean v3` Operator Capsule composing `.gbean v2` leaf kernels and
    vendor `MegaExternNode`s over fixed `io_sig`, evolvable `state_sig`, and optional
    persistent `mut_state`."""

    name: str
    io_sig: CapsuleIOSig
    state_sig: Tuple[CapsuleStateParam, ...]
    fwd_dag: CapsuleDagSpec
    bwd_dag: Optional[CapsuleDagSpec] = None
    mut_state: Tuple[PersistentStateSlot, ...] = ()
    dim_args: Tuple[str, ...] = ()
    assumptions: Tuple[AssumeClause, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)
    version: int = 3

    def __post_init__(self) -> None:
        if self.version != 3:
            raise BeanCompileError(f"GBeanV3Capsule requires version == 3, got {self.version}")
        if not self.name:
            raise BeanCompileError("GBeanV3Capsule.name must be non-empty")
        io_names = {p.name for p in self.io_sig.inputs} | {p.name for p in self.io_sig.outputs}
        st_names = {p.name for p in self.state_sig}
        mut_names = {s.name for s in self.mut_state}
        if io_names & st_names:
            raise BeanCompileError(f"Name collision between io_sig and state_sig: {sorted(io_names & st_names)}")
        if (io_names | st_names) & mut_names:
            raise BeanCompileError(
                f"Name collision with mut_state: {sorted((io_names | st_names) & mut_names)}"
            )

    def inferred_dim_args(self) -> Tuple[str, ...]:
        if self.dim_args:
            return self.dim_args
        seen: List[str] = []
        all_shapes: List[Sequence[Union[int, str]]] = (
            [p.shape for p in self.io_sig.inputs]
            + [p.shape for p in self.io_sig.outputs]
            + [p.shape for p in self.state_sig]
            + [s.shape for s in self.mut_state]
            + [b.shape for b in self.fwd_dag.intermediates]
        )
        if self.bwd_dag is not None:
            all_shapes.extend(p.shape for p in self.bwd_dag.extra_io_inputs)
            all_shapes.extend(p.shape for p in self.bwd_dag.extra_io_outputs)
            all_shapes.extend(b.shape for b in self.bwd_dag.intermediates)
        for shp in all_shapes:
            for d in shp:
                ds = str(d)
                if not ds.isdigit() and ds not in seen:
                    seen.append(ds)
        return tuple(seen)

    def to_mega_graph(
        self,
        direction: Literal["fwd", "bwd"] = "fwd",
        dims: Optional[Dict[str, int]] = None,
    ) -> MegaGraph:
        """Lower `fwd_dag` or decoupled `bwd_dag` directly to a `MegaGraph` on top of
        Bean's existing `MegaNode`, `MegaExternNode`, and 256B static arena infrastructure."""
        if direction == "fwd":
            dag = self.fwd_dag
            io_ins = self.io_sig.inputs + dag.extra_io_inputs
            io_outs = self.io_sig.outputs + dag.extra_io_outputs
        elif direction == "bwd":
            if self.bwd_dag is None:
                raise BeanCompileError(f"Capsule {self.name!r} has no bwd_dag defined")
            dag = self.bwd_dag
            # In decoupled bwd_dag, caller supplies grad outputs + saved inputs and produces grad inputs/state
            io_ins = dag.extra_io_inputs if dag.extra_io_inputs else self.io_sig.inputs
            io_outs = dag.extra_io_outputs if dag.extra_io_outputs else self.io_sig.outputs
        else:
            raise BeanCompileError(f"Unsupported direction {direction!r}; expected 'fwd' or 'bwd'")

        buffers: List[MegaBuffer] = []
        seen_bufs: set[str] = set()

        def _add_buf(b: MegaBuffer) -> None:
            if b.name not in seen_bufs:
                seen_bufs.add(b.name)
                buffers.append(b)

        for p in io_ins:
            _add_buf(MegaBuffer(p.name, p.dtype, tuple(p.shape), kind="input", owner="caller"))
        for sp in self.state_sig:
            _add_buf(MegaBuffer(sp.name, sp.dtype, tuple(sp.shape), kind="weight", owner="caller"))
        for ms in self.mut_state:
            _add_buf(
                MegaBuffer(
                    ms.name,
                    ms.dtype,
                    tuple(ms.shape),
                    kind="activation",
                    owner="caller",
                    alignment_bytes=ms.alignment_bytes,
                    access_mode="read_write",
                    mutable=True,
                )
            )
        # Identify buffers handed off via in-tile `smem_fuse_group` so their `MegaBuffer`
        # uses `kind="scratch"` as required by `_plan_tile_local_smem_handoff`.
        smem_fused_bufs: set[str] = set()
        for st in dag.stages:
            for in_buf in st.inputs.values():
                prod = next(
                    (ps for ps in dag.stages if in_buf in ps.outputs.values() and ps.stage_id != st.stage_id),
                    None,
                )
                if (
                    prod is not None
                    and prod.kind == "gbean_v2"
                    and st.kind == "gbean_v2"
                    and prod.smem_fuse_group is not None
                    and prod.smem_fuse_group == st.smem_fuse_group
                ):
                    smem_fused_bufs.add(in_buf)

        for ib in dag.intermediates:
            if ib.name in smem_fused_bufs and ib.kind != "scratch":
                _add_buf(replace(ib, kind="scratch", owner="megakernel"))
            else:
                _add_buf(ib)
        for p in io_outs:
            _add_buf(MegaBuffer(p.name, p.dtype, tuple(p.shape), kind="output", owner="caller"))

        from bean_gbean import format_bean

        nodes: List[Union[MegaNode, MegaExternNode]] = []
        producer_by_buf: Dict[str, CapsuleStage] = {}

        for st in dag.stages:
            for out_buf in st.outputs.values():
                producer_by_buf[out_buf] = st

            if st.kind == "gbean_v2":
                assert st.gbean_v2 is not None
                prog = st.gbean_v2.program
                bean_src = format_bean(prog)
                sched_ov: Dict[str, Any] = {}
                if st.smem_bytes_override is not None:
                    sched_ov["smem_bytes"] = int(st.smem_bytes_override)
                elif st.schedule_ir is not None:
                    sched_ov["smem_bytes"] = int(estimate_schedule_smem_bytes(st.schedule_ir, problem_dims=dims))
                sched_ov["reg_est"] = int(st.regs_per_thread_est)
                nodes.append(
                    MegaNode(
                        node_id=st.stage_id,
                        op_name=f"{self.name}_{direction}_{st.stage_id}",
                        bean_source=bean_src,
                        sched_overrides=sched_ov,
                        grid_dims=st.grid_dims,
                        input_bindings={k: BufferBinding(v) for k, v in st.inputs.items()},
                        output_bindings={k: BufferBinding(v) for k, v in st.outputs.items()},
                        dim_bindings=dict(st.dim_bindings),
                    )
                )
            else:
                assert st.extern_kind is not None
                nodes.append(
                    MegaExternNode(
                        name=st.stage_id,
                        extern_kind=st.extern_kind,  # type: ignore[arg-type]
                        inputs=tuple(st.inputs.values()),
                        outputs=tuple(st.outputs.values()),
                        c_symbol_or_desc=dict(st.extern_desc),
                        workspace_bytes=int(st.workspace_bytes),
                        fallback_bean_spec=st.fallback_bean_spec,
                        dim_bindings=dict(st.dim_bindings),
                        input_bindings={k: BufferBinding(v) for k, v in st.inputs.items()},
                        output_bindings={k: BufferBinding(v) for k, v in st.outputs.items()},
                    )
                )

        # Build edges: stages sharing `smem_fuse_group` get `tile_local` + `handoff_mode="smem"`
        # to activate Bean's existing multi-contract SMEM reuse / compact 2D SMEM handoffs!
        edges: List[MegaEdge] = []
        edge_keys: set[Tuple[str, str, str]] = set()
        edge_idx = 0
        for st in dag.stages:
            for in_buf in st.inputs.values():
                prod = producer_by_buf.get(in_buf)
                if prod is None or prod.stage_id == st.stage_id:
                    continue
                ekey = (prod.stage_id, st.stage_id, in_buf)
                if ekey in edge_keys:
                    continue
                edge_keys.add(ekey)
                in_tile_fused = (
                    prod.kind == "gbean_v2"
                    and st.kind == "gbean_v2"
                    and prod.smem_fuse_group is not None
                    and prod.smem_fuse_group == st.smem_fuse_group
                )
                edges.append(
                    MegaEdge(
                        edge_id=f"e_{edge_idx}_{prod.stage_id}_{st.stage_id}",
                        src_node=prod.stage_id,
                        dst_node=st.stage_id,
                        kind="tile_local" if in_tile_fused else "tile_dep",
                        buffer=in_buf,
                        handoff_mode="smem" if in_tile_fused else "auto",
                    )
                )
                edge_idx += 1

        for src_id, dst_id, bname in dag.explicit_edges:
            ekey = (src_id, dst_id, bname)
            if ekey not in edge_keys:
                edge_keys.add(ekey)
                edges.append(
                    MegaEdge(
                        edge_id=f"e_exp_{edge_idx}_{src_id}_{dst_id}",
                        src_node=src_id,
                        dst_node=dst_id,
                        kind="tile_dep",
                        buffer=bname,
                    )
                )
                edge_idx += 1

        mg = MegaGraph(
            name=f"{self.name}_{direction}",
            buffers=buffers,
            nodes=nodes,
            edges=edges,
            dim_args=self.inferred_dim_args(),
            metadata={
                "gbean_version": 3,
                "capsule_name": self.name,
                "direction": direction,
                "io_sig_hash": self.io_sig.fingerprint(),
                "state_sig_params": [sp.name for sp in self.state_sig],
                "mut_state_slots": [ms.name for ms in self.mut_state],
            },
        )
        mg.validate()
        return mg

    def plan_arenas(
        self,
        dims: Dict[str, int],
        *,
        direction: Literal["fwd", "bwd"] = "fwd",
    ) -> CapsuleArenaPlan:
        """Compute 256B-aligned persistent `mut_state` arena layout strictly disjoint from
        the transient per-call hybrid scratch arena."""
        pers_offsets: Dict[str, int] = {}
        pers_sizes: Dict[str, int] = {}
        cursor = 0
        for slot in self.mut_state:
            align = max(PERSISTENT_ARENA_ALIGNMENT_BYTES, int(slot.alignment_bytes))
            off = _align_up(cursor, align)
            sz = _align_up(slot.num_bytes(dims), align)
            pers_offsets[slot.name] = off
            pers_sizes[slot.name] = sz
            cursor = off + sz
        pers_total = _align_up(cursor, PERSISTENT_ARENA_ALIGNMENT_BYTES) if cursor > 0 else 0

        mg = self.to_mega_graph(direction=direction, dims=dims)
        hplan = plan_mega_hybrid_graph(mg, dims)
        scratch_base = pers_total
        scratch_bytes = _align_up(int(hplan.total_arena_bytes), HYBRID_ARENA_ALIGNMENT_BYTES) if hplan.total_arena_bytes > 0 else 0
        return CapsuleArenaPlan(
            direction=direction,
            persistent_offsets=pers_offsets,
            persistent_sizes=pers_sizes,
            persistent_total_bytes=pers_total,
            scratch_base_offset=scratch_base,
            scratch_total_bytes=scratch_bytes,
            total_combined_bytes=scratch_base + scratch_bytes,
            hybrid_plan=hplan,
        )

    def prepare(
        self,
        B: Any,
        A_cal: Optional[Any] = None,
        *,
        dims: Optional[Dict[str, int]] = None,
        calib_steps: int = 30,
        calib_lr: float = 5e-2,
        fwd_fn: Optional[Callable[[Any, Dict[str, Any]], Any]] = None,
        custom_inits: Optional[Dict[str, Callable[[Any, Dict[str, int]], Any]]] = None,
    ) -> "PreparedCapsuleState":
        """Host-side PyTorch `prepare(B, A_cal=None)` hook strictly OUTSIDE the Lean TCB."""
        return prepare_capsule_state(
            self,
            B,
            A_cal=A_cal,
            dims=dims,
            calib_steps=calib_steps,
            calib_lr=calib_lr,
            fwd_fn=fwd_fn,
            custom_inits=custom_inits,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 3,
            "name": self.name,
            "io_sig": self.io_sig.to_dict(),
            "state_sig": [sp.to_dict() for sp in self.state_sig],
            "mut_state": [ms.to_dict() for ms in self.mut_state],
            "fwd_dag": self.fwd_dag.to_dict(),
            "bwd_dag": self.bwd_dag.to_dict() if self.bwd_dag is not None else None,
            "dim_args": list(self.dim_args),
            "assumptions": [{"dim": a.dim, "op": a.op, "value": int(a.value)} for a in self.assumptions],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GBeanV3Capsule":
        if int(d.get("version", 0)) != 3:
            raise BeanCompileError(f"Expected .gbean v3 payload, got version={d.get('version')!r}")
        return cls(
            name=str(d["name"]),
            io_sig=CapsuleIOSig.from_dict(d["io_sig"]),
            state_sig=tuple(CapsuleStateParam.from_dict(sp) for sp in d.get("state_sig", ())),
            mut_state=tuple(PersistentStateSlot.from_dict(ms) for ms in d.get("mut_state", ())),
            fwd_dag=CapsuleDagSpec.from_dict(d["fwd_dag"]),
            bwd_dag=CapsuleDagSpec.from_dict(d["bwd_dag"]) if d.get("bwd_dag") is not None else None,
            dim_args=tuple(str(x) for x in d.get("dim_args", ())),
            assumptions=tuple(
                AssumeClause(str(a["dim"]), str(a["op"]), int(a["value"]))
                for a in d.get("assumptions", ())
            ),
            metadata=dict(d.get("metadata", {})),
            version=3,
        )


# ============================================================================
# 3. Textual `.gbean v3` Format Serializer & Parser
# ============================================================================

def format_gbean_v3(capsule: GBeanV3Capsule) -> str:
    """Serialize a `.gbean v3` Operator Capsule into a canonical textual `.gbean` file."""
    io_in = ", ".join(f"{p.name}:{p.dtype}[{','.join(p.shape)}]" for p in capsule.io_sig.inputs)
    io_out = ", ".join(f"{p.name}:{p.dtype}[{','.join(p.shape)}]" for p in capsule.io_sig.outputs)
    st_s = ", ".join(f"{p.name}:{p.dtype}[{','.join(p.shape)}]" for p in capsule.state_sig)
    mut_s = ", ".join(f"{m.name}:{m.dtype}[{','.join(m.shape)}]" for m in capsule.mut_state)
    payload = json.dumps(capsule.to_dict(), indent=2, sort_keys=True)
    lines = [
        "version 3",
        f"capsule {capsule.name}",
        f"io_sig ({io_in}) -> ({io_out})",
        f"state_sig ({st_s})",
    ]
    if mut_s:
        lines.append(f"mut_state ({mut_s})")
    lines.append("capsule_json <<EOF")
    lines.append(payload)
    lines.append("EOF")
    return "\n".join(lines) + "\n"


def parse_gbean_v3_text(text: str) -> GBeanV3Capsule:
    """Parse a textual `version 3` `.gbean` Operator Capsule."""
    lines = text.splitlines()
    if not lines or not any(ln.strip() == "version 3" for ln in lines[:5]):
        raise BeanCompileError("Not a .gbean v3 file (missing `version 3` header)")
    start_idx = -1
    end_idx = -1
    for i, ln in enumerate(lines):
        if ln.strip() == "capsule_json <<EOF":
            start_idx = i + 1
            break
    if start_idx < 0:
        raise BeanCompileError("Malformed .gbean v3 file: missing `capsule_json <<EOF` block")
    for j in range(start_idx, len(lines)):
        if lines[j].strip() == "EOF":
            end_idx = j
            break
    if end_idx < 0:
        raise BeanCompileError("Malformed .gbean v3 file: missing closing `EOF`")
    payload_str = "\n".join(lines[start_idx:end_idx])
    try:
        data = json.loads(payload_str)
    except json.JSONDecodeError as exc:
        raise BeanCompileError(f"Invalid JSON in .gbean v3 capsule: {exc}") from exc
    return GBeanV3Capsule.from_dict(data)


def parse_gbean_v3_file(path: Union[str, Path]) -> GBeanV3Capsule:
    return parse_gbean_v3_text(Path(path).read_text(encoding="utf-8"))


# ============================================================================
# 4. Evolutionary Mutation Operators (Immutable `io_sig`, Evolvable `state_sig`/DAG/Schedule)
# ============================================================================

def _propagate_buffer_dtype_in_dag(
    dag: CapsuleDagSpec,
    buf_name: str,
    new_dtype: str,
    io_names: set[str],
) -> CapsuleDagSpec:
    """Propagate `buf_name -> new_dtype` across all `gbean_v2` leaf `Param`s, `extern_desc['dtype']`,
    and any coupled non-`io_sig` intermediate outputs in `dag` so `to_mega_graph()` stays type-valid."""
    from bean_gbean import GBeanFile

    # BFS queue of (buffer_name, dtype) updates for non-io_sig intermediates coupled through externs
    pending: List[Tuple[str, str]] = [(buf_name, new_dtype)]
    updated_bufs: Dict[str, str] = {buf_name: new_dtype}

    stages = list(dag.stages)
    intermediates = list(dag.intermediates)
    inter_map = {b.name: i for i, b in enumerate(intermediates)}

    while pending:
        cur_buf, cur_dt = pending.pop(0)
        if cur_buf in inter_map:
            ii = inter_map[cur_buf]
            if intermediates[ii].dtype != cur_dt:
                intermediates[ii] = replace(intermediates[ii], dtype=cur_dt)

        for si, st in enumerate(stages):
            reads_buf = [k for k, v in st.inputs.items() if v == cur_buf]
            writes_buf = [k for k, v in st.outputs.items() if v == cur_buf]
            if not reads_buf and not writes_buf:
                continue

            if st.kind == "gbean_v2" and st.gbean_v2 is not None:
                gb = st.gbean_v2
                new_ins = [
                    Param(p.name, cur_dt, list(p.shape), is_output=False) if p.name in reads_buf else p
                    for p in gb.inputs
                ]
                new_outs = [
                    Param(p.name, cur_dt, list(p.shape), is_output=True) if p.name in writes_buf else p
                    for p in gb.outputs
                ]
                new_gb = replace(gb, inputs=new_ins, outputs=new_outs)
                # Ensure total decoding succeeds and re-sync control metadata
                new_prog = new_gb.program
                new_ctrl = (
                    extract_tile_control_from_program(new_prog, st.effective_smem_bytes())
                    if st.control != tile_control_noop()
                    else st.control
                )
                stages[si] = replace(st, gbean_v2=new_gb, control=new_ctrl)
            elif st.kind == "extern":
                ndesc = dict(st.extern_desc)
                ndesc["dtype"] = cur_dt
                stages[si] = replace(st, extern_desc=ndesc)
                # If extern writes a non-io_sig intermediate buffer, keep its dtype consistent too
                for out_b in st.outputs.values():
                    if out_b not in io_names and out_b in inter_map and updated_bufs.get(out_b) != cur_dt:
                        updated_bufs[out_b] = cur_dt
                        pending.append((out_b, cur_dt))

    return replace(dag, stages=tuple(stages), intermediates=tuple(intermediates))


def _compatible_dtypes_for_state_param(capsule: GBeanV3Capsule, sp_name: str, cur_dtype: str) -> List[str]:
    """Compute candidate dtypes compatible with every stage bound to `sp_name` across `fwd_dag`/`bwd_dag`."""
    dags = [capsule.fwd_dag] + ([capsule.bwd_dag] if capsule.bwd_dag is not None else [])
    allowed: Optional[set[str]] = None
    default_pool = ("f32", "bf16", "f16", "f8e4m3", "u32")

    for dag in dags:
        for st in dag.stages:
            bound_in = [k for k, v in st.inputs.items() if v == sp_name]
            if not bound_in:
                continue
            if st.kind == "extern":
                if st.extern_kind == "cublaslt_gemm":
                    st_set = {"f32", "bf16", "f16", "f8e4m3"}
                elif st.extern_kind == "cusparselt_matmul":
                    st_set = {"bf16", "f16", "f8e4m3", "i8"}
                else:
                    st_set = {"f32", "bf16", "f16"}
                allowed = st_set if allowed is None else (allowed & st_set)
            elif st.kind == "gbean_v2" and st.gbean_v2 is not None:
                # Check if leaf program uses this param in a float-only contraction or bitop
                prog_txt = format_gbean_file(st.gbean_v2)
                if cur_dtype == "u32" and ("bfe_u32" in prog_txt or "popc_u32" in prog_txt):
                    st_set = {"u32", "i32"}
                else:
                    st_set = {"f32", "bf16", "f16", "f8e4m3", "u32"}
                allowed = st_set if allowed is None else (allowed & st_set)

    cand_order = [d for d in ("f32", "bf16", "f16", "f8e4m3", "i8", "u32", "i32") if (allowed is None and d in default_pool) or (allowed is not None and d in allowed)]
    return [d for d in cand_order if d != cur_dtype]


def mutate_v3_capsule(
    capsule: GBeanV3Capsule,
    *,
    rng: Optional[random.Random] = None,
    hw: Optional[HardwareSpec] = None,
    mutation_kind: Optional[
        Literal["mutate_leaf_gene", "mutate_schedule", "mutate_state_dtype", "add_state_aux", "mutate_while_fuel"]
    ] = None,
) -> GBeanV3Capsule:
    """Apply a semantics-safe structural or evolutionary mutation to a `.gbean v3` capsule.

    Guarantees `capsule.io_sig` is preserved identically (external `A -> C` ABI never drifts)
    while `state_sig`, leaf `.gbean v2` genes, physical `ScheduleIR`, and fuel bounds evolve freely,
    and every mutated capsule lowers cleanly through `to_mega_graph()`.
    """
    r = rng if rng is not None else random.Random(0)
    eff_hw = hw if hw is not None else discover_hardware_spec("sm_86")
    kinds = ["mutate_leaf_gene", "mutate_schedule", "mutate_state_dtype", "add_state_aux", "mutate_while_fuel"]
    chosen = mutation_kind or r.choice(kinds)

    if chosen == "mutate_leaf_gene":
        new_stages = list(capsule.fwd_dag.stages)
        v2_idxs = [i for i, st in enumerate(new_stages) if st.kind == "gbean_v2" and st.gbean_v2 is not None]
        if v2_idxs:
            ti = r.choice(v2_idxs)
            st = new_stages[ti]
            assert st.gbean_v2 is not None and st.gbean_v2.isa_dict is not None
            orig_prog = st.gbean_v2.program
            best_gb = st.gbean_v2
            # Retry up to 8 draws to prefer phenotypic AST changes over neutral v2 introns
            cur_genes = list(st.gbean_v2.genes)
            cur_dict = st.gbean_v2.isa_dict
            cur_fc = list(st.gbean_v2.const_pool or [])
            for _attempt in range(8):
                mut_g, mut_d, mut_fc = mutate_v2_genome(cur_genes, cur_dict, cur_fc, r)
                cand_gb = replace(
                    st.gbean_v2,
                    genes=mut_g,
                    isa_dict=mut_d,
                    const_pool=mut_fc,
                )
                best_gb = cand_gb
                cur_genes, cur_dict, cur_fc = mut_g, mut_d, mut_fc
                if cand_gb.program != orig_prog:
                    break
            new_ctrl = extract_tile_control_from_program(best_gb.program, st.effective_smem_bytes())
            new_stages[ti] = replace(st, gbean_v2=best_gb, control=new_ctrl)
        return replace(capsule, fwd_dag=replace(capsule.fwd_dag, stages=tuple(new_stages)))

    if chosen == "mutate_schedule":
        new_stages = list(capsule.fwd_dag.stages)
        v2_idxs = [i for i, st in enumerate(new_stages) if st.kind == "gbean_v2"]
        if v2_idxs:
            ti = r.choice(v2_idxs)
            st = new_stages[ti]
            fam = st.schedule_ir.workload_family if st.schedule_ir is not None else "gemm"
            pool = enumerate_physically_legal_schedules(eff_hw, fam, max_results=64)
            if pool:
                new_stages[ti] = replace(st, schedule_ir=r.choice(pool))
        return replace(capsule, fwd_dag=replace(capsule.fwd_dag, stages=tuple(new_stages)))

    if chosen == "mutate_state_dtype" and capsule.state_sig:
        io_names = {p.name for p in capsule.io_sig.inputs} | {p.name for p in capsule.io_sig.outputs}
        if capsule.bwd_dag is not None:
            io_names |= {p.name for p in capsule.bwd_dag.extra_io_inputs} | {p.name for p in capsule.bwd_dag.extra_io_outputs}
        indices = list(range(len(capsule.state_sig)))
        r.shuffle(indices)
        for idx in indices:
            cur = capsule.state_sig[idx]
            alt_dtypes = _compatible_dtypes_for_state_param(capsule, cur.name, cur.dtype)
            r.shuffle(alt_dtypes)
            for new_dt in alt_dtypes:
                new_st = list(capsule.state_sig)
                new_st[idx] = replace(cur, dtype=new_dt)
                new_fwd = _propagate_buffer_dtype_in_dag(capsule.fwd_dag, cur.name, new_dt, io_names)
                new_bwd = (
                    _propagate_buffer_dtype_in_dag(capsule.bwd_dag, cur.name, new_dt, io_names)
                    if capsule.bwd_dag is not None
                    else None
                )
                cand_cap = replace(capsule, state_sig=tuple(new_st), fwd_dag=new_fwd, bwd_dag=new_bwd)
                try:
                    # Verify every mutated capsule lowers cleanly through MegaGraph validation
                    cand_cap.to_mega_graph("fwd")
                    if cand_cap.bwd_dag is not None:
                        cand_cap.to_mega_graph("bwd")
                    return cand_cap
                except Exception:
                    continue
        return capsule

    if chosen == "add_state_aux":
        existing = {p.name for p in capsule.state_sig}
        idx = 0
        while f"aux_meta_{idx}" in existing:
            idx += 1
        d0 = capsule.inferred_dim_args()[0] if capsule.inferred_dim_args() else "N"
        aux = CapsuleStateParam(
            name=f"aux_meta_{idx}",
            dtype=r.choice(["f32", "bf16", "u32"]),
            shape=(d0,),
            init_kind="scale_ones",
        )
        return replace(capsule, state_sig=capsule.state_sig + (aux,))

    if chosen == "mutate_while_fuel":
        new_stages = list(capsule.fwd_dag.stages)
        ti = r.randrange(len(new_stages))
        st = new_stages[ti]
        new_iters = r.choice([1, 2, 4, 8, 16])
        ast_min_steps = 1
        ast_min_smem = st.effective_smem_bytes()
        if st.kind == "gbean_v2" and st.gbean_v2 is not None:
            ast_c = extract_tile_control_from_program(st.gbean_v2.program, ast_min_smem)
            ast_min_steps = tile_control_step_bound(ast_c)
            ast_min_smem = max(ast_min_smem, tile_control_peak_smem_bound(ast_c))
        eff_iters = max(new_iters, ast_min_steps)
        new_ctrl = tile_control_while(eff_iters, 0, tile_control_smem(ast_min_smem))
        new_stages[ti] = replace(st, control=new_ctrl)
        return replace(capsule, fwd_dag=replace(capsule.fwd_dag, stages=tuple(new_stages)))

    return capsule


# ============================================================================
# 5. Lean 4 Formal Capsule Verification (`Bean.Verified.GBeanV3.checkCapsuleSafe_sound`)
# ============================================================================

@dataclass(frozen=True)
class GBeanV3VerifyReport:
    passed: bool
    lean_verified: bool
    cert_tier: str
    lean_elapsed_s: Optional[float]
    persistent_bytes: int
    scratch_bytes: int
    fwd_stages_checked: int
    bwd_stages_checked: int
    extern_nodes_assumed_abi: Tuple[str, ...]
    prepare_outside_tcb: bool = True
    hybrid_arena_verified: bool = False
    leaves_strict_v1_verified: bool = False
    errors: Tuple[str, ...] = ()


def _layout_to_lean(ly: CuteLayoutSpec) -> str:
    modes = "[" + ", ".join(f"({int(sh)}, {int(st)})" for sh, st in zip(ly.shape, ly.stride)) + "]"
    return f"({{ modes := {modes} }}, {int(ly.buf_len)})"


def _topo_order_capsule_stages(
    dag: CapsuleDagSpec,
) -> Tuple[List[CapsuleStage], List[Tuple[int, int]], bool]:
    """Deterministic Kahn topological sort over `dag.stages`.

    If acyclic (even when stages are declared out of order!), returns stages in topological
    order `0..numStages-1` with strictly forward edges `(u < v)`.
    If a true dependency cycle exists, preserves declaration order with backward edges so
    both Python and Lean `checkDagAcyclic` reject it fail-closed.
    """
    n = len(dag.stages)
    idx_of = {st.stage_id: i for i, st in enumerate(dag.stages)}
    prod_of: Dict[str, int] = {}
    for i, st in enumerate(dag.stages):
        for ob in st.outputs.values():
            prod_of[ob] = i

    raw_edges: set[Tuple[int, int]] = set()
    for i, st in enumerate(dag.stages):
        for ib in st.inputs.values():
            if ib in prod_of and prod_of[ib] != i:
                raw_edges.add((prod_of[ib], i))
    for src_id, dst_id, _ in dag.explicit_edges:
        if src_id in idx_of and dst_id in idx_of and src_id != dst_id:
            raw_edges.add((idx_of[src_id], idx_of[dst_id]))

    adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    indeg: Dict[int, int] = {i: 0 for i in range(n)}
    for u, v in sorted(raw_edges):
        adj[u].append(v)
        indeg[v] += 1

    ready = sorted(i for i in range(n) if indeg[i] == 0)
    topo_old: List[int] = []
    while ready:
        cur = ready.pop(0)
        topo_old.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort()

    if len(topo_old) != n:
        # True dependency cycle -> preserve original indices & backward edges so Lean rejects it
        return list(dag.stages), sorted(raw_edges), False

    new_idx_of = {old_i: new_i for new_i, old_i in enumerate(topo_old)}
    ordered_stages = [dag.stages[old_i] for old_i in topo_old]
    remapped_edges = sorted((new_idx_of[u], new_idx_of[v]) for (u, v) in raw_edges)
    return ordered_stages, remapped_edges, True


def _dag_to_lean(
    dag: CapsuleDagSpec,
    hw: HardwareSpec,
    dims: Dict[str, int],
) -> Tuple[str, List[str]]:
    ordered_stages, edges_list, is_acyclic = _topo_order_capsule_stages(dag)
    errs: List[str] = []
    if not is_acyclic:
        errs.append(f"Capsule DAG {dag.name!r} contains a dependency cycle")

    stage_strs: List[str] = []
    for i, st in enumerate(ordered_stages):
        is_ext = (st.kind == "extern")
        smem_b = st.effective_smem_bytes(dims)
        regs = int(st.regs_per_thread_est)
        if st.schedule_ir is not None:
            thr = int(st.schedule_ir.warp.threads_per_cta)
            uses_tc = st.schedule_ir.instruction.mma_mode in ("tc_mma", "wgmma", "mfma")
            uses_async = bool(st.schedule_ir.pipeline.cp_async)
            rep = check_schedule_ir_legality(st.schedule_ir, hw, problem_dims=dims, allow_optin_smem=True)
            if not rep.legal:
                errs.append(f"Stage {st.stage_id!r} ScheduleIR illegal on {hw.arch}: {[v.code for v in rep.violations]}")
        else:
            thr = int(hw.wave_size) * 4
            uses_tc = False
            uses_async = False

        # Auto-extract TileControlNode from leaf AST and reject any explicit under-reporting!
        eff_ctrl = st.control
        if st.kind == "gbean_v2" and st.gbean_v2 is not None:
            ast_ctrl = extract_tile_control_from_program(st.gbean_v2.program, smem_b)
            if st.control == tile_control_noop():
                eff_ctrl = ast_ctrl
            else:
                exp_steps = tile_control_step_bound(st.control)
                ast_steps = tile_control_step_bound(ast_ctrl)
                exp_smem = tile_control_peak_smem_bound(st.control)
                ast_smem = tile_control_peak_smem_bound(ast_ctrl)
                if exp_steps < ast_steps:
                    errs.append(
                        f"Stage {st.stage_id!r} explicit TileControlNode step bound ({exp_steps}) "
                        f"under-reports leaf AST while_tile/control fuel bound ({ast_steps})"
                    )
                if exp_smem < ast_smem:
                    errs.append(
                        f"Stage {st.stage_id!r} explicit TileControlNode peak SMEM ({exp_smem} B) "
                        f"under-reports leaf AST SMEM bound ({ast_smem} B)"
                    )

        lays_s = "[" + ", ".join(_layout_to_lean(ly) for ly in st.cute_layouts) + "]"
        ctrl_s = eff_ctrl.to_lean()
        stage_strs.append(
            "{ "
            f"stageId := {i}, "
            f"isExtern := {'true' if is_ext else 'false'}, "
            f"smemBytes := {smem_b}, "
            f"regsPerThread := {regs}, "
            f"threadsPerCta := {thr}, "
            f"usesTcMma := {'true' if uses_tc else 'false'}, "
            f"usesCpAsync := {'true' if uses_async else 'false'}, "
            f"control := {ctrl_s}, "
            f"layouts := {lays_s}"
            " }"
        )
    edges_s = "[" + ", ".join(f"({u}, {v})" for u, v in edges_list) + "]"
    dag_s = f"{{ numStages := {len(ordered_stages)}, stages := [{', '.join(stage_strs)}], edges := {edges_s} }}"
    return dag_s, errs


def export_lean_gbean_v3_certificate(
    capsule: GBeanV3Capsule,
    dims: Dict[str, int],
    hw: HardwareSpec,
    *,
    theorem_name: Optional[str] = None,
) -> Tuple[str, CapsuleArenaPlan, List[str]]:
    """Generate a standalone Lean 4 certificate checked via `by decide` and
    `Bean.Verified.GBeanV3.checkCapsuleSafe_sound`."""
    arena_plan = capsule.plan_arenas(dims, direction="fwd")
    fwd_s, errs = _dag_to_lean(capsule.fwd_dag, hw, dims)
    bwd_s = "none"
    if capsule.bwd_dag is not None:
        bwd_dag_s, bwd_errs = _dag_to_lean(capsule.bwd_dag, hw, dims)
        errs.extend(bwd_errs)
        bwd_s = f"(some {bwd_dag_s})"

    mut_strs = [
        f"{{ offset := {arena_plan.persistent_offsets[m.name]}, sizeBytes := {arena_plan.persistent_sizes[m.name]} }}"
        for m in capsule.mut_state
    ]
    hw_s = (
        "{ "
        f"maxThreadsPerCta := {int(hw.max_threads_per_cta)}, "
        f"maxSmemBytes := {int(hw.max_smem_per_block_optin)}, "
        f"maxRegsPerThread := {int(hw.max_regs_per_thread)}, "
        f"warpSize := {int(hw.wave_size)}, "
        f"supportsTcMma := {'true' if hw.supports_tc_mma else 'false'}, "
        f"supportsCpAsync := {'true' if hw.supports_cp_async else 'false'}"
        " }"
    )
    cap_s = (
        "{ "
        f"ioCount := {len(capsule.io_sig.inputs) + len(capsule.io_sig.outputs)}, "
        f"stateCount := {len(capsule.state_sig)}, "
        f"scratchBase := {arena_plan.scratch_base_offset}, "
        f"scratchBytes := {arena_plan.scratch_total_bytes}, "
        f"mutSlots := [{', '.join(mut_strs)}], "
        f"fwdDag := {fwd_s}, "
        f"bwdDag := {bwd_s}"
        " }"
    )
    raw_name = theorem_name or f"capsule_{capsule.name}"
    safe_ns = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw_name)
    lean_src = (
        "import Bean.Verified.GBeanV3\n\n"
        "open Bean.Verified.GBeanV3\n\n"
        f"namespace Bean.CertV3.{safe_ns}\n\n"
        f"def hw : CapsuleHWCap := {hw_s}\n"
        f"def cap : CapsuleSpec := {cap_s}\n\n"
        f"theorem {safe_ns}_cert :\n"
        "    checkCapsuleSafe hw cap = true := by\n"
        "  decide\n\n"
        f"theorem {safe_ns}_sound : CapsuleSafeProp hw cap :=\n"
        f"  checkCapsuleSafe_sound hw cap {safe_ns}_cert\n\n"
        f"end Bean.CertV3.{safe_ns}\n"
    )
    return lean_src, arena_plan, errs


def verify_gbean_v3_strict(
    capsule: GBeanV3Capsule,
    dims: Dict[str, int],
    *,
    hw: Optional[HardwareSpec] = None,
    verify_lean: bool = True,
    verify_hybrid_plan: bool = True,
    verify_leaves_strict_v1: bool = False,
) -> GBeanV3VerifyReport:
    """Verify `.gbean v3` capsule runtime memory, `mut_state` 256B disjointness,
    `CuTeLayout` bounds, `while_tile`/`if_tile` termination & SMEM safety, DAG acyclicity,
    physical `ScheduleIR` legality in Lean 4 (`Bean.Verified.GBeanV3`), AND unified 256B
    hybrid arena / optional leaf `TargetValidator` `strict_v1` chaining."""
    from bean_cert_opt import verify_lean_source
    from bean_mega_emit import emit_mega_hybrid_cuda
    from bean_mega_verify import verify_mega_hybrid_strict
    from bean_sched import MegaEnvelope

    eff_hw = hw if hw is not None else discover_hardware_spec("sm_86")
    externs = tuple(
        st.stage_id
        for dag in ([capsule.fwd_dag] + ([capsule.bwd_dag] if capsule.bwd_dag is not None else []))
        for st in dag.stages
        if st.kind == "extern"
    )

    try:
        lean_src, arena_plan, errs = export_lean_gbean_v3_certificate(capsule, dims, eff_hw)
    except Exception as exc:
        return GBeanV3VerifyReport(
            passed=False,
            lean_verified=False,
            cert_tier="gbean_v3_lean_failed",
            lean_elapsed_s=None,
            persistent_bytes=0,
            scratch_bytes=0,
            fwd_stages_checked=len(capsule.fwd_dag.stages),
            bwd_stages_checked=len(capsule.bwd_dag.stages) if capsule.bwd_dag is not None else 0,
            extern_nodes_assumed_abi=externs,
            errors=(str(exc),),
        )

    lean_ok = False
    lean_dt: Optional[float] = None
    if verify_lean and not errs:
        lv = verify_lean_source(lean_src)
        lean_ok = bool(lv.ok)
        lean_dt = lv.elapsed_s
        if not lv.ok:
            errs.append(f"Lean Bean.Verified.GBeanV3.checkCapsuleSafe failed: {lv.stderr or lv.stdout}")

    hybrid_ok = False
    leaves_ok = False
    if verify_hybrid_plan and not errs:
        env = MegaEnvelope.for_arch(eff_hw.arch if eff_hw.arch.startswith("sm_") else "sm_86")
        dirs_to_check: List[Literal["fwd", "bwd"]] = ["fwd"] + (["bwd"] if capsule.bwd_dag is not None else [])
        all_h_ok = True
        all_leaves_ok = bool(verify_leaves_strict_v1)
        for dname in dirs_to_check:
            try:
                mg = capsule.to_mega_graph(direction=dname, dims=dims)
                hp = plan_mega_hybrid_graph(mg, dims, envelope=env)
                he = emit_mega_hybrid_cuda(mg, dims, envelope=env, plan=hp)
                hv = verify_mega_hybrid_strict(
                    mg,
                    he,
                    dims,
                    envelope=env,
                    verify_tiles_strict_v1=verify_leaves_strict_v1,
                    run_ptxas=False,
                )
                if not hv.passed:
                    all_h_ok = False
                    errs.extend(f"[{dname} hybrid] {e}" for e in hv.errors)
                if verify_leaves_strict_v1 and not hv.tile_strict_v1_passed:
                    all_leaves_ok = False
            except Exception as exc:
                all_h_ok = False
                all_leaves_ok = False
                errs.append(f"[{dname} hybrid] {exc}")
        hybrid_ok = all_h_ok
        leaves_ok = all_h_ok and all_leaves_ok

    passed = (len(errs) == 0) and (lean_ok if verify_lean else True) and (hybrid_ok if verify_hybrid_plan else True)
    ext_suffix = "+extern_assumed_abi" if externs else ""
    if passed and lean_ok and leaves_ok:
        tier = f"gbean_v3_full_strict_v1{ext_suffix}"
    elif passed and lean_ok:
        tier = f"gbean_v3_envelope_lean_v1{ext_suffix}"
    else:
        tier = "gbean_v3_static_only"

    return GBeanV3VerifyReport(
        passed=passed,
        lean_verified=lean_ok,
        cert_tier=tier,
        lean_elapsed_s=lean_dt,
        persistent_bytes=arena_plan.persistent_total_bytes,
        scratch_bytes=arena_plan.scratch_total_bytes,
        fwd_stages_checked=len(capsule.fwd_dag.stages),
        bwd_stages_checked=len(capsule.bwd_dag.stages) if capsule.bwd_dag is not None else 0,
        extern_nodes_assumed_abi=externs,
        prepare_outside_tcb=True,
        hybrid_arena_verified=hybrid_ok,
        leaves_strict_v1_verified=leaves_ok,
        errors=tuple(errs),
    )


# ============================================================================
# 6. Host `prepare(B, A_cal=None)` Outside Lean TCB (Lazy PyTorch Import!)
# ============================================================================

@dataclass
class PreparedCapsuleState:
    """Host-prepared `state_sig` tensors and persistent `mut_state` buffers (OUTSIDE Lean TCB)."""

    capsule_name: str
    state_tensors: Dict[str, Any]
    mut_state_tensors: Dict[str, Any]
    calibration_loss_before: Optional[float] = None
    calibration_loss_after: Optional[float] = None
    calib_steps_run: int = 0
    outside_lean_tcb: bool = True


def _torch_dtype_for_capsule(dtype: str, torch: Any) -> Any:
    return {
        "f32": torch.float32,
        "f16": torch.float16,
        "bf16": torch.bfloat16,
        "i32": torch.int32,
        "u32": torch.int32,  # bit-pattern carrier compatible with all PyTorch ops/kernels
        "i8": torch.int8,
        "u8": torch.uint8,
        "f8e4m3": getattr(torch, "float8_e4m3fn", torch.uint8),
        "f8e5m2": getattr(torch, "float8_e5m2", torch.uint8),
        "i4x2": torch.uint8,
        "f4e2m1x2": torch.uint8,
    }.get(dtype, torch.float32)


def _ste_round(x: Any) -> Any:
    """Straight-through estimator for discrete rounding during host calibration."""
    return x + (x.round() - x).detach()


def _ste_quantize(x: Any, bits: int = 4) -> Tuple[Any, Any]:
    qmax = float((1 << (bits - 1)) - 1)
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
    q = _ste_round((x / scale).clamp(-qmax, qmax))
    return q * scale, scale


def _ste_nm_mask(w: Any, n_keep: int = 2, m_group: int = 4) -> Any:
    """Straight-through N:M structured sparsity projection (e.g. 2:4 for cuSPARSELt)."""
    orig_shape = w.shape
    last = orig_shape[-1]
    if last % m_group != 0:
        return w
    w_g = w.reshape(*orig_shape[:-1], last // m_group, m_group)
    _, topk_idx = w_g.detach().abs().topk(n_keep, dim=-1)
    mask = w_g.new_zeros(w_g.shape)
    mask.scatter_(-1, topk_idx, 1.0)
    w_pruned = (w_g * mask).reshape(orig_shape)
    return w + (w_pruned - w).detach()


def _build_differentiable_fwd_runner(capsule: GBeanV3Capsule, torch: Any) -> Callable[[Any, Dict[str, Any]], Any]:
    """Compile a differentiable PyTorch runner for `capsule.fwd_dag` (used by host `prepare` calibration)."""
    from bean_emit_pytorch import emit_pytorch
    from bean_typecheck import typecheck_program

    leaf_fns: Dict[str, Callable[..., Any]] = {}
    for st in capsule.fwd_dag.stages:
        if st.kind == "gbean_v2" and st.gbean_v2 is not None:
            tp = typecheck_program(st.gbean_v2.program)
            py_src = emit_pytorch(tp, fn_name=f"_leaf_{st.stage_id}")
            ns: Dict[str, Any] = {"torch": torch}
            exec(py_src, ns)  # Local host-only PyTorch lowering for calibration (outside Lean TCB)
            leaf_fns[st.stage_id] = ns[f"_leaf_{st.stage_id}"]

    first_io_in = capsule.io_sig.inputs[0].name
    first_io_out = capsule.io_sig.outputs[0].name

    def _run_fwd(A_in: Any, state_map: Dict[str, Any]) -> Any:
        env: Dict[str, Any] = {first_io_in: A_in}
        env.update(state_map)
        for st in capsule.fwd_dag.stages:
            if st.kind == "gbean_v2":
                assert st.gbean_v2 is not None
                prog = st.gbean_v2.program
                args = [env[st.inputs[p.name]] for p in prog.inputs]
                res = leaf_fns[st.stage_id](*args)
                out_names = [st.outputs[p.name] for p in prog.outputs]
                if len(out_names) == 1:
                    env[out_names[0]] = res
                else:
                    for on, rv in zip(out_names, res):
                        env[on] = rv
            else:
                # Differentiable surrogate for vendor extern nodes (cuBLASLt / cuSPARSELt GEMM)
                in_vals = [env[bn] for bn in st.inputs.values()]
                out_name = next(iter(st.outputs.values()))
                if st.extern_kind in ("cublaslt_gemm", "cusparselt_matmul") and len(in_vals) >= 2:
                    a_t, b_t = in_vals[0].float(), in_vals[1].float()
                    if st.extern_kind == "cusparselt_matmul":
                        b_t = _ste_nm_mask(b_t, 2, 4)
                    trans_b = str(st.extern_desc.get("transB", "T")).upper() in ("T", "TRANS", "1", "TRUE")
                    if trans_b and b_t.ndim == 2 and a_t.shape[-1] == b_t.shape[-1]:
                        env[out_name] = torch.matmul(a_t, b_t.transpose(-1, -2))
                    else:
                        env[out_name] = torch.matmul(a_t, b_t)
                else:
                    env[out_name] = in_vals[0]
        return env[first_io_out]

    return _run_fwd


def prepare_capsule_state(
    capsule: GBeanV3Capsule,
    B: Any,
    A_cal: Optional[Any] = None,
    *,
    dims: Optional[Dict[str, int]] = None,
    calib_steps: int = 30,
    calib_lr: float = 5e-2,
    fwd_fn: Optional[Callable[[Any, Dict[str, Any]], Any]] = None,
    custom_inits: Optional[Dict[str, Callable[[Any, Dict[str, int]], Any]]] = None,
) -> PreparedCapsuleState:
    """Host-side PyTorch `prepare(B, A_cal=None)` strictly OUTSIDE the Lean TCB.

    Combines:
      1. Primitive tensor initialization for every `state_sig` tensor (arbitrary count,
         shapes, and mixed dtypes including `u32` bit-packed codes + `f32`/`bf16` scales)
         plus zero-initialized persistent `mut_state` buffers.
      2. Generic gradient calibration when `A_cal` is supplied:
            `argmin_P ||fwd_dag(A_cal, P) - A_cal @ B^T||_2^2`
         using Adam + Straight-Through Estimators (STE) / continuous relaxations.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Host `prepare(B, A_cal=None)` requires PyTorch: install via `pip install 'bean-lang[torch]'`"
        ) from exc

    B_t = B if isinstance(B, torch.Tensor) else torch.as_tensor(B, dtype=torch.float32)
    B_f = B_t.detach().float()
    dev = B_f.device
    eff_dims = dict(dims or {})
    if B_f.ndim == 2:
        eff_dims.setdefault("N", int(B_f.shape[0]))
        eff_dims.setdefault("K", int(B_f.shape[1]))
    if A_cal is not None:
        A_t_probe = A_cal if isinstance(A_cal, torch.Tensor) else torch.as_tensor(A_cal, dtype=torch.float32, device=dev)
        if A_t_probe.ndim >= 2:
            eff_dims.setdefault("M", int(A_t_probe.shape[0]))
            eff_dims.setdefault("K", int(A_t_probe.shape[-1]))

    # ---- Phase 1: Primitive Tensor Init for `state_sig` ----
    float_work: Dict[str, Any] = {}
    meta_info: Dict[str, CapsuleStateParam] = {sp.name: sp for sp in capsule.state_sig}
    svd_cache: Optional[Tuple[Any, Any, Any]] = None

    for sp in capsule.state_sig:
        shape = tuple(
            int(s) if str(s).isdigit() else int(eff_dims.get(str(s), 1))
            for s in sp.shape
        )
        if custom_inits and sp.name in custom_inits:
            t0 = custom_inits[sp.name](B_f, eff_dims).to(device=dev)
        elif sp.init_kind == "zeros":
            t0 = torch.zeros(shape, dtype=torch.float32, device=dev)
        elif sp.init_kind in ("ones", "scale_ones"):
            t0 = torch.ones(shape, dtype=torch.float32, device=dev)
        elif sp.init_kind == "copy_weight":
            t0 = B_f.reshape(shape).clone() if B_f.numel() == math.prod(shape) else torch.zeros(shape, dtype=torch.float32, device=dev)
        elif sp.init_kind == "nm_prune_2_4":
            base = B_f.reshape(shape).clone() if B_f.numel() == math.prod(shape) else torch.zeros(shape, dtype=torch.float32, device=dev)
            t0 = _ste_nm_mask(base, int(sp.init_meta.get("n", 2)), int(sp.init_meta.get("m", 4))).detach()
        elif sp.init_kind == "absmax_quant":
            bits = int(sp.init_meta.get("bits", 4))
            base = B_f.reshape(shape) if B_f.numel() == math.prod(shape) else torch.zeros(shape, dtype=torch.float32, device=dev)
            q_val, _ = _ste_quantize(base, bits=bits)
            t0 = q_val.detach()
        elif sp.init_kind == "pack_u32_lut":
            # Pack 4-bit unsigned nibble indices (8 nibbles per u32 word) from B_f into u32 tensor
            bits = int(sp.init_meta.get("bits", 4))
            per_word = max(1, 32 // bits)
            qmax = (1 << bits) - 1
            flat = B_f.reshape(-1)
            lo = flat.min()
            hi = flat.max()
            norm = ((flat - lo) / (hi - lo).clamp(min=1e-6) * qmax).round().clamp(0, qmax).to(torch.int64)
            need = math.prod(shape) * per_word
            if norm.numel() < need:
                norm = torch.cat([norm, torch.zeros(need - norm.numel(), dtype=torch.int64, device=dev)])
            norm = norm[:need].reshape(-1, per_word)
            packed = torch.zeros(norm.shape[0], dtype=torch.int64, device=dev)
            for slot_i in range(per_word):
                packed = packed | ((norm[:, slot_i] & qmax) << (slot_i * bits))
            t0 = packed.to(torch.int32).reshape(shape)
        elif sp.init_kind == "svd_lowrank":
            if svd_cache is None and B_f.ndim == 2:
                svd_cache = torch.linalg.svd(B_f, full_matrices=False)
            if svd_cache is not None:
                U, S, Vh = svd_cache
                part = str(sp.init_meta.get("part", "U")).upper()
                rank = int(sp.init_meta.get("rank", min(shape)))
                s_sqrt = S[:rank].clamp(min=0.0).sqrt()
                if part == "U":
                    cand = U[:, :rank] * s_sqrt.unsqueeze(0)
                else:
                    cand = s_sqrt.unsqueeze(1) * Vh[:rank, :]
                t0 = cand.reshape(shape).clone() if cand.numel() == math.prod(shape) else torch.zeros(shape, dtype=torch.float32, device=dev)
            else:
                t0 = torch.zeros(shape, dtype=torch.float32, device=dev)
        else:
            t0 = torch.zeros(shape, dtype=torch.float32, device=dev)
        float_work[sp.name] = t0

    # ---- Phase 2: Generic Gradient Calibration (`argmin_P ||fwd_dag(A_cal, P) - A_cal @ B^T||_2^2`) ----
    loss_before: Optional[float] = None
    loss_after: Optional[float] = None
    steps_run = 0

    if A_cal is not None and calib_steps > 0:
        A_t = A_cal if isinstance(A_cal, torch.Tensor) else torch.as_tensor(A_cal, dtype=torch.float32, device=dev)
        A_f = A_t.detach().to(device=dev, dtype=torch.float32)
        target_Y = torch.matmul(A_f, B_f.transpose(-1, -2))
        runner = fwd_fn if fwd_fn is not None else _build_differentiable_fwd_runner(capsule, torch)

        opt_params: List[Any] = []
        param_map: Dict[str, Any] = {}
        for name, ten in float_work.items():
            sp = meta_info[name]
            if sp.trainable_in_prepare and ten.is_floating_point():
                p_var = torch.nn.Parameter(ten.detach().float().clone())
                opt_params.append(p_var)
                param_map[name] = p_var
            else:
                param_map[name] = ten.detach()

        def _relaxed_state() -> Dict[str, Any]:
            out_s: Dict[str, Any] = {}
            for nm, pv in param_map.items():
                sp = meta_info[nm]
                if sp.init_kind == "absmax_quant" and pv.is_floating_point():
                    qv, _ = _ste_quantize(pv, bits=int(sp.init_meta.get("bits", 4)))
                    out_s[nm] = qv
                elif sp.init_kind == "nm_prune_2_4" and pv.is_floating_point():
                    out_s[nm] = _ste_nm_mask(pv, int(sp.init_meta.get("n", 2)), int(sp.init_meta.get("m", 4)))
                else:
                    out_s[nm] = pv
            return out_s

        with torch.no_grad():
            init_s = _relaxed_state()
            pred0 = runner(A_f, init_s).float()
            loss_before = float(torch.mean((pred0 - target_Y) ** 2).item())
            best_loss = loss_before
            best_state = {nm: val.detach().clone() for nm, val in init_s.items()}

        if opt_params:
            optimizer = torch.optim.Adam(opt_params, lr=float(calib_lr))
            for _ in range(int(calib_steps)):
                optimizer.zero_grad()
                cur_s = _relaxed_state()
                pred = runner(A_f, cur_s).float()
                loss = torch.mean((pred - target_Y) ** 2)
                lv = float(loss.detach().item())
                if lv < best_loss:
                    best_loss = lv
                    best_state = {nm: val.detach().clone() for nm, val in cur_s.items()}
                loss.backward()
                optimizer.step()
                steps_run += 1

        with torch.no_grad():
            final_s = _relaxed_state()
            pred1 = runner(A_f, final_s).float()
            final_lv = float(torch.mean((pred1 - target_Y) ** 2).item())
            if final_lv < best_loss:
                best_loss = final_lv
                best_state = {nm: val.detach().clone() for nm, val in final_s.items()}
            loss_after = best_loss
            for nm, val in best_state.items():
                float_work[nm] = val.detach()

    # Cast final `state_sig` tensors to their declared mixed dtypes
    final_state: Dict[str, Any] = {}
    for sp in capsule.state_sig:
        tdt = _torch_dtype_for_capsule(sp.dtype, torch)
        t_val = float_work[sp.name]
        if sp.dtype == "u32":
            final_state[sp.name] = t_val.to(torch.int32).contiguous()
        else:
            final_state[sp.name] = t_val.to(tdt).contiguous()

    # Allocate persistent `mut_state` buffers
    mut_tensors: Dict[str, Any] = {}
    for ms in capsule.mut_state:
        m_shape = tuple(
            int(s) if str(s).isdigit() else int(eff_dims.get(str(s), 1))
            for s in ms.shape
        )
        mtdt = _torch_dtype_for_capsule(ms.dtype, torch)
        mut_tensors[ms.name] = torch.zeros(m_shape, dtype=mtdt, device=dev)

    return PreparedCapsuleState(
        capsule_name=capsule.name,
        state_tensors=final_state,
        mut_state_tensors=mut_tensors,
        calibration_loss_before=loss_before,
        calibration_loss_after=loss_after,
        calib_steps_run=steps_run,
        outside_lean_tcb=True,
    )


__all__ = [
    "PERSISTENT_ARENA_ALIGNMENT_BYTES",
    "VALID_CAPSULE_EXTERN_KINDS",
    "VALID_STATE_INITS",
    "CapsuleArenaPlan",
    "CapsuleDagSpec",
    "CapsuleIOSig",
    "CapsuleStage",
    "CapsuleStateParam",
    "GBeanV3Capsule",
    "GBeanV3VerifyReport",
    "PersistentStateSlot",
    "PreparedCapsuleState",
    "TileControlNode",
    "export_lean_gbean_v3_certificate",
    "extract_tile_control_from_program",
    "format_gbean_v3",
    "mutate_v3_capsule",
    "parse_gbean_v3_file",
    "parse_gbean_v3_text",
    "prepare_capsule_state",
    "tile_control_if",
    "tile_control_noop",
    "tile_control_peak_smem_bound",
    "tile_control_seq",
    "tile_control_smem",
    "tile_control_step_bound",
    "tile_control_while",
    "verify_gbean_v3_strict",
]
