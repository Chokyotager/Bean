"""Stateful Multi-Stage Loops, Recurrences & Associative Scans for Bean v0.7 (`bean_stateflow.py`).

Extends Bean's MegaGraph/CBean/Scan capabilities into a unified native structured-control-flow
and recurrence execution engine:
  - Multi-stage bounded `ForLoopNode`, bounded `WhileLoopNode` with early exit, `CondNode`,
    and nested `KernelStageNode` graphs over ordinary `BeanProgram`s.
  - `PersistentArena` with explicit initialization, reset, tamper-evident snapshot/restore,
    and buffer reuse across invocations.
  - Single-invocation native compiled C++ plans (`compile_stateflow_cpu`) executing entire
    multi-stage loops with ZERO Python-per-operation overhead.
  - Native CUDA multi-kernel & CUDA Graph capture/replay execution plans (`compile_stateflow_cuda`)
    using `bean_nvrtc` + persistent device arenas.
  - Explicit separation of arbitrary `SequentialRecurrenceSpec` from `AssociativeScanSpec`
    (never inferring associativity), including first-class scalar & matrix `LinearRec`:
        `(A2, b2) ∘ (A1, b1) = (A2 A1, A2 b1 + b2)`
    with inclusive/exclusive, segmented, and reverse scan modes plus native Bean lowering.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from bean_ast import BeanCompileError, BeanProgram, parse_bean_source
from bean_cpu_runner import probe_cpu_environment
from bean_emit import emit_cpu, emit_cuda
from bean_launch import eval_sym_expr
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


class BeanStateFlowError(BeanCompileError):
    """Raised on invalid stateflow graphs, illegal associativity claims, or corrupt snapshots."""


# ============================================================================
# 1. Structured Control-Flow Graph IR & Persistent Arena
# ============================================================================

@dataclass(frozen=True)
class ArenaBufferSpec:
    name: str
    dtype: str  # "f32" | "i32"
    shape: Tuple[str, ...]
    role: str = "workspace"  # "input" | "output" | "state" | "workspace"

    def resolve_len(self, dims: Mapping[str, int]) -> int:
        acc = 1
        for d in self.shape:
            acc *= eval_sym_expr(d, dims, min_val=0)
        return acc


@dataclass(frozen=True)
class FlowNode:
    pass


@dataclass(frozen=True)
class KernelStageNode(FlowNode):
    """Single stage invoking an ordinary `BeanProgram` with buffer bindings."""

    stage_id: str
    program: Union[str, BeanProgram]
    bindings: Tuple[Tuple[str, str], ...]  # ((param_name, arena_buffer_or_scalar_name), ...)
    dim_bindings: Tuple[Tuple[str, str], ...] = ()  # ((prog_dim, graph_dim), ...)

    def parsed_program(self) -> BeanProgram:
        return parse_bean_source(self.program) if isinstance(self.program, str) else self.program


@dataclass(frozen=True)
class BufferCopyNode(FlowNode):
    """Explicit state transition `dst := src` inside a loop or stage sequence."""

    node_id: str
    src: str
    dst: str


@dataclass(frozen=True)
class ForLoopNode(FlowNode):
    """Bounded multi-stage `for` loop with explicit trip count (int or symbolic dim)."""

    loop_id: str
    trip_count: Union[int, str]
    body: Tuple[FlowNode, ...]
    state_buffers: Tuple[str, ...] = ()


@dataclass(frozen=True)
class WhileLoopNode(FlowNode):
    """Bounded `while` loop with explicit `max_iters` and early-termination predicate."""

    loop_id: str
    max_iters: int
    cond_fn: Callable[[Mapping[str, List[float]], int], bool] = field(compare=False, hash=False)
    body: Tuple[FlowNode, ...] = ()


@dataclass(frozen=True)
class CondNode(FlowNode):
    """Conditional branch node evaluated on current arena state."""

    cond_id: str
    pred_fn: Callable[[Mapping[str, List[float]]], bool] = field(compare=False, hash=False)
    then_body: Tuple[FlowNode, ...] = ()
    else_body: Tuple[FlowNode, ...] = ()


@dataclass(frozen=True)
class StateFlowGraph:
    """Multi-stage stateful computational graph executable natively on CPU or CUDA."""

    name: str
    buffers: Tuple[ArenaBufferSpec, ...]
    body: Tuple[FlowNode, ...]
    scalar_inputs: Tuple[Tuple[str, str], ...] = ()  # ((name, dtype), ...)
    dim_args: Tuple[str, ...] = ()

    def buffer_map(self) -> Dict[str, ArenaBufferSpec]:
        return {b.name: b for b in self.buffers}

    def has_dynamic_host_control(self) -> bool:
        """Return True iff the graph contains host-evaluated WhileLoopNode or CondNode."""
        def _walk(nodes: Sequence[FlowNode]) -> bool:
            for n in nodes:
                if isinstance(n, (WhileLoopNode, CondNode)):
                    return True
                if isinstance(n, ForLoopNode) and _walk(n.body):
                    return True
            return False
        return _walk(self.body)


@dataclass(frozen=True)
class ArenaSnapshot:
    """Tamper-evident immutable checkpoint of a PersistentArena."""

    graph_name: str
    dims: Tuple[Tuple[str, int], ...]
    buffers: Tuple[Tuple[str, Tuple[float, ...]], ...]
    sha256: str

    @staticmethod
    def create(graph_name: str, dims: Mapping[str, int], buf_data: Mapping[str, Sequence[float]]) -> "ArenaSnapshot":
        norm_dims = tuple(sorted((k, int(v)) for k, v in dims.items()))
        norm_bufs = tuple(sorted((k, tuple(float(x) for x in v)) for k, v in buf_data.items()))
        payload = json.dumps({"g": graph_name, "d": norm_dims, "b": norm_bufs}, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        return ArenaSnapshot(graph_name=graph_name, dims=norm_dims, buffers=norm_bufs, sha256=digest)

    def verify(self, expected_graph: Optional[str] = None) -> None:
        if expected_graph is not None and self.graph_name != expected_graph:
            raise BeanStateFlowError(
                f"Snapshot graph mismatch: snapshot is for {self.graph_name!r}, expected {expected_graph!r}"
            )
        payload = json.dumps({"g": self.graph_name, "d": self.dims, "b": self.buffers}, sort_keys=True).encode("utf-8")
        actual = hashlib.sha256(payload).hexdigest()
        if actual != self.sha256:
            raise BeanStateFlowError("Corrupted ArenaSnapshot: SHA-256 checksum mismatch")


# ============================================================================
# 2. Native Single-Invocation Compiled C++ StateFlow Plan (Zero Python-per-Op!)
# ============================================================================

class NativeCpuStateFlowHandle:
    """Executes an entire multi-stage StateFlowGraph in ONE native C++ call with persistent arena."""

    def __init__(
        self,
        graph: StateFlowGraph,
        so_path: Path,
        tmp_dir: tempfile.TemporaryDirectory,
        dims: Mapping[str, int],
    ) -> None:
        self.graph = graph
        self._tmp = tmp_dir
        self._lib = ctypes.CDLL(str(so_path))
        self._entry = getattr(self._lib, f"bean_sf_{graph.name}_run")
        self._entry.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._entry.restype = None
        self.dims = {k: int(v) for k, v in dims.items()}
        self._released = False
        self.invocations = 0

        # Allocate persistent arena buffers ONCE
        self._arena: Dict[str, Tuple[Any, str, int]] = {}
        for b in graph.buffers:
            ln = b.resolve_len(self.dims)
            ct = ctypes.c_int32 if b.dtype == "i32" else ctypes.c_float
            self._arena[b.name] = ((ct * max(ln, 1))(), b.dtype, ln)

    def _ensure_alive(self) -> None:
        if self._released:
            raise BeanStateFlowError(f"StateFlow handle {self.graph.name!r} has been released")

    def set_buffer(self, name: str, values: Sequence[float]) -> None:
        self._ensure_alive()
        if name not in self._arena:
            raise BeanStateFlowError(f"Unknown arena buffer {name!r}")
        arr, dt, ln = self._arena[name]
        if len(values) != ln:
            raise BeanStateFlowError(f"Buffer {name!r} expects {ln} elements, got {len(values)}")
        for i, v in enumerate(values):
            arr[i] = int(v) if dt == "i32" else float(v)

    def get_buffer(self, name: str) -> List[float]:
        self._ensure_alive()
        arr, dt, ln = self._arena[name]
        return [int(arr[i]) if dt == "i32" else float(arr[i]) for i in range(ln)]

    def reset_state(self) -> None:
        self._ensure_alive()
        for b in self.graph.buffers:
            if b.role in ("state", "workspace"):
                arr, _, _ = self._arena[b.name]
                ctypes.memset(ctypes.addressof(arr), 0, ctypes.sizeof(arr))

    def snapshot(self) -> ArenaSnapshot:
        self._ensure_alive()
        state_data = {b.name: self.get_buffer(b.name) for b in self.graph.buffers if b.role == "state"}
        return ArenaSnapshot.create(self.graph.name, self.dims, state_data)

    def restore(self, snap: ArenaSnapshot) -> None:
        self._ensure_alive()
        snap.verify(self.graph.name)
        if dict(snap.dims) != self.dims:
            raise BeanStateFlowError(f"Snapshot dims {dict(snap.dims)} != active arena dims {self.dims}")
        for name, vals in snap.buffers:
            self.set_buffer(name, vals)

    def execute(
        self,
        inputs: Mapping[str, Any],
    ) -> Tuple[Dict[str, List[float]], float]:
        """Run the ENTIRE multi-stage loop plan in ONE native C++ call."""
        self._ensure_alive()
        keepalive: List[Any] = []
        arg_ptrs: List[int] = []

        # Populate input buffers
        for b in self.graph.buffers:
            if b.role == "input":
                if b.name not in inputs:
                    raise BeanStateFlowError(f"Missing input buffer {b.name!r}")
                self.set_buffer(b.name, inputs[b.name])
            arr, _, _ = self._arena[b.name]
            arg_ptrs.append(ctypes.addressof(arr))

        # Scalar inputs
        for sname, sdt in self.graph.scalar_inputs:
            if sname not in inputs:
                raise BeanStateFlowError(f"Missing scalar input {sname!r}")
            cval = ctypes.c_int32(int(inputs[sname])) if sdt == "i32" else ctypes.c_float(float(inputs[sname]))
            keepalive.append(cval)
            arg_ptrs.append(ctypes.addressof(cval))

        # Dim arguments
        for d in self.graph.dim_args:
            dc = ctypes.c_int32(int(self.dims[d]))
            keepalive.append(dc)
            arg_ptrs.append(ctypes.addressof(dc))

        c_args = (ctypes.c_void_p * len(arg_ptrs))(*arg_ptrs)
        t0 = time.perf_counter()
        self._entry(c_args)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.invocations += 1

        outs = {b.name: self.get_buffer(b.name) for b in self.graph.buffers if b.role in ("output", "state")}
        return outs, elapsed_ms

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._arena.clear()
            self._lib = None
            self._entry = None
            self._tmp.cleanup()

    def __enter__(self) -> "NativeCpuStateFlowHandle":
        return self

    def __exit__(self, _et: Any, _e: Any, _tb: Any) -> None:
        self.release()


def compile_stateflow_cpu(
    graph: StateFlowGraph,
    dims: Mapping[str, int],
) -> NativeCpuStateFlowHandle:
    """Compile a static-control StateFlowGraph into a single native C++ shared library."""
    if graph.has_dynamic_host_control():
        raise BeanStateFlowError(
            "Graph contains host-evaluated WhileLoopNode/CondNode; use run_stateflow_dynamic() for dynamic host predicates"
        )
    env = probe_cpu_environment()
    if not env.available:
        raise BeanStateFlowError(f"C++ compiler unavailable: {env.detail}")

    # Collect unique KernelStageNodes
    stages: Dict[str, Tuple[KernelStageNode, Any, str]] = {}

    def _collect(nodes: Sequence[FlowNode]) -> None:
        for n in nodes:
            if isinstance(n, KernelStageNode):
                if n.stage_id not in stages:
                    prog = n.parsed_program()
                    tp = typecheck_program(prog)
                    sc = derive_schedule_schema(tp, "cpu")
                    qv = sc.default_vector()
                    km = lower_typed_program(tp, "cpu", sc.unpack(qv), qv)
                    fn_name = f"stage_{n.stage_id}"
                    stages[n.stage_id] = (n, km, emit_cpu(km, fn_name))
            elif isinstance(n, ForLoopNode):
                _collect(n.body)

    _collect(graph.body)

    # Combine all stage functions + one single master C++ runner function!
    cpp_parts: List[str] = [
        "#include <algorithm>",
        "#include <atomic>",
        "#include <chrono>",
        "#include <cmath>",
        "#include <cstdint>",
        "#include <cstring>",
        "#include <limits>",
        "#include <vector>",
        "",
    ]
    # Strip duplicate #include / struct BeanAlgBudget headers after first stage cleanly by wrapping each stage in its own namespace
    for sid, (_, km, src) in stages.items():
        # Strip standard includes from stage source and place inside namespace ns_{sid}
        body_lines = [ln for ln in src.splitlines() if not ln.startswith("#include ")]
        cpp_parts.append(f"namespace ns_{sid} {{")
        cpp_parts.extend(body_lines)
        cpp_parts.append(f"}} // namespace ns_{sid}")
        cpp_parts.append("")

    # Emit single native orchestration entry point: bean_sf_{graph.name}_run(void** args)
    bmap = graph.buffer_map()
    smap = dict(graph.scalar_inputs)
    cpp_parts.append(f'extern "C" void bean_sf_{graph.name}_run(void** args) {{')
    arg_idx = 0
    for b in graph.buffers:
        ct = "int" if b.dtype == "i32" else "float"
        cpp_parts.append(f"  {ct}* buf_{b.name} = reinterpret_cast<{ct}*>(args[{arg_idx}]);")
        arg_idx += 1
    for sname, sdt in graph.scalar_inputs:
        ct = "int" if sdt == "i32" else "float"
        cpp_parts.append(f"  {ct} sc_{sname} = *reinterpret_cast<const {ct}*>(args[{arg_idx}]);")
        arg_idx += 1
    for d in graph.dim_args:
        cpp_parts.append(f"  int dim_{d} = *reinterpret_cast<const int*>(args[{arg_idx}]);")
        arg_idx += 1

    def _emit_flow(nodes: Sequence[FlowNode], indent: str) -> None:
        for n in nodes:
            if isinstance(n, BufferCopyNode):
                bs = bmap[n.src]
                ln_expr = " * ".join(f"(size_t)dim_{d}" if d in graph.dim_args else str(int(d)) for d in bs.shape)
                esz = 4
                cpp_parts.append(f"{indent}std::memcpy(buf_{n.dst}, buf_{n.src}, ({ln_expr}) * {esz});")
            elif isinstance(n, KernelStageNode):
                _, km, _ = stages[n.stage_id]
                bind = dict(n.bindings)
                dbind = dict(n.dim_bindings)
                cargs: List[str] = []
                for p in km.params:
                    target_name = bind.get(p.name, p.name)
                    if not p.shape:
                        cargs.append(f"sc_{target_name}")
                    else:
                        cargs.append(f"buf_{target_name}")
                for d in km.dim_args:
                    gd = dbind.get(d, d)
                    cargs.append(f"dim_{gd}" if gd in graph.dim_args else str(int(dims[gd])))
                if km.program.is_algorithmic:
                    cpp_parts.append(f"{indent}ns_{n.stage_id}::BeanAlgBudget __b_{n.stage_id} = {{0, 10000000, 0, 1000000, 0, 60000000000LL, 0}};")
                    cargs.append(f"&__b_{n.stage_id}")
                cpp_parts.append(f"{indent}ns_{n.stage_id}::stage_{n.stage_id}({', '.join(cargs)});")
            elif isinstance(n, ForLoopNode):
                bound_expr = f"dim_{n.trip_count}" if isinstance(n.trip_count, str) else str(int(n.trip_count))
                cpp_parts.append(f"{indent}for (int __it_{n.loop_id} = 0; __it_{n.loop_id} < {bound_expr}; ++__it_{n.loop_id}) {{")
                _emit_flow(n.body, indent + "  ")
                cpp_parts.append(f"{indent}}}")

    _emit_flow(graph.body, "  ")
    cpp_parts.append("}")
    full_cpp = "\n".join(cpp_parts) + "\n"

    td = tempfile.TemporaryDirectory(prefix=f"bean_sf_{graph.name}_")
    cpp_path = Path(td.name) / f"{graph.name}.cpp"
    so_path = Path(td.name) / f"{graph.name}.so"
    cpp_path.write_text(full_cpp, encoding="utf-8")
    flags = ["-O3", "-std=c++17", "-shared", "-fPIC"]
    if env.openmp_supported:
        flags.append("-fopenmp")
    pr = subprocess.run([env.compiler, *flags, str(cpp_path), "-o", str(so_path), "-lm"], capture_output=True, text=True)
    if pr.returncode != 0:
        td.cleanup()
        raise BeanStateFlowError(f"StateFlow C++ compile failed for {graph.name!r}:\n{pr.stderr}")
    return NativeCpuStateFlowHandle(graph, so_path, td, dims)


def run_stateflow_dynamic(
    graph: StateFlowGraph,
    inputs: Mapping[str, Any],
    dims: Mapping[str, int],
    *,
    initial_states: Optional[Mapping[str, Sequence[float]]] = None,
) -> Tuple[Dict[str, List[float]], Dict[str, Any]]:
    """Execute a StateFlowGraph containing bounded WhileLoopNode / CondNode with compiled CPU stages."""
    import bean_exec

    norm_dims = {k: int(v) for k, v in dims.items()}
    arena: Dict[str, List[float]] = {}
    for b in graph.buffers:
        ln = b.resolve_len(norm_dims)
        if b.role == "input":
            arena[b.name] = [float(x) for x in inputs[b.name]]
        elif b.role == "state" and initial_states and b.name in initial_states:
            arena[b.name] = [float(x) for x in initial_states[b.name]]
        else:
            arena[b.name] = [0.0] * ln

    compiled_stages: Dict[str, Tuple[Any, Any]] = {}
    stats: Dict[str, Any] = {"while_iters": {}, "stage_calls": 0}

    def _get_stage(n: KernelStageNode) -> Tuple[Any, Any]:
        if n.stage_id not in compiled_stages:
            art = bean_exec.compile(n.parsed_program(), target="cpu")
            compiled_stages[n.stage_id] = (art, art.load())
        return compiled_stages[n.stage_id]

    try:
        def _exec(nodes: Sequence[FlowNode]) -> None:
            for n in nodes:
                if isinstance(n, BufferCopyNode):
                    arena[n.dst] = list(arena[n.src])
                elif isinstance(n, KernelStageNode):
                    art, handle = _get_stage(n)
                    bind = dict(n.bindings)
                    dbind = dict(n.dim_bindings)
                    k_in: Dict[str, Any] = {}
                    k_st: Dict[str, Any] = {}
                    for p in art.km.params:
                        tname = bind.get(p.name, p.name)
                        if not p.shape:
                            k_in[p.name] = inputs[tname]
                        elif p.is_state:
                            k_st[p.name] = arena[tname]
                        elif not p.is_output:
                            k_in[p.name] = arena[tname]
                    k_dims = {d: norm_dims[dbind.get(d, d)] for d in art.km.dim_args}
                    res = handle.execute(k_in, dims=k_dims, states=k_st)
                    for p in art.km.params:
                        tname = bind.get(p.name, p.name)
                        if p.is_output:
                            arena[tname] = list(res.outputs[p.name])
                        elif p.is_state:
                            arena[tname] = list(res.states[p.name])
                    stats["stage_calls"] += 1
                elif isinstance(n, ForLoopNode):
                    tc = norm_dims[n.trip_count] if isinstance(n.trip_count, str) else int(n.trip_count)
                    for _ in range(tc):
                        _exec(n.body)
                elif isinstance(n, WhileLoopNode):
                    it = 0
                    while it < n.max_iters and n.cond_fn(arena, it):
                        _exec(n.body)
                        it += 1
                    stats["while_iters"][n.loop_id] = it
                elif isinstance(n, CondNode):
                    if n.pred_fn(arena):
                        _exec(n.then_body)
                    else:
                        _exec(n.else_body)

        _exec(graph.body)
    finally:
        for _, h in compiled_stages.values():
            h.release()

    return {b.name: arena[b.name] for b in graph.buffers if b.role in ("output", "state")}, stats


# ============================================================================
# 3. CUDA Multi-Kernel & CUDA Graph Capture / Replay Execution Plan
# ============================================================================

class NativeCudaGraphStateFlowHandle:
    """Persistent GPU arena + CUDA Graph capture & replay executing multi-stage Bean loops in 1 launch!"""

    def __init__(
        self,
        graph: StateFlowGraph,
        dims: Mapping[str, int],
        *,
        use_cuda_graph: bool = True,
    ) -> None:
        import bean_nvrtc
        import torch

        if not torch.cuda.is_available():
            raise BeanStateFlowError("CUDA GPU unavailable")
        if graph.has_dynamic_host_control():
            raise BeanStateFlowError("CUDA Graph capture requires static control flow (no host-evaluated While/Cond)")

        self.graph = graph
        self.dims = {k: int(v) for k, v in dims.items()}
        self._torch = torch
        self._nvrtc = bean_nvrtc
        self._released = False
        self.cuda_graph_captured = False
        self._cuda_graph: Any = None
        self._stream = torch.cuda.Stream()

        # Allocate persistent GPU arena ONCE
        self._dev_bufs: Dict[str, Any] = {}
        for b in graph.buffers:
            sh = tuple(eval_sym_expr(d, self.dims, min_val=0) for d in b.shape)
            dt = torch.int32 if b.dtype == "i32" else torch.float32
            self._dev_bufs[b.name] = torch.zeros(sh, dtype=dt, device="cuda")

        # Compile & load every stage ONCE via bean_nvrtc
        self._stages: Dict[str, Tuple[Any, Any, str]] = {}

        def _compile_all(nodes: Sequence[FlowNode]) -> None:
            for n in nodes:
                if isinstance(n, KernelStageNode) and n.stage_id not in self._stages:
                    prog = n.parsed_program()
                    tp = typecheck_program(prog)
                    sc = derive_schedule_schema(tp, "cuda")
                    qv = sc.default_vector()
                    km = lower_typed_program(tp, "cuda", sc.unpack(qv), qv)
                    kname = f"sf_{graph.name}_{n.stage_id}"
                    cu_src = emit_cuda(km, kname)
                    cr = bean_nvrtc.compile(cu_src, name=f"{kname}.cu")
                    mod = bean_nvrtc.load(cr)
                    self._stages[n.stage_id] = (km, mod, kname)
                elif isinstance(n, ForLoopNode):
                    _compile_all(n.body)

        _compile_all(graph.body)
        self._use_cuda_graph = use_cuda_graph
        self._captured_scalars: Optional[Tuple[Tuple[str, Any], ...]] = None

    def _enqueue_plan(self, scalar_vals: Mapping[str, Any], stream_ptr: int) -> None:
        def _run(nodes: Sequence[FlowNode]) -> None:
            for n in nodes:
                if isinstance(n, BufferCopyNode):
                    self._dev_bufs[n.dst].copy_(self._dev_bufs[n.src])
                elif isinstance(n, KernelStageNode):
                    km, mod, kname = self._stages[n.stage_id]
                    bind = dict(n.bindings)
                    dbind = dict(n.dim_bindings)
                    k_dims = {d: self.dims[dbind.get(d, d)] for d in km.dim_args}
                    grid = km.launch.resolve_grid(k_dims)
                    block = km.launch.resolve_block(k_dims)
                    smem = km.launch.resolve_shared_memory(k_dims)
                    args: List[Any] = []
                    for p in km.params:
                        tname = bind.get(p.name, p.name)
                        if not p.shape:
                            v = scalar_vals[tname]
                            args.append(int(v) if p.dtype == "i32" else float(v))
                        else:
                            args.append(self._dev_bufs[tname])
                    for d in km.dim_args:
                        args.append(int(k_dims[d]))
                    self._nvrtc.execute(mod, kname, grid, block, args, smem_bytes=smem, stream=stream_ptr, sync=False)
                elif isinstance(n, ForLoopNode):
                    tc = self.dims[n.trip_count] if isinstance(n.trip_count, str) else int(n.trip_count)
                    for _ in range(tc):
                        _run(n.body)

        _run(self.graph.body)

    def set_buffer(self, name: str, values: Sequence[float]) -> None:
        if self._released:
            raise BeanStateFlowError("CUDA StateFlow handle has been released")
        if name not in self._dev_bufs:
            raise BeanStateFlowError(f"Unknown device buffer {name!r}")
        torch = self._torch
        t = values if isinstance(values, torch.Tensor) else torch.tensor(values, dtype=self._dev_bufs[name].dtype)
        self._dev_bufs[name].copy_(t.reshape(self._dev_bufs[name].shape).to(device="cuda"))

    def get_buffer(self, name: str) -> List[float]:
        if self._released:
            raise BeanStateFlowError("CUDA StateFlow handle has been released")
        return self._dev_bufs[name].detach().cpu().reshape(-1).tolist()

    def reset_state(self) -> None:
        if self._released:
            raise BeanStateFlowError("CUDA StateFlow handle has been released")
        for b in self.graph.buffers:
            if b.role in ("state", "workspace"):
                self._dev_bufs[b.name].zero_()

    def execute(self, inputs: Mapping[str, Any]) -> Tuple[Dict[str, List[float]], float]:
        if self._released:
            raise BeanStateFlowError("CUDA StateFlow handle has been released")
        torch = self._torch
        for b in self.graph.buffers:
            if b.role == "input":
                src = inputs[b.name]
                t = src if isinstance(src, torch.Tensor) else torch.tensor(src, dtype=self._dev_bufs[b.name].dtype)
                self._dev_bufs[b.name].copy_(t.reshape(self._dev_bufs[b.name].shape).to(device="cuda"))
        sc_vals = {sn: inputs[sn] for sn, _ in self.graph.scalar_inputs}
        sc_sig = tuple(sorted(sc_vals.items()))

        if self._use_cuda_graph and (not self.cuda_graph_captured or self._captured_scalars != sc_sig):
            # Snapshot persistent state & workspace buffers BEFORE warmup so warmup NEVER mutates user state!
            saved_state_bufs = {
                b.name: self._dev_bufs[b.name].clone()
                for b in self.graph.buffers
                if b.role in ("state", "workspace")
            }
            # Warmup run on side stream to initialize CUDA allocator/context cleanly
            torch.cuda.synchronize()
            with torch.cuda.stream(self._stream):
                self._enqueue_plan(sc_vals, int(self._stream.cuda_stream))
            self._stream.synchronize()

            # Restore exact pre-call state & inputs BEFORE CUDA Graph capture!
            for bname, snap_t in saved_state_bufs.items():
                self._dev_bufs[bname].copy_(snap_t)
            for b in self.graph.buffers:
                if b.role == "input":
                    src = inputs[b.name]
                    t = src if isinstance(src, torch.Tensor) else torch.tensor(src, dtype=self._dev_bufs[b.name].dtype)
                    self._dev_bufs[b.name].copy_(t.reshape(self._dev_bufs[b.name].shape).to(device="cuda"))
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=self._stream):
                self._enqueue_plan(sc_vals, int(self._stream.cuda_stream))
            self._cuda_graph = g
            self._captured_scalars = sc_sig
            self.cuda_graph_captured = True

        t0 = time.perf_counter()
        if self.cuda_graph_captured and self._cuda_graph is not None:
            self._cuda_graph.replay()
            torch.cuda.synchronize()
        else:
            with torch.cuda.stream(self._stream):
                self._enqueue_plan(sc_vals, int(self._stream.cuda_stream))
            self._stream.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        outs = {
            b.name: self._dev_bufs[b.name].detach().cpu().reshape(-1).tolist()
            for b in self.graph.buffers
            if b.role in ("output", "state")
        }
        return outs, elapsed_ms

    def release(self) -> None:
        if not self._released:
            self._released = True
            for _, mod, _ in self._stages.values():
                try:
                    mod.unload()
                except Exception:
                    pass
            self._stages.clear()
            self._dev_bufs.clear()
            self._cuda_graph = None

    def __enter__(self) -> "NativeCudaGraphStateFlowHandle":
        return self

    def __exit__(self, _et: Any, _e: Any, _tb: Any) -> None:
        self.release()


# ============================================================================
# 4. Generalised Sequential Recurrence vs Associative Parallel Scan (`LinearRec`)
# ============================================================================

@dataclass(frozen=True)
class SequentialRecurrenceSpec:
    """Arbitrary sequential recurrence `h_t = step(h_{t-1}, x_t)` — NEVER assumed associative!"""

    name: str
    step_fn: Callable[[Any, Any], Any] = field(compare=False, hash=False)
    init_state: Any = None


def run_sequential_recurrence(spec: SequentialRecurrenceSpec, xs: Sequence[Any]) -> List[Any]:
    out: List[Any] = []
    h = spec.init_state
    for x in xs:
        h = spec.step_fn(h, x)
        out.append(h)
    return out


@dataclass(frozen=True)
class AssociativeScanSpec:
    """Explicit associative scan operator `(left) ∘ (right)` with declared FP reassociation contract.

    IMPORTANT: Bean NEVER infers that an arbitrary sequential recurrence is associative.
    Callers MUST explicitly supply an associative composition operator, identity, and
    numerical contract (`fp_contract`: 'EXACT_REAL' | 'FP_REASSOC_BOUNDED' | 'USER_ASSUMED').
    """

    name: str
    compose_fn: Callable[[Any, Any], Any] = field(compare=False, hash=False)  # compose_fn(left, right)
    identity: Any = None
    fp_contract: str = "FP_REASSOC_BOUNDED"
    lean_theorem_ref: Optional[str] = None

    def __post_init__(self) -> None:
        if self.fp_contract not in ("EXACT_REAL", "FP_REASSOC_BOUNDED", "USER_ASSUMED"):
            raise BeanStateFlowError(f"Invalid fp_contract {self.fp_contract!r}")


def _mat_mul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> Tuple[Tuple[float, ...], ...]:
    n = len(A)
    return tuple(
        tuple(sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n))
        for i in range(n)
    )


def _mat_vec_add(A: Sequence[Sequence[float]], v: Sequence[float], b: Sequence[float]) -> Tuple[float, ...]:
    n = len(A)
    return tuple(sum(A[i][k] * v[k] for k in range(n)) + b[i] for i in range(n))


def make_scalar_linear_rec_scan() -> AssociativeScanSpec:
    """First-class scalar affine LinearRec scan: `h_t = a_t * h_{t-1} + b_t`.

    Associative composition:
        `(a1, b1) ∘ (a2, b2) = (a2 * a1, a2 * b1 + b2)`
    (Note left-to-right scan order: element 1 occurs BEFORE element 2, so composing
    `(A1, b1)` followed by `(A2, b2)` yields `(A2 A1, A2 b1 + b2)`!).
    """
    return AssociativeScanSpec(
        name="LinearRecScalar",
        compose_fn=lambda left, right: (right[0] * left[0], right[0] * left[1] + right[1]),
        identity=(1.0, 0.0),
        fp_contract="FP_REASSOC_BOUNDED",
        lean_theorem_ref="Bean.Verified.StateScan.linearRec_assoc",
    )


def make_matrix_linear_rec_scan(dim: int) -> AssociativeScanSpec:
    """First-class matrix-valued affine LinearRec scan: `h_t = A_t @ h_{t-1} + b_t` (state dim `D`).

    Associative composition (left followed by right):
        `(A1, b1) ∘ (A2, b2) = (A2 @ A1, A2 @ b1 + b2)`
    """
    eye = tuple(tuple(1.0 if i == j else 0.0 for j in range(dim)) for i in range(dim))
    zeros = tuple(0.0 for _ in range(dim))
    return AssociativeScanSpec(
        name=f"LinearRecMatrix{dim}x{dim}",
        compose_fn=lambda left, right: (_mat_mul(right[0], left[0]), _mat_vec_add(right[0], left[1], right[1])),
        identity=(eye, zeros),
        fp_contract="FP_REASSOC_BOUNDED",
        lean_theorem_ref="Bean.Verified.StateScan.matLinearRec_assoc",
    )


def parallel_associative_scan(
    spec: AssociativeScanSpec,
    elements: Sequence[Any],
    *,
    inclusive: bool = True,
    reverse: bool = False,
    reset_flags: Optional[Sequence[bool]] = None,
) -> List[Any]:
    """Blelloch / Kogge-Stone parallel-tree associative scan supporting inclusive/exclusive, segmented & reverse."""
    n = len(elements)
    if n == 0:
        return []
    if reset_flags is not None and len(reset_flags) != n:
        raise BeanStateFlowError(f"reset_flags length {len(reset_flags)} != elements length {n}")

    seq = list(reversed(elements)) if reverse else list(elements)
    flags = list(reversed(reset_flags)) if (reset_flags is not None and reverse) else (list(reset_flags) if reset_flags is not None else None)

    if flags is not None:
        # Lift into segmented associative monoid: (f1, v1) ∘ (f2, v2) = (f1 or f2, v2 if f2 else v1 ∘ v2)
        buf: List[Tuple[bool, Any]] = [(bool(f), v) for f, v in zip(flags, seq)]
        # Kogge-Stone doubling rounds (O(log N) depth) preserving strict left-to-right noncommutative order!
        step = 1
        while step < n:
            nxt = list(buf)
            for i in range(step, n):
                f1, v1 = buf[i - step]
                f2, v2 = buf[i]
                nxt[i] = (f1 or f2, v2 if f2 else spec.compose_fn(v1, v2))
            buf = nxt
            step <<= 1
        scanned = [v for _, v in buf]
    else:
        buf_v = list(seq)
        step = 1
        while step < n:
            nxt_v = list(buf_v)
            for i in range(step, n):
                nxt_v[i] = spec.compose_fn(buf_v[i - step], buf_v[i])
            buf_v = nxt_v
            step <<= 1
        scanned = buf_v

    if not inclusive:
        scanned = [spec.identity] + scanned[:-1]
    if reverse:
        scanned = list(reversed(scanned))
    return scanned


def lower_linear_rec_to_bean(name: str = "ssm_linear_rec") -> BeanProgram:
    """Lower batched scalar LinearRec `h[b, t] = a[b, t] * h[b, t-1] + x[b, t]` to native Bean `scan_fold`."""
    src = (
        f"bean {name}(A: f32[B, T], X: f32[B, T]) -> (H: f32[B, T]) {{\n"
        f"  par b in 0..B {{\n"
        f"    let (a_out, h_out) = scan_fold t in 0..T using LinearRecurrence {{\n"
        f"      (A[b, t], X[b, t])\n"
        f"    }}\n"
        f"    par t in 0..T {{\n"
        f"      H[b, t] := h_out[t]\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )
    prog = parse_bean_source(src)
    typecheck_program(prog)
    return prog
