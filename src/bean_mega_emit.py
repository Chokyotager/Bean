"""Bean v0.4 Persistent Megakernel CUDA Emitter (`bean_mega_emit.py`).

Composes independently lowered Bean CUDA device tiles (`emit_cuda_device_tile`)
into a single persistent `__global__` CUDA megakernel supporting:
  - Configurable `num_ctas`, uniform CTA `block_threads`, aligned dynamic SMEM
    (with `cudaFuncSetAttribute` opt-in above 48 KiB),
  - Three persistent scheduling policies (`static`, `dynamic_ready`, `work_steal`)
    plus automatic safe multi-kernel fallback when cooperative SM residency is
    unavailable,
  - `tile_local` same-CTA fusion and cross-CTA `tile_dep` GPU-scope
    release/acquire synchronisation (`__threadfence()` + `atomicAdd` release,
    `atomicAdd(..., 0)` acquire wait),
  - Bounded native layer loops (`for (int layer = 0; layer < NUM_LAYERS; ++layer)`)
    over weight-pointer arrays (`const T* const*`) and KV-cache pointer arrays
    with monotonic per-layer counter epochs (zero cross-layer reset races, zero
    code duplication across layers),
  - Optional per-task `clock64()` GPU telemetry (`enable_telemetry=True`),
  - Stable `extern "C" int bean_launch_mega_<name>(...)` ABI returning `0` on
    success and non-zero error codes on validation/launch failures,
  - Exact schedule/dependency/counter/access metadata for `bean_mega_verify.py`
    and `Bean.Verified.MegaSound`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from bean_ast import parse_bean_file, parse_bean_source
from bean_mega_ir import MegaBuffer, MegaEdge, MegaGraph, MegaLayerLoop, MegaNode, MegaIRValidationError
from bean_typecheck import typecheck_program


def _c_scalar_dtype(dt: str) -> str:
    if dt in ("f32",):
        return "float"
    if dt in ("bf16", "f16"):
        return "unsigned short"
    if dt in ("f8e4m3", "f8e5m2", "u8", "i4x2", "f4e2m1x2"):
        return "unsigned char"
    if dt in ("i8",):
        return "signed char"
    if dt in ("i32",):
        return "int"
    if dt in ("u32",):
        return "unsigned int"
    if dt in ("u64",):
        return "unsigned long long"
    return "float"


def _eval_dim_val(v: Any, dims: Dict[str, int]) -> int:
    if isinstance(v, int):
        return int(v)
    s = str(v).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    if s in dims:
        return int(dims[s])
    # Support simple cdiv(A, B) or arithmetic expressions over dims
    safe_ns: Dict[str, Any] = {
        "__builtins__": {},
        "cdiv": lambda a, b: (int(a) + int(b) - 1) // max(1, int(b)),
        "max": max,
        "min": min,
    }
    safe_ns.update({k: int(val) for k, val in dims.items()})
    return int(eval(s, safe_ns, {}))


def _load_node_program(node: MegaNode, dtype_map_override: Optional[Dict[str, str]] = None):
    if node.bean_source:
        prog = parse_bean_source(node.bean_source)
    elif node.bean_path:
        prog = parse_bean_file(node.bean_path)
    else:
        raise MegaIRValidationError(f"Node {node.node_id!r} has neither bean_source nor bean_path")
    dmap = dict(node.dtype_map)
    if dtype_map_override:
        dmap.update(dtype_map_override)
    if dmap:
        from dataclasses import replace as _dc_replace
        new_inputs = [
            _dc_replace(p, dtype=dmap[p.name]) if p.name in dmap else p for p in prog.inputs
        ]
        new_outputs = [
            _dc_replace(p, dtype=dmap[p.name]) if p.name in dmap else p for p in prog.outputs
        ]
        prog = _dc_replace(prog, inputs=new_inputs, outputs=new_outputs)
    return prog


@dataclass
class MegaEmitResult:
    """Complete emitted megakernel artefact plus exact compositional verification tables."""

    graph_name: str
    graph_fingerprint: str
    kernel_name: str
    launcher_name: str
    cu_source: str
    cu_sha256: str
    scheduling_mode: str
    block_threads: int
    required_smem_bytes: int
    num_ctas: int
    num_counters: int
    total_tasks: int
    tile_contracts: Dict[str, Dict[str, Any]]
    tile_kir_fingerprints: Dict[str, str]
    tile_sources: Dict[str, str]
    tile_modules: Dict[str, Any]                # op_name -> (BeanProgram, KernelModule)
    # Concrete schedule/dependency/counter/access tables for Lean MegaSound
    tasks: List[Dict[str, Any]] = field(default_factory=list)
    deps: List[Dict[str, Any]] = field(default_factory=list)
    counters: List[Dict[str, Any]] = field(default_factory=list)
    accesses: List[Dict[str, Any]] = field(default_factory=list)
    layer_spec: Optional[Dict[str, Any]] = None
    abi_buffer_order: Tuple[str, ...] = ()
    abi_dim_order: Tuple[str, ...] = ()
    enable_telemetry: bool = False


def _lower_unique_ops(
    graph: MegaGraph,
    envelope: Optional[Any],
    *,
    arch: str = "sm_86",
) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Lower every unique `op_name` in `graph` to a CUDA device tile under `envelope`."""
    from bean_emit import emit_cuda_device_tile, extract_tile_contract
    from bean_lower import lower_typed_program
    from bean_sched import derive_schedule_schema, kernel_ir_fingerprint

    unique_ops = graph.unique_op_nodes()
    tile_modules: Dict[str, Any] = {}
    tile_sources: Dict[str, str] = {}
    tile_contracts: Dict[str, Dict[str, Any]] = {}
    tile_kir_fps: Dict[str, str] = {}

    for op_name, node in sorted(unique_ops.items()):
        prog = _load_node_program(node)
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, target="cuda", mega_envelope=envelope)
        if node.sched_q is not None and len(node.sched_q) == len(schema.knobs):
            q_vec = list(node.sched_q)
            sched_dict = schema.unpack(q_vec)
        else:
            q_vec = schema.default_vector()
            sched_dict = schema.unpack(q_vec)
        if node.sched_overrides:
            sched_dict = dict(sched_dict)
            sched_dict.update(node.sched_overrides)
            if envelope is not None:
                # Never allow overrides to break uniform CTA thread geometry
                for k in list(sched_dict.keys()):
                    if k.endswith(".threads") or k.endswith(".block_size"):
                        sched_dict[k] = int(envelope.block_threads)
            try:
                q_vec = schema.pack(sched_dict)
            except Exception:
                pass
        km = lower_typed_program(tp, "cuda", sched_dict, q_vec, mega_envelope=envelope)
        tile_cu, contract = emit_cuda_device_tile(
            km,
            op_name,
            inline_policy=node.inline_policy,
            emit_helpers=False,
            return_contract=True,
        )
        tile_modules[op_name] = (prog, km)
        tile_sources[op_name] = tile_cu
        tile_contracts[op_name] = contract.to_dict()
        tile_kir_fps[op_name] = kernel_ir_fingerprint(km)

    return tile_modules, tile_sources, tile_contracts, tile_kir_fps


def _resolve_node_grid_exprs(
    graph: MegaGraph,
    tile_modules: Dict[str, Any],
) -> Dict[str, Tuple[Any, Any, Any]]:
    """Resolve `"auto"` grid_dims on each node directly from lowered `km.launch.grid_expr`."""
    import re
    out: Dict[str, Tuple[Any, Any, Any]] = {}
    for n in graph.nodes:
        _, km = tile_modules[n.op_name]
        g_raw = list(n.grid_dims)
        resolved = []
        for ax in range(3):
            if str(g_raw[ax]).strip().lower() == "auto":
                expr = str(km.launch.grid_expr[ax])
                # Substitute kernel dim names with node.dim_bindings (whole-identifier match!)
                for k_dim, g_dim in sorted(n.dim_bindings.items(), key=lambda kv: -len(kv[0])):
                    expr = re.sub(rf"\b{re.escape(k_dim)}\b", str(g_dim), expr)
                resolved.append(expr)
            else:
                resolved.append(g_raw[ax])
        out[n.node_id] = (resolved[0], resolved[1], resolved[2])
    return out


def _build_concrete_task_schedule(
    graph: MegaGraph,
    dims: Dict[str, int],
    *,
    num_ctas: int,
    scheduling_mode: str,
    resolved_grid_exprs: Optional[Dict[str, Tuple[Any, Any, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Expand `graph` + `dims` into concrete `(tasks, deps, counters, accesses, layer_spec)`.

    Preserves exact topological stage ordering, `tile_local` co-location on the
    same worker CTA, cross-CTA `tile_dep` counter counts, monotonic per-layer
    epochs, and physical buffer byte intervals (including aliased scratch arenas).
    """
    topo = graph.validate()
    nmap = graph.node_map()
    bmap = graph.buffer_map()
    node_idx_map = {nid: i for i, nid in enumerate(topo)}

    # Identify layer loop structure (supports 0 or 1 primary layer loop; multi-loop expands sequentially)
    loop_by_node: Dict[str, MegaLayerLoop] = {}
    for lp in graph.layer_loops:
        for nid in lp.body_node_ids:
            loop_by_node[nid] = lp

    # Compute concrete grid sizes per node
    node_grids: Dict[str, Tuple[int, int, int]] = {}
    for nid in topo:
        n = nmap[nid]
        g_expr = resolved_grid_exprs[nid] if (resolved_grid_exprs and nid in resolved_grid_exprs) else n.grid_dims
        gx = max(1, _eval_dim_val(g_expr[0], dims))
        gy = max(1, _eval_dim_val(g_expr[1], dims))
        gz = max(1, _eval_dim_val(g_expr[2], dims))
        node_grids[nid] = (gx, gy, gz)

    # Identify tile_local fusion groups (connected components along tile_local edges)
    local_parent: Dict[str, str] = {nid: nid for nid in topo}
    for e in graph.edges:
        if e.kind == "tile_local":
            # Consumer inherits producer's tile->worker mapping
            local_parent[e.dst_node] = local_parent[e.src_node]

    # Resolve physical buffer IDs & byte ranges
    phys_buf_ids: Dict[str, int] = {}
    for b in graph.buffers:
        phys_name = b.alias_of if b.alias_of is not None else b.name
        if phys_name not in phys_buf_ids:
            phys_buf_ids[phys_name] = len(phys_buf_ids)

    # Build ordered execution segments: (layer_idx, node_ids_in_order)
    segments: List[Tuple[int, List[str]]] = []
    emitted_loops: Set[str] = set()
    layer_spec: Optional[Dict[str, Any]] = None
    if len(graph.layer_loops) == 1 and set(graph.layer_loops[0].body_node_ids) == set(topo):
        lp = graph.layer_loops[0]
        n_layers = max(1, _eval_dim_val(lp.num_layers_dim, dims))
        ordered_body = [nid for nid in topo if nid in set(lp.body_node_ids)]
        for l_idx in range(n_layers):
            segments.append((l_idx, ordered_body))
        tasks_per_layer = sum(
            node_grids[nid][0] * node_grids[nid][1] * node_grids[nid][2] for nid in ordered_body
        )
        layer_spec = {
            "num_layers": n_layers,
            "nodes_per_layer": len(ordered_body),
            "tasks_per_layer": tasks_per_layer,
            "uses_epoch_counters": True,
        }
    else:
        for nid in topo:
            if nid in loop_by_node:
                lp = loop_by_node[nid]
                if lp.loop_id in emitted_loops:
                    continue
                emitted_loops.add(lp.loop_id)
                n_layers = max(1, _eval_dim_val(lp.num_layers_dim, dims))
                ordered_body = [x for x in topo if x in set(lp.body_node_ids)]
                for l_idx in range(n_layers):
                    segments.append((l_idx, ordered_body))
            else:
                segments.append((0, [nid]))

    tasks: List[Dict[str, Any]] = []
    worker_next_order: Dict[int, int] = {w: 0 for w in range(max(1, num_ctas))}
    # Map (layer_idx, node_id, tx, ty, tz) -> task_id
    task_lookup: Dict[Tuple[int, str, int, int, int], int] = {}
    # Map (layer_idx, node_id) -> list of task_ids
    node_layer_tasks: Dict[Tuple[int, str], List[int]] = {}
    # Stage counter monotonically increases per (layer, node) to ensure deadlock-free static order
    stage_counter = 0

    for l_idx, seg_nodes in segments:
        for nid in seg_nodes:
            n = nmap[nid]
            gx, gy, gz = node_grids[nid]
            n_tids: List[int] = []
            lin = 0
            for tz in range(gz):
                for ty in range(gy):
                    for tx in range(gx):
                        # Co-locate tile_local producer & consumer tiles onto identical worker CTA
                        w_id = lin % max(1, num_ctas)
                        w_ord = worker_next_order[w_id]
                        worker_next_order[w_id] = w_ord + 1
                        tid = len(tasks)
                        tasks.append({
                            "task_id": tid,
                            "node_id": nid,
                            "node_idx": node_idx_map[nid],
                            "op_name": n.op_name,
                            "layer_idx": l_idx,
                            "tile_x": tx,
                            "tile_y": ty,
                            "tile_z": tz,
                            "worker_id": w_id,
                            "worker_order": w_ord,
                            "stage": stage_counter,
                        })
                        task_lookup[(l_idx, nid, tx, ty, tz)] = tid
                        n_tids.append(tid)
                        lin += 1
            node_layer_tasks[(l_idx, nid)] = n_tids
            stage_counter += 1

    # Build dependency edges and counters
    deps: List[Dict[str, Any]] = []
    counters: List[Dict[str, Any]] = []
    # Unique counter ID per producer node (reused with monotonic epoch = layer_idx + 1 across layers!)
    node_counter_id: Dict[str, int] = {}
    counter_records: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def _get_counter_id(src_nid: str, buf_name: str, ver: int) -> int:
        key = f"{src_nid}:{buf_name}:{ver}"
        if key not in node_counter_id:
            node_counter_id[key] = len(node_counter_id)
        return node_counter_id[key]

    seen_layers_for_nodes: Dict[str, List[int]] = {}
    for l_idx, seg_nodes in segments:
        for nid in seg_nodes:
            seen_layers_for_nodes.setdefault(nid, []).append(l_idx)

    for e in graph.edges:
        src_layers = seen_layers_for_nodes.get(e.src_node, [0])
        dst_layers = seen_layers_for_nodes.get(e.dst_node, [0])
        common_layers = sorted(set(src_layers) & set(dst_layers))
        if not common_layers:
            common_layers = [0]
        b = bmap[e.buffer]
        phys_id = phys_buf_ids[b.alias_of if b.alias_of is not None else b.name]
        for l_idx in common_layers:
            epoch = l_idx + 1
            if e.kind == "tile_local":
                gx, gy, gz = node_grids[e.src_node]
                for tz in range(gz):
                    for ty in range(gy):
                        for tx in range(gx):
                            p_tid = task_lookup[(l_idx, e.src_node, tx, ty, tz)]
                            c_tid = task_lookup[(l_idx, e.dst_node, tx, ty, tz)]
                            deps.append({
                                "prod_task": p_tid,
                                "cons_task": c_tid,
                                "is_tile_local": True,
                                "buf_id": phys_id,
                                "version": e.version,
                                "counter_id": 0,
                                "epoch": epoch,
                            })
            else:
                cid = _get_counter_id(e.src_node, e.buffer, e.version)
                p_tids = node_layer_tasks[(l_idx, e.src_node)]
                c_tids = node_layer_tasks[(l_idx, e.dst_node)]
                for p_tid in p_tids:
                    for c_tid in c_tids:
                        deps.append({
                            "prod_task": p_tid,
                            "cons_task": c_tid,
                            "is_tile_local": False,
                            "buf_id": phys_id,
                            "version": e.version,
                            "counter_id": cid,
                            "epoch": epoch,
                        })
                counter_records[(cid, epoch)] = {
                    "counter_id": cid,
                    "expected_count": len(p_tids),
                    "epoch": epoch,
                    "has_release_fence": True,
                    "has_acquire_wait": True,
                }

    # Add cross-layer carried-buffer dependency barrier between layer l and layer l+1
    for lp in graph.layer_loops:
        n_layers = max(1, _eval_dim_val(lp.num_layers_dim, dims))
        if n_layers > 1 and lp.body_node_ids:
            last_nid = lp.body_node_ids[-1]
            first_nid = lp.body_node_ids[0]
            carried_buf = lp.carried_out_buffer or lp.carried_in_buffer
            phys_id = 0
            if carried_buf and carried_buf in bmap:
                cb = bmap[carried_buf]
                phys_id = phys_buf_ids[cb.alias_of if cb.alias_of is not None else cb.name]
            cid = _get_counter_id(f"__layer_end_{lp.loop_id}", carried_buf or "carry", 0)
            for l_idx in range(n_layers - 1):
                epoch = l_idx + 1
                p_tids = node_layer_tasks[(l_idx, last_nid)]
                c_tids = node_layer_tasks[(l_idx + 1, first_nid)]
                for p_tid in p_tids:
                    for c_tid in c_tids:
                        deps.append({
                            "prod_task": p_tid,
                            "cons_task": c_tid,
                            "is_tile_local": False,
                            "buf_id": phys_id,
                            "version": l_idx,
                            "counter_id": cid,
                            "epoch": epoch,
                        })
                counter_records[(cid, epoch)] = {
                    "counter_id": cid,
                    "expected_count": len(p_tids),
                    "epoch": epoch,
                    "has_release_fence": True,
                    "has_acquire_wait": True,
                }

    counters = [counter_records[k] for k in sorted(counter_records.keys())]

    # Build physical memory access records (disjoint per tile along output rows/elements where non-overlapping,
    # conservative full-buffer for cross-CTA shared buffers)
    accesses: List[Dict[str, Any]] = []
    for t in tasks:
        nid = t["node_id"]
        n = nmap[nid]
        tid = t["task_id"]
        gx, gy, gz = node_grids[nid]
        n_tiles = max(1, gx * gy * gz)
        tile_lin = (t["tile_z"] * gy + t["tile_y"]) * gx + t["tile_x"]
        for bind in n.input_bindings.values():
            b = bmap[bind.buffer]
            phys_name = b.alias_of if b.alias_of is not None else b.name
            phys_id = phys_buf_ids[phys_name]
            sz = max(1, b.num_bytes_concrete(dims))
            base = b.alias_byte_offset if b.alias_of is not None else 0
            if bind.region == "tile_slice":
                slice_sz = max(1, (sz + n_tiles - 1) // n_tiles)
                b0 = base + tile_lin * slice_sz
                b1 = min(base + sz, b0 + slice_sz)
                if b1 <= b0:
                    b0 = base + tile_lin
                    b1 = b0 + 1
            else:
                b0, b1 = base, base + sz
            accesses.append({
                "task_id": tid,
                "phys_buf_id": phys_id,
                "is_write": False,
                "is_atomic": False,
                "byte_start": b0,
                "byte_end": b1,
            })
        for bind in n.output_bindings.values():
            b = bmap[bind.buffer]
            phys_name = b.alias_of if b.alias_of is not None else b.name
            phys_id = phys_buf_ids[phys_name]
            sz = max(1, b.num_bytes_concrete(dims))
            base = b.alias_byte_offset if b.alias_of is not None else 0
            if bind.is_atomic:
                b0, b1 = base, base + sz
            else:
                # Non-atomic tiles own disjoint slices of the output buffer (certified per tile by strict_v1!)
                slice_sz = max(1, (sz + n_tiles - 1) // n_tiles)
                b0 = base + tile_lin * slice_sz
                b1 = min(base + sz, b0 + slice_sz)
                if b1 <= b0:
                    b0 = base + tile_lin
                    b1 = b0 + 1
            accesses.append({
                "task_id": tid,
                "phys_buf_id": phys_id,
                "is_write": True,
                "is_atomic": bind.is_atomic,
                "byte_start": b0,
                "byte_end": b1,
            })

    return tasks, deps, counters, accesses, layer_spec


def _emit_tile_call_args(
    node: MegaNode,
    km: Any,
    bmap: Dict[str, MegaBuffer],
    layer_var: Optional[str],
    tx_expr: str,
    ty_expr: str,
    tz_expr: str,
    smem_expr: str,
) -> str:
    """Format the exact C++ argument list to invoke `<op_name>_tile(...)`."""
    args: List[str] = []
    for p in km.params:
        if not p.shape:
            # Scalar parameter
            sv = node.scalar_bindings.get(p.name, 0)
            args.append(str(sv))
            continue
        bind = node.output_bindings.get(p.name) if (p.is_output or p.is_state) else node.input_bindings.get(p.name)
        if bind is None:
            bind = node.input_bindings.get(p.name) or node.output_bindings.get(p.name)
        if bind is None:
            raise MegaIRValidationError(f"Unbound parameter {p.name!r} on node {node.node_id!r}")
        buf = bmap[bind.buffer]
        ct = _c_scalar_dtype(p.dtype)
        qual = "" if (p.is_output or p.is_state) else "const "
        if buf.is_layer_array and layer_var is not None:
            ptr_expr = f"{buf.name}[{layer_var}]"
        elif buf.alias_of is not None:
            ptr_expr = f"reinterpret_cast<{qual}{ct}*>(reinterpret_cast<{qual}unsigned char*>({buf.alias_of}) + {buf.alias_byte_offset})"
        else:
            ptr_expr = buf.name
        if bind.byte_offset_expr and bind.byte_offset_expr != "0":
            ptr_expr = f"reinterpret_cast<{qual}{ct}*>(reinterpret_cast<{qual}unsigned char*>({ptr_expr}) + ({bind.byte_offset_expr}))"
        args.append(ptr_expr)

    for d in km.dim_args:
        bound = node.dim_bindings.get(d, d)
        args.append(str(bound))

    args.extend([tx_expr, ty_expr, tz_expr, smem_expr])
    return ", ".join(args)


def emit_mega_cuda(
    graph: MegaGraph,
    dims: Dict[str, int],
    *,
    envelope: Optional[Any] = None,
    scheduling_mode: str = "static",
    num_ctas: int = 8,
    arch: str = "sm_86",
    enable_telemetry: bool = False,
    allow_fallback: bool = True,
) -> MegaEmitResult:
    """Emit a complete persistent CUDA megakernel (`.cu`) with launcher & fallback."""
    if scheduling_mode not in ("static", "dynamic_ready", "work_steal", "fallback_multikernel"):
        raise ValueError(f"Unsupported scheduling_mode: {scheduling_mode!r}")
    topo = graph.validate()
    bmap = graph.buffer_map()
    nmap = graph.node_map()

    # Lower all unique ops under uniform MegaEnvelope
    tile_modules, tile_sources, tile_contracts, tile_kir_fps = _lower_unique_ops(
        graph, envelope, arch=arch
    )

    # Verify uniform block_threads across all composed tiles
    thread_counts = {int(c["block_threads"]) for c in tile_contracts.values()}
    if len(thread_counts) > 1:
        raise MegaIRValidationError(
            f"Tiles have mismatched block_threads {sorted(thread_counts)}; pass a uniform MegaEnvelope"
        )
    block_threads = next(iter(thread_counts)) if thread_counts else (envelope.block_threads if envelope else 128)
    required_smem = max((int(c["smem_bytes"]) for c in tile_contracts.values()), default=0)
    # 128-byte align total dynamic SMEM allocation
    required_smem = ((required_smem + 127) // 128) * 128

    # Resolve exact logical grids (expanding `"auto"` from lowered `km.launch.grid_expr`)
    resolved_grids = _resolve_node_grid_exprs(graph, tile_modules)

    # Validate that every tile_local edge connects nodes with identical resolved grids!
    for e in graph.edges:
        if e.kind == "tile_local":
            gs = resolved_grids[e.src_node]
            gd = resolved_grids[e.dst_node]
            if gs != gd:
                raise MegaIRValidationError(
                    f"tile_local edge {e.edge_id!r} requires identical resolved grids: "
                    f"{e.src_node}={gs} != {e.dst_node}={gd} (use tile_dep for cross-grid dependencies)"
                )

    # Build concrete schedule/deps/counters/accesses for Lean MegaSound + codegen
    tasks, deps, counters, accesses, layer_spec = _build_concrete_task_schedule(
        graph, dims, num_ctas=num_ctas, scheduling_mode=scheduling_mode, resolved_grid_exprs=resolved_grids
    )

    # Determine unique counter IDs and per-node counter bindings
    num_counters = max((int(c["counter_id"]) + 1 for c in counters), default=1)
    # Map (node_id -> list of (counter_id, expected_count) to wait on before executing)
    # and (node_id -> list of counter_ids to signal after executing each tile)
    node_signal_cids: Dict[str, List[Tuple[int, int]]] = {}
    node_wait_cids: Dict[str, List[Tuple[int, int]]] = {}
    # Deduplicate per (src_node, dst_node) cross-CTA edges
    edge_counter_id: Dict[Tuple[str, str, str, int], int] = {}
    cid_by_key: Dict[str, int] = {}
    for e in graph.edges:
        if e.kind == "tile_dep":
            key = f"{e.src_node}:{e.buffer}:{e.version}"
            if key not in cid_by_key:
                cid_by_key[key] = len(cid_by_key)
            cid = cid_by_key[key]
            edge_counter_id[(e.src_node, e.dst_node, e.buffer, e.version)] = cid
            g_src = resolved_grids[e.src_node]
            gx, gy, gz = (
                max(1, _eval_dim_val(g_src[0], dims)),
                max(1, _eval_dim_val(g_src[1], dims)),
                max(1, _eval_dim_val(g_src[2], dims)),
            )
            exp_cnt = gx * gy * gz
            if (cid, exp_cnt) not in node_signal_cids.setdefault(e.src_node, []):
                node_signal_cids[e.src_node].append((cid, exp_cnt))
            if (cid, exp_cnt) not in node_wait_cids.setdefault(e.dst_node, []):
                node_wait_cids[e.dst_node].append((cid, exp_cnt))

    # Layer-loop end barrier counter (for carried activations between layer l and layer l+1)
    loop_barrier_cid: Dict[str, Tuple[int, int]] = {}
    for lp in graph.layer_loops:
        carried_buf = lp.carried_out_buffer or lp.carried_in_buffer
        key = f"__layer_end_{lp.loop_id}:{carried_buf or 'carry'}:0"
        if key not in cid_by_key:
            cid_by_key[key] = len(cid_by_key)
        g_last = resolved_grids[lp.body_node_ids[-1]]
        exp_cnt = (
            max(1, _eval_dim_val(g_last[0], dims))
            * max(1, _eval_dim_val(g_last[1], dims))
            * max(1, _eval_dim_val(g_last[2], dims))
        )
        loop_barrier_cid[lp.loop_id] = (cid_by_key[key], exp_cnt)
    num_counters = max(num_counters, len(cid_by_key)) + 1

    # Determine top-level ABI buffers (exclude aliased sub-buffers; caller passes their parent arena!)
    abi_buffers: List[MegaBuffer] = [b for b in graph.buffers if b.alias_of is None]
    abi_buf_names = tuple(b.name for b in abi_buffers)
    abi_dim_names = tuple(graph.dim_args)

    def _buf_param_decl(b: MegaBuffer) -> str:
        ct = _c_scalar_dtype(b.dtype)
        is_ro = b.kind in ("input", "weight")
        if b.is_layer_array:
            return f"const {ct}* const* __restrict__ {b.name}" if is_ro else f"{ct}* const* __restrict__ {b.name}"
        return f"const {ct}* __restrict__ {b.name}" if is_ro else f"{ct}* __restrict__ {b.name}"

    kernel_name = f"bean_mega_{graph.name}_kernel"
    launcher_name = f"bean_launch_mega_{graph.name}"

    # Build complete CUDA translation unit
    from bean_emit import cuda_device_helpers_header

    lines: List[str] = [
        f"// Auto-generated by Bean v0.4 Compositional Persistent Megakernel Emitter",
        f"// Graph: {graph.name} | Fingerprint: {graph.canonical_fingerprint()}",
        f"// Scheduling mode: {scheduling_mode} | Block threads: {block_threads} | SMEM: {required_smem} B",
        "#include <cuda_runtime.h>",
        "#include <stdint.h>",
        "",
        cuda_device_helpers_header(),
        "",
        "struct BeanMegaTelemetryRecord {",
        "  unsigned long long start_cycle;",
        "  unsigned long long end_cycle;",
        "  unsigned long long wait_cycles;",
        "  int task_id;",
        "  int node_idx;",
        "  int layer_idx;",
        "  int cta_id;",
        "};",
        "",
        "static inline int bean_mega_host_cdiv(int a, int b) {",
        "  return (a + b - 1) / (b > 0 ? b : 1);",
        "}",
        "__device__ __forceinline__ int bean_mega_cdiv(int a, int b) {",
        "  return (a + b - 1) / (b > 0 ? b : 1);",
        "}",
        "__device__ __forceinline__ void bean_mega_signal_counter(unsigned int* counters, int cid) {",
        "  __syncthreads();",
        "  if (threadIdx.x == 0) {",
        "    __threadfence();",
        "    atomicAdd(&counters[cid], 1u);",
        "  }",
        "  __syncthreads();",
        "}",
        "__device__ __forceinline__ unsigned long long bean_mega_wait_counter(",
        "    unsigned int* counters, int cid, unsigned int target) {",
        "  unsigned long long w0 = clock64();",
        "  if (threadIdx.x == 0) {",
        "    while (atomicAdd(&counters[cid], 0u) < target) {",
        "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)",
        "      __nanosleep(32);",
        "#endif",
        "    }",
        "    __threadfence();",
        "  }",
        "  __syncthreads();",
        "  return clock64() - w0;",
        "}",
        "",
    ]

    # Emit each unique __device__ tile function ONCE (zero code duplication across layers!)
    for op_name in sorted(tile_sources.keys()):
        lines.append(f"// ---- Device tile: {op_name} (KIR fp: {tile_kir_fps[op_name]}) ----")
        lines.append(tile_sources[op_name])
        lines.append("")

    # Build common kernel parameter list
    k_params: List[str] = [_buf_param_decl(b) for b in abi_buffers]
    for d in abi_dim_names:
        k_params.append(f"int {d}")
    k_params.append("unsigned int* __restrict__ __mega_counters")
    k_params.append("unsigned int* __restrict__ __mega_work_cursors")
    k_params.append("BeanMegaTelemetryRecord* __restrict__ __mega_telemetry")
    k_params.append("int __mega_enable_telemetry")
    k_param_decl = ",\n    ".join(k_params)

    # Helper to format C++ grid expression for a node
    def _c_grid_expr(v: Any) -> str:
        s = str(v).strip()
        return s.replace("cdiv(", "bean_mega_cdiv(")

    # Helper to emit execution of a sequence of nodes inside the persistent kernel
    # (either inside a layer loop or top-level)
    def _emit_node_block(
        node_ids: Sequence[str],
        ind: str,
        layer_var: Optional[str],
        epoch_mult_expr: str,
        cursor_base_expr: str,
        loop_obj: Optional[MegaLayerLoop] = None,
    ) -> None:
        # Group consecutive tile_local chains so producer & consumer run back-to-back on the SAME CTA
        local_succ: Dict[str, List[str]] = {}
        local_has_pred: Set[str] = set()
        node_set = set(node_ids)
        for e in graph.edges:
            if e.kind == "tile_local" and e.src_node in node_set and e.dst_node in node_set:
                local_succ.setdefault(e.src_node, []).append(e.dst_node)
                local_has_pred.add(e.dst_node)

        # Build fusion groups in topological order, then sort groups by quotient-DAG edges
        # so no fused group ever waits on a group scheduled after it!
        raw_groups: List[List[str]] = []
        visited: Set[str] = set()
        for nid in node_ids:
            if nid in visited or nid in local_has_pred:
                continue
            grp = [nid]
            visited.add(nid)
            cur = nid
            while local_succ.get(cur):
                nxt = local_succ[cur][0]
                if nxt in visited:
                    break
                grp.append(nxt)
                visited.add(nxt)
                cur = nxt
            raw_groups.append(grp)
        for nid in node_ids:
            if nid not in visited:
                raw_groups.append([nid])
                visited.add(nid)

        node_to_grp: Dict[str, int] = {}
        for gi, grp in enumerate(raw_groups):
            for nid in grp:
                node_to_grp[nid] = gi
        g_adj: Dict[int, Set[int]] = {i: set() for i in range(len(raw_groups))}
        g_indeg: Dict[int, int] = {i: 0 for i in range(len(raw_groups))}
        for e in graph.edges:
            if e.src_node in node_to_grp and e.dst_node in node_to_grp:
                gu, gv = node_to_grp[e.src_node], node_to_grp[e.dst_node]
                if gu != gv and gv not in g_adj[gu]:
                    g_adj[gu].add(gv)
                    g_indeg[gv] += 1
        g_ready = sorted(i for i, d in g_indeg.items() if d == 0)
        groups: List[List[str]] = []
        while g_ready:
            gi = g_ready.pop(0)
            groups.append(raw_groups[gi])
            for gj in sorted(g_adj[gi]):
                g_indeg[gj] -= 1
                if g_indeg[gj] == 0:
                    g_ready.append(gj)
                    g_ready.sort()
        if len(groups) != len(raw_groups):
            raise MegaIRValidationError(
                "tile_local fusion creates a cycle in the quotient dependency graph; "
                "change one edge to tile_dep to preserve acyclic stage ordering"
            )

        for g_idx, grp in enumerate(groups):
            head_id = grp[0]
            g_head = resolved_grids[head_id]
            gx_c = _c_grid_expr(g_head[0])
            gy_c = _c_grid_expr(g_head[1])
            gz_c = _c_grid_expr(g_head[2])
            lines.append(f"{ind}{{ // Stage group {g_idx}: {' -> '.join(grp)}")
            lines.append(f"{ind}  const int __gx = {gx_c};")
            lines.append(f"{ind}  const int __gy = {gy_c};")
            lines.append(f"{ind}  const int __gz = {gz_c};")
            lines.append(f"{ind}  const int __ntiles = __gx * __gy * __gz;")

            # Wait on any cross-CTA tile_dep inputs to any node in this group
            waited: Set[Tuple[int, int]] = set()
            lines.append(f"{ind}  unsigned long long __wait_cyc = 0ULL;")
            for nid in grp:
                for cid, exp_cnt in node_wait_cids.get(nid, []):
                    if (cid, exp_cnt) in waited:
                        continue
                    waited.add((cid, exp_cnt))
                    lines.append(
                        f"{ind}  __wait_cyc += bean_mega_wait_counter("
                        f"__mega_counters, {cid}, (unsigned int)({epoch_mult_expr}) * {exp_cnt}u);"
                    )

            # Dispatch tiles according to scheduling_mode
            if scheduling_mode in ("static", "fallback_multikernel"):
                lines.append(f"{ind}  for (int __tlin = (int)blockIdx.x; __tlin < __ntiles; __tlin += (int)gridDim.x) {{")
            elif scheduling_mode == "dynamic_ready":
                lines.append(f"{ind}  const int __cur_slot = ({cursor_base_expr}) + {g_idx};")
                lines.append(f"{ind}  for (;;) {{")
                lines.append(f"{ind}    if (threadIdx.x == 0) __smem_claimed_tile = (int)atomicAdd(&__mega_work_cursors[__cur_slot], 1u);")
                lines.append(f"{ind}    __syncthreads();")
                lines.append(f"{ind}    int __tlin = __smem_claimed_tile;")
                lines.append(f"{ind}    if (__tlin >= __ntiles) break;")
            else:  # work_steal
                lines.append(f"{ind}  const int __cur_slot = ({cursor_base_expr}) + {g_idx};")
                lines.append(f"{ind}  for (;;) {{")
                lines.append(f"{ind}    if (threadIdx.x == 0) __smem_claimed_tile = (int)atomicAdd(&__mega_work_cursors[__cur_slot], 1u);")
                lines.append(f"{ind}    __syncthreads();")
                lines.append(f"{ind}    int __tlin = __smem_claimed_tile;")
                lines.append(f"{ind}    if (__tlin >= __ntiles) break;")

            lines.append(f"{ind}    const int __tx = __tlin % __gx;")
            lines.append(f"{ind}    const int __ty = (__tlin / __gx) % __gy;")
            lines.append(f"{ind}    const int __tz = __tlin / (__gx * __gy);")

            for nid in grp:
                n = nmap[nid]
                _, km = tile_modules[n.op_name]
                call_args = _emit_tile_call_args(
                    n, km, bmap, layer_var, "__tx", "__ty", "__tz", "__bean_mega_smem"
                )
                n_idx = topo.index(nid)
                lines.append(f"{ind}    {{")
                if enable_telemetry:
                    lines.append(f"{ind}      unsigned long long __t0 = (__mega_enable_telemetry && threadIdx.x == 0) ? clock64() : 0ULL;")
                lines.append(f"{ind}      {n.op_name}_tile({call_args});")
                lines.append(f"{ind}      __syncthreads();")
                if enable_telemetry:
                    l_expr = layer_var if layer_var is not None else "0"
                    lines.append(f"{ind}      if (__mega_enable_telemetry && threadIdx.x == 0 && __mega_telemetry != nullptr) {{")
                    lines.append(f"{ind}        unsigned long long __t1 = clock64();")
                    lines.append(f"{ind}        unsigned int __rec_i = atomicAdd(&__mega_counters[{num_counters - 1}], 1u);")
                    lines.append(f"{ind}        __mega_telemetry[__rec_i].start_cycle = __t0;")
                    lines.append(f"{ind}        __mega_telemetry[__rec_i].end_cycle = __t1;")
                    lines.append(f"{ind}        __mega_telemetry[__rec_i].wait_cycles = __wait_cyc;")
                    lines.append(f"{ind}        __mega_telemetry[__rec_i].task_id = __tlin;")
                    lines.append(f"{ind}        __mega_telemetry[__rec_i].node_idx = {n_idx};")
                    lines.append(f"{ind}        __mega_telemetry[__rec_i].layer_idx = {l_expr};")
                    lines.append(f"{ind}        __mega_telemetry[__rec_i].cta_id = (int)blockIdx.x;")
                    lines.append(f"{ind}      }}")
                # Signal any cross-CTA counters produced by this node
                for cid, _ in node_signal_cids.get(nid, []):
                    lines.append(f"{ind}      bean_mega_signal_counter(__mega_counters, {cid});")
                # If this is the last node in a layer loop, signal layer-end barrier
                if loop_obj is not None and nid == loop_obj.body_node_ids[-1]:
                    l_cid, _ = loop_barrier_cid[loop_obj.loop_id]
                    lines.append(f"{ind}      bean_mega_signal_counter(__mega_counters, {l_cid});")
                lines.append(f"{ind}    }}")

            lines.append(f"{ind}  }}")
            lines.append(f"{ind}}}")

    # Emit persistent __global__ megakernel
    lines.append(f'extern "C" __global__ void __launch_bounds__({block_threads})')
    lines.append(f"{kernel_name}(")
    lines.append(f"    {k_param_decl})")
    lines.append("{")
    lines.append("  extern __shared__ __align__(128) unsigned char __bean_mega_smem[];")
    if scheduling_mode in ("dynamic_ready", "work_steal"):
        lines.append("  __shared__ int __smem_claimed_tile;")

    loop_by_node: Dict[str, MegaLayerLoop] = {}
    for lp in graph.layer_loops:
        for nid in lp.body_node_ids:
            loop_by_node[nid] = lp

    emitted_loops: Set[str] = set()
    cursor_stride = max(1, len(topo))
    non_loop_buf: List[str] = []
    stage_cursor_offset = 0

    def _flush_non_loop() -> None:
        nonlocal stage_cursor_offset
        if non_loop_buf:
            _emit_node_block(
                non_loop_buf, "  ", None, "1", str(stage_cursor_offset), loop_obj=None
            )
            stage_cursor_offset += len(non_loop_buf)
            non_loop_buf.clear()

    for nid in topo:
        if nid in loop_by_node:
            _flush_non_loop()
            lp = loop_by_node[nid]
            if lp.loop_id in emitted_loops:
                continue
            emitted_loops.add(lp.loop_id)
            nl_expr = str(lp.num_layers_dim)
            l_cid, l_exp = loop_barrier_cid[lp.loop_id]
            ordered_body = [x for x in topo if x in set(lp.body_node_ids)]
            lines.append(f"  // Bounded native layer loop `{lp.loop_id}` (0..{nl_expr}) — zero code duplication")
            lines.append(f"  for (int {lp.layer_var} = 0; {lp.layer_var} < {nl_expr}; ++{lp.layer_var}) {{")
            lines.append(f"    if ({lp.layer_var} > 0) {{")
            lines.append(
                f"      bean_mega_wait_counter(__mega_counters, {l_cid}, "
                f"(unsigned int)({lp.layer_var}) * {l_exp}u);"
            )
            lines.append("    }")
            _emit_node_block(
                ordered_body,
                "    ",
                lp.layer_var,
                f"({lp.layer_var} + 1)",
                f"({stage_cursor_offset} + ({lp.layer_var}) * {cursor_stride})",
                loop_obj=lp,
            )
            lines.append("  }")
            stage_cursor_offset += cursor_stride
        else:
            non_loop_buf.append(nid)
    _flush_non_loop()

    lines.append("}")
    lines.append("")

    # Emit thin per-node fallback __global__ stage kernels calling the EXACT same device tiles!
    for nid in topo:
        n = nmap[nid]
        _, km = tile_modules[n.op_name]
        is_in_loop = nid in loop_by_node
        lp_var = "layer" if is_in_loop else None
        fb_params = [_buf_param_decl(b) for b in abi_buffers] + [f"int {d}" for d in abi_dim_names]
        if is_in_loop:
            fb_params.append("int layer")
        call_args = _emit_tile_call_args(
            n, km, bmap, lp_var, "(int)blockIdx.x", "(int)blockIdx.y", "(int)blockIdx.z", "__bean_fb_smem"
        )
        lines.append(f'extern "C" __global__ void __launch_bounds__({block_threads})')
        lines.append(f"bean_mega_fb_{graph.name}_{nid}(" + ", ".join(fb_params) + ") {")
        lines.append("  extern __shared__ __align__(128) unsigned char __bean_fb_smem[];")
        lines.append(f"  {n.op_name}_tile({call_args});")
        lines.append("}")
        lines.append("")

    # Emit stable extern "C" host launcher with SMEM opt-in, cooperative residency check, and safe fallback!
    launch_params = [_buf_param_decl(b) for b in abi_buffers]
    for d in abi_dim_names:
        launch_params.append(f"int {d}")
    launch_params.extend([
        "unsigned int* __mega_counters",
        "unsigned int* __mega_work_cursors",
        "BeanMegaTelemetryRecord* __mega_telemetry",
        "int __mega_enable_telemetry",
        "int __mega_num_ctas",
        "void* __stream_ptr",
    ])
    lines.append(f'extern "C" int {launcher_name}(')
    lines.append("    " + ",\n    ".join(launch_params) + ")")
    lines.append("{")
    lines.append("  cudaStream_t stream = reinterpret_cast<cudaStream_t>(__stream_ptr);")
    lines.append(f"  const int smem_bytes = {required_smem};")
    lines.append(f"  const int block_threads = {block_threads};")
    lines.append("  int dev = 0;")
    lines.append("  cudaError_t err = cudaGetDevice(&dev);")
    lines.append("  if (err != cudaSuccess) return (int)err;")
    lines.append("  int sm_count = 1;")
    lines.append("  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);")
    lines.append("  int max_optin_smem = 49152;")
    lines.append("  cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);")
    lines.append("  if (smem_bytes > max_optin_smem) return (int)cudaErrorInvalidValue;")
    lines.append("  if (smem_bytes > 49152) {")
    lines.append(f"    err = cudaFuncSetAttribute({kernel_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);")
    lines.append("    if (err != cudaSuccess) return (int)err;")
    lines.append("  }")
    lines.append("  int max_blks_per_sm = 0;")
    lines.append(f"  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks_per_sm, {kernel_name}, block_threads, smem_bytes);")
    lines.append("  if (err != cudaSuccess) return (int)err;")
    lines.append("  int max_resident_ctas = max_blks_per_sm * sm_count;")
    lines.append("  int req_ctas = (__mega_num_ctas > 0) ? __mega_num_ctas : (max_resident_ctas > 0 ? max_resident_ctas : sm_count);")
    has_cross_cta = any(e.kind == "tile_dep" for e in graph.edges) or bool(graph.layer_loops)
    use_fallback_only = (scheduling_mode == "fallback_multikernel")
    lines.append(f"  bool need_fallback = {'true' if use_fallback_only else 'false'};")
    if has_cross_cta and scheduling_mode == "static":
        lines.append("  if (max_resident_ctas <= 0 || req_ctas > max_resident_ctas) {")
        if allow_fallback:
            lines.append("    need_fallback = true;")
        else:
            lines.append("    return -2; // Cooperative residency exceeded and fallback disabled")
        lines.append("  }")
    lines.append("  if (!need_fallback) {")
    lines.append(f"    if (__mega_counters != nullptr) cudaMemsetAsync(__mega_counters, 0, {num_counters} * sizeof(unsigned int), stream);")
    max_layers_hint = max(
        (_eval_dim_val(lp.num_layers_dim, dims) for lp in graph.layer_loops),
        default=1,
    )
    num_cursors = max(1, (max_layers_hint + 2) * cursor_stride)
    lines.append(f"    if (__mega_work_cursors != nullptr) cudaMemsetAsync(__mega_work_cursors, 0, {num_cursors} * sizeof(unsigned int), stream);")
    call_k_args = [b.name for b in abi_buffers] + list(abi_dim_names) + [
        "__mega_counters", "__mega_work_cursors", "__mega_telemetry", "__mega_enable_telemetry"
    ]
    lines.append(f"    {kernel_name}<<<dim3(req_ctas, 1, 1), dim3(block_threads, 1, 1), smem_bytes, stream>>>(")
    lines.append("        " + ", ".join(call_k_args) + ");")
    lines.append("    return (int)cudaGetLastError();")
    lines.append("  }")

    # Safe multi-kernel stage fallback path
    lines.append("  // Safe multi-kernel sequential stage fallback (exact same device tiles!)")
    fb_base_args = [b.name for b in abi_buffers] + list(abi_dim_names)
    emitted_fb_loops: Set[str] = set()
    for nid in topo:
        if nid in loop_by_node:
            lp = loop_by_node[nid]
            if lp.loop_id in emitted_fb_loops:
                continue
            emitted_fb_loops.add(lp.loop_id)
            ordered_body = [x for x in topo if x in set(lp.body_node_ids)]
            lines.append(f"  for (int layer = 0; layer < {lp.num_layers_dim}; ++layer) {{")
            for bnid in ordered_body:
                g_bn = resolved_grids[bnid]
                gx_c = _c_grid_expr(g_bn[0]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
                gy_c = _c_grid_expr(g_bn[1]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
                gz_c = _c_grid_expr(g_bn[2]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
                lines.append("    if (smem_bytes > 49152) {")
                lines.append(f"      cudaFuncSetAttribute(bean_mega_fb_{graph.name}_{bnid}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);")
                lines.append("    }")
                lines.append(f"    bean_mega_fb_{graph.name}_{bnid}<<<dim3({gx_c}, {gy_c}, {gz_c}), dim3(block_threads, 1, 1), smem_bytes, stream>>>(")
                lines.append("        " + ", ".join(fb_base_args + ["layer"]) + ");")
                lines.append("    err = cudaGetLastError(); if (err != cudaSuccess) return (int)err;")
            lines.append("  }")
        else:
            g_n = resolved_grids[nid]
            gx_c = _c_grid_expr(g_n[0]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
            gy_c = _c_grid_expr(g_n[1]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
            gz_c = _c_grid_expr(g_n[2]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
            lines.append("  if (smem_bytes > 49152) {")
            lines.append(f"    cudaFuncSetAttribute(bean_mega_fb_{graph.name}_{nid}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);")
            lines.append("  }")
            lines.append(f"  bean_mega_fb_{graph.name}_{nid}<<<dim3({gx_c}, {gy_c}, {gz_c}), dim3(block_threads, 1, 1), smem_bytes, stream>>>(")
            lines.append("      " + ", ".join(fb_base_args) + ");")
            lines.append("  err = cudaGetLastError(); if (err != cudaSuccess) return (int)err;")
    lines.append("  return 0;")
    lines.append("}")
    lines.append("")

    cu_src = "\n".join(lines)
    cu_sha = hashlib.sha256(cu_src.encode("utf-8")).hexdigest()

    return MegaEmitResult(
        graph_name=graph.name,
        graph_fingerprint=graph.canonical_fingerprint(),
        kernel_name=kernel_name,
        launcher_name=launcher_name,
        cu_source=cu_src,
        cu_sha256=cu_sha,
        scheduling_mode=scheduling_mode,
        block_threads=block_threads,
        required_smem_bytes=required_smem,
        num_ctas=num_ctas,
        num_counters=num_counters,
        total_tasks=len(tasks),
        tile_contracts=tile_contracts,
        tile_kir_fingerprints=tile_kir_fps,
        tile_sources=tile_sources,
        tile_modules=tile_modules,
        tasks=tasks,
        deps=deps,
        counters=counters,
        accesses=accesses,
        layer_spec=layer_spec,
        abi_buffer_order=abi_buf_names,
        abi_dim_order=abi_dim_names,
        enable_telemetry=enable_telemetry,
    )
